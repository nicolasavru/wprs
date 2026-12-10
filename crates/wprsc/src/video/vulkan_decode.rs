// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Headless `ash` Vulkan 1.2+ Video hardware decode (`VK_KHR_video_decode_av1`,
//! `VK_KHR_video_decode_h265`, `VK_KHR_video_decode_h264`) exporting decoded
//! `NV12` frames directly as Linux `dmabuf` file descriptors for zero-copy
//! Wayland presentation (`zwp_linux_dmabuf_v1`).

use std::collections::HashSet;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_void;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::ptr;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::native;
use wprs_proto::prelude::*;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::framing::MAX_VIDEO_ENCODED_HEIGHT;
use wprs_proto::serialization::framing::MAX_VIDEO_ENCODED_PIXELS;
use wprs_proto::serialization::framing::MAX_VIDEO_ENCODED_WIDTH;
use wprs_proto::serialization::framing::TileRect;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::LocalDmabufHostCaps;

use crate::video::DRM_FORMAT_NV12;
use crate::video::VIDEO_CODEC_PRIORITY;
use crate::video::bitstream::Av1ParseContext;
use crate::video::bitstream::H264ParseContext;
use crate::video::bitstream::H265ParseContext;
use crate::video::bitstream::ParsedAv1Frame;
use crate::video::bitstream::ParsedH264Frame;
use crate::video::bitstream::ParsedH265Frame;
use crate::video::bitstream::ZeroBitfieldFlags;
use crate::video::bitstream::parse_av1_access_unit;
use crate::video::bitstream::parse_h264_access_unit;
use crate::video::bitstream::parse_h265_access_unit;
use crate::video::intersect_nv12_modifiers;

const VIDEO_DECODE_FENCE_TIMEOUT_NS: u64 = 5_000_000_000;
const MIN_BITSTREAM_BUFFER_BYTES: u64 = 2 * 1024 * 1024;
const HW_VIDEO_OUTPUT_RING_SLOTS: usize = 3;
const MAX_VIDEO_DPB_SLOTS: usize = 9;

static NEXT_DECODE_SESSION_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_DECODE_SLOT_ID: AtomicU64 = AtomicU64::new(1);

const REQUIRED_DECODE_DEVICE_EXTENSIONS: &[&CStr] = &[
    ash::khr::video_queue::NAME,
    ash::khr::video_decode_queue::NAME,
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::image_drm_format_modifier::NAME,
];

/// Decodes Linux `dev_t` into `(major, minor)` purely in Rust (Miri-safe).
#[inline]
pub(crate) const fn decode_linux_dev_t(dev: u64) -> (i64, i64) {
    let major = ((dev >> 8) & 0x0FFF) | ((dev >> 32) & !0x0FFF);
    let minor = (dev & 0x00FF) | ((dev >> 12) & !0x00FF);
    (major as i64, minor as i64)
}

/// Returns whether `(target_major, target_minor)` matches a Vulkan physical
/// device's reported DRM primary or render node pair.
#[inline]
pub(crate) const fn matches_drm_device(
    target_major: i64,
    target_minor: i64,
    has_primary: bool,
    primary_major: i64,
    primary_minor: i64,
    has_render: bool,
    render_major: i64,
    render_minor: i64,
) -> bool {
    (has_render && render_major == target_major && render_minor == target_minor)
        || (has_primary && primary_major == target_major && primary_minor == target_minor)
}

#[inline]
fn round_up_u32(val: u32, align: u32) -> Option<u32> {
    let align = align.max(1);
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

#[inline]
fn round_up_u64(val: u64, align: u64) -> u64 {
    let align = align.max(1);
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

fn cstr_from_fixed_buf(buf: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.to_ne_bytes()[0])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn vk_extension_properties(name: &CStr, spec_version: u32) -> vk::ExtensionProperties {
    let mut prop = vk::ExtensionProperties {
        extension_name: [0; vk::MAX_EXTENSION_NAME_SIZE],
        spec_version,
    };
    let bytes = name.to_bytes_with_nul();
    let copy_len = bytes.len().min(prop.extension_name.len());
    for (dst, &src) in prop.extension_name[..copy_len]
        .iter_mut()
        .zip(&bytes[..copy_len])
    {
        *dst = src as std::ffi::c_char;
    }
    prop
}

/// Probed hardware Vulkan Video decode capabilities for one codec.
#[derive(Clone)]
pub(crate) struct VideoDecodeCodecCaps {
    pub(crate) codec: VideoCodec,
    pub(crate) min_coded_extent: vk::Extent2D,
    pub(crate) max_coded_extent: vk::Extent2D,
    pub(crate) picture_access_granularity: vk::Extent2D,
    pub(crate) min_bitstream_buffer_offset_alignment: vk::DeviceSize,
    pub(crate) min_bitstream_buffer_size_alignment: vk::DeviceSize,
    pub(crate) max_dpb_slots: u32,
    pub(crate) max_active_reference_pictures: u32,
    pub(crate) coincide_only: bool,
    pub(crate) std_header_version: vk::ExtensionProperties,
    /// Intersected host-supported exportable `(modifier, plane_count)` list for
    /// `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM` in host tranche preference order.
    pub(crate) nv12_modifiers: Vec<(u64, u32)>,
}

impl std::fmt::Debug for VideoDecodeCodecCaps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoDecodeCodecCaps")
            .field("codec", &self.codec)
            .field(
                "min_coded_extent",
                &(self.min_coded_extent.width, self.min_coded_extent.height),
            )
            .field(
                "max_coded_extent",
                &(self.max_coded_extent.width, self.max_coded_extent.height),
            )
            .field("max_dpb_slots", &self.max_dpb_slots)
            .field("coincide_only", &self.coincide_only)
            .field("nv12_modifiers", &self.nv12_modifiers)
            .finish()
    }
}

/// Aligns `(encoded_w, encoded_h)` up to `caps.picture_access_granularity`
/// (and even NV12 4:2:0 alignment) and checks hardware + wire bounds.
pub(crate) fn align_decode_coded_extent(
    encoded_w: u32,
    encoded_h: u32,
    caps: &VideoDecodeCodecCaps,
) -> Result<(u32, u32)> {
    if encoded_w == 0 || encoded_h == 0 {
        bail!("Cannot create Vulkan Video decode session for zero extent {encoded_w}x{encoded_h}.");
    }
    let align_w = caps.picture_access_granularity.width.max(2);
    let align_h = caps.picture_access_granularity.height.max(2);
    let mut coded_w = round_up_u32(encoded_w.max(caps.min_coded_extent.width), align_w)
        .context(loc!(), "Vulkan Video decode coded_width overflow.")?;
    let mut coded_h = round_up_u32(encoded_h.max(caps.min_coded_extent.height), align_h)
        .context(loc!(), "Vulkan Video decode coded_height overflow.")?;
    if coded_w & 1 != 0 {
        coded_w = coded_w
            .checked_add(1)
            .context(loc!(), "Even NV12 coded_width overflow.")?;
    }
    if coded_h & 1 != 0 {
        coded_h = coded_h
            .checked_add(1)
            .context(loc!(), "Even NV12 coded_height overflow.")?;
    }
    if coded_w > caps.max_coded_extent.width || coded_h > caps.max_coded_extent.height {
        bail!(
            "Aligned decode extent {coded_w}x{coded_h} exceeds GPU {:?} maximum {}x{}.",
            caps.codec,
            caps.max_coded_extent.width,
            caps.max_coded_extent.height
        );
    }
    let pixels = u64::from(coded_w).saturating_mul(u64::from(coded_h));
    if coded_w > MAX_VIDEO_ENCODED_WIDTH
        || coded_h > MAX_VIDEO_ENCODED_HEIGHT
        || pixels > MAX_VIDEO_ENCODED_PIXELS
    {
        bail!("Aligned decode extent {coded_w}x{coded_h} exceeds protocol bounds.");
    }
    Ok((coded_w, coded_h))
}

/// Single exported DMA-BUF plane descriptor for host `zwp_linux_buffer_params_v1.add`.
#[derive(Debug)]
pub(crate) struct ExportedDmabufPlane {
    pub(crate) fd: OwnedFd,
    pub(crate) offset: u32,
    pub(crate) stride: u32,
}

/// Complete exported NV12 `dmabuf` descriptor transferred once per swapchain
/// slot from `"wprsc-decode"` to the main Wayland thread for
/// `zwp_linux_buffer_params_v1.create_immed`.
#[derive(Debug)]
pub(crate) struct ExportedDmabufPlanes {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) fourcc: u32,
    pub(crate) modifier: u64,
    pub(crate) planes: Vec<ExportedDmabufPlane>,
}

/// RAII lease holding a Vulkan Video output slot's `in_use_by_compositor` flag
/// until the frame is actually attached to a host `wl_surface` (at which point
/// `disarm()` transfers release ownership to the host `wl_buffer.release`
/// callback). Dropping an unattached lease immediately frees the slot.
#[derive(Debug)]
pub(crate) struct HwVideoSlotLease(Option<Arc<AtomicBool>>);

impl HwVideoSlotLease {
    pub(crate) fn new(in_use: Arc<AtomicBool>) -> Self {
        Self(Some(in_use))
    }

    pub(crate) fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for HwVideoSlotLease {
    fn drop(&mut self) {
        if let Some(flag) = self.0.take() {
            flag.store(false, Ordering::Release);
        }
    }
}

/// Zero-copy hardware-decoded NV12 frame returned from `"wprsc-decode"` to
/// `wprsc`'s main Wayland thread.
#[derive(Debug)]
pub(crate) struct HwDecodedVideoFrame {
    pub(crate) session_id: u64,
    pub(crate) slot_id: u64,
    /// Present on the first presentation of `slot_id` so the main Wayland
    /// thread imports and caches the host `wl_buffer`; `None` on reuse.
    pub(crate) export_planes: Option<ExportedDmabufPlanes>,
    /// Shared lock-free busy flag cleared by the host `wl_buffer.release`
    /// callback (`Release` store) once the compositor finishes scanning out.
    pub(crate) in_use_by_compositor: Arc<AtomicBool>,
    /// Automatically clears `in_use_by_compositor` if this frame is dropped
    /// before ever being attached to a host `wl_surface`.
    pub(crate) slot_lease: HwVideoSlotLease,
    pub(crate) coded_width: u32,
    pub(crate) coded_height: u32,
    pub(crate) encoded_width: u32,
    pub(crate) encoded_height: u32,
    pub(crate) dst_rect: TileRect,
    pub(crate) metadata: BufferMetadata,
}

/// Selects the first available output slot index whose `in_use` flag is false
/// and whose index is not in `pinned_dpb_slots`.
pub(crate) fn select_free_output_slot(
    in_use_flags: &[Arc<AtomicBool>],
    pinned_dpb_slots: &[usize],
    cursor: usize,
) -> Option<usize> {
    let n = in_use_flags.len();
    if n == 0 {
        return None;
    }
    for offset in 0..n {
        let idx = (cursor + offset) % n;
        if pinned_dpb_slots.contains(&idx) {
            continue;
        }
        if !in_use_flags[idx].load(Ordering::Acquire) {
            return Some(idx);
        }
    }
    None
}

/// Pure-Rust AV1 physical DPB slot tracker mapping AV1's 8 logical reference
/// frame slots (`refresh_frame_flags`) onto `num_dpb_slots` physical DPB layers.
#[derive(Clone, Debug)]
pub(crate) struct Av1DpbSlotTracker {
    num_dpb_slots: usize,
    /// Maps each of AV1's 8 virtual reference slots -> physical DPB slot index.
    virtual_to_physical: [Option<usize>; 8],
    /// Per physical DPB slot metadata for `StdVideoDecodeAV1ReferenceInfo`.
    physical_meta: Vec<Option<Av1PhysicalSlotInfo>>,
    next_alloc_cursor: usize,
    needs_session_reset: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Av1PhysicalSlotInfo {
    pub(crate) frame_type: u8,
    pub(crate) order_hint: u8,
    pub(crate) saved_order_hints: [u8; 8],
    pub(crate) disable_frame_end_update_cdf: bool,
    pub(crate) segmentation_enabled: bool,
}

impl Av1DpbSlotTracker {
    pub(crate) fn new(num_dpb_slots: usize) -> Self {
        let count = num_dpb_slots.clamp(2, MAX_VIDEO_DPB_SLOTS);
        Self {
            num_dpb_slots: count,
            virtual_to_physical: [None; 8],
            physical_meta: vec![None; count],
            next_alloc_cursor: 0,
            needs_session_reset: true,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.virtual_to_physical = [None; 8];
        self.physical_meta.fill(None);
        self.next_alloc_cursor = 0;
        self.needs_session_reset = true;
    }

    pub(crate) fn needs_session_reset(&self) -> bool {
        self.needs_session_reset
    }

    /// Physical DPB slots currently referenced by any virtual AV1 slot.
    pub(crate) fn active_physical_slots(&self) -> Vec<usize> {
        let mut active = Vec::new();
        for slot in self.virtual_to_physical.into_iter().flatten() {
            if !active.contains(&slot) {
                active.push(slot);
            }
        }
        active
    }

    /// Maps AV1 `ref_frame_idx[0..7]` to `reference_name_slot_indices[0..7]`
    /// (`-1` for unused or intra frames).
    pub(crate) fn reference_name_slot_indices(
        &self,
        is_intra: bool,
        ref_frame_idx: &[u8; 7],
    ) -> [i32; 7] {
        if is_intra {
            return [-1; 7];
        }
        let mut out = [-1i32; 7];
        for (dst, &vidx) in out.iter_mut().zip(ref_frame_idx.iter()) {
            if let Some(phys) = self.virtual_to_physical[usize::from(vidx & 7)] {
                *dst = phys as i32;
            }
        }
        out
    }

    /// Picks a physical DPB slot for the current frame's reconstructed output
    /// that is not referenced by any surviving virtual reference slot.
    pub(crate) fn pick_setup_slot(&self, refresh_frame_flags: u8, is_keyframe: bool) -> usize {
        if is_keyframe {
            return 0;
        }
        let mut in_use = vec![false; self.num_dpb_slots];
        for (vidx, phys_opt) in self.virtual_to_physical.iter().enumerate() {
            if (refresh_frame_flags & (1u8 << vidx)) == 0
                && let Some(phys) = *phys_opt
                && phys < self.num_dpb_slots
            {
                in_use[phys] = true;
            }
        }
        for off in 0..self.num_dpb_slots {
            let candidate = (self.next_alloc_cursor + off) % self.num_dpb_slots;
            if !in_use[candidate] {
                return candidate;
            }
        }
        self.next_alloc_cursor % self.num_dpb_slots
    }

    pub(crate) fn physical_meta(&self, slot: usize) -> Option<Av1PhysicalSlotInfo> {
        self.physical_meta.get(slot).copied().flatten()
    }

    pub(crate) fn commit(
        &mut self,
        setup_slot: usize,
        refresh_frame_flags: u8,
        info: Av1PhysicalSlotInfo,
    ) {
        self.needs_session_reset = false;
        if refresh_frame_flags != 0 && setup_slot < self.num_dpb_slots {
            self.physical_meta[setup_slot] = Some(info);
            for (vidx, dst) in self.virtual_to_physical.iter_mut().enumerate() {
                if (refresh_frame_flags & (1u8 << vidx)) != 0 {
                    *dst = Some(setup_slot);
                }
            }
            self.next_alloc_cursor = (setup_slot + 1) % self.num_dpb_slots;
        }
    }
}

/// Pure-Rust H.264 / H.265 sliding-window DPB slot ring tracker for low-delay
/// IPPP streams.
#[derive(Clone, Debug)]
pub(crate) struct H26xDpbSlotTracker {
    num_dpb_slots: usize,
    slots: Vec<Option<H26xPhysicalSlotInfo>>,
    cursor: usize,
    needs_session_reset: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct H26xPhysicalSlotInfo {
    pub(crate) frame_num: u16,
    pub(crate) poc: i32,
}

impl H26xDpbSlotTracker {
    pub(crate) fn new(num_dpb_slots: usize) -> Self {
        let count = num_dpb_slots.clamp(2, MAX_VIDEO_DPB_SLOTS);
        Self {
            num_dpb_slots: count,
            slots: vec![None; count],
            cursor: 0,
            needs_session_reset: true,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.slots.fill(None);
        self.cursor = 0;
        self.needs_session_reset = true;
    }

    pub(crate) fn needs_session_reset(&self) -> bool {
        self.needs_session_reset
    }

    pub(crate) fn active_slots(&self) -> Vec<(usize, H26xPhysicalSlotInfo)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|info| (i, info)))
            .collect()
    }

    pub(crate) fn pick_setup_slot(&self, is_idr: bool) -> usize {
        if is_idr {
            0
        } else {
            self.cursor % self.num_dpb_slots
        }
    }

    pub(crate) fn commit(
        &mut self,
        setup_slot: usize,
        is_idr: bool,
        is_reference: bool,
        info: H26xPhysicalSlotInfo,
    ) {
        self.needs_session_reset = false;
        if is_idr {
            self.slots.fill(None);
        }
        if is_reference && setup_slot < self.num_dpb_slots {
            self.slots[setup_slot] = Some(info);
            self.cursor = (setup_slot + 1) % self.num_dpb_slots;
        }
    }
}

/// Populates H.265 `RefPicSetStCurrBefore` (descending POC) and
/// `RefPicSetStCurrAfter` (ascending POC) from active DPB reference slots
/// excluding the current frame's setup slot.
pub(crate) fn populate_h265_ref_pic_sets(
    current_poc: i32,
    active_refs: &[(usize, H26xPhysicalSlotInfo)],
    std_pic: &mut native::StdVideoDecodeH265PictureInfo,
) {
    let mut before: Vec<(usize, i32)> = active_refs
        .iter()
        .filter(|&&(_, info)| info.poc < current_poc)
        .map(|&(slot, info)| (slot, info.poc))
        .collect();
    before.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
    for (idx, &(slot, _)) in before.iter().take(8).enumerate() {
        std_pic.RefPicSetStCurrBefore[idx] = slot as u8;
    }

    let mut after: Vec<(usize, i32)> = active_refs
        .iter()
        .filter(|&&(_, info)| info.poc > current_poc)
        .map(|&(slot, info)| (slot, info.poc))
        .collect();
    after.sort_unstable_by_key(|a| a.1);
    for (idx, &(slot, _)) in after.iter().take(8).enumerate() {
        std_pic.RefPicSetStCurrAfter[idx] = slot as u8;
    }
}

/// Shared headless Vulkan 1.2+ Video decode device context owned by
/// `"wprsc-decode"`.
pub struct VulkanVideoDecodeContext {
    pub(crate) device_name: String,
    pub(crate) codecs: Vec<VideoDecodeCodecCaps>,
    pub(crate) video_queue_family: u32,
    pub(crate) video_queue: vk::Queue,
    pub(crate) external_queue_family: u32,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) video_queue_ext: ash::khr::video_queue::Device,
    pub(crate) video_decode_ext: ash::khr::video_decode_queue::Device,
    pub(crate) external_memory_fd_ext: ash::khr::external_memory_fd::Device,
    pub(crate) drm_modifier_ext: ash::ext::image_drm_format_modifier::Device,
    // Drop-order invariant: `device` drops before `instance` drops before `_entry`.
    pub(crate) device: ash::Device,
    pub(crate) instance: ash::Instance,
    _entry: ash::Entry,
}

impl std::fmt::Debug for VulkanVideoDecodeContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanVideoDecodeContext")
            .field("device_name", &self.device_name)
            .field("codecs", &self.codecs)
            .field("video_queue_family", &self.video_queue_family)
            .finish()
    }
}

impl Drop for VulkanVideoDecodeContext {
    fn drop(&mut self) {
        // SAFETY: all sessions and child Vulkan handles are destroyed before
        // `VulkanVideoDecodeContext` drops; wait idle then destroy device and instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn query_exportable_nv12_modifiers(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    usage: vk::ImageUsageFlags,
) -> Vec<(u64, u32)> {
    let mut mod_list = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut fmt_props2 = vk::FormatProperties2::default().push_next(&mut mod_list);
    // SAFETY: `physical_device` belongs to `instance`.
    unsafe {
        instance.get_physical_device_format_properties2(
            physical_device,
            vk::Format::G8_B8R8_2PLANE_420_UNORM,
            &mut fmt_props2,
        );
    }
    let count = mod_list.drm_format_modifier_count as usize;
    if count == 0 {
        return Vec::new();
    }
    let mut mods = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
    let written = {
        let mut mod_list = vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut mods);
        let mut fmt_props2 = vk::FormatProperties2::default().push_next(&mut mod_list);
        // SAFETY: `mods` stays live across the call.
        unsafe {
            instance.get_physical_device_format_properties2(
                physical_device,
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
                &mut fmt_props2,
            );
        }
        mod_list.drm_format_modifier_count as usize
    };
    mods.truncate(written);

    let mut out = Vec::new();
    for prop in mods {
        if prop.drm_format_modifier_plane_count == 0 || prop.drm_format_modifier_plane_count > 4 {
            continue;
        }
        let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut mod_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(prop.drm_format_modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let img_info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .push_next(&mut ext_info)
            .push_next(&mut mod_info);
        let mut ext_props = vk::ExternalImageFormatProperties::default();
        let mut img_props2 = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
        // SAFETY: all chained structs live across the query.
        let ok = unsafe {
            instance
                .get_physical_device_image_format_properties2(
                    physical_device,
                    &img_info,
                    &mut img_props2,
                )
                .is_ok()
        };
        if ok
            && ext_props
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        {
            out.push((
                prop.drm_format_modifier,
                prop.drm_format_modifier_plane_count,
            ));
        }
    }
    out
}

fn probe_decode_codec_caps(
    instance: &ash::Instance,
    video_queue_inst: &ash::khr::video_queue::Instance,
    physical_device: vk::PhysicalDevice,
    codec: VideoCodec,
    host_caps: &LocalDmabufHostCaps,
) -> Option<VideoDecodeCodecCaps> {
    let usage_info = vk::VideoDecodeUsageInfoKHR::default()
        .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::STREAMING);
    let mut av1_profile = vk::VideoDecodeAV1ProfileInfoKHR::default()
        .std_profile(native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN)
        .film_grain_support(false);
    av1_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();
    let mut h264_profile = vk::VideoDecodeH264ProfileInfoKHR::default()
        .std_profile_idc(native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN)
        .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
    h264_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();
    let mut h265_profile = vk::VideoDecodeH265ProfileInfoKHR::default()
        .std_profile_idc(native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN);
    h265_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();

    let mut profile_info = vk::VideoProfileInfoKHR::default()
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);
    let mut av1_caps = vk::VideoDecodeAV1CapabilitiesKHR::default();
    let mut h264_caps = vk::VideoDecodeH264CapabilitiesKHR::default();
    let mut h265_caps = vk::VideoDecodeH265CapabilitiesKHR::default();
    let mut decode_caps = vk::VideoDecodeCapabilitiesKHR::default();

    let std_header_version = match codec {
        VideoCodec::Av1 => {
            profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_AV1;
            profile_info.p_next = ptr::from_ref(&av1_profile).cast::<c_void>();
            decode_caps.p_next = ptr::from_mut(&mut av1_caps).cast::<c_void>();
            vk_extension_properties(
                c"VK_STD_vulkan_video_codec_av1_decode",
                vk::make_api_version(0, 1, 0, 0),
            )
        },
        VideoCodec::H264 => {
            profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_H264;
            profile_info.p_next = ptr::from_ref(&h264_profile).cast::<c_void>();
            decode_caps.p_next = ptr::from_mut(&mut h264_caps).cast::<c_void>();
            vk_extension_properties(
                c"VK_STD_vulkan_video_codec_h264_decode",
                vk::make_api_version(0, 1, 0, 0),
            )
        },
        VideoCodec::H265 => {
            profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_H265;
            profile_info.p_next = ptr::from_ref(&h265_profile).cast::<c_void>();
            decode_caps.p_next = ptr::from_mut(&mut h265_caps).cast::<c_void>();
            vk_extension_properties(
                c"VK_STD_vulkan_video_codec_h265_decode",
                vk::make_api_version(0, 1, 0, 0),
            )
        },
    };
    let (
        min_coded_extent,
        max_coded_extent,
        picture_access_granularity,
        min_bitstream_buffer_offset_alignment,
        min_bitstream_buffer_size_alignment,
        max_dpb_slots,
        max_active_reference_pictures,
    ) = {
        let mut video_caps = vk::VideoCapabilitiesKHR::default().push_next(&mut decode_caps);
        // SAFETY: `profile_info` and `video_caps` with their chained structs stay live.
        let res = unsafe {
            (video_queue_inst
                .fp()
                .get_physical_device_video_capabilities_khr)(
                physical_device,
                &profile_info,
                &mut video_caps,
            )
        };
        if res != vk::Result::SUCCESS || video_caps.max_dpb_slots < 2 {
            return None;
        }
        (
            video_caps.min_coded_extent,
            video_caps.max_coded_extent,
            video_caps.picture_access_granularity,
            video_caps.min_bitstream_buffer_offset_alignment.max(1),
            video_caps.min_bitstream_buffer_size_alignment.max(1),
            video_caps.max_dpb_slots,
            video_caps.max_active_reference_pictures,
        )
    };

    let supports_distinct = decode_caps
        .flags
        .contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT);
    let supports_coincide = decode_caps
        .flags
        .contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE);
    if !supports_distinct && !supports_coincide {
        return None;
    }
    let coincide_only = !supports_distinct;

    // Confirm `G8_B8R8_2PLANE_420_UNORM` is supported for decode output & DPB.
    let profiles = [profile_info];
    let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
    let mut check_nv12_format = |image_usage: vk::ImageUsageFlags| -> bool {
        let mut fmt_info = vk::PhysicalDeviceVideoFormatInfoKHR::default().image_usage(image_usage);
        fmt_info.p_next = ptr::from_mut(&mut profile_list).cast::<c_void>();
        let mut count = 0u32;
        // SAFETY: queries format property count.
        let r1 = unsafe {
            (video_queue_inst
                .fp()
                .get_physical_device_video_format_properties_khr)(
                physical_device,
                &fmt_info,
                &mut count,
                ptr::null_mut(),
            )
        };
        if r1 != vk::Result::SUCCESS || count == 0 {
            return false;
        }
        let mut props = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
        // SAFETY: `props` has `count` default-initialized `VideoFormatPropertiesKHR` entries.
        let r2 = unsafe {
            (video_queue_inst
                .fp()
                .get_physical_device_video_format_properties_khr)(
                physical_device,
                &fmt_info,
                &mut count,
                props.as_mut_ptr(),
            )
        };
        if r2 != vk::Result::SUCCESS {
            return false;
        }
        props[..count as usize]
            .iter()
            .any(|p| p.format == vk::Format::G8_B8R8_2PLANE_420_UNORM)
    };
    let output_usage = if coincide_only {
        vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR | vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
    } else {
        vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
    };
    if !check_nv12_format(output_usage)
        || !check_nv12_format(vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR)
    {
        return None;
    }

    let gpu_mods = query_exportable_nv12_modifiers(instance, physical_device, output_usage);
    let nv12_modifiers = intersect_nv12_modifiers(host_caps, &gpu_mods);
    if nv12_modifiers.is_empty() {
        return None;
    }

    Some(VideoDecodeCodecCaps {
        codec,
        min_coded_extent,
        max_coded_extent,
        picture_access_granularity,
        min_bitstream_buffer_offset_alignment,
        min_bitstream_buffer_size_alignment,
        max_dpb_slots,
        max_active_reference_pictures,
        coincide_only,
        std_header_version,
        nv12_modifiers,
    })
}

impl VulkanVideoDecodeContext {
    /// Probes `libvulkan.so.1` dynamically and initializes a headless Vulkan
    /// Video decode device matching `host_caps` (`DRM_FORMAT_NV12` modifiers
    /// and optional DRM `main_device`).
    ///
    /// Returns `Ok(None)` cleanly if the host lacks `NV12` `dmabuf` support,
    /// `libvulkan.so.1` is absent, or no hardware GPU exposes a compatible
    /// `VK_KHR_video_decode_*` codec with an exportable `NV12` modifier.
    pub fn try_new(host_caps: &LocalDmabufHostCaps) -> Result<Option<Self>> {
        if !host_caps
            .formats
            .iter()
            .any(|f| f.fourcc == DRM_FORMAT_NV12)
        {
            debug!(
                "Host compositor did not advertise DRM_FORMAT_NV12; skipping Vulkan Video decode."
            );
            return Ok(None);
        }

        // SAFETY: dynamically loads `libvulkan.so.1` via `dlopen`.
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(err) => {
                debug!(
                    ?err,
                    "libvulkan.so.1 unavailable; Vulkan Video decode disabled."
                );
                return Ok(None);
            },
        };

        let app_name = CString::new("wprsc").expect("static CString");
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: `inst_ci` is valid and `entry` stays owned by `Self`.
        let instance = match unsafe { entry.create_instance(&inst_ci, None) } {
            Ok(inst) => inst,
            Err(err) => {
                debug!(
                    ?err,
                    "Failed to create headless Vulkan 1.2 instance for video decode."
                );
                return Ok(None);
            },
        };

        let init_res = Self::init_from_instance(&entry, &instance, host_caps);
        match init_res {
            Ok(Some(ctx)) => Ok(Some(ctx)),
            Ok(None) => {
                // SAFETY: no logical device was created on `instance`.
                unsafe { instance.destroy_instance(None) };
                Ok(None)
            },
            Err(err) => {
                // SAFETY: no logical device was created on `instance`.
                unsafe { instance.destroy_instance(None) };
                Err(err)
            },
        }
    }

    fn init_from_instance(
        entry: &ash::Entry,
        instance: &ash::Instance,
        host_caps: &LocalDmabufHostCaps,
    ) -> Result<Option<Self>> {
        // SAFETY: `instance` is live.
        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .context(loc!(), "Failed to enumerate Vulkan physical devices.")?;
        if pdevs.is_empty() {
            return Ok(None);
        }

        let target_dev = host_caps.main_device.map(decode_linux_dev_t);
        let video_queue_inst = ash::khr::video_queue::Instance::new(entry, instance);

        let mut best: Option<(
            bool,
            vk::PhysicalDevice,
            String,
            u32,
            bool,
            Vec<VideoDecodeCodecCaps>,
        )> = None;

        for pdev in pdevs {
            // SAFETY: `pdev` belongs to `instance`.
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            if props.api_version < vk::make_api_version(0, 1, 2, 0)
                || props.device_type == vk::PhysicalDeviceType::CPU
            {
                continue;
            }
            // SAFETY: `pdev` belongs to `instance`.
            let ext_props = match unsafe { instance.enumerate_device_extension_properties(pdev) } {
                Ok(list) => list,
                Err(_) => continue,
            };
            let ext_set: HashSet<CString> = ext_props
                .iter()
                .filter_map(|e| {
                    let bytes: Vec<u8> = e
                        .extension_name
                        .iter()
                        .take_while(|&&c| c != 0)
                        .map(|&c| c.to_ne_bytes()[0])
                        .collect();
                    CString::new(bytes).ok()
                })
                .collect();
            if !REQUIRED_DECODE_DEVICE_EXTENSIONS
                .iter()
                .all(|req| ext_set.contains(*req))
            {
                continue;
            }

            let drm_matched = if let Some((tmaj, tmin)) = target_dev {
                if ext_set.contains(ash::ext::physical_device_drm::NAME) {
                    let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
                    let mut props2 =
                        vk::PhysicalDeviceProperties2::default().push_next(&mut drm_props);
                    // SAFETY: `pdev` advertises `VK_EXT_physical_device_drm`.
                    unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
                    matches_drm_device(
                        tmaj,
                        tmin,
                        drm_props.has_primary != 0,
                        drm_props.primary_major,
                        drm_props.primary_minor,
                        drm_props.has_render != 0,
                        drm_props.render_major,
                        drm_props.render_minor,
                    )
                } else {
                    false
                }
            } else {
                false
            };

            // SAFETY: `pdev` belongs to `instance`.
            let qf_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            let Some(video_qf) = qf_props.iter().enumerate().find_map(|(idx, qf)| {
                (qf.queue_count > 0 && qf.queue_flags.contains(vk::QueueFlags::VIDEO_DECODE_KHR))
                    .then_some(idx as u32)
            }) else {
                continue;
            };

            let mut codecs = Vec::new();
            for codec in VIDEO_CODEC_PRIORITY {
                let codec_ext = match codec {
                    VideoCodec::Av1 => ash::khr::video_decode_av1::NAME,
                    VideoCodec::H265 => ash::khr::video_decode_h265::NAME,
                    VideoCodec::H264 => ash::khr::video_decode_h264::NAME,
                };
                if !ext_set.contains(codec_ext) {
                    continue;
                }
                if let Some(caps) =
                    probe_decode_codec_caps(instance, &video_queue_inst, pdev, codec, host_caps)
                {
                    codecs.push(caps);
                }
            }
            if codecs.is_empty() {
                continue;
            }
            let has_foreign = ext_set.contains(ash::ext::queue_family_foreign::NAME);
            let name = cstr_from_fixed_buf(&props.device_name);
            let replace = match &best {
                None => true,
                Some((prev_matched, _, _, _, _, _)) => drm_matched && !prev_matched,
            };
            if replace {
                best = Some((drm_matched, pdev, name, video_qf, has_foreign, codecs));
                if drm_matched {
                    break;
                }
            }
        }

        let Some((_, pdev, device_name, video_queue_family, has_foreign, codecs)) = best else {
            return Ok(None);
        };

        let mut enabled_exts: Vec<*const std::ffi::c_char> = REQUIRED_DECODE_DEVICE_EXTENSIONS
            .iter()
            .map(|c| c.as_ptr())
            .collect();
        if has_foreign {
            enabled_exts.push(ash::ext::queue_family_foreign::NAME.as_ptr());
        }
        for caps in &codecs {
            let ext = match caps.codec {
                VideoCodec::Av1 => ash::khr::video_decode_av1::NAME,
                VideoCodec::H265 => ash::khr::video_decode_h265::NAME,
                VideoCodec::H264 => ash::khr::video_decode_h264::NAME,
            };
            enabled_exts.push(ext.as_ptr());
        }

        let priorities = [1.0f32];
        let queue_cis = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(video_queue_family)
            .queue_priorities(&priorities)];
        let device_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_cis)
            .enabled_extension_names(&enabled_exts);
        // SAFETY: every extension in `enabled_exts` was verified present on `pdev`.
        let device = unsafe { instance.create_device(pdev, &device_ci, None) }.context(
            loc!(),
            "Failed to create Vulkan Video decode logical device.",
        )?;
        // SAFETY: `video_queue_family` index 0 was requested in `queue_cis`.
        let video_queue = unsafe { device.get_device_queue(video_queue_family, 0) };
        // SAFETY: `pdev` belongs to `instance`.
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(pdev) };

        let video_queue_ext = ash::khr::video_queue::Device::new(instance, &device);
        let video_decode_ext = ash::khr::video_decode_queue::Device::new(instance, &device);
        let external_memory_fd_ext = ash::khr::external_memory_fd::Device::new(instance, &device);
        let drm_modifier_ext = ash::ext::image_drm_format_modifier::Device::new(instance, &device);

        let external_queue_family = if has_foreign {
            vk::QUEUE_FAMILY_FOREIGN_EXT
        } else {
            vk::QUEUE_FAMILY_EXTERNAL
        };

        info!(
            device = %device_name,
            codecs = ?codecs.iter().map(|c| c.codec.as_str()).collect::<Vec<_>>(),
            "Initialized Vulkan Video hardware decode context."
        );

        Ok(Some(Self {
            device_name,
            codecs,
            video_queue_family,
            video_queue,
            external_queue_family,
            memory_properties,
            video_queue_ext,
            video_decode_ext,
            external_memory_fd_ext,
            drm_modifier_ext,
            device,
            instance: instance.clone(),
            _entry: entry.clone(),
        }))
    }

    #[inline]
    pub fn supported_codecs(&self) -> Vec<VideoCodec> {
        self.codecs.iter().map(|c| c.codec).collect()
    }

    #[inline]
    pub(crate) fn caps_for(&self, codec: VideoCodec) -> Option<&VideoDecodeCodecCaps> {
        self.codecs.iter().find(|c| c.codec == codec)
    }

    #[inline]
    fn memory_types(&self) -> &[vk::MemoryType] {
        &self.memory_properties.memory_types[..self.memory_properties.memory_type_count as usize]
    }

    fn find_memory_type(&self, type_bits: u32, required: vk::MemoryPropertyFlags) -> Option<u32> {
        for (idx, mem_type) in self.memory_types().iter().enumerate() {
            if (type_bits & (1u32 << idx)) != 0 && mem_type.property_flags.contains(required) {
                return Some(idx as u32);
            }
        }
        None
    }

    /// Test-only probe that loads `libvulkan.so.1`, inspects available devices
    /// (including Mesa Lavapipe CPU devices), and exercises DRM modifier
    /// querying without requiring hardware video silicon.
    #[cfg(all(test, not(miri)))]
    pub(crate) fn probe_runtime_for_test() -> Option<(String, bool, usize)> {
        // SAFETY: dynamic `dlopen` of `libvulkan.so.1`.
        let entry = unsafe { ash::Entry::load() }.ok()?;
        let app_name = CString::new("wprsc-test").ok()?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: valid `InstanceCreateInfo`.
        let instance = unsafe { entry.create_instance(&inst_ci, None) }.ok()?;
        let res = (|| {
            // SAFETY: `instance` is live.
            let pdevs = unsafe { instance.enumerate_physical_devices() }.ok()?;
            let &pdev = pdevs.first()?;
            // SAFETY: `pdev` belongs to `instance`.
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            let name = cstr_from_fixed_buf(&props.device_name);
            let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
            let mods =
                query_exportable_nv12_modifiers(&instance, pdev, vk::ImageUsageFlags::TRANSFER_DST);
            Some((name, is_cpu, mods.len()))
        })();
        // SAFETY: destroys temporary test instance.
        unsafe { instance.destroy_instance(None) };
        res
    }
}

struct ExportedNv12Slot {
    slot_id: u64,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    modifier: u64,
    plane_layouts: Vec<(u32, u32)>,
    exported_fd: Option<OwnedFd>,
    sent_to_host: bool,
    layout: vk::ImageLayout,
    in_use_by_compositor: Arc<AtomicBool>,
}

impl ExportedNv12Slot {
    fn create(
        ctx: &VulkanVideoDecodeContext,
        coded_width: u32,
        coded_height: u32,
        usage: vk::ImageUsageFlags,
        profile_info: &vk::VideoProfileInfoKHR<'_>,
        modifiers: &[(u64, u32)],
    ) -> Result<Self> {
        let raw_mods: Vec<u64> = modifiers.iter().map(|&(m, _)| m).collect();
        let profiles = [*profile_info];
        let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut mod_list =
            vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&raw_mods);
        let img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .extent(vk::Extent3D {
                width: coded_width,
                height: coded_height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut profile_list)
            .push_next(&mut ext_img_info)
            .push_next(&mut mod_list);
        // SAFETY: all chained structs remain live across `create_image`.
        let image = unsafe { ctx.device.create_image(&img_ci, None) }
            .context(loc!(), "Failed to create exportable NV12 decode VkImage.")?;

        // SAFETY: `image` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let mem_idx = ctx
            .find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| {
                ctx.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::empty())
            })
            .context(
                loc!(),
                "No compatible memory type for exportable NV12 decode image.",
            )?;

        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_idx)
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated);
        // SAFETY: `mem_idx` satisfies `reqs`; chained structs remain live.
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: cleans up unbound `image`.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(anyhow!("Failed to allocate exportable NV12 memory: {err}"));
            },
        };
        // SAFETY: `memory` satisfies `reqs` for `image`.
        if let Err(err) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
            // SAFETY: cleans up `image` and `memory`.
            unsafe {
                ctx.device.destroy_image(image, None);
                ctx.device.free_memory(memory, None);
            }
            return Err(anyhow!("Failed to bind exportable NV12 memory: {err}"));
        }

        let mut mod_props = vk::ImageDrmFormatModifierPropertiesEXT::default();
        // SAFETY: `image` was created with `DRM_FORMAT_MODIFIER_EXT` and bound.
        if let Err(err) = unsafe {
            ctx.drm_modifier_ext
                .get_image_drm_format_modifier_properties(image, &mut mod_props)
        } {
            // SAFETY: cleans up `image` and `memory`.
            unsafe {
                ctx.device.destroy_image(image, None);
                ctx.device.free_memory(memory, None);
            }
            return Err(anyhow!("Failed to query NV12 DRM modifier: {err}"));
        }
        let modifier = mod_props.drm_format_modifier;
        let plane_count = modifiers
            .iter()
            .find_map(|&(m, pc)| (m == modifier).then_some(pc))
            .unwrap_or(2)
            .clamp(1, 4) as usize;

        const MEMORY_PLANE_ASPECTS: [vk::ImageAspectFlags; 4] = [
            vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
            vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
            vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
            vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
        ];
        let mut plane_layouts = Vec::with_capacity(plane_count);
        for &aspect in &MEMORY_PLANE_ASPECTS[..plane_count] {
            let sub = vk::ImageSubresource {
                aspect_mask: aspect,
                mip_level: 0,
                array_layer: 0,
            };
            // SAFETY: `image` is bound with `DRM_FORMAT_MODIFIER_EXT` and `aspect` < `plane_count`.
            let layout = unsafe { ctx.device.get_image_subresource_layout(image, sub) };
            let (Ok(offset), Ok(stride)) = (
                u32::try_from(layout.offset),
                u32::try_from(layout.row_pitch),
            ) else {
                // SAFETY: cleans up `image` and `memory` on layout overflow.
                unsafe {
                    ctx.device.destroy_image(image, None);
                    ctx.device.free_memory(memory, None);
                }
                bail!("NV12 dmabuf plane offset or stride exceeds u32.");
            };
            plane_layouts.push((offset, stride));
        }

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        // SAFETY: `memory` was allocated with `ExportMemoryAllocateInfo(DMA_BUF_EXT)`.
        let raw_fd = match unsafe { ctx.external_memory_fd_ext.get_memory_fd(&fd_info) } {
            Ok(fd) if fd >= 0 => fd,
            Ok(bad) => {
                // SAFETY: cleans up `image` and `memory`.
                unsafe {
                    ctx.device.destroy_image(image, None);
                    ctx.device.free_memory(memory, None);
                }
                bail!("vkGetMemoryFdKHR returned invalid fd {bad}.");
            },
            Err(err) => {
                // SAFETY: cleans up `image` and `memory`.
                unsafe {
                    ctx.device.destroy_image(image, None);
                    ctx.device.free_memory(memory, None);
                }
                return Err(anyhow!("Failed exporting NV12 dmabuf fd: {err}"));
            },
        };
        // SAFETY: `vkGetMemoryFdKHR` returned a newly owned valid Linux file descriptor.
        let exported_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound and format matches.
        let view = match unsafe { ctx.device.create_image_view(&view_ci, None) } {
            Ok(v) => v,
            Err(err) => {
                drop(exported_fd);
                // SAFETY: cleans up `image` and `memory`.
                unsafe {
                    ctx.device.destroy_image(image, None);
                    ctx.device.free_memory(memory, None);
                }
                return Err(anyhow!("Failed to create NV12 decode VkImageView: {err}"));
            },
        };

        Ok(Self {
            slot_id: NEXT_DECODE_SLOT_ID.fetch_add(1, Ordering::Relaxed),
            image,
            memory,
            view,
            modifier,
            plane_layouts,
            exported_fd: Some(exported_fd),
            sent_to_host: false,
            layout: vk::ImageLayout::UNDEFINED,
            in_use_by_compositor: Arc::new(AtomicBool::new(false)),
        })
    }

    fn export_planes_if_first(
        &mut self,
        coded_width: u32,
        coded_height: u32,
    ) -> Result<Option<ExportedDmabufPlanes>> {
        if self.sent_to_host {
            return Ok(None);
        }
        let base_fd = self
            .exported_fd
            .as_ref()
            .context(loc!(), "Exported NV12 dmabuf fd missing.")?;
        let mut planes = Vec::with_capacity(self.plane_layouts.len());
        for &(offset, stride) in &self.plane_layouts {
            let dup = base_fd
                .try_clone()
                .context(loc!(), "Failed duplicating NV12 dmabuf plane fd.")?;
            planes.push(ExportedDmabufPlane {
                fd: dup,
                offset,
                stride,
            });
        }
        self.sent_to_host = true;
        Ok(Some(ExportedDmabufPlanes {
            width: coded_width,
            height: coded_height,
            fourcc: DRM_FORMAT_NV12,
            modifier: self.modifier,
            planes,
        }))
    }

    fn destroy(&mut self, device: &ash::Device) {
        self.exported_fd = None;
        // SAFETY: caller already waited for device idle before destroying slot handles.
        unsafe {
            if self.view != vk::ImageView::null() {
                device.destroy_image_view(self.view, None);
                self.view = vk::ImageView::null();
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
                self.image = vk::Image::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
                self.memory = vk::DeviceMemory::null();
            }
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct VideoDecoderSessionKey {
    pub(crate) codec: VideoCodec,
    pub(crate) encoded_width: u32,
    pub(crate) encoded_height: u32,
}

/// Per-surface hardware Vulkan Video decode session producing zero-copy
/// exported NV12 `dmabuf` frames.
pub(crate) struct VulkanVideoDecoderSession {
    pub(crate) session_id: u64,
    pub(crate) key: VideoDecoderSessionKey,
    pub(crate) last_dst_rect: TileRect,
    coded_width: u32,
    coded_height: u32,
    coincide_only: bool,
    min_bitstream_offset_align: u64,
    min_bitstream_size_align: u64,
    video_session: vk::VideoSessionKHR,
    session_memories: Vec<vk::DeviceMemory>,
    session_parameters: vk::VideoSessionParametersKHR,
    dpb_image: vk::Image,
    dpb_memory: vk::DeviceMemory,
    dpb_view: vk::ImageView,
    dpb_initialized: bool,
    output_slots: Vec<ExportedNv12Slot>,
    output_cursor: usize,
    bitstream_buffer: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_mapped: *mut u8,
    bitstream_size: usize,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    decode_fence: vk::Fence,
    av1_ctx: Av1ParseContext,
    av1_dpb: Av1DpbSlotTracker,
    h264_ctx: H264ParseContext,
    h264_dpb: H26xDpbSlotTracker,
    h265_ctx: H265ParseContext,
    h265_dpb: H26xDpbSlotTracker,
    pub(crate) poisoned: bool,
    destroyed: bool,
}

impl VulkanVideoDecoderSession {
    pub(crate) fn new(
        ctx: &VulkanVideoDecodeContext,
        key: VideoDecoderSessionKey,
        last_dst_rect: TileRect,
    ) -> Result<Self> {
        let caps = ctx.caps_for(key.codec).with_context(loc!(), || {
            format!("Vulkan Video decode codec {:?} is unavailable.", key.codec)
        })?;
        let (coded_width, coded_height) =
            align_decode_coded_extent(key.encoded_width, key.encoded_height, caps)?;
        let dpb_slots = caps.max_dpb_slots.clamp(2, MAX_VIDEO_DPB_SLOTS as u32);
        let active_refs = caps.max_active_reference_pictures.min(dpb_slots - 1).max(1);

        let usage_info = vk::VideoDecodeUsageInfoKHR::default()
            .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::STREAMING);
        let mut av1_profile = vk::VideoDecodeAV1ProfileInfoKHR::default()
            .std_profile(native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN)
            .film_grain_support(false);
        av1_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();
        let mut h264_profile = vk::VideoDecodeH264ProfileInfoKHR::default()
            .std_profile_idc(native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN)
            .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
        h264_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();
        let mut h265_profile = vk::VideoDecodeH265ProfileInfoKHR::default()
            .std_profile_idc(native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN);
        h265_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();

        let mut profile_info = vk::VideoProfileInfoKHR::default()
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
            .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);
        match key.codec {
            VideoCodec::Av1 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_AV1;
                profile_info.p_next = ptr::from_ref(&av1_profile).cast::<c_void>();
            },
            VideoCodec::H264 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_H264;
                profile_info.p_next = ptr::from_ref(&h264_profile).cast::<c_void>();
            },
            VideoCodec::H265 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_H265;
                profile_info.p_next = ptr::from_ref(&h265_profile).cast::<c_void>();
            },
        }

        let session_ci = vk::VideoSessionCreateInfoKHR::default()
            .queue_family_index(ctx.video_queue_family)
            .video_profile(&profile_info)
            .picture_format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .max_coded_extent(vk::Extent2D {
                width: coded_width,
                height: coded_height,
            })
            .reference_picture_format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .max_dpb_slots(dpb_slots)
            .max_active_reference_pictures(active_refs)
            .std_header_version(&caps.std_header_version);

        let mut video_session = vk::VideoSessionKHR::null();
        // SAFETY: `session_ci` and chained profile structs live across the call.
        let res = unsafe {
            (ctx.video_queue_ext.fp().create_video_session_khr)(
                ctx.device.handle(),
                &session_ci,
                ptr::null(),
                &mut video_session,
            )
        };
        if res != vk::Result::SUCCESS {
            bail!(
                "vkCreateVideoSessionKHR (decode {:?}) failed: {res:?}.",
                key.codec
            );
        }

        let mut session = Self {
            session_id: NEXT_DECODE_SESSION_ID.fetch_add(1, Ordering::Relaxed),
            key,
            last_dst_rect,
            coded_width,
            coded_height,
            coincide_only: caps.coincide_only,
            min_bitstream_offset_align: caps.min_bitstream_buffer_offset_alignment,
            min_bitstream_size_align: caps.min_bitstream_buffer_size_alignment,
            video_session,
            session_memories: Vec::new(),
            session_parameters: vk::VideoSessionParametersKHR::null(),
            dpb_image: vk::Image::null(),
            dpb_memory: vk::DeviceMemory::null(),
            dpb_view: vk::ImageView::null(),
            dpb_initialized: false,
            output_slots: Vec::new(),
            output_cursor: 0,
            bitstream_buffer: vk::Buffer::null(),
            bitstream_memory: vk::DeviceMemory::null(),
            bitstream_mapped: ptr::null_mut(),
            bitstream_size: 0,
            cmd_pool: vk::CommandPool::null(),
            cmd_buf: vk::CommandBuffer::null(),
            decode_fence: vk::Fence::null(),
            av1_ctx: Av1ParseContext::default(),
            av1_dpb: Av1DpbSlotTracker::new(dpb_slots as usize),
            h264_ctx: H264ParseContext::default(),
            h264_dpb: H26xDpbSlotTracker::new(dpb_slots as usize),
            h265_ctx: H265ParseContext::default(),
            h265_dpb: H26xDpbSlotTracker::new(dpb_slots as usize),
            poisoned: false,
            destroyed: false,
        };

        if let Err(err) = session.init_resources(ctx, caps, &profile_info, dpb_slots) {
            session.destroy(ctx);
            return Err(err);
        }
        Ok(session)
    }

    fn init_resources(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        caps: &VideoDecodeCodecCaps,
        profile_info: &vk::VideoProfileInfoKHR<'_>,
        dpb_slots: u32,
    ) -> Result<()> {
        // 1. Bind all required `VkVideoSessionKHR` internal memory allocations.
        let mut req_count = 0u32;
        // SAFETY: `self.video_session` belongs to `ctx.device`.
        let r1 = unsafe {
            (ctx.video_queue_ext
                .fp()
                .get_video_session_memory_requirements_khr)(
                ctx.device.handle(),
                self.video_session,
                &mut req_count,
                ptr::null_mut(),
            )
        };
        if r1 != vk::Result::SUCCESS {
            bail!("vkGetVideoSessionMemoryRequirementsKHR (count) failed: {r1:?}.");
        }
        if req_count > 0 {
            let mut reqs =
                vec![vk::VideoSessionMemoryRequirementsKHR::default(); req_count as usize];
            // SAFETY: `reqs` has `req_count` default-initialized elements.
            let r2 = unsafe {
                (ctx.video_queue_ext
                    .fp()
                    .get_video_session_memory_requirements_khr)(
                    ctx.device.handle(),
                    self.video_session,
                    &mut req_count,
                    reqs.as_mut_ptr(),
                )
            };
            if r2 != vk::Result::SUCCESS {
                bail!("vkGetVideoSessionMemoryRequirementsKHR failed: {r2:?}.");
            }
            let mut binds = Vec::with_capacity(req_count as usize);
            for req in &reqs[..req_count as usize] {
                let mem_idx = ctx
                    .find_memory_type(
                        req.memory_requirements.memory_type_bits,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )
                    .or_else(|| {
                        ctx.find_memory_type(
                            req.memory_requirements.memory_type_bits,
                            vk::MemoryPropertyFlags::empty(),
                        )
                    })
                    .context(
                        loc!(),
                        "No compatible memory type for video decode session.",
                    )?;
                let ai = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.memory_requirements.size)
                    .memory_type_index(mem_idx);
                // SAFETY: `mem_idx` satisfies `req.memory_requirements`.
                let mem = unsafe { ctx.device.allocate_memory(&ai, None) }
                    .context(loc!(), "Failed to allocate video decode session memory.")?;
                self.session_memories.push(mem);
                binds.push(
                    vk::BindVideoSessionMemoryInfoKHR::default()
                        .memory_bind_index(req.memory_bind_index)
                        .memory(mem)
                        .memory_offset(0)
                        .memory_size(req.memory_requirements.size),
                );
            }
            // SAFETY: all memory allocations in `binds` remain live for the session lifetime.
            let r3 = unsafe {
                (ctx.video_queue_ext.fp().bind_video_session_memory_khr)(
                    ctx.device.handle(),
                    self.video_session,
                    binds.len() as u32,
                    binds.as_ptr(),
                )
            };
            if r3 != vk::Result::SUCCESS {
                bail!("vkBindVideoSessionMemoryKHR failed: {r3:?}.");
            }
        }

        // 2. Allocate dedicated DPB 2D-array image when driver supports distinct
        //    output vs DPB; otherwise expand exported output ring to cover DPB + output.
        let profiles = [*profile_info];
        let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        if !self.coincide_only {
            let dpb_ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
                .extent(vk::Extent3D {
                    width: self.coded_width,
                    height: self.coded_height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(dpb_slots)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut profile_list);
            // SAFETY: `dpb_ci` and `profile_list` stay live across `create_image`.
            self.dpb_image = unsafe { ctx.device.create_image(&dpb_ci, None) }
                .context(loc!(), "Failed to create Vulkan Video decode DPB image.")?;
            // SAFETY: `self.dpb_image` belongs to `ctx.device`.
            let reqs = unsafe { ctx.device.get_image_memory_requirements(self.dpb_image) };
            let mem_idx = ctx
                .find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| {
                    ctx.find_memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::empty())
                })
                .context(loc!(), "No compatible memory type for video decode DPB.")?;
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_idx);
            // SAFETY: `mem_idx` satisfies `reqs`.
            self.dpb_memory = unsafe { ctx.device.allocate_memory(&ai, None) }
                .context(loc!(), "Failed to allocate video decode DPB memory.")?;
            // SAFETY: `self.dpb_memory` satisfies `reqs`.
            unsafe {
                ctx.device
                    .bind_image_memory(self.dpb_image, self.dpb_memory, 0)
            }
            .context(loc!(), "Failed to bind video decode DPB memory.")?;
            let view_ci = vk::ImageViewCreateInfo::default()
                .image(self.dpb_image)
                .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: dpb_slots,
                });
            // SAFETY: `self.dpb_image` is bound.
            self.dpb_view = unsafe { ctx.device.create_image_view(&view_ci, None) }
                .context(loc!(), "Failed to create video decode DPB view.")?;
        }

        // 3. Allocate exported NV12 `dmabuf` output swapchain ring.
        // In `coincide_only` mode every output slot IS a DPB slot, so
        // `slot_count` must equal `dpb_slots` (never exceeding `max_dpb_slots`).
        let slot_count = if self.coincide_only {
            dpb_slots as usize
        } else {
            HW_VIDEO_OUTPUT_RING_SLOTS
        };
        let out_usage = if self.coincide_only {
            vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR | vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
        } else {
            vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
        };
        for _ in 0..slot_count {
            self.output_slots.push(ExportedNv12Slot::create(
                ctx,
                self.coded_width,
                self.coded_height,
                out_usage,
                profile_info,
                &caps.nv12_modifiers,
            )?);
        }

        // 4. Allocate host-visible bitstream upload buffer.
        self.ensure_bitstream_buffer(ctx, profile_info, MIN_BITSTREAM_BUFFER_BYTES as usize)?;

        // 5. Command pool, command buffer, and fence.
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(ctx.video_queue_family);
        // SAFETY: `ctx.video_queue_family` is a valid queue family on `ctx.device`.
        self.cmd_pool = unsafe { ctx.device.create_command_pool(&pool_ci, None) }
            .context(loc!(), "Failed to create video decode command pool.")?;
        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `self.cmd_pool` belongs to `ctx.device`.
        self.cmd_buf = unsafe { ctx.device.allocate_command_buffers(&cb_alloc) }
            .context(loc!(), "Failed to allocate video decode command buffer.")?[0];
        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: `ctx.device` is live.
        self.decode_fence = unsafe { ctx.device.create_fence(&fence_ci, None) }
            .context(loc!(), "Failed to create video decode fence.")?;
        Ok(())
    }

    fn ensure_bitstream_buffer(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        profile_info: &vk::VideoProfileInfoKHR<'_>,
        min_bytes: usize,
    ) -> Result<()> {
        let aligned = round_up_u64(
            (min_bytes as u64).max(MIN_BITSTREAM_BUFFER_BYTES),
            self.min_bitstream_size_align
                .max(self.min_bitstream_offset_align),
        );
        if self.bitstream_size >= aligned as usize && !self.bitstream_mapped.is_null() {
            return Ok(());
        }
        // Tear down old bitstream buffer (decode fence already idle before resize).
        // SAFETY: no command buffer using `self.bitstream_buffer` is in flight.
        unsafe {
            if !self.bitstream_mapped.is_null() && self.bitstream_memory != vk::DeviceMemory::null()
            {
                ctx.device.unmap_memory(self.bitstream_memory);
                self.bitstream_mapped = ptr::null_mut();
            }
            if self.bitstream_buffer != vk::Buffer::null() {
                ctx.device.destroy_buffer(self.bitstream_buffer, None);
                self.bitstream_buffer = vk::Buffer::null();
            }
            if self.bitstream_memory != vk::DeviceMemory::null() {
                ctx.device.free_memory(self.bitstream_memory, None);
                self.bitstream_memory = vk::DeviceMemory::null();
            }
        }
        self.bitstream_size = 0;

        let profiles = [*profile_info];
        let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        let buf_ci = vk::BufferCreateInfo::default()
            .size(aligned)
            .usage(vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut profile_list);
        // SAFETY: `buf_ci` and `profile_list` stay live across `create_buffer`.
        self.bitstream_buffer = unsafe { ctx.device.create_buffer(&buf_ci, None) }
            .context(loc!(), "Failed to create video decode bitstream buffer.")?;
        // SAFETY: `self.bitstream_buffer` belongs to `ctx.device`.
        let reqs = unsafe {
            ctx.device
                .get_buffer_memory_requirements(self.bitstream_buffer)
        };
        let mem_idx = ctx
            .find_memory_type(
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .context(
                loc!(),
                "No host-coherent memory type for video decode bitstream buffer.",
            )?;
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_idx);
        // SAFETY: `mem_idx` satisfies `reqs`.
        self.bitstream_memory = unsafe { ctx.device.allocate_memory(&ai, None) }
            .context(loc!(), "Failed to allocate video decode bitstream memory.")?;
        // SAFETY: `self.bitstream_memory` satisfies `reqs`.
        unsafe {
            ctx.device
                .bind_buffer_memory(self.bitstream_buffer, self.bitstream_memory, 0)
        }
        .context(loc!(), "Failed to bind video decode bitstream buffer.")?;
        // SAFETY: `self.bitstream_memory` is `HOST_VISIBLE | HOST_COHERENT` and unmapped.
        let mapped = unsafe {
            ctx.device.map_memory(
                self.bitstream_memory,
                0,
                aligned,
                vk::MemoryMapFlags::empty(),
            )
        }
        .context(loc!(), "Failed to map video decode bitstream buffer.")?;
        if mapped.is_null() {
            bail!("Vulkan map_memory returned a null pointer for video decode bitstream buffer.");
        }
        self.bitstream_mapped = mapped.cast::<u8>();
        self.bitstream_size = aligned as usize;
        Ok(())
    }

    fn destroy_session_parameters(&mut self, ctx: &VulkanVideoDecodeContext) {
        if self.session_parameters != vk::VideoSessionParametersKHR::null() {
            // SAFETY: caller ensures no command buffer referencing `session_parameters` is pending.
            unsafe {
                (ctx.video_queue_ext
                    .fp()
                    .destroy_video_session_parameters_khr)(
                    ctx.device.handle(),
                    self.session_parameters,
                    ptr::null(),
                );
            }
            self.session_parameters = vk::VideoSessionParametersKHR::null();
        }
    }

    fn rebuild_av1_session_parameters(&mut self, ctx: &VulkanVideoDecodeContext) -> Result<()> {
        let std_seq = self
            .av1_ctx
            .seq_header
            .as_ref()
            .context(
                loc!(),
                "AV1 sequence header missing when building session parameters.",
            )?
            .as_std_sequence_header();
        self.destroy_session_parameters(ctx);
        let mut av1_params = vk::VideoDecodeAV1SessionParametersCreateInfoKHR::default()
            .std_sequence_header(&std_seq);
        let params_ci = vk::VideoSessionParametersCreateInfoKHR::default()
            .video_session(self.video_session)
            .push_next(&mut av1_params);
        let mut params = vk::VideoSessionParametersKHR::null();
        // SAFETY: `std_seq`, `av1_params`, and `params_ci` remain live across the call.
        let res = unsafe {
            (ctx.video_queue_ext.fp().create_video_session_parameters_khr)(
                ctx.device.handle(),
                &params_ci,
                ptr::null(),
                &mut params,
            )
        };
        if res != vk::Result::SUCCESS {
            bail!("vkCreateVideoSessionParametersKHR (AV1 decode) failed: {res:?}.");
        }
        self.session_parameters = params;
        Ok(())
    }

    fn rebuild_h264_session_parameters(&mut self, ctx: &VulkanVideoDecodeContext) -> Result<()> {
        let sps_arr = [self
            .h264_ctx
            .sps
            .as_ref()
            .context(
                loc!(),
                "H.264 SPS missing when building decode session parameters.",
            )?
            .as_std_sps()];
        let pps_arr = [self
            .h264_ctx
            .pps
            .as_ref()
            .context(
                loc!(),
                "H.264 PPS missing when building decode session parameters.",
            )?
            .pps];
        self.destroy_session_parameters(ctx);
        let add_info = vk::VideoDecodeH264SessionParametersAddInfoKHR::default()
            .std_sp_ss(&sps_arr)
            .std_pp_ss(&pps_arr);
        let mut h264_params = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default()
            .max_std_sps_count(1)
            .max_std_pps_count(1)
            .parameters_add_info(&add_info);
        let params_ci = vk::VideoSessionParametersCreateInfoKHR::default()
            .video_session(self.video_session)
            .push_next(&mut h264_params);
        let mut params = vk::VideoSessionParametersKHR::null();
        // SAFETY: all referenced SPS/PPS structs stay live across the call.
        let res = unsafe {
            (ctx.video_queue_ext.fp().create_video_session_parameters_khr)(
                ctx.device.handle(),
                &params_ci,
                ptr::null(),
                &mut params,
            )
        };
        if res != vk::Result::SUCCESS {
            bail!("vkCreateVideoSessionParametersKHR (H.264 decode) failed: {res:?}.");
        }
        self.session_parameters = params;
        Ok(())
    }

    fn rebuild_h265_session_parameters(&mut self, ctx: &VulkanVideoDecodeContext) -> Result<()> {
        let vps_arr = [self
            .h265_ctx
            .vps
            .as_ref()
            .context(
                loc!(),
                "H.265 VPS missing when building decode session parameters.",
            )?
            .as_std_vps()];
        let sps_arr = [self
            .h265_ctx
            .sps
            .as_ref()
            .context(
                loc!(),
                "H.265 SPS missing when building decode session parameters.",
            )?
            .as_std_sps()];
        let pps_arr = [self
            .h265_ctx
            .pps
            .as_ref()
            .context(
                loc!(),
                "H.265 PPS missing when building decode session parameters.",
            )?
            .pps];
        self.destroy_session_parameters(ctx);
        let add_info = vk::VideoDecodeH265SessionParametersAddInfoKHR::default()
            .std_vp_ss(&vps_arr)
            .std_sp_ss(&sps_arr)
            .std_pp_ss(&pps_arr);
        let mut h265_params = vk::VideoDecodeH265SessionParametersCreateInfoKHR::default()
            .max_std_vps_count(1)
            .max_std_sps_count(1)
            .max_std_pps_count(1)
            .parameters_add_info(&add_info);
        let params_ci = vk::VideoSessionParametersCreateInfoKHR::default()
            .video_session(self.video_session)
            .push_next(&mut h265_params);
        let mut params = vk::VideoSessionParametersKHR::null();
        // SAFETY: all referenced VPS/SPS/PPS structs stay live across the call.
        let res = unsafe {
            (ctx.video_queue_ext.fp().create_video_session_parameters_khr)(
                ctx.device.handle(),
                &params_ci,
                ptr::null(),
                &mut params,
            )
        };
        if res != vk::Result::SUCCESS {
            bail!("vkCreateVideoSessionParametersKHR (H.265 decode) failed: {res:?}.");
        }
        self.session_parameters = params;
        Ok(())
    }

    /// Decodes `frame` directly on the GPU into an exported NV12 `dmabuf` slot.
    pub(crate) fn decode_frame(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        frame: &VideoFrame,
    ) -> Result<HwDecodedVideoFrame> {
        if self.poisoned {
            bail!("Vulkan Video decode session is poisoned after prior device/fence error.");
        }
        if frame.codec != self.key.codec {
            bail!(
                "Codec mismatch on Vulkan Video decode session ({:?} != {:?}).",
                frame.codec,
                self.key.codec
            );
        }
        self.last_dst_rect = frame.dst_rect();

        let usage_info = vk::VideoDecodeUsageInfoKHR::default()
            .video_usage_hints(vk::VideoDecodeUsageFlagsKHR::STREAMING);
        let mut av1_profile = vk::VideoDecodeAV1ProfileInfoKHR::default()
            .std_profile(native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN)
            .film_grain_support(false);
        av1_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();
        let mut h264_profile = vk::VideoDecodeH264ProfileInfoKHR::default()
            .std_profile_idc(native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN)
            .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
        h264_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();
        let mut h265_profile = vk::VideoDecodeH265ProfileInfoKHR::default()
            .std_profile_idc(native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN);
        h265_profile.p_next = ptr::from_ref(&usage_info).cast::<c_void>();
        let mut profile_info = vk::VideoProfileInfoKHR::default()
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
            .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);
        match frame.codec {
            VideoCodec::Av1 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_AV1;
                profile_info.p_next = ptr::from_ref(&av1_profile).cast::<c_void>();
            },
            VideoCodec::H264 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_H264;
                profile_info.p_next = ptr::from_ref(&h264_profile).cast::<c_void>();
            },
            VideoCodec::H265 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::DECODE_H265;
                profile_info.p_next = ptr::from_ref(&h265_profile).cast::<c_void>();
            },
        }

        self.ensure_bitstream_buffer(ctx, &profile_info, frame.payload.len())?;
        let padded_range = round_up_u64(frame.payload.len() as u64, self.min_bitstream_size_align);
        if padded_range as usize > self.bitstream_size {
            bail!("Aligned decode bitstream size exceeds mapped buffer capacity.");
        }
        // SAFETY: `self.bitstream_mapped` is valid for `self.bitstream_size` bytes and idle.
        unsafe {
            let dst = slice::from_raw_parts_mut(self.bitstream_mapped, padded_range as usize);
            dst[..frame.payload.len()].copy_from_slice(&frame.payload);
            dst[frame.payload.len()..].fill(0);
        }

        let out_slot_idx = match frame.codec {
            VideoCodec::Av1 => {
                let parsed = parse_av1_access_unit(&frame.payload, &self.av1_ctx)?;
                let seq_changed = parsed.new_seq_header.as_ref().is_some_and(|s| {
                    self.av1_ctx
                        .seq_header
                        .as_ref()
                        .is_none_or(|prev| prev.raw_bytes != s.raw_bytes)
                });
                if let Some(seq) = parsed.new_seq_header.clone() {
                    self.av1_ctx.seq_header = Some(seq);
                }
                if seq_changed || self.session_parameters == vk::VideoSessionParametersKHR::null() {
                    self.rebuild_av1_session_parameters(ctx)?;
                }
                self.submit_av1_decode(ctx, &parsed, padded_range)?
            },
            VideoCodec::H264 => {
                let parsed = parse_h264_access_unit(&frame.payload, &self.h264_ctx)?;
                let params_changed = parsed.new_sps.as_ref().is_some_and(|s| {
                    self.h264_ctx
                        .sps
                        .as_ref()
                        .is_none_or(|prev| prev.raw_bytes != s.raw_bytes)
                }) || parsed.new_pps.as_ref().is_some_and(|p| {
                    self.h264_ctx
                        .pps
                        .as_ref()
                        .is_none_or(|prev| prev.raw_bytes != p.raw_bytes)
                });
                if let Some(sps) = parsed.new_sps.clone() {
                    self.h264_ctx.sps = Some(sps);
                }
                if let Some(pps) = parsed.new_pps.clone() {
                    self.h264_ctx.pps = Some(pps);
                }
                if params_changed
                    || self.session_parameters == vk::VideoSessionParametersKHR::null()
                {
                    self.rebuild_h264_session_parameters(ctx)?;
                }
                self.submit_h264_decode(ctx, &parsed, padded_range)?
            },
            VideoCodec::H265 => {
                let parsed = parse_h265_access_unit(&frame.payload, &self.h265_ctx)?;
                let params_changed = parsed.new_vps.as_ref().is_some_and(|v| {
                    self.h265_ctx
                        .vps
                        .as_ref()
                        .is_none_or(|prev| prev.raw_bytes != v.raw_bytes)
                }) || parsed.new_sps.as_ref().is_some_and(|s| {
                    self.h265_ctx
                        .sps
                        .as_ref()
                        .is_none_or(|prev| prev.raw_bytes != s.raw_bytes)
                }) || parsed.new_pps.as_ref().is_some_and(|p| {
                    self.h265_ctx
                        .pps
                        .as_ref()
                        .is_none_or(|prev| prev.raw_bytes != p.raw_bytes)
                });
                if let Some(vps) = parsed.new_vps.clone() {
                    self.h265_ctx.vps = Some(vps);
                }
                if let Some(sps) = parsed.new_sps.clone() {
                    self.h265_ctx.sps = Some(sps);
                }
                if let Some(pps) = parsed.new_pps.clone() {
                    self.h265_ctx.pps = Some(pps);
                }
                if params_changed
                    || self.session_parameters == vk::VideoSessionParametersKHR::null()
                {
                    self.rebuild_h265_session_parameters(ctx)?;
                }
                self.submit_h265_decode(ctx, &parsed, padded_range)?
            },
        };

        let num_slots = self.output_slots.len();
        let slot = &mut self.output_slots[out_slot_idx];
        let export_planes = slot.export_planes_if_first(self.coded_width, self.coded_height)?;
        slot.in_use_by_compositor.store(true, Ordering::Release);
        let slot_id = slot.slot_id;
        let in_use = Arc::clone(&slot.in_use_by_compositor);
        self.output_cursor = (out_slot_idx + 1) % num_slots;

        Ok(HwDecodedVideoFrame {
            session_id: self.session_id,
            slot_id,
            export_planes,
            in_use_by_compositor: Arc::clone(&in_use),
            slot_lease: HwVideoSlotLease::new(in_use),
            coded_width: self.coded_width,
            coded_height: self.coded_height,
            encoded_width: frame.encoded_width,
            encoded_height: frame.encoded_height,
            dst_rect: frame.dst_rect(),
            metadata: frame.metadata,
        })
    }

    fn pick_output_slot(&self, pinned_dpb: &[usize]) -> Result<usize> {
        let flags: Vec<Arc<AtomicBool>> = self
            .output_slots
            .iter()
            .map(|s| Arc::clone(&s.in_use_by_compositor))
            .collect();
        select_free_output_slot(&flags, pinned_dpb, self.output_cursor).context(
            loc!(),
            "All exported NV12 hardware decode swapchain slots are currently held by host compositor.",
        )
    }

    fn begin_decode_cb(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        out_slot_idx: usize,
        coincide_ref_slots: &[usize],
    ) -> Result<()> {
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `self.decode_fence` and `self.cmd_buf` are idle between synchronous submits.
        unsafe {
            ctx.device
                .reset_fences(&[self.decode_fence])
                .context(loc!(), "Failed to reset video decode fence.")?;
            ctx.device
                .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .context(loc!(), "Failed to reset video decode command buffer.")?;
            ctx.device
                .begin_command_buffer(self.cmd_buf, &begin_ci)
                .context(loc!(), "Failed to begin video decode command buffer.")?;
        }

        let mut barriers = Vec::with_capacity(2 + coincide_ref_slots.len());
        if !self.coincide_only && !self.dpb_initialized {
            barriers.push(
                vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::VIDEO_DECODE_DPB_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.dpb_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: vk::REMAINING_ARRAY_LAYERS,
                    }),
            );
        }
        if self.coincide_only {
            for &ref_idx in coincide_ref_slots {
                if ref_idx == out_slot_idx {
                    continue;
                }
                let ref_slot = &self.output_slots[ref_idx];
                if ref_slot.layout == vk::ImageLayout::VIDEO_DECODE_DPB_KHR {
                    continue;
                }
                let (src_qf, dst_qf) = if ref_slot.layout == vk::ImageLayout::GENERAL {
                    (ctx.external_queue_family, ctx.video_queue_family)
                } else {
                    (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
                };
                barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                        .old_layout(ref_slot.layout)
                        .new_layout(vk::ImageLayout::VIDEO_DECODE_DPB_KHR)
                        .src_queue_family_index(src_qf)
                        .dst_queue_family_index(dst_qf)
                        .image(ref_slot.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                );
            }
        }
        let target_layout = if self.coincide_only {
            vk::ImageLayout::VIDEO_DECODE_DPB_KHR
        } else {
            vk::ImageLayout::VIDEO_DECODE_DST_KHR
        };
        let slot = &self.output_slots[out_slot_idx];
        let (src_qf, dst_qf) = if slot.layout == vk::ImageLayout::GENERAL {
            (ctx.external_queue_family, ctx.video_queue_family)
        } else {
            (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
        };
        barriers.push(
            vk::ImageMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)
                .old_layout(slot.layout)
                .new_layout(target_layout)
                .src_queue_family_index(src_qf)
                .dst_queue_family_index(dst_qf)
                .image(slot.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
        );
        // SAFETY: `self.cmd_buf` is recording.
        unsafe {
            ctx.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
        Ok(())
    }

    fn finish_and_submit_decode_cb(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        out_slot_idx: usize,
        coincide_ref_slots: &[usize],
    ) -> Result<()> {
        let old_layout = if self.coincide_only {
            vk::ImageLayout::VIDEO_DECODE_DPB_KHR
        } else {
            vk::ImageLayout::VIDEO_DECODE_DST_KHR
        };
        let mut release_barriers = Vec::with_capacity(1 + coincide_ref_slots.len());
        release_barriers.push(
            vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::empty())
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(ctx.video_queue_family)
                .dst_queue_family_index(ctx.external_queue_family)
                .image(self.output_slots[out_slot_idx].image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
        );
        if self.coincide_only {
            for &ref_idx in coincide_ref_slots {
                if ref_idx == out_slot_idx {
                    continue;
                }
                release_barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_READ)
                        .dst_access_mask(vk::AccessFlags::empty())
                        .old_layout(vk::ImageLayout::VIDEO_DECODE_DPB_KHR)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(ctx.video_queue_family)
                        .dst_queue_family_index(ctx.external_queue_family)
                        .image(self.output_slots[ref_idx].image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                );
            }
        }
        // SAFETY: `self.cmd_buf` is recording; transitions exported image to `GENERAL`
        // and releases queue-family ownership to the external host compositor.
        unsafe {
            ctx.device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &release_barriers,
            );
            ctx.device
                .end_command_buffer(self.cmd_buf)
                .context(loc!(), "Failed to end video decode command buffer.")?;
        }
        let cbs = [self.cmd_buf];
        let submits = [vk::SubmitInfo::default().command_buffers(&cbs)];
        // SAFETY: `self.cmd_buf` is executable and `self.decode_fence` is unsignaled.
        if let Err(err) = unsafe {
            ctx.device
                .queue_submit(ctx.video_queue, &submits, self.decode_fence)
        } {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            return Err(anyhow!(
                "Failed to submit Vulkan Video decode command buffer: {err}"
            ));
        }
        // SAFETY: `self.decode_fence` was submitted on `ctx.video_queue`.
        if let Err(err) = unsafe {
            ctx.device
                .wait_for_fences(&[self.decode_fence], true, VIDEO_DECODE_FENCE_TIMEOUT_NS)
        } {
            self.poisoned = true;
            return Err(anyhow!(
                "Timed out or failed waiting for Vulkan Video decode fence: {err}"
            ));
        }
        self.dpb_initialized = true;
        self.output_slots[out_slot_idx].layout = vk::ImageLayout::GENERAL;
        if self.coincide_only {
            for &ref_idx in coincide_ref_slots {
                self.output_slots[ref_idx].layout = vk::ImageLayout::GENERAL;
            }
        }
        Ok(())
    }

    fn dpb_picture_resource(&self, slot: usize) -> vk::VideoPictureResourceInfoKHR<'static> {
        let coded_extent = vk::Extent2D {
            width: self.coded_width,
            height: self.coded_height,
        };
        if self.coincide_only {
            vk::VideoPictureResourceInfoKHR::default()
                .coded_offset(vk::Offset2D { x: 0, y: 0 })
                .coded_extent(coded_extent)
                .base_array_layer(0)
                .image_view_binding(self.output_slots[slot].view)
        } else {
            vk::VideoPictureResourceInfoKHR::default()
                .coded_offset(vk::Offset2D { x: 0, y: 0 })
                .coded_extent(coded_extent)
                .base_array_layer(slot as u32)
                .image_view_binding(self.dpb_view)
        }
    }

    fn submit_av1_decode(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        parsed: &ParsedAv1Frame,
        bitstream_range: u64,
    ) -> Result<usize> {
        let is_intra = parsed.frame_type
            == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
            || parsed.frame_type
                == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;
        let is_reference = parsed.refresh_frame_flags != 0;
        let ref_name_slots = self
            .av1_dpb
            .reference_name_slot_indices(is_intra, &parsed.ref_frame_idx);
        let mut used_ref_slots = Vec::new();
        if !is_intra {
            for &s in &ref_name_slots {
                if s >= 0 {
                    let idx = s as usize;
                    if !used_ref_slots.contains(&idx) {
                        used_ref_slots.push(idx);
                    }
                }
            }
        }
        let active_phys = self.av1_dpb.active_physical_slots();
        let setup_slot = if self.coincide_only {
            self.pick_output_slot(if parsed.is_keyframe {
                &[]
            } else {
                &active_phys
            })?
        } else {
            self.av1_dpb
                .pick_setup_slot(parsed.refresh_frame_flags, parsed.is_keyframe)
        };
        let out_slot_idx = if self.coincide_only {
            setup_slot
        } else {
            self.pick_output_slot(&[])?
        };
        let coincide_refs: Vec<usize> = if self.coincide_only {
            used_ref_slots
                .iter()
                .copied()
                .filter(|&s| s != setup_slot)
                .collect()
        } else {
            Vec::new()
        };
        self.begin_decode_cb(ctx, out_slot_idx, &coincide_refs)?;

        let dst_pic = vk::VideoPictureResourceInfoKHR::default()
            .coded_offset(vk::Offset2D { x: 0, y: 0 })
            .coded_extent(vk::Extent2D {
                width: self.coded_width,
                height: self.coded_height,
            })
            .base_array_layer(0)
            .image_view_binding(self.output_slots[out_slot_idx].view);
        let setup_pic = self.dpb_picture_resource(setup_slot);

        let mut setup_ref_flags = native::StdVideoDecodeAV1ReferenceInfoFlags::zero();
        setup_ref_flags
            .set_disable_frame_end_update_cdf(u32::from(parsed.disable_frame_end_update_cdf));
        setup_ref_flags.set_segmentation_enabled(u32::from(parsed.segmentation_enabled));
        let setup_std_ref = native::StdVideoDecodeAV1ReferenceInfo {
            flags: setup_ref_flags,
            frame_type: parsed.frame_type as u8,
            RefFrameSignBias: 0,
            OrderHint: parsed.order_hint,
            SavedOrderHints: parsed.ref_order_hint,
        };
        let mut setup_dpb_ext =
            vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(&setup_std_ref);
        let setup_slot_info = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(if is_reference { setup_slot as i32 } else { -1 })
            .picture_resource(&setup_pic)
            .push_next(&mut setup_dpb_ext);

        let mut ref_pics = Vec::with_capacity(used_ref_slots.len());
        let mut ref_std_infos = Vec::with_capacity(used_ref_slots.len());
        for &slot_idx in &used_ref_slots {
            if slot_idx == setup_slot {
                continue;
            }
            if let Some(meta) = self.av1_dpb.physical_meta(slot_idx) {
                let mut rf = native::StdVideoDecodeAV1ReferenceInfoFlags::zero();
                rf.set_disable_frame_end_update_cdf(u32::from(meta.disable_frame_end_update_cdf));
                rf.set_segmentation_enabled(u32::from(meta.segmentation_enabled));
                ref_pics.push((slot_idx, self.dpb_picture_resource(slot_idx)));
                ref_std_infos.push(native::StdVideoDecodeAV1ReferenceInfo {
                    flags: rf,
                    frame_type: meta.frame_type,
                    RefFrameSignBias: 0,
                    OrderHint: meta.order_hint,
                    SavedOrderHints: meta.saved_order_hints,
                });
            }
        }
        let mut ref_dpb_exts: Vec<vk::VideoDecodeAV1DpbSlotInfoKHR<'_>> = ref_std_infos
            .iter()
            .map(|info| vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(info))
            .collect();
        let mut ref_slots_begin = Vec::with_capacity(ref_pics.len() + 1);
        let mut ref_slots_decode = Vec::with_capacity(ref_pics.len());
        for ((slot_idx, pic), dpb_ext) in ref_pics.iter().zip(ref_dpb_exts.iter_mut()) {
            let slot_idx = *slot_idx;
            ref_slots_begin.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot_idx as i32)
                    .picture_resource(pic),
            );
            ref_slots_decode.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot_idx as i32)
                    .picture_resource(pic)
                    .push_next(dpb_ext),
            );
        }
        if is_reference || self.coincide_only {
            // Unactivated setup slot in begin scope (`slot_index = -1` per Vulkan Video spec).
            ref_slots_begin.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(-1)
                    .picture_resource(&setup_pic),
            );
        }

        let tile_info = parsed.build_std_tile_info();
        let std_pic = parsed.build_std_picture_info(&tile_info);
        let mut av1_pic = vk::VideoDecodeAV1PictureInfoKHR::default()
            .std_picture_info(&std_pic)
            .reference_name_slot_indices(ref_name_slots)
            .frame_header_offset(parsed.frame_header_offset)
            .tile_offsets(&parsed.tile_offsets)
            .tile_sizes(&parsed.tile_sizes);

        let begin_coding = vk::VideoBeginCodingInfoKHR::default()
            .video_session(self.video_session)
            .video_session_parameters(self.session_parameters)
            .reference_slots(&ref_slots_begin);
        let mut decode_info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.bitstream_buffer)
            .src_buffer_offset(0)
            .src_buffer_range(bitstream_range)
            .dst_picture_resource(dst_pic)
            .reference_slots(&ref_slots_decode)
            .push_next(&mut av1_pic);
        if is_reference || self.coincide_only {
            decode_info = decode_info.setup_reference_slot(&setup_slot_info);
        }
        let end_coding = vk::VideoEndCodingInfoKHR::default();

        // SAFETY: all chained AV1 structs, slice/tile tables, and DPB slot descriptors stay live.
        unsafe {
            (ctx.video_queue_ext.fp().cmd_begin_video_coding_khr)(self.cmd_buf, &begin_coding);
            if self.av1_dpb.needs_session_reset() {
                let ctrl = vk::VideoCodingControlInfoKHR::default()
                    .flags(vk::VideoCodingControlFlagsKHR::RESET);
                (ctx.video_queue_ext.fp().cmd_control_video_coding_khr)(self.cmd_buf, &ctrl);
            }
            (ctx.video_decode_ext.fp().cmd_decode_video_khr)(self.cmd_buf, &decode_info);
            (ctx.video_queue_ext.fp().cmd_end_video_coding_khr)(self.cmd_buf, &end_coding);
        }

        self.finish_and_submit_decode_cb(ctx, out_slot_idx, &coincide_refs)?;

        self.av1_ctx.commit_frame(parsed);
        self.av1_dpb.commit(
            setup_slot,
            parsed.refresh_frame_flags,
            Av1PhysicalSlotInfo {
                frame_type: parsed.frame_type as u8,
                order_hint: parsed.order_hint,
                saved_order_hints: parsed.ref_order_hint,
                disable_frame_end_update_cdf: parsed.disable_frame_end_update_cdf,
                segmentation_enabled: parsed.segmentation_enabled,
            },
        );
        Ok(out_slot_idx)
    }

    fn submit_h264_decode(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        parsed: &ParsedH264Frame,
        bitstream_range: u64,
    ) -> Result<usize> {
        let active = self.h264_dpb.active_slots();
        let active_indices: Vec<usize> = active.iter().map(|&(i, _)| i).collect();
        let setup_slot = if self.coincide_only {
            self.pick_output_slot(if parsed.is_idr { &[] } else { &active_indices })?
        } else {
            self.h264_dpb.pick_setup_slot(parsed.is_idr)
        };
        let out_slot_idx = if self.coincide_only {
            setup_slot
        } else {
            self.pick_output_slot(&[])?
        };
        let coincide_refs: Vec<usize> = if self.coincide_only && !parsed.is_idr {
            active_indices
                .iter()
                .copied()
                .filter(|&s| s != setup_slot)
                .collect()
        } else {
            Vec::new()
        };
        self.begin_decode_cb(ctx, out_slot_idx, &coincide_refs)?;

        let dst_pic = vk::VideoPictureResourceInfoKHR::default()
            .coded_offset(vk::Offset2D { x: 0, y: 0 })
            .coded_extent(vk::Extent2D {
                width: self.coded_width,
                height: self.coded_height,
            })
            .base_array_layer(0)
            .image_view_binding(self.output_slots[out_slot_idx].view);
        let setup_pic = self.dpb_picture_resource(setup_slot);

        let mut setup_ref_flags = native::StdVideoDecodeH264ReferenceInfoFlags::zero();
        setup_ref_flags.set_top_field_flag(1);
        setup_ref_flags.set_bottom_field_flag(1);
        let setup_std_ref = native::StdVideoDecodeH264ReferenceInfo {
            flags: setup_ref_flags,
            FrameNum: parsed.frame_num,
            reserved: 0,
            PicOrderCnt: [parsed.poc, parsed.poc],
        };
        let mut setup_dpb_ext =
            vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(&setup_std_ref);
        let setup_slot_info = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(if parsed.is_reference {
                setup_slot as i32
            } else {
                -1
            })
            .picture_resource(&setup_pic)
            .push_next(&mut setup_dpb_ext);

        let mut ref_pics = Vec::new();
        let mut ref_std_infos = Vec::new();
        if !parsed.is_idr {
            for &(slot_idx, info) in &active {
                if slot_idx == setup_slot {
                    continue;
                }
                let mut rf = native::StdVideoDecodeH264ReferenceInfoFlags::zero();
                rf.set_top_field_flag(1);
                rf.set_bottom_field_flag(1);
                ref_pics.push((slot_idx, self.dpb_picture_resource(slot_idx)));
                ref_std_infos.push(native::StdVideoDecodeH264ReferenceInfo {
                    flags: rf,
                    FrameNum: info.frame_num,
                    reserved: 0,
                    PicOrderCnt: [info.poc, info.poc],
                });
            }
        }
        let mut ref_dpb_exts: Vec<vk::VideoDecodeH264DpbSlotInfoKHR<'_>> = ref_std_infos
            .iter()
            .map(|info| vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(info))
            .collect();
        let mut ref_slots_begin = Vec::with_capacity(ref_pics.len() + 1);
        let mut ref_slots_decode = Vec::with_capacity(ref_pics.len());
        for ((slot_idx, pic), dpb_ext) in ref_pics.iter().zip(ref_dpb_exts.iter_mut()) {
            let slot_idx = *slot_idx;
            ref_slots_begin.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot_idx as i32)
                    .picture_resource(pic),
            );
            ref_slots_decode.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot_idx as i32)
                    .picture_resource(pic)
                    .push_next(dpb_ext),
            );
        }
        if parsed.is_reference || self.coincide_only {
            ref_slots_begin.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(-1)
                    .picture_resource(&setup_pic),
            );
        }

        let mut h264_pic = vk::VideoDecodeH264PictureInfoKHR::default()
            .std_picture_info(&parsed.std_pic_info)
            .slice_offsets(&parsed.slice_offsets);
        let begin_coding = vk::VideoBeginCodingInfoKHR::default()
            .video_session(self.video_session)
            .video_session_parameters(self.session_parameters)
            .reference_slots(&ref_slots_begin);
        let mut decode_info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.bitstream_buffer)
            .src_buffer_offset(0)
            .src_buffer_range(bitstream_range)
            .dst_picture_resource(dst_pic)
            .reference_slots(&ref_slots_decode)
            .push_next(&mut h264_pic);
        if parsed.is_reference || self.coincide_only {
            decode_info = decode_info.setup_reference_slot(&setup_slot_info);
        }
        let end_coding = vk::VideoEndCodingInfoKHR::default();

        // SAFETY: all chained H.264 structs and slice offset slices stay live.
        unsafe {
            (ctx.video_queue_ext.fp().cmd_begin_video_coding_khr)(self.cmd_buf, &begin_coding);
            if self.h264_dpb.needs_session_reset() {
                let ctrl = vk::VideoCodingControlInfoKHR::default()
                    .flags(vk::VideoCodingControlFlagsKHR::RESET);
                (ctx.video_queue_ext.fp().cmd_control_video_coding_khr)(self.cmd_buf, &ctrl);
            }
            (ctx.video_decode_ext.fp().cmd_decode_video_khr)(self.cmd_buf, &decode_info);
            (ctx.video_queue_ext.fp().cmd_end_video_coding_khr)(self.cmd_buf, &end_coding);
        }

        self.finish_and_submit_decode_cb(ctx, out_slot_idx, &coincide_refs)?;
        self.h264_dpb.commit(
            setup_slot,
            parsed.is_idr,
            parsed.is_reference,
            H26xPhysicalSlotInfo {
                frame_num: parsed.frame_num,
                poc: parsed.poc,
            },
        );
        Ok(out_slot_idx)
    }

    fn submit_h265_decode(
        &mut self,
        ctx: &VulkanVideoDecodeContext,
        parsed: &ParsedH265Frame,
        bitstream_range: u64,
    ) -> Result<usize> {
        let active = self.h265_dpb.active_slots();
        let active_indices: Vec<usize> = active.iter().map(|&(i, _)| i).collect();
        let setup_slot = if self.coincide_only {
            self.pick_output_slot(if parsed.is_idr { &[] } else { &active_indices })?
        } else {
            self.h265_dpb.pick_setup_slot(parsed.is_idr)
        };
        let out_slot_idx = if self.coincide_only {
            setup_slot
        } else {
            self.pick_output_slot(&[])?
        };
        let coincide_refs: Vec<usize> = if self.coincide_only && !parsed.is_idr {
            active_indices
                .iter()
                .copied()
                .filter(|&s| s != setup_slot)
                .collect()
        } else {
            Vec::new()
        };
        self.begin_decode_cb(ctx, out_slot_idx, &coincide_refs)?;

        let dst_pic = vk::VideoPictureResourceInfoKHR::default()
            .coded_offset(vk::Offset2D { x: 0, y: 0 })
            .coded_extent(vk::Extent2D {
                width: self.coded_width,
                height: self.coded_height,
            })
            .base_array_layer(0)
            .image_view_binding(self.output_slots[out_slot_idx].view);
        let setup_pic = self.dpb_picture_resource(setup_slot);

        let setup_std_ref = native::StdVideoDecodeH265ReferenceInfo {
            flags: native::StdVideoDecodeH265ReferenceInfoFlags::zero(),
            PicOrderCntVal: parsed.poc,
        };
        let mut setup_dpb_ext =
            vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(&setup_std_ref);
        let setup_slot_info = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(if parsed.is_reference {
                setup_slot as i32
            } else {
                -1
            })
            .picture_resource(&setup_pic)
            .push_next(&mut setup_dpb_ext);

        let mut std_pic = parsed.std_pic_info;
        let mut ref_pics = Vec::new();
        let mut ref_std_infos = Vec::new();
        if !parsed.is_idr {
            let active_refs: Vec<(usize, H26xPhysicalSlotInfo)> = active
                .iter()
                .copied()
                .filter(|&(slot_idx, _)| slot_idx != setup_slot)
                .collect();
            populate_h265_ref_pic_sets(parsed.poc, &active_refs, &mut std_pic);
            for &(slot_idx, info) in &active_refs {
                ref_pics.push((slot_idx, self.dpb_picture_resource(slot_idx)));
                ref_std_infos.push(native::StdVideoDecodeH265ReferenceInfo {
                    flags: native::StdVideoDecodeH265ReferenceInfoFlags::zero(),
                    PicOrderCntVal: info.poc,
                });
            }
        }
        let mut ref_dpb_exts: Vec<vk::VideoDecodeH265DpbSlotInfoKHR<'_>> = ref_std_infos
            .iter()
            .map(|info| vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(info))
            .collect();
        let mut ref_slots_begin = Vec::with_capacity(ref_pics.len() + 1);
        let mut ref_slots_decode = Vec::with_capacity(ref_pics.len());
        for ((slot_idx, pic), dpb_ext) in ref_pics.iter().zip(ref_dpb_exts.iter_mut()) {
            let slot_idx = *slot_idx;
            ref_slots_begin.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot_idx as i32)
                    .picture_resource(pic),
            );
            ref_slots_decode.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot_idx as i32)
                    .picture_resource(pic)
                    .push_next(dpb_ext),
            );
        }
        if parsed.is_reference || self.coincide_only {
            ref_slots_begin.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(-1)
                    .picture_resource(&setup_pic),
            );
        }

        let mut h265_pic = vk::VideoDecodeH265PictureInfoKHR::default()
            .std_picture_info(&std_pic)
            .slice_segment_offsets(&parsed.slice_segment_offsets);
        let begin_coding = vk::VideoBeginCodingInfoKHR::default()
            .video_session(self.video_session)
            .video_session_parameters(self.session_parameters)
            .reference_slots(&ref_slots_begin);
        let mut decode_info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.bitstream_buffer)
            .src_buffer_offset(0)
            .src_buffer_range(bitstream_range)
            .dst_picture_resource(dst_pic)
            .reference_slots(&ref_slots_decode)
            .push_next(&mut h265_pic);
        if parsed.is_reference || self.coincide_only {
            decode_info = decode_info.setup_reference_slot(&setup_slot_info);
        }
        let end_coding = vk::VideoEndCodingInfoKHR::default();

        // SAFETY: all chained H.265 structs and slice segment offset slices stay live.
        unsafe {
            (ctx.video_queue_ext.fp().cmd_begin_video_coding_khr)(self.cmd_buf, &begin_coding);
            if self.h265_dpb.needs_session_reset() {
                let ctrl = vk::VideoCodingControlInfoKHR::default()
                    .flags(vk::VideoCodingControlFlagsKHR::RESET);
                (ctx.video_queue_ext.fp().cmd_control_video_coding_khr)(self.cmd_buf, &ctrl);
            }
            (ctx.video_decode_ext.fp().cmd_decode_video_khr)(self.cmd_buf, &decode_info);
            (ctx.video_queue_ext.fp().cmd_end_video_coding_khr)(self.cmd_buf, &end_coding);
        }

        self.finish_and_submit_decode_cb(ctx, out_slot_idx, &coincide_refs)?;
        self.h265_dpb.commit(
            setup_slot,
            parsed.is_idr,
            parsed.is_reference,
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: parsed.poc,
            },
        );
        Ok(out_slot_idx)
    }

    /// Destroys every Vulkan handle owned by this session in reverse
    /// dependency order after waiting for device idle.
    pub(crate) fn destroy(&mut self, ctx: &VulkanVideoDecodeContext) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        // SAFETY: `device_wait_idle` ensures all decode submits completed before
        // destroying fence, command pool, buffers, images, session params, and session.
        unsafe {
            let _ = ctx.device.device_wait_idle();
            if self.decode_fence != vk::Fence::null() {
                ctx.device.destroy_fence(self.decode_fence, None);
            }
            if self.cmd_pool != vk::CommandPool::null() {
                ctx.device.destroy_command_pool(self.cmd_pool, None);
            }
            if !self.bitstream_mapped.is_null() && self.bitstream_memory != vk::DeviceMemory::null()
            {
                ctx.device.unmap_memory(self.bitstream_memory);
                self.bitstream_mapped = ptr::null_mut();
            }
            if self.bitstream_buffer != vk::Buffer::null() {
                ctx.device.destroy_buffer(self.bitstream_buffer, None);
            }
            if self.bitstream_memory != vk::DeviceMemory::null() {
                ctx.device.free_memory(self.bitstream_memory, None);
            }
            for slot in &mut self.output_slots {
                slot.destroy(&ctx.device);
            }
            self.output_slots.clear();
            if self.dpb_view != vk::ImageView::null() {
                ctx.device.destroy_image_view(self.dpb_view, None);
            }
            if self.dpb_image != vk::Image::null() {
                ctx.device.destroy_image(self.dpb_image, None);
            }
            if self.dpb_memory != vk::DeviceMemory::null() {
                ctx.device.free_memory(self.dpb_memory, None);
            }
            self.destroy_session_parameters(ctx);
            if self.video_session != vk::VideoSessionKHR::null() {
                (ctx.video_queue_ext.fp().destroy_video_session_khr)(
                    ctx.device.handle(),
                    self.video_session,
                    ptr::null(),
                );
            }
            for mem in self.session_memories.drain(..) {
                ctx.device.free_memory(mem, None);
            }
        }
        self.av1_ctx.reset();
        self.av1_dpb.reset();
        self.h264_ctx.reset();
        self.h264_dpb.reset();
        self.h265_ctx.reset();
        self.h265_dpb.reset();
    }
}

#[cfg(test)]
#[path = "vulkan_decode_tests.rs"]
mod tests;

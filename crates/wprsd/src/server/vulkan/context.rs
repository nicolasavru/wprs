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

//! Headless `ash` Vulkan 1.2+ compute and optional Vulkan Video hardware encode
//! instance/device initialization for hardware DRM render nodes (and Mesa
//! Lavapipe with Khronos validation + synchronization validation in tests).

use std::cell::Cell;
use std::collections::HashSet;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;
#[cfg(all(test, not(miri)))]
use std::ptr::NonNull;
#[cfg(all(test, not(miri)))]
use std::sync::Arc;
#[cfg(all(test, not(miri)))]
use std::sync::Mutex;

use ash::vk;
use ash::vk::Handle as _;
use nix::libc;
use nix::sys::stat;
use static_assertions::assert_impl_all;
use static_assertions::assert_not_impl_any;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::VideoCodec;

use crate::server::vulkan::abi::matches_drm_device;
use crate::server::vulkan::video_encode_av1_abi::FORMAT_FEATURE_2_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::IMAGE_USAGE_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_CAPABILITY_QUANTIZATION_DELTA_MAP_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_BASED_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_COLUMN_BASED_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_ROW_BASED_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_PER_PICTURE_PARTITION_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME;
use crate::server::vulkan::video_encode_av1_abi::VK_KHR_VIDEO_ENCODE_INTRA_REFRESH_EXTENSION_NAME;
use crate::server::vulkan::video_encode_av1_abi::VK_KHR_VIDEO_ENCODE_QUANTIZATION_MAP_EXTENSION_NAME;
use crate::server::vulkan::video_encode_av1_abi::VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_API_VERSION_1_0_0;
use crate::server::vulkan::video_encode_av1_abi::VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME;
use crate::server::vulkan::video_encode_av1_abi::VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VkPhysicalDeviceVideoEncodeAV1FeaturesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1CapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1ProfileInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1QualityLevelPropertiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1QuantizationMapCapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeH264QuantizationMapCapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeH265QuantizationMapCapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeIntraRefreshCapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeQuantizationMapCapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoFormatQuantizationMapPropertiesKHR;
use crate::video::tracker::HwVideoEncodeLimits;

/// PCI vendor ID for Intel GPUs (used to work around `drm/xe#4452` external
/// DMA-BUF compute-only queue regressions by selecting the universal
/// `GRAPHICS | COMPUTE` queue family).
pub(crate) const INTEL_VENDOR_ID: u32 = 0x8086;

const REQUIRED_HARDWARE_EXTENSIONS: &[&CStr] = &[
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::image_drm_format_modifier::NAME,
    ash::khr::external_semaphore_fd::NAME,
    ash::ext::physical_device_drm::NAME,
];

/// Minimum coded width and height (`128 px`) clamped onto hardware H.264
/// limits to avoid NVENC/VCN small-surface macroblock rejection (`W7`).
pub(crate) const H264_HW_MIN_CODED_DIM: u32 = 128;

/// Probed `VK_KHR_video_encode_quantization_map` delta-QP map capabilities for
/// a single codec.
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) struct QuantizationDeltaMapCaps {
    pub(crate) texel_size: vk::Extent2D,
    pub(crate) max_extent: vk::Extent2D,
    pub(crate) min_delta: i32,
    pub(crate) max_delta: i32,
}

impl std::fmt::Debug for QuantizationDeltaMapCaps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantizationDeltaMapCaps")
            .field(
                "texel_size",
                &(self.texel_size.width, self.texel_size.height),
            )
            .field(
                "max_extent",
                &(self.max_extent.width, self.max_extent.height),
            )
            .field("min_delta", &self.min_delta)
            .field("max_delta", &self.max_delta)
            .finish()
    }
}

/// Probed `VK_KHR_video_encode_intra_refresh` capabilities for a single codec.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct IntraRefreshCaps {
    pub(crate) mode: vk::Flags,
    pub(crate) max_cycle_duration: u32,
    pub(crate) max_active_reference_pictures: u32,
}

/// Probed hardware Vulkan Video encode capabilities for a single codec.
#[derive(Clone)]
pub(crate) struct VideoEncodeCodecCaps {
    pub(crate) codec: VideoCodec,
    pub(crate) tuning_mode: vk::VideoEncodeTuningModeKHR,
    pub(crate) min_coded_extent: vk::Extent2D,
    pub(crate) max_coded_extent: vk::Extent2D,
    pub(crate) picture_access_granularity: vk::Extent2D,
    pub(crate) min_bitstream_buffer_offset_alignment: vk::DeviceSize,
    pub(crate) min_bitstream_buffer_size_alignment: vk::DeviceSize,
    pub(crate) max_dpb_slots: u32,
    pub(crate) max_active_reference_pictures: u32,
    pub(crate) rate_control_modes: vk::VideoEncodeRateControlModeFlagsKHR,
    pub(crate) max_quality_levels: u32,
    pub(crate) selected_quality_level: u32,
    pub(crate) preferred_constant_qp: Option<i32>,
    pub(crate) preferred_constant_qindex: Option<u32>,
    pub(crate) nv12_supports_storage: bool,
    pub(crate) std_header_version: vk::ExtensionProperties,
    pub(crate) av1_max_level: vk::native::StdVideoAV1Level,
    pub(crate) av1_max_tiles: vk::Extent2D,
    pub(crate) av1_min_tile_size: vk::Extent2D,
    pub(crate) av1_max_tile_size: vk::Extent2D,
    pub(crate) av1_min_qindex: u32,
    pub(crate) av1_max_qindex: u32,
    pub(crate) av1_requires_gop_remaining_frames: bool,
    pub(crate) h264_profile_idc: vk::native::StdVideoH264ProfileIdc,
    pub(crate) h264_max_level: vk::native::StdVideoH264LevelIdc,
    pub(crate) h264_min_qp: i32,
    pub(crate) h264_max_qp: i32,
    pub(crate) h264_requires_gop_remaining_frames: bool,
    pub(crate) h264_std_syntax_flags: vk::VideoEncodeH264StdFlagsKHR,
    pub(crate) h265_max_level: vk::native::StdVideoH265LevelIdc,
    pub(crate) h265_min_qp: i32,
    pub(crate) h265_max_qp: i32,
    pub(crate) h265_max_tiles: vk::Extent2D,
    pub(crate) h265_requires_gop_remaining_frames: bool,
    pub(crate) h265_std_syntax_flags: vk::VideoEncodeH265StdFlagsKHR,
    pub(crate) intra_refresh: Option<IntraRefreshCaps>,
    pub(crate) quantization_delta_map: Option<QuantizationDeltaMapCaps>,
}

impl std::fmt::Debug for VideoEncodeCodecCaps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoEncodeCodecCaps")
            .field("codec", &self.codec)
            .field("tuning_mode", &self.tuning_mode.as_raw())
            .field(
                "min_coded_extent",
                &(self.min_coded_extent.width, self.min_coded_extent.height),
            )
            .field(
                "max_coded_extent",
                &(self.max_coded_extent.width, self.max_coded_extent.height),
            )
            .field(
                "picture_access_granularity",
                &(
                    self.picture_access_granularity.width,
                    self.picture_access_granularity.height,
                ),
            )
            .field("max_dpb_slots", &self.max_dpb_slots)
            .field(
                "max_active_reference_pictures",
                &self.max_active_reference_pictures,
            )
            .field("rate_control_modes", &self.rate_control_modes.as_raw())
            .field("max_quality_levels", &self.max_quality_levels)
            .field("selected_quality_level", &self.selected_quality_level)
            .field("nv12_supports_storage", &self.nv12_supports_storage)
            .field("intra_refresh", &self.intra_refresh)
            .field("quantization_delta_map", &self.quantization_delta_map)
            .finish()
    }
}

impl VideoEncodeCodecCaps {
    /// Converts these GPU codec capabilities into [`HwVideoEncodeLimits`] for
    /// [`crate::video::tracker::VideoModeTracker`], clamping H.264 minimum
    /// coded dimensions to `>= 128 px` to avoid small-surface HW rejections.
    #[inline]
    pub(crate) fn tracker_limits(&self) -> HwVideoEncodeLimits {
        let (min_w, min_h) = if self.codec == VideoCodec::H264 {
            (
                self.min_coded_extent.width.max(H264_HW_MIN_CODED_DIM),
                self.min_coded_extent.height.max(H264_HW_MIN_CODED_DIM),
            )
        } else {
            (self.min_coded_extent.width, self.min_coded_extent.height)
        };
        HwVideoEncodeLimits {
            min_coded_width: min_w,
            min_coded_height: min_h,
            max_coded_width: self.max_coded_extent.width,
            max_coded_height: self.max_coded_extent.height,
        }
    }
}

/// Optional Vulkan Video hardware encode state attached to the shared
/// [`VulkanComputeContext`] `VkDevice`.
pub(crate) struct VideoEncodeContext {
    pub(crate) video_queue_family: u32,
    pub(crate) video_queue: vk::Queue,
    pub(crate) video_queue_ext: ash::khr::video_queue::Device,
    pub(crate) video_encode_ext: ash::khr::video_encode_queue::Device,
    pub(crate) codecs: Vec<VideoEncodeCodecCaps>,
    pub(crate) advertised_codecs: Vec<VideoCodec>,
    pub(crate) high_priority_video_queue: bool,
}

impl VideoEncodeContext {
    #[inline]
    pub(crate) fn caps_for(&self, codec: VideoCodec) -> Option<&VideoEncodeCodecCaps> {
        self.codecs.iter().find(|caps| caps.codec == codec)
    }
}

struct ProbedVideoEncode {
    video_queue_family: u32,
    enable_sync2: bool,
    enable_av1_feature: bool,
    enable_intra_refresh_feature: bool,
    enable_quantization_map_feature: bool,
    request_video_high_priority: bool,
    extra_extensions: Vec<&'static CStr>,
    codecs: Vec<VideoEncodeCodecCaps>,
}

/// Selects a valid Vulkan Video encode quality level in
/// `0..max_quality_levels`: `0` for lowest-latency speed mode, or the midpoint
/// `(max_quality_levels - 1) / 2` when balanced quality is requested.
#[inline]
pub(crate) const fn select_quality_level(max_quality_levels: u32, balanced: bool) -> u32 {
    if max_quality_levels <= 1 || !balanced {
        0
    } else {
        (max_quality_levels - 1) / 2
    }
}

/// Picks the best supported `VK_KHR_video_encode_intra_refresh` mode bit.
#[inline]
pub(crate) const fn select_intra_refresh_mode(supported_modes: vk::Flags) -> vk::Flags {
    if (supported_modes & VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_ROW_BASED_BIT_KHR) != 0 {
        VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_ROW_BASED_BIT_KHR
    } else if (supported_modes & VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_COLUMN_BASED_BIT_KHR) != 0 {
        VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_COLUMN_BASED_BIT_KHR
    } else if (supported_modes & VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_BASED_BIT_KHR) != 0 {
        VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_BASED_BIT_KHR
    } else if (supported_modes & VIDEO_ENCODE_INTRA_REFRESH_MODE_PER_PICTURE_PARTITION_BIT_KHR) != 0
    {
        VIDEO_ENCODE_INTRA_REFRESH_MODE_PER_PICTURE_PARTITION_BIT_KHR
    } else {
        VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR
    }
}

/// Validates whether a quantization-map texel block size is compatible with
/// `bgra_to_nv12.comp`'s single-workgroup (`32x32` luma) shared-memory reducer.
#[inline]
pub(crate) const fn is_supported_qp_texel_size(texel: vk::Extent2D) -> bool {
    texel.width >= 8
        && texel.width <= 32
        && texel.width.is_power_of_two()
        && texel.height >= 8
        && texel.height <= 32
        && texel.height.is_power_of_two()
}

fn cstr_from_vk_name(raw: &[libc::c_char]) -> String {
    let nul_pos = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    let bytes: Vec<u8> = raw[..nul_pos].iter().map(|&c| c.to_ne_bytes()[0]).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Selects the preferred compute queue family from `families` for `vendor_id`.
///
/// On Intel GPUs (`vendor_id == 0x8086`), prefers the universal
/// `GRAPHICS | COMPUTE` queue family to avoid Intel Xe compute-only external
/// DMA-BUF regressions (`drm/xe#4452`), falling back to compute-only if no
/// graphics+compute family exists. On all other vendors, prefers a dedicated
/// async compute-only family (`COMPUTE && !GRAPHICS`), falling back to
/// `GRAPHICS | COMPUTE`.
pub(crate) fn select_compute_queue_family(
    families: &[vk::QueueFamilyProperties],
    vendor_id: u32,
) -> Option<u32> {
    let prefer_general_queue = vendor_id == INTEL_VENDOR_ID;
    let mut fallback = None;
    for (idx, family) in families.iter().enumerate() {
        if family.queue_count == 0 {
            continue;
        }
        if !family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            continue;
        }
        let has_graphics = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let is_preferred = if prefer_general_queue {
            has_graphics
        } else {
            !has_graphics
        };
        if is_preferred {
            return Some(idx as u32);
        }
        if fallback.is_none() {
            fallback = Some(idx as u32);
        }
    }
    fallback
}

/// Returns whether a hardware Vulkan driver should be skipped under the current
/// backend policy (`DriverId::MESA_VENUS` is skipped in automatic mode so
/// virtualized guests stay on the tested EGL/GLES path unless forced with
/// `--dmabuf=vulkan`).
#[inline]
pub(crate) const fn should_skip_driver(driver_id: vk::DriverId, allow_mesa_venus: bool) -> bool {
    !allow_mesa_venus && driver_id.as_raw() == vk::DriverId::MESA_VENUS.as_raw()
}

/// Returns whether `props` advertises `VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR`.
pub(crate) fn supports_high_global_priority(
    props: &vk::QueueFamilyGlobalPriorityPropertiesKHR<'_>,
) -> bool {
    let count = (props.priority_count as usize).min(props.priorities.len());
    props.priorities[..count].contains(&vk::QueueGlobalPriorityKHR::HIGH)
}

fn find_compute_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    vendor_id: u32,
) -> Option<u32> {
    // SAFETY:
    // Operation: `instance.get_physical_device_queue_family_properties(physical_device)`.
    // Contract from Vulkan `vkGetPhysicalDeviceQueueFamilyProperties`:
    // `physical_device` must be a valid handle enumerated from `instance`.
    // Evidence: `physical_device` was enumerated from this live `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    select_compute_queue_family(&families, vendor_id)
}

fn find_video_encode_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<u32> {
    // SAFETY: `physical_device` was enumerated from `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    for (idx, family) in families.iter().enumerate() {
        if family.queue_count > 0
            && family
                .queue_flags
                .contains(vk::QueueFlags::VIDEO_ENCODE_KHR)
        {
            return Some(idx as u32);
        }
    }
    None
}

fn query_queue_family_supports_high_priority(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
) -> bool {
    // SAFETY: `physical_device` is a valid Vulkan 1.2+ handle from `instance`.
    let count =
        unsafe { instance.get_physical_device_queue_family_properties2_len(physical_device) };
    let idx = queue_family as usize;
    if idx >= count {
        return false;
    }
    let mut prio_props = vec![vk::QueueFamilyGlobalPriorityPropertiesKHR::default(); count];
    let mut family_props2: Vec<vk::QueueFamilyProperties2<'_>> = prio_props
        .iter_mut()
        .map(|prio| vk::QueueFamilyProperties2::default().push_next(prio))
        .collect();
    // SAFETY: `physical_device` advertises `VK_KHR_global_priority` and
    // `family_props2.len() == count` matches the prior length query.
    unsafe {
        instance.get_physical_device_queue_family_properties2(physical_device, &mut family_props2);
    }
    supports_high_global_priority(&prio_props[idx])
}

fn enumerate_device_extensions(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<HashSet<CString>> {
    // SAFETY:
    // Operation: `instance.enumerate_device_extension_properties(physical_device)`.
    // Contract: `physical_device` must be a valid handle from `instance`.
    // Evidence: `physical_device` was enumerated from this live `instance`.
    let exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
        .context(loc!(), "Failed to enumerate Vulkan device extensions.")?;
    let mut set = HashSet::with_capacity(exts.len());
    for ext in exts {
        if let Ok(name) = ext.extension_name_as_c_str() {
            set.insert(name.to_owned());
        }
    }
    Ok(set)
}

fn query_nv12_format_support(
    video_queue_inst: &ash::khr::video_queue::Instance,
    physical_device: vk::PhysicalDevice,
    profile_info: &vk::VideoProfileInfoKHR<'_>,
) -> Option<bool> {
    let query_usage =
        |usage: vk::ImageUsageFlags| -> Option<Vec<vk::VideoFormatPropertiesKHR<'static>>> {
            let profiles = [*profile_info];
            let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
            let format_info = vk::PhysicalDeviceVideoFormatInfoKHR::default()
                .image_usage(usage)
                .push_next(&mut profile_list);

            let mut count = 0u32;
            // SAFETY:
            // Operation: `vkGetPhysicalDeviceVideoFormatPropertiesKHR` count query.
            // Contract: `physical_device` belongs to the instance used to load
            // `video_queue_inst`, `format_info` and its `pNext` `profile_list` stay
            // live for the call, and `p_format_properties` is NULL for count query.
            // Evidence: all stack structs remain live across this synchronous call.
            let res = unsafe {
                (video_queue_inst
                    .fp()
                    .get_physical_device_video_format_properties_khr)(
                    physical_device,
                    &format_info,
                    &mut count,
                    ptr::null_mut(),
                )
            };
            if res != vk::Result::SUCCESS || count == 0 {
                return None;
            }
            let mut props = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
            // SAFETY: `props` has `count` initialized `VkVideoFormatPropertiesKHR`
            // elements (`sType` set by `Default`, `pNext = NULL`).
            let res = unsafe {
                (video_queue_inst
                    .fp()
                    .get_physical_device_video_format_properties_khr)(
                    physical_device,
                    &format_info,
                    &mut count,
                    props.as_mut_ptr(),
                )
            };
            if res != vk::Result::SUCCESS {
                return None;
            }
            props.truncate(count as usize);
            Some(props)
        };

    let src_formats = query_usage(vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR)?;
    let dpb_formats = query_usage(vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR)?;

    let src_nv12 = src_formats
        .iter()
        .find(|fmt| fmt.format == vk::Format::G8_B8R8_2PLANE_420_UNORM)?;
    dpb_formats
        .iter()
        .find(|fmt| fmt.format == vk::Format::G8_B8R8_2PLANE_420_UNORM)?;

    let direct_storage = src_nv12
        .image_usage_flags
        .contains(vk::ImageUsageFlags::STORAGE)
        && src_nv12
            .image_create_flags
            .contains(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
    let can_transfer_dst = src_nv12
        .image_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST);
    if !direct_storage && !can_transfer_dst {
        return None;
    }
    Some(direct_storage)
}

fn query_quantization_delta_map_texel_size(
    instance: &ash::Instance,
    video_queue_inst: &ash::khr::video_queue::Instance,
    physical_device: vk::PhysicalDevice,
    profile_info: &vk::VideoProfileInfoKHR<'_>,
) -> Option<vk::Extent2D> {
    let profiles = [*profile_info];
    let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
    let format_info = vk::PhysicalDeviceVideoFormatInfoKHR::default()
        .image_usage(IMAGE_USAGE_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR)
        .push_next(&mut profile_list);

    let mut count = 0u32;
    // SAFETY: `physical_device` belongs to `video_queue_inst`'s live instance,
    // `format_info` and `profile_list` stay live across the call.
    let res = unsafe {
        (video_queue_inst
            .fp()
            .get_physical_device_video_format_properties_khr)(
            physical_device,
            &format_info,
            &mut count,
            ptr::null_mut(),
        )
    };
    if res != vk::Result::SUCCESS || count == 0 {
        return None;
    }

    let mut qm_props = vec![VkVideoFormatQuantizationMapPropertiesKHR::default(); count as usize];
    let mut props = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
    for (base, qm) in props.iter_mut().zip(qm_props.iter_mut()) {
        base.p_next = (&raw mut *qm).cast::<c_void>();
    }

    // SAFETY: `props` and `qm_props` have matching length `count`, initialized
    // `sType` values, and mutable `p_next` pointers valid for the call.
    let res = unsafe {
        (video_queue_inst
            .fp()
            .get_physical_device_video_format_properties_khr)(
            physical_device,
            &format_info,
            &mut count,
            props.as_mut_ptr(),
        )
    };
    if res != vk::Result::SUCCESS {
        return None;
    }
    let valid = (count as usize).min(props.len());
    // Also verify `R8_SINT` supports optimal `STORAGE_IMAGE` + delta-map usage
    // via `vkGetPhysicalDeviceFormatProperties2` so `bgra_to_nv12.comp` can
    // write the delta-QP image directly without extra copies.
    let mut fmt_props3 = vk::FormatProperties3::default();
    let mut fmt_props2 = vk::FormatProperties2::default().push_next(&mut fmt_props3);
    // SAFETY: `physical_device` is a valid Vulkan 1.2+ handle from `instance`.
    unsafe {
        instance.get_physical_device_format_properties2(
            physical_device,
            vk::Format::R8_SINT,
            &mut fmt_props2,
        );
    }
    let optimal_storage = fmt_props2
        .format_properties
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
    let optimal_qmap = fmt_props3.optimal_tiling_features.as_raw() == 0
        || (fmt_props3.optimal_tiling_features.as_raw()
            & FORMAT_FEATURE_2_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR.as_raw())
            != 0;
    if !optimal_storage || !optimal_qmap {
        return None;
    }

    let mut best: Option<vk::Extent2D> = None;
    for idx in 0..valid {
        let fmt = &props[idx];
        let texel = qm_props[idx].quantizationMapTexelSize;
        if fmt.format != vk::Format::R8_SINT
            || !fmt.image_usage_flags.contains(vk::ImageUsageFlags::STORAGE)
            || !is_supported_qp_texel_size(texel)
        {
            continue;
        }
        // Prefer 16x16 texel granularity for sharp text/UI isolation.
        if texel.width == 16 && texel.height == 16 {
            return Some(texel);
        }
        if best.is_none() {
            best = Some(texel);
        }
    }
    best
}

fn query_quality_level_defaults(
    video_encode_inst: &ash::khr::video_encode_queue::Instance,
    physical_device: vk::PhysicalDevice,
    profile_info: &vk::VideoProfileInfoKHR<'_>,
    codec: VideoCodec,
    quality_level: u32,
) -> (Option<i32>, Option<u32>) {
    let ql_info = vk::PhysicalDeviceVideoEncodeQualityLevelInfoKHR::default()
        .video_profile(profile_info)
        .quality_level(quality_level);
    let mut av1_ql = VkVideoEncodeAV1QualityLevelPropertiesKHR::default();
    let mut h264_ql = vk::VideoEncodeH264QualityLevelPropertiesKHR::default();
    let mut h265_ql = vk::VideoEncodeH265QualityLevelPropertiesKHR::default();
    let mut ql_props = vk::VideoEncodeQualityLevelPropertiesKHR::default();
    match codec {
        VideoCodec::Av1 => {
            ql_props.p_next = (&raw mut av1_ql).cast::<c_void>();
        },
        VideoCodec::H264 => {
            ql_props.p_next = (&raw mut h264_ql).cast::<c_void>();
        },
        VideoCodec::H265 => {
            ql_props.p_next = (&raw mut h265_ql).cast::<c_void>();
        },
    }

    // SAFETY: `physical_device` belongs to `video_encode_inst`'s live instance
    // and `ql_info`, `profile_info`, `ql_props`, and the chained codec struct
    // all stay live with mutable provenance across this synchronous call.
    let res = unsafe {
        (video_encode_inst
            .fp()
            .get_physical_device_video_encode_quality_level_properties_khr)(
            physical_device,
            &ql_info,
            &mut ql_props,
        )
    };
    if res != vk::Result::SUCCESS {
        return (None, None);
    }
    match codec {
        VideoCodec::Av1 => {
            let q = av1_ql.preferredConstantQIndex.predictiveQIndex;
            (None, (q > 0).then_some(q))
        },
        VideoCodec::H264 => {
            let qp = h264_ql.preferred_constant_qp.qp_p;
            ((qp > 0).then_some(qp), None)
        },
        VideoCodec::H265 => {
            let qp = h265_ql.preferred_constant_qp.qp_p;
            ((qp > 0).then_some(qp), None)
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn probe_single_codec_caps_with_profile(
    instance: &ash::Instance,
    video_queue_inst: &ash::khr::video_queue::Instance,
    video_encode_inst: &ash::khr::video_encode_queue::Instance,
    physical_device: vk::PhysicalDevice,
    codec: VideoCodec,
    tuning_mode: vk::VideoEncodeTuningModeKHR,
    h264_profile_idc: vk::native::StdVideoH264ProfileIdc,
    has_intra_refresh: bool,
    has_quantization_map: bool,
) -> Option<VideoEncodeCodecCaps> {
    let mut usage_info = vk::VideoEncodeUsageInfoKHR::default()
        .video_usage_hints(
            vk::VideoEncodeUsageFlagsKHR::STREAMING | vk::VideoEncodeUsageFlagsKHR::CONFERENCING,
        )
        .video_content_hints(vk::VideoEncodeContentFlagsKHR::RENDERED)
        .tuning_mode(tuning_mode);

    let mut av1_profile = VkVideoEncodeAV1ProfileInfoKHR {
        stdProfile: vk::native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN,
        pNext: (&raw mut usage_info).cast::<c_void>().cast_const(),
        ..VkVideoEncodeAV1ProfileInfoKHR::default()
    };
    let mut h264_profile =
        vk::VideoEncodeH264ProfileInfoKHR::default().std_profile_idc(h264_profile_idc);
    h264_profile.p_next = (&raw mut usage_info).cast::<c_void>().cast_const();
    let mut h265_profile = vk::VideoEncodeH265ProfileInfoKHR::default()
        .std_profile_idc(vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN);
    h265_profile.p_next = (&raw mut usage_info).cast::<c_void>().cast_const();

    let mut profile_info = vk::VideoProfileInfoKHR::default()
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);

    match codec {
        VideoCodec::Av1 => {
            profile_info.video_codec_operation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
            profile_info.p_next = (&raw mut av1_profile).cast::<c_void>().cast_const();
        },
        VideoCodec::H264 => {
            profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H264;
            profile_info.p_next = (&raw mut h264_profile).cast::<c_void>().cast_const();
        },
        VideoCodec::H265 => {
            profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H265;
            profile_info.p_next = (&raw mut h265_profile).cast::<c_void>().cast_const();
        },
    }

    let mut av1_caps = VkVideoEncodeAV1CapabilitiesKHR::default();
    let mut h264_caps = vk::VideoEncodeH264CapabilitiesKHR::default();
    let mut h265_caps = vk::VideoEncodeH265CapabilitiesKHR::default();
    let mut intra_refresh_caps = VkVideoEncodeIntraRefreshCapabilitiesKHR::default();
    let mut qmap_caps = VkVideoEncodeQuantizationMapCapabilitiesKHR::default();
    let mut qmap_av1_caps = VkVideoEncodeAV1QuantizationMapCapabilitiesKHR::default();
    let mut qmap_h264_caps = VkVideoEncodeH264QuantizationMapCapabilitiesKHR::default();
    let mut qmap_h265_caps = VkVideoEncodeH265QuantizationMapCapabilitiesKHR::default();
    let mut encode_caps = vk::VideoEncodeCapabilitiesKHR::default();

    let mut tail: *mut c_void = ptr::null_mut();
    if has_quantization_map {
        match codec {
            VideoCodec::Av1 => {
                qmap_av1_caps.pNext = tail;
                tail = (&raw mut qmap_av1_caps).cast::<c_void>();
            },
            VideoCodec::H264 => {
                qmap_h264_caps.pNext = tail;
                tail = (&raw mut qmap_h264_caps).cast::<c_void>();
            },
            VideoCodec::H265 => {
                qmap_h265_caps.pNext = tail;
                tail = (&raw mut qmap_h265_caps).cast::<c_void>();
            },
        }
        qmap_caps.pNext = tail;
        tail = (&raw mut qmap_caps).cast::<c_void>();
    }
    if has_intra_refresh {
        intra_refresh_caps.pNext = tail;
        tail = (&raw mut intra_refresh_caps).cast::<c_void>();
    }
    match codec {
        VideoCodec::Av1 => {
            av1_caps.pNext = tail;
            tail = (&raw mut av1_caps).cast::<c_void>();
        },
        VideoCodec::H264 => {
            h264_caps.p_next = tail;
            tail = (&raw mut h264_caps).cast::<c_void>();
        },
        VideoCodec::H265 => {
            h265_caps.p_next = tail;
            tail = (&raw mut h265_caps).cast::<c_void>();
        },
    }
    encode_caps.p_next = tail;
    let mut base_caps = vk::VideoCapabilitiesKHR {
        p_next: (&raw mut encode_caps).cast::<c_void>(),
        ..vk::VideoCapabilitiesKHR::default()
    };

    // SAFETY:
    // Operation: `vkGetPhysicalDeviceVideoCapabilitiesKHR`.
    // Contract: `physical_device` belongs to `video_queue_inst`'s live instance,
    // and every struct in the `profile_info` and `base_caps` `pNext` chains is
    // properly initialized with matching `sType` and mutable output provenance.
    // Evidence: all chained structs live on this stack frame across the call.
    let res = unsafe {
        (video_queue_inst
            .fp()
            .get_physical_device_video_capabilities_khr)(
            physical_device,
            &profile_info,
            &mut base_caps,
        )
    };
    if res != vk::Result::SUCCESS {
        return None;
    }

    // Require at least 2 DPB slots and 1 active reference for IPPP ring encoding,
    // plus valid non-empty coded extent limits.
    if base_caps.max_dpb_slots < 2
        || base_caps.max_active_reference_pictures < 1
        || base_caps.max_coded_extent.width == 0
        || base_caps.max_coded_extent.height == 0
        || base_caps.min_coded_extent.width > base_caps.max_coded_extent.width
        || base_caps.min_coded_extent.height > base_caps.max_coded_extent.height
    {
        return None;
    }

    let nv12_supports_storage =
        query_nv12_format_support(video_queue_inst, physical_device, &profile_info)?;

    let mut gran_w = base_caps.picture_access_granularity.width.max(2);
    let mut gran_h = base_caps.picture_access_granularity.height.max(2);
    if codec == VideoCodec::Av1 {
        let std_name_ok = base_caps
            .std_header_version
            .extension_name_as_c_str()
            .is_ok_and(|name| name == VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME);
        if !std_name_ok
            || base_caps.std_header_version.spec_version
                < VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_API_VERSION_1_0_0
        {
            debug!(
                spec_version = base_caps.std_header_version.spec_version,
                "Skipping Vulkan Video AV1 encode due to incompatible std header version."
            );
            return None;
        }
        gran_w = gran_w.max(av1_caps.codedPictureAlignment.width.max(2));
        gran_h = gran_h.max(av1_caps.codedPictureAlignment.height.max(2));
    }

    let max_quality_levels = encode_caps.max_quality_levels.max(1);
    let selected_quality_level = select_quality_level(max_quality_levels, false);
    let (preferred_constant_qp, preferred_constant_qindex) = query_quality_level_defaults(
        video_encode_inst,
        physical_device,
        &profile_info,
        codec,
        selected_quality_level,
    );

    let intra_refresh = if has_intra_refresh {
        let mode = select_intra_refresh_mode(intra_refresh_caps.intraRefreshModes);
        (mode != VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR
            && intra_refresh_caps.maxIntraRefreshCycleDuration >= 2)
            .then_some(IntraRefreshCaps {
                mode,
                max_cycle_duration: intra_refresh_caps.maxIntraRefreshCycleDuration,
                max_active_reference_pictures: intra_refresh_caps
                    .maxIntraRefreshActiveReferencePictures,
            })
    } else {
        None
    };

    let quantization_delta_map = if has_quantization_map
        && (encode_caps.flags.as_raw()
            & VIDEO_ENCODE_CAPABILITY_QUANTIZATION_DELTA_MAP_BIT_KHR.as_raw())
            != 0
        && qmap_caps.maxQuantizationMapExtent.width > 0
        && qmap_caps.maxQuantizationMapExtent.height > 0
    {
        let (min_delta, max_delta) = match codec {
            VideoCodec::Av1 => (qmap_av1_caps.minQIndexDelta, qmap_av1_caps.maxQIndexDelta),
            VideoCodec::H264 => (qmap_h264_caps.minQpDelta, qmap_h264_caps.maxQpDelta),
            VideoCodec::H265 => (qmap_h265_caps.minQpDelta, qmap_h265_caps.maxQpDelta),
        };
        if min_delta < 0 && min_delta <= max_delta {
            query_quantization_delta_map_texel_size(
                instance,
                video_queue_inst,
                physical_device,
                &profile_info,
            )
            .map(|texel_size| QuantizationDeltaMapCaps {
                texel_size,
                max_extent: qmap_caps.maxQuantizationMapExtent,
                min_delta,
                max_delta,
            })
        } else {
            None
        }
    } else {
        None
    };

    Some(VideoEncodeCodecCaps {
        codec,
        tuning_mode,
        min_coded_extent: base_caps.min_coded_extent,
        max_coded_extent: base_caps.max_coded_extent,
        picture_access_granularity: vk::Extent2D {
            width: gran_w,
            height: gran_h,
        },
        min_bitstream_buffer_offset_alignment: base_caps
            .min_bitstream_buffer_offset_alignment
            .max(1),
        min_bitstream_buffer_size_alignment: base_caps.min_bitstream_buffer_size_alignment.max(1),
        max_dpb_slots: base_caps.max_dpb_slots,
        max_active_reference_pictures: base_caps.max_active_reference_pictures,
        rate_control_modes: encode_caps.rate_control_modes,
        max_quality_levels,
        selected_quality_level,
        preferred_constant_qp,
        preferred_constant_qindex,
        nv12_supports_storage,
        std_header_version: base_caps.std_header_version,
        av1_max_level: av1_caps.maxLevel,
        av1_max_tiles: av1_caps.maxTiles,
        av1_min_tile_size: av1_caps.minTileSize,
        av1_max_tile_size: av1_caps.maxTileSize,
        av1_min_qindex: av1_caps.minQIndex,
        av1_max_qindex: av1_caps.maxQIndex,
        av1_requires_gop_remaining_frames: av1_caps.requiresGopRemainingFrames == vk::TRUE,
        h264_profile_idc,
        h264_max_level: h264_caps.max_level_idc,
        h264_min_qp: h264_caps.min_qp,
        h264_max_qp: h264_caps.max_qp,
        h264_requires_gop_remaining_frames: h264_caps.requires_gop_remaining_frames == vk::TRUE,
        h264_std_syntax_flags: h264_caps.std_syntax_flags,
        h265_max_level: h265_caps.max_level_idc,
        h265_min_qp: h265_caps.min_qp,
        h265_max_qp: h265_caps.max_qp,
        h265_max_tiles: h265_caps.max_tiles,
        h265_requires_gop_remaining_frames: h265_caps.requires_gop_remaining_frames == vk::TRUE,
        h265_std_syntax_flags: h265_caps.std_syntax_flags,
        intra_refresh,
        quantization_delta_map,
    })
}

fn probe_single_codec_caps(
    instance: &ash::Instance,
    video_queue_inst: &ash::khr::video_queue::Instance,
    video_encode_inst: &ash::khr::video_encode_queue::Instance,
    physical_device: vk::PhysicalDevice,
    codec: VideoCodec,
    has_intra_refresh: bool,
    has_quantization_map: bool,
) -> Option<VideoEncodeCodecCaps> {
    // Prefer ULTRA_LOW_LATENCY over LOW_LATENCY, and H.264 HIGH over MAIN.
    let tuning_candidates = [
        vk::VideoEncodeTuningModeKHR::ULTRA_LOW_LATENCY,
        vk::VideoEncodeTuningModeKHR::LOW_LATENCY,
    ];
    let h264_profiles: &[vk::native::StdVideoH264ProfileIdc] = if codec == VideoCodec::H264 {
        &[
            vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
            vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN,
        ]
    } else {
        &[vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN]
    };

    for &h264_profile_idc in h264_profiles {
        for &tuning_mode in &tuning_candidates {
            if let Some(caps) = probe_single_codec_caps_with_profile(
                instance,
                video_queue_inst,
                video_encode_inst,
                physical_device,
                codec,
                tuning_mode,
                h264_profile_idc,
                has_intra_refresh,
                has_quantization_map,
            ) {
                return Some(caps);
            }
        }
    }
    debug!(
        ?codec,
        "Vulkan Video codec capabilities probe failed for all tuning/profile candidates."
    );
    None
}

fn probe_video_encode_support(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    avail_exts: &HashSet<CString>,
    has_khr_global_priority: bool,
) -> Option<ProbedVideoEncode> {
    let video_queue_family = find_video_encode_queue_family(instance, physical_device)?;
    if !avail_exts.contains(ash::khr::video_queue::NAME)
        || !avail_exts.contains(ash::khr::video_encode_queue::NAME)
    {
        return None;
    }

    let video_queue_inst = ash::khr::video_queue::Instance::new(entry, instance);
    let video_encode_inst = ash::khr::video_encode_queue::Instance::new(entry, instance);
    let mut extra_extensions: Vec<&'static CStr> = vec![
        ash::khr::video_queue::NAME,
        ash::khr::video_encode_queue::NAME,
    ];

    // Query `synchronization2` feature bit before enabling `VK_KHR_synchronization2` (`VK2`).
    // On a Vulkan 1.2 instance, `VK_KHR_video_queue` depends on `VK_KHR_synchronization2`.
    let enable_sync2 = if avail_exts.contains(ash::khr::synchronization2::NAME) {
        let mut sync2_feats = vk::PhysicalDeviceSynchronization2Features::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut sync2_feats);
        // SAFETY: `physical_device` is Vulkan 1.2+ and advertises `VK_KHR_synchronization2`.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2) };
        sync2_feats.synchronization2 == vk::TRUE
    } else {
        false
    };
    if !enable_sync2 {
        return None;
    }
    extra_extensions.push(ash::khr::synchronization2::NAME);

    let has_intra_refresh = if avail_exts.contains(VK_KHR_VIDEO_ENCODE_INTRA_REFRESH_EXTENSION_NAME)
    {
        let mut ir_feats = VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2 {
            p_next: (&raw mut ir_feats).cast::<c_void>(),
            ..vk::PhysicalDeviceFeatures2::default()
        };
        // SAFETY: `physical_device` advertises `VK_KHR_video_encode_intra_refresh`.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2) };
        ir_feats.videoEncodeIntraRefresh == vk::TRUE
    } else {
        false
    };

    let has_quantization_map = if avail_exts
        .contains(VK_KHR_VIDEO_ENCODE_QUANTIZATION_MAP_EXTENSION_NAME)
        && avail_exts.contains(ash::khr::format_feature_flags2::NAME)
    {
        let mut qm_feats = VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2 {
            p_next: (&raw mut qm_feats).cast::<c_void>(),
            ..vk::PhysicalDeviceFeatures2::default()
        };
        // SAFETY: `physical_device` advertises `VK_KHR_video_encode_quantization_map`.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2) };
        qm_feats.videoEncodeQuantizationMap == vk::TRUE
    } else {
        false
    };

    let mut codecs = Vec::new();
    let mut enable_av1_feature = false;

    // Probe codecs in priority order: AV1 > H.265 > H.264.
    if avail_exts.contains(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME) {
        let mut av1_feats = VkPhysicalDeviceVideoEncodeAV1FeaturesKHR::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2 {
            p_next: (&raw mut av1_feats).cast::<c_void>(),
            ..vk::PhysicalDeviceFeatures2::default()
        };
        // SAFETY: `physical_device` advertises `VK_KHR_video_encode_av1` and
        // `av1_feats` has valid `sType` and stays live across the query.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2) };
        if av1_feats.videoEncodeAV1 == vk::TRUE
            && let Some(caps) = probe_single_codec_caps(
                instance,
                &video_queue_inst,
                &video_encode_inst,
                physical_device,
                VideoCodec::Av1,
                has_intra_refresh,
                has_quantization_map,
            )
        {
            enable_av1_feature = true;
            extra_extensions.push(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME);
            codecs.push(caps);
        }
    }
    if avail_exts.contains(ash::khr::video_encode_h265::NAME)
        && let Some(caps) = probe_single_codec_caps(
            instance,
            &video_queue_inst,
            &video_encode_inst,
            physical_device,
            VideoCodec::H265,
            has_intra_refresh,
            has_quantization_map,
        )
    {
        extra_extensions.push(ash::khr::video_encode_h265::NAME);
        codecs.push(caps);
    }
    if avail_exts.contains(ash::khr::video_encode_h264::NAME)
        && let Some(caps) = probe_single_codec_caps(
            instance,
            &video_queue_inst,
            &video_encode_inst,
            physical_device,
            VideoCodec::H264,
            has_intra_refresh,
            has_quantization_map,
        )
    {
        extra_extensions.push(ash::khr::video_encode_h264::NAME);
        codecs.push(caps);
    }

    if codecs.is_empty() {
        return None;
    }

    let enable_intra_refresh_feature =
        has_intra_refresh && codecs.iter().any(|c| c.intra_refresh.is_some());
    if enable_intra_refresh_feature {
        extra_extensions.push(VK_KHR_VIDEO_ENCODE_INTRA_REFRESH_EXTENSION_NAME);
    }
    let enable_quantization_map_feature =
        has_quantization_map && codecs.iter().any(|c| c.quantization_delta_map.is_some());
    if enable_quantization_map_feature {
        extra_extensions.push(ash::khr::format_feature_flags2::NAME);
        extra_extensions.push(VK_KHR_VIDEO_ENCODE_QUANTIZATION_MAP_EXTENSION_NAME);
    }

    let request_video_high_priority = has_khr_global_priority
        && query_queue_family_supports_high_priority(instance, physical_device, video_queue_family);

    Some(ProbedVideoEncode {
        video_queue_family,
        enable_sync2,
        enable_av1_feature,
        enable_intra_refresh_feature,
        enable_quantization_map_feature,
        request_video_high_priority,
        extra_extensions,
        codecs,
    })
}

/// Heap-allocated `Arc<Mutex<Vec<String>>>` passed as `pUserData` to
/// `VK_EXT_debug_utils`, stored as a raw pointer rather than `Box` so moving
/// ownership from `InstanceGuard` to `VulkanComputeContext` never retags the
/// allocation while the Vulkan debug messenger holds `pUserData`.
#[cfg(all(test, not(miri)))]
struct ValidationCallbackBox(Option<NonNull<Arc<Mutex<Vec<String>>>>>);

// SAFETY: `Arc<Mutex<Vec<String>>>` is `Send + Sync`, and `ValidationCallbackBox`
// owns the unique heap allocation until `free()` runs after both the Vulkan
// debug messenger and `VkInstance` are destroyed.
#[cfg(all(test, not(miri)))]
unsafe impl Send for ValidationCallbackBox {}

#[cfg(all(test, not(miri)))]
impl ValidationCallbackBox {
    fn new(errors: Arc<Mutex<Vec<String>>>) -> Self {
        let ptr = Box::into_raw(Box::new(errors));
        Self(NonNull::new(ptr))
    }

    fn as_user_data(&self) -> *mut c_void {
        self.0
            .map_or(std::ptr::null_mut(), |p| p.as_ptr().cast::<c_void>())
    }

    fn free(&mut self) {
        if let Some(ptr) = self.0.take() {
            // SAFETY: `ptr` came from `Box::into_raw` in `Self::new`, and both
            // the Vulkan debug messenger and `VkInstance` have already been
            // destroyed so `vulkan_debug_utils_callback` cannot run again.
            unsafe {
                drop(Box::from_raw(ptr.as_ptr()));
            }
        }
    }
}

#[cfg(all(test, not(miri)))]
struct TestValidationState {
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    callback_data: ValidationCallbackBox,
    errors: Arc<Mutex<Vec<String>>>,
    validation_enabled: bool,
    sync_validation_enabled: bool,
}

#[cfg(all(test, not(miri)))]
impl TestValidationState {
    fn empty() -> Self {
        Self {
            debug_utils: None,
            debug_messenger: vk::DebugUtilsMessengerEXT::null(),
            callback_data: ValidationCallbackBox(None),
            errors: Arc::new(Mutex::new(Vec::new())),
            validation_enabled: false,
            sync_validation_enabled: false,
        }
    }

    fn destroy_messenger(&mut self) {
        if let Some(debug_utils) = self.debug_utils.take()
            && !self.debug_messenger.is_null()
        {
            // SAFETY: `debug_messenger` was created from `debug_utils` on this
            // live instance and has not been destroyed yet.
            unsafe {
                debug_utils.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.debug_messenger = vk::DebugUtilsMessengerEXT::null();
        }
    }

    fn free_callback_data(&mut self) {
        self.callback_data.free();
    }
}

/// Callback registered with `VK_EXT_debug_utils` in unit tests to capture
/// Khronos validation and synchronization-validation errors.
///
/// # Safety
/// Must only be invoked by the Vulkan loader / validation layer with either a
/// null `p_callback_data` or a valid pointer to a `VkDebugUtilsMessengerCallbackDataEXT`
/// whose non-null string fields are NUL-terminated, and with `p_user_data`
/// either null or pointing to a live `Arc<Mutex<Vec<String>>>` created by
/// `create_test_instance_with_validation`.
#[cfg(all(test, not(miri)))]
unsafe extern "system" fn vulkan_debug_utils_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    if p_callback_data.is_null() || p_user_data.is_null() {
        return vk::FALSE;
    }
    // SAFETY: `p_callback_data` is non-null and valid for reads per this
    // callback's `# Safety` contract.
    let data = unsafe { &*p_callback_data };
    let id_name = if data.p_message_id_name.is_null() {
        "<unnamed>"
    } else {
        // SAFETY: non-null NUL-terminated string from Vulkan validation layer.
        unsafe { CStr::from_ptr(data.p_message_id_name) }
            .to_str()
            .unwrap_or("<non-utf8>")
    };
    let message = if data.p_message.is_null() {
        "<empty>"
    } else {
        // SAFETY: non-null NUL-terminated string from Vulkan validation layer.
        unsafe { CStr::from_ptr(data.p_message) }
            .to_str()
            .unwrap_or("<non-utf8>")
    };

    let is_error = message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        || id_name.contains("SYNC-HAZARD");
    if is_error {
        let formatted = format!(
            "[sev={:#x}/type={:#x}] {id_name}: {message}",
            message_severity.as_raw(),
            message_type.as_raw(),
        );
        // SAFETY: `p_user_data` is a live `*const Arc<Mutex<Vec<String>>>` kept
        // alive until after both the debug messenger and `VkInstance` destroy.
        let errors = unsafe { &*p_user_data.cast::<Arc<Mutex<Vec<String>>>>() };
        if let Ok(mut guard) = errors.lock() {
            guard.push(formatted);
        }
    }
    vk::FALSE
}

/// RAII guard that destroys an in-construction `VkInstance` (and any test
/// validation messenger) if physical-device selection or `create_device` fails.
struct InstanceGuard {
    instance: Option<ash::Instance>,
    #[cfg(all(test, not(miri)))]
    validation: TestValidationState,
}

impl InstanceGuard {
    fn new(
        instance: ash::Instance,
        #[cfg(all(test, not(miri)))] validation: TestValidationState,
    ) -> Self {
        Self {
            instance: Some(instance),
            #[cfg(all(test, not(miri)))]
            validation,
        }
    }

    fn instance(&self) -> &ash::Instance {
        self.instance
            .as_ref()
            .expect("InstanceGuard accessed after release")
    }

    #[cfg(not(all(test, not(miri))))]
    fn release(mut self) -> ash::Instance {
        self.instance.take().expect("InstanceGuard released twice")
    }

    #[cfg(all(test, not(miri)))]
    fn release(mut self) -> (ash::Instance, TestValidationState) {
        let instance = self.instance.take().expect("InstanceGuard released twice");
        let validation = std::mem::replace(&mut self.validation, TestValidationState::empty());
        (instance, validation)
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        #[cfg(all(test, not(miri)))]
        self.validation.destroy_messenger();
        if let Some(instance) = self.instance.take() {
            // SAFETY: no live `VkDevice` exists when `InstanceGuard` drops on
            // an error path (once `create_device` succeeds, ownership moves
            // immediately into `VulkanComputeContext`).
            unsafe {
                instance.destroy_instance(None);
            }
        }
        #[cfg(all(test, not(miri)))]
        self.validation.free_callback_data();
    }
}

fn check_loader_version(entry: &ash::Entry) -> Result<()> {
    // SAFETY:
    // Operation: `entry.try_enumerate_instance_version()`.
    // Contract: `entry` must hold a valid loaded Vulkan loader.
    // Evidence: `entry` was just loaded via `ash::Entry::load()`.
    let loader_version = unsafe { entry.try_enumerate_instance_version() }
        .context(loc!(), "Failed to query Vulkan instance version.")?
        .unwrap_or(vk::API_VERSION_1_0);
    if loader_version < vk::API_VERSION_1_2 {
        bail!(
            "Vulkan loader API version {}.{}.{} is below required 1.2.0.",
            vk::api_version_major(loader_version),
            vk::api_version_minor(loader_version),
            vk::api_version_patch(loader_version)
        );
    }
    Ok(())
}

fn create_headless_instance(entry: &ash::Entry) -> Result<InstanceGuard> {
    check_loader_version(entry)?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"wprsd")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"wprsd-vulkan")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_2);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

    // SAFETY:
    // Operation: `entry.create_instance(&create_info, None)`.
    // Contract: `create_info` and its chained `app_info` must remain valid and
    // properly formatted for the duration of the call.
    // Evidence: `app_info` uses static `'static` C-string literals and borrows
    // remain valid across the synchronous `create_instance` call.
    // Postcondition: returns an owned `ash::Instance` handle guarded by
    // `InstanceGuard` until transferred into `VulkanComputeContext`.
    let instance = unsafe { entry.create_instance(&create_info, None) }
        .context(loc!(), "Failed to create headless Vulkan 1.2 instance.")?;
    Ok(InstanceGuard::new(
        instance,
        #[cfg(all(test, not(miri)))]
        TestValidationState::empty(),
    ))
}

#[cfg(all(test, not(miri)))]
fn create_test_instance_with_validation(entry: &ash::Entry) -> Result<InstanceGuard> {
    const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

    check_loader_version(entry)?;

    // SAFETY: `entry` is a valid loaded Vulkan loader.
    let available_layers = unsafe { entry.enumerate_instance_layer_properties() }
        .context(loc!(), "Failed to enumerate Vulkan instance layers.")?;
    let has_validation_layer = available_layers.iter().any(|layer| {
        layer
            .layer_name_as_c_str()
            .is_ok_and(|name| name == VALIDATION_LAYER)
    });

    let ci_mode = std::env::var_os("CI").is_some();
    if !has_validation_layer && ci_mode {
        bail!(
            "VK_LAYER_KHRONOS_validation is required in CI (install `vulkan-validationlayers` or set VK_ADD_LAYER_PATH)."
        );
    }

    let mut available_exts = HashSet::new();
    // SAFETY: `entry` is a valid loaded Vulkan loader.
    if let Ok(global_exts) = unsafe { entry.enumerate_instance_extension_properties(None) } {
        for ext in global_exts {
            if let Ok(name) = ext.extension_name_as_c_str() {
                available_exts.insert(name.to_owned());
            }
        }
    }
    if has_validation_layer {
        // SAFETY: `entry` is live and `VALIDATION_LAYER` is a valid static C string.
        let layer_exts =
            unsafe { entry.enumerate_instance_extension_properties(Some(VALIDATION_LAYER)) };
        if let Ok(layer_exts) = layer_exts {
            for ext in layer_exts {
                if let Ok(name) = ext.extension_name_as_c_str() {
                    available_exts.insert(name.to_owned());
                }
            }
        }
    }

    let enable_debug_utils =
        has_validation_layer && available_exts.contains(ash::ext::debug_utils::NAME);
    let enable_sync_val =
        has_validation_layer && available_exts.contains(ash::ext::validation_features::NAME);

    if ci_mode && (!enable_debug_utils || !enable_sync_val) {
        bail!(
            "CI requires VK_EXT_debug_utils ({enable_debug_utils}) and VK_EXT_validation_features ({enable_sync_val}) alongside VK_LAYER_KHRONOS_validation."
        );
    }

    let mut enabled_layers = Vec::new();
    let mut enabled_exts = Vec::new();
    if has_validation_layer {
        enabled_layers.push(VALIDATION_LAYER.as_ptr());
    }
    if enable_debug_utils {
        enabled_exts.push(ash::ext::debug_utils::NAME.as_ptr());
    }
    if enable_sync_val {
        enabled_exts.push(ash::ext::validation_features::NAME.as_ptr());
    }

    let errors = Arc::new(Mutex::new(Vec::new()));
    let mut callback_data = if enable_debug_utils {
        ValidationCallbackBox::new(Arc::clone(&errors))
    } else {
        ValidationCallbackBox(None)
    };

    let mut debug_ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(vulkan_debug_utils_callback))
        .user_data(callback_data.as_user_data());

    let sync_val_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
    let mut val_features =
        vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_val_enables);

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"wprsd-test")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"wprsd-vulkan")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_2);

    let mut create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&enabled_layers)
        .enabled_extension_names(&enabled_exts);
    if enable_debug_utils {
        create_info = create_info.push_next(&mut debug_ci);
    }
    if enable_sync_val {
        create_info = create_info.push_next(&mut val_features);
    }

    // SAFETY: `create_info` and all chained structs (`app_info`, `debug_ci`,
    // `val_features`) and `callback_data` remain live across `create_instance`.
    let instance = match unsafe { entry.create_instance(&create_info, None) } {
        Ok(inst) => inst,
        Err(err) => {
            callback_data.free();
            return Err(anyhow!(
                "Failed to create validated test Vulkan 1.2 instance: {err}"
            ));
        },
    };

    let mut validation = TestValidationState {
        debug_utils: None,
        debug_messenger: vk::DebugUtilsMessengerEXT::null(),
        callback_data,
        errors,
        validation_enabled: has_validation_layer,
        sync_validation_enabled: enable_sync_val,
    };

    if enable_debug_utils {
        let debug_utils = ash::ext::debug_utils::Instance::new(entry, &instance);
        // SAFETY: `instance` has `VK_EXT_debug_utils` enabled and
        // `callback_data` remains alive until after both the messenger and
        // `instance` are destroyed.
        match unsafe { debug_utils.create_debug_utils_messenger(&debug_ci, None) } {
            Ok(messenger) => {
                validation.debug_utils = Some(debug_utils);
                validation.debug_messenger = messenger;
            },
            Err(err) => {
                // SAFETY: destroys `instance` before freeing `callback_data`.
                unsafe { instance.destroy_instance(None) };
                validation.free_callback_data();
                return Err(anyhow!(
                    "Failed to register VK_EXT_debug_utils validation messenger: {err}"
                ));
            },
        }
    }

    Ok(InstanceGuard::new(instance, validation))
}

/// Headless Vulkan 1.2+ compute context owning loader, instance, logical
/// device, compute queue, reusable command buffer, fence, sampler, and
/// external-memory/semaphore function tables.
///
/// Drop-order invariant: all child pipelines, images, buffers, and descriptor
/// pools MUST be destroyed before this context is dropped.
///
/// Thread-safety invariant: `VulkanComputeContext` is `Send` (can move onto a
/// dedicated worker thread) but `!Sync` because `VkQueue` submission and
/// `VkCommandPool` recording require external synchronization.
pub(crate) struct VulkanComputeContext {
    pub(crate) instance: ash::Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) compute_queue: vk::Queue,
    pub(crate) compute_queue_family: u32,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) src_sampler: vk::Sampler,
    pub(crate) acquire_wait_semaphore: vk::Semaphore,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) external_memory_fd: Option<ash::khr::external_memory_fd::Device>,
    pub(crate) external_semaphore_fd: Option<ash::khr::external_semaphore_fd::Device>,
    pub(crate) video_encode: Option<VideoEncodeContext>,
    pub(crate) external_queue_family: u32,
    pub(crate) device_name: String,
    pub(crate) supports_dmabuf_import: bool,
    pub(crate) supports_sampler_ycbcr_conversion: bool,
    pub(crate) high_priority_queue: bool,
    #[cfg(all(test, not(miri)))]
    validation: TestValidationState,
    // Marks `VulkanComputeContext` as `!Sync` while preserving `Send` (`SB31`).
    _not_sync: PhantomData<Cell<()>>,
    // Declared LAST so `libvulkan.so.1` remains loaded until after `Drop::drop`
    // destroys `device`, any test debug messenger, and `instance`.
    _entry: ash::Entry,
}

assert_impl_all!(VulkanComputeContext: Send);
assert_not_impl_any!(VulkanComputeContext: Sync);

impl VulkanComputeContext {
    #[allow(clippy::too_many_arguments)]
    fn from_selected_device(
        entry: ash::Entry,
        instance_guard: InstanceGuard,
        physical_device: vk::PhysicalDevice,
        compute_queue_family: u32,
        enabled_extensions: &[&CStr],
        request_high_priority: bool,
        probed_video: Option<ProbedVideoEncode>,
        enable_sampler_ycbcr_conversion: bool,
        external_queue_family: u32,
        device_name: String,
        supports_dmabuf_import: bool,
    ) -> Result<Self> {
        let queue_priorities = [1.0f32];
        let mut ext_ptrs: Vec<*const libc::c_char> =
            enabled_extensions.iter().map(|c| c.as_ptr()).collect();
        if let Some(video) = &probed_video {
            for ext in &video.extra_extensions {
                ext_ptrs.push(ext.as_ptr());
            }
        }
        let video_high_priority_requested = probed_video
            .as_ref()
            .is_some_and(|video| video.request_video_high_priority);
        let any_high_priority_requested = request_high_priority || video_high_priority_requested;

        let (device, high_priority_queue, high_priority_video_queue) = {
            let try_create = |use_compute_high_priority: bool,
                              use_video_high_priority: bool|
             -> std::result::Result<ash::Device, vk::Result> {
                let mut compute_prio = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
                    .global_priority(vk::QueueGlobalPriorityKHR::HIGH);
                let mut video_prio = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
                    .global_priority(vk::QueueGlobalPriorityKHR::HIGH);

                let mut compute_queue_info = vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(compute_queue_family)
                    .queue_priorities(&queue_priorities);
                if use_compute_high_priority {
                    compute_queue_info = compute_queue_info.push_next(&mut compute_prio);
                }
                let mut queue_infos = vec![compute_queue_info];

                if let Some(video) = &probed_video
                    && video.video_queue_family != compute_queue_family
                {
                    let mut video_queue_info = vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(video.video_queue_family)
                        .queue_priorities(&queue_priorities);
                    if use_video_high_priority {
                        video_queue_info = video_queue_info.push_next(&mut video_prio);
                    }
                    queue_infos.push(video_queue_info);
                }

                let mut av1_features = VkPhysicalDeviceVideoEncodeAV1FeaturesKHR {
                    videoEncodeAV1: vk::TRUE,
                    ..VkPhysicalDeviceVideoEncodeAV1FeaturesKHR::default()
                };
                let mut intra_refresh_features =
                    VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR {
                        videoEncodeIntraRefresh: vk::TRUE,
                        ..VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR::default()
                    };
                let mut qmap_features = VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR {
                    videoEncodeQuantizationMap: vk::TRUE,
                    ..VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR::default()
                };
                let mut sync2_features =
                    vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
                let mut vulkan11_features =
                    vk::PhysicalDeviceVulkan11Features::default().sampler_ycbcr_conversion(true);
                let mut vulkan12_features =
                    vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);

                let mut next_ptr: *mut c_void = ptr::null_mut();
                if enable_sampler_ycbcr_conversion {
                    vulkan11_features.p_next = next_ptr;
                    next_ptr = (&raw mut vulkan11_features).cast::<c_void>();
                }
                if let Some(video) = &probed_video {
                    if video.enable_av1_feature {
                        av1_features.pNext = next_ptr;
                        next_ptr = (&raw mut av1_features).cast::<c_void>();
                    }
                    if video.enable_intra_refresh_feature {
                        intra_refresh_features.pNext = next_ptr;
                        next_ptr = (&raw mut intra_refresh_features).cast::<c_void>();
                    }
                    if video.enable_quantization_map_feature {
                        qmap_features.pNext = next_ptr;
                        next_ptr = (&raw mut qmap_features).cast::<c_void>();
                    }
                    if video.enable_sync2 {
                        sync2_features.p_next = next_ptr;
                        next_ptr = (&raw mut sync2_features).cast::<c_void>();
                    }
                }
                vulkan12_features.p_next = next_ptr;

                // Link `device_info.p_next` directly rather than via `.push_next(&mut vulkan12_features)`,
                // which would overwrite `vulkan12_features.p_next` (`next_ptr`) with NULL!
                let mut device_info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queue_infos)
                    .enabled_extension_names(&ext_ptrs);
                device_info.p_next = (&raw mut vulkan12_features).cast::<c_void>().cast_const();

                // SAFETY:
                // Operation: `instance.create_device(physical_device, &device_info, None)`.
                // Contract: `physical_device` belongs to `instance`, every
                // extension and chained feature struct is supported, and all
                // borrowed descriptors/`pNext` structs stay live across the call.
                // Evidence: caller verified Vulkan 1.2, `timeline_semaphore`,
                // queue families, every extension/feature, and `VK_KHR_global_priority`
                // `HIGH` before invoking `create_device`.
                unsafe {
                    instance_guard
                        .instance()
                        .create_device(physical_device, &device_info, None)
                }
            };

            if any_high_priority_requested {
                match try_create(request_high_priority, video_high_priority_requested) {
                    Ok(dev) => (dev, request_high_priority, video_high_priority_requested),
                    Err(vk::Result::ERROR_NOT_PERMITTED_KHR) => {
                        debug!(
                            device = %device_name,
                            "VK_KHR_global_priority HIGH returned VK_ERROR_NOT_PERMITTED_KHR; retrying with default MEDIUM priority."
                        );
                        let dev = try_create(false, false).map_err(|err| {
                            anyhow!(
                                "Failed to create Vulkan compute logical device on {device_name}: {err}"
                            )
                        })?;
                        (dev, false, false)
                    },
                    Err(err) => {
                        return Err(anyhow!(
                            "Failed to create Vulkan compute logical device on {device_name}: {err}"
                        ));
                    },
                }
            } else {
                let dev = try_create(false, false).map_err(|err| {
                    anyhow!(
                        "Failed to create Vulkan compute logical device on {device_name}: {err}"
                    )
                })?;
                (dev, false, false)
            }
        };

        // Transfer instance ownership into `Self` immediately with null child
        // handles so `Drop` cleans up every initialized handle cleanly on any
        // subsequent error (`VK8`).
        #[cfg(all(test, not(miri)))]
        let (instance, validation) = instance_guard.release();
        #[cfg(not(all(test, not(miri))))]
        let instance = instance_guard.release();

        // SAFETY:
        // Operation: `device.get_device_queue(compute_queue_family, 0)`.
        // Contract: `compute_queue_family` must have been requested with count >= 1.
        // Evidence: `queue_infos` created 1 queue in `compute_queue_family`.
        let compute_queue = unsafe { device.get_device_queue(compute_queue_family, 0) };
        let video_encode = probed_video.map(|video| {
            // SAFETY: `video.video_queue_family` was requested in `queue_infos`
            // (either distinct or shared with `compute_queue_family`) with count >= 1.
            let video_queue = unsafe { device.get_device_queue(video.video_queue_family, 0) };
            let video_queue_ext = ash::khr::video_queue::Device::new(&instance, &device);
            let video_encode_ext = ash::khr::video_encode_queue::Device::new(&instance, &device);
            let advertised_codecs = video.codecs.iter().map(|c| c.codec).collect();
            let high_prio = if video.video_queue_family == compute_queue_family {
                high_priority_queue
            } else {
                high_priority_video_queue
            };
            VideoEncodeContext {
                video_queue_family: video.video_queue_family,
                video_queue,
                video_queue_ext,
                video_encode_ext,
                codecs: video.codecs,
                advertised_codecs,
                high_priority_video_queue: high_prio,
            }
        });
        // SAFETY: `physical_device` belongs to `instance`.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let external_memory_fd = supports_dmabuf_import
            .then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        let external_semaphore_fd = supports_dmabuf_import
            .then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device));

        let mut ctx = Self {
            instance,
            physical_device,
            device,
            compute_queue,
            compute_queue_family,
            command_pool: vk::CommandPool::null(),
            command_buffer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            src_sampler: vk::Sampler::null(),
            acquire_wait_semaphore: vk::Semaphore::null(),
            memory_properties,
            external_memory_fd,
            external_semaphore_fd,
            video_encode,
            external_queue_family,
            device_name,
            supports_dmabuf_import,
            supports_sampler_ycbcr_conversion: enable_sampler_ycbcr_conversion,
            high_priority_queue,
            #[cfg(all(test, not(miri)))]
            validation,
            _not_sync: PhantomData,
            _entry: entry,
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(compute_queue_family);
        // SAFETY: `ctx.device` is live and `compute_queue_family` is valid.
        ctx.command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
            .context(loc!(), "Failed to create Vulkan command pool.")?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `ctx.command_pool` belongs to `ctx.device` and is externally synchronized.
        ctx.command_buffer = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }
            .context(loc!(), "Failed to allocate Vulkan command buffer.")?[0];

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `ctx.device` is live and `fence_info` is a valid default create info.
        ctx.fence = unsafe { ctx.device.create_fence(&fence_info, None) }
            .context(loc!(), "Failed to create Vulkan fence.")?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .unnormalized_coordinates(false);
        // SAFETY: `ctx.device` is live and `sampler_info` is valid.
        ctx.src_sampler = unsafe { ctx.device.create_sampler(&sampler_info, None) }
            .context(loc!(), "Failed to create Vulkan sampler.")?;

        let sem_info = vk::SemaphoreCreateInfo::default();
        // SAFETY: `ctx.device` is live and `sem_info` creates a binary semaphore.
        ctx.acquire_wait_semaphore = unsafe { ctx.device.create_semaphore(&sem_info, None) }
            .context(loc!(), "Failed to create Vulkan wait semaphore.")?;

        Ok(ctx)
    }

    /// Initializes a hardware Vulkan 1.2+ compute context matched to the Linux
    /// DRM render node `drm_dev_id` via `VK_EXT_physical_device_drm`.
    ///
    /// Rejects software/CPU devices, skips virtualized `MESA_VENUS` unless
    /// `allow_mesa_venus` is `true`, prefers universal `GRAPHICS | COMPUTE` on
    /// Intel (`0x8086`), optionally requests `VK_KHR_global_priority` `HIGH`,
    /// and requires external DMA-BUF memory, DRM format modifier, external
    /// semaphore fd, and Vulkan 1.2 timeline semaphore support.
    pub(crate) fn new_hardware(drm_dev_id: libc::dev_t, allow_mesa_venus: bool) -> Result<Self> {
        let target_major = stat::major(drm_dev_id) as i64;
        let target_minor = stat::minor(drm_dev_id) as i64;

        // SAFETY:
        // Operation: `ash::Entry::load()`.
        // Contract from `ash::Entry::load`: dynamically opens the system
        // Vulkan loader (`libvulkan.so.1`) via `libloading`; the host loader's
        // ELF init/fini routines must preserve Rust soundness.
        // Evidence: loads only the standard system Vulkan loader library and
        // returns an error cleanly if absent.
        let entry = unsafe { ash::Entry::load() }.context(
            loc!(),
            "Failed to load libvulkan.so.1 via ash::Entry::load.",
        )?;
        let instance_guard = create_headless_instance(&entry)?;

        // SAFETY: `instance_guard.instance()` is a valid live `VkInstance`.
        let physical_devices = unsafe { instance_guard.instance().enumerate_physical_devices() }
            .context(loc!(), "Failed to enumerate Vulkan physical devices.")?;

        let mut selected = None;
        for phys in physical_devices {
            let instance = instance_guard.instance();
            // SAFETY: `phys` was enumerated from `instance`.
            let base_props = unsafe { instance.get_physical_device_properties(phys) };
            if base_props.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if base_props.device_type == vk::PhysicalDeviceType::CPU {
                continue;
            }
            let Ok(avail_exts) = enumerate_device_extensions(instance, phys) else {
                continue;
            };
            if !REQUIRED_HARDWARE_EXTENSIONS
                .iter()
                .all(|req| avail_exts.contains(*req))
            {
                continue;
            }

            let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
            let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut drm_props)
                .push_next(&mut driver_props);
            // SAFETY: `phys` is Vulkan 1.2+ (`PhysicalDeviceDriverProperties`
            // is core in 1.2) and advertises `VK_EXT_physical_device_drm`.
            unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
            if !matches_drm_device(
                drm_props.has_render == vk::TRUE,
                drm_props.render_major,
                drm_props.render_minor,
                drm_props.has_primary == vk::TRUE,
                drm_props.primary_major,
                drm_props.primary_minor,
                target_major,
                target_minor,
            ) {
                continue;
            }

            let name = cstr_from_vk_name(&base_props.device_name);
            if should_skip_driver(driver_props.driver_id, allow_mesa_venus) {
                info!(
                    device = %name,
                    driver_id = driver_props.driver_id.as_raw(),
                    "Skipping virtualized Vulkan driver in auto mode (pass --dmabuf=vulkan to force)."
                );
                continue;
            }

            let mut vk11_feats = vk::PhysicalDeviceVulkan11Features::default();
            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut vk11_feats)
                .push_next(&mut vk12_feats);
            // SAFETY: `phys` is Vulkan 1.2+.
            unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
            if vk12_feats.timeline_semaphore != vk::TRUE {
                continue;
            }
            let enable_sampler_ycbcr_conversion = vk11_feats.sampler_ycbcr_conversion == vk::TRUE;

            let Some(queue_family) =
                find_compute_queue_family(instance, phys, base_props.vendor_id)
            else {
                continue;
            };

            let has_queue_family_foreign = avail_exts.contains(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
            let has_khr_global_priority = avail_exts.contains(ash::khr::global_priority::NAME);
            let request_high_priority = has_khr_global_priority
                && query_queue_family_supports_high_priority(instance, phys, queue_family);
            let probed_video = probe_video_encode_support(
                &entry,
                instance,
                phys,
                &avail_exts,
                has_khr_global_priority,
            );

            selected = Some((
                phys,
                queue_family,
                has_queue_family_foreign,
                has_khr_global_priority && request_high_priority,
                probed_video,
                enable_sampler_ycbcr_conversion,
                name,
            ));
            break;
        }

        let Some((
            phys,
            queue_family,
            has_queue_family_foreign,
            request_high_priority,
            probed_video,
            enable_sampler_ycbcr_conversion,
            device_name,
        )) = selected
        else {
            bail!(
                "No hardware Vulkan 1.2+ compute device with DMA-BUF/syncobj extensions matches DRM node {target_major}:{target_minor}."
            );
        };

        let mut enabled_exts = REQUIRED_HARDWARE_EXTENSIONS.to_vec();
        let external_queue_family = if has_queue_family_foreign {
            enabled_exts.push(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
            vk::QUEUE_FAMILY_FOREIGN_EXT
        } else {
            vk::QUEUE_FAMILY_EXTERNAL
        };
        if request_high_priority
            || probed_video
                .as_ref()
                .is_some_and(|video| video.request_video_high_priority)
        {
            enabled_exts.push(ash::khr::global_priority::NAME);
        }

        Self::from_selected_device(
            entry,
            instance_guard,
            phys,
            queue_family,
            &enabled_exts,
            request_high_priority,
            probed_video,
            enable_sampler_ycbcr_conversion,
            external_queue_family,
            device_name,
            true,
        )
    }

    /// Initializes a Vulkan 1.2+ compute context explicitly selecting a CPU /
    /// software Vulkan implementation (Mesa Lavapipe) with Khronos validation
    /// layers + synchronization validation enabled for unit tests.
    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_software_lavapipe() -> Result<Self> {
        // SAFETY:
        // Operation: `ash::Entry::load()`.
        // Contract: dynamically opens the standard system Vulkan loader
        // (`libvulkan.so.1`); init/fini routines preserve Rust soundness.
        let entry = unsafe { ash::Entry::load() }
            .context(loc!(), "Failed to load libvulkan.so.1 for Lavapipe test.")?;
        let instance_guard = create_test_instance_with_validation(&entry)?;

        // SAFETY: `instance_guard.instance()` is a valid live `VkInstance`.
        let physical_devices = unsafe { instance_guard.instance().enumerate_physical_devices() }
            .context(loc!(), "Failed to enumerate Vulkan physical devices.")?;

        let mut selected = None;
        for phys in physical_devices {
            let instance = instance_guard.instance();
            // SAFETY: `phys` was enumerated from `instance`.
            let base_props = unsafe { instance.get_physical_device_properties(phys) };
            if base_props.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if base_props.device_type != vk::PhysicalDeviceType::CPU {
                continue;
            }
            let mut vk11_feats = vk::PhysicalDeviceVulkan11Features::default();
            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut vk11_feats)
                .push_next(&mut vk12_feats);
            // SAFETY: `phys` is Vulkan 1.2+.
            unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
            if vk12_feats.timeline_semaphore != vk::TRUE {
                continue;
            }
            let enable_sampler_ycbcr_conversion = vk11_feats.sampler_ycbcr_conversion == vk::TRUE;
            let Some(queue_family) =
                find_compute_queue_family(instance, phys, base_props.vendor_id)
            else {
                continue;
            };
            let name = cstr_from_vk_name(&base_props.device_name);
            selected = Some((phys, queue_family, enable_sampler_ycbcr_conversion, name));
            break;
        }

        let Some((phys, queue_family, enable_sampler_ycbcr_conversion, device_name)) = selected
        else {
            bail!("No Vulkan 1.2+ CPU/software device (e.g., Mesa Lavapipe) available.");
        };

        Self::from_selected_device(
            entry,
            instance_guard,
            phys,
            queue_family,
            &[],
            false,
            None,
            enable_sampler_ycbcr_conversion,
            vk::QUEUE_FAMILY_IGNORED,
            device_name,
            false,
        )
    }

    /// Returns the slice of valid memory types advertised by the selected
    /// physical device.
    #[inline]
    pub(crate) fn memory_types(&self) -> &[vk::MemoryType] {
        let count = (self.memory_properties.memory_type_count as usize)
            .min(self.memory_properties.memory_types.len());
        &self.memory_properties.memory_types[..count]
    }

    /// Returns the list of Vulkan Video hardware encode codecs enabled on this
    /// logical device (empty on compute-only GPUs or Lavapipe).
    #[inline]
    pub(crate) fn hw_video_encode_codecs(&self) -> &[VideoCodec] {
        self.video_encode
            .as_ref()
            .map_or(&[], |v| v.advertised_codecs.as_slice())
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn validation_enabled(&self) -> bool {
        self.validation.validation_enabled
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn sync_validation_enabled(&self) -> bool {
        self.validation.sync_validation_enabled
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn assert_no_validation_errors(&self) {
        let errors = self.validation.errors.lock().unwrap();
        assert!(
            errors.is_empty(),
            "Vulkan validation layer reported {} error(s):\n{}",
            errors.len(),
            errors.join("\n")
        );
    }
}

impl Drop for VulkanComputeContext {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `device_wait_idle`, null-guarded child handle destruction,
        // `destroy_device`, test debug messenger teardown, and `destroy_instance`.
        // Contract: all child resources created externally by `VulkanComputeEngine`
        // have already been destroyed before `VulkanComputeContext::drop` runs
        // (enforced by struct field order and `VulkanComputeEngine::drop`), and
        // `device_wait_idle` ensures no GPU work still references these handles.
        // Postcondition: every non-null Vulkan handle owned by `self` is
        // destroyed once in strict reverse creation order before `self._entry`
        // unloads.
        unsafe {
            let _ = self.device.device_wait_idle();
            if !self.acquire_wait_semaphore.is_null() {
                self.device
                    .destroy_semaphore(self.acquire_wait_semaphore, None);
            }
            if !self.src_sampler.is_null() {
                self.device.destroy_sampler(self.src_sampler, None);
            }
            if !self.fence.is_null() {
                self.device.destroy_fence(self.fence, None);
            }
            if !self.command_pool.is_null() {
                self.device.destroy_command_pool(self.command_pool, None);
            }
            self.device.destroy_device(None);
        }

        // Destroy the test validation messenger AFTER `destroy_device` so
        // leaked-handle VUIDs (`VUID-vkDestroyDevice-device-05137`) are caught.
        #[cfg(all(test, not(miri)))]
        self.validation.destroy_messenger();

        // SAFETY: `self.device` and any child debug messenger are destroyed.
        unsafe {
            self.instance.destroy_instance(None);
        }

        #[cfg(all(test, not(miri)))]
        {
            self.validation.free_callback_data();
            if !std::thread::panicking() {
                let errors = self.validation.errors.lock().unwrap();
                assert!(
                    errors.is_empty(),
                    "Vulkan validation layer reported {} error(s) including teardown:\n{}",
                    errors.len(),
                    errors.join("\n")
                );
            }
        }
    }
}

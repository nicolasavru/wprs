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

//! Precompiled SPIR-V compute pipelines (`diff_and_scan.spv` +
//! `vkCmdDispatchIndirect` `pack_dirty_tiles.spv`), per-surface VRAM shadow
//! images, bounded LRU DMA-BUF `VkImage` import cache, explicit syncobj
//! semaphore waiting, and compacted staging readback.

use std::collections::HashMap;
use std::collections::HashSet;
use std::mem;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::fd::IntoRawFd;
use std::os::fd::OwnedFd;
use std::ptr::NonNull;
use std::slice;
use std::time::Duration;
use std::time::Instant;

use ash::vk;
use bytemuck::Pod;
use nix::sys::stat;
use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::Fourcc;
use smithay::backend::allocator::Modifier;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::dmabuf::WeakDmabuf;
use wprs_proto::prelude::*;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoColorSpace;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::WlSurfaceId;

use crate::server::dmabuf::WprsSyncobjPoint;
use crate::server::dmabuf::wait_sync_file_fd;
#[cfg(all(test, feature = "av1", not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
#[cfg(all(test, feature = "av1", not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_FULL_RANGE;
#[cfg(all(test, feature = "av1", not(miri)))]
use crate::server::vulkan::abi::BgraToNv12PushConstants;
use crate::server::vulkan::abi::DIFF_FLAG_FORCE_FULL;
use crate::server::vulkan::abi::DIFF_FLAG_HAS_ALPHA;
use crate::server::vulkan::abi::DIFF_FLAG_Y_INVERT;
use crate::server::vulkan::abi::DamageRectGpu;
use crate::server::vulkan::abi::DiffScanPushConstants;
use crate::server::vulkan::abi::DirtyQuadMeta;
use crate::server::vulkan::abi::ImageImportCache;
use crate::server::vulkan::abi::IndirectDispatchHeader;
use crate::server::vulkan::abi::MAX_DAMAGE_RECTS;
use crate::server::vulkan::abi::MAX_IMPORT_CACHE_ENTRIES;
use crate::server::vulkan::abi::META_FLAG_ALL_OPAQUE;
use crate::server::vulkan::abi::PackPushConstants;
use crate::server::vulkan::abi::QUAD_H;
use crate::server::vulkan::abi::QUAD_W;
use crate::server::vulkan::abi::STAGING_ENTRY_ALIGN;
use crate::server::vulkan::abi::VulkanDirtyFrame;
use crate::server::vulkan::abi::clamp_damage_rects_for_gpu;
use crate::server::vulkan::abi::max_staging_bytes_for_frame;
use crate::server::vulkan::abi::plan_dirty_quad_patches;
use crate::server::vulkan::abi::quad_grid_dims;
use crate::server::vulkan::context::VideoEncodeCodecCaps;
use crate::server::vulkan::context::VulkanComputeContext;
use crate::server::vulkan::video_encode::BgraToNv12Pipeline;
use crate::server::vulkan::video_encode::VideoEncodeFrameParams;
use crate::server::vulkan::video_encode::VideoEncoderSessionKey;
use crate::server::vulkan::video_encode::VulkanVideoEncoderSession;
use crate::server::vulkan::wc_read::read_staging_bytes;
use crate::server::vulkan::wc_read::select_staging_memory_type;
use crate::video::tracker::PendingVideoRefresh;
use crate::video::tracker::VideoRect;

const DIFF_AND_SCAN_SPV: &[u8] = include_bytes!("shaders/diff_and_scan.spv");
const PACK_DIRTY_TILES_SPV: &[u8] = include_bytes!("shaders/pack_dirty_tiles.spv");
const BGRA_TO_NV12_SPV: &[u8] = include_bytes!("shaders/bgra_to_nv12.spv");
const VULKAN_FENCE_TIMEOUT_NS: u64 = 30_000_000_000;

/// Request parameters for zero-copy VRAM hardware Vulkan Video encoding on a
/// `dmabuf` surface.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct VulkanVideoEncodeRequest {
    pub(crate) codec: VideoCodec,
    pub(crate) color_space: VideoColorSpace,
    pub(crate) dst_rect: VideoRect,
    pub(crate) encoded_width: u32,
    pub(crate) encoded_height: u32,
    pub(crate) downscale_2x: bool,
    pub(crate) target_bitrate_kbps: u32,
    pub(crate) framerate_hz: u32,
    pub(crate) force_keyframe: bool,
    pub(crate) is_full_surface: bool,
    /// Previously VRAM-encoded video region that must be read back losslessly
    /// if this frame falls back to `speshka`.
    pub(crate) prior_vram_video_region: Option<PendingVideoRefresh>,
}

/// Encoded bitstream frame produced directly from Phase 1's VRAM shadow image.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct VulkanEncodedVideoFrame {
    pub(crate) codec: VideoCodec,
    pub(crate) color_space: VideoColorSpace,
    pub(crate) dst_rect: VideoRect,
    pub(crate) encoded_width: u32,
    pub(crate) encoded_height: u32,
    pub(crate) is_keyframe: bool,
    pub(crate) payload: Vec<u8>,
    pub(crate) encode_duration: Duration,
    pub(crate) inside_dirty_pixels: u64,
}

/// Outcome of a Vulkan compute diff + optional zero-copy hardware video encode.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum VulkanVideoProcessOutcome {
    /// Zero quadrants changed relative to the surface's VRAM shadow image.
    Unchanged,
    /// Hardware VRAM encode completed (or only strictly-disjoint outside overlay
    /// quadrants changed while the video rect itself was unchanged).
    Video {
        encoded: Option<VulkanEncodedVideoFrame>,
        /// Compacted dirty quadrants strictly OUTSIDE `dst_rect` (never
        /// overlapping `dst_rect`), packed for `TextSafe` lossless overlay tiles.
        overlay: Option<VulkanDirtyFrame>,
    },
    /// Fell back cleanly to `speshka` packing (for example translucent alpha,
    /// partial boundary straddle, or hardware video session failure).
    FallbackToSpeshka {
        frame: VulkanDirtyFrame,
        translucent_alpha: bool,
        hw_encode_failed: bool,
    },
}

/// Pure-Rust classification of GPU-reported dirty quadrants relative to an
/// active hardware video rectangle `dst_rect`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct PartitionedVideoQuads {
    pub(crate) inside_dirty_pixels: u64,
    pub(crate) translucent_inside: bool,
    pub(crate) straddles_boundary: bool,
    pub(crate) outside_metas: Vec<DirtyQuadMeta>,
    pub(crate) outside_staging_bytes: usize,
}

#[inline]
fn align_staging_offset(offset: usize) -> Option<usize> {
    let align = STAGING_ENTRY_ALIGN as usize;
    let rem = offset % align;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(align - rem)
    }
}

/// Partitions dirty quadrants from `diff_and_scan.spv` into inside `dst_rect`
/// vs strictly disjoint outside quadrants (recomputing contiguous 32-byte
/// aligned staging offsets for the outside quadrants so `pack_dirty_tiles.spv`
/// transfers ONLY the outside overlay pixels).
pub(crate) fn partition_video_dirty_quads(
    metas: &[DirtyQuadMeta],
    dst_rect: VideoRect,
    is_full_surface: bool,
    has_alpha: bool,
) -> Result<PartitionedVideoQuads> {
    let vx0 = dst_rect.x;
    let vy0 = dst_rect.y;
    let vx1 = dst_rect.x.saturating_add(dst_rect.width);
    let vy1 = dst_rect.y.saturating_add(dst_rect.height);

    let mut inside_dirty_pixels = 0u64;
    let mut translucent_inside = false;
    let mut straddles_boundary = false;
    let mut outside_metas = Vec::new();
    let mut outside_cursor = 0usize;

    for &meta in metas {
        let qx0 = meta.quad_x.saturating_mul(QUAD_W);
        let qy0 = meta.quad_y.saturating_mul(QUAD_H);
        let qx1 = qx0.saturating_add(meta.quad_w);
        let qy1 = qy0.saturating_add(meta.quad_h);

        let intersects = qx0 < vx1 && vx0 < qx1 && qy0 < vy1 && vy0 < qy1;
        let fully_inside =
            is_full_surface || (qx0 >= vx0 && qx1 <= vx1 && qy0 >= vy0 && qy1 <= vy1);

        if fully_inside {
            let crop_w = u64::from(meta.max_x.saturating_sub(meta.min_x).saturating_add(1));
            let crop_h = u64::from(meta.max_y.saturating_sub(meta.min_y).saturating_add(1));
            inside_dirty_pixels = inside_dirty_pixels.saturating_add(crop_w.saturating_mul(crop_h));
            if has_alpha && (meta.flags & META_FLAG_ALL_OPAQUE) == 0 {
                translucent_inside = true;
            }
        } else if intersects {
            straddles_boundary = true;
            if has_alpha && (meta.flags & META_FLAG_ALL_OPAQUE) == 0 {
                translucent_inside = true;
            }
        } else {
            // Strictly disjoint outside quadrant: pack for mixed-window lossless
            // overlay tiles!
            let mut remapped = meta;
            let aligned = align_staging_offset(outside_cursor)
                .context(loc!(), "Overflow aligning outside overlay staging offset.")?;
            let crop_w = meta.max_x.saturating_sub(meta.min_x).saturating_add(1);
            let crop_h = meta.max_y.saturating_sub(meta.min_y).saturating_add(1);
            let byte_len = (crop_w as usize)
                .checked_mul(crop_h as usize)
                .and_then(|px| px.checked_mul(4))
                .context(loc!(), "Overflow computing outside overlay byte length.")?;
            remapped.staging_byte_offset = u32::try_from(aligned)
                .context(loc!(), "Outside overlay staging offset exceeds u32.")?;
            remapped.staging_byte_len = u32::try_from(byte_len)
                .context(loc!(), "Outside overlay byte length exceeds u32.")?;
            outside_cursor = aligned
                .checked_add(byte_len)
                .context(loc!(), "Overflow advancing outside overlay staging cursor.")?;
            outside_metas.push(remapped);
        }
    }

    Ok(PartitionedVideoQuads {
        inside_dirty_pixels,
        translucent_inside,
        straddles_boundary,
        outside_metas,
        outside_staging_bytes: outside_cursor,
    })
}

/// Builds synthetic full-quadrant [`DirtyQuadMeta`] descriptors covering every
/// `128x128` quadrant overlapping `region` (plus any extra dirty quadrants in
/// `extra_metas`, deduplicated by `(quad_x, quad_y)`), with contiguous 32-byte
/// aligned staging offsets ready for `pack_dirty_tiles.spv`.
pub(crate) fn build_shadow_readback_metas(
    width: u32,
    height: u32,
    region: Option<PendingVideoRefresh>,
    extra_metas: &[DirtyQuadMeta],
) -> Result<(Vec<DirtyQuadMeta>, usize)> {
    let (quad_cols, quad_rows) = quad_grid_dims(width, height);
    let mut selected: HashSet<(u32, u32)> = HashSet::new();

    if let Some(region) = region {
        let (tx0, ty0, tx1, ty1) = match region {
            PendingVideoRefresh::FullSurface => (0, 0, quad_cols, quad_rows),
            PendingVideoRefresh::SubRect(rect) => {
                let x0 = rect.x / QUAD_W;
                let y0 = rect.y / QUAD_H;
                let x1 = rect
                    .x
                    .saturating_add(rect.width)
                    .min(width)
                    .div_ceil(QUAD_W);
                let y1 = rect
                    .y
                    .saturating_add(rect.height)
                    .min(height)
                    .div_ceil(QUAD_H);
                (
                    x0.min(quad_cols),
                    y0.min(quad_rows),
                    x1.min(quad_cols),
                    y1.min(quad_rows),
                )
            },
        };
        for qy in ty0..ty1 {
            for qx in tx0..tx1 {
                selected.insert((qx, qy));
            }
        }
    }
    for meta in extra_metas {
        if meta.quad_x < quad_cols && meta.quad_y < quad_rows {
            selected.insert((meta.quad_x, meta.quad_y));
        }
    }

    let mut coords: Vec<(u32, u32)> = selected.into_iter().collect();
    coords.sort_unstable_by_key(|&(qx, qy)| (qy, qx));

    let mut metas = Vec::with_capacity(coords.len());
    let mut cursor = 0usize;
    for (qx, qy) in coords {
        let x0 = qx.saturating_mul(QUAD_W);
        let y0 = qy.saturating_mul(QUAD_H);
        let qw = width.saturating_sub(x0).min(QUAD_W);
        let qh = height.saturating_sub(y0).min(QUAD_H);
        if qw == 0 || qh == 0 {
            continue;
        }
        let aligned = align_staging_offset(cursor)
            .context(loc!(), "Overflow aligning shadow readback staging offset.")?;
        let byte_len = (qw as usize)
            .checked_mul(qh as usize)
            .and_then(|px| px.checked_mul(4))
            .context(loc!(), "Overflow computing shadow readback byte length.")?;
        metas.push(DirtyQuadMeta {
            quad_x: qx,
            quad_y: qy,
            min_x: 0,
            min_y: 0,
            max_x: qw - 1,
            max_y: qh - 1,
            staging_byte_offset: u32::try_from(aligned)
                .context(loc!(), "Shadow readback staging offset exceeds u32.")?,
            staging_byte_len: u32::try_from(byte_len)
                .context(loc!(), "Shadow readback byte length exceeds u32.")?,
            solid_px: 0,
            flags: 0,
            quad_w: qw,
            quad_h: qh,
            hash0: 0,
            hash1: 0,
            hash2: 0,
            hash3: 0,
        });
        cursor = aligned
            .checked_add(byte_len)
            .context(loc!(), "Overflow advancing shadow readback staging cursor.")?;
    }

    Ok((metas, cursor))
}

/// Outcome of a single Vulkan compute diff/scan/pack execution.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum VulkanFrameOutcome {
    /// Zero quadrants changed relative to the surface's VRAM shadow image;
    /// indirect pack dispatched 0 workgroups and transferred 0 pixel bytes.
    Unchanged,
    /// One or more quadrants changed; carries validated dirty patches and the
    /// compacted staging pixel payload.
    Dirty(VulkanDirtyFrame),
}

/// Maps a DRM `Fourcc` supported by our direct Vulkan compute shader to
/// `(vk::Format, has_alpha)`.
pub(crate) fn vk_format_for_fourcc(fourcc: Fourcc) -> Option<(vk::Format, bool)> {
    match fourcc {
        Fourcc::Argb8888 => Some((vk::Format::B8G8R8A8_UNORM, true)),
        Fourcc::Xrgb8888 => Some((vk::Format::B8G8R8A8_UNORM, false)),
        Fourcc::Abgr8888 => Some((vk::Format::R8G8B8A8_UNORM, true)),
        Fourcc::Xbgr8888 => Some((vk::Format::R8G8B8A8_UNORM, false)),
        _ => None,
    }
}

fn spirv_bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        bail!("Invalid SPIR-V bytecode length {}.", bytes.len());
    }
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect();
    if words[0] != 0x0723_0203 {
        bail!("Invalid SPIR-V magic word {:#010x}.", words[0]);
    }
    Ok(words)
}

fn find_device_local_memory_type(
    memory_type_bits: u32,
    memory_types: &[vk::MemoryType],
) -> Option<u32> {
    for (idx, mem_type) in memory_types.iter().enumerate() {
        if idx >= 32 {
            break;
        }
        if (memory_type_bits & (1u32 << idx)) != 0
            && mem_type
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            return Some(idx as u32);
        }
    }
    for idx in 0..memory_types.len().min(32) {
        if (memory_type_bits & (1u32 << idx)) != 0 {
            return Some(idx as u32);
        }
    }
    None
}

/// Persistently mapped host-visible Vulkan buffer (`HOST_CACHED` preferred,
/// with WC `vmovntdqa` streaming read fallback when non-cached).
struct HostMappedBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    // Safety invariant: `mapped` is non-null, valid for reads/writes of `size`
    // bytes while `memory` remains mapped and no GPU command buffer accessing
    // `buffer` is concurrently executing.
    mapped: NonNull<u8>,
    size: usize,
    is_cached: bool,
    is_coherent: bool,
}

impl HostMappedBuffer {
    fn new(ctx: &VulkanComputeContext, size: usize, usage: vk::BufferUsageFlags) -> Result<Self> {
        let size = size.max(16);
        assert!(
            size <= isize::MAX as usize,
            "HostMappedBuffer size {size} exceeds isize::MAX"
        );
        let buf_info = vk::BufferCreateInfo::default()
            .size(size as vk::DeviceSize)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `ctx.device` is live and `buf_info` has positive size.
        let buffer = unsafe { ctx.device.create_buffer(&buf_info, None) }
            .context(loc!(), "Failed to create Vulkan host-mapped buffer.")?;

        // SAFETY: `buffer` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let Some(choice) = select_staging_memory_type(reqs.memory_type_bits, ctx.memory_types())
        else {
            // SAFETY: `buffer` has no bound memory and belongs to `ctx.device`.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            bail!("No HOST_VISIBLE Vulkan memory type available for staging buffer.");
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(choice.type_index);
        // SAFETY: `choice.type_index` is valid for `ctx.physical_device` and `reqs.size > 0`.
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: `buffer` has no bound memory and belongs to `ctx.device`.
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(anyhow!("Failed to allocate Vulkan staging memory: {err}"));
            },
        };

        // SAFETY: `memory` satisfies `reqs` for `buffer` and offset 0 is aligned.
        if let Err(err) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: destroys newly created `buffer` and `memory` cleanly.
            unsafe {
                ctx.device.destroy_buffer(buffer, None);
                ctx.device.free_memory(memory, None);
            }
            return Err(anyhow!(
                "Failed to bind Vulkan staging buffer memory: {err}"
            ));
        }

        // SAFETY: `memory` has `HOST_VISIBLE` and is not currently mapped.
        let raw_ptr = match unsafe {
            ctx.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        } {
            Ok(ptr) => ptr,
            Err(err) => {
                // SAFETY: destroys newly created `buffer` and `memory` cleanly.
                unsafe {
                    ctx.device.destroy_buffer(buffer, None);
                    ctx.device.free_memory(memory, None);
                }
                return Err(anyhow!("Failed to map Vulkan staging memory: {err}"));
            },
        };

        let Some(mapped) = NonNull::new(raw_ptr.cast::<u8>()) else {
            // SAFETY: unmaps and frees newly created resources on unexpected null map.
            unsafe {
                ctx.device.unmap_memory(memory);
                ctx.device.destroy_buffer(buffer, None);
                ctx.device.free_memory(memory, None);
            }
            bail!("vkMapMemory returned null pointer.");
        };

        Ok(Self {
            buffer,
            memory,
            mapped,
            size,
            is_cached: choice.is_cached,
            is_coherent: choice.is_coherent,
        })
    }

    fn flush_if_needed(&self, device: &ash::Device) -> Result<()> {
        if self.is_coherent {
            return Ok(());
        }
        let range = [vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: `self.memory` is currently mapped from offset 0 to `WHOLE_SIZE`.
        unsafe { device.flush_mapped_memory_ranges(&range) }.context(
            loc!(),
            "Failed to flush non-coherent Vulkan staging memory.",
        )
    }

    fn invalidate_if_needed(&self, device: &ash::Device) -> Result<()> {
        if self.is_coherent {
            return Ok(());
        }
        let range = [vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: `self.memory` is currently mapped from offset 0 to `WHOLE_SIZE`.
        unsafe { device.invalidate_mapped_memory_ranges(&range) }.context(
            loc!(),
            "Failed to invalidate non-coherent Vulkan staging memory.",
        )
    }

    /// Writes `bytes` at byte offset 0 into the mapped buffer while idle.
    ///
    /// # Safety
    /// Caller must ensure no GPU command buffer is concurrently accessing
    /// `self.buffer`.
    unsafe fn write_bytes(&mut self, device: &ash::Device, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        assert!(
            bytes.len() <= self.size,
            "HostMappedBuffer write {} exceeds size {}",
            bytes.len(),
            self.size
        );
        // SAFETY:
        // Operation: `slice::from_raw_parts_mut(self.mapped.as_ptr(), bytes.len())`.
        // Contract: pointer must be non-null, aligned for `u8` (1), valid for
        // reads/writes of `bytes.len()` bytes in one live allocation, with
        // exclusive access for the lifetime of the slice.
        // Evidence:
        // - `self.mapped` is `NonNull<u8>` pointing to a live `self.size`-byte
        //   mapped Vulkan allocation (`bytes.len() <= self.size <= isize::MAX`).
        // - `&mut self` guarantees exclusive Rust access, and caller's `# Safety`
        //   precondition guarantees no concurrent GPU access.
        let dst = unsafe { slice::from_raw_parts_mut(self.mapped.as_ptr(), bytes.len()) };
        dst.copy_from_slice(bytes);
        self.flush_if_needed(device)
    }

    /// Copies `len` bytes from byte offset 0 into `dst` after GPU completion,
    /// using normal WB copies when `use_cached_copy` is `true` and the WC
    /// streaming reader (`vmovntdqa` / `movntdqa`) when `false`.
    ///
    /// # Safety
    /// Caller must ensure all GPU writes to `self.buffer` have completed (fence
    /// signaled + host visibility barrier) and no GPU work concurrently writes
    /// to `self.buffer`.
    unsafe fn read_bytes(
        &self,
        device: &ash::Device,
        dst: &mut [u8],
        use_cached_copy: bool,
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        assert!(
            dst.len() <= self.size,
            "HostMappedBuffer read {} exceeds size {}",
            dst.len(),
            self.size
        );
        self.invalidate_if_needed(device)?;
        // SAFETY:
        // Operation: `slice::from_raw_parts(self.mapped.as_ptr(), dst.len())`.
        // Contract: pointer must be non-null, aligned for `u8` (1), valid for
        // reads of `dst.len()` initialized bytes in one live allocation, with
        // no concurrent mutation for the lifetime of the slice.
        // Evidence:
        // - `self.mapped` is a live `self.size`-byte mapped Vulkan allocation
        //   (`dst.len() <= self.size <= isize::MAX`).
        // - Caller's `# Safety` precondition guarantees GPU writes have
        //   completed and memory was invalidated above if non-coherent.
        let src = unsafe { slice::from_raw_parts(self.mapped.as_ptr(), dst.len()) };
        read_staging_bytes(src, dst, use_cached_copy);
        Ok(())
    }

    /// Reads a single `Pod` struct from byte offset 0 after GPU completion.
    ///
    /// # Safety
    /// Caller must ensure all GPU writes to `self.buffer` have completed and no
    /// GPU work concurrently accesses `self.buffer`.
    unsafe fn read_pod<T: Pod>(&self, device: &ash::Device) -> Result<T> {
        let mut out = T::zeroed();
        // SAFETY: delegates directly to `self.read_bytes` with the identical
        // GPU-idle precondition; `bytemuck::bytes_of_mut` yields a valid
        // `size_of::<T>()` byte slice for `Pod` `T`.
        unsafe { self.read_bytes(device, bytemuck::bytes_of_mut(&mut out), self.is_cached) }?;
        Ok(out)
    }

    /// Reads `count` contiguous `Pod` elements from byte offset 0 after GPU completion.
    ///
    /// # Safety
    /// Caller must ensure all GPU writes to `self.buffer` have completed and no
    /// GPU work concurrently accesses `self.buffer`.
    unsafe fn read_pod_vec<T: Pod>(&self, device: &ash::Device, count: usize) -> Result<Vec<T>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![T::zeroed(); count];
        // SAFETY: delegates directly to `self.read_bytes` with the identical
        // GPU-idle precondition; `bytemuck::cast_slice_mut` yields a valid
        // `count * size_of::<T>()` byte slice for `Pod` `T`.
        unsafe { self.read_bytes(device, bytemuck::cast_slice_mut(&mut out), self.is_cached) }?;
        Ok(out)
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY:
        // Operation: `unmap_memory`, `destroy_buffer`, `free_memory`.
        // Contract: no GPU command buffer may still reference `self.buffer` or
        // `self.memory`, and each handle must be destroyed once.
        // Evidence: caller either waited on `device_wait_idle` / fence or is
        // tearing down idle resources; `self` is consumed by value.
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Per-surface VRAM shadow image (`VK_FORMAT_B8G8R8A8_UNORM`,
/// `STORAGE | TRANSFER_DST | TRANSFER_SRC`, viewed as `VK_FORMAT_R32_UINT` for
/// compute `uimage2D` read/write).
struct SurfaceShadowImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    r32ui_view: vk::ImageView,
    width: u32,
    height: u32,
    format: BufferFormat,
    generation: u64,
    layout: vk::ImageLayout,
    initialized: bool,
}

impl SurfaceShadowImage {
    fn new(
        ctx: &VulkanComputeContext,
        width: u32,
        height: u32,
        format: BufferFormat,
        generation: u64,
    ) -> Result<Self> {
        let view_formats = [vk::Format::B8G8R8A8_UNORM, vk::Format::R32_UINT];
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let image_info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::B8G8R8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut format_list);

        // SAFETY: `ctx.device` is live, `width`/`height` are positive, and
        // `view_formats` (`B8G8R8A8_UNORM` + `R32_UINT`) are format-compatible
        // 32-bit formats with `EXTENDED_USAGE` allowing `R32_UINT` storage views.
        let image = unsafe { ctx.device.create_image(&image_info, None) }
            .context(loc!(), "Failed to create per-surface Vulkan shadow image.")?;

        // SAFETY: `image` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let Some(mem_type_idx) =
            find_device_local_memory_type(reqs.memory_type_bits, ctx.memory_types())
        else {
            // SAFETY: destroys newly created `image` with no bound memory.
            unsafe { ctx.device.destroy_image(image, None) };
            bail!("No suitable Vulkan memory type for VRAM shadow image.");
        };

        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type_idx)
            .push_next(&mut dedicated);
        // SAFETY: `mem_type_idx` satisfies `reqs` and `image` is live.
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: destroys newly created `image`.
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(anyhow!("Failed to allocate VRAM shadow memory: {err}"));
            },
        };

        // SAFETY: `memory` satisfies `reqs` for `image`.
        if let Err(err) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
            // SAFETY: destroys newly created `image` and `memory`.
            unsafe {
                ctx.device.destroy_image(image, None);
                ctx.device.free_memory(memory, None);
            }
            return Err(anyhow!("Failed to bind VRAM shadow image memory: {err}"));
        }

        let mut view_usage =
            vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R32_UINT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .push_next(&mut view_usage);
        // SAFETY: `image` was created with `MUTABLE_FORMAT | EXTENDED_USAGE`
        // including `R32_UINT` in its format list, and `R32_UINT` has mandatory
        // `STORAGE_IMAGE_BIT` support on all Vulkan 1.2 devices.
        let r32ui_view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                // SAFETY: destroys newly created `image` and `memory`.
                unsafe {
                    ctx.device.destroy_image(image, None);
                    ctx.device.free_memory(memory, None);
                }
                return Err(anyhow!(
                    "Failed to create R32_UINT storage view for VRAM shadow: {err}"
                ));
            },
        };

        Ok(Self {
            image,
            memory,
            r32ui_view,
            width,
            height,
            format,
            generation,
            layout: vk::ImageLayout::UNDEFINED,
            initialized: false,
        })
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: caller guarantees the GPU is idle with respect to this
        // surface's shadow image; handles are destroyed in reverse order once.
        unsafe {
            device.destroy_image_view(self.r32ui_view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Cached `VkImage` + bound `VkDeviceMemory`(s) + `VkImageView` imported from
/// a Linux DMA-BUF via `VK_EXT_external_memory_dma_buf` +
/// `VK_EXT_image_drm_format_modifier` + `VK_KHR_external_memory_fd`.
struct ImportedDmabufImage {
    image: vk::Image,
    memories: Vec<vk::DeviceMemory>,
    view: vk::ImageView,
    width: u32,
    height: u32,
    y_inverted: bool,
}

impl ImportedDmabufImage {
    fn destroy(self, device: &ash::Device) {
        // SAFETY: caller guarantees no command buffer references this image
        // (worker submits synchronously and waits on fence before returning).
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            for mem in self.memories {
                device.free_memory(mem, None);
            }
        }
    }
}

fn dup_fd_cloexec(fd: BorrowedFd<'_>) -> Result<OwnedFd> {
    fd.try_clone_to_owned().context(
        loc!(),
        "Failed to duplicate DMA-BUF plane fd for Vulkan import.",
    )
}

fn query_drm_modifier_props(
    ctx: &VulkanComputeContext,
    vk_format: vk::Format,
    modifier: u64,
) -> Option<vk::DrmFormatModifierPropertiesEXT> {
    let mut list_count = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut props2 = vk::FormatProperties2::default().push_next(&mut list_count);
    // SAFETY: `ctx.physical_device` advertises `VK_EXT_image_drm_format_modifier`.
    unsafe {
        ctx.instance.get_physical_device_format_properties2(
            ctx.physical_device,
            vk_format,
            &mut props2,
        );
    }
    let count = list_count.drm_format_modifier_count as usize;
    if count == 0 {
        return None;
    }
    let mut entries = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
        .drm_format_modifier_properties(&mut entries);
    let mut props2_fill = vk::FormatProperties2::default().push_next(&mut list);
    // SAFETY: `entries` is live with length `count` matching the prior query.
    unsafe {
        ctx.instance.get_physical_device_format_properties2(
            ctx.physical_device,
            vk_format,
            &mut props2_fill,
        );
    }
    entries
        .into_iter()
        .find(|p| p.drm_format_modifier == modifier)
}

fn planes_are_disjoint(dmabuf: &Dmabuf) -> bool {
    if dmabuf.num_planes() <= 1 {
        return false;
    }
    let mut ids = HashSet::new();
    for handle in dmabuf.handles() {
        let Ok(st) = stat::fstat(handle) else {
            return true;
        };
        ids.insert((st.st_dev, st.st_ino));
    }
    ids.len() > 1
}

fn import_dmabuf_vk_image(
    ctx: &VulkanComputeContext,
    dmabuf: &Dmabuf,
) -> Result<ImportedDmabufImage> {
    if !ctx.supports_dmabuf_import {
        bail!("Vulkan context was initialized without DMA-BUF import extensions.");
    }
    let ext_mem_fd = ctx
        .external_memory_fd
        .as_ref()
        .context(loc!(), "VK_KHR_external_memory_fd device table missing.")?;

    let fmt = dmabuf.format();
    let Some((vk_format, _has_alpha)) = vk_format_for_fourcc(fmt.code) else {
        bail!(
            "DRM FourCC {:?} is not directly supported by Vulkan compute path.",
            fmt.code
        );
    };
    if fmt.modifier == Modifier::Invalid {
        bail!("DRM_FORMAT_MOD_INVALID cannot be imported via explicit modifier layout.");
    }
    let modifier_u64 = u64::from(fmt.modifier);
    let mod_props =
        query_drm_modifier_props(ctx, vk_format, modifier_u64).with_context(loc!(), || {
            format!(
                "Vulkan device does not support format {} with DRM modifier {modifier_u64:#x}.",
                vk_format.as_raw()
            )
        })?;
    if !mod_props
        .drm_format_modifier_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
    {
        bail!(
            "Vulkan format {} with modifier {modifier_u64:#x} lacks SAMPLED_IMAGE support.",
            vk_format.as_raw()
        );
    }

    let num_planes = dmabuf.num_planes();
    if num_planes == 0 || num_planes != mod_props.drm_format_modifier_plane_count as usize {
        bail!(
            "DMA-BUF plane count {num_planes} does not match Vulkan modifier plane count {}.",
            mod_props.drm_format_modifier_plane_count
        );
    }

    let size = dmabuf.size();
    let width = u32::try_from(size.w).context(loc!(), "Negative DMA-BUF width.")?;
    let height = u32::try_from(size.h).context(loc!(), "Negative DMA-BUF height.")?;
    if width == 0 || height == 0 {
        bail!("Zero DMA-BUF dimension {width}x{height}.");
    }

    let disjoint = planes_are_disjoint(dmabuf);
    if disjoint
        && !mod_props
            .drm_format_modifier_tiling_features
            .contains(vk::FormatFeatureFlags::DISJOINT)
    {
        bail!(
            "Multi-plane disjoint DMA-BUF requires VK_FORMAT_FEATURE_DISJOINT_BIT for modifier {modifier_u64:#x}."
        );
    }

    let plane_layouts: Vec<vk::SubresourceLayout> = dmabuf
        .offsets()
        .zip(dmabuf.strides())
        .map(|(offset, stride)| vk::SubresourceLayout {
            offset: u64::from(offset),
            size: 0,
            row_pitch: u64::from(stride),
            array_pitch: 0,
            depth_pitch: 0,
        })
        .collect();

    let mut ext_image_info = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut mod_create_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(modifier_u64)
        .plane_layouts(&plane_layouts);
    let image_flags = if disjoint {
        vk::ImageCreateFlags::DISJOINT
    } else {
        vk::ImageCreateFlags::empty()
    };
    let image_info = vk::ImageCreateInfo::default()
        .flags(image_flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut ext_image_info)
        .push_next(&mut mod_create_info);

    // SAFETY: `ctx.device` has `VK_EXT_image_drm_format_modifier` and
    // `VK_EXT_external_memory_dma_buf`; `plane_layouts` count matches the
    // modifier's queried plane count and all chained structs remain live.
    let image = unsafe { ctx.device.create_image(&image_info, None) }
        .context(loc!(), "Failed to create DMA-BUF VkImage.")?;

    let handles: Vec<BorrowedFd<'_>> = dmabuf.handles().collect();
    let mut memories = Vec::with_capacity(if disjoint { num_planes } else { 1 });

    let bind_res: Result<()> = (|| {
        if !disjoint {
            let dup_fd = dup_fd_cloexec(handles[0])?;
            let mut fd_props = vk::MemoryFdPropertiesKHR::default();
            // SAFETY: `dup_fd` is a valid open DMA-BUF fd and `ext_mem_fd` is live.
            unsafe {
                ext_mem_fd.get_memory_fd_properties(
                    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                    dup_fd.as_raw_fd(),
                    &mut fd_props,
                )
            }
            .context(loc!(), "vkGetMemoryFdPropertiesKHR failed for DMA-BUF fd.")?;

            let req_info = vk::ImageMemoryRequirementsInfo2::default().image(image);
            let mut reqs2 = vk::MemoryRequirements2::default();
            // SAFETY: `image` belongs to `ctx.device`.
            unsafe {
                ctx.device
                    .get_image_memory_requirements2(&req_info, &mut reqs2);
            }
            let type_bits = reqs2.memory_requirements.memory_type_bits & fd_props.memory_type_bits;
            if type_bits == 0 {
                bail!("No compatible Vulkan memory type for imported DMA-BUF fd.");
            }
            let mem_type_idx = type_bits.trailing_zeros();

            let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                .fd(dup_fd.as_raw_fd());
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs2.memory_requirements.size)
                .memory_type_index(mem_type_idx)
                .push_next(&mut import_info)
                .push_next(&mut dedicated);
            // SAFETY:
            // Operation: `ctx.device.allocate_memory(&alloc_info, None)`.
            // Contract from `VK_KHR_external_memory_fd`: `dup_fd` is a valid
            // DMA-BUF fd; Vulkan assumes ownership of `dup_fd` if and only if
            // `allocate_memory` returns `VK_SUCCESS`.
            // Evidence: on `Ok(mem)` we immediately disarm Rust's `OwnedFd` via
            // `into_raw_fd()`, preventing double-close; on `Err`, `dup_fd`
            // drops normally and closes the duplicated fd without leaking.
            let mem = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
                .context(loc!(), "Failed to import DMA-BUF fd into VkDeviceMemory.")?;
            let _ = dup_fd.into_raw_fd();
            memories.push(mem);

            // SAFETY: `mem` satisfies `reqs2` for `image`.
            unsafe { ctx.device.bind_image_memory(image, mem, 0) }
                .context(loc!(), "Failed to bind imported DMA-BUF VkImage memory.")?;
        } else {
            let plane_aspects = [
                vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
                vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
            ];
            let mut bind_plane_infos = Vec::with_capacity(num_planes);
            for (plane_idx, &handle) in handles.iter().enumerate() {
                let aspect = plane_aspects[plane_idx];
                let dup_fd = dup_fd_cloexec(handle)?;
                let mut fd_props = vk::MemoryFdPropertiesKHR::default();
                // SAFETY: `dup_fd` is a valid open DMA-BUF fd.
                unsafe {
                    ext_mem_fd.get_memory_fd_properties(
                        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                        dup_fd.as_raw_fd(),
                        &mut fd_props,
                    )
                }
                .context(loc!(), "vkGetMemoryFdPropertiesKHR failed for plane fd.")?;

                let mut plane_req =
                    vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect(aspect);
                let req_info = vk::ImageMemoryRequirementsInfo2::default()
                    .image(image)
                    .push_next(&mut plane_req);
                let mut reqs2 = vk::MemoryRequirements2::default();
                // SAFETY: `image` was created with `DISJOINT` and `aspect` matches plane index.
                unsafe {
                    ctx.device
                        .get_image_memory_requirements2(&req_info, &mut reqs2);
                }
                let type_bits =
                    reqs2.memory_requirements.memory_type_bits & fd_props.memory_type_bits;
                if type_bits == 0 {
                    bail!(
                        "No compatible Vulkan memory type for disjoint DMA-BUF plane {plane_idx}."
                    );
                }
                let mem_type_idx = type_bits.trailing_zeros();

                let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                    .fd(dup_fd.as_raw_fd());
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let alloc_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs2.memory_requirements.size)
                    .memory_type_index(mem_type_idx)
                    .push_next(&mut import_info)
                    .push_next(&mut dedicated);
                // SAFETY: same Vulkan fd ownership transfer contract as above;
                // `into_raw_fd()` runs strictly on `Ok(mem)`.
                let mem = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
                    .context(loc!(), "Failed to import disjoint DMA-BUF plane memory.")?;
                let _ = dup_fd.into_raw_fd();
                memories.push(mem);
                bind_plane_infos.push(vk::BindImagePlaneMemoryInfo::default().plane_aspect(aspect));
            }
            let bind_infos: Vec<vk::BindImageMemoryInfo<'_>> = memories
                .iter()
                .zip(bind_plane_infos.iter_mut())
                .map(|(&mem, plane_info)| {
                    vk::BindImageMemoryInfo::default()
                        .image(image)
                        .memory(mem)
                        .memory_offset(0)
                        .push_next(plane_info)
                })
                .collect();
            // SAFETY: every plane `0..num_planes` is bound with matching memory
            // and `BindImagePlaneMemoryInfo`.
            unsafe { ctx.device.bind_image_memory2(&bind_infos) }
                .context(loc!(), "vkBindImageMemory2 failed for disjoint DMA-BUF.")?;
        }
        Ok(())
    })();

    if let Err(err) = bind_res {
        // SAFETY: destroys partially created image and already-imported memories.
        unsafe {
            ctx.device.destroy_image(image, None);
            for mem in memories {
                ctx.device.free_memory(mem, None);
            }
        }
        return Err(err);
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk_format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `image` is bound and `vk_format` matches its creation format.
    let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
        Ok(v) => v,
        Err(err) => {
            // SAFETY: destroys image and imported memories cleanly.
            unsafe {
                ctx.device.destroy_image(image, None);
                for mem in memories {
                    ctx.device.free_memory(mem, None);
                }
            }
            return Err(anyhow!("Failed to create VkImageView for DMA-BUF: {err}"));
        },
    };

    Ok(ImportedDmabufImage {
        image,
        memories,
        view,
        width,
        height,
        y_inverted: dmabuf.y_inverted(),
    })
}

fn create_compute_pipeline(
    device: &ash::Device,
    spv_bytes: &[u8],
    pipeline_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline> {
    let words = spirv_bytes_to_words(spv_bytes)?;
    let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: `words` is a validated aligned `u32` SPIR-V stream and `device` is live.
    let module = unsafe { device.create_shader_module(&module_info, None) }
        .context(loc!(), "Failed to create Vulkan shader module from SPIR-V.")?;

    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let create_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(pipeline_layout);

    // SAFETY: `module` and `pipeline_layout` belong to `device`, and entry point
    // `main` exists in our compiled compute shader.
    let res =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[create_info], None) };
    // SAFETY: Vulkan allows destroying `VkShaderModule` immediately after
    // `vkCreateComputePipelines` returns.
    unsafe { device.destroy_shader_module(module, None) };

    match res {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, err)) => Err(anyhow!("Failed to create Vulkan compute pipeline: {err}")),
    }
}

/// Complete Vulkan compute DMA-BUF diff/scan/pack engine owned exclusively by
/// the readback worker thread (or test harness).
pub(crate) struct VulkanComputeEngine {
    diff_set_layout: vk::DescriptorSetLayout,
    pack_set_layout: vk::DescriptorSetLayout,
    diff_pipeline_layout: vk::PipelineLayout,
    pack_pipeline_layout: vk::PipelineLayout,
    diff_pipeline: vk::Pipeline,
    pack_pipeline: vk::Pipeline,
    bgra_to_nv12: BgraToNv12Pipeline,
    descriptor_pool: vk::DescriptorPool,
    diff_set: vk::DescriptorSet,
    pack_set: vk::DescriptorSet,
    indirect_buf: Option<HostMappedBuffer>,
    damage_buf: Option<HostMappedBuffer>,
    dirty_meta_buf: Option<HostMappedBuffer>,
    staging_buf: Option<HostMappedBuffer>,
    dirty_meta_cap: usize,
    staging_cap_bytes: usize,
    poisoned: bool,
    shadows: HashMap<WlSurfaceId, SurfaceShadowImage>,
    video_sessions: HashMap<WlSurfaceId, VulkanVideoEncoderSession>,
    import_cache: ImageImportCache<WeakDmabuf, ImportedDmabufImage>,
    // Drop-order invariant: `ctx` is declared LAST and all Vulkan child handles
    // above are explicitly destroyed inside `Drop::drop` before `ctx` drops.
    ctx: VulkanComputeContext,
}

impl VulkanComputeEngine {
    /// Initializes the Vulkan compute pipelines and reusable host-visible
    /// staging/metadata buffers on `ctx`.
    pub(crate) fn new(ctx: VulkanComputeContext) -> Result<Self> {
        let diff_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let diff_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&diff_bindings);
        // SAFETY: `ctx.device` is live and `diff_bindings` matches `diff_and_scan.comp`.
        let diff_set_layout = unsafe {
            ctx.device
                .create_descriptor_set_layout(&diff_layout_info, None)
        }
        .context(
            loc!(),
            "Failed to create diff_and_scan descriptor set layout.",
        )?;

        let pack_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let pack_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&pack_bindings);
        // SAFETY: `ctx.device` is live and `pack_bindings` matches `pack_dirty_tiles.comp`.
        let pack_set_layout = match unsafe {
            ctx.device
                .create_descriptor_set_layout(&pack_layout_info, None)
        } {
            Ok(l) => l,
            Err(err) => {
                // SAFETY: destroys only already-created layout.
                unsafe {
                    ctx.device
                        .destroy_descriptor_set_layout(diff_set_layout, None)
                };
                return Err(anyhow!(
                    "Failed to create pack_dirty_tiles descriptor set layout: {err}"
                ));
            },
        };

        let diff_pc_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(mem::size_of::<DiffScanPushConstants>() as u32)];
        let diff_set_layouts = [diff_set_layout];
        let diff_pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&diff_set_layouts)
            .push_constant_ranges(&diff_pc_ranges);
        // SAFETY: `diff_set_layout` belongs to `ctx.device`.
        let diff_pipeline_layout =
            match unsafe { ctx.device.create_pipeline_layout(&diff_pl_info, None) } {
                Ok(l) => l,
                Err(err) => {
                    // SAFETY: destroys initialized layouts on init error.
                    unsafe {
                        ctx.device
                            .destroy_descriptor_set_layout(pack_set_layout, None);
                        ctx.device
                            .destroy_descriptor_set_layout(diff_set_layout, None);
                    }
                    return Err(anyhow!(
                        "Failed to create diff_and_scan pipeline layout: {err}"
                    ));
                },
            };

        let pack_pc_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(mem::size_of::<PackPushConstants>() as u32)];
        let pack_set_layouts = [pack_set_layout];
        let pack_pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&pack_set_layouts)
            .push_constant_ranges(&pack_pc_ranges);
        // SAFETY: `pack_set_layout` belongs to `ctx.device`.
        let pack_pipeline_layout =
            match unsafe { ctx.device.create_pipeline_layout(&pack_pl_info, None) } {
                Ok(l) => l,
                Err(err) => {
                    // SAFETY: destroys initialized layouts on init error.
                    unsafe {
                        ctx.device
                            .destroy_pipeline_layout(diff_pipeline_layout, None);
                        ctx.device
                            .destroy_descriptor_set_layout(pack_set_layout, None);
                        ctx.device
                            .destroy_descriptor_set_layout(diff_set_layout, None);
                    }
                    return Err(anyhow!(
                        "Failed to create pack_dirty_tiles pipeline layout: {err}"
                    ));
                },
            };

        let diff_pipeline =
            match create_compute_pipeline(&ctx.device, DIFF_AND_SCAN_SPV, diff_pipeline_layout) {
                Ok(p) => p,
                Err(err) => {
                    // SAFETY: destroys initialized layouts on init error.
                    unsafe {
                        ctx.device
                            .destroy_pipeline_layout(pack_pipeline_layout, None);
                        ctx.device
                            .destroy_pipeline_layout(diff_pipeline_layout, None);
                        ctx.device
                            .destroy_descriptor_set_layout(pack_set_layout, None);
                        ctx.device
                            .destroy_descriptor_set_layout(diff_set_layout, None);
                    }
                    return Err(err);
                },
            };

        let pack_pipeline = match create_compute_pipeline(
            &ctx.device,
            PACK_DIRTY_TILES_SPV,
            pack_pipeline_layout,
        ) {
            Ok(p) => p,
            Err(err) => {
                // SAFETY: destroys initialized handles on init error.
                unsafe {
                    ctx.device.destroy_pipeline(diff_pipeline, None);
                    ctx.device
                        .destroy_pipeline_layout(pack_pipeline_layout, None);
                    ctx.device
                        .destroy_pipeline_layout(diff_pipeline_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(pack_set_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(diff_set_layout, None);
                }
                return Err(err);
            },
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(2),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(5),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(2)
            .pool_sizes(&pool_sizes);
        // SAFETY: `ctx.device` is live and `pool_sizes` covers both descriptor sets.
        let descriptor_pool = match unsafe { ctx.device.create_descriptor_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(err) => {
                // SAFETY: destroys initialized handles on init error.
                unsafe {
                    ctx.device.destroy_pipeline(pack_pipeline, None);
                    ctx.device.destroy_pipeline(diff_pipeline, None);
                    ctx.device
                        .destroy_pipeline_layout(pack_pipeline_layout, None);
                    ctx.device
                        .destroy_pipeline_layout(diff_pipeline_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(pack_set_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(diff_set_layout, None);
                }
                return Err(anyhow!("Failed to create Vulkan descriptor pool: {err}"));
            },
        };

        let both_layouts = [diff_set_layout, pack_set_layout];
        let set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&both_layouts);
        // SAFETY: `descriptor_pool` has capacity for both `diff_set_layout` and
        // `pack_set_layout`.
        let sets = match unsafe { ctx.device.allocate_descriptor_sets(&set_alloc_info) } {
            Ok(s) => s,
            Err(err) => {
                // SAFETY: destroys initialized handles on init error.
                unsafe {
                    ctx.device.destroy_descriptor_pool(descriptor_pool, None);
                    ctx.device.destroy_pipeline(pack_pipeline, None);
                    ctx.device.destroy_pipeline(diff_pipeline, None);
                    ctx.device
                        .destroy_pipeline_layout(pack_pipeline_layout, None);
                    ctx.device
                        .destroy_pipeline_layout(diff_pipeline_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(pack_set_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(diff_set_layout, None);
                }
                return Err(anyhow!("Failed to allocate Vulkan descriptor sets: {err}"));
            },
        };

        let bgra_to_nv12_words = spirv_bytes_to_words(BGRA_TO_NV12_SPV)?;
        let bgra_to_nv12 = match BgraToNv12Pipeline::new(&ctx.device, &bgra_to_nv12_words) {
            Ok(p) => p,
            Err(err) => {
                // SAFETY: destroys initialized handles on init error.
                unsafe {
                    ctx.device.destroy_descriptor_pool(descriptor_pool, None);
                    ctx.device.destroy_pipeline(pack_pipeline, None);
                    ctx.device.destroy_pipeline(diff_pipeline, None);
                    ctx.device
                        .destroy_pipeline_layout(pack_pipeline_layout, None);
                    ctx.device
                        .destroy_pipeline_layout(diff_pipeline_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(pack_set_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(diff_set_layout, None);
                }
                return Err(err);
            },
        };

        let mut engine = Self {
            diff_set_layout,
            pack_set_layout,
            diff_pipeline_layout,
            pack_pipeline_layout,
            diff_pipeline,
            pack_pipeline,
            bgra_to_nv12,
            descriptor_pool,
            diff_set: sets[0],
            pack_set: sets[1],
            indirect_buf: None,
            damage_buf: None,
            dirty_meta_buf: None,
            staging_buf: None,
            dirty_meta_cap: 0,
            staging_cap_bytes: 0,
            poisoned: false,
            shadows: HashMap::new(),
            video_sessions: HashMap::new(),
            import_cache: ImageImportCache::new(MAX_IMPORT_CACHE_ENTRIES),
            ctx,
        };

        engine.indirect_buf = Some(HostMappedBuffer::new(
            &engine.ctx,
            mem::size_of::<IndirectDispatchHeader>(),
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
        )?);
        engine.damage_buf = Some(HostMappedBuffer::new(
            &engine.ctx,
            MAX_DAMAGE_RECTS * mem::size_of::<DamageRectGpu>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);
        engine.ensure_frame_buffers(64, 256 * 1024)?;

        Ok(engine)
    }

    #[inline]
    pub(crate) fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    #[inline]
    pub(crate) fn hw_video_encode_codecs(&self) -> &[VideoCodec] {
        self.ctx.hw_video_encode_codecs()
    }

    #[inline]
    pub(crate) fn hw_video_codec_caps(&self, codec: VideoCodec) -> Option<&VideoEncodeCodecCaps> {
        self.ctx
            .video_encode
            .as_ref()
            .and_then(|v| v.caps_for(codec))
    }

    #[inline]
    pub(crate) fn staging_is_cached(&self) -> bool {
        self.staging_buf.as_ref().is_some_and(|b| b.is_cached)
    }

    /// Returns whether the Vulkan device/command buffer became poisoned (e.g.
    /// `VK_ERROR_DEVICE_LOST` or fence wait timeout) and must be torn down.
    #[inline]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn shadow_count(&self) -> usize {
        self.shadows.len()
    }

    fn ensure_frame_buffers(&mut self, min_quads: usize, min_staging_bytes: usize) -> Result<()> {
        let needed_quads = min_quads.max(64);
        if needed_quads > u32::MAX as usize {
            bail!("DirtyQuadMeta count {needed_quads} exceeds u32 push-constant limit.");
        }
        if self.dirty_meta_buf.is_none() || self.dirty_meta_cap < needed_quads {
            let cap = needed_quads
                .checked_next_power_of_two()
                .filter(|&c| c <= u32::MAX as usize)
                .unwrap_or(needed_quads);
            let byte_size = cap
                .checked_mul(mem::size_of::<DirtyQuadMeta>())
                .context(loc!(), "DirtyQuadMeta buffer size overflow.")?;
            let new_buf =
                HostMappedBuffer::new(&self.ctx, byte_size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            if let Some(old) = self.dirty_meta_buf.replace(new_buf) {
                old.destroy(&self.ctx.device);
            }
            self.dirty_meta_cap = cap;
        }

        let needed_staging = min_staging_bytes.max(64 * 1024);
        if needed_staging > u32::MAX as usize {
            bail!("Staging capacity {needed_staging} exceeds u32 push-constant limit.");
        }
        if self.staging_buf.is_none() || self.staging_cap_bytes < needed_staging {
            let cap = needed_staging
                .checked_next_power_of_two()
                .filter(|&c| c <= u32::MAX as usize)
                .unwrap_or(needed_staging);
            let new_buf =
                HostMappedBuffer::new(&self.ctx, cap, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            if let Some(old) = self.staging_buf.replace(new_buf) {
                old.destroy(&self.ctx.device);
            }
            self.staging_cap_bytes = cap;
        }

        Ok(())
    }

    /// Destroys `surface_id`'s per-surface VRAM shadow image and any active
    /// hardware video encoder session (called on surface unmap, switch to
    /// `wl_shm`, readback failure, or surface destruction).
    pub(crate) fn destroy_surface(&mut self, surface_id: WlSurfaceId) {
        if let Some(mut session) = self.video_sessions.remove(&surface_id) {
            session.destroy(&self.ctx);
        }
        if let Some(shadow) = self.shadows.remove(&surface_id) {
            shadow.destroy(&self.ctx.device);
        }
    }

    /// Destroys only `surface_id`'s hardware video encoder session while
    /// keeping its VRAM shadow image intact.
    pub(crate) fn drop_video_session(&mut self, surface_id: WlSurfaceId) {
        if let Some(mut session) = self.video_sessions.remove(&surface_id) {
            session.destroy(&self.ctx);
        }
    }

    /// Evicts a destroyed `wl_buffer`'s cached `VkImage` immediately.
    pub(crate) fn evict_buffer(&mut self, weak: &WeakDmabuf) {
        if let Some(imported) = self.import_cache.remove(weak) {
            imported.destroy(&self.ctx.device);
        }
    }

    fn prune_expired_imports(&mut self) {
        let expired = self
            .import_cache
            .retain_and_collect_evicted(|weak| weak.upgrade().is_some());
        for imported in expired {
            imported.destroy(&self.ctx.device);
        }
    }

    fn ensure_surface_shadow(
        &mut self,
        surface_id: WlSurfaceId,
        width: u32,
        height: u32,
        format: BufferFormat,
        generation: u64,
    ) -> Result<()> {
        let needs_recreate = match self.shadows.get(&surface_id) {
            Some(existing) => existing.width != width || existing.height != height,
            None => true,
        };
        if needs_recreate {
            if let Some(old) = self.shadows.remove(&surface_id) {
                old.destroy(&self.ctx.device);
            }
            let created = SurfaceShadowImage::new(&self.ctx, width, height, format, generation)?;
            self.shadows.insert(surface_id, created);
            return Ok(());
        }
        let shadow = self
            .shadows
            .get_mut(&surface_id)
            .expect("checked exists above");
        if shadow.format != format || shadow.generation != generation {
            shadow.format = format;
            shadow.generation = generation;
            shadow.initialized = false;
        }
        Ok(())
    }

    /// Executes `diff_and_scan.spv` followed by `vkCmdDispatchIndirect`
    /// `pack_dirty_tiles.spv` against `src_image`/`src_view` and the surface's
    /// VRAM shadow image, optionally waiting on `acquire_sync_fd` on the GPU
    /// and signaling `release_point` immediately once the GPU fence completes.
    #[allow(clippy::too_many_arguments)]
    fn run_diff_and_pack(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        src_image: vk::Image,
        src_view: vk::ImageView,
        src_is_external_dmabuf: bool,
        width: u32,
        height: u32,
        format: BufferFormat,
        y_inverted: bool,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        release_point: &mut Option<WprsSyncobjPoint>,
        override_use_cached_copy: Option<bool>,
    ) -> Result<VulkanFrameOutcome> {
        if self.poisoned {
            bail!("Vulkan compute engine is poisoned after a prior device/fence error.");
        }

        let (quad_cols, quad_rows) = quad_grid_dims(width, height);
        let max_quads = (quad_cols as usize)
            .checked_mul(quad_rows as usize)
            .context(loc!(), "Quadrant grid count overflow.")?;
        let max_staging = max_staging_bytes_for_frame(width, height)
            .context(loc!(), "Frame staging byte size overflow.")?
            as usize;

        self.ensure_frame_buffers(max_quads, max_staging)?;
        self.ensure_surface_shadow(surface_id, width, height, format, generation)?;

        let shadow = self
            .shadows
            .get(&surface_id)
            .expect("ensure_surface_shadow populated surface");
        let effective_force_full = force_full || !shadow.initialized;
        let shadow_image = shadow.image;
        let shadow_view = shadow.r32ui_view;
        let shadow_old_layout = shadow.layout;

        let clamped_damage = if effective_force_full {
            None
        } else {
            damage_rects.and_then(|rects| clamp_damage_rects_for_gpu(rects, width, height))
        };
        let damage_count = clamped_damage.as_ref().map_or(0u32, |v| v.len() as u32);
        if let Some(rects) = clamped_damage.as_ref() {
            let damage_buf = self.damage_buf.as_mut().expect("damage_buf initialized");
            // SAFETY: worker executes one command buffer at a time and waits on
            // `self.ctx.fence` before returning, so no GPU work accesses `damage_buf`.
            unsafe { damage_buf.write_bytes(&self.ctx.device, bytemuck::cast_slice(rects)) }?;
        }

        let indirect_buf = self
            .indirect_buf
            .as_ref()
            .expect("indirect_buf initialized");
        let damage_buf = self.damage_buf.as_ref().expect("damage_buf initialized");
        let dirty_meta_buf = self
            .dirty_meta_buf
            .as_ref()
            .expect("dirty_meta_buf initialized");
        let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");

        let src_sample_layout = if src_is_external_dmabuf {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let src_img_info = [vk::DescriptorImageInfo::default()
            .sampler(self.ctx.src_sampler)
            .image_view(src_view)
            .image_layout(src_sample_layout)];
        let shadow_img_info = [vk::DescriptorImageInfo::default()
            .image_view(shadow_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let indirect_info = [vk::DescriptorBufferInfo::default()
            .buffer(indirect_buf.buffer)
            .offset(0)
            .range(mem::size_of::<IndirectDispatchHeader>() as vk::DeviceSize)];
        let dirty_meta_info = [vk::DescriptorBufferInfo::default()
            .buffer(dirty_meta_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let damage_info = [vk::DescriptorBufferInfo::default()
            .buffer(damage_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let staging_info = [vk::DescriptorBufferInfo::default()
            .buffer(staging_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&src_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&shadow_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&indirect_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&dirty_meta_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&damage_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.pack_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&shadow_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.pack_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&dirty_meta_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.pack_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&staging_info),
        ];
        // SAFETY: no command buffer using `diff_set` or `pack_set` is currently
        // pending execution, and every referenced handle is live on `ctx.device`.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

        let mut flags = 0u32;
        if format.has_alpha() {
            flags |= DIFF_FLAG_HAS_ALPHA;
        }
        if effective_force_full {
            flags |= DIFF_FLAG_FORCE_FULL;
        }
        if y_inverted {
            flags |= DIFF_FLAG_Y_INVERT;
        }

        let max_dirty_quads =
            u32::try_from(self.dirty_meta_cap).context(loc!(), "dirty_meta_cap exceeds u32.")?;
        let staging_capacity_bytes = u32::try_from(self.staging_cap_bytes)
            .context(loc!(), "staging_cap_bytes exceeds u32.")?;
        let diff_pc = DiffScanPushConstants {
            width,
            height,
            quad_cols,
            quad_rows,
            flags,
            damage_rect_count: damage_count,
            max_dirty_quads,
            staging_capacity_bytes,
        };
        let pack_pc = PackPushConstants {
            flags,
            max_dirty_quads,
            staging_word_cap: staging_capacity_bytes / 4,
            reserved: 0,
        };

        let cmd = self.ctx.command_buffer;
        // SAFETY: command buffer is not pending execution on any queue.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
        }
        .context(loc!(), "Failed to reset Vulkan command buffer.")?;

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` was just reset and is in the initial state.
        unsafe { self.ctx.device.begin_command_buffer(cmd, &begin_info) }
            .context(loc!(), "Failed to begin Vulkan command buffer.")?;

        let init_header = IndirectDispatchHeader::INITIAL;
        // SAFETY: `indirect_buf` has `TRANSFER_DST` usage and size >= 16 bytes.
        unsafe {
            self.ctx.device.cmd_update_buffer(
                cmd,
                indirect_buf.buffer,
                0,
                bytemuck::bytes_of(&init_header),
            );
        }

        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let mut pre_image_barriers = Vec::with_capacity(2);
        if src_is_external_dmabuf {
            // Acquire external DMA-BUF ownership in `GENERAL` layout (never
            // `UNDEFINED`, which allows the driver to discard pixel contents).
            pre_image_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(self.ctx.external_queue_family)
                    .dst_queue_family_index(self.ctx.compute_queue_family)
                    .image(src_image)
                    .subresource_range(subresource),
            );
        }
        if shadow_old_layout != vk::ImageLayout::GENERAL {
            pre_image_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .old_layout(shadow_old_layout)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(shadow_image)
                    .subresource_range(subresource),
            );
        }
        let pre_mem_barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        // SAFETY: `cmd` is recording; barriers synchronize `cmd_update_buffer`
        // and image layouts before `diff_and_scan.comp`.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &pre_mem_barriers,
                &[],
                &pre_image_barriers,
            );

            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.diff_pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.diff_pipeline_layout,
                0,
                &[self.diff_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.diff_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&diff_pc),
            );
            self.ctx.device.cmd_dispatch(cmd, quad_cols, quad_rows, 1);

            let mid_barriers = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ,
                )];
            let release_src_barrier = src_is_external_dmabuf.then(|| {
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_READ)
                    .dst_access_mask(vk::AccessFlags::empty())
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(self.ctx.compute_queue_family)
                    .dst_queue_family_index(self.ctx.external_queue_family)
                    .image(src_image)
                    .subresource_range(subresource)
            });
            let release_slice = release_src_barrier.as_slice();
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid_barriers,
                &[],
                release_slice,
            );

            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pack_pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pack_pipeline_layout,
                0,
                &[self.pack_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.pack_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pack_pc),
            );
            self.ctx
                .device
                .cmd_dispatch_indirect(cmd, indirect_buf.buffer, 0);

            let post_barriers = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &post_barriers,
                &[],
                &[],
            );
        }

        // SAFETY: `cmd` is in recording state.
        unsafe { self.ctx.device.end_command_buffer(cmd) }
            .context(loc!(), "Failed to end Vulkan command buffer.")?;

        // Optionally import an explicit `SYNC_FD` acquire fence into our
        // reusable wait semaphore so the GPU waits in hardware before reading
        // `src_image`.
        let mut wait_on_semaphore = false;
        if let Some(sync_fd) = acquire_sync_fd.take() {
            if let Some(ext_sem) = self.ctx.external_semaphore_fd.as_ref() {
                let import_info = vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(self.ctx.acquire_wait_semaphore)
                    .flags(vk::SemaphoreImportFlags::TEMPORARY)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                    .fd(sync_fd.as_raw_fd());
                // SAFETY:
                // Operation: `ext_sem.import_semaphore_fd(&import_info)`.
                // Contract from `VK_KHR_external_semaphore_fd`: `sync_fd` is a
                // valid open `sync_file` fd; Vulkan assumes ownership of
                // `sync_fd` if and only if `import_semaphore_fd` returns
                // `VK_SUCCESS`.
                // Evidence: `into_raw_fd()` runs strictly on `Ok(())`; on `Err`,
                // `sync_fd` stays owned by Rust, is waited on synchronously
                // below, and then drops cleanly.
                match unsafe { ext_sem.import_semaphore_fd(&import_info) } {
                    Ok(()) => {
                        let _ = sync_fd.into_raw_fd();
                        wait_on_semaphore = true;
                    },
                    Err(err) => {
                        debug!(
                            ?err,
                            "Failed to import SYNC_FD into Vulkan semaphore; waiting on sync_file fd before submit."
                        );
                        wait_sync_file_fd(sync_fd.as_fd());
                    },
                }
            } else {
                wait_sync_file_fd(sync_fd.as_fd());
            }
        }

        // SAFETY: `self.ctx.fence` is unsignaled or idle from the previous submit.
        unsafe { self.ctx.device.reset_fences(&[self.ctx.fence]) }
            .context(loc!(), "Failed to reset Vulkan fence.")?;

        let cmd_bufs = [cmd];
        let wait_sems = [self.ctx.acquire_wait_semaphore];
        let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
        let submit_info = if wait_on_semaphore {
            vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmd_bufs)
        } else {
            vk::SubmitInfo::default().command_buffers(&cmd_bufs)
        };
        // SAFETY: `cmd` is executable, all bound resources remain live until
        // `wait_for_fences` returns below, and `self.ctx.fence` was just reset.
        if let Err(err) = unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.compute_queue, &[submit_info], self.ctx.fence)
        } {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            return Err(anyhow!(
                "Failed to submit Vulkan compute command buffer: {err}"
            ));
        }

        // SAFETY: `self.ctx.fence` was submitted above and blocks until GPU
        // finishes both `diff_and_scan` and `pack_dirty_tiles` plus host barrier.
        if let Err(err) = unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.ctx.fence], true, VULKAN_FENCE_TIMEOUT_NS)
        } {
            // The submitted command buffer may still be pending on the GPU (on
            // timeout) or the device is lost; poison the engine so callers tear
            // it down cleanly rather than reusing pending handles.
            self.poisoned = true;
            return Err(anyhow!("Failed waiting on Vulkan compute fence: {err}"));
        }

        // GPU is completely done reading `src_image`: immediately signal any
        // explicit `wp_linux_drm_syncobj_v1` release point BEFORE reading
        // staging memory or running CPU compression.
        if let Some(rp) = release_point.take()
            && let Err(err) = rp.signal()
        {
            warn!(
                ?err,
                "Failed to signal DRM syncobj release point after Vulkan compute fence."
            );
        }

        let shadow_mut = self
            .shadows
            .get_mut(&surface_id)
            .expect("surface shadow exists");
        shadow_mut.layout = vk::ImageLayout::GENERAL;
        shadow_mut.initialized = true;

        // SAFETY: `self.ctx.fence` signaled above and `post_barriers` flushed
        // shader writes to `HOST_READ`.
        let header: IndirectDispatchHeader = unsafe {
            self.indirect_buf
                .as_ref()
                .expect("indirect_buf initialized")
                .read_pod(&self.ctx.device)
        }?;

        if header.group_count_x == 0 {
            return Ok(VulkanFrameOutcome::Unchanged);
        }

        let dirty_count = header.group_count_x as usize;
        if dirty_count > self.dirty_meta_cap {
            bail!(
                "Vulkan diff_and_scan emitted {dirty_count} dirty quads exceeding capacity {}.",
                self.dirty_meta_cap
            );
        }
        let total_staging_bytes = header.total_staging_bytes as usize;
        if total_staging_bytes > self.staging_cap_bytes {
            bail!(
                "Vulkan diff_and_scan allocated {total_staging_bytes} staging bytes exceeding capacity {}.",
                self.staging_cap_bytes
            );
        }

        // SAFETY: GPU execution finished and `dirty_count <= self.dirty_meta_cap`.
        let metas: Vec<DirtyQuadMeta> = unsafe {
            self.dirty_meta_buf
                .as_ref()
                .expect("dirty_meta_buf initialized")
                .read_pod_vec(&self.ctx.device, dirty_count)
        }?;
        let patches = plan_dirty_quad_patches(&metas, width, height, total_staging_bytes)?;

        let mut packed_pixels = vec![0u8; total_staging_bytes];
        let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");
        let use_cached = override_use_cached_copy.unwrap_or(staging_buf.is_cached);
        // SAFETY: GPU execution finished and `total_staging_bytes <= staging_buf.size`.
        unsafe { staging_buf.read_bytes(&self.ctx.device, &mut packed_pixels, use_cached) }?;

        Ok(VulkanFrameOutcome::Dirty(VulkanDirtyFrame {
            patches,
            packed_pixels,
        }))
    }

    /// Processes a hardware Linux DMA-BUF commit using cached per-`wl_buffer`
    /// `VkImage` import, per-surface VRAM shadow diff/scan, and indirect
    /// compacted staging readback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_dmabuf(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        dmabuf: &Dmabuf,
        format: BufferFormat,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        release_point: &mut Option<WprsSyncobjPoint>,
    ) -> Result<VulkanFrameOutcome> {
        self.prune_expired_imports();

        let key = dmabuf.weak();
        let (src_image, src_view, width, height, y_inverted) =
            if let Some(cached) = self.import_cache.get_mut(&key) {
                (
                    cached.image,
                    cached.view,
                    cached.width,
                    cached.height,
                    cached.y_inverted,
                )
            } else {
                let imported = import_dmabuf_vk_image(&self.ctx, dmabuf)?;
                let tuple = (
                    imported.image,
                    imported.view,
                    imported.width,
                    imported.height,
                    imported.y_inverted,
                );
                if let Some(evicted) = self.import_cache.insert(key, imported) {
                    evicted.destroy(&self.ctx.device);
                }
                tuple
            };

        self.run_diff_and_pack(
            surface_id,
            generation,
            src_image,
            src_view,
            true,
            width,
            height,
            format,
            y_inverted,
            force_full,
            damage_rects,
            acquire_sync_fd,
            release_point,
            None,
        )
    }

    /// Runs `pack_dirty_tiles.spv` directly against `surface_id`'s existing VRAM
    /// shadow image for an explicit list of `DirtyQuadMeta` descriptors (used
    /// for mixed-window outside overlay tiles, idle lossless shadow readback,
    /// and seamless HW-to-`speshka` fallbacks).
    fn pack_selected_quads_from_shadow(
        &mut self,
        surface_id: WlSurfaceId,
        width: u32,
        height: u32,
        format: BufferFormat,
        metas: &[DirtyQuadMeta],
        total_staging_bytes: usize,
    ) -> Result<VulkanDirtyFrame> {
        if self.poisoned {
            bail!("Vulkan compute engine is poisoned after a prior device/fence error.");
        }
        if metas.is_empty() {
            return Ok(VulkanDirtyFrame {
                patches: Vec::new(),
                packed_pixels: Vec::new(),
            });
        }
        self.ensure_frame_buffers(metas.len(), total_staging_bytes)?;

        let shadow = self.shadows.get(&surface_id).with_context(loc!(), || {
            format!("No VRAM shadow image exists for surface {}.", surface_id.0)
        })?;
        if !shadow.initialized || shadow.width != width || shadow.height != height {
            bail!(
                "VRAM shadow for surface {} ({}x{}, init={}) does not match {}x{}.",
                surface_id.0,
                shadow.width,
                shadow.height,
                shadow.initialized,
                width,
                height
            );
        }
        let shadow_view = shadow.r32ui_view;

        let dirty_meta_buf = self
            .dirty_meta_buf
            .as_mut()
            .expect("dirty_meta_buf initialized");
        // SAFETY: engine runs one command buffer at a time and waits on fence before returning.
        unsafe { dirty_meta_buf.write_bytes(&self.ctx.device, bytemuck::cast_slice(metas)) }?;

        let dirty_meta_buf = self
            .dirty_meta_buf
            .as_ref()
            .expect("dirty_meta_buf initialized");
        let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");
        let shadow_img_info = [vk::DescriptorImageInfo::default()
            .image_view(shadow_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let dirty_meta_info = [vk::DescriptorBufferInfo::default()
            .buffer(dirty_meta_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let staging_info = [vk::DescriptorBufferInfo::default()
            .buffer(staging_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.pack_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&shadow_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.pack_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&dirty_meta_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.pack_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&staging_info),
        ];
        // SAFETY: no command buffer referencing `pack_set` is pending execution.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

        let flags = if format.has_alpha() {
            DIFF_FLAG_HAS_ALPHA
        } else {
            0
        };
        let max_dirty_quads =
            u32::try_from(metas.len()).context(loc!(), "Selected dirty quad count exceeds u32.")?;
        let staging_capacity_bytes = u32::try_from(self.staging_cap_bytes)
            .context(loc!(), "staging_cap_bytes exceeds u32.")?;
        let pack_pc = PackPushConstants {
            flags,
            max_dirty_quads,
            staging_word_cap: staging_capacity_bytes / 4,
            reserved: 0,
        };

        let cmd = self.ctx.command_buffer;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` and `self.ctx.fence` are idle.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .context(loc!(), "Failed to reset shadow pack command buffer.")?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin_info)
                .context(loc!(), "Failed to begin shadow pack command buffer.")?;
            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pack_pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pack_pipeline_layout,
                0,
                &[self.pack_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.pack_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pack_pc),
            );
            self.ctx.device.cmd_dispatch(cmd, max_dirty_quads, 1, 1);

            let post_barriers = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &post_barriers,
                &[],
                &[],
            );
            self.ctx
                .device
                .end_command_buffer(cmd)
                .context(loc!(), "Failed to end shadow pack command buffer.")?;
            self.ctx
                .device
                .reset_fences(&[self.ctx.fence])
                .context(loc!(), "Failed to reset shadow pack fence.")?;
        }

        let cmd_bufs = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmd_bufs)];
        // SAFETY: `cmd` is executable and all resources stay live until fence wait.
        if let Err(err) = unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.compute_queue, &submit, self.ctx.fence)
        } {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            return Err(anyhow!(
                "Failed to submit shadow pack command buffer: {err}"
            ));
        }
        // SAFETY: waits for GPU pack completion and host visibility barrier.
        if let Err(err) = unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.ctx.fence], true, VULKAN_FENCE_TIMEOUT_NS)
        } {
            self.poisoned = true;
            return Err(anyhow!("Failed waiting on shadow pack fence: {err}"));
        }

        let patches = plan_dirty_quad_patches(metas, width, height, total_staging_bytes)?;
        let mut packed_pixels = vec![0u8; total_staging_bytes];
        let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");
        // SAFETY: GPU fence completed and `total_staging_bytes <= staging_buf.size`.
        unsafe {
            staging_buf.read_bytes(&self.ctx.device, &mut packed_pixels, staging_buf.is_cached)
        }?;

        Ok(VulkanDirtyFrame {
            patches,
            packed_pixels,
        })
    }

    /// Reads exact lossless pixels directly out of `surface_id`'s existing VRAM
    /// shadow image for all `128x128` quadrants overlapping `region` without
    /// requiring a new application commit (used for idle lossless `speshka`
    /// refresh after hardware Vulkan Video encoding pauses).
    pub(crate) fn readback_shadow_region(
        &mut self,
        surface_id: WlSurfaceId,
        width: u32,
        height: u32,
        format: BufferFormat,
        region: PendingVideoRefresh,
    ) -> Result<VulkanDirtyFrame> {
        let (metas, total_bytes) = build_shadow_readback_metas(width, height, Some(region), &[])?;
        self.pack_selected_quads_from_shadow(surface_id, width, height, format, &metas, total_bytes)
    }

    /// Runs ONLY `diff_and_scan.spv` against `surface_id`'s VRAM shadow image,
    /// immediately signals `release_point` once the GPU finishes reading the
    /// external DMA-BUF, and returns the raw dirty quadrant descriptors.
    #[allow(clippy::too_many_arguments)]
    fn run_diff_only(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        src_image: vk::Image,
        src_view: vk::ImageView,
        width: u32,
        height: u32,
        format: BufferFormat,
        y_inverted: bool,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        release_point: &mut Option<WprsSyncobjPoint>,
    ) -> Result<Vec<DirtyQuadMeta>> {
        if self.poisoned {
            bail!("Vulkan compute engine is poisoned after a prior device/fence error.");
        }

        let (quad_cols, quad_rows) = quad_grid_dims(width, height);
        let max_quads = (quad_cols as usize)
            .checked_mul(quad_rows as usize)
            .context(loc!(), "Quadrant grid count overflow.")?;
        let max_staging = max_staging_bytes_for_frame(width, height)
            .context(loc!(), "Frame staging byte size overflow.")?
            as usize;

        self.ensure_frame_buffers(max_quads, max_staging)?;
        self.ensure_surface_shadow(surface_id, width, height, format, generation)?;

        let shadow = self
            .shadows
            .get(&surface_id)
            .expect("ensure_surface_shadow populated surface");
        let effective_force_full = force_full || !shadow.initialized;
        let shadow_image = shadow.image;
        let shadow_view = shadow.r32ui_view;
        let shadow_old_layout = shadow.layout;

        let clamped_damage = if effective_force_full {
            None
        } else {
            damage_rects.and_then(|rects| clamp_damage_rects_for_gpu(rects, width, height))
        };
        let damage_count = clamped_damage.as_ref().map_or(0u32, |v| v.len() as u32);
        if let Some(rects) = clamped_damage.as_ref() {
            let damage_buf = self.damage_buf.as_mut().expect("damage_buf initialized");
            // SAFETY: worker executes one command buffer at a time and waits on fence.
            unsafe { damage_buf.write_bytes(&self.ctx.device, bytemuck::cast_slice(rects)) }?;
        }

        let indirect_buf = self
            .indirect_buf
            .as_ref()
            .expect("indirect_buf initialized");
        let damage_buf = self.damage_buf.as_ref().expect("damage_buf initialized");
        let dirty_meta_buf = self
            .dirty_meta_buf
            .as_ref()
            .expect("dirty_meta_buf initialized");

        let src_img_info = [vk::DescriptorImageInfo::default()
            .sampler(self.ctx.src_sampler)
            .image_view(src_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let shadow_img_info = [vk::DescriptorImageInfo::default()
            .image_view(shadow_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let indirect_info = [vk::DescriptorBufferInfo::default()
            .buffer(indirect_buf.buffer)
            .offset(0)
            .range(mem::size_of::<IndirectDispatchHeader>() as vk::DeviceSize)];
        let dirty_meta_info = [vk::DescriptorBufferInfo::default()
            .buffer(dirty_meta_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let damage_info = [vk::DescriptorBufferInfo::default()
            .buffer(damage_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&src_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&shadow_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&indirect_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&dirty_meta_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&damage_info),
        ];
        // SAFETY: no command buffer using `diff_set` is pending execution.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

        let mut flags = 0u32;
        if format.has_alpha() {
            flags |= DIFF_FLAG_HAS_ALPHA;
        }
        if effective_force_full {
            flags |= DIFF_FLAG_FORCE_FULL;
        }
        if y_inverted {
            flags |= DIFF_FLAG_Y_INVERT;
        }
        let max_dirty_quads =
            u32::try_from(self.dirty_meta_cap).context(loc!(), "dirty_meta_cap exceeds u32.")?;
        let staging_capacity_bytes = u32::try_from(self.staging_cap_bytes)
            .context(loc!(), "staging_cap_bytes exceeds u32.")?;
        let diff_pc = DiffScanPushConstants {
            width,
            height,
            quad_cols,
            quad_rows,
            flags,
            damage_rect_count: damage_count,
            max_dirty_quads,
            staging_capacity_bytes,
        };

        let cmd = self.ctx.command_buffer;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let init_header = IndirectDispatchHeader::INITIAL;
        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let mut pre_image_barriers = vec![
            vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(self.ctx.external_queue_family)
                .dst_queue_family_index(self.ctx.compute_queue_family)
                .image(src_image)
                .subresource_range(subresource),
        ];
        if shadow_old_layout != vk::ImageLayout::GENERAL {
            pre_image_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .old_layout(shadow_old_layout)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(shadow_image)
                    .subresource_range(subresource),
            );
        }
        let pre_mem_barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        let release_src = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::empty())
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(self.ctx.compute_queue_family)
            .dst_queue_family_index(self.ctx.external_queue_family)
            .image(src_image)
            .subresource_range(subresource)];
        let post_barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ)];

        // SAFETY: `cmd` is idle and all bound handles stay live until fence wait.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .context(loc!(), "Failed to reset diff-only command buffer.")?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin_info)
                .context(loc!(), "Failed to begin diff-only command buffer.")?;
            self.ctx.device.cmd_update_buffer(
                cmd,
                indirect_buf.buffer,
                0,
                bytemuck::bytes_of(&init_header),
            );
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &pre_mem_barriers,
                &[],
                &pre_image_barriers,
            );
            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.diff_pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.diff_pipeline_layout,
                0,
                &[self.diff_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.diff_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&diff_pc),
            );
            self.ctx.device.cmd_dispatch(cmd, quad_cols, quad_rows, 1);
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &post_barriers,
                &[],
                &release_src,
            );
            self.ctx
                .device
                .end_command_buffer(cmd)
                .context(loc!(), "Failed to end diff-only command buffer.")?;
        }

        let mut wait_on_semaphore = false;
        if let Some(sync_fd) = acquire_sync_fd.take() {
            if let Some(ext_sem) = self.ctx.external_semaphore_fd.as_ref() {
                let import_info = vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(self.ctx.acquire_wait_semaphore)
                    .flags(vk::SemaphoreImportFlags::TEMPORARY)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                    .fd(sync_fd.as_raw_fd());
                // SAFETY: `sync_fd` ownership transfers to Vulkan only on `Ok(())`.
                match unsafe { ext_sem.import_semaphore_fd(&import_info) } {
                    Ok(()) => {
                        let _ = sync_fd.into_raw_fd();
                        wait_on_semaphore = true;
                    },
                    Err(_) => wait_sync_file_fd(sync_fd.as_fd()),
                }
            } else {
                wait_sync_file_fd(sync_fd.as_fd());
            }
        }

        // SAFETY: `self.ctx.fence` is idle.
        unsafe { self.ctx.device.reset_fences(&[self.ctx.fence]) }
            .context(loc!(), "Failed to reset diff-only fence.")?;
        let cmd_bufs = [cmd];
        let wait_sems = [self.ctx.acquire_wait_semaphore];
        let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
        let submit_info = if wait_on_semaphore {
            vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmd_bufs)
        } else {
            vk::SubmitInfo::default().command_buffers(&cmd_bufs)
        };
        // SAFETY: `cmd` is executable and all resources stay live until fence wait.
        if let Err(err) = unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.compute_queue, &[submit_info], self.ctx.fence)
        } {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            return Err(anyhow!("Failed to submit diff-only command buffer: {err}"));
        }
        // SAFETY: blocks until `diff_and_scan.spv` finishes and writes are visible.
        if let Err(err) = unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.ctx.fence], true, VULKAN_FENCE_TIMEOUT_NS)
        } {
            self.poisoned = true;
            return Err(anyhow!("Failed waiting on diff-only fence: {err}"));
        }

        if let Some(rp) = release_point.take()
            && let Err(err) = rp.signal()
        {
            warn!(
                ?err,
                "Failed to signal DRM syncobj release point after Vulkan diff fence."
            );
        }

        let shadow_mut = self
            .shadows
            .get_mut(&surface_id)
            .expect("surface shadow exists");
        shadow_mut.layout = vk::ImageLayout::GENERAL;
        shadow_mut.initialized = true;

        // SAFETY: `self.ctx.fence` signaled and host barrier flushed writes.
        let header: IndirectDispatchHeader = unsafe {
            self.indirect_buf
                .as_ref()
                .expect("indirect_buf initialized")
                .read_pod(&self.ctx.device)
        }?;
        let dirty_count = header.group_count_x as usize;
        if dirty_count == 0 {
            return Ok(Vec::new());
        }
        if dirty_count > self.dirty_meta_cap {
            bail!(
                "Vulkan diff_and_scan emitted {dirty_count} dirty quads exceeding capacity {}.",
                self.dirty_meta_cap
            );
        }
        // SAFETY: `dirty_count <= self.dirty_meta_cap` and GPU finished writing.
        unsafe {
            self.dirty_meta_buf
                .as_ref()
                .expect("dirty_meta_buf initialized")
                .read_pod_vec(&self.ctx.device, dirty_count)
        }
    }

    /// Processes a DMA-BUF commit for a surface in active hardware Vulkan Video
    /// mode:
    /// 1. Runs Phase 1's `diff_and_scan.spv` against VRAM shadow (updating VRAM
    ///    shadow in place and short-circuiting clean frames with 0 encode & 0
    ///    wire bytes).
    /// 2. Checks opacity (`!all_opaque` inside `dst_rect` falls back cleanly to
    ///    `speshka`).
    /// 3. For sub-rect video with concurrent dirty quadrants strictly OUTSIDE
    ///    `dst_rect`, packs ONLY those outside quadrants for `TextSafe` lossless
    ///    overlay tiles while `bgra_to_nv12.spv` + `VulkanVideoEncoderSession`
    ///    encodes `dst_rect` straight from VRAM!
    /// 4. Falls back seamlessly to `speshka` packing (including any prior
    ///    VRAM-only video region) on any hardware video session error.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_dmabuf_video(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        dmabuf: &Dmabuf,
        format: BufferFormat,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        release_point: &mut Option<WprsSyncobjPoint>,
        req: VulkanVideoEncodeRequest,
    ) -> Result<VulkanVideoProcessOutcome> {
        self.prune_expired_imports();

        let key = dmabuf.weak();
        let (src_image, src_view, width, height, y_inverted) =
            if let Some(cached) = self.import_cache.get_mut(&key) {
                (
                    cached.image,
                    cached.view,
                    cached.width,
                    cached.height,
                    cached.y_inverted,
                )
            } else {
                let imported = import_dmabuf_vk_image(&self.ctx, dmabuf)?;
                let tuple = (
                    imported.image,
                    imported.view,
                    imported.width,
                    imported.height,
                    imported.y_inverted,
                );
                if let Some(evicted) = self.import_cache.insert(key, imported) {
                    evicted.destroy(&self.ctx.device);
                }
                tuple
            };

        let metas = self.run_diff_only(
            surface_id,
            generation,
            src_image,
            src_view,
            width,
            height,
            format,
            y_inverted,
            force_full,
            damage_rects,
            acquire_sync_fd,
            release_point,
        )?;
        if metas.is_empty() {
            return Ok(VulkanVideoProcessOutcome::Unchanged);
        }

        let part = partition_video_dirty_quads(
            &metas,
            req.dst_rect,
            req.is_full_surface,
            format.has_alpha(),
        )?;

        if part.translucent_inside || part.straddles_boundary {
            self.drop_video_session(surface_id);
            let (fallback_metas, total_bytes) =
                build_shadow_readback_metas(width, height, req.prior_vram_video_region, &metas)?;
            let frame = self.pack_selected_quads_from_shadow(
                surface_id,
                width,
                height,
                format,
                &fallback_metas,
                total_bytes,
            )?;
            return Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                frame,
                translucent_alpha: part.translucent_inside,
                hw_encode_failed: false,
            });
        }

        // Pack any strictly disjoint outside quadrants for mixed-window `TextSafe`
        // lossless overlay tiles (never touching pixels inside `req.dst_rect`).
        let overlay = if !part.outside_metas.is_empty() {
            Some(self.pack_selected_quads_from_shadow(
                surface_id,
                width,
                height,
                format,
                &part.outside_metas,
                part.outside_staging_bytes,
            )?)
        } else {
            None
        };

        if part.inside_dirty_pixels == 0 {
            return Ok(VulkanVideoProcessOutcome::Video {
                encoded: None,
                overlay,
            });
        }

        let session_key = VideoEncoderSessionKey {
            codec: req.codec,
            encoded_width: req.encoded_width,
            encoded_height: req.encoded_height,
            color_space: req.color_space,
        };
        let needs_new_session = self
            .video_sessions
            .get(&surface_id)
            .is_none_or(|s| s.key != session_key);
        if needs_new_session {
            self.drop_video_session(surface_id);
            match VulkanVideoEncoderSession::new(
                &self.ctx,
                &self.bgra_to_nv12,
                session_key,
                req.framerate_hz,
            ) {
                Ok(session) => {
                    self.video_sessions.insert(surface_id, session);
                },
                Err(err) => {
                    warn!(
                        ?err,
                        surface = surface_id.0,
                        codec = ?req.codec,
                        "Failed to initialize Vulkan Video hardware encoder session; falling back cleanly to CPU/speshka."
                    );
                    let (fallback_metas, total_bytes) = build_shadow_readback_metas(
                        width,
                        height,
                        req.prior_vram_video_region,
                        &metas,
                    )?;
                    let frame = self.pack_selected_quads_from_shadow(
                        surface_id,
                        width,
                        height,
                        format,
                        &fallback_metas,
                        total_bytes,
                    )?;
                    return Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                        frame,
                        translucent_alpha: false,
                        hw_encode_failed: true,
                    });
                },
            }
        }

        let shadow_view = self
            .shadows
            .get(&surface_id)
            .expect("surface shadow initialized above")
            .r32ui_view;
        let encode_start = Instant::now();
        let encode_res = self
            .video_sessions
            .get_mut(&surface_id)
            .expect("video session initialized above")
            .encode_from_shadow(
                &self.ctx,
                &self.bgra_to_nv12,
                shadow_view,
                VideoEncodeFrameParams {
                    src_rect: req.dst_rect,
                    downscale_2x: req.downscale_2x,
                    target_bitrate_kbps: req.target_bitrate_kbps,
                    framerate_hz: req.framerate_hz,
                    force_keyframe: req.force_keyframe || needs_new_session,
                },
            );

        match encode_res {
            Ok((payload, is_keyframe)) => Ok(VulkanVideoProcessOutcome::Video {
                encoded: Some(VulkanEncodedVideoFrame {
                    codec: req.codec,
                    color_space: req.color_space,
                    dst_rect: req.dst_rect,
                    encoded_width: req.encoded_width,
                    encoded_height: req.encoded_height,
                    is_keyframe,
                    payload,
                    encode_duration: encode_start.elapsed(),
                    inside_dirty_pixels: part.inside_dirty_pixels,
                }),
                overlay,
            }),
            Err(err) => {
                let session_poisoned = self
                    .video_sessions
                    .get(&surface_id)
                    .is_some_and(|s| s.poisoned);
                if session_poisoned {
                    self.poisoned = true;
                }
                warn!(
                    ?err,
                    surface = surface_id.0,
                    codec = ?req.codec,
                    poisoned = session_poisoned,
                    "Vulkan Video hardware frame encode failed; tearing down session and falling back cleanly."
                );
                self.drop_video_session(surface_id);
                if self.poisoned {
                    return Err(err);
                }
                let (fallback_metas, total_bytes) = build_shadow_readback_metas(
                    width,
                    height,
                    req.prior_vram_video_region,
                    &metas,
                )?;
                let frame = self.pack_selected_quads_from_shadow(
                    surface_id,
                    width,
                    height,
                    format,
                    &fallback_metas,
                    total_bytes,
                )?;
                Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                    frame,
                    translucent_alpha: false,
                    hw_encode_failed: true,
                })
            },
        }
    }

    /// Runs `bgra_to_nv12.spv` live on the Vulkan device (Mesa Lavapipe in unit
    /// tests) reading directly from `surface_id`'s existing Phase 1 VRAM shadow
    /// `r32ui_view`, exercising either direct `G8_B8R8_2PLANE_420_UNORM`
    /// per-plane storage views or dedicated `R8_UNORM`/`R8G8_UNORM` storage
    /// images copied via `vkCmdCopyImage` into an NV12 `G8_B8R8_2PLANE_420_UNORM`
    /// image, and returning `(y_plane, uv_plane)` read back from the NV12 image.
    #[cfg(all(test, feature = "av1", not(miri)))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_bgra_to_nv12_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        src_rect: VideoRect,
        dst_w: u32,
        dst_h: u32,
        coded_w: u32,
        coded_h: u32,
        color_space: VideoColorSpace,
        downscale_2x: bool,
        force_copy_fallback: bool,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        assert_eq!(coded_w % 2, 0, "coded_w must be even for NV12");
        assert_eq!(coded_h % 2, 0, "coded_h must be even for NV12");
        let shadow_view = self
            .shadows
            .get(&surface_id)
            .context(
                loc!(),
                "Surface VRAM shadow must exist before bgra_to_nv12 test.",
            )?
            .r32ui_view;

        // Check whether this Vulkan implementation advertises direct `STORAGE_IMAGE`
        // on `G8_B8R8_2PLANE_420_UNORM` + `MUTABLE_FORMAT | EXTENDED_USAGE`.
        // SAFETY: `self.ctx.physical_device` belongs to `self.ctx.instance`.
        let fmt_props = unsafe {
            self.ctx.instance.get_physical_device_format_properties(
                self.ctx.physical_device,
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
            )
        };
        let can_direct_storage = !force_copy_fallback
            && fmt_props
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            && unsafe {
                self.ctx
                    .instance
                    .get_physical_device_image_format_properties(
                        self.ctx.physical_device,
                        vk::Format::G8_B8R8_2PLANE_420_UNORM,
                        vk::ImageType::TYPE_2D,
                        vk::ImageTiling::OPTIMAL,
                        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
                        vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
                    )
                    .is_ok()
            };

        let create_opt_image = |format: vk::Format,
                                width: u32,
                                height: u32,
                                flags: vk::ImageCreateFlags,
                                usage: vk::ImageUsageFlags|
         -> Result<(vk::Image, vk::DeviceMemory)> {
            let ci = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: `self.ctx.device` is live.
            let img = unsafe { self.ctx.device.create_image(&ci, None) }
                .context(loc!(), "Failed to create test NV12 image.")?;
            // SAFETY: `img` belongs to `self.ctx.device`.
            let reqs = unsafe { self.ctx.device.get_image_memory_requirements(img) };
            let mem_idx =
                find_device_local_memory_type(reqs.memory_type_bits, self.ctx.memory_types())
                    .context(loc!(), "No memory type for test NV12 image.")?;
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_idx);
            // SAFETY: `mem_idx` satisfies `reqs`.
            let mem = unsafe { self.ctx.device.allocate_memory(&ai, None) }
                .context(loc!(), "Failed to allocate test NV12 memory.")?;
            // SAFETY: `mem` satisfies `reqs`.
            unsafe { self.ctx.device.bind_image_memory(img, mem, 0) }
                .context(loc!(), "Failed to bind test NV12 memory.")?;
            Ok((img, mem))
        };

        let (nv12_flags, nv12_usage) = if can_direct_storage {
            (
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
            )
        } else {
            (
                vk::ImageCreateFlags::empty(),
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            )
        };
        let (nv12_img, nv12_mem) = create_opt_image(
            vk::Format::G8_B8R8_2PLANE_420_UNORM,
            coded_w,
            coded_h,
            nv12_flags,
            nv12_usage,
        )?;

        let mut cleanup_imgs: Vec<(vk::Image, vk::DeviceMemory)> = vec![(nv12_img, nv12_mem)];
        let mut cleanup_views: Vec<vk::ImageView> = Vec::new();

        let (y_view, uv_view, staging_pair) = if can_direct_storage {
            let mut y_usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let y_ci = vk::ImageViewCreateInfo::default()
                .image(nv12_img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .push_next(&mut y_usage);
            let mut uv_usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let uv_ci = vk::ImageViewCreateInfo::default()
                .image(nv12_img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .push_next(&mut uv_usage);
            // SAFETY: `nv12_img` supports `MUTABLE_FORMAT | EXTENDED_USAGE | STORAGE`.
            let yv = unsafe { self.ctx.device.create_image_view(&y_ci, None) }
                .context(loc!(), "Failed to create direct NV12 Y test view.")?;
            cleanup_views.push(yv);
            let uvv = unsafe { self.ctx.device.create_image_view(&uv_ci, None) }
                .context(loc!(), "Failed to create direct NV12 UV test view.")?;
            cleanup_views.push(uvv);
            (yv, uvv, None)
        } else {
            let (y_img, y_mem) = create_opt_image(
                vk::Format::R8_UNORM,
                coded_w,
                coded_h,
                vk::ImageCreateFlags::empty(),
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
            )?;
            cleanup_imgs.push((y_img, y_mem));
            let (uv_img, uv_mem) = create_opt_image(
                vk::Format::R8G8_UNORM,
                coded_w / 2,
                coded_h / 2,
                vk::ImageCreateFlags::empty(),
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
            )?;
            cleanup_imgs.push((uv_img, uv_mem));
            let y_ci = vk::ImageViewCreateInfo::default()
                .image(y_img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let uv_ci = vk::ImageViewCreateInfo::default()
                .image(uv_img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: `y_img` and `uv_img` are bound.
            let yv = unsafe { self.ctx.device.create_image_view(&y_ci, None) }
                .context(loc!(), "Failed to create fallback Y test view.")?;
            cleanup_views.push(yv);
            let uvv = unsafe { self.ctx.device.create_image_view(&uv_ci, None) }
                .context(loc!(), "Failed to create fallback UV test view.")?;
            cleanup_views.push(uvv);
            (yv, uvv, Some((y_img, uv_img)))
        };

        let y_bytes = (coded_w as usize) * (coded_h as usize);
        let uv_bytes = (coded_w as usize) * ((coded_h / 2) as usize);
        let y_readback =
            HostMappedBuffer::new(&self.ctx, y_bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        let uv_readback =
            HostMappedBuffer::new(&self.ctx, uv_bytes, vk::BufferUsageFlags::TRANSFER_DST)?;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(3)];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `self.ctx.device` is live.
        let dp = unsafe { self.ctx.device.create_descriptor_pool(&dp_ci, None) }.context(
            loc!(),
            "Failed to create test bgra_to_nv12 descriptor pool.",
        )?;
        let layouts = [self.bgra_to_nv12.descriptor_set_layout];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(dp)
            .set_layouts(&layouts);
        // SAFETY: `dp` has capacity for 1 set of 3 storage images.
        let ds = unsafe { self.ctx.device.allocate_descriptor_sets(&ds_alloc) }.context(
            loc!(),
            "Failed to allocate test bgra_to_nv12 descriptor set.",
        )?[0];

        let src_info = [vk::DescriptorImageInfo::default()
            .image_view(shadow_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let y_info = [vk::DescriptorImageInfo::default()
            .image_view(y_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let uv_info = [vk::DescriptorImageInfo::default()
            .image_view(uv_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&src_info),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&y_info),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&uv_info),
        ];
        // SAFETY: `ds` is unused and all views belong to `self.ctx.device`.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

        let mut flags = 0u32;
        if color_space == VideoColorSpace::Bt709Full {
            flags |= BGRA_TO_NV12_FLAG_FULL_RANGE;
        }
        if downscale_2x {
            flags |= BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
        }
        let push = BgraToNv12PushConstants {
            src_x: src_rect.x,
            src_y: src_rect.y,
            src_w: src_rect.width,
            src_h: src_rect.height,
            dst_w,
            dst_h,
            coded_w,
            coded_h,
            flags,
        };

        let run_res: Result<(Vec<u8>, Vec<u8>)> = (|| {
            let cmd = self.ctx.command_buffer;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            let color_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            // SAFETY: `cmd` and `self.ctx.fence` are idle.
            unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                self.ctx.device.begin_command_buffer(cmd, &begin)?;
            }

            if let Some((y_img, uv_img)) = staging_pair {
                let to_gen = [
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(y_img)
                        .subresource_range(color_sub),
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(uv_img)
                        .subresource_range(color_sub),
                ];
                // SAFETY: `cmd` is recording.
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_gen,
                    );
                }
            } else {
                let to_gen = [vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(nv12_img)
                    .subresource_range(color_sub)];
                // SAFETY: `cmd` is recording.
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_gen,
                    );
                }
            }

            let gx = (coded_w / 2).div_ceil(16);
            let gy = (coded_h / 2).div_ceil(16);
            // SAFETY: pipeline, descriptor set, and push constants match `bgra_to_nv12.comp`.
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.bgra_to_nv12.pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.bgra_to_nv12.pipeline_layout,
                    0,
                    &[ds],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.bgra_to_nv12.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push),
                );
                self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
            }

            if let Some((y_img, uv_img)) = staging_pair {
                let prep = [
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(y_img)
                        .subresource_range(color_sub),
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(uv_img)
                        .subresource_range(color_sub),
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(nv12_img)
                        .subresource_range(color_sub),
                ];
                let copy_y = [vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::PLANE_0,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .extent(vk::Extent3D {
                        width: coded_w,
                        height: coded_h,
                        depth: 1,
                    })];
                let copy_uv = [vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::PLANE_1,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .extent(vk::Extent3D {
                        width: coded_w / 2,
                        height: coded_h / 2,
                        depth: 1,
                    })];
                let to_read = [vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(nv12_img)
                    .subresource_range(color_sub)];
                // SAFETY: staging image extents match NV12 planes.
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &prep,
                    );
                    self.ctx.device.cmd_copy_image(
                        cmd,
                        y_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        nv12_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copy_y,
                    );
                    self.ctx.device.cmd_copy_image(
                        cmd,
                        uv_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        nv12_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copy_uv,
                    );
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_read,
                    );
                }
            } else {
                let to_read = [vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(nv12_img)
                    .subresource_range(color_sub)];
                // SAFETY: `cmd` is recording.
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_read,
                    );
                }
            }

            let y_copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: coded_w,
                    height: coded_h,
                    depth: 1,
                })];
            let uv_copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: coded_w / 2,
                    height: coded_h / 2,
                    depth: 1,
                })];
            let host_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            // SAFETY: `y_readback` and `uv_readback` sizes match `PLANE_0` and `PLANE_1`.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    nv12_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    y_readback.buffer,
                    &y_copy,
                );
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    nv12_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    uv_readback.buffer,
                    &uv_copy,
                );
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host_barrier,
                    &[],
                    &[],
                );
                self.ctx.device.end_command_buffer(cmd)?;
                self.ctx.device.reset_fences(&[self.ctx.fence])?;
                let cbs = [cmd];
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                self.ctx
                    .device
                    .queue_submit(self.ctx.compute_queue, &submit, self.ctx.fence)?;
                self.ctx.device.wait_for_fences(
                    &[self.ctx.fence],
                    true,
                    VULKAN_FENCE_TIMEOUT_NS,
                )?;
            }

            let mut y_out = vec![0u8; y_bytes];
            let mut uv_out = vec![0u8; uv_bytes];
            // SAFETY: GPU fence completed and host barrier flushed transfer writes.
            unsafe {
                y_readback.read_bytes(&self.ctx.device, &mut y_out, y_readback.is_cached)?;
                uv_readback.read_bytes(&self.ctx.device, &mut uv_out, uv_readback.is_cached)?;
            }
            Ok((y_out, uv_out))
        })();

        // SAFETY: `wait_for_fences` completed (or command buffer wasn't submitted),
        // so all temporary test handles are idle.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx.device.destroy_descriptor_pool(dp, None);
            for view in cleanup_views {
                self.ctx.device.destroy_image_view(view, None);
            }
            for (img, mem) in cleanup_imgs {
                self.ctx.device.destroy_image(img, None);
                self.ctx.device.free_memory(mem, None);
            }
        }
        y_readback.destroy(&self.ctx.device);
        uv_readback.destroy(&self.ctx.device);

        let (y_out, uv_out) = run_res?;
        Ok((y_out, uv_out, can_direct_storage))
    }

    /// Uploads a raw tightly packed BGRA8/BGRX8 (or RGBA8 when `src_is_rgba`)
    /// pixel buffer into a temporary `VkImage` on the Vulkan device (Lavapipe
    /// in unit tests) and executes the full `diff_and_scan.spv` +
    /// `vkCmdDispatchIndirect` `pack_dirty_tiles.spv` + staging readback path.
    #[cfg(all(test, not(miri)))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_cpu_pixels_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        width: u32,
        height: u32,
        pixels: &[u8],
        src_is_rgba: bool,
        format: BufferFormat,
        y_inverted: bool,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        override_use_cached_copy: Option<bool>,
    ) -> Result<VulkanFrameOutcome> {
        assert_eq!(
            pixels.len(),
            (width as usize) * (height as usize) * 4,
            "test pixel slice must match tightly packed width * height * 4"
        );
        let vk_format = if src_is_rgba {
            vk::Format::R8G8B8A8_UNORM
        } else {
            vk::Format::B8G8R8A8_UNORM
        };

        let mut upload_buf =
            HostMappedBuffer::new(&self.ctx, pixels.len(), vk::BufferUsageFlags::TRANSFER_SRC)?;
        // SAFETY: `upload_buf` is newly created and not yet submitted to any queue.
        unsafe { upload_buf.write_bytes(&self.ctx.device, pixels) }?;

        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `self.ctx.device` is live and `width`/`height` are positive.
        let src_image = match unsafe { self.ctx.device.create_image(&img_info, None) } {
            Ok(i) => i,
            Err(err) => {
                upload_buf.destroy(&self.ctx.device);
                return Err(anyhow!("Failed to create test source VkImage: {err}"));
            },
        };
        // SAFETY: `src_image` belongs to `self.ctx.device`.
        let reqs = unsafe { self.ctx.device.get_image_memory_requirements(src_image) };
        let Some(mem_idx) =
            find_device_local_memory_type(reqs.memory_type_bits, self.ctx.memory_types())
        else {
            // SAFETY: destroys newly created test image and upload buffer.
            unsafe { self.ctx.device.destroy_image(src_image, None) };
            upload_buf.destroy(&self.ctx.device);
            bail!("No Vulkan memory type for test source image.");
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_idx);
        // SAFETY: `mem_idx` satisfies `reqs`.
        let src_mem = match unsafe { self.ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: destroys newly created test image and upload buffer.
                unsafe { self.ctx.device.destroy_image(src_image, None) };
                upload_buf.destroy(&self.ctx.device);
                return Err(anyhow!(
                    "Failed to allocate test source image memory: {err}"
                ));
            },
        };
        // SAFETY: `src_mem` satisfies `reqs` for `src_image`.
        if let Err(err) = unsafe { self.ctx.device.bind_image_memory(src_image, src_mem, 0) } {
            // SAFETY: destroys newly created test resources.
            unsafe {
                self.ctx.device.destroy_image(src_image, None);
                self.ctx.device.free_memory(src_mem, None);
            }
            upload_buf.destroy(&self.ctx.device);
            return Err(anyhow!("Failed to bind test source image memory: {err}"));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(src_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `src_image` is bound and format matches.
        let src_view = match unsafe { self.ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                // SAFETY: destroys newly created test resources.
                unsafe {
                    self.ctx.device.destroy_image(src_image, None);
                    self.ctx.device.free_memory(src_mem, None);
                }
                upload_buf.destroy(&self.ctx.device);
                return Err(anyhow!("Failed to create test source VkImageView: {err}"));
            },
        };

        // Upload host buffer -> `src_image` and transition to `SHADER_READ_ONLY_OPTIMAL`.
        let upload_res: Result<()> = (|| {
            let cmd = self.ctx.command_buffer;
            // SAFETY: command buffer is idle between synchronous submissions.
            unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
            }
            .context(loc!(), "Failed to reset upload command buffer.")?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` was just reset.
            unsafe { self.ctx.device.begin_command_buffer(cmd, &begin) }
                .context(loc!(), "Failed to begin upload command buffer.")?;

            let subresource = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_dst = [vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(src_image)
                .subresource_range(subresource)];
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            let to_read = [vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(src_image)
                .subresource_range(subresource)];

            // SAFETY: `cmd` is recording, `upload_buf` contains `width * height * 4` bytes,
            // and `src_image` has `TRANSFER_DST | SAMPLED` usage.
            unsafe {
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
                self.ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    upload_buf.buffer,
                    src_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_read,
                );
                self.ctx.device.end_command_buffer(cmd)
            }
            .context(loc!(), "Failed to end upload command buffer.")?;

            // SAFETY: `self.ctx.fence` is idle.
            unsafe { self.ctx.device.reset_fences(&[self.ctx.fence]) }
                .context(loc!(), "Failed to reset upload fence.")?;
            let cmd_bufs = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
            // SAFETY: `cmd` is executable and all resources stay live until fence wait.
            unsafe {
                self.ctx
                    .device
                    .queue_submit(self.ctx.compute_queue, &[submit], self.ctx.fence)
            }
            .context(loc!(), "Failed to submit upload command buffer.")?;
            // SAFETY: waits for upload completion before destroying `upload_buf`.
            unsafe {
                self.ctx
                    .device
                    .wait_for_fences(&[self.ctx.fence], true, VULKAN_FENCE_TIMEOUT_NS)
            }
            .context(loc!(), "Failed waiting on upload fence.")?;
            Ok(())
        })();

        upload_buf.destroy(&self.ctx.device);

        let mut no_acquire = None;
        let mut no_release = None;
        let result = match upload_res {
            Ok(()) => self.run_diff_and_pack(
                surface_id,
                generation,
                src_image,
                src_view,
                false,
                width,
                height,
                format,
                y_inverted,
                force_full,
                damage_rects,
                &mut no_acquire,
                &mut no_release,
                override_use_cached_copy,
            ),
            Err(err) => Err(err),
        };

        // SAFETY: `run_diff_and_pack` (or upload) waited on `self.ctx.fence`,
        // so `src_image`/`src_view`/`src_mem` are completely idle.
        unsafe {
            self.ctx.device.destroy_image_view(src_view, None);
            self.ctx.device.destroy_image(src_image, None);
            self.ctx.device.free_memory(src_mem, None);
        }

        result
    }
}

impl Drop for VulkanComputeEngine {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: wait idle and destroy every child Vulkan resource owned by
        // `self` before `self.ctx` drops its `VkDevice` and `VkInstance`.
        // Evidence: `device_wait_idle` ensures all submitted GPU work has
        // finished; each handle is drained/taken once and destroyed in strict
        // child-before-parent order.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        for (_, mut session) in self.video_sessions.drain() {
            session.destroy(&self.ctx);
        }
        for imported in self.import_cache.drain_all() {
            imported.destroy(&self.ctx.device);
        }
        for (_, shadow) in self.shadows.drain() {
            shadow.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.staging_buf.take() {
            buf.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.dirty_meta_buf.take() {
            buf.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.damage_buf.take() {
            buf.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.indirect_buf.take() {
            buf.destroy(&self.ctx.device);
        }
        self.bgra_to_nv12.destroy(&self.ctx.device);
        // SAFETY: all descriptor sets are freed implicitly with `descriptor_pool`;
        // pipelines and layouts are destroyed before `self.ctx` drops `device`.
        unsafe {
            self.ctx
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.ctx.device.destroy_pipeline(self.pack_pipeline, None);
            self.ctx.device.destroy_pipeline(self.diff_pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.pack_pipeline_layout, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.diff_pipeline_layout, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.pack_set_layout, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.diff_set_layout, None);
        }
    }
}

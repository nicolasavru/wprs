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
//! images, per-`(vk::Format, modifier)` DMA-BUF capability cache, bounded LRU
//! DMA-BUF `VkImage` import cache, explicit syncobj semaphore waiting, and
//! compacted staging readback.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::fmt;
use std::mem;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::fd::IntoRawFd;
use std::os::fd::OwnedFd;
use std::ptr;
use std::ptr::NonNull;
use std::slice;

use ash::vk;
use ash::vk::Handle as _;
use bytemuck::Pod;
use nix::sys::stat;
use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::Fourcc;
use smithay::backend::allocator::Modifier;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::dmabuf::WeakDmabuf;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::server::dmabuf::DmabufReadRect;
use crate::server::dmabuf::WprsSyncobjPoint;
use crate::server::dmabuf::wait_sync_file_fd;
use crate::server::vulkan::abi::CoarseMePushConstants;
use crate::server::vulkan::abi::CopyRectShiftPushConstants;
use crate::server::vulkan::abi::DIFF_FLAG_CACHE_MIRROR_ENABLED;
use crate::server::vulkan::abi::DIFF_FLAG_CACHE_REQUIRE_LOSSLESS;
use crate::server::vulkan::abi::DIFF_FLAG_DITHER_10BIT;
use crate::server::vulkan::abi::DIFF_FLAG_FORCE_FULL;
use crate::server::vulkan::abi::DIFF_FLAG_HAS_ALPHA;
use crate::server::vulkan::abi::DIFF_FLAG_Y_INVERT;
use crate::server::vulkan::abi::DamageRectGpu;
use crate::server::vulkan::abi::DiffScanPushConstants;
use crate::server::vulkan::abi::DirtyQuadMeta;
use crate::server::vulkan::abi::DownsampleLumaPushConstants;
use crate::server::vulkan::abi::ImageImportCache;
use crate::server::vulkan::abi::IndirectDispatchHeader;
use crate::server::vulkan::abi::MAX_DAMAGE_RECTS;
use crate::server::vulkan::abi::MAX_IMPORT_CACHE_ENTRIES;
use crate::server::vulkan::abi::MAX_ME_PROBES;
use crate::server::vulkan::abi::MeControlBuffer;
use crate::server::vulkan::abi::MeRefinePushConstants;
use crate::server::vulkan::abi::PackPushConstants;
use crate::server::vulkan::abi::ProbeVoteGpu;
use crate::server::vulkan::abi::VulkanDirtyFrame;
use crate::server::vulkan::abi::VulkanMotionSummary;
use crate::server::vulkan::abi::align_staging_bytes;
use crate::server::vulkan::abi::clamp_damage_rects_for_gpu;
use crate::server::vulkan::abi::luma_grid_dims;
use crate::server::vulkan::abi::max_staging_bytes_for_frame;
use crate::server::vulkan::abi::plan_coarse_me_grid;
use crate::server::vulkan::abi::plan_dirty_quad_patches;
use crate::server::vulkan::abi::quad_grid_dims;
use crate::server::vulkan::abi::validate_motion_result;
use crate::server::vulkan::context::VulkanComputeContext;
use crate::server::vulkan::gpu_hash::GpuTileHashKey;
use crate::server::vulkan::tile_cache_mirror::MAX_VRAM_CACHE_DELTAS_PER_FRAME;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_BUFFER_BYTES;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_SLOT_BYTES;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_SLOTS;
use crate::server::vulkan::tile_cache_mirror::VramCacheDelta;
use crate::server::vulkan::tile_cache_mirror::VramCacheSlot;
use crate::server::vulkan::wc_read::read_staging_bytes;
use crate::server::vulkan::wc_read::select_staging_memory_type;

const DIFF_AND_SCAN_SPV: &[u8] = include_bytes!("shaders/diff_and_scan.spv");
const PACK_DIRTY_TILES_SPV: &[u8] = include_bytes!("shaders/pack_dirty_tiles.spv");
const DOWNSAMPLE_LUMA8_SPV: &[u8] = include_bytes!("shaders/downsample_luma8.spv");
const COARSE_ME_VOTE_SPV: &[u8] = include_bytes!("shaders/coarse_me_vote.spv");
const ME_REFINE_AND_PLAN_SPV: &[u8] = include_bytes!("shaders/me_refine_and_plan.spv");
const COPY_RECT_SHIFT_SPV: &[u8] = include_bytes!("shaders/copy_rect_shift.spv");
const VULKAN_FENCE_TIMEOUT_NS: u64 = 30_000_000_000;
const MAX_DMABUF_MEMORY_PLANES: usize = 4;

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

/// Error returned by [`VulkanComputeEngine::process_dmabuf`], distinguishing
/// pre-submit import/setup errors (safe to fall back to GLES) from post-submit
/// errors where `release_point` may already have been signaled (`VK7`).
#[derive(Debug)]
pub(crate) struct VulkanProcessError {
    pub(crate) fallback_allowed: bool,
    pub(crate) error: anyhow::Error,
}

/// Vulkan format mapping for a directly supported DMA-BUF `Fourcc`.
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) struct VkFourccInfo {
    pub(crate) vk_format: vk::Format,
    pub(crate) has_alpha: bool,
    pub(crate) is_10bit: bool,
}

impl fmt::Debug for VkFourccInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkFourccInfo")
            .field("vk_format_raw", &self.vk_format.as_raw())
            .field("has_alpha", &self.has_alpha)
            .field("is_10bit", &self.is_10bit)
            .finish()
    }
}

/// Maps a DRM `Fourcc` supported by our direct Vulkan compute shader (strictly
/// via `SAMPLED` `sampler2D`, never `STORAGE_IMAGE`, avoiding NVIDIA's
/// `A2R10G10B10` storage-image R/B swap).
///
/// Supports the 4 8-bit RGB formats and 4 10-bit RGB formats; excludes FP16,
/// `P010`, `NV12`, `R8`, and `RG88` until HDR/YUV support lands.
pub(crate) fn vk_format_for_fourcc(fourcc: Fourcc) -> Option<VkFourccInfo> {
    match fourcc {
        Fourcc::Argb8888 => Some(VkFourccInfo {
            vk_format: vk::Format::B8G8R8A8_UNORM,
            has_alpha: true,
            is_10bit: false,
        }),
        Fourcc::Xrgb8888 => Some(VkFourccInfo {
            vk_format: vk::Format::B8G8R8A8_UNORM,
            has_alpha: false,
            is_10bit: false,
        }),
        Fourcc::Abgr8888 => Some(VkFourccInfo {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            has_alpha: true,
            is_10bit: false,
        }),
        Fourcc::Xbgr8888 => Some(VkFourccInfo {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            has_alpha: false,
            is_10bit: false,
        }),
        Fourcc::Argb2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2R10G10B10_UNORM_PACK32,
            has_alpha: true,
            is_10bit: true,
        }),
        Fourcc::Xrgb2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2R10G10B10_UNORM_PACK32,
            has_alpha: false,
            is_10bit: true,
        }),
        Fourcc::Abgr2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            has_alpha: true,
            is_10bit: true,
        }),
        Fourcc::Xbgr2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            has_alpha: false,
            is_10bit: true,
        }),
        _ => None,
    }
}

/// Validates a DMA-BUF's plane count against Vulkan's 4-plane maximum
/// (`MEMORY_PLANE_0..3_EXT`) and the modifier's queried plane count (`W1`).
pub(crate) fn validate_dmabuf_plane_count(num_planes: usize, expected_planes: u32) -> Result<()> {
    if num_planes == 0 || num_planes > MAX_DMABUF_MEMORY_PLANES {
        bail!(
            "DMA-BUF plane count {num_planes} outside supported Vulkan range 1..={MAX_DMABUF_MEMORY_PLANES}."
        );
    }
    if num_planes != expected_planes as usize {
        bail!(
            "DMA-BUF plane count {num_planes} does not match Vulkan modifier plane count {expected_planes}."
        );
    }
    Ok(())
}

/// Validates a DMA-BUF's dimensions against `max_extent` queried via
/// `vkGetPhysicalDeviceImageFormatProperties2` (`W3`).
pub(crate) fn validate_dmabuf_extent(
    width: u32,
    height: u32,
    max_extent: vk::Extent3D,
) -> Result<()> {
    if width == 0 || height == 0 {
        bail!("Zero DMA-BUF dimension {width}x{height}.");
    }
    if width > max_extent.width || height > max_extent.height {
        bail!(
            "DMA-BUF extent {width}x{height} exceeds Vulkan maxExtent {}x{}.",
            max_extent.width,
            max_extent.height
        );
    }
    Ok(())
}

/// Cached per-`(vk::Format, modifier)` DMA-BUF import capabilities queried via
/// `vkGetPhysicalDeviceFormatProperties2` +
/// `vkGetPhysicalDeviceImageFormatProperties2` (`W3`, `G11`).
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) struct CachedModifierCaps {
    pub(crate) tiling: vk::ImageTiling,
    pub(crate) plane_count: u32,
    pub(crate) supports_disjoint: bool,
    pub(crate) max_extent: vk::Extent3D,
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
///
/// Mapped memory is zero-initialized once upon creation (`SB3`) so alignment
/// padding between compacted staging patches is always initialized before host
/// slice reads.
struct HostMappedBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    // Safety invariant: `mapped` is non-null, initialized across `0..size`, and
    // valid for reads/writes of `size` bytes while `memory` remains mapped and
    // no GPU command buffer accessing `buffer` is concurrently executing.
    mapped: NonNull<u8>,
    size: usize,
    is_cached: bool,
    is_coherent: bool,
}

impl HostMappedBuffer {
    fn new(ctx: &VulkanComputeContext, size: usize, usage: vk::BufferUsageFlags) -> Result<Self> {
        struct InitGuard<'a> {
            device: &'a ash::Device,
            buffer: vk::Buffer,
            memory: vk::DeviceMemory,
            is_mapped: bool,
        }

        impl Drop for InitGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: destroys only initialized handles on error paths;
                // never submitted to any queue.
                unsafe {
                    if self.is_mapped && !self.memory.is_null() {
                        self.device.unmap_memory(self.memory);
                    }
                    if !self.buffer.is_null() {
                        self.device.destroy_buffer(self.buffer, None);
                    }
                    if !self.memory.is_null() {
                        self.device.free_memory(self.memory, None);
                    }
                }
            }
        }

        let size = size.max(16);
        assert!(
            size <= isize::MAX as usize,
            "HostMappedBuffer size {size} exceeds isize::MAX"
        );
        let mut guard = InitGuard {
            device: &ctx.device,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            is_mapped: false,
        };

        let buf_info = vk::BufferCreateInfo::default()
            .size(size as vk::DeviceSize)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `ctx.device` is live and `buf_info` has positive size.
        guard.buffer = unsafe { ctx.device.create_buffer(&buf_info, None) }
            .context(loc!(), "Failed to create Vulkan host-mapped buffer.")?;

        // SAFETY: `guard.buffer` belongs to `ctx.device`.
        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(guard.buffer) };
        let Some(choice) = select_staging_memory_type(reqs.memory_type_bits, ctx.memory_types())
        else {
            bail!("No HOST_VISIBLE Vulkan memory type available for staging buffer.");
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(choice.type_index);
        // SAFETY: `choice.type_index` is valid for `ctx.physical_device` and `reqs.size > 0`.
        guard.memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
            .context(loc!(), "Failed to allocate Vulkan staging memory.")?;

        // SAFETY: `guard.memory` satisfies `reqs` for `guard.buffer` and offset 0 is aligned.
        unsafe { ctx.device.bind_buffer_memory(guard.buffer, guard.memory, 0) }
            .context(loc!(), "Failed to bind Vulkan staging buffer memory.")?;

        // SAFETY: `guard.memory` has `HOST_VISIBLE` and is not currently mapped.
        let raw_ptr = unsafe {
            ctx.device
                .map_memory(guard.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .context(loc!(), "Failed to map Vulkan staging memory.")?;
        guard.is_mapped = true;

        let mapped = NonNull::new(raw_ptr.cast::<u8>())
            .context(loc!(), "vkMapMemory returned null pointer.")?;

        // Zero-initialize mapped memory once so 32-byte staging alignment gaps
        // and unwritten tail slots are initialized before host slice reads (`SB3`).
        // SAFETY:
        // Operation: `ptr::write_bytes(mapped.as_ptr(), 0, size)`.
        // Contract: `mapped.as_ptr()` must be valid for writes of `size` bytes
        // within one live allocation, with exclusive access.
        // Evidence: `guard.memory` was just allocated with `reqs.size >= size`
        // (`size <= isize::MAX`), mapped at offset 0, and has never been exposed
        // to the GPU or any other reference.
        unsafe {
            ptr::write_bytes(mapped.as_ptr(), 0, size);
        }

        let buf = Self {
            buffer: guard.buffer,
            memory: guard.memory,
            mapped,
            size,
            is_cached: choice.is_cached,
            is_coherent: choice.is_coherent,
        };
        buf.flush_if_needed(&ctx.device)?;
        // Disarm `guard` now that `buf` owns all handles.
        guard.is_mapped = false;
        guard.buffer = vk::Buffer::null();
        guard.memory = vk::DeviceMemory::null();
        Ok(buf)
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
    /// Caller must ensure `device` is the owning `VkDevice` for `self`, no GPU
    /// command buffer is concurrently reading or writing `self.buffer`, and
    /// `self.memory` has not been unmapped or destroyed.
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
        // Use raw `ptr::copy_nonoverlapping` rather than `slice::from_raw_parts_mut`
        // so write-only mapped memory never relies on prior initialization (`SB32`).
        // SAFETY:
        // Operation: `ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped.as_ptr(), bytes.len())`.
        // Contract: source valid for reads of `bytes.len()` bytes, destination
        // valid for writes of `bytes.len()` bytes, and non-overlapping.
        // Evidence:
        // - `bytes: &[u8]` is a live initialized slice.
        // - `self.mapped` points to a live mapped Vulkan allocation of `self.size`
        //   bytes (`bytes.len() <= self.size <= isize::MAX`), disjoint from
        //   Rust-allocated `bytes` and idle on the GPU per `# Safety`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped.as_ptr(), bytes.len());
        }
        self.flush_if_needed(device)
    }

    /// Copies `dst.len()` bytes from byte offset 0 into `dst` after GPU
    /// completion, using normal WB copies when `use_cached_copy` is `true` and
    /// the WC streaming reader (`vmovntdqa` / `movntdqa`) when `false`.
    ///
    /// # Safety
    /// Caller must ensure `device` is the owning `VkDevice` for `self`, all GPU
    /// writes to `self.buffer` have completed (fence signaled + host visibility
    /// barrier), no GPU work concurrently writes to `self.buffer`, and
    /// `self.memory` remains mapped.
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
        //   zero-initialized in `Self::new` (`dst.len() <= self.size <= isize::MAX`).
        // - Caller's `# Safety` precondition guarantees GPU writes have
        //   completed and memory was invalidated above if non-coherent.
        let src = unsafe { slice::from_raw_parts(self.mapped.as_ptr(), dst.len()) };
        read_staging_bytes(src, dst, use_cached_copy);
        Ok(())
    }

    /// Reads a single `Pod` struct from byte offset 0 after GPU completion.
    ///
    /// # Safety
    /// Same preconditions as [`Self::read_bytes`]: `device` must own `self`,
    /// all GPU writes to `self.buffer` must be complete and visible to the
    /// host, and no GPU work may concurrently access `self.buffer`.
    unsafe fn read_pod<T: Pod>(&self, device: &ash::Device) -> Result<T> {
        let mut out = T::zeroed();
        // SAFETY: delegates directly to `self.read_bytes` with the identical
        // GPU-idle precondition; `bytemuck::bytes_of_mut` yields a valid
        // `size_of::<T>()` byte slice for `Pod` `T`.
        unsafe { self.read_bytes(device, bytemuck::bytes_of_mut(&mut out), self.is_cached) }?;
        Ok(out)
    }

    /// Reads `count` contiguous `Pod` elements from byte offset 0 after GPU
    /// completion.
    ///
    /// # Safety
    /// Same preconditions as [`Self::read_bytes`]: `device` must own `self`,
    /// all GPU writes to `self.buffer` must be complete and visible to the
    /// host, and no GPU work may concurrently access `self.buffer`.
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

/// Device-local Vulkan storage buffer used for `1/8`-scale luma pyramids
/// (`prev_luma_buf` / `curr_luma_buf`) and intermediate coarse-ME probe votes.
struct DeviceLocalBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
}

impl DeviceLocalBuffer {
    fn new(ctx: &VulkanComputeContext, size: usize, usage: vk::BufferUsageFlags) -> Result<Self> {
        let size = size.max(16);
        let mut buf = Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size,
        };
        let init_res: Result<()> = (|| {
            let buf_info = vk::BufferCreateInfo::default()
                .size(size as vk::DeviceSize)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: `ctx.device` is live and `size` is positive.
            buf.buffer = unsafe { ctx.device.create_buffer(&buf_info, None) }
                .context(loc!(), "Failed to create device-local Vulkan buffer.")?;

            // SAFETY: `buf.buffer` belongs to `ctx.device`.
            let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buf.buffer) };
            let mem_type_idx =
                find_device_local_memory_type(reqs.memory_type_bits, ctx.memory_types()).context(
                    loc!(),
                    "No suitable Vulkan memory type for device-local buffer.",
                )?;
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_type_idx);
            // SAFETY: `mem_type_idx` satisfies `reqs`.
            buf.memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
                .context(loc!(), "Failed to allocate device-local Vulkan memory.")?;
            // SAFETY: `buf.memory` satisfies `reqs` for `buf.buffer` at offset 0.
            unsafe { ctx.device.bind_buffer_memory(buf.buffer, buf.memory, 0) }
                .context(loc!(), "Failed to bind device-local Vulkan buffer memory.")?;
            Ok(())
        })();
        if let Err(err) = init_res {
            buf.destroy(&ctx.device);
            return Err(err);
        }
        Ok(buf)
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: caller ensures the GPU is idle with respect to this buffer;
        // non-null handles are destroyed in reverse order once.
        unsafe {
            if !self.buffer.is_null() {
                device.destroy_buffer(self.buffer, None);
            }
            if !self.memory.is_null() {
                device.free_memory(self.memory, None);
            }
        }
    }
}

/// Shared engine-wide VRAM scratch image (`B8G8R8A8_UNORM` viewed as `R32_UINT`)
/// lazily allocated on the first ME-eligible incremental frame for overlap-safe
/// two-pass VRAM `CopyRect` shadow shifting (`copy_rect_shift.comp`).
struct ScratchShadowImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    r32ui_view: vk::ImageView,
    width: u32,
    height: u32,
    layout: vk::ImageLayout,
}

impl ScratchShadowImage {
    fn new(ctx: &VulkanComputeContext, width: u32, height: u32) -> Result<Self> {
        let mut scratch = Self {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            r32ui_view: vk::ImageView::null(),
            width,
            height,
            layout: vk::ImageLayout::UNDEFINED,
        };
        let init_res: Result<()> = (|| {
            let view_formats = [vk::Format::B8G8R8A8_UNORM, vk::Format::R32_UINT];
            let mut format_list =
                vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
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
                .usage(vk::ImageUsageFlags::STORAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut format_list);
            // SAFETY: `ctx.device` is live, `width`/`height` are positive, and
            // `B8G8R8A8_UNORM` + `R32_UINT` are format-compatible 32-bit formats.
            scratch.image = unsafe { ctx.device.create_image(&image_info, None) }
                .context(loc!(), "Failed to create VRAM scroll scratch image.")?;
            // SAFETY: `scratch.image` belongs to `ctx.device`.
            let reqs = unsafe { ctx.device.get_image_memory_requirements(scratch.image) };
            let mem_type_idx =
                find_device_local_memory_type(reqs.memory_type_bits, ctx.memory_types()).context(
                    loc!(),
                    "No suitable Vulkan memory type for VRAM scroll scratch image.",
                )?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(scratch.image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_type_idx)
                .push_next(&mut dedicated);
            // SAFETY: `mem_type_idx` satisfies `reqs` and `scratch.image` is live.
            scratch.memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
                .context(loc!(), "Failed to allocate VRAM scroll scratch memory.")?;
            // SAFETY: `scratch.memory` satisfies `reqs` for `scratch.image`.
            unsafe {
                ctx.device
                    .bind_image_memory(scratch.image, scratch.memory, 0)
            }
            .context(loc!(), "Failed to bind VRAM scroll scratch image memory.")?;
            let mut view_usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(scratch.image)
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
            // SAFETY: `scratch.image` includes `R32_UINT` in its mutable format list.
            scratch.r32ui_view = unsafe { ctx.device.create_image_view(&view_info, None) }
                .context(
                    loc!(),
                    "Failed to create R32_UINT view for VRAM scroll scratch.",
                )?;
            Ok(())
        })();
        if let Err(err) = init_res {
            scratch.destroy(&ctx.device);
            return Err(err);
        }
        Ok(scratch)
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: caller guarantees the GPU is idle with respect to this image;
        // non-null handles are destroyed in reverse order once.
        unsafe {
            if !self.r32ui_view.is_null() {
                device.destroy_image_view(self.r32ui_view, None);
            }
            if !self.image.is_null() {
                device.destroy_image(self.image, None);
            }
            if !self.memory.is_null() {
                device.free_memory(self.memory, None);
            }
        }
    }
}

/// Per-surface VRAM shadow image (`VK_FORMAT_B8G8R8A8_UNORM`,
/// `STORAGE | TRANSFER_DST | TRANSFER_SRC`, viewed as `VK_FORMAT_R32_UINT` for
/// compute `uimage2D` read/write), paired with a `1/8`-scale packed luma
/// pyramid buffer (`126 KiB` at 4K) for GPU coarse motion estimation.
struct SurfaceShadowImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    r32ui_view: vk::ImageView,
    prev_luma_buf: Option<DeviceLocalBuffer>,
    luma_bytes: usize,
    width: u32,
    height: u32,
    format: BufferFormat,
    generation: u64,
    layout: vk::ImageLayout,
    initialized: bool,
    last_motion: Option<(i32, i32)>,
}

impl SurfaceShadowImage {
    fn new(
        ctx: &VulkanComputeContext,
        width: u32,
        height: u32,
        format: BufferFormat,
        generation: u64,
    ) -> Result<Self> {
        let mut shadow = Self {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            r32ui_view: vk::ImageView::null(),
            prev_luma_buf: None,
            luma_bytes: 0,
            width,
            height,
            format,
            generation,
            layout: vk::ImageLayout::UNDEFINED,
            initialized: false,
            last_motion: None,
        };

        let init_res: Result<()> = (|| {
            let view_formats = [vk::Format::B8G8R8A8_UNORM, vk::Format::R32_UINT];
            let mut format_list =
                vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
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
            shadow.image = unsafe { ctx.device.create_image(&image_info, None) }
                .context(loc!(), "Failed to create per-surface Vulkan shadow image.")?;

            // SAFETY: `shadow.image` belongs to `ctx.device`.
            let reqs = unsafe { ctx.device.get_image_memory_requirements(shadow.image) };
            let mem_type_idx =
                find_device_local_memory_type(reqs.memory_type_bits, ctx.memory_types()).context(
                    loc!(),
                    "No suitable Vulkan memory type for VRAM shadow image.",
                )?;

            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(shadow.image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_type_idx)
                .push_next(&mut dedicated);
            // SAFETY: `mem_type_idx` satisfies `reqs` and `shadow.image` is live.
            shadow.memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
                .context(loc!(), "Failed to allocate VRAM shadow memory.")?;

            // SAFETY: `shadow.memory` satisfies `reqs` for `shadow.image`.
            unsafe { ctx.device.bind_image_memory(shadow.image, shadow.memory, 0) }
                .context(loc!(), "Failed to bind VRAM shadow image memory.")?;

            let mut view_usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(shadow.image)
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
            // SAFETY: `shadow.image` was created with `MUTABLE_FORMAT | EXTENDED_USAGE`
            // including `R32_UINT` in its format list, and `R32_UINT` has mandatory
            // `STORAGE_IMAGE_BIT` support on all Vulkan 1.2 devices.
            shadow.r32ui_view = unsafe { ctx.device.create_image_view(&view_info, None) }.context(
                loc!(),
                "Failed to create R32_UINT storage view for VRAM shadow.",
            )?;

            if let Some((_, _, _, luma_bytes)) = luma_grid_dims(width, height) {
                shadow.prev_luma_buf = Some(DeviceLocalBuffer::new(
                    ctx,
                    luma_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                )?);
                shadow.luma_bytes = luma_bytes;
            }

            Ok(())
        })();

        if let Err(err) = init_res {
            shadow.destroy(&ctx.device);
            return Err(err);
        }
        Ok(shadow)
    }

    fn destroy(mut self, device: &ash::Device) {
        if let Some(buf) = self.prev_luma_buf.take() {
            buf.destroy(device);
        }
        // SAFETY: caller guarantees the GPU is idle with respect to this
        // surface's shadow image; non-null handles are destroyed in reverse order once.
        unsafe {
            if !self.r32ui_view.is_null() {
                device.destroy_image_view(self.r32ui_view, None);
            }
            if !self.image.is_null() {
                device.destroy_image(self.image, None);
            }
            if !self.memory.is_null() {
                device.free_memory(self.memory, None);
            }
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
    is_10bit: bool,
}

impl ImportedDmabufImage {
    fn destroy(self, device: &ash::Device) {
        // SAFETY: caller guarantees no command buffer references this image
        // (worker submits synchronously and waits on fence before returning).
        unsafe {
            if !self.view.is_null() {
                device.destroy_image_view(self.view, None);
            }
            if !self.image.is_null() {
                device.destroy_image(self.image, None);
            }
            for mem in self.memories {
                if !mem.is_null() {
                    device.free_memory(mem, None);
                }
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

/// Queries `vkGetPhysicalDeviceImageFormatProperties2` for `(vk_format, modifier)`
/// with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`, verifying
/// `SAMPLED_IMAGE` + `IMPORTABLE_BIT` and capturing `maxExtent` (`W3`, `G11`).
fn query_dmabuf_modifier_caps(
    ctx: &VulkanComputeContext,
    vk_format: vk::Format,
    modifier: Modifier,
) -> Option<CachedModifierCaps> {
    if !ctx.supports_dmabuf_import {
        return None;
    }

    if modifier == Modifier::Invalid {
        // Implicit-modifier DMA-BUF (`DRM_FORMAT_MOD_INVALID`): single-plane
        // only; probe `OPTIMAL` first, then `LINEAR` (`G11`).
        let mut fmt_props = vk::FormatProperties2::default();
        // SAFETY: `ctx.physical_device` belongs to `ctx.instance`.
        unsafe {
            ctx.instance.get_physical_device_format_properties2(
                ctx.physical_device,
                vk_format,
                &mut fmt_props,
            );
        }
        for (tiling, tiling_features) in [
            (
                vk::ImageTiling::OPTIMAL,
                fmt_props.format_properties.optimal_tiling_features,
            ),
            (
                vk::ImageTiling::LINEAR,
                fmt_props.format_properties.linear_tiling_features,
            ),
        ] {
            if !tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                continue;
            }
            let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let img_fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(vk_format)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(tiling)
                .usage(vk::ImageUsageFlags::SAMPLED)
                .push_next(&mut ext_info);
            let mut ext_props = vk::ExternalImageFormatProperties::default();
            let (res, max_extent) = {
                let mut out_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
                // SAFETY: `ctx.physical_device` is Vulkan 1.2+ with DMA-BUF external memory.
                let res = unsafe {
                    ctx.instance.get_physical_device_image_format_properties2(
                        ctx.physical_device,
                        &img_fmt_info,
                        &mut out_props,
                    )
                };
                (res, out_props.image_format_properties.max_extent)
            };
            if res.is_ok()
                && ext_props
                    .external_memory_properties
                    .external_memory_features
                    .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            {
                return Some(CachedModifierCaps {
                    tiling,
                    plane_count: 1,
                    supports_disjoint: false,
                    max_extent,
                });
            }
        }
        return None;
    }

    let modifier_u64 = u64::from(modifier);
    let mod_props = query_drm_modifier_props(ctx, vk_format, modifier_u64)?;
    if !mod_props
        .drm_format_modifier_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
    {
        return None;
    }
    if mod_props.drm_format_modifier_plane_count == 0
        || (mod_props.drm_format_modifier_plane_count as usize) > MAX_DMABUF_MEMORY_PLANES
    {
        return None;
    }

    let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut mod_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(modifier_u64)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let img_fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(vk_format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .push_next(&mut ext_info)
        .push_next(&mut mod_info);
    let mut ext_props = vk::ExternalImageFormatProperties::default();
    let (res, max_extent) = {
        let mut out_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
        // SAFETY: `ctx.physical_device` advertises `VK_EXT_image_drm_format_modifier`
        // and `VK_EXT_external_memory_dma_buf`.
        let res = unsafe {
            ctx.instance.get_physical_device_image_format_properties2(
                ctx.physical_device,
                &img_fmt_info,
                &mut out_props,
            )
        };
        (res, out_props.image_format_properties.max_extent)
    };
    if res.is_err() {
        return None;
    }
    if !ext_props
        .external_memory_properties
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
    {
        return None;
    }

    Some(CachedModifierCaps {
        tiling: vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
        plane_count: mod_props.drm_format_modifier_plane_count,
        supports_disjoint: mod_props
            .drm_format_modifier_tiling_features
            .contains(vk::FormatFeatureFlags::DISJOINT),
        max_extent,
    })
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
    fourcc_info: VkFourccInfo,
    caps: CachedModifierCaps,
) -> Result<ImportedDmabufImage> {
    if !ctx.supports_dmabuf_import {
        bail!("Vulkan context was initialized without DMA-BUF import extensions.");
    }
    let ext_mem_fd = ctx
        .external_memory_fd
        .as_ref()
        .context(loc!(), "VK_KHR_external_memory_fd device table missing.")?;

    let fmt = dmabuf.format();
    let vk_format = fourcc_info.vk_format;
    let num_planes = dmabuf.num_planes();
    validate_dmabuf_plane_count(num_planes, caps.plane_count)?;

    let size = dmabuf.size();
    let width = u32::try_from(size.w).context(loc!(), "Negative DMA-BUF width.")?;
    let height = u32::try_from(size.h).context(loc!(), "Negative DMA-BUF height.")?;
    validate_dmabuf_extent(width, height, caps.max_extent)?;

    let disjoint = planes_are_disjoint(dmabuf);
    if disjoint && !caps.supports_disjoint {
        bail!(
            "Multi-plane disjoint DMA-BUF requires VK_FORMAT_FEATURE_DISJOINT_BIT for modifier {:#x}.",
            u64::from(fmt.modifier)
        );
    }
    if disjoint && caps.tiling != vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
        bail!("Disjoint multi-plane import requires explicit DRM format modifier tiling.");
    }

    let mut imported = ImportedDmabufImage {
        image: vk::Image::null(),
        memories: Vec::with_capacity(if disjoint { num_planes } else { 1 }),
        view: vk::ImageView::null(),
        width,
        height,
        y_inverted: dmabuf.y_inverted(),
        is_10bit: fourcc_info.is_10bit,
    };

    let init_res: Result<()> = (|| {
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
            .drm_format_modifier(u64::from(fmt.modifier))
            .plane_layouts(&plane_layouts);
        let image_flags = if disjoint {
            vk::ImageCreateFlags::DISJOINT
        } else {
            vk::ImageCreateFlags::empty()
        };
        let mut image_info = vk::ImageCreateInfo::default()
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
            .tiling(caps.tiling)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_image_info);
        if caps.tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
            image_info = image_info.push_next(&mut mod_create_info);
        }

        // SAFETY: `ctx.device` has `VK_EXT_image_drm_format_modifier` and
        // `VK_EXT_external_memory_dma_buf`; when using explicit modifier tiling,
        // `plane_layouts` matches the queried modifier plane count and stays live.
        imported.image = unsafe { ctx.device.create_image(&image_info, None) }
            .context(loc!(), "Failed to create DMA-BUF VkImage.")?;

        let handles: Vec<BorrowedFd<'_>> = dmabuf.handles().collect();
        if handles.len() != num_planes {
            bail!(
                "DMA-BUF handle iterator count {} != num_planes {num_planes}.",
                handles.len()
            );
        }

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

            let req_info = vk::ImageMemoryRequirementsInfo2::default().image(imported.image);
            let mut reqs2 = vk::MemoryRequirements2::default();
            // SAFETY: `imported.image` belongs to `ctx.device`.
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
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(imported.image);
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
            imported.memories.push(mem);

            // SAFETY: `mem` satisfies `reqs2` for `imported.image`.
            unsafe { ctx.device.bind_image_memory(imported.image, mem, 0) }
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
                    .image(imported.image)
                    .push_next(&mut plane_req);
                let mut reqs2 = vk::MemoryRequirements2::default();
                // SAFETY: `imported.image` was created with `DISJOINT` and
                // `aspect` matches plane index (`plane_idx < 4` validated above).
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

                // Omit `VkMemoryDedicatedAllocateInfo { image }` on `DISJOINT`
                // images per `VUID-VkMemoryDedicatedAllocateInfo-image-01797` (`W1` / `VK4`).
                let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                    .fd(dup_fd.as_raw_fd());
                let alloc_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs2.memory_requirements.size)
                    .memory_type_index(mem_type_idx)
                    .push_next(&mut import_info);
                // SAFETY: same Vulkan fd ownership transfer contract as above;
                // `into_raw_fd()` runs strictly on `Ok(mem)`.
                let mem = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
                    .context(loc!(), "Failed to import disjoint DMA-BUF plane memory.")?;
                let _ = dup_fd.into_raw_fd();
                imported.memories.push(mem);
                bind_plane_infos.push(vk::BindImagePlaneMemoryInfo::default().plane_aspect(aspect));
            }
            let bind_infos: Vec<vk::BindImageMemoryInfo<'_>> = imported
                .memories
                .iter()
                .zip(bind_plane_infos.iter_mut())
                .map(|(&mem, plane_info)| {
                    vk::BindImageMemoryInfo::default()
                        .image(imported.image)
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

        let view_info = vk::ImageViewCreateInfo::default()
            .image(imported.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `imported.image` is bound and `vk_format` matches its creation format.
        imported.view = unsafe { ctx.device.create_image_view(&view_info, None) }
            .context(loc!(), "Failed to create VkImageView for DMA-BUF.")?;

        Ok(())
    })();

    if let Err(err) = init_res {
        imported.destroy(&ctx.device);
        return Err(err);
    }
    Ok(imported)
}

fn binding_layout(
    binding: u32,
    descriptor_type: vk::DescriptorType,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(descriptor_type)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn create_compute_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    label: &str,
) -> Result<vk::DescriptorSetLayout> {
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    // SAFETY: `device` is live and `bindings` matches the corresponding SPIR-V shader.
    unsafe { device.create_descriptor_set_layout(&info, None) }.with_context(loc!(), || {
        format!("Failed to create {label} descriptor set layout.")
    })
}

fn create_compute_pipeline_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_constant_size: usize,
    label: &str,
) -> Result<vk::PipelineLayout> {
    let pc_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size as u32)];
    let set_layouts = [set_layout];
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pc_ranges);
    // SAFETY: `set_layout` belongs to `device` and `push_constant_size <= 128`.
    unsafe { device.create_pipeline_layout(&info, None) }.with_context(loc!(), || {
        format!("Failed to create {label} pipeline layout.")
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

/// Complete Vulkan compute DMA-BUF diff/scan/pack + coarse motion estimation
/// engine owned exclusively by the readback worker thread (or test harness).
pub(crate) struct VulkanComputeEngine {
    diff_set_layout: vk::DescriptorSetLayout,
    pack_set_layout: vk::DescriptorSetLayout,
    downsample_set_layout: vk::DescriptorSetLayout,
    coarse_me_set_layout: vk::DescriptorSetLayout,
    refine_set_layout: vk::DescriptorSetLayout,
    copy_shift_set_layout: vk::DescriptorSetLayout,
    diff_pipeline_layout: vk::PipelineLayout,
    pack_pipeline_layout: vk::PipelineLayout,
    downsample_pipeline_layout: vk::PipelineLayout,
    coarse_me_pipeline_layout: vk::PipelineLayout,
    refine_pipeline_layout: vk::PipelineLayout,
    copy_shift_pipeline_layout: vk::PipelineLayout,
    diff_pipeline: vk::Pipeline,
    pack_pipeline: vk::Pipeline,
    downsample_pipeline: vk::Pipeline,
    coarse_me_pipeline: vk::Pipeline,
    refine_pipeline: vk::Pipeline,
    copy_shift_pipeline: vk::Pipeline,
    descriptor_pool: vk::DescriptorPool,
    diff_set: vk::DescriptorSet,
    pack_set: vk::DescriptorSet,
    downsample_set: vk::DescriptorSet,
    coarse_me_set: vk::DescriptorSet,
    refine_set: vk::DescriptorSet,
    copy_shift_set: vk::DescriptorSet,
    indirect_buf: Option<HostMappedBuffer>,
    damage_buf: Option<HostMappedBuffer>,
    dirty_meta_buf: Option<HostMappedBuffer>,
    staging_buf: Option<HostMappedBuffer>,
    me_control_buf: Option<HostMappedBuffer>,
    curr_luma_buf: Option<DeviceLocalBuffer>,
    me_probes_buf: Option<DeviceLocalBuffer>,
    vram_cache_buf: Option<DeviceLocalBuffer>,
    vram_cache_key: GpuTileHashKey,
    vram_cache_enabled: bool,
    vram_cache_needs_clear: bool,
    pending_cache_delta_order: VecDeque<u32>,
    pending_cache_deltas: HashMap<u32, VramCacheSlot>,
    scroll_scratch: Option<ScratchShadowImage>,
    dirty_meta_cap: usize,
    staging_cap_bytes: usize,
    poisoned: bool,
    shadows: HashMap<WlSurfaceId, SurfaceShadowImage>,
    import_cache: ImageImportCache<WeakDmabuf, ImportedDmabufImage>,
    modifier_cap_cache: HashMap<(vk::Format, u64), Option<CachedModifierCaps>>,
    failed_import_formats: HashSet<(Fourcc, u64)>,
    #[cfg(test)]
    destroy_surface_count: u64,
    // Drop-order invariant: `ctx` is declared LAST and all Vulkan child handles
    // above are explicitly destroyed inside `Drop::drop` before `ctx` drops.
    ctx: VulkanComputeContext,
}

impl VulkanComputeEngine {
    /// Initializes the Vulkan compute pipelines and reusable host-visible
    /// staging/metadata buffers on `ctx`.
    pub(crate) fn new(ctx: VulkanComputeContext) -> Result<Self> {
        let mut engine = Self {
            diff_set_layout: vk::DescriptorSetLayout::null(),
            pack_set_layout: vk::DescriptorSetLayout::null(),
            downsample_set_layout: vk::DescriptorSetLayout::null(),
            coarse_me_set_layout: vk::DescriptorSetLayout::null(),
            refine_set_layout: vk::DescriptorSetLayout::null(),
            copy_shift_set_layout: vk::DescriptorSetLayout::null(),
            diff_pipeline_layout: vk::PipelineLayout::null(),
            pack_pipeline_layout: vk::PipelineLayout::null(),
            downsample_pipeline_layout: vk::PipelineLayout::null(),
            coarse_me_pipeline_layout: vk::PipelineLayout::null(),
            refine_pipeline_layout: vk::PipelineLayout::null(),
            copy_shift_pipeline_layout: vk::PipelineLayout::null(),
            diff_pipeline: vk::Pipeline::null(),
            pack_pipeline: vk::Pipeline::null(),
            downsample_pipeline: vk::Pipeline::null(),
            coarse_me_pipeline: vk::Pipeline::null(),
            refine_pipeline: vk::Pipeline::null(),
            copy_shift_pipeline: vk::Pipeline::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            diff_set: vk::DescriptorSet::null(),
            pack_set: vk::DescriptorSet::null(),
            downsample_set: vk::DescriptorSet::null(),
            coarse_me_set: vk::DescriptorSet::null(),
            refine_set: vk::DescriptorSet::null(),
            copy_shift_set: vk::DescriptorSet::null(),
            indirect_buf: None,
            damage_buf: None,
            dirty_meta_buf: None,
            staging_buf: None,
            me_control_buf: None,
            curr_luma_buf: None,
            me_probes_buf: None,
            vram_cache_buf: None,
            vram_cache_key: GpuTileHashKey::random(),
            vram_cache_enabled: false,
            vram_cache_needs_clear: true,
            pending_cache_delta_order: VecDeque::new(),
            pending_cache_deltas: HashMap::new(),
            scroll_scratch: None,
            dirty_meta_cap: 0,
            staging_cap_bytes: 0,
            poisoned: false,
            shadows: HashMap::new(),
            import_cache: ImageImportCache::new(MAX_IMPORT_CACHE_ENTRIES),
            modifier_cap_cache: HashMap::new(),
            failed_import_formats: HashSet::new(),
            #[cfg(test)]
            destroy_surface_count: 0,
            ctx,
        };

        let diff_bindings = [
            binding_layout(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            binding_layout(1, vk::DescriptorType::STORAGE_IMAGE),
            binding_layout(2, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(3, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(4, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(5, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(6, vk::DescriptorType::STORAGE_BUFFER),
        ];
        engine.diff_set_layout =
            create_compute_set_layout(&engine.ctx.device, &diff_bindings, "diff_and_scan")?;

        let pack_bindings = [
            binding_layout(0, vk::DescriptorType::STORAGE_IMAGE),
            binding_layout(1, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(2, vk::DescriptorType::STORAGE_BUFFER),
        ];
        engine.pack_set_layout =
            create_compute_set_layout(&engine.ctx.device, &pack_bindings, "pack_dirty_tiles")?;

        let downsample_bindings = [
            binding_layout(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            binding_layout(1, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(2, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(3, vk::DescriptorType::STORAGE_BUFFER),
        ];
        engine.downsample_set_layout = create_compute_set_layout(
            &engine.ctx.device,
            &downsample_bindings,
            "downsample_luma8",
        )?;

        let coarse_me_bindings = [
            binding_layout(0, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(1, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(2, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(3, vk::DescriptorType::STORAGE_BUFFER),
        ];
        engine.coarse_me_set_layout =
            create_compute_set_layout(&engine.ctx.device, &coarse_me_bindings, "coarse_me_vote")?;

        let refine_bindings = [
            binding_layout(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            binding_layout(1, vk::DescriptorType::STORAGE_IMAGE),
            binding_layout(2, vk::DescriptorType::STORAGE_BUFFER),
            binding_layout(3, vk::DescriptorType::STORAGE_BUFFER),
        ];
        engine.refine_set_layout =
            create_compute_set_layout(&engine.ctx.device, &refine_bindings, "me_refine_and_plan")?;

        let copy_shift_bindings = [
            binding_layout(0, vk::DescriptorType::STORAGE_IMAGE),
            binding_layout(1, vk::DescriptorType::STORAGE_IMAGE),
            binding_layout(2, vk::DescriptorType::STORAGE_BUFFER),
        ];
        engine.copy_shift_set_layout =
            create_compute_set_layout(&engine.ctx.device, &copy_shift_bindings, "copy_rect_shift")?;

        engine.diff_pipeline_layout = create_compute_pipeline_layout(
            &engine.ctx.device,
            engine.diff_set_layout,
            mem::size_of::<DiffScanPushConstants>(),
            "diff_and_scan",
        )?;
        engine.pack_pipeline_layout = create_compute_pipeline_layout(
            &engine.ctx.device,
            engine.pack_set_layout,
            mem::size_of::<PackPushConstants>(),
            "pack_dirty_tiles",
        )?;
        engine.downsample_pipeline_layout = create_compute_pipeline_layout(
            &engine.ctx.device,
            engine.downsample_set_layout,
            mem::size_of::<DownsampleLumaPushConstants>(),
            "downsample_luma8",
        )?;
        engine.coarse_me_pipeline_layout = create_compute_pipeline_layout(
            &engine.ctx.device,
            engine.coarse_me_set_layout,
            mem::size_of::<CoarseMePushConstants>(),
            "coarse_me_vote",
        )?;
        engine.refine_pipeline_layout = create_compute_pipeline_layout(
            &engine.ctx.device,
            engine.refine_set_layout,
            mem::size_of::<MeRefinePushConstants>(),
            "me_refine_and_plan",
        )?;
        engine.copy_shift_pipeline_layout = create_compute_pipeline_layout(
            &engine.ctx.device,
            engine.copy_shift_set_layout,
            mem::size_of::<CopyRectShiftPushConstants>(),
            "copy_rect_shift",
        )?;

        engine.diff_pipeline = create_compute_pipeline(
            &engine.ctx.device,
            DIFF_AND_SCAN_SPV,
            engine.diff_pipeline_layout,
        )?;
        engine.pack_pipeline = create_compute_pipeline(
            &engine.ctx.device,
            PACK_DIRTY_TILES_SPV,
            engine.pack_pipeline_layout,
        )?;
        engine.downsample_pipeline = create_compute_pipeline(
            &engine.ctx.device,
            DOWNSAMPLE_LUMA8_SPV,
            engine.downsample_pipeline_layout,
        )?;
        engine.coarse_me_pipeline = create_compute_pipeline(
            &engine.ctx.device,
            COARSE_ME_VOTE_SPV,
            engine.coarse_me_pipeline_layout,
        )?;
        engine.refine_pipeline = create_compute_pipeline(
            &engine.ctx.device,
            ME_REFINE_AND_PLAN_SPV,
            engine.refine_pipeline_layout,
        )?;
        engine.copy_shift_pipeline = create_compute_pipeline(
            &engine.ctx.device,
            COPY_RECT_SHIFT_SPV,
            engine.copy_shift_pipeline_layout,
        )?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(3),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(5),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(17),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(6)
            .pool_sizes(&pool_sizes);
        // SAFETY: `engine.ctx.device` is live and `pool_sizes` covers all 6 descriptor sets.
        engine.descriptor_pool =
            unsafe { engine.ctx.device.create_descriptor_pool(&pool_info, None) }
                .context(loc!(), "Failed to create Vulkan descriptor pool.")?;

        let all_layouts = [
            engine.diff_set_layout,
            engine.pack_set_layout,
            engine.downsample_set_layout,
            engine.coarse_me_set_layout,
            engine.refine_set_layout,
            engine.copy_shift_set_layout,
        ];
        let set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(engine.descriptor_pool)
            .set_layouts(&all_layouts);
        // SAFETY: `engine.descriptor_pool` has capacity for all 6 layouts.
        let sets = unsafe { engine.ctx.device.allocate_descriptor_sets(&set_alloc_info) }
            .context(loc!(), "Failed to allocate Vulkan descriptor sets.")?;
        engine.diff_set = sets[0];
        engine.pack_set = sets[1];
        engine.downsample_set = sets[2];
        engine.coarse_me_set = sets[3];
        engine.refine_set = sets[4];
        engine.copy_shift_set = sets[5];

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
        engine.me_control_buf = Some(HostMappedBuffer::new(
            &engine.ctx,
            mem::size_of::<MeControlBuffer>(),
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
        )?);
        engine.me_probes_buf = Some(DeviceLocalBuffer::new(
            &engine.ctx,
            (MAX_ME_PROBES as usize) * mem::size_of::<ProbeVoteGpu>(),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);
        engine.vram_cache_buf = Some(DeviceLocalBuffer::new(
            &engine.ctx,
            VRAM_CACHE_BUFFER_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?);
        engine.ensure_frame_buffers(64, 256 * 1024)?;

        Ok(engine)
    }

    #[inline]
    pub(crate) fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    #[inline]
    pub(crate) fn staging_is_cached(&self) -> bool {
        self.staging_buf.as_ref().is_some_and(|b| b.is_cached)
    }

    #[inline]
    pub(crate) fn high_priority_queue(&self) -> bool {
        self.ctx.high_priority_queue
    }

    /// Returns whether the Vulkan device/command buffer became poisoned (e.g.
    /// `VK_ERROR_DEVICE_LOST` or fence wait timeout) and must be torn down.
    #[inline]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Queries (and caches) whether `(fourcc, modifier)` is importable as a
    /// `SAMPLED` DMA-BUF `VkImage` on this Vulkan device (`W3`, `G11`, `CM1`).
    pub(crate) fn cached_modifier_caps(
        &mut self,
        vk_format: vk::Format,
        modifier: Modifier,
    ) -> Option<CachedModifierCaps> {
        let key = (vk_format, u64::from(modifier));
        if let Some(&cached) = self.modifier_cap_cache.get(&key) {
            return cached;
        }
        let queried = query_dmabuf_modifier_caps(&self.ctx, vk_format, modifier);
        self.modifier_cap_cache.insert(key, queried);
        queried
    }

    /// Returns whether `(fourcc, modifier)` is supported by this Vulkan device
    /// for direct `SAMPLED` DMA-BUF import (used to filter 10-bit entries in
    /// `hardware_default_feedback`, `CM1`).
    pub(crate) fn supports_dmabuf_format_modifier(
        &mut self,
        fourcc: Fourcc,
        modifier: Modifier,
    ) -> bool {
        let Some(info) = vk_format_for_fourcc(fourcc) else {
            return false;
        };
        if self
            .failed_import_formats
            .contains(&(fourcc, u64::from(modifier)))
        {
            return false;
        }
        self.cached_modifier_caps(info.vk_format, modifier)
            .is_some()
    }

    /// Fast O(1) eligibility check avoiding repeated failed Vulkan imports and
    /// per-frame `destroy_surface` thrash on persistently unsupported
    /// `(fourcc, modifier)` pairs (`W6`).
    pub(crate) fn can_process_dmabuf(&mut self, dmabuf: &Dmabuf) -> bool {
        if self.poisoned {
            return false;
        }
        let fmt = dmabuf.format();
        let Some(info) = vk_format_for_fourcc(fmt.code) else {
            return false;
        };
        if self
            .failed_import_formats
            .contains(&(fmt.code, u64::from(fmt.modifier)))
        {
            return false;
        }
        let Some(caps) = self.cached_modifier_caps(info.vk_format, fmt.modifier) else {
            return false;
        };
        if validate_dmabuf_plane_count(dmabuf.num_planes(), caps.plane_count).is_err() {
            return false;
        }
        let size = dmabuf.size();
        let (Ok(w), Ok(h)) = (u32::try_from(size.w), u32::try_from(size.h)) else {
            return false;
        };
        validate_dmabuf_extent(w, h, caps.max_extent).is_ok()
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn record_failed_import_format_for_test(
        &mut self,
        fourcc: Fourcc,
        modifier: Modifier,
    ) {
        self.failed_import_formats
            .insert((fourcc, u64::from(modifier)));
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn is_failed_import_format(&self, fourcc: Fourcc, modifier: Modifier) -> bool {
        self.failed_import_formats
            .contains(&(fourcc, u64::from(modifier)))
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn destroy_surface_count(&self) -> u64 {
        self.destroy_surface_count
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn shadow_count(&self) -> usize {
        self.shadows.len()
    }

    #[cfg(all(test, not(miri)))]
    #[inline]
    pub(crate) fn context(&self) -> &VulkanComputeContext {
        &self.ctx
    }

    fn ensure_frame_buffers(&mut self, min_quads: usize, min_staging_bytes: usize) -> Result<()> {
        if self.poisoned {
            bail!("Cannot resize buffers on poisoned Vulkan compute engine.");
        }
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
            let new_buf = HostMappedBuffer::new(
                &self.ctx,
                cap,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            if let Some(old) = self.staging_buf.replace(new_buf) {
                old.destroy(&self.ctx.device);
            }
            self.staging_cap_bytes = cap;
        }

        Ok(())
    }

    /// Destroys `surface_id`'s per-surface VRAM shadow image (called on surface
    /// unmap, switch to `wl_shm`, readback failure, or surface destruction).
    ///
    /// No-ops cleanly when `surface_id` has no shadow (preventing per-frame
    /// teardown thrashing on GLES-fallback surfaces, `W6`) or when `self` is
    /// poisoned (`SB30`; `Drop` waits idle before tearing down remaining handles).
    pub(crate) fn destroy_surface(&mut self, surface_id: WlSurfaceId) {
        if self.poisoned {
            return;
        }
        if let Some(shadow) = self.shadows.remove(&surface_id) {
            #[cfg(test)]
            {
                self.destroy_surface_count += 1;
            }
            shadow.destroy(&self.ctx.device);
        }
    }

    /// Evicts a destroyed `wl_buffer`'s cached `VkImage` immediately.
    pub(crate) fn evict_buffer(&mut self, weak: &WeakDmabuf) {
        if self.poisoned {
            return;
        }
        if let Some(imported) = self.import_cache.remove(weak) {
            imported.destroy(&self.ctx.device);
        }
    }

    fn prune_expired_imports(&mut self) {
        if self.poisoned {
            return;
        }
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
        if self.poisoned {
            bail!("Cannot allocate surface shadow on poisoned Vulkan compute engine.");
        }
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
            shadow.last_motion = None;
        }
        Ok(())
    }

    fn ensure_me_buffers(&mut self, min_luma_bytes: usize) -> Result<()> {
        if self.poisoned {
            bail!("Cannot allocate ME buffers on poisoned Vulkan compute engine.");
        }
        let needed = min_luma_bytes.max(1024);
        if self
            .curr_luma_buf
            .as_ref()
            .is_none_or(|buf| buf.size < needed)
        {
            let cap = needed.checked_next_power_of_two().unwrap_or(needed);
            let new_buf = DeviceLocalBuffer::new(
                &self.ctx,
                cap,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            )?;
            if let Some(old) = self.curr_luma_buf.replace(new_buf) {
                old.destroy(&self.ctx.device);
            }
        }
        Ok(())
    }

    fn ensure_scroll_scratch(&mut self, width: u32, height: u32) -> Result<()> {
        if self.poisoned {
            bail!("Cannot allocate scroll scratch image on poisoned Vulkan compute engine.");
        }
        let needs_alloc = match self.scroll_scratch.as_ref() {
            Some(existing) => existing.width < width || existing.height < height,
            None => true,
        };
        if needs_alloc {
            let new_w = self
                .scroll_scratch
                .as_ref()
                .map_or(width, |s| s.width.max(width));
            let new_h = self
                .scroll_scratch
                .as_ref()
                .map_or(height, |s| s.height.max(height));
            let created = ScratchShadowImage::new(&self.ctx, new_w, new_h)?;
            if let Some(old) = self.scroll_scratch.replace(created) {
                old.destroy(&self.ctx.device);
            }
        }
        Ok(())
    }

    /// Resets `self.ctx.fence`, optionally imports an external `SYNC_FD` into
    /// `self.ctx.acquire_wait_semaphore`, submits `cmd` on `compute_queue`
    /// with `waitDstStageMask = TOP_OF_PIPE` (`VK5` / `G12`), and waits for
    /// completion.
    fn submit_and_wait(
        &mut self,
        cmd: vk::CommandBuffer,
        acquire_sync_fd: &mut Option<OwnedFd>,
        explicit_wait_semaphore: Option<vk::Semaphore>,
    ) -> Result<()> {
        // Reset fence BEFORE importing any temporary `SYNC_FD` semaphore so a
        // fence-reset error never orphans an imported semaphore payload (`VK7`).
        // SAFETY: `self.ctx.fence` is unsignaled or idle from the previous submit.
        unsafe { self.ctx.device.reset_fences(&[self.ctx.fence]) }
            .context(loc!(), "Failed to reset Vulkan fence.")?;

        let mut wait_sem = explicit_wait_semaphore;
        if wait_sem.is_none()
            && let Some(sync_fd) = acquire_sync_fd.take()
        {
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
                        wait_sem = Some(self.ctx.acquire_wait_semaphore);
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

        let cmd_bufs = [cmd];
        let wait_sems = [wait_sem.unwrap_or(vk::Semaphore::null())];
        // Wait at `TOP_OF_PIPE` so external acquire semaphore strictly
        // happens-before the `TRANSFER | TOP_OF_PIPE -> COMPUTE_SHADER` QFOT
        // acquire barrier and compute reads (`VK5` / `G12`).
        let wait_stages = [vk::PipelineStageFlags::TOP_OF_PIPE];
        let submit_info = if wait_sem.is_some() {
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
        // finishes all commands in `cmd`.
        if let Err(err) = unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.ctx.fence], true, VULKAN_FENCE_TIMEOUT_NS)
        } {
            // The submitted command buffer may still be pending on the GPU (on
            // timeout) or the device is lost; poison the engine so callers tear
            // it down cleanly rather than reusing pending handles (`SB30`).
            self.poisoned = true;
            return Err(anyhow!("Failed waiting on Vulkan compute fence: {err}"));
        }

        Ok(())
    }

    /// Executes `diff_and_scan.spv` followed by `vkCmdDispatchIndirect`
    /// `pack_dirty_tiles.spv` against `src_image`/`src_view` and the surface's
    /// VRAM shadow image, optionally waiting on `acquire_sync_fd` (or test
    /// `explicit_wait_semaphore`) on the GPU and signaling `release_point`
    /// immediately once the GPU fence completes.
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
        dither_10bit: bool,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        explicit_wait_semaphore: Option<vk::Semaphore>,
        release_point: &mut Option<WprsSyncobjPoint>,
        override_use_cached_copy: Option<bool>,
        require_lossless: bool,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> std::result::Result<VulkanFrameOutcome, VulkanProcessError> {
        let pre_err = |error: anyhow::Error| VulkanProcessError {
            fallback_allowed: true,
            error,
        };
        let post_err = |error: anyhow::Error| VulkanProcessError {
            fallback_allowed: false,
            error,
        };

        if self.poisoned {
            return Err(pre_err(anyhow!(
                "Vulkan compute engine is poisoned after a prior device/fence error."
            )));
        }

        let (quad_cols, quad_rows) = quad_grid_dims(width, height);
        let max_quads = (quad_cols as usize)
            .checked_mul(quad_rows as usize)
            .context(loc!(), "Quadrant grid count overflow.")
            .map_err(pre_err)?;
        let max_staging = max_staging_bytes_for_frame(width, height)
            .context(loc!(), "Frame staging byte size overflow.")
            .map_err(pre_err)? as usize;

        self.ensure_frame_buffers(max_quads, max_staging)
            .map_err(pre_err)?;
        self.ensure_surface_shadow(surface_id, width, height, format, generation)
            .map_err(pre_err)?;

        let shadow = self
            .shadows
            .get(&surface_id)
            .expect("ensure_surface_shadow populated surface");
        let effective_force_full = force_full || !shadow.initialized;
        let shadow_image = shadow.image;
        let shadow_view = shadow.r32ui_view;
        let shadow_old_layout = shadow.layout;
        let shadow_prev_luma_buf = shadow.prev_luma_buf.as_ref().map(|b| b.buffer);
        let shadow_luma_bytes = shadow.luma_bytes;
        let shadow_last_motion = if effective_force_full {
            None
        } else {
            shadow.last_motion
        };

        let me_plan = plan_coarse_me_grid(width, height).filter(|_| shadow_prev_luma_buf.is_some());
        if let Some(plan) = me_plan {
            self.ensure_me_buffers(plan.luma_bytes).map_err(pre_err)?;
            if !effective_force_full {
                self.ensure_scroll_scratch(width, height).map_err(pre_err)?;
            }
        }
        let run_me_search = me_plan.is_some() && !effective_force_full;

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
            unsafe { damage_buf.write_bytes(&self.ctx.device, bytemuck::cast_slice(rects)) }
                .map_err(pre_err)?;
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
        let me_control_buf = self
            .me_control_buf
            .as_ref()
            .expect("me_control_buf initialized");
        let me_probes_buf = self
            .me_probes_buf
            .as_ref()
            .expect("me_probes_buf initialized");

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
        let me_control_info = [vk::DescriptorBufferInfo::default()
            .buffer(me_control_buf.buffer)
            .offset(0)
            .range(mem::size_of::<MeControlBuffer>() as vk::DeviceSize)];
        let me_probes_info = [vk::DescriptorBufferInfo::default()
            .buffer(me_probes_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let vram_cache_buf = self
            .vram_cache_buf
            .as_ref()
            .expect("vram_cache_buf initialized");
        let vram_cache_info = [vk::DescriptorBufferInfo::default()
            .buffer(vram_cache_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];

        let prev_luma_info = shadow_prev_luma_buf.map(|buffer| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)]
        });
        let curr_luma_info = self.curr_luma_buf.as_ref().map(|buf| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buf.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)]
        });
        let scratch_img_info = self.scroll_scratch.as_ref().map(|s| {
            [vk::DescriptorImageInfo::default()
                .image_view(s.r32ui_view)
                .image_layout(vk::ImageLayout::GENERAL)]
        });

        let mut writes = Vec::with_capacity(25);
        writes.extend_from_slice(&[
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
                .dst_set(self.diff_set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&me_control_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.diff_set)
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&vram_cache_info),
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
        ]);
        if me_plan.is_some() {
            let prev_info = prev_luma_info.as_ref().expect("prev_luma_buf present");
            let curr_info = curr_luma_info.as_ref().expect("curr_luma_buf present");
            writes.extend_from_slice(&[
                vk::WriteDescriptorSet::default()
                    .dst_set(self.downsample_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&src_img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.downsample_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(prev_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.downsample_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(curr_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.downsample_set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&me_control_info),
            ]);
            if run_me_search {
                let scratch_info = scratch_img_info.as_ref().expect("scroll_scratch present");
                writes.extend_from_slice(&[
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.coarse_me_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(prev_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.coarse_me_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(curr_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.coarse_me_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&me_control_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.coarse_me_set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&me_probes_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.refine_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&src_img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.refine_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&shadow_img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.refine_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&me_probes_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.refine_set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&me_control_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.copy_shift_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&shadow_img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.copy_shift_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(scratch_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.copy_shift_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&me_control_info),
                ]);
            }
        }
        // SAFETY: no command buffer using these descriptor sets is currently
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
        if dither_10bit {
            flags |= DIFF_FLAG_DITHER_10BIT;
        }
        if self.vram_cache_enabled {
            flags |= DIFF_FLAG_CACHE_MIRROR_ENABLED;
            if require_lossless {
                flags |= DIFF_FLAG_CACHE_REQUIRE_LOSSLESS;
            }
        }

        let max_dirty_quads = u32::try_from(self.dirty_meta_cap)
            .context(loc!(), "dirty_meta_cap exceeds u32.")
            .map_err(pre_err)?;
        let staging_capacity_bytes = u32::try_from(self.staging_cap_bytes)
            .context(loc!(), "staging_cap_bytes exceeds u32.")
            .map_err(pre_err)?;
        let hash_key = self.vram_cache_key.words();
        let diff_pc = DiffScanPushConstants {
            width,
            height,
            quad_cols,
            quad_rows,
            flags,
            damage_rect_count: damage_count,
            max_dirty_quads,
            staging_capacity_bytes,
            hash_key0: hash_key[0],
            hash_key1: hash_key[1],
            hash_key2: hash_key[2],
            hash_key3: hash_key[3],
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
        .context(loc!(), "Failed to reset Vulkan command buffer.")
        .map_err(pre_err)?;

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` was just reset and is in the initial state.
        unsafe { self.ctx.device.begin_command_buffer(cmd, &begin_info) }
            .context(loc!(), "Failed to begin Vulkan command buffer.")
            .map_err(pre_err)?;

        let init_header = IndirectDispatchHeader::INITIAL;
        let init_me_ctrl = MeControlBuffer::INITIAL;
        let vram_cache_handle = vram_cache_buf.buffer;
        let clear_vram_cache = self.vram_cache_needs_clear;
        self.vram_cache_needs_clear = false;
        let mut frame_deltas: Vec<VramCacheDelta> = Vec::with_capacity(
            self.pending_cache_delta_order
                .len()
                .min(MAX_VRAM_CACHE_DELTAS_PER_FRAME),
        );
        for _ in 0..MAX_VRAM_CACHE_DELTAS_PER_FRAME {
            let Some(slot_idx) = self.pending_cache_delta_order.pop_front() else {
                break;
            };
            if let Some(slot) = self.pending_cache_deltas.remove(&slot_idx) {
                frame_deltas.push(VramCacheDelta { slot_idx, slot });
            }
        }
        // SAFETY: `indirect_buf`, `me_control_buf`, and `vram_cache_handle` have
        // `TRANSFER_DST` usage; all `cmd_update_buffer` offsets and lengths are
        // 4-byte aligned, disjoint across `frame_deltas`, and within bounds.
        unsafe {
            self.ctx.device.cmd_update_buffer(
                cmd,
                indirect_buf.buffer,
                0,
                bytemuck::bytes_of(&init_header),
            );
            self.ctx.device.cmd_update_buffer(
                cmd,
                me_control_buf.buffer,
                0,
                bytemuck::bytes_of(&init_me_ctrl),
            );
            if clear_vram_cache {
                self.ctx
                    .device
                    .cmd_fill_buffer(cmd, vram_cache_handle, 0, vk::WHOLE_SIZE, 0);
                if !frame_deltas.is_empty() {
                    let transfer_waw = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &transfer_waw,
                        &[],
                        &[],
                    );
                }
            }
            for delta in &frame_deltas {
                let offset = u64::from(delta.slot_idx) * (VRAM_CACHE_SLOT_BYTES as u64);
                self.ctx.device.cmd_update_buffer(
                    cmd,
                    vram_cache_handle,
                    offset,
                    bytemuck::bytes_of(&delta.slot),
                );
            }
        }

        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let mut pre_image_barriers = Vec::with_capacity(3);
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
        if run_me_search
            && let Some(scratch) = self.scroll_scratch.as_ref()
            && scratch.layout != vk::ImageLayout::GENERAL
        {
            pre_image_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .old_layout(scratch.layout)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(scratch.image)
                    .subresource_range(subresource),
            );
        }
        let pre_mem_barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        let compute_rw_barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];

        // SAFETY: `cmd` is recording; every pipeline, descriptor set, push
        // constant, and buffer/image barrier matches the shader ABI and keeps
        // all read/write hazards strictly synchronized within one submission.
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

            if let Some(plan) = me_plan {
                let ds_pc = DownsampleLumaPushConstants {
                    width,
                    height,
                    luma_w: plan.luma_w,
                    luma_h: plan.luma_h,
                    luma_stride_words: plan.luma_stride_words,
                    flags,
                    reserved0: 0,
                    reserved1: 0,
                };
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.downsample_pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.downsample_pipeline_layout,
                    0,
                    &[self.downsample_set],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.downsample_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&ds_pc),
                );
                self.ctx.device.cmd_dispatch(
                    cmd,
                    plan.luma_w.div_ceil(8),
                    plan.luma_h.div_ceil(8),
                    1,
                );

                if run_me_search {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &compute_rw_barrier,
                        &[],
                        &[],
                    );

                    let coarse_pc = CoarseMePushConstants {
                        luma_w: plan.luma_w,
                        luma_h: plan.luma_h,
                        luma_stride_words: plan.luma_stride_words,
                        probe_w: plan.probe_w,
                        probe_h: plan.probe_h,
                        search_r: plan.search_r,
                        probe_cols: plan.probe_cols,
                        probe_rows: plan.probe_rows,
                        min_changed_blocks: plan.min_changed_blocks,
                        reserved0: 0,
                        reserved1: 0,
                        reserved2: 0,
                    };
                    self.ctx.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.coarse_me_pipeline,
                    );
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.coarse_me_pipeline_layout,
                        0,
                        &[self.coarse_me_set],
                        &[],
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.coarse_me_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&coarse_pc),
                    );
                    self.ctx.device.cmd_dispatch(cmd, plan.probe_count, 1, 1);

                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &compute_rw_barrier,
                        &[],
                        &[],
                    );

                    let (has_hint, hint_dx, hint_dy) = match shadow_last_motion {
                        Some((dx, dy)) => (1u32, dx, dy),
                        None => (0u32, 0i32, 0i32),
                    };
                    let refine_pc = MeRefinePushConstants {
                        width,
                        height,
                        flags,
                        probe_count: plan.probe_count,
                        min_changed_blocks: plan.min_changed_blocks,
                        has_hint,
                        hint_dx,
                        hint_dy,
                    };
                    self.ctx.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.refine_pipeline,
                    );
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.refine_pipeline_layout,
                        0,
                        &[self.refine_set],
                        &[],
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.refine_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&refine_pc),
                    );
                    self.ctx.device.cmd_dispatch(cmd, 1, 1, 1);

                    let pre_copy_barrier = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::INDIRECT_COMMAND_READ
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                        )];
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::DRAW_INDIRECT
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &pre_copy_barrier,
                        &[],
                        &[],
                    );

                    let pass0_pc = CopyRectShiftPushConstants {
                        pass: 0,
                        reserved0: 0,
                        reserved1: 0,
                        reserved2: 0,
                    };
                    let pass1_pc = CopyRectShiftPushConstants {
                        pass: 1,
                        reserved0: 0,
                        reserved1: 0,
                        reserved2: 0,
                    };
                    self.ctx.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.copy_shift_pipeline,
                    );
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.copy_shift_pipeline_layout,
                        0,
                        &[self.copy_shift_set],
                        &[],
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.copy_shift_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pass0_pc),
                    );
                    self.ctx
                        .device
                        .cmd_dispatch_indirect(cmd, me_control_buf.buffer, 0);

                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &compute_rw_barrier,
                        &[],
                        &[],
                    );

                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.copy_shift_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pass1_pc),
                    );
                    self.ctx
                        .device
                        .cmd_dispatch_indirect(cmd, me_control_buf.buffer, 0);

                    self.ctx.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &compute_rw_barrier,
                        &[],
                        &[],
                    );
                }
            }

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

            let mid_dst_access = if me_plan.is_some() {
                vk::AccessFlags::INDIRECT_COMMAND_READ
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::TRANSFER_READ
            } else {
                vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ
            };
            let mid_dst_stage = if me_plan.is_some() {
                vk::PipelineStageFlags::DRAW_INDIRECT
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
            } else {
                vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER
            };
            let mid_barriers = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(mid_dst_access)];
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
                mid_dst_stage,
                vk::DependencyFlags::empty(),
                &mid_barriers,
                &[],
                release_slice,
            );

            if let Some(prev_luma) = shadow_prev_luma_buf
                && me_plan.is_some()
                && shadow_luma_bytes > 0
            {
                let curr_luma = self
                    .curr_luma_buf
                    .as_ref()
                    .expect("curr_luma_buf initialized")
                    .buffer;
                let copy_region = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(shadow_luma_bytes as vk::DeviceSize)];
                self.ctx
                    .device
                    .cmd_copy_buffer(cmd, curr_luma, prev_luma, &copy_region);
            }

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
            .context(loc!(), "Failed to end Vulkan command buffer.")
            .map_err(pre_err)?;

        self.submit_and_wait(cmd, acquire_sync_fd, explicit_wait_semaphore)
            .map_err(pre_err)?;

        // GPU is completely done reading `src_image`: immediately signal any
        // explicit `wp_linux_drm_syncobj_v1` release point BEFORE reading
        // staging memory or running CPU compression. Once signaled, GLES
        // fallback is forbidden (`VK7`) because the client may reuse the buffer.
        if let Some(rp) = release_point.take()
            && let Err(err) = rp.signal()
        {
            warn!(
                ?err,
                "Failed to signal DRM syncobj release point after Vulkan compute fence."
            );
        }

        if run_me_search && let Some(scratch) = self.scroll_scratch.as_mut() {
            scratch.layout = vk::ImageLayout::GENERAL;
        }
        {
            let shadow_mut = self
                .shadows
                .get_mut(&surface_id)
                .expect("surface shadow exists");
            shadow_mut.layout = vk::ImageLayout::GENERAL;
            shadow_mut.initialized = true;
        }

        // SAFETY: `self.ctx.fence` signaled above and `post_barriers` flushed
        // shader writes to `HOST_READ`.
        let header: IndirectDispatchHeader = unsafe {
            self.indirect_buf
                .as_ref()
                .expect("indirect_buf initialized")
                .read_pod(&self.ctx.device)
        }
        .map_err(post_err)?;

        let (copy_rect, motion) = if run_me_search {
            // SAFETY: `me_refine_and_plan.comp` wrote `me_control_buf` before
            // `post_barriers` and `self.ctx.fence` signaled above.
            let me_ctrl: MeControlBuffer = unsafe {
                self.me_control_buf
                    .as_ref()
                    .expect("me_control_buf initialized")
                    .read_pod(&self.ctx.device)
            }
            .map_err(post_err)?;
            validate_motion_result(&me_ctrl, width, height).map_err(post_err)?
        } else {
            (None, VulkanMotionSummary::default())
        };

        {
            let shadow_mut = self
                .shadows
                .get_mut(&surface_id)
                .expect("surface shadow exists");
            shadow_mut.last_motion = if let Some(cr) = copy_rect {
                Some((cr.dx() as i32, cr.dy() as i32))
            } else if motion.coherent_motion && (motion.dx != 0 || motion.dy != 0) {
                Some((motion.dx, motion.dy))
            } else {
                None
            };
        }

        if header.group_count_x == 0 && copy_rect.is_none() {
            return Ok(VulkanFrameOutcome::Unchanged);
        }

        let dirty_count = header.group_count_x as usize;
        if dirty_count > self.dirty_meta_cap {
            return Err(post_err(anyhow!(
                "Vulkan diff_and_scan emitted {dirty_count} dirty quads exceeding capacity {}.",
                self.dirty_meta_cap
            )));
        }
        let total_staging_bytes = header.total_staging_bytes as usize;
        if total_staging_bytes > self.staging_cap_bytes {
            return Err(post_err(anyhow!(
                "Vulkan diff_and_scan allocated {total_staging_bytes} staging bytes exceeding capacity {}.",
                self.staging_cap_bytes
            )));
        }

        // SAFETY: GPU execution finished and `dirty_count <= self.dirty_meta_cap`.
        let metas: Vec<DirtyQuadMeta> = unsafe {
            self.dirty_meta_buf
                .as_ref()
                .expect("dirty_meta_buf initialized")
                .read_pod_vec(&self.ctx.device, dirty_count)
        }
        .map_err(post_err)?;
        let patches = plan_dirty_quad_patches(&metas, width, height, total_staging_bytes)
            .map_err(post_err)?;

        recycled_packed_buf.clear();
        if total_staging_bytes > 0 {
            recycled_packed_buf.resize(total_staging_bytes, 0);
            let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");
            let use_cached = override_use_cached_copy.unwrap_or(staging_buf.is_cached);
            // SAFETY: GPU execution finished and `total_staging_bytes <= staging_buf.size`.
            unsafe { staging_buf.read_bytes(&self.ctx.device, recycled_packed_buf, use_cached) }
                .map_err(post_err)?;
        }
        let packed_pixels = mem::take(recycled_packed_buf);

        Ok(VulkanFrameOutcome::Dirty(VulkanDirtyFrame {
            copy_rect,
            motion,
            patches,
            packed_pixels,
        }))
    }

    /// Reads back the complete authoritative VRAM shadow image for `surface_id`
    /// into `out_pixels` (reusing its allocation capacity) for reconnect sync,
    /// deferred-encode resync, or video-mode recovery after dropping per-surface
    /// Vulkan `DmabufCpuBacking` (`68.2.A` Stage B).
    pub(crate) fn readback_shadow(
        &mut self,
        surface_id: WlSurfaceId,
        out_pixels: &mut Vec<u8>,
    ) -> Result<BufferMetadata> {
        if self.poisoned {
            bail!("Cannot read back VRAM shadow on poisoned Vulkan compute engine.");
        }
        let (shadow_image, width, height, format) = {
            let shadow = self.shadows.get(&surface_id).with_context(loc!(), || {
                format!(
                    "No Vulkan VRAM shadow image retained for surface {}.",
                    surface_id.0
                )
            })?;
            if !shadow.initialized || shadow.layout != vk::ImageLayout::GENERAL {
                bail!(
                    "Vulkan VRAM shadow image for surface {} is not initialized.",
                    surface_id.0
                );
            }
            (shadow.image, shadow.width, shadow.height, shadow.format)
        };
        let byte_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .context(loc!(), "VRAM shadow readback byte length overflow.")?;
        let width_i32 = i32::try_from(width).context(loc!(), "Shadow width exceeds i32.")?;
        let height_i32 = i32::try_from(height).context(loc!(), "Shadow height exceeds i32.")?;
        let stride_i32 = width_i32
            .checked_mul(4)
            .context(loc!(), "Shadow stride exceeds i32.")?;

        self.ensure_frame_buffers(64, byte_len)?;
        let staging_buf_handle = self
            .staging_buf
            .as_ref()
            .expect("staging_buf initialized")
            .buffer;

        let cmd = self.ctx.command_buffer;
        // SAFETY: command buffer is idle between synchronous submissions.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
        }
        .context(
            loc!(),
            "Failed to reset command buffer for shadow readback.",
        )?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` was just reset.
        unsafe { self.ctx.device.begin_command_buffer(cmd, &begin_info) }.context(
            loc!(),
            "Failed to begin command buffer for shadow readback.",
        )?;

        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let pre_img_barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(shadow_image)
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
        let post_barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];

        // SAFETY: `shadow_image` is in `GENERAL` layout with `TRANSFER_SRC`,
        // `staging_buf_handle` has `TRANSFER_DST` and size >= `byte_len`.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pre_img_barrier,
            );
            self.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                shadow_image,
                vk::ImageLayout::GENERAL,
                staging_buf_handle,
                &region,
            );
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &post_barrier,
                &[],
                &[],
            );
            self.ctx.device.end_command_buffer(cmd)
        }
        .context(loc!(), "Failed to end shadow readback command buffer.")?;

        let mut no_acq = None;
        self.submit_and_wait(cmd, &mut no_acq, None)?;

        out_pixels.clear();
        out_pixels.resize(byte_len, 0);
        let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");
        // SAFETY: GPU fence completed and `post_barrier` flushed transfer writes
        // to `HOST_READ`; `byte_len <= staging_buf.size`.
        unsafe { staging_buf.read_bytes(&self.ctx.device, out_pixels, staging_buf.is_cached) }?;
        if !format.has_alpha() {
            for px in out_pixels.as_chunks_mut::<4>().0 {
                px[3] = 0xFF;
            }
        }
        Ok(BufferMetadata {
            width: width_i32,
            height: height_i32,
            stride: stride_i32,
            format,
        })
    }

    /// Resets the `320 KiB` VRAM `ServerTileCache` mirror, rotates its keyed
    /// Chaskey-12 session key, drops any queued stale deltas, and schedules a
    /// GPU `vkCmdFillBuffer` clear before the next compute submission.
    pub(crate) fn reset_tile_cache_mirror(&mut self, new_key: GpuTileHashKey, enabled: bool) {
        self.vram_cache_key = new_key;
        self.vram_cache_enabled = enabled;
        self.vram_cache_needs_clear = true;
        self.pending_cache_delta_order.clear();
        self.pending_cache_deltas.clear();
    }

    /// Queues deduplicated `VramCacheDelta` slot updates to be applied in
    /// `<= 1 KiB` batches (`vkCmdUpdateBuffer`) inside subsequent
    /// `run_diff_and_pack` submissions with zero extra GPU submit/fence bubble.
    pub(crate) fn queue_tile_cache_deltas(&mut self, deltas: Vec<VramCacheDelta>) {
        if !self.vram_cache_enabled {
            return;
        }
        for delta in deltas {
            if (delta.slot_idx as usize) >= VRAM_CACHE_SLOTS {
                continue;
            }
            if !self.pending_cache_deltas.contains_key(&delta.slot_idx) {
                self.pending_cache_delta_order.push_back(delta.slot_idx);
            }
            self.pending_cache_deltas.insert(delta.slot_idx, delta.slot);
        }
    }

    /// Reads back only the specified rectangular regions from `surface_id`'s
    /// persistent VRAM shadow image in one `vkCmdCopyImageToBuffer` submission
    /// (used to recover rare in-flight `HostQuadMirror` eviction races without
    /// reading back the entire surface).
    pub(crate) fn readback_shadow_rects(
        &mut self,
        surface_id: WlSurfaceId,
        rects: &[DmabufReadRect],
    ) -> Result<(BufferMetadata, Vec<Vec<u8>>)> {
        if self.poisoned {
            bail!("Vulkan compute engine is poisoned.");
        }
        if rects.is_empty() {
            bail!("readback_shadow_rects requires at least one rectangle.");
        }
        let (shadow_image, width, height, format) = {
            let shadow = self.shadows.get(&surface_id).with_context(loc!(), || {
                format!("No Vulkan VRAM shadow image exists for surface {surface_id:?}.")
            })?;
            if shadow.layout != vk::ImageLayout::GENERAL {
                bail!(
                    "Vulkan VRAM shadow image for surface {surface_id:?} has never been populated."
                );
            }
            (shadow.image, shadow.width, shadow.height, shadow.format)
        };
        let width_i32 = i32::try_from(width).context(loc!(), "Shadow width exceeds i32.")?;
        let height_i32 = i32::try_from(height).context(loc!(), "Shadow height exceeds i32.")?;
        let stride_i32 = width_i32
            .checked_mul(4)
            .context(loc!(), "Shadow stride exceeds i32.")?;

        let mut regions = Vec::with_capacity(rects.len());
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(rects.len());
        let mut total_bytes: u32 = 0;
        for &rect in rects {
            let end_x = rect
                .x
                .checked_add(rect.w)
                .context(loc!(), "Shadow rect x + w overflow.")?;
            let end_y = rect
                .y
                .checked_add(rect.h)
                .context(loc!(), "Shadow rect y + h overflow.")?;
            if rect.x < 0
                || rect.y < 0
                || rect.w <= 0
                || rect.h <= 0
                || end_x > width_i32
                || end_y > height_i32
            {
                bail!("Shadow rect {rect:?} exceeds shadow bounds {width}x{height}.");
            }
            let rect_bytes = u32::try_from(
                rect.byte_len()
                    .context(loc!(), "Shadow rect byte length overflow.")?,
            )
            .context(loc!(), "Shadow rect byte length exceeds u32.")?;
            let aligned = align_staging_bytes(rect_bytes)
                .context(loc!(), "Shadow rect aligned length overflow.")?;
            let offset = total_bytes;
            total_bytes = total_bytes
                .checked_add(aligned)
                .context(loc!(), "Total shadow rect staging bytes overflow.")?;
            ranges.push((offset as usize, rect_bytes as usize));
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(u64::from(offset))
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D {
                        x: rect.x,
                        y: rect.y,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: rect.w as u32,
                        height: rect.h as u32,
                        depth: 1,
                    }),
            );
        }

        let total_bytes_usize = total_bytes as usize;
        self.ensure_frame_buffers(self.dirty_meta_cap.max(64), total_bytes_usize)?;
        let staging_buf_handle = self
            .staging_buf
            .as_ref()
            .expect("staging_buf initialized")
            .buffer;

        let cmd = self.ctx.command_buffer;
        // SAFETY: command buffer is idle before recording.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
        }
        .context(
            loc!(),
            "Failed to reset command buffer for shadow rect readback.",
        )?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` was just reset.
        unsafe { self.ctx.device.begin_command_buffer(cmd, &begin_info) }.context(
            loc!(),
            "Failed to begin command buffer for shadow rect readback.",
        )?;

        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let pre_img_barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(shadow_image)
            .subresource_range(subresource)];
        let post_barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];

        // SAFETY: `shadow_image` is in `GENERAL` layout with `TRANSFER_SRC`,
        // `staging_buf_handle` has `TRANSFER_DST` and disjoint copy ranges
        // within `total_bytes_usize <= staging_buf.size`.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pre_img_barrier,
            );
            self.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                shadow_image,
                vk::ImageLayout::GENERAL,
                staging_buf_handle,
                &regions,
            );
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &post_barrier,
                &[],
                &[],
            );
            self.ctx.device.end_command_buffer(cmd)
        }
        .context(loc!(), "Failed to end shadow rect readback command buffer.")?;

        let mut no_acq = None;
        self.submit_and_wait(cmd, &mut no_acq, None)?;

        let mut raw_staging = vec![0u8; total_bytes_usize];
        let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");
        // SAFETY: GPU fence completed and `post_barrier` flushed transfer writes
        // to `HOST_READ`; `total_bytes_usize <= staging_buf.size`.
        unsafe {
            staging_buf.read_bytes(&self.ctx.device, &mut raw_staging, staging_buf.is_cached)
        }?;

        let mut out = Vec::with_capacity(ranges.len());
        let force_opaque = !format.has_alpha();
        for (offset, len) in ranges {
            let mut buf = raw_staging[offset..offset + len].to_vec();
            if force_opaque {
                for px in buf.as_chunks_mut::<4>().0 {
                    px[3] = 0xFF;
                }
            }
            out.push(buf);
        }
        Ok((
            BufferMetadata {
                width: width_i32,
                height: height_i32,
                stride: stride_i32,
                format,
            },
            out,
        ))
    }

    /// Processes a hardware Linux DMA-BUF commit using cached per-`wl_buffer`
    /// `VkImage` import, per-surface VRAM shadow diff/scan, and indirect
    /// compacted staging readback into `recycled_packed_buf`.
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
        require_lossless: bool,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> std::result::Result<VulkanFrameOutcome, VulkanProcessError> {
        let pre_err = |error: anyhow::Error| VulkanProcessError {
            fallback_allowed: true,
            error,
        };

        self.prune_expired_imports();

        let key = dmabuf.weak();
        let (src_image, src_view, width, height, y_inverted, is_10bit) =
            if let Some(cached) = self.import_cache.get_mut(&key) {
                (
                    cached.image,
                    cached.view,
                    cached.width,
                    cached.height,
                    cached.y_inverted,
                    cached.is_10bit,
                )
            } else {
                let fmt = dmabuf.format();
                let fourcc_info = vk_format_for_fourcc(fmt.code)
                    .with_context(loc!(), || {
                        format!(
                            "DRM FourCC {:?} is not directly supported by Vulkan compute path.",
                            fmt.code
                        )
                    })
                    .map_err(pre_err)?;
                let caps = self
                    .cached_modifier_caps(fourcc_info.vk_format, fmt.modifier)
                    .with_context(loc!(), || {
                        format!(
                            "Vulkan device cannot import format {} with DRM modifier {:#x}.",
                            fourcc_info.vk_format.as_raw(),
                            u64::from(fmt.modifier)
                        )
                    })
                    .map_err(pre_err)?;
                let imported = match import_dmabuf_vk_image(&self.ctx, dmabuf, fourcc_info, caps) {
                    Ok(img) => img,
                    Err(err) => {
                        // Cache persistent non-extent import failures so later
                        // frames bypass Vulkan cleanly without per-frame import
                        // retries or `destroy_surface` thrashing (`W6`).
                        let size = dmabuf.size();
                        let extent_ok = u32::try_from(size.w)
                            .ok()
                            .zip(u32::try_from(size.h).ok())
                            .is_some_and(|(w, h)| {
                                validate_dmabuf_extent(w, h, caps.max_extent).is_ok()
                            });
                        if extent_ok {
                            self.failed_import_formats
                                .insert((fmt.code, u64::from(fmt.modifier)));
                        }
                        return Err(pre_err(err));
                    },
                };
                let tuple = (
                    imported.image,
                    imported.view,
                    imported.width,
                    imported.height,
                    imported.y_inverted,
                    imported.is_10bit,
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
            is_10bit,
            force_full,
            damage_rects,
            acquire_sync_fd,
            None,
            release_point,
            None,
            require_lossless,
            recycled_packed_buf,
        )
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn configure_tile_cache_mirror_for_test(
        &mut self,
        key: GpuTileHashKey,
        enabled: bool,
    ) {
        self.reset_tile_cache_mirror(key, enabled);
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn queue_tile_cache_deltas_for_test(&mut self, deltas: Vec<VramCacheDelta>) {
        self.queue_tile_cache_deltas(deltas);
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn readback_shadow_rects_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        rects: &[DmabufReadRect],
    ) -> Result<(BufferMetadata, Vec<Vec<u8>>)> {
        self.readback_shadow_rects(surface_id, rects)
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn readback_shadow_for_test(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Result<(BufferMetadata, Vec<u8>)> {
        let mut pixels = Vec::new();
        let meta = self.readback_shadow(surface_id, &mut pixels)?;
        Ok((meta, pixels))
    }

    /// Uploads a raw tightly packed 32-bit-per-pixel test buffer with an
    /// explicit `vk_format` (e.g., `B8G8R8A8_UNORM`, `R8G8B8A8_UNORM`,
    /// `A2R10G10B10_UNORM_PACK32`, or `A2B10G10R10_UNORM_PACK32`) into a
    /// temporary `VkImage` on Lavapipe and runs the full compute pipeline.
    #[cfg(all(test, not(miri)))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_cpu_pixels_with_vk_format_into_buf_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        width: u32,
        height: u32,
        pixels: &[u8],
        vk_format: vk::Format,
        dither_10bit: bool,
        format: BufferFormat,
        y_inverted: bool,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        override_use_cached_copy: Option<bool>,
        signal_acquire_semaphore_first: bool,
        require_lossless: bool,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> Result<VulkanFrameOutcome> {
        assert_eq!(
            pixels.len(),
            (width as usize) * (height as usize) * 4,
            "test pixel slice must match tightly packed width * height * 4"
        );
        if self.poisoned {
            bail!("Vulkan compute engine is poisoned.");
        }

        let mut upload_buf = Some(HostMappedBuffer::new(
            &self.ctx,
            pixels.len(),
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?);
        let mut src_image = vk::Image::null();
        let mut src_mem = vk::DeviceMemory::null();
        let mut src_view = vk::ImageView::null();
        let mut test_acquire_sem = vk::Semaphore::null();

        let result: Result<VulkanFrameOutcome> = (|| {
            // SAFETY: `upload_buf` is newly created and not yet submitted to any queue.
            unsafe {
                upload_buf
                    .as_mut()
                    .expect("upload_buf present")
                    .write_bytes(&self.ctx.device, pixels)
            }?;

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
            src_image = unsafe { self.ctx.device.create_image(&img_info, None) }
                .context(loc!(), "Failed to create test source VkImage.")?;

            // SAFETY: `src_image` belongs to `self.ctx.device`.
            let reqs = unsafe { self.ctx.device.get_image_memory_requirements(src_image) };
            let mem_idx =
                find_device_local_memory_type(reqs.memory_type_bits, self.ctx.memory_types())
                    .context(loc!(), "No Vulkan memory type for test source image.")?;
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_idx);
            // SAFETY: `mem_idx` satisfies `reqs`.
            src_mem = unsafe { self.ctx.device.allocate_memory(&alloc_info, None) }
                .context(loc!(), "Failed to allocate test source image memory.")?;
            // SAFETY: `src_mem` satisfies `reqs` for `src_image`.
            unsafe { self.ctx.device.bind_image_memory(src_image, src_mem, 0) }
                .context(loc!(), "Failed to bind test source image memory.")?;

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
            src_view = unsafe { self.ctx.device.create_image_view(&view_info, None) }
                .context(loc!(), "Failed to create test source VkImageView.")?;

            if signal_acquire_semaphore_first {
                let sem_info = vk::SemaphoreCreateInfo::default();
                // SAFETY: `self.ctx.device` is live.
                test_acquire_sem = unsafe { self.ctx.device.create_semaphore(&sem_info, None) }
                    .context(loc!(), "Failed to create test acquire semaphore.")?;
            }

            // Upload host buffer -> `src_image` and transition to `SHADER_READ_ONLY_OPTIMAL`.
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
                    upload_buf.as_ref().expect("upload_buf present").buffer,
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

            if signal_acquire_semaphore_first {
                // SAFETY: `self.ctx.fence` is idle; signal `test_acquire_sem` on
                // upload submit so `run_diff_and_pack` exercises `wait_stages = TOP_OF_PIPE`
                // under `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` (`G12`).
                unsafe { self.ctx.device.reset_fences(&[self.ctx.fence]) }
                    .context(loc!(), "Failed to reset upload fence.")?;
                let cmd_bufs = [cmd];
                let signal_sems = [test_acquire_sem];
                let submit = vk::SubmitInfo::default()
                    .command_buffers(&cmd_bufs)
                    .signal_semaphores(&signal_sems);
                // SAFETY: `cmd` is executable and `test_acquire_sem` is unsignaled.
                unsafe {
                    self.ctx
                        .device
                        .queue_submit(self.ctx.compute_queue, &[submit], self.ctx.fence)
                }
                .context(
                    loc!(),
                    "Failed to submit upload command buffer with semaphore.",
                )?;
                // SAFETY: wait for upload fence before reusing `cmd`.
                if let Err(err) = unsafe {
                    self.ctx.device.wait_for_fences(
                        &[self.ctx.fence],
                        true,
                        VULKAN_FENCE_TIMEOUT_NS,
                    )
                } {
                    self.poisoned = true;
                    return Err(anyhow!("Failed waiting on upload fence: {err}"));
                }
            } else {
                let mut no_acq = None;
                self.submit_and_wait(cmd, &mut no_acq, None)?;
            }

            let mut no_acquire = None;
            let mut no_release = None;
            self.run_diff_and_pack(
                surface_id,
                generation,
                src_image,
                src_view,
                false,
                width,
                height,
                format,
                y_inverted,
                dither_10bit,
                force_full,
                damage_rects,
                &mut no_acquire,
                signal_acquire_semaphore_first.then_some(test_acquire_sem),
                &mut no_release,
                override_use_cached_copy,
                require_lossless,
                recycled_packed_buf,
            )
            .map_err(|e| e.error)
        })();

        // Ensure the GPU is completely idle before destroying temporary test
        // resources, even if an earlier fence wait timed out (`SB30`).
        // SAFETY: `device_wait_idle` synchronizes all pending submissions on
        // `self.ctx.device` before destroying non-null temporary handles once.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            if !test_acquire_sem.is_null() {
                self.ctx.device.destroy_semaphore(test_acquire_sem, None);
            }
            if !src_view.is_null() {
                self.ctx.device.destroy_image_view(src_view, None);
            }
            if !src_image.is_null() {
                self.ctx.device.destroy_image(src_image, None);
            }
            if !src_mem.is_null() {
                self.ctx.device.free_memory(src_mem, None);
            }
        }
        if let Some(buf) = upload_buf.take() {
            buf.destroy(&self.ctx.device);
        }

        result
    }

    #[cfg(all(test, not(miri)))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_cpu_pixels_with_vk_format_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        width: u32,
        height: u32,
        pixels: &[u8],
        vk_format: vk::Format,
        dither_10bit: bool,
        format: BufferFormat,
        y_inverted: bool,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        override_use_cached_copy: Option<bool>,
        signal_acquire_semaphore_first: bool,
    ) -> Result<VulkanFrameOutcome> {
        let mut tmp_packed = Vec::new();
        self.process_cpu_pixels_with_vk_format_into_buf_for_test(
            surface_id,
            generation,
            width,
            height,
            pixels,
            vk_format,
            dither_10bit,
            format,
            y_inverted,
            force_full,
            damage_rects,
            override_use_cached_copy,
            signal_acquire_semaphore_first,
            true,
            &mut tmp_packed,
        )
    }

    /// Uploads a raw tightly packed BGRA8/BGRX8 pixel buffer and executes the
    /// compute pipeline with an explicit `require_lossless` cache-probe gate.
    #[cfg(all(test, not(miri)))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_cpu_pixels_with_cache_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        width: u32,
        height: u32,
        pixels: &[u8],
        format: BufferFormat,
        force_full: bool,
        require_lossless: bool,
    ) -> Result<VulkanFrameOutcome> {
        let mut tmp_packed = Vec::new();
        self.process_cpu_pixels_with_vk_format_into_buf_for_test(
            surface_id,
            generation,
            width,
            height,
            pixels,
            vk::Format::B8G8R8A8_UNORM,
            false,
            format,
            false,
            force_full,
            None,
            None,
            false,
            require_lossless,
            &mut tmp_packed,
        )
    }

    /// Uploads a raw tightly packed BGRA8/BGRX8 (or RGBA8 when `src_is_rgba`)
    /// pixel buffer into a temporary `VkImage` on the Vulkan device, reusing
    /// `recycled_packed_buf` for the staging copy.
    #[cfg(all(test, not(miri)))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_cpu_pixels_into_buf_for_test(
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
        recycled_packed_buf: &mut Vec<u8>,
    ) -> Result<VulkanFrameOutcome> {
        let vk_format = if src_is_rgba {
            vk::Format::R8G8B8A8_UNORM
        } else {
            vk::Format::B8G8R8A8_UNORM
        };
        self.process_cpu_pixels_with_vk_format_into_buf_for_test(
            surface_id,
            generation,
            width,
            height,
            pixels,
            vk_format,
            false,
            format,
            y_inverted,
            force_full,
            damage_rects,
            override_use_cached_copy,
            false,
            true,
            recycled_packed_buf,
        )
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
        let vk_format = if src_is_rgba {
            vk::Format::R8G8B8A8_UNORM
        } else {
            vk::Format::B8G8R8A8_UNORM
        };
        self.process_cpu_pixels_with_vk_format_for_test(
            surface_id,
            generation,
            width,
            height,
            pixels,
            vk_format,
            false,
            format,
            y_inverted,
            force_full,
            damage_rects,
            override_use_cached_copy,
            false,
        )
    }
}

impl Drop for VulkanComputeEngine {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: wait idle and destroy every child Vulkan resource owned by
        // `self` before `self.ctx` drops its `VkDevice` and `VkInstance`.
        // Evidence: `device_wait_idle` ensures all submitted GPU work has
        // finished; each non-null handle is drained/taken once and destroyed in
        // strict child-before-parent order (`VK8`).
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        for imported in self.import_cache.drain_all() {
            imported.destroy(&self.ctx.device);
        }
        for (_, shadow) in self.shadows.drain() {
            shadow.destroy(&self.ctx.device);
        }
        if let Some(scratch) = self.scroll_scratch.take() {
            scratch.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.curr_luma_buf.take() {
            buf.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.me_probes_buf.take() {
            buf.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.vram_cache_buf.take() {
            buf.destroy(&self.ctx.device);
        }
        if let Some(buf) = self.me_control_buf.take() {
            buf.destroy(&self.ctx.device);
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
        // SAFETY: all descriptor sets are freed implicitly with `descriptor_pool`;
        // non-null pipelines and layouts are destroyed before `self.ctx` drops `device`.
        unsafe {
            if !self.descriptor_pool.is_null() {
                self.ctx
                    .device
                    .destroy_descriptor_pool(self.descriptor_pool, None);
            }
            for pipeline in [
                self.copy_shift_pipeline,
                self.refine_pipeline,
                self.coarse_me_pipeline,
                self.downsample_pipeline,
                self.pack_pipeline,
                self.diff_pipeline,
            ] {
                if !pipeline.is_null() {
                    self.ctx.device.destroy_pipeline(pipeline, None);
                }
            }
            for layout in [
                self.copy_shift_pipeline_layout,
                self.refine_pipeline_layout,
                self.coarse_me_pipeline_layout,
                self.downsample_pipeline_layout,
                self.pack_pipeline_layout,
                self.diff_pipeline_layout,
            ] {
                if !layout.is_null() {
                    self.ctx.device.destroy_pipeline_layout(layout, None);
                }
            }
            for set_layout in [
                self.copy_shift_set_layout,
                self.refine_set_layout,
                self.coarse_me_set_layout,
                self.downsample_set_layout,
                self.pack_set_layout,
                self.diff_set_layout,
            ] {
                if !set_layout.is_null() {
                    self.ctx
                        .device
                        .destroy_descriptor_set_layout(set_layout, None);
                }
            }
        }
    }
}

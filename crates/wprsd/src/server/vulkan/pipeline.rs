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
use std::ffi::c_void;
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
use std::time::Duration;
use std::time::Instant;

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
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::VideoColorSpace;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::HdrToneMapMode;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::server::dmabuf::DmabufReadRect;
use crate::server::dmabuf::WprsSyncobjPoint;
use crate::server::dmabuf::wait_sync_file_fd;
use crate::server::smithay_handlers::color_representation::Nv12ColorRepresentation;
use crate::server::smithay_handlers::color_representation::SurfaceColorCoefficients;
use crate::server::smithay_handlers::color_representation::SurfaceColorRange;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DIRECT_SAMPLED;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DITHER_10BIT;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_FULL_RANGE;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_SHARP_YUV;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_WRITE_DELTA_QP;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_Y_INVERT;
#[cfg(all(test, not(miri)))]
use crate::server::vulkan::abi::BgraToNv12PushConstants;
use crate::server::vulkan::abi::CoarseMePushConstants;
use crate::server::vulkan::abi::CopyRectShiftPushConstants;
use crate::server::vulkan::abi::DIFF_COLOR_MODE_LINEAR_SCRGB;
use crate::server::vulkan::abi::DIFF_COLOR_MODE_PQ_BT2020;
use crate::server::vulkan::abi::DIFF_COLOR_MODE_SDR;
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
use crate::server::vulkan::abi::META_FLAG_ALL_OPAQUE;
use crate::server::vulkan::abi::MeControlBuffer;
use crate::server::vulkan::abi::MeRefinePushConstants;
use crate::server::vulkan::abi::NV12_TO_BGRA_FLAG_BT601;
use crate::server::vulkan::abi::NV12_TO_BGRA_FLAG_FULL_RANGE;
use crate::server::vulkan::abi::NV12_TO_BGRA_FLAG_Y_INVERT;
use crate::server::vulkan::abi::Nv12ToBgraPushConstants;
use crate::server::vulkan::abi::PackPushConstants;
use crate::server::vulkan::abi::ProbeVoteGpu;
use crate::server::vulkan::abi::QUAD_H;
use crate::server::vulkan::abi::QUAD_W;
use crate::server::vulkan::abi::STAGING_ENTRY_ALIGN;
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
use crate::server::vulkan::context::VideoEncodeCodecCaps;
use crate::server::vulkan::context::VulkanComputeContext;
use crate::server::vulkan::gpu_hash::GpuTileHashKey;
use crate::server::vulkan::tile_cache_mirror::MAX_VRAM_CACHE_DELTAS_PER_FRAME;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_BUFFER_BYTES;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_SLOT_BYTES;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_SLOTS;
use crate::server::vulkan::tile_cache_mirror::VramCacheDelta;
use crate::server::vulkan::tile_cache_mirror::VramCacheSlot;
use crate::server::vulkan::video_encode::BgraToNv12Pipeline;
use crate::server::vulkan::video_encode::DirectNv12Source;
use crate::server::vulkan::video_encode::Nv12ToBgraPipeline;
use crate::server::vulkan::video_encode::VideoEncodeFrameParams;
use crate::server::vulkan::video_encode::VideoEncoderSessionKey;
use crate::server::vulkan::video_encode::VideoProfileChain;
use crate::server::vulkan::video_encode::VulkanVideoEncoderSession;
use crate::server::vulkan::wc_read::read_staging_bytes;
use crate::server::vulkan::wc_read::select_staging_memory_type;
use crate::video::tracker::PendingVideoRefresh;
use crate::video::tracker::VideoRect;

const DIFF_AND_SCAN_SPV: &[u8] = include_bytes!("shaders/diff_and_scan.spv");
const PACK_DIRTY_TILES_SPV: &[u8] = include_bytes!("shaders/pack_dirty_tiles.spv");
const DOWNSAMPLE_LUMA8_SPV: &[u8] = include_bytes!("shaders/downsample_luma8.spv");
const COARSE_ME_VOTE_SPV: &[u8] = include_bytes!("shaders/coarse_me_vote.spv");
const ME_REFINE_AND_PLAN_SPV: &[u8] = include_bytes!("shaders/me_refine_and_plan.spv");
const COPY_RECT_SHIFT_SPV: &[u8] = include_bytes!("shaders/copy_rect_shift.spv");
const BGRA_TO_NV12_SPV: &[u8] = include_bytes!("shaders/bgra_to_nv12.spv");
const NV12_TO_BGRA_SPV: &[u8] = include_bytes!("shaders/nv12_to_bgra.spv");
const VULKAN_FENCE_TIMEOUT_NS: u64 = 30_000_000_000;
const MAX_DMABUF_MEMORY_PLANES: usize = 4;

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

/// Encoded bitstream frame produced directly from GPU memory.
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
    /// Dirty pixel count inside `dst_rect` reported by `diff_and_scan.spv`,
    /// or `None` when `F11` direct-sampled or `20.7.A` direct-`NV12` bypassed
    /// `diff_and_scan.spv`.
    pub(crate) inside_dirty_pixels: Option<u64>,
}

/// Outcome of a Vulkan compute + optional zero-copy hardware video encode.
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
        /// Whether the surface's VRAM shadow image was updated with this frame
        /// (`false` on `F11` direct-sampled and `20.7.A` direct-`NV12` fast paths).
        shadow_updated: bool,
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
            // Clear GPU tile-cache/solid flags on remapped overlay reads so
            // `pack_dirty_tiles.spv` always emits explicit pixels from shadow.
            remapped.flags = 0;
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
    pub(crate) is_fp16: bool,
    pub(crate) is_nv12: bool,
}

impl fmt::Debug for VkFourccInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkFourccInfo")
            .field("vk_format_raw", &self.vk_format.as_raw())
            .field("has_alpha", &self.has_alpha)
            .field("is_10bit", &self.is_10bit)
            .field("is_fp16", &self.is_fp16)
            .field("is_nv12", &self.is_nv12)
            .finish()
    }
}

/// Maps a DRM `Fourcc` supported by our direct Vulkan compute and video encode
/// pipelines (strictly via `SAMPLED` `sampler2D` for RGB/10-bit/FP16, avoiding
/// NVIDIA's `A2R10G10B10` storage-image R/B swap, plus semi-planar `NV12`
/// `G8_B8R8_2PLANE_420_UNORM` for `20.7.A` zero-copy video import).
///
/// Supports the 4 8-bit RGB formats, 4 10-bit RGB formats, 2 FP16 RGB formats
/// (`ABGR16161616F`/`XBGR16161616F` with `CM5` compute tone-mapping), and
/// `NV12`; excludes `P010`, `R8`, and `RG88`.
pub(crate) fn vk_format_for_fourcc(fourcc: Fourcc) -> Option<VkFourccInfo> {
    match fourcc {
        Fourcc::Argb8888 => Some(VkFourccInfo {
            vk_format: vk::Format::B8G8R8A8_UNORM,
            has_alpha: true,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Xrgb8888 => Some(VkFourccInfo {
            vk_format: vk::Format::B8G8R8A8_UNORM,
            has_alpha: false,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Abgr8888 => Some(VkFourccInfo {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            has_alpha: true,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Xbgr8888 => Some(VkFourccInfo {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            has_alpha: false,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Argb2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2R10G10B10_UNORM_PACK32,
            has_alpha: true,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Xrgb2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2R10G10B10_UNORM_PACK32,
            has_alpha: false,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Abgr2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            has_alpha: true,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Xbgr2101010 => Some(VkFourccInfo {
            vk_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            has_alpha: false,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        }),
        Fourcc::Abgr16161616f => Some(VkFourccInfo {
            vk_format: vk::Format::R16G16B16A16_SFLOAT,
            has_alpha: true,
            is_10bit: false,
            is_fp16: true,
            is_nv12: false,
        }),
        Fourcc::Xbgr16161616f => Some(VkFourccInfo {
            vk_format: vk::Format::R16G16B16A16_SFLOAT,
            has_alpha: false,
            is_10bit: false,
            is_fp16: true,
            is_nv12: false,
        }),
        Fourcc::Nv12 => Some(VkFourccInfo {
            vk_format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
            has_alpha: false,
            is_10bit: false,
            is_fp16: false,
            is_nv12: true,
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
/// `vkGetPhysicalDeviceImageFormatProperties2` (`W3`, `G11`, `20.7.A`).
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) struct CachedModifierCaps {
    pub(crate) tiling: vk::ImageTiling,
    pub(crate) plane_count: u32,
    pub(crate) supports_disjoint: bool,
    pub(crate) supports_video_encode_src: bool,
    pub(crate) supports_transfer_src: bool,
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
pub(crate) struct HostMappedBuffer {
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
    pub(crate) fn new(
        ctx: &VulkanComputeContext,
        size: usize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::new_with_pnext(ctx, size, usage, ptr::null())
    }

    pub(crate) fn new_with_pnext(
        ctx: &VulkanComputeContext,
        size: usize,
        usage: vk::BufferUsageFlags,
        p_next: *const c_void,
    ) -> Result<Self> {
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

        let mut buf_info = vk::BufferCreateInfo::default()
            .size(size as vk::DeviceSize)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        buf_info.p_next = p_next;
        // SAFETY: `ctx.device` is live, `buf_info` has positive size, and any
        // caller-supplied `p_next` chain remains live across this call.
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

    #[inline]
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.size
    }

    /// Copies `dst.len()` bytes starting at `offset` into `dst` after GPU
    /// completion, automatically picking normal WB copies (`HOST_CACHED`) or
    /// WC streaming loads (`vmovntdqa` / `movntdqa`, `V1`).
    ///
    /// # Safety
    /// Same preconditions as [`Self::read_bytes`]: `device` must own `self`,
    /// all GPU writes to `self.buffer` must be complete and visible to the
    /// host, and no GPU work may concurrently access `self.buffer`.
    pub(crate) unsafe fn read_range_into(
        &self,
        device: &ash::Device,
        offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(dst.len())
            .context(loc!(), "HostMappedBuffer range offset + len overflow.")?;
        if end > self.size {
            bail!(
                "HostMappedBuffer read range {offset}..{end} exceeds buffer size {}.",
                self.size
            );
        }
        self.invalidate_if_needed(device)?;
        // SAFETY: `self.mapped` is valid for reads of `self.size` initialized
        // bytes (`offset + dst.len() <= self.size <= isize::MAX`) and GPU work
        // completed per `# Safety`.
        let src = unsafe { slice::from_raw_parts(self.mapped.as_ptr().add(offset), dst.len()) };
        read_staging_bytes(src, dst, self.is_cached);
        Ok(())
    }

    pub(crate) fn destroy(self, device: &ash::Device) {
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
    last_hdr_mode: HdrToneMapMode,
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
            last_hdr_mode: HdrToneMapMode::Sdr,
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

/// Shared engine-wide VRAM scratch image (`R8G8B8A8_UNORM`, `STORAGE | SAMPLED`)
/// lazily allocated for converting `NV12` DMA-BUFs into RGBA on the GPU via
/// `nv12_to_bgra.spv` for non-video `speshka` frames or BT.601 conversion
/// (`20.7.A`).
struct Nv12RgbaScratch {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    width: u32,
    height: u32,
}

impl Nv12RgbaScratch {
    fn new(ctx: &VulkanComputeContext, width: u32, height: u32) -> Result<Self> {
        let mut scratch = Self {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            width,
            height,
        };
        let init_res: Result<()> = (|| {
            let image_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: `ctx.device` is live and `width`/`height` are positive.
            scratch.image = unsafe { ctx.device.create_image(&image_info, None) }
                .context(loc!(), "Failed to create NV12->RGBA scratch image.")?;
            // SAFETY: `scratch.image` belongs to `ctx.device`.
            let reqs = unsafe { ctx.device.get_image_memory_requirements(scratch.image) };
            let mem_type_idx =
                find_device_local_memory_type(reqs.memory_type_bits, ctx.memory_types()).context(
                    loc!(),
                    "No suitable Vulkan memory type for NV12->RGBA scratch image.",
                )?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(scratch.image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_type_idx)
                .push_next(&mut dedicated);
            // SAFETY: `mem_type_idx` satisfies `reqs`.
            scratch.memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
                .context(loc!(), "Failed to allocate NV12->RGBA scratch memory.")?;
            // SAFETY: `scratch.memory` satisfies `reqs` for `scratch.image`.
            unsafe {
                ctx.device
                    .bind_image_memory(scratch.image, scratch.memory, 0)
            }
            .context(loc!(), "Failed to bind NV12->RGBA scratch memory.")?;
            let view_info = vk::ImageViewCreateInfo::default()
                .image(scratch.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: `scratch.image` is bound with format `R8G8B8A8_UNORM`.
            scratch.view = unsafe { ctx.device.create_image_view(&view_info, None) }
                .context(loc!(), "Failed to create NV12->RGBA scratch image view.")?;
            Ok(())
        })();
        if let Err(err) = init_res {
            scratch.destroy(&ctx.device);
            return Err(err);
        }
        Ok(scratch)
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: caller ensures GPU work referencing this image completed.
        unsafe {
            if !self.view.is_null() {
                device.destroy_image_view(self.view, None);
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

/// Cached `VkImage` + bound `VkDeviceMemory`(s) + `VkImageView`(s) imported from
/// a Linux DMA-BUF via `VK_EXT_external_memory_dma_buf` +
/// `VK_EXT_image_drm_format_modifier` + `VK_KHR_external_memory_fd`.
struct ImportedDmabufImage {
    image: vk::Image,
    memories: Vec<vk::DeviceMemory>,
    /// Full color view (`SAMPLED` for RGB/10-bit; `VIDEO_ENCODE_SRC_KHR` for
    /// `NV12` when `supports_video_encode_src`, else null).
    view: vk::ImageView,
    /// `PLANE_0` (`R8_UNORM`, `SAMPLED`) view for `NV12` DMA-BUFs (`20.7.A`).
    plane0_view: vk::ImageView,
    /// `PLANE_1` (`R8G8_UNORM`, `SAMPLED`) view for `NV12` DMA-BUFs (`20.7.A`).
    plane1_view: vk::ImageView,
    width: u32,
    height: u32,
    y_inverted: bool,
    is_10bit: bool,
    is_fp16: bool,
    is_nv12: bool,
    supports_video_encode_src: bool,
    supports_transfer_src: bool,
}

#[derive(Copy, Clone)]
struct ImportedDmabufHandles {
    image: vk::Image,
    view: vk::ImageView,
    plane0_view: vk::ImageView,
    plane1_view: vk::ImageView,
    width: u32,
    height: u32,
    y_inverted: bool,
    is_10bit: bool,
    is_fp16: bool,
    is_nv12: bool,
    supports_video_encode_src: bool,
    supports_transfer_src: bool,
}

impl ImportedDmabufImage {
    fn handles(&self) -> ImportedDmabufHandles {
        ImportedDmabufHandles {
            image: self.image,
            view: self.view,
            plane0_view: self.plane0_view,
            plane1_view: self.plane1_view,
            width: self.width,
            height: self.height,
            y_inverted: self.y_inverted,
            is_10bit: self.is_10bit,
            is_fp16: self.is_fp16,
            is_nv12: self.is_nv12,
            supports_video_encode_src: self.supports_video_encode_src,
            supports_transfer_src: self.supports_transfer_src,
        }
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: caller guarantees no command buffer references this image
        // (worker submits synchronously and waits on fence before returning).
        unsafe {
            if !self.plane1_view.is_null() {
                device.destroy_image_view(self.plane1_view, None);
            }
            if !self.plane0_view.is_null() {
                device.destroy_image_view(self.plane0_view, None);
            }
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

fn build_video_profile_chains(ctx: &VulkanComputeContext) -> Vec<VideoProfileChain> {
    let Some(video) = ctx.video_encode.as_ref() else {
        return Vec::new();
    };
    video
        .codecs
        .iter()
        .map(|caps| VideoProfileChain::new(caps.codec, caps))
        .collect()
}

fn probe_dmabuf_image_format_importable(
    ctx: &VulkanComputeContext,
    vk_format: vk::Format,
    tiling: vk::ImageTiling,
    modifier_u64: Option<u64>,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    include_video_profiles: bool,
) -> Option<vk::Extent3D> {
    let mut chains = if include_video_profiles {
        build_video_profile_chains(ctx)
    } else {
        Vec::new()
    };
    if include_video_profiles && chains.is_empty() {
        return None;
    }
    let linked_profiles: Vec<vk::VideoProfileInfoKHR<'_>> =
        chains.iter_mut().map(|c| *c.link()).collect();
    let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&linked_profiles);

    let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut mod_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(modifier_u64.unwrap_or(0))
        .sharing_mode(vk::SharingMode::EXCLUSIVE);

    let mut pnext_head: *const c_void = (&raw mut ext_info).cast::<c_void>().cast_const();
    if modifier_u64.is_some() {
        mod_info.p_next = pnext_head;
        pnext_head = (&raw mut mod_info).cast::<c_void>().cast_const();
    }
    if !linked_profiles.is_empty() {
        profile_list.p_next = pnext_head;
        pnext_head = (&raw mut profile_list).cast::<c_void>().cast_const();
    }
    let mut img_fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(vk_format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(tiling)
        .usage(usage)
        .flags(flags);
    img_fmt_info.p_next = pnext_head;

    let mut ext_props = vk::ExternalImageFormatProperties::default();
    let (res, max_extent) = {
        let mut out_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
        // SAFETY: `ctx.physical_device` advertises DMA-BUF external memory and
        // all `p_next` structs stay live across the call.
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
        Some(max_extent)
    } else {
        None
    }
}

/// Queries `vkGetPhysicalDeviceImageFormatProperties2` for `(vk_format, modifier)`
/// with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_EXT`, verifying
/// `SAMPLED_IMAGE` + `IMPORTABLE_BIT` and capturing `maxExtent` (`W3`, `G11`,
/// `20.7.A`).
fn query_dmabuf_modifier_caps(
    ctx: &VulkanComputeContext,
    vk_format: vk::Format,
    modifier: Modifier,
) -> Option<CachedModifierCaps> {
    if !ctx.supports_dmabuf_import {
        return None;
    }
    let is_nv12 = vk_format == vk::Format::G8_B8R8_2PLANE_420_UNORM;
    if is_nv12 && !ctx.supports_sampler_ycbcr_conversion {
        return None;
    }
    let base_flags = if is_nv12 {
        vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
    } else {
        vk::ImageCreateFlags::empty()
    };

    if modifier == Modifier::Invalid {
        if is_nv12 {
            return None;
        }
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
            if let Some(max_extent) = probe_dmabuf_image_format_importable(
                ctx,
                vk_format,
                tiling,
                None,
                vk::ImageUsageFlags::SAMPLED,
                base_flags,
                false,
            ) {
                return Some(CachedModifierCaps {
                    tiling,
                    plane_count: 1,
                    supports_disjoint: false,
                    supports_video_encode_src: false,
                    supports_transfer_src: false,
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

    let max_extent = probe_dmabuf_image_format_importable(
        ctx,
        vk_format,
        vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
        Some(modifier_u64),
        vk::ImageUsageFlags::SAMPLED,
        base_flags,
        false,
    )?;

    let (supports_transfer_src, supports_video_encode_src) = if is_nv12 {
        let transfer_ok = probe_dmabuf_image_format_importable(
            ctx,
            vk_format,
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
            Some(modifier_u64),
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC,
            base_flags,
            false,
        )
        .is_some();
        let video_usage = if transfer_ok {
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR
        } else {
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR
        };
        let video_ok = probe_dmabuf_image_format_importable(
            ctx,
            vk_format,
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
            Some(modifier_u64),
            video_usage,
            base_flags,
            true,
        )
        .is_some();
        (transfer_ok, video_ok)
    } else {
        (false, false)
    };

    Some(CachedModifierCaps {
        tiling: vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
        plane_count: mod_props.drm_format_modifier_plane_count,
        supports_disjoint: mod_props
            .drm_format_modifier_tiling_features
            .contains(vk::FormatFeatureFlags::DISJOINT),
        supports_video_encode_src,
        supports_transfer_src,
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
        plane0_view: vk::ImageView::null(),
        plane1_view: vk::ImageView::null(),
        width,
        height,
        y_inverted: dmabuf.y_inverted(),
        is_10bit: fourcc_info.is_10bit,
        is_fp16: fourcc_info.is_fp16,
        is_nv12: fourcc_info.is_nv12,
        supports_video_encode_src: caps.supports_video_encode_src,
        supports_transfer_src: caps.supports_transfer_src,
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

        let mut video_chains = if fourcc_info.is_nv12 && caps.supports_video_encode_src {
            build_video_profile_chains(ctx)
        } else {
            Vec::new()
        };
        let linked_profiles: Vec<vk::VideoProfileInfoKHR<'_>> =
            video_chains.iter_mut().map(|c| *c.link()).collect();
        let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&linked_profiles);

        let mut ext_image_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut mod_create_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(u64::from(fmt.modifier))
            .plane_layouts(&plane_layouts);
        let mut image_flags = if disjoint {
            vk::ImageCreateFlags::DISJOINT
        } else {
            vk::ImageCreateFlags::empty()
        };
        if fourcc_info.is_nv12 {
            image_flags |=
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        let mut usage = vk::ImageUsageFlags::SAMPLED;
        if fourcc_info.is_nv12 && caps.supports_transfer_src {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if fourcc_info.is_nv12 && caps.supports_video_encode_src && !linked_profiles.is_empty() {
            usage |= vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR;
        }

        let mut pnext_head: *const c_void = (&raw mut ext_image_info).cast::<c_void>().cast_const();
        if caps.tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
            mod_create_info.p_next = pnext_head;
            pnext_head = (&raw mut mod_create_info).cast::<c_void>().cast_const();
        }
        if usage.contains(vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR) {
            profile_list.p_next = pnext_head;
            pnext_head = (&raw mut profile_list).cast::<c_void>().cast_const();
        }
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
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        image_info.p_next = pnext_head;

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

        if fourcc_info.is_nv12 {
            let mut sampled_usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
            let p0_info = vk::ImageViewCreateInfo::default()
                .image(imported.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .push_next(&mut sampled_usage);
            // SAFETY: `imported.image` is bound `NV12` with `MUTABLE_FORMAT | EXTENDED_USAGE`.
            imported.plane0_view = unsafe { ctx.device.create_image_view(&p0_info, None) }
                .context(loc!(), "Failed to create NV12 PLANE_0 sampled VkImageView.")?;

            let mut sampled_usage_p1 =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
            let p1_info = vk::ImageViewCreateInfo::default()
                .image(imported.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .push_next(&mut sampled_usage_p1);
            // SAFETY: `imported.image` is bound `NV12` with `MUTABLE_FORMAT | EXTENDED_USAGE`.
            imported.plane1_view = unsafe { ctx.device.create_image_view(&p1_info, None) }
                .context(loc!(), "Failed to create NV12 PLANE_1 sampled VkImageView.")?;

            if usage.contains(vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR) {
                let mut video_view_usage = vk::ImageViewUsageCreateInfo::default()
                    .usage(vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR);
                let video_view_info = vk::ImageViewCreateInfo::default()
                    .image(imported.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .push_next(&mut video_view_usage);
                // SAFETY: `imported.image` was created with `VIDEO_ENCODE_SRC_KHR`.
                imported.view = unsafe { ctx.device.create_image_view(&video_view_info, None) }
                    .context(
                        loc!(),
                        "Failed to create NV12 VIDEO_ENCODE_SRC VkImageView.",
                    )?;
            } else {
                imported.supports_video_encode_src = false;
            }
        } else {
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
        }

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

enum DiffRunMode<'a> {
    DiffAndPack {
        override_use_cached_copy: Option<bool>,
        recycled_packed_buf: &'a mut Vec<u8>,
    },
    DiffOnly,
}

enum DiffInternalOutcome {
    Unchanged,
    Packed(VulkanDirtyFrame),
    DiffOnly(Vec<DirtyQuadMeta>),
}

/// Output of [`VulkanComputeEngine::run_bgra_to_nv12_for_test`] on Lavapipe.
#[cfg(all(test, not(miri)))]
#[derive(Debug, Clone)]
pub(crate) struct BgraToNv12TestResult {
    pub(crate) y_plane: Vec<u8>,
    pub(crate) uv_plane: Vec<u8>,
    pub(crate) delta_qp_map: Option<Vec<i8>>,
    pub(crate) used_direct_storage: bool,
    pub(crate) dispatch_elapsed: Duration,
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
    bgra_to_nv12: Option<BgraToNv12Pipeline>,
    nv12_to_bgra: Option<Nv12ToBgraPipeline>,
    descriptor_pool: vk::DescriptorPool,
    diff_set: vk::DescriptorSet,
    pack_set: vk::DescriptorSet,
    downsample_set: vk::DescriptorSet,
    coarse_me_set: vk::DescriptorSet,
    refine_set: vk::DescriptorSet,
    copy_shift_set: vk::DescriptorSet,
    nv12_to_bgra_set: vk::DescriptorSet,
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
    nv12_rgba_scratch: Option<Nv12RgbaScratch>,
    dirty_meta_cap: usize,
    staging_cap_bytes: usize,
    poisoned: bool,
    shadows: HashMap<WlSurfaceId, SurfaceShadowImage>,
    video_sessions: HashMap<WlSurfaceId, VulkanVideoEncoderSession>,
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
            bgra_to_nv12: None,
            nv12_to_bgra: None,
            descriptor_pool: vk::DescriptorPool::null(),
            diff_set: vk::DescriptorSet::null(),
            pack_set: vk::DescriptorSet::null(),
            downsample_set: vk::DescriptorSet::null(),
            coarse_me_set: vk::DescriptorSet::null(),
            refine_set: vk::DescriptorSet::null(),
            copy_shift_set: vk::DescriptorSet::null(),
            nv12_to_bgra_set: vk::DescriptorSet::null(),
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
            nv12_rgba_scratch: None,
            dirty_meta_cap: 0,
            staging_cap_bytes: 0,
            poisoned: false,
            shadows: HashMap::new(),
            video_sessions: HashMap::new(),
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
        let bgra_to_nv12_words = spirv_bytes_to_words(BGRA_TO_NV12_SPV)?;
        engine.bgra_to_nv12 = Some(BgraToNv12Pipeline::new(&engine.ctx, &bgra_to_nv12_words)?);
        let nv12_to_bgra_words = spirv_bytes_to_words(NV12_TO_BGRA_SPV)?;
        engine.nv12_to_bgra = Some(Nv12ToBgraPipeline::new(
            &engine.ctx.device,
            &nv12_to_bgra_words,
        )?);

        let nv12_to_bgra_set_layout = engine
            .nv12_to_bgra
            .as_ref()
            .expect("nv12_to_bgra initialized")
            .descriptor_set_layout;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(5),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(6),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(17),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(7)
            .pool_sizes(&pool_sizes);
        // SAFETY: `engine.ctx.device` is live and `pool_sizes` covers all 7 descriptor sets.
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
            nv12_to_bgra_set_layout,
        ];
        let set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(engine.descriptor_pool)
            .set_layouts(&all_layouts);
        // SAFETY: `engine.descriptor_pool` has capacity for all 7 layouts.
        let sets = unsafe { engine.ctx.device.allocate_descriptor_sets(&set_alloc_info) }
            .context(loc!(), "Failed to allocate Vulkan descriptor sets.")?;
        engine.diff_set = sets[0];
        engine.pack_set = sets[1];
        engine.downsample_set = sets[2];
        engine.coarse_me_set = sets[3];
        engine.refine_set = sets[4];
        engine.copy_shift_set = sets[5];
        engine.nv12_to_bgra_set = sets[6];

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

    /// Queries all DRM format modifiers supported for `Fourcc::Nv12`
    /// (`G8_B8R8_2PLANE_420_UNORM`) DMA-BUF import on this Vulkan device
    /// (`20.7.A`), returning video-encode-capable modifiers first.
    pub(crate) fn query_supported_nv12_modifiers(&mut self) -> Vec<Modifier> {
        if !self.ctx.supports_dmabuf_import || !self.ctx.supports_sampler_ycbcr_conversion {
            return Vec::new();
        }
        let mut list_count = vk::DrmFormatModifierPropertiesListEXT::default();
        let mut props2 = vk::FormatProperties2::default().push_next(&mut list_count);
        // SAFETY: `self.ctx.physical_device` advertises `VK_EXT_image_drm_format_modifier`.
        unsafe {
            self.ctx.instance.get_physical_device_format_properties2(
                self.ctx.physical_device,
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
                &mut props2,
            );
        }
        let count = list_count.drm_format_modifier_count as usize;
        if count == 0 {
            return Vec::new();
        }
        let mut entries = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
        let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
            .drm_format_modifier_properties(&mut entries);
        let mut props2_fill = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: `entries` has `count` elements matching the prior query.
        unsafe {
            self.ctx.instance.get_physical_device_format_properties2(
                self.ctx.physical_device,
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
                &mut props2_fill,
            );
        }
        let mut direct_video = Vec::new();
        let mut copy_or_sampled = Vec::new();
        for entry in entries {
            let modifier = Modifier::from(entry.drm_format_modifier);
            if let Some(caps) =
                self.cached_modifier_caps(vk::Format::G8_B8R8_2PLANE_420_UNORM, modifier)
            {
                if caps.supports_video_encode_src {
                    direct_video.push(modifier);
                } else {
                    copy_or_sampled.push(modifier);
                }
            }
        }
        direct_video.extend(copy_or_sampled);
        direct_video
    }

    #[inline]
    pub(crate) fn staging_is_cached(&self) -> bool {
        self.staging_buf.as_ref().is_some_and(|b| b.is_cached)
    }

    #[inline]
    pub(crate) fn high_priority_queue(&self) -> bool {
        self.ctx.high_priority_queue
    }

    pub(crate) fn high_priority_video_queue(&self) -> bool {
        self.ctx
            .video_encode
            .as_ref()
            .is_some_and(|video| video.high_priority_video_queue)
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

    /// Destroys `surface_id`'s per-surface VRAM shadow image and any active
    /// hardware video encoder session (called on surface unmap, switch to
    /// `wl_shm`, readback failure, or surface destruction).
    ///
    /// No-ops cleanly when `surface_id` has neither shadow nor video session
    /// (preventing per-frame teardown thrashing on GLES-fallback surfaces, `W6`)
    /// or when `self` is poisoned (`SB30`; `Drop` waits idle before tearing down
    /// remaining handles).
    pub(crate) fn destroy_surface(&mut self, surface_id: WlSurfaceId) {
        if self.poisoned {
            return;
        }
        if let Some(mut session) = self.video_sessions.remove(&surface_id) {
            session.destroy(&self.ctx);
        }
        if let Some(shadow) = self.shadows.remove(&surface_id) {
            #[cfg(test)]
            {
                self.destroy_surface_count += 1;
            }
            shadow.destroy(&self.ctx.device);
        }
    }

    /// Destroys only `surface_id`'s hardware video encoder session while
    /// keeping its VRAM shadow image intact.
    pub(crate) fn drop_video_session(&mut self, surface_id: WlSurfaceId) {
        if self.poisoned {
            return;
        }
        if let Some(mut session) = self.video_sessions.remove(&surface_id) {
            session.destroy(&self.ctx);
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

    fn ensure_nv12_rgba_scratch(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<(vk::Image, vk::ImageView)> {
        if self.poisoned {
            bail!("Cannot allocate NV12->RGBA scratch image on poisoned Vulkan compute engine.");
        }
        let needs_alloc = match self.nv12_rgba_scratch.as_ref() {
            Some(existing) => existing.width < width || existing.height < height,
            None => true,
        };
        if needs_alloc {
            let new_w = self
                .nv12_rgba_scratch
                .as_ref()
                .map_or(width, |s| s.width.max(width));
            let new_h = self
                .nv12_rgba_scratch
                .as_ref()
                .map_or(height, |s| s.height.max(height));
            let created = Nv12RgbaScratch::new(&self.ctx, new_w, new_h)?;
            if let Some(old) = self.nv12_rgba_scratch.replace(created) {
                old.destroy(&self.ctx.device);
            }
        }
        let scratch = self
            .nv12_rgba_scratch
            .as_ref()
            .expect("nv12_rgba_scratch allocated above");
        Ok((scratch.image, scratch.view))
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_nv12_dmabuf_to_scratch_rgba(
        &mut self,
        handles: ImportedDmabufHandles,
        nv12_color: Nv12ColorRepresentation,
        acquire_sync_fd: &mut Option<OwnedFd>,
        release_point: &mut Option<WprsSyncobjPoint>,
    ) -> std::result::Result<(vk::Image, vk::ImageView), VulkanProcessError> {
        let pre_err = |error: anyhow::Error| VulkanProcessError {
            fallback_allowed: true,
            error,
        };
        if self.poisoned {
            return Err(pre_err(anyhow!(
                "Vulkan compute engine is poisoned after a prior device/fence error."
            )));
        }
        let (scratch_image, scratch_view) = self
            .ensure_nv12_rgba_scratch(handles.width, handles.height)
            .map_err(pre_err)?;
        let nv12_pipe = self
            .nv12_to_bgra
            .as_ref()
            .context(loc!(), "nv12_to_bgra compute pipeline unavailable.")
            .map_err(pre_err)?;
        let pipeline = nv12_pipe.pipeline;
        let pipeline_layout = nv12_pipe.pipeline_layout;

        let y_info = [vk::DescriptorImageInfo::default()
            .sampler(self.ctx.src_sampler)
            .image_view(handles.plane0_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let uv_info = [vk::DescriptorImageInfo::default()
            .sampler(self.ctx.src_sampler)
            .image_view(handles.plane1_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let dst_info = [vk::DescriptorImageInfo::default()
            .image_view(scratch_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_to_bgra_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&y_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_to_bgra_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&uv_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.nv12_to_bgra_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&dst_info),
        ];
        // SAFETY: `nv12_to_bgra_set` is idle and all views belong to `self.ctx.device`.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

        let mut flags = 0u32;
        if nv12_color.coefficients == SurfaceColorCoefficients::Bt601 {
            flags |= NV12_TO_BGRA_FLAG_BT601;
        }
        if nv12_color.range == SurfaceColorRange::Full {
            flags |= NV12_TO_BGRA_FLAG_FULL_RANGE;
        }
        if handles.y_inverted {
            flags |= NV12_TO_BGRA_FLAG_Y_INVERT;
        }
        let pc = Nv12ToBgraPushConstants {
            width: handles.width,
            height: handles.height,
            flags,
            reserved: 0,
        };

        let cmd = self.ctx.command_buffer;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let pre_barriers = [
            vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(self.ctx.external_queue_family)
                .dst_queue_family_index(self.ctx.compute_queue_family)
                .image(handles.image)
                .subresource_range(subresource),
            vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(scratch_image)
                .subresource_range(subresource),
        ];
        let post_ext_release = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::empty())
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(self.ctx.compute_queue_family)
            .dst_queue_family_index(self.ctx.external_queue_family)
            .image(handles.image)
            .subresource_range(subresource)];
        let post_scratch_barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(scratch_image)
            .subresource_range(subresource)];

        // SAFETY: `cmd` is idle and all bound handles stay live across fence wait.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .context(loc!(), "Failed to reset nv12_to_bgra command buffer.")
                .map_err(pre_err)?;
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin_info)
                .context(loc!(), "Failed to begin nv12_to_bgra command buffer.")
                .map_err(pre_err)?;
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pre_barriers,
            );
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline_layout,
                0,
                &[self.nv12_to_bgra_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            self.ctx.device.cmd_dispatch(
                cmd,
                handles.width.div_ceil(16),
                handles.height.div_ceil(16),
                1,
            );
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &post_ext_release,
            );
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &post_scratch_barrier,
            );
            self.ctx
                .device
                .end_command_buffer(cmd)
                .context(loc!(), "Failed to end nv12_to_bgra command buffer.")
                .map_err(pre_err)?;
        }

        self.submit_and_wait(cmd, acquire_sync_fd, None)
            .map_err(pre_err)?;
        if let Some(rp) = release_point.take()
            && let Err(err) = rp.signal()
        {
            warn!(
                ?err,
                "Failed to signal DRM syncobj release point after NV12->RGBA conversion."
            );
        }
        Ok((scratch_image, scratch_view))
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

    /// Executes `diff_and_scan.spv` and, in [`DiffRunMode::DiffAndPack`],
    /// `vkCmdDispatchIndirect` `pack_dirty_tiles.spv` against `src_image` and
    /// the surface's VRAM shadow image (`VK6`), optionally waiting on
    /// `acquire_sync_fd` (or test `explicit_wait_semaphore`) on the GPU and
    /// signaling `release_point` immediately once the GPU fence completes.
    #[allow(clippy::too_many_arguments)]
    fn run_diff_internal(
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
        hdr_mode: HdrToneMapMode,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        explicit_wait_semaphore: Option<vk::Semaphore>,
        release_point: &mut Option<WprsSyncobjPoint>,
        require_lossless: bool,
        mode: DiffRunMode<'_>,
    ) -> std::result::Result<DiffInternalOutcome, VulkanProcessError> {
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

        let is_diff_only = matches!(mode, DiffRunMode::DiffOnly);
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
        let effective_force_full =
            force_full || !shadow.initialized || shadow.last_hdr_mode != hdr_mode;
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

        let me_plan = if is_diff_only || hdr_mode != HdrToneMapMode::Sdr {
            None
        } else {
            plan_coarse_me_grid(width, height).filter(|_| shadow_prev_luma_buf.is_some())
        };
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
        ]);
        if !is_diff_only {
            writes.extend_from_slice(&[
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
        }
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
        if !is_diff_only && self.vram_cache_enabled {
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
        let (src_color_mode, sdr_white_nits) = match hdr_mode {
            HdrToneMapMode::Sdr => (DIFF_COLOR_MODE_SDR, 203.0_f32),
            HdrToneMapMode::PqBt2020 { sdr_white_nits } => {
                (DIFF_COLOR_MODE_PQ_BT2020, sdr_white_nits as f32)
            },
            HdrToneMapMode::LinearScRgb { sdr_white_nits } => {
                (DIFF_COLOR_MODE_LINEAR_SCRGB, sdr_white_nits as f32)
            },
        };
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
            src_color_mode,
            sdr_white_nits_bits: sdr_white_nits.to_bits(),
            reserved0: 0,
            reserved1: 0,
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
        let clear_vram_cache = !is_diff_only && self.vram_cache_needs_clear;
        if clear_vram_cache {
            self.vram_cache_needs_clear = false;
        }
        let frame_deltas: Vec<VramCacheDelta> = if is_diff_only {
            Vec::new()
        } else {
            let mut deltas = Vec::with_capacity(
                self.pending_cache_delta_order
                    .len()
                    .min(MAX_VRAM_CACHE_DELTAS_PER_FRAME),
            );
            for _ in 0..MAX_VRAM_CACHE_DELTAS_PER_FRAME {
                let Some(slot_idx) = self.pending_cache_delta_order.pop_front() else {
                    break;
                };
                if let Some(slot) = self.pending_cache_deltas.remove(&slot_idx) {
                    deltas.push(VramCacheDelta { slot_idx, slot });
                }
            }
            deltas
        };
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
            for delta in frame_deltas {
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

            if is_diff_only {
                let post_barriers = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ)];
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &post_barriers,
                    &[],
                    release_slice,
                );
            } else {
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
            shadow_mut.last_hdr_mode = hdr_mode;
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

        let dirty_count = header.group_count_x as usize;
        if dirty_count > self.dirty_meta_cap {
            return Err(post_err(anyhow!(
                "Vulkan diff_and_scan emitted {dirty_count} dirty quads exceeding capacity {}.",
                self.dirty_meta_cap
            )));
        }

        match mode {
            DiffRunMode::DiffOnly => {
                if dirty_count == 0 {
                    return Ok(DiffInternalOutcome::Unchanged);
                }
                // SAFETY: GPU execution finished and `dirty_count <= self.dirty_meta_cap`.
                let metas: Vec<DirtyQuadMeta> = unsafe {
                    self.dirty_meta_buf
                        .as_ref()
                        .expect("dirty_meta_buf initialized")
                        .read_pod_vec(&self.ctx.device, dirty_count)
                }
                .map_err(post_err)?;
                Ok(DiffInternalOutcome::DiffOnly(metas))
            },
            DiffRunMode::DiffAndPack {
                override_use_cached_copy,
                recycled_packed_buf,
            } => {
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

                if dirty_count == 0 && copy_rect.is_none() {
                    return Ok(DiffInternalOutcome::Unchanged);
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
                    unsafe {
                        staging_buf.read_bytes(&self.ctx.device, recycled_packed_buf, use_cached)
                    }
                    .map_err(post_err)?;
                }
                let packed_pixels = mem::take(recycled_packed_buf);

                Ok(DiffInternalOutcome::Packed(VulkanDirtyFrame {
                    copy_rect,
                    motion,
                    patches,
                    packed_pixels,
                }))
            },
        }
    }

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
        hdr_mode: HdrToneMapMode,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        explicit_wait_semaphore: Option<vk::Semaphore>,
        release_point: &mut Option<WprsSyncobjPoint>,
        override_use_cached_copy: Option<bool>,
        require_lossless: bool,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> std::result::Result<VulkanFrameOutcome, VulkanProcessError> {
        match self.run_diff_internal(
            surface_id,
            generation,
            src_image,
            src_view,
            src_is_external_dmabuf,
            width,
            height,
            format,
            y_inverted,
            dither_10bit,
            hdr_mode,
            force_full,
            damage_rects,
            acquire_sync_fd,
            explicit_wait_semaphore,
            release_point,
            require_lossless,
            DiffRunMode::DiffAndPack {
                override_use_cached_copy,
                recycled_packed_buf,
            },
        )? {
            DiffInternalOutcome::Unchanged => Ok(VulkanFrameOutcome::Unchanged),
            DiffInternalOutcome::Packed(frame) => Ok(VulkanFrameOutcome::Dirty(frame)),
            DiffInternalOutcome::DiffOnly(_) => {
                unreachable!("DiffAndPack never returns DiffOnly")
            },
        }
    }

    /// Packs `metas` straight from `surface_id`'s VRAM shadow image using
    /// `pack_dirty_tiles.spv` and copies the compacted staging buffer into
    /// `recycled_packed_buf`.
    #[allow(clippy::too_many_arguments)]
    fn pack_selected_quads_from_shadow(
        &mut self,
        surface_id: WlSurfaceId,
        width: u32,
        height: u32,
        format: BufferFormat,
        metas: &[DirtyQuadMeta],
        total_staging_bytes: usize,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> Result<VulkanDirtyFrame> {
        if self.poisoned {
            bail!("Cannot pack shadow quads on poisoned Vulkan compute engine.");
        }
        let patches = plan_dirty_quad_patches(metas, width, height, total_staging_bytes)?;
        if metas.is_empty() || total_staging_bytes == 0 {
            return Ok(VulkanDirtyFrame {
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
                patches,
                packed_pixels: Vec::new(),
            });
        }
        let shadow_view = {
            let shadow = self.shadows.get(&surface_id).with_context(loc!(), || {
                format!("No Vulkan VRAM shadow image retained for surface {surface_id:?}.")
            })?;
            if !shadow.initialized || shadow.layout != vk::ImageLayout::GENERAL {
                bail!("Vulkan VRAM shadow image for surface {surface_id:?} is not initialized.");
            }
            if shadow.width != width || shadow.height != height {
                bail!(
                    "VRAM shadow dimensions {}x{} mismatch requested {width}x{height}.",
                    shadow.width,
                    shadow.height
                );
            }
            shadow.r32ui_view
        };

        self.ensure_frame_buffers(metas.len(), total_staging_bytes)?;
        {
            let dirty_meta_buf = self
                .dirty_meta_buf
                .as_mut()
                .expect("dirty_meta_buf initialized");
            // SAFETY: worker executes one command buffer at a time and `metas`
            // fits inside `dirty_meta_buf` after `ensure_frame_buffers`.
            unsafe { dirty_meta_buf.write_bytes(&self.ctx.device, bytemuck::cast_slice(metas)) }?;
        }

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
        // SAFETY: `pack_set` is idle and every handle belongs to `self.ctx.device`.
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
        let post_barriers = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        // SAFETY: `cmd` is idle and bound handles remain live across fence wait.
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
        }

        let mut no_acq = None;
        self.submit_and_wait(cmd, &mut no_acq, None)?;

        recycled_packed_buf.clear();
        recycled_packed_buf.resize(total_staging_bytes, 0);
        let staging_buf = self.staging_buf.as_ref().expect("staging_buf initialized");
        // SAFETY: GPU fence completed and `total_staging_bytes <= staging_buf.size`.
        unsafe {
            staging_buf.read_bytes(&self.ctx.device, recycled_packed_buf, staging_buf.is_cached)
        }?;
        let packed_pixels = mem::take(recycled_packed_buf);

        Ok(VulkanDirtyFrame {
            copy_rect: None,
            motion: VulkanMotionSummary::default(),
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
        recycled_packed_buf: &mut Vec<u8>,
    ) -> Result<VulkanDirtyFrame> {
        let (metas, total_bytes) = build_shadow_readback_metas(width, height, Some(region), &[])?;
        self.pack_selected_quads_from_shadow(
            surface_id,
            width,
            height,
            format,
            &metas,
            total_bytes,
            recycled_packed_buf,
        )
    }

    fn get_or_import_dmabuf(
        &mut self,
        dmabuf: &Dmabuf,
    ) -> std::result::Result<ImportedDmabufHandles, VulkanProcessError> {
        let pre_err = |error: anyhow::Error| VulkanProcessError {
            fallback_allowed: true,
            error,
        };
        self.prune_expired_imports();

        let key = dmabuf.weak();
        if let Some(cached) = self.import_cache.get_mut(&key) {
            return Ok(cached.handles());
        }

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
                // Cache persistent non-extent import failures so later frames
                // bypass Vulkan cleanly without per-frame import retries or
                // `destroy_surface` thrashing (`W6`).
                let size = dmabuf.size();
                let extent_ok = u32::try_from(size.w)
                    .ok()
                    .zip(u32::try_from(size.h).ok())
                    .is_some_and(|(w, h)| validate_dmabuf_extent(w, h, caps.max_extent).is_ok());
                if extent_ok {
                    self.failed_import_formats
                        .insert((fmt.code, u64::from(fmt.modifier)));
                }
                return Err(pre_err(err));
            },
        };
        let handles = imported.handles();
        if let Some(evicted) = self.import_cache.insert(key, imported) {
            evicted.destroy(&self.ctx.device);
        }
        Ok(handles)
    }

    fn ensure_video_session(
        &mut self,
        surface_id: WlSurfaceId,
        session_key: VideoEncoderSessionKey,
        framerate_hz: u32,
    ) -> Result<bool> {
        let needs_new = self
            .video_sessions
            .get(&surface_id)
            .is_none_or(|s| s.key != session_key || s.poisoned);
        if !needs_new {
            return Ok(false);
        }
        self.drop_video_session(surface_id);
        let bgra_to_nv12 = self
            .bgra_to_nv12
            .as_ref()
            .context(loc!(), "bgra_to_nv12 pipeline unavailable.")?;
        let session =
            VulkanVideoEncoderSession::new(&self.ctx, bgra_to_nv12, session_key, framerate_hz)?;
        self.video_sessions.insert(surface_id, session);
        Ok(true)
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
        nv12_color: Option<Nv12ColorRepresentation>,
        hdr_mode: HdrToneMapMode,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        release_point: &mut Option<WprsSyncobjPoint>,
        require_lossless: bool,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> std::result::Result<VulkanFrameOutcome, VulkanProcessError> {
        let handles = self.get_or_import_dmabuf(dmabuf)?;
        if handles.is_nv12 {
            let (scratch_image, scratch_view) = self.convert_nv12_dmabuf_to_scratch_rgba(
                handles,
                nv12_color.unwrap_or_default(),
                acquire_sync_fd,
                release_point,
            )?;
            let mut no_acq = None;
            let mut no_rel = None;
            return self
                .run_diff_and_pack(
                    surface_id,
                    generation,
                    scratch_image,
                    scratch_view,
                    false,
                    handles.width,
                    handles.height,
                    format,
                    false,
                    false,
                    HdrToneMapMode::Sdr,
                    force_full,
                    damage_rects,
                    &mut no_acq,
                    None,
                    &mut no_rel,
                    None,
                    require_lossless,
                    recycled_packed_buf,
                )
                .map_err(|mut err| {
                    // `convert_nv12_dmabuf_to_scratch_rgba` already signaled
                    // `release_point`, so GLES fallback is forbidden (`VK7`).
                    err.fallback_allowed = false;
                    err
                });
        }

        self.run_diff_and_pack(
            surface_id,
            generation,
            handles.image,
            handles.view,
            true,
            handles.width,
            handles.height,
            format,
            handles.y_inverted,
            handles.is_10bit,
            hdr_mode,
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

    /// Processes a DMA-BUF commit for a surface in active hardware Vulkan Video
    /// mode:
    /// - Path A (`20.7.A`): Direct `NV12` DMA-BUF -> `vkCmdEncodeVideoKHR`
    ///   (zero shader, zero copy when `VIDEO_ENCODE_SRC_KHR` is supported;
    ///   otherwise GPU `vkCmdCopyImage` into `src_nv12_image`).
    /// - Path B (`F11`): Full-surface opaque RGB/10-bit DMA-BUF -> direct
    ///   `bgra_to_nv12.spv` (`DIRECT_SAMPLED`) + `r8i` delta-QP map (`68.7.A`)
    ///   -> `vkCmdEncodeVideoKHR`, skipping `diff_and_scan.spv` and Fence #1.
    /// - Path C: Mixed-window / alpha-checked / BT.601 `NV12` path running
    ///   `diff_and_scan.spv` -> VRAM shadow -> `bgra_to_nv12.spv` + optional
    ///   disjoint `TextSafe` lossless overlay packing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_dmabuf_video(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        dmabuf: &Dmabuf,
        format: BufferFormat,
        nv12_color: Option<Nv12ColorRepresentation>,
        hdr_mode: HdrToneMapMode,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        acquire_sync_fd: &mut Option<OwnedFd>,
        release_point: &mut Option<WprsSyncobjPoint>,
        req: VulkanVideoEncodeRequest,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> std::result::Result<VulkanVideoProcessOutcome, VulkanProcessError> {
        let post_err = |error: anyhow::Error| VulkanProcessError {
            fallback_allowed: false,
            error,
        };
        let handles = self.get_or_import_dmabuf(dmabuf)?;
        let nv12_color_eff = nv12_color.unwrap_or_default();
        let covers_full_surface = req.is_full_surface
            && req.dst_rect.x == 0
            && req.dst_rect.y == 0
            && req.dst_rect.width == handles.width
            && req.dst_rect.height == handles.height;

        // Path A (`20.7.A`): direct `NV12` hardware video encode for full-surface
        // non-downscaled BT.709 `NV12` DMA-BUFs.
        if handles.is_nv12
            && covers_full_surface
            && !req.downscale_2x
            && !handles.y_inverted
            && (handles.supports_video_encode_src || handles.supports_transfer_src)
            && let Some(direct_cs) = nv12_color_eff.direct_wire_color_space()
            && direct_cs == req.color_space
        {
            let session_key = VideoEncoderSessionKey {
                codec: req.codec,
                encoded_width: req.encoded_width,
                encoded_height: req.encoded_height,
                color_space: direct_cs,
            };
            match self.ensure_video_session(surface_id, session_key, req.framerate_hz) {
                Ok(is_new) => {
                    let encode_start = Instant::now();
                    let nv12_src = DirectNv12Source {
                        image: handles.image,
                        color_view: handles.view,
                        width: handles.width,
                        height: handles.height,
                        supports_video_encode_src: handles.supports_video_encode_src,
                    };
                    let encode_res = self
                        .video_sessions
                        .get_mut(&surface_id)
                        .expect("video session initialized above")
                        .encode_from_nv12_dmabuf(
                            &self.ctx,
                            &nv12_src,
                            acquire_sync_fd,
                            VideoEncodeFrameParams {
                                src_rect: req.dst_rect,
                                downscale_2x: false,
                                target_bitrate_kbps: req.target_bitrate_kbps,
                                framerate_hz: req.framerate_hz,
                                force_keyframe: req.force_keyframe || is_new,
                                sharp_yuv: false,
                            },
                        );
                    match encode_res {
                        Ok((payload, is_keyframe)) => {
                            if let Some(rp) = release_point.take()
                                && let Err(err) = rp.signal()
                            {
                                warn!(
                                    ?err,
                                    "Failed to signal DRM syncobj release point after direct NV12 encode."
                                );
                            }
                            return Ok(VulkanVideoProcessOutcome::Video {
                                encoded: Some(VulkanEncodedVideoFrame {
                                    codec: req.codec,
                                    color_space: direct_cs,
                                    dst_rect: req.dst_rect,
                                    encoded_width: req.encoded_width,
                                    encoded_height: req.encoded_height,
                                    is_keyframe,
                                    payload,
                                    encode_duration: encode_start.elapsed(),
                                    inside_dirty_pixels: None,
                                }),
                                overlay: None,
                                shadow_updated: false,
                            });
                        },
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
                                "Direct NV12 Vulkan Video encode failed; falling back cleanly to speshka."
                            );
                            self.drop_video_session(surface_id);
                            if self.poisoned {
                                return Err(post_err(err));
                            }
                        },
                    }
                },
                Err(err) => {
                    warn!(
                        ?err,
                        surface = surface_id.0,
                        codec = ?req.codec,
                        "Failed to initialize direct NV12 Vulkan Video session; falling back cleanly."
                    );
                },
            }
            let (scratch_image, scratch_view) = self.convert_nv12_dmabuf_to_scratch_rgba(
                handles,
                nv12_color_eff,
                acquire_sync_fd,
                release_point,
            )?;
            let mut no_acq = None;
            let mut no_rel = None;
            let outcome = self
                .run_diff_and_pack(
                    surface_id,
                    generation,
                    scratch_image,
                    scratch_view,
                    false,
                    handles.width,
                    handles.height,
                    format,
                    false,
                    false,
                    HdrToneMapMode::Sdr,
                    true,
                    None,
                    &mut no_acq,
                    None,
                    &mut no_rel,
                    None,
                    true,
                    recycled_packed_buf,
                )
                .map_err(|mut err| {
                    err.fallback_allowed = false;
                    err
                })?;
            return match outcome {
                VulkanFrameOutcome::Dirty(frame) => {
                    Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                        frame,
                        translucent_alpha: false,
                        hw_encode_failed: true,
                    })
                },
                VulkanFrameOutcome::Unchanged => Ok(VulkanVideoProcessOutcome::Unchanged),
            };
        }

        // Path B (`F11`): direct full-surface opaque SDR GPU encode skipping
        // `diff_and_scan.spv` and Fence #1 completely while emitting the
        // `68.7.A` `r8i` text-edge delta-QP map in the same `bgra_to_nv12.spv`
        // dispatch. HDR/FP16 surfaces bypass Path B so `diff_and_scan.spv`
        // tone-maps them to 8-bit sRGB in `shadow_img` first (`CM5`).
        if !handles.is_nv12
            && !handles.is_fp16
            && hdr_mode == HdrToneMapMode::Sdr
            && covers_full_surface
            && !format.has_alpha()
        {
            let session_key = VideoEncoderSessionKey {
                codec: req.codec,
                encoded_width: req.encoded_width,
                encoded_height: req.encoded_height,
                color_space: req.color_space,
            };
            match self.ensure_video_session(surface_id, session_key, req.framerate_hz) {
                Ok(is_new) => {
                    let encode_start = Instant::now();
                    let bgra_to_nv12 = self
                        .bgra_to_nv12
                        .as_ref()
                        .expect("bgra_to_nv12 initialized");
                    let encode_res = self
                        .video_sessions
                        .get_mut(&surface_id)
                        .expect("video session initialized above")
                        .encode_from_sampled_source(
                            &self.ctx,
                            bgra_to_nv12,
                            handles.image,
                            handles.view,
                            handles.height,
                            handles.y_inverted,
                            handles.is_10bit,
                            acquire_sync_fd,
                            VideoEncodeFrameParams {
                                src_rect: req.dst_rect,
                                downscale_2x: req.downscale_2x,
                                target_bitrate_kbps: req.target_bitrate_kbps,
                                framerate_hz: req.framerate_hz,
                                force_keyframe: req.force_keyframe || is_new,
                                sharp_yuv: true,
                            },
                        );
                    match encode_res {
                        Ok((payload, is_keyframe)) => {
                            if let Some(rp) = release_point.take()
                                && let Err(err) = rp.signal()
                            {
                                warn!(
                                    ?err,
                                    "Failed to signal DRM syncobj release point after F11 direct encode."
                                );
                            }
                            return Ok(VulkanVideoProcessOutcome::Video {
                                encoded: Some(VulkanEncodedVideoFrame {
                                    codec: req.codec,
                                    color_space: req.color_space,
                                    dst_rect: req.dst_rect,
                                    encoded_width: req.encoded_width,
                                    encoded_height: req.encoded_height,
                                    is_keyframe,
                                    payload,
                                    encode_duration: encode_start.elapsed(),
                                    inside_dirty_pixels: None,
                                }),
                                overlay: None,
                                shadow_updated: false,
                            });
                        },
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
                                "F11 direct Vulkan Video encode failed; falling back cleanly to speshka."
                            );
                            self.drop_video_session(surface_id);
                            if self.poisoned {
                                return Err(post_err(err));
                            }
                        },
                    }
                },
                Err(err) => {
                    warn!(
                        ?err,
                        surface = surface_id.0,
                        codec = ?req.codec,
                        "Failed to initialize F11 Vulkan Video session; falling back cleanly."
                    );
                },
            }
            let outcome = self.run_diff_and_pack(
                surface_id,
                generation,
                handles.image,
                handles.view,
                true,
                handles.width,
                handles.height,
                format,
                handles.y_inverted,
                handles.is_10bit,
                hdr_mode,
                true,
                None,
                acquire_sync_fd,
                None,
                release_point,
                None,
                true,
                recycled_packed_buf,
            )?;
            return match outcome {
                VulkanFrameOutcome::Dirty(frame) => {
                    Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                        frame,
                        translucent_alpha: false,
                        hw_encode_failed: true,
                    })
                },
                VulkanFrameOutcome::Unchanged => Ok(VulkanVideoProcessOutcome::Unchanged),
            };
        }

        // Path C: Mixed-window / alpha-checked / BT.601 NV12 path through
        // `diff_and_scan.spv` and VRAM shadow.
        let (src_image, src_view, src_is_ext, y_inverted, dither_10bit, converted_nv12) =
            if handles.is_nv12 {
                let (scratch_image, scratch_view) = self.convert_nv12_dmabuf_to_scratch_rgba(
                    handles,
                    nv12_color_eff,
                    acquire_sync_fd,
                    release_point,
                )?;
                (scratch_image, scratch_view, false, false, false, true)
            } else {
                (
                    handles.image,
                    handles.view,
                    true,
                    handles.y_inverted,
                    handles.is_10bit,
                    false,
                )
            };

        let diff_res = if converted_nv12 {
            let mut no_acq = None;
            let mut no_rel = None;
            self.run_diff_internal(
                surface_id,
                generation,
                src_image,
                src_view,
                src_is_ext,
                handles.width,
                handles.height,
                format,
                y_inverted,
                dither_10bit,
                HdrToneMapMode::Sdr,
                force_full,
                damage_rects,
                &mut no_acq,
                None,
                &mut no_rel,
                true,
                DiffRunMode::DiffOnly,
            )
            .map_err(|mut err| {
                err.fallback_allowed = false;
                err
            })?
        } else {
            self.run_diff_internal(
                surface_id,
                generation,
                src_image,
                src_view,
                src_is_ext,
                handles.width,
                handles.height,
                format,
                y_inverted,
                dither_10bit,
                hdr_mode,
                force_full,
                damage_rects,
                acquire_sync_fd,
                None,
                release_point,
                true,
                DiffRunMode::DiffOnly,
            )?
        };

        let metas = match diff_res {
            DiffInternalOutcome::Unchanged => return Ok(VulkanVideoProcessOutcome::Unchanged),
            DiffInternalOutcome::DiffOnly(metas) => metas,
            DiffInternalOutcome::Packed(_) => unreachable!("DiffOnly never returns Packed"),
        };

        let part = partition_video_dirty_quads(
            &metas,
            req.dst_rect,
            req.is_full_surface,
            format.has_alpha(),
        )
        .map_err(post_err)?;

        if part.translucent_inside || part.straddles_boundary {
            self.drop_video_session(surface_id);
            let (fallback_metas, total_bytes) = build_shadow_readback_metas(
                handles.width,
                handles.height,
                req.prior_vram_video_region,
                &metas,
            )
            .map_err(post_err)?;
            let frame = self
                .pack_selected_quads_from_shadow(
                    surface_id,
                    handles.width,
                    handles.height,
                    format,
                    &fallback_metas,
                    total_bytes,
                    recycled_packed_buf,
                )
                .map_err(post_err)?;
            return Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                frame,
                translucent_alpha: part.translucent_inside,
                hw_encode_failed: false,
            });
        }

        let overlay = if !part.outside_metas.is_empty() {
            Some(
                self.pack_selected_quads_from_shadow(
                    surface_id,
                    handles.width,
                    handles.height,
                    format,
                    &part.outside_metas,
                    part.outside_staging_bytes,
                    recycled_packed_buf,
                )
                .map_err(post_err)?,
            )
        } else {
            None
        };

        if part.inside_dirty_pixels == 0 {
            return Ok(VulkanVideoProcessOutcome::Video {
                encoded: None,
                overlay,
                shadow_updated: true,
            });
        }

        let session_key = VideoEncoderSessionKey {
            codec: req.codec,
            encoded_width: req.encoded_width,
            encoded_height: req.encoded_height,
            color_space: req.color_space,
        };
        let is_new = match self.ensure_video_session(surface_id, session_key, req.framerate_hz) {
            Ok(is_new) => is_new,
            Err(err) => {
                warn!(
                    ?err,
                    surface = surface_id.0,
                    codec = ?req.codec,
                    "Failed to initialize Vulkan Video hardware encoder session; falling back cleanly to speshka."
                );
                let (fallback_metas, total_bytes) = build_shadow_readback_metas(
                    handles.width,
                    handles.height,
                    req.prior_vram_video_region,
                    &metas,
                )
                .map_err(post_err)?;
                let frame = self
                    .pack_selected_quads_from_shadow(
                        surface_id,
                        handles.width,
                        handles.height,
                        format,
                        &fallback_metas,
                        total_bytes,
                        recycled_packed_buf,
                    )
                    .map_err(post_err)?;
                return Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                    frame,
                    translucent_alpha: false,
                    hw_encode_failed: true,
                });
            },
        };

        let shadow_view = self
            .shadows
            .get(&surface_id)
            .expect("surface shadow initialized above")
            .r32ui_view;
        let bgra_to_nv12 = self
            .bgra_to_nv12
            .as_ref()
            .expect("bgra_to_nv12 initialized");
        let encode_start = Instant::now();
        let encode_res = self
            .video_sessions
            .get_mut(&surface_id)
            .expect("video session initialized above")
            .encode_from_shadow(
                &self.ctx,
                bgra_to_nv12,
                shadow_view,
                VideoEncodeFrameParams {
                    src_rect: req.dst_rect,
                    downscale_2x: req.downscale_2x,
                    target_bitrate_kbps: req.target_bitrate_kbps,
                    framerate_hz: req.framerate_hz,
                    force_keyframe: req.force_keyframe || is_new,
                    sharp_yuv: true,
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
                    inside_dirty_pixels: Some(part.inside_dirty_pixels),
                }),
                overlay,
                shadow_updated: true,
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
                    return Err(post_err(err));
                }
                let (fallback_metas, total_bytes) = build_shadow_readback_metas(
                    handles.width,
                    handles.height,
                    req.prior_vram_video_region,
                    &metas,
                )
                .map_err(post_err)?;
                let frame = self
                    .pack_selected_quads_from_shadow(
                        surface_id,
                        handles.width,
                        handles.height,
                        format,
                        &fallback_metas,
                        total_bytes,
                        recycled_packed_buf,
                    )
                    .map_err(post_err)?;
                Ok(VulkanVideoProcessOutcome::FallbackToSpeshka {
                    frame,
                    translucent_alpha: false,
                    hw_encode_failed: true,
                })
            },
        }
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

    #[cfg(all(test, not(miri)))]
    pub(crate) fn readback_shadow_region_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        width: u32,
        height: u32,
        format: BufferFormat,
        region: PendingVideoRefresh,
    ) -> Result<VulkanDirtyFrame> {
        let mut buf = Vec::new();
        self.readback_shadow_region(surface_id, width, height, format, region, &mut buf)
    }

    /// Runs `bgra_to_nv12.spv` live on the Vulkan device (Mesa Lavapipe in
    /// unit tests) reading either from `surface_id`'s existing VRAM shadow
    /// `r32ui_view` or from `direct_sampled_pixels` (`F11`), optionally
    /// emitting the `68.7.A` `R8_SINT` delta-QP map and toggling
    /// `BGRA_TO_NV12_FLAG_SHARP_YUV` (`Item 12`).
    #[cfg(all(test, not(miri)))]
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
        sharp_yuv: bool,
        write_delta_qp: Option<(u32, u32, i32)>,
        direct_sampled_pixels: Option<(&[u8], u32, u32, vk::Format, bool, bool)>,
        force_copy_fallback: bool,
    ) -> Result<BgraToNv12TestResult> {
        assert_eq!(coded_w % 2, 0, "coded_w must be even for NV12");
        assert_eq!(coded_h % 2, 0, "coded_h must be even for NV12");
        if self.poisoned {
            bail!("Vulkan compute engine is poisoned.");
        }

        let bgra_to_nv12 = self
            .bgra_to_nv12
            .as_ref()
            .context(loc!(), "bgra_to_nv12 pipeline unavailable.")?;
        let pipeline = bgra_to_nv12.pipeline;
        let pipeline_layout = bgra_to_nv12.pipeline_layout;
        let set_layout = bgra_to_nv12.descriptor_set_layout;
        let dummy_shadow_view = bgra_to_nv12.dummy_shadow.view;
        let dummy_qp_view = bgra_to_nv12.dummy_qp.view;
        let dummy_tex_view = bgra_to_nv12.dummy_src_tex.view;

        let shadow_view = if direct_sampled_pixels.is_none() {
            self.shadows
                .get(&surface_id)
                .context(
                    loc!(),
                    "Surface VRAM shadow must exist before bgra_to_nv12 test.",
                )?
                .r32ui_view
        } else {
            dummy_shadow_view
        };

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
            && {
                // SAFETY: `self.ctx.physical_device` belongs to `self.ctx.instance`.
                unsafe {
                    self.ctx
                        .instance
                        .get_physical_device_image_format_properties(
                            self.ctx.physical_device,
                            vk::Format::G8_B8R8_2PLANE_420_UNORM,
                            vk::ImageType::TYPE_2D,
                            vk::ImageTiling::OPTIMAL,
                            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
                            vk::ImageCreateFlags::MUTABLE_FORMAT
                                | vk::ImageCreateFlags::EXTENDED_USAGE,
                        )
                        .is_ok()
                }
            };

        let mut cleanup_imgs: Vec<(vk::Image, vk::DeviceMemory)> = Vec::new();
        let mut cleanup_views: Vec<vk::ImageView> = Vec::new();
        let mut cleanup_bufs: Vec<HostMappedBuffer> = Vec::new();
        let mut dp = vk::DescriptorPool::null();

        let create_opt_image = |ctx: &VulkanComputeContext,
                                format: vk::Format,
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
            // SAFETY: `ctx.device` is live.
            let img = unsafe { ctx.device.create_image(&ci, None) }
                .context(loc!(), "Failed to create test image.")?;
            // SAFETY: `img` belongs to `ctx.device`.
            let reqs = unsafe { ctx.device.get_image_memory_requirements(img) };
            let Some(mem_idx) =
                find_device_local_memory_type(reqs.memory_type_bits, ctx.memory_types())
            else {
                // SAFETY: destroys unbound `img`.
                unsafe { ctx.device.destroy_image(img, None) };
                bail!("No memory type for test image.");
            };
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_idx);
            // SAFETY: `mem_idx` satisfies `reqs`.
            let mem = match unsafe { ctx.device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(err) => {
                    // SAFETY: destroys unbound `img`.
                    unsafe { ctx.device.destroy_image(img, None) };
                    return Err(anyhow!("Failed to allocate test image memory: {err}"));
                },
            };
            // SAFETY: `mem` satisfies `reqs`.
            if let Err(err) = unsafe { ctx.device.bind_image_memory(img, mem, 0) } {
                // SAFETY: destroys `img` and `mem` on bind failure.
                unsafe {
                    ctx.device.destroy_image(img, None);
                    ctx.device.free_memory(mem, None);
                }
                return Err(anyhow!("Failed to bind test image memory: {err}"));
            }
            Ok((img, mem))
        };

        let run_res: Result<BgraToNv12TestResult> = (|| {
            let color_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };

            // Optional direct-sampled source texture (`F11`).
            let (src_tex_view, direct_src_img_h, direct_flags) =
                if let Some((pixels, img_w, img_h, vk_format, y_invert, dither_10bit)) =
                    direct_sampled_pixels
                {
                    assert_eq!(pixels.len(), (img_w as usize) * (img_h as usize) * 4);
                    let mut upload = HostMappedBuffer::new(
                        &self.ctx,
                        pixels.len(),
                        vk::BufferUsageFlags::TRANSFER_SRC,
                    )?;
                    // SAFETY: `upload` is newly created and idle.
                    unsafe { upload.write_bytes(&self.ctx.device, pixels) }?;
                    let upload_handle = upload.buffer;
                    cleanup_bufs.push(upload);

                    let (tex_img, tex_mem) = create_opt_image(
                        &self.ctx,
                        vk_format,
                        img_w,
                        img_h,
                        vk::ImageCreateFlags::empty(),
                        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                    )?;
                    cleanup_imgs.push((tex_img, tex_mem));
                    let tex_vci = vk::ImageViewCreateInfo::default()
                        .image(tex_img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk_format)
                        .subresource_range(color_sub);
                    // SAFETY: `tex_img` is bound.
                    let tex_view = unsafe { self.ctx.device.create_image_view(&tex_vci, None) }
                        .context(loc!(), "Failed to create direct-sampled test image view.")?;
                    cleanup_views.push(tex_view);

                    let cmd = self.ctx.command_buffer;
                    let begin = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    let to_dst = [vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(tex_img)
                        .subresource_range(color_sub)];
                    let region = [vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: img_w,
                            height: img_h,
                            depth: 1,
                        })];
                    let to_gen = [vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(tex_img)
                        .subresource_range(color_sub)];
                    // SAFETY: `cmd` is idle and all handles are valid.
                    unsafe {
                        self.ctx
                            .device
                            .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                        self.ctx.device.begin_command_buffer(cmd, &begin)?;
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
                            upload_handle,
                            tex_img,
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
                            &to_gen,
                        );
                        self.ctx.device.end_command_buffer(cmd)?;
                    }
                    let mut no_acq = None;
                    self.submit_and_wait(cmd, &mut no_acq, None)?;

                    let mut df = BGRA_TO_NV12_FLAG_DIRECT_SAMPLED;
                    if y_invert {
                        df |= BGRA_TO_NV12_FLAG_Y_INVERT;
                    }
                    if dither_10bit {
                        df |= BGRA_TO_NV12_FLAG_DITHER_10BIT;
                    }
                    (tex_view, img_h, df)
                } else {
                    (dummy_tex_view, 0, 0)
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
                &self.ctx,
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
                coded_w,
                coded_h,
                nv12_flags,
                nv12_usage,
            )?;
            cleanup_imgs.push((nv12_img, nv12_mem));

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
                // SAFETY: `nv12_img` supports `MUTABLE_FORMAT | EXTENDED_USAGE | STORAGE`.
                let uvv = unsafe { self.ctx.device.create_image_view(&uv_ci, None) }
                    .context(loc!(), "Failed to create direct NV12 UV test view.")?;
                cleanup_views.push(uvv);
                (yv, uvv, None)
            } else {
                let (y_img, y_mem) = create_opt_image(
                    &self.ctx,
                    vk::Format::R8_UNORM,
                    coded_w,
                    coded_h,
                    vk::ImageCreateFlags::empty(),
                    vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
                )?;
                cleanup_imgs.push((y_img, y_mem));
                let (uv_img, uv_mem) = create_opt_image(
                    &self.ctx,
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
                    .subresource_range(color_sub);
                let uv_ci = vk::ImageViewCreateInfo::default()
                    .image(uv_img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8_UNORM)
                    .subresource_range(color_sub);
                // SAFETY: `y_img` is bound to device memory on `self.ctx.device`.
                let yv = unsafe { self.ctx.device.create_image_view(&y_ci, None) }
                    .context(loc!(), "Failed to create fallback Y test view.")?;
                cleanup_views.push(yv);
                // SAFETY: `uv_img` is bound to device memory on `self.ctx.device`.
                let uvv = unsafe { self.ctx.device.create_image_view(&uv_ci, None) }
                    .context(loc!(), "Failed to create fallback UV test view.")?;
                cleanup_views.push(uvv);
                (yv, uvv, Some((y_img, uv_img)))
            };

            // Optional `68.7.A` `R8_SINT` delta-QP map target.
            let qp_info_opt = if let Some((texel_w, texel_h, text_delta_qp)) = write_delta_qp {
                let map_w = coded_w.div_ceil(texel_w);
                let map_h = coded_h.div_ceil(texel_h);
                let (qp_img, qp_mem) = create_opt_image(
                    &self.ctx,
                    vk::Format::R8_SINT,
                    map_w,
                    map_h,
                    vk::ImageCreateFlags::empty(),
                    vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
                )?;
                cleanup_imgs.push((qp_img, qp_mem));
                let qp_vci = vk::ImageViewCreateInfo::default()
                    .image(qp_img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8_SINT)
                    .subresource_range(color_sub);
                // SAFETY: `qp_img` is bound.
                let qp_view = unsafe { self.ctx.device.create_image_view(&qp_vci, None) }
                    .context(loc!(), "Failed to create delta-QP test view.")?;
                cleanup_views.push(qp_view);
                let qp_bytes = (map_w as usize) * (map_h as usize);
                let qp_readback = HostMappedBuffer::new(
                    &self.ctx,
                    qp_bytes.max(16),
                    vk::BufferUsageFlags::TRANSFER_DST,
                )?;
                let qp_buf_idx = cleanup_bufs.len();
                cleanup_bufs.push(qp_readback);
                Some((
                    qp_img,
                    qp_view,
                    texel_w,
                    texel_h,
                    map_w,
                    map_h,
                    text_delta_qp,
                    qp_buf_idx,
                ))
            } else {
                None
            };

            let y_bytes = (coded_w as usize) * (coded_h as usize);
            let uv_bytes = (coded_w as usize) * ((coded_h / 2) as usize);
            let y_buf_idx = cleanup_bufs.len();
            cleanup_bufs.push(HostMappedBuffer::new(
                &self.ctx,
                y_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?);
            let uv_buf_idx = cleanup_bufs.len();
            cleanup_bufs.push(HostMappedBuffer::new(
                &self.ctx,
                uv_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?);

            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(4),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1),
            ];
            let dp_ci = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            // SAFETY: `self.ctx.device` is live.
            dp = unsafe { self.ctx.device.create_descriptor_pool(&dp_ci, None) }.context(
                loc!(),
                "Failed to create test bgra_to_nv12 descriptor pool.",
            )?;
            let layouts = [set_layout];
            let ds_alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(dp)
                .set_layouts(&layouts);
            // SAFETY: `dp` has capacity for 1 set.
            let ds = unsafe { self.ctx.device.allocate_descriptor_sets(&ds_alloc) }.context(
                loc!(),
                "Failed to allocate test bgra_to_nv12 descriptor set.",
            )?[0];

            let qp_view = qp_info_opt.map_or(dummy_qp_view, |(_, v, ..)| v);
            let src_info = [vk::DescriptorImageInfo::default()
                .image_view(shadow_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let y_info = [vk::DescriptorImageInfo::default()
                .image_view(y_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let uv_info = [vk::DescriptorImageInfo::default()
                .image_view(uv_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let qp_info = [vk::DescriptorImageInfo::default()
                .image_view(qp_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let tex_info = [vk::DescriptorImageInfo::default()
                .sampler(self.ctx.src_sampler)
                .image_view(src_tex_view)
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
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&qp_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&tex_info),
            ];
            // SAFETY: `ds` is unused and all views belong to `self.ctx.device`.
            unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

            let mut flags = direct_flags;
            if color_space == VideoColorSpace::Bt709Full {
                flags |= BGRA_TO_NV12_FLAG_FULL_RANGE;
            }
            if downscale_2x {
                flags |= BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
            }
            if sharp_yuv {
                flags |= BGRA_TO_NV12_FLAG_SHARP_YUV;
            }
            let (qp_texel_w, qp_texel_h, qp_map_w, qp_map_h, text_delta_qp) =
                if let Some((_, _, tw, th, mw, mh, dqp, _)) = qp_info_opt {
                    flags |= BGRA_TO_NV12_FLAG_WRITE_DELTA_QP;
                    (tw, th, mw, mh, dqp)
                } else {
                    (0, 0, 0, 0, 0)
                };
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
                src_img_h: direct_src_img_h,
                qp_texel_w,
                qp_texel_h,
                qp_map_w,
                qp_map_h,
                text_delta_qp,
            };

            let cmd = self.ctx.command_buffer;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` is idle.
            unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                self.ctx.device.begin_command_buffer(cmd, &begin)?;
            }

            let mut pre_barriers = Vec::with_capacity(3);
            if let Some((y_img, uv_img)) = staging_pair {
                for img in [y_img, uv_img] {
                    pre_barriers.push(
                        vk::ImageMemoryBarrier::default()
                            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(img)
                            .subresource_range(color_sub),
                    );
                }
            } else {
                pre_barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(nv12_img)
                        .subresource_range(color_sub),
                );
            }
            if let Some((qp_img, ..)) = qp_info_opt {
                pre_barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(qp_img)
                        .subresource_range(color_sub),
                );
            }

            let gx = (coded_w / 2).div_ceil(16);
            let gy = (coded_h / 2).div_ceil(16);
            // SAFETY: pipeline, descriptor set, and push constants match `bgra_to_nv12.comp`.
            unsafe {
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &pre_barriers,
                );
                self.ctx
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    &[ds],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push),
                );
                self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
            }

            if let Some((y_img, uv_img)) = staging_pair {
                let mut prep = vec![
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
                if let Some((qp_img, ..)) = qp_info_opt {
                    prep.push(
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(qp_img)
                            .subresource_range(color_sub),
                    );
                }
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
                // SAFETY: staging extents match NV12 planes.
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
                let mut to_read = vec![
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(nv12_img)
                        .subresource_range(color_sub),
                ];
                if let Some((qp_img, ..)) = qp_info_opt {
                    to_read.push(
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(qp_img)
                            .subresource_range(color_sub),
                    );
                }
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
            // SAFETY: staging buffers match plane extents.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    nv12_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    cleanup_bufs[y_buf_idx].buffer,
                    &y_copy,
                );
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    nv12_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    cleanup_bufs[uv_buf_idx].buffer,
                    &uv_copy,
                );
                if let Some((qp_img, _, _, _, mw, mh, _, qp_buf_idx)) = qp_info_opt {
                    let qp_copy = [vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: mw,
                            height: mh,
                            depth: 1,
                        })];
                    self.ctx.device.cmd_copy_image_to_buffer(
                        cmd,
                        qp_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        cleanup_bufs[qp_buf_idx].buffer,
                        &qp_copy,
                    );
                }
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
            }

            let t0 = Instant::now();
            let mut no_acq = None;
            self.submit_and_wait(cmd, &mut no_acq, None)?;
            let dispatch_elapsed = t0.elapsed();

            let mut y_plane = vec![0u8; y_bytes];
            let mut uv_plane = vec![0u8; uv_bytes];
            // SAFETY: GPU fence completed and host barrier flushed transfer writes.
            unsafe {
                cleanup_bufs[y_buf_idx].read_bytes(
                    &self.ctx.device,
                    &mut y_plane,
                    cleanup_bufs[y_buf_idx].is_cached,
                )?;
                cleanup_bufs[uv_buf_idx].read_bytes(
                    &self.ctx.device,
                    &mut uv_plane,
                    cleanup_bufs[uv_buf_idx].is_cached,
                )?;
            }
            let delta_qp_map = if let Some((_, _, _, _, mw, mh, _, qp_buf_idx)) = qp_info_opt {
                let mut raw = vec![0u8; (mw as usize) * (mh as usize)];
                // SAFETY: GPU fence completed and host barrier flushed transfer writes.
                unsafe {
                    cleanup_bufs[qp_buf_idx].read_bytes(
                        &self.ctx.device,
                        &mut raw,
                        cleanup_bufs[qp_buf_idx].is_cached,
                    )?;
                }
                Some(raw.into_iter().map(|b| b as i8).collect())
            } else {
                None
            };
            Ok(BgraToNv12TestResult {
                y_plane,
                uv_plane,
                delta_qp_map,
                used_direct_storage: can_direct_storage,
                dispatch_elapsed,
            })
        })();

        // SAFETY: `device_wait_idle` ensures all temporary test handles are idle.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            if !dp.is_null() {
                self.ctx.device.destroy_descriptor_pool(dp, None);
            }
            for view in cleanup_views {
                self.ctx.device.destroy_image_view(view, None);
            }
            for (img, mem) in cleanup_imgs {
                self.ctx.device.destroy_image(img, None);
                self.ctx.device.free_memory(mem, None);
            }
        }
        for buf in cleanup_bufs {
            buf.destroy(&self.ctx.device);
        }

        run_res
    }

    /// Runs `nv12_to_bgra.spv` live on the Vulkan device (Lavapipe in tests),
    /// returning tightly packed `RGBA8` (`width * height * 4` bytes).
    #[cfg(all(test, not(miri)))]
    pub(crate) fn run_nv12_to_bgra_for_test(
        &mut self,
        width: u32,
        height: u32,
        y_plane: &[u8],
        uv_plane: &[u8],
        nv12_color: Nv12ColorRepresentation,
        y_invert: bool,
    ) -> Result<Vec<u8>> {
        assert_eq!(width % 2, 0);
        assert_eq!(height % 2, 0);
        assert_eq!(y_plane.len(), (width as usize) * (height as usize));
        assert_eq!(uv_plane.len(), (width as usize) * ((height / 2) as usize));
        if self.poisoned {
            bail!("Vulkan compute engine is poisoned.");
        }

        let nv12_pipe = self
            .nv12_to_bgra
            .as_ref()
            .context(loc!(), "nv12_to_bgra compute pipeline unavailable.")?;
        let pipeline = nv12_pipe.pipeline;
        let pipeline_layout = nv12_pipe.pipeline_layout;

        let mut cleanup_imgs: Vec<(vk::Image, vk::DeviceMemory)> = Vec::new();
        let mut cleanup_views: Vec<vk::ImageView> = Vec::new();
        let mut cleanup_bufs: Vec<HostMappedBuffer> = Vec::new();

        let res: Result<Vec<u8>> = (|| {
            let color_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let mut y_up = HostMappedBuffer::new(
                &self.ctx,
                y_plane.len(),
                vk::BufferUsageFlags::TRANSFER_SRC,
            )?;
            let mut uv_up = HostMappedBuffer::new(
                &self.ctx,
                uv_plane.len(),
                vk::BufferUsageFlags::TRANSFER_SRC,
            )?;
            // SAFETY: newly allocated upload buffers are idle.
            unsafe {
                y_up.write_bytes(&self.ctx.device, y_plane)?;
                uv_up.write_bytes(&self.ctx.device, uv_plane)?;
            }
            let y_up_h = y_up.buffer;
            let uv_up_h = uv_up.buffer;
            cleanup_bufs.push(y_up);
            cleanup_bufs.push(uv_up);

            let out_bytes = (width as usize) * (height as usize) * 4;
            let out_buf_idx = cleanup_bufs.len();
            cleanup_bufs.push(HostMappedBuffer::new(
                &self.ctx,
                out_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?);

            let mut make_image = |fmt: vk::Format,
                                  w: u32,
                                  h: u32,
                                  usage: vk::ImageUsageFlags|
             -> Result<(vk::Image, vk::ImageView)> {
                let ci = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(fmt)
                    .extent(vk::Extent3D {
                        width: w,
                        height: h,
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
                let img = unsafe { self.ctx.device.create_image(&ci, None) }?;
                // SAFETY: `img` belongs to `self.ctx.device`.
                let reqs = unsafe { self.ctx.device.get_image_memory_requirements(img) };
                let mem_idx =
                    find_device_local_memory_type(reqs.memory_type_bits, self.ctx.memory_types())
                        .context(loc!(), "No memory type for NV12 test plane.")?;
                let ai = vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mem_idx);
                // SAFETY: `mem_idx` satisfies `reqs`.
                let mem = unsafe { self.ctx.device.allocate_memory(&ai, None) }?;
                cleanup_imgs.push((img, mem));
                // SAFETY: `mem` satisfies `reqs`.
                unsafe { self.ctx.device.bind_image_memory(img, mem, 0) }?;
                let vci = vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(fmt)
                    .subresource_range(color_sub);
                // SAFETY: `img` is bound.
                let view = unsafe { self.ctx.device.create_image_view(&vci, None) }?;
                cleanup_views.push(view);
                Ok((img, view))
            };

            let (y_img, y_view) = make_image(
                vk::Format::R8_UNORM,
                width,
                height,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            )?;
            let (uv_img, uv_view) = make_image(
                vk::Format::R8G8_UNORM,
                width / 2,
                height / 2,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            )?;
            let (scratch_image, scratch_view) = make_image(
                vk::Format::R8G8B8A8_UNORM,
                width,
                height,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
            )?;

            let y_info = [vk::DescriptorImageInfo::default()
                .sampler(self.ctx.src_sampler)
                .image_view(y_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let uv_info = [vk::DescriptorImageInfo::default()
                .sampler(self.ctx.src_sampler)
                .image_view(uv_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let dst_info = [vk::DescriptorImageInfo::default()
                .image_view(scratch_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.nv12_to_bgra_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&y_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.nv12_to_bgra_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&uv_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.nv12_to_bgra_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&dst_info),
            ];
            // SAFETY: `nv12_to_bgra_set` is idle and views belong to `self.ctx.device`.
            unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };

            let mut flags = 0u32;
            if nv12_color.coefficients == SurfaceColorCoefficients::Bt601 {
                flags |= NV12_TO_BGRA_FLAG_BT601;
            }
            if nv12_color.range == SurfaceColorRange::Full {
                flags |= NV12_TO_BGRA_FLAG_FULL_RANGE;
            }
            if y_invert {
                flags |= NV12_TO_BGRA_FLAG_Y_INVERT;
            }
            let pc = Nv12ToBgraPushConstants {
                width,
                height,
                flags,
                reserved: 0,
            };

            let cmd = self.ctx.command_buffer;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            let to_dst = [
                vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(y_img)
                    .subresource_range(color_sub),
                vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(uv_img)
                    .subresource_range(color_sub),
                vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(scratch_image)
                    .subresource_range(color_sub),
            ];
            let y_copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            let uv_copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: width / 2,
                    height: height / 2,
                    depth: 1,
                })];
            let to_shader = [
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(y_img)
                    .subresource_range(color_sub),
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(uv_img)
                    .subresource_range(color_sub),
            ];
            let to_read = [vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(scratch_image)
                .subresource_range(color_sub)];
            let host_barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            // SAFETY: `cmd` is idle and all bound handles stay live across fence wait.
            unsafe {
                self.ctx
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                self.ctx.device.begin_command_buffer(cmd, &begin)?;
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
                self.ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    y_up_h,
                    y_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &y_copy,
                );
                self.ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    uv_up_h,
                    uv_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &uv_copy,
                );
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_shader,
                );
                self.ctx
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    &[self.nv12_to_bgra_set],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                self.ctx
                    .device
                    .cmd_dispatch(cmd, width.div_ceil(16), height.div_ceil(16), 1);
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_read,
                );
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    scratch_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    cleanup_bufs[out_buf_idx].buffer,
                    &y_copy,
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
            }

            let mut no_acq = None;
            self.submit_and_wait(cmd, &mut no_acq, None)?;

            let mut out = vec![0u8; out_bytes];
            // SAFETY: GPU fence completed and host barrier flushed transfer writes.
            unsafe {
                cleanup_bufs[out_buf_idx].read_bytes(
                    &self.ctx.device,
                    &mut out,
                    cleanup_bufs[out_buf_idx].is_cached,
                )?;
            }
            Ok(out)
        })();

        // SAFETY: `device_wait_idle` ensures all temporary test handles are idle.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            for view in cleanup_views {
                self.ctx.device.destroy_image_view(view, None);
            }
            for (img, mem) in cleanup_imgs {
                self.ctx.device.destroy_image(img, None);
                self.ctx.device.free_memory(mem, None);
            }
        }
        for buf in cleanup_bufs {
            buf.destroy(&self.ctx.device);
        }

        res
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
        self.process_cpu_pixels_with_vk_format_and_hdr_for_test(
            surface_id,
            generation,
            width,
            height,
            pixels,
            vk_format,
            dither_10bit,
            HdrToneMapMode::Sdr,
            format,
            y_inverted,
            force_full,
            damage_rects,
            override_use_cached_copy,
            signal_acquire_semaphore_first,
            require_lossless,
            recycled_packed_buf,
        )
    }

    #[cfg(all(test, not(miri)))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_cpu_pixels_with_vk_format_and_hdr_for_test(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        width: u32,
        height: u32,
        pixels: &[u8],
        vk_format: vk::Format,
        dither_10bit: bool,
        hdr_mode: HdrToneMapMode,
        format: BufferFormat,
        y_inverted: bool,
        force_full: bool,
        damage_rects: Option<&[Rectangle<i32>]>,
        override_use_cached_copy: Option<bool>,
        signal_acquire_semaphore_first: bool,
        require_lossless: bool,
        recycled_packed_buf: &mut Vec<u8>,
    ) -> Result<VulkanFrameOutcome> {
        let bpp = if vk_format == vk::Format::R16G16B16A16_SFLOAT {
            8usize
        } else {
            4usize
        };
        assert_eq!(
            pixels.len(),
            (width as usize) * (height as usize) * bpp,
            "test pixel slice must match tightly packed width * height * {bpp}"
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
                hdr_mode,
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
        for (_, mut session) in self.video_sessions.drain() {
            session.destroy(&self.ctx);
        }
        for imported in self.import_cache.drain_all() {
            imported.destroy(&self.ctx.device);
        }
        for (_, shadow) in self.shadows.drain() {
            shadow.destroy(&self.ctx.device);
        }
        if let Some(scratch) = self.nv12_rgba_scratch.take() {
            scratch.destroy(&self.ctx.device);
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
        if let Some(mut pipe) = self.bgra_to_nv12.take() {
            pipe.destroy(&self.ctx.device);
        }
        if let Some(mut pipe) = self.nv12_to_bgra.take() {
            pipe.destroy(&self.ctx.device);
        }
    }
}

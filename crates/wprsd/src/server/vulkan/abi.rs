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

//! Shader ABI structs, layout assertions, dirty-quadrant staging planners,
//! branchless CPU scan reference, and bounded LRU import cache for the Vulkan
//! compute DMA-BUF readback pipeline.

use std::collections::HashMap;
use std::hash::Hash;
use std::mem;

use bytemuck::Pod;
use bytemuck::Zeroable;
use speshka::filtering;
use speshka::format::CopyRect;
use speshka::format::TileRect;
use static_assertions::const_assert_eq;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::BufferMetadata;

use crate::server::dmabuf::DmabufReadRect;
use crate::server::vulkan::gpu_hash::GpuTileHash;
use crate::server::vulkan::tile_cache_mirror::HostQuadMirror;
use crate::server::vulkan::tile_cache_mirror::MirrorQuadKey;

/// Quadrant width in pixels, matching `speshka::format::SUBTILE_W`.
pub const QUAD_W: u32 = speshka::format::SUBTILE_W as u32;

/// Quadrant height in pixels, matching `speshka::format::SUBTILE_H`.
pub const QUAD_H: u32 = speshka::format::SUBTILE_H as u32;

const_assert_eq!(QUAD_W, 128);
const_assert_eq!(QUAD_H, 128);

/// Per-entry byte alignment inside the compacted staging buffer (32-byte
/// aligned for AVX2 `vmovntdqa` streaming loads).
pub const STAGING_ENTRY_ALIGN: u32 = 32;

/// Maximum number of clamped damage rectangles passed to `diff_and_scan.comp`.
pub const MAX_DAMAGE_RECTS: usize = 64;

/// Maximum number of cached DMA-BUF `VkImage` imports retained concurrently.
pub const MAX_IMPORT_CACHE_ENTRIES: usize = 128;

/// Minimum surface width and height (in pixels) required to enable Vulkan
/// compute coarse motion estimation (`1/8`-scale luma pyramid `>= 32x32`).
pub const ME_MIN_DIM: u32 = 256;

/// Maximum number of interior 2D block-matching probes dispatched by
/// `coarse_me_vote.comp` and read by `me_refine_and_plan.comp`.
pub const MAX_ME_PROBES: u32 = 32;

/// Push-constant flag: byte 3 is a meaningful alpha channel (`Argb8888`).
pub const DIFF_FLAG_HAS_ALPHA: u32 = 1 << 0;

/// Push-constant flag: bypass shadow diff and mark the entire frame dirty.
pub const DIFF_FLAG_FORCE_FULL: u32 = 1 << 1;

/// Push-constant flag: source DMA-BUF image is Y-inverted.
pub const DIFF_FLAG_Y_INVERT: u32 = 1 << 2;

/// Push-constant flag: source DMA-BUF image is 10-bit RGB; apply deterministic
/// spatial Interleaved Gradient Noise dithering during 10-bit -> 8-bit packing.
pub const DIFF_FLAG_DITHER_10BIT: u32 = 1 << 3;

/// Push-constant flag: compute keyed 128-bit Chaskey-12 hashes and probe the
/// `320 KiB` VRAM `ServerTileCache` mirror for dirty non-solid full/heavy quads.
pub const DIFF_FLAG_CACHE_MIRROR_ENABLED: u32 = 1 << 4;

/// Push-constant flag: require `CACHE_QUALITY_LOSSLESS` (`>= 1`) when probing
/// the VRAM tile-cache mirror (rejecting lossy-only cached quadrants).
pub const DIFF_FLAG_CACHE_REQUIRE_LOSSLESS: u32 = 1 << 5;

/// `DirtyQuadMeta::flags` bit: every pixel in the quadrant matches `solid_px`
/// (and zero staging bytes were emitted for this quadrant).
pub const META_FLAG_IS_SOLID: u32 = 1 << 0;

/// `DirtyQuadMeta::flags` bit: every pixel in the quadrant has alpha `0xFF`.
pub const META_FLAG_ALL_OPAQUE: u32 = 1 << 1;

/// `DirtyQuadMeta::flags` bit: the quadrant hit the VRAM `ServerTileCache`
/// mirror (zero staging bytes emitted; host hydrates pixels from its mirror or
/// falls back to `readback_shadow_rects` on an eviction race).
pub const META_FLAG_CACHE_HIT: u32 = 1 << 2;

/// `DirtyQuadMeta::flags` bit: `hash0..hash3` carry the keyed 128-bit GPU hash
/// of the full `quad_w x quad_h` quadrant.
pub const META_FLAG_HASH_VALID: u32 = 1 << 3;

/// Push-constant `src_color_mode`: standard 8-bit/10-bit SDR passthrough.
pub const DIFF_COLOR_MODE_SDR: u32 = 0;

/// Push-constant `src_color_mode`: SMPTE ST 2084 PQ BT.2020 -> 8-bit sRGB
/// tone-mapping (`CM5`).
pub const DIFF_COLOR_MODE_PQ_BT2020: u32 = 1;

/// Push-constant `src_color_mode`: linear scRGB (`1.0 = 80 cd/m²`) -> 8-bit
/// sRGB tone-mapping (`CM5`).
pub const DIFF_COLOR_MODE_LINEAR_SCRGB: u32 = 2;

/// Push constants for `diff_and_scan.comp` (`std430` / Vulkan push constant block).
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct DiffScanPushConstants {
    pub width: u32,
    pub height: u32,
    pub quad_cols: u32,
    pub quad_rows: u32,
    pub flags: u32,
    pub damage_rect_count: u32,
    pub max_dirty_quads: u32,
    pub staging_capacity_bytes: u32,
    pub hash_key0: u32,
    pub hash_key1: u32,
    pub hash_key2: u32,
    pub hash_key3: u32,
    pub src_color_mode: u32,
    pub sdr_white_nits_bits: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

const_assert_eq!(mem::size_of::<DiffScanPushConstants>(), 64);
const_assert_eq!(mem::align_of::<DiffScanPushConstants>(), 4);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, width), 0);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, height), 4);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, quad_cols), 8);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, quad_rows), 12);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, flags), 16);
const_assert_eq!(
    mem::offset_of!(DiffScanPushConstants, damage_rect_count),
    20
);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, max_dirty_quads), 24);
const_assert_eq!(
    mem::offset_of!(DiffScanPushConstants, staging_capacity_bytes),
    28
);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, hash_key0), 32);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, hash_key1), 36);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, hash_key2), 40);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, hash_key3), 44);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, src_color_mode), 48);
const_assert_eq!(
    mem::offset_of!(DiffScanPushConstants, sdr_white_nits_bits),
    52
);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, reserved0), 56);
const_assert_eq!(mem::offset_of!(DiffScanPushConstants, reserved1), 60);

/// Push constants for `pack_dirty_tiles.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct PackPushConstants {
    pub flags: u32,
    pub max_dirty_quads: u32,
    pub staging_word_cap: u32,
    pub reserved: u32,
}

const_assert_eq!(mem::size_of::<PackPushConstants>(), 16);
const_assert_eq!(mem::align_of::<PackPushConstants>(), 4);
const_assert_eq!(mem::offset_of!(PackPushConstants, flags), 0);
const_assert_eq!(mem::offset_of!(PackPushConstants, max_dirty_quads), 4);
const_assert_eq!(mem::offset_of!(PackPushConstants, staging_word_cap), 8);
const_assert_eq!(mem::offset_of!(PackPushConstants, reserved), 12);

/// Push constants for `downsample_luma8.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct DownsampleLumaPushConstants {
    pub width: u32,
    pub height: u32,
    pub luma_w: u32,
    pub luma_h: u32,
    pub luma_stride_words: u32,
    pub flags: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}

const_assert_eq!(mem::size_of::<DownsampleLumaPushConstants>(), 32);
const_assert_eq!(mem::align_of::<DownsampleLumaPushConstants>(), 4);
const_assert_eq!(mem::offset_of!(DownsampleLumaPushConstants, width), 0);
const_assert_eq!(mem::offset_of!(DownsampleLumaPushConstants, height), 4);
const_assert_eq!(mem::offset_of!(DownsampleLumaPushConstants, luma_w), 8);
const_assert_eq!(mem::offset_of!(DownsampleLumaPushConstants, luma_h), 12);
const_assert_eq!(
    mem::offset_of!(DownsampleLumaPushConstants, luma_stride_words),
    16
);
const_assert_eq!(mem::offset_of!(DownsampleLumaPushConstants, flags), 20);

/// Push constants for `coarse_me_vote.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct CoarseMePushConstants {
    pub luma_w: u32,
    pub luma_h: u32,
    pub luma_stride_words: u32,
    pub probe_w: u32,
    pub probe_h: u32,
    pub search_r: u32,
    pub probe_cols: u32,
    pub probe_rows: u32,
    pub min_changed_blocks: u32,
    pub reserved0: u32,
    pub reserved1: u32,
    pub reserved2: u32,
}

const_assert_eq!(mem::size_of::<CoarseMePushConstants>(), 48);
const_assert_eq!(mem::align_of::<CoarseMePushConstants>(), 4);
const_assert_eq!(mem::offset_of!(CoarseMePushConstants, luma_w), 0);
const_assert_eq!(mem::offset_of!(CoarseMePushConstants, probe_w), 12);
const_assert_eq!(mem::offset_of!(CoarseMePushConstants, search_r), 20);
const_assert_eq!(
    mem::offset_of!(CoarseMePushConstants, min_changed_blocks),
    32
);

/// Push constants for `me_refine_and_plan.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct MeRefinePushConstants {
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub probe_count: u32,
    pub min_changed_blocks: u32,
    pub has_hint: u32,
    pub hint_dx: i32,
    pub hint_dy: i32,
}

const_assert_eq!(mem::size_of::<MeRefinePushConstants>(), 32);
const_assert_eq!(mem::align_of::<MeRefinePushConstants>(), 4);
const_assert_eq!(mem::offset_of!(MeRefinePushConstants, width), 0);
const_assert_eq!(mem::offset_of!(MeRefinePushConstants, probe_count), 12);
const_assert_eq!(mem::offset_of!(MeRefinePushConstants, has_hint), 20);
const_assert_eq!(mem::offset_of!(MeRefinePushConstants, hint_dx), 24);
const_assert_eq!(mem::offset_of!(MeRefinePushConstants, hint_dy), 28);

/// Push constants for `copy_rect_shift.comp` (`pass = 0` shadow -> scratch,
/// `pass = 1` scratch -> shadow).
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct CopyRectShiftPushConstants {
    pub pass: u32,
    pub reserved0: u32,
    pub reserved1: u32,
    pub reserved2: u32,
}

const_assert_eq!(mem::size_of::<CopyRectShiftPushConstants>(), 16);
const_assert_eq!(mem::align_of::<CopyRectShiftPushConstants>(), 4);
const_assert_eq!(mem::offset_of!(CopyRectShiftPushConstants, pass), 0);

/// `bgra_to_nv12.comp` flag: emit BT.709 full-range (`[0, 255]`) instead of
/// limited-range (`Y [16, 235]`, `UV [16, 240]`).
pub const BGRA_TO_NV12_FLAG_FULL_RANGE: u32 = 1 << 0;

/// `bgra_to_nv12.comp` flag: apply an in-VRAM 2x2 box downscale matching
/// `box_downscale_2x_bgra`.
pub const BGRA_TO_NV12_FLAG_DOWNSCALE_2X: u32 = 1 << 1;

/// `bgra_to_nv12.comp` flag: sample directly from `binding = 4` (`src_tex`)
/// instead of `binding = 0` (`src_img` VRAM shadow), skipping `diff_and_scan`.
pub const BGRA_TO_NV12_FLAG_DIRECT_SAMPLED: u32 = 1 << 2;

/// `bgra_to_nv12.comp` flag: source texture is Y-inverted (only used with
/// `BGRA_TO_NV12_FLAG_DIRECT_SAMPLED`).
pub const BGRA_TO_NV12_FLAG_Y_INVERT: u32 = 1 << 3;

/// `bgra_to_nv12.comp` flag: apply deterministic spatial Interleaved Gradient
/// Noise dithering when converting 10-bit RGB direct-sampled sources to 8-bit.
pub const BGRA_TO_NV12_FLAG_DITHER_10BIT: u32 = 1 << 4;

/// `bgra_to_nv12.comp` flag: emit an `r8i` text-edge delta-QP map to
/// `binding = 3` (`dst_delta_qp`) in the same pass with zero extra VRAM reads.
pub const BGRA_TO_NV12_FLAG_WRITE_DELTA_QP: u32 = 1 << 5;

/// `bgra_to_nv12.comp` flag: enable GPU linear-light sharp-YUV chroma and luma
/// refinement on high-contrast `2x2` blocks.
pub const BGRA_TO_NV12_FLAG_SHARP_YUV: u32 = 1 << 6;

/// Push constants for `bgra_to_nv12.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct BgraToNv12PushConstants {
    pub src_x: u32,
    pub src_y: u32,
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub coded_w: u32,
    pub coded_h: u32,
    pub flags: u32,
    pub src_img_h: u32,
    pub qp_texel_w: u32,
    pub qp_texel_h: u32,
    pub qp_map_w: u32,
    pub qp_map_h: u32,
    pub text_delta_qp: i32,
}

const_assert_eq!(mem::size_of::<BgraToNv12PushConstants>(), 60);
const_assert_eq!(mem::align_of::<BgraToNv12PushConstants>(), 4);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, src_x), 0);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, dst_w), 16);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, coded_w), 24);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, flags), 32);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, src_img_h), 36);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, qp_texel_w), 40);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, text_delta_qp), 56);

/// `nv12_to_bgra.comp` flag: input NV12 is full range (`[0, 255]`).
pub const NV12_TO_BGRA_FLAG_FULL_RANGE: u32 = 1 << 0;

/// `nv12_to_bgra.comp` flag: input NV12 uses BT.601 matrix coefficients instead
/// of BT.709.
pub const NV12_TO_BGRA_FLAG_BT601: u32 = 1 << 1;

/// `nv12_to_bgra.comp` flag: input NV12 planes are Y-inverted.
pub const NV12_TO_BGRA_FLAG_Y_INVERT: u32 = 1 << 2;

/// Push constants for `nv12_to_bgra.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct Nv12ToBgraPushConstants {
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub reserved: u32,
}

const_assert_eq!(mem::size_of::<Nv12ToBgraPushConstants>(), 16);
const_assert_eq!(mem::align_of::<Nv12ToBgraPushConstants>(), 4);
const_assert_eq!(mem::offset_of!(Nv12ToBgraPushConstants, width), 0);
const_assert_eq!(mem::offset_of!(Nv12ToBgraPushConstants, height), 4);
const_assert_eq!(mem::offset_of!(Nv12ToBgraPushConstants, flags), 8);
const_assert_eq!(mem::offset_of!(Nv12ToBgraPushConstants, reserved), 12);

/// Per-probe coarse block-matching vote emitted by `coarse_me_vote.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct ProbeVoteGpu {
    pub cdx: i32,
    pub cdy: i32,
    pub sad: u32,
    pub flags: u32,
}

const_assert_eq!(mem::size_of::<ProbeVoteGpu>(), 16);
const_assert_eq!(mem::align_of::<ProbeVoteGpu>(), 4);
const_assert_eq!(mem::offset_of!(ProbeVoteGpu, cdx), 0);
const_assert_eq!(mem::offset_of!(ProbeVoteGpu, cdy), 4);
const_assert_eq!(mem::offset_of!(ProbeVoteGpu, sad), 8);
const_assert_eq!(mem::offset_of!(ProbeVoteGpu, flags), 12);

/// Motion estimation result emitted by `me_refine_and_plan.comp` and consumed
/// by `copy_rect_shift.comp`, `diff_and_scan.comp`, and the host.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct MotionResultGpu {
    pub valid: u32,
    pub dx: i32,
    pub dy: i32,
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub w: u32,
    pub h: u32,
    pub match_ratio_x1000: u32,
    pub near_match_x1000: u32,
    pub coherent_motion: u32,
}

const_assert_eq!(mem::size_of::<MotionResultGpu>(), 48);
const_assert_eq!(mem::align_of::<MotionResultGpu>(), 4);
const_assert_eq!(mem::offset_of!(MotionResultGpu, valid), 0);
const_assert_eq!(mem::offset_of!(MotionResultGpu, dx), 4);
const_assert_eq!(mem::offset_of!(MotionResultGpu, dy), 8);
const_assert_eq!(mem::offset_of!(MotionResultGpu, src_x), 12);
const_assert_eq!(mem::offset_of!(MotionResultGpu, src_y), 16);
const_assert_eq!(mem::offset_of!(MotionResultGpu, dst_x), 20);
const_assert_eq!(mem::offset_of!(MotionResultGpu, dst_y), 24);
const_assert_eq!(mem::offset_of!(MotionResultGpu, w), 28);
const_assert_eq!(mem::offset_of!(MotionResultGpu, h), 32);
const_assert_eq!(mem::offset_of!(MotionResultGpu, match_ratio_x1000), 36);
const_assert_eq!(mem::offset_of!(MotionResultGpu, near_match_x1000), 40);
const_assert_eq!(mem::offset_of!(MotionResultGpu, coherent_motion), 44);

/// Shared GPU motion-estimation control block (`64` bytes): starts with a
/// `VkDispatchIndirectCommand` for `copy_rect_shift.comp`, followed by the
/// atomic changed-block counter and [`MotionResultGpu`].
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct MeControlBuffer {
    pub copy_dispatch_x: u32,
    pub copy_dispatch_y: u32,
    pub copy_dispatch_z: u32,
    pub changed_blocks: u32,
    pub motion: MotionResultGpu,
}

const_assert_eq!(mem::size_of::<MeControlBuffer>(), 64);
const_assert_eq!(mem::align_of::<MeControlBuffer>(), 4);
const_assert_eq!(mem::offset_of!(MeControlBuffer, copy_dispatch_x), 0);
const_assert_eq!(mem::offset_of!(MeControlBuffer, copy_dispatch_y), 4);
const_assert_eq!(mem::offset_of!(MeControlBuffer, copy_dispatch_z), 8);
const_assert_eq!(mem::offset_of!(MeControlBuffer, changed_blocks), 12);
const_assert_eq!(mem::offset_of!(MeControlBuffer, motion), 16);

impl MeControlBuffer {
    /// Initial state written via `vkCmdUpdateBuffer` before Pass 0a: 0
    /// indirect workgroups for `copy_rect_shift.comp`, 0 changed blocks, and
    /// invalid motion result.
    pub const INITIAL: Self = Self {
        copy_dispatch_x: 0,
        copy_dispatch_y: 1,
        copy_dispatch_z: 1,
        changed_blocks: 0,
        motion: MotionResultGpu {
            valid: 0,
            dx: 0,
            dy: 0,
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 0,
            h: 0,
            match_ratio_x1000: 0,
            near_match_x1000: 0,
            coherent_motion: 0,
        },
    };
}

/// GPU indirect dispatch header matching `VkDispatchIndirectCommand` in its
/// first 12 bytes followed by the atomically allocated staging byte count.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct IndirectDispatchHeader {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
    pub total_staging_bytes: u32,
}

const_assert_eq!(mem::size_of::<IndirectDispatchHeader>(), 16);
const_assert_eq!(mem::align_of::<IndirectDispatchHeader>(), 4);
const_assert_eq!(mem::offset_of!(IndirectDispatchHeader, group_count_x), 0);
const_assert_eq!(mem::offset_of!(IndirectDispatchHeader, group_count_y), 4);
const_assert_eq!(mem::offset_of!(IndirectDispatchHeader, group_count_z), 8);
const_assert_eq!(
    mem::offset_of!(IndirectDispatchHeader, total_staging_bytes),
    12
);

impl IndirectDispatchHeader {
    /// Initial header written before `diff_and_scan.comp`: 0 dirty workgroups,
    /// `Y = 1`, `Z = 1`, and 0 allocated staging bytes.
    pub const INITIAL: Self = Self {
        group_count_x: 0,
        group_count_y: 1,
        group_count_z: 1,
        total_staging_bytes: 0,
    };
}

/// Half-open pixel damage rectangle `[x0, x1) x [y0, y1)` passed to
/// `diff_and_scan.comp`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct DamageRectGpu {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

const_assert_eq!(mem::size_of::<DamageRectGpu>(), 16);
const_assert_eq!(mem::align_of::<DamageRectGpu>(), 4);
const_assert_eq!(mem::offset_of!(DamageRectGpu, x0), 0);
const_assert_eq!(mem::offset_of!(DamageRectGpu, y0), 4);
const_assert_eq!(mem::offset_of!(DamageRectGpu, x1), 8);
const_assert_eq!(mem::offset_of!(DamageRectGpu, y1), 12);

/// Per-dirty-quadrant descriptor written by `diff_and_scan.comp` and consumed
/// by `pack_dirty_tiles.comp` and the host readback loop (`64` bytes, zero
/// implicit padding).
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Pod, Zeroable)]
pub struct DirtyQuadMeta {
    pub quad_x: u32,
    pub quad_y: u32,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub staging_byte_offset: u32,
    pub staging_byte_len: u32,
    pub solid_px: u32,
    pub flags: u32,
    pub quad_w: u32,
    pub quad_h: u32,
    pub hash0: u32,
    pub hash1: u32,
    pub hash2: u32,
    pub hash3: u32,
}

const_assert_eq!(mem::size_of::<DirtyQuadMeta>(), 64);
const_assert_eq!(mem::align_of::<DirtyQuadMeta>(), 4);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, quad_x), 0);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, quad_y), 4);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, min_x), 8);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, min_y), 12);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, max_x), 16);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, max_y), 20);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, staging_byte_offset), 24);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, staging_byte_len), 28);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, solid_px), 32);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, flags), 36);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, quad_w), 40);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, quad_h), 44);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, hash0), 48);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, hash1), 52);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, hash2), 56);
const_assert_eq!(mem::offset_of!(DirtyQuadMeta, hash3), 60);

impl DirtyQuadMeta {
    /// Returns the canonical solid BGRA pixel when the entire quadrant is a
    /// uniform color.
    #[inline]
    pub const fn solid_pixel(&self) -> Option<[u8; 4]> {
        if (self.flags & META_FLAG_IS_SOLID) != 0 {
            Some(self.solid_px.to_le_bytes())
        } else {
            None
        }
    }

    /// Returns whether every pixel in the quadrant has alpha byte `0xFF`.
    #[inline]
    pub const fn all_opaque(&self) -> bool {
        (self.flags & META_FLAG_ALL_OPAQUE) != 0
    }

    /// Returns whether the quadrant hit the VRAM `ServerTileCache` mirror.
    #[inline]
    pub const fn is_cache_hit(&self) -> bool {
        (self.flags & META_FLAG_CACHE_HIT) != 0
    }

    /// Returns the keyed 128-bit GPU hash when `META_FLAG_HASH_VALID` is set.
    #[inline]
    pub const fn gpu_hash(&self) -> Option<GpuTileHash> {
        if (self.flags & META_FLAG_HASH_VALID) != 0 {
            Some(GpuTileHash::from_words([
                self.hash0, self.hash1, self.hash2, self.hash3,
            ]))
        } else {
            None
        }
    }
}

/// Validated host-side splice plan for a single dirty quadrant patch returned
/// by `diff_and_scan.comp` + `pack_dirty_tiles.comp`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct VulkanDirtyPatch {
    pub quad_x: u32,
    pub quad_y: u32,
    pub quad_w: u32,
    pub quad_h: u32,
    pub rect: DmabufReadRect,
    pub staging_offset: usize,
    pub staging_len: usize,
    pub solid_px: Option<[u8; 4]>,
    pub all_opaque: bool,
    pub gpu_hash: Option<GpuTileHash>,
    pub cache_hit: bool,
}

/// Host-side summary of GPU coarse motion estimation telemetry.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct VulkanMotionSummary {
    pub coherent_motion: bool,
    pub dx: i32,
    pub dy: i32,
    pub match_ratio_x1000: u32,
    pub near_match_x1000: u32,
}

/// Compacted dirty-frame payload transferred from the Vulkan readback worker to
/// the compositor thread.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct VulkanDirtyFrame {
    pub copy_rect: Option<CopyRect>,
    pub motion: VulkanMotionSummary,
    pub patches: Vec<VulkanDirtyPatch>,
    pub packed_pixels: Vec<u8>,
}

/// Computed `1/8`-scale luma pyramid and coarse block-matcher geometry for a
/// surface of size `width x height` (`>= 256x256`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct CoarseMeGridPlan {
    pub luma_w: u32,
    pub luma_h: u32,
    pub luma_stride_words: u32,
    pub luma_bytes: usize,
    pub probe_w: u32,
    pub probe_h: u32,
    pub search_r: u32,
    pub probe_cols: u32,
    pub probe_rows: u32,
    pub probe_count: u32,
    pub min_changed_blocks: u32,
}

/// Computes `1/8`-scale packed luma grid dimensions `(luma_w, luma_h,
/// luma_stride_words, luma_bytes)` for surfaces `>= 256x256`.
pub fn luma_grid_dims(width: u32, height: u32) -> Option<(u32, u32, u32, usize)> {
    if width < ME_MIN_DIM || height < ME_MIN_DIM {
        return None;
    }
    let luma_w = width / 8;
    let luma_h = height / 8;
    let luma_stride_words = luma_w.div_ceil(4);
    let luma_bytes = (luma_stride_words as usize)
        .checked_mul(luma_h as usize)?
        .checked_mul(4)?;
    Some((luma_w, luma_h, luma_stride_words, luma_bytes))
}

/// Plans the adaptive probe block size (`8x8` or `16x16` luma cells), 2D search
/// radius (up to `±16` cells = `±128 px`), and interior probe grid (`16` or
/// `32` probes) for `coarse_me_vote.comp`.
pub fn plan_coarse_me_grid(width: u32, height: u32) -> Option<CoarseMeGridPlan> {
    let (luma_w, luma_h, luma_stride_words, luma_bytes) = luma_grid_dims(width, height)?;
    let (probe_w, probe_h) = if luma_w >= 64 && luma_h >= 64 {
        (16u32, 16u32)
    } else {
        (8u32, 8u32)
    };
    let min_avail = (luma_w - probe_w).min(luma_h - probe_h);
    // Keep `search_r <= 16` (`halo <= 48x48`) while reserving interior margin so
    // probes spread cleanly across the frame even on 256x256 surfaces.
    let search_r = ((min_avail * 3) / 8).clamp(1, 16).min(min_avail / 2);
    let (probe_cols, probe_rows) = if width >= 1024 {
        (8u32, 4u32)
    } else {
        (4u32, 4u32)
    };
    let probe_count = probe_cols * probe_rows;
    assert!(probe_count <= MAX_ME_PROBES);
    let total_blocks = luma_w.saturating_mul(luma_h);
    let min_changed_blocks = (total_blocks / 32).max(32);

    Some(CoarseMeGridPlan {
        luma_w,
        luma_h,
        luma_stride_words,
        luma_bytes,
        probe_w,
        probe_h,
        search_r,
        probe_cols,
        probe_rows,
        probe_count,
        min_changed_blocks,
    })
}

/// Validates GPU-emitted [`MeControlBuffer`] motion output against `(width,
/// height)`, returning the verified [`CopyRect`] (when VRAM shadow shift ran)
/// and host-side [`VulkanMotionSummary`].
pub fn validate_motion_result(
    ctrl: &MeControlBuffer,
    width: u32,
    height: u32,
) -> Result<(Option<CopyRect>, VulkanMotionSummary)> {
    let m = ctrl.motion;
    let summary = VulkanMotionSummary {
        coherent_motion: m.coherent_motion != 0,
        dx: m.dx,
        dy: m.dy,
        match_ratio_x1000: m.match_ratio_x1000.min(1000),
        near_match_x1000: m.near_match_x1000.min(1000),
    };
    if m.valid == 0 {
        return Ok((None, summary));
    }
    let cr = CopyRect {
        src_x: m.src_x,
        src_y: m.src_y,
        dst_x: m.dst_x,
        dst_y: m.dst_y,
        w: m.w,
        h: m.h,
    };
    cr.validate_in_bounds(width, height).location(loc!())?;
    if cr.dx() != i64::from(m.dx) || cr.dy() != i64::from(m.dy) {
        bail!(
            "GPU MotionResultGpu displacement ({}, {}) disagrees with CopyRect {cr:?}.",
            m.dx,
            m.dy
        );
    }
    Ok((Some(cr), summary))
}

/// Returns the `(quad_cols, quad_rows)` dispatch grid for a `width x height`
/// surface (`128x128` quadrants).
#[inline]
pub const fn quad_grid_dims(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(QUAD_W), height.div_ceil(QUAD_H))
}

/// Rounds `bytes` up to the next [`STAGING_ENTRY_ALIGN`] boundary.
#[inline]
pub const fn align_staging_bytes(bytes: u32) -> Option<u32> {
    let mask = STAGING_ENTRY_ALIGN - 1;
    match bytes.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Computes the exact worst-case linear staging buffer capacity in bytes needed
/// when every `128x128` quadrant in a `width x height` frame is dirty and each
/// entry is aligned up to [`STAGING_ENTRY_ALIGN`].
pub fn max_staging_bytes_for_frame(width: u32, height: u32) -> Option<u32> {
    if width == 0 || height == 0 {
        return None;
    }
    let (quad_cols, quad_rows) = quad_grid_dims(width, height);
    let mut total: u64 = 0;
    for qy in 0..quad_rows {
        let qh = (height - qy * QUAD_H).min(QUAD_H);
        for qx in 0..quad_cols {
            let qw = (width - qx * QUAD_W).min(QUAD_W);
            let raw = u64::from(qw).checked_mul(u64::from(qh))?.checked_mul(4)?;
            let aligned = raw.checked_add(u64::from(STAGING_ENTRY_ALIGN - 1))?
                & !u64::from(STAGING_ENTRY_ALIGN - 1);
            total = total.checked_add(aligned)?;
        }
    }
    u32::try_from(total).ok()
}

/// Clamps Wayland buffer-space damage rectangles to `[0, width) x [0, height)`.
///
/// Returns `None` (meaning scan the entire frame) when `rects` is empty,
/// exceeds [`MAX_DAMAGE_RECTS`], or contains no positive-area intersection with
/// the frame bounds.
pub fn clamp_damage_rects_for_gpu(
    rects: &[Rectangle<i32>],
    width: u32,
    height: u32,
) -> Option<Vec<DamageRectGpu>> {
    if rects.is_empty() || rects.len() > MAX_DAMAGE_RECTS {
        return None;
    }
    let w_i32 = i32::try_from(width).ok()?;
    let h_i32 = i32::try_from(height).ok()?;
    let mut out = Vec::with_capacity(rects.len());
    for rect in rects {
        if rect.size.w <= 0 || rect.size.h <= 0 {
            continue;
        }
        let x0 = rect.loc.x.clamp(0, w_i32);
        let y0 = rect.loc.y.clamp(0, h_i32);
        let x1 = rect.loc.x.saturating_add(rect.size.w).clamp(0, w_i32);
        let y1 = rect.loc.y.saturating_add(rect.size.h).clamp(0, h_i32);
        if x1 > x0 && y1 > y0 {
            out.push(DamageRectGpu {
                x0: x0 as u32,
                y0: y0 as u32,
                x1: x1 as u32,
                y1: y1 as u32,
            });
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Validates a GPU-emitted [`DirtyQuadMeta`] against frame dimensions and the
/// available staging byte length, converting it into a [`VulkanDirtyPatch`].
pub fn validate_dirty_quad_meta(
    meta: &DirtyQuadMeta,
    width: u32,
    height: u32,
    staging_len: usize,
) -> Result<VulkanDirtyPatch> {
    let (quad_cols, quad_rows) = quad_grid_dims(width, height);
    if meta.quad_x >= quad_cols || meta.quad_y >= quad_rows {
        bail!(
            "DirtyQuadMeta quadrant ({}, {}) out of grid bounds ({quad_cols}x{quad_rows}).",
            meta.quad_x,
            meta.quad_y
        );
    }
    let qx0 = meta.quad_x * QUAD_W;
    let qy0 = meta.quad_y * QUAD_H;
    let expected_qw = (width - qx0).min(QUAD_W);
    let expected_qh = (height - qy0).min(QUAD_H);
    if meta.quad_w != expected_qw || meta.quad_h != expected_qh {
        bail!(
            "DirtyQuadMeta quadrant size {}x{} does not match expected {expected_qw}x{expected_qh}.",
            meta.quad_w,
            meta.quad_h
        );
    }
    if meta.min_x > meta.max_x
        || meta.min_y > meta.max_y
        || meta.max_x >= meta.quad_w
        || meta.max_y >= meta.quad_h
    {
        bail!(
            "DirtyQuadMeta bbox ({}, {})..=({}, {}) invalid for quadrant {}x{}.",
            meta.min_x,
            meta.min_y,
            meta.max_x,
            meta.max_y,
            meta.quad_w,
            meta.quad_h
        );
    }
    let crop_w = meta.max_x - meta.min_x + 1;
    let crop_h = meta.max_y - meta.min_y + 1;
    let solid_px = meta.solid_pixel();
    let cache_hit = meta.is_cache_hit();
    let gpu_hash = meta.gpu_hash();
    if cache_hit && solid_px.is_some() {
        bail!("DirtyQuadMeta cannot mark both META_FLAG_IS_SOLID and META_FLAG_CACHE_HIT.");
    }
    if cache_hit {
        let Some(hash) = gpu_hash else {
            bail!("Cache-hit DirtyQuadMeta must set META_FLAG_HASH_VALID.");
        };
        if !hash.has_gpu_domain_bit() {
            bail!("Cache-hit DirtyQuadMeta hash is missing GPU_HASH_DOMAIN_BIT.");
        }
        if meta.min_x != 0 || meta.min_y != 0 || crop_w != meta.quad_w || crop_h != meta.quad_h {
            bail!(
                "Cache-hit DirtyQuadMeta must span full quadrant {}x{} (got ({},{})..=({},{})).",
                meta.quad_w,
                meta.quad_h,
                meta.min_x,
                meta.min_y,
                meta.max_x,
                meta.max_y
            );
        }
    } else if let Some(hash) = gpu_hash
        && !hash.has_gpu_domain_bit()
    {
        bail!("DirtyQuadMeta hash is missing GPU_HASH_DOMAIN_BIT.");
    }
    let zero_staging = solid_px.is_some() || cache_hit;
    let expected_byte_len = if zero_staging {
        0
    } else {
        crop_w
            .checked_mul(crop_h)
            .and_then(|px| px.checked_mul(4))
            .context(loc!(), "DirtyQuadMeta byte length overflow.")?
    };
    if meta.staging_byte_len != expected_byte_len {
        bail!(
            "DirtyQuadMeta staging_byte_len {} != expected {expected_byte_len}.",
            meta.staging_byte_len
        );
    }
    if !meta.staging_byte_offset.is_multiple_of(4) {
        bail!(
            "DirtyQuadMeta staging_byte_offset {} is not 4-byte aligned.",
            meta.staging_byte_offset
        );
    }
    let staging_offset = meta.staging_byte_offset as usize;
    let staging_byte_len = meta.staging_byte_len as usize;
    if zero_staging && staging_offset != 0 {
        bail!("Zero-staging DirtyQuadMeta must have staging_byte_offset 0 (got {staging_offset}).");
    }
    let staging_end = staging_offset
        .checked_add(staging_byte_len)
        .context(loc!(), "DirtyQuadMeta staging range overflow.")?;
    if staging_end > staging_len {
        bail!(
            "DirtyQuadMeta staging range {staging_offset}..{staging_end} exceeds staging len {staging_len}."
        );
    }
    let global_x = i32::try_from(qx0 + meta.min_x).context(loc!(), "Global X exceeds i32.")?;
    let global_y = i32::try_from(qy0 + meta.min_y).context(loc!(), "Global Y exceeds i32.")?;
    let rect_w = i32::try_from(crop_w).context(loc!(), "Crop width exceeds i32.")?;
    let rect_h = i32::try_from(crop_h).context(loc!(), "Crop height exceeds i32.")?;

    Ok(VulkanDirtyPatch {
        quad_x: meta.quad_x,
        quad_y: meta.quad_y,
        quad_w: meta.quad_w,
        quad_h: meta.quad_h,
        rect: DmabufReadRect {
            x: global_x,
            y: global_y,
            w: rect_w,
            h: rect_h,
        },
        staging_offset,
        staging_len: staging_byte_len,
        solid_px,
        all_opaque: meta.all_opaque(),
        gpu_hash,
        cache_hit,
    })
}

/// Validates and packs all GPU-emitted [`DirtyQuadMeta`] entries into a
/// deterministically ordered (`(quad_y, quad_x)`) list of [`VulkanDirtyPatch`]
/// entries.
pub fn plan_dirty_quad_patches(
    metas: &[DirtyQuadMeta],
    width: u32,
    height: u32,
    staging_len: usize,
) -> Result<Vec<VulkanDirtyPatch>> {
    let mut patches = Vec::with_capacity(metas.len());
    for meta in metas {
        patches.push(validate_dirty_quad_meta(meta, width, height, staging_len)?);
    }
    patches.sort_unstable_by_key(|p| (p.quad_y, p.quad_x));
    Ok(patches)
}

/// Converts GPU-validated [`VulkanDirtyPatch`] descriptors into pairwise-disjoint
/// [`TileRect`] entries for direct `speshka::filtering::prepare_shadow_refresh_frame`
/// ingestion without full-width `RowBand` expansion (`68.2.A`).
///
/// Mirrors `speshka`'s `CROP_MAX_AREA_PCT` (`45%`) on the CPU side, widening
/// heavy partial quadrants to full `quad_w x quad_h` (using already-synced
/// shadow pixels at zero extra PCIe readback cost) so they remain cacheable and
/// coalesce cleanly into `256x256` (or edge-clipped) tiles, while preserving
/// exact tight X/Y cropped bounds for small `<= 45%` dirty quadrants.
pub fn plan_speshka_tile_rects_from_vulkan_patches(
    patches: &[VulkanDirtyPatch],
    width: u32,
    height: u32,
) -> Vec<TileRect> {
    const CROP_MAX_AREA_PCT: u64 = 45;
    if patches.is_empty() || width == 0 || height == 0 {
        return Vec::new();
    }
    let tile_w = QUAD_W * 2;
    let tile_h = QUAD_H * 2;
    let mut groups: HashMap<(u32, u32), Vec<(&VulkanDirtyPatch, bool)>> =
        HashMap::with_capacity(patches.len());
    for patch in patches {
        let quad_area = u64::from(patch.quad_w) * u64::from(patch.quad_h);
        let crop_area = u64::from(patch.rect.w as u32) * u64::from(patch.rect.h as u32);
        let promote_full = crop_area * 100 > quad_area * CROP_MAX_AREA_PCT;
        groups
            .entry((patch.quad_x / 2, patch.quad_y / 2))
            .or_default()
            .push((patch, promote_full));
    }

    let mut out = Vec::with_capacity(patches.len());
    for ((tx, ty), group) in groups {
        let tx0 = tx * tile_w;
        let ty0 = ty * tile_h;
        let tw = (width - tx0).min(tile_w);
        let th = (height - ty0).min(tile_h);
        let expected_quads = (if tw > QUAD_W { 2 } else { 1 }) * (if th > QUAD_H { 2 } else { 1 });

        let can_coalesce =
            group.len() == expected_quads && group.iter().all(|(_, promote_full)| *promote_full);

        if can_coalesce {
            out.push(TileRect {
                x: tx0,
                y: ty0,
                w: tw,
                h: th,
            });
        } else {
            for (p, promote_full) in group {
                if promote_full {
                    out.push(TileRect {
                        x: p.quad_x * QUAD_W,
                        y: p.quad_y * QUAD_H,
                        w: p.quad_w,
                        h: p.quad_h,
                    });
                } else {
                    out.push(TileRect {
                        x: p.rect.x as u32,
                        y: p.rect.y as u32,
                        w: p.rect.w as u32,
                        h: p.rect.h as u32,
                    });
                }
            }
        }
    }
    out.sort_unstable_by_key(|r| (r.y, r.x));
    out
}

/// Splices a single validated [`VulkanDirtyPatch`] into tightly packed BGRA8/BGRX8
/// destination `dst_pixels`, returning the number of pixels written.
pub fn splice_vulkan_patch_into_buffer(
    dst_pixels: &mut [u8],
    metadata: BufferMetadata,
    patch: &VulkanDirtyPatch,
    packed_pixels: &[u8],
) -> Result<usize> {
    let rect = patch.rect;
    let end_x = rect
        .x
        .checked_add(rect.w)
        .context(loc!(), "Vulkan dirty patch x + w overflow.")?;
    let end_y = rect
        .y
        .checked_add(rect.h)
        .context(loc!(), "Vulkan dirty patch y + h overflow.")?;
    if rect.x < 0
        || rect.y < 0
        || rect.w <= 0
        || rect.h <= 0
        || end_x > metadata.width
        || end_y > metadata.height
    {
        bail!(
            "Vulkan dirty patch rect {rect:?} exceeds buffer bounds {}x{}.",
            metadata.width,
            metadata.height
        );
    }

    let dst_stride = metadata.stride as usize;
    let row_bytes = (rect.w as usize) * 4;
    let x_byte_offset = (rect.x as usize) * 4;

    if patch.cache_hit {
        bail!("Cache-hit Vulkan dirty patch requires HostQuadMirror hydration.");
    }
    if let Some(mut solid_px) = patch.solid_px {
        if patch.staging_len != 0 {
            bail!(
                "Solid Vulkan dirty patch must have staging_len 0 (got {}).",
                patch.staging_len
            );
        }
        if !metadata.format.has_alpha() {
            solid_px[3] = 0xFF;
        }
        for row in 0..(rect.h as usize) {
            let dst_start = ((rect.y as usize) + row) * dst_stride + x_byte_offset;
            let dst_row = &mut dst_pixels[dst_start..dst_start + row_bytes];
            for px in dst_row.as_chunks_mut::<4>().0 {
                *px = solid_px;
            }
        }
        return Ok((rect.w as usize) * (rect.h as usize));
    }

    let expected_len = rect
        .byte_len()
        .context(loc!(), "Vulkan dirty patch byte length overflow.")?;
    if patch.staging_len != expected_len {
        bail!(
            "Vulkan dirty patch staging_len {} != expected {expected_len}.",
            patch.staging_len
        );
    }
    let staging_end = patch
        .staging_offset
        .checked_add(patch.staging_len)
        .context(loc!(), "Vulkan dirty patch staging range overflow.")?;
    if staging_end > packed_pixels.len() {
        bail!(
            "Vulkan dirty patch range {}..{staging_end} exceeds packed staging len {}.",
            patch.staging_offset,
            packed_pixels.len()
        );
    }

    let patch_bytes = &packed_pixels[patch.staging_offset..staging_end];
    for row in 0..(rect.h as usize) {
        let src_start = row * row_bytes;
        let dst_start = ((rect.y as usize) + row) * dst_stride + x_byte_offset;
        dst_pixels[dst_start..dst_start + row_bytes]
            .copy_from_slice(&patch_bytes[src_start..src_start + row_bytes]);
    }
    Ok((rect.w as usize) * (rect.h as usize))
}

/// Builds a fresh tightly packed full-frame BGRA8/BGRX8 pixel buffer from a
/// full-coverage [`VulkanDirtyFrame`], failing loudly if `copy_rect` is set or
/// pixel coverage is incomplete.
pub fn build_pixels_from_vulkan_patches(
    metadata: BufferMetadata,
    frame: &VulkanDirtyFrame,
) -> Result<Vec<u8>> {
    if frame.copy_rect.is_some() {
        bail!("Full-frame Vulkan pixel reconstruction cannot carry an incremental CopyRect.");
    }
    let total_pixels = metadata.validate().location(loc!())?;
    let expected_stride = metadata
        .width
        .checked_mul(4)
        .context(loc!(), "Vulkan pixel buffer stride overflow.")?;
    if metadata.stride != expected_stride {
        bail!(
            "Vulkan pixel buffer requires tightly packed stride {} (got {}).",
            expected_stride,
            metadata.stride
        );
    }
    let expected_len = total_pixels
        .checked_mul(4)
        .context(loc!(), "Vulkan pixel buffer byte length overflow.")?;
    let mut pixels = vec![0u8; expected_len];
    let mut covered_pixels = 0usize;
    for patch in &frame.patches {
        let written =
            splice_vulkan_patch_into_buffer(&mut pixels, metadata, patch, &frame.packed_pixels)?;
        covered_pixels = covered_pixels
            .checked_add(written)
            .context(loc!(), "Vulkan full-frame pixel coverage overflow.")?;
    }
    if covered_pixels != total_pixels {
        bail!(
            "Full-frame Vulkan readback covered {covered_pixels} pixels (expected {total_pixels})."
        );
    }
    Ok(pixels)
}

/// Applies `frame.copy_rect` (when present) and splices all `frame.patches` in
/// place into an existing tightly packed BGRA8/BGRX8 buffer matching `metadata`.
pub fn apply_vulkan_frame_in_place(
    dst_pixels: &mut [u8],
    metadata: BufferMetadata,
    frame: &VulkanDirtyFrame,
) -> Result<()> {
    let total_pixels = metadata.validate().location(loc!())?;
    let expected_len = total_pixels
        .checked_mul(4)
        .context(loc!(), "Vulkan target buffer byte length overflow.")?;
    if dst_pixels.len() < expected_len {
        bail!(
            "Vulkan target buffer length {} < expected {expected_len}.",
            dst_pixels.len()
        );
    }
    if let Some(cr) = frame.copy_rect {
        cr.validate_in_bounds(metadata.width as u32, metadata.height as u32)
            .location(loc!())?;
        filtering::apply_copy_rects_in_place(
            &mut dst_pixels[..expected_len],
            metadata.stride as usize,
            &[cr],
        );
    }
    for patch in &frame.patches {
        splice_vulkan_patch_into_buffer(
            &mut dst_pixels[..expected_len],
            metadata,
            patch,
            &frame.packed_pixels,
        )?;
    }
    Ok(())
}

/// Copies a tightly packed `rect.w * rect.h * 4` BGRA pixel slice into
/// `dst_pixels` at `(rect.x, rect.y)` matching `metadata`.
pub fn splice_rect_pixels_into_buffer(
    dst_pixels: &mut [u8],
    metadata: BufferMetadata,
    rect: DmabufReadRect,
    src_pixels: &[u8],
) -> Result<usize> {
    let end_x = rect
        .x
        .checked_add(rect.w)
        .context(loc!(), "Rect splice x + w overflow.")?;
    let end_y = rect
        .y
        .checked_add(rect.h)
        .context(loc!(), "Rect splice y + h overflow.")?;
    if rect.x < 0
        || rect.y < 0
        || rect.w <= 0
        || rect.h <= 0
        || end_x > metadata.width
        || end_y > metadata.height
    {
        bail!(
            "Rect splice {rect:?} exceeds buffer bounds {}x{}.",
            metadata.width,
            metadata.height
        );
    }
    let expected_len = rect
        .byte_len()
        .context(loc!(), "Rect splice byte length overflow.")?;
    if src_pixels.len() != expected_len {
        bail!(
            "Rect splice pixel len {} != expected {expected_len}.",
            src_pixels.len()
        );
    }
    let dst_stride = metadata.stride as usize;
    let row_bytes = (rect.w as usize) * 4;
    let x_byte_offset = (rect.x as usize) * 4;
    for row in 0..(rect.h as usize) {
        let src_start = row * row_bytes;
        let dst_start = ((rect.y as usize) + row) * dst_stride + x_byte_offset;
        dst_pixels[dst_start..dst_start + row_bytes]
            .copy_from_slice(&src_pixels[src_start..src_start + row_bytes]);
    }
    Ok((rect.w as usize) * (rect.h as usize))
}

/// Extracts a tightly packed `quad_w * quad_h * 4` canonical BGRA pixel buffer
/// for `(quad_x, quad_y)` from `src_pixels` (forcing `0xFF` alpha for `Xrgb8888`).
pub fn extract_quad_pixels_from_buffer(
    src_pixels: &[u8],
    metadata: BufferMetadata,
    quad_x: u32,
    quad_y: u32,
    quad_w: u32,
    quad_h: u32,
) -> Result<Vec<u8>> {
    let x0 = (quad_x * QUAD_W) as usize;
    let y0 = (quad_y * QUAD_H) as usize;
    let qw = quad_w as usize;
    let qh = quad_h as usize;
    if x0 + qw > metadata.width as usize || y0 + qh > metadata.height as usize {
        bail!(
            "Extract quad ({quad_x},{quad_y}) {quad_w}x{quad_h} exceeds {}x{}.",
            metadata.width,
            metadata.height
        );
    }
    let stride = metadata.stride as usize;
    let row_bytes = qw * 4;
    let mut out = vec![0u8; row_bytes * qh];
    let force_opaque = !metadata.format.has_alpha();
    for row in 0..qh {
        let src_start = (y0 + row) * stride + x0 * 4;
        let dst_start = row * row_bytes;
        let dst_row = &mut out[dst_start..dst_start + row_bytes];
        dst_row.copy_from_slice(&src_pixels[src_start..src_start + row_bytes]);
        if force_opaque {
            for px in dst_row.as_chunks_mut::<4>().0 {
                px[3] = 0xFF;
            }
        }
    }
    Ok(out)
}

/// Applies `frame.copy_rect` and splices all patches in place into `dst_pixels`,
/// hydrating `META_FLAG_CACHE_HIT` patches directly from `host_cache` (`0 B`
/// PCIe readback).
///
/// Returns the list of any cache-hit rects missing from `host_cache` (an
/// in-flight eviction race) so the caller can recover only those quads via
/// `VulkanComputeEngine::readback_shadow_rects`.
pub fn apply_vulkan_frame_with_cache_in_place(
    dst_pixels: &mut [u8],
    metadata: BufferMetadata,
    frame: &VulkanDirtyFrame,
    host_cache: &mut HostQuadMirror,
) -> Result<Vec<DmabufReadRect>> {
    let total_pixels = metadata.validate().location(loc!())?;
    let expected_len = total_pixels
        .checked_mul(4)
        .context(loc!(), "Vulkan target buffer byte length overflow.")?;
    if dst_pixels.len() < expected_len {
        bail!(
            "Vulkan target buffer length {} < expected {expected_len}.",
            dst_pixels.len()
        );
    }
    let dst = &mut dst_pixels[..expected_len];
    if let Some(cr) = frame.copy_rect {
        cr.validate_in_bounds(metadata.width as u32, metadata.height as u32)
            .location(loc!())?;
        filtering::apply_copy_rects_in_place(dst, metadata.stride as usize, &[cr]);
    }
    let has_alpha = metadata.format.has_alpha();
    let mut missing_rects = Vec::new();
    for patch in &frame.patches {
        if patch.cache_hit {
            let hash = patch
                .gpu_hash
                .context(loc!(), "Cache-hit patch missing gpu_hash.")?;
            let key = MirrorQuadKey::new(hash, has_alpha, patch.quad_w, patch.quad_h);
            if let Some(cached) = host_cache.get(&key) {
                splice_rect_pixels_into_buffer(dst, metadata, patch.rect, cached)?;
            } else {
                missing_rects.push(patch.rect);
            }
        } else {
            splice_vulkan_patch_into_buffer(dst, metadata, patch, &frame.packed_pixels)?;
        }
    }
    Ok(missing_rects)
}

/// Builds a fresh tightly packed full-frame BGRA8/BGRX8 pixel buffer from a
/// full-coverage [`VulkanDirtyFrame`], hydrating `META_FLAG_CACHE_HIT` patches
/// from `host_cache`. Returns `Ok(None)` if any cache-hit quadrant was evicted
/// from `host_cache` mid-flight (signaling caller to read back VRAM shadow).
pub fn build_pixels_from_vulkan_patches_with_cache(
    metadata: BufferMetadata,
    frame: &VulkanDirtyFrame,
    host_cache: &mut HostQuadMirror,
) -> Result<Option<Vec<u8>>> {
    if frame.copy_rect.is_some() {
        bail!("Full-frame Vulkan pixel reconstruction cannot carry an incremental CopyRect.");
    }
    let total_pixels = metadata.validate().location(loc!())?;
    let expected_stride = metadata
        .width
        .checked_mul(4)
        .context(loc!(), "Vulkan pixel buffer stride overflow.")?;
    if metadata.stride != expected_stride {
        bail!(
            "Vulkan pixel buffer requires tightly packed stride {} (got {}).",
            expected_stride,
            metadata.stride
        );
    }
    let expected_len = total_pixels
        .checked_mul(4)
        .context(loc!(), "Vulkan pixel buffer byte length overflow.")?;
    let has_alpha = metadata.format.has_alpha();
    for patch in &frame.patches {
        if patch.cache_hit {
            let hash = patch
                .gpu_hash
                .context(loc!(), "Cache-hit patch missing gpu_hash.")?;
            let key = MirrorQuadKey::new(hash, has_alpha, patch.quad_w, patch.quad_h);
            if !host_cache.contains(&key) {
                return Ok(None);
            }
        }
    }
    let mut pixels = vec![0u8; expected_len];
    let mut covered_pixels = 0usize;
    for patch in &frame.patches {
        let written = if patch.cache_hit {
            let hash = patch
                .gpu_hash
                .expect("validated cache_hit patch has gpu_hash");
            let key = MirrorQuadKey::new(hash, has_alpha, patch.quad_w, patch.quad_h);
            let cached = host_cache
                .get(&key)
                .expect("checked host_cache.contains(&key) above");
            splice_rect_pixels_into_buffer(&mut pixels, metadata, patch.rect, cached)?
        } else {
            splice_vulkan_patch_into_buffer(&mut pixels, metadata, patch, &frame.packed_pixels)?
        };
        covered_pixels = covered_pixels
            .checked_add(written)
            .context(loc!(), "Vulkan full-frame pixel coverage overflow.")?;
    }
    if covered_pixels != total_pixels {
        bail!(
            "Full-frame Vulkan readback covered {covered_pixels} pixels (expected {total_pixels})."
        );
    }
    Ok(Some(pixels))
}

/// Returns whether `frame` carries complete full-frame pixel coverage (no
/// `copy_rect` and non-overlapping per-quadrant patches summing to `width * height`).
pub fn is_full_coverage_vulkan_frame(metadata: BufferMetadata, frame: &VulkanDirtyFrame) -> bool {
    if frame.copy_rect.is_some() {
        return false;
    }
    let Ok(total_pixels) = metadata.validate() else {
        return false;
    };
    let mut covered = 0usize;
    for patch in &frame.patches {
        if patch.rect.w <= 0 || patch.rect.h <= 0 {
            return false;
        }
        let Some(area) = (patch.rect.w as usize).checked_mul(patch.rect.h as usize) else {
            return false;
        };
        let Some(next) = covered.checked_add(area) else {
            return false;
        };
        covered = next;
    }
    covered == total_pixels
}

/// Matches Vulkan `VK_EXT_physical_device_drm` primary/render major/minor
/// numbers against a selected Linux DRM render node's `(target_major, target_minor)`.
#[inline]
pub const fn matches_drm_device(
    has_render: bool,
    render_major: i64,
    render_minor: i64,
    has_primary: bool,
    primary_major: i64,
    primary_minor: i64,
    target_major: i64,
    target_minor: i64,
) -> bool {
    (has_render && render_major == target_major && render_minor == target_minor)
        || (has_primary && primary_major == target_major && primary_minor == target_minor)
}

/// Exact CPU reference output matching `diff_and_scan.comp` for one quadrant.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct QuadScanReference {
    pub solid_px: Option<[u8; 4]>,
    pub all_opaque: bool,
}

/// Computes the exact bit-for-bit CPU reference (`solid_px` and `all_opaque`)
/// matching `diff_and_scan.comp`'s branchless `or_px == and_px` reduction for
/// quadrant `(quad_x, quad_y)` of a tightly packed BGRA8/BGRX8 framebuffer.
pub fn scan_quad_cpu_reference(
    pixels_bgra: &[u8],
    width: u32,
    height: u32,
    quad_x: u32,
    quad_y: u32,
    has_alpha: bool,
) -> QuadScanReference {
    let qx0 = quad_x * QUAD_W;
    let qy0 = quad_y * QUAD_H;
    let qw = (width - qx0).min(QUAD_W);
    let qh = (height - qy0).min(QUAD_H);
    assert!(qw > 0 && qh > 0, "quadrant must lie inside frame bounds");
    assert_eq!(
        pixels_bgra.len(),
        (width as usize) * (height as usize) * 4,
        "reference pixel slice must match tightly packed width * height * 4"
    );

    let mut or_px = 0u32;
    let mut and_px = 0xFFFF_FFFFu32;
    for dy in 0..qh {
        let gy = qy0 + dy;
        for dx in 0..qw {
            let gx = qx0 + dx;
            let off = ((gy as usize) * (width as usize) + (gx as usize)) * 4;
            let raw = u32::from_le_bytes([
                pixels_bgra[off],
                pixels_bgra[off + 1],
                pixels_bgra[off + 2],
                pixels_bgra[off + 3],
            ]);
            let canon = if has_alpha { raw } else { raw | 0xFF00_0000 };
            or_px |= canon;
            and_px &= canon;
        }
    }

    QuadScanReference {
        solid_px: (or_px == and_px).then(|| and_px.to_le_bytes()),
        all_opaque: (and_px >> 24) == 0xFF,
    }
}

/// Bounded LRU cache used to retain imported DMA-BUF `VkImage` resources keyed
/// by `wl_buffer` / `WeakDmabuf` identity while guaranteeing an upper bound on
/// live VRAM imports.
#[derive(Debug)]
pub struct ImageImportCache<K, V> {
    capacity: usize,
    clock: u64,
    entries: HashMap<K, (u64, V)>,
}

impl<K: Eq + Hash, V> ImageImportCache<K, V> {
    /// Creates an empty cache holding at most `capacity` live entries (`>= 1`).
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "ImageImportCache capacity must be positive");
        Self {
            capacity,
            clock: 0,
            entries: HashMap::with_capacity(capacity.min(MAX_IMPORT_CACHE_ENTRIES)),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self
            .clock
            .checked_add(1)
            .expect("ImageImportCache LRU clock overflowed u64");
        self.clock
    }

    /// Looks up `key`, refreshing its recency timestamp on hit.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let tick = self.next_tick();
        let (last_used, value) = self.entries.get_mut(key)?;
        *last_used = tick;
        Some(value)
    }

    /// Inserts `(key, value)` as the most-recently-used entry.
    ///
    /// Returns any replaced value for the same key or the evicted LRU entry
    /// when inserting into a full cache so the caller can destroy its GPU
    /// resources immediately.
    pub fn insert(&mut self, key: K, value: V) -> Option<V>
    where
        K: Clone,
    {
        let tick = self.next_tick();
        if let Some((_, prev)) = self.entries.insert(key.clone(), (tick, value)) {
            return Some(prev);
        }
        if self.entries.len() > self.capacity {
            let lru_key = self
                .entries
                .iter()
                .filter(|(k, _)| *k != &key)
                .min_by_key(|(_, (used, _))| *used)
                .map(|(k, _)| k.clone());
            if let Some(evict_key) = lru_key {
                return self.entries.remove(&evict_key).map(|(_, v)| v);
            }
        }
        None
    }

    /// Explicitly removes `key`, returning its cached value for GPU destruction.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.entries.remove(key).map(|(_, v)| v)
    }

    /// Retains entries for which `keep(key)` returns `true`, returning all
    /// evicted values so the caller can destroy their GPU handles.
    pub fn retain_and_collect_evicted(&mut self, mut keep: impl FnMut(&K) -> bool) -> Vec<V>
    where
        K: Clone,
    {
        let stale: Vec<K> = self.entries.keys().filter(|k| !keep(k)).cloned().collect();
        let mut evicted = Vec::with_capacity(stale.len());
        for k in stale {
            if let Some((_, v)) = self.entries.remove(&k) {
                evicted.push(v);
            }
        }
        evicted
    }

    /// Drains all cached entries for teardown.
    pub fn drain_all(&mut self) -> Vec<V> {
        self.entries.drain().map(|(_, (_, v))| v).collect()
    }
}

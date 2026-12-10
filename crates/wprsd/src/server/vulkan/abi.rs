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
//! deterministic CPU hash reference, and bounded LRU import cache for the
//! Vulkan compute DMA-BUF readback pipeline.

use std::collections::HashMap;
use std::hash::Hash;
use std::mem;

use bytemuck::Pod;
use bytemuck::Zeroable;
use static_assertions::const_assert_eq;
use wprs_proto::prelude::*;
use wprs_proto::serialization::geometry::Rectangle;

use crate::server::dmabuf::DmabufReadRect;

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

/// Push-constant flag: byte 3 is a meaningful alpha channel (`Argb8888`).
pub const DIFF_FLAG_HAS_ALPHA: u32 = 1 << 0;

/// Push-constant flag: bypass shadow diff and mark the entire frame dirty.
pub const DIFF_FLAG_FORCE_FULL: u32 = 1 << 1;

/// Push-constant flag: source DMA-BUF image is Y-inverted.
pub const DIFF_FLAG_Y_INVERT: u32 = 1 << 2;

/// `DirtyQuadMeta::flags` bit: every pixel in the quadrant matches `solid_px`.
pub const META_FLAG_IS_SOLID: u32 = 1 << 0;

/// `DirtyQuadMeta::flags` bit: every pixel in the quadrant has alpha `0xFF`.
pub const META_FLAG_ALL_OPAQUE: u32 = 1 << 1;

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
}

const_assert_eq!(mem::size_of::<DiffScanPushConstants>(), 32);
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

/// Push-constant flag for `bgra_to_nv12.comp`: use BT.709 full-range quantization
/// (`Y` in `[0, 255]`, `UV` in `[0, 255]`) instead of limited studio range.
pub const BGRA_TO_NV12_FLAG_FULL_RANGE: u32 = 1 << 0;

/// Push-constant flag for `bgra_to_nv12.comp`: 2x2 box-filter downscale source
/// BGRA pixels in VRAM before BT.709 conversion.
pub const BGRA_TO_NV12_FLAG_DOWNSCALE_2X: u32 = 1 << 1;

/// Push constants for `bgra_to_nv12.comp` (`36` bytes, tightly packed `u32`).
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
}

const_assert_eq!(mem::size_of::<BgraToNv12PushConstants>(), 36);
const_assert_eq!(mem::align_of::<BgraToNv12PushConstants>(), 4);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, src_x), 0);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, src_y), 4);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, src_w), 8);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, src_h), 12);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, dst_w), 16);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, dst_h), 20);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, coded_w), 24);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, coded_h), 28);
const_assert_eq!(mem::offset_of!(BgraToNv12PushConstants, flags), 32);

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

    /// Returns the deterministic 128-bit content hash in little-endian byte order.
    #[inline]
    pub const fn hash_bytes(&self) -> [u8; 16] {
        let h0 = self.hash0.to_le_bytes();
        let h1 = self.hash1.to_le_bytes();
        let h2 = self.hash2.to_le_bytes();
        let h3 = self.hash3.to_le_bytes();
        [
            h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3], h2[0], h2[1], h2[2], h2[3],
            h3[0], h3[1], h3[2], h3[3],
        ]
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
    pub hash: [u8; 16],
}

/// Compacted dirty-frame payload transferred from the Vulkan readback worker to
/// the compositor thread.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct VulkanDirtyFrame {
    pub patches: Vec<VulkanDirtyPatch>,
    pub packed_pixels: Vec<u8>,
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
    let expected_byte_len = crop_w
        .checked_mul(crop_h)
        .and_then(|px| px.checked_mul(4))
        .context(loc!(), "DirtyQuadMeta byte length overflow.")?;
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
        solid_px: meta.solid_pixel(),
        all_opaque: meta.all_opaque(),
        hash: meta.hash_bytes(),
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

#[inline]
const fn hash_mix_word(mut h: [u32; 4], w0: u32, w1: u32) -> [u32; 4] {
    h[0] ^= w0;
    h[1] ^= w1;
    h[0] = h[0].wrapping_add(h[1]).wrapping_mul(0x85EB_CA6B);
    h[0] = h[0].rotate_left(13);
    h[2] ^= h[0];
    h[2] = h[2].wrapping_add(h[3]).wrapping_mul(0xC2B2_AE35);
    h[2] = h[2].rotate_left(15);
    h[1] ^= h[2];
    h[3] = h[3].wrapping_add(h[0]) ^ h[1].rotate_left(7);
    h[3] = h[3].wrapping_mul(0x27D4_EB2F);
    h
}

#[inline]
const fn hash_combine(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let a = hash_mix_word(a, b[0] ^ 0x9E37_79B9, b[1] ^ 0x7F4A_7C15);
    hash_mix_word(a, b[2] ^ 0xF39C_C060, b[3] ^ 0x5CED_C834)
}

/// Exact CPU reference output matching `diff_and_scan.comp` for one quadrant.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct QuadScanReference {
    pub solid_px: Option<[u8; 4]>,
    pub all_opaque: bool,
    pub hash: [u8; 16],
}

/// Computes the exact bit-for-bit CPU reference (`solid_px`, `all_opaque`, and
/// deterministic 128-bit hash) matching `diff_and_scan.comp` for quadrant
/// `(quad_x, quad_y)` of a tightly packed BGRA8/BGRX8 framebuffer.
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

    let mut thread_hashes = [[0u32; 4]; 256];
    let mut all_opaque = true;
    let mut first_px: Option<u32> = None;
    let mut is_solid = true;

    for ly in 0..16u32 {
        for lx in 0..16u32 {
            let tid = (ly * 16 + lx) as usize;
            let mut h = [
                0x243F_6A88u32 ^ qw,
                0x85A3_08D3u32 ^ qh,
                0x1319_8A2Eu32 ^ (tid as u32),
                0x0370_7344u32 ^ u32::from(has_alpha),
            ];
            let mut dy = ly;
            while dy < qh {
                let gy = qy0 + dy;
                let mut dx = lx;
                while dx < qw {
                    let gx = qx0 + dx;
                    let off = ((gy as usize) * (width as usize) + (gx as usize)) * 4;
                    let raw = u32::from_le_bytes([
                        pixels_bgra[off],
                        pixels_bgra[off + 1],
                        pixels_bgra[off + 2],
                        pixels_bgra[off + 3],
                    ]);
                    let canon = if has_alpha { raw } else { raw | 0xFF00_0000 };
                    if (canon >> 24) != 0xFF {
                        all_opaque = false;
                    }
                    match first_px {
                        None => first_px = Some(canon),
                        Some(first) if first != canon => is_solid = false,
                        Some(_) => {},
                    }
                    h = hash_mix_word(h, canon, (dy << 16) | dx);
                    dx += 16;
                }
                dy += 16;
            }
            thread_hashes[tid] = h;
        }
    }

    let mut stride = 128usize;
    while stride > 0 {
        for tid in 0..stride {
            thread_hashes[tid] = hash_combine(thread_hashes[tid], thread_hashes[tid + stride]);
        }
        stride >>= 1;
    }

    let final_h = thread_hashes[0];
    let mut hash = [0u8; 16];
    hash[0..4].copy_from_slice(&final_h[0].to_le_bytes());
    hash[4..8].copy_from_slice(&final_h[1].to_le_bytes());
    hash[8..12].copy_from_slice(&final_h[2].to_le_bytes());
    hash[12..16].copy_from_slice(&final_h[3].to_le_bytes());

    QuadScanReference {
        solid_px: is_solid.then(|| first_px.expect("non-empty quadrant").to_le_bytes()),
        all_opaque,
        hash,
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

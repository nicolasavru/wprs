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

//! Per-surface AV1 video encoding (`SVT-AV1` low-delay RTC CBR), decoding
//! (`rav1d` pure-Rust / SIMD), BT.709 color conversion (`yuv`), scaling, and
//! subsurface-scoped video-mode classification / ABR control.

#[cfg(feature = "av1")]
pub mod rav1d_dec;
#[cfg(feature = "av1")]
pub mod svt_av1;
pub mod tracker;

#[cfg(test)]
mod tests;

use crate::buffer_pointer::BufferPointer;
use crate::serialization::VideoCodec;

/// Returns the video codecs supported by this build.
pub fn supported_video_codecs() -> Vec<VideoCodec> {
    #[cfg(feature = "av1")]
    {
        vec![VideoCodec::Av1]
    }
    #[cfg(not(feature = "av1"))]
    {
        Vec::new()
    }
}

/// Statistics collected while snapshotting a `wl_shm` BGRA frame into a
/// surface's native-resolution shadow buffer for active video encoding.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub struct VideoSnapshotStats {
    pub dirty_pixels: u64,
    pub has_translucent_alpha: bool,
}

#[inline]
fn row_has_translucent_alpha(row: &[u8]) -> bool {
    const ALPHA_MASK_2PX: u64 = 0xFF00_0000_FF00_0000;
    let (chunks, rem) = row.as_chunks::<8>();
    for &chunk in chunks {
        let pair = u64::from_le_bytes(chunk);
        if (pair & ALPHA_MASK_2PX) != ALPHA_MASK_2PX {
            return true;
        }
    }
    for px in rem.as_chunks::<4>().0 {
        if px[3] != 0xFF {
            return true;
        }
    }
    false
}

/// Copies a full `wl_shm` BGRA frame into `shadow` (preserving `shadow`'s
/// zeroed trailing stride padding invariant) and optionally checks whether any
/// pixel carries non-opaque alpha (`alpha != 0xFF`).
pub fn copy_full_and_check_opaque_bgra(
    src: &[u8],
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    check_alpha: bool,
) -> VideoSnapshotStats {
    let row_bytes = width * 4;
    assert!(
        stride >= row_bytes,
        "stride {stride} < row_bytes {row_bytes}"
    );
    assert!(src.len() >= height * stride, "src slice too short");
    assert!(shadow.len() >= height * stride, "shadow slice too short");

    let mut has_translucent_alpha = false;
    for y in 0..height {
        let off = y * stride;
        let src_row = &src[off..off + row_bytes];
        let dst_row = &mut shadow[off..off + stride];
        dst_row[..row_bytes].copy_from_slice(src_row);
        if stride > row_bytes {
            dst_row[row_bytes..].fill(0);
        }
        if check_alpha && !has_translucent_alpha && row_has_translucent_alpha(src_row) {
            has_translucent_alpha = true;
        }
    }
    VideoSnapshotStats {
        dirty_pixels: (width as u64).saturating_mul(height as u64),
        has_translucent_alpha,
    }
}

/// Diffs a `wl_shm` BGRA frame against `shadow`, updates `shadow` in place so
/// it remains bit-exact at native resolution, counts changed pixels, and
/// optionally checks whether any pixel in the frame is translucent.
pub fn copy_diff_and_check_opaque_bgra(
    src: &[u8],
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    check_alpha: bool,
) -> VideoSnapshotStats {
    let row_bytes = width * 4;
    assert!(
        stride >= row_bytes,
        "stride {stride} < row_bytes {row_bytes}"
    );
    assert!(src.len() >= height * stride, "src slice too short");
    assert!(shadow.len() >= height * stride, "shadow slice too short");

    let mut dirty_pixels = 0u64;
    let mut has_translucent_alpha = false;
    for y in 0..height {
        let off = y * stride;
        let src_row = &src[off..off + row_bytes];
        let dst_row = &mut shadow[off..off + row_bytes];
        if check_alpha && !has_translucent_alpha && row_has_translucent_alpha(src_row) {
            has_translucent_alpha = true;
        }
        if src_row == dst_row {
            continue;
        }
        let mut row_dirty = 0u64;
        for (sp, dp) in src_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks::<4>().0)
        {
            row_dirty += u64::from(sp != dp);
        }
        dst_row.copy_from_slice(src_row);
        dirty_pixels += row_dirty;
    }
    VideoSnapshotStats {
        dirty_pixels,
        has_translucent_alpha,
    }
}

/// Safely snapshots a shared-memory [`BufferPointer`] (`wl_shm`) into an owned
/// `shadow` buffer without forming a Rust `&[u8]` reference into shared memory,
/// preserving zeroed trailing row padding, counting changed pixels when
/// `same_metadata` is `true`, and checking alpha opacity when `check_alpha` is
/// `true`.
pub fn snapshot_video_buffer(
    data: BufferPointer<u8>,
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    same_metadata: bool,
    check_alpha: bool,
) -> VideoSnapshotStats {
    let row_bytes = width * 4;
    let total_bytes = height * stride;
    assert!(
        stride >= row_bytes,
        "stride {stride} < row_bytes {row_bytes}"
    );
    assert!(data.len() >= total_bytes, "BufferPointer too short");
    assert!(shadow.len() >= total_bytes, "shadow slice too short");

    if !same_metadata {
        let mut has_translucent_alpha = false;
        let mut remaining = data;
        for y in 0..height {
            let (row_stride_bp, next) = remaining.split_at(stride);
            remaining = next;
            let (row_bp, _) = row_stride_bp.split_at(row_bytes);
            let off = y * stride;
            let dst_row = &mut shadow[off..off + stride];
            row_bp.copy_to_nonoverlapping(&mut dst_row[..row_bytes]);
            if stride > row_bytes {
                dst_row[row_bytes..].fill(0);
            }
            if check_alpha
                && !has_translucent_alpha
                && row_has_translucent_alpha(&dst_row[..row_bytes])
            {
                has_translucent_alpha = true;
            }
        }
        return VideoSnapshotStats {
            dirty_pixels: (width as u64).saturating_mul(height as u64),
            has_translucent_alpha,
        };
    }

    let mut row_tmp = vec![0u8; row_bytes];
    let mut dirty_pixels = 0u64;
    let mut has_translucent_alpha = false;
    let mut remaining = data;
    for y in 0..height {
        let (row_stride_bp, next) = remaining.split_at(stride);
        remaining = next;
        let (row_bp, _) = row_stride_bp.split_at(row_bytes);
        row_bp.copy_to_nonoverlapping(&mut row_tmp);

        if check_alpha && !has_translucent_alpha && row_has_translucent_alpha(&row_tmp) {
            has_translucent_alpha = true;
        }
        let off = y * stride;
        let dst_row = &mut shadow[off..off + row_bytes];
        if row_tmp.as_slice() == dst_row {
            continue;
        }
        let mut row_dirty = 0u64;
        for (sp, dp) in row_tmp
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks::<4>().0)
        {
            row_dirty += u64::from(sp != dp);
        }
        dst_row.copy_from_slice(&row_tmp);
        dirty_pixels += row_dirty;
    }

    VideoSnapshotStats {
        dirty_pixels,
        has_translucent_alpha,
    }
}

/// Bit-exact 4-lane `u8` average `(p00 + p01 + p10 + p11 + 2) >> 2` with
/// alpha forced to `0xFF` (`BGRA` little-endian layout).
#[inline(always)]
fn box_avg4_bgra_u32(p00: u32, p01: u32, p10: u32, p11: u32) -> u32 {
    let hi = ((p00 >> 2) & 0x3F3F_3F3F)
        + ((p01 >> 2) & 0x3F3F_3F3F)
        + ((p10 >> 2) & 0x3F3F_3F3F)
        + ((p11 >> 2) & 0x3F3F_3F3F);
    let lo = (p00 & 0x0303_0303)
        + (p01 & 0x0303_0303)
        + (p10 & 0x0303_0303)
        + (p11 & 0x0303_0303)
        + 0x0202_0202;
    (hi + ((lo >> 2) & 0x0303_0303)) | 0xFF00_0000
}

/// Bit-exact 4-lane `u8` weighted blend `(3 * a + b + 2) >> 2`.
///
/// Identity: `ceil((a + floor((a + b) / 2)) / 2) == floor((3a + b + 2) / 4)`
/// holds for every `(a, b) in [0..=255]^2` without cross-byte carries.
#[inline(always)]
pub(crate) fn blend_3_1_u32(a: u32, b: u32) -> u32 {
    let mid = (a & b) + (((a ^ b) >> 1) & 0x7F7F_7F7F);
    (a | mid) - (((a ^ mid) >> 1) & 0x7F7F_7F7F)
}

/// 2x box-filter downscales an opaque BGRA image (`src_w >= 2, src_h >= 2`)
/// into tightly packed BGRA (`dst_stride = dst_w * 4`, alpha forced `0xFF`),
/// returning `(dst_w, dst_h) = (src_w / 2, src_h / 2)`.
pub fn box_downscale_2x_bgra(
    src: &[u8],
    src_stride: usize,
    src_w: u32,
    src_h: u32,
    dst: &mut Vec<u8>,
) -> (u32, u32) {
    assert!(
        src_w >= 2 && src_h >= 2,
        "source too small for 2x downscale"
    );
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    let src_row_bytes = (src_w as usize) * 4;
    assert!(
        src_stride >= src_row_bytes,
        "src_stride {src_stride} < src_row_bytes {src_row_bytes}"
    );
    assert!(
        src.len() >= (src_h as usize - 1) * src_stride + src_row_bytes,
        "src slice too short"
    );

    let dst_w_us = dst_w as usize;
    let dst_h_us = dst_h as usize;
    let dst_row_bytes = dst_w_us * 4;
    dst.resize(dst_h_us * dst_row_bytes, 0);

    for dy in 0..dst_h_us {
        let sy = dy * 2;
        let row0 = &src[sy * src_stride..sy * src_stride + dst_w_us * 8];
        let row1 = &src[(sy + 1) * src_stride..(sy + 1) * src_stride + dst_w_us * 8];
        let out_row = &mut dst[dy * dst_row_bytes..(dy + 1) * dst_row_bytes];

        for ((p0, p1), out) in row0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(row1.as_chunks::<8>().0)
            .zip(out_row.as_chunks_mut::<4>().0)
        {
            let p00 = u32::from_le_bytes([p0[0], p0[1], p0[2], p0[3]]);
            let p01 = u32::from_le_bytes([p0[4], p0[5], p0[6], p0[7]]);
            let p10 = u32::from_le_bytes([p1[0], p1[1], p1[2], p1[3]]);
            let p11 = u32::from_le_bytes([p1[4], p1[5], p1[6], p1[7]]);
            *out = box_avg4_bgra_u32(p00, p01, p10, p11).to_le_bytes();
        }
    }

    (dst_w, dst_h)
}

#[inline]
fn expand_horiz_2x_row(src_row: &[u8], dst_row: &mut [u8], src_w: usize) {
    assert_eq!(src_row.len(), src_w * 4);
    assert_eq!(dst_row.len(), src_w * 8);

    let load_opaque = |slice: &[u8], px_idx: usize| -> u32 {
        let o = px_idx * 4;
        u32::from_le_bytes([slice[o], slice[o + 1], slice[o + 2], 0xFF])
    };

    if src_w == 1 {
        let p = load_opaque(src_row, 0).to_le_bytes();
        dst_row[0..4].copy_from_slice(&p);
        dst_row[4..8].copy_from_slice(&p);
        return;
    }

    // Left boundary pixel (`sx = 0`).
    let p0 = load_opaque(src_row, 0);
    let p1 = load_opaque(src_row, 1);
    dst_row[0..4].copy_from_slice(&p0.to_le_bytes());
    dst_row[4..8].copy_from_slice(&blend_3_1_u32(p0, p1).to_le_bytes());

    // Interior pixels (`sx = 1..src_w - 1`): branchless, bounds-check-free SWAR.
    let inner_bytes = (src_w - 2) * 4;
    if inner_bytes > 0 {
        let prev = &src_row[..inner_bytes];
        let cur = &src_row[4..4 + inner_bytes];
        let next = &src_row[8..8 + inner_bytes];
        let out = &mut dst_row[8..8 + inner_bytes * 2];
        for (((p, c), n), o) in prev
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cur.as_chunks::<4>().0)
            .zip(next.as_chunks::<4>().0)
            .zip(out.as_chunks_mut::<8>().0)
        {
            let pv = u32::from_le_bytes([p[0], p[1], p[2], 0xFF]);
            let cv = u32::from_le_bytes([c[0], c[1], c[2], 0xFF]);
            let nv = u32::from_le_bytes([n[0], n[1], n[2], 0xFF]);
            o[0..4].copy_from_slice(&blend_3_1_u32(cv, pv).to_le_bytes());
            o[4..8].copy_from_slice(&blend_3_1_u32(cv, nv).to_le_bytes());
        }
    }

    // Right boundary pixel (`sx = src_w - 1`).
    let pl = load_opaque(src_row, src_w - 2);
    let pr = load_opaque(src_row, src_w - 1);
    let tail = (src_w - 1) * 8;
    dst_row[tail..tail + 4].copy_from_slice(&blend_3_1_u32(pr, pl).to_le_bytes());
    dst_row[tail + 4..tail + 8].copy_from_slice(&pr.to_le_bytes());
}

#[inline]
fn blend_vert_3_1_row(primary: &[u8], neighbor: &[u8], out_row: &mut [u8]) {
    for ((&p, &n), o) in primary.iter().zip(neighbor.iter()).zip(out_row.iter_mut()) {
        *o = ((u16::from(p) * 3 + u16::from(n) + 2) >> 2) as u8;
    }
}

/// Bilinearly upscales an opaque BGRA image `(src_w, src_h)` into a strided
/// BGRA destination `(dst_w, dst_h)` (alpha forced `0xFF`), using pixel-center
/// alignment and a fast separable integer path for exact 2x scaling.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_upscale_bgra(
    src: &[u8],
    src_stride: usize,
    src_w: u32,
    src_h: u32,
    dst: &mut [u8],
    dst_stride: usize,
    dst_w: u32,
    dst_h: u32,
) {
    assert!(src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0);
    let src_w_us = src_w as usize;
    let src_h_us = src_h as usize;
    let dst_w_us = dst_w as usize;
    let dst_h_us = dst_h as usize;
    assert!(src_stride >= src_w_us * 4);
    assert!(dst_stride >= dst_w_us * 4);
    assert!(src.len() >= (src_h_us - 1) * src_stride + src_w_us * 4);
    assert!(dst.len() >= (dst_h_us - 1) * dst_stride + dst_w_us * 4);

    if dst_w == src_w * 2 && dst_h == src_h * 2 {
        let src_row_bytes = src_w_us * 4;
        let dst_row_bytes = dst_w_us * 4;
        let mut h_prev = vec![0u8; dst_row_bytes];
        let mut h_cur = vec![0u8; dst_row_bytes];
        let mut h_next = vec![0u8; dst_row_bytes];

        expand_horiz_2x_row(&src[..src_row_bytes], &mut h_cur, src_w_us);
        h_prev.copy_from_slice(&h_cur);

        for sy in 0..src_h_us {
            if sy + 1 < src_h_us {
                let off = (sy + 1) * src_stride;
                expand_horiz_2x_row(&src[off..off + src_row_bytes], &mut h_next, src_w_us);
            } else {
                h_next.copy_from_slice(&h_cur);
            }

            let dy0 = sy * 2;
            let dy1 = dy0 + 1;
            blend_vert_3_1_row(
                &h_cur,
                &h_prev,
                &mut dst[dy0 * dst_stride..dy0 * dst_stride + dst_row_bytes],
            );
            blend_vert_3_1_row(
                &h_cur,
                &h_next,
                &mut dst[dy1 * dst_stride..dy1 * dst_stride + dst_row_bytes],
            );

            std::mem::swap(&mut h_prev, &mut h_cur);
            std::mem::swap(&mut h_cur, &mut h_next);
        }
        return;
    }

    // General center-aligned bilinear with 8-bit fractional weights (`0..=256`).
    let mut x_taps = Vec::with_capacity(dst_w_us);
    let max_x = (src_w_us - 1) as f64;
    let scale_x = (src_w_us as f64) / (dst_w_us as f64);
    for dx in 0..dst_w_us {
        let fx = (((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(src_w_us - 1);
        let wx = ((fx - x0 as f64) * 256.0).round() as u32;
        x_taps.push((x0 * 4, x1 * 4, wx));
    }

    let max_y = (src_h_us - 1) as f64;
    let scale_y = (src_h_us as f64) / (dst_h_us as f64);
    for dy in 0..dst_h_us {
        let fy = (((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h_us - 1);
        let wy = ((fy - y0 as f64) * 256.0).round() as u32;
        let inv_wy = 256 - wy;

        let row0 = &src[y0 * src_stride..y0 * src_stride + src_w_us * 4];
        let row1 = &src[y1 * src_stride..y1 * src_stride + src_w_us * 4];
        let out_row = &mut dst[dy * dst_stride..dy * dst_stride + dst_w_us * 4];

        for (&(x0, x1, wx), out) in x_taps.iter().zip(out_row.as_chunks_mut::<4>().0) {
            let inv_wx = 256 - wx;
            for c in 0..3 {
                let top = u32::from(row0[x0 + c]) * inv_wx + u32::from(row0[x1 + c]) * wx;
                let bot = u32::from(row1[x0 + c]) * inv_wx + u32::from(row1[x1 + c]) * wx;
                let val = (top * inv_wy + bot * wy + 32_768) >> 16;
                out[c] = val as u8;
            }
            out[3] = 0xFF;
        }
    }
}

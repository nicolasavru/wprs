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

//! Stateless `Sel_S8`-gated `Band_RepRow_PTmplSC_ST` text/UI tile transform.
//!
//! Combines row-deduplication (`is_rep` bitmask in `[u64; 4]`), `PAD_TOP_MAX24`
//! uniform band padding, `BigRow` (`h > 48`) row-major fallback, and per-band
//! skip-column (`_SC`) column-major `SubGreen(px) - SubGreen(tmpl[x])` coding
//! against each band's adjacent template row.

use std::mem::MaybeUninit;
use std::slice;

use crate::filtering::BandRepRowKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::decode::decode_alpha_rows_in_place;
use crate::filtering::decode::decode_encoded_bytes_range;
use crate::filtering::decode::prepare_alpha_decode;
use crate::filtering::encode::AlphaRowEncoder;
use crate::filtering::encode::finish_alpha_channel;
use crate::filtering::ensure_len;
use crate::filtering::prefetch;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
use crate::prelude::*;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::BAND_REPROW_BIGROW_MAX_H;
use crate::serialization::framing::BandRepRowPlan;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::TILE_H;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TileRect;
use crate::sharding_compression::CompressorWorkerState;
use crate::sharding_compression::DecompressorWorkerState;
use crate::vec4u8::Vec4u8;

/// Maximum per-channel RGB delta counted as a small non-flat step (`1..=8`)
/// in the `Sel_S8` text-tile pre-selector.
pub(crate) const SEL_S8_SMALL_MAX_DELTA: u8 = 8;

/// Minimum per-channel RGB delta counted as a sharp horizontal edge (`>= 24`)
/// in the `Sel_S8` text-tile pre-selector.
pub(crate) const SEL_S8_SHARP_MIN_DELTA: u8 = 24;

/// Minimum tile width (pixels) eligible for `Sel_S8` / `BandRepRow`.
pub(crate) const SEL_S8_MIN_W: usize = 16;

/// Minimum tile height (rows) eligible for `Sel_S8` / `BandRepRow`.
pub(crate) const SEL_S8_MIN_H: usize = 8;

/// Minimum tile area (pixels) eligible for `Sel_S8` / `BandRepRow`.
pub(crate) const SEL_S8_MIN_PIXELS: usize = 2048;

const fn make_sobol_64() -> [(u8, u8); 64] {
    // Base-2 2D Sobol `(0, 6, 2)`-net direction numbers scaled to `[0, 256)`
    // (dim 0: bit-reversal; dim 1: primitive polynomial `x + 1`, `m = [1, 3, 5, 15, 17, 51]`).
    // Offset by `+2` to center each point inside its `4x4` dyadic subcell, then
    // sort in row-major `(y, x)` order for sequential cache-line traversal.
    const V0: [u8; 6] = [128, 64, 32, 16, 8, 4];
    const V1: [u8; 6] = [128, 192, 160, 240, 136, 204];

    let mut pts = [(0u8, 0u8); 64];
    let mut i = 0usize;
    while i < 64 {
        let mut x = 0u8;
        let mut y = 0u8;
        let mut bit = 0usize;
        while bit < 6 {
            if ((i >> bit) & 1) != 0 {
                x ^= V0[bit];
                y ^= V1[bit];
            }
            bit += 1;
        }
        pts[i] = (x + 2, y + 2);
        i += 1;
    }

    // Insertion-sort by `(y, x)` at compile time.
    let mut a = 1usize;
    while a < 64 {
        let key = pts[a];
        let mut b = a;
        while b > 0 && (pts[b - 1].1 > key.1 || (pts[b - 1].1 == key.1 && pts[b - 1].0 > key.0)) {
            pts[b] = pts[b - 1];
            b -= 1;
        }
        pts[b] = key;
        a += 1;
    }
    pts
}

/// Row-sorted 64-point 2D Sobol low-discrepancy LUT in `[0, 256)^2`.
///
/// Eliminates power-of-2 spatial aliasing against periodic UI geometry (8 px
/// glyph cells, 16 px line heights, 2 px rules) while touching at most 64
/// cache lines in monotonic row order with zero floating-point math.
pub(crate) const SOBOL_64: [(u8, u8); 64] = make_sobol_64();

/// Loads one 4-byte `Vec4u8` pixel at `ptr.add(offset)` as a little-endian
/// `u32` (`[b, g, r, a]`) in a single unaligned 32-bit read.
///
/// # Safety
/// `ptr.add(offset)` must be valid for a 4-byte read.
#[inline(always)]
unsafe fn load_pixel_le(ptr: *const Vec4u8, offset: usize) -> u32 {
    // SAFETY: `Vec4u8` is `#[repr(C, packed)]` with size 4 and no padding;
    // caller guarantees `ptr.add(offset)` is valid for a 4-byte read.
    u32::from_le(unsafe { ptr.add(offset).cast::<u32>().read_unaligned() })
}

/// Estimates the dominant RGB background color `[b, g, r]` of `rect` using the
/// 64-point row-sorted 2D Sobol LUT [`SOBOL_64`].
pub(crate) fn find_dominant_bg_sobol64(img: ImagePointer<'_, Vec4u8>, rect: TileRect) -> [u8; 3] {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let _ = img.assert_rect_in_bounds(rect);
    let stride_px = img.stride();

    // SAFETY: `img.assert_rect_in_bounds(rect)` verified `x0 + tw <= img.width()`
    // and `y0 + th <= img.height()`.
    let tile_base = unsafe { img.row_ptr(y0).add(x0) };
    // SAFETY: `tw >= 1 && th >= 1` guarantees `(x0, y0)` is in bounds.
    let mut best_c = unsafe { load_pixel_le(tile_base, 0) } | 0xFF00_0000;
    let mut best_n = 0u8;

    let mut keys = [0u32; 64];
    let mut cnts = [0u8; 64];

    for &(sx, sy) in &SOBOL_64 {
        let px = (usize::from(sx) * tw) >> 8;
        let py = (usize::from(sy) * th) >> 8;
        // SAFETY: `sx, sy <= 254 < 256` guarantees `px < tw` and `py < th`.
        let c = unsafe { load_pixel_le(tile_base, py * stride_px + px) } | 0xFF00_0000;
        let slot = (c.wrapping_mul(0x9E37_79B1) >> 26) as usize;
        for probe in 0..4 {
            let idx = (slot + probe) & 63;
            let count = cnts[idx];
            if count == 0 {
                keys[idx] = c;
                cnts[idx] = 1;
                if 1 > best_n {
                    best_n = 1;
                    best_c = c;
                }
                break;
            }
            if keys[idx] == c {
                let n = count + 1;
                cnts[idx] = n;
                if n > best_n {
                    best_n = n;
                    best_c = c;
                }
                break;
            }
        }
    }

    let bytes = best_c.to_le_bytes();
    [bytes[0], bytes[1], bytes[2]]
}

/// Forward `SubGreen` transform for a single RGB triple (`[b - g, g, r - g]`).
#[inline(always)]
pub(crate) const fn subgreen_fwd_rgb(b: u8, g: u8, r: u8) -> [u8; 3] {
    [b.wrapping_sub(g), g, r.wrapping_sub(g)]
}

/// Inverse `SubGreen` transform to opaque BGRA (`A = 0xFF`).
#[inline(always)]
pub(crate) const fn subgreen_inv_rgb(sg: [u8; 3]) -> Vec4u8 {
    let g = sg[1];
    Vec4u8(sg[0].wrapping_add(g), g, sg[2].wrapping_add(g), 0xFF)
}

/// Per-row-pair pixel-difference counts returned by
/// [`BandRepRowKernel::scan_sel_s8_row_pair`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct SelS8RowCounts {
    /// Horizontal pairs (`tw - 1` total) with `max(|dB|, |dG|, |dR|) > 0`.
    pub(crate) h_nf: usize,
    /// Horizontal pairs with `0 < max(|dB|, |dG|, |dR|) <= SEL_S8_SMALL_MAX_DELTA`.
    pub(crate) h_s8: usize,
    /// Horizontal pairs with `max(|dB|, |dG|, |dR|) >= SEL_S8_SHARP_MIN_DELTA`.
    pub(crate) h_sh24: usize,
    /// Vertical pairs (`tw` total) with `max(|dB|, |dG|, |dR|) > 0`.
    pub(crate) v_nf: usize,
    /// Vertical pairs with `0 < max(|dB|, |dG|, |dR|) <= SEL_S8_SMALL_MAX_DELTA`.
    pub(crate) v_s8: usize,
}

/// Portable scalar reference for [`BandRepRowKernel::scan_sel_s8_row_pair`].
///
/// # Safety
/// `r0` and `r1` must each be valid for `tw` `Vec4u8` reads (`tw >= 2`).
#[inline(always)]
pub(crate) unsafe fn scan_sel_s8_row_pair_scalar(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> SelS8RowCounts {
    assert!(tw >= 2);
    let mut c = SelS8RowCounts::default();

    // SAFETY: Caller guarantees `r0` and `r1` are valid for `tw >= 2` reads.
    let mut prev = unsafe { load_pixel_le(r0, 0) };
    for x in 1..tw {
        // SAFETY: `x < tw` and `r0` is valid for `tw` reads.
        let cur = unsafe { load_pixel_le(r0, x) };
        let db = (cur as u8).abs_diff(prev as u8);
        let dg = ((cur >> 8) as u8).abs_diff((prev >> 8) as u8);
        let dr = ((cur >> 16) as u8).abs_diff((prev >> 16) as u8);
        let d = db.max(dg).max(dr);
        if d > 0 {
            c.h_nf += 1;
            if d <= SEL_S8_SMALL_MAX_DELTA {
                c.h_s8 += 1;
            }
            if d >= SEL_S8_SHARP_MIN_DELTA {
                c.h_sh24 += 1;
            }
        }
        prev = cur;
    }

    for x in 0..tw {
        // SAFETY: `x < tw` and `r0`/`r1` are valid for `tw` reads.
        let p0 = unsafe { load_pixel_le(r0, x) };
        // SAFETY: `x < tw` and `r1` is valid for `tw` reads.
        let p1 = unsafe { load_pixel_le(r1, x) };
        let db = (p0 as u8).abs_diff(p1 as u8);
        let dg = ((p0 >> 8) as u8).abs_diff((p1 >> 8) as u8);
        let dr = ((p0 >> 16) as u8).abs_diff((p1 >> 16) as u8);
        let d = db.max(dg).max(dr);
        if d > 0 {
            c.v_nf += 1;
            if d <= SEL_S8_SMALL_MAX_DELTA {
                c.v_s8 += 1;
            }
        }
    }

    c
}

/// Evaluates the `Sel_S8` sampled text/UI gate on `rect` using `kernel`.
#[inline(always)]
pub(crate) fn is_sel_s8_text_with<K: BandRepRowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
) -> bool {
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw < SEL_S8_MIN_W
        || !(SEL_S8_MIN_H..=TILE_H).contains(&th)
        || tw.saturating_mul(th) < SEL_S8_MIN_PIXELS
    {
        return false;
    }
    let _ = img.assert_rect_in_bounds(rect);
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let ns = if th >= 16 { 8 } else { th / 2 };

    let mut h_nf = 0usize;
    let mut h_s8 = 0usize;
    let mut h_sh24 = 0usize;
    let mut v_nf = 0usize;
    let mut v_s8 = 0usize;

    for s in 0..ns {
        let y = (((2 * s + 1) * (th - 1)) / (2 * ns)).min(th - 2);
        // SAFETY: `y + 1 < th` and `img.assert_rect_in_bounds(rect)` verified
        // `x0 + tw <= img.width()` and `y0 + th <= img.height()`.
        let row = unsafe {
            let r0 = img.row_ptr(y0 + y).add(x0);
            let r1 = img.row_ptr(y0 + y + 1).add(x0);
            kernel.scan_sel_s8_row_pair(r0, r1, tw)
        };
        h_nf += row.h_nf;
        h_s8 += row.h_s8;
        h_sh24 += row.h_sh24;
        v_nf += row.v_nf;
        v_s8 += row.v_s8;
    }

    let h_tot = ns * (tw - 1);
    let v_tot = ns * tw;
    h_nf > 0
        && h_s8 * 100 <= h_nf * 22
        && h_sh24 * 100 >= h_nf * 55
        && v_s8 * 100 <= v_tot * 15
        && 2 * v_nf * h_tot >= h_nf * v_tot
}

struct IsSelS8Text<'a> {
    img: ImagePointer<'a, Vec4u8>,
    rect: TileRect,
}

impl WithRowKernel for IsSelS8Text<'_> {
    type Output = bool;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> bool {
        is_sel_s8_text_with(kernel, self.img, self.rect)
    }
}

/// Dispatches [`is_sel_s8_text_with`] out-of-line on `tier`.
#[inline]
pub(super) fn is_sel_s8_text(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
) -> bool {
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw < SEL_S8_MIN_W
        || !(SEL_S8_MIN_H..=TILE_H).contains(&th)
        || tw.saturating_mul(th) < SEL_S8_MIN_PIXELS
    {
        return false;
    }
    tier.dispatch_out_of_line(IsSelS8Text { img, rect })
}

/// Portable scalar reference for [`BandRepRowKernel::rows_eq_rgb`].
///
/// # Safety
/// `a` and `b` must each be valid for `tw` `Vec4u8` reads.
#[cfg_attr(
    all(
        not(test),
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    ),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) unsafe fn rows_eq_rgb_scalar(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
    for x in 0..tw {
        // SAFETY: `x < tw` and caller guarantees `a` and `b` are valid for `tw` reads.
        let pa = unsafe { load_pixel_le(a, x) };
        // SAFETY: `x < tw` and caller guarantees `b` is valid for `tw` reads.
        let pb = unsafe { load_pixel_le(b, x) };
        if ((pa ^ pb) & 0x00FF_FFFF) != 0 {
            return false;
        }
    }
    true
}

/// Portable scalar column-major `_SC` encoder for columns `x_start..tw` of a
/// small band (`1 <= bh <= pad_h <= BAND_REPROW_BIGROW_MAX_H`), writing
/// `SubGreen(px) - SubGreen(ref[x])` active columns into `dst` and setting
/// blank bits in `mask_out` (preserving bits `< x_start` and zeroing all
/// trailing bits `>= tw`).
///
/// # Safety
/// Caller must ensure:
/// - `x_start <= tw`, `1 <= bh <= pad_h <= BAND_REPROW_BIGROW_MAX_H`, and `stride_px >= tw`.
/// - `src_base` is valid for `bh` rows of `tw` `Vec4u8` reads at row stride `stride_px`.
/// - `tmpl_row`, if `Some(p)`, is valid for `tw` `Vec4u8` reads.
/// - `mask_out.len() == tw.div_ceil(8)` and `dst.len() >= (tw - x_start) * pad_h * 3`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_sc_band_subtmpl_tail_scalar(
    src_base: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    bh: usize,
    pad_h: usize,
    tmpl_row: Option<*const Vec4u8>,
    solid_rgb: [u8; 3],
    x_start: usize,
    mask_out: &mut [u8],
    dst: &mut [u8],
) -> usize {
    assert!(x_start <= tw);
    assert!(bh >= 1 && bh <= pad_h && pad_h <= BAND_REPROW_BIGROW_MAX_H);
    assert_eq!(mask_out.len(), tw.div_ceil(8));
    if x_start == tw {
        return 0;
    }

    let start_byte = x_start >> 3;
    let start_bit = x_start & 7;
    if start_bit == 0 {
        mask_out[start_byte..].fill(0);
    } else {
        mask_out[start_byte] &= (1u8 << start_bit) - 1;
        mask_out[start_byte + 1..].fill(0);
    }

    let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
    let mut out_pos = 0usize;

    for x in x_start..tw {
        let ref_px = match tmpl_row {
            Some(tp) => {
                // SAFETY: Caller guarantees `tp` is valid for `tw` reads and `x < tw`.
                let px = unsafe { load_pixel_le(tp, x) };
                px | 0xFF00_0000
            },
            None => solid_bgrx,
        };
        let mut blank = true;
        for k in 0..bh {
            // SAFETY: `k < bh`, `x < tw`, and `src_base` is valid for `bh` rows at `stride_px`.
            let px = unsafe { load_pixel_le(src_base, k * stride_px + x) } | 0xFF00_0000;
            if px != ref_px {
                blank = false;
                break;
            }
        }
        if blank {
            mask_out[x >> 3] |= 1u8 << (x & 7);
            continue;
        }

        let r_bytes = ref_px.to_le_bytes();
        let ref_sg = subgreen_fwd_rgb(r_bytes[0], r_bytes[1], r_bytes[2]);
        for k in 0..bh {
            // SAFETY: `k < bh`, `x < tw`, and `src_base` is valid for `bh` rows at `stride_px`.
            let p_bytes = unsafe { load_pixel_le(src_base, k * stride_px + x) }.to_le_bytes();
            let px_sg = subgreen_fwd_rgb(p_bytes[0], p_bytes[1], p_bytes[2]);
            dst[out_pos] = px_sg[0].wrapping_sub(ref_sg[0]);
            dst[out_pos + 1] = px_sg[1].wrapping_sub(ref_sg[1]);
            dst[out_pos + 2] = px_sg[2].wrapping_sub(ref_sg[2]);
            out_pos += 3;
        }
        if pad_h > bh {
            let pad_bytes = (pad_h - bh) * 3;
            dst[out_pos..out_pos + pad_bytes].fill(0);
            out_pos += pad_bytes;
        }
    }

    out_pos
}

/// Out-of-line cold wrapper around [`encode_sc_band_subtmpl_tail_scalar`] so
/// SIMD kernels do not inline scalar tail code into their hot loops.
///
/// # Safety
/// Identical to [`encode_sc_band_subtmpl_tail_scalar`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_sc_band_subtmpl_tail_cold(
    src_base: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    bh: usize,
    pad_h: usize,
    tmpl_row: Option<*const Vec4u8>,
    solid_rgb: [u8; 3],
    x_start: usize,
    mask_out: &mut [u8],
    dst: &mut [u8],
) -> usize {
    // SAFETY: Caller upholds all preconditions of `encode_sc_band_subtmpl_tail_scalar`.
    unsafe {
        encode_sc_band_subtmpl_tail_scalar(
            src_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb, x_start, mask_out, dst,
        )
    }
}

/// Portable scalar column-major `_SC` decoder for columns `x_start..tw` of a
/// small band (`1 <= bh <= pad_h <= BAND_REPROW_BIGROW_MAX_H`), writing opaque
/// BGRA (`A = 0xFF`) pixels into `dst_base`.
///
/// # Safety
/// Caller must ensure:
/// - `x_start <= tw`, `1 <= bh <= pad_h <= BAND_REPROW_BIGROW_MAX_H`, and `stride_px >= tw`.
/// - `mask_in.len() == tw.div_ceil(8)` and `src.len() >= active_tail_cols * pad_h * 3`.
/// - `dst_base` is valid for exclusive writes to `bh` rows of `tw` pixels at stride `stride_px`.
/// - `tmpl_row`, if `Some(p)`, points to `tw` initialized `Vec4u8` pixels strictly
///   disjoint from `dst_base[0..bh]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn decode_sc_band_subtmpl_tail_scalar(
    src: &[u8],
    mask_in: &[u8],
    dst_base: *mut MaybeUninit<Vec4u8>,
    stride_px: usize,
    tw: usize,
    bh: usize,
    pad_h: usize,
    tmpl_row: Option<*const Vec4u8>,
    solid_rgb: [u8; 3],
    x_start: usize,
) -> usize {
    assert!(x_start <= tw);
    assert!(bh >= 1 && bh <= pad_h && pad_h <= BAND_REPROW_BIGROW_MAX_H);
    assert_eq!(mask_in.len(), tw.div_ceil(8));

    let solid_px = Vec4u8(solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF);
    let col_b = pad_h * 3;
    let mut in_pos = 0usize;

    for x in x_start..tw {
        let ref_px = match tmpl_row {
            Some(tp) => {
                // SAFETY: Caller guarantees `tp` is valid for `tw` initialized reads
                // disjoint from `dst_base[0..bh]`, and `x < tw`.
                let b = unsafe { load_pixel_le(tp, x) }.to_le_bytes();
                Vec4u8(b[0], b[1], b[2], 0xFF)
            },
            None => solid_px,
        };
        if ((mask_in[x >> 3] >> (x & 7)) & 1) != 0 {
            for k in 0..bh {
                // SAFETY: `k < bh`, `x < tw <= stride_px`, exclusive write to `dst_base`.
                unsafe {
                    (*dst_base.add(k * stride_px + x)).write(ref_px);
                }
            }
            continue;
        }

        let ref_sg = subgreen_fwd_rgb(ref_px.0, ref_px.1, ref_px.2);
        let col = &src[in_pos..in_pos + col_b];
        for k in 0..bh {
            let sg = [
                col[k * 3].wrapping_add(ref_sg[0]),
                col[k * 3 + 1].wrapping_add(ref_sg[1]),
                col[k * 3 + 2].wrapping_add(ref_sg[2]),
            ];
            // SAFETY: `k < bh`, `x < tw <= stride_px`, exclusive write to `dst_base`.
            unsafe {
                (*dst_base.add(k * stride_px + x)).write(subgreen_inv_rgb(sg));
            }
        }
        in_pos += col_b;
    }

    in_pos
}

/// Out-of-line cold wrapper around [`decode_sc_band_subtmpl_tail_scalar`] so
/// SIMD kernels do not inline scalar tail code into their hot loops.
///
/// # Safety
/// Identical to [`decode_sc_band_subtmpl_tail_scalar`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn decode_sc_band_subtmpl_tail_cold(
    src: &[u8],
    mask_in: &[u8],
    dst_base: *mut MaybeUninit<Vec4u8>,
    stride_px: usize,
    tw: usize,
    bh: usize,
    pad_h: usize,
    tmpl_row: Option<*const Vec4u8>,
    solid_rgb: [u8; 3],
    x_start: usize,
) -> usize {
    // SAFETY: Caller upholds all preconditions of `decode_sc_band_subtmpl_tail_scalar`.
    unsafe {
        decode_sc_band_subtmpl_tail_scalar(
            src, mask_in, dst_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb, x_start,
        )
    }
}

#[inline(always)]
pub(crate) fn filter_band_reprow_leaf_with<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = img.assert_rect_in_bounds(rect);
    assert!(n_px > 0 && n_px <= TILE_PIXELS && th <= TILE_H);

    let stride_px = img.stride();
    let pf_rows = stride_px > tw
        && stride_px * 4 >= prefetch::MIN_PAGE_STRIDE_BYTES
        && th > prefetch::PHASE_B_ROW_LOOKAHEAD;

    let mut rep_words = [0u64; 4];
    for ry in 1..th {
        if pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            // SAFETY: `y0 + ry + PHASE_B_ROW_LOOKAHEAD < y0 + th <= img.height()`
            // and `x0 + tw <= img.width()`.
            unsafe {
                prefetch::row_t0(
                    img.row_ptr(y0 + ry + prefetch::PHASE_B_ROW_LOOKAHEAD)
                        .add(x0)
                        .cast::<u8>(),
                    tw * 4,
                );
            }
        }
        // SAFETY: `img.assert_rect_in_bounds(rect)` verified `x0 + tw <= img.width()`
        // and `y0 + th <= img.height()`, and `1 <= ry < th`.
        let eq = unsafe {
            let cur = img.row_ptr(y0 + ry).add(x0);
            let prev = img.row_ptr(y0 + ry - 1).add(x0);
            kernel.rows_eq_rgb(cur, prev, tw)
        };
        if eq {
            rep_words[ry >> 6] |= 1u64 << (ry & 63);
        }
    }

    let plan = BandRepRowPlan::from_rep_words(tw, th, rep_words);
    let fallback_bg = plan
        .needs_fallback_bg
        .then(|| find_dominant_bg_sobol64(img, rect));
    let solid_rgb = fallback_bg.unwrap_or([0, 0, 0]);

    ensure_len(&mut state.filt_bgr, plan.max_stream_len);
    let out = &mut state.filt_bgr[..plan.max_stream_len];
    let row_b = tw * 3;
    let mut sp = 0usize;

    // 1. Emit template rows (row-major `SubGreen(BGR)`) via sparse bit iteration.
    for (w_idx, &word) in plan.tmpl_words.iter().enumerate() {
        let base = w_idx * 64;
        let mut bits = word;
        while bits != 0 {
            let ry = base + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            kernel.bgra_to_subgreen_bgr3::<false>(
                img.sub_row(y0 + ry, x0, tw),
                &mut out[sp..sp + row_b],
                &mut [],
            );
            sp += row_b;
        }
    }

    // 2. Reserve per-small-band column blank bitmasks.
    let mask_bytes = tw.div_ceil(8);
    let masks_start = sp;
    sp += plan.n_small * mask_bytes;

    // 3. Emit active bands (`BigRow` row-major, small bands column-major `_SC`).
    let mut small_idx = 0usize;
    for &b in plan.bands() {
        let by0 = b.y0 as usize;
        let bh = b.h as usize;
        if bh > BAND_REPROW_BIGROW_MAX_H {
            for k in 0..bh {
                kernel.bgra_to_subgreen_bgr3::<false>(
                    img.sub_row(y0 + by0 + k, x0, tw),
                    &mut out[sp..sp + row_b],
                    &mut [],
                );
                sp += row_b;
            }
            continue;
        }

        // SAFETY: `by0 + bh <= th` and `img.assert_rect_in_bounds(rect)` verified
        // every row in `y0..y0 + th` is valid for `tw` pixels at offset `x0`.
        let tmpl_row = unsafe {
            if by0 > 0 {
                Some(img.row_ptr(y0 + by0 - 1).add(x0))
            } else if by0 + bh < th {
                Some(img.row_ptr(y0 + by0 + bh).add(x0))
            } else {
                None
            }
        };
        let (head, tail) = out.split_at_mut(sp);
        let mask_off = masks_start + small_idx * mask_bytes;
        let band_mask = &mut head[mask_off..mask_off + mask_bytes];
        // SAFETY: `src_base` covers `bh` rows of `tw` pixels at `stride_px`,
        // `tmpl_row` (when `Some`) covers `tw` pixels, `band_mask.len() == mask_bytes`,
        // and `tail.len() >= tw * b.pad_h * 3` because `out.len() == plan.max_stream_len`.
        let written = unsafe {
            let src_base = img.row_ptr(y0 + by0).add(x0);
            kernel.encode_sc_band_subtmpl(
                src_base,
                stride_px,
                tw,
                bh,
                b.pad_h as usize,
                tmpl_row,
                solid_rgb,
                band_mask,
                tail,
            )
        };
        sp += written;
        small_idx += 1;
    }

    assert!(sp >= plan.min_stream_len && sp <= plan.max_stream_len);
    let color = state.compress_band_reprow_bgr(sp);

    let alpha = if HAS_ALPHA {
        let alpha_rows_len = if th > 1 { tw * 2 } else { tw };
        ensure_len(&mut state.alpha_rows, alpha_rows_len);
        let (alpha_row_a, alpha_row_b) = state.alpha_rows[..alpha_rows_len].split_at_mut(tw);
        let mut alpha_enc = AlphaRowEncoder::new();
        let mut use_a = true;
        for ry in 0..th {
            let (cur_alpha, prev_alpha): (&mut [u8], &[u8]) = if use_a {
                (alpha_row_a, alpha_row_b)
            } else {
                (alpha_row_b, alpha_row_a)
            };
            let row_ptr = img.sub_row(y0 + ry, x0, tw);
            for (x, dst_a) in cur_alpha.iter_mut().enumerate() {
                // SAFETY: `x < tw == row_ptr.len()`; raw read avoids creating
                // `&[Vec4u8]` over shared `wl_shm` memory.
                *dst_a = (unsafe { load_pixel_le(row_ptr.ptr(), x) } >> 24) as u8;
            }
            alpha_enc.push_row(kernel, ry, cur_alpha, prev_alpha, &mut state.filt_alpha);
            use_a = !use_a;
        }
        finish_alpha_channel(alpha_enc.const_alpha(), n_px, state)
    } else {
        AlphaChannel::Omitted
    };

    LeafPayload::BandRepRow {
        is_rep: plan.to_is_rep_bytes(th),
        fallback_bg,
        color,
        alpha,
    }
}

struct FilterBandRepRowLeaf<'a, 'b, const HAS_ALPHA: bool> {
    img: ImagePointer<'b, Vec4u8>,
    rect: TileRect,
    state: &'a mut CompressorWorkerState,
}

impl<const HAS_ALPHA: bool> WithRowKernel for FilterBandRepRowLeaf<'_, '_, HAS_ALPHA> {
    type Output = LeafPayload;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> LeafPayload {
        filter_band_reprow_leaf_with::<K, HAS_ALPHA>(kernel, self.img, self.rect, self.state)
    }
}

/// Dispatches [`filter_band_reprow_leaf_with`] out-of-line on `tier`.
pub(super) fn filter_band_reprow_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    tier.dispatch_out_of_line(FilterBandRepRowLeaf::<HAS_ALPHA> { img, rect, state })
}

/// Single-pass top-to-bottom streaming decoder for [`LeafPayload::BandRepRow`].
///
/// Decodes each template row once into L1d-hot `band_scratch[..tw]` and each
/// small `_SC` band (`bh <= 48`) into contiguous L1d/L2-hot
/// `band_scratch[tw..tw + tw * bh]`, then emits every row linearly into `dst`
/// (`vmovntdq` non-temporal stores when `STREAM == true`, zero reads from `dst`,
/// zero strided cache-line/TLB thrashing). `BigRow` (`bh > 48`) bands decode
/// directly into `dst` via `subgreen_bgr3_to_bgra::<STREAM, true>`.
///
/// # Safety
/// When `STREAM` is `true`, every row pointer in `dst` must be aligned to
/// `K::STREAM_ALIGN`, `dst.width().is_multiple_of(16)` must hold, and the
/// caller must execute [`crate::filtering::RowDiffKernel::fence_stream`] before
/// reading `dst`.
#[inline(always)]
unsafe fn unfilter_band_reprow_rows_with<K: RowKernel, const STREAM: bool>(
    kernel: K,
    plan: &BandRepRowPlan,
    solid_rgb: [u8; 3],
    stream: &[u8],
    band_scratch: &mut [MaybeUninit<Vec4u8>],
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
) {
    let tw = dst.width();
    let th = dst.height();
    let row_b = tw * 3;
    let mask_bytes = tw.div_ceil(8);
    let masks_start = plan.n_tmpl * row_b;
    let mut tmpl_sp = 0usize;
    let mut band_sp = masks_start + plan.n_small * mask_bytes;

    let (tmpl_buf, small_buf) = band_scratch.split_at_mut(tw);
    let mut tmpl_ready = false;
    let mut preloaded_next_tmpl = false;

    let bands = plan.bands();
    let mut band_idx = 0usize;
    let mut small_idx = 0usize;
    let mut ry = 0usize;

    while ry < th {
        if band_idx < bands.len() && bands[band_idx].y0 as usize == ry {
            let b = bands[band_idx];
            let bh = b.h as usize;
            band_idx += 1;

            if bh > BAND_REPROW_BIGROW_MAX_H {
                for k in 0..bh {
                    let dst_row = dst.row_mut(ry + k);
                    // SAFETY: Caller guarantees `STREAM_ALIGN` and `tw % 16 == 0`
                    // when `STREAM` is `true`.
                    unsafe {
                        kernel.subgreen_bgr3_to_bgra::<STREAM, true>(
                            &stream[band_sp..band_sp + row_b],
                            &[],
                            0xFF,
                            dst_row,
                        );
                    }
                    band_sp += row_b;
                }
                ry += bh;
                continue;
            }

            let tmpl_ptr = if ry > 0 {
                assert!(tmpl_ready);
                Some(tmpl_buf.as_ptr().cast::<Vec4u8>())
            } else if ry + bh < th {
                // Leading active band (`y0 == 0, bh < th`) references row `bh`,
                // which is the first template row stored at `stream[0..row_b]`.
                // SAFETY: `STREAM = false` requires no extra alignment.
                unsafe {
                    kernel.subgreen_bgr3_to_bgra::<false, true>(
                        &stream[tmpl_sp..tmpl_sp + row_b],
                        &[],
                        0xFF,
                        tmpl_buf,
                    );
                }
                tmpl_sp += row_b;
                tmpl_ready = true;
                preloaded_next_tmpl = true;
                Some(tmpl_buf.as_ptr().cast::<Vec4u8>())
            } else {
                None
            };

            let mask_off = masks_start + small_idx * mask_bytes;
            let band_mask = &stream[mask_off..mask_off + mask_bytes];
            small_idx += 1;

            // SAFETY: `small_buf` has at least `tw * bh` elements disjoint from
            // `tmpl_buf`; `band_mask` and `stream` length were pre-validated.
            let consumed = unsafe {
                kernel.decode_sc_band_subtmpl(
                    &stream[band_sp..],
                    band_mask,
                    small_buf.as_mut_ptr(),
                    tw,
                    tw,
                    bh,
                    b.pad_h as usize,
                    tmpl_ptr,
                    solid_rgb,
                )
            };
            band_sp += consumed;

            // SAFETY: `decode_sc_band_subtmpl` initialized `small_buf[..tw * bh]`.
            let band_init =
                unsafe { slice::from_raw_parts(small_buf.as_ptr().cast::<Vec4u8>(), tw * bh) };
            for k in 0..bh {
                let src_row = &band_init[k * tw..(k + 1) * tw];
                let dst_row = dst.row_mut(ry + k);
                if STREAM {
                    // SAFETY: Caller guarantees `STREAM_ALIGN` and `tw % 16 == 0`.
                    unsafe { kernel.copy_row_stream(src_row, dst_row) };
                } else {
                    dst_row.write_copy_of_slice(src_row);
                }
            }
            ry += bh;
        } else {
            assert!((plan.tmpl_words[ry >> 6] & (1u64 << (ry & 63))) != 0);
            if preloaded_next_tmpl {
                preloaded_next_tmpl = false;
            } else {
                // SAFETY: `STREAM = false` requires no extra alignment.
                unsafe {
                    kernel.subgreen_bgr3_to_bgra::<false, true>(
                        &stream[tmpl_sp..tmpl_sp + row_b],
                        &[],
                        0xFF,
                        tmpl_buf,
                    );
                }
                tmpl_sp += row_b;
            }
            tmpl_ready = true;

            // SAFETY: `tmpl_buf[..tw]` was just initialized by `subgreen_bgr3_to_bgra`.
            let tmpl_init =
                unsafe { slice::from_raw_parts(tmpl_buf.as_ptr().cast::<Vec4u8>(), tw) };
            let mut run_end = ry + 1;
            while run_end < th && (plan.rep_words[run_end >> 6] & (1u64 << (run_end & 63))) != 0 {
                run_end += 1;
            }
            for r in ry..run_end {
                let dst_row = dst.row_mut(r);
                if STREAM {
                    // SAFETY: Caller guarantees `STREAM_ALIGN` and `tw % 16 == 0`.
                    unsafe { kernel.copy_row_stream(tmpl_init, dst_row) };
                } else {
                    dst_row.write_copy_of_slice(tmpl_init);
                }
            }
            ry = run_end;
        }
    }

    assert_eq!(tmpl_sp, masks_start);
    assert_eq!(band_sp, stream.len());
}

struct UnfilterBandRepRowRows<'a, const STREAM: bool> {
    plan: &'a BandRepRowPlan,
    solid_rgb: [u8; 3],
    stream: &'a [u8],
    band_scratch: &'a mut [MaybeUninit<Vec4u8>],
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
}

impl<const STREAM: bool> UnsafeWithRowKernel for UnfilterBandRepRowRows<'_, STREAM> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller upholds `STREAM` alignment and fence preconditions.
        unsafe {
            unfilter_band_reprow_rows_with::<K, STREAM>(
                kernel,
                self.plan,
                self.solid_rgb,
                self.stream,
                self.band_scratch,
                self.dst,
            );
        }
    }
}

/// Validates and decodes a [`LeafPayload::BandRepRow`] tile into `dst`.
///
/// Returns `Ok(true)` when non-temporal streaming stores were issued (caller
/// must execute `kernel.fence_stream()` before reading `dst`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unfilter_band_reprow_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    allow_stream: bool,
    is_rep: &[u8],
    fallback_bg: Option<[u8; 3]>,
    color: &EncodedBytes,
    alpha: &AlphaChannel,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
    let n_px = tw * th;

    let plan = BandRepRowPlan::from_wire_bytes(tw, th, is_rep).location(loc!())?;
    if fallback_bg.is_some() != plan.needs_fallback_bg {
        bail!(
            "BandRepRow fallback_bg presence ({}) disagrees with plan ({})",
            fallback_bg.is_some(),
            plan.needs_fallback_bg
        );
    }

    let stream = decode_encoded_bytes_range(
        color,
        plan.min_stream_len,
        plan.max_stream_len,
        &mut state.filt_bgr,
        &mut state.decompressor,
    )
    .location(loc!())?;

    // Validate column blank masks (trailing unused bits == 0) and exact stream
    // length before writing any pixels into `dst`.
    let mask_bytes = tw.div_ceil(8);
    let masks_start = plan.n_tmpl * tw * 3;
    let masks_end = masks_start + plan.n_small * mask_bytes;
    let rem_bits = tw & 7;
    let mut expected_len = masks_end + plan.big_rows * tw * 3;
    let mut max_small_bh = 0usize;
    let mut small_idx = 0usize;
    for &b in plan.bands() {
        let bh = b.h as usize;
        if bh > BAND_REPROW_BIGROW_MAX_H {
            continue;
        }
        max_small_bh = max_small_bh.max(bh);
        let mask_off = masks_start + small_idx * mask_bytes;
        let mask = &stream[mask_off..mask_off + mask_bytes];
        if rem_bits != 0 && (mask[mask_bytes - 1] >> rem_bits) != 0 {
            bail!("non-zero trailing bits in BandRepRow column mask");
        }
        let blank_cols: usize = mask.iter().map(|&byte| byte.count_ones() as usize).sum();
        let active_cols = tw - blank_cols;
        expected_len += active_cols * b.pad_h as usize * 3;
        small_idx += 1;
    }
    if stream.len() != expected_len {
        bail!(
            "BandRepRow stream len {} != expected {expected_len}",
            stream.len()
        );
    }

    let (const_alpha, alpha_filt_slice) = prepare_alpha_decode::<HAS_ALPHA>(
        alpha,
        n_px,
        &mut state.alpha_filt,
        &mut state.decompressor,
    )
    .location(loc!())?;

    let scratch_len = tw * (1 + max_small_bh);
    if state.band_scratch.len() < scratch_len {
        state
            .band_scratch
            .resize(scratch_len, MaybeUninit::uninit());
    }
    let band_scratch = &mut state.band_scratch[..scratch_len];

    let needs_alpha_merge = HAS_ALPHA && const_alpha != Some(0xFF);
    let stream_align = tier.stream_align();
    let stream_rows = allow_stream
        && !needs_alpha_merge
        && stream_align > 1
        && tw.is_multiple_of(16)
        && (dst.as_mut_ptr() as usize).is_multiple_of(stream_align)
        && (dst.stride() * 4).is_multiple_of(stream_align);

    // Borrow `dst` via `sub_tile_mut` for Pass 1/2 so `dst` remains available
    // for `assume_init()` in Pass 3 when merging translucent alpha.
    let solid_rgb = fallback_bg.unwrap_or([0, 0, 0]);
    // SAFETY: `stream_rows` verified row alignment matches `stream_align` and `tw % 16 == 0`.
    unsafe {
        if stream_rows {
            tier.dispatch_unsafe_out_of_line(UnfilterBandRepRowRows::<true> {
                plan: &plan,
                solid_rgb,
                stream,
                band_scratch,
                dst: dst.sub_tile_mut(0, 0, tw, th),
            });
        } else {
            tier.dispatch_unsafe_out_of_line(UnfilterBandRepRowRows::<false> {
                plan: &plan,
                solid_rgb,
                stream,
                band_scratch,
                dst: dst.sub_tile_mut(0, 0, tw, th),
            });
        }
    }

    if needs_alpha_merge {
        // SAFETY: `UnfilterBandRepRowRows::<false>` initialized all `tw * th`
        // pixels via cached stores.
        let init_dst = unsafe { dst.assume_init() };
        decode_alpha_rows_in_place(
            tier,
            const_alpha,
            alpha_filt_slice,
            init_dst,
            &mut state.alpha_row_a,
            &mut state.alpha_row_b,
        );
    }

    Ok(stream_rows)
}

#[cfg(test)]
#[path = "band_reprow_tests.rs"]
mod tests;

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

//! Stateless (`BRep_PTmplSC_ST`) and session-dictionary (`BRep_DPTmplSC_DB_XS`)
//! `Sel_S8`-gated text/UI tile transforms.
//!
//! Stateless mode combines row-deduplication (`is_rep` bitmask in `[u64; 4]`),
//! `PAD_TOP_MAX24` uniform band padding, `BigRow` (`h > 48`) row-major
//! fallback, and per-band skip-column (`_SC`) column-major
//! `SubGreen(px) - SubGreen(tmpl[x])` coding against each band's adjacent
//! template row. Dict mode subtracts a dict-scoped `dict_bg`, aligns small
//! bands to dict-scoped `dict_pad_h` (`pTmpl` pad fill), and enables 1-level
//! intra-tile vertical `x_split` on `BigRow` (`h > 48`) bands.

use std::mem::MaybeUninit;
#[cfg(feature = "decode")]
use std::slice;
#[cfg(feature = "encode")]
use std::sync::Arc;

use crate::filtering::BandRepRowKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
#[cfg(feature = "decode")]
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
#[cfg(feature = "encode")]
use crate::filtering::band_dict::ServerBandDict;
#[cfg(feature = "encode")]
use crate::filtering::band_dict::select_best_pool_dict_for_tile;
#[cfg(feature = "decode")]
use crate::filtering::decode::decode_alpha_rows_in_place;
#[cfg(feature = "decode")]
use crate::filtering::decode::decode_encoded_bytes_range;
#[cfg(feature = "decode")]
use crate::filtering::decode::prepare_alpha_decode;
#[cfg(feature = "encode")]
use crate::filtering::encode::AlphaRowEncoder;
#[cfg(feature = "encode")]
use crate::filtering::encode::finish_alpha_channel;
use crate::filtering::ensure_len;
use crate::filtering::prefetch;
use crate::filtering::view::ImagePointer;
#[cfg(feature = "decode")]
use crate::filtering::view::TileViewMut;
#[cfg(any(feature = "encode", feature = "decode"))]
use crate::format::AlphaChannel;
use crate::format::BAND_REPROW_BIGROW_MAX_H;
use crate::format::BAND_REPROW_X_SPLIT_MIN_SIDE;
use crate::format::BandDictMeta;
use crate::format::BandRepRowPlan;
#[cfg(any(feature = "encode", feature = "decode"))]
use crate::format::EncodedBytes;
#[cfg(feature = "encode")]
use crate::format::LeafPayload;
use crate::format::TILE_H;
use crate::format::TILE_PIXELS;
use crate::format::TileRect;
#[cfg(feature = "decode")]
use crate::prelude::*;
#[cfg(feature = "encode")]
use crate::sharding_compression::CompressorWorkerState;
#[cfg(feature = "decode")]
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

/// Estimates the dominant RGB background color `[b, g, r]` and its hit count
/// out of 64 samples in `rect` using the row-sorted 2D Sobol LUT [`SOBOL_64`].
pub(crate) fn find_dominant_bg_sobol64_with_count(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
) -> ([u8; 3], u8) {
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
    ([bytes[0], bytes[1], bytes[2]], best_n)
}

/// Estimates the dominant RGB background color `[b, g, r]` of `rect` using the
/// 64-point row-sorted 2D Sobol LUT [`SOBOL_64`].
pub(crate) fn find_dominant_bg_sobol64(img: ImagePointer<'_, Vec4u8>, rect: TileRect) -> [u8; 3] {
    find_dominant_bg_sobol64_with_count(img, rect).0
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

/// Portable scalar reference for [`BandRepRowKernel::row_first_diff_x_rgb`].
///
/// # Safety
/// `a` and `b` must each be valid for `tw` `Vec4u8` reads (`tw <= u16::MAX as usize`).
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
pub(crate) unsafe fn row_first_diff_x_rgb_scalar(
    a: *const Vec4u8,
    b: *const Vec4u8,
    tw: usize,
) -> u16 {
    for x in 0..tw {
        // SAFETY: `x < tw` and caller guarantees `a` and `b` are valid for `tw` reads.
        let pa = unsafe { load_pixel_le(a, x) };
        // SAFETY: `x < tw` and caller guarantees `b` is valid for `tw` reads.
        let pb = unsafe { load_pixel_le(b, x) };
        if ((pa ^ pb) & 0x00FF_FFFF) != 0 {
            return x as u16;
        }
    }
    tw as u16
}

/// Portable scalar reference for [`BandRepRowKernel::row_last_diff_end_rgb`].
///
/// # Safety
/// `a` and `b` must each be valid for `tw` `Vec4u8` reads (`tw <= u16::MAX as usize`).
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
pub(crate) unsafe fn row_last_diff_end_rgb_scalar(
    a: *const Vec4u8,
    b: *const Vec4u8,
    tw: usize,
) -> u16 {
    let mut x = tw;
    while x > 0 {
        x -= 1;
        // SAFETY: `x < tw` and caller guarantees `a` and `b` are valid for `tw` reads.
        let pa = unsafe { load_pixel_le(a, x) };
        // SAFETY: `x < tw` and caller guarantees `b` is valid for `tw` reads.
        let pb = unsafe { load_pixel_le(b, x) };
        if ((pa ^ pb) & 0x00FF_FFFF) != 0 {
            return (x + 1) as u16;
        }
    }
    0
}

#[inline(always)]
pub(crate) const fn valid_row_mask(word_idx: usize, bh: usize) -> u64 {
    let base = word_idx * 64;
    if base >= bh {
        0
    } else if bh - base >= 64 {
        u64::MAX
    } else {
        (1u64 << (bh - base)) - 1
    }
}

/// Portable scalar reference for [`BandRepRowKernel::build_side_rep_words`].
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(target_feature = "ssse3", target_feature = "avx2"),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
        ),
    ),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) fn build_side_rep_words_scalar<const IS_LEFT: bool>(
    bounds: &[u16; TILE_H],
    bh: usize,
    sx: u16,
) -> [u64; 4] {
    assert!(bh <= TILE_H);
    let mut words = [0u64; 4];
    for (k, &bound) in bounds.iter().enumerate().take(bh) {
        let rep = if IS_LEFT { bound >= sx } else { bound <= sx };
        if rep {
            words[k >> 6] |= 1u64 << (k & 63);
        }
    }
    words
}

/// Evaluates `(big_rows, rep_rows, has_text)` on one candidate side of a
/// `BigRow` (`bh <= TILE_H`) directly from its `[u64; 4]` row-repeat bitmask
/// via rightmost-contiguous-1-run extraction.
#[inline(always)]
pub(crate) fn eval_rep_words_bigrows(rep_words: [u64; 4], bh: usize) -> (u32, u32, bool) {
    assert!(bh <= TILE_H);
    let mut big_rows = 0u32;
    let mut rep_rows = 0u32;
    let mut has_text = false;
    let mut carry_run = 0u32;

    let n_words = bh.div_ceil(64);
    for w_idx in 0..n_words {
        let valid = valid_row_mask(w_idx, bh);
        let rep = rep_words[w_idx] & valid;
        rep_rows += rep.count_ones();
        let next_bit0 = if w_idx + 1 < n_words {
            rep_words[w_idx + 1] & 1
        } else {
            0
        };
        let rep_next = (rep >> 1) | (next_bit0 << 63);
        let mut active = !(rep | rep_next) & valid;
        if carry_run > 0 && (active & 1) == 0 {
            if carry_run > BAND_REPROW_BIGROW_MAX_H as u32 {
                big_rows += carry_run;
            } else {
                has_text = true;
            }
            carry_run = 0;
        }
        while active != 0 {
            let start = active.trailing_zeros();
            let lsb = active.isolate_lowest_one();
            let carried = active.wrapping_add(lsb);
            let end = if carried == 0 {
                64u32
            } else {
                carried.trailing_zeros()
            };
            active &= carried;
            let mut len = end - start;
            if start == 0 && carry_run > 0 {
                len += carry_run;
                carry_run = 0;
            }
            if end == 64 && w_idx + 1 < n_words {
                carry_run = len;
            } else if len > BAND_REPROW_BIGROW_MAX_H as u32 {
                big_rows += len;
            } else {
                has_text = true;
            }
        }
    }
    if carry_run > 0 {
        if carry_run > BAND_REPROW_BIGROW_MAX_H as u32 {
            big_rows += carry_run;
        } else {
            has_text = true;
        }
    }
    (big_rows, rep_rows, has_text)
}

/// Finds the optimal vertical `x_split` column in
/// `BAND_REPROW_X_SPLIT_MIN_SIDE..=min(tw - BAND_REPROW_X_SPLIT_MIN_SIDE, 255)`
/// for a `BigRow` band (`bh > BAND_REPROW_BIGROW_MAX_H`, `bh <= TILE_H`).
///
/// Returns `0` if no split reduces `BigRow` pixel area by `>= 30%` with at
/// least one side containing text bands (`h <= 48`). Marked `#[inline(never)]`
/// so its `~2.1 KiB` stack arrays never inflate `FilterBandRepRowLeaf`'s hot
/// clean-text frame or trigger stack probes.
///
/// # Safety
/// `band_base` must be valid for `bh` rows of `tw` `Vec4u8` reads at row
/// stride `stride_px` (`stride_px >= tw`, `tw <= u16::MAX as usize`, `bh <= TILE_H`).
#[inline(never)]
pub(crate) unsafe fn find_x_split_fast_with<K: BandRepRowKernel>(
    kernel: K,
    band_base: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    bh: usize,
) -> u8 {
    if tw < BAND_REPROW_X_SPLIT_MIN_SIDE * 2 || bh <= BAND_REPROW_BIGROW_MAX_H || bh > TILE_H {
        return 0;
    }
    let sx_max = (tw - BAND_REPROW_X_SPLIT_MIN_SIDE).min(255);
    if sx_max < BAND_REPROW_X_SPLIT_MIN_SIDE {
        return 0;
    }

    let mut max_sx_left = [0u16; TILE_H];
    let mut min_sx_right = [u16::MAX; TILE_H];
    let mut left_rep = [0u16; 256];
    let mut right_rep = [0u16; 256];

    for k in 1..bh {
        // SAFETY: Caller guarantees `band_base` is valid for `bh` rows of `tw`
        // pixels at stride `stride_px`, and `1 <= k < bh`.
        let (fx, mnr) = unsafe {
            let a = band_base.add(k * stride_px);
            let b = band_base.add((k - 1) * stride_px);
            (
                kernel.row_first_diff_x_rgb(a, b, tw),
                kernel.row_last_diff_end_rgb(a, b, tw),
            )
        };
        max_sx_left[k] = fx;
        min_sx_right[k] = mnr;
        let fl = usize::from(fx).min(sx_max);
        if fl >= BAND_REPROW_X_SPLIT_MIN_SIDE {
            left_rep[fl] += 1;
        }
        let mr = usize::from(mnr);
        if mr <= sx_max {
            right_rep[mr.max(BAND_REPROW_X_SPLIT_MIN_SIDE)] += 1;
        }
    }

    // In-place suffix sum for `left_rep` and prefix sum for `right_rep`.
    let mut acc = 0u16;
    for sx in (BAND_REPROW_X_SPLIT_MIN_SIDE..=sx_max).rev() {
        acc += left_rep[sx];
        left_rep[sx] = acc;
    }
    acc = 0;
    for slot in &mut right_rep[BAND_REPROW_X_SPLIT_MIN_SIDE..=sx_max] {
        acc += *slot;
        *slot = acc;
    }

    // Zero-cost bailout on photos / gradients with zero partial repeated rows.
    if left_rep[BAND_REPROW_X_SPLIT_MIN_SIDE] == 0 && right_rep[sx_max] == 0 {
        return 0;
    }

    let mut peak_sx = 0usize;
    let mut peak_sx2 = 0usize;
    let mut peak_sc = 0u64;
    let mut peak_sc2 = 0u64;
    let cap_rep = (bh / 6).max(2) as u64;
    for sx in BAND_REPROW_X_SPLIT_MIN_SIDE..=sx_max {
        let lr = u64::from(left_rep[sx]);
        let rr = u64::from(right_rep[sx]);
        if lr == 0 && rr == 0 {
            continue;
        }
        let sc = lr.min(cap_rep) * sx as u64 + rr.min(cap_rep) * (tw - sx) as u64;
        if sc > peak_sc {
            peak_sc = sc;
            peak_sx = sx;
        }
        let sc2 = lr * sx as u64 + rr * (tw - sx) as u64;
        if sc2 > peak_sc2 {
            peak_sc2 = sc2;
            peak_sx2 = sx;
        }
    }

    let old_area = (tw * bh) as u64;
    struct XSplitSearch {
        tried: [u64; 4],
        best_sx: usize,
        best_area: u64,
        best_rep_area: u64,
        best_coarse_sx: usize,
        best_coarse_area: u64,
    }
    let mut search = XSplitSearch {
        tried: [0u64; 4],
        best_sx: 0,
        best_area: old_area,
        best_rep_area: 0,
        best_coarse_sx: if peak_sx != 0 {
            peak_sx
        } else {
            BAND_REPROW_X_SPLIT_MIN_SIDE
        },
        best_coarse_area: old_area + 1,
    };

    let eval_cand = |s: &mut XSplitSearch, sx: usize| {
        if !(BAND_REPROW_X_SPLIT_MIN_SIDE..=sx_max).contains(&sx) {
            return;
        }
        let bit = 1u64 << (sx & 63);
        if (s.tried[sx >> 6] & bit) != 0 {
            return;
        }
        if left_rep[sx] == 0 && right_rep[sx] == 0 {
            return;
        }
        s.tried[sx >> 6] |= bit;

        let (bl, rl, tl) = if left_rep[sx] > 0 {
            let words = kernel.build_side_rep_words::<true>(&max_sx_left, bh, sx as u16);
            eval_rep_words_bigrows(words, bh)
        } else {
            (bh as u32, 0, false)
        };
        let (br, rr, tr) = if right_rep[sx] > 0 {
            let words = kernel.build_side_rep_words::<false>(&min_sx_right, bh, sx as u16);
            eval_rep_words_bigrows(words, bh)
        } else {
            (bh as u32, 0, false)
        };

        let new_area = sx as u64 * u64::from(bl) + (tw - sx) as u64 * u64::from(br);
        let rep_area = sx as u64 * u64::from(rl) + (tw - sx) as u64 * u64::from(rr);
        if new_area < s.best_coarse_area {
            s.best_coarse_area = new_area;
            s.best_coarse_sx = sx;
        }
        if (tl || tr) && new_area * 10 <= old_area * 7 {
            let better = s.best_sx == 0
                || new_area < s.best_area
                || (new_area == s.best_area
                    && (rep_area > s.best_rep_area
                        || (rep_area == s.best_rep_area && (sx & 7) == 0 && (s.best_sx & 7) != 0)));
            if better {
                s.best_sx = sx;
                s.best_area = new_area;
                s.best_rep_area = rep_area;
            }
        }
    };

    let mut sx = BAND_REPROW_X_SPLIT_MIN_SIDE;
    while sx <= sx_max {
        eval_cand(&mut search, sx);
        sx += 8;
    }
    if peak_sx != 0 {
        eval_cand(&mut search, peak_sx);
    }
    if peak_sx2 != 0 {
        eval_cand(&mut search, peak_sx2);
    }

    let centers = [
        if search.best_sx != 0 {
            search.best_sx
        } else {
            search.best_coarse_sx
        },
        peak_sx,
    ];
    for c in centers {
        if c < BAND_REPROW_X_SPLIT_MIN_SIDE {
            continue;
        }
        let lo = c.saturating_sub(7).max(BAND_REPROW_X_SPLIT_MIN_SIDE);
        let hi = (c + 7).min(sx_max);
        for cand in lo..=hi {
            eval_cand(&mut search, cand);
        }
    }

    search.best_sx as u8
}

/// Portable scalar column-major `_SC` encoder for columns `x_start..tw` of a
/// small band (`1 <= bh <= pad_h <= BAND_REPROW_BIGROW_MAX_H`), writing active
/// columns into `dst` and setting blank bits in `mask_out` (preserving bits
/// `< x_start` and zeroing all trailing bits `>= tw`).
///
/// When `SUB_BG` is `false` (stateless), subtracts `SubGreen(ref[x])` and
/// zero-pads `bh..pad_h`. When `SUB_BG` is `true` (dict mode), `solid_rgb` is
/// `dict_bg`, active columns subtract `SubGreen(dict_bg)`, and `bh..pad_h`
/// pads with `SubGreen(ref[x]) - SubGreen(dict_bg)` (`pTmpl`).
///
/// # Safety
/// Caller must ensure:
/// - `x_start <= tw`, `1 <= bh <= pad_h <= BAND_REPROW_BIGROW_MAX_H`, and `stride_px >= tw`.
/// - `src_base` is valid for `bh` rows of `tw` `Vec4u8` reads at row stride `stride_px`.
/// - `tmpl_row`, if `Some(p)`, is valid for `tw` `Vec4u8` reads.
/// - `mask_out.len() == tw.div_ceil(8)` and `dst.len() >= (tw - x_start) * pad_h * 3`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_sc_band_tail_scalar<const SUB_BG: bool>(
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
    let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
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
        let sub_sg = if SUB_BG { dict_sg } else { ref_sg };
        for k in 0..bh {
            // SAFETY: `k < bh`, `x < tw`, and `src_base` is valid for `bh` rows at `stride_px`.
            let p_bytes = unsafe { load_pixel_le(src_base, k * stride_px + x) }.to_le_bytes();
            let px_sg = subgreen_fwd_rgb(p_bytes[0], p_bytes[1], p_bytes[2]);
            dst[out_pos] = px_sg[0].wrapping_sub(sub_sg[0]);
            dst[out_pos + 1] = px_sg[1].wrapping_sub(sub_sg[1]);
            dst[out_pos + 2] = px_sg[2].wrapping_sub(sub_sg[2]);
            out_pos += 3;
        }
        if pad_h > bh {
            if SUB_BG {
                let p0 = ref_sg[0].wrapping_sub(dict_sg[0]);
                let p1 = ref_sg[1].wrapping_sub(dict_sg[1]);
                let p2 = ref_sg[2].wrapping_sub(dict_sg[2]);
                for _ in bh..pad_h {
                    dst[out_pos] = p0;
                    dst[out_pos + 1] = p1;
                    dst[out_pos + 2] = p2;
                    out_pos += 3;
                }
            } else {
                let pad_bytes = (pad_h - bh) * 3;
                dst[out_pos..out_pos + pad_bytes].fill(0);
                out_pos += pad_bytes;
            }
        }
    }

    out_pos
}

/// Out-of-line cold wrapper around [`encode_sc_band_tail_scalar`] so SIMD
/// kernels do not inline scalar tail code into their hot loops.
///
/// # Safety
/// Identical to [`encode_sc_band_tail_scalar`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_sc_band_tail_cold<const SUB_BG: bool>(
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
    // SAFETY: Caller upholds all preconditions of `encode_sc_band_tail_scalar`.
    unsafe {
        encode_sc_band_tail_scalar::<SUB_BG>(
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
pub(crate) unsafe fn decode_sc_band_tail_scalar<const SUB_BG: bool>(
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
    let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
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

        let add_sg = if SUB_BG {
            dict_sg
        } else {
            subgreen_fwd_rgb(ref_px.0, ref_px.1, ref_px.2)
        };
        let col = &src[in_pos..in_pos + col_b];
        for k in 0..bh {
            let sg = [
                col[k * 3].wrapping_add(add_sg[0]),
                col[k * 3 + 1].wrapping_add(add_sg[1]),
                col[k * 3 + 2].wrapping_add(add_sg[2]),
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

/// Out-of-line cold wrapper around [`decode_sc_band_tail_scalar`] so SIMD
/// kernels do not inline scalar tail code into their hot loops.
///
/// # Safety
/// Identical to [`decode_sc_band_tail_scalar`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn decode_sc_band_tail_cold<const SUB_BG: bool>(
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
    // SAFETY: Caller upholds all preconditions of `decode_sc_band_tail_scalar`.
    unsafe {
        decode_sc_band_tail_scalar::<SUB_BG>(
            src, mask_in, dst_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb, x_start,
        )
    }
}

/// Extracts and encodes the optional alpha plane for a `BandRepRow` tile.
#[cfg(feature = "encode")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn encode_band_reprow_alpha<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    n_px: usize,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> AlphaChannel {
    if !HAS_ALPHA {
        return AlphaChannel::Omitted;
    }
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
    finish_alpha_channel(alpha_enc.const_alpha(), n_px, fast_link, state)
}

/// Computes the `[u64; 4]` row-repeat bitmask (`ry in 1..th`) for `rect`
/// inside `img`, issuing L1 prefetches when the frame stride exceeds the tile.
#[inline(always)]
pub(crate) fn compute_tile_rep_words<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
) -> [u64; 4] {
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
            prefetch::row_t0(
                img.row_ptr(y0 + ry + prefetch::PHASE_B_ROW_LOOKAHEAD)
                    .wrapping_add(x0)
                    .cast::<u8>(),
                tw * 4,
            );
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
    rep_words
}

#[cfg(feature = "encode")]
#[inline(always)]
pub(crate) fn filter_band_reprow_leaf_with<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    let stride_px = img.stride();
    let rep_words = compute_tile_rep_words(kernel, img, rect);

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
            kernel.encode_sc_band::<false>(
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
    let color = state.compress_band_reprow_bgr(sp, fast_link);
    let alpha = encode_band_reprow_alpha::<K, HAS_ALPHA>(
        kernel, img, x0, y0, tw, th, n_px, fast_link, state,
    );

    LeafPayload::BandRepRow {
        dict_id: 0,
        is_rep: plan.to_is_rep_bytes(th),
        fallback_bg,
        color,
        alpha,
    }
}

/// Encodes one half `[sub_x0..sub_x0 + sw) x [by0..by0 + bh)` of a split
/// dict-mode `BigRow` (`bh > 48`, 1-level split, no nested `x_split`) into
/// `out_buf[out_start..]`, sizing `out_buf` to the half's tight `sub_plan`
/// bound rather than the worst-case framing upper bound.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn encode_split_bigrow_half_dict<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    sub_x0: usize,
    sub_y0: usize,
    sw: usize,
    bh: usize,
    meta: BandDictMeta,
    sg_dict: [u8; 3],
    out_buf: &mut Vec<u8>,
    out_start: usize,
) -> usize {
    let stride_px = img.stride();
    let mut sub_rep_words = [0u64; 4];
    for ry in 1..bh {
        // SAFETY: Caller verified `sub_x0 + sw <= img.width()` and `sub_y0 + bh <= img.height()`.
        let eq = unsafe {
            let cur = img.row_ptr(sub_y0 + ry).add(sub_x0);
            let prev = img.row_ptr(sub_y0 + ry - 1).add(sub_x0);
            kernel.rows_eq_rgb(cur, prev, sw)
        };
        if eq {
            sub_rep_words[ry >> 6] |= 1u64 << (ry & 63);
        }
    }

    let sub_plan =
        BandRepRowPlan::from_rep_words_dict(sw, bh, sub_rep_words, meta.dict_pad_h, false);
    let is_rep_bytes = bh.div_ceil(8);
    let needed = out_start + is_rep_bytes + sub_plan.max_stream_len;
    ensure_len(out_buf, needed);
    let out = &mut out_buf[out_start..needed];
    let mut rep_raw = [0u8; 32];
    for i in 0..4 {
        rep_raw[i * 8..(i + 1) * 8].copy_from_slice(&sub_rep_words[i].to_le_bytes());
    }
    out[..is_rep_bytes].copy_from_slice(&rep_raw[..is_rep_bytes]);
    let mut sp = is_rep_bytes;

    let row_b = sw * 3;
    for (w_idx, &word) in sub_plan.tmpl_words.iter().enumerate() {
        let base = w_idx * 64;
        let mut bits = word;
        while bits != 0 {
            let ry = base + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            kernel.bgra_to_subgreen_bgr3_subbg(
                img.sub_row(sub_y0 + ry, sub_x0, sw),
                &mut out[sp..sp + row_b],
                sg_dict,
            );
            sp += row_b;
        }
    }

    let mask_bytes = sw.div_ceil(8);
    let masks_start = sp;
    sp += sub_plan.n_small * mask_bytes;

    let mut small_idx = 0usize;
    for &sb in sub_plan.bands() {
        let sby0 = sb.y0 as usize;
        let sbh = sb.h as usize;
        if sbh > BAND_REPROW_BIGROW_MAX_H {
            for k in 0..sbh {
                kernel.bgra_to_subgreen_bgr3_subbg(
                    img.sub_row(sub_y0 + sby0 + k, sub_x0, sw),
                    &mut out[sp..sp + row_b],
                    sg_dict,
                );
                sp += row_b;
            }
            continue;
        }
        // SAFETY: `sby0 + sbh <= bh` and `sub_y0 + bh <= img.height()`.
        let tmpl_row = unsafe {
            if sby0 > 0 {
                Some(img.row_ptr(sub_y0 + sby0 - 1).add(sub_x0))
            } else if sby0 + sbh < bh {
                Some(img.row_ptr(sub_y0 + sby0 + sbh).add(sub_x0))
            } else {
                None
            }
        };
        let (head, tail) = out.split_at_mut(sp);
        let mask_off = masks_start + small_idx * mask_bytes;
        let band_mask = &mut head[mask_off..mask_off + mask_bytes];
        // SAFETY: `src_base` covers `sbh` rows of `sw` pixels at `stride_px`,
        // `tmpl_row` covers `sw` pixels, `band_mask.len() == mask_bytes`, and
        // `out` has len `== sub_plan.max_stream_len + is_rep_bytes`.
        let written = unsafe {
            let src_base = img.row_ptr(sub_y0 + sby0).add(sub_x0);
            kernel.encode_sc_band::<true>(
                src_base,
                stride_px,
                sw,
                sbh,
                sb.pad_h as usize,
                tmpl_row,
                meta.dict_bg,
                band_mask,
                tail,
            )
        };
        sp += written;
        small_idx += 1;
    }

    sp
}

/// Encodes a dict-mode (`BRep_DPTmplSC_DB_XS`) `BigRow` band (`bh > 48`) into
/// `out_buf[out_start..]`. When `precomputed_sx` is `Some(sx)`, skips
/// re-running `find_x_split_fast_with`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn encode_bigrow_dict<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    band_y0: usize,
    tw: usize,
    bh: usize,
    meta: BandDictMeta,
    sg_dict: [u8; 3],
    precomputed_sx: Option<u8>,
    out_buf: &mut Vec<u8>,
    out_start: usize,
) -> usize {
    let stride_px = img.stride();
    let sx = match precomputed_sx {
        Some(sx) => sx,
        // SAFETY: Caller verified `x0 + tw <= img.width()` and `band_y0 + bh <= img.height()`.
        None => unsafe {
            let band_base = img.row_ptr(band_y0).add(x0);
            find_x_split_fast_with(kernel, band_base, stride_px, tw, bh)
        },
    };
    let mut sp = 1usize;
    if sx == 0 {
        let row_b = tw * 3;
        let needed = out_start + 1 + bh * row_b;
        ensure_len(out_buf, needed);
        let out = &mut out_buf[out_start..needed];
        out[0] = 0;
        for k in 0..bh {
            kernel.bgra_to_subgreen_bgr3_subbg(
                img.sub_row(band_y0 + k, x0, tw),
                &mut out[sp..sp + row_b],
                sg_dict,
            );
            sp += row_b;
        }
    } else {
        ensure_len(out_buf, out_start + 1);
        out_buf[out_start] = sx;
        let w0 = usize::from(sx);
        let w1 = tw - w0;
        sp += encode_split_bigrow_half_dict(
            kernel,
            img,
            x0,
            band_y0,
            w0,
            bh,
            meta,
            sg_dict,
            out_buf,
            out_start + sp,
        );
        sp += encode_split_bigrow_half_dict(
            kernel,
            img,
            x0 + w0,
            band_y0,
            w1,
            bh,
            meta,
            sg_dict,
            out_buf,
            out_start + sp,
        );
    }
    sp
}

/// Encodes a tile's dict-mode (`BRep_DPTmplSC_DB_XS`) color stream from
/// precomputed `rep_words` into `out_buf` and returns `(stream_len, uses_dict)`.
///
/// When the tile has zero small bands (`plan.n_small == 0`) and no `BigRow`
/// band splits on `x_split`, there are zero `_SC` ink columns in the tile, so
/// this encodes a stateless `SubGreen` stream and returns `uses_dict = false`
/// so callers skip text-dictionary `CDict` compression (`dict_id = 0`).
#[inline(always)]
pub(crate) fn encode_band_reprow_dict_stream_from_rep_words<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    rep_words: [u64; 4],
    meta: BandDictMeta,
    out_buf: &mut Vec<u8>,
) -> (usize, bool) {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = img.assert_rect_in_bounds(rect);
    assert!(n_px > 0 && n_px <= TILE_PIXELS && th <= TILE_H);
    let stride_px = img.stride();

    let plan = BandRepRowPlan::from_rep_words_dict(tw, th, rep_words, meta.dict_pad_h, true);
    const MAX_BIGROWS_PER_TILE: usize = TILE_H / (BAND_REPROW_BIGROW_MAX_H + 1) + 1;
    let mut precomputed_bigrow_sxs = [0u8; MAX_BIGROWS_PER_TILE];
    let has_precomputed_sxs = if plan.n_small == 0 {
        let mut any_split = false;
        for (idx, &b) in plan.bands().iter().enumerate() {
            let bh = b.h as usize;
            assert!(bh > BAND_REPROW_BIGROW_MAX_H && idx < MAX_BIGROWS_PER_TILE);
            // SAFETY: `y0 + b.y0 + bh <= y0 + th <= img.height()` and `x0 + tw <= img.width()`.
            let sx = unsafe {
                let band_base = img.row_ptr(y0 + b.y0 as usize).add(x0);
                find_x_split_fast_with(kernel, band_base, stride_px, tw, bh)
            };
            precomputed_bigrow_sxs[idx] = sx;
            any_split |= sx != 0;
        }
        if !any_split {
            let st_plan = BandRepRowPlan::from_rep_words(tw, th, rep_words);
            assert!(!st_plan.needs_fallback_bg && st_plan.n_small == 0);
            ensure_len(out_buf, st_plan.max_stream_len);
            let out = &mut out_buf[..st_plan.max_stream_len];
            let row_b = tw * 3;
            let mut sp = 0usize;
            for (w_idx, &word) in st_plan.tmpl_words.iter().enumerate() {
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
            for &b in st_plan.bands() {
                let by0 = b.y0 as usize;
                let bh = b.h as usize;
                for k in 0..bh {
                    kernel.bgra_to_subgreen_bgr3::<false>(
                        img.sub_row(y0 + by0 + k, x0, tw),
                        &mut out[sp..sp + row_b],
                        &mut [],
                    );
                    sp += row_b;
                }
            }
            assert!(sp >= st_plan.min_stream_len && sp <= st_plan.max_stream_len);
            return (sp, false);
        }
        true
    } else {
        false
    };

    let sg_dict = subgreen_fwd_rgb(meta.dict_bg[0], meta.dict_bg[1], meta.dict_bg[2]);
    let row_b = tw * 3;
    let mask_bytes = tw.div_ceil(8);
    // Size `out_buf` tightly: when `big_rows > 0`, `plan.max_stream_len` uses
    // the adversarial worst-case `x_split` wire validation bound (~1-2 MiB),
    // whereas real tiles stay within the worker's pre-allocated 192 KiB buffer.
    let initial_len = if plan.big_rows == 0 {
        plan.max_stream_len
    } else {
        plan.n_tmpl * row_b + plan.n_small * mask_bytes
    };
    ensure_len(out_buf, initial_len);
    let mut sp = 0usize;

    // 1. Emit template rows (`SubGreen(BGR) - sg_dict`).
    for (w_idx, &word) in plan.tmpl_words.iter().enumerate() {
        let base = w_idx * 64;
        let mut bits = word;
        while bits != 0 {
            let ry = base + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            kernel.bgra_to_subgreen_bgr3_subbg(
                img.sub_row(y0 + ry, x0, tw),
                &mut out_buf[sp..sp + row_b],
                sg_dict,
            );
            sp += row_b;
        }
    }

    // 2. Reserve per-small-band column blank bitmasks.
    let masks_start = sp;
    sp += plan.n_small * mask_bytes;

    // 3. Emit active bands (`BigRow` with optional 1-level `x_split`; small bands `_SC`).
    let mut small_idx = 0usize;
    let mut big_idx = 0usize;
    for &b in plan.bands() {
        let by0 = b.y0 as usize;
        let bh = b.h as usize;
        if bh > BAND_REPROW_BIGROW_MAX_H {
            let pre_sx = has_precomputed_sxs.then(|| precomputed_bigrow_sxs[big_idx]);
            big_idx += 1;
            sp += encode_bigrow_dict(
                kernel,
                img,
                x0,
                y0 + by0,
                tw,
                bh,
                meta,
                sg_dict,
                pre_sx,
                out_buf,
                sp,
            );
            continue;
        }

        let max_band_bytes = (b.pad_h as usize) * row_b;
        ensure_len(out_buf, sp + max_band_bytes);
        // SAFETY: `by0 + bh <= th` and `img.assert_rect_in_bounds(rect)` verified bounds.
        let tmpl_row = unsafe {
            if by0 > 0 {
                Some(img.row_ptr(y0 + by0 - 1).add(x0))
            } else if by0 + bh < th {
                Some(img.row_ptr(y0 + by0 + bh).add(x0))
            } else {
                None
            }
        };
        let (head, tail) = out_buf.split_at_mut(sp);
        let mask_off = masks_start + small_idx * mask_bytes;
        let band_mask = &mut head[mask_off..mask_off + mask_bytes];
        // SAFETY: `src_base`, `tmpl_row`, `band_mask`, and `tail` satisfy `encode_sc_band`.
        let written = unsafe {
            let src_base = img.row_ptr(y0 + by0).add(x0);
            kernel.encode_sc_band::<true>(
                src_base,
                stride_px,
                tw,
                bh,
                b.pad_h as usize,
                tmpl_row,
                meta.dict_bg,
                band_mask,
                &mut tail[..max_band_bytes],
            )
        };
        sp += written;
        small_idx += 1;
    }

    assert!(sp >= plan.min_stream_len && sp <= plan.max_stream_len);
    (sp, true)
}

/// Encodes a tile's dict-mode (`BRep_DPTmplSC_DB_XS`) color stream into
/// `out_buf` and returns `(rep_words, stream_len, uses_dict)`.
#[inline(always)]
pub(crate) fn encode_band_reprow_dict_stream_with<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    meta: BandDictMeta,
    out_buf: &mut Vec<u8>,
) -> ([u64; 4], usize, bool) {
    let rep_words = compute_tile_rep_words(kernel, img, rect);
    let (sp, uses_dict) =
        encode_band_reprow_dict_stream_from_rep_words(kernel, img, rect, rep_words, meta, out_buf);
    (rep_words, sp, uses_dict)
}

/// Out-of-line background pre-probe for multi-dictionary sessions
/// (`pool.len() > 1`): keeps the 632-byte `BandRepRowPlan` probe and Sobol
/// sampling out of `FilterBandRepRowDictLeaf`'s hot stack frame.
#[cfg(feature = "encode")]
#[inline(never)]
fn maybe_select_alt_dict_by_bg<'a>(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    rep_words: [u64; 4],
    dict: &'a ServerBandDict,
    pool: &'a [Arc<ServerBandDict>],
) -> (&'a ServerBandDict, bool) {
    if !pool
        .iter()
        .any(|d| d.dict_id() != dict.dict_id() && d.meta().dict_bg != dict.meta().dict_bg)
    {
        return (dict, false);
    }
    let probe_plan =
        BandRepRowPlan::from_rep_words_dict(rect.w as usize, rect.h as usize, rep_words, 0, false);
    if probe_plan.n_small == 0 {
        return (dict, false);
    }
    let (tile_bg, _) = find_dominant_bg_sobol64_with_count(img, rect);
    let bg_l1 = |a: [u8; 3], b: [u8; 3]| -> u16 {
        u16::from(a[0].abs_diff(b[0]))
            + u16::from(a[1].abs_diff(b[1]))
            + u16::from(a[2].abs_diff(b[2]))
    };
    let prim_dist = bg_l1(tile_bg, dict.meta().dict_bg);
    if prim_dist > 0
        && pool.iter().any(|d| {
            d.dict_id() != dict.dict_id()
                && bg_l1(tile_bg, d.meta().dict_bg).saturating_add(24) < prim_dist
        })
    {
        if let Some(alt) = select_best_pool_dict_for_tile(img, rect, rep_words, dict, pool) {
            return (alt, true);
        }
        return (dict, true);
    }
    (dict, false)
}

/// Encodes a non-palette `Sel_S8`-selected text/UI tile using dict-mode
/// `BRep_DPTmplSC_DB_XS` compressed against `dict` (or a better-matching
/// dictionary from `pool` when the tile's background matches another pooled
/// dictionary or compression under `dict` is poor), falling back transparently
/// to stateless `BandRepRow` (`dict_id = 0`) on `BigRow`-only unsplit tiles.
#[cfg(feature = "encode")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_band_reprow_leaf_dict_with<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    dict: &ServerBandDict,
    pool: &[Arc<ServerBandDict>],
    wan_mode: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    const POST_PROBE_MIN_BYTES: usize = 1536;

    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;

    let rep_words = compute_tile_rep_words(kernel, img, rect);
    let (mut chosen, probed_pool) = if pool.len() > 1 {
        maybe_select_alt_dict_by_bg(img, rect, rep_words, dict, pool)
    } else {
        (dict, false)
    };

    // Single textual call site for `encode_band_reprow_dict_stream_from_rep_words`
    // so LLVM never doubles SIMD IR size or outlines `bgra_to_subgreen_bgr3_impl`.
    // Attempt 1 runs only for same-background dual-font fallback when compression
    // under `primary` is weak (`< 8:1` on `>= 1.5 KiB`) and a pool probe finds a
    // strictly better-matching alternate dictionary.
    let mut attempt = 0usize;
    let mut prev_best: Option<(u32, EncodedBytes)> = None;
    let (dict_id, color) = loop {
        let (sp, uses_dict) = encode_band_reprow_dict_stream_from_rep_words(
            kernel,
            img,
            rect,
            rep_words,
            chosen.meta(),
            &mut state.filt_bgr,
        );
        let (cur_dict_id, cur_color) = if uses_dict {
            (
                chosen.dict_id(),
                state.compress_band_reprow_with_dict(sp, chosen.cdict_for_mode(wan_mode)),
            )
        } else {
            (0, state.compress_band_reprow_bgr(sp, fast_link))
        };
        if attempt == 0 {
            let try_alt = pool.len() > 1
                && !probed_pool
                && uses_dict
                && chosen.dict_id() == dict.dict_id()
                && cur_color.len() >= POST_PROBE_MIN_BYTES
                && cur_color.len() * 8 > sp;
            if try_alt
                && let Some(alt) = select_best_pool_dict_for_tile(img, rect, rep_words, dict, pool)
            {
                prev_best = Some((cur_dict_id, cur_color));
                chosen = alt;
                attempt = 1;
                continue;
            }
            break (cur_dict_id, cur_color);
        }
        let (prev_dict_id, prev_color) = prev_best.expect("attempt 0 always populates prev_best");
        if uses_dict && cur_color.len() < prev_color.len() {
            break (cur_dict_id, cur_color);
        }
        break (prev_dict_id, prev_color);
    };

    let alpha = encode_band_reprow_alpha::<K, HAS_ALPHA>(
        kernel, img, x0, y0, tw, th, n_px, fast_link, state,
    );

    LeafPayload::BandRepRow {
        dict_id,
        is_rep: BandRepRowPlan::encode_is_rep_words(rep_words, th),
        fallback_bg: None,
        color,
        alpha,
    }
}

#[cfg(feature = "encode")]
struct FilterBandRepRowLeaf<'a, 'b, const HAS_ALPHA: bool> {
    img: ImagePointer<'b, Vec4u8>,
    rect: TileRect,
    fast_link: bool,
    state: &'a mut CompressorWorkerState,
}

#[cfg(feature = "encode")]
impl<const HAS_ALPHA: bool> WithRowKernel for FilterBandRepRowLeaf<'_, '_, HAS_ALPHA> {
    type Output = LeafPayload;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> LeafPayload {
        filter_band_reprow_leaf_with::<K, HAS_ALPHA>(
            kernel,
            self.img,
            self.rect,
            self.fast_link,
            self.state,
        )
    }
}

/// Dispatches [`filter_band_reprow_leaf_with`] out-of-line on `tier`.
#[cfg(feature = "encode")]
pub(super) fn filter_band_reprow_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    tier.dispatch_out_of_line(FilterBandRepRowLeaf::<HAS_ALPHA> {
        img,
        rect,
        fast_link,
        state,
    })
}

#[cfg(feature = "encode")]
struct FilterBandRepRowDictLeaf<'a, 'b, 'c, const HAS_ALPHA: bool> {
    img: ImagePointer<'b, Vec4u8>,
    rect: TileRect,
    dict: &'c ServerBandDict,
    pool: &'c [Arc<ServerBandDict>],
    wan_mode: bool,
    fast_link: bool,
    state: &'a mut CompressorWorkerState,
}

#[cfg(feature = "encode")]
impl<const HAS_ALPHA: bool> WithRowKernel for FilterBandRepRowDictLeaf<'_, '_, '_, HAS_ALPHA> {
    type Output = LeafPayload;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> LeafPayload {
        filter_band_reprow_leaf_dict_with::<K, HAS_ALPHA>(
            kernel,
            self.img,
            self.rect,
            self.dict,
            self.pool,
            self.wan_mode,
            self.fast_link,
            self.state,
        )
    }
}

/// Dispatches [`filter_band_reprow_leaf_dict_with`] out-of-line on `tier`.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(super) fn filter_band_reprow_leaf_dict<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    dict: &ServerBandDict,
    pool: &[Arc<ServerBandDict>],
    wan_mode: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    tier.dispatch_out_of_line(FilterBandRepRowDictLeaf::<HAS_ALPHA> {
        img,
        rect,
        dict,
        pool,
        wan_mode,
        fast_link,
        state,
    })
}

/// Decodes one half of a pre-validated split dict-mode `BigRow` (`bh > 48`,
/// `STREAM = false`). Returns exact bytes consumed from `stream`.
#[cfg(feature = "decode")]
#[inline(always)]
fn decode_split_bigrow_half_dict<K: RowKernel>(
    kernel: K,
    meta: BandDictMeta,
    sg_dict: [u8; 3],
    stream: &[u8],
    band_scratch: &mut [MaybeUninit<Vec4u8>],
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
) -> usize {
    let sw = dst.width();
    let bh = dst.height();
    let is_rep_len = bh.div_ceil(8);
    let sub_plan =
        BandRepRowPlan::from_wire_bytes_dict(sw, bh, &stream[..is_rep_len], meta.dict_pad_h, false)
            .expect("split BigRow sub_is_rep was pre-validated");
    let body = &stream[is_rep_len..];
    let row_b = sw * 3;
    let mask_bytes = sw.div_ceil(8);
    let masks_start = sub_plan.n_tmpl * row_b;
    let mut tmpl_sp = 0usize;
    let mut band_sp = masks_start + sub_plan.n_small * mask_bytes;

    let (tmpl_buf, small_buf) = band_scratch.split_at_mut(sw);
    let mut tmpl_ready = false;
    let mut preloaded_next_tmpl = false;

    let bands = sub_plan.bands();
    let mut band_idx = 0usize;
    let mut small_idx = 0usize;
    let mut ry = 0usize;

    while ry < bh {
        if band_idx < bands.len() && bands[band_idx].y0 as usize == ry {
            let sb = bands[band_idx];
            let sbh = sb.h as usize;
            band_idx += 1;

            if sbh > BAND_REPROW_BIGROW_MAX_H {
                for k in 0..sbh {
                    let dst_row = dst.row_mut(ry + k);
                    // SAFETY: `STREAM = false` imposes no alignment requirement.
                    unsafe {
                        kernel.subgreen_bgr3_addbg_to_bgra::<false>(
                            &body[band_sp..band_sp + row_b],
                            sg_dict,
                            dst_row,
                        );
                    }
                    band_sp += row_b;
                }
                ry += sbh;
                continue;
            }

            let tmpl_ptr = if ry > 0 {
                assert!(tmpl_ready);
                Some(tmpl_buf.as_ptr().cast::<Vec4u8>())
            } else if ry + sbh < bh {
                // SAFETY: `STREAM = false` imposes no alignment requirement.
                unsafe {
                    kernel.subgreen_bgr3_addbg_to_bgra::<false>(
                        &body[tmpl_sp..tmpl_sp + row_b],
                        sg_dict,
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
            let band_mask = &body[mask_off..mask_off + mask_bytes];
            small_idx += 1;

            // SAFETY: `small_buf` has at least `sw * sbh` elements disjoint from
            // `tmpl_buf`; `band_mask` and `body` length were pre-validated.
            let consumed = unsafe {
                kernel.decode_sc_band::<true>(
                    &body[band_sp..],
                    band_mask,
                    small_buf.as_mut_ptr(),
                    sw,
                    sw,
                    sbh,
                    sb.pad_h as usize,
                    tmpl_ptr,
                    meta.dict_bg,
                )
            };
            band_sp += consumed;

            // SAFETY: `decode_sc_band::<true>` initialized `small_buf[..sw * sbh]`.
            let band_init =
                unsafe { slice::from_raw_parts(small_buf.as_ptr().cast::<Vec4u8>(), sw * sbh) };
            for k in 0..sbh {
                let src_row = &band_init[k * sw..(k + 1) * sw];
                dst.row_mut(ry + k).write_copy_of_slice(src_row);
            }
            ry += sbh;
        } else {
            assert!((sub_plan.tmpl_words[ry >> 6] & (1u64 << (ry & 63))) != 0);
            if preloaded_next_tmpl {
                preloaded_next_tmpl = false;
            } else {
                // SAFETY: `STREAM = false` imposes no alignment requirement.
                unsafe {
                    kernel.subgreen_bgr3_addbg_to_bgra::<false>(
                        &body[tmpl_sp..tmpl_sp + row_b],
                        sg_dict,
                        tmpl_buf,
                    );
                }
                tmpl_sp += row_b;
            }
            tmpl_ready = true;

            // SAFETY: `tmpl_buf[..sw]` was just initialized above.
            let tmpl_init =
                unsafe { slice::from_raw_parts(tmpl_buf.as_ptr().cast::<Vec4u8>(), sw) };
            let mut run_end = ry + 1;
            while run_end < bh && (sub_plan.rep_words[run_end >> 6] & (1u64 << (run_end & 63))) != 0
            {
                run_end += 1;
            }
            for r in ry..run_end {
                dst.row_mut(r).write_copy_of_slice(tmpl_init);
            }
            ry = run_end;
        }
    }

    assert_eq!(tmpl_sp, masks_start);
    is_rep_len + band_sp
}

/// Single-pass top-to-bottom streaming decoder for [`LeafPayload::BandRepRow`]
/// (both stateless `SUB_BG = false` and dict-backed `SUB_BG = true`).
///
/// Decodes each template row once into L1d-hot `band_scratch[..tw]` and each
/// small `_SC` band (`bh <= 48`) into contiguous L1d/L2-hot
/// `band_scratch[tw..tw + tw * bh]`, then emits every row linearly into `dst`
/// (`vmovntdq` non-temporal stores when `STREAM == true`, zero reads from `dst`,
/// zero strided cache-line/TLB thrashing). Non-split `BigRow` (`bh > 48`)
/// bands decode directly into `dst`; dict-mode split `BigRow` bands (`sx != 0`,
/// always `STREAM == false`) decode both halves via `band_scratch`.
///
/// # Safety
/// When `STREAM` is `true`, every row pointer in `dst` must be aligned to
/// `K::STREAM_ALIGN`, `dst.width().is_multiple_of(16)` must hold, no split
/// `BigRow` (`sx != 0`) may be present, and the caller must execute
/// [`crate::filtering::RowDiffKernel::fence_stream`] before reading `dst`.
#[cfg(feature = "decode")]
#[inline(always)]
unsafe fn unfilter_band_reprow_rows_with<K: RowKernel, const STREAM: bool, const SUB_BG: bool>(
    kernel: K,
    plan: &BandRepRowPlan,
    solid_rgb: [u8; 3],
    dict_pad_h: u8,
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
    let sg_dict = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);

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
                if SUB_BG {
                    let sx = usize::from(stream[band_sp]);
                    band_sp += 1;
                    if sx != 0 {
                        assert!(!STREAM);
                        let meta = BandDictMeta {
                            dict_bg: solid_rgb,
                            dict_pad_h,
                        };
                        let w0 = sx;
                        let w1 = tw - w0;
                        band_sp += decode_split_bigrow_half_dict(
                            kernel,
                            meta,
                            sg_dict,
                            &stream[band_sp..],
                            band_scratch,
                            dst.sub_tile_mut(0, ry, w0, bh),
                        );
                        band_sp += decode_split_bigrow_half_dict(
                            kernel,
                            meta,
                            sg_dict,
                            &stream[band_sp..],
                            band_scratch,
                            dst.sub_tile_mut(w0, ry, w1, bh),
                        );
                        // Split `BigRow` reused `band_scratch[..tw]`; if a subsequent
                        // row is a template row it will refresh `band_scratch[..tw]`
                        // before any later small band can read it.
                        tmpl_ready = false;
                        ry += bh;
                        continue;
                    }
                }
                for k in 0..bh {
                    let dst_row = dst.row_mut(ry + k);
                    // SAFETY: Caller guarantees `STREAM_ALIGN` and `tw % 16 == 0`
                    // when `STREAM` is `true`.
                    unsafe {
                        if SUB_BG {
                            kernel.subgreen_bgr3_addbg_to_bgra::<STREAM>(
                                &stream[band_sp..band_sp + row_b],
                                sg_dict,
                                dst_row,
                            );
                        } else {
                            kernel.subgreen_bgr3_to_bgra::<STREAM, true>(
                                &stream[band_sp..band_sp + row_b],
                                &[],
                                0xFF,
                                dst_row,
                            );
                        }
                    }
                    band_sp += row_b;
                }
                ry += bh;
                continue;
            }

            let (tmpl_buf, small_buf) = band_scratch.split_at_mut(tw);
            let tmpl_ptr = if ry > 0 {
                assert!(tmpl_ready);
                Some(tmpl_buf.as_ptr().cast::<Vec4u8>())
            } else if ry + bh < th {
                // Leading active band (`y0 == 0, bh < th`) references row `bh`,
                // which is the first template row stored at `stream[0..row_b]`.
                // SAFETY: `STREAM = false` requires no extra alignment.
                unsafe {
                    if SUB_BG {
                        kernel.subgreen_bgr3_addbg_to_bgra::<false>(
                            &stream[tmpl_sp..tmpl_sp + row_b],
                            sg_dict,
                            tmpl_buf,
                        );
                    } else {
                        kernel.subgreen_bgr3_to_bgra::<false, true>(
                            &stream[tmpl_sp..tmpl_sp + row_b],
                            &[],
                            0xFF,
                            tmpl_buf,
                        );
                    }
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
                kernel.decode_sc_band::<SUB_BG>(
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

            // SAFETY: `decode_sc_band` initialized `small_buf[..tw * bh]`.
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
            let tmpl_buf = &mut band_scratch[..tw];
            assert!((plan.tmpl_words[ry >> 6] & (1u64 << (ry & 63))) != 0);
            if preloaded_next_tmpl {
                preloaded_next_tmpl = false;
            } else {
                // SAFETY: `STREAM = false` requires no extra alignment.
                unsafe {
                    if SUB_BG {
                        kernel.subgreen_bgr3_addbg_to_bgra::<false>(
                            &stream[tmpl_sp..tmpl_sp + row_b],
                            sg_dict,
                            tmpl_buf,
                        );
                    } else {
                        kernel.subgreen_bgr3_to_bgra::<false, true>(
                            &stream[tmpl_sp..tmpl_sp + row_b],
                            &[],
                            0xFF,
                            tmpl_buf,
                        );
                    }
                }
                tmpl_sp += row_b;
            }
            tmpl_ready = true;

            // SAFETY: `tmpl_buf[..tw]` was just initialized above.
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

#[cfg(feature = "decode")]
struct UnfilterBandRepRowRows<'a, const STREAM: bool, const SUB_BG: bool> {
    plan: &'a BandRepRowPlan,
    solid_rgb: [u8; 3],
    dict_pad_h: u8,
    stream: &'a [u8],
    band_scratch: &'a mut [MaybeUninit<Vec4u8>],
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
}

#[cfg(feature = "decode")]
impl<const STREAM: bool, const SUB_BG: bool> UnsafeWithRowKernel
    for UnfilterBandRepRowRows<'_, STREAM, SUB_BG>
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller upholds `STREAM` alignment and fence preconditions.
        unsafe {
            unfilter_band_reprow_rows_with::<K, STREAM, SUB_BG>(
                kernel,
                self.plan,
                self.solid_rgb,
                self.dict_pad_h,
                self.stream,
                self.band_scratch,
                self.dst,
            );
        }
    }
}

/// Pre-validates a split dict-mode `BigRow` half starting at `stream[pos..]`
/// and returns `(bytes_consumed, max_small_bh)`.
#[cfg(feature = "decode")]
fn validate_split_bigrow_half_dict(
    stream: &[u8],
    pos: usize,
    sw: usize,
    bh: usize,
    dict_pad_h: u8,
) -> Result<(usize, usize)> {
    let is_rep_len = bh.div_ceil(8);
    if pos + is_rep_len > stream.len() {
        bail!("truncated BandRepRow split BigRow sub_is_rep");
    }
    let sub_plan = BandRepRowPlan::from_wire_bytes_dict(
        sw,
        bh,
        &stream[pos..pos + is_rep_len],
        dict_pad_h,
        false,
    )
    .location(loc!())?;
    let mask_bytes = sw.div_ceil(8);
    let masks_start = pos + is_rep_len + sub_plan.n_tmpl * sw * 3;
    let masks_end = masks_start + sub_plan.n_small * mask_bytes;
    if masks_end > stream.len() {
        bail!("truncated BandRepRow split BigRow templates/masks");
    }
    let rem_bits = sw & 7;
    let mut cur = masks_end;
    let mut max_small_bh = 0usize;
    let mut small_idx = 0usize;
    for &sb in sub_plan.bands() {
        let sbh = sb.h as usize;
        if sbh > BAND_REPROW_BIGROW_MAX_H {
            cur = cur
                .checked_add(sbh * sw * 3)
                .context(loc!(), "BandRepRow split BigRow overflow")?;
            continue;
        }
        max_small_bh = max_small_bh.max(sbh);
        let mask_off = masks_start + small_idx * mask_bytes;
        let mask = &stream[mask_off..mask_off + mask_bytes];
        if rem_bits != 0 && (mask[mask_bytes - 1] >> rem_bits) != 0 {
            bail!("non-zero trailing bits in BandRepRow split column mask");
        }
        let blank_cols: usize = mask.iter().map(|&byte| byte.count_ones() as usize).sum();
        let active_cols = sw - blank_cols;
        cur = cur
            .checked_add(active_cols * sb.pad_h as usize * 3)
            .context(loc!(), "BandRepRow split column overflow")?;
        small_idx += 1;
    }
    if cur > stream.len() {
        bail!(
            "BandRepRow split BigRow half truncated: need {cur} > {}",
            stream.len()
        );
    }
    Ok((cur - pos, max_small_bh))
}

/// Validates and decodes a stateless or dict-backed [`LeafPayload::BandRepRow`]
/// tile into `dst`.
///
/// Returns `Ok(true)` when non-temporal streaming stores were issued (caller
/// must execute `kernel.fence_stream()` before reading `dst`).
#[cfg(feature = "decode")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn unfilter_band_reprow_leaf_with_dict<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    allow_stream: bool,
    is_rep: &[u8],
    fallback_bg: Option<[u8; 3]>,
    dict_ctx: Option<(BandDictMeta, &crate::filtering::band_dict::ZstdDDict)>,
    color: &EncodedBytes,
    alpha: &AlphaChannel,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
    let n_px = tw * th;

    let plan = match dict_ctx {
        Some((meta, _)) => {
            if fallback_bg.is_some() {
                bail!("dict-backed BandRepRow cannot carry fallback_bg");
            }
            BandRepRowPlan::from_wire_bytes_dict(tw, th, is_rep, meta.dict_pad_h, true)
                .location(loc!())?
        },
        None => {
            let plan = BandRepRowPlan::from_wire_bytes(tw, th, is_rep).location(loc!())?;
            if fallback_bg.is_some() != plan.needs_fallback_bg {
                bail!(
                    "BandRepRow fallback_bg presence ({}) disagrees with plan ({})",
                    fallback_bg.is_some(),
                    plan.needs_fallback_bg
                );
            }
            plan
        },
    };

    let stream = match dict_ctx {
        Some((_, ddict)) => crate::filtering::decode::decode_encoded_bytes_range_with_ddict(
            color,
            plan.min_stream_len,
            plan.max_stream_len,
            ddict,
            &mut state.filt_bgr,
            &mut state.decompressor,
        )
        .location(loc!())?,
        None => decode_encoded_bytes_range(
            color,
            plan.min_stream_len,
            plan.max_stream_len,
            &mut state.filt_bgr,
            &mut state.decompressor,
        )
        .location(loc!())?,
    };

    // Validate column blank masks (trailing unused bits == 0), split BigRow
    // headers/halves (if dict mode), and exact stream length before writing any
    // pixels into `dst`.
    let mask_bytes = tw.div_ceil(8);
    let masks_start = plan.n_tmpl * tw * 3;
    let masks_end = masks_start + plan.n_small * mask_bytes;
    if masks_end > stream.len() {
        bail!(
            "BandRepRow stream len {} shorter than templates+masks {masks_end}",
            stream.len()
        );
    }
    let rem_bits = tw & 7;
    let mut cur = masks_end;
    let mut max_small_bh = 0usize;
    let mut has_split_bigrow = false;
    let mut small_idx = 0usize;
    for &b in plan.bands() {
        let bh = b.h as usize;
        if bh > BAND_REPROW_BIGROW_MAX_H {
            if let Some((meta, _)) = dict_ctx {
                if cur >= stream.len() {
                    bail!("truncated BandRepRow dict BigRow x_split byte");
                }
                let sx = usize::from(stream[cur]);
                cur += 1;
                if sx == 0 {
                    cur = cur
                        .checked_add(bh * tw * 3)
                        .context(loc!(), "BandRepRow BigRow length overflow")?;
                } else {
                    if tw < BAND_REPROW_X_SPLIT_MIN_SIDE * 2 {
                        bail!("invalid BandRepRow x_split={sx} on narrow tile width {tw}");
                    }
                    let sx_max = (tw - BAND_REPROW_X_SPLIT_MIN_SIDE).min(255);
                    if !(BAND_REPROW_X_SPLIT_MIN_SIDE..=sx_max).contains(&sx) {
                        bail!(
                            "invalid BandRepRow x_split={sx}: expected {BAND_REPROW_X_SPLIT_MIN_SIDE}..={sx_max} for width {tw}"
                        );
                    }
                    has_split_bigrow = true;
                    let (len0, bh0) =
                        validate_split_bigrow_half_dict(stream, cur, sx, bh, meta.dict_pad_h)
                            .location(loc!())?;
                    cur += len0;
                    let (len1, bh1) =
                        validate_split_bigrow_half_dict(stream, cur, tw - sx, bh, meta.dict_pad_h)
                            .location(loc!())?;
                    cur += len1;
                    max_small_bh = max_small_bh.max(bh0).max(bh1);
                }
            } else {
                cur = cur
                    .checked_add(bh * tw * 3)
                    .context(loc!(), "BandRepRow BigRow length overflow")?;
            }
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
        cur = cur
            .checked_add(active_cols * b.pad_h as usize * 3)
            .context(loc!(), "BandRepRow small band overflow")?;
        small_idx += 1;
    }
    if stream.len() != cur {
        bail!("BandRepRow stream len {} != expected {cur}", stream.len());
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
        && !has_split_bigrow
        && stream_align > 1
        && tw.is_multiple_of(16)
        && (dst.as_mut_ptr() as usize).is_multiple_of(stream_align)
        && (dst.stride() * 4).is_multiple_of(stream_align);

    // Borrow `dst` via `sub_tile_mut` for Pass 1/2 so `dst` remains available
    // for `assume_init()` in Pass 3 when merging translucent alpha.
    // SAFETY: `stream_rows` verified row alignment matches `stream_align`,
    // `tw % 16 == 0`, and `!has_split_bigrow`.
    unsafe {
        match (dict_ctx, stream_rows) {
            (Some((meta, _)), true) => {
                tier.dispatch_unsafe_out_of_line(UnfilterBandRepRowRows::<true, true> {
                    plan: &plan,
                    solid_rgb: meta.dict_bg,
                    dict_pad_h: meta.dict_pad_h,
                    stream,
                    band_scratch,
                    dst: dst.sub_tile_mut(0, 0, tw, th),
                });
            },
            (Some((meta, _)), false) => {
                tier.dispatch_unsafe_out_of_line(UnfilterBandRepRowRows::<false, true> {
                    plan: &plan,
                    solid_rgb: meta.dict_bg,
                    dict_pad_h: meta.dict_pad_h,
                    stream,
                    band_scratch,
                    dst: dst.sub_tile_mut(0, 0, tw, th),
                });
            },
            (None, true) => {
                tier.dispatch_unsafe_out_of_line(UnfilterBandRepRowRows::<true, false> {
                    plan: &plan,
                    solid_rgb: fallback_bg.unwrap_or([0, 0, 0]),
                    dict_pad_h: 0,
                    stream,
                    band_scratch,
                    dst: dst.sub_tile_mut(0, 0, tw, th),
                });
            },
            (None, false) => {
                tier.dispatch_unsafe_out_of_line(UnfilterBandRepRowRows::<false, false> {
                    plan: &plan,
                    solid_rgb: fallback_bg.unwrap_or([0, 0, 0]),
                    dict_pad_h: 0,
                    stream,
                    band_scratch,
                    dst: dst.sub_tile_mut(0, 0, tw, th),
                });
            },
        }
    }

    if needs_alpha_merge {
        // SAFETY: `UnfilterBandRepRowRows::<false, _>` initialized all `tw * th`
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

/// Flattened, validated, per-pixel O(1)-indexed `BandRepRow` descriptor ready
/// for WebGPU `bgra8unorm-storage` WGSL compute direct-write (`62.3.3` Stage 2).
#[cfg(feature = "decode")]
#[derive(Debug, Clone)]
pub struct BandRepRowGpuPrep {
    pub sub_bg: bool,
    pub solid_rgb: [u8; 3],
    /// Per-row descriptor (`len == tile_h`):
    /// - `mode 0` (`(0 << 30) | tmpl_byte_off`): template / repeat row
    /// - `mode 1` (`(1 << 30) | bigrow_byte_off`): full-width BigRow
    /// - `mode 2` (`(2 << 30) | (band_idx << 8) | k_in_band`): sparse-column band row
    pub row_desc: Vec<u32>,
    /// Per-small-band header `[tmpl_byte_off (or u32::MAX), col_rank_off, data_byte_off, pad_h]`.
    pub band_headers: Vec<[u32; 4]>,
    /// Precomputed active column index per small band (`0xFFFF` = blank column).
    pub col_ranks: Vec<u16>,
    /// Decompressed post-Zstd `SubGreen` BGR3 stream bytes.
    pub stream: Vec<u8>,
}

/// Decompresses and validates a [`crate::format::LeafPayload::BandRepRow`] leaf
/// into a flat per-pixel GPU compute descriptor, returning `Ok(None)` when the
/// tile uses translucent per-pixel alpha or a split `BigRow` (so callers fall
/// back cleanly to CPU decode).
#[cfg(feature = "decode")]
#[allow(clippy::too_many_arguments)]
pub fn prepare_band_reprow_gpu_stream(
    rect: TileRect,
    has_alpha: bool,
    dict_id: u32,
    fallback_bg: Option<[u8; 3]>,
    is_rep: &[u8],
    color: &EncodedBytes,
    alpha: &AlphaChannel,
    band_dicts: Option<&crate::filtering::band_dict::ClientBandDictTable>,
    decompressor: &mut crate::sharding_compression::ShardingDecompressor,
) -> Result<Option<BandRepRowGpuPrep>> {
    if has_alpha && !matches!(alpha, AlphaChannel::Omitted | AlphaChannel::Constant(0xFF)) {
        return Ok(None);
    }
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw == 0 || th == 0 || th > TILE_H || tw.saturating_mul(th) > TILE_PIXELS {
        bail!("invalid BandRepRow tile dimensions {tw}x{th}");
    }

    let dict_ctx = if dict_id != 0 {
        let Some(table) = band_dicts else {
            bail!("BandRepRow references dict_id {dict_id} without active band dictionary table.");
        };
        let Some(dict) = table.get_live(dict_id) else {
            bail!("BandRepRow references unknown band dict_id {dict_id}.");
        };
        Some((dict.meta(), dict.ddict()))
    } else {
        None
    };

    let plan = match dict_ctx {
        Some((meta, _)) => {
            if fallback_bg.is_some() {
                bail!("dict-backed BandRepRow cannot carry fallback_bg");
            }
            BandRepRowPlan::from_wire_bytes_dict(tw, th, is_rep, meta.dict_pad_h, true)
                .location(loc!())?
        },
        None => {
            let plan = BandRepRowPlan::from_wire_bytes(tw, th, is_rep).location(loc!())?;
            if fallback_bg.is_some() != plan.needs_fallback_bg {
                bail!(
                    "BandRepRow fallback_bg presence ({}) disagrees with plan ({})",
                    fallback_bg.is_some(),
                    plan.needs_fallback_bg
                );
            }
            plan
        },
    };

    let state = decompressor.pool.inline_state_mut();
    let stream = match dict_ctx {
        Some((_, ddict)) => crate::filtering::decode::decode_encoded_bytes_range_with_ddict(
            color,
            plan.min_stream_len,
            plan.max_stream_len,
            ddict,
            &mut state.filt_bgr,
            &mut state.decompressor,
        )
        .location(loc!())?,
        None => decode_encoded_bytes_range(
            color,
            plan.min_stream_len,
            plan.max_stream_len,
            &mut state.filt_bgr,
            &mut state.decompressor,
        )
        .location(loc!())?,
    };

    let row_b = tw * 3;
    let mask_bytes = tw.div_ceil(8);
    let masks_start = plan.n_tmpl * row_b;
    let masks_end = masks_start + plan.n_small * mask_bytes;
    if masks_end > stream.len() {
        bail!(
            "BandRepRow stream len {} shorter than templates+masks {masks_end}",
            stream.len()
        );
    }

    let sub_bg = dict_ctx.is_some();
    let solid_rgb = dict_ctx.map_or(fallback_bg.unwrap_or([0, 0, 0]), |(m, _)| m.dict_bg);
    let rem_bits = tw & 7;
    let mut tmpl_sp = 0usize;
    let mut band_sp = masks_end;
    let mut cur_tmpl_off = u32::MAX;
    let mut preloaded_next_tmpl = false;

    let mut row_desc = vec![0u32; th];
    let mut band_headers = Vec::with_capacity(plan.n_small);
    let mut col_ranks = Vec::with_capacity(plan.n_small * tw);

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
                if sub_bg {
                    if band_sp >= stream.len() {
                        bail!("truncated BandRepRow dict BigRow x_split byte");
                    }
                    let sx = stream[band_sp];
                    band_sp += 1;
                    if sx != 0 {
                        // Split BigRow falls back to CPU decode cleanly.
                        return Ok(None);
                    }
                }
                let needed = band_sp
                    .checked_add(bh * row_b)
                    .context(loc!(), "BandRepRow BigRow length overflow")?;
                if needed > stream.len() {
                    bail!("BandRepRow BigRow truncated");
                }
                for k in 0..bh {
                    row_desc[ry + k] = (1u32 << 30) | (band_sp as u32);
                    band_sp += row_b;
                }
                ry += bh;
                continue;
            }

            let tmpl_off = if ry > 0 {
                cur_tmpl_off
            } else if ry + bh < th {
                let off = tmpl_sp as u32;
                tmpl_sp += row_b;
                cur_tmpl_off = off;
                preloaded_next_tmpl = true;
                off
            } else {
                u32::MAX
            };

            let mask_off = masks_start + small_idx * mask_bytes;
            let mask = &stream[mask_off..mask_off + mask_bytes];
            if rem_bits != 0 && (mask[mask_bytes - 1] >> rem_bits) != 0 {
                bail!("non-zero trailing bits in BandRepRow column mask");
            }
            let col_rank_off = col_ranks.len() as u32;
            let mut active_col = 0u16;
            for x in 0..tw {
                if ((mask[x >> 3] >> (x & 7)) & 1) != 0 {
                    col_ranks.push(u16::MAX);
                } else {
                    col_ranks.push(active_col);
                    active_col += 1;
                }
            }
            let band_hdr_idx = band_headers.len() as u32;
            band_headers.push([tmpl_off, col_rank_off, band_sp as u32, u32::from(b.pad_h)]);
            let band_bytes = usize::from(active_col)
                .checked_mul(usize::from(b.pad_h) * 3)
                .context(loc!(), "BandRepRow small band overflow")?;
            band_sp = band_sp
                .checked_add(band_bytes)
                .context(loc!(), "BandRepRow small band offset overflow")?;
            if band_sp > stream.len() {
                bail!("BandRepRow small band truncated");
            }
            for k in 0..bh {
                row_desc[ry + k] = (2u32 << 30) | (band_hdr_idx << 8) | (k as u32);
            }
            small_idx += 1;
            ry += bh;
        } else {
            if preloaded_next_tmpl {
                preloaded_next_tmpl = false;
            } else {
                cur_tmpl_off = tmpl_sp as u32;
                tmpl_sp += row_b;
            }
            let mut run_end = ry + 1;
            while run_end < th && (plan.rep_words[run_end >> 6] & (1u64 << (run_end & 63))) != 0 {
                run_end += 1;
            }
            for slot in &mut row_desc[ry..run_end] {
                *slot = cur_tmpl_off;
            }
            ry = run_end;
        }
    }

    if tmpl_sp != masks_start || band_sp != stream.len() {
        bail!(
            "BandRepRow stream len {} != expected {band_sp} (tmpl_sp={tmpl_sp}, masks_start={masks_start})",
            stream.len()
        );
    }

    Ok(Some(BandRepRowGpuPrep {
        sub_bg,
        solid_rgb,
        row_desc,
        band_headers,
        col_ranks,
        stream: stream.to_vec(),
    }))
}

#[cfg(kani)]
#[path = "band_reprow_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[cfg(all(feature = "encode", feature = "decode"))]
#[path = "band_reprow_tests.rs"]
mod tests;

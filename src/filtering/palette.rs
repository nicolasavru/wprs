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

//! Fast tile palette encoder/decoder (`<= 256` unique colors, 1/2/4/8 bpp).
//!
//! Uses a 512-slot open-addressed AoS table (4 KiB, 64 B aligned, 1 L1d cache
//! line per probe) with a 16-bit generation counter to avoid per-tile clearing,
//! bailing out immediately on the 257th unique color so photo tiles exit within
//! a few hundred pixels.

use std::mem::MaybeUninit;
use std::slice;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
use crate::filtering::decode::FrameRows;
use crate::prelude::*;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TileRect;
use crate::serialization::framing::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

pub(crate) const MAX_PALETTE_COLORS: usize = 256;
const HASH_SLOTS: usize = 512;
const HASH_MASK: usize = HASH_SLOTS - 1;

/// Precomputed 4-bpp (`5..=16`-color) lookup tables in both AoS (`[Vec4u8; 16]`,
/// 64-byte aligned for AVX-512 `vpermd` and scalar tails) and SoA per-channel
/// 16-byte tables (`b, g, r, a` for AVX2/SSSE3 `pshufb` and NEON `vqtbl1q_u8`).
#[repr(align(64))]
pub(crate) struct PaletteLut4 {
    pub(crate) colors: [Vec4u8; 16],
    pub(crate) b: [u8; 16],
    pub(crate) g: [u8; 16],
    pub(crate) r: [u8; 16],
    pub(crate) a: [u8; 16],
}

impl PaletteLut4 {
    #[inline]
    pub(crate) fn from_bytes(pal_has_alpha: bool, palette_bytes: &[u8], n_colors: usize) -> Self {
        debug_assert!((5..=16).contains(&n_colors));
        let mut lut = Self {
            colors: [Vec4u8(0, 0, 0, 0xFF); 16],
            b: [0; 16],
            g: [0; 16],
            r: [0; 16],
            a: [0xFF; 16],
        };
        if pal_has_alpha {
            for (i, chunk) in palette_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .take(n_colors)
                .enumerate()
            {
                lut.colors[i] = Vec4u8(chunk[0], chunk[1], chunk[2], chunk[3]);
                lut.b[i] = chunk[0];
                lut.g[i] = chunk[1];
                lut.r[i] = chunk[2];
                lut.a[i] = chunk[3];
            }
        } else {
            for (i, chunk) in palette_bytes
                .as_chunks::<3>()
                .0
                .iter()
                .take(n_colors)
                .enumerate()
            {
                lut.colors[i] = Vec4u8(chunk[0], chunk[1], chunk[2], 0xFF);
                lut.b[i] = chunk[0];
                lut.g[i] = chunk[1];
                lut.r[i] = chunk[2];
            }
        }
        lut
    }
}

/// Maximum pixel count of one `128x128` split quadrant (`TILE_PIXELS / 4`).
pub(crate) const SUBTILE_PIXELS: usize = SUBTILE_W * SUBTILE_H;
const _: () = assert!(SUBTILE_PIXELS * 4 == TILE_PIXELS);

/// Dominant-color pixel share threshold (%) for hybrid text-safe classification.
/// Catches ClearType / LCD subpixel-antialiased text tiles that exceed 256
/// unique RGB colors on a solid background.
const TEXT_SAFE_DOMINANT_BG_PCT: usize = 35;

/// Maximum per-channel RGB delta `max(|dB|, |dG|, |dR|)` counted as a smooth
/// adjacent pixel step (flat fill, CSS/desktop gradient, or frosted-glass blur)
/// in the bimodal text-safe heuristic.
pub(crate) const BIMODAL_SMOOTH_MAX_DELTA: u8 = 3;

/// Minimum per-channel RGB delta `max(|dB|, |dG|, |dR|)` counted as a sharp
/// glyph or UI stroke edge in the bimodal text-safe heuristic.
pub(crate) const BIMODAL_SHARP_MIN_DELTA: u8 = 40;

/// Minimum smooth-step share (%) required for bimodal text-safe classification.
/// Allows dense monospace text (`~65%` smooth + `~28%` sharp + `~7%` mid) while
/// rejecting high-contrast random pixel noise (`~50%` smooth).
const BIMODAL_MIN_SMOOTH_PCT: usize = 60;

/// Minimum sharp-edge share (%) required to distinguish gradient-backed text
/// from pure smooth gradients with no crisp foreground strokes.
const BIMODAL_MIN_SHARP_PCT: usize = 1;

/// Maximum mid-range broadband texture share (%) (`4..=39` per-channel delta)
/// permitted between the smooth and sharp modes.
const BIMODAL_MAX_MID_PCT: usize = 12;

/// Minimum distinct sharp horizontal edge runs (`sharp[x] && !sharp[x - 1]`) on
/// a single row to count as a multi-stroke text row, rejecting single object
/// silhouettes, horizons, 3D spheres, and glossy specular ribbons (`1..=3`
/// runs/row).
const BIMODAL_MIN_ROW_EDGE_RUNS: usize = 6;

/// Minimum rows reaching [`BIMODAL_MIN_ROW_EDGE_RUNS`] required to classify a
/// `Photo` quadrant as bimodal gradient-backed text.
const BIMODAL_MIN_TEXT_ROWS: usize = 6;

/// Loads one 4-byte `Vec4u8` pixel at `row_ptr.add(x)` as a little-endian
/// `u32` (`[b, g, r, a]`) in a single unaligned 32-bit load, preventing LLVM
/// from splitting masked `Xrgb8888` reads into byte + halfword loads.
///
/// # Safety
/// `row_ptr.add(x)` must be valid for a 4-byte read.
#[inline(always)]
unsafe fn load_pixel_le(row_ptr: *const Vec4u8, x: usize) -> u32 {
    // SAFETY: `Vec4u8` is `#[repr(C, packed)]` with size 4 and no padding;
    // caller guarantees `row_ptr.add(x)` is valid for a 4-byte read.
    u32::from_le(unsafe { row_ptr.add(x).cast::<u32>().read_unaligned() })
}

/// Portable scalar reference for [`RowKernel::scan_bimodal_row`]: counts
/// `(smooth_cnt, sharp_cnt, edge_runs)` over the `tw - 1` horizontal adjacent
/// pixel pairs in `row_ptr[..tw]`, ignoring byte 3 (alpha / padding).
///
/// # Safety
/// `row_ptr` must be valid for `tw` `Vec4u8` reads (`tw >= 2`).
#[inline(always)]
pub(crate) unsafe fn scan_bimodal_row_scalar(
    row_ptr: *const Vec4u8,
    tw: usize,
) -> (usize, usize, usize) {
    debug_assert!(tw >= 2);
    // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
    let mut prev = unsafe { load_pixel_le(row_ptr, 0) };
    let mut smooth = 0usize;
    let mut sharp = 0usize;
    let mut runs = 0usize;
    let mut prev_sharp = false;
    for x in 1..tw {
        // SAFETY: `x < tw` and `row_ptr` is valid for `tw` reads.
        let cur = unsafe { load_pixel_le(row_ptr, x) };
        let db = (cur as u8).abs_diff(prev as u8);
        let dg = ((cur >> 8) as u8).abs_diff((prev >> 8) as u8);
        let dr = ((cur >> 16) as u8).abs_diff((prev >> 16) as u8);
        let d = db.max(dg).max(dr);
        if d <= BIMODAL_SMOOTH_MAX_DELTA {
            smooth += 1;
            prev_sharp = false;
        } else if d >= BIMODAL_SHARP_MIN_DELTA {
            sharp += 1;
            if !prev_sharp {
                runs += 1;
            }
            prev_sharp = true;
        } else {
            prev_sharp = false;
        }
        prev = cur;
    }
    (smooth, sharp, runs)
}

/// Classifies a non-palette, non-dominant-color rect (`HybridScan::Photo`) as
/// bimodal gradient/frosted-glass text (`true`) vs photographic (`false`).
///
/// Crisp text and UI rendered over smooth CSS gradients, blurred translucent
/// terminals, or multi-band diffs exhibit a bimodal horizontal pixel-delta
/// distribution: mostly smooth steps (`<= 3`), sparse sharp multi-stroke glyph
/// edges (`>= 40` across `>= 6` rows of `>= 6` distinct edge runs), and very
/// little mid-range broadband texture (`4..=39`, `<= 12%`). Monotonic per-row
/// early bailouts reject textured photos within the first few dozen rows with
/// exact equivalence to a full-rect scan.
#[inline(always)]
pub(crate) fn is_bimodal_text_safe_with<K: RowKernel>(
    kernel: K,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
) -> bool {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw < 2 || th < BIMODAL_MIN_TEXT_ROWS {
        return false;
    }
    debug_assert!((y0 + th - 1) * stride_px + x0 + tw <= aos.len());

    let row_pairs = tw - 1;
    let n_pairs = th * row_pairs;
    let min_smooth = (n_pairs * BIMODAL_MIN_SMOOTH_PCT).div_ceil(100);
    let max_non_smooth = n_pairs - min_smooth;
    let min_sharp = (n_pairs * BIMODAL_MIN_SHARP_PCT).div_ceil(100);
    let max_mid = (n_pairs * BIMODAL_MAX_MID_PCT) / 100;

    let mut smooth_cnt = 0usize;
    let mut sharp_cnt = 0usize;
    let mut text_rows = 0usize;
    let mut scanned_pairs = 0usize;
    let pf_rows = stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES;

    // SAFETY: Caller guarantees `rect` is non-empty and inside `aos`.
    let mut row_ptr = unsafe { aos.ptr().add(y0 * stride_px + x0) };
    for ry in 0..th {
        if pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            // SAFETY: Caller guarantees all `th` rows of `rect` lie inside `aos`.
            unsafe {
                super::prefetch::row_t0(
                    row_ptr
                        .add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
            }
        }
        // SAFETY: `row_ptr` is valid for `tw >= 2` `Vec4u8` reads.
        let (row_smooth, row_sharp, row_runs) = unsafe { kernel.scan_bimodal_row(row_ptr, tw) };
        debug_assert!(row_smooth + row_sharp <= row_pairs);
        smooth_cnt += row_smooth;
        sharp_cnt += row_sharp;
        text_rows += usize::from(row_runs >= BIMODAL_MIN_ROW_EDGE_RUNS);
        scanned_pairs += row_pairs;

        // Exact monotonic early bailouts: `non_smooth` and `mid = non_smooth - sharp_cnt`
        // only grow across rows, and `text_rows` can gain at most `th - 1 - ry`.
        let non_smooth = scanned_pairs - smooth_cnt;
        if non_smooth > max_non_smooth
            || non_smooth - sharp_cnt > max_mid
            || text_rows + (th - 1 - ry) < BIMODAL_MIN_TEXT_ROWS
        {
            return false;
        }
        if ry + 1 < th {
            // SAFETY: Caller guarantees all `th` rows of `rect` lie inside `aos`.
            row_ptr = unsafe { row_ptr.add(stride_px) };
        }
    }

    sharp_cnt >= min_sharp
}

/// 2-slot Misra-Gries frequency summary maintaining `n0 == 0 <=> c0 == 0`,
/// `n1 == 0 <=> c1 == 0`, `n0 > 0 && n1 > 0 => c0 != c1`, and
/// `n0 + n1 + 3 * decrements == total_pixels`.
#[derive(Copy, Clone, Default)]
struct MgState {
    c0: u32,
    n0: usize,
    c1: u32,
    n1: usize,
}

impl MgState {
    #[inline(always)]
    fn normalize(&mut self) {
        if self.n1 > self.n0 {
            std::mem::swap(&mut self.c0, &mut self.c1);
            std::mem::swap(&mut self.n0, &mut self.n1);
        }
    }

    /// Feeds one non-zero RGB color `c` (`c & 0xFF00_0000 == 0xFF00_0000`).
    #[inline(always)]
    fn push(&mut self, c: u32) {
        if c == self.c0 {
            self.n0 += 1;
        } else if c == self.c1 {
            self.n1 += 1;
        } else if self.n0 == 0 {
            self.c0 = c;
            self.n0 = 1;
        } else if self.n1 == 0 {
            self.c1 = c;
            self.n1 = 1;
        } else {
            self.n0 -= 1;
            if self.n0 == 0 {
                self.c0 = 0;
            }
            self.n1 -= 1;
            if self.n1 == 0 {
                self.c1 = 0;
            }
        }
    }

    /// Merges `cnt` occurrences of RGB color `c` (`cnt == 0` is a no-op;
    /// otherwise `c != 0`), preserving `n0 + n1 + 3 * decrements == total_pixels`.
    #[inline]
    fn merge_weighted(&mut self, c: u32, cnt: usize) {
        if cnt == 0 {
            return;
        }
        if c == self.c0 {
            self.n0 += cnt;
        } else if c == self.c1 {
            self.n1 += cnt;
        } else if self.n0 == 0 {
            self.c0 = c;
            self.n0 = cnt;
        } else if self.n1 == 0 {
            self.c1 = c;
            self.n1 = cnt;
        } else {
            let d = cnt.min(self.n0).min(self.n1);
            self.n0 -= d;
            self.n1 -= d;
            if self.n0 == 0 {
                self.c0 = 0;
            }
            if self.n1 == 0 {
                self.c1 = 0;
            }
            let rem = cnt - d;
            if rem > 0 {
                if self.n0 == 0 {
                    self.c0 = c;
                    self.n0 = rem;
                } else {
                    self.c1 = c;
                    self.n1 = rem;
                }
            }
        }
    }
}

/// Validated suffix region `(ovf_ry, ovf_x)..end` of a `TileRect` inside `aos`.
#[derive(Copy, Clone)]
struct MgSuffix<'a> {
    aos: BufferPointer<'a, Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    ovf_ry: usize,
    ovf_x: usize,
    pf_rows: bool,
}

/// Portable scalar Misra-Gries Pass-1 suffix scan.
///
/// Returns `true` on early exit when `state.n0 >= threshold`; otherwise updates
/// `state` in place across `(ovf_ry, ovf_x)..end`.
///
/// # Safety
/// `suffix.rect` must be non-empty, `suffix.ovf_ry < suffix.rect.h`,
/// `suffix.ovf_x < suffix.rect.w`, and every pixel in `suffix.rect` must lie
/// inside `suffix.aos` at stride `suffix.stride_px` pointing to initialized
/// `Vec4u8` values valid for reads for the duration of the call.
#[inline]
unsafe fn mg_pass1_scalar(suffix: MgSuffix<'_>, threshold: usize, state: &mut MgState) -> bool {
    let x0 = suffix.rect.x as usize;
    let y0 = suffix.rect.y as usize;
    let tw = suffix.rect.w as usize;
    let th = suffix.rect.h as usize;
    for ry in suffix.ovf_ry..th {
        let row_start = (y0 + ry) * suffix.stride_px + x0;
        // SAFETY: By this function's `# Safety` contract, `ry < th` and every
        // row of `rect` lies within `aos` at stride `stride_px`.
        let row_ptr = unsafe { suffix.aos.ptr().add(row_start) };
        if suffix.pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            // SAFETY: `ry + PHASE_B_ROW_LOOKAHEAD < th`, so the lookahead row
            // lies inside `rect` within `aos`.
            unsafe {
                super::prefetch::row_t0(
                    row_ptr
                        .add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * suffix.stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
            }
        }
        let x_start = if ry == suffix.ovf_ry { suffix.ovf_x } else { 0 };
        for x in x_start..tw {
            // SAFETY: `x < tw` and `row_ptr` is valid for `tw` `Vec4u8` reads.
            let c = unsafe { load_pixel_le(row_ptr, x) } | 0xFF00_0000;
            state.push(c);
        }
        state.normalize();
        if state.n0 >= threshold {
            return true;
        }
    }
    false
}

/// Counts exact suffix occurrences of `c0` (and `c1` when `check1` is true)
/// over `(ovf_ry, ovf_x)..end`, returning `(suffix0, suffix1)`.
///
/// Uses `u32` accumulators (`n_px <= u32::MAX`) with `check1` hoisted outside
/// the inner pixel loop so LLVM auto-vectorizes both paths while sharing one
/// row/prefetch loop.
///
/// # Safety
/// Same `# Safety` preconditions on `suffix` as [`mg_pass1_scalar`].
#[inline]
unsafe fn mg_count_suffix(suffix: MgSuffix<'_>, c0: u32, c1: u32, check1: bool) -> (u32, u32) {
    let x0 = suffix.rect.x as usize;
    let y0 = suffix.rect.y as usize;
    let tw = suffix.rect.w as usize;
    let th = suffix.rect.h as usize;
    let mut exact0 = 0u32;
    let mut exact1 = 0u32;
    for ry in suffix.ovf_ry..th {
        let row_start = (y0 + ry) * suffix.stride_px + x0;
        // SAFETY: By this function's `# Safety` contract, `ry < th` and every
        // row of `rect` lies within `aos` at stride `stride_px`.
        let row_ptr = unsafe { suffix.aos.ptr().add(row_start) };
        if suffix.pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            // SAFETY: `ry + PHASE_B_ROW_LOOKAHEAD < th`, so the lookahead row
            // lies inside `rect` within `aos`.
            unsafe {
                super::prefetch::row_t0(
                    row_ptr
                        .add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * suffix.stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
            }
        }
        let x_start = if ry == suffix.ovf_ry { suffix.ovf_x } else { 0 };
        if check1 {
            for x in x_start..tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` `Vec4u8` reads.
                let c = unsafe { load_pixel_le(row_ptr, x) } | 0xFF00_0000;
                exact0 += u32::from(c == c0);
                exact1 += u32::from(c == c1);
            }
        } else {
            for x in x_start..tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` `Vec4u8` reads.
                let c = unsafe { load_pixel_le(row_ptr, x) } | 0xFF00_0000;
                exact0 += u32::from(c == c0);
            }
        }
    }
    (exact0, exact1)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod mg_avx2 {
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm_add_epi32;
    use std::arch::x86_64::_mm_cvtsi128_si32;
    use std::arch::x86_64::_mm_shuffle_epi32;
    use std::arch::x86_64::_mm256_add_epi32;
    use std::arch::x86_64::_mm256_and_si256;
    use std::arch::x86_64::_mm256_andnot_si256;
    use std::arch::x86_64::_mm256_castsi256_si128;
    use std::arch::x86_64::_mm256_cmpeq_epi32;
    use std::arch::x86_64::_mm256_extracti128_si256;
    use std::arch::x86_64::_mm256_loadu_si256;
    use std::arch::x86_64::_mm256_or_si256;
    use std::arch::x86_64::_mm256_set1_epi32;
    use std::arch::x86_64::_mm256_setzero_si256;
    use std::arch::x86_64::_mm256_storeu_si256;
    use std::arch::x86_64::_mm256_sub_epi32;

    use crate::filtering::palette::MgState;
    use crate::filtering::palette::MgSuffix;
    use crate::filtering::palette::load_pixel_le;
    use crate::filtering::prefetch;

    #[derive(Copy, Clone)]
    struct Lanes8 {
        c0: __m256i,
        n0: __m256i,
        c1: __m256i,
        n1: __m256i,
    }

    impl Lanes8 {
        #[inline]
        #[target_feature(enable = "avx2")]
        fn zero(zero: __m256i) -> Self {
            Self {
                c0: zero,
                n0: zero,
                c1: zero,
                n1: zero,
            }
        }

        /// Branchless 8-lane 2-slot Misra-Gries step over non-zero RGB pixels
        /// `v` (`v | 0xFF00_0000`).
        ///
        /// Lazily clears stale `c0`/`c1` at entry via `z0`/`z1` (`n == 0 => c = 0`),
        /// so `m0 & z0 == 0` and `m1 & z1 == 0` (since `v != 0`). Exploiting
        /// those disjointness identities removes `hit = m0 | m1`, keeps peak
        /// scratch pressure to 6 YMMs (zero spills across 2×8-lane streams),
        /// and uses zero `vpblendvb` instructions.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn step(&mut self, v: __m256i, zero: __m256i) {
            let z0 = _mm256_cmpeq_epi32(self.n0, zero);
            let c0_clean = _mm256_andnot_si256(z0, self.c0);
            let m0 = _mm256_cmpeq_epi32(v, c0_clean);

            let z1 = _mm256_cmpeq_epi32(self.n1, zero);
            let c1_clean = _mm256_andnot_si256(z1, self.c1);
            let m1 = _mm256_cmpeq_epi32(v, c1_clean);

            let ins0 = _mm256_andnot_si256(m1, z0);
            let m0z0 = _mm256_or_si256(m0, z0);
            self.n0 = _mm256_sub_epi32(self.n0, _mm256_or_si256(m0, ins0));
            self.c0 = _mm256_or_si256(c0_clean, _mm256_and_si256(v, ins0));

            let ins1 = _mm256_andnot_si256(m0z0, z1);
            self.c1 = _mm256_or_si256(c1_clean, _mm256_and_si256(v, ins1));
            let m1z1 = _mm256_or_si256(m1, z1);
            let dec = _mm256_cmpeq_epi32(_mm256_or_si256(m0z0, m1z1), zero);
            self.n0 = _mm256_add_epi32(self.n0, dec);
            self.n1 = _mm256_sub_epi32(_mm256_add_epi32(self.n1, dec), _mm256_or_si256(m1, ins1));
        }
    }

    /// Sums the lower-bound frequency of `cand` (`cand != 0`) across all 16
    /// independent 2-slot Misra-Gries lanes without modifying lane state.
    ///
    /// Masking by `n0`/`n1` automatically zeroes any lane with a stale `c`
    /// where `n == 0`, and `n0 > 0 && n1 > 0 => c0 != c1` guarantees each lane
    /// contributes at most one slot.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn count_cand_16(cand: u32, a: Lanes8, b: Lanes8) -> usize {
        let vc = _mm256_set1_epi32(cand.cast_signed());
        let s0a = _mm256_and_si256(_mm256_cmpeq_epi32(a.c0, vc), a.n0);
        let s1a = _mm256_and_si256(_mm256_cmpeq_epi32(a.c1, vc), a.n1);
        let s0b = _mm256_and_si256(_mm256_cmpeq_epi32(b.c0, vc), b.n0);
        let s1b = _mm256_and_si256(_mm256_cmpeq_epi32(b.c1, vc), b.n1);
        let sum = _mm256_add_epi32(_mm256_add_epi32(s0a, s1a), _mm256_add_epi32(s0b, s1b));
        let hi = _mm256_extracti128_si256::<1>(sum);
        let lo = _mm256_castsi256_si128(sum);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0b01_00_11_10>(s1));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
        _mm_cvtsi128_si32(s3).cast_unsigned() as usize
    }

    /// Branchless dual-stream 16-lane AVX2 Misra-Gries Pass-1 suffix scan.
    ///
    /// Processes 16 pixels per iteration across two independent 8-lane YMM
    /// streams (zero scalar tail on 128/256-px rows), performs a cheap
    /// non-destructive early-exit check every 8 rows, and merges all 16 lanes
    /// into `state` via [`MgState::merge_weighted`] at the end.
    ///
    /// Returns `true` on early exit when a color is proven to reach `threshold`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU and satisfy all
    /// `# Safety` preconditions of [`super::mg_pass1_scalar`] on `suffix`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn pass1(
        suffix: MgSuffix<'_>,
        threshold: usize,
        state: &mut MgState,
    ) -> bool {
        let x0 = suffix.rect.x as usize;
        let y0 = suffix.rect.y as usize;
        let tw = suffix.rect.w as usize;
        let th = suffix.rect.h as usize;

        let mut local = *state;
        let zero = _mm256_setzero_si256();
        let alpha = _mm256_set1_epi32(0xFF00_0000u32.cast_signed());
        let mut a = Lanes8::zero(zero);
        let mut b = Lanes8::zero(zero);

        for ry in suffix.ovf_ry..th {
            let row_start = (y0 + ry) * suffix.stride_px + x0;
            // SAFETY: By this function's `# Safety` contract, `ry < th` and every
            // row of `rect` lies within `aos` at stride `stride_px`.
            let row_ptr = unsafe { suffix.aos.ptr().add(row_start) };
            if suffix.pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                // SAFETY: `ry + PHASE_B_ROW_LOOKAHEAD < th`, so the lookahead row
                // lies inside `rect` within `aos`.
                unsafe {
                    prefetch::row_t0(
                        row_ptr
                            .add(prefetch::PHASE_B_ROW_LOOKAHEAD * suffix.stride_px)
                            .cast::<u8>(),
                        tw * 4,
                    );
                }
            }
            let mut x = if ry == suffix.ovf_ry { suffix.ovf_x } else { 0 };
            while x + 16 <= tw {
                // SAFETY: `x + 16 <= tw` and `row_ptr` is valid for `tw` initialized
                // `Vec4u8` reads (64 contiguous bytes at `row_ptr.add(x)`).
                let p = unsafe { row_ptr.add(x).cast::<__m256i>() };
                // SAFETY: `p` points to 32 readable bytes within the 64-byte valid span.
                let va = _mm256_or_si256(unsafe { _mm256_loadu_si256(p) }, alpha);
                a.step(va, zero);
                // Load `vb` after `a.step` so `vb` does not occupy a 7th scratch
                // YMM register across stream A (keeps inner loop at 0 spills).
                // SAFETY: `p.add(1)` points to the upper 32 readable bytes within the
                // same 64-byte valid pixel span.
                let vb = _mm256_or_si256(unsafe { _mm256_loadu_si256(p.add(1)) }, alpha);
                b.step(vb, zero);
                x += 16;
            }
            while x < tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` `Vec4u8` reads.
                let c = unsafe { load_pixel_le(row_ptr, x) } | 0xFF00_0000;
                local.push(c);
                x += 1;
            }

            // Periodic non-destructive early exit: checks both the prefix/tail
            // leader `local.c0` and lane 8 (`b.c0[0]`, avoiding left-gutter column 0).
            if (ry & 7) == 7 && ry + 1 < th {
                if local.c0 != 0 && local.n0 + count_cand_16(local.c0, a, b) >= threshold {
                    return true;
                }
                let cand = _mm_cvtsi128_si32(_mm256_castsi256_si128(b.c0)).cast_unsigned();
                if cand != 0 && cand != local.c0 {
                    let mut sum = count_cand_16(cand, a, b);
                    if cand == local.c1 {
                        sum += local.n1;
                    }
                    if sum >= threshold {
                        return true;
                    }
                }
            }
        }

        let mut lane_c0 = [0u32; 16];
        let mut lane_n0 = [0u32; 16];
        let mut lane_c1 = [0u32; 16];
        let mut lane_n1 = [0u32; 16];
        // SAFETY: Each `lane_*` is a 64-byte (`[u32; 16]`) stack array exclusively
        // owned by this function; offsets `0` and `8` each point to 32 writable bytes
        // satisfying `_mm256_storeu_si256`.
        unsafe {
            _mm256_storeu_si256(lane_c0.as_mut_ptr().cast(), a.c0);
            _mm256_storeu_si256(lane_c0.as_mut_ptr().add(8).cast(), b.c0);
            _mm256_storeu_si256(lane_n0.as_mut_ptr().cast(), a.n0);
            _mm256_storeu_si256(lane_n0.as_mut_ptr().add(8).cast(), b.n0);
            _mm256_storeu_si256(lane_c1.as_mut_ptr().cast(), a.c1);
            _mm256_storeu_si256(lane_c1.as_mut_ptr().add(8).cast(), b.c1);
            _mm256_storeu_si256(lane_n1.as_mut_ptr().cast(), a.n1);
            _mm256_storeu_si256(lane_n1.as_mut_ptr().add(8).cast(), b.n1);
        }

        for i in 0..16 {
            local.merge_weighted(lane_c0[i], lane_n0[i] as usize);
            local.merge_weighted(lane_c1[i], lane_n1[i] as usize);
        }
        *state = local;
        false
    }
}

#[inline(always)]
pub(crate) fn pack_palette_indices_scalar(
    indices: &[u8],
    n_colors: usize,
    packed: &mut [u8],
) -> usize {
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    debug_assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    } else if n_colors <= 2 {
        for (oi, chunk) in indices.chunks(8).enumerate() {
            let mut b = 0u8;
            for (bit, &v) in chunk.iter().enumerate() {
                b |= (v & 1) << bit;
            }
            packed[oi] = b;
        }
    } else if n_colors <= 4 {
        for (oi, chunk) in indices.chunks(4).enumerate() {
            let mut b = 0u8;
            for (s, &v) in chunk.iter().enumerate() {
                b |= (v & 3) << (s * 2);
            }
            packed[oi] = b;
        }
    } else if n_colors <= 16 {
        let pairs = n / 2;
        for oi in 0..pairs {
            packed[oi] = (indices[oi * 2] & 0x0F) | ((indices[oi * 2 + 1] & 0x0F) << 4);
        }
        if n % 2 == 1 {
            packed[pairs] = indices[n - 1] & 0x0F;
        }
    } else {
        packed[..n].copy_from_slice(indices);
    }
    out_len
}

#[inline(always)]
pub(crate) fn validate_palette_indices_scalar(n_colors: usize, packed: &[u8]) -> bool {
    if n_colors == 3 {
        let (chunks, tail) = packed.as_chunks::<8>();
        let mut acc = 0u64;
        for chunk in chunks {
            let w = u64::from_ne_bytes(*chunk);
            acc |= w & (w >> 1);
        }
        if (acc & 0x5555_5555_5555_5555) != 0 {
            return false;
        }
        let mut tail_acc = 0u8;
        for &b in tail {
            tail_acc |= b & (b >> 1);
        }
        (tail_acc & 0x55) == 0
    } else if (5..16).contains(&n_colors) {
        let max_n = n_colors as u8;
        packed
            .iter()
            .all(|&b| (b & 0x0F) < max_n && (b >> 4) < max_n)
    } else if (17..MAX_PALETTE_COLORS).contains(&n_colors) {
        let max_n = n_colors as u8;
        packed.iter().all(|&v| v < max_n)
    } else {
        true
    }
}

#[inline(always)]
pub(crate) fn decode_palette_1bpp_scalar(
    c0: Vec4u8,
    c1: Vec4u8,
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let lut = [c0, c1];
    for (pos, out) in (idx_pos..).zip(dst.iter_mut()) {
        let b = packed[pos >> 3];
        out.write(lut[usize::from((b >> (pos & 7)) & 1)]);
    }
}

#[inline(always)]
pub(crate) fn decode_palette_2bpp_scalar(
    lut: &[Vec4u8; 4],
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    for (pos, out) in (idx_pos..).zip(dst.iter_mut()) {
        let b = packed[pos >> 2];
        out.write(lut[usize::from((b >> ((pos & 3) * 2)) & 3)]);
    }
}

#[inline(always)]
pub(crate) fn decode_palette_4bpp_scalar(
    lut: &[Vec4u8; 16],
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    for (pos, out) in (idx_pos..).zip(dst.iter_mut()) {
        let b = packed[pos >> 1];
        let v = usize::from(if (pos & 1) == 0 { b & 0x0F } else { b >> 4 });
        out.write(lut[v]);
    }
}

#[inline(always)]
pub(crate) fn decode_palette_8bpp_scalar(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    debug_assert_eq!(packed_row.len(), dst.len());
    for (out, &v) in dst.iter_mut().zip(packed_row) {
        let [b, g, r, a] = lut[usize::from(v)].to_ne_bytes();
        out.write(Vec4u8(b, g, r, a));
    }
}

/// Single 8-byte open-addressed color-table slot (`[ColorEntry; 512]` = 4 KiB).
///
/// Packing `key`, `epoch`, and `val` into one 8-byte aligned entry keeps every
/// probe (and linear-probe collisions within the same 8-slot block) inside a
/// single 64-byte L1d cache line.
#[repr(C, align(8))]
#[derive(Copy, Clone, Default)]
struct ColorEntry {
    key: u32,
    epoch: u16,
    val: u8,
    _pad: u8,
}

static_assertions::const_assert_eq!(std::mem::size_of::<ColorEntry>(), 8);
static_assertions::const_assert_eq!(std::mem::align_of::<ColorEntry>(), 8);

impl ColorEntry {
    #[inline(always)]
    const fn new(key: u32, epoch: u16, val: u8) -> Self {
        Self {
            key,
            epoch,
            val,
            _pad: 0,
        }
    }
}

#[inline(always)]
const fn color_hash(color: u32) -> usize {
    (color.wrapping_mul(0x9E37_79B1) >> 23) as usize & HASH_MASK
}

#[repr(C, align(64))]
struct ColorTable {
    entries: [ColorEntry; HASH_SLOTS],
    counts: [u32; MAX_PALETTE_COLORS],
    cur_epoch: u16,
}

impl ColorTable {
    fn new() -> Self {
        Self {
            entries: [ColorEntry::default(); HASH_SLOTS],
            counts: [0; MAX_PALETTE_COLORS],
            cur_epoch: 0,
        }
    }

    #[inline(always)]
    fn next_epoch(&mut self) -> u16 {
        self.cur_epoch = self.cur_epoch.wrapping_add(1);
        if self.cur_epoch == 0 {
            self.entries.fill(ColorEntry::default());
            self.cur_epoch = 1;
        }
        self.cur_epoch
    }

    #[inline]
    fn prefix_count(&self, cur_epoch: u16, color: u32) -> usize {
        let mut h = color_hash(color);
        loop {
            let entry = self.entries[h];
            if entry.epoch != cur_epoch {
                return 0;
            }
            if entry.key == color {
                return self.counts[usize::from(entry.val)] as usize;
            }
            h = (h + 1) & HASH_MASK;
        }
    }

    /// Completes hybrid `DominantBg` vs `Photo` classification once 256
    /// distinct RGB colors and their exact prefix counts (`self.counts[..256]`)
    /// have been accumulated up to `(ovf_ry, ovf_x)` (exclusive), and the
    /// 257th unique RGB color sits at `(ovf_ry, ovf_x)`.
    ///
    /// Bulk-seeds 2-slot Misra-Gries from the exact prefix counts in O(256),
    /// scans the remaining suffix `(ovf_ry, ovf_x)..end` across 16 independent
    /// branchless AVX2 Misra-Gries lanes (or the scalar fallback) merged back
    /// into 2 slots (`n0 + n1 + 3 * decrements == n_px`), and runs an exact
    /// suffix count verification only in the narrow uncertain band.
    #[inline(never)]
    fn finish_misra_gries_from_counts(
        &self,
        cur_epoch: u16,
        aos: BufferPointer<Vec4u8>,
        stride_px: usize,
        rect: TileRect,
        ovf_ry: usize,
        ovf_x: usize,
        rgb_palette: &[u32; MAX_PALETTE_COLORS],
        threshold: usize,
    ) -> HybridScan {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = tw * th;
        assert!(
            tw > 0
                && th > 0
                && ovf_ry < th
                && ovf_x < tw
                && n_px <= u32::MAX as usize
                && (y0 + th - 1) * stride_px + x0 + tw <= aos.len()
        );

        let mut state = MgState::default();
        for (&c, &cnt) in rgb_palette.iter().zip(self.counts.iter()) {
            let cnt = cnt as usize;
            if cnt >= threshold {
                return HybridScan::TextSafeNoPalette;
            }
            state.merge_weighted(c, cnt);
        }
        state.normalize();

        let suffix = MgSuffix {
            aos,
            stride_px,
            rect,
            ovf_ry,
            ovf_x,
            pf_rows: stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES,
        };
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        let early_ts = if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support;
            // the hoisted `assert!` above verified non-empty `rect`, in-bounds
            // `(ovf_ry, ovf_x)`, and `(y0 + th - 1) * stride_px + x0 + tw <= aos.len()`.
            unsafe { mg_avx2::pass1(suffix, threshold, &mut state) }
        } else {
            // SAFETY: The hoisted `assert!` above verified all `rect` rows lie
            // within `aos` at stride `stride_px` and `(ovf_ry, ovf_x)` is in bounds.
            unsafe { mg_pass1_scalar(suffix, threshold, &mut state) }
        };
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        // SAFETY: The hoisted `assert!` above verified all `rect` rows lie
        // within `aos` at stride `stride_px` and `(ovf_ry, ovf_x)` is in bounds.
        let early_ts = unsafe { mg_pass1_scalar(suffix, threshold, &mut state) };
        if early_ts {
            return HybridScan::TextSafeNoPalette;
        }

        state.normalize();
        if state.n0 >= threshold {
            return HybridScan::TextSafeNoPalette;
        }

        assert!(state.n0 + state.n1 <= n_px && (n_px - state.n0 - state.n1).is_multiple_of(3));
        let decrements = (n_px - state.n0 - state.n1) / 3;
        let check0 = state.n0 > 0 && state.n0 + decrements >= threshold;
        let check1 = state.n1 > 0 && state.n1 + decrements >= threshold;
        // Since `state.n0 >= state.n1`, `check1` implies `check0`.
        if !check0 {
            return HybridScan::Photo;
        }

        let prefix0 = self.prefix_count(cur_epoch, state.c0) as u32;
        let prefix1 = if check1 {
            self.prefix_count(cur_epoch, state.c1) as u32
        } else {
            0
        };
        // SAFETY: The hoisted `assert!` above verified all `rect` rows lie
        // within `aos` at stride `stride_px` and `(ovf_ry, ovf_x)` is in bounds.
        let (suf0, suf1) = unsafe { mg_count_suffix(suffix, state.c0, state.c1, check1) };
        if (prefix0 + suf0) as usize >= threshold
            || (check1 && (prefix1 + suf1) as usize >= threshold)
        {
            HybridScan::TextSafeNoPalette
        } else {
            HybridScan::Photo
        }
    }

    /// Translucent `Argb8888` overflow continuation: collapses the 256 distinct
    /// BGRA prefix entries in `(palette_out, self.counts)` into RGB in-place,
    /// continues RGB unique-color tracking from `(ovf_ry, ovf_x)` without
    /// re-scanning the prefix, and hands off to [`Self::finish_misra_gries_from_counts`]
    /// if a 257th unique RGB color appears.
    #[inline(never)]
    fn finish_translucent_rgb(
        &mut self,
        aos: BufferPointer<Vec4u8>,
        stride_px: usize,
        rect: TileRect,
        ovf_ry: usize,
        ovf_x: usize,
        palette_out: &mut [u32; MAX_PALETTE_COLORS],
        threshold: usize,
    ) -> HybridScan {
        let cur_epoch = self.next_epoch();
        let mut rgb_count = 0usize;
        for i in 0..MAX_PALETTE_COLORS {
            let rgb = palette_out[i] | 0xFF00_0000;
            let cnt = self.counts[i];
            let mut h = color_hash(rgb);
            loop {
                let entry = self.entries[h];
                if entry.epoch != cur_epoch {
                    let slot = rgb_count & (MAX_PALETTE_COLORS - 1);
                    debug_assert_eq!(slot, rgb_count);
                    self.entries[h] = ColorEntry::new(rgb, cur_epoch, slot as u8);
                    palette_out[slot] = rgb;
                    self.counts[slot] = cnt;
                    if cnt as usize >= threshold {
                        return HybridScan::TextSafeNoPalette;
                    }
                    rgb_count += 1;
                    break;
                }
                if entry.key == rgb {
                    let idx = usize::from(entry.val);
                    let next = self.counts[idx] + cnt;
                    self.counts[idx] = next;
                    if next as usize >= threshold {
                        return HybridScan::TextSafeNoPalette;
                    }
                    break;
                }
                h = (h + 1) & HASH_MASK;
            }
        }

        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let mut last_color = palette_out[0];
        let mut last_idx = 0u8;
        let mut last_run = 0u32;

        let pf_rows = stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES;
        for ry in ovf_ry..th {
            let row_start = (y0 + ry) * stride_px + x0;
            debug_assert!(row_start + tw <= aos.len());
            // SAFETY: Caller guarantees `rect` is inside `aos`.
            let row_ptr = unsafe { aos.ptr().add(row_start) };
            if pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                // SAFETY: Caller guarantees all `th` rows of `rect` lie inside `aos`.
                unsafe {
                    super::prefetch::row_t0(
                        row_ptr
                            .add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                            .cast::<u8>(),
                        tw * 4,
                    );
                }
            }
            let mut x = if ry == ovf_ry { ovf_x } else { 0 };
            while x < tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` reads.
                let c = unsafe { load_pixel_le(row_ptr, x) } | 0xFF00_0000;
                if c == last_color {
                    last_run += 1;
                    x += 1;
                    while x + 8 <= tw {
                        let mut diff = 0u32;
                        for i in 0..8 {
                            // SAFETY: `x + 8 <= tw` and `row_ptr` is valid for `tw` reads.
                            diff |= (unsafe { load_pixel_le(row_ptr, x + i) } | 0xFF00_0000)
                                ^ last_color;
                        }
                        if diff != 0 {
                            break;
                        }
                        last_run += 8;
                        x += 8;
                    }
                    continue;
                }
                let next_cnt = self.counts[usize::from(last_idx)] + last_run;
                self.counts[usize::from(last_idx)] = next_cnt;
                if next_cnt as usize >= threshold {
                    return HybridScan::TextSafeNoPalette;
                }
                last_run = 1;

                let mut h = color_hash(c);
                loop {
                    let entry = self.entries[h];
                    if entry.epoch != cur_epoch {
                        if rgb_count >= MAX_PALETTE_COLORS {
                            return self.finish_misra_gries_from_counts(
                                cur_epoch,
                                aos,
                                stride_px,
                                rect,
                                ry,
                                x,
                                palette_out,
                                threshold,
                            );
                        }
                        let idx = rgb_count as u8;
                        self.entries[h] = ColorEntry::new(c, cur_epoch, idx);
                        palette_out[rgb_count] = c;
                        self.counts[rgb_count] = 0;
                        rgb_count += 1;
                        last_color = c;
                        last_idx = idx;
                        break;
                    }
                    if entry.key == c {
                        last_color = c;
                        last_idx = entry.val;
                        break;
                    }
                    h = (h + 1) & HASH_MASK;
                }
                x += 1;
            }
            if (self.counts[usize::from(last_idx)] + last_run) as usize >= threshold {
                return HybridScan::TextSafeNoPalette;
            }
        }

        // Finished entire rect with `<= 256` unique RGB colors (though `> 256` BGRA).
        HybridScan::TextSafeNoPalette
    }

    #[inline]
    fn scan_hybrid<const TRACK_ALPHA: bool>(
        &mut self,
        aos: BufferPointer<Vec4u8>,
        stride_px: usize,
        rect: TileRect,
        palette_out: &mut [u32; MAX_PALETTE_COLORS],
        indices_out: &mut [u8],
    ) -> HybridScan {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = tw * th;
        debug_assert!(n_px > 0 && n_px <= indices_out.len());

        let cur_epoch = self.next_epoch();
        let alpha_or = if TRACK_ALPHA { 0u32 } else { 0xFF00_0000u32 };

        // Seed with pixel `(0, 0)` so the hot inner loop skips `count > 0`.
        debug_assert!((y0 + th - 1) * stride_px + x0 + tw <= aos.len());
        // SAFETY: Caller guarantees `rect` is non-empty and inside `aos`.
        let mut row_ptr = unsafe { aos.ptr().add(y0 * stride_px + x0) };
        let first_c = unsafe { load_pixel_le(row_ptr, 0) } | alpha_or;
        let h0 = color_hash(first_c);
        self.entries[h0] = ColorEntry::new(first_c, cur_epoch, 0);
        palette_out[0] = first_c;
        self.counts[0] = 0;

        let mut count = 1usize;
        let mut last_color = first_c;
        let mut last_idx = 0u8;
        let mut last_run = 0u32;
        let mut out_ptr = indices_out[..n_px].as_mut_ptr();
        let pf_rows = stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES;

        for ry in 0..th {
            if pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                // SAFETY: Caller guarantees all `th` rows of `rect` lie inside `aos`.
                unsafe {
                    super::prefetch::row_t0(
                        row_ptr
                            .add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                            .cast::<u8>(),
                        tw * 4,
                    );
                }
            }
            // SAFETY: `indices_out[..n_px]` bounds-checked `th * tw == n_px` above,
            // so `out_ptr` is valid for `tw` mutable bytes on every row `0..th`.
            let row_out = unsafe { slice::from_raw_parts_mut(out_ptr, tw) };
            let mut x = 0usize;
            while x < tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` reads.
                let mut c = unsafe { load_pixel_le(row_ptr, x) } | alpha_or;
                if c == last_color {
                    row_out[x] = last_idx;
                    last_run += 1;
                    x += 1;
                    while let Some(dst8) = row_out.get_mut(x..x + 8) {
                        let mut diff = 0u32;
                        for i in 0..8 {
                            // SAFETY: `x + 8 <= tw` and `row_ptr` is valid for `tw` reads.
                            diff |=
                                (unsafe { load_pixel_le(row_ptr, x + i) } | alpha_or) ^ last_color;
                        }
                        if diff != 0 {
                            break;
                        }
                        dst8.fill(last_idx);
                        last_run += 8;
                        x += 8;
                    }
                    // Drain the 0..7 remaining pixels of this run scalarly so
                    // short runs and run tails never re-enter the 8-px SIMD check.
                    while x < tw {
                        // SAFETY: `x < tw` and `row_ptr` is valid for `tw` reads.
                        let next_c = unsafe { load_pixel_le(row_ptr, x) } | alpha_or;
                        if next_c != last_color {
                            c = next_c;
                            break;
                        }
                        row_out[x] = last_idx;
                        last_run += 1;
                        x += 1;
                    }
                    if x >= tw {
                        break;
                    }
                }
                self.counts[usize::from(last_idx)] += last_run;
                last_run = 1;

                let mut h = color_hash(c);
                loop {
                    let entry = self.entries[h];
                    if entry.epoch != cur_epoch {
                        if count >= MAX_PALETTE_COLORS {
                            let threshold = (n_px * TEXT_SAFE_DOMINANT_BG_PCT).div_ceil(100);
                            return if TRACK_ALPHA {
                                self.finish_translucent_rgb(
                                    aos,
                                    stride_px,
                                    rect,
                                    ry,
                                    x,
                                    palette_out,
                                    threshold,
                                )
                            } else {
                                self.finish_misra_gries_from_counts(
                                    cur_epoch,
                                    aos,
                                    stride_px,
                                    rect,
                                    ry,
                                    x,
                                    palette_out,
                                    threshold,
                                )
                            };
                        }
                        let idx = count as u8;
                        self.entries[h] = ColorEntry::new(c, cur_epoch, idx);
                        palette_out[count] = c;
                        self.counts[count] = 0;
                        count += 1;
                        last_color = c;
                        last_idx = idx;
                        row_out[x] = idx;
                        break;
                    }
                    if entry.key == c {
                        let idx = entry.val;
                        last_color = c;
                        last_idx = idx;
                        row_out[x] = idx;
                        break;
                    }
                    h = (h + 1) & HASH_MASK;
                }
                x += 1;
            }
            // SAFETY: Advances by `tw` up to one-past-the-end of `indices_out[..n_px]`.
            out_ptr = unsafe { out_ptr.add(tw) };
            if ry + 1 < th {
                // SAFETY: Caller guarantees all `th` rows of `rect` lie inside `aos`.
                row_ptr = unsafe { row_ptr.add(stride_px) };
            }
        }

        if count == 1 {
            HybridScan::Solid(palette_out[0].to_le_bytes())
        } else {
            HybridScan::Palette { n_colors: count }
        }
    }
}

#[repr(C, align(64))]
pub(crate) struct PaletteScratch {
    table: ColorTable,
    pub(crate) palette: [u32; MAX_PALETTE_COLORS],
    quad_palettes: Option<Box<[[u32; MAX_PALETTE_COLORS]; 4]>>,
    indices: Vec<u8>,
    packed: Vec<u8>,
}

/// Result of single-pass hybrid classification + palette construction for a
/// leaf tile or split quadrant.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum HybridScan {
    /// Every pixel in the rect equals this canonical `[b, g, r, a]` pixel.
    Solid([u8; 4]),
    /// Rect fits in `2..=256` unique colors; palette and raster-order indices
    /// are already populated in [`PaletteScratch`] (ready for packing + zstd).
    Palette { n_colors: usize },
    /// Rect exceeds 256 palette colors (cannot use `Palette`), but is `TextSafe`
    /// (`<= 256` unique RGB colors on translucent `Argb8888`, a single RGB color
    /// covering `>= 35%` of pixels, or bimodal smooth-gradient + multi-stroke
    /// sharp edges); encodes via `AosZstd`.
    TextSafeNoPalette,
    /// Neither `<= 256` unique RGB colors, `>= 35%` dominant background, nor
    /// bimodal gradient-backed text; eligible for JPEG encoding.
    Photo,
}

impl HybridScan {
    #[inline]
    pub(crate) fn is_text_safe(self) -> bool {
        !matches!(self, Self::Photo)
    }
}

impl PaletteScratch {
    pub(crate) fn new() -> Self {
        Self {
            table: ColorTable::new(),
            palette: [0; MAX_PALETTE_COLORS],
            quad_palettes: None,
            indices: vec![0; TILE_PIXELS],
            // 8-bpp palettes (`n_colors > 16`) are zero-copy directly from
            // `self.indices`, so `self.packed` only ever holds `<= 4`-bpp data.
            packed: vec![0; TILE_PIXELS / 2],
        }
    }

    /// Scans `rect` in `aos` (stride `stride_px` pixels). Returns `Ok(n_colors)`
    /// if the tile contains at most 256 unique colors, populating
    /// `self.palette[..n_colors]` and `self.indices[..tw * th]`. Callers then
    /// invoke [`Self::pack_indices_range`] (a no-op for 8-bpp `17..=256`) and
    /// read wire-ready bytes via [`Self::packed_indices`]. Returns
    /// `Err(overflow_ry)` immediately upon seeing a 257th unique color on row
    /// `overflow_ry`.
    ///
    /// Reads directly from `BufferPointer` without creating a shared `&[u8]`
    /// slice over client shm memory.
    #[inline]
    pub(crate) fn try_encode_2d<const HAS_ALPHA: bool>(
        &mut self,
        aos: BufferPointer<Vec4u8>,
        stride_px: usize,
        rect: TileRect,
    ) -> std::result::Result<usize, usize> {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = tw * th;
        debug_assert!(n_px > 0 && n_px <= TILE_PIXELS);

        let cur_epoch = self.table.next_epoch();
        let alpha_or = if HAS_ALPHA { 0u32 } else { 0xFF00_0000u32 };

        debug_assert!((y0 + th - 1) * stride_px + x0 + tw <= aos.len());
        // SAFETY: Caller guarantees `rect` is non-empty and inside `aos`.
        let mut row_ptr = unsafe { aos.ptr().add(y0 * stride_px + x0) };
        let first_c = unsafe { load_pixel_le(row_ptr, 0) } | alpha_or;
        let h0 = color_hash(first_c);
        self.table.entries[h0] = ColorEntry::new(first_c, cur_epoch, 0);
        self.palette[0] = first_c;

        let mut count = 1usize;
        let mut last_color = first_c;
        let mut last_idx = 0u8;
        let mut out_ptr = self.indices[..n_px].as_mut_ptr();
        let pf_rows = stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES;

        for ry in 0..th {
            if pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                // SAFETY: Caller guarantees all `th` rows of `rect` lie inside `aos`.
                unsafe {
                    super::prefetch::row_t0(
                        row_ptr
                            .add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                            .cast::<u8>(),
                        tw * 4,
                    );
                }
            }
            // SAFETY: `self.indices[..n_px]` bounds-checked `th * tw == n_px` above,
            // so `out_ptr` is valid for `tw` mutable bytes on every row `0..th`.
            let row_out = unsafe { slice::from_raw_parts_mut(out_ptr, tw) };
            let mut x = 0usize;
            while x < tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` `Vec4u8` reads.
                let mut c = unsafe { load_pixel_le(row_ptr, x) } | alpha_or;
                if c == last_color {
                    row_out[x] = last_idx;
                    x += 1;
                    while let Some(dst8) = row_out.get_mut(x..x + 8) {
                        let mut diff = 0u32;
                        for i in 0..8 {
                            // SAFETY: `x + 8 <= tw` and `row_ptr` is valid for `tw` reads.
                            diff |=
                                (unsafe { load_pixel_le(row_ptr, x + i) } | alpha_or) ^ last_color;
                        }
                        if diff != 0 {
                            break;
                        }
                        dst8.fill(last_idx);
                        x += 8;
                    }
                    // Drain the 0..7 remaining pixels of this run scalarly so
                    // short runs and run tails never re-enter the 8-px SIMD check.
                    while x < tw {
                        // SAFETY: `x < tw` and `row_ptr` is valid for `tw` reads.
                        let next_c = unsafe { load_pixel_le(row_ptr, x) } | alpha_or;
                        if next_c != last_color {
                            c = next_c;
                            break;
                        }
                        row_out[x] = last_idx;
                        x += 1;
                    }
                    if x >= tw {
                        break;
                    }
                }
                let mut h = color_hash(c);
                loop {
                    let entry = self.table.entries[h];
                    if entry.epoch != cur_epoch {
                        if count >= MAX_PALETTE_COLORS {
                            return Err(ry);
                        }
                        let idx = count as u8;
                        self.table.entries[h] = ColorEntry::new(c, cur_epoch, idx);
                        self.palette[count] = c;
                        count += 1;
                        last_color = c;
                        last_idx = idx;
                        row_out[x] = idx;
                        break;
                    }
                    if entry.key == c {
                        let idx = entry.val;
                        last_color = c;
                        last_idx = idx;
                        row_out[x] = idx;
                        break;
                    }
                    h = (h + 1) & HASH_MASK;
                }
                x += 1;
            }
            // SAFETY: Advances by `tw` up to one-past-the-end of `self.indices[..n_px]`.
            out_ptr = unsafe { out_ptr.add(tw) };
            if ry + 1 < th {
                // SAFETY: Caller guarantees all `th` rows of `rect` lie inside `aos`.
                row_ptr = unsafe { row_ptr.add(stride_px) };
            }
        }

        Ok(count)
    }

    /// Single-pass hybrid classification + palette construction for a
    /// non-splittable leaf (`rect.w * rect.h <= TILE_PIXELS`). On
    /// [`HybridScan::Palette`], populates `self.palette[..n_colors]` and
    /// `self.indices[..n_px]`.
    #[inline]
    pub(crate) fn scan_hybrid_leaf<const TRACK_ALPHA: bool>(
        &mut self,
        aos: BufferPointer<Vec4u8>,
        stride_px: usize,
        rect: TileRect,
    ) -> HybridScan {
        let n_px = rect.w as usize * rect.h as usize;
        debug_assert!(n_px > 0 && n_px <= TILE_PIXELS);
        self.table.scan_hybrid::<TRACK_ALPHA>(
            aos,
            stride_px,
            rect,
            &mut self.palette,
            &mut self.indices[..n_px],
        )
    }

    /// Single-pass hybrid classification + palette construction for split
    /// quadrant `q` (`0..4`, `rect.w * rect.h <= SUBTILE_PIXELS`). On
    /// [`HybridScan::Palette`], stores quadrant `q`'s palette in
    /// `quad_palette(q)[..n_colors]` and indices in
    /// `self.indices[q * SUBTILE_PIXELS .. q * SUBTILE_PIXELS + n_px]` so mixed
    /// `Split` tiles encode palette quadrants with zero second pixel scan.
    #[inline]
    pub(crate) fn scan_hybrid_quadrant<const TRACK_ALPHA: bool>(
        &mut self,
        q: usize,
        aos: BufferPointer<Vec4u8>,
        stride_px: usize,
        rect: TileRect,
    ) -> HybridScan {
        let n_px = rect.w as usize * rect.h as usize;
        debug_assert!(q < 4 && n_px > 0 && n_px <= SUBTILE_PIXELS);
        let quad_pals = self
            .quad_palettes
            .get_or_insert_with(|| Box::new([[0u32; MAX_PALETTE_COLORS]; 4]));
        let start = q * SUBTILE_PIXELS;
        self.table.scan_hybrid::<TRACK_ALPHA>(
            aos,
            stride_px,
            rect,
            &mut quad_pals[q],
            &mut self.indices[start..start + n_px],
        )
    }

    #[inline]
    pub(crate) fn quad_palette(&self, q: usize) -> &[u32; MAX_PALETTE_COLORS] {
        &self
            .quad_palettes
            .as_ref()
            .expect("quad_palettes initialized by scan_hybrid_quadrant")[q]
    }

    /// Packs `self.indices[start..start + n_px]` into `self.packed` for
    /// 1/2/4-bpp palettes (`2..=16` colors); 8-bpp palettes (`17..=256`) are
    /// zero-copy and read directly from `self.indices` via
    /// [`Self::packed_indices`].
    #[inline]
    pub(super) fn pack_indices_range(
        &mut self,
        tier: super::arch::Tier,
        start: usize,
        n_px: usize,
        n_colors: usize,
    ) {
        if (2..=16).contains(&n_colors) {
            tier.pack_palette_indices(
                &self.indices[start..start + n_px],
                n_colors,
                &mut self.packed,
            );
        }
    }

    /// Returns the bitpacked index bytes for `n_px` pixels starting at
    /// `self.indices[start..]` with `n_colors` palette entries: zero-copy
    /// directly into `self.indices` for 8-bpp (`n_colors > 16`), or into
    /// `self.packed` for 1/2/4-bpp (`2..=16`).
    #[inline]
    pub(crate) fn packed_indices(&self, start: usize, n_px: usize, n_colors: usize) -> &[u8] {
        if n_colors <= 1 {
            &[]
        } else if n_colors > 16 {
            &self.indices[start..start + n_px]
        } else {
            &self.packed[..packed_palette_indices_len(n_px, n_colors)]
        }
    }
}

/// Validates the palette table header (`palette_bytes` length and color count
/// `2..=256`), returning `(n_colors, expected_packed_len)` for `n_pixels`.
#[inline]
pub(crate) fn parse_palette_header(
    pal_has_alpha: bool,
    palette_bytes: &[u8],
    n_pixels: usize,
) -> Result<(usize, usize)> {
    let entry_bytes = if pal_has_alpha { 4 } else { 3 };
    if !palette_bytes.len().is_multiple_of(entry_bytes) {
        bail!(
            "palette byte len {} is not a multiple of {entry_bytes}",
            palette_bytes.len()
        );
    }
    let n_colors = palette_bytes.len() / entry_bytes;
    if !(2..=MAX_PALETTE_COLORS).contains(&n_colors) {
        bail!("invalid palette color count {n_colors}");
    }
    Ok((n_colors, packed_palette_indices_len(n_pixels, n_colors)))
}

/// Validates `packed.len()`, canonical zero trailing padding bits, and that
/// every active palette index is `< n_colors` (using `kernel` SIMD for
/// non-power-of-two palette counts `3`, `5..=15`, and `17..=255`).
#[inline(always)]
pub(crate) fn validate_palette_packed<K: RowKernel>(
    kernel: K,
    n_colors: usize,
    packed: &[u8],
    n_pixels: usize,
) -> Result<()> {
    let expected_len = packed_palette_indices_len(n_pixels, n_colors);
    if packed.len() != expected_len {
        bail!(
            "packed palette indices len {} != expected {expected_len}",
            packed.len()
        );
    }
    if n_colors <= 2 {
        let rem = n_pixels & 7;
        if rem != 0 && (packed[n_pixels >> 3] >> rem) != 0 {
            bail!("non-zero trailing bits in 1-bpp palette stream");
        }
    } else if n_colors <= 4 {
        let rem = n_pixels & 3;
        if rem != 0 && (packed[n_pixels >> 2] >> (rem * 2)) != 0 {
            bail!("non-zero trailing bits in 2-bpp palette stream");
        }
        if n_colors == 3 && !kernel.validate_palette_indices(n_colors, packed) {
            bail!("palette index out of range for {n_colors}-color palette");
        }
    } else if n_colors <= 16 {
        if (n_pixels & 1) != 0 && (packed[n_pixels >> 1] >> 4) != 0 {
            bail!("non-zero trailing bits in 4-bpp palette stream");
        }
        if n_colors < 16 && !kernel.validate_palette_indices(n_colors, packed) {
            bail!("palette index out of range for {n_colors}-color palette");
        }
    } else if n_colors < MAX_PALETTE_COLORS && !kernel.validate_palette_indices(n_colors, packed) {
        bail!("palette index out of range for {n_colors}-color palette");
    }
    Ok(())
}

#[inline(always)]
fn read_palette_entry(pal_has_alpha: bool, palette_bytes: &[u8], idx: usize) -> Vec4u8 {
    if pal_has_alpha {
        let o = idx * 4;
        Vec4u8(
            palette_bytes[o],
            palette_bytes[o + 1],
            palette_bytes[o + 2],
            palette_bytes[o + 3],
        )
    } else {
        let o = idx * 3;
        Vec4u8(
            palette_bytes[o],
            palette_bytes[o + 1],
            palette_bytes[o + 2],
            0xFF,
        )
    }
}

#[inline(always)]
fn build_palette_lut8(
    pal_has_alpha: bool,
    palette_bytes: &[u8],
    n_colors: usize,
) -> [u32; MAX_PALETTE_COLORS] {
    let mut lut = [0u32; MAX_PALETTE_COLORS];
    if pal_has_alpha {
        for (dst, chunk) in lut[..n_colors]
            .iter_mut()
            .zip(palette_bytes.as_chunks::<4>().0)
        {
            *dst = u32::from_ne_bytes(*chunk);
        }
    } else {
        for (dst, chunk) in lut[..n_colors]
            .iter_mut()
            .zip(palette_bytes.as_chunks::<3>().0)
        {
            *dst = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], 0xFF]);
        }
    }
    lut
}

/// Validates all palette indices up front (leaving `frame` untouched on error)
/// and decodes the `tw x th` palette tile into `frame` at `(x0, y0)` via
/// `kernel`, using non-temporal streaming stores when `allow_stream` is `true`
/// and every row is aligned to `K::STREAM_ALIGN` with `tw % 16 == 0`.
///
/// Returns `Ok(streamed)` where `streamed` is `true` iff non-temporal stores
/// were issued (caller must call `kernel.fence_stream()`).
///
/// # Safety
/// `(x0, y0, tw, th)` must be non-empty (`tw > 0 && th > 0`), validated
/// in-bounds within `frame`, and disjoint from all other tiles being decoded
/// concurrently. `palette_bytes` and `n_colors` must have been validated by
/// [`parse_palette_header`].
#[inline(always)]
pub(crate) unsafe fn decode_palette_tile<K: RowKernel>(
    kernel: K,
    pal_has_alpha: bool,
    palette_bytes: &[u8],
    n_colors: usize,
    packed: &[u8],
    frame: &FrameRows,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    allow_stream: bool,
) -> Result<bool> {
    let n_px = tw * th;
    validate_palette_packed(kernel, n_colors, packed, n_px).location(loc!())?;

    // SAFETY: Caller guarantees `th > 0` and `(x0, y0, tw, th)` is in-bounds.
    let stream_rows = allow_stream
        && K::STREAM_ALIGN > 1
        && tw.is_multiple_of(16)
        && (unsafe { frame.row_ptr(y0, x0) } as usize).is_multiple_of(K::STREAM_ALIGN)
        && (frame.stride_px * 4).is_multiple_of(K::STREAM_ALIGN);

    let mut idx_pos = 0usize;
    if n_colors <= 2 {
        let c0 = read_palette_entry(pal_has_alpha, palette_bytes, 0);
        let c1 = read_palette_entry(pal_has_alpha, palette_bytes, 1);
        if stream_rows {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint;
                // `stream_rows` verified `STREAM_ALIGN`, `tw % 16 == 0`, and `idx_pos % 8 == 0`.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe { kernel.decode_palette_1bpp_row::<true>(c0, c1, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe {
                    kernel.decode_palette_1bpp_row::<false>(c0, c1, packed, idx_pos, dst_row);
                }
                idx_pos += tw;
            }
        }
    } else if n_colors <= 4 {
        let mut lut = [Vec4u8(0, 0, 0, 0xFF); 4];
        for (i, slot) in lut[..n_colors].iter_mut().enumerate() {
            *slot = read_palette_entry(pal_has_alpha, palette_bytes, i);
        }
        if stream_rows {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint;
                // `stream_rows` verified `STREAM_ALIGN`, `tw % 16 == 0`, and `idx_pos % 4 == 0`.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe { kernel.decode_palette_2bpp_row::<true>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe { kernel.decode_palette_2bpp_row::<false>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        }
    } else if n_colors <= 16 {
        let lut = PaletteLut4::from_bytes(pal_has_alpha, palette_bytes, n_colors);
        if stream_rows {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint;
                // `stream_rows` verified `STREAM_ALIGN`, `tw % 16 == 0`, and `idx_pos % 2 == 0`.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe { kernel.decode_palette_4bpp_row::<true>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe { kernel.decode_palette_4bpp_row::<false>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        }
    } else {
        let lut = build_palette_lut8(pal_has_alpha, palette_bytes, n_colors);
        if stream_rows {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint;
                // `stream_rows` verified `STREAM_ALIGN` and `tw % 16 == 0`.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe {
                    kernel.decode_palette_8bpp_row::<true>(
                        &lut,
                        &packed[idx_pos..idx_pos + tw],
                        dst_row,
                    );
                }
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                unsafe {
                    kernel.decode_palette_8bpp_row::<false>(
                        &lut,
                        &packed[idx_pos..idx_pos + tw],
                        dst_row,
                    );
                }
                idx_pos += tw;
            }
        }
    }
    Ok(stream_rows)
}

/// Validates `palette_bytes` and `packed` up front (including all active 2/4/8-bpp
/// indices via `kernel`), returning the `[Vec4u8; 256]` lookup table and active
/// color count `n_colors` (`2..=256`).
#[cfg(test)]
pub(crate) fn prepare_palette_lut<K: RowKernel>(
    kernel: K,
    pal_has_alpha: bool,
    palette_bytes: &[u8],
    packed: &[u8],
    n_pixels: usize,
) -> Result<([Vec4u8; MAX_PALETTE_COLORS], usize)> {
    let (n_colors, _) = parse_palette_header(pal_has_alpha, palette_bytes, n_pixels)?;
    validate_palette_packed(kernel, n_colors, packed, n_pixels)?;
    let mut lut = [Vec4u8(0, 0, 0, 0xFF); MAX_PALETTE_COLORS];
    for (i, slot) in lut[..n_colors].iter_mut().enumerate() {
        *slot = read_palette_entry(pal_has_alpha, palette_bytes, i);
    }
    Ok((lut, n_colors))
}

/// Infallibly decodes one validated row (`dst_row.len()` pixels) from `packed`
/// starting at pixel offset `*idx_pos`, advancing `*idx_pos` by `dst_row.len()`.
#[cfg(test)]
#[inline]
pub(crate) fn decode_palette_row(
    lut: &[Vec4u8; MAX_PALETTE_COLORS],
    n_colors: usize,
    packed: &[u8],
    idx_pos: &mut usize,
    dst_row: &mut [MaybeUninit<Vec4u8>],
) {
    let pos = *idx_pos;
    if n_colors <= 2 {
        decode_palette_1bpp_scalar(lut[0], lut[1], packed, pos, dst_row);
    } else if n_colors <= 4 {
        let lut2: [Vec4u8; 4] = lut[..4].try_into().unwrap();
        decode_palette_2bpp_scalar(&lut2, packed, pos, dst_row);
    } else if n_colors <= 16 {
        let lut4: [Vec4u8; 16] = lut[..16].try_into().unwrap();
        decode_palette_4bpp_scalar(&lut4, packed, pos, dst_row);
    } else {
        let mut lut8 = [0u32; MAX_PALETTE_COLORS];
        for (dst, &px) in lut8.iter_mut().zip(lut.iter()) {
            *dst = u32::from_ne_bytes([px.0, px.1, px.2, px.3]);
        }
        decode_palette_8bpp_scalar(&lut8, &packed[pos..pos + dst_row.len()], dst_row);
    }
    *idx_pos = pos + dst_row.len();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filtering::ScalarKernel;
    use crate::filtering::arch::Tier;

    fn encode_decode_palette_case(
        tier: Tier,
        colors: &[Vec4u8],
        has_alpha: bool,
        tw: usize,
        th: usize,
        stride_px: usize,
    ) {
        let mut frame = vec![Vec4u8(0xAA, 0xBB, 0xCC, 0xDD); stride_px * (th + 2)];
        let x0 = 2usize;
        let y0 = 1usize;
        for ry in 0..th {
            for rx in 0..tw {
                let c = colors[(ry * tw + rx) % colors.len()];
                frame[(y0 + ry) * stride_px + x0 + rx] = c;
            }
        }
        let rect = TileRect {
            x: x0 as u32,
            y: y0 as u32,
            w: tw as u32,
            h: th as u32,
        };
        let ptr = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
        let mut scratch = PaletteScratch::new();
        let res = if has_alpha {
            scratch.try_encode_2d::<true>(bp, stride_px, rect)
        } else {
            scratch.try_encode_2d::<false>(bp, stride_px, rect)
        };
        let n_colors = res.unwrap();
        assert_eq!(n_colors, colors.len());
        scratch.pack_indices_range(tier, 0, tw * th, n_colors);

        let packed = scratch.packed_indices(0, tw * th, n_colors);
        if n_colors == 1 {
            assert!(packed.is_empty());
            return;
        }
        assert_eq!(packed.len(), packed_palette_indices_len(tw * th, n_colors));

        let pal_has_alpha = has_alpha
            && scratch.palette[..n_colors]
                .iter()
                .any(|&c| (c >> 24) != 0xFF);
        let mut pal_bytes = Vec::new();
        for &c in &scratch.palette[..n_colors] {
            let b = c.to_le_bytes();
            pal_bytes.extend_from_slice(if pal_has_alpha { &b[..] } else { &b[..3] });
        }
        let (lut, dec_n) =
            prepare_palette_lut(ScalarKernel, pal_has_alpha, &pal_bytes, packed, tw * th).unwrap();
        assert_eq!(dec_n, n_colors);

        let mut idx_pos = 0;
        let mut out_row = vec![MaybeUninit::uninit(); tw];
        for ry in 0..th {
            decode_palette_row(&lut, dec_n, packed, &mut idx_pos, &mut out_row);
            for rx in 0..tw {
                let mut exp = frame[(y0 + ry) * stride_px + x0 + rx];
                if !has_alpha {
                    exp.3 = 0xFF;
                }
                // SAFETY: `decode_palette_row` initializes every element.
                assert_eq!(unsafe { out_row[rx].assume_init() }, exp);
            }
        }
    }

    #[test]
    fn test_palette_1_2_4_8_bpp_and_overflow_bailout() {
        // Test exact boundary color counts: 1, 2 (1bpp), 3, 4 (2bpp), 5, 15, 16 (4bpp),
        // 17, 128, 255, 256 (8bpp), with odd and SIMD-crossing dimensions across all
        // supported tiers.
        for tier in Tier::supported_tiers() {
            for n in [1usize, 2, 3, 4, 5, 15, 16, 17, 128, 255, 256] {
                let colors: Vec<Vec4u8> = (0..n)
                    .map(|i| Vec4u8(i as u8, (i * 3) as u8, (i * 7) as u8, 0xFF))
                    .collect();
                encode_decode_palette_case(tier, &colors, false, 19, 17, 24);
                encode_decode_palette_case(tier, &colors, true, 19, 17, 24);
                encode_decode_palette_case(tier, &colors, false, 65, 5, 72);
            }

            // Translucent palette entries (same RGB, different alpha).
            let trans_colors = vec![
                Vec4u8(10, 20, 30, 0x10),
                Vec4u8(10, 20, 30, 0x80),
                Vec4u8(10, 20, 30, 0xFF),
            ];
            encode_decode_palette_case(tier, &trans_colors, true, 7, 5, 12);
        }

        // 257 unique colors must return Err(overflow_ry) (early bailout).
        let pixels: Vec<Vec4u8> = (0..257u32)
            .map(|i| Vec4u8((i & 0xFF) as u8, (i >> 8) as u8, 0, 0xFF))
            .collect();
        let ptr = pixels.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
        let mut scratch = PaletteScratch::new();
        assert_eq!(
            scratch.try_encode_2d::<false>(
                bp,
                257,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 257,
                    h: 1,
                },
            ),
            Err(0)
        );
        // Multi-row overflow reports the exact row index where color #257 appeared.
        let mut multi = vec![Vec4u8(0, 10, 20, 0xFF); 16 * 20];
        for (i, px) in multi[..256].iter_mut().enumerate() {
            *px = Vec4u8((i & 0xFF) as u8, 10, 20, 0xFF);
        }
        multi[18 * 16 + 5] = Vec4u8(99, 88, 77, 0xFF);
        let mptr = multi.as_ptr();
        let mbp = unsafe { BufferPointer::new(&mptr, multi.len()) };
        assert_eq!(
            scratch.try_encode_2d::<false>(
                mbp,
                16,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 20,
                },
            ),
            Err(18)
        );
    }

    #[test]
    fn test_palette_decode_rejects_malformed_inputs() {
        // Out-of-range 2-bpp index (3 for a 3-color palette) caught up front in
        // `prepare_palette_lut` across start, mid-SIMD-chunk, and tail offsets.
        let pal3 = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert!(prepare_palette_lut(ScalarKernel, false, &pal3, &[0b11], 1).is_err());
        for bad_byte in [0, 31, 63, 64, 129] {
            for shift in [0u8, 2, 4, 6] {
                let mut packed = vec![0b10_01_00_10u8; 130]; // valid 0/1/2 lanes only
                packed[bad_byte] |= 0b11 << shift;
                assert!(
                    prepare_palette_lut(ScalarKernel, false, &pal3, &packed, 130 * 4).is_err(),
                    "expected OOB 2-bpp rejection at byte={bad_byte} shift={shift}"
                );
            }
        }

        // Out-of-range 4-bpp index (`>= n_colors` in lo or hi nibble) caught up front.
        let pal5 = vec![0u8; 5 * 3];
        assert!(prepare_palette_lut(ScalarKernel, false, &pal5, &[0x0A], 1).is_err());
        for bad_byte in [0, 31, 63, 64, 129] {
            for bad_val in [0x05u8, 0x50u8, 0x0Fu8, 0xF0u8] {
                let mut packed = vec![0x43u8; 130]; // valid 3/4 nibbles
                packed[bad_byte] = bad_val;
                assert!(
                    prepare_palette_lut(ScalarKernel, false, &pal5, &packed, 130 * 2).is_err(),
                    "expected OOB 4-bpp rejection at byte={bad_byte} val={bad_val:#x}"
                );
            }
        }

        // Out-of-range 8-bpp index (`>= n_colors`) caught up front across start/mid/tail.
        let pal17 = vec![0u8; 17 * 3];
        assert!(prepare_palette_lut(ScalarKernel, false, &pal17, &[17], 1).is_err());
        for bad_byte in [0, 31, 63, 64, 127, 128, 131] {
            let mut packed = vec![16u8; 132];
            packed[bad_byte] = 17;
            assert!(
                prepare_palette_lut(ScalarKernel, false, &pal17, &packed, 132).is_err(),
                "expected OOB 8-bpp rejection at byte={bad_byte}"
            );
        }

        // Non-zero trailing padding bits on 1/2/4-bpp.
        let pal2 = vec![0u8; 2 * 3];
        assert!(prepare_palette_lut(ScalarKernel, false, &pal2, &[0b0000_0010], 1).is_err());
        assert!(prepare_palette_lut(ScalarKernel, false, &pal3, &[0b0000_0100], 1).is_err());
        assert!(prepare_palette_lut(ScalarKernel, false, &pal5, &[0x10], 1).is_err());

        // Invalid palette byte length / color count (0, 1, 257) / packed length.
        assert!(prepare_palette_lut(ScalarKernel, false, &[], &[], 1).is_err());
        assert!(prepare_palette_lut(ScalarKernel, false, &[0, 1], &[0], 1).is_err());
        assert!(prepare_palette_lut(ScalarKernel, false, &[0, 1, 2], &[], 1).is_err());
        let pal257 = vec![0u8; 257 * 3];
        assert!(prepare_palette_lut(ScalarKernel, false, &pal257, &[0], 1).is_err());
        assert!(prepare_palette_lut(ScalarKernel, false, &pal2, &[0, 0], 1).is_err());

        // Verify OOB index leaves destination frame untouched (zero partial corruption).
        let sentinel = Vec4u8(0xDE, 0xAD, 0xBE, 0xEF);
        let mut canvas = vec![MaybeUninit::new(sentinel); 16 * 4];
        let frame = FrameRows {
            base: canvas.as_mut_ptr(),
            stride_px: 16,
        };
        let mut bad_2bpp = vec![0u8; 16]; // 64 pixels
        bad_2bpp[15] = 0b1100_0000; // last pixel OOB for 3-color palette
        assert!(
            unsafe {
                decode_palette_tile(
                    ScalarKernel,
                    false,
                    &pal3,
                    3,
                    &bad_2bpp,
                    &frame,
                    0,
                    0,
                    16,
                    4,
                    false,
                )
            }
            .is_err()
        );
        for slot in &canvas {
            // SAFETY: Every element was initialized to `sentinel`.
            assert_eq!(unsafe { slot.assume_init() }, sentinel);
        }
    }

    fn oracle_is_text_safe(frame: &[Vec4u8], stride_px: usize, rect: TileRect) -> bool {
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let n_px = rect.w as usize * rect.h as usize;
        for ry in 0..rect.h as usize {
            for rx in 0..rect.w as usize {
                let px = frame[(rect.y as usize + ry) * stride_px + rect.x as usize + rx];
                let rgb = u32::from_le_bytes([px.0, px.1, px.2, 0xFF]);
                *counts.entry(rgb).or_insert(0) += 1;
            }
        }
        if counts.len() <= MAX_PALETTE_COLORS {
            return true;
        }
        let max_cnt = counts.values().copied().max().unwrap_or(0);
        max_cnt * 100 >= n_px * TEXT_SAFE_DOMINANT_BG_PCT
    }

    fn assert_scan_matches_oracle(
        scratch: &mut PaletteScratch,
        frame: &[Vec4u8],
        stride_px: usize,
        rect: TileRect,
        track_alpha: bool,
    ) {
        let ptr = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
        let exp_text_safe = oracle_is_text_safe(frame, stride_px, rect);
        let tier = Tier::detect();
        let mut ref_scratch = PaletteScratch::new();
        let ref_pal = if track_alpha {
            ref_scratch.try_encode_2d::<true>(bp, stride_px, rect)
        } else {
            ref_scratch.try_encode_2d::<false>(bp, stride_px, rect)
        };
        if let Ok(ref_n) = ref_pal {
            ref_scratch.pack_indices_range(tier, 0, rect.w as usize * rect.h as usize, ref_n);
        }

        let n_px = rect.w as usize * rect.h as usize;
        let scan = if track_alpha {
            scratch.scan_hybrid_leaf::<true>(bp, stride_px, rect)
        } else {
            scratch.scan_hybrid_leaf::<false>(bp, stride_px, rect)
        };
        assert_eq!(scan.is_text_safe(), exp_text_safe);
        match (scan, ref_pal) {
            (HybridScan::Solid(px), Ok(1)) => {
                assert_eq!(px, ref_scratch.palette[0].to_le_bytes());
            },
            (HybridScan::Palette { n_colors }, Ok(ref_n)) => {
                assert_eq!(n_colors, ref_n);
                assert_eq!(
                    scratch.palette[..n_colors],
                    ref_scratch.palette[..ref_n],
                    "palette table mismatch"
                );
                scratch.pack_indices_range(tier, 0, n_px, n_colors);
                assert_eq!(
                    scratch.packed_indices(0, n_px, n_colors),
                    ref_scratch.packed_indices(0, n_px, ref_n),
                    "packed indices mismatch"
                );
            },
            (HybridScan::TextSafeNoPalette, Err(_)) => assert!(exp_text_safe),
            (HybridScan::Photo, Err(_)) => assert!(!exp_text_safe),
            (got, expected) => panic!(
                "scan_hybrid_leaf mismatch: got={got:?}, ref_pal={expected:?}, oracle_text_safe={exp_text_safe}"
            ),
        }

        if n_px <= SUBTILE_PIXELS {
            for q in 0..4 {
                let qscan = if track_alpha {
                    scratch.scan_hybrid_quadrant::<true>(q, bp, stride_px, rect)
                } else {
                    scratch.scan_hybrid_quadrant::<false>(q, bp, stride_px, rect)
                };
                assert_eq!(qscan, scan, "quadrant {q} scan differs from leaf scan");
                if let HybridScan::Palette { n_colors } = qscan {
                    assert_eq!(
                        scratch.quad_palette(q)[..n_colors],
                        ref_scratch.palette[..n_colors]
                    );
                    let start = q * SUBTILE_PIXELS;
                    scratch.pack_indices_range(tier, start, n_px, n_colors);
                    assert_eq!(
                        scratch.packed_indices(start, n_px, n_colors),
                        ref_scratch.packed_indices(0, n_px, n_colors)
                    );
                }
            }
        }
    }

    #[test]
    fn test_is_text_safe_thresholds_and_misra_gries_adversarial() {
        let mut scratch = PaletteScratch::new();
        let run = |scratch: &mut PaletteScratch, pixels: &[Vec4u8], w: u32, h: u32| -> bool {
            let r = TileRect { x: 0, y: 0, w, h };
            assert_scan_matches_oracle(scratch, pixels, w as usize, r, false);
            assert_scan_matches_oracle(scratch, pixels, w as usize, r, true);
            let ptr = pixels.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
            scratch
                .scan_hybrid_leaf::<false>(bp, w as usize, r)
                .is_text_safe()
        };
        let unique_color = |i: usize| -> Vec4u8 {
            Vec4u8(
                (i & 0xFF) as u8,
                ((i >> 8) & 0xFF) as u8,
                ((i >> 16) & 0xFF) as u8,
                0xFF,
            )
        };

        // 1. Exactly 256 unique RGB colors (even with > 256 unique BGRA via varying alpha) -> true.
        let mut px256: Vec<Vec4u8> = (0..1000)
            .map(|i| {
                let mut c = unique_color(i % 256);
                c.3 = (i % 251) as u8;
                c
            })
            .collect();
        assert!(run(&mut scratch, &px256, 40, 25));

        // 2. 257 unique RGB colors uniformly distributed (~0.4% each) -> false.
        px256[999] = unique_color(256);
        assert!(!run(&mut scratch, &px256, 40, 25));

        // 3. Exact 35% boundary (`n_px = 1000`: 349 -> false, 350 -> true;
        //    `n_px = 1001`: 350 -> false, 351 -> true; also width < 24 and >= 24).
        let dom = Vec4u8(250, 251, 252, 0xFF);
        for (w, h, below, at_thresh) in [
            (40u32, 25u32, 349usize, 350usize),
            (77, 13, 350, 351),
            (20, 50, 349, 350),
            (128, 8, 358, 359),
        ] {
            let n = (w * h) as usize;
            // Dominant color placed at the end (worst case for naive front-sampling).
            let mut tail_below: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
            for px in &mut tail_below[n - below..] {
                *px = dom;
            }
            assert!(!run(&mut scratch, &tail_below, w, h));

            let mut tail_at = tail_below;
            tail_at[n - at_thresh] = dom;
            assert!(run(&mut scratch, &tail_at, w, h));

            // Dominant color at the beginning.
            let mut head_at: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
            for px in &mut head_at[..at_thresh] {
                *px = dom;
            }
            assert!(run(&mut scratch, &head_at, w, h));

            // Dominant RGB color split across 8 distinct alpha values (translucent
            // Argb8888: no single BGRA color reaches 35%, but RGB reaches 35%!).
            let mut trans_dom_at = tail_at.clone();
            for (k, px) in trans_dom_at.iter_mut().enumerate() {
                px.3 = 0x80 + (k & 7) as u8;
            }
            assert!(run(&mut scratch, &trans_dom_at, w, h));
        }

        // 4. Misra-Gries adversarial cancellation orderings: interleave `[u_a, u_b, dom]`
        //    repeatedly so both slots constantly cancel out. `dom` still survives!
        for (dom_cnt, expected) in [(349usize, false), (350, true)] {
            let n = 1000usize;
            let mut adv = Vec::with_capacity(n);
            let mut next_u = 1usize;
            let mut dom_left = dom_cnt;
            while adv.len() < n {
                if (dom_left > 0 && adv.len() % 3 == 2) || n - adv.len() <= dom_left {
                    adv.push(dom);
                    dom_left -= 1;
                } else {
                    adv.push(unique_color(next_u));
                    next_u += 1;
                }
            }
            assert_eq!(run(&mut scratch, &adv, 40, 25), expected);
            assert_eq!(
                expected,
                oracle_is_text_safe(
                    &adv,
                    40,
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 40,
                        h: 25
                    }
                )
            );
        }

        // 5. Two competing ~35% colors (`350` of A, `350` of B, `300` unique) -> true;
        //    `349` of A, `349` of B, `302` unique -> false.
        for (cnt, expected) in [(349usize, false), (350, true)] {
            let mut dual = Vec::with_capacity(1000);
            let a = Vec4u8(1, 2, 3, 0xFF);
            let b = Vec4u8(4, 5, 6, 0xFF);
            for i in 0..cnt {
                dual.push(a);
                dual.push(b);
                if i < 1000 - 2 * cnt {
                    dual.push(unique_color(1000 + i));
                }
            }
            while dual.len() < 1000 {
                dual.push(unique_color(5000 + dual.len()));
            }
            assert_eq!(run(&mut scratch, &dual, 40, 25), expected);
        }

        // 6. Padded stride and non-zero `(x0, y0)`: outer solid background must not leak into rect.
        let stride_px = 64usize;
        let mut padded = vec![dom; stride_px * 50];
        let rect = TileRect {
            x: 7,
            y: 5,
            w: 30,
            h: 20,
        };
        for ry in 0..rect.h as usize {
            for rx in 0..rect.w as usize {
                padded[(rect.y as usize + ry) * stride_px + rect.x as usize + rx] =
                    unique_color(ry * 30 + rx + 1);
            }
        }
        assert_scan_matches_oracle(&mut scratch, &padded, stride_px, rect, false);
        assert_scan_matches_oracle(&mut scratch, &padded, stride_px, rect, true);
        let ptr = padded.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, padded.len()) };
        assert_eq!(
            scratch.scan_hybrid_leaf::<false>(bp, stride_px, rect),
            HybridScan::Photo
        );

        // 7. Solid, small palette (2/4/16/256 colors), and garbage X bytes on Xrgb8888.
        for n_col in [1usize, 2, 4, 16, 256] {
            let mut buf = Vec::with_capacity(32 * 24);
            for i in 0..(32 * 24) {
                let mut c = unique_color(i % n_col);
                c.3 = ((i * 19 + 7) & 0xFF) as u8; // garbage X / varying alpha
                buf.push(c);
            }
            let r = TileRect {
                x: 0,
                y: 0,
                w: 32,
                h: 24,
            };
            assert_scan_matches_oracle(&mut scratch, &buf, 32, r, false);
            assert_scan_matches_oracle(&mut scratch, &buf, 32, r, true);
        }

        // 8. Oracle cross-check across diverse pseudo-random and bimodal tiles
        //    (covering widths < 24 and >= 24, opaque and translucent).
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        for case in 0..60usize {
            let w = 16 + (case * 5) % 41;
            let h = 16 + (case * 3) % 21;
            let n = w * h;
            let mut buf = Vec::with_capacity(n);
            let bg_pct = (case * 7) % 60;
            let vary_alpha = case % 3 == 0;
            for i in 0..n {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (rng >> 32) as usize;
                let mut px = if (v % 100) < bg_pct {
                    dom
                } else if case % 5 == 0 {
                    unique_color(v % 250)
                } else {
                    unique_color(1000 + (v ^ i) % 10_000)
                };
                if vary_alpha {
                    px.3 = (0x80 + (v & 0x7F)) as u8;
                }
                buf.push(px);
            }
            let r = TileRect {
                x: 0,
                y: 0,
                w: w as u32,
                h: h as u32,
            };
            assert_scan_matches_oracle(&mut scratch, &buf, w, r, false);
            assert_scan_matches_oracle(&mut scratch, &buf, w, r, true);
        }
    }

    #[test]
    fn test_misra_gries_16lane_stripes_odd_widths_and_early_exit() {
        let mut scratch = PaletteScratch::new();
        let unique_color = |i: usize| -> Vec4u8 {
            Vec4u8(
                (i & 0xFF) as u8,
                ((i >> 8) & 0xFF) as u8,
                ((i >> 16) & 0xFF) as u8,
                0xFF,
            )
        };
        let dom = Vec4u8(0xFA, 0xFB, 0xFC, 0xFF);
        let threshold_for = |n: usize| (n * TEXT_SAFE_DOMINANT_BG_PCT).div_ceil(100);

        // 1. Every column stripe modulo 16 (`0..16`) at exact `threshold - 1`,
        //    `threshold`, and `threshold + 1`: concentrates `dom` into 8 stripes
        //    starting at `(col + k) % 16` after an overflow prefix so all 16
        //    AVX2 lanes are exercised as leading, interior, and trailing lanes.
        let (sw, sh) = (32usize, 40usize);
        let sn = sw * sh;
        let sth = threshold_for(sn);
        let srect = TileRect {
            x: 0,
            y: 0,
            w: sw as u32,
            h: sh as u32,
        };
        for col in 0..16usize {
            for (cnt, expected) in [(sth - 1, false), (sth, true), (sth + 1, true)] {
                let mut buf: Vec<Vec4u8> = (0..sn).map(|i| unique_color(i + 1)).collect();
                let mut placed = 0usize;
                for y in 9..sh {
                    for x in 0..sw {
                        if placed < cnt && (x + 16 - col) % 16 < 8 {
                            buf[y * sw + x] = dom;
                            placed += 1;
                        }
                    }
                }
                assert_eq!(placed, cnt);
                assert_scan_matches_oracle(&mut scratch, &buf, sw, srect, false);
                assert_scan_matches_oracle(&mut scratch, &buf, sw, srect, true);
                let p = buf.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, buf.len()) };
                assert_eq!(
                    scratch
                        .scan_hybrid_leaf::<false>(bp, sw, srect)
                        .is_text_safe(),
                    expected,
                    "stripe col={col} cnt={cnt}"
                );
            }
        }

        // 2. Single-lane suffix heavy hitter + prefix merge (`col in 0..16`):
        //    forces `MgState::merge_weighted` to combine prefix counts with a
        //    single surviving AVX2 lane `col` without self-cancellation.
        for col in 0..16usize {
            let (w, h) = (16usize, 48usize);
            let n = w * h;
            let th = threshold_for(n);
            let rect = TileRect {
                x: 0,
                y: 0,
                w: w as u32,
                h: h as u32,
            };
            for (cnt, expected) in [(th - 1, false), (th, true)] {
                let mut buf = vec![Vec4u8(0, 0, 0, 0xFF); n];
                // Fill prefix (`0..400`) with `cnt - 24` copies of `dom` + 255 other
                // colors so overflow occurs at pixel 400 (`ovf_ry = 25, ovf_x = 0`),
                // then put the remaining 24 copies exclusively in column `col`.
                let suf_dom = 22usize;
                let pre_dom = cnt - suf_dom;
                buf[..pre_dom].fill(dom);
                for (u, px) in (1usize..).zip(&mut buf[pre_dom..]) {
                    *px = unique_color(u);
                }
                for ry in (h - suf_dom)..h {
                    buf[ry * w + col] = dom;
                }
                assert_scan_matches_oracle(&mut scratch, &buf, w, rect, false);
                let p = buf.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, buf.len()) };
                assert_eq!(
                    scratch
                        .scan_hybrid_leaf::<false>(bp, w, rect)
                        .is_text_safe(),
                    expected,
                    "single-lane merge col={col} cnt={cnt}"
                );
            }
        }

        // 3. All boundary/odd tile widths `tw = 1..=33` with padded stride,
        //    non-zero `(x0, y0)`, and non-zero `ovf_x` across row boundaries.
        for tw in 1..=33usize {
            let th = (520usize).div_ceil(tw).max(12);
            let n = tw * th;
            let thresh = threshold_for(n);
            let stride = tw + 13;
            let (x0, y0) = (5usize, 3usize);
            let rect = TileRect {
                x: x0 as u32,
                y: y0 as u32,
                w: tw as u32,
                h: th as u32,
            };
            for (cnt, expected) in [(thresh - 1, false), (thresh, true)] {
                // Fill outer padding with `dom` so out-of-rect reads would corrupt result.
                let mut padded = vec![dom; stride * (y0 + th + 4)];
                let mut idx = 0usize;
                for ry in 0..th {
                    for rx in 0..tw {
                        let px = if idx >= n - cnt {
                            dom
                        } else {
                            unique_color(idx + 1)
                        };
                        padded[(y0 + ry) * stride + x0 + rx] = px;
                        idx += 1;
                    }
                }
                assert_scan_matches_oracle(&mut scratch, &padded, stride, rect, false);
                let p = padded.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, padded.len()) };
                assert_eq!(
                    scratch
                        .scan_hybrid_leaf::<false>(bp, stride, rect)
                        .is_text_safe(),
                    expected,
                    "tw={tw} th={th} cnt={cnt}"
                );
            }
        }

        // 4. Periodic early-exit edge cases:
        //    (a) Left-gutter column 0 minority + lane-8 (`b.c0[0]`) dominant fill.
        //    (b) Stale `b.c0[0]` decremented to `n0 == 0` right before `(ry & 7) == 7`
        //        while total `dom == threshold - 1` (must NOT false-positive).
        //    (c) Translucent `finish_translucent_rgb -> finish_misra_gries_from_counts`
        //        handoff with dominant RGB split across 16 alpha values.
        {
            let (w, h) = (64usize, 24usize);
            let n = w * h;
            let th = threshold_for(n);
            let rect = TileRect {
                x: 0,
                y: 0,
                w: w as u32,
                h: h as u32,
            };
            let gutter = Vec4u8(1, 2, 3, 0xFF);
            // (a) Gutter on col 0, `dom` on cols 1..64 starting row 5 (exceeds `th` by row 15).
            let mut buf: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 10)).collect();
            for ry in 0..h {
                buf[ry * w] = gutter;
            }
            let mut placed = 0usize;
            for ry in 5..h {
                for rx in 1..w {
                    if placed < th {
                        buf[ry * w + rx] = dom;
                        placed += 1;
                    }
                }
            }
            assert_scan_matches_oracle(&mut scratch, &buf, w, rect, false);

            // (b) Stale `b.c0[0]` with `n0 == 0` on row 7: put `dom` in lane 8 on row 5,
            //     a distinct color in lane 8 on row 6, and a 3rd distinct color in lane 8
            //     on row 7 (decrementing both slots in lane 8 to 0 while leaving stale `c0`).
            let mut stale: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 100)).collect();
            stale[5 * w + 8] = dom;
            stale[6 * w + 8] = Vec4u8(9, 8, 7, 0xFF);
            stale[7 * w + 8] = Vec4u8(6, 5, 4, 0xFF);
            let mut need = th - 2; // total `dom` = `th - 1`!
            for ry in 8..h {
                for rx in 0..w {
                    if rx != 8 && need > 0 {
                        stale[ry * w + rx] = dom;
                        need -= 1;
                    }
                }
            }
            assert_scan_matches_oracle(&mut scratch, &stale, w, rect, false);
            let p = stale.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, stale.len()) };
            assert_eq!(
                scratch.scan_hybrid_leaf::<false>(bp, w, rect),
                HybridScan::Photo
            );

            // (c) Translucent Argb8888 handoff: `th - 1` vs `th` with varying alpha.
            for (cnt, expected) in [(th - 1, false), (th, true)] {
                let mut tr: Vec<Vec4u8> = (0..n)
                    .map(|i| {
                        let mut c = unique_color(i + 50);
                        c.3 = 0x80 + (i & 0x7F) as u8;
                        c
                    })
                    .collect();
                for i in 0..cnt {
                    let mut c = dom;
                    c.3 = 0x40 + (i & 15) as u8;
                    tr[n - 1 - i] = c;
                }
                assert_scan_matches_oracle(&mut scratch, &tr, w, rect, true);
                let p = tr.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, tr.len()) };
                assert_eq!(
                    scratch.scan_hybrid_leaf::<true>(bp, w, rect).is_text_safe(),
                    expected
                );
            }
        }

        // 5. Full `128x128` and `256x256` (`TILE_PIXELS = 65536`) boundary sweep
        //    (skipped under Miri to keep Miri runtime bounded).
        #[cfg(not(miri))]
        for side in [128usize, 256usize] {
            let n = side * side;
            let th = threshold_for(n);
            let rect = TileRect {
                x: 0,
                y: 0,
                w: side as u32,
                h: side as u32,
            };
            for (cnt, expected) in [(th - 1, false), (th, true), (th + 1, true)] {
                let mut buf: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
                for px in &mut buf[n - cnt..] {
                    *px = dom;
                }
                let p = buf.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, buf.len()) };
                assert_eq!(
                    scratch
                        .scan_hybrid_leaf::<false>(bp, side, rect)
                        .is_text_safe(),
                    expected,
                    "side={side} cnt={cnt}"
                );
            }
        }

        // 6. Direct `mg_avx2::pass1` vs `mg_pass1_scalar` invariant and decision
        //    parity across widths `1..=33`, `64`, and `128` with non-zero `ovf_x`.
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut rng = 0xCAFE_BABE_1616_2026u64;
            for &(tw, th) in &[
                (1usize, 40usize),
                (7, 30),
                (15, 24),
                (16, 24),
                (17, 24),
                (31, 24),
                (32, 24),
                (33, 24),
                (64, 24),
                (128, 16),
            ] {
                let n = tw * th;
                let thresh = threshold_for(n);
                let mut buf = Vec::with_capacity(n);
                for i in 0..n {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = (rng >> 32) as usize;
                    buf.push(if v % 100 < 36 {
                        dom
                    } else {
                        unique_color(1 + (v ^ i) % 4000)
                    });
                }
                let ovf_ry = 2usize.min(th - 1);
                let ovf_x = (tw * 3 / 5).min(tw - 1);
                let prefix_len = ovf_ry * tw + ovf_x;
                let mut init = MgState::default();
                let mut pre_counts = std::collections::HashMap::<u32, usize>::new();
                for &px in &buf[..prefix_len] {
                    let c = u32::from_le_bytes([px.0, px.1, px.2, 0xFF]);
                    init.push(c);
                    *pre_counts.entry(c).or_insert(0) += 1;
                }
                init.normalize();
                let p = buf.as_ptr();
                let bp = unsafe { BufferPointer::new(&p, buf.len()) };
                let suffix = MgSuffix {
                    aos: bp,
                    stride_px: tw,
                    rect: TileRect {
                        x: 0,
                        y: 0,
                        w: tw as u32,
                        h: th as u32,
                    },
                    ovf_ry,
                    ovf_x,
                    pf_rows: false,
                };
                let mut st_scalar = init;
                let mut st_avx2 = init;
                let early_s = unsafe { mg_pass1_scalar(suffix, thresh, &mut st_scalar) };
                let early_a = unsafe { mg_avx2::pass1(suffix, thresh, &mut st_avx2) };

                let resolve = |early: bool, mut st: MgState| -> bool {
                    if early {
                        return true;
                    }
                    st.normalize();
                    if st.n0 >= thresh {
                        return true;
                    }
                    assert!(st.n0 + st.n1 <= n && (n - st.n0 - st.n1).is_multiple_of(3));
                    let dec = (n - st.n0 - st.n1) / 3;
                    let c0 = st.n0 > 0 && st.n0 + dec >= thresh;
                    let c1 = st.n1 > 0 && st.n1 + dec >= thresh;
                    if !c0 {
                        return false;
                    }
                    let (s0, s1) = unsafe { mg_count_suffix(suffix, st.c0, st.c1, c1) };
                    pre_counts.get(&st.c0).copied().unwrap_or(0) + s0 as usize >= thresh
                        || (c1
                            && pre_counts.get(&st.c1).copied().unwrap_or(0) + s1 as usize >= thresh)
                };
                let mut all_counts = std::collections::HashMap::<u32, usize>::new();
                for &px in &buf {
                    let c = u32::from_le_bytes([px.0, px.1, px.2, 0xFF]);
                    *all_counts.entry(c).or_insert(0) += 1;
                }
                let expected = all_counts.values().copied().max().unwrap_or(0) >= thresh;
                assert_eq!(resolve(early_s, st_scalar), expected, "scalar tw={tw}");
                assert_eq!(resolve(early_a, st_avx2), expected, "avx2 tw={tw}");
            }
        }
    }

    fn colors_hashing_to(slot: usize, count: usize, alpha: u8) -> Vec<Vec4u8> {
        let mut out = Vec::with_capacity(count);
        let mut i = 0u32;
        while out.len() < count {
            let px = Vec4u8(
                (i & 0xFF) as u8,
                ((i >> 8) & 0xFF) as u8,
                ((i >> 16) & 0xFF) as u8,
                alpha,
            );
            let key = u32::from_le_bytes([px.0, px.1, px.2, alpha]);
            if color_hash(key) == slot {
                out.push(px);
            }
            i += 1;
        }
        out
    }

    #[test]
    fn test_color_table_epoch_wraparound_clears_stale_entries() {
        let c0 = Vec4u8(10, 20, 30, 0xFF);
        let c1 = Vec4u8(40, 50, 60, 0xFF);
        let c2 = Vec4u8(70, 80, 90, 0xFF);
        let c3 = Vec4u8(100, 110, 120, 0xFF);
        let c0_u32 = u32::from_le_bytes([c0.0, c0.1, c0.2, c0.3]);
        let c1_u32 = u32::from_le_bytes([c1.0, c1.1, c1.2, c1.3]);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 2,
        };

        // 1. `try_encode_2d` across `u16::MAX -> 1` wraparound for both `HAS_ALPHA` modes:
        //    stale epoch-1 entries `[c0 -> 0, c1 -> 1]` must be cleared so a post-wrap
        //    tile starting with `[c1, c0]` assigns `c1 -> 0, c0 -> 1` cleanly.
        for has_alpha in [false, true] {
            let mut scratch = PaletteScratch::new();
            let tile_epoch1: Vec<Vec4u8> =
                (0..32).map(|i| if i % 2 == 0 { c0 } else { c1 }).collect();
            let p1 = tile_epoch1.as_ptr();
            let bp1 = unsafe { BufferPointer::new(&p1, tile_epoch1.len()) };
            let n1 = if has_alpha {
                scratch.try_encode_2d::<true>(bp1, 16, rect).unwrap()
            } else {
                scratch.try_encode_2d::<false>(bp1, 16, rect).unwrap()
            };
            assert_eq!(n1, 2);
            assert_eq!(scratch.table.cur_epoch, 1);
            assert_eq!(scratch.palette[..2], [c0_u32, c1_u32]);

            // Jump right before wraparound (`u16::MAX - 1` -> `u16::MAX` -> `1`).
            scratch.table.cur_epoch = u16::MAX - 1;
            let tile_max: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c2 } else { c3 }).collect();
            let p_max = tile_max.as_ptr();
            let bp_max = unsafe { BufferPointer::new(&p_max, tile_max.len()) };
            let n_max = if has_alpha {
                scratch.try_encode_2d::<true>(bp_max, 16, rect).unwrap()
            } else {
                scratch.try_encode_2d::<false>(bp_max, 16, rect).unwrap()
            };
            assert_eq!(n_max, 2);
            assert_eq!(scratch.table.cur_epoch, u16::MAX);

            // Reversed order `[c1, c0]` on wrap to epoch `1` would corrupt indices if
            // stale epoch-1 entries survived wraparound.
            let tile_wrapped: Vec<Vec4u8> =
                (0..32).map(|i| if i % 2 == 0 { c1 } else { c0 }).collect();
            let p_wrap = tile_wrapped.as_ptr();
            let bp_wrap = unsafe { BufferPointer::new(&p_wrap, tile_wrapped.len()) };
            let n_wrap = if has_alpha {
                scratch.try_encode_2d::<true>(bp_wrap, 16, rect).unwrap()
            } else {
                scratch.try_encode_2d::<false>(bp_wrap, 16, rect).unwrap()
            };
            assert_eq!(n_wrap, 2);
            assert_eq!(scratch.table.cur_epoch, 1);
            assert_eq!(scratch.palette[..2], [c1_u32, c0_u32]);
            for (i, &idx) in scratch.indices[..32].iter().enumerate() {
                assert_eq!(idx, (i % 2) as u8);
            }
        }

        // 2. `scan_hybrid_leaf` across `u16::MAX -> 1` wraparound (both `TRACK_ALPHA` modes),
        //    plus `finish_translucent_rgb` triggering the wraparound internally.
        for track_alpha in [false, true] {
            let mut scratch = PaletteScratch::new();
            let tile_epoch1: Vec<Vec4u8> =
                (0..32).map(|i| if i % 2 == 0 { c0 } else { c1 }).collect();
            let p1 = tile_epoch1.as_ptr();
            let bp1 = unsafe { BufferPointer::new(&p1, tile_epoch1.len()) };
            let s1 = if track_alpha {
                scratch.scan_hybrid_leaf::<true>(bp1, 16, rect)
            } else {
                scratch.scan_hybrid_leaf::<false>(bp1, 16, rect)
            };
            assert_eq!(s1, HybridScan::Palette { n_colors: 2 });
            assert_eq!(scratch.table.cur_epoch, 1);
            assert_eq!(scratch.palette[..2], [c0_u32, c1_u32]);

            scratch.table.cur_epoch = u16::MAX;
            let tile_wrapped: Vec<Vec4u8> =
                (0..32).map(|i| if i % 2 == 0 { c1 } else { c0 }).collect();
            let pw = tile_wrapped.as_ptr();
            let bpw = unsafe { BufferPointer::new(&pw, tile_wrapped.len()) };
            let sw = if track_alpha {
                scratch.scan_hybrid_leaf::<true>(bpw, 16, rect)
            } else {
                scratch.scan_hybrid_leaf::<false>(bpw, 16, rect)
            };
            assert_eq!(sw, HybridScan::Palette { n_colors: 2 });
            assert_eq!(scratch.table.cur_epoch, 1);
            assert_eq!(scratch.palette[..2], [c1_u32, c0_u32]);
            for (i, &idx) in scratch.indices[..32].iter().enumerate() {
                assert_eq!(idx, (i % 2) as u8);
            }
        }

        // `scan_hybrid_leaf::<true>` runs at `u16::MAX`, overflows 256 BGRA colors,
        // and `finish_translucent_rgb` wraps `next_epoch()` to `1`.
        let mut scratch = PaletteScratch::new();
        let seed_tile: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c0 } else { c1 }).collect();
        let ps = seed_tile.as_ptr();
        let bps = unsafe { BufferPointer::new(&ps, seed_tile.len()) };
        assert_eq!(
            scratch.scan_hybrid_leaf::<true>(bps, 16, rect),
            HybridScan::Palette { n_colors: 2 }
        );
        assert_eq!(scratch.table.cur_epoch, 1);

        scratch.table.cur_epoch = u16::MAX - 1;
        let trans_257: Vec<Vec4u8> = (0..300)
            .map(|i| {
                let mut px = if i < 256 { c0 } else { c1 };
                px.3 = (i & 0xFF) as u8;
                px
            })
            .collect();
        let rect_t = TileRect {
            x: 0,
            y: 0,
            w: 20,
            h: 15,
        };
        let pt = trans_257.as_ptr();
        let bpt = unsafe { BufferPointer::new(&pt, trans_257.len()) };
        assert_eq!(
            scratch.scan_hybrid_leaf::<true>(bpt, 20, rect_t),
            HybridScan::TextSafeNoPalette
        );
        assert_eq!(scratch.table.cur_epoch, 1);
    }

    #[test]
    fn test_color_table_hash_collisions_and_slot_511_wraparound() {
        // Synthesize distinct opaque and translucent colors colliding at slot 511
        // (`HASH_SLOTS - 1`), forcing linear probing to wrap `511 -> 0 -> 1 -> ...`,
        // interleaved with colors hashing directly to slot `0`.
        for has_alpha in [false, true] {
            let alpha = if has_alpha { 0x80 } else { 0xFF };
            let mut colliding = colors_hashing_to(HASH_SLOTS - 1, 8, alpha);
            let slot0 = colors_hashing_to(0, 4, alpha);
            colliding.extend_from_slice(&slot0);

            for &c in &colliding[..8] {
                assert_eq!(
                    color_hash(u32::from_le_bytes([c.0, c.1, c.2, alpha])),
                    HASH_SLOTS - 1
                );
            }
            for &c in &colliding[8..] {
                assert_eq!(color_hash(u32::from_le_bytes([c.0, c.1, c.2, alpha])), 0);
            }

            // Roundtrip through `try_encode_2d` across all supported tiers.
            for tier in Tier::supported_tiers() {
                encode_decode_palette_case(tier, &colliding, has_alpha, 19, 13, 24);
            }

            // Verify exact palette order and `scan_hybrid_leaf` / `scan_hybrid_quadrant`
            // agreement on the same colliding sequence.
            let mut pixels = Vec::with_capacity(24 * 16);
            for i in 0..(24 * 16) {
                pixels.push(colliding[i % colliding.len()]);
            }
            let rect = TileRect {
                x: 0,
                y: 0,
                w: 24,
                h: 16,
            };
            let mut scratch = PaletteScratch::new();
            assert_scan_matches_oracle(&mut scratch, &pixels, 24, rect, has_alpha);

            // Also verify `prefix_count` probes across `511 -> 0` wraparound when
            // overflowing 256 colors in `scan_hybrid`: place `dom_wrapped` (hashes to
            // 511, linearly probes to slot 0) once in the 256-color prefix, overflow at
            // pixel 256, and place exactly 349 more copies interleaved in the suffix so
            // total is `1 + 349 = 350` (exact 35% threshold). Missing the `+1` prefix
            // count across `511 -> 0` would drop to `349` and misclassify as `Photo`.
            let dom_wrapped = colliding[1];
            let mut ovf = Vec::with_capacity(40 * 25);
            for &c in &colliding {
                ovf.push(c);
            }
            let mut next = 0u32;
            while ovf.len() < 256 {
                let px = Vec4u8((next & 0xFF) as u8, ((next >> 8) & 0xFF) as u8, 0x77, alpha);
                if !ovf.contains(&px) {
                    ovf.push(px);
                }
                next += 1;
            }
            // Interleave `[u_a, u_b, dom_wrapped]` after pixel 256 so Misra-Gries
            // enters the uncertain band and must call `prefix_count` on `dom_wrapped`.
            let mut dom_left = 349usize;
            let mut tail_id = 0u32;
            while ovf.len() < 1000 {
                let rem = 1000 - ovf.len();
                if (dom_left > 0 && ovf.len() % 3 == 2) || rem <= dom_left {
                    ovf.push(dom_wrapped);
                    dom_left -= 1;
                } else {
                    ovf.push(Vec4u8(
                        (tail_id & 0xFF) as u8,
                        ((tail_id >> 8) & 0xFF) as u8,
                        0xEE,
                        alpha,
                    ));
                    tail_id += 1;
                }
            }
            let rect_ovf = TileRect {
                x: 0,
                y: 0,
                w: 40,
                h: 25,
            };
            assert_scan_matches_oracle(&mut scratch, &ovf, 40, rect_ovf, has_alpha);
            let p = ovf.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, ovf.len()) };
            let scan = if has_alpha {
                scratch.scan_hybrid_leaf::<true>(bp, 40, rect_ovf)
            } else {
                scratch.scan_hybrid_leaf::<false>(bp, 40, rect_ovf)
            };
            assert_eq!(scan, HybridScan::TextSafeNoPalette);
        }
    }

    #[test]
    fn test_two_color_alternating_and_run_drain_edge_cases() {
        // Exercises 1-px `bg <-> fg` alternation, short runs (1..=9 pixels covering the
        // 8-px SIMD threshold and scalar run-drain tail), long runs (>= 16 px), odd
        // widths, padded strides, and `0x0000_0000` with `HAS_ALPHA = true`.
        let pairs = [
            (
                Vec4u8(0x1E, 0x1E, 0x1E, 0xFF),
                Vec4u8(0xD4, 0xD4, 0xD4, 0xFF),
                false,
            ),
            (
                Vec4u8(0x00, 0x00, 0x00, 0x00),
                Vec4u8(0xFF, 0xFF, 0xFF, 0x80),
                true,
            ),
        ];
        let mut scratch = PaletteScratch::new();
        for (bg, fg, has_alpha) in pairs {
            for &tw in &[1usize, 2, 7, 8, 9, 15, 16, 17, 33] {
                let th = 6usize;
                let stride_px = tw + 5;
                let x0 = 3usize;
                let y0 = 1usize;
                let rect = TileRect {
                    x: x0 as u32,
                    y: y0 as u32,
                    w: tw as u32,
                    h: th as u32,
                };
                for run_len in [1usize, 2, 3, 7, 8, 9, 17] {
                    let mut frame = vec![Vec4u8(0x55, 0x66, 0x77, 0xFF); stride_px * (th + 2)];
                    for ry in 0..th {
                        for rx in 0..tw {
                            // Mix row-local run lengths and alternating rows so runs
                            // end mid-row, at exact `tw`, and wrap across rows.
                            let pos = ry * tw + rx;
                            let px = if ((pos / run_len) + (ry & 1)) % 2 == 0 {
                                bg
                            } else {
                                fg
                            };
                            frame[(y0 + ry) * stride_px + x0 + rx] = px;
                        }
                    }
                    assert_scan_matches_oracle(&mut scratch, &frame, stride_px, rect, has_alpha);
                }
            }
        }
    }

    #[test]
    fn test_palette_256_saturation_and_257_bailout_both_alpha_modes() {
        let mut scratch = PaletteScratch::new();
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 20,
        };

        // 1. 256 unique opaque colors -> `Ok(256)` and `HybridScan::Palette { n_colors: 256 }`.
        let mut buf_opaque: Vec<Vec4u8> = (0..320)
            .map(|i| Vec4u8((i % 256) as u8, 42, 99, 0xFF))
            .collect();
        assert_scan_matches_oracle(&mut scratch, &buf_opaque, 16, rect, false);
        assert_scan_matches_oracle(&mut scratch, &buf_opaque, 16, rect, true);
        let p = buf_opaque.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, buf_opaque.len()) };
        assert_eq!(scratch.try_encode_2d::<false>(bp, 16, rect), Ok(256));
        assert_eq!(scratch.try_encode_2d::<true>(bp, 16, rect), Ok(256));
        assert_eq!(
            scratch.scan_hybrid_leaf::<false>(bp, 16, rect),
            HybridScan::Palette { n_colors: 256 }
        );
        assert_eq!(
            scratch.scan_hybrid_leaf::<true>(bp, 16, rect),
            HybridScan::Palette { n_colors: 256 }
        );

        // 2. 257th unique RGB color on row 19 (uniform, <35% dominant) -> `Err(19)` and `Photo`.
        buf_opaque[19 * 16 + 7] = Vec4u8(1, 2, 3, 0xFF);
        assert_scan_matches_oracle(&mut scratch, &buf_opaque, 16, rect, false);
        assert_scan_matches_oracle(&mut scratch, &buf_opaque, 16, rect, true);
        let p = buf_opaque.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, buf_opaque.len()) };
        assert_eq!(scratch.try_encode_2d::<false>(bp, 16, rect), Err(19));
        assert_eq!(scratch.try_encode_2d::<true>(bp, 16, rect), Err(19));
        assert_eq!(
            scratch.scan_hybrid_leaf::<false>(bp, 16, rect),
            HybridScan::Photo
        );
        assert_eq!(
            scratch.scan_hybrid_leaf::<true>(bp, 16, rect),
            HybridScan::Photo
        );

        // 3. 256 unique translucent BGRA colors sharing 1 RGB value -> `Ok(256)` for
        //    `HAS_ALPHA = true`, `Ok(1)` for `HAS_ALPHA = false`.
        let mut buf_trans: Vec<Vec4u8> = (0..320)
            .map(|i| Vec4u8(10, 20, 30, if i < 256 { i as u8 } else { 0 }))
            .collect();
        assert_scan_matches_oracle(&mut scratch, &buf_trans, 16, rect, false);
        assert_scan_matches_oracle(&mut scratch, &buf_trans, 16, rect, true);
        let p = buf_trans.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, buf_trans.len()) };
        assert_eq!(scratch.try_encode_2d::<false>(bp, 16, rect), Ok(1));
        assert_eq!(scratch.try_encode_2d::<true>(bp, 16, rect), Ok(256));

        // Adding a 257th unique BGRA (only 2nd unique RGB) on row 17: `try_encode_2d::<true>`
        // bails at row 17, `try_encode_2d::<false>` sees 2 colors, `scan_hybrid_leaf::<true>`
        // returns `TextSafeNoPalette` via `finish_translucent_rgb`.
        buf_trans[17 * 16 + 3] = Vec4u8(40, 50, 60, 0x80);
        assert_scan_matches_oracle(&mut scratch, &buf_trans, 16, rect, false);
        assert_scan_matches_oracle(&mut scratch, &buf_trans, 16, rect, true);
        let p = buf_trans.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, buf_trans.len()) };
        assert_eq!(scratch.try_encode_2d::<false>(bp, 16, rect), Ok(2));
        assert_eq!(scratch.try_encode_2d::<true>(bp, 16, rect), Err(17));
        assert_eq!(
            scratch.scan_hybrid_leaf::<false>(bp, 16, rect),
            HybridScan::Palette { n_colors: 2 }
        );
        assert_eq!(
            scratch.scan_hybrid_leaf::<true>(bp, 16, rect),
            HybridScan::TextSafeNoPalette
        );
    }

    fn oracle_is_bimodal_text_safe(frame: &[Vec4u8], stride_px: usize, rect: TileRect) -> bool {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        if tw < 2 || th < BIMODAL_MIN_TEXT_ROWS {
            return false;
        }
        let n_pairs = th * (tw - 1);
        let mut smooth = 0usize;
        let mut sharp = 0usize;
        let mut text_rows = 0usize;
        for ry in 0..th {
            let mut prev_sharp = false;
            let mut runs = 0usize;
            for rx in 1..tw {
                let p0 = frame[(rect.y as usize + ry) * stride_px + rect.x as usize + rx - 1];
                let p1 = frame[(rect.y as usize + ry) * stride_px + rect.x as usize + rx];
                let d =
                    p0.0.abs_diff(p1.0)
                        .max(p0.1.abs_diff(p1.1))
                        .max(p0.2.abs_diff(p1.2));
                if d <= BIMODAL_SMOOTH_MAX_DELTA {
                    smooth += 1;
                    prev_sharp = false;
                } else if d >= BIMODAL_SHARP_MIN_DELTA {
                    sharp += 1;
                    if !prev_sharp {
                        runs += 1;
                    }
                    prev_sharp = true;
                } else {
                    prev_sharp = false;
                }
            }
            if runs >= BIMODAL_MIN_ROW_EDGE_RUNS {
                text_rows += 1;
            }
        }
        let mid = n_pairs - smooth - sharp;
        smooth * 100 >= n_pairs * BIMODAL_MIN_SMOOTH_PCT
            && sharp * 100 >= n_pairs * BIMODAL_MIN_SHARP_PCT
            && mid * 100 <= n_pairs * BIMODAL_MAX_MID_PCT
            && text_rows >= BIMODAL_MIN_TEXT_ROWS
    }

    #[test]
    fn test_is_bimodal_text_safe_thresholds_and_scenarios() {
        let check = |label: &str, frame: &[Vec4u8], stride_px: usize, rect: TileRect, exp: bool| {
            assert_eq!(
                oracle_is_bimodal_text_safe(frame, stride_px, rect),
                exp,
                "oracle mismatch on {label}"
            );
            let ptr = frame.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
            assert_eq!(
                is_bimodal_text_safe_with(ScalarKernel, bp, stride_px, rect),
                exp,
                "scalar mismatch on {label}"
            );
            for tier in Tier::supported_tiers() {
                assert_eq!(
                    tier.is_bimodal_text_safe(bp, stride_px, rect),
                    exp,
                    "tier {tier:?} mismatch on {label}"
                );
            }
        };

        // 1. Degenerate small rects (`tw < 2` or `th < 6`) -> false.
        let tiny = vec![Vec4u8(0, 0, 0, 0xFF); 32 * 5];
        check(
            "tw_1",
            &tiny,
            1,
            TileRect {
                x: 0,
                y: 0,
                w: 1,
                h: 16,
            },
            false,
        );
        check(
            "th_5",
            &tiny,
            32,
            TileRect {
                x: 0,
                y: 0,
                w: 32,
                h: 5,
            },
            false,
        );

        // 2. Exact `text_rows` (`5` vs `6`), `row_runs` (`5` vs `6`), and delta
        //    boundaries (`3` vs `4` smooth, `39` vs `40` sharp) across B/G/R,
        //    while varying alpha arbitrarily (alpha must be ignored).
        let (w, h) = (33usize, 16usize);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
        };
        let build_strokes =
            |n_rows: usize, n_runs: usize, bg_step: u8, edge_delta: u8, ch: usize| {
                let mut buf = vec![Vec4u8(40, 40, 40, 0xFF); w * h];
                let bg_ch = (ch + 1) % 3;
                for ry in 0..h {
                    for rx in 0..w {
                        let mut c = [40u8, 40, 40, ((ry * 31 + rx * 17) & 0xFF) as u8];
                        c[bg_ch] = 40u8.saturating_add((rx as u8).saturating_mul(bg_step));
                        if ry < n_rows && rx >= 2 && (rx - 2) / 3 < n_runs && (rx - 2) % 3 == 0 {
                            // Each 1-px pulse separated by 2 background px creates a
                            // contiguous 2-pair sharp run (`rise` + `fall`) of exact
                            // amplitude `edge_delta` on `ch`.
                            c[ch] = c[ch].saturating_add(edge_delta);
                        }
                        buf[ry * w + rx] = Vec4u8(c[0], c[1], c[2], c[3]);
                    }
                }
                buf
            };
        for ch in 0..3usize {
            // `6` rows x `6` runs, smooth step `3`, sharp delta `40` -> true!
            check(
                "exact_pass_ch",
                &build_strokes(6, 6, 3, 40, ch),
                w,
                rect,
                true,
            );
            // `5` rows -> false!
            check(
                "rows_5_fail",
                &build_strokes(5, 6, 3, 40, ch),
                w,
                rect,
                false,
            );
            // `5` runs/row -> false!
            check(
                "runs_5_fail",
                &build_strokes(6, 5, 3, 40, ch),
                w,
                rect,
                false,
            );
            // Delta `39` (< 40) -> false!
            check(
                "delta_39_fail",
                &build_strokes(6, 6, 3, 39, ch),
                w,
                rect,
                false,
            );
            // Smooth background step `4` (> 3 -> mid-range!) -> false!
            check(
                "bg_step_4_fail",
                &build_strokes(6, 6, 4, 40, ch),
                w,
                rect,
                false,
            );
        }

        // 3. Exact `mid` boundary (`<= 12%` passes, `> 12%` fails) and `smooth`
        //    boundary (`>= 60%` passes, `< 60%` fails) placed on the LAST row to
        //    verify exact equivalence with early bailout!
        //    Use `w = 26` (`25` pairs/row) x `h = 20` -> `n_pairs = 500`:
        //    `max_mid = 60` (`12%`), `min_smooth = 300` (`60%`).
        let (bw, bh) = (26usize, 20usize);
        let brect = TileRect {
            x: 0,
            y: 0,
            w: bw as u32,
            h: bh as u32,
        };
        let build_mid_case = |mid_pairs: usize| {
            let mut buf = vec![Vec4u8(100, 100, 100, 0xFF); bw * bh];
            // Top 6 rows: 6 sharp runs each (12 sharp pairs/row = 72 sharp pairs = 14.4%).
            for ry in 0..6 {
                for k in 0..6 {
                    buf[ry * bw + 2 + k * 3] = Vec4u8(180, 100, 100, 0xFF);
                }
            }
            // Place `mid_pairs` delta=10 steps starting at the bottom rows.
            let mut left = mid_pairs;
            for ry in (6..bh).rev() {
                let mut cur = 50u8;
                for rx in 0..bw {
                    if rx > 0 && left > 0 {
                        cur = if cur < 200 { cur + 10 } else { cur - 10 };
                        left -= 1;
                    }
                    buf[ry * bw + rx] = Vec4u8(cur, 100, 100, 0xFF);
                }
            }
            buf
        };
        check("mid_exact_60_of_500", &build_mid_case(60), bw, brect, true);
        check("mid_61_of_500_fail", &build_mid_case(61), bw, brect, false);

        // 4. Glossy specular ribbon / silhouette (`2` runs/row across all 64 rows) -> false.
        let mut ribbon = vec![Vec4u8(20, 40, 70, 0xFF); 64 * 64];
        for ry in 0..64 {
            for rx in 0..64 {
                let b = (20 + rx) as u8;
                let g = (40 + ry) as u8;
                let r = (70 + (rx + ry) / 2) as u8;
                let cx = 20 + ry / 3;
                ribbon[ry * 64 + rx] = if rx >= cx && rx <= cx + 3 {
                    Vec4u8(250, 250, 250, 0xFF)
                } else {
                    Vec4u8(b, g, r, 0xFF)
                };
            }
        }
        check(
            "glossy_ribbon_2_runs",
            &ribbon,
            64,
            TileRect {
                x: 0,
                y: 0,
                w: 64,
                h: 64,
            },
            false,
        );

        // 5. Padded stride + non-zero `(x0, y0)` isolation: hostile mid-texture
        //    outside `rect` must not poison an inner bimodal text rect, and
        //    bimodal text outside `rect` must not leak into an inner photo rect.
        let stride_px = 80usize;
        let mut padded = vec![Vec4u8(0, 0, 0, 0xFF); stride_px * 40];
        for y in 0..40 {
            for x in 0..stride_px {
                // Mid-range broadband texture outside.
                let v = ((x * 13 + y * 19) % 200) as u8;
                padded[y * stride_px + x] = Vec4u8(v, v.wrapping_add(17), v.wrapping_add(37), 0xFF);
            }
        }
        let inner = TileRect {
            x: 11,
            y: 7,
            w: 40,
            h: 20,
        };
        let good = build_strokes(6, 6, 2, 50, 1);
        for ry in 0..inner.h as usize {
            for rx in 0..inner.w as usize {
                let src = if ry < h && rx < w {
                    good[ry * w + rx]
                } else {
                    Vec4u8(40, 40, 40, 0xFF)
                };
                padded[(inner.y as usize + ry) * stride_px + inner.x as usize + rx] = src;
            }
        }
        check("padded_inner_bimodal", &padded, stride_px, inner, true);

        // 6. Randomized early-bailout vs full-oracle equivalence across widths
        //    spanning scalar, SSSE3 (4), AVX2 (8), and AVX-512 (16) seams.
        let mut rng = 0xD00D_F00D_CAFE_BABEu64;
        for case in 0..32usize {
            let rw = 10 + (case * 7) % 55;
            let rh = 6 + (case * 3) % 18;
            let mut buf = Vec::with_capacity(rw * rh);
            for _ in 0..(rw * rh) {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let kind = (rng >> 58) as usize;
                let v = if kind < 45 {
                    100 + ((rng >> 48) & 1) as u8
                } else if kind < 55 && case % 2 == 0 {
                    200
                } else {
                    100 + ((rng >> 40) % 25) as u8
                };
                buf.push(Vec4u8(v, 100, 100, (rng >> 24) as u8));
            }
            let r = TileRect {
                x: 0,
                y: 0,
                w: rw as u32,
                h: rh as u32,
            };
            let exp = oracle_is_bimodal_text_safe(&buf, rw, r);
            check("rand_oracle_parity", &buf, rw, r, exp);
        }
    }
}

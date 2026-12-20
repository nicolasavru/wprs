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
//! Uses a 1024-slot open-addressed AoS table (8 KiB, 64 B aligned, 25% max load
//! factor, 1 L1d cache line per 8-slot probe window) with packed 8-byte `u64`
//! entries and a 16-bit generation counter to avoid per-tile clearing, bailing
//! out immediately on the 257th unique color so photo tiles exit within a few
//! hundred pixels.

use std::mem::MaybeUninit;
use std::slice;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::PaletteKernel;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::TILE_PIXELS;
use crate::format::TileRect;
use crate::format::packed_palette_indices_len;
use crate::prelude::*;
use crate::vec4u8::Vec4u8;

pub(crate) const MAX_PALETTE_COLORS: usize = 256;
const HASH_SLOTS: usize = 1024;
const HASH_MASK: usize = HASH_SLOTS - 1;
const HASH_SHIFT: u32 = 32 - HASH_SLOTS.trailing_zeros();
const _: () = assert!(HASH_SLOTS.is_power_of_two() && HASH_SLOTS > MAX_PALETTE_COLORS);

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
        assert!((5..=16).contains(&n_colors));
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

/// Dominant-color pixel share threshold (%) above which a `>= 64x64` text-safe
/// quadrant skips Category-2 guillotine halo-trimming (pure text/UI on solid
/// background, keeping `IDE6` and clean UI tiles off the strip scanner).
const GUILLOTINE_SKIP_DOM_BG_PCT: usize = 85;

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
pub(crate) const BIMODAL_MIN_ROW_EDGE_RUNS: usize = 6;

/// Minimum rows reaching [`BIMODAL_MIN_ROW_EDGE_RUNS`] required to classify a
/// `Photo` quadrant as bimodal gradient-backed text.
const BIMODAL_MIN_TEXT_ROWS: usize = 6;

/// Minimum `2x2` range on `u = 3*(B - G) - (R - G)` (`4*(B - Y_approx)`,
/// matching `Cb` range `>= 48`) that triggers `4:4:4` promotion in `4:2:0`
/// Hybrid JPEG mode.
pub(crate) const CHROMA_BLEED_U_THRESH: i16 = 341;

/// Minimum `2x2` range on `v = 3*(R - G) - (B - G)` (`4*(R - Y_approx)`,
/// matching `Cr` range `>= 48`) that triggers `4:4:4` promotion in `4:2:0`
/// Hybrid JPEG mode.
pub(crate) const CHROMA_BLEED_V_THRESH: i16 = 269;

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

/// Portable scalar reference for [`PaletteKernel::scan_bimodal_row`]: counts
/// `(smooth_cnt, sharp_cnt, edge_runs)` over the `row.len() - 1` horizontal
/// adjacent pixel pairs in `row`, ignoring byte 3 (alpha / padding).
///
/// # Panics
/// Panics if `row.len() < 2`.
#[inline(always)]
pub(crate) fn scan_bimodal_row_scalar(row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
    assert!(
        row.len() >= 2,
        "scan_bimodal_row requires at least 2 pixels."
    );
    let mut iter = (&row).into_iter();
    let mut prev = iter.next().unwrap();
    let mut smooth = 0usize;
    let mut sharp = 0usize;
    let mut runs = 0usize;
    let mut prev_sharp = false;
    for cur in iter {
        let db = cur.0.abs_diff(prev.0);
        let dg = cur.1.abs_diff(prev.1);
        let dr = cur.2.abs_diff(prev.2);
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
pub(crate) fn is_bimodal_text_safe_with<K: PaletteKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    min_row_runs: usize,
) -> bool {
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw < 2 || th < BIMODAL_MIN_TEXT_ROWS {
        return false;
    }

    let stride_px = img.stride();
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

    let mut rows = img.rows_in_rect(rect);
    while let Some(row) = rows.next() {
        let rem = rows.len();
        if pf_rows && rem >= super::prefetch::PHASE_B_ROW_LOOKAHEAD {
            super::prefetch::row_t0(
                row.ptr()
                    .wrapping_add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                    .cast::<u8>(),
                tw * 4,
            );
        }
        let (row_smooth, row_sharp, row_runs) = kernel.scan_bimodal_row(row);
        smooth_cnt += row_smooth;
        sharp_cnt += row_sharp;
        text_rows += usize::from(row_runs >= min_row_runs);
        scanned_pairs += row_pairs;

        // Exact monotonic early bailouts: `non_smooth` and `mid = non_smooth - sharp_cnt`
        // only grow across rows, and `text_rows` can gain at most `rem`.
        let non_smooth = scanned_pairs - smooth_cnt;
        if non_smooth > max_non_smooth
            || non_smooth - sharp_cnt > max_mid
            || text_rows + rem < BIMODAL_MIN_TEXT_ROWS
        {
            return false;
        }
    }

    sharp_cnt >= min_sharp
}

struct IsBimodalTextSafe<'a> {
    img: ImagePointer<'a, Vec4u8>,
    rect: TileRect,
    min_row_runs: usize,
}

impl WithRowKernel for IsBimodalTextSafe<'_> {
    type Output = bool;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> bool {
        is_bimodal_text_safe_with(kernel, self.img, self.rect, self.min_row_runs)
    }
}

/// Dispatches [`is_bimodal_text_safe_with`] out-of-line on `tier`.
#[inline]
pub(super) fn is_bimodal_text_safe(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
) -> bool {
    tier.dispatch_out_of_line(IsBimodalTextSafe {
        img,
        rect,
        min_row_runs: BIMODAL_MIN_ROW_EDGE_RUNS,
    })
}

/// Dispatches [`is_bimodal_text_safe_with`] out-of-line on `tier` with an
/// explicit `min_row_runs` threshold (used for narrower guillotine sub-rects).
#[inline]
pub(super) fn is_bimodal_text_safe_with_runs(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    min_row_runs: usize,
) -> bool {
    tier.dispatch_out_of_line(IsBimodalTextSafe {
        img,
        rect,
        min_row_runs,
    })
}

/// Minimum sharp horizontal edge pairs (`d >= 40`) required by [`has_crisp_edges`]
/// to rescue a blurred-text guillotine sub-rect out of a `Photo` quadrant.
const GUILLOTINE_CRISP_MIN_SHARP: usize = 24;

/// Minimum rows with `>= GUILLOTINE_CRISP_MIN_ROW_RUNS` sharp horizontal edge
/// runs required by [`has_crisp_edges`], rejecting smooth sky/bokeh gradients.
const GUILLOTINE_CRISP_MIN_TEXT_ROWS: usize = 4;

/// Minimum distinct sharp horizontal edge runs per row for [`has_crisp_edges`].
const GUILLOTINE_CRISP_MIN_ROW_RUNS: usize = 3;

/// Vertical row sampling stride for [`find_guillotine_cut_with`] (every 4th
/// row = 2 rows per 8-px strip, 4 rows per 16-px strip).
const GUILLOTINE_ROW_STEP: usize = 4;

/// Returns `true` iff `rect` contains crisp text/UI edge strokes (`>= 24` sharp
/// horizontal pairs and `>= 4` rows with `>= 3` sharp edge runs), exiting as
/// soon as both thresholds are met.
#[inline(always)]
fn has_crisp_edges_with<K: PaletteKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
) -> bool {
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw < 4 || th < GUILLOTINE_CRISP_MIN_TEXT_ROWS {
        return false;
    }
    let mut sharp = 0usize;
    let mut text_rows = 0usize;
    let mut rows = img.rows_in_rect(rect);
    while let Some(row) = rows.next() {
        let (_, row_sharp, row_runs) = kernel.scan_bimodal_row(row);
        sharp += row_sharp;
        text_rows += usize::from(row_runs >= GUILLOTINE_CRISP_MIN_ROW_RUNS);
        if sharp >= GUILLOTINE_CRISP_MIN_SHARP && text_rows >= GUILLOTINE_CRISP_MIN_TEXT_ROWS {
            return true;
        }
        if text_rows + rows.len() < GUILLOTINE_CRISP_MIN_TEXT_ROWS {
            return false;
        }
    }
    false
}

struct HasCrispEdges<'a> {
    img: ImagePointer<'a, Vec4u8>,
    rect: TileRect,
}

impl WithRowKernel for HasCrispEdges<'_> {
    type Output = bool;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> bool {
        has_crisp_edges_with(kernel, self.img, self.rect)
    }
}

/// Dispatches [`has_crisp_edges_with`] out-of-line on `tier`.
#[inline]
pub(super) fn has_crisp_edges(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
) -> bool {
    tier.dispatch_out_of_line(HasCrispEdges { img, rect })
}

/// Portable scalar reference for [`PaletteKernel::scan_guillotine_strip_row`].
///
/// # Safety
/// `row_ptr` must be valid for `tw` `Vec4u8` reads (`2 <= tw <= SUBTILE_W`),
/// and `shift` must be `3` or `4`.
#[inline(always)]
pub(crate) unsafe fn scan_guillotine_strip_row_scalar(
    row_ptr: *const Vec4u8,
    tw: usize,
    shift: u32,
    sx_sm: &mut [u16; 16],
    sx_mid: &mut [u16; 16],
    sx_sh: &mut [u16; 16],
) -> (usize, usize, usize, usize) {
    assert!((2..=SUBTILE_W).contains(&tw) && (shift == 3 || shift == 4));
    // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
    let mut prev = unsafe { load_pixel_le(row_ptr, 0) };
    let mut row_sm = 0usize;
    let mut row_mid = 0usize;
    let mut row_sh = 0usize;
    let mut row_runs = 0usize;
    let mut prev_sh = false;
    for x in 1..tw {
        // SAFETY: `x < tw` and `row_ptr` is valid for `tw` reads.
        let cur = unsafe { load_pixel_le(row_ptr, x) };
        let db = (cur as u8).abs_diff(prev as u8);
        let dg = ((cur >> 8) as u8).abs_diff((prev >> 8) as u8);
        let dr = ((cur >> 16) as u8).abs_diff((prev >> 16) as u8);
        let d = db.max(dg).max(dr);
        let bx = x >> shift;
        if d <= BIMODAL_SMOOTH_MAX_DELTA {
            sx_sm[bx] += 1;
            row_sm += 1;
            prev_sh = false;
        } else if d < BIMODAL_SHARP_MIN_DELTA {
            sx_mid[bx] += 1;
            row_mid += 1;
            prev_sh = false;
        } else {
            sx_sh[bx] += 1;
            row_sh += 1;
            if !prev_sh {
                row_runs += 1;
            }
            prev_sh = true;
        }
        prev = cur;
    }
    (row_sm, row_mid, row_sh, row_runs)
}

/// Candidate 1-cut axis-aligned guillotine split inside a `<= 128x128` quadrant.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct GuillotineCut {
    /// `false` = vertical cut (`x = rect.x + pos`), `true` = horizontal cut (`y = rect.y + pos`).
    pub(crate) axis_y: bool,
    /// Offset in pixels from `rect.x` (vertical) or `rect.y` (horizontal).
    pub(crate) pos: u32,
    /// `true` iff the first half (`left`/`top`) is the cleaner text-like side.
    pub(crate) text_first: bool,
}

impl GuillotineCut {
    /// Partitions `rect` into `(text_side, photo_side)` according to this cut.
    #[inline]
    pub(crate) fn split_rects(self, rect: TileRect) -> (TileRect, TileRect) {
        let (r0, r1) = if self.axis_y {
            (
                TileRect {
                    x: rect.x,
                    y: rect.y,
                    w: rect.w,
                    h: self.pos,
                },
                TileRect {
                    x: rect.x,
                    y: rect.y + self.pos,
                    w: rect.w,
                    h: rect.h - self.pos,
                },
            )
        } else {
            (
                TileRect {
                    x: rect.x,
                    y: rect.y,
                    w: self.pos,
                    h: rect.h,
                },
                TileRect {
                    x: rect.x + self.pos,
                    y: rect.y,
                    w: rect.w - self.pos,
                    h: rect.h,
                },
            )
        };
        if self.text_first { (r0, r1) } else { (r1, r0) }
    }
}

/// Exact integer check for a guillotine split's text/photo side pair:
/// `tm/tn <= 0.14`, `ts/tn >= 0.55`, and `pm/pn >= tm/tn + 0.12`.
#[inline(always)]
fn guillotine_side_qualifies(tm: usize, ts: usize, tn: usize, pm: usize, pn: usize) -> bool {
    tm * 50 <= tn * 7
        && ts * 20 >= tn * 11
        && (pm as u64) * (tn as u64) * 25 >= ((tm as u64) * 25 + (tn as u64) * 3) * (pn as u64)
}

/// Squared monotonic guillotine cut score `((pm/pn - tm/tn))^2 * cut*(span-cut)/span^2`,
/// called only on cuts that pass [`guillotine_side_qualifies`] so rejected cuts
/// perform zero floating-point divisions or square roots.
#[inline(always)]
fn guillotine_score_sq(
    tm: usize,
    tn: usize,
    pm: usize,
    pn: usize,
    cut: usize,
    span_sq: f64,
    span: usize,
) -> f64 {
    let diff = (pm as f64 / pn as f64) - (tm as f64 / tn as f64);
    diff * diff * ((cut * (span - cut)) as f64 / span_sq)
}

/// Scans every [`GUILLOTINE_ROW_STEP`]-th row of a `<= 128x128` quadrant to
/// propose the single highest-contrast 1-cut axis-aligned guillotine split on
/// `grid` (`8` px for `4:4:4`/`4:2:2`, `16` px for `4:2:0`).
///
/// When `need_sharp` is `true` (Category 1 blurred-text rescue inside a `Photo`
/// quadrant), requires the cleaner side to carry crisp sharp edge strokes
/// (`>= 4` sampled sharp pairs, and `>= 1` sampled text row on horizontal cuts)
/// so smooth photo sky/bokeh gradients exit immediately without calling
/// sub-rect classification.
#[inline(always)]
pub(crate) fn find_guillotine_cut_with<K: PaletteKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    grid: usize,
    min_side: usize,
    need_sharp: bool,
) -> Option<GuillotineCut> {
    assert!(grid == 8 || grid == 16);
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw < 2 || th < 2 || tw > SUBTILE_W || th > SUBTILE_H {
        return None;
    }
    let nx = tw / grid;
    let ny = th / grid;
    if nx < 2 && ny < 2 {
        return None;
    }
    let _ = img.assert_rect_in_bounds(rect);
    let shift = if grid == 16 { 4u32 } else { 3u32 };
    let stride_px = img.stride();

    let mut sx_sm = [0u16; 16];
    let mut sx_mid = [0u16; 16];
    let mut sx_sh = [0u16; 16];
    let mut sy_sm = [0u16; 16];
    let mut sy_mid = [0u16; 16];
    let mut sy_sh = [0u16; 16];
    let mut sy_tr = [0u16; 16];
    let mut sy_tot = [0u16; 16];

    let mut tot_mid_all = 0usize;
    let mut tot_sh_all = 0usize;
    let mut tot_tr_all = 0usize;
    let mut n_sampled_rows = 0usize;
    let row_pairs = (tw - 1) as u16;

    // SAFETY: `img.assert_rect_in_bounds(rect)` verified bounds above.
    let base_ptr = unsafe { img.row_ptr(y0).add(x0) };
    let mut ry = 0usize;
    while ry < th {
        // SAFETY: `y0 + ry < y0 + th <= img.height()` and `x0 + tw <= img.width()`.
        let row_ptr = unsafe { base_ptr.add(ry * stride_px) };
        // SAFETY: `row_ptr` is valid for `tw` (`2..=SUBTILE_W`) reads; `shift` is 3 or 4.
        let (r_sm, r_mid, r_sh, r_runs) = unsafe {
            kernel.scan_guillotine_strip_row(
                row_ptr,
                tw,
                shift,
                &mut sx_sm,
                &mut sx_mid,
                &mut sx_sh,
            )
        };
        let by = ry >> shift;
        sy_sm[by] += r_sm as u16;
        sy_mid[by] += r_mid as u16;
        sy_sh[by] += r_sh as u16;
        sy_tot[by] += row_pairs;
        if r_runs >= GUILLOTINE_CRISP_MIN_ROW_RUNS {
            sy_tr[by] += 1;
            tot_tr_all += 1;
        }
        tot_mid_all += r_mid;
        tot_sh_all += r_sh;
        n_sampled_rows += 1;
        ry += GUILLOTINE_ROW_STEP;
    }

    const MIN_SIDE_SH: usize = 16 / GUILLOTINE_ROW_STEP; // 4
    const MIN_TR: usize = 4 / GUILLOTINE_ROW_STEP; // 1
    if tot_mid_all == 0 || (need_sharp && (tot_sh_all < MIN_SIDE_SH || tot_tr_all < MIN_TR)) {
        return None;
    }

    let mut best_score = 0.0f64;
    let mut best_cut: Option<GuillotineCut> = None;

    if tw >= 2 * min_side {
        let n_bins = tw.div_ceil(grid);
        let mut sx_tot = [0usize; 16];
        let mut tot_mid = 0usize;
        let mut tot_sm = 0usize;
        let mut tot_sh = 0usize;
        let mut tot_n = 0usize;
        for i in 0..n_bins {
            let pairs_in_bin = if i == 0 {
                grid.min(tw) - 1
            } else {
                tw.saturating_sub(i * grid).min(grid)
            };
            sx_tot[i] = pairs_in_bin * n_sampled_rows;
            tot_mid += usize::from(sx_mid[i]);
            tot_sm += usize::from(sx_sm[i]);
            tot_sh += usize::from(sx_sh[i]);
            tot_n += sx_tot[i];
        }
        let mut pm = 0usize;
        let mut ps = 0usize;
        let mut psh = 0usize;
        let mut pn = 0usize;
        let tw_sq = (tw * tw) as f64;
        for k in 1..nx {
            pm += usize::from(sx_mid[k - 1]);
            ps += usize::from(sx_sm[k - 1]);
            psh += usize::from(sx_sh[k - 1]);
            pn += sx_tot[k - 1];
            let cut = k * grid;
            if cut < min_side || tw - cut < min_side {
                continue;
            }
            let rm = tot_mid - pm;
            let rs = tot_sm - ps;
            let rsh = tot_sh - psh;
            let rn = tot_n - pn;
            if pn == 0 || rn == 0 {
                continue;
            }
            let lm_ok = (!need_sharp || psh >= MIN_SIDE_SH)
                && guillotine_side_qualifies(pm, ps, pn, rm, rn);
            if lm_ok {
                let sc = guillotine_score_sq(pm, pn, rm, rn, cut, tw_sq, tw);
                if sc > best_score {
                    best_score = sc;
                    best_cut = Some(GuillotineCut {
                        axis_y: false,
                        pos: cut as u32,
                        text_first: true,
                    });
                }
            }
            let rm_ok = (!need_sharp || rsh >= MIN_SIDE_SH)
                && guillotine_side_qualifies(rm, rs, rn, pm, pn);
            if rm_ok {
                let sc = guillotine_score_sq(rm, rn, pm, pn, cut, tw_sq, tw);
                if sc > best_score {
                    best_score = sc;
                    best_cut = Some(GuillotineCut {
                        axis_y: false,
                        pos: cut as u32,
                        text_first: false,
                    });
                }
            }
        }
    }

    if th >= 2 * min_side {
        let n_bins = th.div_ceil(grid);
        let mut tot_mid = 0usize;
        let mut tot_sm = 0usize;
        let mut tot_sh = 0usize;
        let mut tot_tr = 0usize;
        let mut tot_n = 0usize;
        for i in 0..n_bins {
            tot_mid += usize::from(sy_mid[i]);
            tot_sm += usize::from(sy_sm[i]);
            tot_sh += usize::from(sy_sh[i]);
            tot_tr += usize::from(sy_tr[i]);
            tot_n += usize::from(sy_tot[i]);
        }
        let mut pm = 0usize;
        let mut ps = 0usize;
        let mut psh = 0usize;
        let mut ptr = 0usize;
        let mut pn = 0usize;
        let th_sq = (th * th) as f64;
        for k in 1..ny {
            pm += usize::from(sy_mid[k - 1]);
            ps += usize::from(sy_sm[k - 1]);
            psh += usize::from(sy_sh[k - 1]);
            ptr += usize::from(sy_tr[k - 1]);
            pn += usize::from(sy_tot[k - 1]);
            let cut = k * grid;
            if cut < min_side || th - cut < min_side {
                continue;
            }
            let rm = tot_mid - pm;
            let rs = tot_sm - ps;
            let rsh = tot_sh - psh;
            let rtr = tot_tr - ptr;
            let rn = tot_n - pn;
            if pn == 0 || rn == 0 {
                continue;
            }
            let lm_ok = (!need_sharp || (psh >= MIN_SIDE_SH && ptr >= MIN_TR))
                && guillotine_side_qualifies(pm, ps, pn, rm, rn);
            if lm_ok {
                let sc = guillotine_score_sq(pm, pn, rm, rn, cut, th_sq, th);
                if sc > best_score {
                    best_score = sc;
                    best_cut = Some(GuillotineCut {
                        axis_y: true,
                        pos: cut as u32,
                        text_first: true,
                    });
                }
            }
            let rm_ok = (!need_sharp || (rsh >= MIN_SIDE_SH && rtr >= MIN_TR))
                && guillotine_side_qualifies(rm, rs, rn, pm, pn);
            if rm_ok {
                let sc = guillotine_score_sq(rm, rn, pm, pn, cut, th_sq, th);
                if sc > best_score {
                    best_score = sc;
                    best_cut = Some(GuillotineCut {
                        axis_y: true,
                        pos: cut as u32,
                        text_first: false,
                    });
                }
            }
        }
    }

    best_cut
}

struct FindGuillotineCut<'a> {
    img: ImagePointer<'a, Vec4u8>,
    rect: TileRect,
    grid: usize,
    min_side: usize,
    need_sharp: bool,
}

impl WithRowKernel for FindGuillotineCut<'_> {
    type Output = Option<GuillotineCut>;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> Option<GuillotineCut> {
        find_guillotine_cut_with(
            kernel,
            self.img,
            self.rect,
            self.grid,
            self.min_side,
            self.need_sharp,
        )
    }
}

/// Dispatches [`find_guillotine_cut_with`] out-of-line on `tier`.
#[inline]
pub(super) fn find_guillotine_cut(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    grid: usize,
    min_side: usize,
    need_sharp: bool,
) -> Option<GuillotineCut> {
    tier.dispatch_out_of_line(FindGuillotineCut {
        img,
        rect,
        grid,
        min_side,
        need_sharp,
    })
}

/// Portable scalar reference for [`PaletteKernel::has_chroma_bleed_2x2_row_pair`]:
/// returns `true` iff any aligned `2x2` pixel block in `r0[..tw & !1]` /
/// `r1[..tw & !1]` has `u = 3*(B-G) - (R-G)` range `>= CHROMA_BLEED_U_THRESH`
/// or `v = 3*(R-G) - (B-G)` range `>= CHROMA_BLEED_V_THRESH`, ignoring byte 3.
///
/// # Safety
/// `r0` and `r1` must each be valid for `tw` `Vec4u8` reads.
#[inline(always)]
pub(crate) unsafe fn has_chroma_bleed_2x2_row_pair_scalar(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> bool {
    let w2 = tw & !1;
    let mut x = 0usize;
    while x < w2 {
        // SAFETY: `x + 1 < w2 <= tw` and caller guarantees `r0`/`r1` valid for `tw` reads.
        let p00 = unsafe { load_pixel_le(r0, x) };
        // SAFETY: `x + 1 < w2 <= tw` and caller guarantees `r0`/`r1` valid for `tw` reads.
        let p01 = unsafe { load_pixel_le(r0, x + 1) };
        // SAFETY: `x + 1 < w2 <= tw` and caller guarantees `r0`/`r1` valid for `tw` reads.
        let p10 = unsafe { load_pixel_le(r1, x) };
        // SAFETY: `x + 1 < w2 <= tw` and caller guarantees `r0`/`r1` valid for `tw` reads.
        let p11 = unsafe { load_pixel_le(r1, x + 1) };
        let mut u_min = i16::MAX;
        let mut u_max = i16::MIN;
        let mut v_min = i16::MAX;
        let mut v_max = i16::MIN;
        for px in [p00, p01, p10, p11] {
            let b = i16::from(px as u8);
            let g = i16::from((px >> 8) as u8);
            let r = i16::from((px >> 16) as u8);
            let bg = b - g;
            let rg = r - g;
            let u = 3 * bg - rg;
            let v = 3 * rg - bg;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        if (u_max - u_min) >= CHROMA_BLEED_U_THRESH || (v_max - v_min) >= CHROMA_BLEED_V_THRESH {
            return true;
        }
        x += 2;
    }
    false
}

/// Scans a raw strided BGRA/BGRX rectangle for any `2x2` aligned chroma-bleed
/// edge (`u` range `>= CHROMA_BLEED_U_THRESH` or `v` range `>=
/// CHROMA_BLEED_V_THRESH`), exiting on the first triggering row pair.
///
/// # Safety
/// `src` must point into a single live allocation such that for every
/// `ry in 0..th`, `src.add(ry * stride_px)` is valid for `tw` initialized
/// `Vec4u8` reads (`stride_px >= tw`, no concurrent mutation during the call).
#[inline(always)]
pub(crate) unsafe fn has_chroma_bleed_2x2_raw_with<K: PaletteKernel>(
    kernel: K,
    src: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    th: usize,
) -> bool {
    let h2 = th & !1;
    if tw < 2 || h2 == 0 {
        return false;
    }
    assert!(stride_px >= tw);
    let pf_rows = stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES;
    let mut ry = 0usize;
    while ry < h2 {
        // SAFETY: `ry + 1 < h2 <= th` and caller guarantees every row `0..th`
        // at `src.add(row * stride_px)` is valid for `tw` `Vec4u8` reads.
        let r0 = unsafe { src.add(ry * stride_px) };
        // SAFETY: `ry + 1 < h2 <= th` by loop condition.
        let r1 = unsafe { r0.add(stride_px) };
        if pf_rows && ry + 4 < h2 {
            let pf0 = r0.wrapping_add(4 * stride_px);
            super::prefetch::row_t0(pf0.cast::<u8>(), tw * 4);
            super::prefetch::row_t0(pf0.wrapping_add(stride_px).cast::<u8>(), tw * 4);
        }
        // SAFETY: `r0` and `r1` are each valid for `tw` `Vec4u8` reads.
        if unsafe { kernel.has_chroma_bleed_2x2_row_pair(r0, r1, tw) } {
            return true;
        }
        ry += 2;
    }
    false
}

struct HasChromaBleed2x2Raw {
    src: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    th: usize,
}

impl UnsafeWithRowKernel for HasChromaBleed2x2Raw {
    type Output = bool;

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) -> bool {
        // SAFETY: Caller of `has_chroma_bleed_2x2_raw` upholds
        // `has_chroma_bleed_2x2_raw_with` preconditions.
        unsafe { has_chroma_bleed_2x2_raw_with(kernel, self.src, self.stride_px, self.tw, self.th) }
    }
}

/// Dispatches [`has_chroma_bleed_2x2_raw_with`] out-of-line on `tier`.
///
/// # Safety
/// Caller must uphold [`has_chroma_bleed_2x2_raw_with`] invariants.
#[inline]
pub(super) unsafe fn has_chroma_bleed_2x2_raw(
    tier: arch::Tier,
    src: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    th: usize,
) -> bool {
    // SAFETY: Caller upholds `has_chroma_bleed_2x2_raw_with` invariants.
    unsafe {
        tier.dispatch_unsafe_out_of_line(HasChromaBleed2x2Raw {
            src,
            stride_px,
            tw,
            th,
        })
    }
}

/// 2-slot Misra-Gries frequency summary maintaining `n0 == 0 <=> c0 == 0`,
/// `n1 == 0 <=> c1 == 0`, `n0 > 0 && n1 > 0 => c0 != c1`, and
/// `n0 + n1 + 3 * decrements == total_pixels`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub(in crate::filtering) struct MgState {
    pub(in crate::filtering) c0: u32,
    pub(in crate::filtering) n0: usize,
    pub(in crate::filtering) c1: u32,
    pub(in crate::filtering) n1: usize,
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

/// Validated suffix region `(ovf_ry, ovf_x)..end` of a `TileRect` inside `img`.
#[derive(Copy, Clone)]
pub(in crate::filtering) struct MgSuffix<'a> {
    pub(in crate::filtering) img: ImagePointer<'a, Vec4u8>,
    pub(in crate::filtering) rect: TileRect,
    pub(in crate::filtering) ovf_ry: usize,
    pub(in crate::filtering) ovf_x: usize,
    pub(in crate::filtering) pf_rows: bool,
}

/// Portable scalar Misra-Gries Pass-1 suffix scan.
///
/// Returns `true` on early exit when `state.n0 >= threshold`; otherwise updates
/// `state` in place across `(ovf_ry, ovf_x)..end`.
///
/// # Safety
/// `suffix.rect` must be non-empty, `suffix.ovf_ry < suffix.rect.h`,
/// `suffix.ovf_x < suffix.rect.w`, and `suffix.rect` must lie within
/// `suffix.img` (`x0 + tw <= img.width()` and `y0 + th <= img.height()`)
/// pointing to initialized `Vec4u8` values valid for reads for the duration of
/// the call.
#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))
))]
#[inline]
pub(in crate::filtering) unsafe fn mg_pass1_scalar(
    suffix: MgSuffix<'_>,
    threshold: usize,
    state: &mut MgState,
) -> bool {
    let x0 = suffix.rect.x as usize;
    let y0 = suffix.rect.y as usize;
    let tw = suffix.rect.w as usize;
    let th = suffix.rect.h as usize;
    let stride_px = suffix.img.stride();
    for ry in suffix.ovf_ry..th {
        let row_start = (y0 + ry) * stride_px + x0;
        // SAFETY: By this function's `# Safety` contract, `ry < th` and every
        // row of `rect` lies within `img` at stride `stride_px`.
        let row_ptr = unsafe { suffix.img.as_ptr().add(row_start) };
        if suffix.pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            super::prefetch::row_t0(
                row_ptr
                    .wrapping_add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                    .cast::<u8>(),
                tw * 4,
            );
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

/// Scalar fallback for [`mg_count_suffix`]: counts exact suffix occurrences of
/// `c0` (and `c1` when `check1` is true) over `(ovf_ry, ovf_x)..end`.
///
/// # Safety
/// Same `# Safety` preconditions on `suffix` as [`mg_pass1_scalar`].
#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))
))]
#[inline]
unsafe fn mg_count_suffix_scalar(
    suffix: MgSuffix<'_>,
    c0: u32,
    c1: u32,
    check1: bool,
) -> (u32, u32) {
    let x0 = suffix.rect.x as usize;
    let y0 = suffix.rect.y as usize;
    let tw = suffix.rect.w as usize;
    let th = suffix.rect.h as usize;
    let stride_px = suffix.img.stride();
    let mut exact0 = 0u32;
    let mut exact1 = 0u32;
    for ry in suffix.ovf_ry..th {
        let row_start = (y0 + ry) * stride_px + x0;
        // SAFETY: By this function's `# Safety` contract, `ry < th` and every
        // row of `rect` lies within `img` at stride `stride_px`.
        let row_ptr = unsafe { suffix.img.as_ptr().add(row_start) };
        if suffix.pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            super::prefetch::row_t0(
                row_ptr
                    .wrapping_add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                    .cast::<u8>(),
                tw * 4,
            );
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

/// Returns `true` iff `color` (`0xFFRRGGBB`) covers at least
/// [`GUILLOTINE_SKIP_DOM_BG_PCT`] of every [`GUILLOTINE_ROW_STEP`]-th row of
/// `rect` (matching `find_guillotine_cut_with`'s 4-row stride so the gate
/// costs 4x less than a full-tile suffix recount on `IDE6`), exiting on the
/// first sampled row where either outcome is decided.
///
/// # Safety
/// `rect` must lie within `img` (`rect.w > 0`, `rect.h > 0`).
#[inline(always)]
unsafe fn sampled_has_high_dom_bg(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    color: u32,
) -> bool {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let stride_px = img.stride();
    let n_rows = th.div_ceil(GUILLOTINE_ROW_STEP);
    let total = n_rows * tw;
    let need = (total * GUILLOTINE_SKIP_DOM_BG_PCT).div_ceil(100);
    let max_mis = total - need;
    let mut mismatches = 0usize;
    let mut scanned = 0usize;
    let mut ry = 0usize;
    while ry < th {
        // SAFETY: Caller guarantees `rect` lies within `img` at stride `stride_px`.
        let row_ptr = unsafe { img.as_ptr().add((y0 + ry) * stride_px + x0) };
        let mut row_mis = 0u32;
        for x in 0..tw {
            // SAFETY: `x < tw` and `row_ptr` is valid for `tw` `Vec4u8` reads.
            let c = unsafe { load_pixel_le(row_ptr, x) } | 0xFF00_0000;
            row_mis += u32::from(c != color);
        }
        mismatches += row_mis as usize;
        scanned += tw;
        if mismatches > max_mis {
            return false;
        }
        if scanned - mismatches >= need {
            return true;
        }
        ry += GUILLOTINE_ROW_STEP;
    }
    true
}

/// Resolves a confirmed `>= 35%` dominant-background color into
/// [`HybridScan::TextSafeHighDomBg`] when `check_high_dom_bg` is enabled and
/// `color` covers at least [`GUILLOTINE_SKIP_DOM_BG_PCT`] of `rect`.
///
/// Decides zero-read exact prefix bounds first (`prefix_cnt >= 85%` or
/// `prefix_mis > 15%`) and falls back to [`sampled_has_high_dom_bg`] on the
/// remaining band so the Category-2 skip gate never re-reads all 128 rows.
///
/// # Safety
/// `rect` must lie within `img`, `ovf_px = ovf_ry * rect.w + ovf_x <= n_px`,
/// and `prefix_cnt` must be the exact count of `color` in the prefix
/// `0..ovf_px`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn resolve_dom_bg_scan(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    n_px: usize,
    ovf_ry: usize,
    ovf_x: usize,
    prefix_cnt: usize,
    color: u32,
    check_high_dom_bg: bool,
) -> HybridScan {
    if !check_high_dom_bg {
        return HybridScan::TextSafeNoPalette;
    }
    let high_threshold = (n_px * GUILLOTINE_SKIP_DOM_BG_PCT).div_ceil(100);
    if prefix_cnt >= high_threshold {
        return HybridScan::TextSafeHighDomBg;
    }
    let ovf_px = ovf_ry * rect.w as usize + ovf_x;
    if ovf_px - prefix_cnt > n_px - high_threshold {
        return HybridScan::TextSafeNoPalette;
    }
    // SAFETY: Caller guarantees non-empty `rect` lies within `img`.
    if unsafe { sampled_has_high_dom_bg(img, rect, color) } {
        HybridScan::TextSafeHighDomBg
    } else {
        HybridScan::TextSafeNoPalette
    }
}

#[cfg(target_arch = "x86_64")]
pub(in crate::filtering) mod mg_avx2 {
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
        /// # Safety
        /// Caller must ensure AVX2 is supported on the current CPU.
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
        /// scratch pressure to 6 YMMs (zero spills across 2x8-lane streams),
        /// and uses zero `vpblendvb` instructions.
        /// # Safety
        /// Caller must ensure AVX2 is supported on the current CPU.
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
    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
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
    pub(in crate::filtering) unsafe fn pass1(
        suffix: MgSuffix<'_>,
        threshold: usize,
        state: &mut MgState,
    ) -> bool {
        let x0 = suffix.rect.x as usize;
        let y0 = suffix.rect.y as usize;
        let tw = suffix.rect.w as usize;
        let th = suffix.rect.h as usize;
        let stride_px = suffix.img.stride();

        let mut local = *state;
        let zero = _mm256_setzero_si256();
        let alpha = _mm256_set1_epi32(0xFF00_0000u32.cast_signed());
        let mut a = Lanes8::zero(zero);
        let mut b = Lanes8::zero(zero);

        for ry in suffix.ovf_ry..th {
            let row_start = (y0 + ry) * stride_px + x0;
            // SAFETY: By this function's `# Safety` contract, `ry < th` and every
            // row of `rect` lies within `img` at stride `stride_px`.
            let row_ptr = unsafe { suffix.img.as_ptr().add(row_start) };
            if suffix.pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                prefetch::row_t0(
                    row_ptr
                        .wrapping_add(prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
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
                if local.c0 != 0 {
                    let sum = local.n0 + count_cand_16(local.c0, a, b);
                    if sum >= threshold {
                        state.c0 = local.c0;
                        state.n0 = sum;
                        return true;
                    }
                }
                let cand = _mm_cvtsi128_si32(_mm256_castsi256_si128(b.c0)).cast_unsigned();
                if cand != 0 && cand != local.c0 {
                    let mut sum = count_cand_16(cand, a, b);
                    if cand == local.c1 {
                        sum += local.n1;
                    }
                    if sum >= threshold {
                        state.c0 = cand;
                        state.n0 = sum;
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

    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_epi32(v: __m256i) -> u32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0b01_00_11_10>(s1));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
        _mm_cvtsi128_si32(s3).cast_unsigned()
    }

    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU and satisfy all
    /// `# Safety` preconditions of [`super::mg_pass1_scalar`] on `suffix`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn count_suffix_impl<const CHECK1: bool>(
        suffix: MgSuffix<'_>,
        c0: u32,
        c1: u32,
    ) -> (u32, u32) {
        let x0 = suffix.rect.x as usize;
        let y0 = suffix.rect.y as usize;
        let tw = suffix.rect.w as usize;
        let th = suffix.rect.h as usize;
        let stride_px = suffix.img.stride();

        let alpha = _mm256_set1_epi32(0xFF00_0000u32.cast_signed());
        let vc0 = _mm256_set1_epi32(c0.cast_signed());
        let vc1 = _mm256_set1_epi32(c1.cast_signed());
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut tail0 = 0u32;
        let mut tail1 = 0u32;

        for ry in suffix.ovf_ry..th {
            let row_start = (y0 + ry) * stride_px + x0;
            // SAFETY: Caller guarantees every row of `rect` lies within `img`.
            let row_ptr = unsafe { suffix.img.as_ptr().add(row_start) };
            if suffix.pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                prefetch::row_t0(
                    row_ptr
                        .wrapping_add(prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
            }
            let mut x = if ry == suffix.ovf_ry { suffix.ovf_x } else { 0 };
            while x + 16 <= tw {
                // SAFETY: `x + 16 <= tw` keeps all 64 bytes strictly within `row_ptr`.
                let p = unsafe { row_ptr.add(x).cast::<__m256i>() };
                // SAFETY: `p` and `p.add(1)` cover the 64-byte valid span above.
                let va = _mm256_or_si256(unsafe { _mm256_loadu_si256(p) }, alpha);
                // SAFETY: `p.add(1)` is within the same 64-byte valid pixel span.
                let vb = _mm256_or_si256(unsafe { _mm256_loadu_si256(p.add(1)) }, alpha);
                let eq0 =
                    _mm256_add_epi32(_mm256_cmpeq_epi32(va, vc0), _mm256_cmpeq_epi32(vb, vc0));
                acc0 = _mm256_sub_epi32(acc0, eq0);
                if CHECK1 {
                    let eq1 =
                        _mm256_add_epi32(_mm256_cmpeq_epi32(va, vc1), _mm256_cmpeq_epi32(vb, vc1));
                    acc1 = _mm256_sub_epi32(acc1, eq1);
                }
                x += 16;
            }
            while x < tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` `Vec4u8` reads.
                let c = unsafe { load_pixel_le(row_ptr, x) } | 0xFF00_0000;
                tail0 += u32::from(c == c0);
                if CHECK1 {
                    tail1 += u32::from(c == c1);
                }
                x += 1;
            }
        }
        (
            hsum_epi32(acc0) + tail0,
            if CHECK1 { hsum_epi32(acc1) + tail1 } else { 0 },
        )
    }

    /// Vectorized 16-pixel/iter AVX2 Misra-Gries Pass-2 suffix recount.
    ///
    /// # Safety
    /// Caller must ensure AVX2 is supported on the current CPU and satisfy all
    /// `# Safety` preconditions of [`super::mg_pass1_scalar`] on `suffix`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn count_suffix(
        suffix: MgSuffix<'_>,
        c0: u32,
        c1: u32,
        check1: bool,
    ) -> (u32, u32) {
        if check1 {
            // SAFETY: Caller guarantees AVX2 and `suffix` bounds.
            unsafe { count_suffix_impl::<true>(suffix, c0, c1) }
        } else {
            // SAFETY: Caller guarantees AVX2 and `suffix` bounds.
            unsafe { count_suffix_impl::<false>(suffix, c0, c1) }
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub(in crate::filtering) mod mg_neon {
    use std::arch::aarch64::uint32x4_t;
    use std::arch::aarch64::vaddq_u32;
    use std::arch::aarch64::vaddvq_u32;
    use std::arch::aarch64::vandq_u32;
    use std::arch::aarch64::vbicq_u32;
    use std::arch::aarch64::vceqq_u32;
    use std::arch::aarch64::vdupq_n_u32;
    use std::arch::aarch64::vgetq_lane_u32;
    use std::arch::aarch64::vld1q_u32;
    use std::arch::aarch64::vorrq_u32;
    use std::arch::aarch64::vst1q_u32;
    use std::arch::aarch64::vsubq_u32;

    use crate::filtering::palette::MgState;
    use crate::filtering::palette::MgSuffix;
    use crate::filtering::palette::load_pixel_le;
    use crate::filtering::prefetch;

    #[derive(Copy, Clone)]
    struct Lanes4 {
        c0: uint32x4_t,
        n0: uint32x4_t,
        c1: uint32x4_t,
        n1: uint32x4_t,
    }

    impl Lanes4 {
        #[inline(always)]
        fn zero(zero: uint32x4_t) -> Self {
            Self {
                c0: zero,
                n0: zero,
                c1: zero,
                n1: zero,
            }
        }

        /// Branchless 4-lane 2-slot Misra-Gries step over non-zero RGB pixels
        /// `v` (`v | 0xFF00_0000`), mirroring `mg_avx2::Lanes8::step`.
        #[inline(always)]
        fn step(&mut self, v: uint32x4_t, zero: uint32x4_t) {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe {
                let z0 = vceqq_u32(self.n0, zero);
                let c0_clean = vbicq_u32(self.c0, z0);
                let m0 = vceqq_u32(v, c0_clean);

                let z1 = vceqq_u32(self.n1, zero);
                let c1_clean = vbicq_u32(self.c1, z1);
                let m1 = vceqq_u32(v, c1_clean);

                let ins0 = vbicq_u32(z0, m1);
                let m0z0 = vorrq_u32(m0, z0);
                self.n0 = vsubq_u32(self.n0, vorrq_u32(m0, ins0));
                self.c0 = vorrq_u32(c0_clean, vandq_u32(v, ins0));

                let ins1 = vbicq_u32(z1, m0z0);
                self.c1 = vorrq_u32(c1_clean, vandq_u32(v, ins1));
                let m1z1 = vorrq_u32(m1, z1);
                let dec = vceqq_u32(vorrq_u32(m0z0, m1z1), zero);
                self.n0 = vaddq_u32(self.n0, dec);
                self.n1 = vsubq_u32(vaddq_u32(self.n1, dec), vorrq_u32(m1, ins1));
            }
        }
    }

    #[inline(always)]
    fn count_cand_16(cand: u32, a: Lanes4, b: Lanes4, c: Lanes4, d: Lanes4) -> usize {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            let vc = vdupq_n_u32(cand);
            let sa = vaddq_u32(
                vandq_u32(vceqq_u32(a.c0, vc), a.n0),
                vandq_u32(vceqq_u32(a.c1, vc), a.n1),
            );
            let sb = vaddq_u32(
                vandq_u32(vceqq_u32(b.c0, vc), b.n0),
                vandq_u32(vceqq_u32(b.c1, vc), b.n1),
            );
            let sc = vaddq_u32(
                vandq_u32(vceqq_u32(c.c0, vc), c.n0),
                vandq_u32(vceqq_u32(c.c1, vc), c.n1),
            );
            let sd = vaddq_u32(
                vandq_u32(vceqq_u32(d.c0, vc), d.n0),
                vandq_u32(vceqq_u32(d.c1, vc), d.n1),
            );
            vaddvq_u32(vaddq_u32(vaddq_u32(sa, sb), vaddq_u32(sc, sd))) as usize
        }
    }

    /// Branchless 16-lane (`4 x 4`) NEON Misra-Gries Pass-1 suffix scan.
    ///
    /// # Safety
    /// `suffix.rect` must be non-empty, `suffix.ovf_ry < suffix.rect.h`,
    /// `suffix.ovf_x < suffix.rect.w`, and `suffix.rect` must lie within
    /// `suffix.img` (`x0 + tw <= img.width()` and `y0 + th <= img.height()`)
    /// pointing to initialized `Vec4u8` values valid for reads for the duration
    /// of the call.
    #[inline]
    pub(in crate::filtering) unsafe fn pass1(
        suffix: MgSuffix<'_>,
        threshold: usize,
        state: &mut MgState,
    ) -> bool {
        let x0 = suffix.rect.x as usize;
        let y0 = suffix.rect.y as usize;
        let tw = suffix.rect.w as usize;
        let th = suffix.rect.h as usize;
        let stride_px = suffix.img.stride();

        let mut local = *state;
        // SAFETY: NEON is mandatory on AArch64; `x + 16 <= tw` keeps all four
        // 16-byte loads strictly inside `row_ptr[..tw]`.
        unsafe {
            let zero = vdupq_n_u32(0);
            let alpha = vdupq_n_u32(0xFF00_0000);
            let mut a = Lanes4::zero(zero);
            let mut b = Lanes4::zero(zero);
            let mut c = Lanes4::zero(zero);
            let mut d = Lanes4::zero(zero);

            for ry in suffix.ovf_ry..th {
                let row_start = (y0 + ry) * stride_px + x0;
                let row_ptr = suffix.img.as_ptr().add(row_start);
                if suffix.pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                    prefetch::row_t0(
                        row_ptr
                            .wrapping_add(prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                            .cast::<u8>(),
                        tw * 4,
                    );
                }
                let mut x = if ry == suffix.ovf_ry { suffix.ovf_x } else { 0 };
                while x + 16 <= tw {
                    let p = row_ptr.add(x).cast::<u32>();
                    a.step(vorrq_u32(vld1q_u32(p), alpha), zero);
                    b.step(vorrq_u32(vld1q_u32(p.add(4)), alpha), zero);
                    c.step(vorrq_u32(vld1q_u32(p.add(8)), alpha), zero);
                    d.step(vorrq_u32(vld1q_u32(p.add(12)), alpha), zero);
                    x += 16;
                }
                while x < tw {
                    let px = load_pixel_le(row_ptr, x) | 0xFF00_0000;
                    local.push(px);
                    x += 1;
                }

                if (ry & 7) == 7 && ry + 1 < th {
                    if local.c0 != 0 {
                        let sum = local.n0 + count_cand_16(local.c0, a, b, c, d);
                        if sum >= threshold {
                            state.c0 = local.c0;
                            state.n0 = sum;
                            return true;
                        }
                    }
                    let cand = vgetq_lane_u32::<0>(c.c0);
                    if cand != 0 && cand != local.c0 {
                        let mut sum = count_cand_16(cand, a, b, c, d);
                        if cand == local.c1 {
                            sum += local.n1;
                        }
                        if sum >= threshold {
                            state.c0 = cand;
                            state.n0 = sum;
                            return true;
                        }
                    }
                }
            }

            let mut lane_c0 = [0u32; 16];
            let mut lane_n0 = [0u32; 16];
            let mut lane_c1 = [0u32; 16];
            let mut lane_n1 = [0u32; 16];
            vst1q_u32(lane_c0.as_mut_ptr(), a.c0);
            vst1q_u32(lane_c0.as_mut_ptr().add(4), b.c0);
            vst1q_u32(lane_c0.as_mut_ptr().add(8), c.c0);
            vst1q_u32(lane_c0.as_mut_ptr().add(12), d.c0);
            vst1q_u32(lane_n0.as_mut_ptr(), a.n0);
            vst1q_u32(lane_n0.as_mut_ptr().add(4), b.n0);
            vst1q_u32(lane_n0.as_mut_ptr().add(8), c.n0);
            vst1q_u32(lane_n0.as_mut_ptr().add(12), d.n0);
            vst1q_u32(lane_c1.as_mut_ptr(), a.c1);
            vst1q_u32(lane_c1.as_mut_ptr().add(4), b.c1);
            vst1q_u32(lane_c1.as_mut_ptr().add(8), c.c1);
            vst1q_u32(lane_c1.as_mut_ptr().add(12), d.c1);
            vst1q_u32(lane_n1.as_mut_ptr(), a.n1);
            vst1q_u32(lane_n1.as_mut_ptr().add(4), b.n1);
            vst1q_u32(lane_n1.as_mut_ptr().add(8), c.n1);
            vst1q_u32(lane_n1.as_mut_ptr().add(12), d.n1);

            for i in 0..16 {
                local.merge_weighted(lane_c0[i], lane_n0[i] as usize);
                local.merge_weighted(lane_c1[i], lane_n1[i] as usize);
            }
        }
        *state = local;
        false
    }

    /// # Safety
    /// Caller must satisfy all `# Safety` preconditions of [`pass1`] on `suffix`.
    #[inline]
    unsafe fn count_suffix_impl<const CHECK1: bool>(
        suffix: MgSuffix<'_>,
        c0: u32,
        c1: u32,
    ) -> (u32, u32) {
        let x0 = suffix.rect.x as usize;
        let y0 = suffix.rect.y as usize;
        let tw = suffix.rect.w as usize;
        let th = suffix.rect.h as usize;
        let stride_px = suffix.img.stride();

        let mut tail0 = 0u32;
        let mut tail1 = 0u32;
        // SAFETY: NEON is mandatory on AArch64; `x + 16 <= tw` keeps all four
        // 16-byte loads strictly inside `row_ptr[..tw]`.
        unsafe {
            let alpha = vdupq_n_u32(0xFF00_0000);
            let vc0 = vdupq_n_u32(c0);
            let vc1 = vdupq_n_u32(c1);
            let mut acc0 = vdupq_n_u32(0);
            let mut acc1 = vdupq_n_u32(0);
            for ry in suffix.ovf_ry..th {
                let row_start = (y0 + ry) * stride_px + x0;
                let row_ptr = suffix.img.as_ptr().add(row_start);
                if suffix.pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                    prefetch::row_t0(
                        row_ptr
                            .wrapping_add(prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                            .cast::<u8>(),
                        tw * 4,
                    );
                }
                let mut x = if ry == suffix.ovf_ry { suffix.ovf_x } else { 0 };
                while x + 16 <= tw {
                    let p = row_ptr.add(x).cast::<u32>();
                    let v0 = vorrq_u32(vld1q_u32(p), alpha);
                    let v1 = vorrq_u32(vld1q_u32(p.add(4)), alpha);
                    let v2 = vorrq_u32(vld1q_u32(p.add(8)), alpha);
                    let v3 = vorrq_u32(vld1q_u32(p.add(12)), alpha);
                    let eq0 = vaddq_u32(
                        vaddq_u32(vceqq_u32(v0, vc0), vceqq_u32(v1, vc0)),
                        vaddq_u32(vceqq_u32(v2, vc0), vceqq_u32(v3, vc0)),
                    );
                    acc0 = vsubq_u32(acc0, eq0);
                    if CHECK1 {
                        let eq1 = vaddq_u32(
                            vaddq_u32(vceqq_u32(v0, vc1), vceqq_u32(v1, vc1)),
                            vaddq_u32(vceqq_u32(v2, vc1), vceqq_u32(v3, vc1)),
                        );
                        acc1 = vsubq_u32(acc1, eq1);
                    }
                    x += 16;
                }
                while x < tw {
                    let px = load_pixel_le(row_ptr, x) | 0xFF00_0000;
                    tail0 += u32::from(px == c0);
                    if CHECK1 {
                        tail1 += u32::from(px == c1);
                    }
                    x += 1;
                }
            }
            (
                vaddvq_u32(acc0) + tail0,
                if CHECK1 { vaddvq_u32(acc1) + tail1 } else { 0 },
            )
        }
    }

    /// Vectorized 16-pixel/iter NEON Misra-Gries Pass-2 suffix recount.
    ///
    /// # Safety
    /// `suffix.rect` must be non-empty, `suffix.ovf_ry < suffix.rect.h`,
    /// `suffix.ovf_x < suffix.rect.w`, and `suffix.rect` must lie within
    /// `suffix.img` (`x0 + tw <= img.width()` and `y0 + th <= img.height()`)
    /// pointing to initialized `Vec4u8` values valid for reads for the duration
    /// of the call.
    #[inline]
    pub(super) unsafe fn count_suffix(
        suffix: MgSuffix<'_>,
        c0: u32,
        c1: u32,
        check1: bool,
    ) -> (u32, u32) {
        if check1 {
            // SAFETY: Caller guarantees `suffix` bounds.
            unsafe { count_suffix_impl::<true>(suffix, c0, c1) }
        } else {
            // SAFETY: Caller guarantees `suffix` bounds.
            unsafe { count_suffix_impl::<false>(suffix, c0, c1) }
        }
    }
}

/// Counts exact suffix occurrences of `c0` (and `c1` when `check1` is true)
/// over `(ovf_ry, ovf_x)..end`, dispatching to SIMD when available.
///
/// # Safety
/// Same `# Safety` preconditions on `suffix` as [`mg_pass1_scalar`].
#[inline(always)]
unsafe fn mg_count_suffix(suffix: MgSuffix<'_>, c0: u32, c1: u32, check1: bool) -> (u32, u32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support;
            // caller guarantees `suffix` bounds.
            return unsafe { mg_avx2::count_suffix(suffix, c0, c1, check1) };
        }
        // SAFETY: Caller guarantees `suffix` bounds.
        unsafe { mg_count_suffix_scalar(suffix, c0, c1, check1) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: NEON is mandatory on AArch64; caller guarantees `suffix` bounds.
        unsafe { mg_neon::count_suffix(suffix, c0, c1, check1) }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )))]
    {
        // SAFETY: Caller guarantees `suffix` bounds.
        unsafe { mg_count_suffix_scalar(suffix, c0, c1, check1) }
    }
}

/// Returns `true` iff all 8 pixels at `row_ptr[..8]` equal `last_color`
/// (comparing all 32 bits when `TRACK_ALPHA`, or RGB bits `[23:0]` otherwise).
///
/// # Safety
/// `row_ptr` must be valid for 8 `Vec4u8` (32-byte) reads.
#[inline(always)]
unsafe fn run8_eq<const TRACK_ALPHA: bool>(row_ptr: *const Vec4u8, last_color: u32) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::__m256i;
        use std::arch::x86_64::_mm256_and_si256;
        use std::arch::x86_64::_mm256_loadu_si256;
        use std::arch::x86_64::_mm256_set1_epi32;
        use std::arch::x86_64::_mm256_testz_si256;
        use std::arch::x86_64::_mm256_xor_si256;

        // SAFETY: Caller guarantees `row_ptr` is valid for 8 `Vec4u8` reads and
        // `target_feature = "avx2"` is statically enabled.
        unsafe {
            let v = _mm256_loadu_si256(row_ptr.cast::<__m256i>());
            let xor = _mm256_xor_si256(v, _mm256_set1_epi32(last_color.cast_signed()));
            let masked = if TRACK_ALPHA {
                xor
            } else {
                _mm256_and_si256(xor, _mm256_set1_epi32(0x00FF_FFFF))
            };
            _mm256_testz_si256(masked, masked) != 0
        }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        use std::arch::aarch64::vandq_u32;
        use std::arch::aarch64::vdupq_n_u32;
        use std::arch::aarch64::veorq_u32;
        use std::arch::aarch64::vld1q_u32;
        use std::arch::aarch64::vmaxvq_u32;
        use std::arch::aarch64::vorrq_u32;

        // SAFETY: Caller guarantees `row_ptr` is valid for 8 `Vec4u8` reads;
        // NEON is mandatory on AArch64.
        unsafe {
            let target = vdupq_n_u32(last_color);
            let p = row_ptr.cast::<u32>();
            let d0 = veorq_u32(vld1q_u32(p), target);
            let d1 = veorq_u32(vld1q_u32(p.add(4)), target);
            let acc = vorrq_u32(d0, d1);
            let masked = if TRACK_ALPHA {
                acc
            } else {
                vandq_u32(acc, vdupq_n_u32(0x00FF_FFFF))
            };
            vmaxvq_u32(masked) == 0
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )))]
    {
        let mask64 = if TRACK_ALPHA {
            u64::MAX
        } else {
            0x00FF_FFFF_00FF_FFFFu64
        };
        let target64 = u64::from(last_color) | (u64::from(last_color) << 32);
        let p = row_ptr.cast::<u64>();
        // SAFETY: Caller guarantees `row_ptr` is valid for 8 `Vec4u8` (32 B) reads.
        unsafe {
            let d0 = u64::from_le(p.read_unaligned()) ^ target64;
            let d1 = u64::from_le(p.add(1).read_unaligned()) ^ target64;
            let d2 = u64::from_le(p.add(2).read_unaligned()) ^ target64;
            let d3 = u64::from_le(p.add(3).read_unaligned()) ^ target64;
            ((d0 | d1 | d2 | d3) & mask64) == 0
        }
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
    assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    } else if n_colors <= 2 {
        let (chunks, tail) = indices.as_chunks::<8>();
        for (dst, chunk) in packed.iter_mut().zip(chunks) {
            let w = u64::from_le_bytes(*chunk) & 0x0101_0101_0101_0101;
            *dst = (w.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
        }
        if !tail.is_empty() {
            let mut b = 0u8;
            for (bit, &v) in tail.iter().enumerate() {
                b |= (v & 1) << bit;
            }
            packed[chunks.len()] = b;
        }
    } else if n_colors <= 4 {
        let (chunks, tail) = indices.as_chunks::<4>();
        for (dst, chunk) in packed.iter_mut().zip(chunks) {
            let w = u32::from_le_bytes(*chunk) & 0x0303_0303;
            *dst = (w.wrapping_mul(0x0104_1040) >> 24) as u8;
        }
        if !tail.is_empty() {
            let mut b = 0u8;
            for (s, &v) in tail.iter().enumerate() {
                b |= (v & 3) << (s * 2);
            }
            packed[chunks.len()] = b;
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
        let add = u64::from(16 - max_n) * 0x0101_0101_0101_0101;
        let (chunks, tail) = packed.as_chunks::<8>();
        let mut acc = 0u64;
        for chunk in chunks {
            let w = u64::from_ne_bytes(*chunk);
            acc |= (w & 0x0F0F_0F0F_0F0F_0F0F).wrapping_add(add)
                | ((w >> 4) & 0x0F0F_0F0F_0F0F_0F0F).wrapping_add(add);
        }
        if (acc & 0x1010_1010_1010_1010) != 0 {
            return false;
        }
        tail.iter().all(|&b| (b & 0x0F) < max_n && (b >> 4) < max_n)
    } else if (17..MAX_PALETTE_COLORS).contains(&n_colors) {
        let max_n = n_colors as u8;
        let (chunks, tail) = packed.as_chunks::<8>();
        let mut acc = 0u64;
        if max_n <= 128 {
            let add = u64::from(128 - max_n) * 0x0101_0101_0101_0101;
            for chunk in chunks {
                let w = u64::from_ne_bytes(*chunk);
                acc |= (w & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(add) | w;
            }
        } else {
            let add = u64::from(0u8.wrapping_sub(max_n)) * 0x0101_0101_0101_0101;
            for chunk in chunks {
                let w = u64::from_ne_bytes(*chunk);
                acc |= (w & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(add) & w;
            }
        }
        if (acc & 0x8080_8080_8080_8080) != 0 {
            return false;
        }
        tail.iter().all(|&v| v < max_n)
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
    if dst.is_empty() {
        return;
    }
    let first_byte = idx_pos >> 3;
    let last_byte = (idx_pos + dst.len() - 1) >> 3;
    let row_bytes = &packed[first_byte..=last_byte];
    let mut bit_off = idx_pos & 7;
    let mut byte_idx = 0usize;
    let mut cur_byte = row_bytes[0];
    let mut out_idx = 0usize;
    if bit_off != 0 {
        while bit_off < 8 && out_idx < dst.len() {
            dst[out_idx].write(if ((cur_byte >> bit_off) & 1) != 0 {
                c1
            } else {
                c0
            });
            bit_off += 1;
            out_idx += 1;
        }
        byte_idx = 1;
    }
    let full_bytes = (dst.len() - out_idx) >> 3;
    for &b in &row_bytes[byte_idx..byte_idx + full_bytes] {
        let out_chunk = &mut dst[out_idx..out_idx + 8];
        out_chunk[0].write(if (b & 0x01) != 0 { c1 } else { c0 });
        out_chunk[1].write(if (b & 0x02) != 0 { c1 } else { c0 });
        out_chunk[2].write(if (b & 0x04) != 0 { c1 } else { c0 });
        out_chunk[3].write(if (b & 0x08) != 0 { c1 } else { c0 });
        out_chunk[4].write(if (b & 0x10) != 0 { c1 } else { c0 });
        out_chunk[5].write(if (b & 0x20) != 0 { c1 } else { c0 });
        out_chunk[6].write(if (b & 0x40) != 0 { c1 } else { c0 });
        out_chunk[7].write(if (b & 0x80) != 0 { c1 } else { c0 });
        out_idx += 8;
    }
    byte_idx += full_bytes;
    if out_idx < dst.len() {
        cur_byte = row_bytes[byte_idx];
        let mut bit = 0u32;
        while out_idx < dst.len() {
            dst[out_idx].write(if ((cur_byte >> bit) & 1) != 0 { c1 } else { c0 });
            bit += 1;
            out_idx += 1;
        }
    }
}

#[inline(always)]
pub(crate) fn decode_palette_2bpp_scalar(
    lut: &[Vec4u8; 4],
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    if dst.is_empty() {
        return;
    }
    let first_byte = idx_pos >> 2;
    let last_byte = (idx_pos + dst.len() - 1) >> 2;
    let row_bytes = &packed[first_byte..=last_byte];
    let mut lane = idx_pos & 3;
    let mut byte_idx = 0usize;
    let mut out_idx = 0usize;
    if lane != 0 {
        let b = row_bytes[0];
        while lane < 4 && out_idx < dst.len() {
            dst[out_idx].write(lut[usize::from((b >> (lane * 2)) & 3)]);
            lane += 1;
            out_idx += 1;
        }
        byte_idx = 1;
    }
    let full_bytes = (dst.len() - out_idx) >> 2;
    for &b in &row_bytes[byte_idx..byte_idx + full_bytes] {
        let out_chunk = &mut dst[out_idx..out_idx + 4];
        out_chunk[0].write(lut[usize::from(b & 3)]);
        out_chunk[1].write(lut[usize::from((b >> 2) & 3)]);
        out_chunk[2].write(lut[usize::from((b >> 4) & 3)]);
        out_chunk[3].write(lut[usize::from(b >> 6)]);
        out_idx += 4;
    }
    byte_idx += full_bytes;
    if out_idx < dst.len() {
        let b = row_bytes[byte_idx];
        let mut l = 0usize;
        while out_idx < dst.len() {
            dst[out_idx].write(lut[usize::from((b >> (l * 2)) & 3)]);
            l += 1;
            out_idx += 1;
        }
    }
}

#[inline(always)]
pub(crate) fn decode_palette_4bpp_scalar(
    lut: &[Vec4u8; 16],
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    if dst.is_empty() {
        return;
    }
    let first_byte = idx_pos >> 1;
    let last_byte = (idx_pos + dst.len() - 1) >> 1;
    let row_bytes = &packed[first_byte..=last_byte];
    let mut byte_idx = 0usize;
    let mut out_idx = 0usize;
    if (idx_pos & 1) != 0 {
        dst[0].write(lut[usize::from(row_bytes[0] >> 4)]);
        byte_idx = 1;
        out_idx = 1;
    }
    let full_bytes = (dst.len() - out_idx) >> 1;
    for &b in &row_bytes[byte_idx..byte_idx + full_bytes] {
        let out_chunk = &mut dst[out_idx..out_idx + 2];
        out_chunk[0].write(lut[usize::from(b & 0x0F)]);
        out_chunk[1].write(lut[usize::from(b >> 4)]);
        out_idx += 2;
    }
    byte_idx += full_bytes;
    if out_idx < dst.len() {
        dst[out_idx].write(lut[usize::from(row_bytes[byte_idx] & 0x0F)]);
    }
}

#[inline(always)]
pub(crate) fn decode_palette_8bpp_scalar(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    assert_eq!(packed_row.len(), dst.len());
    for (out, &v) in dst.iter_mut().zip(packed_row) {
        let [b, g, r, a] = lut[usize::from(v)].to_ne_bytes();
        out.write(Vec4u8(b, g, r, a));
    }
}

struct PackPaletteIndices<'a> {
    indices: &'a [u8],
    n_colors: usize,
    packed: &'a mut [u8],
}

impl WithRowKernel for PackPaletteIndices<'_> {
    type Output = usize;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> usize {
        kernel.pack_palette_indices(self.indices, self.n_colors, self.packed)
    }
}

/// Single 8-byte open-addressed color-table slot (`[ColorEntry; 1024]` = 8 KiB).
///
/// Bit layout: `(epoch: u16) << 48 | (key: u32) << 16 | (val: u8)` (bits
/// `8..16` are always zero). Because `cur_epoch` is always non-zero
/// (`1..=u16::MAX`), XORing an entry with `want = (cur_epoch << 48) | (key << 16)`
/// tests both epoch and key in one 64-bit load and one compare (`diff < 256`,
/// yielding `val = diff as u8`), while `(diff >> 48) != 0` identifies an
/// empty/stale slot and inserts write one 64-bit word (`want | val`).
#[repr(C, align(8))]
#[derive(Copy, Clone, Default)]
struct ColorEntry(u64);

static_assertions::const_assert_eq!(std::mem::size_of::<ColorEntry>(), 8);
static_assertions::const_assert_eq!(std::mem::align_of::<ColorEntry>(), 8);

impl ColorEntry {
    #[inline(always)]
    const fn epoch_tag(epoch: u16) -> u64 {
        (epoch as u64) << 48
    }

    #[inline(always)]
    const fn tag(epoch_tag: u64, key: u32) -> u64 {
        epoch_tag | ((key as u64) << 16)
    }

    #[inline(always)]
    const fn with_tag(want: u64, val: u8) -> Self {
        Self(want | (val as u64))
    }
}

#[inline(always)]
const fn color_hash(color: u32) -> usize {
    (color.wrapping_mul(0x9E37_79B1) >> HASH_SHIFT) as usize & HASH_MASK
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

    #[inline(always)]
    fn prefix_count(&self, cur_epoch: u16, color: u32) -> usize {
        let want = ColorEntry::tag(ColorEntry::epoch_tag(cur_epoch), color);
        let mut h = color_hash(color);
        loop {
            let diff = self.entries[h].0 ^ want;
            if diff < 256 {
                return self.counts[diff as usize] as usize;
            }
            if (diff >> 48) != 0 {
                return 0;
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
    #[allow(clippy::too_many_arguments)]
    fn finish_misra_gries_from_counts(
        &self,
        cur_epoch: u16,
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
        ovf_ry: usize,
        ovf_x: usize,
        rgb_palette: &[u32; MAX_PALETTE_COLORS],
        threshold: usize,
        check_high_dom_bg: bool,
    ) -> HybridScan {
        let n_px = img.assert_rect_in_bounds(rect);
        let tw = rect.w as usize;
        let th = rect.h as usize;
        assert!(tw > 0 && th > 0 && ovf_ry < th && ovf_x < tw && n_px <= u32::MAX as usize);

        let mut state = MgState::default();
        for (&c, &cnt) in rgb_palette.iter().zip(self.counts.iter()) {
            let cnt = cnt as usize;
            if cnt >= threshold {
                // SAFETY: `img.assert_rect_in_bounds(rect)` and `ovf_ry < th`,
                // `ovf_x < tw` were verified above; `cnt` is exact in `0..ovf_px`.
                return unsafe {
                    resolve_dom_bg_scan(img, rect, n_px, ovf_ry, ovf_x, cnt, c, check_high_dom_bg)
                };
            }
            state.merge_weighted(c, cnt);
        }
        state.normalize();

        let stride_px = img.stride();
        let suffix = MgSuffix {
            img,
            rect,
            ovf_ry,
            ovf_x,
            pf_rows: stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES,
        };
        #[cfg(target_arch = "x86_64")]
        let early_ts = if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support;
            // `img.assert_rect_in_bounds(rect)` and the `assert!` above verified
            // non-empty `rect`, in-bounds `(ovf_ry, ovf_x)`, and `rect` within `img`.
            unsafe { mg_avx2::pass1(suffix, threshold, &mut state) }
        } else {
            // SAFETY: `img.assert_rect_in_bounds(rect)` and the `assert!` above
            // verified `rect` lies within `img` and `(ovf_ry, ovf_x)` is in bounds.
            unsafe { mg_pass1_scalar(suffix, threshold, &mut state) }
        };
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        // SAFETY: `img.assert_rect_in_bounds(rect)` and the `assert!` above
        // verified `rect` lies within `img` and `(ovf_ry, ovf_x)` is in bounds.
        let early_ts = unsafe { mg_neon::pass1(suffix, threshold, &mut state) };
        #[cfg(not(any(
            target_arch = "x86_64",
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            )
        )))]
        // SAFETY: `img.assert_rect_in_bounds(rect)` and the `assert!` above
        // verified `rect` lies within `img` and `(ovf_ry, ovf_x)` is in bounds.
        let early_ts = unsafe { mg_pass1_scalar(suffix, threshold, &mut state) };
        if early_ts {
            if check_high_dom_bg {
                let high_threshold = (n_px * GUILLOTINE_SKIP_DOM_BG_PCT).div_ceil(100);
                if state.n0 >= high_threshold {
                    return HybridScan::TextSafeHighDomBg;
                }
                let prefix0 = self.prefix_count(cur_epoch, state.c0);
                // SAFETY: `rect` and `(ovf_ry, ovf_x)` verified above; `prefix0`
                // is the exact count of `state.c0` in `0..ovf_px`.
                return unsafe {
                    resolve_dom_bg_scan(img, rect, n_px, ovf_ry, ovf_x, prefix0, state.c0, true)
                };
            }
            return HybridScan::TextSafeNoPalette;
        }

        state.normalize();
        assert!(state.n0 + state.n1 <= n_px && (n_px - state.n0 - state.n1).is_multiple_of(3));
        let decrements = (n_px - state.n0 - state.n1) / 3;
        if state.n0 >= threshold {
            if check_high_dom_bg {
                let high_threshold = (n_px * GUILLOTINE_SKIP_DOM_BG_PCT).div_ceil(100);
                if state.n0 >= high_threshold {
                    return HybridScan::TextSafeHighDomBg;
                }
                if state.n0 + decrements >= high_threshold {
                    let prefix0 = self.prefix_count(cur_epoch, state.c0);
                    // SAFETY: `rect` and `(ovf_ry, ovf_x)` verified above; `prefix0`
                    // is the exact count of `state.c0` in `0..ovf_px`.
                    return unsafe {
                        resolve_dom_bg_scan(img, rect, n_px, ovf_ry, ovf_x, prefix0, state.c0, true)
                    };
                }
            }
            return HybridScan::TextSafeNoPalette;
        }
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
        // SAFETY: `img.assert_rect_in_bounds(rect)` and the `assert!` above
        // verified `rect` lies within `img` and `(ovf_ry, ovf_x)` is in bounds.
        let (suf0, suf1) = unsafe { mg_count_suffix(suffix, state.c0, state.c1, check1) };
        let tot0 = (prefix0 + suf0) as usize;
        let tot1 = if check1 { (prefix1 + suf1) as usize } else { 0 };
        if tot0 >= threshold || tot1 >= threshold {
            if check_high_dom_bg {
                let high_threshold = (n_px * GUILLOTINE_SKIP_DOM_BG_PCT).div_ceil(100);
                if tot0 >= high_threshold || tot1 >= high_threshold {
                    return HybridScan::TextSafeHighDomBg;
                }
            }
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
    #[allow(clippy::too_many_arguments)]
    fn finish_translucent_rgb(
        &mut self,
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
        ovf_ry: usize,
        ovf_x: usize,
        palette_out: &mut [u32; MAX_PALETTE_COLORS],
        threshold: usize,
        check_high_dom_bg: bool,
    ) -> HybridScan {
        let epoch_tag = ColorEntry::epoch_tag(self.next_epoch());
        let mut rgb_count = 0usize;
        let mut prefix_hit: Option<usize> = None;
        for i in 0..MAX_PALETTE_COLORS {
            let rgb = palette_out[i] | 0xFF00_0000;
            let cnt = self.counts[i];
            let want = ColorEntry::tag(epoch_tag, rgb);
            let mut h = color_hash(rgb);
            loop {
                let diff = self.entries[h].0 ^ want;
                if diff < 256 {
                    let idx = diff as usize;
                    let next = self.counts[idx] + cnt;
                    self.counts[idx] = next;
                    if next as usize >= threshold {
                        prefix_hit = Some(idx);
                    }
                    break;
                }
                if (diff >> 48) != 0 {
                    let slot = rgb_count & (MAX_PALETTE_COLORS - 1);
                    assert_eq!(slot, rgb_count);
                    self.entries[h] = ColorEntry::with_tag(want, slot as u8);
                    palette_out[slot] = rgb;
                    self.counts[slot] = cnt;
                    if cnt as usize >= threshold {
                        prefix_hit = Some(slot);
                    }
                    rgb_count += 1;
                    break;
                }
                h = (h + 1) & HASH_MASK;
            }
        }

        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = img.assert_rect_in_bounds(rect);
        if let Some(idx) = prefix_hit {
            // SAFETY: `rect` verified in bounds above; `0..256` merge completed
            // so `self.counts[idx]` is the exact RGB count in `0..ovf_px`.
            return unsafe {
                resolve_dom_bg_scan(
                    img,
                    rect,
                    n_px,
                    ovf_ry,
                    ovf_x,
                    self.counts[idx] as usize,
                    palette_out[idx],
                    check_high_dom_bg,
                )
            };
        }
        let mut last_color = palette_out[0];
        let mut last_idx = 0u8;
        let mut last_run = 0u32;

        let stride_px = img.stride();
        let pf_rows = stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES;
        for ry in ovf_ry..th {
            let row_ptr = img.sub_row(y0 + ry, x0, tw).ptr();
            if pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                super::prefetch::row_t0(
                    row_ptr
                        .wrapping_add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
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
                    // SAFETY: `rect` verified above; `next_cnt` is the exact
                    // count of `last_color` in `0..(ry * tw + x)`.
                    return unsafe {
                        resolve_dom_bg_scan(
                            img,
                            rect,
                            n_px,
                            ry,
                            x,
                            next_cnt as usize,
                            last_color,
                            check_high_dom_bg,
                        )
                    };
                }
                last_run = 1;

                let mut h = color_hash(c);
                let want = ColorEntry::tag(epoch_tag, c);
                let mut diff = self.entries[h].0 ^ want;
                let idx = if diff < 256 {
                    diff as u8
                } else {
                    loop {
                        if (diff >> 48) != 0 {
                            if rgb_count >= MAX_PALETTE_COLORS {
                                return self.finish_misra_gries_from_counts(
                                    self.cur_epoch,
                                    img,
                                    rect,
                                    ry,
                                    x,
                                    palette_out,
                                    threshold,
                                    check_high_dom_bg,
                                );
                            }
                            let idx = rgb_count as u8;
                            self.entries[h] = ColorEntry::with_tag(want, idx);
                            palette_out[rgb_count] = c;
                            self.counts[rgb_count] = 0;
                            rgb_count += 1;
                            break idx;
                        }
                        h = (h + 1) & HASH_MASK;
                        diff = self.entries[h].0 ^ want;
                        if diff < 256 {
                            break diff as u8;
                        }
                    }
                };
                last_color = c;
                last_idx = idx;
                x += 1;
            }
            let row_cnt = (self.counts[usize::from(last_idx)] + last_run) as usize;
            if row_cnt >= threshold {
                // SAFETY: `rect` verified above; `row_cnt` is the exact count
                // of `last_color` in `0..((ry + 1) * tw)`.
                return unsafe {
                    resolve_dom_bg_scan(
                        img,
                        rect,
                        n_px,
                        ry + 1,
                        0,
                        row_cnt,
                        last_color,
                        check_high_dom_bg,
                    )
                };
            }
        }

        // Finished entire rect with `<= 256` unique RGB colors (though `> 256` BGRA).
        if check_high_dom_bg {
            HybridScan::TextSafeHighDomBg
        } else {
            HybridScan::TextSafeNoPalette
        }
    }

    #[inline]
    fn scan_hybrid<const TRACK_ALPHA: bool>(
        &mut self,
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
        palette_out: &mut [u32; MAX_PALETTE_COLORS],
        indices_out: &mut [u8],
        check_high_dom_bg: bool,
    ) -> HybridScan {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = img.assert_rect_in_bounds(rect);
        assert!(n_px > 0 && n_px <= indices_out.len());

        let epoch_tag = ColorEntry::epoch_tag(self.next_epoch());
        let alpha_or = if TRACK_ALPHA { 0u32 } else { 0xFF00_0000u32 };
        let stride_px = img.stride();

        // Seed with pixel `(0, 0)` so the hot inner loop skips `count > 0`.
        let mut row_ptr = img.row_ptr(y0).wrapping_add(x0);
        // SAFETY: `tw > 0` and `row_ptr` is valid for `tw` reads.
        let first_c = unsafe { load_pixel_le(row_ptr, 0) } | alpha_or;
        let h0 = color_hash(first_c);
        self.entries[h0] = ColorEntry::with_tag(ColorEntry::tag(epoch_tag, first_c), 0);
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
                super::prefetch::row_t0(
                    row_ptr
                        .wrapping_add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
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
                        // SAFETY: `x + 8 <= tw` and `row_ptr` is valid for `tw` reads.
                        if !unsafe { run8_eq::<TRACK_ALPHA>(row_ptr.add(x), last_color) } {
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
                let want = ColorEntry::tag(epoch_tag, c);
                let mut diff = self.entries[h].0 ^ want;
                let idx = if diff < 256 {
                    diff as u8
                } else {
                    loop {
                        if (diff >> 48) != 0 {
                            if count >= MAX_PALETTE_COLORS {
                                let threshold = (n_px * TEXT_SAFE_DOMINANT_BG_PCT).div_ceil(100);
                                return if TRACK_ALPHA {
                                    self.finish_translucent_rgb(
                                        img,
                                        rect,
                                        ry,
                                        x,
                                        palette_out,
                                        threshold,
                                        check_high_dom_bg,
                                    )
                                } else {
                                    self.finish_misra_gries_from_counts(
                                        self.cur_epoch,
                                        img,
                                        rect,
                                        ry,
                                        x,
                                        palette_out,
                                        threshold,
                                        check_high_dom_bg,
                                    )
                                };
                            }
                            let idx = count as u8;
                            self.entries[h] = ColorEntry::with_tag(want, idx);
                            palette_out[count] = c;
                            self.counts[count] = 0;
                            count += 1;
                            break idx;
                        }
                        h = (h + 1) & HASH_MASK;
                        diff = self.entries[h].0 ^ want;
                        if diff < 256 {
                            break diff as u8;
                        }
                    }
                };
                last_color = c;
                last_idx = idx;
                row_out[x] = idx;
                x += 1;
            }
            // SAFETY: Advances by `tw` up to one-past-the-end of `indices_out[..n_px]`.
            out_ptr = unsafe { out_ptr.add(tw) };
            if ry + 1 < th {
                // SAFETY: Asserted `y0 + th <= img.height()` and `x0 + tw <= img.width()`
                // above, so advancing by `stride_px` stays strictly inside `img`.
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
    /// (`<= 256` unique RGB colors on translucent `Argb8888`, or a single RGB
    /// color covering `>= 35%` of pixels and `< 85%` when checked for
    /// Category-2 guillotine halo-trimming); encodes via `AosZstd`.
    TextSafeNoPalette,
    /// Like [`Self::TextSafeNoPalette`], but proven to have `>= 85%` dominant
    /// RGB background (or `<= 256` unique RGB colors on translucent `Argb8888`)
    /// so Category-2 guillotine halo-trimming skips it.
    TextSafeHighDomBg,
    /// Neither `<= 256` unique RGB colors nor `>= 35%` dominant background;
    /// eligible for JPEG encoding.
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

    /// Scans `rect` in `img`. Returns `Ok(n_colors)` if the tile contains at
    /// most 256 unique colors, populating `self.palette[..n_colors]` and
    /// `self.indices[..tw * th]`. Callers then invoke
    /// [`Self::pack_indices_range`] (a no-op for 8-bpp `17..=256`) and read
    /// wire-ready bytes via [`Self::packed_indices`]. Returns
    /// `Err(overflow_ry)` immediately upon seeing a 257th unique color on row
    /// `overflow_ry`.
    ///
    /// Reads directly through [`ImagePointer`] without creating a shared
    /// `&[u8]` slice over client shm memory.
    #[inline]
    pub(crate) fn try_encode_2d<const HAS_ALPHA: bool>(
        &mut self,
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
    ) -> std::result::Result<usize, usize> {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = img.assert_rect_in_bounds(rect);
        assert!(n_px > 0 && n_px <= TILE_PIXELS);

        let epoch_tag = ColorEntry::epoch_tag(self.table.next_epoch());
        let alpha_or = if HAS_ALPHA { 0u32 } else { 0xFF00_0000u32 };
        let stride_px = img.stride();

        let mut row_ptr = img.row_ptr(y0).wrapping_add(x0);
        // SAFETY: `tw > 0` and `row_ptr` is valid for `tw` reads.
        let first_c = unsafe { load_pixel_le(row_ptr, 0) } | alpha_or;
        let h0 = color_hash(first_c);
        self.table.entries[h0] = ColorEntry::with_tag(ColorEntry::tag(epoch_tag, first_c), 0);
        self.palette[0] = first_c;

        let mut count = 1usize;
        let mut last_color = first_c;
        let mut last_idx = 0u8;
        let mut out_ptr = self.indices[..n_px].as_mut_ptr();
        let pf_rows = stride_px > tw && stride_px * 4 >= super::prefetch::MIN_PAGE_STRIDE_BYTES;

        for ry in 0..th {
            if pf_rows && ry + super::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                super::prefetch::row_t0(
                    row_ptr
                        .wrapping_add(super::prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
            }
            // SAFETY: `self.indices[..n_px]` bounds-checked `th * tw == n_px` above,
            // so `out_ptr` is valid for `tw` mutable bytes on every row `0..th`.
            let row_out = unsafe { slice::from_raw_parts_mut(out_ptr, tw) };
            let mut x = 0usize;
            while x < tw {
                // SAFETY: `x < tw` and `row_ptr` is valid for `tw` reads.
                let mut c = unsafe { load_pixel_le(row_ptr, x) } | alpha_or;
                if c == last_color {
                    row_out[x] = last_idx;
                    x += 1;
                    while let Some(dst8) = row_out.get_mut(x..x + 8) {
                        // SAFETY: `x + 8 <= tw` and `row_ptr` is valid for `tw` reads.
                        if !unsafe { run8_eq::<HAS_ALPHA>(row_ptr.add(x), last_color) } {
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
                let want = ColorEntry::tag(epoch_tag, c);
                let mut diff = self.table.entries[h].0 ^ want;
                let idx = if diff < 256 {
                    diff as u8
                } else {
                    loop {
                        if (diff >> 48) != 0 {
                            if count >= MAX_PALETTE_COLORS {
                                return Err(ry);
                            }
                            let idx = count as u8;
                            self.table.entries[h] = ColorEntry::with_tag(want, idx);
                            self.palette[count] = c;
                            count += 1;
                            break idx;
                        }
                        h = (h + 1) & HASH_MASK;
                        diff = self.table.entries[h].0 ^ want;
                        if diff < 256 {
                            break diff as u8;
                        }
                    }
                };
                last_color = c;
                last_idx = idx;
                row_out[x] = idx;
                x += 1;
            }
            // SAFETY: Advances by `tw` up to one-past-the-end of `self.indices[..n_px]`.
            out_ptr = unsafe { out_ptr.add(tw) };
            if ry + 1 < th {
                // SAFETY: Checked `y0 + th <= img.height()` and `x0 + tw <= img.width()`
                // above, so advancing by `stride_px` stays strictly within `img`.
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
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
    ) -> HybridScan {
        let n_px = rect.w as usize * rect.h as usize;
        assert!(n_px > 0 && n_px <= TILE_PIXELS);
        self.table.scan_hybrid::<TRACK_ALPHA>(
            img,
            rect,
            &mut self.palette,
            &mut self.indices[..n_px],
            rect.w >= 64 && rect.h >= 64,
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
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
    ) -> HybridScan {
        let n_px = rect.w as usize * rect.h as usize;
        assert!(q < 4 && n_px > 0 && n_px <= SUBTILE_PIXELS);
        let quad_pals = self
            .quad_palettes
            .get_or_insert_with(|| Box::new([[0u32; MAX_PALETTE_COLORS]; 4]));
        let start = q * SUBTILE_PIXELS;
        self.table.scan_hybrid::<TRACK_ALPHA>(
            img,
            rect,
            &mut quad_pals[q],
            &mut self.indices[start..start + n_px],
            rect.w >= 64 && rect.h >= 64,
        )
    }

    /// Like [`Self::scan_hybrid_quadrant`], for a guillotine sub-rect that will
    /// not be split again (skips the `>= 85%` dominant-background suffix check).
    #[inline]
    pub(crate) fn scan_hybrid_subrect<const TRACK_ALPHA: bool>(
        &mut self,
        q: usize,
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
    ) -> HybridScan {
        let n_px = rect.w as usize * rect.h as usize;
        assert!(q < 4 && n_px > 0 && n_px <= SUBTILE_PIXELS);
        let quad_pals = self
            .quad_palettes
            .get_or_insert_with(|| Box::new([[0u32; MAX_PALETTE_COLORS]; 4]));
        let start = q * SUBTILE_PIXELS;
        self.table.scan_hybrid::<TRACK_ALPHA>(
            img,
            rect,
            &mut quad_pals[q],
            &mut self.indices[start..start + n_px],
            false,
        )
    }

    /// Classifies the complementary half of a guillotine-split quadrant using
    /// the unused leaf `self.palette` and the tail of quadrant `q`'s index span
    /// starting at `offset_px`, preserving `quad_palette(q)` and
    /// `indices[q * SUBTILE_PIXELS .. q * SUBTILE_PIXELS + offset_px]`.
    #[inline]
    pub(crate) fn scan_hybrid_subrect_classify<const TRACK_ALPHA: bool>(
        &mut self,
        q: usize,
        offset_px: usize,
        img: ImagePointer<'_, Vec4u8>,
        rect: TileRect,
    ) -> HybridScan {
        let n_px = rect.w as usize * rect.h as usize;
        assert!(q < 4 && n_px > 0 && offset_px + n_px <= SUBTILE_PIXELS);
        let start = q * SUBTILE_PIXELS + offset_px;
        self.table.scan_hybrid::<TRACK_ALPHA>(
            img,
            rect,
            &mut self.palette,
            &mut self.indices[start..start + n_px],
            false,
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
        tier: arch::Tier,
        start: usize,
        n_px: usize,
        n_colors: usize,
    ) {
        if (2..=16).contains(&n_colors) {
            tier.dispatch(PackPaletteIndices {
                indices: &self.indices[start..start + n_px],
                n_colors,
                packed: &mut self.packed,
            });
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
pub(crate) fn validate_palette_packed<K: PaletteKernel>(
    kernel: K,
    n_colors: usize,
    packed: &[u8],
    n_pixels: usize,
) -> Result<()> {
    if !(2..=MAX_PALETTE_COLORS).contains(&n_colors) {
        bail!("invalid palette color count {n_colors}");
    }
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
fn init_palette_lut8<'a>(
    pal_has_alpha: bool,
    palette_bytes: &[u8],
    n_colors: usize,
    lut: &'a mut [MaybeUninit<u32>; MAX_PALETTE_COLORS],
) -> &'a [u32; MAX_PALETTE_COLORS] {
    if pal_has_alpha {
        for (dst, chunk) in lut[..n_colors]
            .iter_mut()
            .zip(palette_bytes.as_chunks::<4>().0)
        {
            dst.write(u32::from_ne_bytes(*chunk));
        }
    } else {
        for (dst, chunk) in lut[..n_colors]
            .iter_mut()
            .zip(palette_bytes.as_chunks::<3>().0)
        {
            dst.write(u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], 0xFF]));
        }
    }
    // Zero only the unused tail so `&[u32; MAX_PALETTE_COLORS]` is fully
    // initialized without zero-filling `0..n_colors` or copying 1 KiB by value.
    for slot in &mut lut[n_colors..] {
        slot.write(0);
    }
    // SAFETY: `0..n_colors` were written from `palette_bytes` (whose length was
    // validated by `parse_palette_header` to be `n_colors * entry_bytes`) and
    // `n_colors..MAX_PALETTE_COLORS` were written with `0`, so all 256 elements
    // of `lut` are initialized.
    unsafe { &*(lut.as_ptr().cast::<[u32; MAX_PALETTE_COLORS]>()) }
}

/// Validates all palette indices up front (leaving `dst` untouched on error)
/// and decodes the palette tile into `dst` via `kernel`, using non-temporal
/// streaming stores when `allow_stream` is `true` and every row is aligned to
/// `K::STREAM_ALIGN` with `dst.width() % 16 == 0`.
///
/// `palette_bytes` and `n_colors` must have been validated by
/// [`parse_palette_header`]. Returns `Ok(streamed)` where `streamed` is `true`
/// iff non-temporal stores were issued (caller must call
/// `kernel.fence_stream()`).
#[inline(always)]
pub(crate) fn decode_palette_tile<K: RowDiffKernel + PaletteKernel>(
    kernel: K,
    pal_has_alpha: bool,
    palette_bytes: &[u8],
    n_colors: usize,
    packed: &[u8],
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    allow_stream: bool,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
    let n_px = tw * th;
    validate_palette_packed(kernel, n_colors, packed, n_px).location(loc!())?;

    let stream_rows = allow_stream
        && K::STREAM_ALIGN > 1
        && tw.is_multiple_of(16)
        && (dst.as_mut_ptr() as usize).is_multiple_of(K::STREAM_ALIGN)
        && (dst.stride() * 4).is_multiple_of(K::STREAM_ALIGN);

    let mut idx_pos = 0usize;
    if n_colors <= 2 {
        let c0 = read_palette_entry(pal_has_alpha, palette_bytes, 0);
        let c1 = read_palette_entry(pal_has_alpha, palette_bytes, 1);
        if stream_rows {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `stream_rows` verified `STREAM_ALIGN`, `tw % 16 == 0`,
                // and `idx_pos % 8 == 0`, and `validate_palette_packed` checked `packed`.
                unsafe { kernel.decode_palette_1bpp_row::<true>(c0, c1, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `validate_palette_packed` checked `packed` bounds for `tw * th`.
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
                let dst_row = dst.row_mut(ry);
                // SAFETY: `stream_rows` verified `STREAM_ALIGN`, `tw % 16 == 0`,
                // and `idx_pos % 4 == 0`, and `validate_palette_packed` checked `packed`.
                unsafe { kernel.decode_palette_2bpp_row::<true>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `validate_palette_packed` checked `packed` bounds for `tw * th`.
                unsafe { kernel.decode_palette_2bpp_row::<false>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        }
    } else if n_colors <= 16 {
        let lut = PaletteLut4::from_bytes(pal_has_alpha, palette_bytes, n_colors);
        if stream_rows {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `stream_rows` verified `STREAM_ALIGN`, `tw % 16 == 0`,
                // and `idx_pos % 2 == 0`, and `validate_palette_packed` checked `packed`.
                unsafe { kernel.decode_palette_4bpp_row::<true>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `validate_palette_packed` checked `packed` bounds for `tw * th`.
                unsafe { kernel.decode_palette_4bpp_row::<false>(&lut, packed, idx_pos, dst_row) };
                idx_pos += tw;
            }
        }
    } else {
        let mut lut_storage = [MaybeUninit::<u32>::uninit(); MAX_PALETTE_COLORS];
        let lut = init_palette_lut8(pal_has_alpha, palette_bytes, n_colors, &mut lut_storage);
        if stream_rows {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `stream_rows` verified `STREAM_ALIGN` and `tw % 16 == 0`.
                unsafe {
                    kernel.decode_palette_8bpp_row::<true>(
                        lut,
                        &packed[idx_pos..idx_pos + tw],
                        dst_row,
                    );
                }
                idx_pos += tw;
            }
        } else {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `STREAM = false` requires no extra alignment.
                unsafe {
                    kernel.decode_palette_8bpp_row::<false>(
                        lut,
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

struct DecodePaletteTile<'a> {
    pal_has_alpha: bool,
    palette_bytes: &'a [u8],
    n_colors: usize,
    packed: &'a [u8],
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
    allow_stream: bool,
}

impl WithRowKernel for DecodePaletteTile<'_> {
    type Output = Result<bool>;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> Result<bool> {
        decode_palette_tile(
            kernel,
            self.pal_has_alpha,
            self.palette_bytes,
            self.n_colors,
            self.packed,
            self.dst,
            self.allow_stream,
        )
    }
}

/// Dispatches [`decode_palette_tile`] out-of-line on `tier` so decode worker
/// loops share one SIMD palette decoder per tier rather than duplicating all
/// four bit-depth paths at every call site.
#[inline]
pub(super) fn decode_palette_tile_with_tier(
    tier: arch::Tier,
    pal_has_alpha: bool,
    palette_bytes: &[u8],
    n_colors: usize,
    packed: &[u8],
    dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    allow_stream: bool,
) -> Result<bool> {
    tier.dispatch_out_of_line(DecodePaletteTile {
        pal_has_alpha,
        palette_bytes,
        n_colors,
        packed,
        dst,
        allow_stream,
    })
}

/// Validates `palette_bytes` and `packed` up front (including all active 2/4/8-bpp
/// indices via `kernel`), returning the `[Vec4u8; 256]` lookup table and active
/// color count `n_colors` (`2..=256`).
#[cfg(test)]
pub(crate) fn prepare_palette_lut<K: PaletteKernel>(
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

#[cfg(kani)]
#[path = "palette_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "palette_tests.rs"]
mod tests;

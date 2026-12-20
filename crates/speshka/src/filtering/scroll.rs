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

//! Fast 2D copy-rect blit detection (`dx, dy`, multi-pane) and in-place replay.
//!
//! Detects vertical scrolls, horizontal scrolls, sidebar shifts, 2D diagonal
//! pans, dragged floating panels, and up to [`MAX_COPY_RECTS`] pairwise-disjoint
//! pane translations before 2D sub-tile diffing:
//! - **Fast-path 0**: verifies per-surface `last_copy_rects` (exact, drag
//!   continuation, nearby 1D smooth-scroll deltas) or pixel-space
//!   [`TranslationHint`]s in sub-microsecond time.
//! - **Tier 0**: stack-probe-free 16-pixel (`64 B`) SIMD activity screen
//!   (`272 B` bitmask summary) with instant exit on clean frames.
//! - **Stage 1 (vertical)** & **Stage 2 (horizontal)**: stateless SIMD / 1 KiB
//!   single-row rulers with dominant-pane early exit (`>= 65%` band footprint).
//! - **Stage 3 (2D diagonal / dragged panels)**: hint-gated 8 KiB L1d-resident
//!   2D ruler paired with unified 2D Kadane + 1 px refinement + 16x16 verify.

use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use tracing::instrument;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::SyncConstBuf;
use crate::format::BufferFormat;
use crate::format::BufferMetadata;
use crate::format::CopyRect;
use crate::format::MAX_COPY_RECTS;
use crate::format::RowBand;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::TileRect;
use crate::format::validate_copy_rects;
#[cfg(feature = "decode")]
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::WorkerPool;
use crate::vec4u8::Vec4u8;

const MIN_NARROW_COPY_DIM: u32 = 128;
const MIN_LONG_COPY_DIM: u32 = 256;
const MIN_COPY_EXTENT: u32 = 64;
const MIN_COPY_AREA: u64 = 128 * 256;

/// Maximum per-channel RGB LSB difference suppressed inside verified tolerant
/// [`CopyRect`]s in `CompressionMode::Hybrid` (never used in `Lossless`).
pub(crate) const HYBRID_DITHER_TOL: u8 = 2;

/// Width in pixels of each cache-line-aligned horizontal probe strip (`64 B`).
pub(crate) const STRIP_W: usize = 16;
pub(crate) const STRIP_START_X: usize = 64;
const STRIP_STEP_X_NARROW: usize = 128;
const STRIP_STEP_X_WIDE: usize = 240;

/// Maximum number of horizontal probe strips across a frame (covers up to 8K).
const MAX_STRIPS: usize = 32;

/// Horizontal spacing between Tier-0 probe strips: `128` px up to `4048` px
/// width (guaranteeing a hit on every `>= 128`-px-wide narrow pane at any `x`)
/// and `240` px above `4048` px (covering up to 8K within `MAX_STRIPS = 32`).
#[inline(always)]
pub(crate) const fn strip_step_x(width: usize) -> usize {
    if width > STRIP_START_X + (MAX_STRIPS - 1) * STRIP_STEP_X_NARROW + STRIP_W {
        STRIP_STEP_X_WIDE
    } else {
        STRIP_STEP_X_NARROW
    }
}

/// Prime vertical stride in Tier 0 (`256 > 2 * 97` hits every `>= 256`px pane twice).
const TIER0_MAX_STEP_Y: usize = 97;

/// Maximum Tier-0 sample rows recorded per band (`32 * 97 = 3104`px height at
/// `step_y = 97`, covering 1080p/1440p/4K/5K identically; taller bands grow
/// `step_y` so [`Tier0Grid`] fits in `272 B` with zero stack probes).
const MAX_TIER0_ROWS: usize = 32;

const PREV_STEP: usize = 7;
const MAX_ANCHORS: usize = 18;
const MIN_VOTES: u16 = 3;
const X_BLOCK_W: usize = 16;
const STACK_SCORE_CAP: usize = 512;

const PARALLEL_SCROLL_MIN_BYTES: usize = 512 * 1024;
const STREAM_SCROLL_MIN_BYTES: usize = 12 * 1024 * 1024;
const STREAM_OVERLAP_MIN_REUSE_BYTES: usize = 512 * 1024;
const MIN_VERTICAL_STRIPE_BYTES: usize = 512;

/// Pure-pixel-space advisory translation hint for incremental copy-rect
/// detection. All fields are strictly advisory and always verified against
/// actual pixels before any [`CopyRect`] is emitted.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct TranslationHint {
    /// Optional pointer/focus location in buffer pixel coordinates.
    pub focus_px: Option<(u32, u32)>,
    /// Optional suggested content translation `(dx, dy)` in buffer pixels where
    /// `dst = src + (dx, dy)`.
    pub delta_px: Option<(i32, i32)>,
}

/// Pure-pixel-space advisory hints passed into incremental frame compression.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct FrameHints {
    pub translation: Option<TranslationHint>,
}

/// Inline per-surface memory of the last applied [`CopyRect`] list so
/// consecutive scrolling, panning, or window-drag frames can verify remembered
/// regions in sub-microsecond time without heap allocation.
#[derive(Debug, Copy, Clone)]
pub struct LastCopyRects {
    rects: [CopyRect; MAX_COPY_RECTS],
    len: u8,
    width: u32,
    height: u32,
}

impl Default for LastCopyRects {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl LastCopyRects {
    pub const EMPTY: Self = Self {
        rects: [CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 0,
            h: 0,
        }; MAX_COPY_RECTS],
        len: 0,
        width: 0,
        height: 0,
    };

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn set(&mut self, copy_rects: &[CopyRect], width: u32, height: u32) {
        let n = copy_rects.len().min(MAX_COPY_RECTS);
        self.rects[..n].copy_from_slice(&copy_rects[..n]);
        self.len = n as u8;
        self.width = width;
        self.height = height;
    }

    #[inline]
    fn as_slice_for(&self, width: u32, height: u32) -> &[CopyRect] {
        if self.len > 0 && self.width == width && self.height == height {
            &self.rects[..self.len as usize]
        } else {
            &[]
        }
    }
}

/// Compact `276 B` Tier-0 activity summary passed from the stack-probe-free
/// Tier-0 SIMD loop into the out-of-line multi-stage detector.
pub(crate) struct Tier0Grid {
    n_strips: u32,
    n_rows: u32,
    step_x: u32,
    step_y: u32,
    band_y0: u32,
    row_changed_mask: [u32; MAX_TIER0_ROWS],
    row_nu_mask: [u32; MAX_TIER0_ROWS],
}

impl Tier0Grid {
    #[inline(always)]
    const fn strip_x(&self, si: usize) -> usize {
        STRIP_START_X + si * (self.step_x as usize)
    }

    #[inline(always)]
    const fn row_y(&self, ri: usize) -> usize {
        self.band_y0 as usize + (self.step_y as usize) / 2 + ri * (self.step_y as usize)
    }

    #[inline(always)]
    fn for_each_active(
        &self,
        nu_only: bool,
        excluded: &ExcludedRects,
        mut f: impl FnMut(usize, usize, usize, bool),
    ) {
        for ri in 0..self.n_rows as usize {
            let mut bits = if nu_only {
                self.row_nu_mask[ri]
            } else {
                self.row_changed_mask[ri]
            };
            if bits == 0 {
                continue;
            }
            let (ry, nm) = (self.row_y(ri), self.row_nu_mask[ri]);
            while bits != 0 {
                let si = bits.trailing_zeros() as usize;
                let bit = 1u32 << si;
                bits ^= bit;
                if !excluded.contains_pt(self.strip_x(si), ry) {
                    f(ri, ry, si, (nm & bit) != 0);
                }
            }
        }
    }
}

/// Returns `true` when packed `BGRA` pixels `a` and `b` match within per-channel
/// RGB tolerance `TOL` (with exact alpha when `has_alpha` is `true`).
#[inline(always)]
fn px_eq_tol<const TOL: u8>(a: u32, b: u32, has_alpha: bool) -> bool {
    if TOL == 0 {
        return a == b;
    }
    if a == b {
        return true;
    }
    if has_alpha && (a >> 24) != (b >> 24) {
        return false;
    }
    ((a & 0xFF) as u8).abs_diff((b & 0xFF) as u8) <= TOL
        && (((a >> 8) & 0xFF) as u8).abs_diff(((b >> 8) & 0xFF) as u8) <= TOL
        && (((a >> 16) & 0xFF) as u8).abs_diff(((b >> 16) & 0xFF) as u8) <= TOL
}

/// Immutable frame geometry and runtime alpha mask shared by all detection
/// helpers without `const HAS_ALPHA: bool` monomorphization.
#[derive(Copy, Clone)]
pub(super) struct FrameView<'a> {
    curr: ImagePointer<'a, Vec4u8>,
    prev: &'a [Vec4u8],
    alpha_mask: u32,
}

impl<'a> FrameView<'a> {
    #[inline(always)]
    pub(super) fn new(curr: ImagePointer<'a, Vec4u8>, prev: &'a [Vec4u8], has_alpha: bool) -> Self {
        if curr.height() > 0 {
            let required = (curr.height() - 1) * curr.stride() + curr.width();
            assert!(
                required <= prev.len(),
                "prev buffer len ({}) smaller than frame extent ({required})",
                prev.len()
            );
        }
        Self {
            curr,
            prev,
            alpha_mask: if has_alpha { u32::MAX } else { 0x00FF_FFFF },
        }
    }

    #[inline(always)]
    fn width(&self) -> usize {
        self.curr.width()
    }

    #[inline(always)]
    fn height(&self) -> usize {
        self.curr.height()
    }

    #[inline(always)]
    fn mask64(&self) -> u64 {
        let m = u64::from(self.alpha_mask);
        m | (m << 32)
    }

    #[inline(always)]
    fn key(&self, px: Vec4u8) -> u32 {
        u32::from_le_bytes([px.0, px.1, px.2, px.3]) & self.alpha_mask
    }

    #[inline(always)]
    fn curr_px(&self, y: usize, x: usize) -> u32 {
        self.key(self.curr.read(y, x))
    }

    #[inline(always)]
    fn prev_row(&self, y: usize) -> &'a [Vec4u8] {
        assert!(y < self.curr.height(), "FrameView::prev_row out of bounds");
        let off = y * self.curr.stride();
        // SAFETY: `y < self.curr.height()` was asserted above, and
        // `FrameView::new` validated `(height - 1) * stride + width <= prev.len()`,
        // so `off..off + self.curr.width()` is strictly in bounds of `self.prev`.
        unsafe { self.prev.get_unchecked(off..off + self.curr.width()) }
    }

    #[inline(always)]
    fn prev_strip_ptr(&self, y: usize, x: usize) -> *const Vec4u8 {
        let row = self.prev_row(y);
        let end = x
            .checked_add(STRIP_W)
            .expect("FrameView::prev_strip_ptr out of bounds");
        row[x..end].as_ptr()
    }

    #[inline(always)]
    fn prev_px(&self, y: usize, x: usize) -> u32 {
        self.key(self.prev_row(y)[x])
    }

    #[inline(always)]
    fn has_alpha(&self) -> bool {
        self.alpha_mask == u32::MAX
    }

    #[inline(always)]
    fn curr_green(&self, y: usize, x: usize) -> u8 {
        self.curr.read(y, x).1
    }

    /// Compares `curr[(dst_y, dst_x)]` against `prow_s[src_x]` and
    /// `prow_d[dst_x]`, updating `(moved, bad)` counters in place.
    #[inline(always)]
    fn tally_row_px<const TOL: u8>(
        &self,
        dst_y: usize,
        prow_s: &[Vec4u8],
        prow_d: &[Vec4u8],
        dst_x: usize,
        src_x: usize,
        moved: &mut usize,
        bad: &mut usize,
    ) {
        let has_alpha = self.has_alpha();
        let c = self.curr_px(dst_y, dst_x);
        if px_eq_tol::<TOL>(c, self.key(prow_s[src_x]), has_alpha) {
            if !px_eq_tol::<TOL>(c, self.key(prow_d[dst_x]), has_alpha) {
                *moved += 1;
            }
        } else {
            *bad += 1;
        }
    }

    /// Scores a slice of destination `x` coordinates on row `dst_y` against
    /// `(dst_y - dy, x - dx)`. Returns `(-5, false)` if any pair is excluded.
    #[inline(always)]
    fn score_row_xs<const TOL: u8>(
        &self,
        dst_y: usize,
        xs: &[usize],
        dx: i32,
        dy: i32,
        excluded: &ExcludedRects,
        has_excl: bool,
    ) -> (i32, bool) {
        let src_y = (dst_y as isize - dy as isize) as usize;
        let prow_s = self.prev_row(src_y);
        let prow_d = self.prev_row(dst_y);
        let (mut m, mut b) = (0usize, 0usize);
        for &dst_x in xs {
            let src_x = (dst_x as isize - dx as isize) as usize;
            if excluded.contains_pair(has_excl, dst_x, dst_y, src_x, src_y) {
                return (-5, false);
            }
            self.tally_row_px::<TOL>(dst_y, prow_s, prow_d, dst_x, src_x, &mut m, &mut b);
        }
        (shift_score(m, b, xs.len(), 4), m > 0 && b * 8 <= xs.len())
    }
}

/// Stack-allocated set of already-claimed [`CopyRect`] footprints.
#[derive(Copy, Clone)]
struct ExcludedRects {
    rects: [TileRect; MAX_COPY_RECTS],
    len: usize,
}

impl ExcludedRects {
    #[inline(always)]
    fn from_copy_rects(crs: &[CopyRect]) -> Self {
        let mut s = Self {
            rects: [TileRect {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
            }; MAX_COPY_RECTS],
            len: 0,
        };
        for &cr in crs.iter().take(MAX_COPY_RECTS) {
            s.push(cr.footprint());
        }
        s
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn as_slice(&self) -> &[TileRect] {
        &self.rects[..self.len]
    }

    #[inline(always)]
    fn push(&mut self, r: TileRect) {
        if self.len < MAX_COPY_RECTS {
            self.rects[self.len] = r;
            self.len += 1;
        }
    }

    #[inline(always)]
    fn contains_pt(&self, x: usize, y: usize) -> bool {
        if self.len == 0 {
            return false;
        }
        let (x, y) = (x as u32, y as u32);
        self.rects[..self.len]
            .iter()
            .any(|&r| x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h)
    }

    #[inline(always)]
    fn contains_pair(&self, has_excl: bool, x0: usize, y0: usize, x1: usize, y1: usize) -> bool {
        has_excl && (self.contains_pt(x0, y0) || self.contains_pt(x1, y1))
    }

    #[inline(always)]
    fn overlaps(&self, r: TileRect) -> bool {
        self.rects[..self.len].iter().any(|&e| r.overlaps(e))
    }
}

/// 16 distinct odd 32-bit lane multipliers (MSB set) for 16-pixel (`64 B`)
/// strip hashing across scalar and SIMD tiers.
pub(crate) const STRIP_HASH_MULS: [u32; STRIP_W] = [
    0x9E37_79B1,
    0x85EB_CA77,
    0xC2B2_AE3D,
    0xA24B_AED5,
    0xB7E1_5163,
    0xD1B5_4A35,
    0x94D0_49BB,
    0xE703_7ED1,
    0x9E37_79B9,
    0xC6BC_2797,
    0xA5A3_564F,
    0xD6E8_FEB9,
    0xB529_7A4D,
    0xE19B_01AB,
    0x9FB2_1C65,
    0xF135_7AEB,
];

const HASH_MUL1: u64 = 0x517c_c1b7_2722_0a95;
const HASH_MUL2: u64 = 0x9e37_79b9_7f4a_7c15;

/// Finalizes the two folded 64-bit strip hash lanes `(x0, x1)` into a 64-bit
/// row hash shared identically across scalar and SIMD tiers.
#[inline(always)]
pub(crate) fn finalize_strip_hash(x0: u64, x1: u64) -> u64 {
    let h = (x0.wrapping_mul(HASH_MUL1) ^ x1.rotate_left(29)).wrapping_mul(HASH_MUL2);
    h ^ (h >> 32)
}

/// Applies a validated [`CopyRect`] in place on a pixel buffer of `stride`
/// bytes per row.
pub fn apply_copy_rect_in_place(buf: &mut [u8], stride: usize, cr: CopyRect) {
    let src_x = (cr.src_x as usize)
        .checked_mul(4)
        .expect("apply_copy_rect_in_place src_x overflow");
    let dst_x = (cr.dst_x as usize)
        .checked_mul(4)
        .expect("apply_copy_rect_in_place dst_x overflow");
    let row_bytes = (cr.w as usize)
        .checked_mul(4)
        .expect("apply_copy_rect_in_place row_bytes overflow");
    let (src_y0, dst_y0, copy_h) = (cr.src_y as usize, cr.dst_y as usize, cr.h as usize);
    assert!(
        src_x
            .checked_add(row_bytes)
            .is_some_and(|end| end <= stride)
            && dst_x
                .checked_add(row_bytes)
                .is_some_and(|end| end <= stride),
        "apply_copy_rect_in_place horizontal bounds exceed stride"
    );
    assert!(
        src_y0
            .max(dst_y0)
            .checked_add(copy_h)
            .and_then(|rows| rows.checked_mul(stride))
            .is_some_and(|end| end <= buf.len()),
        "apply_copy_rect_in_place vertical bounds exceed buffer"
    );
    if copy_h == 0 || row_bytes == 0 || (cr.src_x == cr.dst_x && cr.src_y == cr.dst_y) {
        return;
    }
    if src_y0 != dst_y0 && src_x == 0 && dst_x == 0 && row_bytes == stride {
        buf.copy_within(src_y0 * stride..(src_y0 + copy_h) * stride, dst_y0 * stride);
    } else if dst_y0 <= src_y0 {
        for ry in 0..copy_h {
            let s = (src_y0 + ry) * stride + src_x;
            buf.copy_within(s..s + row_bytes, (dst_y0 + ry) * stride + dst_x);
        }
    } else {
        for ry in (0..copy_h).rev() {
            let s = (src_y0 + ry) * stride + src_x;
            buf.copy_within(s..s + row_bytes, (dst_y0 + ry) * stride + dst_x);
        }
    }
}

/// Applies validated pairwise-footprint-disjoint [`CopyRect`]s in place on `buf`.
pub fn apply_copy_rects_in_place(buf: &mut [u8], stride: usize, copy_rects: &[CopyRect]) {
    for &cr in copy_rects {
        apply_copy_rect_in_place(buf, stride, cr);
    }
}

#[inline(always)]
fn copy_row_plan(
    stride: usize,
    src_x: usize,
    dst_x: usize,
    len: usize,
    src_y0: usize,
    dst_y0: usize,
    copy_h: usize,
    rev: bool,
    disjoint: bool,
) -> (usize, usize, usize, usize, isize) {
    if disjoint && src_x == 0 && dst_x == 0 && len == stride {
        (1, copy_h * stride, src_y0, dst_y0, 0)
    } else if !rev {
        (copy_h, len, src_y0, dst_y0, stride as isize)
    } else {
        (
            copy_h,
            len,
            src_y0 + copy_h - 1,
            dst_y0 + copy_h - 1,
            -(stride as isize),
        )
    }
}

/// Returns `true` when each copy row stripe jumps across at least one 4 KiB
/// page boundary (breaking hardware stride prefetching) while remaining small
/// enough to prefetch 2 rows ahead into L1d without evicting the active row.
#[inline(always)]
pub(super) fn should_prefetch_scroll_stripe(stride: usize, row_len: usize) -> bool {
    stride.saturating_sub(row_len) >= super::prefetch::MIN_PAGE_STRIDE_BYTES
        && row_len <= super::prefetch::MIN_PAGE_STRIDE_BYTES
}

/// Copies `rows` strided rows of `row_len` bytes from `src` to `dst`, advancing
/// pointers by `step` bytes per row, using temporal `memcpy`.
///
/// # Safety
/// Every row `i in 0..rows` must lie within valid allocations for `src`
/// (readable) and `dst` (exclusively writable), and each per-row copy must be
/// non-overlapping (with inter-row order safe for any aliasing between `src`
/// and `dst`).
#[inline(never)]
pub(super) unsafe fn copy_strided_rows_temporal(
    mut src: *const u8,
    mut dst: *mut u8,
    rows: usize,
    row_len: usize,
    step: isize,
    prefetch_src: bool,
) {
    if rows == 0 || row_len == 0 {
        return;
    }
    // SAFETY: Caller guarantees bounds and non-overlapping per-row copies.
    unsafe {
        let mut rem = rows;
        if prefetch_src {
            let pf_step = step * super::prefetch::SCROLL_DECODE_ROW_LOOKAHEAD as isize;
            let pf_rows = rows.saturating_sub(super::prefetch::SCROLL_DECODE_ROW_LOOKAHEAD);
            for _ in 0..pf_rows {
                super::prefetch::row_t0(src.wrapping_offset(pf_step), row_len);
                ptr::copy_nonoverlapping(src, dst, row_len);
                src = src.wrapping_offset(step);
                dst = dst.wrapping_offset(step);
            }
            rem -= pf_rows;
        }
        for _ in 0..rem {
            ptr::copy_nonoverlapping(src, dst, row_len);
            src = src.wrapping_offset(step);
            dst = dst.wrapping_offset(step);
        }
    }
}

/// Copies `rows` strided rows of `row_len` bytes from `src` to `dst`, advancing
/// pointers by `step` bytes per row, using non-temporal streaming stores and a
/// single trailing [`RowDiffKernel::fence_stream`].
///
/// Specialized on `PREFETCH_SRC` so the non-prefetching full-width path stays
/// single-loop and keeps `K::copy_bytes_stream` inlined in both variants.
///
/// # Safety
/// Caller must uphold [`copy_strided_rows_temporal`] invariants.
#[inline(always)]
unsafe fn copy_strided_rows_stream_with<K: RowDiffKernel, const PREFETCH_SRC: bool>(
    kernel: K,
    mut src: *const u8,
    mut dst: *mut u8,
    rows: usize,
    row_len: usize,
    step: isize,
) {
    if rows == 0 || row_len == 0 {
        return;
    }
    // SAFETY: Caller guarantees bounds and non-overlapping per-row copies.
    unsafe {
        if PREFETCH_SRC {
            let pf_step = step * super::prefetch::SCROLL_DECODE_ROW_LOOKAHEAD as isize;
            for i in 0..rows {
                if i + super::prefetch::SCROLL_DECODE_ROW_LOOKAHEAD < rows {
                    // Never prefetch `dst` on NT streaming stores; only prefetch strided `src`.
                    super::prefetch::row_t0(src.wrapping_offset(pf_step), row_len);
                }
                kernel.copy_bytes_stream(src, dst, row_len);
                src = src.wrapping_offset(step);
                dst = dst.wrapping_offset(step);
            }
        } else {
            for _ in 0..rows {
                kernel.copy_bytes_stream(src, dst, row_len);
                src = src.wrapping_offset(step);
                dst = dst.wrapping_offset(step);
            }
        }
    }
    kernel.fence_stream();
}

struct CopyStridedRowsStream<const PREFETCH_SRC: bool> {
    src: *const u8,
    dst: *mut u8,
    rows: usize,
    row_len: usize,
    step: isize,
}

impl<const PREFETCH_SRC: bool> UnsafeWithRowKernel for CopyStridedRowsStream<PREFETCH_SRC> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        if K::STREAM_ALIGN == 1 {
            // SAFETY: Caller upholds `copy_strided_rows_temporal` invariants.
            unsafe {
                copy_strided_rows_temporal(
                    self.src,
                    self.dst,
                    self.rows,
                    self.row_len,
                    self.step,
                    PREFETCH_SRC,
                );
            }
        } else {
            // SAFETY: Caller upholds `copy_strided_rows_stream_with` invariants.
            unsafe {
                copy_strided_rows_stream_with::<K, PREFETCH_SRC>(
                    kernel,
                    self.src,
                    self.dst,
                    self.rows,
                    self.row_len,
                    self.step,
                );
            }
        }
    }
}

/// Dispatches [`copy_strided_rows_stream_with`] out-of-line on `tier`.
///
/// # Safety
/// Caller must uphold [`copy_strided_rows_temporal`] invariants.
#[inline(always)]
unsafe fn copy_strided_rows_stream(
    tier: arch::Tier,
    src: *const u8,
    dst: *mut u8,
    rows: usize,
    row_len: usize,
    step: isize,
    pf_src: bool,
) {
    // SAFETY: Caller upholds `copy_strided_rows_temporal` invariants.
    unsafe {
        if pf_src {
            tier.dispatch_unsafe_out_of_line(CopyStridedRowsStream::<true> {
                src,
                dst,
                rows,
                row_len,
                step,
            });
        } else {
            tier.dispatch_unsafe_out_of_line(CopyStridedRowsStream::<false> {
                src,
                dst,
                rows,
                row_len,
                step,
            });
        }
    }
}

/// Copies `copy_h` rows of `row_bytes` from `(src_x, src_y0)` in `src_base` to
/// `(dst_x, dst_y0)` in `dst_base`, dispatching to streaming or temporal copy.
///
/// # Safety
/// Caller must uphold [`copy_strided_rows_temporal`] invariants, and when
/// `disjoint` is `true`, the full `src` and `dst` rectangles must not overlap.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn copy_rect_rows(
    src_base: *const u8,
    dst_base: *mut u8,
    stride: usize,
    src_x: usize,
    dst_x: usize,
    row_bytes: usize,
    src_y0: usize,
    dst_y0: usize,
    copy_h: usize,
    rev: bool,
    disjoint: bool,
    tier: arch::Tier,
    use_stream: bool,
) {
    if copy_h == 0 || row_bytes == 0 {
        return;
    }
    let (rows, row_len, first_src_row, first_dst_row, step) = copy_row_plan(
        stride, src_x, dst_x, row_bytes, src_y0, dst_y0, copy_h, rev, disjoint,
    );
    let pf_src = should_prefetch_scroll_stripe(stride, row_len);
    // SAFETY: Caller guarantees bounds, ownership, and overlap invariants.
    unsafe {
        let s = src_base.add(first_src_row * stride + src_x);
        let d = dst_base.add(first_dst_row * stride + dst_x);
        if use_stream {
            copy_strided_rows_stream(tier, s, d, rows, row_len, step, pf_src);
        } else {
            copy_strided_rows_temporal(s, d, rows, row_len, step, pf_src);
        }
    }
}

#[derive(Copy, Clone)]
struct BlitSpec<'a> {
    src_buf: SyncConstBuf<'a, u8>,
    dst_buf: DisjointImageMut<'a, u8>,
    stride: usize,
    src_x: usize,
    dst_x: usize,
    row_bytes: usize,
    src_y0: usize,
    dst_y0: usize,
    copy_h: usize,
    tier: arch::Tier,
    use_stream: bool,
}

impl BlitSpec<'_> {
    /// # Safety
    /// Caller must uphold [`copy_rect_rows`] invariants.
    #[inline(never)]
    unsafe fn dispatch(
        &self,
        x_off: usize,
        len: usize,
        r0: usize,
        rows: usize,
        rev: bool,
        disjoint: bool,
    ) {
        // SAFETY: Caller upholds disjoint-stripe and buffer bounds invariants.
        unsafe {
            copy_rect_rows(
                self.src_buf.as_ptr(),
                self.dst_buf.as_mut_ptr(),
                self.stride,
                self.src_x + x_off,
                self.dst_x + x_off,
                len,
                self.src_y0 + r0,
                self.dst_y0 + r0,
                rows,
                rev,
                disjoint,
                self.tier,
                self.use_stream,
            );
        }
    }
}

#[derive(Copy, Clone)]
struct DiagPlan {
    shift_y: usize,
    seam_bytes: usize,
    n_bands: usize,
    move_up: bool,
}

/// Unified non-generic parallel blit task descriptor so [`WorkerPool::execute`]
/// instantiates only one tiny trampoline closure per worker-state type.
enum BlitWork<'a> {
    DisjointBands(usize),
    HorizBands(usize),
    DiagSaveSeams(
        SyncConstBuf<'a, u8>,
        DisjointImageMut<'a, MaybeUninit<u8>>,
        DiagPlan,
    ),
    DiagReplayBands(SyncConstBuf<'a, u8>, DiagPlan),
    VertStripes(usize, bool, usize),
}

#[inline(always)]
fn claim_next(next: &AtomicUsize, limit: usize) -> Option<usize> {
    let idx = next.fetch_add(1, Ordering::Relaxed);
    (idx < limit).then_some(idx)
}

#[inline(always)]
fn band_bound(idx: usize, total: usize, n: usize) -> usize {
    let q = total / n;
    let r = total % n;
    idx * q + ((idx as u64 * r as u64) / n as u64) as usize
}

#[inline(never)]
fn run_blit_worker(spec: &BlitSpec<'_>, work: &BlitWork<'_>, next: &AtomicUsize) {
    let band_rows = |idx: usize, n: usize| {
        (
            band_bound(idx, spec.copy_h, n),
            band_bound(idx + 1, spec.copy_h, n),
        )
    };
    let copy_seam = |src: *const u8, ss: usize, dst: *mut u8, ds: usize, rows: usize| {
        for k in 0..rows {
            // SAFETY: Caller guarantees non-overlapping, in-bounds seam slices.
            unsafe { ptr::copy_nonoverlapping(src.add(k * ss), dst.add(k * ds), spec.row_bytes) };
        }
    };
    match *work {
        BlitWork::DisjointBands(n_bands) | BlitWork::HorizBands(n_bands) => {
            let is_horiz = matches!(work, BlitWork::HorizBands(_));
            while let Some(idx) = claim_next(next, n_bands) {
                let (r0, r1) = band_rows(idx, n_bands);
                if is_horiz {
                    for ry in r0..r1 {
                        let row_y = spec.dst_y0 + ry;
                        let rb = row_y * spec.stride;
                        // SAFETY: Disjoint rows; `ptr::copy` handles intra-row overlap.
                        unsafe {
                            ptr::copy(
                                spec.src_buf.add(rb + spec.src_x),
                                spec.dst_buf.row_ptr(row_y, spec.dst_x),
                                spec.row_bytes,
                            );
                        }
                    }
                } else {
                    // SAFETY: Disjoint `src`/`dst`, disjoint `[r0, r1)` bands.
                    unsafe { spec.dispatch(0, spec.row_bytes, r0, r1 - r0, false, true) };
                }
            }
        },
        BlitWork::DiagSaveSeams(src_ro, seam_w, plan) => {
            while let Some(s) = claim_next(next, plan.n_bands - 1) {
                let split_r = band_bound(s + 1, spec.copy_h, plan.n_bands);
                let sy0 = spec.src_y0
                    + if plan.move_up {
                        split_r - plan.shift_y
                    } else {
                        split_r
                    };
                // SAFETY: `buf` is read-only during Step A; disjoint seam output.
                let sptr = unsafe { src_ro.add(sy0 * spec.stride + spec.src_x) };
                // SAFETY: Each seam index `s < n_bands - 1` owns disjoint `[s * seam_bytes .. +seam_bytes)`.
                let dptr = unsafe { seam_w.row_ptr(0, s * plan.seam_bytes).cast::<u8>() };
                copy_seam(sptr, spec.stride, dptr, spec.row_bytes, plan.shift_y);
            }
        },
        BlitWork::DiagReplayBands(seam_r, plan) => {
            while let Some(b) = claim_next(next, plan.n_bands) {
                let (r0, r1) = band_rows(b, plan.n_bands);
                let (int_start, int_h, seam_slot, seam_dst_y0) = if plan.move_up {
                    let has_seam = b + 1 < plan.n_bands;
                    let end = if has_seam { r1 - plan.shift_y } else { r1 };
                    (r0, end - r0, has_seam.then_some(b), r1 - plan.shift_y)
                } else {
                    let start = if b > 0 { r0 + plan.shift_y } else { r0 };
                    (start, r1 - start, (b > 0).then(|| b - 1), r0)
                };
                // SAFETY: Band `b` owns writes to `[dst_y0 + r0, dst_y0 + r1)`.
                unsafe { spec.dispatch(0, spec.row_bytes, int_start, int_h, !plan.move_up, false) };
                if let Some(slot) = seam_slot {
                    // SAFETY: `seam_buf` is initialized and read-only; dst rows belong to band `b`.
                    let sptr = unsafe { seam_r.add(slot * plan.seam_bytes) };
                    // SAFETY: Band `b` owns destination rows `[dst_y0 + seam_dst_y0 .. +shift_y)`.
                    let dptr =
                        unsafe { spec.dst_buf.row_ptr(spec.dst_y0 + seam_dst_y0, spec.dst_x) };
                    copy_seam(sptr, spec.row_bytes, dptr, spec.stride, plan.shift_y);
                }
            }
        },
        BlitWork::VertStripes(n_stripes, move_up, first_row_addr) => {
            let end_addr = first_row_addr + spec.row_bytes;
            let align = |off: usize| {
                ((first_row_addr + off + 32) & !63).clamp(first_row_addr, end_addr) - first_row_addr
            };
            while let Some(idx) = claim_next(next, n_stripes) {
                let start = if idx == 0 {
                    0
                } else {
                    align(band_bound(idx, spec.row_bytes, n_stripes))
                };
                let end = if idx + 1 == n_stripes {
                    spec.row_bytes
                } else {
                    align(band_bound(idx + 1, spec.row_bytes, n_stripes))
                };
                if end > start {
                    // SAFETY: Disjoint 64 B-aligned stripes, `src_y0 != dst_y0`, overlap-safe order.
                    unsafe {
                        spec.dispatch(start, end - start, 0, spec.copy_h, !move_up, false);
                    }
                }
            }
        },
    }
}

/// Maximum scratch bytes reserved for parallel diagonal `CopyRect` seams
/// (`6 MiB` allows all 16 threads on 4K pans up to `dy = 24` without
/// reallocating or exceeding L3 capacity).
pub(super) const MAX_DIAG_SEAM_BYTES: usize = 6 * 1024 * 1024;

/// Applies a validated [`CopyRect`] in place using `pool`, `diag_seam_buf`,
/// `tier`, and optional non-temporal streaming stores via a single shared
/// non-generic worker body.
pub(super) fn apply_copy_rect_in_place_pool_with<S: Send + 'static>(
    buf: &mut [u8],
    stride: usize,
    cr: CopyRect,
    pool: &mut WorkerPool<S>,
    diag_seam_buf: &mut Vec<u8>,
    tier: arch::Tier,
    stream: bool,
) {
    let src_x = (cr.src_x as usize)
        .checked_mul(4)
        .expect("apply_copy_rect_in_place src_x overflow");
    let dst_x = (cr.dst_x as usize)
        .checked_mul(4)
        .expect("apply_copy_rect_in_place dst_x overflow");
    let row_bytes = (cr.w as usize)
        .checked_mul(4)
        .expect("apply_copy_rect_in_place row_bytes overflow");
    let (src_y0, dst_y0, copy_h) = (cr.src_y as usize, cr.dst_y as usize, cr.h as usize);
    assert!(
        src_x
            .checked_add(row_bytes)
            .is_some_and(|end| end <= stride)
            && dst_x
                .checked_add(row_bytes)
                .is_some_and(|end| end <= stride),
        "apply_copy_rect_in_place horizontal bounds exceed stride"
    );
    assert!(
        src_y0
            .max(dst_y0)
            .checked_add(copy_h)
            .and_then(|rows| rows.checked_mul(stride))
            .is_some_and(|end| end <= buf.len()),
        "apply_copy_rect_in_place vertical bounds exceed buffer"
    );
    if copy_h == 0 || row_bytes == 0 || (cr.src_x == cr.dst_x && cr.src_y == cr.dst_y) {
        return;
    }

    let copy_bytes = copy_h.saturating_mul(row_bytes);
    let n_threads = pool.parallelism();
    let disjoint = !cr.src_rect().overlaps(cr.dst_rect());
    let parallel_ok = n_threads > 1 && copy_bytes >= PARALLEL_SCROLL_MIN_BYTES && copy_h > 1;
    if !disjoint && src_y0 == dst_y0 && !parallel_ok {
        apply_copy_rect_in_place(buf, stride, cr);
        return;
    }

    let dst_buf = DisjointImageMut::from_slice(buf, stride);
    let src_buf = dst_buf.as_const_buf();
    let spec = BlitSpec {
        src_buf,
        dst_buf,
        stride,
        src_x,
        dst_x,
        row_bytes,
        src_y0,
        dst_y0,
        copy_h,
        tier,
        use_stream: stream && tier.stream_align() > 1,
    };
    let run = |pool: &mut WorkerPool<S>, n_tasks: usize, work: BlitWork<'_>| {
        let next = AtomicUsize::new(0);
        pool.execute(n_tasks, |_| run_blit_worker(&spec, &work, &next));
    };

    if disjoint && parallel_ok {
        let n_bands = n_threads.min(copy_h);
        run(pool, n_bands, BlitWork::DisjointBands(n_bands));
        return;
    }
    if src_y0 == dst_y0 {
        let n_bands = n_threads.min(copy_h);
        run(pool, n_bands, BlitWork::HorizBands(n_bands));
        return;
    }

    let move_up = dst_y0 < src_y0;
    if !disjoint && src_x != dst_x && parallel_ok {
        let shift_y = src_y0.abs_diff(dst_y0);
        let seam_bytes = shift_y.saturating_mul(row_bytes);
        let max_by_mem = MAX_DIAG_SEAM_BYTES
            .checked_div(seam_bytes)
            .map_or(1, |n| n + 1);
        let n_bands = n_threads
            .min(copy_h.checked_div(2 * shift_y).unwrap_or(1))
            .min(max_by_mem);
        if n_bands >= 2 {
            let plan = DiagPlan {
                shift_y,
                seam_bytes,
                n_bands,
                move_up,
            };
            let n_seams = n_bands - 1;
            let total_seam_bytes = n_seams * seam_bytes;
            diag_seam_buf.clear();
            diag_seam_buf.reserve(total_seam_bytes);
            run(
                pool,
                n_seams,
                BlitWork::DiagSaveSeams(
                    src_buf,
                    DisjointImageMut::from_uninit_slice(
                        &mut diag_seam_buf.spare_capacity_mut()[..total_seam_bytes],
                        1,
                    ),
                    plan,
                ),
            );
            // SAFETY: Step A initialized every byte in `0..total_seam_bytes` before joining.
            unsafe { diag_seam_buf.set_len(total_seam_bytes) };
            run(
                pool,
                n_bands,
                BlitWork::DiagReplayBands(SyncConstBuf::from_slice(diag_seam_buf), plan),
            );
            return;
        }
    }

    if !disjoint && src_x == dst_x && parallel_ok && row_bytes >= MIN_VERTICAL_STRIPE_BYTES * 2 {
        let n_stripes = n_threads.min(row_bytes / MIN_VERTICAL_STRIPE_BYTES).max(1);
        if n_stripes > 1 {
            let first = dst_buf.as_mut_ptr() as usize + src_y0.min(dst_y0) * stride + src_x;
            run(
                pool,
                n_stripes,
                BlitWork::VertStripes(n_stripes, move_up, first),
            );
            return;
        }
    }

    // SAFETY: Bounds asserted above, exclusive `buf`, and either `disjoint` or `src_y0 != dst_y0`.
    unsafe {
        spec.dispatch(
            0,
            spec.row_bytes,
            0,
            copy_h,
            !disjoint && !move_up,
            disjoint,
        )
    };
}

/// Region of a swapchain slot to synchronize from `src` to a disjoint `dst`.
#[derive(Debug, Copy, Clone)]
pub enum SlotCopyRegion<'a> {
    Full,
    Rects(&'a [TileRect]),
    CopyRects(&'a [CopyRect]),
}

#[inline(never)]
fn run_full_copy_worker(
    src: SyncConstBuf<'_, u8>,
    dst: DisjointImageMut<'_, u8>,
    byte_len: usize,
    n_bands: usize,
    tier: arch::Tier,
    use_stream: bool,
    next: &AtomicUsize,
) {
    while let Some(b) = claim_next(next, n_bands) {
        let start = if b == 0 {
            0
        } else {
            band_bound(b, byte_len, n_bands) & !63
        };
        let end = if b + 1 == n_bands {
            byte_len
        } else {
            band_bound(b + 1, byte_len, n_bands) & !63
        };
        if end > start {
            let len = end - start;
            // SAFETY: Disjoint `[start, end)` ranges within `src` and `dst`.
            unsafe {
                let s = src.add(start);
                let d = dst.row_ptr(0, start);
                if use_stream {
                    copy_strided_rows_stream(tier, s, d, 1, len, 0, false);
                } else {
                    ptr::copy_nonoverlapping(s, d, len);
                }
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_rects_copy_worker(
    src: SyncConstBuf<'_, u8>,
    dst: DisjointImageMut<'_, u8>,
    stride: usize,
    rects: &[TileRect],
    min_y: usize,
    span_h: usize,
    n_bands: usize,
    tier: arch::Tier,
    use_stream: bool,
    next: &AtomicUsize,
) {
    while let Some(b) = claim_next(next, n_bands) {
        let by0 = min_y + band_bound(b, span_h, n_bands);
        let by1 = min_y + band_bound(b + 1, span_h, n_bands);
        for &rect in rects {
            if rect.w == 0 || rect.h == 0 {
                continue;
            }
            let ry0 = (rect.y as usize).max(by0);
            let ry1 = (rect.y as usize + rect.h as usize).min(by1);
            if ry0 >= ry1 {
                continue;
            }
            let x_bytes = rect.x as usize * 4;
            let row_bytes = rect.w as usize * 4;
            // SAFETY: All rect bounds were asserted upfront, `src`/`dst` are
            // disjoint, and band `b` exclusively owns writes to rows `[by0, by1)`.
            unsafe {
                copy_rect_rows(
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    stride,
                    x_bytes,
                    x_bytes,
                    row_bytes,
                    ry0,
                    ry0,
                    ry1 - ry0,
                    false,
                    true,
                    tier,
                    use_stream,
                );
            }
        }
    }
}

/// Copies `region` directly from `src` into disjoint `dst` across `pool`,
/// returning total bytes copied.
#[allow(clippy::too_many_arguments)]
pub(super) fn copy_frame_region_pool_with<S: Send + 'static>(
    src: &[u8],
    dst: &mut [u8],
    byte_len: usize,
    stride: usize,
    region: SlotCopyRegion<'_>,
    pool: &mut WorkerPool<S>,
    tier: arch::Tier,
    allow_stream: bool,
) -> usize {
    let n_threads = pool.parallelism();
    let can_stream = allow_stream && tier.stream_align() > 1;
    match region {
        SlotCopyRegion::Full => {
            assert!(byte_len <= src.len() && byte_len <= dst.len());
            if byte_len == 0 {
                return 0;
            }
            let use_stream = can_stream && byte_len >= STREAM_SCROLL_MIN_BYTES;
            if n_threads <= 1 || byte_len < PARALLEL_SCROLL_MIN_BYTES {
                if use_stream {
                    // SAFETY: Bounds asserted above; `src` and `dst` are distinct slices.
                    unsafe {
                        copy_strided_rows_stream(
                            tier,
                            src.as_ptr(),
                            dst.as_mut_ptr(),
                            1,
                            byte_len,
                            0,
                            false,
                        );
                    }
                } else {
                    dst[..byte_len].copy_from_slice(&src[..byte_len]);
                }
            } else {
                let n_bands = (n_threads * 4).min(byte_len / (64 * 1024)).max(1);
                let src_p = SyncConstBuf::from_slice(src);
                let dst_p = DisjointImageMut::from_slice(dst, 1);
                let next = AtomicUsize::new(0);
                pool.execute(n_threads.min(n_bands), |_| {
                    run_full_copy_worker(src_p, dst_p, byte_len, n_bands, tier, use_stream, &next);
                });
            }
            byte_len
        },
        SlotCopyRegion::Rects(rects) => {
            let mut total_bytes = 0usize;
            let mut min_y = usize::MAX;
            let mut max_y = 0usize;
            for &rect in rects {
                if rect.w == 0 || rect.h == 0 {
                    continue;
                }
                let x_bytes = (rect.x as usize)
                    .checked_mul(4)
                    .expect("copy_frame_region x_bytes overflow");
                let row_bytes = (rect.w as usize)
                    .checked_mul(4)
                    .expect("copy_frame_region row_bytes overflow");
                let y0 = rect.y as usize;
                let h = rect.h as usize;
                assert!(
                    x_bytes
                        .checked_add(row_bytes)
                        .is_some_and(|end| end <= stride),
                    "copy_frame_region rect horizontal bounds exceed stride"
                );
                let y_end = y0
                    .checked_add(h)
                    .expect("copy_frame_region rect vertical overflow");
                assert!(
                    y_end
                        .checked_mul(stride)
                        .is_some_and(|end| end <= src.len() && end <= dst.len()),
                    "copy_frame_region rect vertical bounds exceed buffer"
                );
                total_bytes = total_bytes.saturating_add(h.saturating_mul(row_bytes));
                min_y = min_y.min(y0);
                max_y = max_y.max(y_end);
            }
            if total_bytes == 0 {
                return 0;
            }
            let use_stream = can_stream && total_bytes >= STREAM_SCROLL_MIN_BYTES;
            let span_h = max_y - min_y;
            if n_threads <= 1 || total_bytes < PARALLEL_SCROLL_MIN_BYTES || span_h <= 1 {
                for &rect in rects {
                    if rect.w == 0 || rect.h == 0 {
                        continue;
                    }
                    let x_bytes = rect.x as usize * 4;
                    let row_bytes = rect.w as usize * 4;
                    let y0 = rect.y as usize;
                    let h = rect.h as usize;
                    // SAFETY: Bounds asserted above; `src` and `dst` are disjoint slices.
                    unsafe {
                        copy_rect_rows(
                            src.as_ptr(),
                            dst.as_mut_ptr(),
                            stride,
                            x_bytes,
                            x_bytes,
                            row_bytes,
                            y0,
                            y0,
                            h,
                            false,
                            true,
                            tier,
                            use_stream,
                        );
                    }
                }
            } else {
                let n_bands = (n_threads * 4).min(span_h);
                let src_p = SyncConstBuf::from_slice(src);
                let dst_p = DisjointImageMut::from_slice(dst, stride);
                let next = AtomicUsize::new(0);
                pool.execute(n_threads.min(n_bands), |_| {
                    run_rects_copy_worker(
                        src_p, dst_p, stride, rects, min_y, span_h, n_bands, tier, use_stream,
                        &next,
                    );
                });
            }
            total_bytes
        },
        SlotCopyRegion::CopyRects(copy_rects) => {
            let mut total_bytes = 0usize;
            for &cr in copy_rects {
                let src_x = (cr.src_x as usize)
                    .checked_mul(4)
                    .expect("copy_frame_region src_x overflow");
                let dst_x = (cr.dst_x as usize)
                    .checked_mul(4)
                    .expect("copy_frame_region dst_x overflow");
                let row_bytes = (cr.w as usize)
                    .checked_mul(4)
                    .expect("copy_frame_region row_bytes overflow");
                let src_y0 = cr.src_y as usize;
                let dst_y0 = cr.dst_y as usize;
                let copy_h = cr.h as usize;
                assert!(
                    src_x
                        .checked_add(row_bytes)
                        .is_some_and(|end| end <= stride)
                        && dst_x
                            .checked_add(row_bytes)
                            .is_some_and(|end| end <= stride),
                    "copy_frame_region copy_rect horizontal bounds exceed stride"
                );
                assert!(
                    src_y0
                        .checked_add(copy_h)
                        .and_then(|rows| rows.checked_mul(stride))
                        .is_some_and(|end| end <= src.len())
                        && dst_y0
                            .checked_add(copy_h)
                            .and_then(|rows| rows.checked_mul(stride))
                            .is_some_and(|end| end <= dst.len()),
                    "copy_frame_region copy_rect vertical bounds exceed buffer"
                );
                total_bytes = total_bytes.saturating_add(copy_h.saturating_mul(row_bytes));
            }
            if total_bytes == 0 {
                return 0;
            }
            let use_stream = can_stream && total_bytes >= STREAM_SCROLL_MIN_BYTES;
            let src_buf = SyncConstBuf::from_slice(src);
            let dst_buf = DisjointImageMut::from_slice(dst, stride);
            for &cr in copy_rects {
                let src_x = cr.src_x as usize * 4;
                let dst_x = cr.dst_x as usize * 4;
                let row_bytes = cr.w as usize * 4;
                let src_y0 = cr.src_y as usize;
                let dst_y0 = cr.dst_y as usize;
                let copy_h = cr.h as usize;
                if copy_h == 0 || row_bytes == 0 {
                    continue;
                }
                let copy_bytes = copy_h.saturating_mul(row_bytes);
                let spec = BlitSpec {
                    src_buf,
                    dst_buf,
                    stride,
                    src_x,
                    dst_x,
                    row_bytes,
                    src_y0,
                    dst_y0,
                    copy_h,
                    tier,
                    use_stream,
                };
                if n_threads > 1 && copy_bytes >= PARALLEL_SCROLL_MIN_BYTES && copy_h > 1 {
                    let n_bands = (n_threads * 4).min(copy_h);
                    let work = BlitWork::DisjointBands(n_bands);
                    let next = AtomicUsize::new(0);
                    pool.execute(n_threads.min(n_bands), |_| {
                        run_blit_worker(&spec, &work, &next);
                    });
                } else {
                    // SAFETY: Bounds asserted above; `src` and `dst` are disjoint slices.
                    unsafe { spec.dispatch(0, row_bytes, 0, copy_h, false, true) };
                }
            }
            total_bytes
        },
    }
}

/// Copies `region` directly from `src` into disjoint `dst`, parallelizing
/// medium/large copies across `decompressor`'s worker pool with gated
/// non-temporal streaming stores.
#[cfg(feature = "decode")]
#[instrument(skip_all, level = "debug")]
pub fn copy_frame_region_parallel(
    src: &[u8],
    dst: &mut [u8],
    byte_len: usize,
    stride: usize,
    region: SlotCopyRegion<'_>,
    decompressor: &mut ShardingDecompressor,
) -> usize {
    copy_frame_region_pool_with(
        src,
        dst,
        byte_len,
        stride,
        region,
        &mut decompressor.pool,
        arch::Tier::detect(),
        true,
    )
}

#[inline]
fn should_stream_copy_rect(cr: CopyRect, n_threads: usize) -> bool {
    let (row_bytes, copy_h) = (cr.w as usize * 4, cr.h as usize);
    let copy_bytes = copy_h.saturating_mul(row_bytes);
    if copy_bytes < STREAM_SCROLL_MIN_BYTES {
        return false;
    }
    if !cr.src_rect().overlaps(cr.dst_rect()) {
        return true;
    }
    if cr.src_y == cr.dst_y {
        return false;
    }
    let shift_y = cr.dst_y.abs_diff(cr.src_y) as usize;
    let stripe_bytes = if cr.src_x != cr.dst_x
        || n_threads <= 1
        || copy_bytes < PARALLEL_SCROLL_MIN_BYTES
        || row_bytes < MIN_VERTICAL_STRIPE_BYTES * 2
    {
        row_bytes
    } else {
        row_bytes / n_threads.min(row_bytes / MIN_VERTICAL_STRIPE_BYTES).max(1)
    };
    shift_y.saturating_mul(stripe_bytes) >= STREAM_OVERLAP_MIN_REUSE_BYTES
}

#[inline(never)]
pub(super) fn apply_copy_rects_in_place_pool<S: Send + 'static>(
    buf: &mut [u8],
    stride: usize,
    copy_rects: &[CopyRect],
    pool: &mut WorkerPool<S>,
    diag_seam_buf: &mut Vec<u8>,
    tier: arch::Tier,
    allow_stream: bool,
) {
    let n_threads = pool.parallelism();
    for &cr in copy_rects {
        let stream = allow_stream && should_stream_copy_rect(cr, n_threads);
        apply_copy_rect_in_place_pool_with(buf, stride, cr, pool, diag_seam_buf, tier, stream);
    }
}

#[cfg(all(test, feature = "decode"))]
pub(super) fn apply_copy_rect_in_place_parallel_with(
    buf: &mut [u8],
    stride: usize,
    cr: CopyRect,
    decompressor: &mut ShardingDecompressor,
    tier: arch::Tier,
    use_stream: bool,
) {
    apply_copy_rect_in_place_pool_with(
        buf,
        stride,
        cr,
        &mut decompressor.pool,
        &mut decompressor.diag_seam_buf,
        tier,
        use_stream,
    );
}

/// Applies a single validated [`CopyRect`] in place using `decompressor`'s
/// worker pool and adaptive non-temporal streaming stores.
#[cfg(feature = "decode")]
pub fn apply_copy_rect_in_place_parallel(
    buf: &mut [u8],
    stride: usize,
    cr: CopyRect,
    decompressor: &mut ShardingDecompressor,
) {
    apply_copy_rects_in_place_parallel(buf, stride, &[cr], decompressor);
}

/// Applies validated pairwise-footprint-disjoint [`CopyRect`]s in place,
/// parallelizing large blits across `decompressor`'s worker pool with gated
/// non-temporal streaming stores on large `wl_shm` payloads.
#[cfg(feature = "decode")]
#[instrument(skip_all, level = "debug")]
pub fn apply_copy_rects_in_place_parallel(
    buf: &mut [u8],
    stride: usize,
    copy_rects: &[CopyRect],
    decompressor: &mut ShardingDecompressor,
) {
    apply_copy_rects_in_place_pool(
        buf,
        stride,
        copy_rects,
        &mut decompressor.pool,
        &mut decompressor.diag_seam_buf,
        arch::Tier::detect(),
        true,
    );
}

#[inline(always)]
fn prefetch_read_t0(ptr: *const Vec4u8) {
    super::prefetch::read_t0(ptr.cast::<u8>());
}

/// Fast 8-pixel (`32 B`) non-uniform word hash under `mask64`, returning `None`
/// when all 8 pixels are identical.
///
/// # Safety
/// Caller must ensure at least 8 `Vec4u8` pixels are readable at `ptr`.
#[inline(always)]
unsafe fn hash_8px_ptr(ptr: *const Vec4u8, mask64: u64) -> Option<u64> {
    // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4; caller guarantees 32 readable bytes.
    let load2 = |off: usize| unsafe {
        u64::from_le_bytes(ptr.add(off).cast::<[u8; 8]>().read_unaligned()) & mask64
    };
    let (a, b, c, d) = (load2(0), load2(2), load2(4), load2(6));
    let p0 = u64::from(a as u32);
    let rep = p0 | (p0 << 32);
    if ((a ^ rep) | (b ^ rep) | (c ^ rep) | (d ^ rep)) == 0 {
        return None;
    }
    let h0 = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0x517c_c1b7_2722_0a95);
    let h1 = c.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ d.wrapping_mul(0x94D0_49BB_1331_11EB);
    let h = h0 ^ h1.rotate_left(29);
    Some(h ^ (h >> 32))
}

/// Compact 4-byte-per-slot L1d-resident open-addressed hash table backed by a
/// caller-owned power-of-two slice (zero `const N` monomorphization):
/// low 16 bits = payload (`0xFFFF` = empty, `0xFFFE` = duplicate), high 16 bits = tag.
const SLOT_EMPTY: u32 = 0xFFFF;
const SLOT_DUP: u32 = 0xFFFE;

struct SlotTable<'a> {
    slots: &'a mut [u32],
    mask: usize,
    unique_count: usize,
}

impl<'a> SlotTable<'a> {
    #[inline(always)]
    fn new(slots: &'a mut [u32]) -> Self {
        assert!(slots.len().is_power_of_two());
        slots.fill(SLOT_EMPTY);
        let mask = slots.len() - 1;
        Self {
            slots,
            mask,
            unique_count: 0,
        }
    }

    #[inline]
    fn insert(&mut self, hash: u64, val: u16) {
        assert!(u32::from(val) < SLOT_DUP);
        let tag_hi = ((hash >> 32) as u32) & 0xFFFF_0000;
        let mut idx = (hash as usize) & self.mask;
        for _ in 0..32 {
            // SAFETY: `self.mask == self.slots.len() - 1` with power-of-two length,
            // asserted in `SlotTable::new`, so `idx < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            let s = *slot;
            let cur_val = s & 0xFFFF;
            if cur_val == SLOT_EMPTY {
                *slot = tag_hi | u32::from(val);
                self.unique_count += 1;
                return;
            }
            if (s & 0xFFFF_0000) == tag_hi {
                if cur_val != SLOT_DUP {
                    *slot = tag_hi | SLOT_DUP;
                    self.unique_count -= 1;
                }
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn lookup_status(&self, hash: u64) -> Option<Option<u16>> {
        let tag_hi = ((hash >> 32) as u32) & 0xFFFF_0000;
        let mut idx = (hash as usize) & self.mask;
        for _ in 0..32 {
            // SAFETY: `self.mask == self.slots.len() - 1` with power-of-two length,
            // asserted in `SlotTable::new`, so `idx < self.slots.len()`.
            let s = unsafe { *self.slots.get_unchecked(idx) };
            let cur_val = s & 0xFFFF;
            if cur_val == SLOT_EMPTY {
                return None;
            }
            if (s & 0xFFFF_0000) == tag_hi {
                return Some((cur_val != SLOT_DUP).then_some(cur_val as u16));
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }

    #[inline(always)]
    fn lookup_unique(&self, hash: u64) -> Option<u16> {
        self.lookup_status(hash).flatten()
    }
}

/// Unified 1D/2D `(dx, dy)` candidate vote table shared by Stages 1, 2, and 3.
#[derive(Copy, Clone, Default)]
struct DeltaVote {
    dx: i32,
    dy: i32,
    seed_x: u32,
    seed_y: u32,
    votes: u16,
}

struct DeltaVotes {
    entries: [DeltaVote; 32],
    len: usize,
}

impl DeltaVotes {
    #[inline]
    fn new() -> Self {
        Self {
            entries: [DeltaVote::default(); 32],
            len: 0,
        }
    }

    #[inline]
    fn record(&mut self, dx: i32, dy: i32, seed_x: u32, seed_y: u32) {
        for e in &mut self.entries[..self.len] {
            if e.dx == dx && e.dy == dy {
                e.votes = e.votes.saturating_add(1);
                if (seed_y, seed_x) < (e.seed_y, e.seed_x) {
                    e.seed_x = seed_x;
                    e.seed_y = seed_y;
                }
                return;
            }
        }
        let item = DeltaVote {
            dx,
            dy,
            seed_x,
            seed_y,
            votes: 1,
        };
        if self.len < self.entries.len() {
            self.entries[self.len] = item;
            self.len += 1;
        } else {
            let min_idx = (0..self.entries.len())
                .min_by_key(|&i| self.entries[i].votes)
                .unwrap_or(0);
            if self.entries[min_idx].votes <= 1 {
                self.entries[min_idx] = item;
            } else {
                for e in &mut self.entries {
                    e.votes = e.votes.saturating_sub(1);
                }
            }
        }
    }

    #[inline(never)]
    fn top_two(&self, min_votes: u16) -> ([DeltaVote; 2], usize) {
        let mut best = [DeltaVote::default(); 2];
        let mut n = 0usize;
        for &e in &self.entries[..self.len] {
            if e.votes < min_votes {
                continue;
            }
            if e.votes > best[0].votes {
                best[1] = best[0];
                best[0] = e;
                n = (n + 1).min(2);
            } else if e.votes > best[1].votes {
                best[1] = e;
                n = 2;
            }
        }
        (best, n)
    }
}

fn kadane_best_range(scores: &[i32]) -> Option<(usize, usize)> {
    let (mut best_sum, mut best_start, mut best_end) = (0i32, 0usize, 0usize);
    let (mut cur_sum, mut cur_start) = (0i32, 0usize);
    for (i, &score) in scores.iter().enumerate() {
        if cur_sum <= 0 {
            cur_sum = score;
            cur_start = i;
        } else {
            cur_sum += score;
        }
        if cur_sum > best_sum {
            best_sum = cur_sum;
            best_start = cur_start;
            best_end = i + 1;
        }
    }
    (best_sum > 0).then_some((best_start, best_end))
}

#[inline(always)]
fn walk_span_edge(
    init: usize,
    offset: usize,
    max_gap: usize,
    positions: impl Iterator<Item = usize>,
    classify: &impl Fn(usize) -> (bool, bool),
) -> usize {
    let (mut best, mut gap) = (init, 0usize);
    for pos in positions {
        let (bad, clean) = classify(pos);
        if bad {
            break;
        }
        if clean {
            best = pos + offset;
            gap = 0;
        } else {
            gap += 1;
            if gap >= max_gap {
                break;
            }
        }
    }
    best
}

/// Refines a coarse Kadane span `[start, end)` to 1-pixel accuracy within
/// `[valid_start, valid_end)`, trimming bad edges up to `trim_step` and
/// expanding across up to `max_gap` neutral positions.
#[inline(always)]
fn refine_span_edges(
    mut start: usize,
    mut end: usize,
    valid_start: usize,
    valid_end: usize,
    trim_step: usize,
    max_gap: usize,
    classify: impl Fn(usize) -> (bool, bool),
) -> (usize, usize) {
    if start >= end {
        return (start, end);
    }
    if classify(start).0 {
        let lim = (start + trim_step).min(end);
        while start < lim && classify(start).0 {
            start += 1;
        }
    } else {
        start = walk_span_edge(start, 0, max_gap, (valid_start..start).rev(), &classify);
    }
    if end > start {
        if classify(end - 1).0 {
            let lim = end.saturating_sub(trim_step).max(start);
            while end > lim && classify(end - 1).0 {
                end -= 1;
            }
        } else {
            end = walk_span_edge(end, 1, max_gap, end..valid_end, &classify);
        }
    }
    (start, end)
}

/// Returns the number of horizontal Tier-0 probe strips across a frame of
/// `width` pixels.
///
/// # Safety-usable invariant
/// For every `si < strip_count(width)`,
/// `STRIP_START_X + si * strip_step_x(width) + STRIP_W <= width`.
#[inline(always)]
pub(crate) fn strip_count(width: usize) -> usize {
    if width < MIN_NARROW_COPY_DIM as usize {
        0
    } else {
        let step = strip_step_x(width);
        (((width - STRIP_START_X - STRIP_W) / step) + 1).min(MAX_STRIPS)
    }
}

/// Returns `true` when `fp` already covers `>= 65%` of the band so no second
/// large pane can remain and further detection stages can exit early.
#[inline(always)]
fn is_dominant_footprint(fp: TileRect, width: usize, band_h: usize) -> bool {
    u64::from(fp.w) * u64::from(fp.h) * 100 >= (width as u64 * band_h as u64) * 65
}

#[inline(always)]
fn scratch_slice<'a, T: Copy>(
    stack: &'a mut [T],
    heap: &'a mut Vec<T>,
    len: usize,
    fill: T,
) -> &'a mut [T] {
    if len <= stack.len() {
        &mut stack[..len]
    } else {
        heap.resize(len, fill);
        heap.as_mut_slice()
    }
}

/// Evaluates an `N x N` 2D verification grid over `cr` under per-channel RGB
/// tolerance `TOL`, returning
/// `(n_match, n_changed, n_strict_win, n_regression, has_two_colors)`.
#[inline(never)]
fn eval_verify_grid<const TOL: u8, const N: usize>(
    view: FrameView<'_>,
    cr: CopyRect,
) -> (usize, usize, usize, usize, bool) {
    const {
        assert!(N > 0 && N.is_power_of_two());
    }
    let has_alpha = view.has_alpha();
    let (mut matched, mut ch, mut win, mut reg) = (0, 0, 0, 0);
    let (mut first, mut two) = (None, false);
    let (cw, ch_h) = (cr.w as usize, cr.h as usize);
    for gy in 0..N {
        let dy_off = ((gy * 2 + 1) * ch_h) / (N * 2);
        let (dst_y, src_y) = (cr.dst_y as usize + dy_off, cr.src_y as usize + dy_off);
        let prow_s = view.prev_row(src_y);
        let prow_d = view.prev_row(dst_y);
        for gx in 0..N {
            let dx_off = ((gx * 2 + 1) * cw) / (N * 2);
            let (dst_x, src_x) = (cr.dst_x as usize + dx_off, cr.src_x as usize + dx_off);
            let c = view.curr_px(dst_y, dst_x);
            let ps = view.key(prow_s[src_x]);
            let p0 = view.key(prow_d[dst_x]);
            let is_ch = !px_eq_tol::<TOL>(c, p0, has_alpha);
            ch += usize::from(is_ch);
            if px_eq_tol::<TOL>(c, ps, has_alpha) {
                matched += 1;
                two |= *first.get_or_insert(c) != c;
                win += usize::from(is_ch);
            } else if !is_ch {
                reg += 1;
            }
        }
    }
    (matched, ch, win, reg, two)
}

/// Evaluates a 16x16 2D verification grid over `cr`, returning `Some(n_match)`
/// when profitability and match thresholds pass.
#[inline]
fn score_copy_rect_16x16<const TOL: u8>(
    view: FrameView<'_>,
    cr: CopyRect,
    min_match_pct: usize,
    min_changed_match_pct: usize,
) -> Option<usize> {
    let (n_match, n_changed, n_strict_win, n_regression, has_two_colors) =
        eval_verify_grid::<TOL, 16>(view, cr);
    let min_win = if TOL == 0 { 2 } else { 16 };
    (n_match * 100 >= 256 * min_match_pct
        && has_two_colors
        && n_strict_win >= min_win
        && n_strict_win > n_regression * 2
        && n_strict_win * 100 >= n_changed * min_changed_match_pct)
        .then_some(n_match)
}

/// Fast sub-microsecond verification of a remembered [`CopyRect`]: 4x4 pre-check
/// (`~50 ns`) followed by strict 16x16 scoring (`>= 80%` match, `>= 85%`
/// changed-pixel match for `TOL == 0`; `>= 85% / >= 85%` for tolerant `TOL > 0`).
#[inline]
fn score_remembered_copy_rect<const TOL: u8>(view: FrameView<'_>, cr: CopyRect) -> Option<usize> {
    let (match4, changed4, win4, _, _) = eval_verify_grid::<TOL, 4>(view, cr);
    if match4 < 13 || (changed4 > 0 && win4 * 4 < changed4 * 3) {
        return None;
    }
    let min_match = if TOL == 0 { 80 } else { 85 };
    score_copy_rect_16x16::<TOL>(view, cr, min_match, 85)
}

/// Wide spatial confirmation around `(xc, yc)` within `[0, width) x [band_y0, band_y1)`,
/// rejecting stray local matches and sub-threshold (`<= 128x128`) blocks in ~20 ns.
#[inline(never)]
fn wide_confirm_2d(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    xc: usize,
    yc: usize,
    xp: usize,
    yp: usize,
) -> bool {
    let width = view.width();
    let mut local_changed = false;
    for k in 0..4usize.min(width - xc).min(width - xp) {
        let c = view.curr_px(yc, xc + k);
        if c != view.prev_px(yp, xp + k) {
            return false;
        }
        local_changed |= c != view.prev_px(yc, xc + k);
    }
    let (y0_i, y1_i, w_i) = (band_y0 as isize, band_y1 as isize, width as isize);
    let in_band = |ox: isize, oy: isize, mx: isize| {
        let (cx, cy, px, py) = (
            xc as isize + ox,
            yc as isize + oy,
            xp as isize + ox,
            yp as isize + oy,
        );
        let ok = |x: isize, y: isize| x >= 0 && x + mx < w_i && y >= y0_i && y < y1_i;
        (ok(cx, cy) && ok(px, py)).then_some((cx as usize, cy as usize, px as usize, py as usize))
    };
    // At least one axial `±128` px neighbor pair must match (since `w * h >= 256^2`).
    if ![(-128, 0), (128, 0), (0, -128), (0, 128)]
        .into_iter()
        .any(|(ox, oy)| {
            in_band(ox, oy, 4).is_some_and(|(cx, cy, px, py)| {
                view.curr_px(cy, cx) == view.prev_px(py, px)
                    && view.curr_px(cy, cx + 4) == view.prev_px(py, px + 4)
            })
        })
    {
        return false;
    }

    let (mut tested, mut matched, mut changed) = (0usize, 0usize, usize::from(local_changed));
    for (ox, oy) in [
        (-24, 0),
        (24, 0),
        (0, -24),
        (0, 24),
        (-64, -48),
        (64, 48),
        (-48, 64),
        (48, -64),
    ] {
        if let Some((cx, cy, px, py)) = in_band(ox, oy, 0) {
            tested += 1;
            let c = view.curr_px(cy, cx);
            if c == view.prev_px(py, px) {
                matched += 1;
                changed += usize::from(c != view.prev_px(cy, cx));
            }
        }
    }
    tested >= 4 && matched * 4 >= tested * 3 && changed >= 1
}

#[inline(always)]
fn shift_score(moved: usize, bad: usize, total: usize, bad_mul: usize) -> i32 {
    if bad.saturating_mul(bad_mul) > total {
        -5
    } else if moved > 0 {
        3
    } else {
        0
    }
}

/// Expands a seed index outward across non-negative scores (allowing small
/// neutral gaps), falling back to Kadane when the local seed span is too short.
fn expand_seed_scores(scores: &[i32], seed_i: usize, min_steps: usize) -> Option<(usize, usize)> {
    if seed_i >= scores.len() || scores[seed_i] < 0 {
        return kadane_best_range(scores);
    }
    let walk = |mut i: usize, step: isize, lim: usize| {
        let mut gap = 0usize;
        while i != lim {
            let next = (i as isize + step) as usize;
            let s = scores[if step < 0 { next } else { i }];
            if s < 0 {
                break;
            }
            gap = if s > 0 { 0 } else { gap + 1 };
            if gap > 6 {
                break;
            }
            i = next;
        }
        i
    };
    let (l, r) = (walk(seed_i, -1, 0), walk(seed_i + 1, 1, scores.len()));
    if r - l < min_steps {
        kadane_best_range(scores).or(Some((l, r)))
    } else {
        Some((l, r))
    }
}

/// Unified 1D/2D extent expansion, 1-pixel edge refinement, footprint-exclusion
/// enforcement, and 16x16 verification for arbitrary `(dx, dy) != (0, 0)`
/// within `[0, view.width()) x [band_y0, band_y1)`.
#[inline(never)]
fn expand_and_verify_copy_rect<const TOL: u8>(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    seed_dst_x: usize,
    seed_dst_y: usize,
    dx: i32,
    dy: i32,
    excluded: &ExcludedRects,
    precomputed_seed_y: Option<(usize, usize)>,
) -> Option<CopyRect> {
    if dx == 0 && dy == 0 {
        return None;
    }
    let width = view.width();
    let (sx_abs, sy_abs) = (dx.unsigned_abs() as usize, dy.unsigned_abs() as usize);
    if sx_abs >= width || sy_abs >= band_y1 - band_y0 {
        return None;
    }
    let (valid_x0, valid_x1) = if dx < 0 {
        (0, width - sx_abs)
    } else {
        (sx_abs, width)
    };
    let (valid_y0, valid_y1) = if dy < 0 {
        (band_y0, band_y1 - sy_abs)
    } else {
        (band_y0 + sy_abs, band_y1)
    };
    let (valid_w, valid_h) = (valid_x1 - valid_x0, valid_y1 - valid_y0);
    if valid_w < MIN_COPY_EXTENT as usize || valid_h < MIN_COPY_EXTENT as usize {
        return None;
    }

    let has_excl = !excluded.is_empty();
    let y_step = if valid_h < 256 { 5 } else { 13 };
    let (n_y, n_blocks) = (valid_h.div_ceil(y_step), valid_w.div_ceil(X_BLOCK_W));
    let mut stack_scores = [0i32; STACK_SCORE_CAP];
    let mut heap_scores = Vec::new();

    // Step 2a: coarse vertical seed range `[seed_y0, seed_y1)`.
    let (seed_y0, seed_y1) = if let Some(pair) = precomputed_seed_y {
        pair
    } else {
        let y_scores = scratch_slice(&mut stack_scores, &mut heap_scores, n_y, 0);
        let probe_x = seed_dst_x.clamp(valid_x0, valid_x1 - 1);
        let probe_w = (valid_x1 - probe_x).min(8);
        let probe_xs: [usize; 8] = std::array::from_fn(|k| probe_x + k);
        let probe_xs = &probe_xs[..probe_w];
        for (i, slot) in y_scores.iter_mut().enumerate() {
            *slot = view
                .score_row_xs::<TOL>(valid_y0 + i * y_step, probe_xs, dx, dy, excluded, has_excl)
                .0;
        }
        let seed_i = seed_dst_y.saturating_sub(valid_y0) / y_step;
        let (sy0, sy1) = expand_seed_scores(
            y_scores,
            seed_i,
            (MIN_COPY_EXTENT as usize / (2 * y_step)).max(2),
        )?;
        (
            valid_y0 + sy0 * y_step,
            (valid_y0 + sy1 * y_step).min(valid_y1),
        )
    };
    if seed_y1.saturating_sub(seed_y0) < MIN_COPY_EXTENT as usize / 2 {
        return None;
    }

    // Step 2b: horizontal extent over up to 17 evenly spaced rows in `[seed_y0, seed_y1)`.
    const MAX_X_ROWS: usize = 17;
    const MAX_EDGE_GAP: usize = 48;
    let fill_even = |start: usize, span: usize, out: &mut [usize]| {
        let n = out.len();
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = start + ((i * 2 + 1) * span) / (n * 2);
        }
    };
    let n_rows = (seed_y1 - seed_y0).min(MAX_X_ROWS);
    let mut sample_rows = [0usize; MAX_X_ROWS];
    fill_even(seed_y0, seed_y1 - seed_y0, &mut sample_rows[..n_rows]);
    let sample_rows = &sample_rows[..n_rows];

    let mut stack_mb = [(0u16, 0u16); STACK_SCORE_CAP];
    let mut heap_mb = Vec::new();
    let b_mb = scratch_slice(&mut stack_mb, &mut heap_mb, n_blocks, (0, 0));
    for &dst_y in sample_rows {
        let src_y = (dst_y as isize - dy as isize) as usize;
        let prow_s = view.prev_row(src_y);
        let prow_d = view.prev_row(dst_y);
        for (bx, mb) in b_mb.iter_mut().enumerate() {
            if mb.1 == u16::MAX {
                continue;
            }
            let bx_start = valid_x0 + bx * X_BLOCK_W;
            let bw = (valid_x1 - bx_start).min(X_BLOCK_W);
            let (mut m, mut b, mut excl) = (0usize, 0usize, false);
            for dst_x in [bx_start + bw / 4, bx_start + (3 * bw) / 4] {
                let src_x = (dst_x as isize - dx as isize) as usize;
                if excluded.contains_pair(has_excl, dst_x, dst_y, src_x, src_y) {
                    excl = true;
                    break;
                }
                view.tally_row_px::<TOL>(dst_y, prow_s, prow_d, dst_x, src_x, &mut m, &mut b);
            }
            if excl {
                mb.1 = u16::MAX;
            } else {
                mb.0 += m as u16;
                mb.1 += b as u16;
            }
        }
    }
    let block_scores = scratch_slice(&mut stack_scores, &mut heap_scores, n_blocks, 0);
    for (score, &(m, b)) in block_scores.iter_mut().zip(b_mb.iter()) {
        *score = if b == u16::MAX {
            -5
        } else {
            shift_score(m as usize, b as usize, n_rows * 2, 5)
        };
    }

    let (bx0, bx1) = kadane_best_range(block_scores)?;
    let (mut dst_x0, mut dst_x1) = refine_span_edges(
        valid_x0 + bx0 * X_BLOCK_W,
        (valid_x0 + bx1 * X_BLOCK_W).min(valid_x1),
        valid_x0,
        valid_x1,
        X_BLOCK_W,
        MAX_EDGE_GAP,
        |dst_x| {
            let src_x = (dst_x as isize - dx as isize) as usize;
            let (mut m, mut b) = (0usize, 0usize);
            for &dst_y in sample_rows {
                let src_y = (dst_y as isize - dy as isize) as usize;
                if excluded.contains_pair(has_excl, dst_x, dst_y, src_x, src_y) {
                    return (true, false);
                }
                let prow_s = view.prev_row(src_y);
                let prow_d = view.prev_row(dst_y);
                view.tally_row_px::<TOL>(dst_y, prow_s, prow_d, dst_x, src_x, &mut m, &mut b);
            }
            (b * 4 > n_rows, m > 0 && b * 8 <= n_rows)
        },
    );
    if TOL > 0 && dst_x1 > dst_x0 {
        // Under tolerant dither suppression, flat background margins still carry
        // `±1..2` LSB noise even though `moved == 0`. Extend outward across
        // strictly zero-mismatch columns so those margins stay inside `tol_rects`
        // instead of emitting uncompressed noise tiles. Scan in 64-px row-major
        // chunks (`sample_rows` outer, contiguous horizontal span inner) so flat
        // 4K margins stream L1d-hot instead of striding 16 pages per pixel.
        const CHUNK: usize = 64;
        let has_alpha = view.has_alpha();
        let mut curr_chunk = [Vec4u8(0, 0, 0, 0); CHUNK];

        while dst_x0 > valid_x0 {
            let cx0 = dst_x0.saturating_sub(CHUNK).max(valid_x0);
            let mut max_fail: Option<usize> = None;
            for &dst_y in sample_rows {
                let src_y = (dst_y as isize - dy as isize) as usize;
                let prow_s = view.prev_row(src_y);
                let stop_x = max_fail.map_or(cx0, |f| f + 1);
                if stop_x >= dst_x0 {
                    break;
                }
                let span_len = dst_x0 - stop_x;
                view.curr
                    .sub_row(dst_y, stop_x, span_len)
                    .copy_to_nonoverlapping(&mut curr_chunk[..span_len]);
                for (i, &cpx) in curr_chunk[..span_len].iter().enumerate().rev() {
                    let dst_x = stop_x + i;
                    let src_x = (dst_x as isize - dx as isize) as usize;
                    if excluded.contains_pair(has_excl, dst_x, dst_y, src_x, src_y)
                        || !px_eq_tol::<TOL>(view.key(cpx), view.key(prow_s[src_x]), has_alpha)
                    {
                        max_fail = Some(dst_x);
                        break;
                    }
                }
            }
            if let Some(f) = max_fail {
                dst_x0 = f + 1;
                break;
            }
            dst_x0 = cx0;
        }

        while dst_x1 < valid_x1 {
            let cx1 = (dst_x1 + CHUNK).min(valid_x1);
            let mut min_fail: Option<usize> = None;
            for &dst_y in sample_rows {
                let src_y = (dst_y as isize - dy as isize) as usize;
                let prow_s = view.prev_row(src_y);
                let limit_x = min_fail.unwrap_or(cx1);
                if dst_x1 >= limit_x {
                    break;
                }
                let span_len = limit_x - dst_x1;
                view.curr
                    .sub_row(dst_y, dst_x1, span_len)
                    .copy_to_nonoverlapping(&mut curr_chunk[..span_len]);
                for (i, &cpx) in curr_chunk[..span_len].iter().enumerate() {
                    let dst_x = dst_x1 + i;
                    let src_x = (dst_x as isize - dx as isize) as usize;
                    if excluded.contains_pair(has_excl, dst_x, dst_y, src_x, src_y)
                        || !px_eq_tol::<TOL>(view.key(cpx), view.key(prow_s[src_x]), has_alpha)
                    {
                        min_fail = Some(dst_x);
                        break;
                    }
                }
            }
            if let Some(f) = min_fail {
                dst_x1 = f;
                break;
            }
            dst_x1 = cx1;
        }
    }
    if dst_x1 <= dst_x0 || (dst_x1 - dst_x0) < MIN_COPY_EXTENT as usize {
        return None;
    }

    // Step 2c: vertical extent across 8 columns inside `[dst_x0, dst_x1)`.
    const Y_COLS: usize = 8;
    let mut sample_cols = [0usize; Y_COLS];
    fill_even(dst_x0, dst_x1 - dst_x0, &mut sample_cols);
    let y_scores = scratch_slice(&mut stack_scores, &mut heap_scores, n_y, 0);
    for (i, slot) in y_scores.iter_mut().enumerate() {
        *slot = view
            .score_row_xs::<TOL>(
                valid_y0 + i * y_step,
                &sample_cols,
                dx,
                dy,
                excluded,
                has_excl,
            )
            .0;
    }
    let (yi0, yi1) = kadane_best_range(y_scores)?;
    let (mut dst_y0, mut dst_y1) = refine_span_edges(
        valid_y0 + yi0 * y_step,
        (valid_y0 + yi1 * y_step).min(valid_y1),
        valid_y0,
        valid_y1,
        y_step,
        MAX_EDGE_GAP,
        |cy| {
            let (s, strong) =
                view.score_row_xs::<TOL>(cy, &sample_cols, dx, dy, excluded, has_excl);
            (s < 0, strong)
        },
    );
    if TOL > 0 && dst_y1 > dst_y0 {
        let mut ext_cols = [0usize; 16];
        fill_even(dst_x0, dst_x1 - dst_x0, &mut ext_cols);
        let row_clean = |dst_y: usize| {
            let src_y = (dst_y as isize - dy as isize) as usize;
            let prow_s = view.prev_row(src_y);
            let prow_d = view.prev_row(dst_y);
            let (mut m, mut b) = (0usize, 0usize);
            for &dst_x in &ext_cols {
                let src_x = (dst_x as isize - dx as isize) as usize;
                if excluded.contains_pair(has_excl, dst_x, dst_y, src_x, src_y) {
                    return false;
                }
                view.tally_row_px::<TOL>(dst_y, prow_s, prow_d, dst_x, src_x, &mut m, &mut b);
                if b > 0 {
                    return false;
                }
            }
            true
        };
        while dst_y0 > valid_y0 && row_clean(dst_y0 - 1) {
            dst_y0 -= 1;
        }
        while dst_y1 < valid_y1 && row_clean(dst_y1) {
            dst_y1 += 1;
        }
    }
    if dst_y1 <= dst_y0 {
        return None;
    }

    let (cw, ch) = (dst_x1 - dst_x0, dst_y1 - dst_y0);
    let (fp_w, fp_h) = (cw + sx_abs, ch + sy_abs);
    if cw < MIN_COPY_EXTENT as usize
        || ch < MIN_COPY_EXTENT as usize
        || (cw as u64 * ch as u64) < MIN_COPY_AREA
        || fp_w < MIN_NARROW_COPY_DIM as usize
        || fp_h < MIN_NARROW_COPY_DIM as usize
        || fp_w.max(fp_h) < MIN_LONG_COPY_DIM as usize
    {
        return None;
    }
    let cr = CopyRect {
        src_x: (dst_x0 as isize - dx as isize) as u32,
        src_y: (dst_y0 as isize - dy as isize) as u32,
        dst_x: dst_x0 as u32,
        dst_y: dst_y0 as u32,
        w: cw as u32,
        h: ch as u32,
    };
    if excluded.overlaps(cr.footprint()) {
        return None;
    }
    let (min_m, min_ch) = if TOL == 0 { (75, 70) } else { (85, 85) };
    score_copy_rect_16x16::<TOL>(view, cr, min_m, min_ch).map(|_| cr)
}

/// Expands up to two top-voted `(dx, dy)` candidates (with optional wide
/// confirmation) and returns the largest verified [`CopyRect`].
#[inline(never)]
fn expand_best_votes(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    cands: &[DeltaVote],
    require_confirm: bool,
    excluded: &ExcludedRects,
) -> Option<CopyRect> {
    let mut best: Option<CopyRect> = None;
    for c in cands {
        let (sx, sy) = (c.seed_x as usize, c.seed_y as usize);
        if require_confirm {
            let (px, py) = (sx as isize - c.dx as isize, sy as isize - c.dy as isize);
            if px < 0
                || (px as usize) >= view.width()
                || py < band_y0 as isize
                || (py as usize) >= band_y1
                || !wide_confirm_2d(view, band_y0, band_y1, sx, sy, px as usize, py as usize)
            {
                continue;
            }
        }
        if let Some(cr) = expand_and_verify_copy_rect::<0>(
            view, band_y0, band_y1, sx, sy, c.dx, c.dy, excluded, None,
        ) && best.is_none_or(|b| cr.area() > b.area())
        {
            best = Some(cr);
        }
    }
    best
}

#[inline]
fn count_remaining_nu(grid: &Tier0Grid, excluded: &ExcludedRects) -> usize {
    let mut count = 0usize;
    grid.for_each_active(true, excluded, |_, _, _, _| count += 1);
    count
}

fn pick_two_strips(
    s_rows: &[u16; MAX_STRIPS],
    s_nu: &[u16; MAX_STRIPS],
    n_strips: usize,
    min_rows: u16,
    require_nu: bool,
) -> Option<(usize, Option<usize>)> {
    let best = |pred: &dyn Fn(usize) -> bool| -> Option<usize> {
        (0..n_strips)
            .filter(|&si| s_rows[si] >= min_rows && (!require_nu || s_nu[si] > 0) && pred(si))
            .max_by_key(|&si| (s_nu[si], s_rows[si]))
    };
    let first = best(&|_| true)?;
    let far_gap = (n_strips / 2).max(2);
    let second = best(&|si| si.abs_diff(first) >= far_gap)
        .or_else(|| best(&|si| si.abs_diff(first) >= 2))
        .or_else(|| best(&|si| si != first));
    Some((first, second))
}

/// SIMD coarse vertical seed on strip `seed_sx` for Stage 1 round 0.
#[inline(always)]
fn simd_vertical_seed<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    seed_sx: usize,
    dy: i32,
) -> Option<(usize, usize)> {
    let (shift, band_h) = (dy.unsigned_abs() as usize, band_y1 - band_y0);
    if shift == 0 || shift >= band_h || band_h - shift < MIN_COPY_EXTENT as usize {
        return None;
    }
    let (valid_y0, valid_y1) = if dy < 0 {
        (band_y0, band_y1 - shift)
    } else {
        (band_y0 + shift, band_y1)
    };
    let valid_h = valid_y1 - valid_y0;
    let y_step = if valid_h < 256 { 5 } else { 13 };
    let mut stack_scores = [0i32; STACK_SCORE_CAP];
    let mut heap_scores = Vec::new();
    let scores = scratch_slice(
        &mut stack_scores,
        &mut heap_scores,
        valid_h.div_ceil(y_step),
        0,
    );
    for (i, slot) in scores.iter_mut().enumerate() {
        let dst_y = valid_y0 + i * y_step;
        let src_y = (dst_y as isize - dy as isize) as usize;
        let curr_strip = view.curr.strip_ptr(dst_y, seed_sx);
        let prev_src = view.prev_strip_ptr(src_y, seed_sx);
        let prev_dst = view.prev_strip_ptr(dst_y, seed_sx);
        // SAFETY: `strip_ptr` and `prev_strip_ptr` validated `STRIP_W == 16` readable pixels.
        *slot = unsafe { kernel.score_strip_row::<HAS_ALPHA>(curr_strip, prev_src, prev_dst) };
    }
    let (i0, i1) = kadane_best_range(scores)?;
    Some((
        valid_y0 + i0 * y_step,
        (valid_y0 + i1 * y_step).min(valid_y1),
    ))
}

/// Unified Stage 1 (vertical `dx == 0, dy != 0`): stateless SIMD 7-row burst
/// ruler for both round 0 and disjoint multi-pane vertical follow-up rounds.
/// Returns `true` on dominant vertical scroll (`>= 65%` band footprint).
#[inline(always)]
fn stage1_vertical<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    out: &mut Vec<CopyRect>,
    excluded: &mut ExcludedRects,
) -> bool {
    let (band_h, n_strips, step_y) = (
        band_y1 - band_y0,
        grid.n_strips as usize,
        grid.step_y as usize,
    );
    let mut slot_buf = [0u32; 256];

    while out.len() < MAX_COPY_RECTS {
        let is_round0 = excluded.is_empty();
        let (mut s_rows, mut s_nu) = ([0u16; MAX_STRIPS], [0u16; MAX_STRIPS]);
        let (mut s_min_y, mut s_max_y) = ([usize::MAX; MAX_STRIPS], [0usize; MAX_STRIPS]);
        grid.for_each_active(false, excluded, |_, ry, si, is_nu| {
            s_rows[si] += 1;
            s_nu[si] += u16::from(is_nu);
            s_min_y[si] = s_min_y[si].min(ry);
            s_max_y[si] = s_max_y[si].max(ry);
        });
        let Some((first_si, second_si)) = pick_two_strips(
            &s_rows,
            &s_nu,
            n_strips,
            if is_round0 { 1 } else { 2 },
            !is_round0,
        ) else {
            break;
        };

        let mut found: Option<CopyRect> = None;
        for (attempt, si_opt) in [Some(first_si), second_si].into_iter().enumerate() {
            let Some(si) = si_opt else {
                break;
            };
            let sx = grid.strip_x(si);
            let mut win_y0 = s_min_y[si].saturating_sub(step_y).max(band_y0);
            let mut win_y1 = (s_max_y[si] + step_y + 1).min(band_y1);
            if win_y1 - win_y0 < MIN_LONG_COPY_DIM as usize {
                let def = MIN_LONG_COPY_DIM as usize - (win_y1 - win_y0);
                win_y0 = win_y0.saturating_sub(def / 2).max(band_y0);
                win_y1 = (win_y0 + MIN_LONG_COPY_DIM as usize).min(band_y1);
                win_y0 = win_y1
                    .saturating_sub(MIN_LONG_COPY_DIM as usize)
                    .max(band_y0);
            }

            let anchor_step = ((win_y1 - win_y0) / MAX_ANCHORS).max(PREV_STEP);
            let mut table = SlotTable::new(&mut slot_buf);
            let (mut curr_min_y, mut curr_max_y, mut ay, mut n_anc) =
                (usize::MAX, 0usize, win_y0, 0usize);
            while ay + PREV_STEP <= win_y1 && n_anc < MAX_ANCHORS {
                for ry in ay..ay + PREV_STEP {
                    if !is_round0 && excluded.contains_pt(sx, ry) {
                        continue;
                    }
                    let curr_strip = view.curr.strip_ptr(ry, sx);
                    let prev_strip = view.prev_strip_ptr(ry, sx);
                    // SAFETY: `strip_ptr` and `prev_strip_ptr` validated `STRIP_W == 16` readable pixels.
                    let (changed, hash_opt) = unsafe {
                        kernel.probe_curr_strip_hash::<HAS_ALPHA>(curr_strip, prev_strip)
                    };
                    if changed {
                        curr_min_y = curr_min_y.min(ry);
                        curr_max_y = curr_max_y.max(ry);
                        if let Some(h) = hash_opt
                            && ry - band_y0 < SLOT_DUP as usize
                        {
                            table.insert(h, (ry - band_y0) as u16);
                        }
                    }
                }
                ay += anchor_step;
                n_anc += 1;
            }
            if table.unique_count < MIN_VOTES as usize
                || (is_round0
                    && curr_max_y.saturating_sub(curr_min_y) + 1 < MIN_COPY_EXTENT as usize)
            {
                continue;
            }

            let mut votes = DeltaVotes::new();
            let mut yp = band_y0;
            while yp < band_y1 {
                if is_round0 || !excluded.contains_pt(sx, yp) {
                    let prev_strip = view.prev_strip_ptr(yp, sx);
                    // SAFETY: `prev_strip_ptr` validated `STRIP_W == 16` readable pixels.
                    let strip_hash =
                        unsafe { kernel.hash_prev_strip_non_uniform::<HAS_ALPHA>(prev_strip) };
                    if let Some(h) = strip_hash
                        && let Some(y_off) = table.lookup_unique(h)
                    {
                        let yc = band_y0 + usize::from(y_off);
                        let dy = yc as i32 - yp as i32;
                        if dy != 0 {
                            votes.record(0, dy, sx as u32, yc as u32);
                        }
                    }
                }
                yp += PREV_STEP;
            }

            let (top, n_top) = votes.top_two(MIN_VOTES);
            if is_round0 {
                for cand in &top[..n_top] {
                    if let Some(seed) = simd_vertical_seed::<K, HAS_ALPHA>(
                        kernel, view, band_y0, band_y1, sx, cand.dy,
                    ) && let Some(cr) = expand_and_verify_copy_rect::<0>(
                        view,
                        band_y0,
                        band_y1,
                        sx,
                        cand.seed_y as usize,
                        0,
                        cand.dy,
                        excluded,
                        Some(seed),
                    ) && found.is_none_or(|b| cr.area() > b.area())
                    {
                        found = Some(cr);
                    }
                }
            } else if let Some(cr) =
                expand_best_votes(view, band_y0, band_y1, &top[..n_top], false, excluded)
                && found.is_none_or(|b| cr.area() > b.area())
            {
                found = Some(cr);
            }
            if found.is_some() || (attempt == 0 && n_top > 0 && top[0].votes >= MIN_VOTES * 2) {
                break;
            }
        }

        if let Some(cr) = found {
            let fp = cr.footprint();
            excluded.push(fp);
            out.push(cr);
            if is_dominant_footprint(fp, view.width(), band_h) {
                return true;
            }
        } else {
            break;
        }
    }
    false
}

/// Lean stateless Stage 2: single-row 1D horizontal ruler (`256`-entry `1 KiB`
/// L1-hot table, `<= 4` centered anchors, `<= 2 us` on misses) confirming on
/// other rows (`wide_confirm_2d` + expand) only when a candidate `dx` hits.
#[inline(never)]
fn stage2_horizontal(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    out: &mut Vec<CopyRect>,
    excluded: &mut ExcludedRects,
) -> bool {
    const H_W: usize = 8;
    const MAX_H_ANCHORS: usize = 4;

    let mask64 = view.mask64();
    let width = view.width();
    let (band_h, n_strips) = (band_y1 - band_y0, grid.n_strips as usize);
    let mut slot_buf = [0u32; 256];

    while out.len() < MAX_COPY_RECTS {
        let mut row_counts = [0u32; MAX_TIER0_ROWS];
        let (mut min_si, mut max_si) = (n_strips, 0usize);
        grid.for_each_active(true, excluded, |ri, _, si, _| {
            row_counts[ri] += 1;
            min_si = min_si.min(si);
            max_si = max_si.max(si);
        });
        let counts = &row_counts[..grid.n_rows as usize];
        if counts.iter().filter(|&&c| c > 0).count() < 2 {
            break;
        }
        let step_x = grid.step_x as usize;
        let act_x0 = grid.strip_x(min_si).saturating_sub(step_x);
        let act_x1 = (grid.strip_x(max_si) + STRIP_W + step_x).min(width);
        let span_x = act_x1.saturating_sub(act_x0);
        // `h_step = 23` (coprime to 16) keeps `<= 92` anchor inserts at 4K (`<= 192` at 8K) in 256 slots.
        let h_step = 23usize.max(span_x / 180).min(48);
        let aspan = h_step + H_W - 1;
        if span_x < (MIN_NARROW_COPY_DIM as usize).max(aspan) {
            break;
        }

        // Richest active row, tie-broken toward vertical midpoint (avoids top navbars).
        let mid_ri = counts.len() / 2;
        let ry = counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .max_by_key(|&(ri, &c)| (c, usize::MAX - ri.abs_diff(mid_ri)))
            .map_or(grid.row_y(mid_ri), |(ri, _)| grid.row_y(ri));

        let crow = view.curr.row_ptr(ry);
        let prow = view.prev_row(ry);

        // Index `<= 4` changed `curr` anchors (`<= 92` inserts in 256 slots, `<= 8` cache
        // lines) before scanning `prev` at `h_step` so unchanged anchors exit early without
        // touching the full `prev` row and table load factor stays `<= 36%`.
        let mut table = SlotTable::new(&mut slot_buf);
        let avail = span_x - aspan;
        let has_excl = !excluded.is_empty();
        for ai in 0..MAX_H_ANCHORS {
            let ax = act_x0 + ((ai * 2 + 1) * avail) / (MAX_H_ANCHORS * 2);
            if (has_excl && excluded.contains_pt(ax, ry))
                || !(0..aspan)
                    .step_by(4)
                    .any(|k| view.curr_px(ry, ax + k) != view.key(prow[ax + k]))
            {
                continue;
            }
            for s in 0..h_step {
                let xc = ax + s;
                if xc - act_x0 < SLOT_DUP as usize
                    && (!has_excl || !excluded.contains_pt(xc, ry))
                    // SAFETY: `xc + H_W <= act_x1 <= width` and `crow` is valid for `width` pixels.
                    && let Some(hv) = unsafe { hash_8px_ptr(crow.add(xc), mask64) }
                {
                    table.insert(hv, (xc - act_x0) as u16);
                }
            }
        }
        if table.unique_count < 2 {
            break;
        }

        let mut votes = DeltaVotes::new();
        let mut xp = act_x0;
        while xp + H_W <= act_x1 {
            if xp + 8 * h_step + H_W <= act_x1 {
                prefetch_read_t0(prow[xp + 8 * h_step..].as_ptr());
            }
            if (!has_excl || !excluded.contains_pt(xp, ry))
                // SAFETY: `prow[xp..xp + H_W]` guarantees `H_W == 8` readable pixels.
                && let Some(hv) = unsafe { hash_8px_ptr(prow[xp..xp + H_W].as_ptr(), mask64) }
                && let Some(xc_off) = table.lookup_unique(hv)
            {
                let xc = act_x0 + usize::from(xc_off);
                let dx = xc as i32 - xp as i32;
                if dx != 0 {
                    votes.record(dx, 0, xc as u32, ry as u32);
                }
            }
            xp += h_step;
        }

        let (top, n_top) = votes.top_two(2);
        if let Some(cr) = expand_best_votes(view, band_y0, band_y1, &top[..n_top], true, excluded) {
            let fp = cr.footprint();
            excluded.push(fp);
            out.push(cr);
            if is_dominant_footprint(fp, width, band_h) {
                return true;
            }
        } else {
            break;
        }
    }
    false
}

/// Hint-gated Stage 3: compact single-table L1d-resident 2D ruler (`2048`-slot
/// `8 KiB` table) for diagonal pans and dragged floating panels (`dx != 0, dy != 0`)
/// when an advisory pointer/axis [`TranslationHint`] is present.
#[inline(never)]
fn stage3_2d(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    hint: TranslationHint,
    out: &mut Vec<CopyRect>,
    excluded: &mut ExcludedRects,
) {
    const H_W: usize = 8;
    const FALLBACK_DY: usize = 9;
    const SEARCH_RX: usize = 512;
    const SEARCH_RY: usize = 384;

    let width = view.width();
    let (n_rows, n_strips) = (grid.n_rows as usize, grid.n_strips as usize);
    if out.len() >= MAX_COPY_RECTS || n_rows == 0 {
        return;
    }

    let mut nu_cells = [(0u32, 0u32); 128];
    let (mut n_nu, mut rem_changed) = (0usize, 0usize);
    let (mut min_si, mut max_si, mut min_ri, mut max_ri) = (n_strips, 0usize, n_rows, 0usize);
    grid.for_each_active(false, excluded, |ri, ry, si, is_nu| {
        rem_changed += 1;
        min_si = min_si.min(si);
        max_si = max_si.max(si);
        min_ri = min_ri.min(ri);
        max_ri = max_ri.max(ri);
        if is_nu && n_nu < nu_cells.len() {
            nu_cells[n_nu] = (grid.strip_x(si) as u32, ry as u32);
            n_nu += 1;
        }
    });
    if n_nu < 2 {
        return;
    }

    let step_x = grid.step_x as usize;
    let bbox_x0 = grid.strip_x(min_si).saturating_sub(step_x);
    let bbox_x1 = (grid.strip_x(max_si) + STRIP_W + step_x).min(width);
    let bbox_y0 = grid
        .row_y(min_ri)
        .saturating_sub(grid.step_y as usize)
        .max(band_y0);
    let bbox_y1 = (grid.row_y(max_ri) + grid.step_y as usize).min(band_y1);
    let (bbox_w, bbox_h) = (
        bbox_x1.saturating_sub(bbox_x0),
        bbox_y1.saturating_sub(bbox_y0),
    );
    if bbox_w < MIN_NARROW_COPY_DIM as usize
        || bbox_h < MIN_NARROW_COPY_DIM as usize
        || bbox_w.max(bbox_h) < MIN_LONG_COPY_DIM as usize
    {
        return;
    }

    let mid_changed =
        (grid.row_changed_mask[(min_ri + max_ri) / 2] & (1u32 << ((min_si + max_si) / 2))) != 0;
    let is_compact = rem_changed * 100 >= (n_rows * n_strips).max(1) * 50 || mid_changed;
    let (sx, sy, n_want) = if is_compact {
        (36usize, 36usize, 1usize)
    } else {
        (28, 24, 2)
    };

    let dist = |a: (usize, usize), b: (usize, usize)| a.0.abs_diff(b.0) + a.1.abs_diff(b.1);
    let target = hint
        .focus_px
        .filter(|&(x, y)| (x as usize) < width && (y as usize) >= band_y0 && (y as usize) < band_y1)
        .map_or((bbox_x0 + bbox_w / 2, bbox_y0 + bbox_h / 2), |(x, y)| {
            (x as usize, y as usize)
        });
    let mut best_p0 = (nu_cells[0].0 as usize, nu_cells[0].1 as usize);
    let mut best_key = (0usize, 0usize);
    for &(cxu, cyu) in &nu_cells[..n_nu] {
        let (cx, cy) = (cxu as usize, cyu as usize);
        if is_compact
            && n_nu >= 6
            && (cx < bbox_x0 + bbox_w / 5
                || cx > bbox_x1 - bbox_w / 5
                || cy < bbox_y0 + bbox_h / 5
                || cy > bbox_y1 - bbox_h / 5)
        {
            continue;
        }
        let (x0, x1) = (cx.saturating_sub(24), (cx + 24).min(width - 1));
        let mut prev_p = view.curr_px(cy, x0);
        let transitions = (x0 + 4..=x1).step_by(4).fold(0usize, |acc, x| {
            let p = view.curr_px(cy, x);
            acc + usize::from(std::mem::replace(&mut prev_p, p) != p)
        });
        let key = (transitions.min(4), usize::MAX - dist((cx, cy), target));
        if key > best_key {
            best_key = key;
            best_p0 = (cx, cy);
        }
    }
    let mut picked = [best_p0, best_p0];
    let mut n_picked = 1usize;
    if n_want == 2
        && let Some(&(fx, fy)) = nu_cells[..n_nu]
            .iter()
            .max_by_key(|&&(cx, cy)| dist((cx as usize, cy as usize), best_p0))
        && dist((fx as usize, fy as usize), best_p0) >= sx + sy
    {
        picked[1] = (fx as usize, fy as usize);
        n_picked = 2;
    }

    let mut slot_buf = [0u32; 2048];
    let mut table = SlotTable::new(&mut slot_buf);
    // 13-bit slot ID `(pi << 12) | (ly << 6) | lx` (max `0x1FFF < SLOT_DUP`)
    // eliminates runtime division and modulo on every Stage-3 hash hit.
    assert!(n_picked <= 2 && sx <= 64 && sy <= 64);
    let mask64 = view.mask64();
    let mut patch_origins = [(0usize, 0usize); 2];
    for (pi, &(cx, cy)) in picked[..n_picked].iter().enumerate() {
        let ax = cx
            .saturating_sub(sx / 2)
            .min(width.saturating_sub(sx + H_W));
        let ay = cy
            .saturating_sub(sy / 2)
            .max(band_y0)
            .min(band_y1.saturating_sub(sy));
        patch_origins[pi] = (ax, ay);
        if ax + sx + H_W > width || ay + sy > band_y1 {
            continue;
        }
        for ly in 0..sy {
            let crow = view.curr.sub_row(ay + ly, ax, sx + H_W).ptr();
            let row_id = (pi << 12) | (ly << 6);
            for lx in 0..sx {
                // SAFETY: `crow` is valid for `sx + H_W` pixels and `lx < sx`, so `crow + lx` has `>= H_W`.
                if let Some(hv) = unsafe { hash_8px_ptr(crow.add(lx), mask64) } {
                    table.insert(hv, (row_id | lx) as u16);
                }
            }
        }
    }
    if table.unique_count < 8 {
        return;
    }

    let (scan_x0, scan_x1, scan_y0, scan_y1) = if is_compact {
        (
            bbox_x0.max(best_p0.0.saturating_sub(SEARCH_RX)),
            bbox_x1.min(best_p0.0 + SEARCH_RX),
            bbox_y0.max(best_p0.1.saturating_sub(SEARCH_RY)),
            bbox_y1.min(best_p0.1 + SEARCH_RY),
        )
    } else {
        (bbox_x0, bbox_x1, bbox_y0, bbox_y1)
    };

    let mut votes = DeltaVotes::new();
    let mut yp = scan_y0;
    while yp < scan_y1 {
        let prow = view.prev_row(yp);
        let fb_y = yp + FALLBACK_DY;
        let prow_fb = (fb_y < scan_y1).then(|| view.prev_row(fb_y));
        let mut xp = scan_x0;
        while xp + H_W <= scan_x1 {
            if xp + 8 * sx + H_W <= scan_x1 {
                prefetch_read_t0(prow[xp + 8 * sx..].as_ptr());
            }
            // SAFETY: `prow[xp..xp + H_W]` guarantees `H_W == 8` readable pixels.
            let hit = match unsafe { hash_8px_ptr(prow[xp..xp + H_W].as_ptr(), mask64) }
                .map(|h| table.lookup_status(h))
            {
                Some(Some(Some(id))) => Some((id, yp)),
                Some(None) => None,
                Some(Some(None)) | None => prow_fb.and_then(|fb| {
                    // SAFETY: `fb[xp..xp + H_W]` guarantees `H_W == 8` readable pixels.
                    unsafe { hash_8px_ptr(fb[xp..xp + H_W].as_ptr(), mask64) }
                        .and_then(|h| table.lookup_unique(h))
                        .map(|id| (id, fb_y))
                }),
            };
            if let Some((id, probe_y)) = hit {
                let id = usize::from(id);
                let (pi, ly, lx) = (id >> 12, (id >> 6) & 63, id & 63);
                let (xc, yc) = (patch_origins[pi].0 + lx, patch_origins[pi].1 + ly);
                let (dx, dy) = (xc as i32 - xp as i32, yc as i32 - probe_y as i32);
                if (dx != 0 || dy != 0)
                    && wide_confirm_2d(view, band_y0, band_y1, xc, yc, xp, probe_y)
                {
                    votes.record(dx, dy, xc as u32, yc as u32);
                }
            }
            xp += sx;
        }
        yp += sy;
    }

    let (top, n_top) = votes.top_two(1);
    if let Some(cr) = expand_best_votes(view, band_y0, band_y1, &top[..n_top], false, excluded) {
        excluded.push(cr.footprint());
        out.push(cr);
    }
}

/// Non-generic Stages 2 + 3 handoff invoked after Stage 1.
#[inline(never)]
fn detect_stages_2_and_3(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    hints: &FrameHints,
    out: &mut Vec<CopyRect>,
    excluded: &mut ExcludedRects,
) {
    if out.len() >= MAX_COPY_RECTS || count_remaining_nu(grid, excluded) < 2 {
        return;
    }
    // Stage 2: lean stateless horizontal / sidebar detector (`<= 2 us` miss).
    let dominant = stage2_horizontal(view, band_y0, band_y1, grid, out, excluded);
    if dominant || out.len() >= MAX_COPY_RECTS || count_remaining_nu(grid, excluded) < 2 {
        return;
    }
    // Stage 3: 2D diagonal pans & dragged floating panels, gated on an advisory
    // pointer/axis hint.
    if let Some(hint) = hints.translation {
        stage3_2d(view, band_y0, band_y1, grid, hint, out, excluded);
    }
}

/// Maximum height (rows) for 1D horizontal intra-line [`CopyRect`] shifts.
pub(crate) const THIN_HSHIFT_MAX_H: usize = 48;

/// Minimum copied width (pixels) for 1D horizontal intra-line [`CopyRect`] shifts.
pub(crate) const THIN_HSHIFT_MIN_W: usize = 128;

/// Maximum horizontal shift magnitude (`dx in [-32, +32] \ {0}`) for intra-line shifts.
const THIN_HSHIFT_MAX_DX: i32 = 32;

/// Band-local frame view whose `prev_band` slice covers strictly rows
/// `[band_y0, band_y1)`, allowing parallel Phase-A band workers to inspect
/// disjoint shadow rows without aliasing other workers' bands.
#[derive(Copy, Clone)]
struct BandView<'a> {
    curr: ImagePointer<'a, Vec4u8>,
    prev_band: &'a [Vec4u8],
    band_y0: usize,
    band_y1: usize,
    alpha_mask: u32,
}

impl<'a> BandView<'a> {
    #[inline(always)]
    fn new(
        curr: ImagePointer<'a, Vec4u8>,
        prev_band: &'a [Vec4u8],
        band_y0: usize,
        band_y1: usize,
        has_alpha: bool,
    ) -> Self {
        assert!(band_y0 <= band_y1 && band_y1 <= curr.height());
        let band_h = band_y1 - band_y0;
        if band_h > 0 {
            let required = (band_h - 1) * curr.stride() + curr.width();
            assert!(
                required <= prev_band.len(),
                "BandView prev_band len ({}) smaller than band extent ({required}).",
                prev_band.len()
            );
        }
        Self {
            curr,
            prev_band,
            band_y0,
            band_y1,
            alpha_mask: if has_alpha { u32::MAX } else { 0x00FF_FFFF },
        }
    }

    #[inline(always)]
    fn from_frame(view: FrameView<'a>, band_y0: usize, band_y1: usize) -> Self {
        let stride = view.curr.stride();
        let start = band_y0 * stride;
        let end = if band_y1 > band_y0 {
            (band_y1 - 1) * stride + view.width()
        } else {
            start
        };
        Self::new(
            view.curr,
            &view.prev[start..end],
            band_y0,
            band_y1,
            view.alpha_mask == u32::MAX,
        )
    }

    #[inline(always)]
    fn width(&self) -> usize {
        self.curr.width()
    }

    #[inline(always)]
    fn key(&self, px: Vec4u8) -> u32 {
        u32::from_le_bytes([px.0, px.1, px.2, px.3]) & self.alpha_mask
    }

    #[inline(always)]
    fn curr_px(&self, y: usize, x: usize) -> u32 {
        self.key(self.curr.read(y, x))
    }

    #[inline(always)]
    fn prev_row(&self, y: usize) -> &'a [Vec4u8] {
        assert!(
            y >= self.band_y0 && y < self.band_y1,
            "BandView::prev_row out of band bounds."
        );
        let off = (y - self.band_y0) * self.curr.stride();
        // SAFETY: `BandView::new` validated `(band_h - 1) * stride + width <= prev_band.len()`.
        unsafe {
            std::hint::assert_unchecked(off <= self.prev_band.len());
            std::hint::assert_unchecked(self.curr.width() <= self.prev_band.len() - off);
        }
        &self.prev_band[off..off + self.curr.width()]
    }

    #[inline(always)]
    fn prev_px(&self, y: usize, x: usize) -> u32 {
        self.key(self.prev_row(y)[x])
    }

    #[inline(always)]
    fn tally_h_px(
        &self,
        y: usize,
        prow: &[Vec4u8],
        dst_x: usize,
        src_x: usize,
        moved: &mut usize,
        bad: &mut usize,
    ) {
        let c = self.curr_px(y, dst_x);
        if c == self.key(prow[src_x]) {
            if c != self.key(prow[dst_x]) {
                *moved += 1;
            }
        } else {
            *bad += 1;
        }
    }

    /// Samples up to 8 evenly spaced 2-pixel pairs across `[x0, x1)` on row `y`
    /// to detect changed rows inside a quadrant in ~3 ns/row.
    #[inline(always)]
    fn row_diff_coarse(&self, y: usize, x0: usize, x1: usize) -> bool {
        let prow = self.prev_row(y);
        let span = x1.saturating_sub(x0);
        if span == 0 {
            return false;
        }
        let mut x = x0;
        while x < x1 {
            if self.curr_px(y, x) != self.key(prow[x]) {
                return true;
            }
            if x + 1 < x1 && self.curr_px(y, x + 1) != self.key(prow[x + 1]) {
                return true;
            }
            x += 16;
        }
        false
    }
}

/// Evaluates a dense 2D verification grid (`<= 32x16`) over a thin horizontal
/// [`CopyRect`], returning `Some(n_match)` when shifted pixel savings clearly
/// outweigh the 25-byte `CopyRect` header.
#[inline(never)]
fn verify_thin_hshift(view: BandView<'_>, cr: CopyRect) -> Option<usize> {
    let (cw, ch) = (cr.w as usize, cr.h as usize);
    let nx = cw.min(32);
    let ny = ch.min(16);
    let total = nx * ny;
    let (mut matched, mut changed, mut win, mut reg) = (0usize, 0usize, 0usize, 0usize);
    let (mut first, mut two) = (None, false);
    for gy in 0..ny {
        let y = cr.dst_y as usize + ((gy * 2 + 1) * ch) / (ny * 2);
        let prow = view.prev_row(y);
        for gx in 0..nx {
            let dx_off = ((gx * 2 + 1) * cw) / (nx * 2);
            let dst_x = cr.dst_x as usize + dx_off;
            let src_x = cr.src_x as usize + dx_off;
            let c = view.curr_px(y, dst_x);
            let ps = view.key(prow[src_x]);
            let p0 = view.key(prow[dst_x]);
            let is_ch = c != p0;
            changed += usize::from(is_ch);
            if c == ps {
                matched += 1;
                two |= *first.get_or_insert(c) != c;
                win += usize::from(is_ch);
            } else if !is_ch {
                reg += 1;
            }
        }
    }
    (two && changed > 0
        && win >= 6
        && win > reg * 3
        && win * 100 >= changed * 80
        && matched * 100 >= total * 85)
        .then_some(matched)
}

/// Expands and verifies a candidate thin 1D horizontal shift `dx` (`dy == 0`,
/// `1 <= |dx| <= 32`, `w >= 128`, `1 <= h <= 48`) inside `view`, keeping
/// `dst_x >= min_dst_x` and avoiding `excluded`.
#[inline(never)]
fn expand_thin_hshift_dx(
    view: BandView<'_>,
    seed_x: usize,
    seed_y: usize,
    dx: i32,
    min_dst_x: usize,
    excluded: &ExcludedRects,
) -> Option<CopyRect> {
    const X_THIN_BLOCK: usize = 8;
    const MAX_SAMPLE_ROWS: usize = 9;

    let width = view.width();
    let sx_abs = dx.unsigned_abs() as usize;
    if sx_abs == 0 || sx_abs >= width {
        return None;
    }
    let valid_x0 = min_dst_x.max(if dx > 0 { sx_abs } else { 0 });
    let valid_x1 = if dx < 0 { width - sx_abs } else { width };
    let valid_w = valid_x1.saturating_sub(valid_x0);
    if valid_w < THIN_HSHIFT_MIN_W {
        return None;
    }
    let has_excl = !excluded.is_empty();

    let fill_even = |start: usize, span: usize, out: &mut [usize]| {
        let n = out.len();
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = start + ((i * 2 + 1) * span) / (n * 2);
        }
    };

    // Step 1: initial vertical extent around `seed_y` across a local 128-px span.
    let loc_x0 = seed_x.saturating_sub(64).clamp(valid_x0, valid_x1 - 1);
    let loc_x1 = (loc_x0 + 128).min(valid_x1);
    let loc_x0 = loc_x1.saturating_sub(128).max(valid_x0);
    let n_loc_cols = (loc_x1 - loc_x0).min(16);
    let mut loc_cols = [0usize; 16];
    fill_even(loc_x0, loc_x1 - loc_x0, &mut loc_cols[..n_loc_cols]);
    let loc_cols = &loc_cols[..n_loc_cols];

    let score_row_cols = |y: usize, cols: &[usize]| -> (usize, usize, bool) {
        let prow = view.prev_row(y);
        let (mut m, mut b) = (0usize, 0usize);
        for &dst_x in cols {
            let src_x = (dst_x as isize - dx as isize) as usize;
            if excluded.contains_pair(has_excl, dst_x, y, src_x, y) {
                return (0, cols.len(), true);
            }
            view.tally_h_px(y, prow, dst_x, src_x, &mut m, &mut b);
        }
        (m, b, false)
    };

    let (mut init_y0, mut init_y1) = (seed_y, seed_y + 1);
    let mut gap = 0usize;
    let mut y = seed_y;
    while y > view.band_y0 && init_y1 - y < THIN_HSHIFT_MAX_H {
        y -= 1;
        let (m, b, excl) = score_row_cols(y, loc_cols);
        if excl || b * 4 > n_loc_cols {
            break;
        }
        if m > 0 && b * 8 <= n_loc_cols {
            init_y0 = y;
            gap = 0;
        } else {
            gap += 1;
            if gap > 4 {
                break;
            }
        }
    }
    gap = 0;
    y = seed_y + 1;
    while y < view.band_y1 && y - init_y0 < THIN_HSHIFT_MAX_H {
        let (m, b, excl) = score_row_cols(y, loc_cols);
        if excl || b * 4 > n_loc_cols {
            break;
        }
        if m > 0 && b * 8 <= n_loc_cols {
            init_y1 = y + 1;
            gap = 0;
        } else {
            gap += 1;
            if gap > 4 {
                break;
            }
        }
        y += 1;
    }

    // Step 2: horizontal extent across `[valid_x0, valid_x1)` via 8-px blocks + Kadane.
    let n_rows = (init_y1 - init_y0).min(MAX_SAMPLE_ROWS);
    let mut sample_rows = [0usize; MAX_SAMPLE_ROWS];
    fill_even(init_y0, init_y1 - init_y0, &mut sample_rows[..n_rows]);
    let sample_rows = &sample_rows[..n_rows];

    let n_blocks = valid_w.div_ceil(X_THIN_BLOCK);
    let mut stack_mb = [(0u16, 0u16); STACK_SCORE_CAP];
    let mut heap_mb = Vec::new();
    let b_mb = scratch_slice(&mut stack_mb, &mut heap_mb, n_blocks, (0, 0));
    for &ry in sample_rows {
        let prow = view.prev_row(ry);
        for (bx, mb) in b_mb.iter_mut().enumerate() {
            if mb.1 == u16::MAX {
                continue;
            }
            let bx_start = valid_x0 + bx * X_THIN_BLOCK;
            let bw = (valid_x1 - bx_start).min(X_THIN_BLOCK);
            let (mut m, mut b, mut excl) = (0usize, 0usize, false);
            for dst_x in [bx_start + bw / 4, bx_start + (3 * bw) / 4] {
                let src_x = (dst_x as isize - dx as isize) as usize;
                if excluded.contains_pair(has_excl, dst_x, ry, src_x, ry) {
                    excl = true;
                    break;
                }
                view.tally_h_px(ry, prow, dst_x, src_x, &mut m, &mut b);
            }
            if excl {
                mb.1 = u16::MAX;
            } else {
                mb.0 += m as u16;
                mb.1 += b as u16;
            }
        }
    }
    let mut stack_scores = [0i32; STACK_SCORE_CAP];
    let mut heap_scores = Vec::new();
    let block_scores = scratch_slice(&mut stack_scores, &mut heap_scores, n_blocks, 0);
    for (score, &(m, b)) in block_scores.iter_mut().zip(b_mb.iter()) {
        *score = if b == u16::MAX {
            -5
        } else {
            shift_score(m as usize, b as usize, n_rows * 2, 5)
        };
    }

    let (bx0, bx1) = kadane_best_range(block_scores)?;
    let (mut dst_x0, mut dst_x1) = refine_span_edges(
        valid_x0 + bx0 * X_THIN_BLOCK,
        (valid_x0 + bx1 * X_THIN_BLOCK).min(valid_x1),
        valid_x0,
        valid_x1,
        X_THIN_BLOCK,
        16,
        |dst_x| {
            let src_x = (dst_x as isize - dx as isize) as usize;
            let (mut m, mut b) = (0usize, 0usize);
            for &ry in sample_rows {
                if excluded.contains_pair(has_excl, dst_x, ry, src_x, ry) {
                    return (true, false);
                }
                let prow = view.prev_row(ry);
                view.tally_h_px(ry, prow, dst_x, src_x, &mut m, &mut b);
            }
            (b * 4 > n_rows, m > 0 && b * 8 <= n_rows)
        },
    );
    if dst_x1.saturating_sub(dst_x0) < THIN_HSHIFT_MIN_W {
        return None;
    }

    // Step 3: re-refine vertical extent across 32 columns spread over `[dst_x0, dst_x1)`
    // so ascenders/descenders anywhere on the line are captured, and reject shifts
    // taller than `THIN_HSHIFT_MAX_H`.
    const FULL_Y_COLS: usize = 32;
    let mut y_cols = [0usize; FULL_Y_COLS];
    fill_even(dst_x0, dst_x1 - dst_x0, &mut y_cols);

    let (mut dst_y0, mut dst_y1) = (init_y0, init_y1);
    let mut y_gap = 0usize;
    let mut cy = init_y0;
    while cy > view.band_y0 {
        cy -= 1;
        let (m, b, excl) = score_row_cols(cy, &y_cols);
        if excl || b * 4 > FULL_Y_COLS {
            break;
        }
        if m > 0 && b * 8 <= FULL_Y_COLS {
            if dst_y1 - cy > THIN_HSHIFT_MAX_H {
                return None;
            }
            dst_y0 = cy;
            y_gap = 0;
        } else {
            y_gap += 1;
            if y_gap > 4 {
                break;
            }
        }
    }
    y_gap = 0;
    cy = init_y1;
    while cy < view.band_y1 {
        let (m, b, excl) = score_row_cols(cy, &y_cols);
        if excl || b * 4 > FULL_Y_COLS {
            break;
        }
        if m > 0 && b * 8 <= FULL_Y_COLS {
            if cy + 1 - dst_y0 > THIN_HSHIFT_MAX_H {
                return None;
            }
            dst_y1 = cy + 1;
            y_gap = 0;
        } else {
            y_gap += 1;
            if y_gap > 4 {
                break;
            }
        }
        cy += 1;
    }

    // Step 4: trim leading/trailing unchanged columns across `[dst_y0, dst_y1)`.
    while dst_x0 + THIN_HSHIFT_MIN_W <= dst_x1 {
        let unchanged =
            (dst_y0..dst_y1).all(|ry| view.curr_px(ry, dst_x0) == view.prev_px(ry, dst_x0));
        if unchanged {
            dst_x0 += 1;
        } else {
            break;
        }
    }
    while dst_x1.saturating_sub(dst_x0) >= THIN_HSHIFT_MIN_W {
        let x = dst_x1 - 1;
        let unchanged = (dst_y0..dst_y1).all(|ry| view.curr_px(ry, x) == view.prev_px(ry, x));
        if unchanged {
            dst_x1 -= 1;
        } else {
            break;
        }
    }

    let (cw, ch) = (dst_x1.saturating_sub(dst_x0), dst_y1.saturating_sub(dst_y0));
    if cw < THIN_HSHIFT_MIN_W || ch == 0 || ch > THIN_HSHIFT_MAX_H {
        return None;
    }
    let cr = CopyRect {
        src_x: (dst_x0 as isize - dx as isize) as u32,
        src_y: dst_y0 as u32,
        dst_x: dst_x0 as u32,
        dst_y: dst_y0 as u32,
        w: cw as u32,
        h: ch as u32,
    };
    if excluded.overlaps(cr.footprint()) {
        return None;
    }
    verify_thin_hshift(view, cr).map(|_| cr)
}

/// Probes up to 3 rows inside `[seed_x0, seed_x1)` for a non-uniform changed
/// 4-pixel seed matching `dx in [-32, +32] \ {0}` and returns the largest
/// verified thin horizontal [`CopyRect`].
#[inline(never)]
fn probe_thin_hshift_in_view(
    view: BandView<'_>,
    probe_rows: &[usize],
    seed_x0: usize,
    seed_x1: usize,
    min_dst_x: usize,
    excluded: &ExcludedRects,
) -> Option<CopyRect> {
    let width = view.width();
    if width < THIN_HSHIFT_MIN_W || seed_x1.saturating_sub(seed_x0) < 4 {
        return None;
    }
    let mut cands = [(0i32, 0usize, 0usize); 2];
    let mut n_cands = 0usize;

    for &ry in probe_rows {
        let prow = view.prev_row(ry);
        let mut sx = seed_x0;
        let mut seeds_tried = 0usize;
        while sx + 4 <= seed_x1 && seeds_tried < 3 && n_cands < cands.len() {
            let c0 = view.curr_px(ry, sx);
            let c1 = view.curr_px(ry, sx + 1);
            let c2 = view.curr_px(ry, sx + 2);
            let c3 = view.curr_px(ry, sx + 3);
            if ((c1 ^ c0) | (c2 ^ c0) | (c3 ^ c0)) == 0
                || (c0 == view.key(prow[sx])
                    && c1 == view.key(prow[sx + 1])
                    && c2 == view.key(prow[sx + 2])
                    && c3 == view.key(prow[sx + 3]))
            {
                sx += 4;
                continue;
            }
            let cpx = [c0, c1, c2, c3];
            seeds_tried += 1;

            let before = n_cands;
            'dx_search: for step in 1..=THIN_HSHIFT_MAX_DX {
                for dx in [step, -step] {
                    if cands[..n_cands].iter().any(|&(d, _, _)| d == dx) {
                        continue;
                    }
                    let px = sx as isize - dx as isize;
                    if px < 0 || (px as usize) + 4 > width {
                        continue;
                    }
                    let px_u = px as usize;
                    if view.key(prow[px_u]) != cpx[0]
                        || view.key(prow[px_u + 1]) != cpx[1]
                        || view.key(prow[px_u + 2]) != cpx[2]
                        || view.key(prow[px_u + 3]) != cpx[3]
                    {
                        continue;
                    }
                    // Quick horizontal confirmation on 6 neighbor points before full expansion.
                    let (mut tested, mut matched, mut changed) = (0usize, 0usize, 0usize);
                    for ox in [-32isize, -16, 16, 32, 48, 64] {
                        let cx = sx as isize + ox;
                        let src_x = cx - dx as isize;
                        if cx >= 0
                            && (cx as usize) < width
                            && src_x >= 0
                            && (src_x as usize) < width
                        {
                            let (cx_u, src_u) = (cx as usize, src_x as usize);
                            let c = view.curr_px(ry, cx_u);
                            tested += 1;
                            if c == view.key(prow[src_u]) {
                                matched += 1;
                                changed += usize::from(c != view.key(prow[cx_u]));
                            }
                        }
                    }
                    if tested >= 2 && matched * 4 >= tested * 3 && changed >= 1 {
                        cands[n_cands] = (dx, sx, ry);
                        n_cands += 1;
                        if n_cands == cands.len() {
                            break 'dx_search;
                        }
                    }
                }
            }
            if n_cands > before {
                break;
            }
            // Skip past a newly inserted glyph/caret (~12-32 px) to reach the shifted suffix.
            sx += 48;
        }
        if n_cands == cands.len() {
            break;
        }
    }

    let mut best: Option<CopyRect> = None;
    for &(dx, sx, sy) in &cands[..n_cands] {
        if let Some(cr) = expand_thin_hshift_dx(view, sx, sy, dx, min_dst_x, excluded)
            && best.is_none_or(|b| cr.area() > b.area())
        {
            best = Some(cr);
        }
    }
    best
}

/// Detects a thin horizontal intra-line [`CopyRect`] inside a thin partial-damage
/// row band (`1 <= band_y1 - band_y0 <= 48`, `width >= 128`).
#[inline(never)]
fn detect_thin_hshift_in_thin_band(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    out: &mut Vec<CopyRect>,
) {
    let band_h = band_y1.saturating_sub(band_y0);
    if band_h == 0 || band_h > THIN_HSHIFT_MAX_H || view.width() < THIN_HSHIFT_MIN_W {
        return;
    }
    let bview = BandView::from_frame(view, band_y0, band_y1);
    let mut probe_rows = [0usize; 3];
    let n_probe = if band_h == 1 {
        probe_rows[0] = band_y0;
        1
    } else if band_h <= 3 {
        probe_rows[0] = band_y0;
        probe_rows[1] = band_y1 - 1;
        2
    } else {
        probe_rows[0] = band_y0 + band_h / 2;
        probe_rows[1] = band_y0 + band_h / 4;
        probe_rows[2] = band_y0 + (3 * band_h) / 4;
        3
    };
    let excluded = ExcludedRects::from_copy_rects(out);
    if let Some(cr) =
        probe_thin_hshift_in_view(bview, &probe_rows[..n_probe], 0, view.width(), 0, &excluded)
    {
        out.push(cr);
    }
}

/// Fallback invoked at the end of [`detect_copy_rects_after_tier0_with`] ONLY
/// when Stages 1–3 emitted zero [`CopyRect`]s and at most 2 isolated Tier-0
/// probe rows changed (catching thin intra-line horizontal shifts that happened
/// to fall on a Tier-0 probe row).
#[inline(never)]
fn detect_thin_hshift_after_tier0(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    out: &mut Vec<CopyRect>,
    excluded: &ExcludedRects,
) {
    let n_rows = grid.n_rows as usize;
    let mut hit_ri = [0usize; 2];
    let mut n_hits = 0usize;
    for (ri, &mask) in grid.row_changed_mask.iter().enumerate().take(n_rows) {
        if mask != 0 {
            if n_hits == hit_ri.len() {
                return;
            }
            hit_ri[n_hits] = ri;
            n_hits += 1;
        }
    }
    if n_hits == 0 {
        return;
    }
    let width = view.width();
    for &ri in &hit_ri[..n_hits] {
        let ry = grid.row_y(ri);
        let row_cm = grid.row_changed_mask[ri];
        let first_si = row_cm.trailing_zeros() as usize;
        let sx_center = grid.strip_x(first_si);
        let win_y0 = ry.saturating_sub(THIN_HSHIFT_MAX_H).max(band_y0);
        let win_y1 = (ry + THIN_HSHIFT_MAX_H + 1).min(band_y1);
        let seed_x0 = sx_center.saturating_sub(64);
        let seed_x1 = (sx_center + STRIP_W + 64).min(width);
        let bview = BandView::from_frame(view, win_y0, win_y1);
        if let Some(cr) = probe_thin_hshift_in_view(bview, &[ry], seed_x0, seed_x1, 0, excluded) {
            out.push(cr);
            return;
        }
    }
}

/// Detects a thin 1D horizontal intra-line [`CopyRect`] inside a `<= 128`-row
/// Phase-A screened band once two adjacent quadrants (`qx` and `qx + 1`) both
/// hash-mismatched.
///
/// Reads `prev_band` strictly within `[band_y0, band_y1)` so parallel workers
/// operating on disjoint bands never alias, and enforces `dst_x >= qx * 128`
/// so already-screened clean quadrants `0..qx` are never modified.
#[inline(never)]
pub(crate) fn detect_thin_hshift_in_row_band(
    curr: ImagePointer<'_, Vec4u8>,
    prev_band: &[Vec4u8],
    band_y0: usize,
    band_y1: usize,
    has_alpha: bool,
    qx: usize,
) -> Option<CopyRect> {
    let width = curr.width();
    let x0 = qx * SUBTILE_W;
    let x1 = (qx + 1) * SUBTILE_W;
    if width < THIN_HSHIFT_MIN_W || x1 >= width || band_y0 >= band_y1 {
        return None;
    }
    let x2 = (x1 + SUBTILE_W).min(width);
    let view = BandView::new(curr, prev_band, band_y0, band_y1, has_alpha);

    // Locate the first contiguous dirty vertical run via coarse 16-px probes
    // inside `qx + 1` (falling back to `qx` if `qx + 1` missed coarse lanes).
    let find_run = |sx0: usize, sx1: usize| -> Option<(usize, usize)> {
        let mut run_y0 = None;
        let mut run_y1 = 0usize;
        let mut clean_gap = 0usize;
        for y in band_y0..band_y1 {
            if view.row_diff_coarse(y, sx0, sx1) {
                if let Some(start) = run_y0 {
                    if y + 1 - start > THIN_HSHIFT_MAX_H {
                        return None;
                    }
                    run_y1 = y + 1;
                    clean_gap = 0;
                } else {
                    run_y0 = Some(y);
                    run_y1 = y + 1;
                    clean_gap = 0;
                }
            } else if run_y0.is_some() {
                clean_gap += 1;
                if clean_gap >= 3 {
                    break;
                }
            }
        }
        run_y0.map(|s| (s, run_y1))
    };

    let (seed_x0, seed_x1, run_y0, run_y1) = if let Some((ry0, ry1)) = find_run(x1, x2) {
        (x1, x2, ry0, ry1)
    } else if let Some((ry0, ry1)) = find_run(x0, x1) {
        (x0, x1, ry0, ry1)
    } else {
        return None;
    };
    let run_h = run_y1 - run_y0;
    if run_h == 0 || run_h > THIN_HSHIFT_MAX_H {
        return None;
    }
    // Reject tall multi-region redraws (e.g. tab switch with a top chrome bar
    // plus a changed page body below a clean gap inside the same 128-row band).
    let mut check_y = run_y0 + THIN_HSHIFT_MAX_H + 8;
    while check_y < band_y1 {
        if view.row_diff_coarse(check_y, seed_x0, seed_x1) {
            return None;
        }
        check_y += 24;
    }

    let mut probe_rows = [0usize; 3];
    let n_probe = if run_h == 1 {
        probe_rows[0] = run_y0;
        1
    } else if run_h <= 3 {
        probe_rows[0] = run_y0;
        probe_rows[1] = run_y1 - 1;
        2
    } else {
        probe_rows[0] = run_y0 + run_h / 2;
        probe_rows[1] = run_y0 + run_h / 4;
        probe_rows[2] = run_y0 + (3 * run_h) / 4;
        3
    };
    let excluded = ExcludedRects::from_copy_rects(&[]);
    probe_thin_hshift_in_view(
        view,
        &probe_rows[..n_probe],
        seed_x0,
        seed_x1,
        x0,
        &excluded,
    )
}

/// Out-of-line multi-stage detector invoked ONLY after Tier 0 detects at least
/// one changed probe strip in `[band_y0, band_y1)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn detect_copy_rects_after_tier0_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    curr: ImagePointer<'_, Vec4u8>,
    prev: &[Vec4u8],
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    hints: &FrameHints,
    out: &mut Vec<CopyRect>,
) {
    let view = FrameView::new(curr, prev, HAS_ALPHA);
    let mut excluded = ExcludedRects::from_copy_rects(out);
    let dominant =
        stage1_vertical::<K, HAS_ALPHA>(kernel, view, band_y0, band_y1, grid, out, &mut excluded);
    if !dominant {
        detect_stages_2_and_3(view, band_y0, band_y1, grid, hints, out, &mut excluded);
    }
    if out.is_empty() {
        detect_thin_hshift_after_tier0(view, band_y0, band_y1, grid, out, &excluded);
    }
}

/// Coarse dense-dirty bounding box from Tier 0, populated only when exact
/// Stages 1–3 emitted no [`CopyRect`]s and the band is dense-dirty enough to
/// justify the Stage-4 tolerance-assisted fallback.
#[derive(Debug, Copy, Clone)]
struct Stage4Cand {
    act_x0: u32,
    act_x1: u32,
    act_y0: u32,
    act_y1: u32,
    changed_nu: u16,
}

/// Coarse per-band (`128`-row) Tier-0 activity bitmasks (`bit qy` for
/// `qy in 0..64`) collected during scroll probing with zero extra reads.
#[derive(Debug, Copy, Clone, Default)]
pub(super) struct BandActivityMasks {
    /// Bit `qy` is set when at least `2` Tier-0 probe strips on a probed row
    /// inside band `qy` changed relative to `prev_shadow`.
    pub(super) dense_dirty: u64,
    /// Bit `qy` is set when a probed row in band `qy` had `>= 80%` of strips
    /// changed (with `n_strips >= 4`), or when propagated to a trailing short
    /// bottom band that received no Tier-0 probe row.
    pub(super) full_cand: u64,
}

/// Combined outcome of 2D copy-rect detection and Tier-0 coarse dirty-band
/// activity probing.
#[derive(Debug, Clone, Default)]
pub(super) struct CopyRectDetectOutcome {
    pub(super) copy_rects: Vec<CopyRect>,
    /// Bit `qy` (`0..64`) is set when at least `2` Tier-0 probe strips on a
    /// probed row inside `128`-row grid band `qy` changed relative to `prev_shadow`.
    pub(super) dense_dirty_bands: u64,
    /// Bit `qy` (`0..64`) is set when band `qy` is a near-full-band overwrite
    /// candidate to verify inside the parallel Phase-A worker.
    pub(super) full_cand_bands: u64,
    /// Bit `i` (`0..MAX_COPY_RECTS`) is set when `copy_rects[i]` was verified
    /// under Hybrid-only `±HYBRID_DITHER_TOL` LSB dither tolerance rather than
    /// exact equality (always `0` in `CompressionMode::Lossless`).
    pub(super) dither_tol_mask: u8,
}

#[cold]
#[inline(never)]
fn build_stage4_cand(
    grid: &Tier0Grid,
    width: usize,
    band_y0: usize,
    band_y1: usize,
) -> Option<Stage4Cand> {
    let n_rows = grid.n_rows as usize;
    let n_strips = grid.n_strips as usize;
    let (mut active_rows, mut changed_nu) = (0u16, 0u16);
    let (mut min_si, mut max_si, mut min_ri, mut max_ri) = (n_strips, 0usize, n_rows, 0usize);
    for ri in 0..n_rows {
        let cm = grid.row_changed_mask[ri];
        if cm == 0 {
            continue;
        }
        active_rows += 1;
        changed_nu = changed_nu.saturating_add(grid.row_nu_mask[ri].count_ones() as u16);
        let lo = cm.trailing_zeros() as usize;
        let hi = (31 - cm.leading_zeros()) as usize;
        min_si = min_si.min(lo);
        max_si = max_si.max(hi);
        min_ri = min_ri.min(ri);
        max_ri = max_ri.max(ri);
    }
    if active_rows < 3 || changed_nu < 6 {
        return None;
    }
    let step_x = grid.step_x as usize;
    let step_y = grid.step_y as usize;
    let act_x0 = grid.strip_x(min_si).saturating_sub(step_x);
    let act_x1 = (grid.strip_x(max_si) + STRIP_W + step_x).min(width);
    let act_y0 = grid.row_y(min_ri).saturating_sub(step_y).max(band_y0);
    let act_y1 = (grid.row_y(max_ri) + step_y).min(band_y1);
    Some(Stage4Cand {
        act_x0: act_x0 as u32,
        act_x1: act_x1 as u32,
        act_y0: act_y0 as u32,
        act_y1: act_y1 as u32,
        changed_nu,
    })
}

/// Detects profitable 2D [`CopyRect`]s within `[band_y0, band_y1)`, keeping the
/// Tier-0 clean-frame fast path compact (`276 B` grid, zero stack probes) before
/// handing off to [`RowDiffKernel::detect_copy_rects_after_tier0`].
///
/// Returns per-band Tier-0 activity bitmasks (`dense_dirty` and `full_cand`).
#[inline(always)]
fn detect_copy_rects_in_band_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    curr: ImagePointer<'_, Vec4u8>,
    prev: &[Vec4u8],
    band_y0: usize,
    band_y1: usize,
    hints: &FrameHints,
    allow_dither_tol: bool,
    out: &mut Vec<CopyRect>,
    dither_tol_mask: &mut u8,
) -> BandActivityMasks {
    let width = curr.width();
    let stride_px = curr.stride();
    assert!(band_y1 <= curr.height());
    let band_h = band_y1.saturating_sub(band_y0);
    let n_strips = strip_count(width);
    if band_h < MIN_NARROW_COPY_DIM as usize
        || band_h.max(width) < MIN_LONG_COPY_DIM as usize
        || n_strips == 0
    {
        return BandActivityMasks::default();
    }
    let step_x = strip_step_x(width);
    assert!(
        prev.len() >= (band_y1 - 1) * stride_px + width,
        "prev buffer len ({}) smaller than band extent",
        prev.len()
    );
    assert!(STRIP_START_X + (n_strips - 1) * step_x + STRIP_W <= width);

    let tier0_step_y = (band_h / 4)
        .clamp(32, TIER0_MAX_STEP_Y)
        .max(band_h.div_ceil(MAX_TIER0_ROWS));
    const DENSE_STRIP_THRESHOLD: u32 = 2;
    let mut grid = Tier0Grid {
        n_strips: n_strips as u32,
        n_rows: 0,
        step_x: step_x as u32,
        step_y: tier0_step_y as u32,
        band_y0: band_y0 as u32,
        row_changed_mask: [0; MAX_TIER0_ROWS],
        row_nu_mask: [0; MAX_TIER0_ROWS],
    };
    let (mut any_changed, mut dense_dirty_bands, mut full_cand_bands) = (false, 0u64, 0u64);
    let (curr_base, prev_base) = (curr.as_ptr(), prev.as_ptr());

    let mut ry = band_y0 + tier0_step_y / 2;
    while ry < band_y1 {
        let row_start = ry * stride_px + STRIP_START_X;
        // SAFETY: Asserted `band_y1 <= curr.height()`, `prev` extent, and
        // `STRIP_START_X + (n_strips - 1) * step_x + STRIP_W <= width <= stride_px` above.
        let (row_curr, row_prev) = unsafe { (curr_base.add(row_start), prev_base.add(row_start)) };
        let (mut row_cm, mut row_nm) = (0u32, 0u32);
        for si in 0..n_strips {
            let off_x = si * step_x;
            // SAFETY: `STRIP_START_X + off_x + STRIP_W <= width <= stride_px`.
            if let Some(non_uniform) = unsafe {
                kernel.probe_strip_activity::<HAS_ALPHA>(row_curr.add(off_x), row_prev.add(off_x))
            } {
                let bit = 1u32 << si;
                row_cm |= bit;
                if non_uniform {
                    row_nm |= bit;
                }
            }
        }
        let ri = grid.n_rows as usize;
        if ri < MAX_TIER0_ROWS {
            grid.row_changed_mask[ri] = row_cm;
            grid.row_nu_mask[ri] = row_nm;
            grid.n_rows = (ri + 1) as u32;
        }
        if row_cm != 0 {
            any_changed = true;
            let ones = row_cm.count_ones();
            if ones >= DENSE_STRIP_THRESHOLD {
                let qy = ry / SUBTILE_H;
                if qy < 64 {
                    let bit = 1u64 << qy;
                    dense_dirty_bands |= bit;
                    if n_strips >= 4 && ones >= ((n_strips as u32) * 4).div_ceil(5) {
                        full_cand_bands |= bit;
                    }
                }
            }
        }
        ry += tier0_step_y;
    }
    if !any_changed {
        return BandActivityMasks::default();
    }

    // Propagate full-overwrite candidate to a trailing short bottom band that
    // received no Tier-0 row (e.g. `qy = 11` on 1440p, `qy = 8` on 1080p);
    // the worker still independently confirms 3-of-4 rows inside that band.
    let last_qy = (band_y1 - 1) / SUBTILE_H;
    let last_probed_qy = (ry - tier0_step_y) / SUBTILE_H;
    if last_qy > last_probed_qy && last_qy < 64 && ((full_cand_bands >> (last_qy - 1)) & 1) != 0 {
        full_cand_bands |= 1u64 << last_qy;
    }

    let before_len = out.len();
    kernel.detect_copy_rects_after_tier0::<HAS_ALPHA>(
        curr, prev, band_y0, band_y1, &grid, hints, out,
    );
    if out.len() == before_len {
        detect_stage4_tolerant_fallback(
            FrameView::new(curr, prev, HAS_ALPHA),
            band_y0,
            band_y1,
            &grid,
            allow_dither_tol,
            out,
            dither_tol_mask,
        );
    }
    BandActivityMasks {
        dense_dirty: dense_dirty_bands,
        full_cand: full_cand_bands,
    }
}

/// Inserts `val` into ascending sorted slice `arr[..len]`.
#[inline(always)]
fn sort_small_u32(arr: &mut [u32]) {
    for i in 1..arr.len() {
        let key = arr[i];
        let mut j = i;
        while j > 0 && arr[j - 1] > key {
            arr[j] = arr[j - 1];
            j -= 1;
        }
        arr[j] = key;
    }
}

/// Average green value of 4 contiguous pixels starting at `(y, x)`.
#[inline(always)]
fn curr_strip4_green(view: FrameView<'_>, y: usize, x: usize) -> u8 {
    let sum = u16::from(view.curr_green(y, x))
        + u16::from(view.curr_green(y, x + 1))
        + u16::from(view.curr_green(y, x + 2))
        + u16::from(view.curr_green(y, x + 3));
    ((sum + 2) >> 2) as u8
}

#[inline(always)]
fn prev_strip4_green(prow: &[Vec4u8], x: usize) -> u8 {
    let sum = u16::from(prow[x].1)
        + u16::from(prow[x + 1].1)
        + u16::from(prow[x + 2].1)
        + u16::from(prow[x + 3].1);
    ((sum + 2) >> 2) as u8
}

/// Verifies a Stage-4 candidate `(dx, dy)` at seed `(sx, sy)`: tries exact
/// `TOL = 0` first (so translucent HUD scrolls and hint-less 2D diagonal pans
/// stay 100% bit-exact in both Lossless and Hybrid modes), escalating to
/// `TOL = HYBRID_DITHER_TOL` only when `allow_dither_tol` is `true` (Hybrid).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verify_stage4_candidate(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    sx: usize,
    sy: usize,
    dx: i32,
    dy: i32,
    excluded: &ExcludedRects,
    allow_dither_tol: bool,
) -> Option<(CopyRect, bool)> {
    if let Some(cr) =
        expand_and_verify_copy_rect::<0>(view, band_y0, band_y1, sx, sy, dx, dy, excluded, None)
    {
        return Some((cr, false));
    }
    if allow_dither_tol
        && let Some(cr) = expand_and_verify_copy_rect::<HYBRID_DITHER_TOL>(
            view, band_y0, band_y1, sx, sy, dx, dy, excluded, None,
        )
    {
        return Some((cr, true));
    }
    None
}

/// Fast luminance/chroma conservation pre-screen before Stage 4.
///
/// Samples up to `16 x 16 = 256` evenly spaced pixels across the active
/// `Stage4Cand` bounding box on active Tier-0 rows and compares shifted 32-bin
/// histograms (`v >> 3` and `(v + 4) >> 3`, eliminating bin-boundary jitter
/// from `±1..2` LSB dither) across `B`, `G`, and `R`. Bypasses regions with
/// fewer than 96 samples to avoid coarse sampling variance. A rigid translation
/// preserves the color distribution up to the exposed strip/HUD area, whereas
/// tab switches and popup open/close dialogs shift `> 40%` of at least one
/// channel's mass.
#[inline(never)]
fn stage4_hist_plausible(view: FrameView<'_>, grid: &Tier0Grid, cand: Stage4Cand) -> bool {
    let act_x0 = cand.act_x0 as usize;
    let act_w = (cand.act_x1 - cand.act_x0) as usize;
    let n_rows = grid.n_rows as usize;
    if act_w < 16 || n_rows == 0 {
        return true;
    }
    let mut act_ys = [0usize; MAX_TIER0_ROWS];
    let mut n_ay = 0usize;
    for ri in 0..n_rows {
        if grid.row_changed_mask[ri] != 0 {
            act_ys[n_ay] = grid.row_y(ri);
            n_ay += 1;
        }
    }
    if n_ay < 2 {
        return true;
    }
    let y_take = n_ay.min(16);
    let x_take = act_w.min(16);
    let mut xs = [0usize; 16];
    for (i, slot) in xs[..x_take].iter_mut().enumerate() {
        *slot = act_x0 + ((i * 2 + 1) * act_w) / (x_take * 2);
    }
    let mut hc_a = [[0u16; 32]; 3];
    let mut hp_a = [[0u16; 32]; 3];
    let mut hc_b = [[0u16; 32]; 3];
    let mut hp_b = [[0u16; 32]; 3];
    let mut total = 0u32;
    for yi in 0..y_take {
        let idx = if y_take == n_ay {
            yi
        } else {
            (yi * (n_ay - 1)) / (y_take - 1)
        };
        let y = act_ys[idx];
        let prow = view.prev_row(y);
        for &x in &xs[..x_take] {
            let c = view.curr.read(y, x);
            let p = prow[x];
            let cv = [c.0, c.1, c.2];
            let pv = [p.0, p.1, p.2];
            for ch in 0..3usize {
                hc_a[ch][(cv[ch] >> 3) as usize] += 1;
                hp_a[ch][(pv[ch] >> 3) as usize] += 1;
                hc_b[ch][(cv[ch].saturating_add(4) >> 3) as usize] += 1;
                hp_b[ch][(pv[ch].saturating_add(4) >> 3) as usize] += 1;
            }
            total += 1;
        }
    }
    if total < 96 {
        return true;
    }
    for ch in 0..3usize {
        let mut l1_a = 0u32;
        let mut l1_b = 0u32;
        for b in 0..32usize {
            l1_a += u32::from(hc_a[ch][b].abs_diff(hp_a[ch][b]));
            l1_b += u32::from(hc_b[ch][b].abs_diff(hp_b[ch][b]));
        }
        if l1_a.min(l1_b) * 5 > total * 4 {
            return false;
        }
    }
    true
}

/// Selects up to `MAX_S` spatially diverse, textured, changed `4-px` columns
/// inside `[inner_x0, inner_x1)` for `win_y0..win_y0 + wh`, returning the count
/// written into `out_xs`.
#[inline]
fn select_stage4a_strips(
    view: FrameView<'_>,
    inner_x0: usize,
    inner_x1: usize,
    win_y0: usize,
    wh: usize,
    out_xs: &mut [usize; 8],
) -> usize {
    const MAX_CAND: usize = 16;
    let span_x = inner_x1 - inner_x0;
    let n_cand = if span_x < 192 { 8 } else { MAX_CAND };
    let mut cand_xs = [0usize; MAX_CAND];
    for (i, slot) in cand_xs[..n_cand].iter_mut().enumerate() {
        *slot = inner_x0 + ((i * 2 + 1) * span_x) / (n_cand * 2);
    }
    let mut min_c = [255u8; MAX_CAND];
    let mut max_c = [0u8; MAX_CAND];
    let mut zs_sub = [0u32; MAX_CAND];
    let mut r = 0usize;
    let mut n_sub = 0u32;
    while r < wh {
        let y = win_y0 + r;
        let prow = view.prev_row(y);
        for c in 0..n_cand {
            let x = cand_xs[c];
            let cg = curr_strip4_green(view, y, x);
            let pg = prev_strip4_green(prow, x);
            min_c[c] = min_c[c].min(cg);
            max_c[c] = max_c[c].max(cg);
            zs_sub[c] += u32::from(cg.abs_diff(pg));
        }
        r += 4;
        n_sub += 1;
    }
    let mut passing = [0usize; MAX_CAND];
    let mut n_pass = 0usize;
    for c in 0..n_cand {
        if max_c[c].saturating_sub(min_c[c]) >= 16 && zs_sub[c] >= n_sub {
            passing[n_pass] = cand_xs[c];
            n_pass += 1;
        }
    }
    let out_len = out_xs.len();
    if n_pass <= out_len {
        out_xs[..n_pass].copy_from_slice(&passing[..n_pass]);
        n_pass
    } else {
        for (i, slot) in out_xs.iter_mut().enumerate() {
            let idx = (i * (n_pass - 1)) / (out_len - 1);
            *slot = passing[idx];
        }
        out_len
    }
}

/// Evaluates one `<= 64`-row vertical window for Stage-4a 1D projection SAD
/// across up to 8 spatially spread textured interior strips, returning
/// `Ok(Some((best_dy, second_dy, seed_x, seed_y)))` when a trimmed subset beats
/// `dy == 0` by `>= 2x`, `Ok(None)` when the window was active but rejected,
/// and `Err(())` when fewer than 2 textured changed strips were found.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn stage4a_eval_window(
    view: FrameView<'_>,
    inner_x0: usize,
    inner_x1: usize,
    win_y0: usize,
    win_h: usize,
    max_dy: usize,
) -> Result<Option<(i32, Option<i32>, usize, usize)>, ()> {
    const MAX_S: usize = 8;
    const MAX_WIN_H: usize = 64;
    const MAX_DY: usize = 128;
    const MAX_PREV: usize = MAX_WIN_H + 2 * MAX_DY;
    let wh = win_h.min(MAX_WIN_H);
    let mdy = max_dy.min(MAX_DY);
    if wh < 16 || mdy == 0 {
        return Err(());
    }

    let mut xs = [0usize; MAX_S];
    let n_act = select_stage4a_strips(view, inner_x0, inner_x1, win_y0, wh, &mut xs);
    if n_act < 2 {
        return Err(());
    }

    // Store signals column-major so each `dy` SAD scans contiguous rows.
    let mut curr_sig = [[0u8; MAX_WIN_H]; MAX_S];
    let mut prev_sig = [[0u8; MAX_PREV]; MAX_S];
    #[allow(clippy::needless_range_loop)]
    for r in 0..wh {
        let y = win_y0 + r;
        for s in 0..n_act {
            curr_sig[s][r] = curr_strip4_green(view, y, xs[s]);
        }
    }
    let prev_rows = wh + 2 * mdy;
    let prev_y0 = win_y0 - mdy;
    #[allow(clippy::needless_range_loop)]
    for pr in 0..prev_rows {
        let prow = view.prev_row(prev_y0 + pr);
        for s in 0..n_act {
            prev_sig[s][pr] = prev_strip4_green(prow, xs[s]);
        }
    }

    let mut zero_sads = [0u32; MAX_S];
    for s in 0..n_act {
        zero_sads[s] = sad_slice_u8(&curr_sig[s][..wh], &prev_sig[s][mdy..mdy + wh]);
    }
    let keep_k = (n_act / 2).max(2).min(n_act);
    let mut z_sorted = zero_sads;
    sort_small_u32(&mut z_sorted[..n_act]);
    let zero_trimmed: u32 = z_sorted[..keep_k].iter().sum();
    if zero_trimmed < (keep_k as u32) * (wh as u32) {
        return Ok(None);
    }

    let (mut best_dy, mut best_sad, mut best_strip) = (0i32, u32::MAX, 0usize);
    let (mut second_dy, mut second_sad) = (0i32, u32::MAX);
    let mut sorted = [0u32; MAX_S];

    for dy in -(mdy as i32)..=(mdy as i32) {
        if dy == 0 {
            continue;
        }
        let p_off = (mdy as isize - dy as isize) as usize;
        let mut min_s_val = u32::MAX;
        let mut min_s_idx = 0usize;
        let mut min_s_zero = 0u32;
        for s in 0..n_act {
            let acc = sad_slice_u8(&curr_sig[s][..wh], &prev_sig[s][p_off..p_off + wh]);
            sorted[s] = acc;
            if acc < min_s_val || (acc == min_s_val && zero_sads[s] > min_s_zero) {
                min_s_val = acc;
                min_s_idx = s;
                min_s_zero = zero_sads[s];
            }
        }
        sort_small_u32(&mut sorted[..n_act]);
        let trimmed: u32 = sorted[..keep_k].iter().sum();
        if trimmed < best_sad {
            if best_dy != 0 && best_dy.abs_diff(dy) > 2 {
                second_dy = best_dy;
                second_sad = best_sad;
            }
            best_sad = trimmed;
            best_dy = dy;
            best_strip = min_s_idx;
        } else if trimmed < second_sad && best_dy.abs_diff(dy) > 2 {
            second_sad = trimmed;
            second_dy = dy;
        }
    }

    let max_trimmed = (keep_k as u32) * (wh as u32) * 7;
    // Reject strictly periodic patterns (e.g. flipped checkerboards or stripes)
    // where multiple distinct offsets achieve the same near-zero SAD, without
    // discarding crisp minima on smooth gradients where `dy ± 3` is already small.
    let distinct_margin = (keep_k as u32 * wh as u32) / 4;
    if best_dy == 0
        || best_sad >= max_trimmed
        || best_sad * 2 >= zero_trimmed
        || second_sad <= best_sad.saturating_add(distinct_margin)
        || second_sad * 2 <= best_sad * 3
    {
        return Ok(None);
    }
    let sx = xs[best_strip];
    let mut sy = win_y0 + wh / 2;
    for r in 0..wh {
        let y = win_y0 + ((wh / 2 + r) % wh);
        if view.curr_px(y, sx) != view.prev_px(y, sx) {
            sy = y;
            break;
        }
    }
    let sec = (second_dy != 0 && second_sad < max_trimmed && second_sad * 2 < zero_trimmed)
        .then_some(second_dy);
    Ok(Some((best_dy, sec, sx, sy)))
}

/// Stage 4a: sparse 1D vertical projection SAD (`dy in [-128, +128] \ {0}`)
/// across up to 8 spatially spread textured strips with trimmed-mean robustness
/// against stationary translucent HUDs, sidebars, and `±1..2` LSB GPU dither.
#[inline(never)]
fn detect_stage4a_1d_proj_sad(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    cand: Stage4Cand,
    excluded: &ExcludedRects,
    allow_dither_tol: bool,
) -> Option<(CopyRect, bool)> {
    const WIN_H: usize = 48;
    let act_x0 = cand.act_x0 as usize;
    let act_x1 = cand.act_x1 as usize;
    let act_y0 = cand.act_y0 as usize;
    let act_y1 = cand.act_y1 as usize;
    let act_w = act_x1.saturating_sub(act_x0);
    let act_h = act_y1.saturating_sub(act_y0);
    if act_w < MIN_NARROW_COPY_DIM as usize || act_h < MIN_COPY_EXTENT as usize + 48 {
        return None;
    }
    let margin_x = (act_w / 16).min(32);
    let inner_x0 = act_x0 + margin_x;
    let inner_x1 = act_x1.saturating_sub(margin_x + 4);
    if inner_x1 <= inner_x0 + 8 {
        return None;
    }

    let band_h = band_y1 - band_y0;
    let max_dy = 128usize.min(band_h / 3).min(act_h / 2);
    if max_dy == 0 || band_h < 2 * max_dy + 24 {
        return None;
    }
    let win_h = WIN_H.min(band_h - 2 * max_dy);
    let lo_y = band_y0 + max_dy;
    let hi_y = band_y1 - max_dy - win_h;
    if lo_y > hi_y {
        return None;
    }
    let frac_y = |num: usize, den: usize| {
        (act_y0 + (act_h * num) / den)
            .saturating_sub(win_h / 2)
            .clamp(lo_y, hi_y)
    };
    let candidates = [
        frac_y(1, 3),
        frac_y(2, 3),
        frac_y(1, 2),
        frac_y(1, 6),
        frac_y(5, 6),
    ];
    let mut evaluated = 0usize;
    let mut tried = [usize::MAX; 5];
    let mut n_tried = 0usize;

    for wy0 in candidates {
        if tried[..n_tried]
            .iter()
            .any(|&p| p.abs_diff(wy0) < win_h / 2)
        {
            continue;
        }
        tried[n_tried] = wy0;
        n_tried += 1;
        let Ok(res) = stage4a_eval_window(view, inner_x0, inner_x1, wy0, win_h, max_dy) else {
            continue;
        };
        evaluated += 1;
        if let Some((dy0, dy1, sx, sy)) = res {
            if let Some(hit) = verify_stage4_candidate(
                view,
                band_y0,
                band_y1,
                sx,
                sy,
                0,
                dy0,
                excluded,
                allow_dither_tol,
            ) {
                return Some(hit);
            }
            if let Some(d2) = dy1
                && let Some(hit) = verify_stage4_candidate(
                    view,
                    band_y0,
                    band_y1,
                    sx,
                    sy,
                    0,
                    d2,
                    excluded,
                    allow_dither_tol,
                )
            {
                return Some(hit);
            }
        }
        if evaluated >= 2 {
            break;
        }
    }
    None
}

/// Sum of absolute differences of two equal-length byte slices (`len <= 256`),
/// accelerated with baseline SSE2 `psadbw` on `x86_64` and NEON `vabdq_u8` on
/// `aarch64` (bit-exact with scalar).
#[inline(always)]
pub(super) fn sad_slice_u8(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len());
    let len = a.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
    {
        use std::arch::x86_64::_mm_add_epi64;
        use std::arch::x86_64::_mm_cvtsi128_si32;
        use std::arch::x86_64::_mm_loadu_si128;
        use std::arch::x86_64::_mm_sad_epu8;
        use std::arch::x86_64::_mm_setzero_si128;
        use std::arch::x86_64::_mm_unpackhi_epi64;

        let mut i = 0usize;
        // SAFETY: `i + 16 <= len <= a.len().min(b.len())` and SSE2 is baseline on x86_64.
        let mut out = unsafe {
            let mut acc = _mm_setzero_si128();
            while i + 16 <= len {
                let va = _mm_loadu_si128(a.as_ptr().add(i).cast());
                let vb = _mm_loadu_si128(b.as_ptr().add(i).cast());
                acc = _mm_add_epi64(acc, _mm_sad_epu8(va, vb));
                i += 16;
            }
            let sum = _mm_add_epi64(acc, _mm_unpackhi_epi64(acc, acc));
            _mm_cvtsi128_si32(sum) as u32
        };
        while i < len {
            out += u32::from(a[i].abs_diff(b[i]));
            i += 1;
        }
        out
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        use std::arch::aarch64::vabdq_u8;
        use std::arch::aarch64::vaddvq_u32;
        use std::arch::aarch64::vdupq_n_u32;
        use std::arch::aarch64::vld1q_u8;
        use std::arch::aarch64::vpadalq_u16;
        use std::arch::aarch64::vpaddlq_u8;

        // SAFETY: `cfg(target_feature = "neon")` guarantees NEON is enabled.
        let mut acc = unsafe { vdupq_n_u32(0) };
        let mut i = 0usize;
        while i + 16 <= len {
            // SAFETY: `i + 16 <= len <= a.len().min(b.len())` and NEON is enabled.
            unsafe {
                let va = vld1q_u8(a.as_ptr().add(i));
                let vb = vld1q_u8(b.as_ptr().add(i));
                acc = vpadalq_u16(acc, vpaddlq_u8(vabdq_u8(va, vb)));
            }
            i += 16;
        }
        // SAFETY: `cfg(target_feature = "neon")` guarantees NEON is enabled.
        let mut out = unsafe { vaddvq_u32(acc) };
        while i < len {
            out += u32::from(a[i].abs_diff(b[i]));
            i += 1;
        }
        out
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2", not(miri)),
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
    )))]
    {
        let mut out = 0u32;
        for i in 0..len {
            out += u32::from(a[i].abs_diff(b[i]));
        }
        out
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`, `gw <= 16`, `out.len() >= gw * gh`,
/// and `[x0, x0 + gw * 8) x [y0, y0 + gh * 8)` lies in bounds of `view.curr`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn downsample_curr_8x_avx2(
    view: FrameView<'_>,
    x0: usize,
    y0: usize,
    gw: usize,
    gh: usize,
    out: &mut [u8],
) -> (u8, u8) {
    use std::arch::x86_64::_mm_add_epi64;
    use std::arch::x86_64::_mm_cvtsi128_si32;
    use std::arch::x86_64::_mm_unpackhi_epi64;
    use std::arch::x86_64::_mm256_add_epi64;
    use std::arch::x86_64::_mm256_and_si256;
    use std::arch::x86_64::_mm256_castsi256_si128;
    use std::arch::x86_64::_mm256_extracti128_si256;
    use std::arch::x86_64::_mm256_loadu_si256;
    use std::arch::x86_64::_mm256_sad_epu8;
    use std::arch::x86_64::_mm256_set1_epi32;
    use std::arch::x86_64::_mm256_setzero_si256;

    let row_px = gw * 8;
    let mut rbuf = [Vec4u8(0, 0, 0, 0); 128];
    let g_mask = _mm256_set1_epi32(0x0000_FF00u32 as i32);
    let zero = _mm256_setzero_si256();
    let (mut min_v, mut max_v) = (255u8, 0u8);
    for cy in 0..gh {
        let base_y = y0 + cy * 8;
        let mut accs = [zero; 16];
        for dy in 0..8usize {
            let row = &mut rbuf[..row_px];
            view.curr
                .sub_row(base_y + dy, x0, row_px)
                .copy_to_nonoverlapping(row);
            let rptr = row.as_ptr().cast::<u8>();
            for (cx, acc) in accs[..gw].iter_mut().enumerate() {
                // SAFETY: `cx < gw <= 16` implies `(cx + 1) * 32 <= row_px * 4`.
                let v = unsafe { _mm256_loadu_si256(rptr.add(cx * 32).cast()) };
                *acc = _mm256_add_epi64(*acc, _mm256_sad_epu8(_mm256_and_si256(v, g_mask), zero));
            }
        }
        let dst = &mut out[cy * gw..(cy + 1) * gw];
        for (slot, &acc) in dst.iter_mut().zip(accs[..gw].iter()) {
            let lo = _mm256_castsi256_si128(acc);
            let hi = _mm256_extracti128_si256::<1>(acc);
            let s2 = _mm_add_epi64(lo, hi);
            let s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
            let v = ((_mm_cvtsi128_si32(s1) as u32 + 32) >> 6) as u8;
            *slot = v;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    (min_v, max_v)
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`, `gw <= 40`, `gh >= 1`,
/// `out_stride >= gw`, `out.len() >= (gh - 1) * out_stride + gw`,
/// `x0 + gw * 8 <= stride_px`, and
/// `(y0 + gh * 8 - 1) * stride_px + x0 + gw * 8 <= prev.len()`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn downsample_prev_8x_strided_avx2(
    prev: &[Vec4u8],
    stride_px: usize,
    x0: usize,
    y0: usize,
    gw: usize,
    gh: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    use std::arch::x86_64::_mm_add_epi64;
    use std::arch::x86_64::_mm_cvtsi128_si32;
    use std::arch::x86_64::_mm_unpackhi_epi64;
    use std::arch::x86_64::_mm256_add_epi64;
    use std::arch::x86_64::_mm256_and_si256;
    use std::arch::x86_64::_mm256_castsi256_si128;
    use std::arch::x86_64::_mm256_extracti128_si256;
    use std::arch::x86_64::_mm256_loadu_si256;
    use std::arch::x86_64::_mm256_sad_epu8;
    use std::arch::x86_64::_mm256_set1_epi32;
    use std::arch::x86_64::_mm256_setzero_si256;

    let g_mask = _mm256_set1_epi32(0x0000_FF00u32 as i32);
    let zero = _mm256_setzero_si256();
    let prev_base = prev.as_ptr().cast::<u8>();
    let stride_bytes = stride_px * 4;
    let x0_bytes = x0 * 4;

    /// # Safety
    /// Caller must ensure the CPU supports `avx2`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn finish_cell(acc: std::arch::x86_64::__m256i) -> u8 {
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256::<1>(acc);
        let s2 = _mm_add_epi64(lo, hi);
        let s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
        ((_mm_cvtsi128_si32(s1) as u32 + 32) >> 6) as u8
    }

    for cy in 0..gh {
        let base_y = y0 + cy * 8;
        let dst = &mut out[cy * out_stride..cy * out_stride + gw];
        // SAFETY: Caller asserted `(y0 + gh * 8 - 1) * stride_px + x0 + gw * 8 <= prev.len()`.
        let row0 = unsafe { prev_base.add(base_y * stride_bytes + x0_bytes) };
        let mut cx = 0usize;
        while cx + 4 <= gw {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let col_off = cx * 32;
            for dy in 0..8usize {
                // SAFETY: `cx + 4 <= gw` and `dy < 8` lie strictly within `prev`.
                unsafe {
                    let p = row0.add(dy * stride_bytes + col_off);
                    let v0 = _mm256_loadu_si256(p.cast());
                    let v1 = _mm256_loadu_si256(p.add(32).cast());
                    let v2 = _mm256_loadu_si256(p.add(64).cast());
                    let v3 = _mm256_loadu_si256(p.add(96).cast());
                    a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(_mm256_and_si256(v0, g_mask), zero));
                    a1 = _mm256_add_epi64(a1, _mm256_sad_epu8(_mm256_and_si256(v1, g_mask), zero));
                    a2 = _mm256_add_epi64(a2, _mm256_sad_epu8(_mm256_and_si256(v2, g_mask), zero));
                    a3 = _mm256_add_epi64(a3, _mm256_sad_epu8(_mm256_and_si256(v3, g_mask), zero));
                }
            }
            dst[cx] = finish_cell(a0);
            dst[cx + 1] = finish_cell(a1);
            dst[cx + 2] = finish_cell(a2);
            dst[cx + 3] = finish_cell(a3);
            cx += 4;
        }
        while cx < gw {
            let mut a0 = zero;
            let col_off = cx * 32;
            for dy in 0..8usize {
                // SAFETY: `cx < gw` and `dy < 8` lie strictly within `prev`.
                unsafe {
                    let v0 = _mm256_loadu_si256(row0.add(dy * stride_bytes + col_off).cast());
                    a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(_mm256_and_si256(v0, g_mask), zero));
                }
            }
            dst[cx] = finish_cell(a0);
            cx += 1;
        }
    }
}

/// Downsamples a `gw x gh` (`gw <= 16`) grid of `8x8` pixel cells into 1-byte
/// green luma values using a full 64-pixel (`8x8`) box average per cell so odd
/// vertical shifts and non-multiple-of-8 2D shifts correlate without row-parity
/// or phase aliasing.
#[inline]
pub(super) fn downsample_curr_8x(
    view: FrameView<'_>,
    x0: usize,
    y0: usize,
    gw: usize,
    gh: usize,
    out: &mut [u8],
) -> (u8, u8) {
    assert!(gw <= 16 && out.len() >= gw * gh);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified CPU support; bounds asserted above.
        return unsafe { downsample_curr_8x_avx2(view, x0, y0, gw, gh, out) };
    }
    let row_px = gw * 8;
    let mut rbuf = [Vec4u8(0, 0, 0, 0); 128];
    let (mut min_v, mut max_v) = (255u8, 0u8);
    for cy in 0..gh {
        let base_y = y0 + cy * 8;
        let mut sums = [0u16; 16];
        for dy in 0..8usize {
            let row = &mut rbuf[..row_px];
            view.curr
                .sub_row(base_y + dy, x0, row_px)
                .copy_to_nonoverlapping(row);
            for (sum, chunk) in sums[..gw].iter_mut().zip(row.as_chunks::<8>().0) {
                let mut acc = 0u32;
                for px in chunk {
                    acc += u32::from(px.1);
                }
                *sum += acc as u16;
            }
        }
        let dst = &mut out[cy * gw..(cy + 1) * gw];
        for (slot, &sum) in dst.iter_mut().zip(sums[..gw].iter()) {
            let v = ((sum + 32) >> 6) as u8;
            *slot = v;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    (min_v, max_v)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn downsample_prev_8x_strided(
    view: FrameView<'_>,
    x0: usize,
    y0: usize,
    gw: usize,
    gh: usize,
    out: &mut [u8],
    out_stride: usize,
) {
    if gw == 0 || gh == 0 {
        return;
    }
    assert!(gw <= 40 && out_stride >= gw && out.len() >= (gh - 1) * out_stride + gw);
    let stride_px = view.curr.stride();
    let row_px = gw * 8;
    assert!(x0 + row_px <= stride_px);
    assert!((y0 + gh * 8 - 1) * stride_px + x0 + row_px <= view.prev.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified CPU support; bounds asserted above.
        unsafe {
            downsample_prev_8x_strided_avx2(view.prev, stride_px, x0, y0, gw, gh, out, out_stride);
        }
        return;
    }
    for cy in 0..gh {
        let base_y = y0 + cy * 8;
        let mut sums = [0u16; 40];
        for dy in 0..8usize {
            let span = &view.prev_row(base_y + dy)[x0..x0 + row_px];
            for (sum, chunk) in sums[..gw].iter_mut().zip(span.as_chunks::<8>().0) {
                let mut acc = 0u32;
                for px in chunk {
                    acc += u32::from(px.1);
                }
                *sum += acc as u16;
            }
        }
        let dst = &mut out[cy * out_stride..cy * out_stride + gw];
        for (slot, &sum) in dst.iter_mut().zip(sums[..gw].iter()) {
            *slot = ((sum + 32) >> 6) as u8;
        }
    }
}

#[inline(always)]
pub(super) fn sad_16x16_u8(
    curr: &[u8; 256],
    prev: &[u8],
    prev_w: usize,
    px: usize,
    py: usize,
) -> u32 {
    assert!((py + 15) * prev_w + px + 16 <= prev.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
    {
        use std::arch::x86_64::_mm_add_epi64;
        use std::arch::x86_64::_mm_cvtsi128_si32;
        use std::arch::x86_64::_mm_loadu_si128;
        use std::arch::x86_64::_mm_sad_epu8;
        use std::arch::x86_64::_mm_setzero_si128;
        use std::arch::x86_64::_mm_unpackhi_epi64;

        let c_ptr = curr.as_ptr();
        // SAFETY: Asserted `(py + 15) * prev_w + px + 16 <= prev.len()`, `curr.len() == 256`,
        // and SSE2 is baseline on x86_64.
        unsafe {
            let mut acc = _mm_setzero_si128();
            let p_ptr = prev.as_ptr().add(py * prev_w + px);
            for y in 0..16usize {
                let cv = _mm_loadu_si128(c_ptr.add(y * 16).cast());
                let pv = _mm_loadu_si128(p_ptr.add(y * prev_w).cast());
                acc = _mm_add_epi64(acc, _mm_sad_epu8(cv, pv));
            }
            let sum = _mm_add_epi64(acc, _mm_unpackhi_epi64(acc, acc));
            _mm_cvtsi128_si32(sum) as u32
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        use std::arch::aarch64::vabdq_u8;
        use std::arch::aarch64::vaddvq_u32;
        use std::arch::aarch64::vdupq_n_u32;
        use std::arch::aarch64::vld1q_u8;
        use std::arch::aarch64::vpadalq_u16;
        use std::arch::aarch64::vpaddlq_u8;

        let c_ptr = curr.as_ptr();
        // SAFETY: Asserted `(py + 15) * prev_w + px + 16 <= prev.len()`,
        // `curr.len() == 256`, and `cfg(target_feature = "neon")` guarantees NEON.
        unsafe {
            let mut acc = vdupq_n_u32(0);
            let p_ptr = prev.as_ptr().add(py * prev_w + px);
            for y in 0..16usize {
                let cv = vld1q_u8(c_ptr.add(y * 16));
                let pv = vld1q_u8(p_ptr.add(y * prev_w));
                acc = vpadalq_u16(acc, vpaddlq_u8(vabdq_u8(cv, pv)));
            }
            vaddvq_u32(acc)
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2", not(miri)),
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
    )))]
    {
        let mut acc = 0u32;
        for y in 0..16usize {
            let c_row = &curr[y * 16..y * 16 + 16];
            let p_off = (py + y) * prev_w + px;
            let p_row = &prev[p_off..p_off + 16];
            for x in 0..16usize {
                acc += u32::from(c_row[x].abs_diff(p_row[x]));
            }
        }
        acc
    }
}

enum Stage4bProbeOutcome {
    /// Block was flat or static and exited before touching the search halo.
    Skipped,
    /// Full halo search completed with no distinct minimum (e.g. tab switch or
    /// strictly periodic checkerboard); counts against the 2-probe fast-reject.
    Ambiguous,
    /// Full halo search found a distinct minimum at `(cdx, cdy)`.
    Hit {
        cdx: i32,
        cdy: i32,
        sad: u32,
        zero_sad: u32,
    },
}

/// Evaluates one `128x128` (`16x16` at 8x scale) 2D coarse ME probe at `(bx, by)`
/// over `[-r_cells, +r_cells]^2`.
#[inline(never)]
fn eval_stage4b_probe(
    view: FrameView<'_>,
    bx: usize,
    by: usize,
    r_cells: usize,
) -> Stage4bProbeOutcome {
    const MAX_R: usize = 12;
    const MAX_HALO: usize = 16 + 2 * MAX_R;
    // Fast 16-pixel `4x4` flat/static skip (~50 ns) before reading 64 KB.
    let (mut fmin_c, mut fmax_c) = (255u8, 0u8);
    let (mut fmin_p, mut fmax_p) = (255u8, 0u8);
    for gy in 0..4usize {
        let y = by + 16 + gy * 32;
        let prow = view.prev_row(y);
        for gx in 0..4usize {
            let x = bx + 16 + gx * 32;
            let cg = view.curr_green(y, x);
            let pg = prow[x].1;
            fmin_c = fmin_c.min(cg);
            fmax_c = fmax_c.max(cg);
            fmin_p = fmin_p.min(pg);
            fmax_p = fmax_p.max(pg);
        }
    }
    let mid_prow = view.prev_row(by + 64);
    for k in 0..4usize {
        let x = bx + 64 + k * 4;
        let cg = view.curr_green(by + 64, x);
        let pg = mid_prow[x].1;
        fmin_c = fmin_c.min(cg);
        fmax_c = fmax_c.max(cg);
        fmin_p = fmin_p.min(pg);
        fmax_p = fmax_p.max(pg);
    }
    if fmax_c - fmin_c <= 4 && fmax_p - fmin_p <= 4 && fmax_c.abs_diff(fmin_p) <= 4 {
        return Stage4bProbeOutcome::Skipped;
    }

    let r = r_cells.min(MAX_R);
    let halo_w = 16 + 2 * r;
    let mut curr_blk = [0u8; 256];
    let (min_v, max_v) = downsample_curr_8x(view, bx, by, 16, 16, &mut curr_blk);
    if max_v.saturating_sub(min_v) < 12 {
        return Stage4bProbeOutcome::Skipped;
    }
    // Skip 1D-only edges (e.g. horizontal dividers or vertical indent bars)
    // before reading the `320x320` halo: they slide ambiguously along their
    // flat axis.
    let (mut gx_sum, mut gy_sum) = (0u32, 0u32);
    for y in 0..16usize {
        let row = &curr_blk[y * 16..y * 16 + 16];
        for x in 0..15usize {
            gx_sum += u32::from(row[x].abs_diff(row[x + 1]));
        }
        if y < 15 {
            let next = &curr_blk[(y + 1) * 16..(y + 1) * 16 + 16];
            for x in 0..16usize {
                gy_sum += u32::from(row[x].abs_diff(next[x]));
            }
        }
    }
    if gx_sum < 60 || gy_sum < 60 {
        return Stage4bProbeOutcome::Skipped;
    }

    // Quick `dy == 0, dx == 0` static check before downsampling the halo border.
    let mut prev_blk = [0u8; 256];
    downsample_prev_8x_strided(view, bx, by, 16, 16, &mut prev_blk, 16);
    let zero_sad = sad_slice_u8(&curr_blk, &prev_blk);
    if zero_sad < 256 {
        return Stage4bProbeOutcome::Skipped;
    }

    let mut prev_halo = [0u8; MAX_HALO * MAX_HALO];
    let hx0 = bx - r * 8;
    let hy0 = by - r * 8;
    // Reuse the already-downsampled center `16x16` block instead of reading it twice.
    downsample_prev_8x_strided(view, hx0, hy0, halo_w, r, &mut prev_halo, halo_w);
    downsample_prev_8x_strided(view, hx0, by, r, 16, &mut prev_halo[r * halo_w..], halo_w);
    for cy in 0..16usize {
        let dst_off = (r + cy) * halo_w + r;
        prev_halo[dst_off..dst_off + 16].copy_from_slice(&prev_blk[cy * 16..cy * 16 + 16]);
    }
    downsample_prev_8x_strided(
        view,
        bx + 128,
        by,
        r,
        16,
        &mut prev_halo[r * halo_w + r + 16..],
        halo_w,
    );
    downsample_prev_8x_strided(
        view,
        hx0,
        by + 128,
        halo_w,
        r,
        &mut prev_halo[(r + 16) * halo_w..],
        halo_w,
    );

    let (mut best_sad, mut best_cdx, mut best_cdy) = (u32::MAX, 0i32, 0i32);
    let mut second_sad = u32::MAX;
    let r_i = r as i32;
    for cdy in -r_i..=r_i {
        let py = (r_i - cdy) as usize;
        for cdx in -r_i..=r_i {
            if cdx == 0 && cdy == 0 {
                continue;
            }
            let px = (r_i - cdx) as usize;
            let s = sad_16x16_u8(&curr_blk, &prev_halo, halo_w, px, py);
            if s < best_sad {
                if (best_cdx != 0 || best_cdy != 0)
                    && ((best_cdx - cdx).abs() > 1 || (best_cdy - cdy).abs() > 1)
                {
                    second_sad = second_sad.min(best_sad);
                }
                best_sad = s;
                best_cdx = cdx;
                best_cdy = cdy;
            } else if s < second_sad && ((best_cdx - cdx).abs() > 1 || (best_cdy - cdy).abs() > 1) {
                second_sad = s;
            }
        }
    }
    // Reject strictly periodic textures (e.g. flipped checkerboards) where
    // multiple distant coarse offsets tie at the same SAD, without discarding
    // smooth photographic gradients where `±2` cells differ by ~1-2 levels.
    if second_sad <= best_sad.saturating_add(64) {
        return Stage4bProbeOutcome::Ambiguous;
    }
    Stage4bProbeOutcome::Hit {
        cdx: best_cdx,
        cdy: best_cdy,
        sad: best_sad,
        zero_sad,
    }
}

/// Appends up to `limit` interior sample points from `[seed_bx, seed_bx + 128)
/// x [seed_by, seed_by + 128)` into `pts[..*n_pts]`, prioritizing 2D corners
/// (`dx_grad >= 8 && dy_grad >= 8`) so 1D horizontal/vertical edges cannot create
/// aperture ambiguity during `±8 px` 1x refinement.
#[inline]
fn append_stage4b_refine_pts(
    view: FrameView<'_>,
    seed_bx: usize,
    seed_by: usize,
    pts: &mut [(usize, usize, u8); 48],
    n_pts: &mut usize,
    limit: usize,
) {
    let target = (*n_pts + limit).min(pts.len());
    for pass in 0..2u8 {
        for gy in 0..15usize {
            let y = seed_by + 8 + gy * 8;
            for gx in 0..15usize {
                if *n_pts >= target {
                    return;
                }
                let x = seed_bx + 8 + gx * 8;
                let g = view.curr_green(y, x);
                let dx_g = g.abs_diff(view.curr_green(y, x + 2));
                let dy_g = g.abs_diff(view.curr_green(y + 2, x));
                let ok = if pass == 0 {
                    dx_g >= 8 && dy_g >= 8
                } else {
                    u16::from(dx_g) + u16::from(dy_g) >= 16
                        && pts[..*n_pts].iter().all(|&(px, py, _)| px != x || py != y)
                };
                if ok {
                    pts[*n_pts] = (x, y, g);
                    *n_pts += 1;
                }
            }
        }
    }
    for gy in 0..4usize {
        let y = seed_by + 16 + gy * 32;
        for gx in 0..8usize {
            if *n_pts >= target {
                return;
            }
            let x = seed_bx + 8 + gx * 16;
            if pts[..*n_pts].iter().all(|&(px, py, _)| px != x || py != y) {
                pts[*n_pts] = (x, y, view.curr_green(y, x));
                *n_pts += 1;
            }
        }
    }
}

/// Stage 4b: pre-screened multi-probe 2D coarse ME (`8x` luma blocks,
/// exhaustive `±96 px` search, `±8 px` 1x integer refinement) for hint-less
/// 2D diagonal pans and kinetic/keyboard panning. Rejects unrelated full-screen
/// changes after 3 ambiguous probes, 2 weak/disagreeing hits, or 3 pairwise
/// disagreeing hits, and stops early once 2 strong hits agree within `±1` cell.
#[inline(never)]
fn detect_stage4b_2d_coarse_me(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    cand: Stage4Cand,
    excluded: &ExcludedRects,
    allow_dither_tol: bool,
) -> Option<(CopyRect, bool)> {
    const BLK_PX: usize = 128;
    const MAX_R: usize = 12;
    let width = view.width();
    let act_x0 = cand.act_x0 as usize;
    let act_x1 = cand.act_x1 as usize;
    let act_y0 = cand.act_y0 as usize;
    let act_y1 = cand.act_y1 as usize;
    let act_w = act_x1.saturating_sub(act_x0);
    let act_h = act_y1.saturating_sub(act_y0);
    if act_w < 320 || act_h < 320 || cand.changed_nu < 8 {
        return None;
    }

    let r_cells = MAX_R
        .min((width.saturating_sub(BLK_PX)) / 16)
        .min(((band_y1 - band_y0).saturating_sub(BLK_PX)) / 16);
    if r_cells < 2 {
        return None;
    }
    let halo_pad = r_cells * 8;
    let min_bx = halo_pad;
    let max_bx = width.saturating_sub(BLK_PX + halo_pad);
    let min_by = band_y0 + halo_pad;
    let max_by = band_y1.saturating_sub(BLK_PX + halo_pad);
    if min_bx > max_bx || min_by > max_by {
        return None;
    }
    let rx0 = act_x0.clamp(min_bx, max_bx);
    let rx1 = act_x1.saturating_sub(BLK_PX).clamp(min_bx, max_bx);
    let ry0 = act_y0.clamp(min_by, max_by);
    let ry1 = act_y1.saturating_sub(BLK_PX).clamp(min_by, max_by);
    let span_x = rx1.saturating_sub(rx0);
    let span_y = ry1.saturating_sub(ry0);

    // Build up to 18 probe origins: 12 evenly distributed grid points plus up
    // to 6 spaced non-uniform Tier-0 cells when `changed_nu <= 256`. On sparse
    // frames (`changed_nu <= 128`, e.g. dark editors with wide blank margins),
    // try the non-uniform cells first so textured blocks are searched before
    // empty margins.
    const GRID_PCTS: [(usize, usize); 12] = [
        (20, 33),
        (75, 67),
        (20, 67),
        (75, 33),
        (45, 33),
        (45, 67),
        (8, 50),
        (33, 18),
        (60, 18),
        (33, 82),
        (60, 82),
        (88, 50),
    ];
    let mut probe_origins = [(0usize, 0usize); 18];
    let mut n_origins = 0usize;
    let push_origin = |origins: &mut [(usize, usize); 18], n: &mut usize, bx: usize, by: usize| {
        if *n < origins.len()
            && origins[..*n]
                .iter()
                .all(|&(px, py)| px.abs_diff(bx) >= 64 || py.abs_diff(by) >= 64)
        {
            origins[*n] = (bx, by);
            *n += 1;
        }
    };
    let push_nu_origins = |origins: &mut [(usize, usize); 18], n: &mut usize| {
        let limit = (*n + 6).min(origins.len());
        let step = (cand.changed_nu as usize / 6).max(1);
        let mut seen = 0usize;
        let mut next_pick = step / 2;
        for ri in 0..grid.n_rows as usize {
            let mut nm = grid.row_nu_mask[ri];
            let ry = grid.row_y(ri);
            while nm != 0 && *n < limit {
                let si = nm.trailing_zeros() as usize;
                nm ^= 1u32 << si;
                if seen == next_pick {
                    let bx = grid
                        .strip_x(si)
                        .saturating_sub(BLK_PX / 2)
                        .clamp(min_bx, max_bx);
                    let by = ry.saturating_sub(BLK_PX / 2).clamp(min_by, max_by);
                    push_origin(origins, n, bx, by);
                    next_pick += step;
                }
                seen += 1;
            }
        }
    };
    if cand.changed_nu <= 128 {
        push_nu_origins(&mut probe_origins, &mut n_origins);
    }
    for &(px_pct, py_pct) in &GRID_PCTS {
        let bx = (rx0 + (span_x * px_pct) / 100).clamp(min_bx, max_bx);
        let by = (ry0 + (span_y * py_pct) / 100).clamp(min_by, max_by);
        push_origin(&mut probe_origins, &mut n_origins, bx, by);
    }
    if cand.changed_nu > 128 && cand.changed_nu <= 256 {
        push_nu_origins(&mut probe_origins, &mut n_origins);
    }
    #[derive(Copy, Clone)]
    struct ProbeHit {
        cdx: i32,
        cdy: i32,
        sad: u32,
        zero_sad: u32,
        bx: usize,
        by: usize,
        strong: bool,
    }
    let mut results = [ProbeHit {
        cdx: 0,
        cdy: 0,
        sad: 0,
        zero_sad: 0,
        bx: 0,
        by: 0,
        strong: false,
    }; 6];
    let mut n_res = 0usize;
    let mut searched_probes = 0usize;
    let mut strong_hits = 0usize;

    for &(bx, by) in &probe_origins[..n_origins] {
        match eval_stage4b_probe(view, bx, by, r_cells) {
            Stage4bProbeOutcome::Skipped => continue,
            Stage4bProbeOutcome::Ambiguous => {
                searched_probes += 1;
            },
            Stage4bProbeOutcome::Hit {
                cdx,
                cdy,
                sad,
                zero_sad,
            } => {
                searched_probes += 1;
                // Allow higher absolute SAD on high-contrast content shifted by a
                // half-cell phase (`dx % 8 == 4`) when the ratio against `zero_sad` is crisp.
                let is_strong = (sad < 256 * 12 && sad * 5 < zero_sad * 3)
                    || (sad < 256 * 28 && sad * 3 < zero_sad);
                if is_strong {
                    strong_hits += 1;
                }
                let hit = ProbeHit {
                    cdx,
                    cdy,
                    sad,
                    zero_sad,
                    bx,
                    by,
                    strong: is_strong,
                };
                // Early accept once either 2 strong hits or 3 moderate hits
                // (`sad / zero_sad < 0.8`, matching post-loop `mod_votes >= 3`
                // on half-cell-phase shifts) agree within `±1` cell.
                let is_moderate = sad * 5 < zero_sad * 4;
                let early_accept = (is_strong
                    && strong_hits >= 2
                    && results[..n_res]
                        .iter()
                        .any(|p| p.strong && (p.cdx - cdx).abs() <= 1 && (p.cdy - cdy).abs() <= 1))
                    || (is_moderate
                        && results[..n_res]
                            .iter()
                            .filter(|p| {
                                p.sad * 5 < p.zero_sad * 4
                                    && (p.cdx - cdx).abs() <= 1
                                    && (p.cdy - cdy).abs() <= 1
                            })
                            .count()
                            >= 2);
                results[n_res] = hit;
                n_res += 1;
                if early_accept {
                    break;
                }
            },
        }
        // Fast reject unrelated dense redraws (`tab_switch`, `popup_open`):
        // - 3 searched probes with zero distinct hits (`Ambiguous` only),
        // - 2 hits with no strong anchor that disagree or are too weak,
        // - 3 hits with zero agreeing pairs within `±1` cell.
        if searched_probes == 3 && n_res == 0 {
            return None;
        }
        if n_res == 2 && strong_hits == 0 {
            let two_agree_moderate = (results[0].cdx - results[1].cdx).abs() <= 1
                && (results[0].cdy - results[1].cdy).abs() <= 1
                && results[0].sad * 5 < results[0].zero_sad * 4
                && results[1].sad * 5 < results[1].zero_sad * 4;
            if !two_agree_moderate {
                return None;
            }
        }
        if n_res == 3 {
            let mut any_pair = false;
            for i in 0..3usize {
                for j in (i + 1)..3usize {
                    if results[i].sad < results[i].zero_sad
                        && results[j].sad < results[j].zero_sad
                        && (results[i].cdx - results[j].cdx).abs() <= 1
                        && (results[i].cdy - results[j].cdy).abs() <= 1
                    {
                        any_pair = true;
                    }
                }
            }
            if !any_pair {
                return None;
            }
        }
        if searched_probes == results.len() || n_res == results.len() {
            break;
        }
    }
    if n_res == 0 || (strong_hits == 0 && n_res < 3) {
        return None;
    }

    // Consensus vote across probes with `sad < zero_sad` within `±1` coarse cell
    // (`±8 px`). Accepts either `>= 1` strong anchor with `>= 2` agreeing probes
    // (or 1 very strong solo probe) or `>= 3` agreeing moderate probes
    // (`sad / zero_sad < 0.8`) for high-frequency half-cell-phase shifts.
    let (mut best_votes, mut best_strong_votes, mut cons_dx, mut cons_dy) =
        (0usize, 0usize, 0i32, 0i32);
    let (mut seed_bx, mut seed_by, mut seed_zero) = (0usize, 0usize, 0u32);
    for i in 0..n_res {
        let anchor_ok =
            results[i].strong || (strong_hits == 0 && results[i].sad * 5 < results[i].zero_sad * 4);
        if !anchor_ok {
            continue;
        }
        let (dx_i, dy_i) = (results[i].cdx, results[i].cdy);
        let mut votes = 0usize;
        let mut s_votes = 0usize;
        let mut mod_votes = 0usize;
        let mut max_z = 0u32;
        let (mut sbx, mut sby) = (results[i].bx, results[i].by);
        for p in &results[..n_res] {
            if p.sad < p.zero_sad && (dx_i - p.cdx).abs() <= 1 && (dy_i - p.cdy).abs() <= 1 {
                votes += 1;
                s_votes += usize::from(p.strong);
                mod_votes += usize::from(p.sad * 5 < p.zero_sad * 4);
                if p.zero_sad > max_z {
                    max_z = p.zero_sad;
                    sbx = p.bx;
                    sby = p.by;
                }
            }
        }
        let eligible = s_votes >= 1 || mod_votes >= 3;
        if eligible && (s_votes, votes, max_z) > (best_strong_votes, best_votes, seed_zero) {
            best_strong_votes = s_votes;
            best_votes = votes;
            cons_dx = dx_i;
            cons_dy = dy_i;
            seed_zero = max_z;
            seed_bx = sbx;
            seed_by = sby;
        }
    }
    let solo_ok = n_res == 1 && results[0].strong && results[0].sad * 4 < results[0].zero_sad;
    let need_votes = if best_strong_votes >= 1 { 2 } else { 3 };
    if best_votes < need_votes && !solo_ok {
        return None;
    }

    // Exhaustive `±8 px` 1x integer refinement across up to 48 high-contrast 2D
    // corner pixels drawn evenly from ALL agreeing probes so a single 1D-striped
    // probe cannot trigger an aperture-problem false minimum.
    let (fx0, fy0) = (cons_dx * 8, cons_dy * 8);
    let mut pts = [(0usize, 0usize, 0u8); 48];
    let mut n_pts = 0usize;
    let per_probe = (pts.len() / best_votes.max(1)).max(8);
    append_stage4b_refine_pts(view, seed_bx, seed_by, &mut pts, &mut n_pts, per_probe);
    for p in &results[..n_res] {
        if n_pts >= pts.len() {
            break;
        }
        if (p.bx != seed_bx || p.by != seed_by)
            && p.sad < p.zero_sad
            && (cons_dx - p.cdx).abs() <= 1
            && (cons_dy - p.cdy).abs() <= 1
        {
            append_stage4b_refine_pts(view, p.bx, p.by, &mut pts, &mut n_pts, per_probe);
        }
    }
    let (mut best_f, mut fdx, mut fdy) = (u32::MAX, fx0, fy0);
    let min_valid = (n_pts * 3) / 4;
    for dy in (fy0 - 8)..=(fy0 + 8) {
        for dx in (fx0 - 8)..=(fx0 + 8) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let (mut s, mut valid) = (0u32, 0usize);
            for &(x, y, cg) in &pts[..n_pts] {
                let sx = x as isize - dx as isize;
                let sy = y as isize - dy as isize;
                if sx >= 0
                    && (sx as usize) < width
                    && sy >= band_y0 as isize
                    && (sy as usize) < band_y1
                {
                    let pg = view.prev_row(sy as usize)[sx as usize].1;
                    s += u32::from(cg.abs_diff(pg));
                    valid += 1;
                }
            }
            if valid >= min_valid && s < best_f {
                best_f = s;
                fdx = dx;
                fdy = dy;
            }
        }
    }
    if best_f == u32::MAX {
        return None;
    }

    let (sx, sy) = (pts[0].0, pts[0].1);
    verify_stage4_candidate(
        view,
        band_y0,
        band_y1,
        sx,
        sy,
        fdx,
        fdy,
        excluded,
        allow_dither_tol,
    )
}

/// Cold Stage-4 tolerance-assisted fallback invoked ONLY when exact Stages 1–3
/// return empty on a dense-dirty band. Runs Stage 4a (1D vertical projection
/// SAD) first and Stage 4b (2D coarse ME) second (also trying Stage 4b when
/// Stage 4a covers `< 50%` of the dirty bbox so a small vertical banner match
/// cannot shadow a full-frame diagonal pan).
#[cold]
#[inline(never)]
fn detect_stage4_tolerant_fallback(
    view: FrameView<'_>,
    band_y0: usize,
    band_y1: usize,
    grid: &Tier0Grid,
    allow_dither_tol: bool,
    out: &mut Vec<CopyRect>,
    dither_tol_mask: &mut u8,
) {
    if out.len() >= MAX_COPY_RECTS {
        return;
    }
    let Some(cand) = build_stage4_cand(grid, view.width(), band_y0, band_y1) else {
        return;
    };
    if !stage4_hist_plausible(view, grid, cand) {
        return;
    }
    let excluded = ExcludedRects::from_copy_rects(out);
    let cand_area = u64::from(cand.act_x1 - cand.act_x0) * u64::from(cand.act_y1 - cand.act_y0);
    let mut hit =
        detect_stage4a_1d_proj_sad(view, band_y0, band_y1, cand, &excluded, allow_dither_tol);
    if hit.is_none_or(|(cr, _)| cr.area().saturating_mul(2) < cand_area)
        && let Some(hit2) = detect_stage4b_2d_coarse_me(
            view,
            band_y0,
            band_y1,
            grid,
            cand,
            &excluded,
            allow_dither_tol,
        )
        && hit.is_none_or(|(cr1, _)| hit2.0.area() > cr1.area())
    {
        hit = Some(hit2);
    }
    if let Some((cr, used_tol)) = hit {
        let idx = out.len();
        out.push(cr);
        if used_tol {
            assert!(
                allow_dither_tol,
                "tolerant CopyRect emitted with allow_dither_tol == false."
            );
            *dither_tol_mask |= 1u8 << idx;
        }
    }
}

struct DetectCopyRectsInBand<'a, const HAS_ALPHA: bool> {
    curr: ImagePointer<'a, Vec4u8>,
    prev: &'a [Vec4u8],
    band_y0: usize,
    band_y1: usize,
    hints: &'a FrameHints,
    allow_dither_tol: bool,
    out: &'a mut Vec<CopyRect>,
    dither_tol_mask: &'a mut u8,
}

impl<const HAS_ALPHA: bool> WithRowKernel for DetectCopyRectsInBand<'_, HAS_ALPHA> {
    type Output = BandActivityMasks;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> BandActivityMasks {
        detect_copy_rects_in_band_with::<K, HAS_ALPHA>(
            kernel,
            self.curr,
            self.prev,
            self.band_y0,
            self.band_y1,
            self.hints,
            self.allow_dither_tol,
            self.out,
            self.dither_tol_mask,
        )
    }
}

#[inline]
fn containing_band(active_bands: &[RowBand], y0: u32, y1: u32) -> Option<(usize, usize)> {
    active_bands
        .iter()
        .find(|b| y0 >= b.y0 && y1 <= b.y1)
        .map(|b| (b.y0 as usize, b.y1 as usize))
}

/// Returns `true` when `footprints` already explain the frame (covering
/// `>= 65%` of frame area or leaving `< 2` changed points on a sparse 4x4 grid
/// outside `footprints`), allowing Fast-path 0 to skip general search.
#[inline]
fn footprints_explain_frame<const TOL: u8>(
    view: FrameView<'_>,
    active_bands: &[RowBand],
    footprints: &ExcludedRects,
) -> bool {
    let width = view.width();
    let height = view.height();
    let has_alpha = view.has_alpha();
    let covered: u64 = footprints
        .as_slice()
        .iter()
        .map(|r| u64::from(r.w) * u64::from(r.h))
        .sum();
    if covered * 100 >= (width as u64 * height as u64) * 65 {
        return true;
    }
    let mut changed = 0usize;
    for b in active_bands {
        let bh = (b.y1 - b.y0) as usize;
        if bh < 32 {
            continue;
        }
        for gy in 0..4usize {
            let y = b.y0 as usize + ((gy * 2 + 1) * bh) / 8;
            for gx in 0..4usize {
                let x = ((gx * 2 + 1) * width) / 8;
                if !footprints.contains_pt(x, y)
                    && !px_eq_tol::<TOL>(view.curr_px(y, x), view.prev_px(y, x), has_alpha)
                {
                    changed += 1;
                    if changed >= 2 {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Probes nearby `±1..=32` px 1D deltas around a remembered pure-vertical or
/// pure-horizontal [`CopyRect`] within its pane footprint `fp`.
#[inline(never)]
fn probe_nearby_1d_copy_rect(
    view: FrameView<'_>,
    by0: usize,
    by1: usize,
    cr: CopyRect,
    fp: TileRect,
) -> Option<CopyRect> {
    let width = view.width();
    let is_vert = cr.is_pure_vertical();
    let (px0, px1) = (fp.x as usize, (fp.x + fp.w) as usize);
    // Snap remembered vertical pane bounds within 16 px of band edges so
    // previously blank margin rows do not leak dirty edge strips.
    let (fy0, fy1) = (fp.y as usize, (fp.y + fp.h) as usize);
    let py0 = if is_vert && fy0.saturating_sub(by0) <= 16 {
        by0
    } else {
        fy0
    };
    let py1 = if is_vert && by1.saturating_sub(fy1) <= 16 {
        by1
    } else {
        fy1
    };
    if px1 - px0 < 4 || py1 <= py0 {
        return None;
    }
    let (sx_mid, sy_mid) = ((px0 + px1) / 2, (py0 + py1) / 2);
    let (x_lo, x_hi) = (px0 as isize, (px1 - 4) as isize);
    let (y_lo, y_hi) = (py0.max(by0) as isize, (py1.min(by1) - 1) as isize);

    let mut seed = None;
    'find_nu: for oy in [0isize, -24, 24, -64, 64, -128, 128] {
        let yy = (sy_mid as isize + oy).clamp(y_lo, y_hi) as usize;
        for ox in [0isize, -64, 64, -160, 160, -320, 320] {
            let xx = (sx_mid as isize + ox).clamp(x_lo, x_hi) as usize;
            let px = std::array::from_fn::<_, 4, _>(|k| view.curr_px(yy, xx + k));
            if ((px[1] ^ px[0]) | (px[2] ^ px[0]) | (px[3] ^ px[0])) != 0
                && (px[0] != view.prev_px(yy, xx) || px[2] != view.prev_px(yy, xx + 2))
            {
                seed = Some((xx, yy, px));
                break 'find_nu;
            }
        }
    }
    let (probe_x, probe_y, cpx) = seed?;
    let (orig_delta, pane_span) = if is_vert {
        (cr.dy() as i32, py1 - py0)
    } else {
        (cr.dx() as i32, px1 - px0)
    };

    for step in 1i32..=32 {
        for cand_d in [orig_delta + step, orig_delta - step] {
            let shift = cand_d.unsigned_abs() as usize;
            if shift == 0 || shift >= pane_span || pane_span - shift < MIN_COPY_EXTENT as usize {
                continue;
            }
            let (s0, d0) = if cand_d < 0 { (shift, 0) } else { (0, shift) };
            let ext = (pane_span - shift) as u32;
            let (sx, sy, cand_cr) = if is_vert {
                let sy = probe_y as isize - cand_d as isize;
                if sy < by0 as isize || sy >= by1 as isize {
                    continue;
                }
                (
                    probe_x,
                    sy as usize,
                    CopyRect {
                        src_x: cr.dst_x,
                        src_y: (py0 + s0) as u32,
                        dst_x: cr.dst_x,
                        dst_y: (py0 + d0) as u32,
                        w: cr.w,
                        h: ext,
                    },
                )
            } else {
                let sx = probe_x as isize - cand_d as isize;
                if sx < 0 || (sx as usize) + 4 > width {
                    continue;
                }
                (
                    sx as usize,
                    probe_y,
                    CopyRect {
                        src_x: (px0 + s0) as u32,
                        src_y: cr.dst_y,
                        dst_x: (px0 + d0) as u32,
                        dst_y: cr.dst_y,
                        w: ext,
                        h: cr.h,
                    },
                )
            };
            if cand_cr.area() >= MIN_COPY_AREA
                && (0..4).all(|k| view.prev_px(sy, sx + k) == cpx[k])
                && score_remembered_copy_rect::<0>(view, cand_cr).is_some()
            {
                return Some(cand_cr);
            }
        }
    }
    None
}

/// Fast-path 0a: verifies remembered `last_copy_rects` (exact, drag continuation,
/// nearby ±32 px 1D smooth-scroll deltas, and Hybrid-only `±HYBRID_DITHER_TOL`
/// continuation) in ~300-800 ns.
#[inline(never)]
fn try_last_copy_rects(
    view: FrameView<'_>,
    active_bands: &[RowBand],
    last_rects: &[CopyRect],
    allow_dither_tol: bool,
    out: &mut Vec<CopyRect>,
    dither_tol_mask: &mut u8,
) -> bool {
    let width = view.width();
    let height = view.height();
    let mut footprints = ExcludedRects::from_copy_rects(&[]);
    for &cr in last_rects {
        let fp = cr.footprint();
        let Some((by0, by1)) = containing_band(active_bands, fp.y, fp.y + fp.h) else {
            continue;
        };
        if footprints.overlaps(fp) {
            continue;
        }
        let exact = score_remembered_copy_rect::<0>(view, cr);
        let mut used_tol = false;
        let chosen = if exact.is_some_and(|s| s >= 248 || last_rects.len() > 1) {
            Some(cr)
        } else if last_rects.len() == 1 {
            // Compare drag continuation (`src = cr.dst, dst = cr.dst + delta`) against
            // a partial `< 97%` exact match so dragged floating panels track cleanly
            // instead of sticking to an overlapping prior position.
            let dragged = u32::try_from(i64::from(cr.dst_x) + cr.dx())
                .ok()
                .zip(u32::try_from(i64::from(cr.dst_y) + cr.dy()).ok())
                .filter(|&(nx, ny)| {
                    u64::from(nx) + u64::from(cr.w) <= width as u64
                        && u64::from(ny) + u64::from(cr.h) <= height as u64
                })
                .map(|(nx, ny)| CopyRect {
                    src_x: cr.dst_x,
                    src_y: cr.dst_y,
                    dst_x: nx,
                    dst_y: ny,
                    w: cr.w,
                    h: cr.h,
                })
                .filter(|d| {
                    let dfp = d.footprint();
                    containing_band(active_bands, dfp.y, dfp.y + dfp.h).is_some()
                        && !footprints.overlaps(dfp)
                });
            if let Some(d) = dragged
                && let Some(ds) = score_remembered_copy_rect::<0>(view, d)
                && ds > exact.unwrap_or(0)
            {
                Some(d)
            } else if exact.is_some() {
                Some(cr)
            } else if cr.is_pure_vertical() || cr.is_pure_horizontal() {
                probe_nearby_1d_copy_rect(view, by0, by1, cr, fp).or_else(|| {
                    if allow_dither_tol
                        && score_remembered_copy_rect::<HYBRID_DITHER_TOL>(view, cr).is_some()
                    {
                        used_tol = true;
                        Some(cr)
                    } else {
                        None
                    }
                })
            } else if allow_dither_tol
                && score_remembered_copy_rect::<HYBRID_DITHER_TOL>(view, cr).is_some()
            {
                used_tol = true;
                Some(cr)
            } else {
                None
            }
        } else if allow_dither_tol
            && score_remembered_copy_rect::<HYBRID_DITHER_TOL>(view, cr).is_some()
        {
            used_tol = true;
            Some(cr)
        } else {
            None
        };
        if let Some(c) = chosen {
            let idx = out.len();
            footprints.push(c.footprint());
            out.push(c);
            if used_tol {
                *dither_tol_mask |= 1u8 << idx;
            }
        }
    }
    if out.is_empty() {
        return false;
    }
    if *dither_tol_mask != 0 {
        footprints_explain_frame::<HYBRID_DITHER_TOL>(view, active_bands, &footprints)
    } else {
        footprints_explain_frame::<0>(view, active_bands, &footprints)
    }
}

/// Fast-path 0b: verifies an advisory pixel-space [`TranslationHint`] against
/// live pixels before falling back to general detection.
#[inline(never)]
fn try_translation_hint(
    view: FrameView<'_>,
    active_bands: &[RowBand],
    hint: TranslationHint,
    out: &mut Vec<CopyRect>,
) -> bool {
    let width = view.width();
    let height = view.height();
    let Some((dx, dy)) = hint.delta_px.filter(|&(dx, dy)| dx != 0 || dy != 0) else {
        return false;
    };
    let (fx, fy) = hint
        .focus_px
        .filter(|&(x, y)| (x as usize) < width && (y as usize) < height)
        .map_or((width / 2, height / 2), |(x, y)| (x as usize, y as usize));
    let Some((by0, by1)) = active_bands
        .iter()
        .find(|b| fy >= b.y0 as usize && fy < b.y1 as usize)
        .map(|b| (b.y0 as usize, b.y1 as usize))
        .filter(|&(y0, y1)| {
            let bh = y1.saturating_sub(y0);
            bh >= MIN_NARROW_COPY_DIM as usize && bh.max(width) >= MIN_LONG_COPY_DIM as usize
        })
    else {
        return false;
    };

    let mut excluded = ExcludedRects::from_copy_rects(out);
    for (cx, cy) in [
        (fx, fy),
        (
            (fx + 128).min(width.saturating_sub(8)),
            (fy + 128).min(by1.saturating_sub(1)),
        ),
        (fx.saturating_sub(128), fy.saturating_sub(128).max(by0)),
    ] {
        let (px, py) = (cx as isize - dx as isize, cy as isize - dy as isize);
        if px < 0 || (px as usize) >= width || py < by0 as isize || (py as usize) >= by1 {
            continue;
        }
        if wide_confirm_2d(view, by0, by1, cx, cy, px as usize, py as usize)
            && let Some(cr) =
                expand_and_verify_copy_rect::<0>(view, by0, by1, cx, cy, dx, dy, &excluded, None)
        {
            excluded.push(cr.footprint());
            out.push(cr);
            return footprints_explain_frame::<0>(view, active_bands, &excluded);
        }
    }
    false
}

/// Detects profitable 2D copy-rect blits and coarse Tier-0 dirty-band masks
/// using an explicit SIMD `tier`, optional per-surface `last_copy_rects`
/// memory, advisory `hints`, and Hybrid-only `allow_dither_tol` flag.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn detect_copy_rects_outcome_with_last_hints_and_tier(
    curr: BufferPointer<u8>,
    prev_shadow: &[u8],
    metadata: BufferMetadata,
    bands: Option<&[RowBand]>,
    last_copy_rects: Option<&LastCopyRects>,
    hints: FrameHints,
    allow_dither_tol: bool,
    tier: arch::Tier,
) -> CopyRectDetectOutcome {
    let Some(byte_len) = metadata.validate().ok().and_then(|p| p.checked_mul(4)) else {
        return CopyRectDetectOutcome::default();
    };
    let (width, height) = (metadata.width as usize, metadata.height as usize);
    if curr.len() < byte_len
        || prev_shadow.len() < byte_len
        || width < THIN_HSHIFT_MIN_W
        || height == 0
    {
        return CopyRectDetectOutcome::default();
    }
    let stride_px = (metadata.stride as usize) / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    let aos = curr.split_at(byte_len).0.cast::<Vec4u8>();
    let curr_img = ImagePointer::new(aos, width, height, stride_px);
    let prev: &[Vec4u8] = bytemuck::cast_slice(&prev_shadow[..byte_len]);
    let view = FrameView::new(curr_img, prev, has_alpha);

    let full_band = [RowBand {
        y0: 0,
        y1: height as u32,
    }];
    let active_bands = bands.unwrap_or(&full_band);
    let mut copy_rects = Vec::new();
    let mut dense_dirty_bands = 0u64;
    let mut full_cand_bands = 0u64;
    let mut dither_tol_mask = 0u8;

    // Fast-path 0: zero cost on non-scroll sessions (single predictable branch).
    let remembered = last_copy_rects
        .map(|l| l.as_slice_for(metadata.width as u32, metadata.height as u32))
        .unwrap_or(&[]);
    let fast_done = (!remembered.is_empty()
        && try_last_copy_rects(
            view,
            active_bands,
            remembered,
            allow_dither_tol,
            &mut copy_rects,
            &mut dither_tol_mask,
        ))
        || hints.translation.is_some_and(|h| {
            copy_rects.len() < MAX_COPY_RECTS
                && try_translation_hint(view, active_bands, h, &mut copy_rects)
        });

    if !fast_done {
        for band in active_bands {
            let (y0, y1) = (band.y0 as usize, band.y1 as usize);
            if y0 >= y1 || y1 > height {
                continue;
            }
            let band_h = y1 - y0;
            if band_h < MIN_NARROW_COPY_DIM as usize
                || width < MIN_NARROW_COPY_DIM as usize
                || band_h.max(width) < MIN_LONG_COPY_DIM as usize
            {
                if band_h <= THIN_HSHIFT_MAX_H && width >= THIN_HSHIFT_MIN_W {
                    detect_thin_hshift_in_thin_band(view, y0, y1, &mut copy_rects);
                }
                if copy_rects.len() >= MAX_COPY_RECTS {
                    break;
                }
                continue;
            }
            let masks = if has_alpha {
                tier.dispatch_out_of_line(DetectCopyRectsInBand::<true> {
                    curr: curr_img,
                    prev,
                    band_y0: y0,
                    band_y1: y1,
                    hints: &hints,
                    allow_dither_tol,
                    out: &mut copy_rects,
                    dither_tol_mask: &mut dither_tol_mask,
                })
            } else {
                tier.dispatch_out_of_line(DetectCopyRectsInBand::<false> {
                    curr: curr_img,
                    prev,
                    band_y0: y0,
                    band_y1: y1,
                    hints: &hints,
                    allow_dither_tol,
                    out: &mut copy_rects,
                    dither_tol_mask: &mut dither_tol_mask,
                })
            };
            dense_dirty_bands |= masks.dense_dirty;
            full_cand_bands |= masks.full_cand;
            if copy_rects.len() >= MAX_COPY_RECTS {
                break;
            }
        }
    }

    assert!(
        validate_copy_rects(&copy_rects, metadata.width as u32, metadata.height as u32).is_ok(),
        "detector emitted invalid CopyRects: {copy_rects:?}"
    );
    CopyRectDetectOutcome {
        copy_rects,
        dense_dirty_bands,
        full_cand_bands,
        dither_tol_mask,
    }
}

#[cfg(all(test, not(miri)))]
pub(super) fn detect_copy_rects_with_tier(
    curr: BufferPointer<u8>,
    prev_shadow: &[u8],
    metadata: BufferMetadata,
    bands: Option<&[RowBand]>,
    hints: FrameHints,
    tier: arch::Tier,
) -> Vec<CopyRect> {
    detect_copy_rects_outcome_with_last_hints_and_tier(
        curr,
        prev_shadow,
        metadata,
        bands,
        None,
        hints,
        false,
        tier,
    )
    .copy_rects
}

/// Detects profitable 2D copy-rect blits and coarse Tier-0 dirty-band masks
/// using optional per-surface `last_copy_rects` memory, advisory `hints`, and
/// Hybrid-only `allow_dither_tol` flag.
#[inline(never)]
pub(super) fn detect_copy_rects_outcome_with_last_and_hints(
    curr: BufferPointer<u8>,
    prev_shadow: &[u8],
    metadata: BufferMetadata,
    bands: Option<&[RowBand]>,
    last_copy_rects: Option<&LastCopyRects>,
    hints: FrameHints,
    allow_dither_tol: bool,
) -> CopyRectDetectOutcome {
    detect_copy_rects_outcome_with_last_hints_and_tier(
        curr,
        prev_shadow,
        metadata,
        bands,
        last_copy_rects,
        hints,
        allow_dither_tol,
        arch::Tier::detect(),
    )
}

/// Detects profitable 2D copy-rect blits using optional per-surface
/// `last_copy_rects` memory and advisory `hints`.
#[inline(never)]
pub(super) fn detect_copy_rects_with_last_and_hints(
    curr: BufferPointer<u8>,
    prev_shadow: &[u8],
    metadata: BufferMetadata,
    bands: Option<&[RowBand]>,
    last_copy_rects: Option<&LastCopyRects>,
    hints: FrameHints,
) -> Vec<CopyRect> {
    detect_copy_rects_outcome_with_last_and_hints(
        curr,
        prev_shadow,
        metadata,
        bands,
        last_copy_rects,
        hints,
        false,
    )
    .copy_rects
}

/// Detects profitable 2D copy-rect blits between `prev_shadow` and `curr`
/// within `bands` (or the full frame when `bands` is `None`), using optional
/// advisory pixel-space `hints`.
#[instrument(skip_all, level = "debug")]
#[inline(never)]
pub fn detect_copy_rects_with_hints(
    curr: BufferPointer<u8>,
    prev_shadow: &[u8],
    metadata: BufferMetadata,
    bands: Option<&[RowBand]>,
    hints: FrameHints,
) -> Vec<CopyRect> {
    detect_copy_rects_with_last_and_hints(curr, prev_shadow, metadata, bands, None, hints)
}

/// Detects profitable 2D copy-rect blits between `prev_shadow` and `curr`
/// within `bands` (or the full frame when `bands` is `None`).
///
/// Reads `curr` exclusively through [`BufferPointer`] within the caller's
/// `bands` so shared-memory aliasing and `SIGBUS` boundaries are preserved.
pub fn detect_copy_rects(
    curr: BufferPointer<u8>,
    prev_shadow: &[u8],
    metadata: BufferMetadata,
    bands: Option<&[RowBand]>,
) -> Vec<CopyRect> {
    detect_copy_rects_with_hints(curr, prev_shadow, metadata, bands, FrameHints::default())
}

#[cfg(kani)]
#[path = "scroll_kani.rs"]
mod kani_proofs;

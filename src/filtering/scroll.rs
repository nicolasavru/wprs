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
//! - **Fast-path 0**: verifies pixel-space [`TranslationHint`]s in
//!   sub-microsecond time before falling back to general detection.
//! - **Tier 0**: compact 16-pixel (`64 B`) activity screen (`272 B` bitmask
//!   summary) with instant exit on clean frames.
//! - **Stage 1 (vertical)** & **Stage 2 (horizontal)**: stateless 1 KiB
//!   single-row rulers with dominant-pane early exit (`>= 65%` band footprint).
//! - **Stage 3 (2D diagonal / dragged panels)**: hint-gated 8 KiB L1d-resident
//!   2D ruler paired with unified 2D Kadane + 1 px refinement + 16x16 verify.

use tracing::instrument;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::view::ImagePointer;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::MAX_COPY_RECTS;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::TileRect;
use crate::serialization::framing::validate_copy_rects;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::vec4u8::Vec4u8;

const MIN_COPY_DIM: u32 = 256;
const MIN_COPY_EXTENT: u32 = 64;
const MIN_COPY_AREA: u64 = 256 * 256;

/// Width in pixels of each cache-line-aligned horizontal probe strip (`64 B`).
pub(crate) const STRIP_W: usize = 16;
const STRIP_START_X: usize = 112;
const STRIP_STEP_X: usize = 240;

/// Maximum number of horizontal probe strips across a frame (covers up to 8K).
const MAX_STRIPS: usize = 32;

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

/// Compact `272 B` Tier-0 activity summary passed from the Tier-0 activity
/// screen into the out-of-line multi-stage detector.
struct Tier0Grid {
    n_strips: u32,
    n_rows: u32,
    step_y: u32,
    band_y0: u32,
    row_changed_mask: [u32; MAX_TIER0_ROWS],
    row_nu_mask: [u32; MAX_TIER0_ROWS],
}

impl Tier0Grid {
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
                if !excluded.contains_pt(strip_x(si), ry) {
                    f(ri, ry, si, (nm & bit) != 0);
                }
            }
        }
    }
}

/// Immutable frame geometry and runtime alpha mask shared by all detection
/// helpers without `const HAS_ALPHA: bool` monomorphization.
#[derive(Copy, Clone)]
struct FrameView<'a> {
    curr: ImagePointer<'a, Vec4u8>,
    prev: &'a [Vec4u8],
    alpha_mask: u32,
}

impl<'a> FrameView<'a> {
    #[inline(always)]
    fn new(curr: ImagePointer<'a, Vec4u8>, prev: &'a [Vec4u8], has_alpha: bool) -> Self {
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
        // SAFETY: `FrameView::new` validated
        // `(height - 1) * stride + width <= prev.len()`.
        unsafe {
            std::hint::assert_unchecked(off <= self.prev.len());
            std::hint::assert_unchecked(self.curr.width() <= self.prev.len() - off);
        }
        &self.prev[off..off + self.curr.width()]
    }

    #[inline(always)]
    fn prev_strip_ptr(&self, y: usize, x: usize) -> *const Vec4u8 {
        let row = self.prev_row(y);
        assert!(
            x.checked_add(STRIP_W).is_some_and(|end| end <= row.len()),
            "FrameView::prev_strip_ptr out of bounds"
        );
        // SAFETY: Verified `x + STRIP_W <= row.len()`.
        unsafe { row.as_ptr().add(x) }
    }

    #[inline(always)]
    fn prev_px(&self, y: usize, x: usize) -> u32 {
        self.key(self.prev_row(y)[x])
    }

    /// Compares `curr[(dst_y, dst_x)]` against `prow_s[src_x]` and
    /// `prow_d[dst_x]`, updating `(moved, bad)` counters in place.
    #[inline(always)]
    fn tally_row_px(
        &self,
        dst_y: usize,
        prow_s: &[Vec4u8],
        prow_d: &[Vec4u8],
        dst_x: usize,
        src_x: usize,
        moved: &mut usize,
        bad: &mut usize,
    ) {
        let c = self.curr_px(dst_y, dst_x);
        if c == self.key(prow_s[src_x]) {
            if c != self.key(prow_d[dst_x]) {
                *moved += 1;
            }
        } else {
            *bad += 1;
        }
    }

    /// Scores a slice of destination `x` coordinates on row `dst_y` against
    /// `(dst_y - dy, x - dx)`. Returns `(-5, false)` if any pair is excluded.
    #[inline(always)]
    fn score_row_xs(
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
            self.tally_row_px(dst_y, prow_s, prow_d, dst_x, src_x, &mut m, &mut b);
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
/// strip hashing.
const STRIP_HASH_MULS: [u32; STRIP_W] = [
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
/// row hash.
#[inline(always)]
fn finalize_strip_hash(x0: u64, x1: u64) -> u64 {
    let h = (x0.wrapping_mul(HASH_MUL1) ^ x1.rotate_left(29)).wrapping_mul(HASH_MUL2);
    h ^ (h >> 32)
}

#[inline(always)]
fn hash_strip_words(p: &[u32; STRIP_W]) -> u64 {
    let m = &STRIP_HASH_MULS;
    let mut t = [0u64; 4];
    for (l, slot) in t.iter_mut().enumerate() {
        let a0 = u64::from(p[2 * l]).wrapping_mul(u64::from(m[2 * l]));
        let a1 = u64::from(p[2 * l + 1]).wrapping_mul(u64::from(m[2 * l + 1]));
        let b0 = u64::from(p[8 + 2 * l]).wrapping_mul(u64::from(m[8 + 2 * l]));
        let b1 = u64::from(p[8 + 2 * l + 1]).wrapping_mul(u64::from(m[8 + 2 * l + 1]));
        *slot = (a0 ^ b0).wrapping_add(a1 ^ b1);
    }
    finalize_strip_hash(t[0] ^ t[2], t[1] ^ t[3])
}

/// Checks whether a 16-pixel strip changed relative to `prev` and, if so,
/// whether the current strip is non-uniform (`Some(non_uniform)`).
///
/// # Safety
/// Caller must ensure both `curr` and `prev` are readable for `STRIP_W`
/// consecutive `Vec4u8` pixels.
#[inline(always)]
unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> Option<bool> {
    let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
    let mut c_words = [0u32; STRIP_W];
    let mut changed_diff = 0u32;
    for (i, slot) in c_words.iter_mut().enumerate() {
        // SAFETY: Caller guarantees `curr` and `prev` are readable for 16 pixels.
        let (cpx, ppx) = unsafe { (curr.add(i).read(), prev.add(i).read()) };
        let cw = u32::from_le_bytes([cpx.0, cpx.1, cpx.2, cpx.3]) & mask;
        let pw = u32::from_le_bytes([ppx.0, ppx.1, ppx.2, ppx.3]) & mask;
        *slot = cw;
        changed_diff |= cw ^ pw;
    }
    if changed_diff == 0 {
        return None;
    }
    let c0 = c_words[0];
    let mut uniform_diff = 0u32;
    for &cw in &c_words[1..] {
        uniform_diff |= cw ^ c0;
    }
    Some(uniform_diff != 0)
}

/// Probes a 16-pixel `curr` strip against `prev`, returning `(changed, hash)`
/// where `hash` is `Some` iff the strip changed and is non-uniform.
///
/// # Safety
/// Caller must ensure both `curr` and `prev` are readable for `STRIP_W`
/// consecutive `Vec4u8` pixels.
#[inline(always)]
unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> (bool, Option<u64>) {
    let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
    let mut c_words = [0u32; STRIP_W];
    let mut changed_diff = 0u32;
    for (i, slot) in c_words.iter_mut().enumerate() {
        // SAFETY: Caller guarantees `curr` and `prev` are readable for 16 pixels.
        let (cpx, ppx) = unsafe { (curr.add(i).read(), prev.add(i).read()) };
        let cw = u32::from_le_bytes([cpx.0, cpx.1, cpx.2, cpx.3]) & mask;
        let pw = u32::from_le_bytes([ppx.0, ppx.1, ppx.2, ppx.3]) & mask;
        *slot = cw;
        changed_diff |= cw ^ pw;
    }
    if changed_diff == 0 {
        return (false, None);
    }
    let c0 = c_words[0];
    let mut uniform_diff = 0u32;
    for &cw in &c_words[1..] {
        uniform_diff |= cw ^ c0;
    }
    if uniform_diff == 0 {
        return (true, None);
    }
    (true, Some(hash_strip_words(&c_words)))
}

/// Hashes a 16-pixel `prev` strip, returning `None` if all 16 pixels are equal.
///
/// # Safety
/// Caller must ensure `prev` is readable for `STRIP_W` consecutive `Vec4u8`
/// pixels.
#[inline(always)]
unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(prev: *const Vec4u8) -> Option<u64> {
    let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
    let mut p_words = [0u32; STRIP_W];
    for (i, slot) in p_words.iter_mut().enumerate() {
        // SAFETY: Caller guarantees `prev` is readable for 16 pixels.
        let ppx = unsafe { prev.add(i).read() };
        *slot = u32::from_le_bytes([ppx.0, ppx.1, ppx.2, ppx.3]) & mask;
    }
    let p0 = p_words[0];
    let mut uniform_diff = 0u32;
    for &pw in &p_words[1..] {
        uniform_diff |= pw ^ p0;
    }
    (uniform_diff != 0).then(|| hash_strip_words(&p_words))
}

/// Scores a 16-pixel strip on a candidate row (`+3` moved match, `0` neutral
/// unchanged match, `-4` mismatch).
///
/// # Safety
/// Caller must ensure `curr`, `prev_src`, and `prev_dst` are each readable for
/// `STRIP_W` consecutive `Vec4u8` pixels.
#[inline(always)]
unsafe fn score_strip_row<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev_src: *const Vec4u8,
    prev_dst: *const Vec4u8,
) -> i32 {
    let mask = if HAS_ALPHA { u32::MAX } else { 0x00FF_FFFF };
    let mut ok = 0usize;
    let mut moved = 0usize;
    for i in 0..STRIP_W {
        // SAFETY: Caller guarantees `curr`, `prev_src`, `prev_dst` are readable for 16 pixels.
        let (cpx, pspx) = unsafe { (curr.add(i).read(), prev_src.add(i).read()) };
        let c = u32::from_le_bytes([cpx.0, cpx.1, cpx.2, cpx.3]) & mask;
        let ps = u32::from_le_bytes([pspx.0, pspx.1, pspx.2, pspx.3]) & mask;
        if c == ps {
            ok += 1;
            // SAFETY: Caller guarantees `prev_dst` is readable for 16 pixels.
            let p0px = unsafe { prev_dst.add(i).read() };
            let p0 = u32::from_le_bytes([p0px.0, p0px.1, p0px.2, p0px.3]) & mask;
            if c != p0 {
                moved += 1;
            }
        }
    }
    if ok * 4 >= STRIP_W * 3 {
        if moved > 0 { 3 } else { 0 }
    } else {
        -4
    }
}

/// Applies a validated [`CopyRect`] in place on a pixel buffer of `stride`
/// bytes per row.
pub fn apply_copy_rect_in_place(buf: &mut [u8], stride: usize, cr: CopyRect) {
    let (src_x, dst_x, row_bytes) = (
        cr.src_x as usize * 4,
        cr.dst_x as usize * 4,
        cr.w as usize * 4,
    );
    let (src_y0, dst_y0, copy_h) = (cr.src_y as usize, cr.dst_y as usize, cr.h as usize);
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
fn prefetch_read_t0(ptr: *const Vec4u8) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `_mm_prefetch` is a non-faulting hint instruction valid for any address.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let _ = ptr;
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
/// `STRIP_START_X + si * STRIP_STEP_X + STRIP_W <= width`.
#[inline(always)]
fn strip_count(width: usize) -> usize {
    if width < MIN_COPY_DIM as usize {
        0
    } else {
        (((width - STRIP_START_X - STRIP_W) / STRIP_STEP_X) + 1).min(MAX_STRIPS)
    }
}

#[inline(always)]
const fn strip_x(si: usize) -> usize {
    STRIP_START_X + si * STRIP_STEP_X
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

/// Evaluates an `n x n` 2D verification grid over `cr`, returning
/// `(n_match, n_changed, n_strict_win, n_regression, has_two_colors)`.
#[inline(never)]
fn eval_verify_grid(
    view: FrameView<'_>,
    cr: CopyRect,
    n: usize,
) -> (usize, usize, usize, usize, bool) {
    let (mut matched, mut ch, mut win, mut reg) = (0, 0, 0, 0);
    let (mut first, mut two) = (None, false);
    let (cw, ch_h) = (cr.w as usize, cr.h as usize);
    for gy in 0..n {
        let dy_off = ((gy * 2 + 1) * ch_h) / (n * 2);
        let (dst_y, src_y) = (cr.dst_y as usize + dy_off, cr.src_y as usize + dy_off);
        let prow_s = view.prev_row(src_y);
        let prow_d = view.prev_row(dst_y);
        for gx in 0..n {
            let dx_off = ((gx * 2 + 1) * cw) / (n * 2);
            let (dst_x, src_x) = (cr.dst_x as usize + dx_off, cr.src_x as usize + dx_off);
            let c = view.curr_px(dst_y, dst_x);
            let ps = view.key(prow_s[src_x]);
            let p0 = view.key(prow_d[dst_x]);
            let is_ch = c != p0;
            ch += usize::from(is_ch);
            if c == ps {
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
fn score_copy_rect_16x16(
    view: FrameView<'_>,
    cr: CopyRect,
    min_match_pct: usize,
    min_changed_match_pct: usize,
) -> Option<usize> {
    let (n_match, n_changed, n_strict_win, n_regression, has_two_colors) =
        eval_verify_grid(view, cr, 16);
    (n_match * 100 >= 256 * min_match_pct
        && has_two_colors
        && n_strict_win >= 2
        && n_strict_win > n_regression * 2
        && n_strict_win * 100 >= n_changed * min_changed_match_pct)
        .then_some(n_match)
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
fn expand_and_verify_copy_rect(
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
                .score_row_xs(valid_y0 + i * y_step, probe_xs, dx, dy, excluded, has_excl)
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
                view.tally_row_px(dst_y, prow_s, prow_d, dst_x, src_x, &mut m, &mut b);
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
    let (dst_x0, dst_x1) = refine_span_edges(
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
                view.tally_row_px(dst_y, prow_s, prow_d, dst_x, src_x, &mut m, &mut b);
            }
            (b * 4 > n_rows, m > 0 && b * 8 <= n_rows)
        },
    );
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
            .score_row_xs(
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
    let (dst_y0, dst_y1) = refine_span_edges(
        valid_y0 + yi0 * y_step,
        (valid_y0 + yi1 * y_step).min(valid_y1),
        valid_y0,
        valid_y1,
        y_step,
        MAX_EDGE_GAP,
        |cy| {
            let (s, strong) = view.score_row_xs(cy, &sample_cols, dx, dy, excluded, has_excl);
            (s < 0, strong)
        },
    );
    if dst_y1 <= dst_y0 {
        return None;
    }

    let (cw, ch) = (dst_x1 - dst_x0, dst_y1 - dst_y0);
    if cw < MIN_COPY_EXTENT as usize
        || ch < MIN_COPY_EXTENT as usize
        || (cw as u64 * ch as u64) < MIN_COPY_AREA
        || cw + sx_abs < MIN_COPY_DIM as usize
        || ch + sy_abs < MIN_COPY_DIM as usize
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
    score_copy_rect_16x16(view, cr, 75, 70).map(|_| cr)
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
        if let Some(cr) =
            expand_and_verify_copy_rect(view, band_y0, band_y1, sx, sy, c.dx, c.dy, excluded, None)
            && best.is_none_or(|b| cr.area() > b.area())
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
    let second = best(&|si| si.abs_diff(first) >= 2).or_else(|| best(&|si| si != first));
    Some((first, second))
}

/// Coarse vertical seed on strip `seed_sx` for Stage 1 round 0.
#[inline(always)]
fn vertical_seed<const HAS_ALPHA: bool>(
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
        *slot = unsafe { score_strip_row::<HAS_ALPHA>(curr_strip, prev_src, prev_dst) };
    }
    let (i0, i1) = kadane_best_range(scores)?;
    Some((
        valid_y0 + i0 * y_step,
        (valid_y0 + i1 * y_step).min(valid_y1),
    ))
}

/// Unified Stage 1 (vertical `dx == 0, dy != 0`): stateless 7-row burst ruler
/// for both round 0 and disjoint multi-pane vertical follow-up rounds.
/// Returns `true` on dominant vertical scroll (`>= 65%` band footprint).
#[inline(always)]
fn stage1_vertical<const HAS_ALPHA: bool>(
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
            let sx = strip_x(si);
            let mut win_y0 = s_min_y[si].saturating_sub(step_y).max(band_y0);
            let mut win_y1 = (s_max_y[si] + step_y + 1).min(band_y1);
            if win_y1 - win_y0 < MIN_COPY_DIM as usize {
                let def = MIN_COPY_DIM as usize - (win_y1 - win_y0);
                win_y0 = win_y0.saturating_sub(def / 2).max(band_y0);
                win_y1 = (win_y0 + MIN_COPY_DIM as usize).min(band_y1);
                win_y0 = win_y1.saturating_sub(MIN_COPY_DIM as usize).max(band_y0);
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
                    let (changed, hash_opt) =
                        unsafe { probe_curr_strip_hash::<HAS_ALPHA>(curr_strip, prev_strip) };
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
                    if let Some(h) = unsafe { hash_prev_strip_non_uniform::<HAS_ALPHA>(prev_strip) }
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
                    if let Some(seed) =
                        vertical_seed::<HAS_ALPHA>(view, band_y0, band_y1, sx, cand.dy)
                        && let Some(cr) = expand_and_verify_copy_rect(
                            view,
                            band_y0,
                            band_y1,
                            sx,
                            cand.seed_y as usize,
                            0,
                            cand.dy,
                            excluded,
                            Some(seed),
                        )
                        && found.is_none_or(|b| cr.area() > b.area())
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
        let act_x0 = strip_x(min_si).saturating_sub(STRIP_STEP_X);
        let act_x1 = (strip_x(max_si) + STRIP_W + STRIP_STEP_X).min(width);
        let span_x = act_x1.saturating_sub(act_x0);
        // `h_step = 23` (coprime to 16) keeps `<= 92` anchor inserts at 4K (`<= 192` at 8K) in 256 slots.
        let h_step = 23usize.max(span_x / 180).min(48);
        let aspan = h_step + H_W - 1;
        if span_x < (MIN_COPY_DIM as usize).max(aspan) {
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
            nu_cells[n_nu] = (strip_x(si) as u32, ry as u32);
            n_nu += 1;
        }
    });
    if n_nu < 2 {
        return;
    }

    let bbox_x0 = strip_x(min_si).saturating_sub(STRIP_STEP_X);
    let bbox_x1 = (strip_x(max_si) + STRIP_W + STRIP_STEP_X).min(width);
    let bbox_y0 = grid
        .row_y(min_ri)
        .saturating_sub(grid.step_y as usize)
        .max(band_y0);
    let bbox_y1 = (grid.row_y(max_ri) + grid.step_y as usize).min(band_y1);
    let (bbox_w, bbox_h) = (
        bbox_x1.saturating_sub(bbox_x0),
        bbox_y1.saturating_sub(bbox_y0),
    );
    if bbox_w < MIN_COPY_DIM as usize || bbox_h < MIN_COPY_DIM as usize {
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
    let (patch_stride, mask64) = (sx * sy, view.mask64());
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
            let row_id = pi * patch_stride + ly * sx;
            for lx in 0..sx {
                // SAFETY: `crow` is valid for `sx + H_W` pixels and `lx < sx`, so `crow + lx` has `>= H_W`.
                if let Some(hv) = unsafe { hash_8px_ptr(crow.add(lx), mask64) } {
                    table.insert(hv, (row_id + lx) as u16);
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
                let (pi, rem) = (
                    usize::from(id) / patch_stride,
                    usize::from(id) % patch_stride,
                );
                let (xc, yc) = (
                    patch_origins[pi].0 + rem % sx,
                    patch_origins[pi].1 + rem / sx,
                );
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

/// Out-of-line multi-stage detector invoked ONLY after Tier 0 detects at least
/// one changed probe strip in `[band_y0, band_y1)`.
#[inline(never)]
fn detect_copy_rects_after_tier0<const HAS_ALPHA: bool>(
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
    let dominant = stage1_vertical::<HAS_ALPHA>(view, band_y0, band_y1, grid, out, &mut excluded);
    if !dominant {
        detect_stages_2_and_3(view, band_y0, band_y1, grid, hints, out, &mut excluded);
    }
}

/// Detects profitable 2D [`CopyRect`]s within `[band_y0, band_y1)`, keeping the
/// Tier-0 clean-frame fast path compact (`272 B` grid) before handing off to
/// [`detect_copy_rects_after_tier0`].
fn detect_copy_rects_in_band<const HAS_ALPHA: bool>(
    curr: ImagePointer<'_, Vec4u8>,
    prev: &[Vec4u8],
    band_y0: usize,
    band_y1: usize,
    hints: &FrameHints,
    out: &mut Vec<CopyRect>,
) {
    let width = curr.width();
    let stride_px = curr.stride();
    assert!(band_y1 <= curr.height());
    let band_h = band_y1.saturating_sub(band_y0);
    let n_strips = strip_count(width);
    if band_h < MIN_COPY_DIM as usize || n_strips == 0 {
        return;
    }
    assert!(
        prev.len() >= (band_y1 - 1) * stride_px + width,
        "prev buffer len ({}) smaller than band extent",
        prev.len()
    );
    assert!(strip_x(n_strips - 1) + STRIP_W <= width);

    let tier0_step_y = (band_h / 4)
        .clamp(32, TIER0_MAX_STEP_Y)
        .max(band_h.div_ceil(MAX_TIER0_ROWS));
    let mut grid = Tier0Grid {
        n_strips: n_strips as u32,
        n_rows: 0,
        step_y: tier0_step_y as u32,
        band_y0: band_y0 as u32,
        row_changed_mask: [0; MAX_TIER0_ROWS],
        row_nu_mask: [0; MAX_TIER0_ROWS],
    };
    let mut any_changed = false;
    let (curr_base, prev_base) = (curr.as_ptr(), prev.as_ptr());

    let mut ry = band_y0 + tier0_step_y / 2;
    while ry < band_y1 {
        let row_start = ry * stride_px + STRIP_START_X;
        // SAFETY: Asserted `band_y1 <= curr.height()`, `prev` extent, and
        // `strip_x(n_strips - 1) + STRIP_W <= width <= stride_px` above.
        let (row_curr, row_prev) = unsafe { (curr_base.add(row_start), prev_base.add(row_start)) };
        let (mut row_cm, mut row_nm) = (0u32, 0u32);
        for si in 0..n_strips {
            let off_x = si * STRIP_STEP_X;
            // SAFETY: `STRIP_START_X + off_x + STRIP_W <= width <= stride_px`.
            if let Some(non_uniform) = unsafe {
                probe_strip_activity::<HAS_ALPHA>(row_curr.add(off_x), row_prev.add(off_x))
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
        }
        ry += tier0_step_y;
    }
    if !any_changed {
        return;
    }

    detect_copy_rects_after_tier0::<HAS_ALPHA>(curr, prev, band_y0, band_y1, &grid, hints, out);
}

/// Returns `true` when `footprints` already explain the frame (covering
/// `>= 65%` of frame area or leaving `< 2` changed points on a sparse 4x4 grid
/// outside `footprints`), allowing Fast-path 0 to skip general search.
#[inline]
fn footprints_explain_frame(
    view: FrameView<'_>,
    active_bands: &[RowBand],
    footprints: &ExcludedRects,
) -> bool {
    let width = view.width();
    let height = view.height();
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
                if !footprints.contains_pt(x, y) && view.curr_px(y, x) != view.prev_px(y, x) {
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
        .filter(|&(y0, y1)| y1.saturating_sub(y0) >= MIN_COPY_DIM as usize)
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
                expand_and_verify_copy_rect(view, by0, by1, cx, cy, dx, dy, &excluded, None)
        {
            excluded.push(cr.footprint());
            out.push(cr);
            return footprints_explain_frame(view, active_bands, &excluded);
        }
    }
    false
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
    let Some(byte_len) = metadata.validate().ok().and_then(|p| p.checked_mul(4)) else {
        return Vec::new();
    };
    let (width, height) = (metadata.width as usize, metadata.height as usize);
    if curr.len() < byte_len
        || prev_shadow.len() < byte_len
        || width < MIN_COPY_DIM as usize
        || height < MIN_COPY_DIM as usize
    {
        return Vec::new();
    }
    let stride_px = (metadata.stride as usize) / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    // SAFETY: `Vec4u8` is `repr(C, packed)` with size 4 and align 1, and
    // `curr.len() >= byte_len` is a multiple of 4 from `BufferMetadata::validate`.
    let aos = unsafe { curr.split_at(byte_len).0.cast::<Vec4u8>() };
    let curr_img = ImagePointer::new(aos, width, height, stride_px);
    let prev: &[Vec4u8] = bytemuck::cast_slice(&prev_shadow[..byte_len]);
    let view = FrameView::new(curr_img, prev, has_alpha);

    let full_band = [RowBand {
        y0: 0,
        y1: height as u32,
    }];
    let active_bands = bands.unwrap_or(&full_band);
    let mut copy_rects = Vec::new();

    let fast_done = hints.translation.is_some_and(|h| {
        copy_rects.len() < MAX_COPY_RECTS
            && try_translation_hint(view, active_bands, h, &mut copy_rects)
    });

    if !fast_done {
        for band in active_bands {
            let (y0, y1) = (band.y0 as usize, band.y1 as usize);
            if y0 >= y1 || y1 > height || y1 - y0 < MIN_COPY_DIM as usize {
                continue;
            }
            if has_alpha {
                detect_copy_rects_in_band::<true>(curr_img, prev, y0, y1, &hints, &mut copy_rects);
            } else {
                detect_copy_rects_in_band::<false>(curr_img, prev, y0, y1, &hints, &mut copy_rects);
            }
            if copy_rects.len() >= MAX_COPY_RECTS {
                break;
            }
        }
    }

    assert!(
        validate_copy_rects(&copy_rects, metadata.width as u32, metadata.height as u32).is_ok(),
        "detector emitted invalid CopyRects: {copy_rects:?}"
    );
    copy_rects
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

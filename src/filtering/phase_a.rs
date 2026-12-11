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

//! Row-band damage merging, shadow diffing (Phase A), and tile-rect validation.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::collections::BinaryHeap;
use std::slice;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::MIN_2D_BAND_HEIGHT;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::prelude::*;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::TILE_H;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TileRect;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferMetadata;
use crate::vec4u8::Vec4u8;

/// Sorts, merges overlapping/adjacent `[y0, y1)` intervals, and returns `None`
/// if merged damaged rows cover `>= 75%` of `height`.
pub(crate) fn merge_row_bands(mut bands: Vec<RowBand>, height: i32) -> Option<Vec<RowBand>> {
    if bands.is_empty() {
        return Some(bands);
    }

    let height_u32 = height as u32;
    bands.sort_unstable_by_key(|b| b.y0);
    let mut write_idx = 0;
    for read_idx in 1..bands.len() {
        let next = bands[read_idx];
        if next.y0 <= bands[write_idx].y1 {
            bands[write_idx].y1 = bands[write_idx].y1.max(next.y1);
        } else {
            write_idx += 1;
            bands[write_idx] = next;
        }
    }
    bands.truncate(write_idx + 1);

    let damaged_rows: u64 = bands.iter().map(|b| u64::from(b.y1 - b.y0)).sum();
    if damaged_rows * 4 >= u64::from(height_u32) * 3 {
        return None;
    }

    Some(bands)
}

/// Computes sorted, merged, non-overlapping damaged row-bands `[y0, y1)` when
/// updating an existing buffer of identical dimensions/format and total damaged
/// rows cover strictly less than 75% of `height`. Returns `None` when the
/// caller should take the zero-overhead full-frame path.
pub fn compute_partial_row_bands(
    damage: &[Rectangle<i32>],
    width: i32,
    height: i32,
) -> Option<Vec<RowBand>> {
    if width <= 0 || height <= 0 || damage.is_empty() {
        return None;
    }

    let height_u32 = height as u32;
    let mut bands = Vec::with_capacity(damage.len());
    for rect in damage {
        let x0 = rect.loc.x.clamp(0, width);
        let x1 = rect.loc.x.saturating_add(rect.size.w).clamp(0, width);
        let y0 = rect.loc.y.clamp(0, height) as u32;
        let y1 = rect.loc.y.saturating_add(rect.size.h).clamp(0, height) as u32;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        if y0 == 0 && y1 == height_u32 {
            // Short-circuit common full-surface damage in O(1) with zero extra
            // work.
            return None;
        }
        bands.push(RowBand { y0, y1 });
    }

    merge_row_bands(bands, height)
}

/// Splits a 2D base tile (`w <= TILE_W`, `h <= TILE_H`) into 1..=4 clipped
/// `128x128` quadrants in raster order.
#[inline]
pub(crate) fn tile_quadrants(rect: TileRect) -> ([TileRect; 4], usize) {
    assert!(rect.w <= TILE_W as u32 && rect.h <= TILE_H as u32);
    let mut out = [rect; 4];
    let mut n = 0;
    let sub_w = SUBTILE_W as u32;
    let sub_h = SUBTILE_H as u32;
    let mut dy = 0u32;
    while dy < rect.h {
        let h = (rect.h - dy).min(sub_h);
        let mut dx = 0u32;
        while dx < rect.w {
            let w = (rect.w - dx).min(sub_w);
            out[n] = TileRect {
                x: rect.x + dx,
                y: rect.y + dy,
                w,
                h,
            };
            n += 1;
            dx += w;
        }
        dy += h;
    }
    (out, n)
}

/// Raw pointer handle to the server's per-surface shadow pixel buffer
/// preserving provenance for disjoint per-tile mutable writes across workers.
pub(crate) struct ShadowRows {
    pub(crate) base: *mut u8,
    pub(crate) stride: usize,
}

// SAFETY: Every candidate base tile or scan sub-band is strictly in-bounds and
// pairwise disjoint and claimed at most once via `AtomicUsize`, so concurrent
// workers write to strictly disjoint pixel rectangles in `base`.
unsafe impl Send for ShadowRows {}
// SAFETY: Same disjoint-region invariant as `Send` above.
unsafe impl Sync for ShadowRows {}

impl ShadowRows {
    /// # Safety
    /// Caller must guarantee `(y, x_bytes..x_bytes + row_bytes)` lies within
    /// the shadow buffer.
    #[inline]
    pub(crate) unsafe fn row_ptr(&self, y: usize, x_bytes: usize) -> *mut u8 {
        // SAFETY: Caller upholds in-bounds invariants.
        unsafe { self.base.add(y * self.stride + x_bytes) }
    }
}

/// Copies `rect` from `src` (`wl_shm` via [`BufferPointer`]) into `shadow`.
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow` and disjoint from all
/// regions concurrently accessed by other threads.
#[inline]
pub(crate) unsafe fn copy_rect_to_shadow(
    src: BufferPointer<u8>,
    shadow: &ShadowRows,
    stride: usize,
    rect: TileRect,
) {
    let h = rect.h as usize;
    let row_bytes = (rect.w as usize)
        .checked_mul(4)
        .expect("copy_rect_to_shadow row_bytes overflow");
    if h == 0 || row_bytes == 0 {
        return;
    }
    let x_bytes = (rect.x as usize)
        .checked_mul(4)
        .expect("copy_rect_to_shadow x_bytes overflow");
    let y0 = rect.y as usize;
    let last_row = y0
        .checked_add(h - 1)
        .expect("copy_rect_to_shadow y overflow");
    let last_end = last_row
        .checked_mul(stride)
        .and_then(|off| off.checked_add(x_bytes))
        .and_then(|off| off.checked_add(row_bytes))
        .expect("copy_rect_to_shadow byte offset overflow");
    assert!(
        last_end <= src.len(),
        "copy_rect_to_shadow rect exceeds source buffer ({last_end} > {})",
        src.len()
    );
    for ry in 0..h {
        let row_off = (y0 + ry) * stride + x_bytes;
        let (_, after_start) = src.split_at(row_off);
        let (src_row, _) = after_start.split_at(row_bytes);
        // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers.
        let dst_row =
            unsafe { slice::from_raw_parts_mut(shadow.row_ptr(y0 + ry, x_bytes), row_bytes) };
        src_row.copy_to_nonoverlapping(dst_row);
    }
}

/// Disjoint horizontal scan unit executed in parallel during Phase A so each
/// worker streams linearly across contiguous rows instead of striding across
/// `128x128` quadrants.
pub(crate) enum ScanSubBand {
    RowBand2D { y0: u32, y1: u32, slot_base: usize },
    Strip1D { rect: TileRect, slot_idx: usize },
}

/// Maps each `256x256` base tile (or `< 8`-row 1D strip) to its dirty-flag
/// slots populated by Phase A so the main thread coalesces all-dirty quadrants
/// back into a single `256x256` tile in deterministic raster order.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum BaseScanEntry {
    Strip1D {
        rect: TileRect,
        slot_idx: usize,
    },
    Tile2D {
        rect: TileRect,
        quad_slots: [usize; 4],
        n_quads: usize,
    },
}

impl BaseScanEntry {
    #[inline]
    pub(crate) fn rect(self) -> TileRect {
        match self {
            Self::Strip1D { rect, .. } | Self::Tile2D { rect, .. } => rect,
        }
    }
}

pub(crate) fn plan_incremental_scan(
    metadata: &BufferMetadata,
    bands: Option<&[RowBand]>,
) -> Result<(Vec<ScanSubBand>, Vec<BaseScanEntry>, usize)> {
    let width = metadata.width as u32;
    let height = metadata.height as u32;
    let regions: Vec<RowBand> = match bands {
        None => vec![RowBand { y0: 0, y1: height }],
        Some(bands) => {
            let mut prev_y1 = 0u32;
            for band in bands {
                if band.y0 < prev_y1 || band.y0 >= band.y1 || band.y1 > height {
                    bail!(
                        "invalid or overlapping RowBand [{}..{}) for height {height}",
                        band.y0,
                        band.y1
                    );
                }
                prev_y1 = band.y1;
            }
            bands.to_vec()
        },
    };

    let n_qx = (width as usize).div_ceil(SUBTILE_W);
    let mut sub_bands = Vec::new();
    let mut base_entries = Vec::new();
    let mut total_slots = 0usize;

    for region in regions {
        let band_h = region.y1 - region.y0;
        if band_h < MIN_2D_BAND_HEIGHT {
            let max_strip_w = (TILE_PIXELS as u32 / band_h).max(1);
            let mut x = 0u32;
            while x < width {
                let w = (width - x).min(max_strip_w);
                let rect = TileRect {
                    x,
                    y: region.y0,
                    w,
                    h: band_h,
                };
                let slot_idx = total_slots;
                total_slots += 1;
                sub_bands.push(ScanSubBand::Strip1D { rect, slot_idx });
                base_entries.push(BaseScanEntry::Strip1D { rect, slot_idx });
                x += w;
            }
            continue;
        }

        let mut y = region.y0;
        while y < region.y1 {
            let tile_h = (region.y1 - y).min(TILE_H as u32);
            let top_h = tile_h.min(SUBTILE_H as u32);
            let top_base = total_slots;
            total_slots += n_qx;
            sub_bands.push(ScanSubBand::RowBand2D {
                y0: y,
                y1: y + top_h,
                slot_base: top_base,
            });
            let bot_base = if tile_h > top_h {
                let base = total_slots;
                total_slots += n_qx;
                sub_bands.push(ScanSubBand::RowBand2D {
                    y0: y + top_h,
                    y1: y + tile_h,
                    slot_base: base,
                });
                Some(base)
            } else {
                None
            };

            let mut x = 0u32;
            while x < width {
                let tile_w = (width - x).min(TILE_W as u32);
                let qx0 = x as usize / SUBTILE_W;
                let mut quad_slots = [0usize; 4];
                let mut n_quads = 0usize;
                quad_slots[n_quads] = top_base + qx0;
                n_quads += 1;
                if tile_w > SUBTILE_W as u32 {
                    quad_slots[n_quads] = top_base + qx0 + 1;
                    n_quads += 1;
                }
                if let Some(bot) = bot_base {
                    quad_slots[n_quads] = bot + qx0;
                    n_quads += 1;
                    if tile_w > SUBTILE_W as u32 {
                        quad_slots[n_quads] = bot + qx0 + 1;
                        n_quads += 1;
                    }
                }
                base_entries.push(BaseScanEntry::Tile2D {
                    rect: TileRect {
                        x,
                        y,
                        w: tile_w,
                        h: tile_h,
                    },
                    quad_slots,
                    n_quads,
                });
                x += tile_w;
            }
            y += tile_h;
        }
    }

    Ok((sub_bands, base_entries, total_slots))
}

/// Scans a `< 8`-row 1D strip linearly against `shadow`, updating `shadow`
/// from the first differing pixel onward.
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow` and disjoint from all
/// regions concurrently accessed by other threads.
#[inline(always)]
unsafe fn diff_and_update_strip_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    aos: BufferPointer<Vec4u8>,
    shadow: &ShadowRows,
    stride_px: usize,
    rect: TileRect,
) -> bool {
    let x0 = rect.x as usize;
    let x_bytes = x0 * 4;
    let w = rect.w as usize;
    let y0 = rect.y as usize;
    let h = rect.h as usize;

    for ry in 0..h {
        let (_, after) = aos.split_at((y0 + ry) * stride_px + x0);
        let (src_row, _) = after.split_at(w);
        // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers,
        // and `Vec4u8` is `repr(C, packed)` (align 1).
        let dst_row = unsafe {
            slice::from_raw_parts_mut(shadow.row_ptr(y0 + ry, x_bytes).cast::<Vec4u8>(), w)
        };
        if kernel.diff_and_update_row::<HAS_ALPHA>(src_row, dst_row) {
            for rem_ry in (ry + 1)..h {
                let (_, rem_after) = aos.split_at((y0 + rem_ry) * stride_px + x0);
                let (rem_src, _) = rem_after.split_at(w);
                // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers.
                let rem_dst = unsafe {
                    slice::from_raw_parts_mut(
                        shadow.row_ptr(y0 + rem_ry, x_bytes).cast::<Vec4u8>(),
                        w,
                    )
                };
                rem_src.copy_to_nonoverlapping(rem_dst);
            }
            return true;
        }
    }
    false
}

/// Scans a horizontal `<= 128`-row 2D sub-band linearly row-by-row across all
/// `n_qx` horizontal quadrants, updating `shadow` for dirty quadrants and
/// falling back to bulk contiguous `memcpy` once all quadrants in the band are
/// dirty.
///
/// # Safety
/// Rows `[y0, y1)` must be strictly in-bounds within `shadow` and disjoint from
/// all rows concurrently accessed by other threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_row_band_2d_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    aos: BufferPointer<Vec4u8>,
    shadow: &ShadowRows,
    width: usize,
    stride: usize,
    y0: usize,
    y1: usize,
    dirty_slots: &[AtomicBool],
) {
    let stride_px = stride / 4;
    let n_qx = dirty_slots.len();
    let mut qx_dirty = vec![false; n_qx];
    let mut dirty_count = 0usize;

    for y in y0..y1 {
        if dirty_count == n_qx {
            let vis_bytes = width * 4;
            if stride == vis_bytes {
                let off = y * stride;
                let bytes = (y1 - y) * stride;
                let (_, after) = data.split_at(off);
                let (chunk, _) = after.split_at(bytes);
                // SAFETY: `[y0, y1)` is strictly disjoint across workers.
                let dst = unsafe { slice::from_raw_parts_mut(shadow.row_ptr(y, 0), bytes) };
                chunk.copy_to_nonoverlapping(dst);
            } else {
                for ry in y..y1 {
                    let off = ry * stride;
                    let (_, after) = data.split_at(off);
                    let (chunk, _) = after.split_at(vis_bytes);
                    // SAFETY: `[y0, y1)` is strictly disjoint across workers.
                    let dst =
                        unsafe { slice::from_raw_parts_mut(shadow.row_ptr(ry, 0), vis_bytes) };
                    chunk.copy_to_nonoverlapping(dst);
                }
            }
            break;
        }

        let (_, row_after) = aos.split_at(y * stride_px);
        let (row_aos, _) = row_after.split_at(width);
        // SAFETY: `[y0, y1)` is strictly disjoint across workers and `Vec4u8` has alignment 1.
        let dst_row =
            unsafe { slice::from_raw_parts_mut(shadow.row_ptr(y, 0).cast::<Vec4u8>(), width) };

        let mut x = 0usize;
        for is_dirty in &mut qx_dirty {
            let cw = (width - x).min(SUBTILE_W);
            let (_, after_x) = row_aos.split_at(x);
            let (src_chunk, _) = after_x.split_at(cw);
            let dst_chunk = &mut dst_row[x..x + cw];
            if *is_dirty {
                src_chunk.copy_to_nonoverlapping(dst_chunk);
            } else if kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk) {
                *is_dirty = true;
                dirty_count += 1;
            }
            x += cw;
        }
    }

    for (slot, &dirty) in dirty_slots.iter().zip(&qx_dirty) {
        if dirty {
            slot.store(true, Ordering::Relaxed);
        }
    }
}

/// Phase-A worker loop claiming disjoint [`ScanSubBand`]s under a single
/// runtime-dispatched [`RowDiffKernel`] context.
///
/// # Safety
/// Every entry in `sub_bands` must cover strictly in-bounds, pairwise-disjoint
/// regions in `shadow`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_worker_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    aos: BufferPointer<Vec4u8>,
    shadow: &ShadowRows,
    width: usize,
    stride: usize,
    stride_px: usize,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    dirty_flags: &[AtomicBool],
    next_sub: &AtomicUsize,
) {
    let n_sub = sub_bands.len();
    loop {
        let idx = next_sub.fetch_add(1, Ordering::Relaxed);
        if idx >= n_sub {
            break;
        }
        match sub_bands[idx] {
            ScanSubBand::Strip1D { rect, slot_idx } => {
                // SAFETY: `sub_bands` cover disjoint regions in `shadow`.
                if unsafe {
                    diff_and_update_strip_with::<K, HAS_ALPHA>(kernel, aos, shadow, stride_px, rect)
                } {
                    dirty_flags[slot_idx].store(true, Ordering::Relaxed);
                }
            },
            ScanSubBand::RowBand2D { y0, y1, slot_base } => {
                let slots = &dirty_flags[slot_base..slot_base + n_qx];
                // SAFETY: `sub_bands` cover disjoint row ranges in `shadow`.
                unsafe {
                    diff_and_update_row_band_2d_with::<K, HAS_ALPHA>(
                        kernel,
                        data,
                        aos,
                        shadow,
                        width,
                        stride,
                        y0 as usize,
                        y1 as usize,
                        slots,
                    );
                }
            },
        }
    }
}

struct DiffAndUpdateWorker<'a, 'b, const HAS_ALPHA: bool> {
    data: BufferPointer<'b, u8>,
    aos: BufferPointer<'b, Vec4u8>,
    shadow: &'a ShadowRows,
    width: usize,
    stride: usize,
    stride_px: usize,
    n_qx: usize,
    sub_bands: &'a [ScanSubBand],
    dirty_flags: &'a [AtomicBool],
    next_sub: &'a AtomicUsize,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for DiffAndUpdateWorker<'_, '_, HAS_ALPHA> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller of `diff_and_update_worker` guarantees `sub_bands`
        // cover strictly in-bounds, pairwise-disjoint regions in `shadow`.
        unsafe {
            diff_and_update_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.data,
                self.aos,
                self.shadow,
                self.width,
                self.stride,
                self.stride_px,
                self.n_qx,
                self.sub_bands,
                self.dirty_flags,
                self.next_sub,
            );
        }
    }
}

/// Dispatches the Phase-A shadow-diff worker loop under `tier`.
///
/// # Safety
/// Every entry in `sub_bands` must cover strictly in-bounds, pairwise-disjoint
/// regions in `shadow`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn diff_and_update_worker(
    tier: arch::Tier,
    has_alpha: bool,
    data: BufferPointer<u8>,
    aos: BufferPointer<Vec4u8>,
    shadow: &ShadowRows,
    width: usize,
    stride: usize,
    stride_px: usize,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    dirty_flags: &[AtomicBool],
    next_sub: &AtomicUsize,
) {
    // SAFETY: Caller upholds `diff_and_update_worker_with` invariants.
    unsafe {
        if has_alpha {
            tier.dispatch_unsafe(DiffAndUpdateWorker::<true> {
                data,
                aos,
                shadow,
                width,
                stride,
                stride_px,
                n_qx,
                sub_bands,
                dirty_flags,
                next_sub,
            });
        } else {
            tier.dispatch_unsafe(DiffAndUpdateWorker::<false> {
                data,
                aos,
                shadow,
                width,
                stride,
                stride_px,
                n_qx,
                sub_bands,
                dirty_flags,
                next_sub,
            });
        }
    }
}

#[cfg(test)]
pub(crate) unsafe fn diff_and_update_strip_with_tier<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    aos: BufferPointer<Vec4u8>,
    shadow: &ShadowRows,
    stride_px: usize,
    rect: TileRect,
) -> bool {
    struct Visitor<'a, 'b, const HAS_ALPHA: bool> {
        aos: BufferPointer<'b, Vec4u8>,
        shadow: &'a ShadowRows,
        stride_px: usize,
        rect: TileRect,
    }

    impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for Visitor<'_, '_, HAS_ALPHA> {
        type Output = bool;

        #[inline(always)]
        unsafe fn call<K: RowKernel>(self, kernel: K) -> bool {
            // SAFETY: Caller upholds `diff_and_update_strip_with` invariants.
            unsafe {
                diff_and_update_strip_with::<K, HAS_ALPHA>(
                    kernel,
                    self.aos,
                    self.shadow,
                    self.stride_px,
                    self.rect,
                )
            }
        }
    }

    // SAFETY: Caller upholds `diff_and_update_strip_with` invariants.
    unsafe {
        tier.dispatch_unsafe(Visitor::<HAS_ALPHA> {
            aos,
            shadow,
            stride_px,
            rect,
        })
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn diff_and_update_row_band_2d_with_tier<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    aos: BufferPointer<Vec4u8>,
    shadow: &ShadowRows,
    width: usize,
    stride: usize,
    y0: usize,
    y1: usize,
    dirty_slots: &[AtomicBool],
) {
    struct Visitor<'a, 'b, const HAS_ALPHA: bool> {
        data: BufferPointer<'b, u8>,
        aos: BufferPointer<'b, Vec4u8>,
        shadow: &'a ShadowRows,
        width: usize,
        stride: usize,
        y0: usize,
        y1: usize,
        dirty_slots: &'a [AtomicBool],
    }

    impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for Visitor<'_, '_, HAS_ALPHA> {
        type Output = ();

        #[inline(always)]
        unsafe fn call<K: RowKernel>(self, kernel: K) {
            // SAFETY: Caller upholds `diff_and_update_row_band_2d_with` invariants.
            unsafe {
                diff_and_update_row_band_2d_with::<K, HAS_ALPHA>(
                    kernel,
                    self.data,
                    self.aos,
                    self.shadow,
                    self.width,
                    self.stride,
                    self.y0,
                    self.y1,
                    self.dirty_slots,
                );
            }
        }
    }

    // SAFETY: Caller upholds `diff_and_update_row_band_2d_with` invariants.
    unsafe {
        tier.dispatch_unsafe(Visitor::<HAS_ALPHA> {
            data,
            aos,
            shadow,
            width,
            stride,
            y0,
            y1,
            dirty_slots,
        });
    }
}

/// Validates that every rect in `tile_rects` is non-empty, within
/// [`TILE_PIXELS`], strictly inside `[0, width) x [0, height)`, and pairwise
/// disjoint in `O(N log N)` time via a horizontal scanline sweep. Returns the
/// total number of pixels covered.
pub(crate) fn validate_tile_rects(tile_rects: &[TileRect], width: u32, height: u32) -> Result<u64> {
    let mut total_pixels = 0u64;
    for &rect in tile_rects {
        let px = rect.validate_in_bounds(width, height).location(loc!())?;
        total_pixels += px as u64;
    }
    if tile_rects.len() <= 1 {
        return Ok(total_pixels);
    }

    let mut sorted = tile_rects.to_vec();
    sorted.sort_unstable_by_key(|r| (r.y, r.x));

    // Invariant: `active_x` maps `x0 -> x1` for every earlier rect with
    // `y1 > cur.y`. Because all active rects overlap at `y = cur.y` and have
    // already been proven pairwise disjoint, their `[x0, x1)` intervals are
    // strictly disjoint and uniquely keyed by `x0`.
    let mut active_x: BTreeMap<u32, u32> = BTreeMap::new();
    let mut expire: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(sorted.len());

    for rect in sorted {
        let rx0 = rect.x;
        let rx1 = rect.x + rect.w;
        let ry1 = rect.y + rect.h;

        while let Some(&Reverse((y1, x0))) = expire.peek()
            && y1 <= rect.y
        {
            expire.pop();
            active_x.remove(&x0);
        }

        if let Some((&prev_x0, &prev_x1)) = active_x.range(..=rx0).next_back()
            && prev_x1 > rx0
        {
            bail!(
                "overlapping TileRect {rect:?} conflicts with active x-interval [{prev_x0}, {prev_x1})"
            );
        }
        if let Some((&next_x0, &next_x1)) = active_x.range(rx0..rx1).next() {
            bail!(
                "overlapping TileRect {rect:?} conflicts with active x-interval [{next_x0}, {next_x1})"
            );
        }

        active_x.insert(rx0, rx1);
        expire.push(Reverse((ry1, rx0)));
    }

    Ok(total_pixels)
}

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
use std::ptr;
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
use crate::filtering::tile_cache::SlotHashes;
use crate::filtering::tile_hash;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::prelude::*;
use crate::serialization::framing::CopyRect;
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

/// Copies `rect` from `src` (`wl_shm` via [`BufferPointer`]) into `shadow`.
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow` and disjoint from all
/// regions concurrently accessed by other threads.
#[inline]
pub(crate) unsafe fn copy_rect_to_shadow(
    src: BufferPointer<u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
) {
    let stride = shadow.stride();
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
        let dst_row = unsafe { shadow.row_mut(y0 + ry, x_bytes, row_bytes) };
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
pub enum BaseScanEntry {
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
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
) -> bool {
    let x0 = rect.x as usize;
    let x_bytes = x0 * 4;
    let w = rect.w as usize;
    let y0 = rect.y as usize;
    let h = rect.h as usize;

    for ry in 0..h {
        let src_row = src_img.sub_row(y0 + ry, x0, w);
        // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers,
        // and `Vec4u8` is `repr(C, packed)` (align 1).
        let dst_row = unsafe {
            slice::from_raw_parts_mut(shadow.row_ptr(y0 + ry, x_bytes).cast::<Vec4u8>(), w)
        };
        if kernel.diff_and_update_row::<HAS_ALPHA>(src_row, dst_row) {
            for rem_ry in (ry + 1)..h {
                let rem_src = src_img.sub_row(y0 + rem_ry, x0, w);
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
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    y0: usize,
    y1: usize,
    slot_base: usize,
    dirty_slots: &[AtomicBool],
    slot_hashes: Option<&SlotHashes>,
) {
    let width = src_img.width();
    let stride = shadow.stride();
    assert_eq!(src_img.stride() * 4, stride);
    let n_qx = dirty_slots.len();
    let mut qx_dirty = vec![false; n_qx];
    let mut dirty_count = 0usize;
    let mut hashed_all = false;

    for y in y0..y1 {
        if dirty_count == n_qx {
            if let Some(hashes) = slot_hashes {
                // Fuse remaining shadow copy + full-quadrant keyed 128-bit
                // hashing per quadrant while rows `[y0..y)` stay L2-hot.
                let copy_from_ry = y - y0;
                let qh = (y1 - y0) as u32;
                let mut qx_x = 0usize;
                for qx in 0..n_qx {
                    let qw = (width - qx_x).min(SUBTILE_W);
                    let qrect = TileRect {
                        x: qx_x as u32,
                        y: y0 as u32,
                        w: qw as u32,
                        h: qh,
                    };
                    // SAFETY: `[y0, y1)` is strictly disjoint across workers,
                    // rows `[y0..y)` are initialized in `shadow`, and
                    // `slot_base + qx` is exclusively owned by this sub-band.
                    let h = unsafe {
                        tile_hash::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                            hashes.key(),
                            data,
                            shadow.as_mut_ptr(),
                            stride,
                            qrect,
                            copy_from_ry,
                        )
                    };
                    // SAFETY: `slot_base + qx` is exclusively owned by this sub-band.
                    unsafe { hashes.write(slot_base + qx, h) };
                    qx_x += qw;
                }
                hashed_all = true;
            } else {
                let vis_bytes = width * 4;
                if stride == vis_bytes {
                    let off = y * stride;
                    let bytes = (y1 - y) * stride;
                    let (_, after) = data.split_at(off);
                    let (chunk, _) = after.split_at(bytes);
                    // SAFETY: `[y0, y1)` is strictly disjoint across workers.
                    let dst = unsafe { shadow.row_mut(y, 0, bytes) };
                    chunk.copy_to_nonoverlapping(dst);
                } else {
                    for ry in y..y1 {
                        let off = ry * stride;
                        let (_, after) = data.split_at(off);
                        let (chunk, _) = after.split_at(vis_bytes);
                        // SAFETY: `[y0, y1)` is strictly disjoint across workers.
                        let dst = unsafe { shadow.row_mut(ry, 0, vis_bytes) };
                        chunk.copy_to_nonoverlapping(dst);
                    }
                }
            }
            break;
        }

        let row_aos = src_img.row(y);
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

    if !hashed_all && let Some(hashes) = slot_hashes {
        let qh = (y1 - y0) as u32;
        let mut qx_x = 0usize;
        for (qx, &dirty) in qx_dirty.iter().enumerate() {
            let qw = (width - qx_x).min(SUBTILE_W);
            if dirty {
                let qrect = TileRect {
                    x: qx_x as u32,
                    y: y0 as u32,
                    w: qw as u32,
                    h: qh,
                };
                // SAFETY: `[y0, y1)` is strictly disjoint across workers and finalized in `shadow`.
                let h = unsafe {
                    tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                        hashes.key(),
                        shadow.as_ptr(),
                        stride,
                        qrect,
                    )
                };
                // SAFETY: `slot_base + qx` is exclusively owned by this sub-band.
                unsafe { hashes.write(slot_base + qx, h) };
            }
            qx_x += qw;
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
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    dirty_flags: &[AtomicBool],
    slot_hashes: Option<&SlotHashes>,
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
                    diff_and_update_strip_with::<K, HAS_ALPHA>(kernel, src_img, shadow, rect)
                } {
                    if let Some(hashes) = slot_hashes {
                        // SAFETY: `rect` is exclusively owned and finalized in `shadow`.
                        let h = unsafe {
                            tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                                hashes.key(),
                                shadow.as_ptr(),
                                shadow.stride(),
                                rect,
                            )
                        };
                        // SAFETY: `slot_idx` is exclusively owned by this sub-band.
                        unsafe { hashes.write(slot_idx, h) };
                    }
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
                        src_img,
                        shadow,
                        y0 as usize,
                        y1 as usize,
                        slot_base,
                        slots,
                        slot_hashes,
                    );
                }
            },
        }
    }
}

struct DiffAndUpdateWorker<'a, 'b, 's, const HAS_ALPHA: bool> {
    data: BufferPointer<'b, u8>,
    src_img: ImagePointer<'b, Vec4u8>,
    shadow: DisjointImageMut<'s, u8>,
    n_qx: usize,
    sub_bands: &'a [ScanSubBand],
    dirty_flags: &'a [AtomicBool],
    slot_hashes: Option<&'a SlotHashes>,
    next_sub: &'a AtomicUsize,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for DiffAndUpdateWorker<'_, '_, '_, HAS_ALPHA> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller of `diff_and_update_worker` guarantees `sub_bands`
        // cover strictly in-bounds, pairwise-disjoint regions in `shadow`.
        unsafe {
            diff_and_update_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.data,
                self.src_img,
                self.shadow,
                self.n_qx,
                self.sub_bands,
                self.dirty_flags,
                self.slot_hashes,
                self.next_sub,
            );
        }
    }
}

/// Finds the contiguous `sub_bands` index range `[sb_start, sb_end)` that
/// overlaps `sr.footprint()`, returning `None` if empty or if any overlapping
/// sub-band is not a [`ScanSubBand::RowBand2D`].
pub(crate) fn scroll_sub_band_range_if_2d(
    sub_bands: &[ScanSubBand],
    sr: CopyRect,
) -> Option<(usize, usize)> {
    let fp = sr.footprint();
    let sr_y0 = fp.y;
    let sr_y1 = fp.y + fp.h;
    let mut start = sub_bands.len();
    let mut end = 0usize;
    for (idx, sb) in sub_bands.iter().enumerate() {
        let (y0, y1, is_2d) = match *sb {
            ScanSubBand::RowBand2D { y0, y1, .. } => (y0, y1, true),
            ScanSubBand::Strip1D { rect, .. } => (rect.y, rect.y + rect.h, false),
        };
        if y1 > sr_y0 && y0 < sr_y1 {
            if !is_2d {
                return None;
            }
            start = start.min(idx);
            end = idx + 1;
        }
    }
    if start < end {
        Some((start, end))
    } else {
        None
    }
}

/// Fused vertical-scroll + shadow-diff helper for one `128`-px column `qx`
/// inside one `RowBand2D` sub-band.
///
/// # Safety
/// Caller must guarantee column `qx` (`[cx0, cx0 + cw)`) across `scroll_bands`
/// is exclusively owned by this worker, `band` is a [`ScanSubBand::RowBand2D`]
/// within `src`/`shadow` bounds, and rows are visited in overlap-safe order
/// (`move_up` ascending, `!move_up` descending).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_scroll_band_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    sr_dy: isize,
    sr_dst_y0: usize,
    sr_dst_y1: usize,
    move_up: bool,
    cx0: usize,
    cw: usize,
    ov_x_bytes: usize,
    ov_bytes: usize,
    qx: usize,
    band: &ScanSubBand,
    dirty_flags: &[AtomicBool],
    slot_hashes: Option<&SlotHashes>,
) {
    let ScanSubBand::RowBand2D { y0, y1, slot_base } = *band else {
        unreachable!("scroll bands must be RowBand2D");
    };
    let y0 = y0 as usize;
    let y1 = y1 as usize;
    assert!(y1 <= src.height());
    let cx0_bytes = cx0 * 4;
    let band_overlaps_dst = ov_bytes > 0 && y1 > sr_dst_y0 && y0 < sr_dst_y1;
    let mut dirty = false;

    if move_up {
        for y in y0..y1 {
            if band_overlaps_dst && y >= sr_dst_y0 && y < sr_dst_y1 {
                let src_y = (y as isize - sr_dy) as usize;
                // SAFETY: `src_y > y`, `[ov_start, ov_end)` lies inside this
                // worker's exclusive column stripe, and top-to-bottom traversal
                // guarantees `shadow[src_y]` has not yet been overwritten.
                unsafe {
                    ptr::copy_nonoverlapping(
                        shadow.row_ptr(src_y, ov_x_bytes),
                        shadow.row_ptr(y, ov_x_bytes),
                        ov_bytes,
                    );
                }
            }
            let src_chunk = src.sub_row(y, cx0, cw);
            // SAFETY: Created after `ptr::copy_nonoverlapping`; exclusive column stripe.
            let dst_chunk = unsafe {
                slice::from_raw_parts_mut(shadow.row_ptr(y, cx0_bytes).cast::<Vec4u8>(), cw)
            };
            if kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk) {
                dirty = true;
            }
        }
    } else {
        for y in (y0..y1).rev() {
            if band_overlaps_dst && y >= sr_dst_y0 && y < sr_dst_y1 {
                let src_y = (y as isize - sr_dy) as usize;
                // SAFETY: `src_y < y`, `[ov_start, ov_end)` lies inside this
                // worker's exclusive column stripe, and bottom-to-top traversal
                // guarantees `shadow[src_y]` has not yet been overwritten.
                unsafe {
                    ptr::copy_nonoverlapping(
                        shadow.row_ptr(src_y, ov_x_bytes),
                        shadow.row_ptr(y, ov_x_bytes),
                        ov_bytes,
                    );
                }
            }
            let src_chunk = src.sub_row(y, cx0, cw);
            // SAFETY: Created after `ptr::copy_nonoverlapping`; exclusive column stripe.
            let dst_chunk = unsafe {
                slice::from_raw_parts_mut(shadow.row_ptr(y, cx0_bytes).cast::<Vec4u8>(), cw)
            };
            if kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk) {
                dirty = true;
            }
        }
    }

    if dirty {
        if let Some(hashes) = slot_hashes {
            let qrect = TileRect {
                x: cx0 as u32,
                y: y0 as u32,
                w: cw as u32,
                h: (y1 - y0) as u32,
            };
            // SAFETY: Column `qx` across `[y0, y1)` is exclusively owned and finalized in `shadow`.
            let h = unsafe {
                tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                    hashes.key(),
                    shadow.as_ptr(),
                    shadow.stride(),
                    qrect,
                )
            };
            // SAFETY: `slot_base + qx` is exclusively owned by this column worker.
            unsafe { hashes.write(slot_base + qx, h) };
        }
        dirty_flags[slot_base + qx].store(true, Ordering::Relaxed);
    }
}

/// Fused vertical-scroll + shadow-diff pass over column `qx` across all
/// `scroll_bands` in overlap-safe row order.
///
/// # Safety
/// Caller must guarantee `sr.is_pure_vertical()`, every entry in `scroll_bands`
/// is a [`ScanSubBand::RowBand2D`] in ascending `y` order covering `sr.footprint()`,
/// and column `qx` is exclusively owned by this worker.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_scroll_column_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    scroll_bands: &[ScanSubBand],
    sr: CopyRect,
    qx: usize,
    dirty_flags: &[AtomicBool],
    slot_hashes: Option<&SlotHashes>,
) {
    assert!(sr.is_pure_vertical());
    let width = src.width();
    let cx0 = qx * SUBTILE_W;
    let cx1 = (cx0 + SUBTILE_W).min(width);
    let cw = cx1 - cx0;
    let sr_x0 = sr.dst_x as usize;
    let sr_x1 = (sr.dst_x + sr.w) as usize;
    let ov_start = cx0.max(sr_x0).min(cx1);
    let ov_end = cx1.min(sr_x1).max(ov_start);
    let ov_bytes = (ov_end - ov_start) * 4;
    let ov_x_bytes = ov_start * 4;

    let sr_dst_y0 = sr.dst_y as usize;
    let sr_dst_y1 = (sr.dst_y + sr.h) as usize;
    let move_up = sr.dst_y < sr.src_y;
    let sr_dy = sr.dy() as isize;

    if move_up {
        for band in scroll_bands {
            // SAFETY: Caller guarantees exclusive column ownership and ascending band order.
            unsafe {
                diff_and_update_scroll_band_with::<K, HAS_ALPHA>(
                    kernel,
                    src,
                    shadow,
                    sr_dy,
                    sr_dst_y0,
                    sr_dst_y1,
                    true,
                    cx0,
                    cw,
                    ov_x_bytes,
                    ov_bytes,
                    qx,
                    band,
                    dirty_flags,
                    slot_hashes,
                );
            }
        }
    } else {
        for band in scroll_bands.iter().rev() {
            // SAFETY: Caller guarantees exclusive column ownership and descending band order.
            unsafe {
                diff_and_update_scroll_band_with::<K, HAS_ALPHA>(
                    kernel,
                    src,
                    shadow,
                    sr_dy,
                    sr_dst_y0,
                    sr_dst_y1,
                    false,
                    cx0,
                    cw,
                    ov_x_bytes,
                    ov_bytes,
                    qx,
                    band,
                    dirty_flags,
                    slot_hashes,
                );
            }
        }
    }
}

/// Parallel Phase-A worker for a single pure-vertical [`CopyRect`], processing
/// sub-bands above/below the scroll footprint row-wise and sub-bands inside the
/// footprint by disjoint `128`-px columns in overlap-safe order.
///
/// # Safety
/// Every entry in `sub_bands` must cover strictly in-bounds, pairwise-disjoint
/// regions in `shadow`, and `scroll_sub_band_range_if_2d(sub_bands, sr)` must
/// return `Some`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_scroll_worker_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    sr: CopyRect,
    dirty_flags: &[AtomicBool],
    slot_hashes: Option<&SlotHashes>,
    next_task: &AtomicUsize,
) {
    let (sb_start, sb_end) = scroll_sub_band_range_if_2d(sub_bands, sr).unwrap_or((0, 0));
    let scroll_bands = &sub_bands[sb_start..sb_end];
    let n_before = sb_start;
    let n_after = sub_bands.len() - sb_end;
    let total_tasks = n_qx + n_before + n_after;

    loop {
        let task = next_task.fetch_add(1, Ordering::Relaxed);
        if task >= total_tasks {
            break;
        }
        if task < n_qx {
            // SAFETY: Each `task = qx < n_qx` is claimed once and exclusively
            // owns column `qx` across `scroll_bands`.
            unsafe {
                diff_and_update_scroll_column_with::<K, HAS_ALPHA>(
                    kernel,
                    src_img,
                    shadow,
                    scroll_bands,
                    sr,
                    task,
                    dirty_flags,
                    slot_hashes,
                );
            }
        } else {
            let rem = task - n_qx;
            let sb_idx = if rem < n_before {
                rem
            } else {
                sb_end + (rem - n_before)
            };
            match sub_bands[sb_idx] {
                ScanSubBand::Strip1D { rect, slot_idx } => {
                    // SAFETY: Non-scroll sub-bands are disjoint from `scroll_bands` and each other.
                    if unsafe {
                        diff_and_update_strip_with::<K, HAS_ALPHA>(kernel, src_img, shadow, rect)
                    } {
                        if let Some(hashes) = slot_hashes {
                            // SAFETY: `rect` is exclusively owned and finalized in `shadow`.
                            let h = unsafe {
                                tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                                    hashes.key(),
                                    shadow.as_ptr(),
                                    shadow.stride(),
                                    rect,
                                )
                            };
                            // SAFETY: `slot_idx` is exclusively owned by this sub-band.
                            unsafe { hashes.write(slot_idx, h) };
                        }
                        dirty_flags[slot_idx].store(true, Ordering::Relaxed);
                    }
                },
                ScanSubBand::RowBand2D { y0, y1, slot_base } => {
                    let slots = &dirty_flags[slot_base..slot_base + n_qx];
                    // SAFETY: Non-scroll sub-bands are disjoint from `scroll_bands` and each other.
                    unsafe {
                        diff_and_update_row_band_2d_with::<K, HAS_ALPHA>(
                            kernel,
                            data,
                            src_img,
                            shadow,
                            y0 as usize,
                            y1 as usize,
                            slot_base,
                            slots,
                            slot_hashes,
                        );
                    }
                },
            }
        }
    }
}

struct DiffAndUpdateScrollWorker<'a, 'b, 's, const HAS_ALPHA: bool> {
    data: BufferPointer<'b, u8>,
    src_img: ImagePointer<'b, Vec4u8>,
    shadow: DisjointImageMut<'s, u8>,
    n_qx: usize,
    sub_bands: &'a [ScanSubBand],
    sr: CopyRect,
    dirty_flags: &'a [AtomicBool],
    slot_hashes: Option<&'a SlotHashes>,
    next_task: &'a AtomicUsize,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel
    for DiffAndUpdateScrollWorker<'_, '_, '_, HAS_ALPHA>
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller of `diff_and_update_scroll_worker` upholds all
        // `diff_and_update_scroll_worker_with` invariants.
        unsafe {
            diff_and_update_scroll_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.data,
                self.src_img,
                self.shadow,
                self.n_qx,
                self.sub_bands,
                self.sr,
                self.dirty_flags,
                self.slot_hashes,
                self.next_task,
            );
        }
    }
}

/// Dispatches the fused vertical-scroll Phase-A shadow-diff worker under `tier`.
///
/// # Safety
/// Caller must uphold [`diff_and_update_scroll_worker_with`] invariants.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn diff_and_update_scroll_worker(
    tier: arch::Tier,
    has_alpha: bool,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    sr: CopyRect,
    dirty_flags: &[AtomicBool],
    slot_hashes: Option<&SlotHashes>,
    next_task: &AtomicUsize,
) {
    // SAFETY: Caller upholds `diff_and_update_scroll_worker_with` invariants.
    unsafe {
        if has_alpha {
            tier.dispatch_unsafe(DiffAndUpdateScrollWorker::<true> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                sr,
                dirty_flags,
                slot_hashes,
                next_task,
            });
        } else {
            tier.dispatch_unsafe(DiffAndUpdateScrollWorker::<false> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                sr,
                dirty_flags,
                slot_hashes,
                next_task,
            });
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
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    dirty_flags: &[AtomicBool],
    slot_hashes: Option<&SlotHashes>,
    next_sub: &AtomicUsize,
) {
    // SAFETY: Caller upholds `diff_and_update_worker_with` invariants.
    unsafe {
        if has_alpha {
            tier.dispatch_unsafe(DiffAndUpdateWorker::<true> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                dirty_flags,
                slot_hashes,
                next_sub,
            });
        } else {
            tier.dispatch_unsafe(DiffAndUpdateWorker::<false> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                dirty_flags,
                slot_hashes,
                next_sub,
            });
        }
    }
}

#[cfg(test)]
pub(crate) unsafe fn diff_and_update_strip_with_tier<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
) -> bool {
    struct Visitor<'b, 's, const HAS_ALPHA: bool> {
        src_img: ImagePointer<'b, Vec4u8>,
        shadow: DisjointImageMut<'s, u8>,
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
                    self.src_img,
                    self.shadow,
                    self.rect,
                )
            }
        }
    }

    // SAFETY: Caller upholds `diff_and_update_strip_with` invariants.
    unsafe {
        tier.dispatch_unsafe(Visitor::<HAS_ALPHA> {
            src_img,
            shadow,
            rect,
        })
    }
}

#[cfg(test)]
pub(crate) unsafe fn diff_and_update_row_band_2d_with_tier<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    y0: usize,
    y1: usize,
    dirty_slots: &[AtomicBool],
) {
    struct Visitor<'a, 'b, 's, const HAS_ALPHA: bool> {
        data: BufferPointer<'b, u8>,
        src_img: ImagePointer<'b, Vec4u8>,
        shadow: DisjointImageMut<'s, u8>,
        y0: usize,
        y1: usize,
        dirty_slots: &'a [AtomicBool],
    }

    impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for Visitor<'_, '_, '_, HAS_ALPHA> {
        type Output = ();

        #[inline(always)]
        unsafe fn call<K: RowKernel>(self, kernel: K) {
            // SAFETY: Caller upholds `diff_and_update_row_band_2d_with` invariants.
            unsafe {
                diff_and_update_row_band_2d_with::<K, HAS_ALPHA>(
                    kernel,
                    self.data,
                    self.src_img,
                    self.shadow,
                    self.y0,
                    self.y1,
                    0,
                    self.dirty_slots,
                    None,
                );
            }
        }
    }

    // SAFETY: Caller upholds `diff_and_update_row_band_2d_with` invariants.
    unsafe {
        tier.dispatch_unsafe(Visitor::<HAS_ALPHA> {
            data,
            src_img,
            shadow,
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

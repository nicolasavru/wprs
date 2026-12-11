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

//! Row-band damage merging and 2D tile partitioning.

use crate::filtering::MIN_2D_BAND_HEIGHT;
use crate::prelude::*;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::TILE_H;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TileRect;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferMetadata;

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

fn push_region_tiles(out: &mut Vec<TileRect>, width: u32, y0: u32, y1: u32) {
    let band_h = y1 - y0;
    if band_h < MIN_2D_BAND_HEIGHT {
        // Emit a single full-width 1D strip for normal displays, splitting
        // horizontally only if `width * band_h > TILE_PIXELS` so every tile
        // stays within L2 scratch bounds.
        let max_strip_w = (TILE_PIXELS as u32 / band_h).max(1);
        let mut x = 0u32;
        while x < width {
            let w = (width - x).min(max_strip_w);
            out.push(TileRect {
                x,
                y: y0,
                w,
                h: band_h,
            });
            x += w;
        }
        return;
    }

    let mut y = y0;
    while y < y1 {
        let h = (y1 - y).min(TILE_H as u32);
        let mut x = 0u32;
        while x < width {
            let w = (width - x).min(TILE_W as u32);
            out.push(TileRect { x, y, w, h });
            x += w;
        }
        y += h;
    }
}

/// Validates `bands` (when `Some`: sorted, non-overlapping, non-empty,
/// `y1 <= height`) and partitions the full frame (`None`) or each damaged band
/// into clipped `256x256` 2D tiles (with `< 8`-row 1D strip fallback).
/// `metadata` must already pass [`BufferMetadata::validate`].
pub(crate) fn partition_tiles(
    metadata: &BufferMetadata,
    bands: Option<&[RowBand]>,
) -> Result<Vec<TileRect>> {
    let width = metadata.width as u32;
    let height = metadata.height as u32;
    let mut rects = Vec::new();
    match bands {
        None => push_region_tiles(&mut rects, width, 0, height),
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
                push_region_tiles(&mut rects, width, band.y0, band.y1);
            }
        },
    }
    Ok(rects)
}

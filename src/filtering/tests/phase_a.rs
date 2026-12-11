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

use crate::filtering::compute_partial_row_bands;
use crate::filtering::partition_tiles;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::TileRect;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;

#[test]
fn test_partition_tiles_2d_and_thin_band_fallback() {
    let meta = BufferMetadata {
        width: 3840,
        height: 2160,
        stride: 3840 * 4,
        format: BufferFormat::Xrgb8888,
    };
    // Full 4K frame: 15 x 9 = 135 tiles (bottom row clipped to h = 112).
    let full = partition_tiles(&meta, None).unwrap();
    assert_eq!(full.len(), 15 * 9);
    assert_eq!(
        full[0],
        TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        }
    );
    assert_eq!(
        *full.last().unwrap(),
        TileRect {
            x: 3584,
            y: 2048,
            w: 256,
            h: 112,
        }
    );

    // Partial `< 8`-row bands emit 1 full-width 1D strip each.
    for h in [1u32, 7] {
        let strip = partition_tiles(
            &meta,
            Some(&[RowBand {
                y0: 100,
                y1: 100 + h,
            }]),
        )
        .unwrap();
        assert_eq!(
            strip,
            vec![TileRect {
                x: 0,
                y: 100,
                w: 3840,
                h,
            }]
        );
    }

    // Exact `band_h == 8` crosses into 2D `256x8` tiling (15 tiles on 4K).
    let band8 = partition_tiles(&meta, Some(&[RowBand { y0: 100, y1: 108 }])).unwrap();
    assert_eq!(band8.len(), 15);
    assert_eq!(
        band8[0],
        TileRect {
            x: 0,
            y: 100,
            w: 256,
            h: 8,
        }
    );

    // Ultra-wide thin strip (`width = 20000, h = 7` -> `140,000 > TILE_PIXELS`) splits cleanly
    // so every tile remains `<= TILE_PIXELS`.
    let wide_meta = BufferMetadata {
        width: 20_000,
        height: 20,
        stride: 20_000 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let wide_strips = partition_tiles(&wide_meta, Some(&[RowBand { y0: 0, y1: 7 }])).unwrap();
    assert_eq!(wide_strips.len(), 3);
    assert!(wide_strips.iter().all(|r| r.checked_pixels().is_ok()));
    assert_eq!(wide_strips.iter().map(|r| r.w).sum::<u32>(), 20_000);

    // Empty bands -> 0 tiles; invalid bands -> Err.
    assert!(partition_tiles(&meta, Some(&[])).unwrap().is_empty());
    for bad_bands in [
        vec![RowBand { y0: 5, y1: 5 }],
        vec![RowBand { y0: 10, y1: 5 }],
        vec![RowBand { y0: 10, y1: 20 }, RowBand { y0: 15, y1: 25 }],
        vec![RowBand { y0: 2150, y1: 2161 }],
    ] {
        assert!(partition_tiles(&meta, Some(&bad_bands)).is_err());
    }
}

#[test]
fn test_compute_partial_row_bands() {
    assert_eq!(compute_partial_row_bands(&[], 3840, 2160), None);
    for (w, h) in [(0, 2160), (-1, 2160), (3840, 0), (3840, -1)] {
        assert_eq!(
            compute_partial_row_bands(&[Rectangle::new(0, 0, 10, 10)], w, h),
            None,
            "expected None for dimensions ({w}, {h})"
        );
    }
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, 3840, 2160)], 3840, 2160),
        None
    );
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, i32::MAX, i32::MAX)], 3840, 2160),
        None
    );
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, 100, 1620)], 3840, 2160),
        None
    );
    assert_eq!(
        compute_partial_row_bands(&[Rectangle::new(0, 0, 100, 1619)], 3840, 2160),
        Some(vec![RowBand { y0: 0, y1: 1619 }])
    );
    assert_eq!(
        compute_partial_row_bands(
            &[
                Rectangle::new(10, 500, 50, 40),
                Rectangle::new(-10, -20, 100, 35),
                Rectangle::new(3800, 2150, 100, 30),
                Rectangle::new(0, 540, 20, 10),
                Rectangle::new(0, 510, 20, 20),
            ],
            3840,
            2160,
        ),
        Some(vec![
            RowBand { y0: 0, y1: 15 },
            RowBand { y0: 500, y1: 550 },
            RowBand { y0: 2150, y1: 2160 },
        ])
    );
    for rect in [
        Rectangle::new(-100, -100, 20, 20),
        Rectangle::new(-20, 10, 20, 20),
        Rectangle::new(3840, 10, 20, 20),
        Rectangle::new(10, -20, 20, 20),
        Rectangle::new(10, 2160, 20, 20),
        Rectangle::new(10, 10, 0, 20),
        Rectangle::new(10, 10, 20, -5),
        Rectangle::new(10, 10, -5, 20),
    ] {
        assert_eq!(
            compute_partial_row_bands(&[rect], 3840, 2160),
            Some(Vec::new()),
            "expected empty bands for {rect:?}"
        );
    }
}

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

use std::mem::MaybeUninit;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

use super::test_vec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ScalarKernel;
use crate::filtering::arch;
use crate::filtering::compute_partial_row_bands;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::SlotDirty;
use crate::filtering::phase_a::copy_and_scan_rect_to_shadow_with;
use crate::filtering::phase_a::copy_rect_to_shadow;
use crate::filtering::phase_a::diff_and_update_row_band_2d_with_tier;
use crate::filtering::phase_a::diff_and_update_strip_with_tier;
use crate::filtering::phase_a::merge_cropped_quad_slots;
use crate::filtering::phase_a::plan_incremental_scan;
use crate::filtering::phase_a::tile_quadrants;
use crate::filtering::phase_a::zero_shadow_row_padding;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::validate_tile_rects;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::TileRect;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::vec4u8::Vec4u8;

fn plan_rects(
    meta: &BufferMetadata,
    bands: Option<&[RowBand]>,
) -> crate::prelude::Result<Vec<TileRect>> {
    Ok(plan_incremental_scan(meta, bands)?
        .1
        .into_iter()
        .map(BaseScanEntry::rect)
        .collect())
}

#[test]
fn test_partition_tiles_2d_and_thin_band_fallback() {
    let meta = BufferMetadata {
        width: 3840,
        height: 2160,
        stride: 3840 * 4,
        format: BufferFormat::Xrgb8888,
    };
    // Full 4K frame: 15 x 9 = 135 tiles (bottom row clipped to h = 112).
    let full = plan_rects(&meta, None).unwrap();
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
        let strip = plan_rects(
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
    let band8 = plan_rects(&meta, Some(&[RowBand { y0: 100, y1: 108 }])).unwrap();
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
    let wide_strips = plan_rects(&wide_meta, Some(&[RowBand { y0: 0, y1: 7 }])).unwrap();
    assert_eq!(wide_strips.len(), 3);
    assert!(wide_strips.iter().all(|r| r.checked_pixels().is_ok()));
    assert_eq!(wide_strips.iter().map(|r| r.w).sum::<u32>(), 20_000);

    // Empty bands -> 0 tiles; invalid bands -> Err.
    assert!(plan_rects(&meta, Some(&[])).unwrap().is_empty());
    for bad_bands in [
        vec![RowBand { y0: 5, y1: 5 }],
        vec![RowBand { y0: 10, y1: 5 }],
        vec![RowBand { y0: 10, y1: 20 }, RowBand { y0: 15, y1: 25 }],
        vec![RowBand { y0: 2150, y1: 2161 }],
    ] {
        assert!(plan_rects(&meta, Some(&bad_bands)).is_err());
    }
}

#[test]
fn test_tile_quadrants_clipping() {
    let (q4, n4) = tile_quadrants(TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    });
    assert_eq!(n4, 4);
    assert_eq!(
        &q4[..n4],
        &[
            TileRect {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 128,
                y: 0,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 0,
                y: 128,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 128,
                y: 128,
                w: 128,
                h: 128,
            },
        ]
    );
    let (q2h, n2h) = tile_quadrants(TileRect {
        x: 0,
        y: 2048,
        w: 256,
        h: 112,
    });
    assert_eq!(n2h, 2);
    assert_eq!(
        &q2h[..n2h],
        &[
            TileRect {
                x: 0,
                y: 2048,
                w: 128,
                h: 112,
            },
            TileRect {
                x: 128,
                y: 2048,
                w: 128,
                h: 112,
            },
        ]
    );
    let (q2v, n2v) = tile_quadrants(TileRect {
        x: 1792,
        y: 0,
        w: 128,
        h: 256,
    });
    assert_eq!(n2v, 2);
    assert_eq!(
        &q2v[..n2v],
        &[
            TileRect {
                x: 1792,
                y: 0,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 1792,
                y: 128,
                w: 128,
                h: 128,
            },
        ]
    );
    let (q1, n1) = tile_quadrants(TileRect {
        x: 1792,
        y: 960,
        w: 128,
        h: 120,
    });
    assert_eq!(n1, 1);
    assert_eq!(
        q1[0],
        TileRect {
            x: 1792,
            y: 960,
            w: 128,
            h: 120,
        }
    );
}

#[test]
fn test_validate_tile_rects_sweep_line() {
    let tr = |x, y, w, h| TileRect { x, y, w, h };

    // Full non-overlapping mixed 256x256 + 128x128 + edge tiling.
    let mixed = [
        tr(0, 0, 256, 256),
        tr(256, 0, 128, 128),
        tr(384, 0, 64, 128),
        tr(256, 128, 192, 128),
        tr(0, 256, 448, 44),
    ];
    assert_eq!(validate_tile_rects(&mixed, 448, 300).unwrap(), 448 * 300);
    // Shuffled order must validate identically.
    let mut rev = mixed;
    rev.reverse();
    assert_eq!(validate_tile_rects(&rev, 448, 300).unwrap(), 448 * 300);
    assert_eq!(validate_tile_rects(&[], 448, 300).unwrap(), 0);

    // Overlaps: partial corner, contained, enclosing arriving later, duplicate,
    // and horizontal overlap with a tall earlier strip.
    for bad in [
        vec![tr(0, 0, 40, 40), tr(39, 39, 25, 25)],
        vec![tr(0, 0, 128, 128), tr(10, 10, 20, 20)],
        vec![tr(20, 0, 20, 60), tr(0, 30, 60, 10)],
        vec![tr(0, 0, 32, 32), tr(0, 0, 32, 32)],
        vec![tr(100, 0, 10, 200), tr(0, 50, 101, 10)],
    ] {
        assert!(
            validate_tile_rects(&bad, 256, 256).is_err(),
            "expected overlap err for {bad:?}"
        );
    }

    // Out-of-bounds and zero-dim rects.
    for bad in [
        tr(32, 0, 33, 64),
        tr(0, 32, 64, 33),
        tr(0, 0, 0, 10),
        tr(0, 0, 10, 0),
    ] {
        assert!(validate_tile_rects(&[bad], 64, 64).is_err());
    }
}

#[test]
fn test_shadow_diff_and_copy_miri_safe() {
    // Exercises `copy_rect_to_shadow`, `diff_and_update_strip`, and
    // `diff_and_update_row_band_2d` across every compiled, host-supported tier
    // (both packed and padded strides, partial-dirty and bulk-all-dirty fast
    // paths, Xrgb vs Argb).
    for tier in arch::Tier::supported_tiers() {
        for pad_bytes in [0usize, 12usize] {
            let width = 160usize;
            let height = 20usize;
            let stride = width * 4 + pad_bytes;
            let stride_px = stride / 4;
            let len = stride * height;

            let mut src = test_vec(len);
            let mut shadow = vec![0xAAu8; len];

            let src_ptr = src.as_ptr();
            // SAFETY: `src` outlives `bp` and `aos`.
            let bp = unsafe { BufferPointer::new(&src_ptr, len) };
            let aos = bp.cast::<Vec4u8>();
            let src_img = ImagePointer::new(aos, width, height, stride_px);
            let rect_band = TileRect {
                x: 0,
                y: 0,
                w: width as u32,
                h: 12,
            };
            let rect_strip = TileRect {
                x: 0,
                y: 12,
                w: width as u32,
                h: 4,
            };

            {
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: Both rects lie inside `shadow` and are accessed single-threaded.
                unsafe {
                    copy_rect_to_shadow(bp, shadow_rows.as_uninit(), rect_band);
                    copy_rect_to_shadow(bp, shadow_rows.as_uninit(), rect_strip);
                    assert!(!diff_and_update_strip_with_tier::<true>(
                        tier,
                        src_img,
                        shadow_rows,
                        rect_strip
                    ));
                    assert!(!diff_and_update_strip_with_tier::<false>(
                        tier,
                        src_img,
                        shadow_rows,
                        rect_strip
                    ));
                }
            }

            // Flip only byte 3 (X/alpha) in quadrant 0 of `[0..12)` -> ignored
            // on Xrgb, caught as tight `1x1` crop on Argb.
            let a_off = 5 * stride + 10 * 4 + 3;
            src[a_off] ^= 0xFF;
            let src_ptr = src.as_ptr();
            // SAFETY: `src` outlives `bp` and `aos`.
            let bp = unsafe { BufferPointer::new(&src_ptr, len) };
            let aos = bp.cast::<Vec4u8>();
            let src_img = ImagePointer::new(aos, width, height, stride_px);
            let slots_xrgb = [
                AtomicU32::new(SlotDirty::CLEAN_RAW),
                AtomicU32::new(SlotDirty::CLEAN_RAW),
            ];
            {
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: `[0..12)` lies inside `shadow` and is accessed single-threaded.
                unsafe {
                    diff_and_update_row_band_2d_with_tier::<false>(
                        tier,
                        bp,
                        src_img,
                        shadow_rows,
                        0,
                        12,
                        &slots_xrgb,
                    );
                }
            }
            assert_eq!(
                SlotDirty::decode(slots_xrgb[0].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_eq!(
                SlotDirty::decode(slots_xrgb[1].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_ne!(shadow[a_off], src[a_off]);

            let slots_argb = [
                AtomicU32::new(SlotDirty::CLEAN_RAW),
                AtomicU32::new(SlotDirty::CLEAN_RAW),
            ];
            {
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: `[0..12)` lies inside `shadow` and is accessed single-threaded.
                unsafe {
                    diff_and_update_row_band_2d_with_tier::<true>(
                        tier,
                        bp,
                        src_img,
                        shadow_rows,
                        0,
                        12,
                        &slots_argb,
                    );
                }
            }
            assert_eq!(
                SlotDirty::decode(slots_argb[0].load(Ordering::Relaxed)),
                SlotDirty::Cropped {
                    min_x: 10,
                    max_x: 11,
                    min_y: 5,
                    max_y: 6,
                    has_quad_hash: false,
                }
            );
            assert_eq!(
                SlotDirty::decode(slots_argb[1].load(Ordering::Relaxed)),
                SlotDirty::Clean
            );
            assert_eq!(shadow[a_off], src[a_off]);

            // Flip RGB across wide spans in BOTH quadrants (`> 45%` of each
            // quadrant's `12`-row height) to exercise the all-quadrants-full
            // bulk copy fast path.
            for y in 0..8usize {
                src[y * stride + 2 * 4] ^= 0x11;
                src[y * stride + 120 * 4] ^= 0x11;
                src[y * stride + 130 * 4] ^= 0x22;
                src[y * stride + 158 * 4] ^= 0x22;
            }
            let q0_off = 2 * 4;
            let q1_off = 130 * 4;
            let last_off = 11 * stride + 150 * 4;
            src[last_off] ^= 0x33;
            let src_ptr = src.as_ptr();
            // SAFETY: `src` outlives `bp` and `aos`.
            let bp = unsafe { BufferPointer::new(&src_ptr, len) };
            let aos = bp.cast::<Vec4u8>();
            let src_img = ImagePointer::new(aos, width, height, stride_px);
            let slots_all = [
                AtomicU32::new(SlotDirty::CLEAN_RAW),
                AtomicU32::new(SlotDirty::CLEAN_RAW),
            ];
            {
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: `[0..12)` lies inside `shadow` and is accessed single-threaded.
                unsafe {
                    diff_and_update_row_band_2d_with_tier::<false>(
                        tier,
                        bp,
                        src_img,
                        shadow_rows,
                        0,
                        12,
                        &slots_all,
                    );
                }
            }
            assert_eq!(
                SlotDirty::decode(slots_all[0].load(Ordering::Relaxed)),
                SlotDirty::Full
            );
            assert_eq!(
                SlotDirty::decode(slots_all[1].load(Ordering::Relaxed)),
                SlotDirty::Full
            );
            assert_eq!(shadow[q0_off], src[q0_off]);
            assert_eq!(shadow[q1_off], src[q1_off]);
            assert_eq!(shadow[last_off], src[last_off]);

            // Flip RGB in `rect_strip` (row 13 + trailing row 15).
            let strip_off = 13 * stride + 150 * 4;
            let strip_last = 15 * stride + 10 * 4;
            src[strip_off] ^= 0x5A;
            src[strip_last] ^= 0x3C;
            let src_ptr = src.as_ptr();
            // SAFETY: `src` outlives `bp` and `aos`.
            let bp = unsafe { BufferPointer::new(&src_ptr, len) };
            let aos = bp.cast::<Vec4u8>();
            let src_img = ImagePointer::new(aos, width, height, stride_px);
            {
                let shadow_rows = DisjointImageMut::from_slice(&mut shadow, stride);
                // SAFETY: `rect_strip` lies inside `shadow` and is accessed single-threaded.
                unsafe {
                    assert!(diff_and_update_strip_with_tier::<false>(
                        tier,
                        src_img,
                        shadow_rows,
                        rect_strip
                    ));
                }
            }
            assert_eq!(shadow[strip_off], src[strip_off]);
            assert_eq!(shadow[strip_last], src[strip_last]);

            // Stride padding on every row must stay untouched (`0xAA`).
            if pad_bytes > 0 {
                for y in 0..height {
                    assert_eq!(
                        &shadow[y * stride + width * 4..(y + 1) * stride],
                        &vec![0xAAu8; pad_bytes][..]
                    );
                }
            }
        }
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

#[test]
fn test_copy_rect_to_shadow_zero_width_or_height_is_noop() {
    let src = BufferPointer::from_slice(&[]);
    let mut shadow_buf = Vec::<MaybeUninit<u8>>::new();
    let shadow = DisjointImageMut::from_slice(&mut shadow_buf, 16);
    for rect in [
        TileRect {
            x: 0,
            y: 10,
            w: 0,
            h: 4,
        },
        TileRect {
            x: 10,
            y: 10,
            w: 4,
            h: 0,
        },
    ] {
        // SAFETY: `rect` is empty (`w == 0` or `h == 0`), so `copy_rect_to_shadow`
        // returns immediately without forming any pointer offset into `src` or `shadow`.
        unsafe { copy_rect_to_shadow(src, shadow, rect) };
    }
}

#[test]
#[should_panic(expected = "copy_rect_to_shadow")]
fn test_copy_rect_to_shadow_stride_overflow_panics() {
    let src = BufferPointer::from_slice(&[]);
    let mut shadow_buf = Vec::<MaybeUninit<u8>>::new();
    let shadow = DisjointImageMut::from_slice(&mut shadow_buf, usize::MAX);
    // SAFETY: `last_row * stride` overflows `usize` and panics before touching `shadow`.
    unsafe {
        copy_rect_to_shadow(
            src,
            shadow,
            TileRect {
                x: 0,
                y: 1,
                w: 1,
                h: 2,
            },
        );
    }
}

#[test]
fn test_merge_cropped_quad_slots_seams_and_disjoint_safety() {
    let tr = |x, y, w, h| TileRect { x, y, w, h };
    let unk = |x, y, w, h| (tr(x, y, w, h), RectScanMeta::UNKNOWN);
    let solid_a = RectScanMeta {
        solid_px: Some([10, 20, 30, 0xFF]),
        all_opaque: true,
    };
    let solid_b = RectScanMeta {
        solid_px: Some([40, 50, 60, 0xFF]),
        all_opaque: true,
    };
    let opaque = RectScanMeta {
        solid_px: None,
        all_opaque: true,
    };

    // Horizontal seam merge (`128x12 + 128x12 -> 256x12`), combining matching solid metadata.
    let mut g = [
        None,
        None,
        Some((tr(0, 244, 128, 12), solid_a)),
        Some((tr(128, 244, 128, 12), solid_a)),
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(g, [None, None, Some((tr(0, 244, 256, 12), solid_a)), None]);

    // Vertical seam merge (`12x128 + 12x128 -> 12x256`), different solids drop solid_px but keep all_opaque.
    let mut g = [
        None,
        Some((tr(244, 0, 12, 128), solid_a)),
        None,
        Some((tr(244, 128, 12, 128), solid_b)),
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(g, [None, Some((tr(244, 0, 12, 256), opaque)), None, None]);

    // 4-quadrant seam merge across both horizontal and vertical seams; any UNKNOWN degrades conservatively.
    let mut g = [
        Some((tr(0, 118, 128, 10), opaque)),
        Some((tr(128, 118, 128, 10), solid_a)),
        Some((tr(0, 128, 128, 10), solid_a)),
        Some(unk(128, 128, 128, 10)),
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(g, [Some(unk(0, 118, 256, 20)), None, None, None]);

    // Safety invariant: when `TL+TR` merge horizontally and `BL` is cropped
    // while `BR` is `None` (clean / Full / CacheHit), vertical merge MUST
    // NOT fire because merging `TL+TR` with `BL` would overlap `BR`.
    let mut g = [
        Some(unk(0, 118, 128, 10)),
        Some(unk(128, 118, 128, 10)),
        Some(unk(0, 128, 128, 10)),
        None,
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(
        g,
        [
            Some(unk(0, 118, 256, 10)),
            None,
            Some(unk(0, 128, 128, 10)),
            None,
        ]
    );
    let rects: Vec<TileRect> = g
        .into_iter()
        .flatten()
        .map(|(r, _)| r)
        .chain([tr(128, 128, 128, 128)])
        .collect();
    validate_tile_rects(&rects, 256, 256).unwrap();

    // Non-touching gap (`x=124` vs `x=130`) must NOT merge.
    let mut g = [
        Some(unk(0, 10, 124, 12)),
        Some(unk(130, 10, 126, 12)),
        None,
        None,
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(
        g,
        [
            Some(unk(0, 10, 124, 12)),
            Some(unk(130, 10, 126, 12)),
            None,
            None,
        ]
    );

    // Excess bounding-box slack (`128x2 + 128x40` -> union `256x40 = 10240`,
    // sum = `5376`, slack = `4864` >> cap) must NOT merge.
    let mut g = [
        Some(unk(0, 10, 128, 2)),
        Some(unk(128, 10, 128, 40)),
        None,
        None,
    ];
    merge_cropped_quad_slots(&mut g);
    assert_eq!(
        g,
        [
            Some(unk(0, 10, 128, 2)),
            Some(unk(128, 10, 128, 40)),
            None,
            None,
        ]
    );
}

#[test]
fn test_miri_copy_and_scan_rect_to_shadow_uninit() {
    for (width, height) in [(1usize, 1usize), (17, 5), (33, 9)] {
        for pad_bytes in [0usize, 12usize] {
            let stride = width * 4 + pad_bytes;
            let byte_len = height * stride;
            let width_bytes = width * 4;
            let rect = TileRect {
                x: 0,
                y: 0,
                w: width as u32,
                h: height as u32,
            };

            // 1. Solid Xrgb with varying garbage byte 3.
            let mut src = vec![0x55u8; byte_len];
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    src[off] = 0x10;
                    src[off + 1] = 0x20;
                    src[off + 2] = 0x30;
                    src[off + 3] = ((y * 13 + x * 7) & 0xFF) as u8;
                }
            }
            let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
            let p = src.as_ptr();
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let meta = {
                let sr = DisjointImageMut::from_uninit_slice(
                    &mut shadow.spare_capacity_mut()[..byte_len],
                    stride,
                );
                unsafe {
                    let m = copy_and_scan_rect_to_shadow_with::<ScalarKernel, false>(
                        ScalarKernel,
                        bp,
                        sr,
                        rect,
                    );
                    zero_shadow_row_padding(sr, width_bytes, rect);
                    m
                }
            };
            unsafe { shadow.set_len(byte_len) };
            assert_eq!(
                meta,
                RectScanMeta {
                    solid_px: Some([0x10, 0x20, 0x30, 0xFF]),
                    all_opaque: true,
                }
            );
            for y in 0..height {
                let row = y * stride;
                assert_eq!(
                    &shadow[row..row + width_bytes],
                    &src[row..row + width_bytes]
                );
            }

            // 2. Non-solid Argb opaque, then single pixel alpha = 0xFE at end.
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    src[off] = (x & 0xFF) as u8;
                    src[off + 1] = (y & 0xFF) as u8;
                    src[off + 2] = 0x77;
                    src[off + 3] = 0xFF;
                }
            }
            let mut shadow2: Vec<u8> = Vec::with_capacity(byte_len);
            let p2 = src.as_ptr();
            let bp2 = unsafe { BufferPointer::new(&p2, byte_len) };
            let meta2 = {
                let sr2 = DisjointImageMut::from_uninit_slice(
                    &mut shadow2.spare_capacity_mut()[..byte_len],
                    stride,
                );
                unsafe {
                    let m = copy_and_scan_rect_to_shadow_with::<ScalarKernel, true>(
                        ScalarKernel,
                        bp2,
                        sr2,
                        rect,
                    );
                    zero_shadow_row_padding(sr2, width_bytes, rect);
                    m
                }
            };
            unsafe { shadow2.set_len(byte_len) };
            assert!(meta2.all_opaque);
            assert_eq!(meta2.solid_px.is_some(), width == 1 && height == 1);

            src[(height - 1) * stride + (width - 1) * 4 + 3] = 0xFE;
            let mut shadow3: Vec<u8> = Vec::with_capacity(byte_len);
            let p3 = src.as_ptr();
            let bp3 = unsafe { BufferPointer::new(&p3, byte_len) };
            let meta3 = {
                let sr3 = DisjointImageMut::from_uninit_slice(
                    &mut shadow3.spare_capacity_mut()[..byte_len],
                    stride,
                );
                unsafe {
                    let m = copy_and_scan_rect_to_shadow_with::<ScalarKernel, true>(
                        ScalarKernel,
                        bp3,
                        sr3,
                        rect,
                    );
                    zero_shadow_row_padding(sr3, width_bytes, rect);
                    m
                }
            };
            unsafe { shadow3.set_len(byte_len) };
            assert!(!meta3.all_opaque);
            assert_eq!(meta3.solid_px.is_some(), width == 1 && height == 1);

            // 3. Matching 3-point pre-probe pixels `(0,0)`, `(w/2,h/2)`, `(w-1,h-1)`
            //    with a differing 4th non-probe pixel must still report non-solid / non-opaque.
            if width > 1 && height > 1 {
                for y in 0..height {
                    for x in 0..width {
                        let off = y * stride + x * 4;
                        src[off..off + 4].copy_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
                    }
                }
                // Perturb top-right `(width - 1, 0)` (not one of the 3 probe points).
                let fourth_off = (width - 1) * 4;
                src[fourth_off] ^= 0x01;
                let mut shadow4: Vec<u8> = Vec::with_capacity(byte_len);
                let p4 = src.as_ptr();
                let bp4 = unsafe { BufferPointer::new(&p4, byte_len) };
                let meta4_xrgb = {
                    let sr4 = DisjointImageMut::from_uninit_slice(
                        &mut shadow4.spare_capacity_mut()[..byte_len],
                        stride,
                    );
                    unsafe {
                        copy_and_scan_rect_to_shadow_with::<ScalarKernel, false>(
                            ScalarKernel,
                            bp4,
                            sr4,
                            rect,
                        )
                    }
                };
                assert_eq!(
                    meta4_xrgb,
                    RectScanMeta {
                        solid_px: None,
                        all_opaque: true,
                    }
                );
                src[fourth_off] ^= 0x01;
                src[fourth_off + 3] = 0xFE;
                let p5 = src.as_ptr();
                let bp5 = unsafe { BufferPointer::new(&p5, byte_len) };
                let meta4_argb = {
                    let sr4 = DisjointImageMut::from_uninit_slice(
                        &mut shadow4.spare_capacity_mut()[..byte_len],
                        stride,
                    );
                    unsafe {
                        copy_and_scan_rect_to_shadow_with::<ScalarKernel, true>(
                            ScalarKernel,
                            bp5,
                            sr4,
                            rect,
                        )
                    }
                };
                assert_eq!(
                    meta4_argb,
                    RectScanMeta {
                        solid_px: None,
                        all_opaque: false,
                    }
                );
            }
        }
    }
}

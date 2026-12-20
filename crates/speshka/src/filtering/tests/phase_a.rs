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
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use super::test_vec;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ClientTileCache;
use crate::filtering::FrameHints;
use crate::filtering::MIN_DORMANT_COMPRESS_BYTES;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::ServerTileCache;
use crate::filtering::ShadowBuffer;
use crate::filtering::ValidatedTileStream;
use crate::filtering::apply_copy_rects_in_place;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::compute_partial_row_bands;
use crate::filtering::decompress_and_unfilter_streaming;
use crate::filtering::encode::STACK_HOME_TILES_CAP;
use crate::filtering::encode::filter_and_compress_full_streaming_with_tier;
use crate::filtering::encode::filter_and_compress_incremental_streaming_impl;
use crate::filtering::filter_and_compress_full_streaming;
use crate::filtering::filter_and_compress_incremental_streaming;
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::CROP_CACHE_LOOKUP_MIN_PIXELS;
use crate::filtering::phase_a::CROP_MAX_AREA_PCT;
use crate::filtering::phase_a::MAX_STACK_OWNERS;
use crate::filtering::phase_a::PhaseASchedule;
use crate::filtering::phase_a::QuadBbox;
#[cfg(not(miri))]
use crate::filtering::phase_a::STACK_QX_CAP;
use crate::filtering::phase_a::ScanSubBand;
use crate::filtering::phase_a::SlotDirty;
use crate::filtering::phase_a::WorkBucket;
use crate::filtering::phase_a::WorkStealIter;
use crate::filtering::phase_a::contiguous_slice;
use crate::filtering::phase_a::copy_and_scan_rect_to_shadow_with;
use crate::filtering::phase_a::copy_rect_to_shadow;
use crate::filtering::phase_a::diff_and_update_row_band_2d_with_tier;
use crate::filtering::phase_a::diff_and_update_scroll_worker;
use crate::filtering::phase_a::diff_and_update_strip_with_tier;
use crate::filtering::phase_a::diff_and_update_worker;
use crate::filtering::phase_a::merge_cropped_quad_slots;
use crate::filtering::phase_a::parallel_compress_chunks_with;
use crate::filtering::phase_a::parallel_decompress_chunks_uninit_with;
use crate::filtering::phase_a::phase_b_owner_full_entry;
use crate::filtering::phase_a::phase_b_owner_non_scroll;
use crate::filtering::phase_a::plan_incremental_scan;
use crate::filtering::phase_a::sub_band_idx_for_rect;
use crate::filtering::phase_a::zero_shadow_row_padding;
use crate::filtering::scroll;
use crate::filtering::tile_cache;
use crate::filtering::tile_cache::SlotScans;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::validate_tile_rects;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::format::BufferFormat;
use crate::format::BufferMetadata;
use crate::format::CompressedTileStream;
use crate::format::CompressionMode;
use crate::format::CopyRect;
use crate::format::DamageRect;
use crate::format::JpegQuality;
use crate::format::JpegSubsamp;
use crate::format::RowBand;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::TileRect;
use crate::format::tile_quadrants;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::WorkerPool;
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
    assert_eq!(
        compute_partial_row_bands(&[] as &[DamageRect], 3840, 2160),
        None
    );
    for (w, h) in [(0, 2160), (-1, 2160), (3840, 0), (3840, -1)] {
        assert_eq!(
            compute_partial_row_bands(
                &[DamageRect {
                    x: 0,
                    y: 0,
                    w: 10,
                    h: 10
                }],
                w,
                h
            ),
            None,
            "expected None for dimensions ({w}, {h})"
        );
    }
    assert_eq!(
        compute_partial_row_bands(
            &[DamageRect {
                x: 0,
                y: 0,
                w: 3840,
                h: 2160
            }],
            3840,
            2160
        ),
        None
    );
    assert_eq!(
        compute_partial_row_bands(
            &[DamageRect {
                x: 0,
                y: 0,
                w: i32::MAX,
                h: i32::MAX
            }],
            3840,
            2160
        ),
        None
    );
    assert_eq!(
        compute_partial_row_bands(
            &[DamageRect {
                x: 0,
                y: 0,
                w: 100,
                h: 1620
            }],
            3840,
            2160
        ),
        None
    );
    assert_eq!(
        compute_partial_row_bands(
            &[DamageRect {
                x: 0,
                y: 0,
                w: 100,
                h: 1619
            }],
            3840,
            2160
        ),
        Some(vec![RowBand { y0: 0, y1: 1619 }])
    );
    assert_eq!(
        compute_partial_row_bands(
            &[
                DamageRect {
                    x: 10,
                    y: 500,
                    w: 50,
                    h: 40
                },
                DamageRect {
                    x: -10,
                    y: -20,
                    w: 100,
                    h: 35
                },
                DamageRect {
                    x: 3800,
                    y: 2150,
                    w: 100,
                    h: 30
                },
                DamageRect {
                    x: 0,
                    y: 540,
                    w: 20,
                    h: 10
                },
                DamageRect {
                    x: 0,
                    y: 510,
                    w: 20,
                    h: 20
                },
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
        DamageRect {
            x: -100,
            y: -100,
            w: 20,
            h: 20,
        },
        DamageRect {
            x: -20,
            y: 10,
            w: 20,
            h: 20,
        },
        DamageRect {
            x: 3840,
            y: 10,
            w: 20,
            h: 20,
        },
        DamageRect {
            x: 10,
            y: -20,
            w: 20,
            h: 20,
        },
        DamageRect {
            x: 10,
            y: 2160,
            w: 20,
            h: 20,
        },
        DamageRect {
            x: 10,
            y: 10,
            w: 0,
            h: 20,
        },
        DamageRect {
            x: 10,
            y: 10,
            w: 20,
            h: -5,
        },
        DamageRect {
            x: 10,
            y: 10,
            w: -5,
            h: 20,
        },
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
            // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let meta = {
                let sr = DisjointImageMut::from_uninit_slice(
                    &mut shadow.spare_capacity_mut()[..byte_len],
                    stride,
                );
                // SAFETY: `rect` covers the full `width x height` frame within `bp` and `sr`.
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
            // SAFETY: `copy_and_scan_rect_to_shadow_with` and `zero_shadow_row_padding` initialized all `byte_len` bytes.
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
            // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
            let bp2 = unsafe { BufferPointer::new(&p2, byte_len) };
            let meta2 = {
                let sr2 = DisjointImageMut::from_uninit_slice(
                    &mut shadow2.spare_capacity_mut()[..byte_len],
                    stride,
                );
                // SAFETY: `rect` covers the full `width x height` frame within `bp2` and `sr2`.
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
            // SAFETY: `copy_and_scan_rect_to_shadow_with` and `zero_shadow_row_padding` initialized all `byte_len` bytes.
            unsafe { shadow2.set_len(byte_len) };
            assert!(meta2.all_opaque);
            assert_eq!(meta2.solid_px.is_some(), width == 1 && height == 1);

            src[(height - 1) * stride + (width - 1) * 4 + 3] = 0xFE;
            let mut shadow3: Vec<u8> = Vec::with_capacity(byte_len);
            let p3 = src.as_ptr();
            // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
            let bp3 = unsafe { BufferPointer::new(&p3, byte_len) };
            let meta3 = {
                let sr3 = DisjointImageMut::from_uninit_slice(
                    &mut shadow3.spare_capacity_mut()[..byte_len],
                    stride,
                );
                // SAFETY: `rect` covers the full `width x height` frame within `bp3` and `sr3`.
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
            // SAFETY: `copy_and_scan_rect_to_shadow_with` and `zero_shadow_row_padding` initialized all `byte_len` bytes.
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
                // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
                let bp4 = unsafe { BufferPointer::new(&p4, byte_len) };
                let meta4_xrgb = {
                    let sr4 = DisjointImageMut::from_uninit_slice(
                        &mut shadow4.spare_capacity_mut()[..byte_len],
                        stride,
                    );
                    // SAFETY: `rect` covers the full `width x height` frame within `bp4` and `sr4`.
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
                // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
                let bp5 = unsafe { BufferPointer::new(&p5, byte_len) };
                let meta4_argb = {
                    let sr4 = DisjointImageMut::from_uninit_slice(
                        &mut shadow4.spare_capacity_mut()[..byte_len],
                        stride,
                    );
                    // SAFETY: `rect` covers the full `width x height` frame within `bp5` and `sr4`.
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

/// Verifies exact `SlotDirty`, 128-bit keyed hash, [`RectScanMeta`], and
/// `shadow` byte parity across every supported tier for quadrants transitioning
/// from clean -> small crop -> large crop (`>= 1024 px`) -> `bbox.full` at row
/// 0, mid-quadrant, and last row (under both `cache_non_empty = false` and
/// `true`, `HAS_ALPHA = false` and `true`, clipped edge quadrants, `n_qx >
/// STACK_HASH_CAP`, and scroll columns).
#[test]
fn test_quadrant_bbox_transitions_hash_meta_and_shadow_parity() {
    let key = tile_hash::TileHashKey::from_seed(0xC0DE_5168_CAFE_BEEF);
    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());

    let fill_frame = |w: usize, h: usize, stride: usize, seed: u32, garbage_x: bool| -> Vec<u8> {
        assert_eq!(stride % 4, 0);
        let stride_px = stride / 4;
        // Collect via `TrustedLen` iterator (`ptr::write`) instead of indexing
        // `buf[off] = ...` in a nested loop, which creates O(w * h) `&mut`
        // nodes in Miri Tree Borrows and turns frame setup quadratic.
        let pixels: Vec<[u8; 4]> = (0..h * stride_px)
            .map(|idx| {
                let y = idx / stride_px;
                let x = idx % stride_px;
                if x >= w {
                    return [0u8; 4];
                }
                let v = (x as u32)
                    .wrapping_mul(31)
                    .wrapping_add((y as u32).wrapping_mul(17))
                    .wrapping_add(seed);
                [
                    (v & 0xFF) as u8,
                    ((v >> 3) & 0xFF) as u8,
                    ((v >> 7) & 0xFF) as u8,
                    if garbage_x {
                        ((v >> 11) ^ 0xA5) as u8
                    } else {
                        0xFF
                    },
                ]
            })
            .collect();
        bytemuck::cast_slice(&pixels).to_vec()
    };

    let verify_band = |width: usize,
                       height: usize,
                       stride: usize,
                       base_shadow: &[u8],
                       src: &[u8],
                       has_alpha: bool,
                       cache_non_empty: bool,
                       with_scans: bool,
                       label: &str| {
        let n_qx = width.div_ceil(SUBTILE_W);
        let sub_bands = [ScanSubBand::RowBand2D {
            y0: 0,
            y1: height as u32,
            slot_base: 0,
        }];

        // Scalar reference via `ScalarKernel` + `hash_rect_from_shadow`.
        let mut ref_shadow = base_shadow.to_vec();
        let mut ref_slots = vec![SlotDirty::Clean; n_qx];
        let mut ref_hashes = vec![tile_hash::TileHashResult::EMPTY; n_qx];
        let max_crop_for = |cw: usize, ch: usize| (cw * ch * CROP_MAX_AREA_PCT) / 100;
        for qx in 0..n_qx {
            let x0 = qx * SUBTILE_W;
            let cw = (width - x0).min(SUBTILE_W);
            let mut bbox = QuadBbox::CLEAN;
            for y in 0..height {
                let row_off = y * stride + x0 * 4;
                let src_px: &[Vec4u8] = bytemuck::cast_slice(&src[row_off..row_off + cw * 4]);
                let sp = src_px.as_ptr();
                // SAFETY: `src` outlives `bp`.
                let bp = unsafe { BufferPointer::new(&sp, cw) };
                let dst_px: &mut [Vec4u8] =
                    bytemuck::cast_slice_mut(&mut ref_shadow[row_off..row_off + cw * 4]);
                if bbox.full {
                    dst_px.copy_from_slice(src_px);
                } else {
                    let span = if has_alpha {
                        ScalarKernel.diff_and_update_row::<true>(bp, dst_px)
                    } else {
                        ScalarKernel.diff_and_update_row::<false>(bp, dst_px)
                    };
                    if let Some((fx, lx)) = span {
                        bbox.record_row(y, fx, lx, max_crop_for(cw, height));
                    }
                }
            }
            let qrect = TileRect {
                x: x0 as u32,
                y: 0,
                w: cw as u32,
                h: height as u32,
            };
            if bbox.full {
                ref_slots[qx] = SlotDirty::Full;
                if with_scans {
                    ref_hashes[qx] = if has_alpha {
                        // SAFETY: `qrect` lies within `ref_shadow`.
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<true>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    } else {
                        // SAFETY: `qrect` lies within `ref_shadow`.
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<false>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    };
                }
            } else if bbox.is_dirty() {
                let area =
                    usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                let has_quad_hash =
                    with_scans && cache_non_empty && area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
                ref_slots[qx] = SlotDirty::Cropped {
                    min_x: bbox.min_x,
                    max_x: bbox.max_x,
                    min_y: bbox.min_y,
                    max_y: bbox.max_y,
                    has_quad_hash,
                };
                if has_quad_hash {
                    ref_hashes[qx] = if has_alpha {
                        // SAFETY: `qrect` lies within `ref_shadow`.
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<true>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    } else {
                        // SAFETY: `qrect` lies within `ref_shadow`.
                        unsafe {
                            tile_hash::hash_rect_from_shadow::<false>(
                                &key,
                                ref_shadow.as_ptr(),
                                stride,
                                qrect,
                            )
                        }
                    };
                }
            }
        }

        let src_ptr = src.as_ptr();
        // SAFETY: `src` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&src_ptr, src.len()) };
        let aos = bp.cast::<Vec4u8>();
        let stride_px = stride / 4;
        let src_img = ImagePointer::new(aos, width, height, stride_px);

        for &tier in &tiers {
            let mut shadow_buf = base_shadow.to_vec();
            let shadow = DisjointImageMut::from_slice(&mut shadow_buf, stride);
            let dirty_slots: Vec<AtomicU32> = (0..n_qx)
                .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
                .collect();
            let mut scans = tile_cache::SlotScans::new(n_qx, key);
            let bucket = WorkBucket::new(0, sub_bands.len());
            let schedule = PhaseASchedule::single(&bucket, None);
            let mut band_scratch = tile_hash::BandHasherScratch::default();
            // SAFETY: Single worker owns the entire band exclusively.
            unsafe {
                diff_and_update_worker(
                    tier,
                    has_alpha,
                    bp,
                    src_img,
                    shadow,
                    n_qx,
                    &sub_bands,
                    &dirty_slots,
                    with_scans.then_some(&scans),
                    cache_non_empty,
                    None,
                    &schedule,
                    0,
                    &mut band_scratch,
                );
            }

            let scans_slice = scans.as_slice();
            for qx in 0..n_qx {
                let got_slot = SlotDirty::decode(dirty_slots[qx].load(Ordering::Relaxed));
                assert_eq!(
                    got_slot, ref_slots[qx],
                    "{label}: tier={tier:?} qx={qx} has_alpha={has_alpha} cache={cache_non_empty} scans={with_scans}"
                );
                let needs_hash = matches!(
                    got_slot,
                    SlotDirty::Full
                        | SlotDirty::Cropped {
                            has_quad_hash: true,
                            ..
                        }
                ) && with_scans;
                if needs_hash {
                    let got_scan = scans_slice[qx];
                    assert_eq!(
                        got_scan, ref_hashes[qx],
                        "{label}: hash/meta mismatch tier={tier:?} qx={qx} has_alpha={has_alpha} cache={cache_non_empty}"
                    );
                }
                // Verify canonical shadow bytes match `ref_shadow` on every pixel.
                let x0 = qx * SUBTILE_W;
                let cw = (width - x0).min(SUBTILE_W);
                for y in 0..height {
                    let off = y * stride + x0 * 4;
                    let g = &shadow_buf[off..off + cw * 4];
                    let e = &ref_shadow[off..off + cw * 4];
                    if has_alpha {
                        assert_eq!(
                            g, e,
                            "{label}: argb shadow mismatch tier={tier:?} qx={qx} y={y}"
                        );
                    } else {
                        for px in 0..cw {
                            assert_eq!(
                                &g[px * 4..px * 4 + 3],
                                &e[px * 4..px * 4 + 3],
                                "{label}: xrgb shadow mismatch tier={tier:?} qx={qx} y={y} px={px}"
                            );
                        }
                    }
                }
            }
        }
    };

    // Case 1: Mixed transitions in one 7-quadrant band (clipped right edge
    // `width = 6 * 128 + 37 = 805`, `height = 128` or `32` under Miri):
    // - Q0: 100% clean (plus alpha-only noise under Xrgb)
    // - Q1: small crop `< 1024 px` (stays `Cropped { has_quad_hash: false }`)
    // - Q2: large crop `>= 1024 px`, never `bbox.full` (`Cropped { has_quad_hash }`)
    // - Q3: clean prefix -> crosses `>= 1024 px` at `ry = 12` -> `bbox.full` mid-band
    // - Q4: solid opaque tile transitioning to `bbox.full` mid-band
    // - Q5: escalates to `bbox.full` on the VERY LAST row (`ry = height - 1`)
    // - Q6: clipped right edge (`cw = 37`) solid translucent transitioning mid-band
    let band_h = if cfg!(miri) { 20usize } else { 128usize };
    let width = 6 * SUBTILE_W + 37;
    let stride = (width + 5) * 4;
    for has_alpha in [false, true] {
        let base = fill_frame(width, band_h, stride, 11, !has_alpha);
        let mut src = base.clone();

        // Q0: alpha-only perturbation when `!has_alpha` (must remain Clean).
        if !has_alpha {
            for y in 0..band_h {
                src[y * stride + 7 * 4 + 3] ^= 0x55;
            }
        }

        // Q1: small crop (`20 x 10 = 200 px < 1024 px`).
        for y in 3..13 {
            for x in 10..30 {
                src[y * stride + (SUBTILE_W + x) * 4] ^= 0x33;
            }
        }

        // Q2: large crop (`64 x 17 = 1088 px >= 1024 px`, `< 45%` of quadrant).
        let q2_h = if cfg!(miri) {
            17usize
        } else {
            (band_h / 4).max(20).min(band_h)
        };
        for y in 2..(2 + q2_h).min(band_h) {
            for x in 4..68 {
                src[y * stride + (2 * SUBTILE_W + x) * 4 + 1] ^= 0x44;
            }
        }

        // Q3: clean prefix (`0..4`), then `128`-px wide strip causing
        // `>= 1024 px` at `ry = 11` and `bbox.full` mid-band.
        for y in 4..band_h {
            for x in 0..SUBTILE_W {
                src[y * stride + (3 * SUBTILE_W + x) * 4 + 2] ^= 0x77;
            }
        }

        // Q4: solid opaque target color across entire quadrant (tests
        // `still_solid == true` through `StartAbsorb -> AbsorbShadow -> CopyAndAbsorb`).
        let solid_opq = [0x22u8, 0x44, 0x66, 0xFF];
        for y in 0..band_h {
            for x in 0..SUBTILE_W {
                let off = y * stride + (4 * SUBTILE_W + x) * 4;
                src[off..off + 4].copy_from_slice(&solid_opq);
            }
        }

        // Q5: one dirty pixel on row 0 (`x = 0`) and one dirty pixel on the
        // very last row (`y = band_h - 1, x = 127`) -> bbox jumps from
        // `1x1 = 1 px` directly to `128 x band_h` (`bbox.full`) on the LAST row!
        src[5 * SUBTILE_W * 4] ^= 0x19;
        src[(band_h - 1) * stride + (5 * SUBTILE_W + SUBTILE_W - 1) * 4 + 1] ^= 0x2A;

        // Q6: clipped right edge (`cw = 37`), solid translucent target color.
        let solid_tr = [0x10u8, 0x80, 0xC0, if has_alpha { 0x7F } else { 0x33 }];
        for y in 0..band_h {
            for x in 0..37 {
                let off = y * stride + (6 * SUBTILE_W + x) * 4;
                src[off..off + 4].copy_from_slice(&solid_tr);
            }
        }

        let scan_modes: &[(bool, bool)] = if cfg!(miri) {
            &[(true, true), (false, false)]
        } else {
            &[(false, false), (false, true), (true, false), (true, true)]
        };
        for &(cache_non_empty, with_scans) in scan_modes {
            verify_band(
                width,
                band_h,
                stride,
                &base,
                &src,
                has_alpha,
                cache_non_empty,
                with_scans,
                "mixed_transitions",
            );
        }
    }

    // Case 2: Row-0 immediate `bbox.full` escalation (`height = 1` band) +
    // all-quadrants-full early exit (`copy_and_absorb_band_rows` on `height = 16`).
    for (h_case, label) in [(1usize, "row0_full"), (16usize, "all_full_copy_absorb")] {
        let w_case = 3 * SUBTILE_W + 19;
        let st_case = w_case * 4;
        for has_alpha in [false, true] {
            let base = fill_frame(w_case, h_case, st_case, 5, !has_alpha);
            let mut src = fill_frame(w_case, h_case, st_case, 99, !has_alpha);
            // Make Q1 solid opaque to exercise mixed solid + non-solid in
            // `copy_and_absorb_band_rows`.
            for y in 0..h_case {
                for x in 0..SUBTILE_W {
                    let off = y * st_case + (SUBTILE_W + x) * 4;
                    src[off..off + 4].copy_from_slice(&[0xAB, 0xCD, 0xEF, 0xFF]);
                }
            }
            verify_band(
                w_case, h_case, st_case, &base, &src, has_alpha, true, true, label,
            );
            verify_band(
                w_case, h_case, st_case, &base, &src, has_alpha, false, true, label,
            );
        }
    }

    // Case 3: Wide frame exceeding `STACK_QX_CAP` (`67` quadrants = 8559 px)
    // to exercise heap fallback in both active-band paths.
    #[cfg(not(miri))]
    {
        let wide_w = (STACK_QX_CAP + 3) * SUBTILE_W - 17;
        let wide_h = 20usize;
        let wide_stride = wide_w * 4;
        let base = fill_frame(wide_w, wide_h, wide_stride, 7, true);
        let mut src = base.clone();
        // Trigger `bbox.full` on first, middle, and clipped last quadrant.
        for qx in [0, STACK_QX_CAP, STACK_QX_CAP + 2] {
            let x0 = qx * SUBTILE_W;
            let cw = (wide_w - x0).min(SUBTILE_W);
            for y in 0..wide_h {
                for x in 0..cw {
                    src[y * wide_stride + (x0 + x) * 4] ^= 0x55;
                }
            }
        }
        verify_band(
            wide_w,
            wide_h,
            wide_stride,
            &base,
            &src,
            false,
            true,
            true,
            "wide_heap_hashers",
        );
    }

    // Case 4: Scroll column (`move_up = true` and `false`) where quadrants
    // transition clean -> cropped -> `bbox.full` at row 0, mid-quadrant, and
    // last row across all supported tiers.
    let s_band_h = if cfg!(miri) { 16usize } else { SUBTILE_H };
    let sw = 2 * SUBTILE_W + 31;
    let sh = 2 * s_band_h;
    let s_stride = (sw + 3) * 4;
    let s_n_qx = sw.div_ceil(SUBTILE_W);
    let s_bands = [
        ScanSubBand::RowBand2D {
            y0: 0,
            y1: s_band_h as u32,
            slot_base: 0,
        },
        ScanSubBand::RowBand2D {
            y0: s_band_h as u32,
            y1: sh as u32,
            slot_base: s_n_qx,
        },
    ];
    let total_s_slots = 2 * s_n_qx;
    let dys: &[i32] = if cfg!(miri) { &[-4, 4] } else { &[-16, 16] };
    for &dy in dys {
        let shift = dy.unsigned_abs() as usize;
        let copy_h = sh - shift;
        let sr = if dy < 0 {
            CopyRect {
                src_x: 0,
                src_y: shift as u32,
                dst_x: 0,
                dst_y: 0,
                w: sw as u32,
                h: copy_h as u32,
            }
        } else {
            CopyRect {
                src_x: 0,
                src_y: 0,
                dst_x: 0,
                dst_y: shift as u32,
                w: sw as u32,
                h: copy_h as u32,
            }
        };
        for has_alpha in [false, true] {
            let base = fill_frame(sw, sh, s_stride, 21, !has_alpha);
            let mut expected_shadow = base.clone();
            // Apply reference scroll blit to `expected_shadow` first.
            if dy < 0 {
                for y in 0..copy_h {
                    let dst_off = y * s_stride;
                    let src_off = (y + shift) * s_stride;
                    expected_shadow.copy_within(src_off..src_off + sw * 4, dst_off);
                }
            } else {
                for y in (shift..sh).rev() {
                    let dst_off = y * s_stride;
                    let src_off = (y - shift) * s_stride;
                    expected_shadow.copy_within(src_off..src_off + sw * 4, dst_off);
                }
            }
            // Build `src` as exact scrolled image + mid-quadrant full diff
            // in Q0 (top band) + last-row full diff in Q1 (bottom band).
            let mut src = expected_shadow.clone();
            for y in 0..s_band_h {
                for x in 0..SUBTILE_W {
                    src[y * s_stride + x * 4] ^= 0x41;
                }
            }
            src[s_band_h * s_stride + SUBTILE_W * 4] ^= 0x22;
            src[(sh - 1) * s_stride + (2 * SUBTILE_W - 1) * 4 + 2] ^= 0x33;

            let sp = src.as_ptr();
            // SAFETY: `src` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&sp, src.len()) };
            let aos = bp.cast::<Vec4u8>();
            let s_stride_px = s_stride / 4;
            let src_img = ImagePointer::new(aos, sw, sh, s_stride_px);

            let cache_modes: &[bool] = if cfg!(miri) { &[true] } else { &[false, true] };
            for &cache_non_empty in cache_modes {
                let mut ref_slots_raw = Vec::new();
                let mut ref_scans_vec = Vec::new();
                let mut ref_shadow_final = Vec::new();
                for (t_idx, &tier) in tiers.iter().enumerate() {
                    let mut sh_buf = base.clone();
                    let shadow = DisjointImageMut::from_slice(&mut sh_buf, s_stride);
                    let dirty_slots: Vec<AtomicU32> = (0..total_s_slots)
                        .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
                        .collect();
                    let mut scans = tile_cache::SlotScans::new(total_s_slots, key);
                    let next_sub = AtomicUsize::new(0);
                    let mut band_scratch = tile_hash::BandHasherScratch::default();
                    // SAFETY: Single worker owns all columns and sub-bands exclusively.
                    unsafe {
                        diff_and_update_scroll_worker(
                            tier,
                            has_alpha,
                            bp,
                            src_img,
                            shadow,
                            s_n_qx,
                            &s_bands,
                            sr,
                            &dirty_slots,
                            Some(&scans),
                            cache_non_empty,
                            &next_sub,
                            &mut band_scratch,
                        );
                    }
                    let raw_slots: Vec<u32> = dirty_slots
                        .iter()
                        .map(|s| s.load(Ordering::Relaxed))
                        .collect();
                    let scans_slice = scans.as_slice();
                    let mut got_scans = Vec::with_capacity(total_s_slots);
                    for (slot_idx, &raw) in raw_slots.iter().enumerate() {
                        let decoded = SlotDirty::decode(raw);
                        let needs_hash = matches!(
                            decoded,
                            SlotDirty::Full
                                | SlotDirty::Cropped {
                                    has_quad_hash: true,
                                    ..
                                }
                        );
                        if needs_hash {
                            let by = (slot_idx / s_n_qx) * s_band_h;
                            let qx = slot_idx % s_n_qx;
                            let x0 = qx * SUBTILE_W;
                            let cw = (sw - x0).min(SUBTILE_W);
                            let qrect = TileRect {
                                x: x0 as u32,
                                y: by as u32,
                                w: cw as u32,
                                h: s_band_h as u32,
                            };
                            let expected_hash = if has_alpha {
                                // SAFETY: `qrect` lies within `sh_buf`.
                                unsafe {
                                    tile_hash::hash_rect_from_shadow::<true>(
                                        &key,
                                        sh_buf.as_ptr(),
                                        s_stride,
                                        qrect,
                                    )
                                }
                            } else {
                                // SAFETY: `qrect` lies within `sh_buf`.
                                unsafe {
                                    tile_hash::hash_rect_from_shadow::<false>(
                                        &key,
                                        sh_buf.as_ptr(),
                                        s_stride,
                                        qrect,
                                    )
                                }
                            };
                            let got = scans_slice[slot_idx];
                            assert_eq!(
                                got, expected_hash,
                                "scroll dy={dy} tier={tier:?} slot={slot_idx} has_alpha={has_alpha} cache={cache_non_empty}"
                            );
                            got_scans.push(Some(got));
                        } else {
                            got_scans.push(None);
                        }
                    }
                    if t_idx == 0 {
                        ref_slots_raw = raw_slots;
                        ref_scans_vec = got_scans;
                        ref_shadow_final = sh_buf;
                    } else {
                        assert_eq!(raw_slots, ref_slots_raw, "scroll slots tier={tier:?}");
                        assert_eq!(got_scans, ref_scans_vec, "scroll scans tier={tier:?}");
                        for y in 0..sh {
                            let off = y * s_stride;
                            if has_alpha {
                                assert_eq!(
                                    &sh_buf[off..off + sw * 4],
                                    &ref_shadow_final[off..off + sw * 4]
                                );
                            } else {
                                for x in 0..sw {
                                    assert_eq!(
                                        &sh_buf[off + x * 4..off + x * 4 + 3],
                                        &ref_shadow_final[off + x * 4..off + x * 4 + 3]
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_phase_ab_work_steal_partition_and_partial_wake() {
    for &p in &[1usize, 2, 3, 4, 8, 16, 64] {
        for &total in &[0usize, 1, 2, 7, 15, 16, 17, 30, 64, 135, 510, 600] {
            let mut cursor = 0usize;
            let mut buckets = Vec::with_capacity(p);
            for w in 0..p {
                let (start, end) = contiguous_slice(total, p, w);
                assert_eq!(start, cursor, "gap/overlap for total={total} p={p} w={w}");
                assert!(start <= end && end <= total);
                let len = end - start;
                let base = total / p;
                assert!(len == base || len == base + 1);
                buckets.push(WorkBucket::new(start, end));
                cursor = end;
            }
            assert_eq!(cursor, total);

            // Even-sized slices come before odd-sized slices when `base` is
            // even or when `base` is odd and `rem > 0`, keeping `256`-px
            // tile pairs `(2k, 2k+1)` together whenever `total >= 2`.
            if total >= 2 && (total / p) >= 2 && (total / p).is_multiple_of(2) {
                let (s0, e0) = contiguous_slice(total, p, 0);
                assert!((e0 - s0).is_multiple_of(2));
            }

            // Partial worker wake subset: only a subset of workers runs
            // (e.g. inline worker `0` plus at most 2 arbitrary workers),
            // and every task `0..total` must still be claimed exactly once.
            let active: Vec<usize> = if p == 1 {
                vec![0]
            } else if p <= 4 {
                vec![0, p - 1]
            } else {
                vec![0, p / 3, p - 1]
            };
            let mut seen = vec![0u32; total];
            let mut iters: Vec<WorkStealIter<'_>> = active
                .iter()
                .map(|&w| WorkStealIter::new(&buckets, w))
                .collect();
            // Interleave claims round-robin across the partial active set.
            loop {
                let mut any = false;
                for iter in &mut iters {
                    if let Some(idx) = iter.next_idx() {
                        seen[idx] += 1;
                        any = true;
                    }
                }
                if !any {
                    break;
                }
            }
            assert!(
                seen.iter().all(|&c| c == 1),
                "exact-once violated for total={total} p={p}: {seen:?}"
            );
        }
    }
}

#[test]
fn test_phase_b_owner_non_scroll_full_partial_and_clamping() {
    let meta = BufferMetadata {
        width: 512,
        height: 512,
        stride: 512 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let (sub_bands, _, _) = plan_incremental_scan(&meta, None).unwrap();
    assert_eq!(sub_bands.len(), 4);
    let owners = [0u8, 1, 2, 99];
    // `256`-tall tiles alternate top/bottom sub-band across odd/even `x / TILE_W`.
    let r_even = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let r_odd = TileRect {
        x: 256,
        y: 0,
        w: 256,
        h: 256,
    };
    assert_eq!(
        phase_b_owner_non_scroll(&sub_bands, &owners, r_even, true, 4),
        0
    );
    assert_eq!(
        phase_b_owner_non_scroll(&sub_bands, &owners, r_odd, true, 4),
        1
    );
    // Out-of-range owner clamps cleanly to `p - 1`.
    let r_bottom = TileRect {
        x: 0,
        y: 384,
        w: 128,
        h: 128,
    };
    assert_eq!(
        phase_b_owner_non_scroll(&sub_bands, &owners, r_bottom, true, 4),
        3
    );

    // Full-frame 2D entry owners map both `256x256` parents and split `128x128`
    // quadrants back to the enclosing Phase-A entry owner.
    assert_eq!(phase_b_owner_full_entry(&owners, 0, r_even, 2, true, 4), 0);
    assert_eq!(phase_b_owner_full_entry(&owners, 1, r_odd, 2, true, 4), 1);
    assert_eq!(
        phase_b_owner_full_entry(
            &owners,
            99,
            TileRect {
                x: 384,
                y: 384,
                w: 128,
                h: 128,
            },
            2,
            true,
            4,
        ),
        3
    );
    assert_eq!(
        phase_b_owner_full_entry(&owners, 2, r_bottom, 2, false, 4),
        2
    );

    // Partial `RowBand`s mixing `Strip1D` and `RowBand2D`.
    let bands = [RowBand { y0: 4, y1: 6 }, RowBand { y0: 128, y1: 260 }];
    let (p_subs, _, _) = plan_incremental_scan(&meta, Some(&bands)).unwrap();
    let p_owners: Vec<u8> = (0..p_subs.len()).map(|i| (i % 4) as u8).collect();
    assert_eq!(
        sub_band_idx_for_rect(
            &p_subs,
            TileRect {
                x: 0,
                y: 4,
                w: 512,
                h: 2,
            },
            false,
        ),
        0,
    );
    let mid_idx = sub_band_idx_for_rect(
        &p_subs,
        TileRect {
            x: 0,
            y: 256,
            w: 128,
            h: 4,
        },
        false,
    );
    assert_eq!(mid_idx, p_subs.len() - 1);
    assert_eq!(
        phase_b_owner_non_scroll(
            &p_subs,
            &p_owners,
            TileRect {
                x: 0,
                y: 256,
                w: 128,
                h: 4,
            },
            false,
            4,
        ),
        mid_idx % 4,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_phase_ab_affinity_multithreaded_incremental_parity() {
    // Exercises:
    // 1) tiny edit (`n_encode < PHASE_B_AFFINITY_MIN_ENCODE`, fallback path),
    // 2) partial-wake affinity (`PHASE_B_AFFINITY_MIN_ENCODE <= n_tiles < p`),
    // 3) full multi-band affinity (`n_tiles >= p`, Lossless & Hybrid, with cache),
    // 4) heap-spilled `home_tiles` (`n_tiles > STACK_HOME_TILES_CAP`) and
    //    heap-spilled `phase_a_owners` (`n_sub > MAX_STACK_OWNERS`).
    let mut comp_1t = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp_mt = ShardingCompressor::new(NonZeroUsize::new(12).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();

    let w = 1024usize;
    let h = 1024usize;
    let stride = w * 4;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut base = vec![0u8; h * stride];
    for y in 0..h {
        for x in 0..w {
            let off = y * stride + x * 4;
            base[off] = (x.wrapping_mul(7) ^ y.wrapping_mul(3)) as u8;
            base[off + 1] = (y.wrapping_mul(11) ^ (x >> 1)) as u8;
            base[off + 2] = (x.wrapping_add(y).wrapping_mul(5)) as u8;
            base[off + 3] = 0xFF;
        }
    }

    let read_stream = |wire_bytes: &[u8]| -> ValidatedTileStream {
        let mut stream_opt = None;
        let mut rdr = wire_bytes;
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            stream_opt = Some(s);
            Ok(())
        })
        .unwrap();
        ValidatedTileStream::new(stream_opt.unwrap()).unwrap()
    };

    // Case 1 (2 dirty quadrants -> fallback), Case 2 (10 dirty quadrants ->
    // partial wake with p=12), Case 3 (all 64 quadrants dirty -> full affinity).
    let dirty_quad_counts = [2usize, 10, 64];
    for &mode in &[
        CompressionMode::Lossless,
        CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        },
    ] {
        for &n_dirty in &dirty_quad_counts {
            let mut f1 = base.clone();
            let n_qx = w / SUBTILE_W;
            for q in 0..n_dirty {
                let qx = q % n_qx;
                let qy = q / n_qx;
                for dy in 0..16 {
                    for dx in 0..16 {
                        let y = qy * SUBTILE_H + dy * 4;
                        let x = qx * SUBTILE_W + dx * 4;
                        let off = y * stride + x * 4;
                        f1[off] ^= 0x5A;
                        f1[off + 1] ^= 0xA5;
                        f1[off + 2] ^= 0x3C;
                    }
                }
            }

            let mut run = |comp: &mut ShardingCompressor| {
                let mut shadow = ShadowBuffer::new();
                let mut srv = ServerTileCache::new();
                let mut cli = ClientTileCache::new();
                let mut out = vec![0u8; base.len()];
                let p0 = base.as_ptr();
                // SAFETY: `base` outlives `bp0`.
                let bp0 = unsafe { BufferPointer::new(&p0, base.len()) };
                let mut s0 = None;
                filter_and_compress_full_streaming(
                    bp0,
                    1,
                    1,
                    meta,
                    mode,
                    Some(&mut shadow),
                    Some(&mut srv),
                    comp,
                    |s| s0 = Some(s),
                );
                let mut w0 = Vec::new();
                s0.unwrap().framed_write(&mut w0).unwrap();
                decompress_and_unfilter_streaming(
                    read_stream(&w0),
                    &mut decomp,
                    &mut out,
                    Some(&mut cli),
                )
                .unwrap();

                let p1 = f1.as_ptr();
                // SAFETY: `f1` outlives `bp1`.
                let bp1 = unsafe { BufferPointer::new(&p1, f1.len()) };
                let mut s1 = None;
                let res = filter_and_compress_incremental_streaming(
                    bp1,
                    1,
                    1,
                    meta,
                    mode,
                    None,
                    &mut shadow,
                    Some(&mut srv),
                    comp,
                    |s| s1 = Some(s),
                );
                let mut w1 = Vec::new();
                s1.unwrap().framed_write(&mut w1).unwrap();
                decompress_and_unfilter_streaming(
                    read_stream(&w1),
                    &mut decomp,
                    &mut out,
                    Some(&mut cli),
                )
                .unwrap();
                assert_eq!(shadow.pixels(), f1.as_slice());
                if mode == CompressionMode::Lossless {
                    assert_eq!(out, f1);
                }
                (res.dirty_tiles, out, srv.occupied_slots())
            };

            let (rects_1t, out_1t, slots_1t) = run(&mut comp_1t);
            let (rects_mt, out_mt, slots_mt) = run(&mut comp_mt);
            assert_eq!(
                rects_mt, rects_1t,
                "rects mismatch n_dirty={n_dirty} {mode:?}"
            );
            assert_eq!(
                out_mt, out_1t,
                "decoded pixels mismatch n_dirty={n_dirty} {mode:?}"
            );
            assert_eq!(
                slots_mt, slots_1t,
                "slots mismatch n_dirty={n_dirty} {mode:?}"
            );
        }
    }

    // Case 4: heap-spill paths (`n_sub > MAX_STACK_OWNERS` AND
    // `dirty_tiles.len() > STACK_HOME_TILES_CAP`).
    let tall_w = 1024usize;
    let tall_h = (MAX_STACK_OWNERS + 2) * SUBTILE_H; // 66 sub-bands, 66*8 = 528 quadrants
    let tall_stride = tall_w * 4;
    let tall_meta = BufferMetadata {
        width: tall_w as i32,
        height: tall_h as i32,
        stride: tall_stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let mut shadow = ShadowBuffer::from_pixels(vec![0u8; tall_h * tall_stride]);
    let mut tall_f1 = shadow.pixels().to_vec();
    // Flip one pixel per quadrant so all 528 quadrants emit cropped tiles
    // (`528 > STACK_HOME_TILES_CAP = 512`), forcing both heap spills.
    for qy in 0..(tall_h / SUBTILE_H) {
        for qx in 0..(tall_w / SUBTILE_W) {
            let y = qy * SUBTILE_H + 10;
            let x = qx * SUBTILE_W + 10;
            let off = y * tall_stride + x * 4;
            tall_f1[off] = 0x77;
            tall_f1[off + 3] = 0xFF;
        }
    }
    let p_tall = tall_f1.as_ptr();
    // SAFETY: `tall_f1` outlives `bp_tall`.
    let bp_tall = unsafe { BufferPointer::new(&p_tall, tall_f1.len()) };
    let mut stream = None;
    let res = filter_and_compress_incremental_streaming(
        bp_tall,
        1,
        2,
        tall_meta,
        CompressionMode::Lossless,
        None,
        &mut shadow,
        None,
        &mut comp_mt,
        |s| stream = Some(s),
    );
    assert!(
        res.dirty_tiles.len() > STACK_HOME_TILES_CAP,
        "expected > {} cropped tiles, got {}",
        STACK_HOME_TILES_CAP,
        res.dirty_tiles.len(),
    );
    let mut wire = Vec::new();
    stream.unwrap().framed_write(&mut wire).unwrap();
    let mut out = vec![0u8; tall_f1.len()];
    decompress_and_unfilter_streaming(read_stream(&wire), &mut decomp, &mut out, None).unwrap();
    assert_eq!(shadow.pixels(), tall_f1.as_slice());
    assert_eq!(out, tall_f1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_half_dram_hash_screening_correctness_and_invalidation() {
    let mut comp = ShardingCompressor::new(
        NonZeroUsize::new(if cfg!(miri) { 1 } else { 4 }).unwrap(),
        1,
    )
    .unwrap();
    let mut decomp =
        ShardingDecompressor::new(NonZeroUsize::new(if cfg!(miri) { 1 } else { 2 }).unwrap())
            .unwrap();

    // Non-128-multiple width & height (`5 * 128 + 29 = 669`, `2 * 128 + 20 = 276`)
    // with non-tight row stride (`+ 16` bytes padding) to cover interior, right-edge,
    // and bottom-edge quadrants across both `Xrgb8888` and `Argb8888`.
    let w = if cfg!(miri) {
        3 * SUBTILE_W + 13
    } else {
        5 * SUBTILE_W + 29
    };
    let h = if cfg!(miri) {
        SUBTILE_H + 16
    } else {
        2 * SUBTILE_H + 20
    };
    let stride = (w + 4) * 4;
    let len = h * stride;
    let n_qy = h.div_ceil(SUBTILE_H);

    let make_frame = |seed: u8, has_alpha: bool| -> Vec<u8> {
        let mut out = vec![0u8; len];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                out[off] = seed.wrapping_add(((x * 13 + y * 7) & 0xFF) as u8);
                out[off + 1] = seed.wrapping_add(((x * 5 + y * 11) & 0xFF) as u8);
                out[off + 2] = seed.wrapping_add(((x * 17 + y * 3) & 0xFF) as u8);
                out[off + 3] = if has_alpha {
                    0x80u8.wrapping_add(((x + y * 3) & 0x7F) as u8)
                } else {
                    ((x * 19 + y) & 0xFF) as u8
                };
            }
        }
        out
    };

    let run_pair_and_assert_exact =
        |tier: arch::Tier,
         meta: BufferMetadata,
         frames: &[(&[u8], Option<&[RowBand]>)],
         comp: &mut ShardingCompressor,
         decomp: &mut ShardingDecompressor| {
            let mut sh_screen = ShadowBuffer::new();
            let mut sh_plain = ShadowBuffer::new();
            let mut srv_screen = ServerTileCache::new();
            let mut srv_plain = ServerTileCache::new();
            let mut cli_screen = ClientTileCache::new();
            let mut cli_plain = ClientTileCache::new();
            let mut out_screen = vec![0u8; len];
            let mut out_plain = vec![0u8; len];

            // Frame 0: full sync seeds `quad_hashes`.
            let (f0, _) = frames[0];
            let p0 = f0.as_ptr();
            // SAFETY: `f0` outlives `bp0`.
            let bp0 = unsafe { BufferPointer::new(&p0, len) };
            let mut s_scr = None;
            let mut s_pln = None;
            filter_and_compress_full_streaming_with_tier(
                tier,
                bp0,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                Some(&mut sh_screen),
                Some(&mut srv_screen),
                comp,
                |s| s_scr = Some(s),
            );
            filter_and_compress_full_streaming_with_tier(
                tier,
                bp0,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                Some(&mut sh_plain),
                Some(&mut srv_plain),
                comp,
                |s| s_pln = Some(s),
            );
            assert_eq!(sh_screen.valid_band_count(), n_qy);
            let mut w_scr = Vec::new();
            let mut w_pln = Vec::new();
            s_scr.unwrap().framed_write(&mut w_scr).unwrap();
            s_pln.unwrap().framed_write(&mut w_pln).unwrap();
            let decode = |wire: &[u8],
                          out: &mut [u8],
                          cli: &mut ClientTileCache,
                          decomp: &mut ShardingDecompressor| {
                if wire.is_empty() {
                    return;
                }
                let mut rx = None;
                let mut cursor = wire;
                CompressedTileStream::read_from_stream(&mut cursor, |s| {
                    rx = Some(s);
                    Ok(())
                })
                .unwrap();
                let val = ValidatedTileStream::new(rx.unwrap()).unwrap();
                if !val.copy_rects().is_empty() {
                    apply_copy_rects_in_place(out, stride, val.copy_rects());
                }
                decompress_and_unfilter_streaming(val, decomp, out, Some(cli)).unwrap();
            };
            decode(&w_scr, &mut out_screen, &mut cli_screen, decomp);
            decode(&w_pln, &mut out_plain, &mut cli_plain, decomp);
            assert_eq!(out_screen, out_plain);

            for (step, &(frame, bands)) in frames[1..].iter().enumerate() {
                let p = frame.as_ptr();
                // SAFETY: `frame` outlives `bp`.
                let bp = unsafe { BufferPointer::new(&p, len) };
                let mut st_scr = None;
                let mut st_pln = None;
                let res_scr = filter_and_compress_incremental_streaming_impl(
                    tier,
                    bp,
                    1,
                    1,
                    meta,
                    CompressionMode::Lossless,
                    bands,
                    &mut sh_screen,
                    None,
                    FrameHints::default(),
                    Some(&mut srv_screen),
                    comp,
                    true,
                    |s| st_scr = Some(s),
                );
                let res_pln = filter_and_compress_incremental_streaming_impl(
                    tier,
                    bp,
                    1,
                    1,
                    meta,
                    CompressionMode::Lossless,
                    bands,
                    &mut sh_plain,
                    None,
                    FrameHints::default(),
                    Some(&mut srv_plain),
                    comp,
                    false,
                    |s| st_pln = Some(s),
                );
                assert_eq!(
                    res_scr, res_pln,
                    "step {step}: IncrementalFrameResult mismatch"
                );
                let mut wb_scr = Vec::new();
                let mut wb_pln = Vec::new();
                if let Some(s) = st_scr {
                    s.framed_write(&mut wb_scr).unwrap();
                }
                if let Some(s) = st_pln {
                    s.framed_write(&mut wb_pln).unwrap();
                }
                assert_eq!(wb_scr.len(), wb_pln.len(), "step {step}: wire len mismatch");
                decode(&wb_scr, &mut out_screen, &mut cli_screen, decomp);
                decode(&wb_pln, &mut out_plain, &mut cli_plain, decomp);
                assert_eq!(out_screen, out_plain, "step {step}: decoded pixel mismatch");
                assert_eq!(
                    srv_screen.occupied_slots(),
                    srv_plain.occupied_slots(),
                    "step {step}: cache slot count mismatch"
                );
            }
            sh_screen
        };

    let tiers = arch::Tier::supported_tiers();
    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };
        let f0 = make_frame(1, has_alpha);
        // Step 1: exact same pixels (plus X-byte perturbation on Xrgb8888 -> MUST stay Clean!).
        let mut f1 = f0.clone();
        if !has_alpha {
            for y in 0..h {
                f1[y * stride + 5 * 4 + 3] ^= 0x77;
            }
        }
        // Step 2: 1 small cropped edit (< 1024 px) in Q0 + 1 alpha-only edit in right edge.
        let mut f2 = f1.clone();
        for y in 10..20 {
            for x in 10..20 {
                f2[y * stride + x * 4] ^= 0x55;
            }
        }
        f2[(15 * stride) + (w - 3) * 4 + 3] ^= 0x40;
        // Step 3: identical to Step 2 (verifies prev_quad_hashes updated on small crop & edge!).
        let f3 = f2.clone();
        // Step 4: trigger mid-band bailout (`> SCREEN_MAX_MISMATCHES` dirty quads in band 0,
        // mixing small crop, large crop >= 1024 px, and `bbox.full` + right edge).
        let mut f4 = f3.clone();
        for y in 0..16 {
            for x in 0..8 {
                f4[y * stride + x * 4 + 1] ^= 0x33;
            }
        }
        for y in 4..44 {
            for x in SUBTILE_W..(SUBTILE_W + 40) {
                f4[y * stride + x * 4 + 2] ^= 0x44;
            }
        }
        for y in 0..SUBTILE_H {
            for x in (2 * SUBTILE_W)..(3 * SUBTILE_W) {
                f4[y * stride + x * 4] ^= 0x66;
            }
        }
        for y in 0..SUBTILE_H {
            for x in (3 * SUBTILE_W)..w {
                f4[y * stride + x * 4 + 1] ^= 0x22;
            }
        }
        // Step 5: full-frame redraw (triggers Tier-0 dense_dirty_bands skip + free re-seed).
        let f5 = make_frame(99, has_alpha);
        // Step 6: identical to Step 5 (must be Clean with valid bands).
        let f6 = f5.clone();
        // Step 7: unaligned partial band (`y = 4..8` Strip1D + `y = 10..40` unaligned RowBand2D).
        let mut f7 = f6.clone();
        for y in 4..40 {
            for x in 0..32 {
                f7[y * stride + x * 4] ^= 0x19;
            }
        }
        let partial_bands = [RowBand { y0: 4, y1: 8 }, RowBand { y0: 10, y1: 40 }];
        // Step 8: follow-up full-frame incremental commit after unaligned partial invalidation.
        let f8 = f7.clone();

        let seq: [(&[u8], Option<&[RowBand]>); 9] = [
            (&f0, None),
            (&f1, None),
            (&f2, None),
            (&f3, None),
            (&f4, None),
            (&f5, None),
            (&f6, None),
            (&f7, Some(&partial_bands)),
            (&f8, None),
        ];
        for &tier in &tiers {
            let mut sh = run_pair_and_assert_exact(tier, meta, &seq, &mut comp, &mut decomp);
            // Band 0 was invalidated by unaligned `partial_bands`, while untouched bands stay valid.
            assert_eq!(sh.valid_band_count(), n_qy - 1);
            // Mutating via `pixels_mut()` invalidates all cached bands.
            sh.pixels_mut()[0] ^= 1;
            assert_eq!(sh.valid_band_count(), 0);
        }
    }

    // Verify key-change invalidation & early-disconnect invalidation.
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let f0 = make_frame(7, false);
    let p0 = f0.as_ptr();
    // SAFETY: `f0` outlives `bp0`.
    let bp0 = unsafe { BufferPointer::new(&p0, len) };
    let mut sh = ShadowBuffer::new();
    let mut srv1 = ServerTileCache::new();
    filter_and_compress_full_streaming(
        bp0,
        1,
        1,
        meta,
        CompressionMode::Lossless,
        Some(&mut sh),
        Some(&mut srv1),
        &mut comp,
        drop,
    );
    assert_eq!(
        sh.valid_band_count(),
        0,
        "early disconnect cold-fill must invalidate quad hashes"
    );

    let mut srv2 = ServerTileCache::new();
    let mut st = None;
    filter_and_compress_full_streaming(
        bp0,
        1,
        1,
        meta,
        CompressionMode::Lossless,
        Some(&mut sh),
        Some(&mut srv2),
        &mut comp,
        |s| st = Some(s),
    );
    drop(st);
    assert_eq!(sh.valid_band_count(), n_qy);

    // Swapping to a different `ServerTileCache` (different random `TileHashKey`)
    // must cleanly invalidate and still detect a 1-pixel edit.
    let mut srv3 = ServerTileCache::new();
    let mut f_edit = f0;
    f_edit[4] ^= 0xFF;
    let pe = f_edit.as_ptr();
    // SAFETY: `f_edit` outlives `bpe`.
    let bpe = unsafe { BufferPointer::new(&pe, len) };
    let mut st_edit = None;
    let res = filter_and_compress_incremental_streaming(
        bpe,
        1,
        1,
        meta,
        CompressionMode::Lossless,
        None,
        &mut sh,
        Some(&mut srv3),
        &mut comp,
        |s| st_edit = Some(s),
    );
    assert_eq!(res.dirty_tiles.len(), 1);
    assert_eq!(sh.valid_band_count(), 0);
    assert_eq!(sh.pixels(), f_edit.as_slice());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_zero_shadow_read_full_band_overwrite() {
    let mut comp_1t = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp_mt = ShardingCompressor::new(
        NonZeroUsize::new(if cfg!(miri) { 1 } else { 4 }).unwrap(),
        1,
    )
    .unwrap();
    let mut decomp =
        ShardingDecompressor::new(NonZeroUsize::new(if cfg!(miri) { 1 } else { 2 }).unwrap())
            .unwrap();

    // Non-multiple-of-128 width (`n_strips >= 4`) and height covering 2
    // full 128-row bands plus a trailing short bottom band (`ch = 36 >= 32`)
    // that exercises Tier-0 trailing-band candidate propagation.
    let w = if cfg!(miri) { 900usize } else { 1313usize };
    let h = 2 * SUBTILE_H + 36;
    let stride = w * 4;
    let len = h * stride;
    let n_qy = h.div_ceil(SUBTILE_H);
    assert!(scroll::strip_count(w) >= 4);

    let make_frame = |seed: u32, has_alpha: bool| -> Vec<u8> {
        let mut buf = vec![0u8; len];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                let v = (x as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add((y as u32).wrapping_mul(2246822519))
                    .wrapping_add(seed.wrapping_mul(3266489917));
                buf[off] = (v & 0xFF) as u8;
                buf[off + 1] = ((v >> 8) & 0xFF) as u8;
                buf[off + 2] = ((v >> 16) & 0xFF) as u8;
                buf[off + 3] = if has_alpha {
                    if (x + y) % 13 == 0 { 0x80 } else { 0xFF }
                } else {
                    ((v >> 24) & 0xFF) as u8
                };
            }
        }
        buf
    };

    let decode_frame =
        |wire: &[u8], out: &mut [u8], cli: &mut ClientTileCache, dec: &mut ShardingDecompressor| {
            if wire.is_empty() {
                return;
            }
            let mut rx = None;
            let mut cursor = wire;
            CompressedTileStream::read_from_stream(&mut cursor, |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let val = ValidatedTileStream::new(rx.unwrap()).unwrap();
            if !val.copy_rects().is_empty() {
                apply_copy_rects_in_place(out, stride, val.copy_rects());
            }
            decompress_and_unfilter_streaming(val, dec, out, Some(cli)).unwrap();
        };

    let assert_pixels_equal = |got: &[u8], want: &[u8], has_alpha: bool, label: &str| {
        if has_alpha {
            assert_eq!(got, want, "{label}: Argb pixel mismatch");
        } else {
            for (i, (g, e)) in got
                .as_chunks::<4>()
                .0
                .iter()
                .zip(want.as_chunks::<4>().0.iter())
                .enumerate()
            {
                assert_eq!(g[..3], e[..3], "{label}: Xrgb RGB mismatch at px {i}");
            }
        }
    };

    let tier = arch::Tier::detect();
    let formats: &[BufferFormat] = if cfg!(miri) {
        &[BufferFormat::Argb8888]
    } else {
        &[BufferFormat::Xrgb8888, BufferFormat::Argb8888]
    };

    for &format in formats {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };

        let f0 = make_frame(1, has_alpha);

        // Step 1: full-band overwrite across `x >= SUBTILE_W` (>= 80% of
        // strips changed) while keeping sidebar column `qx = 0` identical
        // (with garbage byte-3 perturbation on `Xrgb8888`).
        let mut f1 = make_frame(2, has_alpha);
        for y in 0..h {
            let row = y * stride;
            f1[row..row + SUBTILE_W * 4].copy_from_slice(&f0[row..row + SUBTILE_W * 4]);
            if !has_alpha {
                for x in 0..SUBTILE_W {
                    f1[row + x * 4 + 3] ^= 0x5A;
                }
            }
        }

        // Step 2: thin 32px banner over band 0's Tier-0 probe row (`y = 32..64`).
        let mut f2 = f1.clone();
        for y in 32..64 {
            for x in 0..w {
                let off = y * stride + x * 4;
                f2[off] ^= 0x3C;
            }
        }

        // Step 3: 64px full-width banner straddling band 0/1 (`y = 96..160`).
        let mut f3 = f2.clone();
        for y in 96..160 {
            for x in 0..w {
                let off = y * stride + x * 4;
                f3[off + 1] ^= 0x69;
            }
        }

        // Step 4: 96px full-width banner straddling band 0/1 (`y = 80..176`,
        // 48px in band 0 + 48px in band 1 -> still below 45% crop cap).
        let mut f4 = f3.clone();
        for y in 80..176 {
            for x in 0..w {
                let off = y * stride + x * 4;
                f4[off + 2] ^= 0xA5;
            }
        }

        // Step 5: 100%-replaced full redraw after invalidating `band_valid`
        // (exercises `!was_valid` 100%-strip overwrite + `band_valid` recovery).
        let f5 = make_frame(5, has_alpha);

        // Step 6: identical to Step 5 (must emit 0 dirty tiles with valid bands).
        let f6 = f5.clone();

        // Step 7: horizontal scroll (`dx = 64, dy = 0`) producing non-empty
        // `copy_rects` on the non-vertical path, which must suppress
        // `full_cand_bands` so scrolled interior stays clean.
        let mut f7 = make_frame(7, has_alpha);
        for y in 0..h {
            let row = y * stride;
            f7[row + 64 * 4..row + w * 4].copy_from_slice(&f6[row..row + (w - 64) * 4]);
        }

        let mut run_seq = |enable_screening: bool, comp: &mut ShardingCompressor| {
            let mut sh = ShadowBuffer::new();
            let mut srv = ServerTileCache::new();
            let mut cli = ClientTileCache::new();
            let mut out = vec![0u8; len];

            // Cold-fill `f0`.
            let p0 = f0.as_ptr();
            // SAFETY: `p0` points to `f0.len() == len` live bytes.
            let bp0 = unsafe { BufferPointer::new(&p0, len) };
            let mut st0 = None;
            filter_and_compress_full_streaming(
                bp0,
                1,
                1,
                meta,
                CompressionMode::Lossless,
                Some(&mut sh),
                Some(&mut srv),
                comp,
                |s| st0 = Some(s),
            );
            let mut w0 = Vec::new();
            st0.unwrap().framed_write(&mut w0).unwrap();
            decode_frame(&w0, &mut out, &mut cli, &mut decomp);
            assert_pixels_equal(&out, &f0, has_alpha, "step 0 cold-fill");
            assert_eq!(sh.valid_band_count(), n_qy);

            let steps: [(&[u8], bool, &str); 7] = [
                (&f1, false, "step 1 sidebar full overwrite"),
                (&f2, false, "step 2 32px banner"),
                (&f3, false, "step 3 64px straddling banner"),
                (&f4, false, "step 4 96px straddling banner"),
                (&f5, true, "step 5 !was_valid full redraw"),
                (&f6, false, "step 6 clean post-recovery"),
                (&f7, false, "step 7 horizontal scroll copy_rect"),
            ];
            let mut results = Vec::new();
            for (frame, invalidate_before, label) in steps {
                if invalidate_before {
                    sh.quad_hashes.invalidate_y_range(0, h);
                    assert_eq!(sh.valid_band_count(), 0);
                }
                let p = frame.as_ptr();
                // SAFETY: `p` points to `frame.len() == len` live bytes.
                let bp = unsafe { BufferPointer::new(&p, len) };
                let mut st = None;
                let res = filter_and_compress_incremental_streaming_impl(
                    tier,
                    bp,
                    1,
                    1,
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut sh,
                    None,
                    FrameHints::default(),
                    Some(&mut srv),
                    comp,
                    enable_screening,
                    |s| st = Some(s),
                );
                let mut wire = Vec::new();
                if let Some(s) = st {
                    s.framed_write(&mut wire).unwrap();
                }
                decode_frame(&wire, &mut out, &mut cli, &mut decomp);
                assert_pixels_equal(&out, frame, has_alpha, label);
                if has_alpha {
                    assert_eq!(sh.pixels(), frame, "{label}: shadow mismatch");
                }
                results.push((res, wire.len(), sh.valid_band_count(), out.clone()));
            }
            results
        };

        let plain_mt = run_seq(false, &mut comp_mt);
        let scr_mt = run_seq(true, &mut comp_mt);

        // Step 1: unchanged sidebar column `x < SUBTILE_W` stayed Clean,
        // and all bands preserved `band_valid == true`.
        assert!(
            scr_mt[0]
                .0
                .dirty_tiles
                .iter()
                .all(|r| r.x >= SUBTILE_W as u32),
            "{format:?}: unchanged sidebar column was marked dirty: {:?}",
            scr_mt[0].0.dirty_tiles
        );
        assert_eq!(scr_mt[0].2, n_qy, "{format:?}: band_valid lost on step 1");

        // Steps 2-4: thin banners must stay tightly cropped to their exact
        // vertical extent (`32`, `64`, `96` px, never escalated to `128`/`256`
        // full tiles) and match baseline wire length exactly.
        for (idx, max_h) in [(1usize, 32u32), (2, 64), (3, 96)] {
            assert!(
                !scr_mt[idx].0.dirty_tiles.is_empty()
                    && scr_mt[idx].0.dirty_tiles.iter().all(|r| r.h <= max_h),
                "{format:?}: banner step {} lost tight crop: {:?}",
                idx + 1,
                scr_mt[idx].0.dirty_tiles
            );
            assert_eq!(
                scr_mt[idx].0,
                plain_mt[idx].0,
                "{format:?}: banner step {} rects diverged from baseline",
                idx + 1
            );
            assert_eq!(
                scr_mt[idx].1,
                plain_mt[idx].1,
                "{format:?}: banner step {} wire bytes diverged from baseline",
                idx + 1
            );
        }

        // Step 5: `!was_valid` 100%-strip redraw recovered `band_valid == n_qy`.
        assert_eq!(
            scr_mt[4].2, n_qy,
            "{format:?}: !was_valid full redraw did not recover all bands"
        );
        // Step 6: clean follow-up emitted 0 dirty tiles with valid bands.
        assert!(scr_mt[5].0.dirty_tiles.is_empty());
        assert_eq!(scr_mt[5].2, n_qy);

        // Step 7: horizontal scroll emitted a non-empty CopyRect and did
        // NOT falsely full-overwrite scrolled interior columns.
        assert!(
            !scr_mt[6].0.copy_rects.is_empty(),
            "{format:?}: expected horizontal CopyRect on step 7"
        );
        assert_eq!(
            scr_mt[6].0, plain_mt[6].0,
            "{format:?}: horizontal scroll dirty_tiles diverged from baseline"
        );

        // Every step must match `enable_screening = false` decoded pixels.
        for (i, (s, p)) in scr_mt.iter().zip(plain_mt.iter()).enumerate() {
            assert_eq!(
                s.3,
                p.3,
                "{format:?}: step {} decoded pixels diverged from baseline",
                i + 1
            );
        }

        // 1T vs MT bit-exact parity (outside Miri where comp_mt is 1T).
        if !cfg!(miri) {
            let scr_1t = run_seq(true, &mut comp_1t);
            assert_eq!(scr_mt, scr_1t, "{format:?}: 1T vs MT parity mismatch");
        }
    }
}

#[test]
fn test_dormant_shadow_parallel_chunks_miri_sound() {
    // Pure-Rust codec exercising the exact parallel disjoint-slot compress
    // and uninitialized `Vec<u8>` decompress paths under both native and
    // `--cfg miri` builds.
    let mut pool = WorkerPool::new(
        NonZeroUsize::new(if cfg!(miri) { 2 } else { 4 }).unwrap(),
        || Ok(()),
    )
    .unwrap();

    for &(len, chunk_size) in &[(4096usize, 1024usize), (4321, 1024), (512, 1024)] {
        let input: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8)
            .collect();

        // `len >= (len / 4) * 3 + 1` -> incompressible abort returns `None`.
        let compressed = parallel_compress_chunks_with(
            &input,
            chunk_size,
            (len / 4) * 3 + 1,
            &mut pool,
            |_state, chunk, scratch| {
                scratch.clear();
                for &b in chunk {
                    scratch.push(b ^ 0xA5);
                }
                scratch.len()
            },
        );
        assert!(compressed.is_none());

        let compressed = parallel_compress_chunks_with(
            &input,
            chunk_size,
            len + 1,
            &mut pool,
            |_state, chunk, scratch| {
                scratch.clear();
                scratch.extend(chunk.iter().map(|&b| b ^ 0xA5));
                scratch.len()
            },
        )
        .expect("expected mock compression to succeed under generous threshold");

        // SAFETY: Closure writes every element of `dst[..src.len()]` before returning `Ok(src.len())`.
        let restored = unsafe {
            parallel_decompress_chunks_uninit_with(&compressed, &mut pool, |_state, src, dst| {
                assert_eq!(src.len(), dst.len());
                for (&b, slot) in src.iter().zip(dst.iter_mut()) {
                    slot.write(b ^ 0xA5);
                }
                Ok(src.len())
            })
        }
        .unwrap();
        assert_eq!(restored, input);

        // Error & short-write paths must drop uninit `Vec<u8>` cleanly without
        // calling `set_len` (sound under Miri).
        // SAFETY: Closure initializes `dst[..half]` before returning `Ok(half)`.
        let short_err = unsafe {
            parallel_decompress_chunks_uninit_with(&compressed, &mut pool, |_state, src, dst| {
                let half = src.len() / 2;
                for (&b, slot) in src[..half].iter().zip(dst[..half].iter_mut()) {
                    slot.write(b ^ 0xA5);
                }
                Ok(half)
            })
        };
        assert!(short_err.is_err());

        // SAFETY: Closure always returns `Err`, so it never claims any initialized bytes.
        let explicit_err = unsafe {
            parallel_decompress_chunks_uninit_with(&compressed, &mut pool, |_state, _src, _dst| {
                crate::prelude::bail!("synthetic decode error")
            })
        };
        assert!(explicit_err.is_err());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dormant_shadow_zstd_roundtrip_hashes_prescreen_incompressible_and_resize() {
    let mut comp1 = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut comp4 = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // 1. Small buffer (< MIN_DORMANT_COMPRESS_BYTES) is never compressed.
    let mut tiny = ShadowBuffer::from_pixels(vec![0x11u8; MIN_DORMANT_COMPRESS_BYTES - 4]);
    assert!(!tiny.is_dormant_compressible());
    assert!(!tiny.compress_dormant(&mut comp4));
    assert!(!tiny.is_compressed());
    assert_eq!(tiny.compressed_bytes(), None);

    // 2. Incompressible noise buffer (>= 1 MiB) stays Raw, sets incompressible
    //    so retries skip immediately, and clears incompressible on pixel update.
    let mut noise = vec![0u8; MIN_DORMANT_COMPRESS_BYTES + 1234];
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    for chunk in noise.as_chunks_mut::<8>().0 {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    let mut sh_noise = ShadowBuffer::from_pixels(noise.clone());
    assert!(sh_noise.is_dormant_compressible());
    assert!(!sh_noise.compress_dormant(&mut comp4));
    assert!(!sh_noise.is_compressed());
    assert!(!sh_noise.is_dormant_compressible());
    assert_eq!(sh_noise.pixels(), noise.as_slice());
    // Mutating clears the incompressible flag.
    sh_noise.pixels_mut().fill(0x2A);
    assert!(sh_noise.is_dormant_compressible());
    assert!(sh_noise.compress_dormant(&mut comp4));
    assert!(sh_noise.is_compressed());
    assert_eq!(sh_noise.len(), noise.len());
    assert!(sh_noise.compressed_bytes().unwrap() < 4096);
    assert_eq!(
        sh_noise.ensure_raw(&mut comp1),
        vec![0x2Au8; noise.len()].as_slice()
    );
    assert!(!sh_noise.is_compressed());

    // 3. Full-frame -> compress -> preserved `ShadowQuadHashes` -> unchanged
    //    pre-screen (stays compressed!) -> dirty wake -> bit-exact incremental
    //    diff + resize without decompress across Xrgb8888 & Argb8888 and 1T/4T.
    //    Non-128-multiple dimensions with row-stride padding (`533x519`, stride `+16 B`).
    let w = 533usize;
    let h = 519usize;
    let stride = (w + 4) * 4;
    let byte_len = h * stride;
    assert!(byte_len >= MIN_DORMANT_COMPRESS_BYTES);
    let n_qy = h.div_ceil(SUBTILE_H);

    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };
        let mut f0 = vec![0u8; byte_len];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                f0[off] = ((x / 16) * 13 + (y / 16) * 7) as u8;
                f0[off + 1] = ((y / 8) * 11) as u8;
                f0[off + 2] = ((x / 32) * 17) as u8;
                f0[off + 3] = if has_alpha {
                    0x80u8.wrapping_add(((x / 8 + y / 8) & 0x7F) as u8)
                } else {
                    ((x + y) & 0xFF) as u8
                };
            }
        }

        let mut srv = ServerTileCache::new();
        let mut cli = ClientTileCache::new();
        let mut canvas = vec![0u8; byte_len];
        let mut shadow = ShadowBuffer::new();

        let p0 = f0.as_ptr();
        // SAFETY: `f0` is a live initialized slice of `byte_len` bytes.
        let bp0 = unsafe { BufferPointer::new(&p0, byte_len) };
        let mut st0 = None;
        filter_and_compress_full_streaming(
            bp0,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv),
            &mut comp4,
            |s| st0 = Some(s),
        );
        let mut w0 = Vec::new();
        st0.unwrap().framed_write(&mut w0).unwrap();
        let decode = |wire: &[u8],
                      dst: &mut [u8],
                      cli: &mut ClientTileCache,
                      decomp: &mut ShardingDecompressor| {
            let mut cursor = wire;
            let mut rx = None;
            CompressedTileStream::read_from_stream(&mut cursor, |s| {
                rx = Some(s);
                Ok(())
            })
            .unwrap();
            let val = ValidatedTileStream::new(rx.unwrap()).unwrap();
            decompress_and_unfilter_streaming(val, decomp, dst, Some(cli)).unwrap();
        };
        decode(&w0, &mut canvas, &mut cli, &mut decomp);
        assert_eq!(shadow.valid_band_count(), n_qy);

        // Compress dormant (4T) and verify `ShadowQuadHashes` stayed intact.
        assert!(shadow.compress_dormant(&mut comp4));
        assert!(shadow.is_compressed());
        assert_eq!(shadow.len(), byte_len);
        assert_eq!(shadow.valid_band_count(), n_qy);
        // Already compressed -> second call is a no-op returning false.
        assert!(!shadow.compress_dormant(&mut comp4));

        // Unchanged repaint (with X-byte noise on Xrgb8888): pre-screen
        // proves unchanged WITHOUT decompressing shadow!
        let mut f_same = f0.clone();
        if !has_alpha {
            for y in 0..h {
                f_same[y * stride + 3 * 4 + 3] ^= 0x5A;
            }
        }
        let ps = f_same.as_ptr();
        // SAFETY: `f_same` is a live initialized slice of `byte_len` bytes.
        let bps = unsafe { BufferPointer::new(&ps, byte_len) };
        let mut st_same = None;
        let res_same = filter_and_compress_incremental_streaming(
            bps,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            &mut comp4,
            |s| st_same = Some(s),
        );
        assert!(res_same.is_unchanged());
        assert!(st_same.is_none());
        assert!(shadow.is_compressed());

        // Grid-aligned unchanged partial band also stays compressed!
        let aligned_band = [RowBand {
            y0: SUBTILE_H as u32,
            y1: (2 * SUBTILE_H) as u32,
        }];
        let res_band = filter_and_compress_incremental_streaming(
            bps,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            Some(&aligned_band),
            &mut shadow,
            Some(&mut srv),
            &mut comp1,
            |_| panic!("expected unchanged"),
        );
        assert!(res_band.is_unchanged());
        assert!(shadow.is_compressed());

        // 1-pixel dirty edit wakes compressed shadow, decompresses bit-exact,
        // keeps `ShadowQuadHashes` valid for Phase-A screening, and emits
        // only 1 cropped dirty tile!
        let mut f1 = f0.clone();
        f1[150 * stride + 200 * 4] ^= 0x77;
        let p1 = f1.as_ptr();
        // SAFETY: `f1` is a live initialized slice of `byte_len` bytes.
        let bp1 = unsafe { BufferPointer::new(&p1, byte_len) };
        let mut st1 = None;
        let res1 = filter_and_compress_incremental_streaming(
            bp1,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv),
            &mut comp4,
            |s| st1 = Some(s),
        );
        assert!(!shadow.is_compressed());
        assert_eq!(shadow.valid_band_count(), n_qy);
        assert_eq!(res1.dirty_tiles.len(), 1);
        let mut w1 = Vec::new();
        st1.unwrap().framed_write(&mut w1).unwrap();
        decode(&w1, &mut canvas, &mut cli, &mut decomp);
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                assert_eq!(canvas[off..off + 3], f1[off..off + 3]);
                if has_alpha {
                    assert_eq!(canvas[off + 3], f1[off + 3]);
                }
            }
        }

        // Re-compress (1T) then overwrite with a smaller full frame (resize):
        // must drop compressed storage cleanly without decompressing.
        assert!(shadow.compress_dormant(&mut comp1));
        assert!(shadow.is_compressed());
        let small_meta = BufferMetadata {
            width: 128,
            height: 128,
            stride: 128 * 4,
            format,
        };
        let small_len = 128 * 128 * 4;
        let f_small = vec![0x33u8; small_len];
        let p_sm = f_small.as_ptr();
        // SAFETY: `f_small` is a live initialized slice of `small_len` bytes.
        let bp_sm = unsafe { BufferPointer::new(&p_sm, small_len) };
        let mut st_sm = None;
        filter_and_compress_full_streaming(
            bp_sm,
            1,
            1,
            small_meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv),
            &mut comp4,
            |s| st_sm = Some(s),
        );
        drop(st_sm);
        assert!(!shadow.is_compressed());
        assert_eq!(shadow.pixels(), f_small.as_slice());
    }
}

struct TestScreenRowBand2d<'a, const HAS_ALPHA: bool> {
    ctx: ActiveRowBandCtx<'a>,
    scans: &'a SlotScans,
    prev_hashes: &'a mut [tile_hash::TileHash],
    band_scratch: &'a mut tile_hash::BandHasherScratch,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for TestScreenRowBand2d<'_, HAS_ALPHA> {
    type Output = bool;

    unsafe fn call<K: RowKernel>(self, kernel: K) -> bool {
        // SAFETY: Caller upholds `screen_and_diff_row_band_2d` invariants.
        unsafe {
            kernel.screen_and_diff_row_band_2d::<HAS_ALPHA>(
                &self.ctx,
                self.scans,
                self.prev_hashes,
                self.band_scratch,
            )
        }
    }
}

/// Fast Miri-safe parity test for [`RowDiffKernel::screen_and_diff_row_band_2d`],
/// directly exercising the `x86` `aes` and `vaes` row-band screening and
/// bailout paths (without Zstd FFI) across `Xrgb8888` and `Argb8888`.
#[test]
fn test_screen_and_diff_row_band_2d_miri_safe() {
    #[cfg(all(target_arch = "x86_64", target_feature = "aes"))]
    assert!(tile_hash::has_hw_aes());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vaes",
        target_feature = "aes",
    ))]
    assert!(tile_hash::has_hw_vaes());

    // 3 full 128-px quadrants (hitting the inline 512 B/row AES/VAES screening
    // loop) + 1 clipped 13-px right-edge quadrant (hitting `hash_rect_only_raw`),
    // with non-zero `y0 = 1`, multi-row height (`2` under Miri, `4` native),
    // and padded row stride.
    let width = 3 * SUBTILE_W + 13;
    let y0 = 1usize;
    let ch = if cfg!(miri) { 2usize } else { 4usize };
    let y1 = y0 + ch;
    let total_h = y1 + 1;
    let stride_px = width + 3;
    let stride = stride_px * 4;
    let len = total_h * stride;
    let n_qx = width.div_ceil(SUBTILE_W);
    assert_eq!(n_qx, 4);

    let key = tile_hash::TileHashKey::from_seed(0x5C7E_E412_3456_789A);
    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());

    let run_screen = |tier: Option<arch::Tier>,
                      has_alpha: bool,
                      src: &[u8],
                      shadow: &mut [u8],
                      prev_hashes: &mut [tile_hash::TileHash]|
     -> (bool, Vec<SlotDirty>, Vec<tile_hash::TileHashResult>) {
        let slots: Vec<AtomicU32> = (0..n_qx)
            .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
            .collect();
        let mut scans = SlotScans::new(n_qx, key);
        let src_ptr = src.as_ptr();
        // SAFETY: `src` stays live and immutable for the duration of this scope.
        let bp = unsafe { BufferPointer::new(&src_ptr, len) };
        let aos = bp.cast::<Vec4u8>();
        let src_img = ImagePointer::new(aos, width, total_h, stride_px);
        let shadow_rows = DisjointImageMut::from_slice(shadow, stride);
        let ctx = ActiveRowBandCtx {
            data: bp,
            src: src_img,
            shadow: shadow_rows,
            stride,
            y0,
            y1,
            slot_base: 0,
            dirty_slots: &slots,
            slot_scans: Some(&scans),
            cache_non_empty: true,
            thin_hshift: None,
        };
        let mut band_scratch = tile_hash::BandHasherScratch::default();
        // SAFETY: Single-threaded test owns all rows `[y0, y1)` of `shadow`,
        // `ctx.slot_scans` matches `&scans`, and `prev_hashes.len() == n_qx`.
        let valid = unsafe {
            match (tier, has_alpha) {
                (None, false) => ScalarKernel.screen_and_diff_row_band_2d::<false>(
                    &ctx,
                    &scans,
                    prev_hashes,
                    &mut band_scratch,
                ),
                (None, true) => ScalarKernel.screen_and_diff_row_band_2d::<true>(
                    &ctx,
                    &scans,
                    prev_hashes,
                    &mut band_scratch,
                ),
                (Some(t), false) => t.dispatch_unsafe(TestScreenRowBand2d::<false> {
                    ctx,
                    scans: &scans,
                    prev_hashes,
                    band_scratch: &mut band_scratch,
                }),
                (Some(t), true) => t.dispatch_unsafe(TestScreenRowBand2d::<true> {
                    ctx,
                    scans: &scans,
                    prev_hashes,
                    band_scratch: &mut band_scratch,
                }),
            }
        };
        let decoded = slots
            .iter()
            .map(|s| SlotDirty::decode(s.load(Ordering::Relaxed)))
            .collect();
        (valid, decoded, scans.as_slice().to_vec())
    };

    for has_alpha in [false, true] {
        let mut base = vec![0xA5u8; len];
        for y in 0..total_h {
            for x in 0..width {
                let off = y * stride + x * 4;
                base[off] = ((x * 13 + y * 7 + 11) & 0xFF) as u8;
                base[off + 1] = ((x * 5 + y * 17 + 23) & 0xFF) as u8;
                base[off + 2] = ((x * 19 + y * 3 + 37) & 0xFF) as u8;
                base[off + 3] = if has_alpha {
                    0x80u8.wrapping_add(((x + y * 5) & 0x7F) as u8)
                } else {
                    ((x * 29 + y) & 0xFF) as u8
                };
            }
        }
        let mut init_hashes = vec![[0u8; 16]; n_qx];
        for (qx, slot_hash) in init_hashes.iter_mut().enumerate() {
            let x0 = qx * SUBTILE_W;
            let cw = (width - x0).min(SUBTILE_W);
            let qrect = TileRect {
                x: x0 as u32,
                y: y0 as u32,
                w: cw as u32,
                h: ch as u32,
            };
            // SAFETY: `qrect` lies strictly within `base`.
            *slot_hash = unsafe {
                if has_alpha {
                    tile_hash::hash_rect_from_shadow::<true>(&key, base.as_ptr(), stride, qrect)
                        .hash
                } else {
                    tile_hash::hash_rect_from_shadow::<false>(&key, base.as_ptr(), stride, qrect)
                        .hash
                }
            };
        }

        // Case 1: Mixed unchanged + solid opaque + clipped translucent (no bailout),
        // followed by a clean re-screen using the updated `prev_hashes`.
        let mut src_mixed = base.clone();
        if !has_alpha {
            // X-byte perturbation in Q0 must be ignored on `Xrgb8888`.
            for y in y0..y1 {
                src_mixed[y * stride + 9 * 4 + 3] ^= 0x55;
            }
        }
        for y in y0..y1 {
            for x in SUBTILE_W..(2 * SUBTILE_W) {
                let off = y * stride + x * 4;
                src_mixed[off..off + 4].copy_from_slice(&[0x22, 0x44, 0x66, 0xFF]);
            }
            for x in (3 * SUBTILE_W)..width {
                let off = y * stride + x * 4;
                src_mixed[off..off + 4].copy_from_slice(&[0x10, 0x20, 0x30, 0x80]);
            }
        }

        let mut sh_ref = base.clone();
        let mut h_ref = init_hashes.clone();
        let (v_ref, d_ref, sc_ref) =
            run_screen(None, has_alpha, &src_mixed, &mut sh_ref, &mut h_ref);
        assert!(v_ref);
        assert_eq!(d_ref[0], SlotDirty::Clean);
        assert_eq!(d_ref[1], SlotDirty::Full);
        assert_eq!(d_ref[2], SlotDirty::Clean);
        assert_eq!(d_ref[3], SlotDirty::Full);
        assert_eq!(
            sc_ref[1].meta,
            RectScanMeta {
                solid_px: Some([0x22, 0x44, 0x66, 0xFF]),
                all_opaque: true,
            }
        );
        assert_eq!(
            sc_ref[3].meta,
            RectScanMeta {
                solid_px: Some([0x10, 0x20, 0x30, if has_alpha { 0x80 } else { 0xFF }]),
                all_opaque: !has_alpha,
            }
        );

        for &tier in &tiers {
            let mut sh_k = base.clone();
            let mut h_k = init_hashes.clone();
            let (v_k, d_k, sc_k) =
                run_screen(Some(tier), has_alpha, &src_mixed, &mut sh_k, &mut h_k);
            assert_eq!(
                v_k, v_ref,
                "mixed valid mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                d_k, d_ref,
                "mixed dirty mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                h_k, h_ref,
                "mixed hashes mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                sc_k, sc_ref,
                "mixed scans mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                sh_k, sh_ref,
                "mixed shadow mismatch tier={tier:?} alpha={has_alpha}"
            );

            // Follow-up screen pass on identical frame must observe all Clean.
            let sh_before = sh_k.clone();
            let (v2, d2, _) = run_screen(Some(tier), has_alpha, &src_mixed, &mut sh_k, &mut h_k);
            assert!(v2);
            assert!(d2.iter().all(|&d| d == SlotDirty::Clean));
            assert_eq!(sh_k, sh_before);
        }

        // Case 2: 3 dirty quadrants (`> SCREEN_MAX_MISMATCHES`) with Q3 remaining
        // -> triggers `finish_screen_bailout_impl` (`shifted_shadow` + `sync_band_quad_hashes`).
        let mut src_bail = base.clone();
        // Q0: small 1-pixel crop.
        src_bail[y0 * stride + 5 * 4] ^= 0x33;
        // Q1: solid opaque full quadrant.
        for y in y0..y1 {
            for x in SUBTILE_W..(2 * SUBTILE_W) {
                let off = y * stride + x * 4;
                src_bail[off..off + 4].copy_from_slice(&[0x31, 0x52, 0x73, 0xFF]);
            }
        }
        // Q2: single-pixel diff (alpha-only on Argb, RGB on Xrgb) -> triggers bailout after Q2.
        let q2_off = (y0 + 1) * stride + (2 * SUBTILE_W + 7) * 4;
        if has_alpha {
            src_bail[q2_off + 3] ^= 0x40;
        } else {
            src_bail[q2_off + 1] ^= 0x40;
        }
        // Q3: solid translucent edit handled by bailout's `diff_and_update_row_band_2d_impl`.
        for y in y0..y1 {
            for x in (3 * SUBTILE_W)..width {
                let off = y * stride + x * 4;
                src_bail[off..off + 4].copy_from_slice(&[0x11, 0x88, 0xCC, 0x40]);
            }
        }

        let mut sh_bref = base.clone();
        let mut h_bref = init_hashes.clone();
        let (vb_ref, db_ref, scb_ref) =
            run_screen(None, has_alpha, &src_bail, &mut sh_bref, &mut h_bref);
        assert!(vb_ref);
        assert_eq!(db_ref[1], SlotDirty::Full);
        assert_eq!(db_ref[3], SlotDirty::Full);

        for &tier in &tiers {
            let mut sh_bk = base.clone();
            let mut h_bk = init_hashes.clone();
            let (vb_k, db_k, scb_k) =
                run_screen(Some(tier), has_alpha, &src_bail, &mut sh_bk, &mut h_bk);
            assert_eq!(
                vb_k, vb_ref,
                "bailout valid mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                db_k, db_ref,
                "bailout dirty mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                h_bk, h_bref,
                "bailout hashes mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                scb_k, scb_ref,
                "bailout scans mismatch tier={tier:?} alpha={has_alpha}"
            );
            assert_eq!(
                sh_bk, sh_bref,
                "bailout shadow mismatch tier={tier:?} alpha={has_alpha}"
            );
        }
    }
}

#[test]
fn test_diff_and_update_copied_row_parity_miri_safe() {
    use crate::filtering::arch::WithRowKernel;

    struct CallCopied<'a, const HAS_ALPHA: bool> {
        src: BufferPointer<'a, Vec4u8>,
        prev: &'a [Vec4u8],
        dst: &'a mut [Vec4u8],
    }
    impl<const HAS_ALPHA: bool> WithRowKernel for CallCopied<'_, HAS_ALPHA> {
        type Output = Option<(usize, usize)>;
        fn call<K: RowKernel>(self, kernel: K) -> Self::Output {
            kernel.diff_and_update_copied_row::<HAS_ALPHA>(self.src, self.prev, self.dst)
        }
    }
    struct CallRef<'a, const HAS_ALPHA: bool> {
        src: BufferPointer<'a, Vec4u8>,
        dst: &'a mut [Vec4u8],
    }
    impl<const HAS_ALPHA: bool> WithRowKernel for CallRef<'_, HAS_ALPHA> {
        type Output = Option<(usize, usize)>;
        fn call<K: RowKernel>(self, kernel: K) -> Self::Output {
            kernel.diff_and_update_row::<HAS_ALPHA>(self.src, self.dst)
        }
    }

    let tiers = arch::Tier::supported_tiers();
    let lengths: &[usize] = if cfg!(miri_tree_borrows) {
        &[0, 1, 7, 16, 33, 65]
    } else if cfg!(miri) {
        &[0, 1, 7, 15, 16, 32, 33, 65]
    } else {
        &[0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 128, 131]
    };
    for &n in lengths {
        let mut prev = vec![Vec4u8(0, 0, 0, 0); n];
        for (i, p) in prev.iter_mut().enumerate() {
            *p = Vec4u8(
                ((i * 17 + 3) & 0xFF) as u8,
                ((i * 31 + 7) & 0xFF) as u8,
                ((i * 47 + 11) & 0xFF) as u8,
                ((i * 13 + 5) & 0xFF) as u8,
            );
        }

        // Cases: clean, X-byte-only diff, single pixel diff (start/mid/end), sparse, full diff.
        let mut cases: Vec<Vec<Vec4u8>> = vec![prev.clone()];
        let mut x_only = prev.clone();
        for (i, p) in x_only.iter_mut().enumerate() {
            if i % 3 == 0 {
                p.3 ^= 0xA5;
            }
        }
        cases.push(x_only);
        if n > 0 {
            for pos in [0, n / 2, n - 1] {
                let mut single = prev.clone();
                single[pos].1 ^= 0x01;
                cases.push(single);
            }
        }
        let mut sparse = prev.clone();
        for (i, p) in sparse.iter_mut().enumerate() {
            if i % 11 == 5 {
                p.0 ^= 0x40;
            } else if i % 5 == 2 {
                p.3 ^= 0x80;
            }
        }
        cases.push(sparse);
        let full: Vec<Vec4u8> = prev
            .iter()
            .map(|p| Vec4u8(p.0 ^ 0xFF, p.1 ^ 0x55, p.2 ^ 0xAA, p.3 ^ 0x33))
            .collect();
        cases.push(full);

        for src_vec in &cases {
            let src_bp = BufferPointer::from_slice(src_vec);
            for has_alpha in [false, true] {
                for &tier in &tiers {
                    let mut ref_dst = vec![Vec4u8(0xDE, 0xAD, 0xBE, 0xEF); n];
                    ref_dst.copy_from_slice(&prev);
                    let ref_span = if has_alpha {
                        tier.dispatch(CallRef::<true> {
                            src: src_bp,
                            dst: &mut ref_dst,
                        })
                    } else {
                        tier.dispatch(CallRef::<false> {
                            src: src_bp,
                            dst: &mut ref_dst,
                        })
                    };

                    let mut got_dst = vec![Vec4u8(0xCA, 0xFE, 0xBA, 0xBE); n];
                    let got_span = if has_alpha {
                        tier.dispatch(CallCopied::<true> {
                            src: src_bp,
                            prev: &prev,
                            dst: &mut got_dst,
                        })
                    } else {
                        tier.dispatch(CallCopied::<false> {
                            src: src_bp,
                            prev: &prev,
                            dst: &mut got_dst,
                        })
                    };

                    assert_eq!(
                        got_span, ref_span,
                        "span mismatch n={n} alpha={has_alpha} tier={tier:?}"
                    );
                    assert_eq!(
                        got_dst, ref_dst,
                        "shadow mismatch n={n} alpha={has_alpha} tier={tier:?}"
                    );
                }
            }
        }
    }
}

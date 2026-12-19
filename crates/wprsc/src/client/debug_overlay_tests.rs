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

use std::collections::HashSet;

use wprs_protocol::serialization::framing::TileRect;

use super::*;

fn pixel_at(buf: &[u8], stride: usize, x: usize, y: usize) -> [u8; 4] {
    let off = y * stride + x * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

#[test]
fn test_argb8888_premultiplied_alpha_invariant_exhaustive() {
    let kinds = [
        TileOverlayKind::Solid,
        TileOverlayKind::Palette,
        TileOverlayKind::AosZstd,
        TileOverlayKind::BandRepRow,
        TileOverlayKind::BandRepRowDict,
        TileOverlayKind::StripRans,
        TileOverlayKind::Jpeg,
        TileOverlayKind::Av1,
        TileOverlayKind::CacheHit,
    ];

    // Sweep representative alphas (including 0, 1, mid, 254, 255) and both
    // valid premultiplied (`c <= a`) and out-of-spec (`c > a`) inputs across
    // dimming, passthrough, tile fill, tile border, and CopyRect outline.
    let alphas = [0u8, 1, 2, 17, 64, 127, 128, 200, 254, 255];
    for &a in &alphas {
        let mut samples = vec![0u8, a / 2, a];
        if a < 255 {
            samples.push(255);
        }
        for &c in &samples {
            let px = Vec4u8(c, c / 2, c, a);

            let dimmed = dim_pixel(px, true);
            assert_eq!(dimmed[3], a);
            for ch in &dimmed[..3] {
                assert!(*ch <= a, "dimmed channel {ch} > alpha {a}");
            }
            if a == 0 {
                assert_eq!(dimmed, [0, 0, 0, 0]);
            }

            let pass = passthrough_pixel(px, true);
            assert_eq!(pass[3], a);
            for ch in &pass[..3] {
                assert!(*ch <= a, "passthrough channel {ch} > alpha {a}");
            }
            if a == 0 {
                assert_eq!(pass, [0, 0, 0, 0]);
            }

            for &kind in &kinds {
                let bgr = overlay_tint_bgr(kind);
                for alpha in [77u32, 204, 230] {
                    let out = tint_pixel(px, bgr, alpha, true);
                    assert_eq!(out[3], a, "tint must preserve alpha {a} for {kind:?}");
                    for ch in &out[..3] {
                        assert!(
                            *ch <= a,
                            "tinted channel {ch} > alpha {a} for {kind:?} (tint_alpha={alpha})"
                        );
                    }
                    if a == 0 {
                        assert_eq!(
                            out,
                            [0, 0, 0, 0],
                            "transparent pixel must remain zero for {kind:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_xrgb8888_always_writes_opaque_alpha_byte() {
    let w = 12;
    let h = 10;
    let stride_px = 16; // padded stride
    let stride = stride_px * 4;
    // Deliberately fill byte 3 of clean pixels with 0x00 and dst with 0x11.
    let clean = vec![Vec4u8(120, 120, 120, 0x00); h * stride_px];
    let mut dst = vec![0x11u8; h * stride];

    let spans = [TileOverlaySpan {
        rect: TileRect {
            x: 1,
            y: 1,
            w: 4,
            h: 4,
        },
        kind: TileOverlayKind::Palette,
    }];
    let copy_rects = [CopyRect {
        src_x: 0,
        src_y: 0,
        dst_x: 6,
        dst_y: 1,
        w: 5,
        h: 6,
    }];

    render_debug_overlay(
        &clean,
        stride_px,
        &mut dst,
        stride,
        w,
        h,
        BufferFormat::Xrgb8888,
        &spans,
        &copy_rects,
    );

    for y in 0..h {
        for x in 0..w {
            let px = pixel_at(&dst, stride, x, y);
            assert_eq!(px[3], 0xFF, "Xrgb8888 byte 3 must be 0xFF at ({x}, {y})");
        }
        // Padding bytes past `width * 4` remain untouched.
        for b in &dst[y * stride + w * 4..(y + 1) * stride] {
            assert_eq!(*b, 0x11);
        }
    }
}

#[test]
fn test_all_tile_kinds_produce_distinct_tints_and_higher_opacity_borders() {
    let kinds = [
        TileOverlayKind::Solid,
        TileOverlayKind::Palette,
        TileOverlayKind::AosZstd,
        TileOverlayKind::BandRepRow,
        TileOverlayKind::BandRepRowDict,
        TileOverlayKind::StripRans,
        TileOverlayKind::Jpeg,
        TileOverlayKind::Av1,
        TileOverlayKind::CacheHit,
    ];
    let w = kinds.len() * 8;
    let h = 8;
    let stride = w * 4;
    let base = Vec4u8(128, 128, 128, 0xFF);
    let clean = vec![base; w * h];
    let mut dst = vec![0u8; h * stride];

    let spans: Vec<TileOverlaySpan> = kinds
        .iter()
        .enumerate()
        .map(|(i, &kind)| TileOverlaySpan {
            rect: TileRect {
                x: (i * 8) as u32,
                y: 0,
                w: 8,
                h: 8,
            },
            kind,
        })
        .collect();

    render_debug_overlay(
        &clean,
        w,
        &mut dst,
        stride,
        w,
        h,
        BufferFormat::Argb8888,
        &spans,
        &[],
    );

    let mut interior_colors = HashSet::new();
    let mut border_colors = HashSet::new();
    for (i, &kind) in kinds.iter().enumerate() {
        let x0 = i * 8;
        let top_left = pixel_at(&dst, stride, x0, 0);
        let bottom_right = pixel_at(&dst, stride, x0 + 7, 7);
        let left_edge = pixel_at(&dst, stride, x0, 4);
        let right_edge = pixel_at(&dst, stride, x0 + 7, 4);
        let interior = pixel_at(&dst, stride, x0 + 4, 4);

        assert_eq!(top_left, bottom_right, "border must match on {kind:?}");
        assert_eq!(top_left, left_edge, "left border must match on {kind:?}");
        assert_eq!(top_left, right_edge, "right border must match on {kind:?}");
        assert_ne!(
            top_left, interior,
            "1-px border must differ from fill on {kind:?}"
        );

        // Border is closer to the pure tint color than the translucent fill.
        let tint = overlay_tint_bgr(kind);
        let dist = |px: [u8; 4]| -> i32 {
            (i32::from(px[0]) - i32::from(tint[0])).abs()
                + (i32::from(px[1]) - i32::from(tint[1])).abs()
                + (i32::from(px[2]) - i32::from(tint[2])).abs()
        };
        assert!(
            dist(top_left) < dist(interior),
            "border must be higher opacity than fill for {kind:?}: border={top_left:?} interior={interior:?}"
        );
        assert!(
            interior_colors.insert(interior),
            "duplicate interior tint color for {kind:?}"
        );
        assert!(
            border_colors.insert(top_left),
            "duplicate border tint color for {kind:?}"
        );
    }
}

#[test]
fn test_unchanged_dimming_and_copy_rect_outline_and_interior() {
    let w = 24;
    let h = 16;
    let stride = w * 4;
    let clean_px = Vec4u8(100, 150, 200, 0xFF);
    let clean = vec![clean_px; w * h];
    let mut dst = vec![0u8; h * stride];

    let copy_rects = [CopyRect {
        src_x: 2,
        src_y: 2,
        dst_x: 4,
        dst_y: 3,
        w: 10,
        h: 8,
    }];
    let spans = [TileOverlaySpan {
        rect: TileRect {
            x: 16,
            y: 3,
            w: 6,
            h: 6,
        },
        kind: TileOverlayKind::Jpeg,
    }];

    render_debug_overlay(
        &clean,
        w,
        &mut dst,
        stride,
        w,
        h,
        BufferFormat::Argb8888,
        &spans,
        &copy_rects,
    );

    // Unchanged pixel outside both CopyRect and spans is dimmed to ~55%.
    let bg = pixel_at(&dst, stride, 0, 0);
    assert_eq!(bg, dim_pixel(clean_px, true));
    assert!(bg[0] < clean_px.0 && bg[1] < clean_px.1 && bg[2] < clean_px.2);
    assert_eq!(bg[3], 0xFF);

    // CopyRect interior (`[6..12) x [5..9)`) stays completely un-dimmed.
    assert_eq!(pixel_at(&dst, stride, 8, 6), [100, 150, 200, 0xFF]);

    // CopyRect 2-px outline on all four sides matches the bright aqua border.
    let expected_copy_border = tint_pixel(clean_px, copy_rect_outline_bgr(), 230, true);
    for &(x, y) in &[
        (4, 3),
        (5, 4),
        (13, 10),
        (12, 9),
        (8, 3),
        (8, 4),
        (8, 9),
        (8, 10),
        (4, 6),
        (5, 6),
        (12, 6),
        (13, 6),
    ] {
        assert_eq!(
            pixel_at(&dst, stride, x, y),
            expected_copy_border,
            "CopyRect 2-px outline mismatch at ({x}, {y})"
        );
    }

    // Tile span renders its codec tint + 1-px border.
    assert_eq!(
        pixel_at(&dst, stride, 16, 3),
        tint_pixel(clean_px, overlay_tint_bgr(TileOverlayKind::Jpeg), 204, true)
    );
    assert_eq!(
        pixel_at(&dst, stride, 18, 5),
        tint_pixel(clean_px, overlay_tint_bgr(TileOverlayKind::Jpeg), 77, true)
    );
}

#[test]
fn test_out_of_bounds_and_degenerate_rects_clip_safely() {
    let w = 8;
    let h = 6;
    let stride = w * 4;
    let clean = vec![Vec4u8(80, 90, 100, 0xFF); w * h];
    let mut dst = vec![0u8; h * stride];

    let spans = [
        // Completely off-screen and overflowing `x + w`.
        TileOverlaySpan {
            rect: TileRect {
                x: u32::MAX,
                y: 0,
                w: u32::MAX,
                h: 4,
            },
            kind: TileOverlayKind::Solid,
        },
        // Zero-area rects.
        TileOverlaySpan {
            rect: TileRect {
                x: 2,
                y: 2,
                w: 0,
                h: 4,
            },
            kind: TileOverlayKind::AosZstd,
        },
        TileOverlaySpan {
            rect: TileRect {
                x: 2,
                y: 2,
                w: 4,
                h: 0,
            },
            kind: TileOverlayKind::AosZstd,
        },
        // Partially extending past right and bottom edges.
        TileOverlaySpan {
            rect: TileRect {
                x: 5,
                y: 3,
                w: 10,
                h: 10,
            },
            kind: TileOverlayKind::Av1,
        },
    ];
    let copy_rects = [
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 100,
            dst_y: 100,
            w: 10,
            h: 10,
        },
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 3,
            h: 3,
        },
    ];

    render_debug_overlay(
        &clean,
        w,
        &mut dst,
        stride,
        w,
        h,
        BufferFormat::Argb8888,
        &spans,
        &copy_rects,
    );

    // Clipped right/bottom corner (7, 5) of the partial Av1 span is interior
    // (NOT falsely drawn as a border edge since the real edge is off-screen).
    let expected_av1_fill = tint_pixel(clean[0], overlay_tint_bgr(TileOverlayKind::Av1), 77, true);
    let expected_av1_border =
        tint_pixel(clean[0], overlay_tint_bgr(TileOverlayKind::Av1), 204, true);
    assert_eq!(pixel_at(&dst, stride, 5, 3), expected_av1_border);
    assert_eq!(pixel_at(&dst, stride, 7, 5), expected_av1_fill);

    // Zero-dimension frames are safe no-ops.
    render_debug_overlay(
        &[],
        0,
        &mut [],
        0,
        0,
        0,
        BufferFormat::Xrgb8888,
        &spans,
        &copy_rects,
    );
}

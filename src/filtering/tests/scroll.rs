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

use super::*;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::validate_copy_rects;

fn make_textured_doc(doc_w: usize, doc_h: usize, seed: u64, has_alpha: bool) -> Vec<u8> {
    let mut d = vec![0u8; doc_w * doc_h * 4];
    for y in 0..doc_h {
        for x in 0..doc_w {
            let off = (y * doc_w + x) * 4;
            let mut z = (x as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_add(seed);
            z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 27;
            if ((z >> 40) & 3) == 0 {
                d[off] = (z & 0xFF) as u8;
                d[off + 1] = ((z >> 8) & 0xFF) as u8;
                d[off + 2] = ((z >> 16) & 0xFF) as u8;
            } else {
                d[off] = 232u8.wrapping_sub(((x / 40 + y / 24) & 31) as u8);
                d[off + 1] = 236u8.wrapping_sub(((x / 24 + y / 32) & 31) as u8);
                d[off + 2] = 242;
            }
            d[off + 3] = if has_alpha {
                0x80 | ((z >> 24) as u8 & 0x7F)
            } else {
                0xFF
            };
        }
    }
    d
}

fn blit_doc_sub(
    dst: &mut [u8],
    dst_stride: usize,
    doc: &[u8],
    doc_w: usize,
    dst_origin: (usize, usize),
    size: (usize, usize),
    doc_origin: (usize, usize),
) {
    let (dx0, dy0) = dst_origin;
    let (w, h) = size;
    let (sx0, sy0) = doc_origin;
    let doc_stride = doc_w * 4;
    for ry in 0..h {
        let s = (sy0 + ry) * doc_stride + sx0 * 4;
        let d = (dy0 + ry) * dst_stride + dx0 * 4;
        dst[d..d + w * 4].copy_from_slice(&doc[s..s + w * 4]);
    }
}

fn focus_only_hint(x: u32, y: u32) -> FrameHints {
    FrameHints {
        translation: Some(TranslationHint {
            focus_px: Some((x, y)),
            delta_px: None,
        }),
    }
}

fn verify_copy_rects_match_pixels(
    prev: &[u8],
    curr: &[u8],
    stride: usize,
    width: u32,
    height: u32,
    copy_rects: &[CopyRect],
    has_alpha: bool,
) {
    validate_copy_rects(copy_rects, width, height).unwrap();
    let mut replayed = prev.to_vec();
    apply_copy_rects_in_place(&mut replayed, stride, copy_rects);
    for &cr in copy_rects {
        let mut matched = 0usize;
        let total = cr.w as usize * cr.h as usize;
        for ry in 0..cr.h as usize {
            let row_off = (cr.dst_y as usize + ry) * stride + cr.dst_x as usize * 4;
            for rx in 0..cr.w as usize {
                let o = row_off + rx * 4;
                let eq = if has_alpha {
                    replayed[o..o + 4] == curr[o..o + 4]
                } else {
                    replayed[o..o + 3] == curr[o..o + 3]
                };
                matched += usize::from(eq);
            }
        }
        assert!(
            matched * 100 >= total * 90,
            "replayed CopyRect {cr:?} matched only {matched}/{total} pixels"
        );
    }
}

#[test]
fn test_copy_rects_2d_zero_false_positives_and_miri_safe_blits() {
    // 1. Miri-safe in-place 2D CopyRect blit tests (horizontal same-row
    //    overlapping both signs, diagonal overlapping all 4 quadrants,
    //    disjoint drag, multi-pane list, padded stride).
    let w = if cfg!(miri) { 64usize } else { 256usize };
    let h = if cfg!(miri) { 48usize } else { 192usize };
    let stride = w * 4 + 12;
    let base: Vec<u8> = (0..h * stride)
        .map(|i| ((i * 29 + (i >> 5) * 13 + 7) & 0xFF) as u8)
        .collect();
    let ref_apply = |buf: &mut [u8], cr: CopyRect| {
        let snap = buf.to_vec();
        for r in 0..cr.h as usize {
            let s = (cr.src_y as usize + r) * stride + cr.src_x as usize * 4;
            let d = (cr.dst_y as usize + r) * stride + cr.dst_x as usize * 4;
            let n = cr.w as usize * 4;
            buf[d..d + n].copy_from_slice(&snap[s..s + n]);
        }
    };
    let cases = [
        CopyRect {
            src_x: 12,
            src_y: 4,
            dst_x: 4,
            dst_y: 4,
            w: 36,
            h: 24,
        },
        CopyRect {
            src_x: 4,
            src_y: 4,
            dst_x: 15,
            dst_y: 4,
            w: 36,
            h: 24,
        },
        CopyRect {
            src_x: 10,
            src_y: 12,
            dst_x: 3,
            dst_y: 5,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 3,
            src_y: 5,
            dst_x: 11,
            dst_y: 13,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 12,
            src_y: 4,
            dst_x: 4,
            dst_y: 12,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 4,
            src_y: 12,
            dst_x: 12,
            dst_y: 4,
            w: 32,
            h: 24,
        },
        CopyRect {
            src_x: 2,
            src_y: 2,
            dst_x: 34,
            dst_y: 22,
            w: 20,
            h: 18,
        },
    ];
    for cr in cases {
        let mut got = base.clone();
        let mut exp = base.clone();
        apply_copy_rect_in_place(&mut got, stride, cr);
        ref_apply(&mut exp, cr);
        assert_eq!(got, exp, "in-place 2D CopyRect mismatch for {cr:?}");
    }

    // Disjoint multi-pane apply_copy_rects_in_place parity.
    let multi = [
        CopyRect {
            src_x: 0,
            src_y: 8,
            dst_x: 0,
            dst_y: 0,
            w: 24,
            h: 16,
        },
        CopyRect {
            src_x: 36,
            src_y: 20,
            dst_x: 28,
            dst_y: 20,
            w: 24,
            h: 16,
        },
    ];
    let mut got = base.clone();
    let mut exp = base;
    apply_copy_rects_in_place(&mut got, stride, &multi);
    for cr in multi {
        ref_apply(&mut exp, cr);
    }
    assert_eq!(got, exp, "multi-pane apply_copy_rects_in_place mismatch");

    #[cfg(not(miri))]
    {
        // 2. Zero false positives (both stateless and with focus-only hint) on
        //    solid popup, checkerboard flip, stripe recolor, and unrelated photo switch.
        let (width, height) = (768usize, 512usize);
        let st = width * 4;
        let len = height * st;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: st as i32,
            format: BufferFormat::Xrgb8888,
        };
        let solid_a = [20u8, 30, 40, 0xFF].repeat(width * height);
        let mut solid_popup = solid_a.clone();
        for y in 60..420 {
            for x in 100..640 {
                solid_popup[y * st + x * 4..y * st + x * 4 + 4]
                    .copy_from_slice(&[200, 180, 160, 0xFF]);
            }
        }
        let (mut checker_a, mut checker_b) = (vec![0u8; len], vec![0u8; len]);
        for y in 0..height {
            for x in 0..width {
                let o = y * st + x * 4;
                let even = ((x / 8) ^ (y / 8)) & 1 == 0;
                let (a, b) = if even { (240, 20) } else { (20, 240) };
                checker_a[o..o + 4].copy_from_slice(&[a, a, a, 0xFF]);
                checker_b[o..o + 4].copy_from_slice(&[b, b, b, 0xFF]);
            }
        }
        let (mut stripes_a, mut stripes_b) = (vec![0u8; len], vec![0u8; len]);
        for y in 0..height {
            let ca = if (y / 4) & 1 == 0 {
                [250, 250, 250, 0xFF]
            } else {
                [30, 30, 30, 0xFF]
            };
            let cb = if (y / 4) & 1 == 0 {
                [40, 60, 220, 0xFF]
            } else {
                [220, 180, 40, 0xFF]
            };
            for x in 0..width {
                let o = y * st + x * 4;
                stripes_a[o..o + 4].copy_from_slice(&ca);
                stripes_b[o..o + 4].copy_from_slice(&cb);
            }
        }
        let (mut photo_a, mut photo_b) = (vec![0u8; len], vec![0u8; len]);
        for y in 0..height {
            for x in 0..width {
                let o = y * st + x * 4;
                photo_a[o] = ((x * 2 + y) & 0xFF) as u8;
                photo_a[o + 1] = ((x + y * 3) & 0xFF) as u8;
                photo_a[o + 2] = ((x * 5 + y * 2) & 0xFF) as u8;
                photo_a[o + 3] = 0xFF;
                photo_b[o] = ((x * 3 + y * 5) & 0xFF) as u8;
                photo_b[o + 1] = ((x * 7 + y * 2 + 120) & 0xFF) as u8;
                photo_b[o + 2] = (255 - ((x + y) & 0xFF)) as u8;
                photo_b[o + 3] = 0xFF;
            }
        }
        let hint_mid = focus_only_hint(384, 256);
        let bogus_hint = FrameHints {
            translation: Some(TranslationHint {
                focus_px: Some((384, 256)),
                delta_px: Some((0, -48)),
            }),
        };
        for (name, prev, curr) in [
            ("solid_popup", &solid_a, &solid_popup),
            ("checker_flip", &checker_a, &checker_b),
            ("stripes_recolor", &stripes_a, &stripes_b),
            ("photo_switch", &photo_a, &photo_b),
        ] {
            let p = curr.as_ptr();
            // SAFETY: `curr` stays live for the duration of the loop.
            let bp = unsafe { BufferPointer::new(&p, len) };
            for hints in [FrameHints::default(), hint_mid, bogus_hint] {
                let got = detect_copy_rects_with_hints(bp, prev, meta, None, hints);
                assert!(
                    got.is_empty(),
                    "FP CopyRect on {name} (hints={hints:?}): {got:?}"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_detect_copy_rects_vertical_horizontal_diagonal_and_multipane() {
    let (width, height) = (1024usize, 768usize);
    let stride = width * 4;
    let byte_len = height * stride;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let doc = make_textured_doc(width + 400, height + 400, 0x1357_9BDF, false);
    let crop = |ox: usize, oy: usize| -> Vec<u8> {
        let mut out = vec![0u8; byte_len];
        blit_doc_sub(
            &mut out,
            stride,
            &doc,
            width + 400,
            (0, 0),
            (width, height),
            (ox, oy),
        );
        out
    };

    let f0 = crop(200, 200);
    // 1. Vertical scroll up & down, horizontal scroll left & right, hinted &
    //    focus-only diagonal pan, and bogus-delta recovery.
    for (name, dx, dy, hints) in [
        ("vert_up", 0i32, -48i32, FrameHints::default()),
        ("vert_down", 0, 96, FrameHints::default()),
        ("horiz_left", -80, 0, FrameHints::default()),
        ("horiz_right", 64, 0, FrameHints::default()),
        (
            "diag_exact_hint",
            -40,
            -32,
            FrameHints {
                translation: Some(TranslationHint {
                    focus_px: Some((512, 384)),
                    delta_px: Some((-40, -32)),
                }),
            },
        ),
        ("diag_focus_only", 52, -36, focus_only_hint(512, 384)),
        (
            "diag_bogus_hint",
            28,
            24,
            FrameHints {
                translation: Some(TranslationHint {
                    focus_px: Some((99999, 99999)),
                    delta_px: Some((-17, 93)),
                }),
            },
        ),
    ] {
        let next = crop(
            (200isize - dx as isize) as usize,
            (200isize - dy as isize) as usize,
        );
        let p = next.as_ptr();
        // SAFETY: `next` stays live for `detect_copy_rects_with_hints`.
        let bp = unsafe { BufferPointer::new(&p, byte_len) };
        let crs = detect_copy_rects_with_hints(bp, &f0, meta, None, hints);
        assert_eq!(crs.len(), 1, "{name}: expected 1 CopyRect, got {crs:?}");
        assert_eq!(
            (crs[0].dx(), crs[0].dy()),
            (i64::from(dx), i64::from(dy)),
            "{name}"
        );
        verify_copy_rects_match_pixels(
            &f0,
            &next,
            stride,
            width as u32,
            height as u32,
            &crs,
            false,
        );
    }

    // 2. Disjoint multi-pane: left pane scrolls vertically while right pane
    //    scrolls horizontally, separated by a static divider and top bar.
    let doc_left = make_textured_doc(600, 900, 0xABCD_0001, false);
    let doc_right = make_textured_doc(700, 900, 0xABCD_0002, false);
    let mut prev = vec![0xE0u8; byte_len];
    let mut curr = vec![0xE0u8; byte_len];
    // Top bar [0, 64), left pane [16..480, 64..752), right pane [544..1008, 64..752).
    blit_doc_sub(
        &mut prev,
        stride,
        &doc_left,
        600,
        (16, 64),
        (464, 688),
        (20, 100),
    );
    blit_doc_sub(
        &mut curr,
        stride,
        &doc_left,
        600,
        (16, 64),
        (464, 688),
        (20, 148),
    );
    blit_doc_sub(
        &mut prev,
        stride,
        &doc_right,
        700,
        (544, 64),
        (464, 688),
        (120, 40),
    );
    blit_doc_sub(
        &mut curr,
        stride,
        &doc_right,
        700,
        (544, 64),
        (464, 688),
        (60, 40),
    );

    let p = curr.as_ptr();
    // SAFETY: `curr` stays live for `detect_copy_rects`.
    let bp = unsafe { BufferPointer::new(&p, byte_len) };
    let bands = [RowBand { y0: 64, y1: 752 }];
    let crs = detect_copy_rects(bp, &prev, meta, Some(&bands));
    assert_eq!(
        crs.len(),
        2,
        "expected 2 disjoint CopyRects (V+H), got {crs:?}"
    );
    assert!(
        crs.iter().any(|c| c.dx() == 0 && c.dy() == -48),
        "missing vertical pane in {crs:?}"
    );
    assert!(
        crs.iter().any(|c| c.dx() == 60 && c.dy() == 0),
        "missing horizontal pane in {crs:?}"
    );
    verify_copy_rects_match_pixels(
        &prev,
        &curr,
        stride,
        width as u32,
        height as u32,
        &crs,
        false,
    );

    // 3. Static frame returns empty immediately.
    let p0 = f0.as_ptr();
    // SAFETY: `f0` stays live for `detect_copy_rects`.
    let bp0 = unsafe { BufferPointer::new(&p0, byte_len) };
    assert!(detect_copy_rects(bp0, &f0, meta, None).is_empty());

    // 4. Argb8888 respects alpha channel differences while Xrgb8888 ignores byte 3.
    let argb_doc = make_textured_doc(width + 100, height + 100, 0x5555_AAAA, true);
    let mut prev_a = vec![0u8; byte_len];
    let mut curr_a = vec![0u8; byte_len];
    blit_doc_sub(
        &mut prev_a,
        stride,
        &argb_doc,
        width + 100,
        (0, 0),
        (width, height),
        (0, 0),
    );
    blit_doc_sub(
        &mut curr_a,
        stride,
        &argb_doc,
        width + 100,
        (0, 0),
        (width, height),
        (0, 40),
    );
    let meta_argb = BufferMetadata {
        format: BufferFormat::Argb8888,
        ..meta
    };
    let pa = curr_a.as_ptr();
    // SAFETY: `curr_a` stays live for `detect_copy_rects`.
    let bpa = unsafe { BufferPointer::new(&pa, byte_len) };
    let crs_a = detect_copy_rects(bpa, &prev_a, meta_argb, None);
    assert_eq!(crs_a.len(), 1);
    assert_eq!((crs_a[0].dx(), crs_a[0].dy()), (0, -40));
    verify_copy_rects_match_pixels(
        &prev_a,
        &curr_a,
        stride,
        width as u32,
        height as u32,
        &crs_a,
        true,
    );
}

fn roundtrip_tile_stream(
    st: crate::serialization::framing::StreamingCompressedTiles,
) -> (ValidatedTileStream, usize) {
    use crate::serialization::framing::CompressedTileStream;

    let mut wire = Vec::new();
    st.framed_write(&mut wire).unwrap();
    let wire_len = wire.len();
    let mut rx = None;
    CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
        rx = Some(s);
        Ok(())
    })
    .unwrap();
    (ValidatedTileStream::new(rx.unwrap()).unwrap(), wire_len)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_copy_rects_full_pipeline_last_memory_smooth_hints_and_parallel_blits() {
    with_test_codec(|comp, decomp| {
        let (width, height, pad) = (1024usize, 768usize, 16usize);
        let stride = width * 4 + pad;
        let byte_len = height * stride;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let (doc_w, doc_h) = (width + 400, height + 400);
        let doc = make_textured_doc(doc_w, doc_h, 0x2468_ACE0, false);
        let crop = |ox: usize, oy: usize| -> Vec<u8> {
            let mut out = vec![0u8; byte_len];
            blit_doc_sub(
                &mut out,
                stride,
                &doc,
                doc_w,
                (0, 0),
                (width, height),
                (ox, oy),
            );
            out
        };

        let mut shadow = crate::filtering::ShadowBuffer::new();
        let mut last_crs = LastCopyRects::EMPTY;
        let mut canvas = vec![0u8; byte_len];
        let (mut ox, mut oy) = (200usize, 200usize);
        let f0 = crop(ox, oy);
        let full_wire;
        {
            let p = f0.as_ptr();
            // SAFETY: `f0` stays live for `filter_and_compress_full_streaming`.
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let mut st = None;
            filter_and_compress_full_streaming(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                None,
                comp,
                |s| st = Some(s),
            );
            let (val, len) = roundtrip_tile_stream(st.unwrap());
            full_wire = len;
            assert!(val.copy_rects().is_empty());
            decompress_and_unfilter_streaming(val, decomp, &mut canvas, None).unwrap();
        }
        assert_eq!(canvas, f0);

        // Smooth vertical & horizontal scroll (`LastCopyRects` exact + ±32 px probe),
        // hinted diagonal pan, unhinted frame-2 diagonal inertia, and bogus-hint recovery.
        for &(dx, dy, hint) in &[
            (0i32, -24i32, FrameHints::default()),
            (0, -24, FrameHints::default()),
            (0, -30, FrameHints::default()),
            (0, -18, FrameHints::default()),
            (-24, 0, FrameHints::default()),
            (-24, 0, FrameHints::default()),
            (-16, 0, FrameHints::default()),
            (
                -36,
                -24,
                FrameHints {
                    translation: Some(TranslationHint {
                        focus_px: Some((512, 384)),
                        delta_px: Some((-36, -24)),
                    }),
                },
            ),
            (-36, -24, FrameHints::default()),
            (
                28,
                20,
                FrameHints {
                    translation: Some(TranslationHint {
                        focus_px: Some((99999, 99999)),
                        delta_px: Some((-17, 93)),
                    }),
                },
            ),
        ] {
            ox = (ox as isize - dx as isize) as usize;
            oy = (oy as isize - dy as isize) as usize;
            let next = crop(ox, oy);
            let p = next.as_ptr();
            // SAFETY: `next` stays live for the incremental encode call.
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let mut st = None;
            let diff = filter_and_compress_incremental_streaming_with_hints(
                bp,
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                Some(&mut last_crs),
                hint,
                None,
                comp,
                |s| st = Some(s),
            );
            assert_eq!(diff.copy_rects.len(), 1, "delta=({dx},{dy})");
            assert_eq!(
                (diff.copy_rects[0].dx(), diff.copy_rects[0].dy()),
                (i64::from(dx), i64::from(dy)),
                "delta=({dx},{dy})"
            );
            let (val, wire_len) = roundtrip_tile_stream(st.unwrap());
            assert!(
                wire_len * 2 < full_wire,
                "delta=({dx},{dy}): expected wire reduction ({wire_len} vs {full_wire})"
            );
            apply_copy_rects_in_place_parallel(&mut canvas, stride, val.copy_rects(), decomp);
            decompress_and_unfilter_streaming(val, decomp, &mut canvas, None).unwrap();
            for y in 0..height {
                let off = y * stride;
                assert_eq!(
                    &canvas[off..off + width * 4],
                    &next[off..off + width * 4],
                    "pixel mismatch on delta=({dx},{dy}) row {y}"
                );
            }
        }

        // Parallel diagonal overlap parity across all 4 sign quadrants (> 512 KiB).
        let (pw, ph) = (768usize, 384usize);
        let pstride = pw * 4;
        let init = make_textured_doc(pw, ph, 0xFEED_FACE, false);
        for cr in [
            CopyRect {
                src_x: 48,
                src_y: 28,
                dst_x: 16,
                dst_y: 8,
                w: 688,
                h: 332,
            },
            CopyRect {
                src_x: 16,
                src_y: 28,
                dst_x: 52,
                dst_y: 8,
                w: 688,
                h: 332,
            },
            CopyRect {
                src_x: 48,
                src_y: 8,
                dst_x: 16,
                dst_y: 32,
                w: 688,
                h: 332,
            },
            CopyRect {
                src_x: 16,
                src_y: 8,
                dst_x: 52,
                dst_y: 32,
                w: 688,
                h: 332,
            },
        ] {
            let mut expected = init.clone();
            apply_copy_rect_in_place(&mut expected, pstride, cr);
            let mut got = init.clone();
            apply_copy_rect_in_place_parallel(&mut got, pstride, cr, decomp);
            assert_eq!(got, expected, "parallel diagonal mismatch for {cr:?}");
        }

        // Parallel cross-slot copy parity across Full, Rects, and CopyRects.
        let src = make_textured_doc(pw, ph, 0xCAFE_BABE, false);
        let mut dst_full = vec![0xAAu8; src.len()];
        assert_eq!(
            copy_frame_region_parallel(
                &src,
                &mut dst_full,
                src.len(),
                pstride,
                SlotCopyRegion::Full,
                decomp,
            ),
            src.len()
        );
        assert_eq!(dst_full, src);

        let rects = [
            TileRect {
                x: 0,
                y: 0,
                w: 512,
                h: 256,
            },
            TileRect {
                x: 512,
                y: 128,
                w: 256,
                h: 256,
            },
        ];
        let mut dst_rects = vec![0x55u8; src.len()];
        copy_frame_region_parallel(
            &src,
            &mut dst_rects,
            src.len(),
            pstride,
            SlotCopyRegion::Rects(&rects),
            decomp,
        );
        let mut exp_rects = vec![0x55u8; src.len()];
        for r in rects {
            for ry in 0..r.h as usize {
                let off = (r.y as usize + ry) * pstride + r.x as usize * 4;
                let n = r.w as usize * 4;
                exp_rects[off..off + n].copy_from_slice(&src[off..off + n]);
            }
        }
        assert_eq!(dst_rects, exp_rects);

        let cr = CopyRect {
            src_x: 32,
            src_y: 48,
            dst_x: 0,
            dst_y: 0,
            w: 704,
            h: 320,
        };
        let mut dst_cr = vec![0x77u8; src.len()];
        copy_frame_region_parallel(
            &src,
            &mut dst_cr,
            src.len(),
            pstride,
            SlotCopyRegion::CopyRects(&[cr]),
            decomp,
        );
        let mut exp_cr = vec![0x77u8; src.len()];
        for ry in 0..cr.h as usize {
            let s = (cr.src_y as usize + ry) * pstride + cr.src_x as usize * 4;
            let d = (cr.dst_y as usize + ry) * pstride + cr.dst_x as usize * 4;
            let n = cr.w as usize * 4;
            exp_cr[d..d + n].copy_from_slice(&src[s..s + n]);
        }
        assert_eq!(dst_cr, exp_cr);
    });
}

#[test]
#[cfg_attr(miri, ignore)]
#[should_panic(expected = "apply_copy_rect_in_place vertical bounds exceed buffer")]
fn test_apply_copy_rect_in_place_parallel_stride_overflow_panics() {
    let mut buf = [0u8; 64];
    let mut decomp = ShardingDecompressor::new(std::num::NonZeroUsize::new(1).unwrap()).unwrap();
    let stride = 1usize << (usize::BITS - 1);
    let cr = CopyRect {
        src_x: 0,
        src_y: 0,
        dst_x: 1,
        dst_y: 0,
        w: 1,
        h: 2,
    };
    apply_copy_rect_in_place_parallel(&mut buf, stride, cr, &mut decomp);
}

#[test]
fn test_scroll_probes_and_row_blit_cross_tier_parity() {
    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());

    // 1. `detect_copy_rects_with_tier` parity across all supported tiers for
    //    scrolling (`Xrgb8888`/`Argb8888`, up/down, split-pane) and
    //    non-scrolling (unchanged, alpha-only XRGB, typing, solid fill, tab
    //    switch) frames.
    #[cfg(not(miri))]
    {
        let width = 512usize;
        let height = 400usize;
        let stride = width * 4 + 16;
        let doc = make_textured_doc(width, height + 160, 0x1122_3344, true);
        let mut prev = vec![0u8; height * stride];
        blit_doc_sub(
            &mut prev,
            stride,
            &doc,
            width,
            (0, 0),
            (width, height),
            (0, 0),
        );

        let make_split_scroll = |base: &[u8], dy: i32| -> Vec<u8> {
            let mut curr = base.to_vec();
            let sx = 69usize;
            let sw = 365usize;
            let sy0 = 24usize;
            let sh = 352usize;
            let shift = dy.unsigned_abs() as usize;
            let copy_h = sh - shift;
            if dy < 0 {
                for ry in 0..copy_h {
                    let s = (sy0 + shift + ry) * stride + sx * 4;
                    let d = (sy0 + ry) * stride + sx * 4;
                    curr[d..d + sw * 4].copy_from_slice(&base[s..s + sw * 4]);
                }
                for ry in copy_h..sh {
                    let s = (height + ry - copy_h) * width * 4 + sx * 4;
                    let d = (sy0 + ry) * stride + sx * 4;
                    curr[d..d + sw * 4].copy_from_slice(&doc[s..s + sw * 4]);
                }
            } else {
                for ry in 0..copy_h {
                    let s = (sy0 + ry) * stride + sx * 4;
                    let d = (sy0 + shift + ry) * stride + sx * 4;
                    curr[d..d + sw * 4].copy_from_slice(&base[s..s + sw * 4]);
                }
                for ry in 0..shift {
                    let s = (height + ry) * width * 4 + sx * 4;
                    let d = (sy0 + ry) * stride + sx * 4;
                    curr[d..d + sw * 4].copy_from_slice(&doc[s..s + sw * 4]);
                }
            }
            curr
        };

        let mut curr_up = vec![0u8; height * stride];
        blit_doc_sub(
            &mut curr_up,
            stride,
            &doc,
            width,
            (0, 0),
            (width, height),
            (0, 48),
        );
        let mut curr_down = prev.clone();
        curr_down[52 * stride..height * stride].copy_from_slice(&prev[..(height - 52) * stride]);
        blit_doc_sub(
            &mut curr_down,
            stride,
            &doc,
            width,
            (0, 0),
            (width, 52),
            (0, height),
        );
        let curr_split_up = make_split_scroll(&prev, -37);
        let curr_split_down = make_split_scroll(&prev, 43);

        let mut curr_alpha_only = prev.clone();
        for y in 0..height {
            for x in 0..width {
                curr_alpha_only[y * stride + x * 4 + 3] ^= 0x77;
            }
        }
        let mut curr_typing = prev.clone();
        for y in 100..118 {
            for x in 80..220 {
                curr_typing[y * stride + x * 4] ^= 0x5A;
            }
        }
        let curr_solid = vec![0x42u8; height * stride];
        let curr_tab_switch: Vec<u8> = prev.iter().map(|&b| b.wrapping_add(0x6D) ^ 0x3C).collect();

        for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
            let meta = BufferMetadata {
                width: width as i32,
                height: height as i32,
                stride: stride as i32,
                format,
            };
            let cases: [(&str, &[u8], Option<i32>); 9] = [
                ("full_up", &curr_up, Some(-48)),
                ("full_down", &curr_down, Some(52)),
                ("split_up", &curr_split_up, Some(-37)),
                ("split_down", &curr_split_down, Some(43)),
                ("unchanged", &prev, None),
                ("alpha_only", &curr_alpha_only, None),
                ("typing", &curr_typing, None),
                ("solid", &curr_solid, None),
                ("tab_switch", &curr_tab_switch, None),
            ];
            for (name, curr_bytes, expected_dy) in cases {
                let p = curr_bytes.as_ptr();
                // SAFETY: `curr_bytes` stays live for the detection calls below.
                let bp = unsafe { BufferPointer::new(&p, curr_bytes.len()) };
                let baseline = crate::filtering::scroll::detect_copy_rects_with_tier(
                    bp,
                    &prev,
                    meta,
                    None,
                    FrameHints::default(),
                    tiers[0],
                );
                match expected_dy {
                    Some(dy) => {
                        assert_eq!(
                            baseline.len(),
                            1,
                            "expected 1 CopyRect dy={dy} on {name} ({format:?}), got {baseline:?}"
                        );
                        assert_eq!(
                            baseline[0].dy(),
                            i64::from(dy),
                            "unexpected dy on {name} ({format:?})"
                        );
                    },
                    None => assert!(
                        baseline.is_empty(),
                        "false positive CopyRect on {name} ({format:?}): {baseline:?}"
                    ),
                }
                for &tier in &tiers[1..] {
                    let got = crate::filtering::scroll::detect_copy_rects_with_tier(
                        bp,
                        &prev,
                        meta,
                        None,
                        FrameHints::default(),
                        tier,
                    );
                    assert_eq!(
                        got, baseline,
                        "tier={tier:?} vs {:?} mismatch on {name} ({format:?})",
                        tiers[0]
                    );
                }
            }
        }
    }

    // 2. Direct `copy_rect_rows` temporal vs streaming parity across all
    //    supported tiers, odd widths, aligned/unaligned `rect.x`, padded
    //    strides, and every `dy` overlap/disjoint boundary.
    let rect_xs: &[u32] = if cfg!(miri) {
        &[0, 1, 16]
    } else {
        &[0, 1, 3, 7, 8, 15, 16, 17]
    };
    let widths: Vec<u32> = if cfg!(miri) {
        vec![1, 7, 16, 17, 65]
    } else {
        (1u32..=65).chain([127, 128, 129, 255, 256]).collect()
    };
    let scroll_h = 36u32;
    let dys: &[i32] = if cfg!(miri) {
        &[-1, 1, -18, 25, -35]
    } else {
        &[-1, 1, -7, 7, -12, 12, -15, 15, -18, 18, -25, 25, -35, 35]
    };
    let pads: &[usize] = if cfg!(miri) {
        &[0, 20]
    } else {
        &[0, 4, 20, 64]
    };
    for &stride_pad in pads {
        for &rx in rect_xs {
            for &rw in &widths {
                let frame_w = rx as usize + rw as usize + 3;
                let frame_h = scroll_h as usize + 4;
                let st = frame_w * 4 + stride_pad;
                let base: Vec<u8> = (0..frame_h * st)
                    .map(|i| ((i * 29 + rw as usize * 7 + rx as usize) & 0xFF) as u8)
                    .collect();

                let active_dys: &[i32] = if matches!(
                    rw,
                    1 | 7
                        | 15
                        | 16
                        | 17
                        | 31
                        | 32
                        | 33
                        | 63
                        | 64
                        | 65
                        | 127
                        | 128
                        | 129
                        | 255
                        | 256
                ) {
                    dys
                } else {
                    &[-1, 1, -12, 18, -25, 35]
                };
                for &dy in active_dys {
                    let shift = dy.unsigned_abs();
                    let copy_h = scroll_h - shift;
                    let move_up = dy < 0;
                    let src_y0 = if move_up { 2 + shift } else { 2 };
                    let dst_y0 = if move_up { 2 } else { 2 + shift };
                    let cr = CopyRect {
                        src_x: rx,
                        src_y: src_y0,
                        dst_x: rx,
                        dst_y: dst_y0,
                        w: rw,
                        h: copy_h,
                    };
                    let mut expected = base.clone();
                    apply_copy_rect_in_place(&mut expected, st, cr);
                    let disjoint = shift >= copy_h;
                    for &tier in &tiers {
                        for use_stream in [false, true] {
                            let mut buf = base.clone();
                            // SAFETY: `cr` is strictly in-bounds of `buf`, and `!move_up`
                            // orders overlapping rows away from overwritten sources.
                            unsafe {
                                crate::filtering::scroll::copy_rect_rows(
                                    buf.as_ptr(),
                                    buf.as_mut_ptr(),
                                    st,
                                    rx as usize * 4,
                                    rx as usize * 4,
                                    rw as usize * 4,
                                    src_y0 as usize,
                                    dst_y0 as usize,
                                    copy_h as usize,
                                    !move_up,
                                    disjoint,
                                    tier,
                                    use_stream,
                                );
                            }
                            assert_eq!(
                                buf, expected,
                                "copy_rect_rows mismatch tier={tier:?} stream={use_stream} cr={cr:?} pad={stride_pad}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
#[should_panic(expected = "copy_frame_region copy_rect vertical bounds exceed buffer")]
fn test_copy_frame_region_parallel_copy_rects_stride_overflow_panics() {
    let src = [0u8; 64];
    let mut dst = [0u8; 64];
    let mut decomp = ShardingDecompressor::new(std::num::NonZeroUsize::new(1).unwrap()).unwrap();
    let stride = 1usize << (usize::BITS - 1);
    let cr = CopyRect {
        src_x: 0,
        src_y: 0,
        dst_x: 0,
        dst_y: 0,
        w: 1,
        h: 2,
    };
    copy_frame_region_parallel(
        &src,
        &mut dst,
        src.len(),
        stride,
        SlotCopyRegion::CopyRects(&[cr]),
        &mut decomp,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[should_panic(expected = "copy_frame_region rect vertical bounds exceed buffer")]
fn test_copy_frame_region_parallel_rects_stride_overflow_panics() {
    let src = [0u8; 64];
    let mut dst = [0u8; 64];
    let mut decomp = ShardingDecompressor::new(std::num::NonZeroUsize::new(1).unwrap()).unwrap();
    let stride = 1usize << (usize::BITS - 1);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 1,
        h: 2,
    };
    copy_frame_region_parallel(
        &src,
        &mut dst,
        src.len(),
        stride,
        SlotCopyRegion::Rects(&[rect]),
        &mut decomp,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_scroll_parallel_blit_cross_tier_parity() {
    let tiers = arch::Tier::supported_tiers();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap();

    // Full-width and partial-pane parallel blits (`>= 512 KiB`) across
    // 64B-aligned and unaligned `x`, padded strides (`stride % 64 == 0` and
    // `stride % 64 != 0`), `3840`-wide 4K width, and every overlap/disjoint
    // `dy` regime.
    let geometries: &[(usize, usize, &[(u32, u32, u32, u32)])] = &[
        (
            320,
            1024 * 4,
            &[
                (0, 0, 1024, 320),
                (1, 8, 1007, 300),
                (3, 8, 993, 300),
                (7, 8, 977, 300),
                (8, 8, 960, 300),
                (15, 8, 945, 300),
                (16, 8, 944, 300),
                (17, 8, 943, 300),
            ],
        ),
        (
            320,
            1024 * 4 + 20, // `stride % 64 != 0`
            &[(0, 0, 1024, 320), (17, 12, 929, 296)],
        ),
        (
            160,
            3840 * 4, // 4K width, `2.46 MiB` (`>= 512 KiB`)
            &[(0, 0, 3840, 160), (773, 12, 3051, 140)],
        ),
    ];

    for &(fh, stride, rects) in geometries {
        let base: Vec<u8> = (0..fh * stride)
            .map(|i| ((i * 31 + (i >> 8) * 17) & 0xFF) as u8)
            .collect();
        for &(rx, ry, rw, rh) in rects {
            let h = rh as i32;
            let dys = [
                -1,
                1,
                -(h / 4),
                h / 4,
                -(h / 3),
                h / 3,
                -(h * 2 / 5),
                h * 2 / 5,
                -(h / 2),
                h / 2,
                -(h * 3 / 5),
                h * 3 / 5,
                -(h - 1),
                h - 1,
            ];
            for dy in dys {
                let shift = dy.unsigned_abs();
                let copy_h = rh - shift;
                let (src_y, dst_y) = if dy < 0 {
                    (ry + shift, ry)
                } else {
                    (ry, ry + shift)
                };
                let cr = CopyRect {
                    src_x: rx,
                    src_y,
                    dst_x: rx,
                    dst_y,
                    w: rw,
                    h: copy_h,
                };
                let mut expected = base.clone();
                apply_copy_rect_in_place(&mut expected, stride, cr);
                for &tier in &tiers {
                    for use_stream in [false, true] {
                        let mut got = base.clone();
                        crate::filtering::scroll::apply_copy_rect_in_place_parallel_with(
                            &mut got,
                            stride,
                            cr,
                            &mut decomp,
                            tier,
                            use_stream,
                        );
                        assert_eq!(
                            got, expected,
                            "parallel scroll mismatch tier={tier:?} stream={use_stream} cr={cr:?} stride={stride}"
                        );
                    }
                }
            }
        }
    }
}

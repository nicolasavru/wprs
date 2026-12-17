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

/// Applies a mid-line horizontal text shift (`dx > 0` insert, `dx < 0` delete)
/// on rows `[line_y, line_y + line_h)` over columns `[cursor_x, line_x1)` and
/// paints a distinct newly-typed glyph column at `cursor_x` (on insert) or
/// clears the vacated right column (on delete).
fn apply_midline_shift(
    prev: &[u8],
    stride: usize,
    cursor_x: usize,
    line_x1: usize,
    line_y: usize,
    line_h: usize,
    dx: isize,
    step: usize,
    has_alpha: bool,
) -> Vec<u8> {
    let mut curr = prev.to_vec();
    let shift = dx.unsigned_abs();
    assert!(line_x1 > cursor_x + shift);
    let copy_w = line_x1 - cursor_x - shift;
    let bg = [0x24u8, 0x1F, 0x1D, if has_alpha { 0xF0 } else { 0xFF }];
    let fg = [
        0xE4u8.wrapping_sub((step as u8) * 17),
        0xD0u8.wrapping_add((step as u8) * 9),
        0x90u8,
        if has_alpha { 0xE8 } else { 0xFF },
    ];
    for ry in 0..line_h {
        let row = (line_y + ry) * stride;
        if dx > 0 {
            let src_start = row + cursor_x * 4;
            let dst_start = row + (cursor_x + shift) * 4;
            curr.copy_within(src_start..src_start + copy_w * 4, dst_start);
            for rx in 0..shift {
                let off = row + (cursor_x + rx) * 4;
                let ink = ((rx + ry + step) & 3) == 1 && ry >= 2 && ry + 2 < line_h;
                curr[off..off + 4].copy_from_slice(if ink { &fg } else { &bg });
            }
        } else {
            let src_start = row + (cursor_x + shift) * 4;
            let dst_start = row + cursor_x * 4;
            curr.copy_within(src_start..src_start + copy_w * 4, dst_start);
            for rx in 0..shift {
                let off = row + (line_x1 - shift + rx) * 4;
                curr[off..off + 4].copy_from_slice(&bg);
            }
        }
    }
    curr
}

#[test]
fn test_thin_hshift_intraline_copy_rect_roundtrip_and_false_positives_miri_safe() {
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::Ordering;

    use crate::filtering::phase_a::PhaseAQuadHashes;
    use crate::filtering::phase_a::PhaseASchedule;
    use crate::filtering::phase_a::ScanSubBand;
    use crate::filtering::phase_a::ShadowQuadHashes;
    use crate::filtering::phase_a::SlotDirty;
    use crate::filtering::phase_a::ThinHShiftCollector;
    use crate::filtering::phase_a::WorkBucket;
    use crate::filtering::phase_a::diff_and_update_worker;
    use crate::filtering::tile_cache::SlotScans;
    use crate::filtering::tile_hash;
    use crate::filtering::view::DisjointImageMut;
    use crate::filtering::view::ImagePointer;
    use crate::serialization::framing::MAX_COPY_RECTS;
    use crate::serialization::framing::SUBTILE_W;
    use crate::serialization::framing::TileRect;
    use crate::vec4u8::Vec4u8;

    // Compact odd-tail geometry under Miri (`< 30s` even on `a64` Tree Borrows)
    // exercising padded stride (`stride > w * 4`), 2 horizontal quadrants
    // (`181 = 128 + 53`, covering AVX-512 16-px lanes + 5-px masked tail), both
    // `Xrgb8888` and `Argb8888`, thin partial bands, screened Phase-A worker
    // execution across supported SIMD tiers, and zero false positives on
    // non-shifting line highlights.
    let (w, h, line_y, line_h, cursor_x, line_x1) = if cfg!(miri) {
        (181usize, 6usize, 1usize, 4usize, 12usize, 176usize)
    } else {
        (1024usize, 320usize, 8usize, 18usize, 40usize, 1004usize)
    };
    let stride = w * 4 + 12;
    let stride_px = stride / 4;
    let byte_len = h * stride;

    for format in [BufferFormat::Xrgb8888, BufferFormat::Argb8888] {
        let has_alpha = format == BufferFormat::Argb8888;
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format,
        };
        let doc = make_textured_doc(w, h, 0x2205_0001 ^ u64::from(has_alpha), has_alpha);
        let mut base = vec![0u8; byte_len];
        for y in 0..h {
            base[y * stride..y * stride + w * 4].copy_from_slice(&doc[y * w * 4..(y + 1) * w * 4]);
        }

        // 1. Direct thin partial-damage band detection (insert `+11`, delete `-11`).
        let thin_band = [RowBand {
            y0: line_y as u32,
            y1: (line_y + line_h) as u32,
        }];
        let thin_dxs: &[isize] = if cfg!(miri) {
            if has_alpha { &[-11] } else { &[11] }
        } else {
            &[11, -11]
        };
        for &dx in thin_dxs {
            let next = apply_midline_shift(
                &base, stride, cursor_x, line_x1, line_y, line_h, dx, 0, has_alpha,
            );
            let p = next.as_ptr();
            // SAFETY: `next` stays live for `detect_copy_rects`.
            let bp = unsafe { BufferPointer::new(&p, byte_len) };
            let crs = detect_copy_rects(bp, &base, meta, Some(&thin_band));
            assert_eq!(
                crs.len(),
                1,
                "expected 1 thin CopyRect for dx={dx}, got {crs:?}"
            );
            assert_eq!((crs[0].dx(), crs[0].dy()), (dx as i64, 0));
            assert!(crs[0].w >= 128 && crs[0].h as usize <= 48);
            verify_copy_rects_match_pixels(
                &base, &next, stride, w as u32, h as u32, &crs, has_alpha,
            );
        }

        // 2. Pure-Rust Phase-A screened worker roundtrip across supported SIMD
        //    tiers (Miri-safe: exercises `ThinHShiftCollector`, `BandView`,
        //    `probe_thin_hshift_on_first_mismatch`, `prev_hashes` re-sync,
        //    `apply_copy_rects_in_place`, and zero false positives).
        let n_qx = w.div_ceil(SUBTILE_W);
        let band_h = h.min(crate::serialization::framing::SUBTILE_H);
        let band_bytes = band_h * stride;
        let sub_bands = [ScanSubBand::RowBand2D {
            y0: 0,
            y1: band_h as u32,
            slot_base: 0,
        }];
        let tiers = arch::Tier::supported_tiers();
        let test_tiers = if cfg!(miri) {
            &tiers[tiers.len() - 1..]
        } else {
            tiers.as_slice()
        };
        let key = tile_hash::TileHashKey::from_seed(0x2205_BEEF);
        for &tier in test_tiers {
            let mut shadow = base[..band_bytes].to_vec();
            let mut canvas = base[..band_bytes].to_vec();
            let mut qh = ShadowQuadHashes::default();
            qh.prepare_for(w, band_h, stride, has_alpha, &key);
            {
                let sync = qh.sync_view();
                let bp = BufferPointer::from_slice(&base[..band_bytes]);
                for qx in 0..n_qx {
                    let x0 = qx * SUBTILE_W;
                    let cw = (w - x0).min(SUBTILE_W);
                    let qrect = TileRect {
                        x: x0 as u32,
                        y: 0,
                        w: cw as u32,
                        h: band_h as u32,
                    };
                    let hval = if has_alpha {
                        tile_hash::hash_rect_only_from_ptr::<true>(&key, bp, stride, qrect)
                    } else {
                        tile_hash::hash_rect_only_from_ptr::<false>(&key, bp, stride, qrect)
                    };
                    // SAFETY: Single-threaded test holds exclusive access to `(0, qx)`.
                    unsafe { sync.write_hash(0, qx, hval) };
                }
            }
            qh.mark_all_valid();

            let run_step = |cur: &[u8],
                            shadow: &mut [u8],
                            canvas: &mut [u8],
                            qh: &mut ShadowQuadHashes|
             -> Vec<CopyRect> {
                let dirty_slots: Vec<AtomicU32> = (0..n_qx)
                    .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
                    .collect();
                let slot_scans = SlotScans::new(n_qx, key);
                let collector = ThinHShiftCollector::new(MAX_COPY_RECTS);
                let phase_a_qh = PhaseAQuadHashes {
                    sync: qh.sync_view(),
                    height: band_h,
                    dense_dirty_bands: 0,
                    full_cand_bands: 0,
                    thin_hshift: Some(&collector),
                };
                let bucket = WorkBucket::new(0, sub_bands.len());
                let schedule = PhaseASchedule::single(&bucket, None);
                let data = BufferPointer::from_slice(&cur[..band_bytes]);
                let src_img = ImagePointer::new(data.cast::<Vec4u8>(), w, band_h, stride_px);
                let shadow_rows = DisjointImageMut::from_slice(shadow, stride);
                let mut band_scratch = tile_hash::BandHasherScratch::default();
                // SAFETY: Single-threaded test; `sub_bands` covers `[0, band_h)` in bounds.
                unsafe {
                    diff_and_update_worker(
                        tier,
                        has_alpha,
                        data,
                        src_img,
                        shadow_rows,
                        n_qx,
                        &sub_bands,
                        &dirty_slots,
                        Some(&slot_scans),
                        false,
                        Some(&phase_a_qh),
                        &schedule,
                        0,
                        &mut band_scratch,
                    );
                }
                let crs = collector.into_coalesced();
                if !crs.is_empty() {
                    apply_copy_rects_in_place(canvas, stride, &crs);
                }
                for (qx, slot) in dirty_slots.iter().enumerate() {
                    let st = SlotDirty::decode(slot.load(Ordering::Relaxed));
                    let x0 = qx * SUBTILE_W;
                    let cw = (w - x0).min(SUBTILE_W);
                    let qrect = TileRect {
                        x: x0 as u32,
                        y: 0,
                        w: cw as u32,
                        h: band_h as u32,
                    };
                    let copy_rect = match st {
                        SlotDirty::Clean => None,
                        SlotDirty::Full => Some(qrect),
                        SlotDirty::Cropped {
                            min_x,
                            max_x,
                            min_y,
                            max_y,
                            ..
                        } => Some(SlotDirty::cropped_rect(qrect, min_x, max_x, min_y, max_y)),
                    };
                    if let Some(r) = copy_rect {
                        for ry in r.y as usize..(r.y + r.h) as usize {
                            let off = ry * stride + r.x as usize * 4;
                            let bytes = r.w as usize * 4;
                            canvas[off..off + bytes].copy_from_slice(&shadow[off..off + bytes]);
                        }
                    }
                }
                for y in 0..band_h {
                    for x in 0..w {
                        let off = y * stride + x * 4;
                        if has_alpha {
                            assert_eq!(&shadow[off..off + 4], &cur[off..off + 4]);
                            assert_eq!(&canvas[off..off + 4], &cur[off..off + 4]);
                        } else {
                            assert_eq!(&shadow[off..off + 3], &cur[off..off + 3]);
                            assert_eq!(&canvas[off..off + 3], &cur[off..off + 3]);
                        }
                    }
                }
                crs
            };

            let mut cur = base.clone();
            let steps = if cfg!(miri) && has_alpha { 1 } else { 2 };
            for step in 0..steps {
                cur = apply_midline_shift(
                    &cur,
                    stride,
                    cursor_x + step * 11,
                    line_x1,
                    line_y,
                    line_h,
                    11,
                    step,
                    has_alpha,
                );
                let crs = run_step(&cur, &mut shadow, &mut canvas, &mut qh);
                assert_eq!(
                    crs.len(),
                    1,
                    "tier={tier:?} step={step} ({format:?}): expected 1 CopyRect, got {crs:?}"
                );
                assert_eq!((crs[0].dx(), crs[0].dy()), (11, 0));
            }

            if !cfg!(miri) || !has_alpha {
                let mut highlighted = cur;
                for ry in 0..line_h {
                    let row = (line_y + ry) * stride;
                    for x in cursor_x..line_x1 {
                        let off = row + x * 4;
                        highlighted[off] = highlighted[off].saturating_add(24);
                        highlighted[off + 1] = highlighted[off + 1].saturating_add(18);
                        highlighted[off + 2] = highlighted[off + 2].saturating_add(12);
                    }
                }
                let crs_hl = run_step(&highlighted, &mut shadow, &mut canvas, &mut qh);
                assert!(
                    crs_hl.is_empty(),
                    "tier={tier:?} ({format:?}): false-positive CopyRect on highlight: {crs_hl:?}"
                );
            }
        }

        // 3. Full end-to-end zstd wire roundtrip on native builds (skipped under
        //    Miri because libzstd uses C FFI).
        #[cfg(not(miri))]
        {
            use crate::filtering::ClientTileCache;
            use crate::filtering::ServerTileCache;
            use crate::filtering::ShadowBuffer;
            use crate::filtering::decompress_and_unfilter_streaming_with_stride;
            use crate::filtering::encode::filter_and_compress_incremental_streaming_impl;
            use crate::filtering::filter_and_compress_full_streaming;
            use crate::filtering::padded_shm_stride;
            use crate::serialization::ClientId;
            use crate::serialization::framing::CompressedTile;
            use crate::serialization::framing::CompressedTileStream;
            use crate::serialization::framing::CompressionMode;
            use crate::serialization::framing::TileCacheConfig;
            use crate::serialization::wayland::WlSurfaceId;
            use crate::sharding_compression::ShardingCompressor;

            let mut comp = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
            let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
            let mut shadow = ShadowBuffer::new();
            let mut server_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
            let mut client_cache = ClientTileCache::new();
            let padded = padded_shm_stride(meta) as usize;
            let mut canvas = vec![0u8; h * padded];

            let decode_stream =
                |stream: crate::serialization::framing::StreamingCompressedTiles,
                 decomp: &mut ShardingDecompressor,
                 canvas: &mut [u8],
                 client_cache: &mut ClientTileCache| {
                    let header = stream.header;
                    let tiles: Vec<CompressedTile> = stream.tiles.into_iter().collect();
                    let (tx, rx) = crossbeam_channel::bounded(tiles.len().max(1));
                    for t in tiles {
                        tx.send(Ok(t)).unwrap();
                    }
                    drop(tx);
                    let validated =
                        ValidatedTileStream::new(CompressedTileStream { header, tiles: rx })
                            .unwrap();
                    let crs = validated.copy_rects();
                    if !crs.is_empty() {
                        apply_copy_rects_in_place_parallel(canvas, padded, crs, decomp);
                    }
                    decompress_and_unfilter_streaming_with_stride(
                        validated,
                        decomp,
                        canvas,
                        padded,
                        Some(client_cache),
                    )
                    .unwrap();
                };

            let check_canvas = |expected: &[u8], canvas: &[u8]| {
                for y in 0..h {
                    for x in 0..w {
                        let e = &expected[y * stride + x * 4..y * stride + x * 4 + 4];
                        let g = &canvas[y * padded + x * 4..y * padded + x * 4 + 4];
                        if has_alpha {
                            assert_eq!(g, e, "pixel mismatch at ({x}, {y})");
                        } else {
                            assert_eq!(&g[..3], &e[..3], "rgb mismatch at ({x}, {y})");
                        }
                    }
                }
            };

            let mut stream0 = None;
            filter_and_compress_full_streaming(
                BufferPointer::from_slice(&base),
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow),
                Some(&mut server_cache),
                &mut comp,
                |s| stream0 = Some(s),
            );
            decode_stream(
                stream0.unwrap(),
                &mut decomp,
                &mut canvas,
                &mut client_cache,
            );
            check_canvas(&base, &canvas);

            let mut cur = base.clone();
            for step in 0..2usize {
                let cx = cursor_x + step * 11;
                cur = apply_midline_shift(
                    &cur, stride, cx, line_x1, line_y, line_h, 11, step, has_alpha,
                );
                let mut stream = None;
                let res = filter_and_compress_incremental_streaming_impl(
                    arch::Tier::detect(),
                    BufferPointer::from_slice(&cur),
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    None,
                    FrameHints::default(),
                    Some(&mut server_cache),
                    &mut comp,
                    true,
                    |s| stream = Some(s),
                );
                assert_eq!(
                    res.copy_rects.len(),
                    1,
                    "step {step} ({format:?}): expected 1 intra-line CopyRect, got {:?}",
                    res.copy_rects
                );
                assert_eq!((res.copy_rects[0].dx(), res.copy_rects[0].dy()), (11, 0));
                decode_stream(stream.unwrap(), &mut decomp, &mut canvas, &mut client_cache);
                check_canvas(&cur, &canvas);
            }

            let mut highlighted = cur.clone();
            for ry in 0..line_h {
                let row = (line_y + ry) * stride;
                for x in cursor_x..line_x1 {
                    let off = row + x * 4;
                    highlighted[off] = highlighted[off].saturating_add(24);
                    highlighted[off + 1] = highlighted[off + 1].saturating_add(18);
                    highlighted[off + 2] = highlighted[off + 2].saturating_add(12);
                }
            }
            let mut stream_hl = None;
            let res_hl = filter_and_compress_incremental_streaming_impl(
                arch::Tier::detect(),
                BufferPointer::from_slice(&highlighted),
                ClientId(1),
                WlSurfaceId(1),
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                None,
                FrameHints::default(),
                Some(&mut server_cache),
                &mut comp,
                true,
                |s| stream_hl = Some(s),
            );
            assert!(
                res_hl.copy_rects.is_empty(),
                "false-positive CopyRect on line highlight ({format:?}): {:?}",
                res_hl.copy_rects
            );
            decode_stream(
                stream_hl.unwrap(),
                &mut decomp,
                &mut canvas,
                &mut client_cache,
            );
            check_canvas(&highlighted, &canvas);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_thin_hshift_boundary_coalesce_and_tier0_hit() {
    use crate::filtering::ClientTileCache;
    use crate::filtering::ServerTileCache;
    use crate::filtering::ShadowBuffer;
    use crate::filtering::decompress_and_unfilter_streaming_with_stride;
    use crate::filtering::encode::filter_and_compress_incremental_streaming_impl;
    use crate::filtering::filter_and_compress_full_streaming;
    use crate::filtering::padded_shm_stride;
    use crate::serialization::ClientId;
    use crate::serialization::framing::CompressedTile;
    use crate::serialization::framing::CompressedTileStream;
    use crate::serialization::framing::CompressionMode;
    use crate::serialization::framing::TileCacheConfig;
    use crate::serialization::wayland::WlSurfaceId;
    use crate::sharding_compression::ShardingCompressor;

    let (w, h) = (1536usize, 512usize);
    let stride = w * 4;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let base = make_textured_doc(w, h, 0x2205_9999, false);
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let padded = padded_shm_stride(meta) as usize;

    // Test both:
    // - `line_y = 118, line_h = 22` straddling the `y = 128` RowBand2D seam
    //   (coalesced from 2 band detections into 1 CopyRect), and
    // - `line_y = 330, line_h = 22` covering Tier-0 row `y = 339` (`48 + 3 * 97`).
    for (label, line_y, dx) in [
        ("band_seam_insert", 118usize, 14isize),
        ("tier0_hit_delete", 330, -16),
    ] {
        let mut shadow = ShadowBuffer::new();
        let mut server_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
        let mut client_cache = ClientTileCache::new();
        let mut canvas = vec![0u8; h * padded];

        let mut s0 = None;
        filter_and_compress_full_streaming(
            BufferPointer::from_slice(&base),
            ClientId(1),
            WlSurfaceId(1),
            meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut server_cache),
            &mut comp,
            |s| s0 = Some(s),
        );
        let st0 = s0.unwrap();
        let tiles0: Vec<CompressedTile> = st0.tiles.into_iter().collect();
        let (tx0, rx0) = crossbeam_channel::bounded(tiles0.len().max(1));
        for t in tiles0 {
            tx0.send(Ok(t)).unwrap();
        }
        drop(tx0);
        decompress_and_unfilter_streaming_with_stride(
            ValidatedTileStream::new(CompressedTileStream {
                header: st0.header,
                tiles: rx0,
            })
            .unwrap(),
            &mut decomp,
            &mut canvas,
            padded,
            Some(&mut client_cache),
        )
        .unwrap();

        let next = apply_midline_shift(&base, stride, 160, 1200, line_y, 22, dx, 0, false);
        let mut s1 = None;
        let res = filter_and_compress_incremental_streaming_impl(
            arch::Tier::detect(),
            BufferPointer::from_slice(&next),
            ClientId(1),
            WlSurfaceId(1),
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            None,
            FrameHints::default(),
            Some(&mut server_cache),
            &mut comp,
            true,
            |s| s1 = Some(s),
        );
        assert!(
            !res.copy_rects.is_empty(),
            "{label}: expected CopyRect, got none"
        );
        assert_eq!(res.copy_rects[0].dx(), dx as i64, "{label}");
        assert_eq!(res.copy_rects[0].dy(), 0, "{label}");

        let st1 = s1.unwrap();
        let tiles1: Vec<CompressedTile> = st1.tiles.into_iter().collect();
        let (tx1, rx1) = crossbeam_channel::bounded(tiles1.len().max(1));
        for t in tiles1 {
            tx1.send(Ok(t)).unwrap();
        }
        drop(tx1);
        let validated = ValidatedTileStream::new(CompressedTileStream {
            header: st1.header,
            tiles: rx1,
        })
        .unwrap();
        apply_copy_rects_in_place_parallel(
            &mut canvas,
            padded,
            validated.copy_rects(),
            &mut decomp,
        );
        decompress_and_unfilter_streaming_with_stride(
            validated,
            &mut decomp,
            &mut canvas,
            padded,
            Some(&mut client_cache),
        )
        .unwrap();
        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    &canvas[y * padded + x * 4..y * padded + x * 4 + 3],
                    &next[y * stride + x * 4..y * stride + x * 4 + 3],
                    "{label}: mismatch at ({x}, {y})"
                );
            }
        }
    }
}

/// Deterministic `±1` LSB dither applied to ~30% of RGB channels (leaving alpha
/// exact), breaking 100% of 16-px exact strip hashes while keeping pixels
/// within `±1` LSB of the shifted source.
fn apply_dither_lsb1(buf: &mut [u8], w: usize, h: usize, stride: usize, seed: u64) {
    for y in 0..h {
        let row = y * stride;
        for x in 0..w {
            let mut z = (x as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_add(seed);
            z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let off = row + x * 4;
            for c in 0..3usize {
                let bits = (z >> (c * 8 + 16)) & 0xFF;
                if bits < 77 {
                    let delta: i16 = if (bits & 1) == 0 { 1 } else { -1 };
                    let v = i16::from(buf[off + c]) + delta;
                    buf[off + c] = v.clamp(0, 255) as u8;
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_stage4_narrow_pane_hud_diagonal_and_hybrid_dither() {
    use crate::filtering::scroll::detect_copy_rects_outcome_with_last_hints_and_tier;
    use crate::serialization::framing::TileRect;
    use crate::server::link_estimator::DegradedQuads;

    let tiers = arch::Tier::supported_tiers();
    let tier = *tiers.last().unwrap();

    // 1. Narrow vertical pane (`149x260`, padded stride, `< 256` wide -> rejected
    //    before `MIN_NARROW_COPY_DIM = 128`, detected cleanly now).
    {
        let (w, h, dy) = (149usize, 260usize, 24usize);
        let stride = w * 4 + 12;
        let doc = make_textured_doc(w, h + 40, 0x685A_0001, false);
        let mut prev = vec![0u8; h * stride];
        let mut curr = vec![0u8; h * stride];
        blit_doc_sub(&mut prev, stride, &doc, w, (0, 0), (w, h), (0, 0));
        blit_doc_sub(&mut curr, stride, &doc, w, (0, 0), (w, h), (0, dy));
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let out = detect_copy_rects_outcome_with_last_hints_and_tier(
            BufferPointer::from_slice(&curr),
            &prev,
            meta,
            None,
            None,
            FrameHints::default(),
            false,
            tier,
        );
        assert_eq!(out.copy_rects.len(), 1, "narrow pane: {:?}", out.copy_rects);
        assert_eq!(
            (out.copy_rects[0].dx(), out.copy_rects[0].dy()),
            (0, -(dy as i64))
        );
        assert_eq!(out.dither_tol_mask, 0);
        verify_copy_rects_match_pixels(
            &prev,
            &curr,
            stride,
            w as u32,
            h as u32,
            &out.copy_rects,
            false,
        );
    }

    // 2. Stage-4a translucent HUD scroll (occluding exact Stage-1 strip columns
    //    while leaving >80% of the pane exact) + Hybrid-only `±1` LSB dither
    //    tolerance vs strict Lossless (`allow_dither_tol == false`).
    {
        let (w, h) = (640usize, 480usize);
        let stride = w * 4 + 8;
        let doc = make_textured_doc(w, h + 48, 0x685A_0002, false);
        let mut prev = vec![0u8; h * stride];
        let mut curr = vec![0u8; h * stride];
        blit_doc_sub(&mut prev, stride, &doc, w, (0, 0), (w, h), (0, 0));
        blit_doc_sub(&mut curr, stride, &doc, w, (0, 0), (w, h), (0, 20));
        // Paint a stationary translucent tint directly over the exact Tier-0
        // strip positions (`64..80` and `192..208`) on `curr` so Stage 1 exact
        // strip hashing misses completely, while >85% of pixels remain exact.
        for y in 0..h {
            for sx in [64usize, 192] {
                if sx + 16 <= w {
                    for x in sx..sx + 16 {
                        let o = y * stride + x * 4;
                        curr[o] = ((u16::from(curr[o]) * 3 + 40) / 4) as u8;
                        curr[o + 1] = ((u16::from(curr[o + 1]) * 3 + 40) / 4) as u8;
                        curr[o + 2] = ((u16::from(curr[o + 2]) * 3 + 40) / 4) as u8;
                    }
                }
            }
        }
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let hud_out = detect_copy_rects_outcome_with_last_hints_and_tier(
            BufferPointer::from_slice(&curr),
            &prev,
            meta,
            None,
            None,
            FrameHints::default(),
            false,
            tier,
        );
        assert_eq!(
            hud_out.copy_rects.len(),
            1,
            "HUD scroll: {:?}",
            hud_out.copy_rects
        );
        assert_eq!(
            (hud_out.copy_rects[0].dx(), hud_out.copy_rects[0].dy()),
            (0, -20)
        );
        assert_eq!(hud_out.dither_tol_mask, 0);

        // Now test `±1` LSB dithered scroll: Lossless (`allow_dither_tol=false`)
        // must NOT emit a tolerant CopyRect; Hybrid (`allow_dither_tol=true`)
        // MUST emit one with `dither_tol_mask == 1` and track via `DegradedQuads`.
        let mut dither_curr = vec![0u8; h * stride];
        blit_doc_sub(&mut dither_curr, stride, &doc, w, (0, 0), (w, h), (0, 20));
        apply_dither_lsb1(&mut dither_curr, w, h, stride, 0x685A_D17E);
        let ll_out = detect_copy_rects_outcome_with_last_hints_and_tier(
            BufferPointer::from_slice(&dither_curr),
            &prev,
            meta,
            None,
            None,
            FrameHints::default(),
            false,
            tier,
        );
        assert!(
            ll_out.copy_rects.is_empty() && ll_out.dither_tol_mask == 0,
            "Lossless must never emit tolerant CopyRect: {ll_out:?}"
        );
        let hyb_out = detect_copy_rects_outcome_with_last_hints_and_tier(
            BufferPointer::from_slice(&dither_curr),
            &prev,
            meta,
            None,
            None,
            FrameHints::default(),
            true,
            tier,
        );
        assert_eq!(hyb_out.copy_rects.len(), 1, "Hybrid dither: {hyb_out:?}");
        assert_eq!(
            (hyb_out.copy_rects[0].dx(), hyb_out.copy_rects[0].dy()),
            (0, -20)
        );
        assert_eq!(hyb_out.dither_tol_mask, 1);
    }

    {
        let mut dq = DegradedQuads::default();
        assert!(!dq.has_dither_suppressed());
        dq.mark_dither_suppressed(
            640,
            480,
            TileRect {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
            },
            0,
        );
        assert!(dq.has_dither_suppressed());
        assert!(!dq.is_empty());
        dq.apply_tile_mask(
            640,
            480,
            TileRect {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
            },
            0,
            0,
        );
        assert!(dq.is_empty());
        assert!(!dq.has_dither_suppressed());
    }

    // 3. Stage-4b hint-less 2D diagonal pan (`hints == FrameHints::default()`).
    if !cfg!(miri) {
        let (w, h) = (640usize, 480usize);
        let stride = w * 4 + 16;
        let doc = make_textured_doc(w + 64, h + 64, 0x685A_0003, false);
        let mut prev = vec![0u8; h * stride];
        let mut curr = vec![0u8; h * stride];
        blit_doc_sub(&mut prev, stride, &doc, w + 64, (0, 0), (w, h), (32, 32));
        blit_doc_sub(&mut curr, stride, &doc, w + 64, (0, 0), (w, h), (51, 45));
        let meta = BufferMetadata {
            width: w as i32,
            height: h as i32,
            stride: stride as i32,
            format: BufferFormat::Xrgb8888,
        };
        let out = detect_copy_rects_outcome_with_last_hints_and_tier(
            BufferPointer::from_slice(&curr),
            &prev,
            meta,
            None,
            None,
            FrameHints::default(),
            false,
            tier,
        );
        assert_eq!(
            out.copy_rects.len(),
            1,
            "hint-less 2D pan: {:?}",
            out.copy_rects
        );
        assert_eq!((out.copy_rects[0].dx(), out.copy_rects[0].dy()), (-19, -13));
        assert_eq!(out.dither_tol_mask, 0);
        verify_copy_rects_match_pixels(
            &prev,
            &curr,
            stride,
            w as u32,
            h as u32,
            &out.copy_rects,
            false,
        );

        // 4. Flat-margin dither extension: textured code on left half + flat
        //    dark background on right half, scrolled with `±1` LSB dither; the
        //    tolerant CopyRect must extend across the flat right margin so noise
        //    tiles do not leak.
        let mut margin_doc = vec![0u8; w * (h + 48) * 4];
        for px in margin_doc.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[30, 30, 34, 0xFF]);
        }
        let left_doc = make_textured_doc(w / 2, h + 48, 0x685A_0004, false);
        blit_doc_sub(
            &mut margin_doc,
            w * 4,
            &left_doc,
            w / 2,
            (0, 0),
            (w / 2, h + 48),
            (0, 0),
        );
        let mut mprev = vec![0u8; h * stride];
        let mut mcurr = vec![0u8; h * stride];
        blit_doc_sub(&mut mprev, stride, &margin_doc, w, (0, 0), (w, h), (0, 0));
        blit_doc_sub(&mut mcurr, stride, &margin_doc, w, (0, 0), (w, h), (0, 24));
        apply_dither_lsb1(&mut mcurr, w, h, stride, 0x685A_D17F);
        let mout = detect_copy_rects_outcome_with_last_hints_and_tier(
            BufferPointer::from_slice(&mcurr),
            &mprev,
            meta,
            None,
            None,
            FrameHints::default(),
            true,
            tier,
        );
        assert_eq!(mout.copy_rects.len(), 1, "margin dither: {mout:?}");
        assert_eq!(
            mout.copy_rects[0].w as usize, w,
            "right margin not extended"
        );
        assert_eq!(mout.copy_rects[0].h as usize, h - 24);
        assert_eq!(mout.dither_tol_mask, 1);
    }
}

#[test]
fn test_dither_tol_worker_miri_safe() {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use crate::filtering::phase_a::ScanSubBand;
    use crate::filtering::phase_a::diff_and_update_dither_tol_worker_with;
    use crate::filtering::view::DisjointImageMut;
    use crate::filtering::view::ImagePointer;
    use crate::serialization::framing::TileRect;
    use crate::vec4u8::Vec4u8;

    // 149 px = 1 full 128-px quadrant + 21-px odd tail (exercises AVX-512 16-px
    // + masked tail + padded stride) with RowBand2D (full/partial/outside
    // `tol_rects`) and Strip1D.
    let (w, h) = (149usize, 12usize);
    let stride = w * 4 + 12;
    let stride_px = stride / 4;
    let len = h * stride;
    let tol_rects = [TileRect {
        x: 0,
        y: 0,
        w: 136,
        h: 12,
    }];
    let sub_bands = [
        ScanSubBand::RowBand2D {
            y0: 0,
            y1: 8,
            slot_base: 0,
        },
        ScanSubBand::Strip1D {
            rect: TileRect {
                x: 0,
                y: 8,
                w: w as u32,
                h: 4,
            },
            slot_idx: 2,
        },
    ];
    for has_alpha in [false, true] {
        let mut shadow = vec![0x80u8; len];
        let mut src = shadow.clone();
        // Inside full-covered quad (x=17, y=2): +2 RGB dither -> suppressed.
        let o_sup = 2 * stride + 17 * 4;
        src[o_sup] = 0x82;
        src[o_sup + 1] = 0x7E;
        src[o_sup + 2] = 0x81;
        // Inside partial-covered tail quad (x=130, y=2): +1 RGB + alpha delta.
        let o_alpha = 2 * stride + 130 * 4;
        src[o_alpha] = 0x81;
        src[o_alpha + 3] = 0x81;
        // Outside `tol_rects` in tail quad (x=140, y=5): +1 RGB -> must stay dirty.
        let o_out = 5 * stride + 140 * 4;
        src[o_out] = 0x81;
        // Strip1D (x=10, y=10): -2 RGB -> suppressed.
        let o_strip = 10 * stride + 10 * 4;
        src[o_strip + 1] = 0x7E;

        let bp = BufferPointer::from_slice(&src).cast::<Vec4u8>();
        let src_img = ImagePointer::new(bp, w, h, stride_px);
        let dirty_slots = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
        let suppressed_slots = [
            AtomicBool::new(false),
            AtomicBool::new(false),
            AtomicBool::new(false),
        ];
        let next_idx = AtomicUsize::new(0);
        let sh_rows = DisjointImageMut::from_slice(&mut shadow, stride);
        // SAFETY: `sub_bands` are in-bounds and pairwise disjoint in `shadow`.
        unsafe {
            if has_alpha {
                diff_and_update_dither_tol_worker_with::<true>(
                    src_img,
                    sh_rows,
                    2,
                    &sub_bands,
                    &tol_rects,
                    2,
                    &dirty_slots,
                    &suppressed_slots,
                    None,
                    false,
                    &next_idx,
                );
            } else {
                diff_and_update_dither_tol_worker_with::<false>(
                    src_img,
                    sh_rows,
                    2,
                    &sub_bands,
                    &tol_rects,
                    2,
                    &dirty_slots,
                    &suppressed_slots,
                    None,
                    false,
                    &next_idx,
                );
            }
        }
        // Quad 0: suppressed only, shadow untouched (stays `prev_shifted`).
        assert_eq!(dirty_slots[0].load(Ordering::Relaxed), 0);
        assert!(suppressed_slots[0].load(Ordering::Relaxed));
        assert_eq!(&shadow[o_sup..o_sup + 3], &[0x80, 0x80, 0x80]);
        // Quad 1: outside pixel dirty; alpha pixel suppressed only when `!has_alpha`.
        assert_ne!(dirty_slots[1].load(Ordering::Relaxed), 0);
        assert_eq!(suppressed_slots[1].load(Ordering::Relaxed), !has_alpha);
        assert_eq!(shadow[o_out], 0x81);
        assert_eq!(shadow[o_alpha], if has_alpha { 0x81 } else { 0x80 });
        assert_eq!(shadow[o_alpha + 3], if has_alpha { 0x81 } else { 0x80 });
        // Strip1D: suppressed only, shadow untouched.
        assert_eq!(dirty_slots[2].load(Ordering::Relaxed), 0);
        assert!(suppressed_slots[2].load(Ordering::Relaxed));
        assert_eq!(shadow[o_strip + 1], 0x80);
    }
}

#[test]
fn test_stage4_resync_rect_and_eight_copy_rects_miri_safe() {
    use crate::filtering::phase_a::ShadowQuadHashes;
    use crate::filtering::tile_hash;
    use crate::serialization::framing::MAX_COPY_RECTS;
    use crate::serialization::framing::TileRect;
    use crate::server::link_estimator::DegradedQuads;

    // 1. `ShadowQuadHashes::resync_rect` preserves `band_valid` and sibling
    //    quadrant hashes while updating overlapped quadrants with padded stride
    //    and skipping invalidated bands.
    let (w, h) = (261usize, 12usize);
    let stride = w * 4 + 12;
    let mut shadow: Vec<u8> = (0..h * stride)
        .map(|i| ((i * 37 + (i >> 4) * 19 + 3) & 0xFF) as u8)
        .collect();
    let key = tile_hash::TileHashKey::from_seed(0x685A_BEEF);
    let sentinel = [0xA5u8; 16];
    for has_alpha in [false, true] {
        let mut qh = ShadowQuadHashes::default();
        qh.prepare_for(w, h, stride, has_alpha, &key);
        qh.mark_all_valid();
        {
            let sync = qh.sync_view();
            for qx in 0..3usize {
                // SAFETY: Single-threaded test holds exclusive access to `(0, qx)`.
                unsafe { sync.write_hash(0, qx, sentinel) };
            }
        }
        // Mutate quadrant 0 only and resync a narrow slice overlapping only qx = 0.
        shadow[stride + 12] ^= 0x5A;
        shadow[stride + 15] ^= 0x3C;
        qh.resync_rect(
            &key,
            &shadow,
            TileRect {
                x: 4,
                y: 0,
                w: 60,
                h: h as u32,
            },
        );
        let q0 = TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: h as u32,
        };
        let bp = BufferPointer::from_slice(&shadow);
        let expected_q0 = if has_alpha {
            tile_hash::hash_rect_only_from_ptr::<true>(&key, bp, stride, q0)
        } else {
            tile_hash::hash_rect_only_from_ptr::<false>(&key, bp, stride, q0)
        };
        {
            let sync = qh.sync_view();
            // SAFETY: Single-threaded test holds exclusive access to band 0.
            assert!(unsafe { sync.band_valid(0) });
            // SAFETY: Single-threaded test holds exclusive access to band 0.
            let hashes = unsafe { sync.band_hashes_mut(0) };
            assert_eq!(hashes[0], expected_q0);
            assert_eq!(hashes[1], sentinel);
            assert_eq!(hashes[2], sentinel);
        }
        // Invalidated bands must not be re-hashed or marked valid.
        qh.invalidate_y_range(0, h);
        qh.resync_rect(
            &key,
            &shadow,
            TileRect {
                x: 128,
                y: 0,
                w: 133,
                h: h as u32,
            },
        );
        let sync = qh.sync_view();
        // SAFETY: Single-threaded test holds exclusive access to band 0.
        assert!(!unsafe { sync.band_valid(0) });
        // SAFETY: Single-threaded test holds exclusive access to band 0.
        let hashes = unsafe { sync.band_hashes_mut(0) };
        assert_eq!(hashes[1], sentinel);
        assert_eq!(hashes[2], sentinel);
    }

    // 2. `MAX_COPY_RECTS = 8` disjoint narrow blits replay accurately with padded stride.
    let (cw, ch) = (133usize, 16usize);
    let cstride = cw * 4 + 12;
    let base: Vec<u8> = (0..ch * cstride)
        .map(|i| ((i * 31 + (i >> 3) * 11 + 5) & 0xFF) as u8)
        .collect();
    let rects: Vec<CopyRect> = (0..MAX_COPY_RECTS as u32)
        .map(|i| CopyRect {
            src_x: i * 16 + 1,
            src_y: if (i & 1) == 0 { 4 } else { 0 },
            dst_x: i * 16 + 1,
            dst_y: if (i & 1) == 0 { 0 } else { 4 },
            w: 13,
            h: 10,
        })
        .collect();
    validate_copy_rects(&rects, cw as u32, ch as u32).unwrap();
    let mut got = base.clone();
    apply_copy_rects_in_place(&mut got, cstride, &rects);
    let mut exp = base.clone();
    for &cr in &rects {
        for r in 0..cr.h as usize {
            let s = (cr.src_y as usize + r) * cstride + cr.src_x as usize * 4;
            let d = (cr.dst_y as usize + r) * cstride + cr.dst_x as usize * 4;
            exp[d..d + cr.w as usize * 4].copy_from_slice(&base[s..s + cr.w as usize * 4]);
        }
    }
    assert_eq!(got, exp);

    // 3. `DegradedQuads` dither-suppressed flag tracks and clears with count.
    let mut dq = DegradedQuads::default();
    assert!(!dq.has_dither_suppressed());
    dq.mark_dither_suppressed(
        640,
        480,
        TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        },
        0,
    );
    assert!(dq.has_dither_suppressed());
    dq.apply_tile_mask(
        640,
        480,
        TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        },
        0,
        0,
    );
    assert!(dq.is_empty());
    assert!(!dq.has_dither_suppressed());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_stage4_hybrid_dither_multiframe_no_drift_and_lossless_parity() {
    use crate::filtering::ClientTileCache;
    use crate::filtering::ServerTileCache;
    use crate::filtering::ShadowBuffer;
    use crate::filtering::decompress_and_unfilter_streaming_with_stride;
    use crate::filtering::encode::encode_prepared_frame;
    use crate::filtering::filter_and_compress_full_streaming;
    use crate::filtering::finalize_incremental_frame;
    use crate::filtering::padded_shm_stride;
    use crate::filtering::prepare_shadow_refresh_frame;
    use crate::filtering::snapshot_incremental_frame;
    use crate::filtering::sync_shadow_rects_from_buffer;
    use crate::serialization::ClientId;
    use crate::serialization::framing::CompressedTile;
    use crate::serialization::framing::CompressedTileStream;
    use crate::serialization::framing::CompressionMode;
    use crate::serialization::framing::JpegSubsamp;
    use crate::serialization::framing::TileCacheConfig;
    use crate::serialization::wayland::WlSurfaceId;
    use crate::server::link_estimator::DegradedQuads;
    use crate::sharding_compression::ShardingCompressor;

    let (w, h) = (768usize, 512usize);
    let stride = w * 4;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let padded = padded_shm_stride(meta) as usize;
    let doc = make_textured_doc(w, h + 256, 0x685A_7777, false);
    let make_frame = |step: usize| -> Vec<u8> {
        let mut f = vec![0u8; h * stride];
        blit_doc_sub(&mut f, stride, &doc, w, (0, 0), (w, h), (0, step * 24));
        if step > 0 {
            apply_dither_lsb1(&mut f, w, h, stride, 0x685A_1000 + step as u64);
        }
        f
    };

    let frames: Vec<Vec<u8>> = (0..=5usize).map(make_frame).collect();
    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // 1. Hybrid mode: 5 consecutive dithered scroll frames must emit tolerant
    //    CopyRects, keep `shadow == canvas` bit-identical, bound error to `<= 2`
    //    LSB across all 5 frames (zero multi-frame drift), and settle exact
    //    pixels via `sync_shadow_rects_from_buffer` + `prepare_shadow_refresh_frame`.
    let hybrid_mode = CompressionMode::Hybrid {
        quality: 90,
        subsamp: JpegSubsamp::Sub444,
    };
    let mut shadow = ShadowBuffer::new();
    let mut last_cr = LastCopyRects::EMPTY;
    let mut server_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
    let mut client_cache = ClientTileCache::new();
    let mut canvas = vec![0u8; h * padded];
    let mut degraded = DegradedQuads::default();

    let decode_into = |header: crate::serialization::framing::RawBufferHeader,
                       tiles: Vec<CompressedTile>,
                       decomp: &mut ShardingDecompressor,
                       canvas: &mut [u8],
                       client_cache: &mut ClientTileCache| {
        let (tx, rx) = crossbeam_channel::bounded(tiles.len().max(1));
        for t in tiles {
            tx.send(Ok(t)).unwrap();
        }
        drop(tx);
        let validated =
            ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
        let crs = validated.copy_rects();
        if !crs.is_empty() {
            apply_copy_rects_in_place_parallel(canvas, padded, crs, decomp);
        }
        decompress_and_unfilter_streaming_with_stride(
            validated,
            decomp,
            canvas,
            padded,
            Some(client_cache),
        )
        .unwrap();
    };

    let mut s0 = None;
    filter_and_compress_full_streaming(
        BufferPointer::from_slice(&frames[0]),
        ClientId(1),
        WlSurfaceId(1),
        meta,
        CompressionMode::Lossless,
        Some(&mut shadow),
        Some(&mut server_cache),
        &mut comp,
        |s| s0 = Some(s),
    );
    let st0 = s0.unwrap();
    let tiles0: Vec<CompressedTile> = st0.tiles.into_iter().collect();
    decode_into(
        st0.header,
        tiles0,
        &mut decomp,
        &mut canvas,
        &mut client_cache,
    );

    for (step, frame) in frames.iter().enumerate().skip(1) {
        let snap = match snapshot_incremental_frame(
            BufferPointer::from_slice(frame),
            meta,
            hybrid_mode,
            None,
            &mut shadow,
            Some(&mut last_cr),
            FrameHints::default(),
            Some(&server_cache),
            &mut comp,
        ) {
            crate::filtering::IncrementalSnapshotOutcome::Changed(s) => s,
            crate::filtering::IncrementalSnapshotOutcome::Unchanged => {
                panic!("step {step}: expected Changed")
            },
        };
        let (header, mut prepared) = finalize_incremental_frame(
            snap,
            ClientId(1),
            WlSurfaceId(1),
            &mut shadow,
            Some(&mut server_cache),
        );
        assert_eq!(
            header.copy_rects.len(),
            1,
            "step {step}: expected tolerant CopyRect"
        );
        assert_eq!(
            (header.copy_rects[0].dx(), header.copy_rects[0].dy()),
            (0, -24)
        );
        let suppressed = prepared.take_dither_suppressed_rects();
        assert!(
            !suppressed.is_empty(),
            "step {step}: expected dither_suppressed_rects"
        );
        degraded.apply_copy_rects(w as u32, h as u32, &header.copy_rects);
        for r in suppressed {
            degraded.mark_dither_suppressed(w as u32, h as u32, r, 0);
        }

        let (tx, rx) = crossbeam_channel::bounded(prepared.tile_count().max(1));
        encode_prepared_frame(
            prepared,
            &mut shadow,
            Some(&mut server_cache),
            &mut comp,
            tx,
        );
        let tiles: Vec<CompressedTile> = rx.into_iter().collect();
        decode_into(header, tiles, &mut decomp, &mut canvas, &mut client_cache);

        // Verify strict `shadow == canvas` alignment across the entire
        // lossless-origin dither-suppressed region `[0, h - step * 24)`, and
        // bounded `<= 2` LSB error vs exact source `frame` across `[0, h - 24)`
        // (zero multi-frame drift across 5 consecutive dithered scroll steps).
        let sh_raw = shadow.raw_pixels();
        let lossless_origin_y1 = h.saturating_sub(step * 24);
        for y in 0..h - 24 {
            for x in 0..w {
                let s_off = y * stride + x * 4;
                let c_off = y * padded + x * 4;
                if y < lossless_origin_y1 {
                    assert_eq!(
                        &canvas[c_off..c_off + 3],
                        &sh_raw[s_off..s_off + 3],
                        "step {step}: client diverged from shadow at ({x}, {y})"
                    );
                }
                for ch in 0..3 {
                    assert!(
                        sh_raw[s_off + ch].abs_diff(frame[s_off + ch]) <= 2,
                        "step {step}: dither drift > 2 LSB at ({x}, {y}) ch={ch}: sh={} cur={}",
                        sh_raw[s_off + ch],
                        frame[s_off + ch]
                    );
                }
            }
        }
    }

    // Idle settle from live committed buffer `frames[5]` must restore exact pixels!
    assert!(degraded.has_dither_suppressed());
    let refresh_rects = degraded.collect_refresh_rects(w as u32, h as u32);
    assert!(!refresh_rects.is_empty());
    sync_shadow_rects_from_buffer(
        &mut shadow,
        meta,
        BufferPointer::from_slice(&frames[5]),
        &refresh_rects,
        &mut comp,
    );
    let (r_hdr, r_prep) = prepare_shadow_refresh_frame(
        &mut shadow,
        ClientId(1),
        WlSurfaceId(1),
        meta,
        CompressionMode::Lossless,
        refresh_rects,
        Some(&mut server_cache),
        &mut comp,
    );
    let (tx, rx) = crossbeam_channel::bounded(r_prep.tile_count().max(1));
    encode_prepared_frame(r_prep, &mut shadow, Some(&mut server_cache), &mut comp, tx);
    let r_tiles: Vec<CompressedTile> = rx.into_iter().collect();
    decode_into(r_hdr, r_tiles, &mut decomp, &mut canvas, &mut client_cache);
    for y in 0..h - 24 {
        for x in 0..w {
            let s_off = y * stride + x * 4;
            let c_off = y * padded + x * 4;
            assert_eq!(
                &canvas[c_off..c_off + 3],
                &frames[5][s_off..s_off + 3],
                "idle settle failed to restore exact pixel at ({x}, {y})"
            );
        }
    }

    // 2. Lossless mode on the exact same dithered frame MUST stay 100% bit-exact
    //    (`0` dither_suppressed_rects, `0` pixel diffs).
    let mut ll_shadow = ShadowBuffer::new();
    let mut ll_server_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
    let mut ll_client_cache = ClientTileCache::new();
    let mut ll_canvas = vec![0u8; h * padded];
    let mut ls0 = None;
    filter_and_compress_full_streaming(
        BufferPointer::from_slice(&frames[0]),
        ClientId(1),
        WlSurfaceId(1),
        meta,
        CompressionMode::Lossless,
        Some(&mut ll_shadow),
        Some(&mut ll_server_cache),
        &mut comp,
        |s| ls0 = Some(s),
    );
    let lst0 = ls0.unwrap();
    let ltiles0: Vec<CompressedTile> = lst0.tiles.into_iter().collect();
    decode_into(
        lst0.header,
        ltiles0,
        &mut decomp,
        &mut ll_canvas,
        &mut ll_client_cache,
    );

    let lsnap = match snapshot_incremental_frame(
        BufferPointer::from_slice(&frames[1]),
        meta,
        CompressionMode::Lossless,
        None,
        &mut ll_shadow,
        None,
        FrameHints::default(),
        Some(&ll_server_cache),
        &mut comp,
    ) {
        crate::filtering::IncrementalSnapshotOutcome::Changed(s) => s,
        crate::filtering::IncrementalSnapshotOutcome::Unchanged => panic!("expected Changed"),
    };
    let (lhdr, mut lprep) = finalize_incremental_frame(
        lsnap,
        ClientId(1),
        WlSurfaceId(1),
        &mut ll_shadow,
        Some(&mut ll_server_cache),
    );
    assert!(lprep.take_dither_suppressed_rects().is_empty());
    let (ltx, lrx) = crossbeam_channel::bounded(lprep.tile_count().max(1));
    encode_prepared_frame(
        lprep,
        &mut ll_shadow,
        Some(&mut ll_server_cache),
        &mut comp,
        ltx,
    );
    let ltiles: Vec<CompressedTile> = lrx.into_iter().collect();
    decode_into(
        lhdr,
        ltiles,
        &mut decomp,
        &mut ll_canvas,
        &mut ll_client_cache,
    );
    for y in 0..h {
        for x in 0..w {
            let s_off = y * stride + x * 4;
            let c_off = y * padded + x * 4;
            assert_eq!(
                &ll_canvas[c_off..c_off + 3],
                &frames[1][s_off..s_off + 3],
                "Lossless mode drifted at ({x}, {y})"
            );
        }
    }
}

/// Verifies bit-exact parity of Stage-4 SIMD helpers (`sad_slice_u8`,
/// `sad_16x16_u8`, `downsample_curr_8x`, `downsample_prev_8x_strided`) and the
/// split border+center halo assembly against scalar reference formulas.
#[test]
fn test_stage4_simd_downsample_and_sad_parity_miri_safe() {
    use crate::filtering::scroll::FrameView;
    use crate::filtering::scroll::downsample_curr_8x;
    use crate::filtering::scroll::downsample_prev_8x_strided;
    use crate::filtering::scroll::sad_16x16_u8;
    use crate::filtering::scroll::sad_slice_u8;
    use crate::filtering::view::ImagePointer;

    let w = if cfg!(miri) { 64usize } else { 384usize };
    let h = if cfg!(miri) { 48usize } else { 384usize };
    let stride_px = w + 5;
    let stride = stride_px * 4;
    let mut prev = vec![0u8; h * stride];
    let mut curr = vec![0u8; h * stride];
    for y in 0..h {
        for x in 0..w {
            let off = y * stride + x * 4;
            let z = (x * 37 + y * 91 + 17) as u8;
            prev[off] = z;
            prev[off + 1] = z.wrapping_mul(3).wrapping_add((x ^ y) as u8);
            prev[off + 2] = z ^ 0x5A;
            prev[off + 3] = 0xFF;
            curr[off] = z ^ 0x11;
            curr[off + 1] = prev[off + 1].wrapping_add(((x + 3 * y) & 0x3F) as u8);
            curr[off + 2] = z ^ 0xA5;
            curr[off + 3] = 0xFF;
        }
    }
    let bp = BufferPointer::from_slice(&curr);
    let curr_img = ImagePointer::new(bp.cast::<Vec4u8>(), w, h, stride_px);
    let prev_px: &[Vec4u8] = bytemuck::cast_slice(&prev);
    let view = FrameView::new(curr_img, prev_px, false);

    // 1. `sad_slice_u8` across lengths covering SIMD chunks and scalar tails.
    for len in [0usize, 1, 7, 15, 16, 17, 31, 48, 64, 256] {
        let a: Vec<u8> = (0..len).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();
        let b: Vec<u8> = (0..len).map(|i| ((i * 53 + 19) & 0xFF) as u8).collect();
        let expected: u32 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| u32::from(x.abs_diff(y)))
            .sum();
        assert_eq!(sad_slice_u8(&a, &b), expected, "sad_slice_u8 len={len}");
    }

    // 2. `downsample_curr_8x` and `downsample_prev_8x_strided` exact parity
    //    across multiple widths (testing 4-cell AVX2 loops + scalar tail).
    let ds_cases: &[(usize, usize, usize, usize)] = if cfg!(miri) {
        &[(1, 1, 3, 5), (5, 3, 7, 5)]
    } else {
        &[(1, 1, 3, 5), (7, 5, 11, 7), (16, 16, 16, 16)]
    };
    for &(gw, gh, x0, y0) in ds_cases {
        if x0 + gw * 8 > w || y0 + gh * 8 > h {
            continue;
        }
        let mut got_c = vec![0u8; gw * gh];
        let (min_v, max_v) = downsample_curr_8x(view, x0, y0, gw, gh, &mut got_c);
        let mut exp_c = vec![0u8; gw * gh];
        let (mut emin, mut emax) = (255u8, 0u8);
        for cy in 0..gh {
            for cx in 0..gw {
                let mut sum = 0u32;
                for dy in 0..8 {
                    for dx in 0..8 {
                        let off = (y0 + cy * 8 + dy) * stride + (x0 + cx * 8 + dx) * 4;
                        sum += u32::from(curr[off + 1]);
                    }
                }
                let v = ((sum + 32) >> 6) as u8;
                exp_c[cy * gw + cx] = v;
                emin = emin.min(v);
                emax = emax.max(v);
            }
        }
        assert_eq!(got_c, exp_c, "downsample_curr_8x gw={gw} gh={gh}");
        assert_eq!((min_v, max_v), (emin, emax));

        let out_stride = gw + 3;
        let mut got_p = vec![0xEEu8; gh * out_stride];
        downsample_prev_8x_strided(view, x0, y0, gw, gh, &mut got_p, out_stride);
        for cy in 0..gh {
            for cx in 0..gw {
                let mut sum = 0u32;
                for dy in 0..8 {
                    for dx in 0..8 {
                        let off = (y0 + cy * 8 + dy) * stride + (x0 + cx * 8 + dx) * 4;
                        sum += u32::from(prev[off + 1]);
                    }
                }
                let expected = ((sum + 32) >> 6) as u8;
                assert_eq!(
                    got_p[cy * out_stride + cx],
                    expected,
                    "downsample_prev_8x_strided gw={gw} gh={gh} ({cx},{cy})"
                );
            }
        }
    }

    // 3. `sad_16x16_u8` exact parity on strided halo.
    let mut cblk = [0u8; 256];
    let halo_w = 24usize;
    let mut halo = vec![0u8; halo_w * halo_w];
    for (i, b) in cblk.iter_mut().enumerate() {
        *b = ((i * 41 + 7) & 0xFF) as u8;
    }
    for (i, b) in halo.iter_mut().enumerate() {
        *b = ((i * 73 + 13) & 0xFF) as u8;
    }
    for py in [0usize, 3, halo_w - 16] {
        for px in [0usize, 5, halo_w - 16] {
            let mut expected = 0u32;
            for y in 0..16 {
                for x in 0..16 {
                    expected +=
                        u32::from(cblk[y * 16 + x].abs_diff(halo[(py + y) * halo_w + px + x]));
                }
            }
            assert_eq!(sad_16x16_u8(&cblk, &halo, halo_w, px, py), expected);
        }
    }
}

/// Verifies bit-exact parity of fused diagonal `CopyRect` + Phase A
/// (`build_diag_fused_plan` + `diff_and_update_diag_scroll_worker`) against
/// unfused `apply_copy_rect_in_place` + `diff_and_update_worker` across all 4
/// diagonal quadrants, `has_alpha` modes, single/multi-group seams, and
/// non-scroll sub-bands (Miri-safe).
#[test]
fn test_fused_diag_copy_rect_phase_a_parity_miri_safe() {
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::AtomicUsize;

    use crate::filtering::phase_a::PhaseASchedule;
    use crate::filtering::phase_a::ScanSubBand;
    use crate::filtering::phase_a::SlotDirty;
    use crate::filtering::phase_a::WorkBucket;
    use crate::filtering::phase_a::build_diag_fused_plan;
    use crate::filtering::phase_a::diff_and_update_diag_scroll_worker;
    use crate::filtering::phase_a::diff_and_update_worker;
    use crate::filtering::scroll::MAX_DIAG_SEAM_BYTES;
    use crate::filtering::tile_cache::SlotScans;
    use crate::filtering::tile_hash;
    use crate::filtering::view::DisjointImageMut;
    use crate::filtering::view::ImagePointer;
    use crate::filtering::view::SyncConstBuf;
    use crate::serialization::framing::SUBTILE_H;
    use crate::serialization::framing::SUBTILE_W;

    let w = if cfg!(miri) { 140usize } else { 300usize };
    let band_h = if cfg!(miri) { 8usize } else { SUBTILE_H };
    let n_bands = 3usize;
    let h = band_h * n_bands - if cfg!(miri) { 2 } else { 4 };
    let stride_px = w + 3;
    let stride = stride_px * 4;
    let n_qx = w.div_ceil(SUBTILE_W);
    let mut sub_bands = Vec::with_capacity(n_bands);
    for b in 0..n_bands {
        let y0 = b * band_h;
        let y1 = ((b + 1) * band_h).min(h);
        sub_bands.push(ScanSubBand::RowBand2D {
            y0: y0 as u32,
            y1: y1 as u32,
            slot_base: b * n_qx,
        });
    }
    let total_slots = n_bands * n_qx;
    let key = tile_hash::TileHashKey::from_seed(0xD1A6_F05E_1234_5678);
    let tiers = arch::Tier::supported_tiers();
    let test_tiers = if cfg!(miri) {
        &tiers[tiers.len() - 1..]
    } else {
        tiers.as_slice()
    };

    let cases: &[(i32, i32, usize)] = if cfg!(miri_tree_borrows) {
        &[(-12, -4, 4), (10, 4, 4)]
    } else if cfg!(miri) {
        &[(-12, -4, 4), (10, 4, 4), (-8, 3, 1)]
    } else {
        &[
            (-32, -20, 16),
            (24, -20, 16),
            (-28, 22, 16),
            (16, 150, 16),
            (-12, -20, 1),
        ]
    };

    for &has_alpha in &[false, true] {
        let base = make_textured_doc(stride_px, h, 0xCAFE_1122, has_alpha);
        for &(dx, dy, n_threads) in cases {
            let abs_dx = dx.unsigned_abs() as usize;
            let abs_dy = dy.unsigned_abs() as usize;
            let cw = w - abs_dx - 8;
            let ch = h - abs_dy - 4;
            let (src_x, dst_x) = if dx < 0 {
                (abs_dx + 4, 4)
            } else {
                (4, abs_dx + 4)
            };
            let (src_y, dst_y) = if dy < 0 {
                (abs_dy + 2, 2)
            } else {
                (2, abs_dy + 2)
            };
            let sr = CopyRect {
                src_x: src_x as u32,
                src_y: src_y as u32,
                dst_x: dst_x as u32,
                dst_y: dst_y as u32,
                w: cw as u32,
                h: ch as u32,
            };

            let mut curr = base.clone();
            apply_copy_rect_in_place(&mut curr, stride, sr);
            // Add both exposed-strip edits and small interior cropped edits.
            for y in 0..h {
                for x in 0..4 {
                    let o = y * stride + x * 4;
                    curr[o] ^= 0x33;
                }
            }
            curr[(h / 2) * stride + (w / 2) * 4 + 1] ^= 0x77;

            let (sb_start, sb_end, groups, total_seam_bytes) =
                build_diag_fused_plan(&sub_bands, sr, n_threads, MAX_DIAG_SEAM_BYTES)
                    .expect("expected valid fused_diag plan");
            if n_threads == 1 {
                assert_eq!(groups.len(), 1);
                assert_eq!(total_seam_bytes, 0);
            }

            let bp = BufferPointer::from_slice(&curr);
            let src_img = ImagePointer::new(bp.cast::<Vec4u8>(), w, h, stride_px);

            for &tier in test_tiers {
                // Reference: unfused apply_copy_rect_in_place + diff_and_update_worker.
                let mut ref_shadow = base.clone();
                apply_copy_rect_in_place(&mut ref_shadow, stride, sr);
                let ref_slots: Vec<AtomicU32> = (0..total_slots)
                    .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
                    .collect();
                let ref_scans = SlotScans::new(total_slots, key);
                let bucket = WorkBucket::new(0, sub_bands.len());
                let schedule = PhaseASchedule::single(&bucket, None);
                let mut ref_scratch = tile_hash::BandHasherScratch::default();
                let ref_rows = DisjointImageMut::from_slice(&mut ref_shadow, stride);
                // SAFETY: Single-threaded test owns `ref_shadow` and `ref_scans`.
                unsafe {
                    diff_and_update_worker(
                        tier,
                        has_alpha,
                        bp,
                        src_img,
                        ref_rows,
                        n_qx,
                        &sub_bands,
                        &ref_slots,
                        Some(&ref_scans),
                        true,
                        None,
                        &schedule,
                        0,
                        &mut ref_scratch,
                    );
                }

                // Fused diagonal CopyRect + Phase A.
                let mut got_shadow = base.clone();
                let mut seam_buf = vec![0u8; total_seam_bytes];
                let src_x_b = sr.src_x as usize * 4;
                let row_b = sr.w as usize * 4;
                for grp in &groups {
                    for k in 0..grp.seam_rows {
                        let s = (grp.seam_src_y0 + k) * stride + src_x_b;
                        let d = grp.seam_byte_off + k * row_b;
                        seam_buf[d..d + row_b].copy_from_slice(&got_shadow[s..s + row_b]);
                    }
                }
                let got_slots: Vec<AtomicU32> = (0..total_slots)
                    .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
                    .collect();
                let got_scans = SlotScans::new(total_slots, key);
                let next_task = AtomicUsize::new(0);
                let mut got_scratch = tile_hash::BandHasherScratch::default();
                let got_rows = DisjointImageMut::from_slice(&mut got_shadow, stride);
                // SAFETY: Single-threaded test owns `got_shadow`, `got_scans`, and `seam_buf`.
                unsafe {
                    diff_and_update_diag_scroll_worker(
                        tier,
                        has_alpha,
                        bp,
                        src_img,
                        got_rows,
                        SyncConstBuf::from_slice(&seam_buf),
                        n_qx,
                        &sub_bands,
                        sb_start,
                        sb_end,
                        &groups,
                        sr,
                        &got_slots,
                        Some(&got_scans),
                        true,
                        None,
                        0,
                        &next_task,
                        &mut got_scratch,
                    );
                }

                assert_eq!(
                    got_shadow, ref_shadow,
                    "shadow mismatch dx={dx} dy={dy} nt={n_threads} alpha={has_alpha} tier={tier:?}"
                );
                for s in 0..total_slots {
                    let g = SlotDirty::decode(got_slots[s].load(Ordering::Relaxed));
                    let r = SlotDirty::decode(ref_slots[s].load(Ordering::Relaxed));
                    assert_eq!(
                        g, r,
                        "dirty slot {s} mismatch dx={dx} dy={dy} nt={n_threads} alpha={has_alpha}"
                    );
                    if matches!(
                        r,
                        SlotDirty::Full
                            | SlotDirty::Cropped {
                                has_quad_hash: true,
                                ..
                            }
                    ) {
                        // SAFETY: Single-threaded test finalized both scan tables.
                        let (gs, rs) = unsafe { (got_scans.read(s), ref_scans.read(s)) };
                        assert_eq!(
                            gs, rs,
                            "scan {s} mismatch dx={dx} dy={dy} nt={n_threads} alpha={has_alpha}"
                        );
                    }
                }
            }
        }
    }
}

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
use crate::buffer_pointer::BufferPointer;
use crate::filtering::ScalarKernel;
use crate::filtering::arch::Tier;

fn encode_decode_palette_case(
    tier: Tier,
    colors: &[Vec4u8],
    has_alpha: bool,
    tw: usize,
    th: usize,
    stride_px: usize,
) {
    let mut frame = vec![Vec4u8(0xAA, 0xBB, 0xCC, 0xDD); stride_px * (th + 2)];
    let x0 = 2usize;
    let y0 = 1usize;
    for ry in 0..th {
        for rx in 0..tw {
            let c = colors[(ry * tw + rx) % colors.len()];
            frame[(y0 + ry) * stride_px + x0 + rx] = c;
        }
    }
    let rect = TileRect {
        x: x0 as u32,
        y: y0 as u32,
        w: tw as u32,
        h: th as u32,
    };
    let ptr = frame.as_ptr();
    // SAFETY: `frame` outlives `bp` for the duration of this test helper.
    let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
    let img = ImagePointer::new(bp, stride_px, th + 2, stride_px);
    let mut scratch = PaletteScratch::new();
    let res = if has_alpha {
        scratch.try_encode_2d::<true>(img, rect)
    } else {
        scratch.try_encode_2d::<false>(img, rect)
    };
    let n_colors = res.unwrap();
    assert_eq!(n_colors, colors.len());
    scratch.pack_indices_range(tier, 0, tw * th, n_colors);

    let packed = scratch.packed_indices(0, tw * th, n_colors);
    if n_colors == 1 {
        assert!(packed.is_empty());
        return;
    }
    assert_eq!(packed.len(), packed_palette_indices_len(tw * th, n_colors));

    let pal_has_alpha = has_alpha
        && scratch.palette[..n_colors]
            .iter()
            .any(|&c| (c >> 24) != 0xFF);
    let mut pal_bytes = Vec::new();
    for &c in &scratch.palette[..n_colors] {
        let b = c.to_le_bytes();
        pal_bytes.extend_from_slice(if pal_has_alpha { &b[..] } else { &b[..3] });
    }
    let (lut, dec_n) =
        prepare_palette_lut(ScalarKernel, pal_has_alpha, &pal_bytes, packed, tw * th).unwrap();
    assert_eq!(dec_n, n_colors);

    let mut idx_pos = 0;
    let mut out_row = vec![std::mem::MaybeUninit::uninit(); tw];
    for ry in 0..th {
        decode_palette_row(&lut, dec_n, packed, &mut idx_pos, &mut out_row);
        for (rx, slot) in out_row.iter().enumerate() {
            let mut exp = frame[(y0 + ry) * stride_px + x0 + rx];
            if !has_alpha {
                exp.3 = 0xFF;
            }
            // SAFETY: `decode_palette_row` initialized all `tw` pixels in `out_row`.
            assert_eq!(unsafe { slot.assume_init() }, exp);
        }
    }
}

#[test]
fn test_palette_1_2_4_8_bpp_and_overflow_bailout() {
    // Test exact boundary color counts: 1, 2 (1bpp), 3, 4 (2bpp), 5, 15, 16 (4bpp),
    // 17, 128, 255, 256 (8bpp), with odd and SIMD-crossing dimensions across all
    // supported tiers.
    let counts: &[usize] = if cfg!(miri) {
        &[1, 2, 3, 4, 5, 16, 17, 256]
    } else {
        &[1, 2, 3, 4, 5, 15, 16, 17, 128, 255, 256]
    };
    for tier in Tier::supported_tiers() {
        for &n in counts {
            let colors: Vec<Vec4u8> = (0..n)
                .map(|i| Vec4u8(i as u8, (i * 3) as u8, (i * 7) as u8, 0xFF))
                .collect();
            encode_decode_palette_case(tier, &colors, false, 19, 17, 24);
            encode_decode_palette_case(tier, &colors, true, 19, 17, 24);
            if !cfg!(miri) {
                encode_decode_palette_case(tier, &colors, false, 65, 5, 72);
            }
        }

        // Translucent palette entries (same RGB, different alpha).
        let trans_colors = vec![
            Vec4u8(10, 20, 30, 0x10),
            Vec4u8(10, 20, 30, 0x80),
            Vec4u8(10, 20, 30, 0xFF),
        ];
        encode_decode_palette_case(tier, &trans_colors, true, 7, 5, 12);
    }

    // 257 unique colors must return Err(overflow_ry) (early bailout).
    let pixels: Vec<Vec4u8> = (0..257u32)
        .map(|i| Vec4u8((i & 0xFF) as u8, (i >> 8) as u8, 0, 0xFF))
        .collect();
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` outlives `bp` for the duration of this test.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let img = ImagePointer::new(bp, 257, 1, 257);
    let mut scratch = PaletteScratch::new();
    assert_eq!(
        scratch.try_encode_2d::<false>(
            img,
            TileRect {
                x: 0,
                y: 0,
                w: 257,
                h: 1,
            },
        ),
        Err(0)
    );
    // Multi-row overflow reports the exact row index where color #257 appeared.
    let mut multi = vec![Vec4u8(0, 10, 20, 0xFF); 16 * 20];
    for (i, px) in multi[..256].iter_mut().enumerate() {
        *px = Vec4u8((i & 0xFF) as u8, 10, 20, 0xFF);
    }
    multi[18 * 16 + 5] = Vec4u8(99, 88, 77, 0xFF);
    let mptr = multi.as_ptr();
    // SAFETY: `multi` outlives `mbp`.
    let mbp = unsafe { BufferPointer::new(&mptr, multi.len()) };
    let mimg = ImagePointer::new(mbp, 16, 20, 16);
    assert_eq!(
        scratch.try_encode_2d::<false>(
            mimg,
            TileRect {
                x: 0,
                y: 0,
                w: 16,
                h: 20,
            },
        ),
        Err(18)
    );
}

#[test]
fn test_palette_decode_rejects_malformed_inputs() {
    // Out-of-range 2-bpp index (3 for a 3-color palette) caught up front in
    // `prepare_palette_lut` across start, mid-SIMD-chunk, and tail offsets.
    let pal3 = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
    assert!(prepare_palette_lut(ScalarKernel, false, &pal3, &[0b11], 1).is_err());
    for bad_byte in [0, 31, 63, 64, 129] {
        for shift in [0u8, 2, 4, 6] {
            let mut packed = vec![0b10_01_00_10u8; 130]; // valid 0/1/2 lanes only
            packed[bad_byte] |= 0b11 << shift;
            assert!(
                prepare_palette_lut(ScalarKernel, false, &pal3, &packed, 130 * 4).is_err(),
                "expected OOB 2-bpp rejection at byte={bad_byte} shift={shift}"
            );
        }
    }

    // Out-of-range 4-bpp index (`>= n_colors` in lo or hi nibble) caught up front.
    let pal5 = vec![0u8; 5 * 3];
    assert!(prepare_palette_lut(ScalarKernel, false, &pal5, &[0x0A], 1).is_err());
    for bad_byte in [0, 31, 63, 64, 129] {
        for bad_val in [0x05u8, 0x50u8, 0x0Fu8, 0xF0u8] {
            let mut packed = vec![0x43u8; 130]; // valid 3/4 nibbles
            packed[bad_byte] = bad_val;
            assert!(
                prepare_palette_lut(ScalarKernel, false, &pal5, &packed, 130 * 2).is_err(),
                "expected OOB 4-bpp rejection at byte={bad_byte} val={bad_val:#x}"
            );
        }
    }

    // Out-of-range 8-bpp index (`>= n_colors`) caught up front across start/mid/tail.
    let pal17 = vec![0u8; 17 * 3];
    assert!(prepare_palette_lut(ScalarKernel, false, &pal17, &[17], 1).is_err());
    for bad_byte in [0, 31, 63, 64, 127, 128, 131] {
        let mut packed = vec![16u8; 132];
        packed[bad_byte] = 17;
        assert!(
            prepare_palette_lut(ScalarKernel, false, &pal17, &packed, 132).is_err(),
            "expected OOB 8-bpp rejection at byte={bad_byte}"
        );
    }

    // Non-zero trailing padding bits on 1/2/4-bpp.
    let pal2 = vec![0u8; 2 * 3];
    assert!(prepare_palette_lut(ScalarKernel, false, &pal2, &[0b0000_0010], 1).is_err());
    assert!(prepare_palette_lut(ScalarKernel, false, &pal3, &[0b0000_0100], 1).is_err());
    assert!(prepare_palette_lut(ScalarKernel, false, &pal5, &[0x10], 1).is_err());

    // Invalid palette byte length / color count (0, 1, 257) / packed length.
    assert!(prepare_palette_lut(ScalarKernel, false, &[], &[], 1).is_err());
    assert!(prepare_palette_lut(ScalarKernel, false, &[0, 1], &[0], 1).is_err());
    assert!(prepare_palette_lut(ScalarKernel, false, &[0, 1, 2], &[], 1).is_err());
    let pal257 = vec![0u8; 257 * 3];
    assert!(prepare_palette_lut(ScalarKernel, false, &pal257, &[0], 1).is_err());
    assert!(prepare_palette_lut(ScalarKernel, false, &pal2, &[0, 0], 1).is_err());
    assert!(validate_palette_packed(ScalarKernel, 0, &[], 1).is_err());
    assert!(validate_palette_packed(ScalarKernel, 1, &[], 1).is_err());
    assert!(validate_palette_packed(ScalarKernel, 257, &[0], 1).is_err());

    // Verify OOB index leaves destination frame untouched (zero partial corruption).
    let sentinel = Vec4u8(0xDE, 0xAD, 0xBE, 0xEF);
    let mut canvas = vec![MaybeUninit::new(sentinel); 16 * 4];
    let dst = TileViewMut::from_contiguous_slice(&mut canvas, 16, 4);
    let mut bad_2bpp = vec![0u8; 16]; // 64 pixels
    bad_2bpp[15] = 0b1100_0000; // last pixel OOB for 3-color palette
    assert!(decode_palette_tile(ScalarKernel, false, &pal3, 3, &bad_2bpp, dst, false).is_err());
    for slot in &canvas {
        // SAFETY: Every element was initialized to `sentinel`.
        assert_eq!(unsafe { slot.assume_init() }, sentinel);
    }
}

fn oracle_is_text_safe(frame: &[Vec4u8], stride_px: usize, rect: TileRect) -> bool {
    let mut counts = std::collections::HashMap::<u32, usize>::new();
    let n_px = rect.w as usize * rect.h as usize;
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let px = frame[(rect.y as usize + ry) * stride_px + rect.x as usize + rx];
            let rgb = u32::from_le_bytes([px.0, px.1, px.2, 0xFF]);
            *counts.entry(rgb).or_insert(0) += 1;
        }
    }
    if counts.len() <= MAX_PALETTE_COLORS {
        return true;
    }
    let max_cnt = counts.values().copied().max().unwrap_or(0);
    max_cnt * 100 >= n_px * TEXT_SAFE_DOMINANT_BG_PCT
}

fn assert_scan_matches_oracle(
    scratch: &mut PaletteScratch,
    ref_scratch: &mut PaletteScratch,
    frame: &[Vec4u8],
    stride_px: usize,
    rect: TileRect,
    track_alpha: bool,
) -> HybridScan {
    let height = frame.len() / stride_px;
    let ptr = frame.as_ptr();
    // SAFETY: `frame` outlives `bp` for the duration of this helper.
    let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
    let img = ImagePointer::new(bp, stride_px, height, stride_px);
    let exp_text_safe = oracle_is_text_safe(frame, stride_px, rect);
    let tier = Tier::detect();
    let ref_pal = if track_alpha {
        ref_scratch.try_encode_2d::<true>(img, rect)
    } else {
        ref_scratch.try_encode_2d::<false>(img, rect)
    };
    let n_px = rect.w as usize * rect.h as usize;
    if let Ok(ref_n) = ref_pal {
        ref_scratch.pack_indices_range(tier, 0, n_px, ref_n);
    }

    let scan = if track_alpha {
        scratch.scan_hybrid_leaf::<true>(img, rect)
    } else {
        scratch.scan_hybrid_leaf::<false>(img, rect)
    };
    assert_eq!(scan.is_text_safe(), exp_text_safe);
    match (scan, ref_pal) {
        (HybridScan::Solid(px), Ok(1)) => {
            assert_eq!(px, ref_scratch.palette[0].to_le_bytes());
        },
        (HybridScan::Palette { n_colors }, Ok(ref_n)) => {
            assert_eq!(n_colors, ref_n);
            assert_eq!(
                scratch.palette[..n_colors],
                ref_scratch.palette[..ref_n],
                "palette table mismatch"
            );
            scratch.pack_indices_range(tier, 0, n_px, n_colors);
            assert_eq!(
                scratch.packed_indices(0, n_px, n_colors),
                ref_scratch.packed_indices(0, n_px, ref_n),
                "packed indices mismatch"
            );
        },
        (HybridScan::TextSafeNoPalette, Err(_)) => assert!(exp_text_safe),
        (HybridScan::Photo, Err(_)) => assert!(!exp_text_safe),
        (got, expected) => panic!(
            "scan_hybrid_leaf mismatch: got={got:?}, ref_pal={expected:?}, oracle_text_safe={exp_text_safe}"
        ),
    }

    if n_px <= SUBTILE_PIXELS && (!cfg!(miri) || n_px <= 512) {
        let quads: &[usize] = if cfg!(miri) { &[0] } else { &[0, 1, 2, 3] };
        for &q in quads {
            let qscan = if track_alpha {
                scratch.scan_hybrid_quadrant::<true>(q, img, rect)
            } else {
                scratch.scan_hybrid_quadrant::<false>(q, img, rect)
            };
            assert_eq!(qscan, scan, "quadrant {q} scan differs from leaf scan");
            if let HybridScan::Palette { n_colors } = qscan {
                assert_eq!(
                    scratch.quad_palette(q)[..n_colors],
                    ref_scratch.palette[..n_colors]
                );
                let start = q * SUBTILE_PIXELS;
                scratch.pack_indices_range(tier, start, n_px, n_colors);
                assert_eq!(
                    scratch.packed_indices(start, n_px, n_colors),
                    ref_scratch.packed_indices(0, n_px, n_colors)
                );
            }
        }
    }
    scan
}

#[test]
fn test_is_text_safe_thresholds_and_misra_gries_adversarial() {
    let mut scratch = PaletteScratch::new();
    let mut ref_scratch = PaletteScratch::new();
    let mut run = |pixels: &[Vec4u8], w: u32, h: u32| -> bool {
        let r = TileRect { x: 0, y: 0, w, h };
        let scan = assert_scan_matches_oracle(
            &mut scratch,
            &mut ref_scratch,
            pixels,
            w as usize,
            r,
            false,
        );
        if !cfg!(miri) {
            assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, pixels, w as usize, r, true);
        }
        scan.is_text_safe()
    };
    let unique_color = |i: usize| -> Vec4u8 {
        Vec4u8(
            (i & 0xFF) as u8,
            ((i >> 8) & 0xFF) as u8,
            ((i >> 16) & 0xFF) as u8,
            0xFF,
        )
    };

    // 1. Exactly 256 unique RGB colors (even with > 256 unique BGRA via varying alpha) -> true.
    let (w1, h1) = if cfg!(miri) { (20u32, 20u32) } else { (40, 25) };
    let n1 = (w1 * h1) as usize;
    let mut px256: Vec<Vec4u8> = (0..n1)
        .map(|i| {
            let mut c = unique_color(i % 256);
            c.3 = (i % 251) as u8;
            c
        })
        .collect();
    assert!(run(&px256, w1, h1));

    // 2. 257 unique RGB colors uniformly distributed (~0.4% each) -> false.
    px256[n1 - 1] = unique_color(256);
    assert!(!run(&px256, w1, h1));

    // 3. Exact 35% boundary (`n_px = 1000`: 349 -> false, 350 -> true;
    //    `n_px = 1001`: 350 -> false, 351 -> true; also width < 24 and >= 24).
    let dom = Vec4u8(250, 251, 252, 0xFF);
    let threshold_geoms: &[(u32, u32, usize, usize)] = if cfg!(miri) {
        // `500 - 174 = 326 > 256` unique colors so overflow triggers reliably.
        &[(25, 20, 174, 175)]
    } else {
        &[
            (40, 25, 349, 350),
            (77, 13, 350, 351),
            (20, 50, 349, 350),
            (128, 8, 358, 359),
        ]
    };
    for &(w, h, below, at_thresh) in threshold_geoms {
        let n = (w * h) as usize;
        // Dominant color placed at the end (worst case for naive front-sampling).
        let mut tail_below: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
        for px in &mut tail_below[n - below..] {
            *px = dom;
        }
        assert!(!run(&tail_below, w, h));

        let mut tail_at = tail_below;
        tail_at[n - at_thresh] = dom;
        assert!(run(&tail_at, w, h));

        // Dominant color at the beginning.
        let mut head_at: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
        for px in &mut head_at[..at_thresh] {
            *px = dom;
        }
        assert!(run(&head_at, w, h));

        // Dominant RGB color split across 8 distinct alpha values (translucent
        // Argb8888: no single BGRA color reaches 35%, but RGB reaches 35%!).
        let mut trans_dom_at = tail_at.clone();
        for (k, px) in trans_dom_at.iter_mut().enumerate() {
            px.3 = 0x80 + (k & 7) as u8;
        }
        assert!(run(&trans_dom_at, w, h));
    }

    // 4. Misra-Gries adversarial cancellation orderings: interleave `[u_a, u_b, dom]`
    //    repeatedly so both slots constantly cancel out. `dom` still survives!
    let (adv_w, adv_h, adv_below, adv_at) = if cfg!(miri) {
        (25u32, 20u32, 174usize, 175usize)
    } else {
        (40, 25, 349, 350)
    };
    let adv_n = (adv_w * adv_h) as usize;
    for (dom_cnt, expected) in [(adv_below, false), (adv_at, true)] {
        let mut adv = Vec::with_capacity(adv_n);
        let mut next_u = 1usize;
        let mut dom_left = dom_cnt;
        while adv.len() < adv_n {
            if (dom_left > 0 && adv.len() % 3 == 2) || adv_n - adv.len() <= dom_left {
                adv.push(dom);
                dom_left -= 1;
            } else {
                adv.push(unique_color(next_u));
                next_u += 1;
            }
        }
        assert_eq!(run(&adv, adv_w, adv_h), expected);
        assert_eq!(
            expected,
            oracle_is_text_safe(
                &adv,
                adv_w as usize,
                TileRect {
                    x: 0,
                    y: 0,
                    w: adv_w,
                    h: adv_h,
                }
            )
        );
    }

    // 5. Two competing ~35% colors (`350` of A, `350` of B, `300` unique) -> true;
    //    `349` of A, `349` of B, `302` unique -> false.
    let (dual_w, dual_h, dual_below, dual_at) = if cfg!(miri) {
        (30u32, 30u32, 314usize, 315usize)
    } else {
        (40, 25, 349, 350)
    };
    let dual_n = (dual_w * dual_h) as usize;
    for (cnt, expected) in [(dual_below, false), (dual_at, true)] {
        let mut dual = Vec::with_capacity(dual_n);
        let a = Vec4u8(1, 2, 3, 0xFF);
        let b = Vec4u8(4, 5, 6, 0xFF);
        for i in 0..cnt {
            dual.push(a);
            dual.push(b);
            if i < dual_n - 2 * cnt {
                dual.push(unique_color(1000 + i));
            }
        }
        while dual.len() < dual_n {
            dual.push(unique_color(5000 + dual.len()));
        }
        assert_eq!(run(&dual, dual_w, dual_h), expected);
    }

    // 6. Padded stride and non-zero `(x0, y0)`: outer solid background must not leak into rect.
    let stride_px = 64usize;
    let mut padded = vec![dom; stride_px * 50];
    let rect = TileRect {
        x: 7,
        y: 5,
        w: 30,
        h: 20,
    };
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            padded[(rect.y as usize + ry) * stride_px + rect.x as usize + rx] =
                unique_color(ry * 30 + rx + 1);
        }
    }
    let got_padded = assert_scan_matches_oracle(
        &mut scratch,
        &mut ref_scratch,
        &padded,
        stride_px,
        rect,
        false,
    );
    assert_scan_matches_oracle(
        &mut scratch,
        &mut ref_scratch,
        &padded,
        stride_px,
        rect,
        true,
    );
    assert_eq!(got_padded, HybridScan::Photo);

    // 7. Solid, small palette (2/4/16/256 colors), and garbage X bytes on Xrgb8888.
    let small_cols: &[usize] = if cfg!(miri) {
        &[1, 4, 256]
    } else {
        &[1, 2, 4, 16, 256]
    };
    let (sw7, sh7) = if cfg!(miri) {
        (16usize, 16usize)
    } else {
        (32, 24)
    };
    for &n_col in small_cols {
        let mut buf = Vec::with_capacity(sw7 * sh7);
        for i in 0..(sw7 * sh7) {
            let mut c = unique_color(i % n_col);
            c.3 = ((i * 19 + 7) & 0xFF) as u8;
            buf.push(c);
        }
        let r = TileRect {
            x: 0,
            y: 0,
            w: sw7 as u32,
            h: sh7 as u32,
        };
        assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, sw7, r, false);
        assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, sw7, r, true);
    }

    // 8. Oracle cross-check across diverse pseudo-random and bimodal tiles
    //    (covering widths < 24 and >= 24, opaque and translucent).
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let n_rand_cases = if cfg!(miri) { 4usize } else { 60 };
    for case in 0..n_rand_cases {
        let w = 16 + (case * 5) % 41;
        let h = 16 + (case * 3) % 21;
        let n = w * h;
        let mut buf = Vec::with_capacity(n);
        let bg_pct = (case * 7) % 60;
        let vary_alpha = case % 3 == 0;
        for i in 0..n {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (rng >> 32) as usize;
            let mut px = if (v % 100) < bg_pct {
                dom
            } else if case % 5 == 0 {
                unique_color(v % 250)
            } else {
                unique_color(1000 + (v ^ i) % 10_000)
            };
            if vary_alpha {
                px.3 = (0x80 + (v & 0x7F)) as u8;
            }
            buf.push(px);
        }
        let r = TileRect {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
        };
        assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, w, r, false);
        assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, w, r, true);
    }
}

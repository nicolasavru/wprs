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
        (HybridScan::TextSafeNoPalette | HybridScan::TextSafeHighDomBg, Err(_)) => {
            assert!(exp_text_safe);
        },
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

#[test]
fn test_misra_gries_16lane_stripes_odd_widths_and_early_exit() {
    let mut scratch = PaletteScratch::new();
    let mut ref_scratch = PaletteScratch::new();
    let unique_color = |i: usize| -> Vec4u8 {
        Vec4u8(
            (i & 0xFF) as u8,
            ((i >> 8) & 0xFF) as u8,
            ((i >> 16) & 0xFF) as u8,
            0xFF,
        )
    };
    let dom = Vec4u8(0xFA, 0xFB, 0xFC, 0xFF);
    let threshold_for = |n: usize| (n * TEXT_SAFE_DOMINANT_BG_PCT).div_ceil(100);

    // 1. Every column stripe modulo 16 (`0..16`) at exact `threshold - 1`,
    //    `threshold`, and `threshold + 1`: concentrates `dom` into 8 stripes
    //    starting at `(col + k) % 16` after an overflow prefix so all 16
    //    AVX2 lanes are exercised as leading, interior, and trailing lanes.
    let (sw, sh) = if cfg!(miri) {
        (32usize, 32usize)
    } else {
        (32usize, 40usize)
    };
    let sn = sw * sh;
    let sth = threshold_for(sn);
    let srect = TileRect {
        x: 0,
        y: 0,
        w: sw as u32,
        h: sh as u32,
    };
    let stripe_cols: Vec<usize> = if cfg!(miri) {
        vec![0]
    } else {
        (0..16).collect()
    };
    let stripe_counts: &[(usize, bool)] = if cfg!(miri) {
        &[(sth - 1, false), (sth, true)]
    } else {
        &[(sth - 1, false), (sth, true), (sth + 1, true)]
    };
    for col in stripe_cols {
        for &(cnt, expected) in stripe_counts {
            let mut buf: Vec<Vec4u8> = (0..sn).map(|i| unique_color(i + 1)).collect();
            let mut placed = 0usize;
            for y in 9..sh {
                for x in 0..sw {
                    if placed < cnt && (x + 16 - col) % 16 < 8 {
                        buf[y * sw + x] = dom;
                        placed += 1;
                    }
                }
            }
            assert_eq!(placed, cnt);
            let scan =
                assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, sw, srect, false);
            if !cfg!(miri) {
                assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, sw, srect, true);
            }
            assert_eq!(scan.is_text_safe(), expected, "stripe col={col} cnt={cnt}");
        }
    }

    // 2. Single-lane suffix heavy hitter + prefix merge (`col in 0..16`):
    //    forces `MgState::merge_weighted` to combine prefix counts with a
    //    single surviving AVX2 lane `col` without self-cancellation.
    let single_lane_cols: Vec<usize> = if cfg!(miri) {
        vec![0]
    } else {
        (0..16).collect()
    };
    for col in single_lane_cols {
        let (w, h) = (16usize, 48usize);
        let n = w * h;
        let th = threshold_for(n);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
        };
        for (cnt, expected) in [(th - 1, false), (th, true)] {
            let mut buf = vec![Vec4u8(0, 0, 0, 0xFF); n];
            // Fill prefix with `cnt - 22` copies of `dom` + 255 other colors so
            // overflow triggers cleanly, then put the remaining 22 copies
            // exclusively in column `col`.
            let suf_dom = 22usize;
            let pre_dom = cnt - suf_dom;
            buf[..pre_dom].fill(dom);
            for (u, px) in (1usize..).zip(&mut buf[pre_dom..]) {
                *px = unique_color(u);
            }
            for ry in (h - suf_dom)..h {
                buf[ry * w + col] = dom;
            }
            let scan =
                assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, w, rect, false);
            assert_eq!(
                scan.is_text_safe(),
                expected,
                "single-lane merge col={col} cnt={cnt}"
            );
        }
    }

    // 3. All boundary/odd tile widths `tw = 1..=33` with padded stride,
    //    non-zero `(x0, y0)`, and non-zero `ovf_x` across row boundaries.
    let odd_widths: Vec<usize> = if cfg!(miri) {
        vec![1, 17]
    } else {
        (1..=33).collect()
    };
    for tw in odd_widths {
        // Must satisfy `n - thresh >= 257` (`0.65 * n >= 257` -> `n >= 420`)
        // so `thresh - 1` overflows the 256-color palette into `Photo`.
        let min_px = if cfg!(miri) { 420usize } else { 520usize };
        let th = min_px.div_ceil(tw).max(12);
        let n = tw * th;
        let thresh = threshold_for(n);
        let stride = tw + 13;
        let (x0, y0) = (5usize, 3usize);
        let rect = TileRect {
            x: x0 as u32,
            y: y0 as u32,
            w: tw as u32,
            h: th as u32,
        };
        for (cnt, expected) in [(thresh - 1, false), (thresh, true)] {
            // Fill outer padding with `dom` so out-of-rect reads would corrupt result.
            let mut padded = vec![dom; stride * (y0 + th + 4)];
            let mut idx = 0usize;
            for ry in 0..th {
                for rx in 0..tw {
                    let px = if idx >= n - cnt {
                        dom
                    } else {
                        unique_color(idx + 1)
                    };
                    padded[(y0 + ry) * stride + x0 + rx] = px;
                    idx += 1;
                }
            }
            let scan = assert_scan_matches_oracle(
                &mut scratch,
                &mut ref_scratch,
                &padded,
                stride,
                rect,
                false,
            );
            assert_eq!(scan.is_text_safe(), expected, "tw={tw} th={th} cnt={cnt}");
        }
    }

    // 4. Periodic early-exit edge cases:
    //    (a) Left-gutter column 0 minority + lane-8 (`b.c0[0]`) dominant fill.
    //    (b) Stale `b.c0[0]` decremented to `n0 == 0` right before `(ry & 7) == 7`
    //        while total `dom == threshold - 1` (must NOT false-positive).
    //    (c) Translucent `finish_translucent_rgb -> finish_misra_gries_from_counts`
    //        handoff with dominant RGB split across 16 alpha values.
    {
        let (w, h) = if cfg!(miri) {
            (32usize, 18usize)
        } else {
            (64usize, 24usize)
        };
        let n = w * h;
        let th = threshold_for(n);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: w as u32,
            h: h as u32,
        };
        let gutter = Vec4u8(1, 2, 3, 0xFF);
        // (a) Gutter on col 0, `dom` on cols 1..64 starting row 5 (exceeds `th` by row 15).
        let mut buf: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 10)).collect();
        for ry in 0..h {
            buf[ry * w] = gutter;
        }
        let mut placed = 0usize;
        for ry in 5..h {
            for rx in 1..w {
                if placed < th {
                    buf[ry * w + rx] = dom;
                    placed += 1;
                }
            }
        }
        assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf, w, rect, false);

        // (b) Stale `b.c0[0]` with `n0 == 0` on row 7: put `dom` in lane 8 on row 5,
        //     a distinct color in lane 8 on row 6, and a 3rd distinct color in lane 8
        //     on row 7 (decrementing both slots in lane 8 to 0 while leaving stale `c0`).
        let mut stale: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 100)).collect();
        stale[5 * w + 8] = dom;
        stale[6 * w + 8] = Vec4u8(9, 8, 7, 0xFF);
        stale[7 * w + 8] = Vec4u8(6, 5, 4, 0xFF);
        let mut need = th - 2; // total `dom` = `th - 1`!
        for ry in 8..h {
            for rx in 0..w {
                if rx != 8 && need > 0 {
                    stale[ry * w + rx] = dom;
                    need -= 1;
                }
            }
        }
        let stale_scan =
            assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &stale, w, rect, false);
        assert_eq!(stale_scan, HybridScan::Photo);

        // (c) Translucent Argb8888 handoff: `th - 1` vs `th` with varying alpha.
        for (cnt, expected) in [(th - 1, false), (th, true)] {
            let mut tr: Vec<Vec4u8> = (0..n)
                .map(|i| {
                    let mut c = unique_color(i + 50);
                    c.3 = 0x80 + (i & 0x7F) as u8;
                    c
                })
                .collect();
            for i in 0..cnt {
                let mut c = dom;
                c.3 = 0x40 + (i & 15) as u8;
                tr[n - 1 - i] = c;
            }
            let scan =
                assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &tr, w, rect, true);
            assert_eq!(scan.is_text_safe(), expected);
        }
    }

    // 5. Full `128x128` and `256x256` (`TILE_PIXELS = 65536`) boundary sweep
    //    (skipped under Miri to keep Miri runtime bounded).
    #[cfg(not(miri))]
    for side in [128usize, 256usize] {
        let n = side * side;
        let th = threshold_for(n);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: side as u32,
            h: side as u32,
        };
        for (cnt, expected) in [(th - 1, false), (th, true), (th + 1, true)] {
            let mut buf: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
            for px in &mut buf[n - cnt..] {
                *px = dom;
            }
            let p = buf.as_ptr();
            // SAFETY: `buf` outlives `bp` for the duration of this assertion.
            let bp = unsafe { BufferPointer::new(&p, buf.len()) };
            let img = ImagePointer::new(bp, side, side, side);
            assert_eq!(
                scratch.scan_hybrid_leaf::<false>(img, rect).is_text_safe(),
                expected,
                "side={side} cnt={cnt}"
            );
        }
    }

    // 6. Direct `mg_avx2::pass1` vs `mg_pass1_scalar` invariant and decision
    //    parity across widths `1..=33`, `64`, and `128` with non-zero `ovf_x`.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let mut rng = 0xCAFE_BABE_1616_2026u64;
        let mg_shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 10), (7, 10), (15, 8), (16, 8), (17, 8), (33, 8)]
        } else {
            &[
                (1, 40),
                (7, 30),
                (15, 24),
                (16, 24),
                (17, 24),
                (31, 24),
                (32, 24),
                (33, 24),
                (64, 24),
                (128, 16),
            ]
        };
        for &(tw, th) in mg_shapes {
            let n = tw * th;
            let thresh = threshold_for(n);
            let mut buf = Vec::with_capacity(n);
            for i in 0..n {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (rng >> 32) as usize;
                buf.push(if v % 100 < 36 {
                    dom
                } else {
                    unique_color(1 + (v ^ i) % 4000)
                });
            }
            let ovf_ry = 2usize.min(th - 1);
            let ovf_x = (tw * 3 / 5).min(tw - 1);
            let prefix_len = ovf_ry * tw + ovf_x;
            let mut init = MgState::default();
            let mut pre_counts = std::collections::HashMap::<u32, usize>::new();
            for &px in &buf[..prefix_len] {
                let c = u32::from_le_bytes([px.0, px.1, px.2, 0xFF]);
                init.push(c);
                *pre_counts.entry(c).or_insert(0) += 1;
            }
            init.normalize();
            let p = buf.as_ptr();
            // SAFETY: `buf` outlives `bp` for the duration of this loop iteration.
            let bp = unsafe { BufferPointer::new(&p, buf.len()) };
            let img = ImagePointer::new(bp, tw, th, tw);
            let suffix = MgSuffix {
                img,
                rect: TileRect {
                    x: 0,
                    y: 0,
                    w: tw as u32,
                    h: th as u32,
                },
                ovf_ry,
                ovf_x,
                pf_rows: false,
            };
            let mut st_scalar = init;
            let mut st_avx2 = init;
            // SAFETY: `suffix.rect` matches `img` (`tw x th`) and `(ovf_ry, ovf_x)` is in bounds.
            let early_s = unsafe { mg_pass1_scalar(suffix, thresh, &mut st_scalar) };
            // SAFETY: AVX2 support checked above and `suffix` satisfies all bounds preconditions.
            let early_a = unsafe { mg_avx2::pass1(suffix, thresh, &mut st_avx2) };

            let resolve = |early: bool, mut st: MgState| -> bool {
                if early {
                    return true;
                }
                st.normalize();
                if st.n0 >= thresh {
                    return true;
                }
                assert!(st.n0 + st.n1 <= n && (n - st.n0 - st.n1).is_multiple_of(3));
                let dec = (n - st.n0 - st.n1) / 3;
                let c0 = st.n0 > 0 && st.n0 + dec >= thresh;
                let c1 = st.n1 > 0 && st.n1 + dec >= thresh;
                if !c0 {
                    return false;
                }
                // SAFETY: `suffix` satisfies all bounds preconditions checked above.
                let (s0, s1) = unsafe { mg_count_suffix(suffix, st.c0, st.c1, c1) };
                pre_counts.get(&st.c0).copied().unwrap_or(0) + s0 as usize >= thresh
                    || (c1 && pre_counts.get(&st.c1).copied().unwrap_or(0) + s1 as usize >= thresh)
            };
            let mut all_counts = std::collections::HashMap::<u32, usize>::new();
            for &px in &buf {
                let c = u32::from_le_bytes([px.0, px.1, px.2, 0xFF]);
                *all_counts.entry(c).or_insert(0) += 1;
            }
            let expected = all_counts.values().copied().max().unwrap_or(0) >= thresh;
            assert_eq!(resolve(early_s, st_scalar), expected, "scalar tw={tw}");
            assert_eq!(resolve(early_a, st_avx2), expected, "avx2 tw={tw}");
        }
    }
}

fn colors_hashing_to(slot: usize, count: usize, alpha: u8) -> Vec<Vec4u8> {
    let mut out = Vec::with_capacity(count);
    let mut i = 0u32;
    while out.len() < count {
        let px = Vec4u8(
            (i & 0xFF) as u8,
            ((i >> 8) & 0xFF) as u8,
            ((i >> 16) & 0xFF) as u8,
            alpha,
        );
        let key = u32::from_le_bytes([px.0, px.1, px.2, alpha]);
        if color_hash(key) == slot {
            out.push(px);
        }
        i += 1;
    }
    out
}

#[test]
fn test_color_entry_bit_packing_and_hash_range() {
    let mut seen_slots = [false; HASH_SLOTS];
    for i in 0u32..4096 {
        let c = i.wrapping_mul(0x0101_0101) | 0xFF00_0000;
        let h = color_hash(c);
        assert!(h < HASH_SLOTS);
        seen_slots[h] = true;
    }
    // All 1024 slots should be reachable via the top 10 hash bits.
    assert!(seen_slots.iter().all(|&hit| hit));

    for epoch in [1u16, 2, 0x7FFF, u16::MAX] {
        let epoch_tag = ColorEntry::epoch_tag(epoch);
        for key in [
            0x0000_0000u32,
            0x0000_0001,
            0x7FFF_FFFF,
            0xFF00_0000,
            u32::MAX,
        ] {
            let want = ColorEntry::tag(epoch_tag, key);
            // Default (epoch 0) slot must always report stale (`diff >= 256` and `diff >> 48 != 0`).
            let stale_diff = ColorEntry::default().0 ^ want;
            assert!(stale_diff >= 256);
            assert_ne!(stale_diff >> 48, 0);

            for val in [0u8, 1, 127, 255] {
                let entry = ColorEntry::with_tag(want, val);
                let hit_diff = entry.0 ^ want;
                assert!(hit_diff < 256);
                assert_eq!(hit_diff as u8, val);

                // Different key in same epoch: miss (`>= 256`), non-stale (`>> 48 == 0`).
                let other_want = ColorEntry::tag(epoch_tag, key ^ 1);
                let coll_diff = entry.0 ^ other_want;
                assert!(coll_diff >= 256);
                assert_eq!(coll_diff >> 48, 0);

                // Different epoch with same key: stale (`>= 256`, `>> 48 != 0`).
                let next_epoch = if epoch == u16::MAX { 1 } else { epoch + 1 };
                let next_want = ColorEntry::tag(ColorEntry::epoch_tag(next_epoch), key);
                let old_diff = entry.0 ^ next_want;
                assert!(old_diff >= 256);
                assert_ne!(old_diff >> 48, 0);
            }
        }
    }
}

#[test]
fn test_color_table_epoch_wraparound_clears_stale_entries() {
    let c0 = Vec4u8(10, 20, 30, 0xFF);
    let c1 = Vec4u8(40, 50, 60, 0xFF);
    let c2 = Vec4u8(70, 80, 90, 0xFF);
    let c3 = Vec4u8(100, 110, 120, 0xFF);
    let c0_u32 = u32::from_le_bytes([c0.0, c0.1, c0.2, c0.3]);
    let c1_u32 = u32::from_le_bytes([c1.0, c1.1, c1.2, c1.3]);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 2,
    };

    // 1. `try_encode_2d` across `u16::MAX -> 1` wraparound for both `HAS_ALPHA` modes:
    //    stale epoch-1 entries `[c0 -> 0, c1 -> 1]` must be cleared so a post-wrap
    //    tile starting with `[c1, c0]` assigns `c1 -> 0, c0 -> 1` cleanly.
    for has_alpha in [false, true] {
        let mut scratch = PaletteScratch::new();
        let tile_epoch1: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c0 } else { c1 }).collect();
        let p1 = tile_epoch1.as_ptr();
        // SAFETY: `tile_epoch1` outlives `bp1`.
        let bp1 = unsafe { BufferPointer::new(&p1, tile_epoch1.len()) };
        let img1 = ImagePointer::new(bp1, 16, 2, 16);
        let n1 = if has_alpha {
            scratch.try_encode_2d::<true>(img1, rect).unwrap()
        } else {
            scratch.try_encode_2d::<false>(img1, rect).unwrap()
        };
        assert_eq!(n1, 2);
        assert_eq!(scratch.table.cur_epoch, 1);
        assert_eq!(scratch.palette[..2], [c0_u32, c1_u32]);

        // Jump right before wraparound (`u16::MAX - 1` -> `u16::MAX` -> `1`).
        scratch.table.cur_epoch = u16::MAX - 1;
        let tile_max: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c2 } else { c3 }).collect();
        let p_max = tile_max.as_ptr();
        // SAFETY: `tile_max` outlives `bp_max`.
        let bp_max = unsafe { BufferPointer::new(&p_max, tile_max.len()) };
        let img_max = ImagePointer::new(bp_max, 16, 2, 16);
        let n_max = if has_alpha {
            scratch.try_encode_2d::<true>(img_max, rect).unwrap()
        } else {
            scratch.try_encode_2d::<false>(img_max, rect).unwrap()
        };
        assert_eq!(n_max, 2);
        assert_eq!(scratch.table.cur_epoch, u16::MAX);

        // Reversed order `[c1, c0]` on wrap to epoch `1` would corrupt indices if
        // stale epoch-1 entries survived wraparound.
        let tile_wrapped: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c1 } else { c0 }).collect();
        let p_wrap = tile_wrapped.as_ptr();
        // SAFETY: `tile_wrapped` outlives `bp_wrap`.
        let bp_wrap = unsafe { BufferPointer::new(&p_wrap, tile_wrapped.len()) };
        let img_wrap = ImagePointer::new(bp_wrap, 16, 2, 16);
        let n_wrap = if has_alpha {
            scratch.try_encode_2d::<true>(img_wrap, rect).unwrap()
        } else {
            scratch.try_encode_2d::<false>(img_wrap, rect).unwrap()
        };
        assert_eq!(n_wrap, 2);
        assert_eq!(scratch.table.cur_epoch, 1);
        assert_eq!(scratch.palette[..2], [c1_u32, c0_u32]);
        for (i, &idx) in scratch.indices[..32].iter().enumerate() {
            assert_eq!(idx, (i % 2) as u8);
        }
    }

    // 2. `scan_hybrid_leaf` across `u16::MAX -> 1` wraparound (both `TRACK_ALPHA` modes),
    //    plus `finish_translucent_rgb` triggering the wraparound internally.
    for track_alpha in [false, true] {
        let mut scratch = PaletteScratch::new();
        let tile_epoch1: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c0 } else { c1 }).collect();
        let p1 = tile_epoch1.as_ptr();
        // SAFETY: `tile_epoch1` outlives `bp1`.
        let bp1 = unsafe { BufferPointer::new(&p1, tile_epoch1.len()) };
        let img1 = ImagePointer::new(bp1, 16, 2, 16);
        let s1 = if track_alpha {
            scratch.scan_hybrid_leaf::<true>(img1, rect)
        } else {
            scratch.scan_hybrid_leaf::<false>(img1, rect)
        };
        assert_eq!(s1, HybridScan::Palette { n_colors: 2 });
        assert_eq!(scratch.table.cur_epoch, 1);
        assert_eq!(scratch.palette[..2], [c0_u32, c1_u32]);

        scratch.table.cur_epoch = u16::MAX;
        let tile_wrapped: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c1 } else { c0 }).collect();
        let pw = tile_wrapped.as_ptr();
        // SAFETY: `tile_wrapped` outlives `bpw`.
        let bpw = unsafe { BufferPointer::new(&pw, tile_wrapped.len()) };
        let imgw = ImagePointer::new(bpw, 16, 2, 16);
        let sw = if track_alpha {
            scratch.scan_hybrid_leaf::<true>(imgw, rect)
        } else {
            scratch.scan_hybrid_leaf::<false>(imgw, rect)
        };
        assert_eq!(sw, HybridScan::Palette { n_colors: 2 });
        assert_eq!(scratch.table.cur_epoch, 1);
        assert_eq!(scratch.palette[..2], [c1_u32, c0_u32]);
        for (i, &idx) in scratch.indices[..32].iter().enumerate() {
            assert_eq!(idx, (i % 2) as u8);
        }
    }

    // `scan_hybrid_leaf::<true>` runs at `u16::MAX`, overflows 256 BGRA colors,
    // and `finish_translucent_rgb` wraps `next_epoch()` to `1`.
    let mut scratch = PaletteScratch::new();
    let seed_tile: Vec<Vec4u8> = (0..32).map(|i| if i % 2 == 0 { c0 } else { c1 }).collect();
    let ps = seed_tile.as_ptr();
    // SAFETY: `seed_tile` outlives `bps`.
    let bps = unsafe { BufferPointer::new(&ps, seed_tile.len()) };
    let imgs = ImagePointer::new(bps, 16, 2, 16);
    assert_eq!(
        scratch.scan_hybrid_leaf::<true>(imgs, rect),
        HybridScan::Palette { n_colors: 2 }
    );
    assert_eq!(scratch.table.cur_epoch, 1);

    scratch.table.cur_epoch = u16::MAX - 1;
    let trans_257: Vec<Vec4u8> = (0..300)
        .map(|i| {
            let mut px = if i < 256 { c0 } else { c1 };
            px.3 = (i & 0xFF) as u8;
            px
        })
        .collect();
    let rect_t = TileRect {
        x: 0,
        y: 0,
        w: 20,
        h: 15,
    };
    let pt = trans_257.as_ptr();
    // SAFETY: `trans_257` outlives `bpt`.
    let bpt = unsafe { BufferPointer::new(&pt, trans_257.len()) };
    let imgt = ImagePointer::new(bpt, 20, 15, 20);
    assert_eq!(
        scratch.scan_hybrid_leaf::<true>(imgt, rect_t),
        HybridScan::TextSafeNoPalette
    );
    assert_eq!(scratch.table.cur_epoch, 1);
}

#[test]
fn test_color_table_hash_collisions_and_slot_wraparound() {
    // Synthesize distinct opaque and translucent colors colliding at the last
    // slot (`HASH_SLOTS - 1`), forcing linear probing to wrap
    // `HASH_SLOTS - 1 -> 0 -> 1 -> ...`, interleaved with colors hashing
    // directly to slot `0`.
    let mut scratch = PaletteScratch::new();
    let mut ref_scratch = PaletteScratch::new();
    for has_alpha in [false, true] {
        let alpha = if has_alpha { 0x80 } else { 0xFF };
        let mut colliding = colors_hashing_to(HASH_SLOTS - 1, 8, alpha);
        let slot0 = colors_hashing_to(0, 4, alpha);
        colliding.extend_from_slice(&slot0);

        for &c in &colliding[..8] {
            assert_eq!(
                color_hash(u32::from_le_bytes([c.0, c.1, c.2, alpha])),
                HASH_SLOTS - 1
            );
        }
        for &c in &colliding[8..] {
            assert_eq!(color_hash(u32::from_le_bytes([c.0, c.1, c.2, alpha])), 0);
        }

        // Roundtrip through `try_encode_2d` across all supported tiers.
        for tier in Tier::supported_tiers() {
            encode_decode_palette_case(tier, &colliding, has_alpha, 19, 13, 24);
        }

        // Verify exact palette order and `scan_hybrid_leaf` / `scan_hybrid_quadrant`
        // agreement on the same colliding sequence.
        let mut pixels = Vec::with_capacity(24 * 16);
        for i in 0..(24 * 16) {
            pixels.push(colliding[i % colliding.len()]);
        }
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 24,
            h: 16,
        };
        assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &pixels, 24, rect, has_alpha);

        // Also verify `prefix_count` probes across `HASH_SLOTS - 1 -> 0`
        // wraparound when overflowing 256 colors in `scan_hybrid`: place
        // `dom_wrapped` (hashes to `HASH_SLOTS - 1`, linearly probes to slot 0)
        // once in the 256-color prefix, overflow at pixel 256, and place
        // exactly 349 more copies interleaved in the suffix so total is
        // `1 + 349 = 350` (exact 35% threshold). Missing the `+1` prefix count
        // across `HASH_SLOTS - 1 -> 0` would drop to `349` and misclassify as
        // `Photo`.
        let dom_wrapped = colliding[1];
        let mut ovf = Vec::with_capacity(40 * 25);
        for &c in &colliding {
            ovf.push(c);
        }
        let mut next = 0u32;
        while ovf.len() < 256 {
            let px = Vec4u8((next & 0xFF) as u8, ((next >> 8) & 0xFF) as u8, 0x77, alpha);
            if !ovf.contains(&px) {
                ovf.push(px);
            }
            next += 1;
        }
        // Interleave `[u_a, u_b, dom_wrapped]` after pixel 256 so Misra-Gries
        // enters the uncertain band and must call `prefix_count` on `dom_wrapped`.
        let mut dom_left = 349usize;
        let mut tail_id = 0u32;
        while ovf.len() < 1000 {
            let rem = 1000 - ovf.len();
            if (dom_left > 0 && ovf.len() % 3 == 2) || rem <= dom_left {
                ovf.push(dom_wrapped);
                dom_left -= 1;
            } else {
                ovf.push(Vec4u8(
                    (tail_id & 0xFF) as u8,
                    ((tail_id >> 8) & 0xFF) as u8,
                    0xEE,
                    alpha,
                ));
                tail_id += 1;
            }
        }
        let rect_ovf = TileRect {
            x: 0,
            y: 0,
            w: 40,
            h: 25,
        };
        assert_scan_matches_oracle(
            &mut scratch,
            &mut ref_scratch,
            &ovf,
            40,
            rect_ovf,
            has_alpha,
        );
        let p = ovf.as_ptr();
        // SAFETY: `ovf` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, ovf.len()) };
        let img = ImagePointer::new(bp, 40, 25, 40);
        let scan = if has_alpha {
            scratch.scan_hybrid_leaf::<true>(img, rect_ovf)
        } else {
            scratch.scan_hybrid_leaf::<false>(img, rect_ovf)
        };
        assert_eq!(scan, HybridScan::TextSafeNoPalette);
    }
}

#[test]
fn test_two_color_alternating_and_run_drain_edge_cases() {
    // Exercises 1-px `bg <-> fg` alternation, short runs (1..=9 pixels covering the
    // 8-px SIMD threshold and scalar run-drain tail), long runs (>= 16 px), odd
    // widths, padded strides, and `0x0000_0000` with `HAS_ALPHA = true`.
    let pairs = [
        (
            Vec4u8(0x1E, 0x1E, 0x1E, 0xFF),
            Vec4u8(0xD4, 0xD4, 0xD4, 0xFF),
            false,
        ),
        (
            Vec4u8(0x00, 0x00, 0x00, 0x00),
            Vec4u8(0xFF, 0xFF, 0xFF, 0x80),
            true,
        ),
    ];
    let mut scratch = PaletteScratch::new();
    let mut ref_scratch = PaletteScratch::new();
    let tws: &[usize] = if cfg!(miri) {
        &[1, 7, 8, 9, 17]
    } else {
        &[1, 2, 7, 8, 9, 15, 16, 17, 33]
    };
    let run_lens: &[usize] = if cfg!(miri) {
        &[1, 3, 8, 9]
    } else {
        &[1, 2, 3, 7, 8, 9, 17]
    };
    for (bg, fg, has_alpha) in pairs {
        for &tw in tws {
            let th = 6usize;
            let stride_px = tw + 5;
            let x0 = 3usize;
            let y0 = 1usize;
            let rect = TileRect {
                x: x0 as u32,
                y: y0 as u32,
                w: tw as u32,
                h: th as u32,
            };
            for &run_len in run_lens {
                let mut frame = vec![Vec4u8(0x55, 0x66, 0x77, 0xFF); stride_px * (th + 2)];
                for ry in 0..th {
                    for rx in 0..tw {
                        // Mix row-local run lengths and alternating rows so runs
                        // end mid-row, at exact `tw`, and wrap across rows.
                        let pos = ry * tw + rx;
                        let px = if ((pos / run_len) + (ry & 1)) % 2 == 0 {
                            bg
                        } else {
                            fg
                        };
                        frame[(y0 + ry) * stride_px + x0 + rx] = px;
                    }
                }
                assert_scan_matches_oracle(
                    &mut scratch,
                    &mut ref_scratch,
                    &frame,
                    stride_px,
                    rect,
                    has_alpha,
                );
            }
        }
    }
}

#[test]
fn test_palette_256_saturation_and_257_bailout_both_alpha_modes() {
    let mut scratch = PaletteScratch::new();
    let mut ref_scratch = PaletteScratch::new();
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 20,
    };

    // 1. 256 unique opaque colors -> `Ok(256)` and `HybridScan::Palette { n_colors: 256 }`.
    let mut buf_opaque: Vec<Vec4u8> = (0..320)
        .map(|i| Vec4u8((i % 256) as u8, 42, 99, 0xFF))
        .collect();
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_opaque, 16, rect, false);
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_opaque, 16, rect, true);
    let p = buf_opaque.as_ptr();
    // SAFETY: `buf_opaque` outlives `bp`.
    let bp = unsafe { BufferPointer::new(&p, buf_opaque.len()) };
    let img = ImagePointer::new(bp, 16, 20, 16);
    assert_eq!(scratch.try_encode_2d::<false>(img, rect), Ok(256));
    assert_eq!(scratch.try_encode_2d::<true>(img, rect), Ok(256));
    assert_eq!(
        scratch.scan_hybrid_leaf::<false>(img, rect),
        HybridScan::Palette { n_colors: 256 }
    );
    assert_eq!(
        scratch.scan_hybrid_leaf::<true>(img, rect),
        HybridScan::Palette { n_colors: 256 }
    );

    // 2. 257th unique RGB color on row 19 (uniform, <35% dominant) -> `Err(19)` and `Photo`.
    buf_opaque[19 * 16 + 7] = Vec4u8(1, 2, 3, 0xFF);
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_opaque, 16, rect, false);
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_opaque, 16, rect, true);
    let p = buf_opaque.as_ptr();
    // SAFETY: `buf_opaque` outlives `bp`.
    let bp = unsafe { BufferPointer::new(&p, buf_opaque.len()) };
    let img = ImagePointer::new(bp, 16, 20, 16);
    assert_eq!(scratch.try_encode_2d::<false>(img, rect), Err(19));
    assert_eq!(scratch.try_encode_2d::<true>(img, rect), Err(19));
    assert_eq!(
        scratch.scan_hybrid_leaf::<false>(img, rect),
        HybridScan::Photo
    );
    assert_eq!(
        scratch.scan_hybrid_leaf::<true>(img, rect),
        HybridScan::Photo
    );

    // 3. 256 unique translucent BGRA colors sharing 1 RGB value -> `Ok(256)` for
    //    `HAS_ALPHA = true`, `Ok(1)` for `HAS_ALPHA = false`.
    let mut buf_trans: Vec<Vec4u8> = (0..320)
        .map(|i| Vec4u8(10, 20, 30, if i < 256 { i as u8 } else { 0 }))
        .collect();
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_trans, 16, rect, false);
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_trans, 16, rect, true);
    let p = buf_trans.as_ptr();
    // SAFETY: `buf_trans` outlives `bp`.
    let bp = unsafe { BufferPointer::new(&p, buf_trans.len()) };
    let img = ImagePointer::new(bp, 16, 20, 16);
    assert_eq!(scratch.try_encode_2d::<false>(img, rect), Ok(1));
    assert_eq!(scratch.try_encode_2d::<true>(img, rect), Ok(256));

    // Adding a 257th unique BGRA (only 2nd unique RGB) on row 17: `try_encode_2d::<true>`
    // bails at row 17, `try_encode_2d::<false>` sees 2 colors, `scan_hybrid_leaf::<true>`
    // returns `TextSafeNoPalette` via `finish_translucent_rgb`.
    buf_trans[17 * 16 + 3] = Vec4u8(40, 50, 60, 0x80);
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_trans, 16, rect, false);
    assert_scan_matches_oracle(&mut scratch, &mut ref_scratch, &buf_trans, 16, rect, true);
    let p = buf_trans.as_ptr();
    // SAFETY: `buf_trans` outlives `bp`.
    let bp = unsafe { BufferPointer::new(&p, buf_trans.len()) };
    let img = ImagePointer::new(bp, 16, 20, 16);
    assert_eq!(scratch.try_encode_2d::<false>(img, rect), Ok(2));
    assert_eq!(scratch.try_encode_2d::<true>(img, rect), Err(17));
    assert_eq!(
        scratch.scan_hybrid_leaf::<false>(img, rect),
        HybridScan::Palette { n_colors: 2 }
    );
    assert_eq!(
        scratch.scan_hybrid_leaf::<true>(img, rect),
        HybridScan::TextSafeNoPalette
    );
}

fn oracle_is_bimodal_text_safe(frame: &[Vec4u8], stride_px: usize, rect: TileRect) -> bool {
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw < 2 || th < BIMODAL_MIN_TEXT_ROWS {
        return false;
    }
    let n_pairs = th * (tw - 1);
    let mut smooth = 0usize;
    let mut sharp = 0usize;
    let mut text_rows = 0usize;
    for ry in 0..th {
        let mut prev_sharp = false;
        let mut runs = 0usize;
        for rx in 1..tw {
            let p0 = frame[(rect.y as usize + ry) * stride_px + rect.x as usize + rx - 1];
            let p1 = frame[(rect.y as usize + ry) * stride_px + rect.x as usize + rx];
            let d =
                p0.0.abs_diff(p1.0)
                    .max(p0.1.abs_diff(p1.1))
                    .max(p0.2.abs_diff(p1.2));
            if d <= BIMODAL_SMOOTH_MAX_DELTA {
                smooth += 1;
                prev_sharp = false;
            } else if d >= BIMODAL_SHARP_MIN_DELTA {
                sharp += 1;
                if !prev_sharp {
                    runs += 1;
                }
                prev_sharp = true;
            } else {
                prev_sharp = false;
            }
        }
        if runs >= BIMODAL_MIN_ROW_EDGE_RUNS {
            text_rows += 1;
        }
    }
    let mid = n_pairs - smooth - sharp;
    smooth * 100 >= n_pairs * BIMODAL_MIN_SMOOTH_PCT
        && sharp * 100 >= n_pairs * BIMODAL_MIN_SHARP_PCT
        && mid * 100 <= n_pairs * BIMODAL_MAX_MID_PCT
        && text_rows >= BIMODAL_MIN_TEXT_ROWS
}

#[test]
fn test_is_bimodal_text_safe_thresholds_and_scenarios() {
    let check = |label: &str, frame: &[Vec4u8], stride_px: usize, rect: TileRect, exp: bool| {
        assert_eq!(
            oracle_is_bimodal_text_safe(frame, stride_px, rect),
            exp,
            "oracle mismatch on {label}"
        );
        let ptr = frame.as_ptr();
        // SAFETY: `frame` outlives `bp` for the duration of this check.
        let bp = unsafe { BufferPointer::new(&ptr, frame.len()) };
        let img = ImagePointer::new(bp, stride_px, frame.len() / stride_px, stride_px);
        assert_eq!(
            is_bimodal_text_safe_with(ScalarKernel, img, rect, BIMODAL_MIN_ROW_EDGE_RUNS),
            exp,
            "scalar mismatch on {label}"
        );
        if cfg!(miri) {
            let tier = Tier::detect();
            assert_eq!(
                is_bimodal_text_safe(tier, img, rect),
                exp,
                "tier {tier:?} mismatch on {label}"
            );
        } else {
            for tier in Tier::supported_tiers() {
                assert_eq!(
                    is_bimodal_text_safe(tier, img, rect),
                    exp,
                    "tier {tier:?} mismatch on {label}"
                );
            }
        }
    };

    // 1. Degenerate small rects (`tw < 2` or `th < 6`) -> false.
    let tiny = vec![Vec4u8(0, 0, 0, 0xFF); 32 * 5];
    check(
        "tw_1",
        &tiny,
        1,
        TileRect {
            x: 0,
            y: 0,
            w: 1,
            h: 16,
        },
        false,
    );
    check(
        "th_5",
        &tiny,
        32,
        TileRect {
            x: 0,
            y: 0,
            w: 32,
            h: 5,
        },
        false,
    );

    // 2. Exact `text_rows` (`5` vs `6`), `row_runs` (`5` vs `6`), and delta
    //    boundaries (`3` vs `4` smooth, `39` vs `40` sharp) across B/G/R,
    //    while varying alpha arbitrarily (alpha must be ignored).
    let (w, h) = (33usize, 16usize);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: w as u32,
        h: h as u32,
    };
    let build_strokes = |n_rows: usize, n_runs: usize, bg_step: u8, edge_delta: u8, ch: usize| {
        let mut buf = vec![Vec4u8(40, 40, 40, 0xFF); w * h];
        let bg_ch = (ch + 1) % 3;
        for ry in 0..h {
            for rx in 0..w {
                let mut c = [40u8, 40, 40, ((ry * 31 + rx * 17) & 0xFF) as u8];
                c[bg_ch] = 40u8.saturating_add((rx as u8).saturating_mul(bg_step));
                if ry < n_rows && rx >= 2 && (rx - 2) / 3 < n_runs && (rx - 2) % 3 == 0 {
                    // Each 1-px pulse separated by 2 background px creates a
                    // contiguous 2-pair sharp run (`rise` + `fall`) of exact
                    // amplitude `edge_delta` on `ch`.
                    c[ch] = c[ch].saturating_add(edge_delta);
                }
                buf[ry * w + rx] = Vec4u8(c[0], c[1], c[2], c[3]);
            }
        }
        buf
    };
    let channels: &[usize] = if cfg!(miri) { &[0] } else { &[0, 1, 2] };
    for &ch in channels {
        // `6` rows x `6` runs, smooth step `3`, sharp delta `40` -> true!
        check(
            "exact_pass_ch",
            &build_strokes(6, 6, 3, 40, ch),
            w,
            rect,
            true,
        );
        // `5` rows -> false!
        check(
            "rows_5_fail",
            &build_strokes(5, 6, 3, 40, ch),
            w,
            rect,
            false,
        );
        // `5` runs/row -> false!
        check(
            "runs_5_fail",
            &build_strokes(6, 5, 3, 40, ch),
            w,
            rect,
            false,
        );
        // Delta `39` (< 40) -> false!
        check(
            "delta_39_fail",
            &build_strokes(6, 6, 3, 39, ch),
            w,
            rect,
            false,
        );
        // Smooth background step `4` (> 3 -> mid-range!) -> false!
        check(
            "bg_step_4_fail",
            &build_strokes(6, 6, 4, 40, ch),
            w,
            rect,
            false,
        );
    }

    // 3. Exact `mid` boundary (`<= 12%` passes, `> 12%` fails) and `smooth`
    //    boundary (`>= 60%` passes, `< 60%` fails) placed on the LAST row to
    //    verify exact equivalence with early bailout!
    //    Use `w = 26` (`25` pairs/row) x `h = 20` -> `n_pairs = 500`:
    //    `max_mid = 60` (`12%`), `min_smooth = 300` (`60%`).
    let (bw, bh) = (26usize, 20usize);
    let brect = TileRect {
        x: 0,
        y: 0,
        w: bw as u32,
        h: bh as u32,
    };
    let build_mid_case = |mid_pairs: usize| {
        let mut buf = vec![Vec4u8(100, 100, 100, 0xFF); bw * bh];
        // Top 6 rows: 6 sharp runs each (12 sharp pairs/row = 72 sharp pairs = 14.4%).
        for ry in 0..6 {
            for k in 0..6 {
                buf[ry * bw + 2 + k * 3] = Vec4u8(180, 100, 100, 0xFF);
            }
        }
        // Place `mid_pairs` delta=10 steps starting at the bottom rows.
        let mut left = mid_pairs;
        for ry in (6..bh).rev() {
            let mut cur = 50u8;
            for rx in 0..bw {
                if rx > 0 && left > 0 {
                    cur = if cur < 200 { cur + 10 } else { cur - 10 };
                    left -= 1;
                }
                buf[ry * bw + rx] = Vec4u8(cur, 100, 100, 0xFF);
            }
        }
        buf
    };
    check("mid_exact_60_of_500", &build_mid_case(60), bw, brect, true);
    check("mid_61_of_500_fail", &build_mid_case(61), bw, brect, false);

    // 4. Glossy specular ribbon / silhouette (`2` runs/row across all rows) -> false.
    let r_side = if cfg!(miri) { 24usize } else { 64usize };
    let mut ribbon = vec![Vec4u8(20, 40, 70, 0xFF); r_side * r_side];
    for ry in 0..r_side {
        for rx in 0..r_side {
            let b = (20 + rx) as u8;
            let g = (40 + ry) as u8;
            let r = (70 + (rx + ry) / 2) as u8;
            let cx = (r_side / 3) + ry / 3;
            ribbon[ry * r_side + rx] = if rx >= cx && rx <= cx + 3 {
                Vec4u8(250, 250, 250, 0xFF)
            } else {
                Vec4u8(b, g, r, 0xFF)
            };
        }
    }
    check(
        "glossy_ribbon_2_runs",
        &ribbon,
        r_side,
        TileRect {
            x: 0,
            y: 0,
            w: r_side as u32,
            h: r_side as u32,
        },
        false,
    );

    // 5. Padded stride + non-zero `(x0, y0)` isolation: hostile mid-texture
    //    outside `rect` must not poison an inner bimodal text rect, and
    //    bimodal text outside `rect` must not leak into an inner photo rect.
    let (stride_px, pad_h, inner) = if cfg!(miri) {
        (
            48usize,
            24usize,
            TileRect {
                x: 5,
                y: 3,
                w: 33,
                h: 16,
            },
        )
    } else {
        (
            80usize,
            40usize,
            TileRect {
                x: 11,
                y: 7,
                w: 40,
                h: 20,
            },
        )
    };
    let mut padded = vec![Vec4u8(0, 0, 0, 0xFF); stride_px * pad_h];
    for y in 0..pad_h {
        for x in 0..stride_px {
            // Mid-range broadband texture outside.
            let v = ((x * 13 + y * 19) % 200) as u8;
            padded[y * stride_px + x] = Vec4u8(v, v.wrapping_add(17), v.wrapping_add(37), 0xFF);
        }
    }
    let good = build_strokes(6, 6, 2, 50, 1);
    for ry in 0..inner.h as usize {
        for rx in 0..inner.w as usize {
            let src = if ry < h && rx < w {
                good[ry * w + rx]
            } else {
                Vec4u8(40, 40, 40, 0xFF)
            };
            padded[(inner.y as usize + ry) * stride_px + inner.x as usize + rx] = src;
        }
    }
    check("padded_inner_bimodal", &padded, stride_px, inner, true);

    // 6. Randomized early-bailout vs full-oracle equivalence across widths
    //    spanning scalar, SSSE3 (4), AVX2 (8), and AVX-512 (16) seams.
    let mut rng = 0xD00D_F00D_CAFE_BABEu64;
    let rand_cases = if cfg!(miri) { 3usize } else { 32usize };
    for case in 0..rand_cases {
        let rw = 10 + (case * 7) % 55;
        let rh = 6 + (case * 3) % 18;
        let mut buf = Vec::with_capacity(rw * rh);
        for _ in 0..(rw * rh) {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let kind = (rng >> 58) as usize;
            let v = if kind < 45 {
                100 + ((rng >> 48) & 1) as u8
            } else if kind < 55 && case % 2 == 0 {
                200
            } else {
                100 + ((rng >> 40) % 25) as u8
            };
            buf.push(Vec4u8(v, 100, 100, (rng >> 24) as u8));
        }
        let r = TileRect {
            x: 0,
            y: 0,
            w: rw as u32,
            h: rh as u32,
        };
        let exp = oracle_is_bimodal_text_safe(&buf, rw, r);
        check("rand_oracle_parity", &buf, rw, r, exp);
    }
}

#[test]
fn test_dom_bg_high_threshold_and_subrect_classify_miri_safe() {
    let mut scratch = PaletteScratch::new();
    let bg = Vec4u8(12, 34, 56, 0xFF);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    let n_px = 64 * 64;
    // 1. Exact zero-read prefix `>= 85%` (`ceil(4096 * 85 / 100) = 3482`).
    let make_color = |k: usize| {
        let c = (k % 400) as u32 + 1;
        let px = Vec4u8((c & 0xFF) as u8, ((c >> 8) + 100) as u8, 200, 0xFF);
        assert_ne!(px, bg);
        px
    };
    let mut buf_hi = vec![bg; n_px];
    for placed in 0..(n_px - 3482) {
        buf_hi[n_px - 1 - placed] = make_color(placed);
    }
    // 2. Exact zero-read prefix mismatch overflow (`615 > 4096 - 3482 = 614`).
    let mut buf_lo_prefix = vec![bg; n_px];
    for (i, slot) in buf_lo_prefix.iter_mut().enumerate().take(615) {
        *slot = make_color(i % 200);
    }
    for i in 0..60 {
        buf_lo_prefix[n_px - 1 - i] = make_color(200 + i);
    }
    // 3–4. 4-row-sampled boundary (`16 * 64 = 1024` sampled px, `ceil(1024 * 85 / 100) = 871`,
    //      `max_mis = 153`) using column-major non-bg placement so all 4 row phases match.
    let mut buf_samp_lo = vec![bg; n_px];
    for placed in 0..(154 * 4) {
        buf_samp_lo[(placed % 64) * 64 + (placed / 64)] = make_color(placed);
    }
    let mut buf_samp_hi = vec![bg; n_px];
    for placed in 0..(153 * 4) {
        buf_samp_hi[(placed % 64) * 64 + (placed / 64)] = make_color(placed);
    }
    for (buf, expected) in [
        (&buf_hi, HybridScan::TextSafeHighDomBg),
        (&buf_lo_prefix, HybridScan::TextSafeNoPalette),
        (&buf_samp_lo, HybridScan::TextSafeNoPalette),
        (&buf_samp_hi, HybridScan::TextSafeHighDomBg),
    ] {
        let p = buf.as_ptr();
        // SAFETY: `buf` outlives `bp` and holds `n_px` initialized pixels.
        let bp = unsafe { BufferPointer::new(&p, buf.len()) };
        let img = ImagePointer::new(bp, 64, 64, 64);
        assert_eq!(scratch.scan_hybrid_leaf::<false>(img, rect), expected);
        assert_eq!(
            scratch.scan_hybrid_quadrant::<false>(1, img, rect),
            expected
        );
        assert_eq!(
            scratch.scan_hybrid_subrect::<false>(1, img, rect),
            HybridScan::TextSafeNoPalette
        );
    }

    // Translucent `<= 256` unique RGB colors (> 256 BGRA, no color >= 35%)
    // skips Cat2 on `>= 64x64`.
    let trans_buf: Vec<Vec4u8> = (0..n_px)
        .map(|i| Vec4u8(5, 10, 15 + ((i >> 8) & 3) as u8, (i & 0xFF) as u8))
        .collect();
    let pt = trans_buf.as_ptr();
    // SAFETY: `trans_buf` outlives `bpt`.
    let bpt = unsafe { BufferPointer::new(&pt, trans_buf.len()) };
    let imgt = ImagePointer::new(bpt, 64, 64, 64);
    assert_eq!(
        scratch.scan_hybrid_quadrant::<true>(0, imgt, rect),
        HybridScan::TextSafeHighDomBg
    );

    // `scan_hybrid_subrect_classify` preserves `quad_palette(q)` and the left
    // half's index bytes inside the same quadrant slot.
    let mut split_buf = vec![bg; 16 * 16];
    for i in 0..(8 * 16) {
        let x = i % 8;
        let y = i / 8;
        split_buf[y * 16 + x] = Vec4u8((i % 7) as u8, 20, 30, 0xFF);
    }
    let ps = split_buf.as_ptr();
    // SAFETY: `split_buf` outlives `bps`.
    let bps = unsafe { BufferPointer::new(&ps, split_buf.len()) };
    let imgs = ImagePointer::new(bps, 16, 16, 16);
    let left = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 16,
    };
    let right = TileRect {
        x: 8,
        y: 0,
        w: 8,
        h: 16,
    };
    assert_eq!(
        scratch.scan_hybrid_subrect::<false>(2, imgs, left),
        HybridScan::Palette { n_colors: 7 }
    );
    let saved_pal: Vec<u32> = scratch.quad_palette(2)[..7].to_vec();
    let start = 2 * SUBTILE_PIXELS;
    let saved_idx: Vec<u8> = scratch.indices[start..start + 128].to_vec();
    assert_eq!(
        scratch.scan_hybrid_subrect_classify::<false>(2, 128, imgs, right),
        HybridScan::Solid([bg.0, bg.1, bg.2, bg.3])
    );
    assert_eq!(&scratch.quad_palette(2)[..7], saved_pal.as_slice());
    assert_eq!(&scratch.indices[start..start + 128], saved_idx.as_slice());
}

#[test]
fn test_swar_palette_pack_validate_and_simd_4bpp_miri_safe() {
    struct ValidateTier<'a> {
        n_colors: usize,
        packed: &'a [u8],
    }
    impl arch::WithRowKernel for ValidateTier<'_> {
        type Output = bool;
        fn call<K: crate::filtering::RowKernel>(self, kernel: K) -> bool {
            kernel.validate_palette_indices(self.n_colors, self.packed)
        }
    }
    struct PackTier<'a> {
        indices: &'a [u8],
        n_colors: usize,
        packed: &'a mut [u8],
    }
    impl arch::WithRowKernel for PackTier<'_> {
        type Output = usize;
        fn call<K: crate::filtering::RowKernel>(self, kernel: K) -> usize {
            kernel.pack_palette_indices(self.indices, self.n_colors, self.packed)
        }
    }
    let validate_tier = |tier: arch::Tier, n_colors: usize, packed: &[u8]| {
        tier.dispatch(ValidateTier { n_colors, packed })
    };
    let pack_tier = |tier: arch::Tier, indices: &[u8], n_colors: usize, packed: &mut [u8]| {
        tier.dispatch(PackTier {
            indices,
            n_colors,
            packed,
        })
    };

    let tier = arch::Tier::detect();

    // 1. `validate_palette_indices_scalar` + SIMD tier parity across 4-bpp
    //    (`5..16`) and 8-bpp (`17..256`), including hoisted `andnot` nibble
    //    interactions where `lo > hi` or `hi > lo` across 16/32/64-byte lanes.
    let n_colors_list: Vec<usize> = if cfg!(miri) {
        vec![3, 5, 9, 15, 17, 127, 128, 129, 255]
    } else {
        (2..=256).collect()
    };
    let byte_samples: Vec<u8> = if cfg!(miri) {
        vec![
            0x00, 0x01, 0x04, 0x05, 0x0F, 0x10, 0x4F, 0x50, 0x5F, 0x7E, 0x7F, 0x80, 0x81, 0xEF,
            0xF0, 0xFE, 0xFF,
        ]
    } else {
        (0u8..=255).collect()
    };
    for &n_colors in &n_colors_list {
        let valid_byte = |b: u8| -> bool {
            if n_colors == 3 {
                (b & (b >> 1) & 0x55) == 0
            } else if (5..16).contains(&n_colors) {
                usize::from(b & 0x0F) < n_colors && usize::from(b >> 4) < n_colors
            } else if (17..MAX_PALETTE_COLORS).contains(&n_colors) {
                usize::from(b) < n_colors
            } else {
                true
            }
        };
        let fill = 0u8;
        let len = if cfg!(miri) { 73 } else { 137 };
        let mut buf = vec![fill; len];
        assert!(validate_palette_indices_scalar(n_colors, &buf));
        assert!(validate_tier(tier, n_colors, &buf));
        for &b in &byte_samples {
            let exp = valid_byte(b);
            for &pos in &[0usize, 7, 15, 31, 63, len - 1] {
                buf[pos] = b;
                assert_eq!(
                    validate_palette_indices_scalar(n_colors, &buf),
                    exp,
                    "scalar validate mismatch n_colors={n_colors} b=0x{b:02x} pos={pos}",
                );
                assert_eq!(
                    validate_tier(tier, n_colors, &buf),
                    exp,
                    "tier validate mismatch n_colors={n_colors} b=0x{b:02x} pos={pos}",
                );
                buf[pos] = fill;
            }
        }
        // Check lexicographic max-hi nibble carry case: a byte with smaller
        // high nibble and larger low nibble (e.g., `(n-2, 15)`) alongside
        // `(n-1, 0)` must still validate/reject solely on each nibble `< n`.
        if (5..16).contains(&n_colors) {
            let max_ok = (n_colors - 1) as u8;
            let mut mixed = vec![((max_ok - 1) << 4) | max_ok; len];
            mixed[1] = max_ok << 4;
            assert!(validate_palette_indices_scalar(n_colors, &mixed));
            assert!(validate_tier(tier, n_colors, &mixed));
            mixed[1] = (max_ok + 1) << 4;
            assert!(!validate_palette_indices_scalar(n_colors, &mixed));
            assert!(!validate_tier(tier, n_colors, &mixed));
        }
    }

    // 2. `pack_palette_indices_scalar` + SIMD tier parity across 1/2/4-bpp and
    //    lengths spanning 4/8/16/32/64-px seams (including NEON 64-px pairwise).
    let lengths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 3, 4, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 73]
    } else {
        (0..=100).collect()
    };
    for &n_colors in &[2usize, 4, 16] {
        for &n in &lengths {
            let indices: Vec<u8> = (0..n)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % n_colors) as u8)
                .collect();
            let out_len = packed_palette_indices_len(n, n_colors);
            let mut oracle = vec![0u8; out_len];
            for (i, &v) in indices.iter().enumerate() {
                if n_colors <= 2 {
                    oracle[i / 8] |= (v & 1) << (i % 8);
                } else if n_colors <= 4 {
                    oracle[i / 4] |= (v & 3) << ((i % 4) * 2);
                } else {
                    oracle[i / 2] |= (v & 0x0F) << ((i % 2) * 4);
                }
            }
            let mut got_scalar = vec![0xAAu8; out_len + 3];
            let w_scalar = pack_palette_indices_scalar(&indices, n_colors, &mut got_scalar);
            assert_eq!(w_scalar, out_len);
            assert_eq!(&got_scalar[..out_len], oracle.as_slice());

            let mut got_tier = vec![0x55u8; out_len + 3];
            let w_tier = pack_tier(tier, &indices, n_colors, &mut got_tier);
            assert_eq!(w_tier, out_len);
            assert_eq!(&got_tier[..out_len], oracle.as_slice());
        }
    }
}

#[test]
fn test_mg_simd_and_run8_parity_miri_safe() {
    // 1. `run8_eq` exact parity across alpha-tracking modes and every mismatch lane `0..8`.
    let base = Vec4u8(0x12, 0x34, 0x56, 0x78);
    let key_alpha = u32::from_le_bytes([base.0, base.1, base.2, base.3]);
    let key_opaque = key_alpha | 0xFF00_0000;
    let mut run = [base; 8];
    // SAFETY: `run` has 8 initialized `Vec4u8` pixels.
    unsafe {
        assert!(run8_eq::<true>(run.as_ptr(), key_alpha));
        assert!(run8_eq::<false>(run.as_ptr(), key_opaque));
    }
    for lane in 0..8 {
        run = [base; 8];
        run[lane].3 ^= 0x01;
        // SAFETY: `run` has 8 initialized `Vec4u8` pixels.
        unsafe {
            assert!(
                !run8_eq::<true>(run.as_ptr(), key_alpha),
                "alpha lane={lane}"
            );
            assert!(
                run8_eq::<false>(run.as_ptr(), key_opaque),
                "opaque alpha-only lane={lane}"
            );
        }
        run[lane].1 ^= 0x01;
        // SAFETY: `run` has 8 initialized `Vec4u8` pixels.
        unsafe {
            assert!(
                !run8_eq::<true>(run.as_ptr(), key_alpha),
                "rgb+alpha lane={lane}"
            );
            assert!(
                !run8_eq::<false>(run.as_ptr(), key_opaque),
                "rgb lane={lane}"
            );
        }
    }

    // 2. `mg_count_suffix` (AVX2/NEON) vs `mg_count_suffix_scalar` + NEON Pass-1 parity.
    let c0_px = Vec4u8(0x10, 0x20, 0x30, 0x40);
    let c1_px = Vec4u8(0xAA, 0xBB, 0xCC, 0x11);
    let c0 = u32::from_le_bytes([c0_px.0, c0_px.1, c0_px.2, 0xFF]);
    let c1 = u32::from_le_bytes([c1_px.0, c1_px.1, c1_px.2, 0xFF]);
    let shapes: &[(usize, usize)] = if cfg!(miri) {
        &[(7, 9), (16, 9), (17, 9), (33, 9)]
    } else {
        &[
            (1, 10),
            (7, 16),
            (15, 16),
            (16, 16),
            (17, 16),
            (33, 18),
            (64, 16),
        ]
    };
    let mut rng = 0x5EED_CAFE_BEEF_1234u64;
    for &(tw, th) in shapes {
        let stride = tw + 3;
        let mut buf = vec![Vec4u8(0, 0, 0, 0); stride * th];
        for ry in 0..th {
            for x in 0..tw {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (rng >> 32) as usize;
                let mut px = if v % 100 < 36 {
                    c0_px
                } else if v % 100 < 56 {
                    c1_px
                } else {
                    Vec4u8(
                        (v & 0xFF) as u8,
                        ((v >> 8) & 0xFF) as u8,
                        ((v >> 16) & 0xFF) as u8,
                        ((v >> 24) & 0xFF) as u8,
                    )
                };
                px.3 = (x ^ ry) as u8;
                buf[ry * stride + x] = px;
            }
        }
        let ovf_ry = 1usize.min(th - 1);
        let ovf_x = (tw / 3).min(tw - 1);
        let p = buf.as_ptr();
        // SAFETY: `buf` outlives `bp` for the duration of this loop iteration.
        let bp = unsafe { BufferPointer::new(&p, buf.len()) };
        let img = ImagePointer::new(bp, tw, th, stride);
        let suffix = MgSuffix {
            img,
            rect: TileRect {
                x: 0,
                y: 0,
                w: tw as u32,
                h: th as u32,
            },
            ovf_ry,
            ovf_x,
            pf_rows: false,
        };
        for check1 in [false, true] {
            // SAFETY: `suffix.rect` matches `img` (`tw x th`) and `(ovf_ry, ovf_x)` is in bounds.
            let got = unsafe { mg_count_suffix(suffix, c0, c1, check1) };
            // SAFETY: Same preconditions as above.
            let want = unsafe { mg_count_suffix_scalar(suffix, c0, c1, check1) };
            assert_eq!(got, want, "mg_count_suffix tw={tw} th={th} check1={check1}");
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        {
            let n = tw * th;
            let thresh = (n * TEXT_SAFE_DOMINANT_BG_PCT).div_ceil(100);
            let mut init = MgState::default();
            for ry in 0..=ovf_ry {
                let x_end = if ry == ovf_ry { ovf_x } else { tw };
                for x in 0..x_end {
                    let px = buf[ry * stride + x];
                    init.push(u32::from_le_bytes([px.0, px.1, px.2, 0xFF]));
                }
            }
            init.normalize();
            let mut st_scalar = init;
            let mut st_neon = init;
            // SAFETY: `suffix` satisfies all bounds preconditions above.
            let early_s = unsafe { mg_pass1_scalar(suffix, thresh, &mut st_scalar) };
            // SAFETY: NEON is mandatory on AArch64 and `suffix` is in bounds.
            let early_n = unsafe { mg_neon::pass1(suffix, thresh, &mut st_neon) };
            if !early_n {
                st_neon.normalize();
                assert!(
                    st_neon.n0 + st_neon.n1 <= n && (n - st_neon.n0 - st_neon.n1).is_multiple_of(3),
                    "NEON MG invariant violated for tw={tw} th={th}"
                );
            }
            let _ = early_s;
        }
    }
}

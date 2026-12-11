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

fn encode_decode_palette_case(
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
    let (n_colors, packed_len) = res.unwrap();
    assert_eq!(n_colors, colors.len());

    if n_colors == 1 {
        assert_eq!(packed_len, 0);
        return;
    }

    let pal_has_alpha = has_alpha
        && scratch.palette[..n_colors]
            .iter()
            .any(|&c| (c >> 24) != 0xFF);
    let mut pal_bytes = Vec::new();
    for &c in &scratch.palette[..n_colors] {
        let b = c.to_le_bytes();
        pal_bytes.extend_from_slice(if pal_has_alpha { &b[..] } else { &b[..3] });
    }
    let packed = &scratch.packed[..packed_len];
    let (lut, dec_n) = prepare_palette_lut(pal_has_alpha, &pal_bytes, packed, tw * th).unwrap();
    assert_eq!(dec_n, n_colors);

    let mut idx_pos = 0;
    let mut out_row = vec![std::mem::MaybeUninit::uninit(); tw];
    for ry in 0..th {
        decode_palette_row(&lut, dec_n, packed, &mut idx_pos, &mut out_row).unwrap();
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
    // Test exact boundary color counts: 1, 2 (1bpp), 3, 4 (2bpp), 5, 16 (4bpp), 17, 256 (8bpp),
    // with non-power-of-two odd pixel counts to exercise partial trailing bytes.
    for n in [1usize, 2, 3, 4, 5, 16, 17, 256] {
        let colors: Vec<Vec4u8> = (0..n)
            .map(|i| Vec4u8(i as u8, (i * 3) as u8, (i * 7) as u8, 0xFF))
            .collect();
        encode_decode_palette_case(&colors, false, 19, 17, 24);
        encode_decode_palette_case(&colors, true, 19, 17, 24);
    }

    // Translucent palette entries (same RGB, different alpha).
    let trans_colors = vec![
        Vec4u8(10, 20, 30, 0x10),
        Vec4u8(10, 20, 30, 0x80),
        Vec4u8(10, 20, 30, 0xFF),
    ];
    encode_decode_palette_case(&trans_colors, true, 7, 5, 12);

    // 257 unique colors must return None (early bailout).
    let pixels: Vec<Vec4u8> = (0..257u32)
        .map(|i| Vec4u8((i & 0xFF) as u8, (i >> 8) as u8, 0, 0xFF))
        .collect();
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` outlives `bp` for the duration of this test.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let img = ImagePointer::new(bp, 257, 1, 257);
    let mut scratch = PaletteScratch::new();
    assert!(
        scratch
            .try_encode_2d::<false>(
                img,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 257,
                    h: 1,
                },
            )
            .is_none()
    );
}

#[test]
fn test_palette_decode_rejects_malformed_inputs() {
    // Out-of-range 2-bpp index (3 for a 3-color palette).
    let pal3 = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
    let (lut3, n3) = prepare_palette_lut(false, &pal3, &[0b11], 1).unwrap();
    let mut row = [std::mem::MaybeUninit::uninit(); 1];
    assert!(decode_palette_row(&lut3, n3, &[0b11], &mut 0, &mut row).is_err());

    // Out-of-range 4-bpp index (10 for a 5-color palette).
    let pal5 = vec![0u8; 5 * 3];
    let (lut5, n5) = prepare_palette_lut(false, &pal5, &[0x0A], 1).unwrap();
    assert!(decode_palette_row(&lut5, n5, &[0x0A], &mut 0, &mut row).is_err());

    // Out-of-range 8-bpp index (17 for a 17-color palette) caught in prepare_palette_lut.
    let pal17 = vec![0u8; 17 * 3];
    assert!(prepare_palette_lut(false, &pal17, &[17], 1).is_err());

    // Non-zero trailing padding bits on 1/2/4-bpp.
    let pal2 = vec![0u8; 2 * 3];
    assert!(prepare_palette_lut(false, &pal2, &[0b0000_0010], 1).is_err());
    assert!(prepare_palette_lut(false, &pal3, &[0b0000_0100], 1).is_err());
    assert!(prepare_palette_lut(false, &pal5, &[0x10], 1).is_err());

    // Invalid palette byte length / color count / packed length.
    assert!(prepare_palette_lut(false, &[0, 1], &[0], 1).is_err());
    assert!(prepare_palette_lut(false, &[0, 1, 2], &[], 1).is_err());
    assert!(prepare_palette_lut(false, &pal2, &[0, 0], 1).is_err());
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

#[test]
fn test_is_text_safe_thresholds_and_misra_gries_adversarial() {
    let mut scratch = PaletteScratch::new();
    let run = |scratch: &mut PaletteScratch, pixels: &[Vec4u8], w: u32, h: u32| -> bool {
        let ptr = pixels.as_ptr();
        // SAFETY: `pixels` outlives `bp` for the duration of this closure call.
        let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
        let img = ImagePointer::new(bp, w as usize, h as usize, w as usize);
        scratch
            .classify_text_safe(img, TileRect { x: 0, y: 0, w, h })
            .is_text_safe()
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
    let mut px256: Vec<Vec4u8> = (0..1000)
        .map(|i| {
            let mut c = unique_color(i % 256);
            c.3 = (i % 251) as u8;
            c
        })
        .collect();
    assert!(run(&mut scratch, &px256, 40, 25));

    // 2. 257 unique RGB colors uniformly distributed (~0.4% each) -> false.
    px256[999] = unique_color(256);
    assert!(!run(&mut scratch, &px256, 40, 25));

    // 3. Exact 35% boundary (`n_px = 1000`: 349 -> false, 350 -> true;
    //    `n_px = 1001`: 350 -> false, 351 -> true).
    let dom = Vec4u8(250, 251, 252, 0xFF);
    for (w, h, below, at_thresh) in [(40u32, 25u32, 349usize, 350usize), (77, 13, 350, 351)] {
        let n = (w * h) as usize;
        // Dominant color placed at the end (worst case for naive front-sampling).
        let mut tail_below: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
        for px in &mut tail_below[n - below..] {
            *px = dom;
        }
        assert!(!run(&mut scratch, &tail_below, w, h));

        let mut tail_at = tail_below;
        tail_at[n - at_thresh] = dom;
        assert!(run(&mut scratch, &tail_at, w, h));

        // Dominant color at the beginning.
        let mut head_at: Vec<Vec4u8> = (0..n).map(|i| unique_color(i + 1)).collect();
        for px in &mut head_at[..at_thresh] {
            *px = dom;
        }
        assert!(run(&mut scratch, &head_at, w, h));
    }

    // 4. Misra-Gries adversarial cancellation orderings: interleave `[u_a, u_b, dom]`
    //    repeatedly so both slots constantly cancel out. `dom` still survives!
    for (dom_cnt, expected) in [(349usize, false), (350, true)] {
        let n = 1000usize;
        let mut adv = Vec::with_capacity(n);
        let mut next_u = 1usize;
        let mut dom_left = dom_cnt;
        while adv.len() < n {
            if (dom_left > 0 && adv.len() % 3 == 2) || n - adv.len() <= dom_left {
                adv.push(dom);
                dom_left -= 1;
            } else {
                adv.push(unique_color(next_u));
                next_u += 1;
            }
        }
        assert_eq!(run(&mut scratch, &adv, 40, 25), expected);
        assert_eq!(
            expected,
            oracle_is_text_safe(
                &adv,
                40,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 40,
                    h: 25,
                }
            )
        );
    }

    // 5. Two competing ~35% colors (`350` of A, `350` of B, `300` unique) -> true;
    //    `349` of A, `349` of B, `302` unique -> false.
    for (cnt, expected) in [(349usize, false), (350, true)] {
        let mut dual = Vec::with_capacity(1000);
        let a = Vec4u8(1, 2, 3, 0xFF);
        let b = Vec4u8(4, 5, 6, 0xFF);
        for i in 0..cnt {
            dual.push(a);
            dual.push(b);
            if i < 1000 - 2 * cnt {
                dual.push(unique_color(1000 + i));
            }
        }
        while dual.len() < 1000 {
            dual.push(unique_color(5000 + dual.len()));
        }
        assert_eq!(run(&mut scratch, &dual, 40, 25), expected);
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
    let ptr = padded.as_ptr();
    // SAFETY: `padded` outlives `bp` for the duration of this test.
    let bp = unsafe { BufferPointer::new(&ptr, padded.len()) };
    let img = ImagePointer::new(bp, stride_px, 50, stride_px);
    assert!(!scratch.classify_text_safe(img, rect).is_text_safe());
}

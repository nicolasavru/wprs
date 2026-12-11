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
    let mut scratch = PaletteScratch::new();
    let res = if has_alpha {
        scratch.try_encode_2d::<true>(bp, stride_px, rect)
    } else {
        scratch.try_encode_2d::<false>(bp, stride_px, rect)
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
    let mut out_row = vec![Vec4u8(0, 0, 0, 0); tw];
    for ry in 0..th {
        decode_palette_row(&lut, dec_n, packed, &mut idx_pos, &mut out_row).unwrap();
        for rx in 0..tw {
            let mut exp = frame[(y0 + ry) * stride_px + x0 + rx];
            if !has_alpha {
                exp.3 = 0xFF;
            }
            assert_eq!(out_row[rx], exp);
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
    let mut scratch = PaletteScratch::new();
    assert!(
        scratch
            .try_encode_2d::<false>(
                bp,
                257,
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
    let mut row = [Vec4u8(0, 0, 0, 0); 1];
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

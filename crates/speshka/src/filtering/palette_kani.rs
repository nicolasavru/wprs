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

//! Kani bounded model-checking proofs for palette header validation, packed
//! index bounds (`SB21`), and 1/2/4/8-bpp row decode indexing (`SB37`/`SB38`).

use std::mem::MaybeUninit;

use super::MAX_PALETTE_COLORS;
use super::PaletteKernel;
use super::decode_palette_tile;
use super::parse_palette_header;
use super::validate_palette_packed;
use crate::filtering::arch::ScalarKernel;
use crate::filtering::view::TileViewMut;
use crate::format::TILE_PIXELS;
use crate::format::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

#[allow(dead_code)]
fn stub_backtrace_fmt(
    _: &std::backtrace::Backtrace,
    _: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    Ok(())
}

#[allow(dead_code)]
fn stub_fmt_format(_: std::fmt::Arguments<'_>) -> String {
    String::new()
}

#[allow(dead_code)]
fn stub_anyhow_drop(_: &mut anyhow::Error) {}

#[kani::proof]
#[kani::unwind(6)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_palette_header_and_packed_validation_rejects_degenerate_colors() {
    // `SB21`: `validate_palette_packed` and `parse_palette_header` MUST reject
    // `n_colors <= 1` even when `packed` is empty (and `> MAX_PALETTE_COLORS`).
    let pal_has_alpha: bool = kani::any();
    let entry_bytes = if pal_has_alpha { 4usize } else { 3usize };
    let pal_len: usize = kani::any();
    let n_pixels: usize = kani::any();
    kani::assume(pal_len <= 12 && n_pixels <= TILE_PIXELS);
    let pal_buf = [0u8; 12];
    let hdr = parse_palette_header(pal_has_alpha, &pal_buf[..pal_len], n_pixels);
    let valid_hdr = pal_len.is_multiple_of(entry_bytes)
        && (2..=MAX_PALETTE_COLORS).contains(&(pal_len / entry_bytes));
    assert_eq!(hdr.is_ok(), valid_hdr);
    if let Ok((n_colors, expected_len)) = hdr {
        assert_eq!(n_colors, pal_len / entry_bytes);
        assert_eq!(expected_len, packed_palette_indices_len(n_pixels, n_colors));
    }

    // Direct `validate_palette_packed` rejects `n_colors in {0, 1, 257}` even
    // when `packed == &[]` matches `packed_palette_indices_len(n_px, 0..=1) == 0`.
    let bad_n: usize = match kani::any::<u8>() % 3 {
        0 => 0,
        1 => 1,
        _ => MAX_PALETTE_COLORS + 1,
    };
    assert!(validate_palette_packed(ScalarKernel, bad_n, &[], n_pixels).is_err());

    // 1-bpp, 2-bpp, 4-bpp, and 8-bpp trailing-bit and out-of-range index checks.
    let n_px_small: usize = kani::any();
    kani::assume((1..=3).contains(&n_px_small));
    let b0: u8 = kani::any();
    let b1: u8 = kani::any();
    let b2: u8 = kani::any();

    // 2-color (1 bpp): trailing bits above `n_px_small` must be 0.
    let res1 = validate_palette_packed(ScalarKernel, 2, &[b0], n_px_small);
    assert_eq!(res1.is_ok(), (b0 >> n_px_small) == 0);

    // 3-color (2 bpp): trailing bits == 0 and every 2-bit index < 3.
    let res3 = validate_palette_packed(ScalarKernel, 3, &[b0], n_px_small);
    let trailing3_ok = (b0 >> (n_px_small * 2)) == 0;
    let mut elems3_ok = true;
    for i in 0..n_px_small {
        if ((b0 >> (i * 2)) & 3) >= 3 {
            elems3_ok = false;
        }
    }
    assert_eq!(res3.is_ok(), trailing3_ok && elems3_ok);

    // 17-color (8 bpp): every byte < 17.
    let buf8 = [b0, b1, b2];
    let res17 = validate_palette_packed(ScalarKernel, 17, &buf8[..n_px_small], n_px_small);
    let mut elems17_ok = true;
    for &b in &buf8[..n_px_small] {
        if b >= 17 {
            elems17_ok = false;
        }
    }
    assert_eq!(res17.is_ok(), elems17_ok);
}

const KANI_PAL_RGB: [u8; 51] = [
    0, 0, 0, 17, 31, 53, 34, 62, 106, 51, 93, 159, 68, 124, 212, 85, 1, 2, 102, 3, 4, 119, 5, 6,
    136, 7, 8, 153, 9, 10, 170, 11, 12, 187, 13, 14, 204, 15, 16, 221, 17, 18, 238, 19, 20, 255,
    21, 22, 12, 34, 56,
];
const KANI_PAL_RGBA: [u8; 68] = [
    0, 0, 0, 0x80, 17, 31, 53, 0x81, 34, 62, 106, 0x82, 51, 93, 159, 0x83, 68, 124, 212, 0x84, 85,
    1, 2, 0x85, 102, 3, 4, 0x86, 119, 5, 6, 0x87, 136, 7, 8, 0x88, 153, 9, 10, 0x89, 170, 11, 12,
    0x8A, 187, 13, 14, 0x8B, 204, 15, 16, 0x8C, 221, 17, 18, 0x8D, 238, 19, 20, 0x8E, 255, 21, 22,
    0x8F, 12, 34, 56, 0x90,
];

fn assert_decoded_palette_px0(
    pal_has_alpha: bool,
    pal_slice: &[u8],
    n_colors: usize,
    idx0: usize,
    px0: Vec4u8,
) {
    assert!(idx0 < n_colors);
    let entry_bytes = if pal_has_alpha { 4usize } else { 3usize };
    let base = idx0 * entry_bytes;
    let expected_a = if pal_has_alpha {
        pal_slice[base + 3]
    } else {
        0xFF
    };
    assert_eq!(
        px0,
        Vec4u8(
            pal_slice[base],
            pal_slice[base + 1],
            pal_slice[base + 2],
            expected_a,
        )
    );
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_decode_palette_tile_1bpp_and_2bpp_bounds() {
    let tw: usize = if kani::any() { 1 } else { 2 };
    let th: usize = if kani::any() { 1 } else { 2 };
    let n_px = tw * th;
    let n_colors: usize = if kani::any() { 2 } else { 3 };
    let pal_has_alpha: bool = kani::any();
    let pal_slice: &[u8] = if pal_has_alpha {
        &KANI_PAL_RGBA[..n_colors * 4]
    } else {
        &KANI_PAL_RGB[..n_colors * 3]
    };

    let packed = [kani::any::<u8>()];
    let mut dst_buf = [MaybeUninit::<Vec4u8>::uninit(); 4];
    let dst = TileViewMut::from_slice(&mut dst_buf[..n_px], tw, th, tw);
    if let Ok(streamed) = decode_palette_tile(
        ScalarKernel,
        pal_has_alpha,
        pal_slice,
        n_colors,
        &packed,
        dst,
        false,
    ) {
        assert!(!streamed);
        // SAFETY: `decode_palette_tile` initialized all `tw * th` pixels on `Ok`.
        let px0 = unsafe { dst_buf[0].assume_init() };
        let idx0 = if n_colors <= 2 {
            usize::from(packed[0] & 1)
        } else {
            usize::from(packed[0] & 3)
        };
        assert_decoded_palette_px0(pal_has_alpha, pal_slice, n_colors, idx0, px0);
    }
}

#[kani::proof]
#[kani::unwind(7)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_decode_palette_tile_4bpp_bounds() {
    let tw: usize = if kani::any() { 1 } else { 2 };
    let th: usize = if kani::any() { 1 } else { 2 };
    let n_px = tw * th;
    let n_colors = 5usize;
    let pal_has_alpha: bool = kani::any();
    let pal_slice: &[u8] = if pal_has_alpha {
        &KANI_PAL_RGBA[..n_colors * 4]
    } else {
        &KANI_PAL_RGB[..n_colors * 3]
    };

    let packed_len = packed_palette_indices_len(n_px, n_colors);
    let packed_arr: [u8; 2] = [kani::any(), kani::any()];
    let packed = &packed_arr[..packed_len];
    let mut dst_buf = [MaybeUninit::<Vec4u8>::uninit(); 4];
    let dst = TileViewMut::from_slice(&mut dst_buf[..n_px], tw, th, tw);
    if let Ok(streamed) = decode_palette_tile(
        ScalarKernel,
        pal_has_alpha,
        pal_slice,
        n_colors,
        packed,
        dst,
        false,
    ) {
        assert!(!streamed);
        // SAFETY: `decode_palette_tile` initialized all `tw * th` pixels on `Ok`.
        let px0 = unsafe { dst_buf[0].assume_init() };
        assert_decoded_palette_px0(
            pal_has_alpha,
            pal_slice,
            n_colors,
            usize::from(packed[0] & 0x0F),
            px0,
        );
    }
}

#[kani::proof]
#[kani::unwind(6)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_decode_palette_tile_8bpp_bounds() {
    // Verifies 8-bpp validation across the full symbolic `17..=256` color
    // domain and row-by-row `decode_palette_8bpp_row` bounds/lookup without
    // unwinding the 256-entry `init_palette_lut8` tail zero-fill loop.
    let tw: usize = if kani::any() { 1 } else { 2 };
    let th: usize = if kani::any() { 1 } else { 2 };
    let n_px = tw * th;
    let n_colors: usize = kani::any();
    kani::assume((17..=MAX_PALETTE_COLORS).contains(&n_colors));
    let packed_arr: [u8; 4] = [kani::any(), kani::any(), kani::any(), kani::any()];
    let packed = &packed_arr[..n_px];

    let mut lut = [0u32; MAX_PALETTE_COLORS];
    let b0 = packed[0];
    let expected_px0 = u32::from_ne_bytes([b0, b0.wrapping_add(1), b0.wrapping_add(2), 0xFF]);
    lut[usize::from(b0)] = expected_px0;

    if validate_palette_packed(ScalarKernel, n_colors, packed, n_px).is_ok() {
        assert!(usize::from(b0) < n_colors);
        let mut dst_buf = [MaybeUninit::<Vec4u8>::uninit(); 4];
        let mut dst = TileViewMut::from_slice(&mut dst_buf[..n_px], tw, th, tw);
        let mut idx_pos = 0usize;
        for ry in 0..th {
            let dst_row = dst.row_mut(ry);
            // SAFETY: `validate_palette_packed` verified `packed` has length `tw * th`.
            unsafe {
                ScalarKernel.decode_palette_8bpp_row::<false>(
                    &lut,
                    &packed[idx_pos..idx_pos + tw],
                    dst_row,
                );
            }
            idx_pos += tw;
        }
        assert_eq!(idx_pos, n_px);
        // SAFETY: All `tw * th` pixels were initialized by `decode_palette_8bpp_row`.
        let px0 = unsafe { dst_buf[0].assume_init() };
        assert_eq!(
            px0,
            Vec4u8(b0, b0.wrapping_add(1), b0.wrapping_add(2), 0xFF)
        );
    }
}

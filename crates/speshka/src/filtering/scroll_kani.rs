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

//! Kani bounded model-checking proofs for 2D scroll/blit bounds on both
//! 32-bit (`wasm32`) and 64-bit targets (`SB5`), `band_bound` partitioning,
//! `copy_row_plan` direction safety, and `apply_copy_rect_in_place` exactness.

use super::apply_copy_rect_in_place;
use super::band_bound;
use super::copy_row_plan;
use super::strip_step_x;
use crate::format::CopyRect;

#[kani::proof]
fn verify_copy_rect_bounds_32_64_bit() {
    // Explicit 32-bit (`u32` / `wasm32`) and 64-bit (`usize`) checked byte
    // arithmetic for every in-bounds `CopyRect` inside a validated `wl_shm`
    // buffer (`height * stride <= i32::MAX - 63`), covering representative
    // strides up to 32768 px AND full symbolic `u32` height up to the exact
    // `i32::MAX - 63` ceiling (`SB5`).
    let stride_px: u32 = match kani::any::<u8>() & 7 {
        0 => 1,
        1 => 3,
        2 => 255,
        3 => 256,
        4 => 1920,
        5 => 4096,
        6 => 16_384,
        _ => 32_768,
    };
    let stride_u32 = stride_px * 4;
    let max_h = ((i32::MAX - 63) as u32) / stride_u32;
    let width: u32 = kani::any();
    let height: u32 = kani::any();
    kani::assume(width >= 1 && width <= stride_px);
    kani::assume(height >= 1 && height <= max_h);
    let buf_bytes = height * stride_u32;
    assert!(buf_bytes <= (i32::MAX - 63) as u32);

    let src_x: u32 = kani::any();
    let src_y: u32 = kani::any();
    let dst_x: u32 = kani::any();
    let dst_y: u32 = kani::any();
    let w: u32 = kani::any();
    let h: u32 = kani::any();
    kani::assume(w >= 1 && h >= 1);
    kani::assume(src_x != dst_x || src_y != dst_y);
    kani::assume(src_x <= width && w <= width - src_x);
    kani::assume(dst_x <= width && w <= width - dst_x);
    kani::assume(src_y <= height && h <= height - src_y);
    kani::assume(dst_y <= height && h <= height - dst_y);

    let src_x_32 = src_x.checked_mul(4).expect("32-bit src_x overflow");
    let dst_x_32 = dst_x.checked_mul(4).expect("32-bit dst_x overflow");
    let row_b_32 = w.checked_mul(4).expect("32-bit row_bytes overflow");
    assert!(
        src_x_32
            .checked_add(row_b_32)
            .is_some_and(|e| e <= stride_u32)
    );
    assert!(
        dst_x_32
            .checked_add(row_b_32)
            .is_some_and(|e| e <= stride_u32)
    );
    let max_y_end = src_y
        .max(dst_y)
        .checked_add(h)
        .expect("32-bit y_end overflow");
    assert!(
        max_y_end
            .checked_mul(stride_u32)
            .is_some_and(|e| e <= buf_bytes)
    );
}

#[kani::proof]
fn verify_copy_row_plan_bounds_and_step() {
    let stride_px: u32 = match kani::any::<u8>() & 3 {
        0 => 1,
        1 => 256,
        2 => 1920,
        _ => 16_384,
    };
    let stride = (stride_px as usize) * 4;
    let max_h = ((i32::MAX - 63) as u32) / (stride_px * 4);
    let width: u32 = kani::any();
    let height: u32 = kani::any();
    kani::assume(width >= 1 && width <= stride_px);
    kani::assume(height >= 1 && height <= max_h);

    let cr = CopyRect {
        src_x: kani::any(),
        src_y: kani::any(),
        dst_x: kani::any(),
        dst_y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    kani::assume(cr.w >= 1 && cr.h >= 1);
    kani::assume(cr.src_x != cr.dst_x || cr.src_y != cr.dst_y);
    kani::assume(cr.src_x <= width && cr.w <= width - cr.src_x);
    kani::assume(cr.dst_x <= width && cr.w <= width - cr.dst_x);
    kani::assume(cr.src_y <= height && cr.h <= height - cr.src_y);
    kani::assume(cr.dst_y <= height && cr.h <= height - cr.dst_y);

    let src_x_b = (cr.src_x as usize) * 4;
    let dst_x_b = (cr.dst_x as usize) * 4;
    let row_b = (cr.w as usize) * 4;
    let disjoint = !cr.src_rect().overlaps(cr.dst_rect());
    let rev = !disjoint && cr.dst_y > cr.src_y;
    let (rows, row_len, first_src, first_dst, step) = copy_row_plan(
        stride,
        src_x_b,
        dst_x_b,
        row_b,
        cr.src_y as usize,
        cr.dst_y as usize,
        cr.h as usize,
        rev,
        disjoint,
    );
    assert!(rows >= 1 && row_len >= 4);
    assert!(first_src < height as usize && first_dst < height as usize);
    if rows == 1 {
        if cr.h == 1 {
            assert_eq!(row_len, row_b);
        } else {
            assert_eq!(src_x_b, 0);
            assert_eq!(dst_x_b, 0);
            assert_eq!(row_b, stride);
            assert_eq!(row_len, (cr.h as usize) * stride);
        }
    } else {
        assert_eq!(rows, cr.h as usize);
        assert_eq!(step.unsigned_abs(), stride);
    }
}

#[kani::proof]
fn verify_band_bound_partition_and_strip_step_x() {
    // `band_bound` partitions `0..total` monotonically across `n` bands
    // (tested over full `u16` totals with representative `n in 1..=64` plus
    // `u32::MAX` boundary totals without 64-bit symbolic division blowup).
    let total: usize = kani::any::<u16>() as usize;
    let n: usize = match kani::any::<u8>() & 7 {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 7,
        5 => 16,
        6 => 32,
        _ => 64,
    };
    let idx: usize = kani::any();
    kani::assume(idx < n);
    assert_eq!(band_bound(0, total, n), 0);
    assert_eq!(band_bound(n, total, n), total);
    let b0 = band_bound(idx, total, n);
    let b1 = band_bound(idx + 1, total, n);
    assert!(b0 <= b1 && b1 <= total);
    assert!(b1 - b0 <= total / n + 1);
    assert_eq!(band_bound(n, u32::MAX as usize, n), u32::MAX as usize);

    // `strip_step_x` stays strictly positive across all widths.
    let w_usize: usize = kani::any();
    let sx = strip_step_x(w_usize);
    assert!(sx == 128 || sx == 240);
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_apply_copy_rect_in_place_exact_semantics() {
    // Exhaustively verify overlapping and disjoint 2D blits on a symbolic
    // 3x3 RGBA buffer (with arbitrary stride padding `>= w * 4`) against a
    // clean reference snapshot.
    let w: u32 = kani::any();
    let h: u32 = kani::any();
    let stride_px: usize = kani::any();
    kani::assume((1..=3).contains(&w) && (1..=3).contains(&h));
    kani::assume(stride_px >= w as usize && stride_px <= 3);
    let stride = stride_px * 4;

    let cr = CopyRect {
        src_x: kani::any(),
        src_y: kani::any(),
        dst_x: kani::any(),
        dst_y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    kani::assume(cr.w <= w && cr.h <= h);
    kani::assume(cr.src_x <= w && cr.dst_x <= w && cr.src_y <= h && cr.dst_y <= h);
    kani::assume(cr.src_x + cr.w <= w && cr.dst_x + cr.w <= w);
    kani::assume(cr.src_y + cr.h <= h && cr.dst_y + cr.h <= h);

    // Distinct per-pixel tag values keep every pixel uniquely identifiable
    // while avoiding 512 unconstrained data bits inside `copy_within`.
    let orig: [u8; 36] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
    ];
    let mut buf = orig;
    let total_bytes = (h as usize) * stride;
    apply_copy_rect_in_place(&mut buf[..total_bytes], stride, cr);

    let py: u32 = kani::any();
    let px: u32 = kani::any();
    kani::assume(py < h && px < w);
    let dst_off = (py as usize) * stride + (px as usize) * 4;
    let inside_dst =
        px >= cr.dst_x && px < cr.dst_x + cr.w && py >= cr.dst_y && py < cr.dst_y + cr.h;
    if inside_dst && cr.w > 0 && cr.h > 0 {
        let sy = cr.src_y + (py - cr.dst_y);
        let sx = cr.src_x + (px - cr.dst_x);
        let src_off = (sy as usize) * stride + (sx as usize) * 4;
        assert_eq!(buf[dst_off..dst_off + 4], orig[src_off..src_off + 4]);
    } else {
        assert_eq!(buf[dst_off..dst_off + 4], orig[dst_off..dst_off + 4]);
    }
}

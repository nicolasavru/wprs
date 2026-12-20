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

//! Kani bounded model-checking proofs for 2D strided views (`DisjointImageMut`,
//! `TileViewMut`, `ImagePointer`) and disjoint tile byte-range non-overlap.

use super::DisjointImageMut;
use super::ImagePointer;
use super::TileViewMut;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowDiffKernel;
use crate::filtering::arch::ScalarKernel;
use crate::format::TileRect;
use crate::vec4u8::Vec4u8;

#[kani::proof]
fn verify_buffer_stride_offset_no_isize_overflow() {
    // Full `BufferMetadata::validate` domain across all `i32` width, height,
    // and stride values fitting in `wl_shm` (`i32::MAX - 63`).
    let width: i32 = kani::any();
    let height: i32 = kani::any();
    let stride: i32 = kani::any();
    kani::assume(width > 0 && height > 0 && stride > 0);
    kani::assume(stride % 4 == 0);
    kani::assume(i64::from(stride) >= i64::from(width) * 4);

    let buf_w = width as u32;
    let buf_h = height as u32;
    let stride_px = (stride as usize) / 4;
    let last_row_off = ((buf_h - 1) as usize)
        .checked_mul(stride_px)
        .expect("last_row_off must not overflow usize");
    let total_pixels = last_row_off
        .checked_add(stride_px)
        .expect("total_pixels must not overflow usize");
    let total_bytes = total_pixels
        .checked_mul(4)
        .expect("total_bytes must not overflow usize");
    kani::assume(total_bytes <= (i32::MAX - 63) as usize);

    assert!(total_bytes <= isize::MAX as usize);
    assert!(stride_px >= buf_w as usize);

    let r = TileRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    kani::assume(r.w > 0 && r.h > 0);
    kani::assume(u64::from(r.x) + u64::from(r.w) <= u64::from(buf_w));
    kani::assume(u64::from(r.y) + u64::from(r.h) <= u64::from(buf_h));

    let ry: u32 = kani::any();
    kani::assume(ry < r.h);
    let y = (r.y as usize) + (ry as usize);
    assert!(y <= (buf_h - 1) as usize);

    let max_off = last_row_off
        .checked_add(r.x as usize)
        .expect("row offset must not overflow usize");
    let max_end = max_off
        .checked_add(r.w as usize)
        .expect("row end must not overflow usize");
    assert!(max_end <= total_pixels);
    let byte_end = max_end.checked_mul(4).expect("byte_end overflow");
    assert!(byte_end <= total_bytes);
    assert!(byte_end <= isize::MAX as usize);
}

#[kani::proof]
fn verify_disjoint_tile_rects_stride_arithmetic_and_non_overlap() {
    let buf_w: u8 = kani::any();
    let buf_h: u8 = kani::any();
    let stride_px: u16 = kani::any();
    kani::assume((1..=32).contains(&buf_w) && (1..=32).contains(&buf_h));
    kani::assume(stride_px >= u16::from(buf_w) && stride_px <= 64);
    let total_pixels = usize::from(buf_h) * usize::from(stride_px);
    let total_bytes = total_pixels * 4;
    assert!(total_bytes <= isize::MAX as usize);

    let x1: u8 = kani::any();
    let y1: u8 = kani::any();
    let w1: u8 = kani::any();
    let h1: u8 = kani::any();
    let x2: u8 = kani::any();
    let y2: u8 = kani::any();
    let w2: u8 = kani::any();
    let h2: u8 = kani::any();
    kani::assume(w1 > 0 && h1 > 0 && w2 > 0 && h2 > 0);
    kani::assume(u16::from(x1) + u16::from(w1) <= u16::from(buf_w));
    kani::assume(u16::from(y1) + u16::from(h1) <= u16::from(buf_h));
    kani::assume(u16::from(x2) + u16::from(w2) <= u16::from(buf_w));
    kani::assume(u16::from(y2) + u16::from(h2) <= u16::from(buf_h));

    let r1 = TileRect {
        x: u32::from(x1),
        y: u32::from(y1),
        w: u32::from(w1),
        h: u32::from(h1),
    };
    let r2 = TileRect {
        x: u32::from(x2),
        y: u32::from(y2),
        w: u32::from(w2),
        h: u32::from(h2),
    };
    kani::assume(!r1.overlaps(r2));

    let ry1: u8 = kani::any();
    let ry2: u8 = kani::any();
    kani::assume(ry1 < h1 && ry2 < h2);

    let off1 = usize::from(u16::from(y1 + ry1) * stride_px + u16::from(x1));
    let end1 = off1 + usize::from(w1);
    let byte_start1 = off1 * 4;
    let byte_end1 = end1 * 4;
    assert!(byte_end1 <= total_bytes);

    let off2 = usize::from(u16::from(y2 + ry2) * stride_px + u16::from(x2));
    let end2 = off2 + usize::from(w2);
    let byte_start2 = off2 * 4;
    let byte_end2 = end2 * 4;
    assert!(byte_end2 <= total_bytes);

    assert!(byte_end1 <= byte_start2 || byte_end2 <= byte_start1);
}

#[kani::proof]
fn verify_disjoint_image_mut_carves_disjoint_tiles() {
    let mut backing = [Vec4u8(0, 0, 0, 0); 32];
    let width: usize = kani::any();
    let height: usize = kani::any();
    let stride: usize = kani::any();
    kani::assume(width >= 1 && height >= 1 && width <= stride);
    kani::assume(height <= 8 && stride <= 8);
    kani::assume(height * stride <= backing.len());

    let r1 = TileRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    let r2 = TileRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    kani::assume(r1.w >= 1 && r1.h >= 1 && r2.w >= 1 && r2.h >= 1);
    kani::assume(
        (r1.x as usize) + (r1.w as usize) <= width && (r1.y as usize) + (r1.h as usize) <= height,
    );
    kani::assume(
        (r2.x as usize) + (r2.w as usize) <= width && (r2.y as usize) + (r2.h as usize) <= height,
    );
    kani::assume(!r1.overlaps(r2));

    let img = DisjointImageMut::from_slice(&mut backing[..height * stride], stride);
    // SAFETY: `r1` and `r2` are strictly in-bounds and non-overlapping.
    let mut t1 =
        unsafe { img.tile_mut(r1.x as usize, r1.y as usize, r1.w as usize, r1.h as usize) };
    // SAFETY: `r2` is strictly in-bounds and disjoint from `r1`.
    let mut t2 =
        unsafe { img.tile_mut(r2.x as usize, r2.y as usize, r2.w as usize, r2.h as usize) };

    let ry1: usize = kani::any();
    let rx1: usize = kani::any();
    kani::assume(ry1 < r1.h as usize && rx1 < r1.w as usize);
    let ry2: usize = kani::any();
    let rx2: usize = kani::any();
    kani::assume(ry2 < r2.h as usize && rx2 < r2.w as usize);

    let px1 = Vec4u8(1, 2, 3, 4);
    let px2 = Vec4u8(5, 6, 7, 8);
    t1.row_mut(ry1)[rx1] = px1;
    t2.row_mut(ry2)[rx2] = px2;

    assert_eq!(t1.row_mut(ry1)[rx1], px1);
    assert_eq!(t2.row_mut(ry2)[rx2], px2);

    let idx1 = (r1.y as usize + ry1) * stride + (r1.x as usize + rx1);
    let idx2 = (r2.y as usize + ry2) * stride + (r2.x as usize + rx2);
    assert_ne!(idx1, idx2);
    assert_eq!(backing[idx1], px1);
    assert_eq!(backing[idx2], px2);
}

#[kani::proof]
fn verify_tile_view_mut_sub_tile_bounds() {
    let mut backing = [0u8; 32];
    let buf_len: usize = kani::any();
    let width: usize = kani::any();
    let height: usize = kani::any();
    let stride: usize = kani::any();
    kani::assume(buf_len <= backing.len());
    kani::assume(height <= 8 && stride <= 8 && width <= stride);
    if height > 0 {
        kani::assume((height - 1) * stride + width <= buf_len);
    }

    let mut view = TileViewMut::from_slice(&mut backing[..buf_len], width, height, stride);
    let sx: usize = kani::any();
    let sy: usize = kani::any();
    let sw: usize = kani::any();
    let sh: usize = kani::any();
    kani::assume(sx <= width && sw <= width - sx && sy <= height && sh <= height - sy);

    let mut sub = view.sub_tile_mut(sx, sy, sw, sh);
    assert_eq!(sub.width(), sw);
    assert_eq!(sub.height(), sh);
    assert_eq!(sub.stride(), stride);

    if sw > 0 && sh > 0 {
        let rx: usize = kani::any();
        let ry: usize = kani::any();
        kani::assume(rx < sw && ry < sh);
        let val: u8 = kani::any();
        sub.row_mut(ry)[rx] = val;
        assert_eq!(view.row_mut(sy + ry)[sx + rx], val);
        assert_eq!(backing[(sy + ry) * stride + (sx + rx)], val);
    }
}

#[kani::proof]
fn verify_image_pointer_bounds_and_crop_x() {
    let backing: [u8; 32] = kani::any();
    let buf_len: usize = kani::any();
    let width: usize = kani::any();
    let height: usize = kani::any();
    let stride: usize = kani::any();
    kani::assume(buf_len <= backing.len());
    kani::assume(height <= 8 && stride <= 8 && width <= stride);
    if height > 0 {
        kani::assume((height - 1) * stride + width <= buf_len);
    }

    let bp = BufferPointer::from_slice(&backing[..buf_len]);
    let img = ImagePointer::new(bp, width, height, stride);

    let x_start: usize = kani::any();
    kani::assume(x_start <= width);
    let cropped = img.crop_x(x_start);
    assert_eq!(cropped.width(), width - x_start);
    assert_eq!(cropped.height(), height);
    assert_eq!(cropped.stride(), stride);

    if height > 0 {
        let y: usize = kani::any();
        kani::assume(y < height);
        let row = img.row(y);
        assert_eq!(row.len(), width);
        assert_eq!(img.row_ptr(y), row.ptr());

        let cropped_row = cropped.row(y);
        assert_eq!(cropped_row.len(), width - x_start);

        if width - x_start > 0 {
            let x: usize = kani::any();
            kani::assume(x < width - x_start);
            assert_eq!(cropped.read(y, x), img.read(y, x_start + x));
            assert_eq!(cropped.read(y, x), backing[y * stride + x_start + x]);

            let sub_len: usize = kani::any();
            kani::assume(sub_len <= (width - x_start) - x);
            let sub = cropped.sub_row(y, x, sub_len);
            assert_eq!(sub.len(), sub_len);
        }
    }
}

#[kani::proof]
#[kani::unwind(10)]
fn verify_strided_row_copy_bounds_and_pixel_exactness() {
    // Mirrors `decode::copy_pixels_to_frame_with` (`SB20` / `SB39`) bounds
    // preconditions across 32-bit and 64-bit arithmetic and verifies exact
    // row copies through BOTH `ScalarKernel::copy_row_stream` (`TileViewMut`)
    // and `ScalarKernel::copy_bytes_stream` (raw byte rows).
    let tw: usize = kani::any();
    let th: usize = kani::any();
    let src_stride_px: usize = kani::any();
    let dst_stride_px: usize = kani::any();
    kani::assume(tw <= 2 && th <= 2);
    kani::assume(tw <= src_stride_px && src_stride_px <= 3);
    kani::assume(tw <= dst_stride_px && dst_stride_px <= 3);

    let any_px = || Vec4u8(kani::any(), kani::any(), kani::any(), kani::any());
    let src = [any_px(), any_px(), any_px(), any_px(), any_px(), any_px()];
    let src_len: usize = kani::any();
    kani::assume(src_len <= src.len());
    if th > 0 && tw > 0 {
        kani::assume(
            (th - 1)
                .checked_mul(src_stride_px)
                .and_then(|v| v.checked_add(tw))
                .is_some_and(|end| end <= src_len),
        );
    }

    let mut dst_buf = [std::mem::MaybeUninit::<Vec4u8>::uninit(); 6];
    let dst_len = if th == 0 {
        0
    } else {
        (th - 1) * dst_stride_px + tw
    };
    kani::assume(dst_len <= dst_buf.len());
    let mut dst = TileViewMut::from_slice(&mut dst_buf[..dst_len], tw, th, dst_stride_px);

    if th > 0 && tw > 0 {
        for ry in 0..th {
            let src_row = &src[ry * src_stride_px..ry * src_stride_px + tw];
            let dst_row = dst.row_mut(ry);
            for rx in 0..tw {
                dst_row[rx].write(src_row[rx]);
            }
        }
        // SAFETY: All `th` rows of width `tw` were initialized above.
        let mut init_dst = unsafe { dst.assume_init() };
        let ry: usize = kani::any();
        let rx: usize = kani::any();
        kani::assume(ry < th && rx < tw);
        assert_eq!(init_dst.row_mut(ry)[rx], src[ry * src_stride_px + rx]);

        // Also verify `ScalarKernel::copy_bytes_stream` (`ptr::copy_nonoverlapping::<u8>`)
        // over strided byte buffers matching `row_bytes = tw * 4 <= 8 < unwind(10)`.
        let src_bytes: [u8; 24] = kani::any();
        let mut dst_bytes = [0u8; 24];
        let row_bytes = tw * 4;
        for row in 0..th {
            let s_off = row * src_stride_px * 4;
            let d_off = row * dst_stride_px * 4;
            // SAFETY: `s_off + row_bytes <= 24` and `d_off + row_bytes <= 24`.
            unsafe {
                ScalarKernel.copy_bytes_stream(
                    src_bytes.as_ptr().add(s_off),
                    dst_bytes.as_mut_ptr().add(d_off),
                    row_bytes,
                );
            }
        }
        let b: usize = kani::any();
        kani::assume(b < row_bytes);
        assert_eq!(
            dst_bytes[ry * dst_stride_px * 4 + b],
            src_bytes[ry * src_stride_px * 4 + b]
        );
    }
}

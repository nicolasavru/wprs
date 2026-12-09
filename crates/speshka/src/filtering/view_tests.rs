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

use std::mem::MaybeUninit;
use std::thread;

use super::DisjointImageMut;
use super::ImagePointer;
use super::SyncConstBuf;
use super::TileViewMut;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::scroll::STRIP_W;
use crate::vec4u8::Vec4u8;

#[test]
fn disjoint_image_mut_parallel_tiles_and_assume_init() {
    const W: usize = 16;
    const H: usize = 8;
    const STRIDE: usize = 20;
    let mut backing = vec![MaybeUninit::<Vec4u8>::uninit(); H * STRIDE];
    let img = DisjointImageMut::from_uninit_slice(&mut backing, STRIDE);

    // Carve four disjoint quadrants and write them concurrently across threads.
    thread::scope(|s| {
        for qy in 0..2 {
            for qx in 0..2 {
                s.spawn(move || {
                    let x0 = qx * (W / 2);
                    let y0 = qy * (H / 2);
                    // SAFETY: The four `(qx, qy)` quadrants are pairwise disjoint
                    // and strictly inside `W x H` with row stride `STRIDE`.
                    let mut tile = unsafe { img.tile_mut(x0, y0, W / 2, H / 2) };
                    for ry in 0..tile.height() {
                        let row = tile.row_mut(ry);
                        for (rx, slot) in row.iter_mut().enumerate() {
                            slot.write(Vec4u8(
                                (x0 + rx) as u8,
                                (y0 + ry) as u8,
                                (qx * 2 + qy) as u8,
                                0xFF,
                            ));
                        }
                    }
                    // SAFETY: Every pixel in this tile was initialized above.
                    let mut init_tile = unsafe { tile.assume_init() };
                    let mut sub = init_tile.sub_tile_mut(1, 1, 2, 2);
                    sub.row_mut(0)[0].3 = 0xAA;
                    sub.row_mut(1)[1].3 = 0xBB;
                });
            }
        }
    });

    for y in 0..H {
        for x in 0..W {
            // SAFETY: Every `(x, y)` in `0..W x 0..H` was initialized by its quadrant thread.
            let px = unsafe { backing[y * STRIDE + x].assume_init() };
            let qx = x / (W / 2);
            let qy = y / (H / 2);
            let lx = x % (W / 2);
            let ly = y % (H / 2);
            let expected_a = match (lx, ly) {
                (1, 1) => 0xAA,
                (2, 2) => 0xBB,
                _ => 0xFF,
            };
            assert_eq!(
                px,
                Vec4u8(x as u8, y as u8, (qx * 2 + qy) as u8, expected_a)
            );
        }
    }
}

#[test]
fn disjoint_image_mut_in_place_const_buf_provenance() {
    let mut buf: Vec<u8> = (0..64u8).collect();
    let dst = DisjointImageMut::from_slice(&mut buf, 16);
    let src = dst.as_const_buf();

    // Copy upper half into lower half concurrently across two disjoint columns
    // using `as_const_buf()` so Stacked Borrows provenance stays valid.
    thread::scope(|s| {
        for col in 0..2 {
            s.spawn(move || {
                let x = col * 8;
                for ry in 0..2 {
                    // SAFETY: Source rows `0..2` and destination rows `2..4` are
                    // disjoint, and the two threads touch disjoint `x` ranges.
                    unsafe {
                        let sptr = src.add(ry * dst.stride() + x);
                        let dptr = dst.row_ptr(ry + 2, x);
                        std::ptr::copy_nonoverlapping(sptr, dptr, 8);
                    }
                }
            });
        }
    });

    assert_eq!(&buf[32..64], &buf[0..32]);
}

#[test]
fn tile_view_mut_copy_row_reborrow_and_zero_dims() {
    let mut raw = [MaybeUninit::<Vec4u8>::uninit(); 12];
    let mut tile = TileViewMut::from_slice(&mut raw, 3, 3, 4);
    assert_eq!(tile.width(), 3);
    assert_eq!(tile.height(), 3);
    assert_eq!(tile.stride(), 4);

    let src_row = [
        Vec4u8(1, 2, 3, 4),
        Vec4u8(5, 6, 7, 8),
        Vec4u8(9, 10, 11, 12),
    ];
    for ry in 0..3 {
        let mut r = tile.reborrow_mut();
        r.row_mut(ry).write_copy_of_slice(&src_row);
    }

    // Zero-height and zero-width sub-tiles must succeed cleanly.
    let z_h = tile.sub_tile_mut(0, 3, 3, 0);
    assert_eq!(z_h.height(), 0);
    let mut z_w = tile.sub_tile_mut(3, 0, 0, 3);
    assert_eq!(z_w.row_mut(2).len(), 0);

    // SAFETY: All 3x3 elements in `tile` were written via `copy_row_from_slice`.
    let mut init = unsafe { tile.assume_init() };
    for ry in 0..3 {
        assert_eq!(init.row_mut(ry), &src_row);
    }
}

#[test]
#[should_panic(expected = "exceeds slice length")]
fn tile_view_mut_rejects_short_slice() {
    let mut buf = [0u8; 10];
    let _ = TileViewMut::from_slice(&mut buf, 4, 3, 4);
}

#[test]
#[should_panic(expected = "exceeds stride")]
fn tile_view_mut_rejects_width_exceeding_stride() {
    let mut buf = [0u8; 32];
    let _ = TileViewMut::from_slice(&mut buf, 5, 2, 4);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn tile_view_mut_rejects_oob_row() {
    let mut buf = [0u8; 16];
    let mut tile = TileViewMut::from_contiguous_slice(&mut buf, 4, 4);
    let _ = tile.row_mut(4);
}

#[test]
fn image_pointer_rows_sub_rows_strips_and_reads() {
    const W: usize = 32;
    const H: usize = 4;
    const STRIDE: usize = 40;
    let pixels: Vec<Vec4u8> = (0..H * STRIDE)
        .map(|i| Vec4u8((i & 0xFF) as u8, ((i >> 8) & 0xFF) as u8, 7, 0xFF))
        .collect();
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` stays live and immutable for the duration of the test.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let img = ImagePointer::new(bp, W, H, STRIDE);

    assert_eq!(img.width(), W);
    assert_eq!(img.height(), H);
    assert_eq!(img.stride(), STRIDE);
    assert_eq!(img.as_ptr(), pixels.as_ptr());

    for y in 0..H {
        assert_eq!(img.row(y).len(), W);
        assert_eq!(img.row(y).ptr(), img.row_ptr(y));
        let sub = img.sub_row(y, 5, 11);
        assert_eq!(sub.len(), 11);
        // SAFETY: `y * STRIDE + 5` is strictly inside `pixels`.
        assert_eq!(sub.ptr(), unsafe { pixels.as_ptr().add(y * STRIDE + 5) });
        assert_eq!(img.read(y, 17), pixels[y * STRIDE + 17]);

        let strip = img.strip_ptr(y, W - STRIP_W);
        // SAFETY: `strip_ptr` validated `W - STRIP_W + STRIP_W <= W` and `y < H`.
        assert_eq!(unsafe { strip.read() }, pixels[y * STRIDE + (W - STRIP_W)]);
    }

    // Horizontal crop preserves row semantics and stride.
    let cropped = img.crop_x(6);
    assert_eq!(cropped.width(), W - 6);
    assert_eq!(cropped.height(), H);
    assert_eq!(cropped.stride(), STRIDE);
    for y in 0..H {
        assert_eq!(cropped.read(y, 3), pixels[y * STRIDE + 9]);
        assert_eq!(cropped.row(y).len(), W - 6);
        assert_eq!(cropped.row(y).ptr(), img.sub_row(y, 6, W - 6).ptr());
    }

    // `SyncConstBuf::from_slice` round-trip.
    let scb = SyncConstBuf::from_slice(&pixels);
    // SAFETY: Index 41 is in bounds of `pixels`.
    assert_eq!(unsafe { scb.add(41).read() }, pixels[41]);
}

#[test]
#[should_panic(expected = "exceeds buffer length")]
fn image_pointer_rejects_short_buffer() {
    let pixels = [Vec4u8(0, 0, 0, 0); 15];
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` stays live for the call.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let _ = ImagePointer::new(bp, 4, 4, 4);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn image_pointer_strip_ptr_rejects_oob_x() {
    let pixels = [Vec4u8(0, 0, 0, 0); 64];
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` stays live for the call.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let img = ImagePointer::new(bp, 20, 2, 20);
    let _ = img.strip_ptr(0, 20 - STRIP_W + 1);
}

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
use super::EncodeImage;
use super::ImagePointer;
use super::OwnedImagePointer;
use crate::buffer_pointer::BufferPointer;
use crate::serialization::framing::TileRect;
use crate::vec4u8::Vec4u8;

#[test]
fn disjoint_image_mut_parallel_tiles_and_sub_tiles() {
    const W: usize = 16;
    const H: usize = 8;
    const STRIDE: usize = 20;
    let mut backing = vec![Vec4u8(0, 0, 0, 0); H * STRIDE];
    let img = DisjointImageMut::from_slice(&mut backing, STRIDE);
    assert_eq!(img.stride(), STRIDE);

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
                    assert_eq!(tile.width(), W / 2);
                    assert_eq!(tile.height(), H / 2);
                    assert_eq!(tile.stride(), STRIDE);
                    // SAFETY: `(x0, y0)` is in bounds of `img`.
                    assert_eq!(tile.as_mut_ptr(), unsafe { img.row_ptr(y0, x0) });
                    for ry in 0..tile.height() {
                        let row = tile.row_mut(ry);
                        for (rx, slot) in row.iter_mut().enumerate() {
                            *slot =
                                Vec4u8((x0 + rx) as u8, (y0 + ry) as u8, (qx * 2 + qy) as u8, 0xFF);
                        }
                    }
                    let mut sub = tile.sub_tile_mut(1, 1, 2, 2);
                    sub.row_mut(0)[0].3 = 0xAA;
                    sub.row_mut(1)[1].3 = 0xBB;

                    // Zero-height and zero-width sub-tiles must succeed cleanly.
                    let z_h = tile.sub_tile_mut(0, H / 2, W / 2, 0);
                    assert_eq!(z_h.height(), 0);
                    let mut z_w = tile.sub_tile_mut(W / 2, 0, 0, H / 2);
                    assert_eq!(z_w.row_mut(H / 2 - 1).len(), 0);
                });
            }
        }
    });

    for y in 0..H {
        for x in 0..W {
            let px = backing[y * STRIDE + x];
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
fn disjoint_image_mut_parallel_row_mut_and_readback_provenance() {
    let mut backing = vec![0u8; 64];
    let img = DisjointImageMut::from_slice(&mut backing, 16);

    // Two threads write strictly disjoint halves via `row_mut`, then read back
    // their own pixels via `BufferPointer` derived from `img.as_ptr()` (mirroring
    // full-frame shadow copy + encode).
    thread::scope(|s| {
        for half in 0..2 {
            s.spawn(move || {
                let y0 = half * 2;
                for ry in 0..2 {
                    // SAFETY: Rows `[y0, y0 + 2)` are in bounds and disjoint between threads.
                    let row = unsafe { img.row_mut(y0 + ry, 0, 16) };
                    for (x, dst) in row.iter_mut().enumerate() {
                        *dst = ((y0 + ry) * 16 + x) as u8;
                    }
                }
                let ptr = img.as_ptr();
                // SAFETY: `backing` is live for `64` bytes and this thread exclusively
                // accesses rows `[y0, y0 + 2)` after the `&mut [u8]` borrows above ended.
                let bp = unsafe { BufferPointer::new(&ptr, 64) };
                let view = ImagePointer::new(bp, 16, 4, 16);
                for ry in 0..2 {
                    let row = view.row(y0 + ry);
                    for (x, val) in (&row).into_iter().enumerate() {
                        assert_eq!(val, ((y0 + ry) * 16 + x) as u8);
                    }
                }
            });
        }
    });
}

#[test]
fn disjoint_image_mut_in_place_const_buf_and_uninit_provenance() {
    use std::ptr;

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
                    // disjoint and columns `0..8` and `8..16` are disjoint per thread.
                    unsafe {
                        ptr::copy_nonoverlapping(src.add(ry * 16 + x), dst.row_ptr(2 + ry, x), 8);
                    }
                }
            });
        }
    });
    assert_eq!(&buf[32..64], &buf[0..32]);

    // `from_uninit_slice` writes disjoint bands into uninitialized scratch.
    let mut uninit = vec![MaybeUninit::<u8>::uninit(); 32];
    let u_dst = DisjointImageMut::from_uninit_slice(&mut uninit, 16);
    thread::scope(|s| {
        for row in 0..2 {
            s.spawn(move || {
                for x in 0..16 {
                    // SAFETY: Rows 0 and 1 are disjoint across threads.
                    unsafe {
                        u_dst
                            .row_ptr(row, x)
                            .write(MaybeUninit::new((row * 16 + x) as u8));
                    }
                }
            });
        }
    });
    for (i, slot) in uninit.iter().enumerate() {
        // SAFETY: Every byte was initialized above.
        assert_eq!(unsafe { slot.assume_init() }, i as u8);
    }
}

#[test]
#[should_panic(expected = "out of bounds")]
fn tile_view_mut_rejects_oob_row() {
    let mut buf = [0u8; 16];
    let img = DisjointImageMut::from_slice(&mut buf, 4);
    // SAFETY: `4x4` tile lies inside `buf`.
    let mut tile = unsafe { img.tile_mut(0, 0, 4, 4) };
    let _ = tile.row_mut(4);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn tile_view_mut_rejects_oob_sub_tile() {
    let mut buf = [0u8; 16];
    let img = DisjointImageMut::from_slice(&mut buf, 4);
    // SAFETY: `4x4` tile lies inside `buf`.
    let mut tile = unsafe { img.tile_mut(0, 0, 4, 4) };
    let _ = tile.sub_tile_mut(2, 0, 3, 2);
}

#[test]
fn image_pointer_rows_and_sub_rows() {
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
        let row = img.row(y);
        assert_eq!(row.len(), W);
        // SAFETY: `y * STRIDE` is strictly inside `pixels`.
        assert_eq!(row.ptr(), unsafe { pixels.as_ptr().add(y * STRIDE) });
        assert_eq!(img.row_ptr(y), row.ptr());
        // SAFETY: `y * STRIDE + 4` is strictly inside `pixels`.
        assert_eq!(img.strip_ptr(y, 4), unsafe {
            pixels.as_ptr().add(y * STRIDE + 4)
        });
        assert_eq!(img.read(y, 7), pixels[y * STRIDE + 7]);

        let sub = img.sub_row(y, 5, 11);
        assert_eq!(sub.len(), 11);
        // SAFETY: `y * STRIDE + 5` is strictly inside `pixels`.
        assert_eq!(sub.ptr(), unsafe { pixels.as_ptr().add(y * STRIDE + 5) });
        for (i, px) in (&sub).into_iter().enumerate() {
            assert_eq!(px, pixels[y * STRIDE + 5 + i]);
        }
    }
}

#[test]
#[should_panic(expected = "out of bounds")]
fn image_pointer_rejects_oob_strip_ptr() {
    let pixels = [Vec4u8(0, 0, 0, 0); 64];
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` stays live for the call.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let img = ImagePointer::new(bp, 20, 2, 20);
    let _ = img.strip_ptr(0, 5);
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
#[should_panic(expected = "exceeds stride")]
fn image_pointer_rejects_width_exceeding_stride() {
    let pixels = [Vec4u8(0, 0, 0, 0); 32];
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` stays live for the call.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let _ = ImagePointer::new(bp, 5, 2, 4);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn image_pointer_rejects_oob_sub_row() {
    let pixels = [Vec4u8(0, 0, 0, 0); 32];
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` stays live for the call.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let img = ImagePointer::new(bp, 8, 4, 8);
    let _ = img.sub_row(0, 6, 3);
}

#[test]
fn owned_image_pointer_rect_scope_and_rows_in_rect_miri_safe() {
    const STRIDE: usize = 11;
    const H: usize = 6;
    let rect = TileRect {
        x: 3,
        y: 2,
        w: 5,
        h: 3,
    };
    // Leave pixels outside `rect` uninitialized to verify `OwnedImagePointer::from_raw_rect`
    // and `ImageRows` never form references over or read past sibling uninit regions.
    let mut shadow = vec![MaybeUninit::<Vec4u8>::uninit(); H * STRIDE];
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let y = rect.y as usize + ry;
            let x = rect.x as usize + rx;
            shadow[y * STRIDE + x].write(Vec4u8(x as u8, y as u8, (ry * 7 + rx) as u8, 0xFF));
        }
    }
    let rect_ptr = shadow
        .as_ptr()
        .wrapping_add(rect.y as usize * STRIDE + rect.x as usize)
        .cast::<Vec4u8>();
    // SAFETY: Every pixel inside `rect` was initialized above, `shadow` stays
    // live and unmutated for the scope, and `rect_ptr` is aligned for `Vec4u8`.
    let owned = unsafe { OwnedImagePointer::from_raw_rect(rect_ptr, rect, STRIDE) };
    let enc = EncodeImage::Owned(owned);
    assert_eq!(enc.origin(), (rect.x, rect.y));

    let sub = TileRect {
        x: 4,
        y: 3,
        w: 4,
        h: 2,
    };
    let (local_img, local_rect) = enc.view_rect(sub);
    assert_eq!(
        local_rect,
        TileRect {
            x: 1,
            y: 1,
            w: 4,
            h: 2
        }
    );

    let mut rows = local_img.rows_in_rect(local_rect);
    assert_eq!(rows.len(), 2);
    let mut ry = 0usize;
    while let Some(row) = rows.next() {
        assert_eq!(rows.len(), 1 - ry);
        assert_eq!(row.len(), 4);
        for (rx, px) in (&row).into_iter().enumerate() {
            assert_eq!(px.0, (sub.x as usize + rx) as u8);
            assert_eq!(px.1, (sub.y as usize + ry) as u8);
        }
        ry += 1;
    }
    assert_eq!(ry, 2);
}

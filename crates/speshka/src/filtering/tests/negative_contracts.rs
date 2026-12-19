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

//! Negative contract tests verifying that short slices, invalid palette color
//! counts (`n_colors <= 1`), and overflow-prone strides (`stride = 1 << 63`)
//! fail loudly in both debug and `--release` builds.

use std::mem::MaybeUninit;
#[cfg(all(feature = "decode", not(miri)))]
use std::num::NonZeroUsize;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
use crate::filtering::ScalarKernel;
use crate::filtering::arch;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_tile;
#[cfg(all(feature = "decode", not(miri)))]
use crate::filtering::scroll::SlotCopyRegion;
use crate::filtering::scroll::apply_copy_rect_in_place;
#[cfg(all(feature = "decode", not(miri)))]
use crate::filtering::scroll::apply_copy_rect_in_place_parallel;
#[cfg(all(feature = "decode", not(miri)))]
use crate::filtering::scroll::copy_frame_region_parallel;
use crate::filtering::view::TileViewMut;
use crate::format::CopyRect;
#[cfg(all(feature = "decode", not(miri)))]
use crate::format::TileRect;
#[cfg(all(feature = "decode", not(miri)))]
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

const HALF_USIZE_STRIDE: usize = 1usize << (usize::BITS - 1);

fn assert_panics(ctx: &str, f: impl FnOnce()) {
    assert!(
        catch_unwind(AssertUnwindSafe(f)).is_err(),
        "Expected panic for {ctx}."
    );
}

fn check_kernel_short_slice_panics<K: RowKernel>(kernel: K, tier_name: &str) {
    let raw = [Vec4u8(1, 2, 3, 4); 16];
    let p = raw.as_ptr();
    // SAFETY: `raw` remains live for the duration of `check_kernel_short_slice_panics`.
    let bp = unsafe { BufferPointer::new(&p, raw.len()) };

    assert_panics(
        &format!("[{tier_name}] bgra_to_subgreen_bgr3 short dst_bgr"),
        || {
            let mut short_bgr = [0u8; 47];
            let mut alpha = [0u8; 16];
            kernel.bgra_to_subgreen_bgr3::<true>(bp, &mut short_bgr, &mut alpha);
        },
    );
    assert_panics(
        &format!("[{tier_name}] bgra_to_subgreen_bgr3 short dst_alpha"),
        || {
            let mut bgr = [0u8; 48];
            let mut short_alpha = [0u8; 15];
            kernel.bgra_to_subgreen_bgr3::<true>(bp, &mut bgr, &mut short_alpha);
        },
    );
    assert_panics(
        &format!("[{tier_name}] subgreen_bgr3_to_bgra short src_bgr"),
        || {
            let short_bgr = [0u8; 47];
            let alpha = [0u8; 16];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false` has no alignment precondition; the kernel
            // asserts exact slice lengths before any raw pointer access.
            unsafe {
                kernel.subgreen_bgr3_to_bgra::<false, false>(&short_bgr, &alpha, 0, &mut dst);
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] subgreen_bgr3_to_bgra short alpha_row"),
        || {
            let bgr = [0u8; 48];
            let short_alpha = [0u8; 15];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false` has no alignment precondition; the kernel
            // asserts exact slice lengths before any raw pointer access.
            unsafe {
                kernel.subgreen_bgr3_to_bgra::<false, false>(&bgr, &short_alpha, 0, &mut dst);
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] row_up_subgreen_bgr3_to_bgra short prev_bgr"),
        || {
            let filt = [0u8; 48];
            let short_prev = [0u8; 47];
            let mut cur_dec = [0u8; 48];
            let alpha = [0u8; 16];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false` has no alignment precondition; the kernel
            // asserts exact slice lengths before any raw pointer access.
            unsafe {
                kernel.row_up_subgreen_bgr3_to_bgra::<false, false, true>(
                    &filt,
                    &short_prev,
                    &mut cur_dec,
                    &alpha,
                    0,
                    &mut dst,
                );
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] row_up_subgreen_bgr3_to_bgra short cur_dec"),
        || {
            let filt = [0u8; 48];
            let prev = [0u8; 48];
            let mut short_cur_dec = [0u8; 47];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false` has no alignment precondition; the kernel
            // asserts exact slice lengths before any raw pointer access.
            unsafe {
                kernel.row_up_subgreen_bgr3_to_bgra::<false, true, true>(
                    &filt,
                    &prev,
                    &mut short_cur_dec,
                    &[],
                    0xFF,
                    &mut dst,
                );
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] merge_bgrx_alpha_row short src"),
        || {
            let short_src = [Vec4u8(0, 0, 0, 0); 15];
            let alpha = [0u8; 16];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false` has no alignment precondition; the kernel
            // asserts `src.len() == dst.len()` before raw pointer access.
            unsafe {
                kernel.merge_bgrx_alpha_row::<false, false>(&short_src, &alpha, 0, &mut dst);
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] merge_bgrx_alpha_row_in_place short alpha"),
        || {
            let mut pixels = [Vec4u8(0, 0, 0, 0); 16];
            let short_alpha = [0u8; 15];
            kernel.merge_bgrx_alpha_row_in_place::<false>(&mut pixels, &short_alpha, 0);
        },
    );
    assert_panics(&format!("[{tier_name}] row_sub1_inverse short dst"), || {
        let src = [0u8; 32];
        let mut short_dst = [0u8; 31];
        kernel.row_sub1_inverse(&src, &mut short_dst);
    });
    assert_panics(
        &format!("[{tier_name}] pack_palette_indices short packed"),
        || {
            let indices = [0u8; 16];
            let mut short_packed = [0u8; 1];
            kernel.pack_palette_indices(&indices, 2, &mut short_packed);
        },
    );
    assert_panics(
        &format!("[{tier_name}] decode_palette_1bpp_row short packed"),
        || {
            let short_packed = [0u8; 1];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false`; kernel asserts packed slice bounds before reads.
            unsafe {
                kernel.decode_palette_1bpp_row::<false>(
                    Vec4u8(0, 0, 0, 255),
                    Vec4u8(255, 255, 255, 255),
                    &short_packed,
                    0,
                    &mut dst,
                );
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] decode_palette_1bpp_row idx_pos overflow"),
        || {
            let packed = [0u8; 8];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 8];
            // SAFETY: `STREAM = false`; kernel asserts checked addition before reads.
            unsafe {
                kernel.decode_palette_1bpp_row::<false>(
                    Vec4u8(0, 0, 0, 255),
                    Vec4u8(255, 255, 255, 255),
                    &packed,
                    usize::MAX,
                    &mut dst,
                );
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] decode_palette_2bpp_row short packed"),
        || {
            let lut2 = [Vec4u8(0, 0, 0, 255); 4];
            let short_packed = [0u8; 3];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false`; kernel asserts packed slice bounds before reads.
            unsafe {
                kernel.decode_palette_2bpp_row::<false>(&lut2, &short_packed, 0, &mut dst);
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] decode_palette_4bpp_row short packed"),
        || {
            let pal = [0u8; 16 * 4];
            let lut4 = PaletteLut4::from_bytes(true, &pal, 16);
            let short_packed = [0u8; 7];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false`; kernel asserts packed slice bounds before reads.
            unsafe {
                kernel.decode_palette_4bpp_row::<false>(&lut4, &short_packed, 0, &mut dst);
            }
        },
    );
    assert_panics(
        &format!("[{tier_name}] decode_palette_8bpp_row short packed_row"),
        || {
            let lut8 = [0u32; MAX_PALETTE_COLORS];
            let short_packed = [0u8; 15];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false`; kernel asserts `packed_row.len() == dst.len()`.
            unsafe {
                kernel.decode_palette_8bpp_row::<false>(&lut8, &short_packed, &mut dst);
            }
        },
    );
    assert_panics(&format!("[{tier_name}] scan_bimodal_row tw < 2"), || {
        let one = [Vec4u8(1, 2, 3, 255)];
        let one_ptr = one.as_ptr();
        // SAFETY: `one` remains live for this closure.
        let one_bp = unsafe { BufferPointer::new(&one_ptr, 1) };
        let _ = kernel.scan_bimodal_row(one_bp);
    });
}

#[test]
fn test_all_tiers_panic_on_short_slices_in_debug_and_release() {
    struct RunShortSlicePanics(&'static str);

    impl WithRowKernel for RunShortSlicePanics {
        type Output = ();

        fn call<K: RowKernel>(self, kernel: K) {
            check_kernel_short_slice_panics(kernel, self.0);
        }
    }

    check_kernel_short_slice_panics(ScalarKernel, "scalar");
    for &tier in &arch::Tier::supported_tiers() {
        if tier.label() != "scalar" {
            tier.dispatch(RunShortSlicePanics(tier.label()));
        }
    }
}

#[test]
#[should_panic]
fn test_subgreen_bgr3_to_bgra_panics_on_short_slice() {
    struct Trigger;

    impl WithRowKernel for Trigger {
        type Output = ();

        fn call<K: RowKernel>(self, kernel: K) {
            let short_bgr = [0u8; 47];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false`; kernel asserts `src_bgr.len() == dst.len() * 3`.
            unsafe {
                kernel.subgreen_bgr3_to_bgra::<false, true>(&short_bgr, &[], 0xFF, &mut dst);
            }
        }
    }

    arch::Tier::detect().dispatch(Trigger);
}

#[test]
#[should_panic]
fn test_decode_palette_1bpp_panics_on_short_packed_slice() {
    struct Trigger;

    impl WithRowKernel for Trigger {
        type Output = ();

        fn call<K: RowKernel>(self, kernel: K) {
            let short_packed = [0u8; 1];
            let mut dst = [MaybeUninit::<Vec4u8>::uninit(); 16];
            // SAFETY: `STREAM = false`; kernel asserts packed slice bounds before reads.
            unsafe {
                kernel.decode_palette_1bpp_row::<false>(
                    Vec4u8(0, 0, 0, 255),
                    Vec4u8(255, 255, 255, 255),
                    &short_packed,
                    0,
                    &mut dst,
                );
            }
        }
    }

    arch::Tier::detect().dispatch(Trigger);
}

#[test]
#[should_panic]
fn test_palette_lut4_from_bytes_panics_on_n_colors_zero() {
    let pal = [0u8; 16 * 4];
    let _ = PaletteLut4::from_bytes(true, &pal, 0);
}

#[test]
#[should_panic]
fn test_palette_lut4_from_bytes_panics_on_n_colors_one() {
    let pal = [0u8; 16 * 4];
    let _ = PaletteLut4::from_bytes(true, &pal, 1);
}

#[test]
fn test_decode_palette_tile_rejects_n_colors_le_one_without_touching_dst() {
    struct CheckInvalidCount;

    impl WithRowKernel for CheckInvalidCount {
        type Output = ();

        fn call<K: RowKernel>(self, kernel: K) {
            let pal = [0x11u8; 16 * 4];
            let sentinel = Vec4u8(0xAA, 0xBB, 0xCC, 0xDD);
            for n_colors in [0usize, 1, 257] {
                let mut raw = [MaybeUninit::new(sentinel); 16 * 2];
                let view = TileViewMut::from_slice(&mut raw, 16, 2, 16);
                let res = decode_palette_tile(kernel, true, &pal, n_colors, &[], view, false);
                assert!(
                    res.is_err(),
                    "Expected error for invalid n_colors={n_colors}."
                );
                for slot in &raw {
                    // SAFETY: Every slot in `raw` was initialized to `sentinel` above.
                    assert_eq!(unsafe { slot.assume_init() }, sentinel);
                }
            }
        }
    }

    CheckInvalidCount.call(ScalarKernel);
    for &tier in &arch::Tier::supported_tiers() {
        if tier.label() != "scalar" {
            tier.dispatch(CheckInvalidCount);
        }
    }
}

#[test]
#[should_panic(expected = "vertical bounds exceed buffer")]
fn test_apply_copy_rect_in_place_panics_on_half_usize_stride_h2() {
    let mut buf = [0u8; 64];
    apply_copy_rect_in_place(
        &mut buf,
        HALF_USIZE_STRIDE,
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 4,
            h: 2,
        },
    );
}

#[test]
#[should_panic(expected = "vertical bounds exceed buffer")]
fn test_apply_copy_rect_in_place_panics_on_half_usize_stride_shifted_y() {
    let mut buf = [0u8; 64];
    apply_copy_rect_in_place(
        &mut buf,
        HALF_USIZE_STRIDE,
        CopyRect {
            src_x: 0,
            src_y: 2,
            dst_x: 0,
            dst_y: 0,
            w: 4,
            h: 1,
        },
    );
}

#[cfg(all(feature = "decode", not(miri)))]
#[test]
#[should_panic(expected = "vertical bounds exceed buffer")]
fn test_apply_copy_rect_in_place_parallel_panics_on_half_usize_stride() {
    let mut buf = [0u8; 64];
    let mut dec = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    apply_copy_rect_in_place_parallel(
        &mut buf,
        HALF_USIZE_STRIDE,
        CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 0,
            w: 4,
            h: 2,
        },
        &mut dec,
    );
}

#[cfg(all(feature = "decode", not(miri)))]
#[test]
#[should_panic(expected = "vertical bounds exceed buffer")]
fn test_copy_frame_region_parallel_rects_panics_on_half_usize_stride() {
    let src = [0u8; 64];
    let mut dst = [0u8; 64];
    let mut dec = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let rects = [TileRect {
        x: 0,
        y: 0,
        w: 4,
        h: 2,
    }];
    let _ = copy_frame_region_parallel(
        &src,
        &mut dst,
        src.len(),
        HALF_USIZE_STRIDE,
        SlotCopyRegion::Rects(&rects),
        &mut dec,
    );
}

#[cfg(all(feature = "decode", not(miri)))]
#[test]
#[should_panic(expected = "vertical bounds exceed buffer")]
fn test_copy_frame_region_parallel_copy_rects_panics_on_half_usize_stride() {
    let src = [0u8; 64];
    let mut dst = [0u8; 64];
    let mut dec = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let copy_rects = [CopyRect {
        src_x: 0,
        src_y: 0,
        dst_x: 0,
        dst_y: 0,
        w: 4,
        h: 2,
    }];
    let _ = copy_frame_region_parallel(
        &src,
        &mut dst,
        src.len(),
        HALF_USIZE_STRIDE,
        SlotCopyRegion::CopyRects(&copy_rects),
        &mut dec,
    );
}

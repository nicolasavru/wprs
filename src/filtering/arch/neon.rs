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

//! AArch64 NEON row kernels for direct 3-byte `SubGreen(BGR)` AoS filtering.
//!
//! Uses hardware structure load/store (`vld4q_u8`/`vst3q_u8` on encode and
//! `vld3q_u8`/`vst4q_u8` on decode), `vextq_u8` for 3-byte and 1-byte shifts,
//! `vqtbl1q_u8` for 3-byte prefix-sum carry broadcast, and `vabsq_s8` +
//! `vpaddlq_u8`/`vpadalq_u16` for fused signed-byte SAD.
//!
//! # `unsafe` and `#[target_feature]`
//!
//! NEON is architecturally mandatory on AArch64 (ARMv8-A and later), but
//! `std::arch::aarch64` intrinsics carry `#[target_feature(enable = "neon")]`.
//! Per RFC 2396 (stabilized in Rust 1.86), calling such functions requires
//! `unsafe` unless the *caller* also carries a matching `#[target_feature]`
//! annotation — the compilation target's default features alone do not suffice.

use std::arch::aarch64::uint8x8x3_t;
use std::arch::aarch64::uint8x8x4_t;
use std::arch::aarch64::uint8x16_t;
use std::arch::aarch64::uint8x16x3_t;
use std::arch::aarch64::uint8x16x4_t;
use std::arch::aarch64::uint32x4_t;
use std::arch::aarch64::vabsq_s8;
use std::arch::aarch64::vadd_u8;
use std::arch::aarch64::vaddq_u8;
use std::arch::aarch64::vaddq_u32;
use std::arch::aarch64::vaddq_u64;
use std::arch::aarch64::vaddv_u8;
use std::arch::aarch64::vaddvq_s32;
use std::arch::aarch64::vaddvq_u16;
use std::arch::aarch64::vaddvq_u32;
use std::arch::aarch64::vand_u8;
use std::arch::aarch64::vandq_u8;
use std::arch::aarch64::vandq_u32;
use std::arch::aarch64::vbslq_u32;
use std::arch::aarch64::vceqq_u32;
use std::arch::aarch64::vceqzq_u32;
use std::arch::aarch64::vcgeq_u16;
use std::arch::aarch64::vcleq_u16;
use std::arch::aarch64::vcombine_u8;
use std::arch::aarch64::vdup_n_u8;
use std::arch::aarch64::vdupq_laneq_u8;
use std::arch::aarch64::vdupq_laneq_u32;
use std::arch::aarch64::vdupq_n_u8;
use std::arch::aarch64::vdupq_n_u16;
use std::arch::aarch64::vdupq_n_u32;
use std::arch::aarch64::veorq_u32;
use std::arch::aarch64::veorq_u64;
use std::arch::aarch64::vextq_u8;
use std::arch::aarch64::vget_high_u8;
use std::arch::aarch64::vget_low_u8;
use std::arch::aarch64::vget_low_u32;
use std::arch::aarch64::vgetq_lane_u64;
use std::arch::aarch64::vld1_u8;
use std::arch::aarch64::vld1q_u8;
use std::arch::aarch64::vld1q_u16;
use std::arch::aarch64::vld1q_u32;
use std::arch::aarch64::vld3_u8;
use std::arch::aarch64::vld3q_u8;
use std::arch::aarch64::vld4_u8;
use std::arch::aarch64::vld4q_u8;
use std::arch::aarch64::vmaxvq_u32;
use std::arch::aarch64::vminq_u8;
use std::arch::aarch64::vmovn_u16;
use std::arch::aarch64::vmull_high_u32;
use std::arch::aarch64::vmull_u32;
use std::arch::aarch64::vorrq_u8;
use std::arch::aarch64::vorrq_u32;
use std::arch::aarch64::vpaddlq_u8;
use std::arch::aarch64::vqsubq_u8;
use std::arch::aarch64::vqtbl1q_u8;
use std::arch::aarch64::vreinterpretq_s8_u8;
use std::arch::aarch64::vreinterpretq_s32_u32;
use std::arch::aarch64::vreinterpretq_u8_s8;
use std::arch::aarch64::vreinterpretq_u8_u16;
use std::arch::aarch64::vreinterpretq_u8_u32;
use std::arch::aarch64::vreinterpretq_u16_u8;
use std::arch::aarch64::vreinterpretq_u32_u8;
use std::arch::aarch64::vreinterpretq_u32_u64;
use std::arch::aarch64::vreinterpretq_u64_u32;
use std::arch::aarch64::vshlq_n_u8;
use std::arch::aarch64::vshr_n_u8;
use std::arch::aarch64::vshrq_n_u8;
use std::arch::aarch64::vst1_u8;
use std::arch::aarch64::vst1q_u8;
use std::arch::aarch64::vst1q_u32;
use std::arch::aarch64::vst3_u8;
use std::arch::aarch64::vst3q_u8;
use std::arch::aarch64::vst4_u8;
use std::arch::aarch64::vst4q_u8;
use std::arch::aarch64::vsub_u8;
use std::arch::aarch64::vsubq_u8;
use std::arch::aarch64::vsubq_u32;
use std::arch::aarch64::vtrn1q_u32;
use std::arch::aarch64::vtrn1q_u64;
use std::arch::aarch64::vtrn2q_u32;
use std::arch::aarch64::vtrn2q_u64;
use std::arch::aarch64::vtstq_u8;
use std::arch::aarch64::vtstq_u32;
use std::arch::aarch64::vuzp1q_u32;
use std::arch::aarch64::vuzp2q_u32;
use std::arch::aarch64::vzip1q_u8;
use std::arch::aarch64::vzip1q_u16;
use std::mem::MaybeUninit;
use std::ptr;

use super::UnsafeWithRowKernel;
use super::WithRowKernel;
use super::intrinsics::vabdq_u8;
use super::intrinsics::vld2q_u8;
use super::simd_bytes;
use super::simd_bytes::NeonBytes;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::BandRepRowKernel;
use crate::filtering::PaletteKernel;
use crate::filtering::ROW_COST_CAP;
use crate::filtering::RowDiffKernel;
use crate::filtering::band_reprow::SEL_S8_SHARP_MIN_DELTA;
use crate::filtering::band_reprow::SEL_S8_SMALL_MAX_DELTA;
use crate::filtering::band_reprow::SelS8RowCounts;
use crate::filtering::band_reprow::decode_sc_band_tail_cold;
use crate::filtering::band_reprow::encode_sc_band_tail_cold;
use crate::filtering::band_reprow::row_first_diff_x_rgb_scalar;
use crate::filtering::band_reprow::row_last_diff_end_rgb_scalar;
use crate::filtering::band_reprow::rows_eq_rgb_scalar;
use crate::filtering::band_reprow::scan_sel_s8_row_pair_scalar;
use crate::filtering::band_reprow::subgreen_fwd_rgb;
use crate::filtering::band_reprow::valid_row_mask;
use crate::filtering::capped_sad_byte;
use crate::filtering::palette::BIMODAL_SHARP_MIN_DELTA;
use crate::filtering::palette::BIMODAL_SMOOTH_MAX_DELTA;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_1bpp_scalar;
use crate::filtering::palette::decode_palette_2bpp_scalar;
use crate::filtering::palette::decode_palette_4bpp_scalar;
use crate::filtering::palette::decode_palette_8bpp_scalar;
use crate::filtering::palette::pack_palette_indices_scalar;
use crate::filtering::palette::scan_bimodal_row_scalar;
use crate::serialization::framing::TILE_H;
use crate::serialization::framing::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

/// Table indices repeating pixel 3 (`bytes 9, 10, 11`) across all four 3-byte
/// pixel slots inside a 16-byte NEON vector.
const LAST3_TBL: [u8; 16] = [9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9];

/// Max bytes accumulated in a `uint8x16_t` capped-SAD accumulator before
/// folding via `vpaddlq_u8` + `vaddvq_u16` (`31 * ROW_COST_CAP = 248 <= 255`).
const COST_CHUNK_BYTES: usize = ((u8::MAX / ROW_COST_CAP) as usize) * 16;

#[inline]
#[target_feature(enable = "neon")]
fn abs_signed_u8(v: uint8x16_t) -> uint8x16_t {
    // `vabsq_s8(-128)` wraps to `-128` (`0x80`), which reinterpreted as `u8`
    // is `128 == (-128i8).unsigned_abs()`.
    vreinterpretq_u8_s8(vabsq_s8(vreinterpretq_s8_u8(v)))
}

#[derive(Copy, Clone)]
pub(super) struct Kernel(());

#[inline]
#[target_feature(enable = "neon")]
fn hash_strip_neon<const HAS_ALPHA: bool>(
    v0: uint32x4_t,
    v1: uint32x4_t,
    v2: uint32x4_t,
    v3: uint32x4_t,
    rgb_mask: uint32x4_t,
) -> u64 {
    const M: [u32; 16] = crate::filtering::scroll::STRIP_HASH_MULS;
    const M_EVEN_LO: [u32; 4] = [M[0], M[2], M[4], M[6]];
    const M_ODD_LO: [u32; 4] = [M[1], M[3], M[5], M[7]];
    const M_EVEN_HI: [u32; 4] = [M[8], M[10], M[12], M[14]];
    const M_ODD_HI: [u32; 4] = [M[9], M[11], M[13], M[15]];
    let (c0, c1, c2, c3) = if HAS_ALPHA {
        (v0, v1, v2, v3)
    } else {
        (
            vandq_u32(v0, rgb_mask),
            vandq_u32(v1, rgb_mask),
            vandq_u32(v2, rgb_mask),
            vandq_u32(v3, rgb_mask),
        )
    };
    let even_a = vuzp1q_u32(c0, c1);
    let odd_a = vuzp2q_u32(c0, c1);
    let even_b = vuzp1q_u32(c2, c3);
    let odd_b = vuzp2q_u32(c2, c3);
    let me_lo: uint32x4_t = bytemuck::cast(M_EVEN_LO);
    let mo_lo: uint32x4_t = bytemuck::cast(M_ODD_LO);
    let me_hi: uint32x4_t = bytemuck::cast(M_EVEN_HI);
    let mo_hi: uint32x4_t = bytemuck::cast(M_ODD_HI);
    let a0_lo = vmull_u32(vget_low_u32(even_a), vget_low_u32(me_lo));
    let a0_hi = vmull_high_u32(even_a, me_lo);
    let a1_lo = vmull_u32(vget_low_u32(odd_a), vget_low_u32(mo_lo));
    let a1_hi = vmull_high_u32(odd_a, mo_lo);
    let b0_lo = vmull_u32(vget_low_u32(even_b), vget_low_u32(me_hi));
    let b0_hi = vmull_high_u32(even_b, me_hi);
    let b1_lo = vmull_u32(vget_low_u32(odd_b), vget_low_u32(mo_hi));
    let b1_hi = vmull_high_u32(odd_b, mo_hi);
    let t_lo = vaddq_u64(veorq_u64(a0_lo, b0_lo), veorq_u64(a1_lo, b1_lo));
    let t_hi = vaddq_u64(veorq_u64(a0_hi, b0_hi), veorq_u64(a1_hi, b1_hi));
    let folded = veorq_u64(t_lo, t_hi);
    crate::filtering::scroll::finalize_strip_hash(
        vgetq_lane_u64::<0>(folded),
        vgetq_lane_u64::<1>(folded),
    )
}

impl RowDiffKernel for Kernel {
    const STREAM_ALIGN: usize = 1;

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        // SAFETY: `mod neon` is gated on `target_feature = "neon"`; passing
        // `false` avoids requiring 16-byte alignment when `STREAM_ALIGN == 1`
        // (`NeonBytes::storeu` and `store_stream` both emit `vst1q_u8`).
        unsafe { simd_bytes::splat_row::<NeonBytes, false>(dst, pixel) };
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        dst.write_copy_of_slice(src);
    }

    #[inline(always)]
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: Caller guarantees non-overlapping readable `src` and writable `dst`.
        unsafe { ptr::copy_nonoverlapping(src, dst, len) };
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { simd_bytes::diff_and_update_row::<NeonBytes, HAS_ALPHA>(src, shadow) }
    }

    #[inline(always)]
    unsafe fn copy_and_scan_row<const HAS_ALPHA: bool>(
        self,
        src: *const u8,
        dst: *mut u8,
        n_px: usize,
        first_word: u32,
    ) -> (bool, bool) {
        // SAFETY: NEON is architecturally mandatory on AArch64 and caller upholds
        // `src`/`dst` non-overlapping bounds.
        unsafe { simd_bytes::copy_and_scan_row::<NeonBytes, HAS_ALPHA>(src, dst, n_px, first_word) }
    }

    #[inline(always)]
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool> {
        // SAFETY: NEON is mandatory on AArch64; caller guarantees 16 readable pixels.
        unsafe {
            let cp = curr.cast::<u8>();
            let pp = prev.cast::<u8>();
            let c0 = vreinterpretq_u32_u8(vld1q_u8(cp));
            let c1 = vreinterpretq_u32_u8(vld1q_u8(cp.add(16)));
            let c2 = vreinterpretq_u32_u8(vld1q_u8(cp.add(32)));
            let c3 = vreinterpretq_u32_u8(vld1q_u8(cp.add(48)));
            let d0 = veorq_u32(c0, vreinterpretq_u32_u8(vld1q_u8(pp)));
            let d1 = veorq_u32(c1, vreinterpretq_u32_u8(vld1q_u8(pp.add(16))));
            let d2 = veorq_u32(c2, vreinterpretq_u32_u8(vld1q_u8(pp.add(32))));
            let d3 = veorq_u32(c3, vreinterpretq_u32_u8(vld1q_u8(pp.add(48))));
            let diff = vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3));
            let rgb_mask = vdupq_n_u32(0x00FF_FFFF);
            let diff_m = if HAS_ALPHA {
                diff
            } else {
                vandq_u32(diff, rgb_mask)
            };
            if vmaxvq_u32(diff_m) == 0 {
                return None;
            }
            let first = vdupq_laneq_u32::<0>(c0);
            let u = vorrq_u32(
                vorrq_u32(veorq_u32(c0, first), veorq_u32(c1, first)),
                vorrq_u32(veorq_u32(c2, first), veorq_u32(c3, first)),
            );
            let u_m = if HAS_ALPHA { u } else { vandq_u32(u, rgb_mask) };
            Some(vmaxvq_u32(u_m) != 0)
        }
    }

    #[inline(always)]
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>) {
        // SAFETY: NEON is mandatory on AArch64; caller guarantees 16 readable pixels.
        unsafe {
            let cp = curr.cast::<u8>();
            let pp = prev.cast::<u8>();
            let c0 = vreinterpretq_u32_u8(vld1q_u8(cp));
            let c1 = vreinterpretq_u32_u8(vld1q_u8(cp.add(16)));
            let c2 = vreinterpretq_u32_u8(vld1q_u8(cp.add(32)));
            let c3 = vreinterpretq_u32_u8(vld1q_u8(cp.add(48)));
            let d0 = veorq_u32(c0, vreinterpretq_u32_u8(vld1q_u8(pp)));
            let d1 = veorq_u32(c1, vreinterpretq_u32_u8(vld1q_u8(pp.add(16))));
            let d2 = veorq_u32(c2, vreinterpretq_u32_u8(vld1q_u8(pp.add(32))));
            let d3 = veorq_u32(c3, vreinterpretq_u32_u8(vld1q_u8(pp.add(48))));
            let diff = vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3));
            let rgb_mask = vdupq_n_u32(0x00FF_FFFF);
            let diff_m = if HAS_ALPHA {
                diff
            } else {
                vandq_u32(diff, rgb_mask)
            };
            if vmaxvq_u32(diff_m) == 0 {
                return (false, None);
            }
            let first = vdupq_laneq_u32::<0>(c0);
            let u = vorrq_u32(
                vorrq_u32(veorq_u32(c0, first), veorq_u32(c1, first)),
                vorrq_u32(veorq_u32(c2, first), veorq_u32(c3, first)),
            );
            let u_m = if HAS_ALPHA { u } else { vandq_u32(u, rgb_mask) };
            if vmaxvq_u32(u_m) == 0 {
                return (true, None);
            }
            (
                true,
                Some(hash_strip_neon::<HAS_ALPHA>(c0, c1, c2, c3, rgb_mask)),
            )
        }
    }

    #[inline(always)]
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64> {
        // SAFETY: NEON is mandatory on AArch64; caller guarantees 16 readable pixels.
        unsafe {
            let pp = prev.cast::<u8>();
            let p0 = vreinterpretq_u32_u8(vld1q_u8(pp));
            let p1 = vreinterpretq_u32_u8(vld1q_u8(pp.add(16)));
            let p2 = vreinterpretq_u32_u8(vld1q_u8(pp.add(32)));
            let p3 = vreinterpretq_u32_u8(vld1q_u8(pp.add(48)));
            let first = vdupq_laneq_u32::<0>(p0);
            let u = vorrq_u32(
                vorrq_u32(veorq_u32(p0, first), veorq_u32(p1, first)),
                vorrq_u32(veorq_u32(p2, first), veorq_u32(p3, first)),
            );
            let rgb_mask = vdupq_n_u32(0x00FF_FFFF);
            let u_m = if HAS_ALPHA { u } else { vandq_u32(u, rgb_mask) };
            if vmaxvq_u32(u_m) == 0 {
                return None;
            }
            Some(hash_strip_neon::<HAS_ALPHA>(p0, p1, p2, p3, rgb_mask))
        }
    }

    #[inline(always)]
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32 {
        // SAFETY: NEON is mandatory on AArch64; caller guarantees 16 readable pixels.
        unsafe {
            let cp = curr.cast::<u8>();
            let sp = prev_src.cast::<u8>();
            let dp = prev_dst.cast::<u8>();
            let rgb_mask = vdupq_n_u32(0x00FF_FFFF);
            let load4 = |p: *const u8| -> [uint32x4_t; 4] {
                let mut v = [
                    vreinterpretq_u32_u8(vld1q_u8(p)),
                    vreinterpretq_u32_u8(vld1q_u8(p.add(16))),
                    vreinterpretq_u32_u8(vld1q_u8(p.add(32))),
                    vreinterpretq_u32_u8(vld1q_u8(p.add(48))),
                ];
                if !HAS_ALPHA {
                    for slot in &mut v {
                        *slot = vandq_u32(*slot, rgb_mask);
                    }
                }
                v
            };
            let c = load4(cp);
            let ps = load4(sp);
            let eq0 = vceqq_u32(c[0], ps[0]);
            let eq1 = vceqq_u32(c[1], ps[1]);
            let eq2 = vceqq_u32(c[2], ps[2]);
            let eq3 = vceqq_u32(c[3], ps[3]);
            // Each matching lane is `0xFFFF_FFFF` (`-1i32`); negate sum to get count `0..=16`.
            let neg_ok = vaddvq_s32(vreinterpretq_s32_u32(vaddq_u32(
                vaddq_u32(eq0, eq1),
                vaddq_u32(eq2, eq3),
            )));
            if (-neg_ok) < 12 {
                return -4;
            }
            let p0 = load4(dp);
            let m0 = vandq_u32(eq0, veorq_u32(c[0], p0[0]));
            let m1 = vandq_u32(eq1, veorq_u32(c[1], p0[1]));
            let m2 = vandq_u32(eq2, veorq_u32(c[2], p0[2]));
            let m3 = vandq_u32(eq3, veorq_u32(c[3], p0[3]));
            let any_moved = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if vmaxvq_u32(any_moved) != 0 { 3 } else { 0 }
        }
    }

    #[inline(always)]
    fn fence_stream(self) {}
}

#[inline]
fn bgra_to_subgreen_bgr3_impl<const HAS_ALPHA: bool, const SUB_BG: bool>(
    src: BufferPointer<Vec4u8>,
    dst_bgr: &mut [u8],
    dst_alpha: &mut [u8],
    sub_sg: [u8; 3],
) {
    let tw = src.len();
    assert_eq!(dst_bgr.len(), tw * 3);
    assert!(!HAS_ALPHA || dst_alpha.len() == tw);

    let lim = (tw / 16) * 16;
    let mut x = 0usize;
    // SAFETY: NEON is mandatory on AArch64; `x + 16 <= tw` in the main loop
    // and `x + 8 <= tw` in the 8-pixel tail, so all structure loads/stores
    // stay strictly in bounds.
    unsafe {
        let src_base = src.ptr().cast::<u8>();
        let sb16 = vdupq_n_u8(sub_sg[0]);
        let sg16 = vdupq_n_u8(sub_sg[1]);
        let sr16 = vdupq_n_u8(sub_sg[2]);
        while x < lim {
            let px = vld4q_u8(src_base.add(x * 4));
            let mut b = vsubq_u8(px.0, px.1);
            let mut g = px.1;
            let mut r = vsubq_u8(px.2, px.1);
            if SUB_BG {
                b = vsubq_u8(b, sb16);
                g = vsubq_u8(g, sg16);
                r = vsubq_u8(r, sr16);
            }
            vst3q_u8(dst_bgr.as_mut_ptr().add(x * 3), uint8x16x3_t(b, g, r));
            if HAS_ALPHA {
                vst1q_u8(dst_alpha.as_mut_ptr().add(x), px.3);
            }
            x += 16;
        }
        if x + 8 <= tw {
            let px = vld4_u8(src_base.add(x * 4));
            let mut b = vsub_u8(px.0, px.1);
            let mut g = px.1;
            let mut r = vsub_u8(px.2, px.1);
            if SUB_BG {
                b = vsub_u8(b, vdup_n_u8(sub_sg[0]));
                g = vsub_u8(g, vdup_n_u8(sub_sg[1]));
                r = vsub_u8(r, vdup_n_u8(sub_sg[2]));
            }
            vst3_u8(dst_bgr.as_mut_ptr().add(x * 3), uint8x8x3_t(b, g, r));
            if HAS_ALPHA {
                vst1_u8(dst_alpha.as_mut_ptr().add(x), px.3);
            }
            x += 8;
        }
    }
    for (off, (px_chunk, bgr)) in src
        .split_at(x)
        .1
        .array_chunks::<1>()
        .zip(dst_bgr[x * 3..].as_chunks_mut::<3>().0)
        .enumerate()
    {
        let px = px_chunk.get(0);
        let b = px.0.wrapping_sub(px.1);
        let g = px.1;
        let r = px.2.wrapping_sub(px.1);
        if SUB_BG {
            bgr[0] = b.wrapping_sub(sub_sg[0]);
            bgr[1] = g.wrapping_sub(sub_sg[1]);
            bgr[2] = r.wrapping_sub(sub_sg[2]);
        } else {
            bgr[0] = b;
            bgr[1] = g;
            bgr[2] = r;
        }
        if HAS_ALPHA {
            dst_alpha[x + off] = px.3;
        }
    }
}

#[inline]
unsafe fn subgreen_bgr3_to_bgra_impl<
    const STREAM: bool,
    const CONST_ALPHA: bool,
    const ADD_BG: bool,
>(
    src_bgr: &[u8],
    alpha_row: &[u8],
    const_alpha: u8,
    add_sg: [u8; 3],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(src_bgr.len(), tw * 3);
    assert!(CONST_ALPHA || alpha_row.len() == tw);

    let lim = (tw / 16) * 16;
    let mut x = 0usize;
    // SAFETY: NEON is mandatory on AArch64; `x + 16 <= tw` in the main loop
    // and `x + 8 <= tw` in the 8-pixel tail, so all structure loads/stores
    // stay strictly in bounds.
    unsafe {
        let const_a = vdupq_n_u8(const_alpha);
        let ab16 = vdupq_n_u8(add_sg[0]);
        let ag16 = vdupq_n_u8(add_sg[1]);
        let ar16 = vdupq_n_u8(add_sg[2]);
        let dst_base = dst.as_mut_ptr().cast::<u8>();
        while x < lim {
            let bgr = vld3q_u8(src_bgr.as_ptr().add(x * 3));
            let mut db = bgr.0;
            let mut g = bgr.1;
            let mut dr = bgr.2;
            if ADD_BG {
                db = vaddq_u8(db, ab16);
                g = vaddq_u8(g, ag16);
                dr = vaddq_u8(dr, ar16);
            }
            let b = vaddq_u8(db, g);
            let r = vaddq_u8(dr, g);
            let a = if CONST_ALPHA {
                const_a
            } else {
                vld1q_u8(alpha_row.as_ptr().add(x))
            };
            vst4q_u8(dst_base.add(x * 4), uint8x16x4_t(b, g, r, a));
            x += 16;
        }
        if x + 8 <= tw {
            let bgr = vld3_u8(src_bgr.as_ptr().add(x * 3));
            let mut db = bgr.0;
            let mut g = bgr.1;
            let mut dr = bgr.2;
            if ADD_BG {
                db = vadd_u8(db, vdup_n_u8(add_sg[0]));
                g = vadd_u8(g, vdup_n_u8(add_sg[1]));
                dr = vadd_u8(dr, vdup_n_u8(add_sg[2]));
            }
            let b = vadd_u8(db, g);
            let r = vadd_u8(dr, g);
            let a = if CONST_ALPHA {
                vdup_n_u8(const_alpha)
            } else {
                vld1_u8(alpha_row.as_ptr().add(x))
            };
            vst4_u8(dst_base.add(x * 4), uint8x8x4_t(b, g, r, a));
            x += 8;
        }
    }
    for (off, out) in dst[x..].iter_mut().enumerate() {
        let i = x + off;
        let s = i * 3;
        let (db, g, dr) = if ADD_BG {
            (
                src_bgr[s].wrapping_add(add_sg[0]),
                src_bgr[s + 1].wrapping_add(add_sg[1]),
                src_bgr[s + 2].wrapping_add(add_sg[2]),
            )
        } else {
            (src_bgr[s], src_bgr[s + 1], src_bgr[s + 2])
        };
        let a = if CONST_ALPHA {
            const_alpha
        } else {
            alpha_row[i]
        };
        out.write(Vec4u8(db.wrapping_add(g), g, dr.wrapping_add(g), a));
    }
}

impl AosKernel for Kernel {
    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        bgra_to_subgreen_bgr3_impl::<HAS_ALPHA, false>(src, dst_bgr, dst_alpha, [0; 3]);
    }

    #[inline(always)]
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        let len = cur.len().min(dst.len());
        debug_assert_eq!(cur.len(), dst.len());
        let lim = (len / 16) * 16;
        let mut s_none = 0u64;
        let mut s_sub = 0u64;
        // SAFETY: NEON is mandatory on AArch64 and `i + 16 <= len`.
        unsafe {
            let v_cap = vdupq_n_u8(ROW_COST_CAP);
            let mut prev = vdupq_n_u8(0);
            let mut i = 0usize;
            while i < lim {
                let chunk_end = (i + COST_CHUNK_BYTES).min(lim);
                let mut acc_none = vdupq_n_u8(0);
                let mut acc_sub = vdupq_n_u8(0);
                while i < chunk_end {
                    let c = vld1q_u8(cur.as_ptr().add(i));
                    let shifted = vextq_u8::<13>(prev, c);
                    let sub = vsubq_u8(c, shifted);
                    prev = c;
                    vst1q_u8(dst.as_mut_ptr().add(i), sub);
                    acc_none = vaddq_u8(acc_none, vminq_u8(abs_signed_u8(c), v_cap));
                    acc_sub = vaddq_u8(acc_sub, vminq_u8(abs_signed_u8(sub), v_cap));
                    i += 16;
                }
                s_none += u64::from(vaddvq_u16(vpaddlq_u8(acc_none)));
                s_sub += u64::from(vaddvq_u16(vpaddlq_u8(acc_sub)));
            }
        }
        for j in lim..len {
            let c = cur[j];
            let p = if j >= 3 { cur[j - 3] } else { 0 };
            let sub = c.wrapping_sub(p);
            dst[j] = sub;
            s_none += capped_sad_byte(c);
            s_sub += capped_sad_byte(sub);
        }
        (s_none, s_sub)
    }

    #[inline(always)]
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        let len = cur.len().min(prev.len()).min(dst_up.len());
        debug_assert_eq!(prev.len(), cur.len());
        debug_assert_eq!(dst_up.len(), cur.len());
        let lim = (len / 16) * 16;
        let mut s_none = 0u64;
        let mut s_sub = 0u64;
        let mut s_up = 0u64;
        let mut s_su = 0u64;
        // SAFETY: NEON is mandatory on AArch64 and `i + 16 <= len`.
        unsafe {
            let v_cap = vdupq_n_u8(ROW_COST_CAP);
            let mut prev_c = vdupq_n_u8(0);
            let mut prev_up = vdupq_n_u8(0);
            let mut i = 0usize;
            while i < lim {
                let chunk_end = (i + COST_CHUNK_BYTES).min(lim);
                let mut acc0 = vdupq_n_u8(0);
                let mut acc1 = vdupq_n_u8(0);
                let mut acc2 = vdupq_n_u8(0);
                let mut acc3 = vdupq_n_u8(0);
                while i < chunk_end {
                    let c = vld1q_u8(cur.as_ptr().add(i));
                    let u = vld1q_u8(prev.as_ptr().add(i));
                    let up = vsubq_u8(c, u);
                    vst1q_u8(dst_up.as_mut_ptr().add(i), up);
                    let sub = vsubq_u8(c, vextq_u8::<13>(prev_c, c));
                    let su = vsubq_u8(up, vextq_u8::<13>(prev_up, up));
                    prev_c = c;
                    prev_up = up;
                    acc0 = vaddq_u8(acc0, vminq_u8(abs_signed_u8(c), v_cap));
                    acc1 = vaddq_u8(acc1, vminq_u8(abs_signed_u8(sub), v_cap));
                    acc2 = vaddq_u8(acc2, vminq_u8(abs_signed_u8(up), v_cap));
                    acc3 = vaddq_u8(acc3, vminq_u8(abs_signed_u8(su), v_cap));
                    i += 16;
                }
                s_none += u64::from(vaddvq_u16(vpaddlq_u8(acc0)));
                s_sub += u64::from(vaddvq_u16(vpaddlq_u8(acc1)));
                s_up += u64::from(vaddvq_u16(vpaddlq_u8(acc2)));
                s_su += u64::from(vaddvq_u16(vpaddlq_u8(acc3)));
            }
        }
        for j in lim..len {
            let c = cur[j];
            let up = c.wrapping_sub(prev[j]);
            dst_up[j] = up;
            let (pc, pu) = if j >= 3 {
                (cur[j - 3], cur[j - 3].wrapping_sub(prev[j - 3]))
            } else {
                (0, 0)
            };
            let sub = c.wrapping_sub(pc);
            let su = up.wrapping_sub(pu);
            s_none += capped_sad_byte(c);
            s_sub += capped_sad_byte(sub);
            s_up += capped_sad_byte(up);
            s_su += capped_sad_byte(su);
        }
        [s_none, s_sub, s_up, s_su]
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len().min(dst.len());
        debug_assert_eq!(src.len(), dst.len());
        let lim = (len / 16) * 16;
        // SAFETY: NEON is mandatory on AArch64 and `i + 16 <= len`.
        unsafe {
            let mut prev = vdupq_n_u8(0);
            let mut i = 0usize;
            while i < lim {
                let v = vld1q_u8(src.as_ptr().add(i));
                let shifted = vextq_u8::<13>(prev, v);
                vst1q_u8(dst.as_mut_ptr().add(i), vsubq_u8(v, shifted));
                prev = v;
                i += 16;
            }
        }
        for j in lim..len {
            let p = if j >= 3 { src[j - 3] } else { 0 };
            dst[j] = src[j].wrapping_sub(p);
        }
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        let len = buf.len();
        let mut i = len;
        // SAFETY: NEON is mandatory on AArch64; backwards 16-byte steps write
        // `i..i + 16` strictly above all subsequent reads `..i`.
        unsafe {
            let p = buf.as_mut_ptr();
            while i >= 19 {
                i -= 16;
                let v = vld1q_u8(p.add(i));
                let sh = vld1q_u8(p.add(i - 3));
                vst1q_u8(p.add(i), vsubq_u8(v, sh));
            }
            if i >= 16 {
                if i == 18 {
                    *p.add(17) = (*p.add(17)).wrapping_sub(*p.add(14));
                }
                if i >= 17 {
                    *p.add(16) = (*p.add(16)).wrapping_sub(*p.add(13));
                }
                let v0 = vld1q_u8(p);
                let sh0 = vextq_u8::<13>(vdupq_n_u8(0), v0);
                vst1q_u8(p, vsubq_u8(v0, sh0));
                return;
            }
            for j in (3..i).rev() {
                *p.add(j) = (*p.add(j)).wrapping_sub(*p.add(j - 3));
            }
        }
    }

    #[inline]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(dst.len(), len);
        let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
        // SAFETY: NEON is mandatory on AArch64; for `i < lim`, `i + 16 <= lim + 4 <= len`.
        unsafe {
            let zero = vdupq_n_u8(0);
            let tbl = vld1q_u8(LAST3_TBL.as_ptr());
            let mut prev_px = zero;
            let mut i = 0usize;
            while i < lim {
                let mut v = vld1q_u8(src.as_ptr().add(i));
                v = vaddq_u8(v, vextq_u8::<13>(zero, v));
                v = vaddq_u8(v, vextq_u8::<10>(zero, v));
                v = vaddq_u8(v, prev_px);
                prev_px = vqtbl1q_u8(v, tbl);
                vst1q_u8(dst.as_mut_ptr().add(i), v);
                i += 12;
            }
        }
        for j in lim..len {
            let p = if j >= 3 { dst[j - 3] } else { 0 };
            dst[j] = src[j].wrapping_add(p);
        }
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { simd_bytes::row_up_inverse::<NeonBytes>(src, prev, dst) };
    }

    #[inline]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = src.len().min(prev.len()).min(dst.len());
        assert_eq!(src.len(), len);
        assert_eq!(prev.len(), len);
        assert_eq!(dst.len(), len);
        assert!(len.is_multiple_of(3));
        let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
        // SAFETY: NEON is mandatory on AArch64; for `i < lim`, `i + 16 <= lim + 4 <= len`.
        unsafe {
            let zero = vdupq_n_u8(0);
            let tbl = vld1q_u8(LAST3_TBL.as_ptr());
            let mut prev_px = zero;
            let mut i = 0usize;
            while i < lim {
                let mut v = vld1q_u8(src.as_ptr().add(i));
                v = vaddq_u8(v, vextq_u8::<13>(zero, v));
                v = vaddq_u8(v, vextq_u8::<10>(zero, v));
                v = vaddq_u8(v, prev_px);
                prev_px = vqtbl1q_u8(v, tbl);
                let u = vld1q_u8(prev.as_ptr().add(i));
                vst1q_u8(dst.as_mut_ptr().add(i), vaddq_u8(v, u));
                i += 12;
            }
        }
        let src = &src[..len];
        let prev = &prev[..len];
        let dst = &mut dst[..len];
        for j in lim..len {
            let prev_up = if j >= 3 {
                dst[j - 3].wrapping_sub(prev[j - 3])
            } else {
                0
            };
            dst[j] = prev_up.wrapping_add(src[j]).wrapping_add(prev[j]);
        }
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: Caller upholds all `subgreen_bgr3_to_bgra` preconditions.
        unsafe {
            subgreen_bgr3_to_bgra_impl::<STREAM, CONST_ALPHA, false>(
                src_bgr,
                alpha_row,
                const_alpha,
                [0; 3],
                dst,
            );
        }
    }

    #[inline(always)]
    unsafe fn row_up_subgreen_bgr3_to_bgra<
        const STREAM: bool,
        const CONST_ALPHA: bool,
        const WRITE_DEC: bool,
    >(
        self,
        filt_bgr: &[u8],
        prev_bgr: &[u8],
        cur_dec: &mut [u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        let row_b = tw * 3;
        assert_eq!(filt_bgr.len(), row_b);
        assert_eq!(prev_bgr.len(), row_b);
        assert!(!WRITE_DEC || cur_dec.len() == row_b);
        assert!(CONST_ALPHA || alpha_row.len() == tw);

        let lim = (tw / 16) * 16;
        let mut x = 0usize;
        // SAFETY: `x + 16 <= tw` in the main loop and `x + 8 <= tw` in the
        // 8-pixel tail, so all structure loads/stores stay strictly in bounds.
        unsafe {
            let const_a = vdupq_n_u8(const_alpha);
            let filt_p = filt_bgr.as_ptr();
            let prev_p = prev_bgr.as_ptr();
            let dec_p = cur_dec.as_mut_ptr();
            let alpha_p = alpha_row.as_ptr();
            let dst_base = dst.as_mut_ptr().cast::<u8>();
            while x < lim {
                let f = vld3q_u8(filt_p.add(x * 3));
                let u = vld3q_u8(prev_p.add(x * 3));
                let db = vaddq_u8(f.0, u.0);
                let dg = vaddq_u8(f.1, u.1);
                let dr = vaddq_u8(f.2, u.2);
                if WRITE_DEC {
                    vst3q_u8(dec_p.add(x * 3), uint8x16x3_t(db, dg, dr));
                }
                let b = vaddq_u8(db, dg);
                let r = vaddq_u8(dr, dg);
                let a = if CONST_ALPHA {
                    const_a
                } else {
                    vld1q_u8(alpha_p.add(x))
                };
                vst4q_u8(dst_base.add(x * 4), uint8x16x4_t(b, dg, r, a));
                x += 16;
            }
            if x + 8 <= tw {
                let f = vld3_u8(filt_p.add(x * 3));
                let u = vld3_u8(prev_p.add(x * 3));
                let db = vadd_u8(f.0, u.0);
                let dg = vadd_u8(f.1, u.1);
                let dr = vadd_u8(f.2, u.2);
                if WRITE_DEC {
                    vst3_u8(dec_p.add(x * 3), uint8x8x3_t(db, dg, dr));
                }
                let b = vadd_u8(db, dg);
                let r = vadd_u8(dr, dg);
                let a = if CONST_ALPHA {
                    vdup_n_u8(const_alpha)
                } else {
                    vld1_u8(alpha_p.add(x))
                };
                vst4_u8(dst_base.add(x * 4), uint8x8x4_t(b, dg, r, a));
                x += 8;
            }
        }
        for (off, out) in dst[x..].iter_mut().enumerate() {
            let i = x + off;
            let s = i * 3;
            let db = filt_bgr[s].wrapping_add(prev_bgr[s]);
            let dg = filt_bgr[s + 1].wrapping_add(prev_bgr[s + 1]);
            let dr = filt_bgr[s + 2].wrapping_add(prev_bgr[s + 2]);
            if WRITE_DEC {
                cur_dec[s] = db;
                cur_dec[s + 1] = dg;
                cur_dec[s + 2] = dr;
            }
            let a = if CONST_ALPHA {
                const_alpha
            } else {
                alpha_row[i]
            };
            out.write(Vec4u8(db.wrapping_add(dg), dg, dr.wrapping_add(dg), a));
        }
    }

    #[inline(always)]
    unsafe fn merge_bgrx_alpha_row<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src: &[Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        assert_eq!(src.len(), tw);
        assert!(CONST_ALPHA || alpha_row.len() == tw);
        // SAFETY: NEON is mandatory on AArch64; `src` and `dst` have `tw` pixels
        // and `alpha_row` has `tw` bytes when `!CONST_ALPHA`.
        unsafe {
            merge_bgrx_alpha_row_ptr::<CONST_ALPHA>(
                src.as_ptr(),
                alpha_row.as_ptr(),
                const_alpha,
                dst.as_mut_ptr(),
                tw,
            );
        }
    }

    #[inline(always)]
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    ) {
        let tw = pixels.len();
        assert!(CONST_ALPHA || alpha_row.len() == tw);
        let ptr = pixels.as_mut_ptr();
        // SAFETY: NEON is mandatory on AArch64; both `src` and `dst` derive
        // from the single mutable pointer `ptr`, and `merge_bgrx_alpha_row_ptr`
        // loads each chunk completely before writing back to the exact same
        // pixels.
        unsafe {
            merge_bgrx_alpha_row_ptr::<CONST_ALPHA>(
                ptr.cast_const(),
                alpha_row.as_ptr(),
                const_alpha,
                ptr.cast::<MaybeUninit<Vec4u8>>(),
                tw,
            );
        }
    }

    #[inline(always)]
    fn is_constant_plane(self, data: &[u8]) -> Option<u8> {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { simd_bytes::is_constant_plane::<NeonBytes>(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { simd_bytes::row_sub1_forward::<NeonBytes>(src, dst) };
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { simd_bytes::row_up_forward::<NeonBytes>(cur, prev, dst) };
    }

    #[inline]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        // SAFETY: NEON is mandatory on AArch64 and `i + 16 <= len`.
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut carry = zero;
            let mut i = 0usize;
            while i < lim {
                let mut v = vld1q_u8(src.as_ptr().add(i));
                v = vaddq_u8(v, vextq_u8::<15>(zero, v));
                v = vaddq_u8(v, vextq_u8::<14>(zero, v));
                v = vaddq_u8(v, vextq_u8::<12>(zero, v));
                v = vaddq_u8(v, vextq_u8::<8>(zero, v));
                v = vaddq_u8(v, carry);
                carry = vdupq_laneq_u8::<15>(v);
                vst1q_u8(dst.as_mut_ptr().add(i), v);
                i += 16;
            }
        }
        let mut acc = if lim > 0 { dst[lim - 1] } else { 0 };
        for j in lim..len {
            acc = acc.wrapping_add(src[j]);
            dst[j] = acc;
        }
    }
}

impl PaletteKernel for Kernel {
    #[inline(always)]
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { simd_bytes::validate_palette_indices::<NeonBytes>(n_colors, packed) }
    }

    #[inline(always)]
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
        const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let n = indices.len();
        let out_len = packed_palette_indices_len(n, n_colors);
        assert!(packed.len() >= out_len);
        if n_colors <= 1 {
            return 0;
        }
        // SAFETY: NEON is mandatory on AArch64 and `packed.len() >= out_len`
        // was asserted above.
        unsafe {
            let src = indices.as_ptr();
            let dst = packed.as_mut_ptr();
            if n_colors <= 2 {
                let lim = (n / 16) * 16;
                let ones = vdupq_n_u8(1);
                let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());
                let mut i = 0usize;
                let mut oi = 0usize;
                while i < lim {
                    let v = vld1q_u8(src.add(i));
                    let w = vandq_u8(vtstq_u8(v, ones), weights);
                    *dst.add(oi) = vaddv_u8(vget_low_u8(w));
                    *dst.add(oi + 1) = vaddv_u8(vget_high_u8(w));
                    i += 16;
                    oi += 2;
                }
                if lim < n {
                    pack_palette_indices_scalar(&indices[lim..], 2, &mut packed[oi..]);
                }
            } else if n_colors <= 4 {
                let lim = (n / 64) * 64;
                let m3 = vdupq_n_u8(3);
                let mut i = 0usize;
                let mut oi = 0usize;
                while i < lim {
                    let q = vld4q_u8(src.add(i));
                    let lo = vorrq_u8(vandq_u8(q.0, m3), vshlq_n_u8::<2>(vandq_u8(q.1, m3)));
                    let hi = vorrq_u8(vshlq_n_u8::<4>(vandq_u8(q.2, m3)), vshlq_n_u8::<6>(q.3));
                    vst1q_u8(dst.add(oi), vorrq_u8(lo, hi));
                    i += 64;
                    oi += 16;
                }
                if lim < n {
                    pack_palette_indices_scalar(&indices[lim..], 4, &mut packed[oi..]);
                }
            } else if n_colors <= 16 {
                let lim = (n / 32) * 32;
                let m0f = vdupq_n_u8(0x0F);
                let mut i = 0usize;
                let mut oi = 0usize;
                while i < lim {
                    let q = vld2q_u8(src.add(i));
                    let pk = vorrq_u8(vandq_u8(q.0, m0f), vshlq_n_u8::<4>(q.1));
                    vst1q_u8(dst.add(oi), pk);
                    i += 32;
                    oi += 16;
                }
                if lim < n {
                    pack_palette_indices_scalar(&indices[lim..], 16, &mut packed[oi..]);
                }
            } else {
                packed[..n].copy_from_slice(indices);
            }
        }
        out_len
    }

    #[inline(always)]
    unsafe fn decode_palette_1bpp_row<const STREAM: bool>(
        self,
        c0: Vec4u8,
        c1: Vec4u8,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        const BITS_LO: [u32; 4] = [1, 2, 4, 8];
        const BITS_HI: [u32; 4] = [16, 32, 64, 128];
        let tw = dst.len();
        assert!(
            idx_pos
                .checked_add(tw)
                .is_some_and(|end| packed.len() >= end.div_ceil(8))
        );
        let head = ((8 - (idx_pos & 7)) & 7).min(tw);
        if head != 0 {
            decode_palette_1bpp_scalar(c0, c1, packed, idx_pos, &mut dst[..head]);
        }
        let mut x = head;
        let mut pos = idx_pos + head;
        if x + 8 <= tw {
            debug_assert_eq!(pos & 7, 0);
            let mut bi = pos >> 3;
            let end = x + ((tw - x) / 8) * 8;
            // SAFETY: NEON is mandatory on AArch64 and `packed` bounds were
            // asserted above.
            unsafe {
                let vc0 = vdupq_n_u32(u32::from_ne_bytes([c0.0, c0.1, c0.2, c0.3]));
                let vc1 = vdupq_n_u32(u32::from_ne_bytes([c1.0, c1.1, c1.2, c1.3]));
                let bits_lo = vld1q_u32(BITS_LO.as_ptr());
                let bits_hi = vld1q_u32(BITS_HI.as_ptr());
                let src = packed.as_ptr();
                let base = dst.as_mut_ptr().cast::<u8>();
                while x < end {
                    let v = vdupq_n_u32(u32::from(*src.add(bi)));
                    let p0 = vbslq_u32(vtstq_u32(v, bits_lo), vc1, vc0);
                    let p1 = vbslq_u32(vtstq_u32(v, bits_hi), vc1, vc0);
                    vst1q_u8(base.add(x * 4), vreinterpretq_u8_u32(p0));
                    vst1q_u8(base.add((x + 4) * 4), vreinterpretq_u8_u32(p1));
                    x += 8;
                    bi += 1;
                }
            }
            pos = bi << 3;
        }
        if x < tw {
            decode_palette_1bpp_scalar(c0, c1, packed, pos, &mut dst[x..]);
        }
    }

    #[inline(always)]
    unsafe fn decode_palette_2bpp_row<const STREAM: bool>(
        self,
        lut: &[Vec4u8; 4],
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        assert!(
            idx_pos
                .checked_add(tw)
                .is_some_and(|end| packed.len() >= end.div_ceil(4))
        );
        let head = ((4 - (idx_pos & 3)) & 3).min(tw);
        if head != 0 {
            decode_palette_2bpp_scalar(lut, packed, idx_pos, &mut dst[..head]);
        }
        let mut x = head;
        let mut pos = idx_pos + head;
        if x + 16 <= tw {
            debug_assert_eq!(pos & 3, 0);
            let mut bi = pos >> 2;
            let end = x + ((tw - x) / 16) * 16;
            let b_arr = [
                lut[0].0, lut[1].0, lut[2].0, lut[3].0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ];
            let g_arr = [
                lut[0].1, lut[1].1, lut[2].1, lut[3].1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ];
            let r_arr = [
                lut[0].2, lut[1].2, lut[2].2, lut[3].2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ];
            let a_arr = [
                lut[0].3, lut[1].3, lut[2].3, lut[3].3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ];
            // SAFETY: NEON is mandatory on AArch64 and `packed` bounds were
            // asserted above.
            unsafe {
                let b_lut = vld1q_u8(b_arr.as_ptr());
                let g_lut = vld1q_u8(g_arr.as_ptr());
                let r_lut = vld1q_u8(r_arr.as_ptr());
                let a_lut = vld1q_u8(a_arr.as_ptr());
                let m3 = vdupq_n_u8(3);
                let src = packed.as_ptr();
                let base = dst.as_mut_ptr().cast::<u8>();
                while x < end {
                    let w = u32::from_le(src.add(bi).cast::<u32>().read_unaligned());
                    let v = vreinterpretq_u8_u32(vdupq_n_u32(w));
                    let p0 = vandq_u8(v, m3);
                    let p1 = vandq_u8(vshrq_n_u8::<2>(v), m3);
                    let p2 = vandq_u8(vshrq_n_u8::<4>(v), m3);
                    let p3 = vshrq_n_u8::<6>(v);
                    let lo01 = vzip1q_u8(p0, p1);
                    let lo23 = vzip1q_u8(p2, p3);
                    let idx = vreinterpretq_u8_u16(vzip1q_u16(
                        vreinterpretq_u16_u8(lo01),
                        vreinterpretq_u16_u8(lo23),
                    ));
                    let b = vqtbl1q_u8(b_lut, idx);
                    let g = vqtbl1q_u8(g_lut, idx);
                    let r = vqtbl1q_u8(r_lut, idx);
                    let a = vqtbl1q_u8(a_lut, idx);
                    vst4q_u8(base.add(x * 4), uint8x16x4_t(b, g, r, a));
                    x += 16;
                    bi += 4;
                }
            }
            pos = bi << 2;
        }
        if x < tw {
            decode_palette_2bpp_scalar(lut, packed, pos, &mut dst[x..]);
        }
    }

    #[inline(always)]
    unsafe fn decode_palette_4bpp_row<const STREAM: bool>(
        self,
        lut: &PaletteLut4,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        let tw = dst.len();
        assert!(
            idx_pos
                .checked_add(tw)
                .is_some_and(|end| packed.len() >= end.div_ceil(2))
        );
        let head = (idx_pos & 1).min(tw);
        if head != 0 {
            decode_palette_4bpp_scalar(&lut.colors, packed, idx_pos, &mut dst[..head]);
        }
        let mut x = head;
        let mut pos = idx_pos + head;
        if x + 16 <= tw {
            debug_assert_eq!(pos & 1, 0);
            let mut bi = pos >> 1;
            let end = x + ((tw - x) / 16) * 16;
            // SAFETY: NEON is mandatory on AArch64 and `packed` bounds were
            // asserted above.
            unsafe {
                let b_lut = vld1q_u8(lut.b.as_ptr());
                let g_lut = vld1q_u8(lut.g.as_ptr());
                let r_lut = vld1q_u8(lut.r.as_ptr());
                let a_lut = vld1q_u8(lut.a.as_ptr());
                let mask_0f = vdup_n_u8(0x0F);
                let src = packed.as_ptr();
                let base = dst.as_mut_ptr().cast::<u8>();
                while x < end {
                    let raw = vld1_u8(src.add(bi));
                    let lo = vand_u8(raw, mask_0f);
                    let hi = vshr_n_u8::<4>(raw);
                    let idx = vzip1q_u8(vcombine_u8(lo, lo), vcombine_u8(hi, hi));
                    let b = vqtbl1q_u8(b_lut, idx);
                    let g = vqtbl1q_u8(g_lut, idx);
                    let r = vqtbl1q_u8(r_lut, idx);
                    let a = vqtbl1q_u8(a_lut, idx);
                    vst4q_u8(base.add(x * 4), uint8x16x4_t(b, g, r, a));
                    x += 16;
                    bi += 8;
                }
            }
            pos = bi << 1;
        }
        if x < tw {
            decode_palette_4bpp_scalar(&lut.colors, packed, pos, &mut dst[x..]);
        }
    }

    #[inline(always)]
    unsafe fn decode_palette_8bpp_row<const STREAM: bool>(
        self,
        lut: &[u32; MAX_PALETTE_COLORS],
        packed_row: &[u8],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        assert_eq!(packed_row.len(), dst.len());
        let (src_chunks, src_rem) = packed_row.as_chunks::<8>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
        for (src_chunk, dst_chunk) in src_chunks.iter().zip(dst_chunks) {
            let w = u64::from_le_bytes(*src_chunk);
            dst_chunk[0].write(bytemuck::cast(lut[(w & 0xFF) as usize]));
            dst_chunk[1].write(bytemuck::cast(lut[((w >> 8) & 0xFF) as usize]));
            dst_chunk[2].write(bytemuck::cast(lut[((w >> 16) & 0xFF) as usize]));
            dst_chunk[3].write(bytemuck::cast(lut[((w >> 24) & 0xFF) as usize]));
            dst_chunk[4].write(bytemuck::cast(lut[((w >> 32) & 0xFF) as usize]));
            dst_chunk[5].write(bytemuck::cast(lut[((w >> 40) & 0xFF) as usize]));
            dst_chunk[6].write(bytemuck::cast(lut[((w >> 48) & 0xFF) as usize]));
            dst_chunk[7].write(bytemuck::cast(lut[(w >> 56) as usize]));
        }
        if !src_rem.is_empty() {
            decode_palette_8bpp_scalar(lut, src_rem, dst_rem);
        }
    }

    #[inline(always)]
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
        if tw < 5 {
            // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
            return unsafe { scan_bimodal_row_scalar(row_ptr, tw) };
        }
        // SAFETY: NEON is mandatory on AArch64; `tw >= 5` guarantees every
        // 4-pixel (`16 B`) load at `x - 1` and `x` (`1 <= x <= tw - 4`) stays
        // strictly inside `[0..tw)`.
        unsafe {
            let mask_rgb = vreinterpretq_u8_u32(vdupq_n_u32(0x00FF_FFFF));
            let v_smooth = vdupq_n_u8(BIMODAL_SMOOTH_MAX_DELTA);
            let v_sharp_m1 = vdupq_n_u8(BIMODAL_SHARP_MIN_DELTA - 1);
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let mut v_smooth_acc = vdupq_n_u32(0);

            let mut sharp = 0usize;
            let mut runs = 0usize;
            let mut prev_sharp = 0u32;
            let mut x = 1usize;

            while x + 4 <= tw {
                let a = vld1q_u8(row_ptr.add(x - 1).cast::<u8>());
                let b = vld1q_u8(row_ptr.add(x).cast::<u8>());
                let diff = vandq_u8(vabdq_u8(a, b), mask_rgb);
                let sm_lane = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_smooth)));
                v_smooth_acc = vsubq_u32(v_smooth_acc, sm_lane);
                let not_sh = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_sharp_m1)));
                let sh = vaddvq_u32(vandq_u32(not_sh, lane_bits)) ^ 0xF;
                sharp += sh.count_ones() as usize;
                runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
                prev_sharp = sh >> 3;
                x += 4;
            }

            let mut smooth = vaddvq_u32(v_smooth_acc) as usize;

            if x < tw {
                let shift = 4 - (tw - x);
                let a = vld1q_u8(row_ptr.add(tw - 5).cast::<u8>());
                let b = vld1q_u8(row_ptr.add(tw - 4).cast::<u8>());
                let diff = vandq_u8(vabdq_u8(a, b), mask_rgb);
                let sm_lane = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_smooth)));
                let sm = vaddvq_u32(vandq_u32(sm_lane, lane_bits)) >> shift;
                let not_sh = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_sharp_m1)));
                let sh = (vaddvq_u32(vandq_u32(not_sh, lane_bits)) ^ 0xF) >> shift;
                smooth += sm.count_ones() as usize;
                sharp += sh.count_ones() as usize;
                runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
            }

            (smooth, sharp, runs)
        }
    }
}

#[inline(always)]
unsafe fn transpose4x4_u32_neon(r: &mut [uint32x4_t; 4]) {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let t0 = vtrn1q_u32(r[0], r[1]);
        let t1 = vtrn2q_u32(r[0], r[1]);
        let t2 = vtrn1q_u32(r[2], r[3]);
        let t3 = vtrn2q_u32(r[2], r[3]);
        r[0] = vreinterpretq_u32_u64(vtrn1q_u64(
            vreinterpretq_u64_u32(t0),
            vreinterpretq_u64_u32(t2),
        ));
        r[1] = vreinterpretq_u32_u64(vtrn1q_u64(
            vreinterpretq_u64_u32(t1),
            vreinterpretq_u64_u32(t3),
        ));
        r[2] = vreinterpretq_u32_u64(vtrn2q_u64(
            vreinterpretq_u64_u32(t0),
            vreinterpretq_u64_u32(t2),
        ));
        r[3] = vreinterpretq_u32_u64(vtrn2q_u64(
            vreinterpretq_u64_u32(t1),
            vreinterpretq_u64_u32(t3),
        ));
    }
}

#[cold]
#[inline(never)]
unsafe fn load_16_tail_neon(src: &[u8], off: usize, rem_b: usize) -> uint8x16_t {
    let mut tmp = [0u8; 16];
    tmp[..rem_b].copy_from_slice(&src[off..off + rem_b]);
    // SAFETY: NEON is mandatory on AArch64 and `tmp` has 16 initialized bytes.
    unsafe { vld1q_u8(tmp.as_ptr()) }
}

#[inline]
unsafe fn copy_col_bytes_neon(src: *const u8, dst: *mut u8, len: usize) {
    // Loop-free overlapping stores keep LLVM's loop-idiom pass from turning
    // short (`3..=144` B) column copies into `memcpy` calls.
    // SAFETY: NEON is mandatory on AArch64; caller guarantees `src` is readable
    // and `dst` is writable for `len <= 144` bytes.
    unsafe {
        if len >= 16 {
            vst1q_u8(dst, vld1q_u8(src));
            if len > 32 {
                vst1q_u8(dst.add(16), vld1q_u8(src.add(16)));
                if len > 48 {
                    vst1q_u8(dst.add(32), vld1q_u8(src.add(32)));
                    if len > 64 {
                        vst1q_u8(dst.add(48), vld1q_u8(src.add(48)));
                        if len > 80 {
                            vst1q_u8(dst.add(64), vld1q_u8(src.add(64)));
                            if len > 96 {
                                vst1q_u8(dst.add(80), vld1q_u8(src.add(80)));
                                if len > 112 {
                                    vst1q_u8(dst.add(96), vld1q_u8(src.add(96)));
                                    if len > 128 {
                                        vst1q_u8(dst.add(112), vld1q_u8(src.add(112)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if len > 16 {
                let tail = len - 16;
                vst1q_u8(dst.add(tail), vld1q_u8(src.add(tail)));
            }
            return;
        }
        if len >= 8 {
            dst.cast::<u64>()
                .write_unaligned(src.cast::<u64>().read_unaligned());
            let tail = len - 8;
            dst.add(tail)
                .cast::<u64>()
                .write_unaligned(src.add(tail).cast::<u64>().read_unaligned());
            return;
        }
        if len >= 4 {
            dst.cast::<u32>()
                .write_unaligned(src.cast::<u32>().read_unaligned());
            let tail = len - 4;
            dst.add(tail)
                .cast::<u32>()
                .write_unaligned(src.add(tail).cast::<u32>().read_unaligned());
            return;
        }
        if len >= 2 {
            dst.cast::<u16>()
                .write_unaligned(src.cast::<u16>().read_unaligned());
            dst.add(len - 1).write(src.add(len - 1).read());
        } else if len == 1 {
            dst.write(src.read());
        }
    }
}

#[inline]
unsafe fn zero_pad_col_neon(col_ptr: *mut u8, start: usize, col_b: usize, zero_u8: uint8x16_t) {
    // SAFETY: NEON is mandatory on AArch64; caller guarantees `col_ptr` is
    // writable for 160 bytes and `start < col_b <= 144`.
    unsafe {
        vst1q_u8(col_ptr.add(start), zero_u8);
        if start + 16 < col_b {
            vst1q_u8(col_ptr.add(start + 16), zero_u8);
            if start + 32 < col_b {
                vst1q_u8(col_ptr.add(start + 32), zero_u8);
                if start + 48 < col_b {
                    vst1q_u8(col_ptr.add(start + 48), zero_u8);
                    if start + 64 < col_b {
                        vst1q_u8(col_ptr.add(start + 64), zero_u8);
                        if start + 80 < col_b {
                            vst1q_u8(col_ptr.add(start + 80), zero_u8);
                            if start + 96 < col_b {
                                vst1q_u8(col_ptr.add(start + 96), zero_u8);
                                if start + 112 < col_b {
                                    vst1q_u8(col_ptr.add(start + 112), zero_u8);
                                    if start + 128 < col_b {
                                        vst1q_u8(col_ptr.add(start + 128), zero_u8);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline]
unsafe fn pad_col_3b_neon(col_ptr: *mut u8, bh: usize, pad_h: usize, pad_u32: u32) {
    // SAFETY: Caller guarantees `col_ptr` is writable for 160 bytes and `bh < pad_h <= 48`.
    unsafe {
        let mut p = bh * 3;
        let end = pad_h * 3;
        let le = pad_u32.to_le();
        while p < end {
            col_ptr.add(p).cast::<u32>().write_unaligned(le);
            p += 3;
        }
    }
}

#[repr(align(16))]
struct ColBuf4 {
    _data: [[u8; 160]; 4],
}

#[repr(align(16))]
struct ColBgra4 {
    _data: [[u32; 48]; 4],
}

impl BandRepRowKernel for Kernel {
    #[inline(always)]
    unsafe fn scan_sel_s8_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> SelS8RowCounts {
        if tw < 5 {
            // SAFETY: Caller guarantees `r0` and `r1` are valid for `tw >= 2` reads.
            return unsafe { scan_sel_s8_row_pair_scalar(r0, r1, tw) };
        }
        // SAFETY: NEON is mandatory on AArch64; `tw >= 5` guarantees every
        // 4-pixel (`16 B`) load stays strictly inside `[0..tw)`.
        unsafe {
            let mask_rgb = vreinterpretq_u8_u32(vdupq_n_u32(0x00FF_FFFF));
            let v_s8 = vdupq_n_u8(SEL_S8_SMALL_MAX_DELTA);
            let v_sh24_m1 = vdupq_n_u8(SEL_S8_SHARP_MIN_DELTA - 1);
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());

            let mut h_zero_acc = vdupq_n_u32(0);
            let mut h_le8_acc = vdupq_n_u32(0);
            let mut h_lt24_acc = vdupq_n_u32(0);
            let mut x = 1usize;
            while x + 4 <= tw {
                let a = vld1q_u8(r0.add(x - 1).cast::<u8>());
                let b = vld1q_u8(r0.add(x).cast::<u8>());
                let diff = vandq_u8(vabdq_u8(a, b), mask_rgb);
                h_zero_acc = vsubq_u32(h_zero_acc, vceqzq_u32(vreinterpretq_u32_u8(diff)));
                h_le8_acc = vsubq_u32(
                    h_le8_acc,
                    vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_s8))),
                );
                h_lt24_acc = vsubq_u32(
                    h_lt24_acc,
                    vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_sh24_m1))),
                );
                x += 4;
            }
            let mut h_zero = vaddvq_u32(h_zero_acc) as usize;
            let mut h_le8 = vaddvq_u32(h_le8_acc) as usize;
            let mut h_lt24 = vaddvq_u32(h_lt24_acc) as usize;
            if x < tw {
                let shift = 4 - (tw - x);
                let a = vld1q_u8(r0.add(tw - 5).cast::<u8>());
                let b = vld1q_u8(r0.add(tw - 4).cast::<u8>());
                let diff = vandq_u8(vabdq_u8(a, b), mask_rgb);
                let m_z = vaddvq_u32(vandq_u32(vceqzq_u32(vreinterpretq_u32_u8(diff)), lane_bits))
                    >> shift;
                let m_le8 = vaddvq_u32(vandq_u32(
                    vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_s8))),
                    lane_bits,
                )) >> shift;
                let m_lt24 = vaddvq_u32(vandq_u32(
                    vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_sh24_m1))),
                    lane_bits,
                )) >> shift;
                h_zero += m_z.count_ones() as usize;
                h_le8 += m_le8.count_ones() as usize;
                h_lt24 += m_lt24.count_ones() as usize;
            }

            let mut v_zero_acc = vdupq_n_u32(0);
            let mut v_le8_acc = vdupq_n_u32(0);
            let mut vx = 0usize;
            while vx + 4 <= tw {
                let a = vld1q_u8(r0.add(vx).cast::<u8>());
                let b = vld1q_u8(r1.add(vx).cast::<u8>());
                let diff = vandq_u8(vabdq_u8(a, b), mask_rgb);
                v_zero_acc = vsubq_u32(v_zero_acc, vceqzq_u32(vreinterpretq_u32_u8(diff)));
                v_le8_acc = vsubq_u32(
                    v_le8_acc,
                    vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_s8))),
                );
                vx += 4;
            }
            let mut v_zero = vaddvq_u32(v_zero_acc) as usize;
            let mut v_le8 = vaddvq_u32(v_le8_acc) as usize;
            if vx < tw {
                let shift = 4 - (tw - vx);
                let a = vld1q_u8(r0.add(tw - 4).cast::<u8>());
                let b = vld1q_u8(r1.add(tw - 4).cast::<u8>());
                let diff = vandq_u8(vabdq_u8(a, b), mask_rgb);
                let m_z = vaddvq_u32(vandq_u32(vceqzq_u32(vreinterpretq_u32_u8(diff)), lane_bits))
                    >> shift;
                let m_le8 = vaddvq_u32(vandq_u32(
                    vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_s8))),
                    lane_bits,
                )) >> shift;
                v_zero += m_z.count_ones() as usize;
                v_le8 += m_le8.count_ones() as usize;
            }

            SelS8RowCounts {
                h_nf: (tw - 1) - h_zero,
                h_s8: h_le8 - h_zero,
                h_sh24: (tw - 1) - h_lt24,
                v_nf: tw - v_zero,
                v_s8: v_le8 - v_zero,
            }
        }
    }

    #[inline(always)]
    unsafe fn rows_eq_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
        let mut x = 0usize;
        // SAFETY: NEON is mandatory on AArch64; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe {
            let mask_rgb = vdupq_n_u32(0x00FF_FFFF);
            while x + 4 <= tw {
                let va = vld1q_u32(a.add(x).cast::<u32>());
                let vb = vld1q_u32(b.add(x).cast::<u32>());
                if vmaxvq_u32(vandq_u32(veorq_u32(va, vb), mask_rgb)) != 0 {
                    return false;
                }
                x += 4;
            }
            if x < tw {
                return rows_eq_rgb_scalar(a.add(x), b.add(x), tw - x);
            }
        }
        true
    }

    #[inline(always)]
    unsafe fn row_first_diff_x_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        let mut x = 0usize;
        // SAFETY: NEON is mandatory on AArch64; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe {
            let mask_rgb = vdupq_n_u32(0x00FF_FFFF);
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            while x + 4 <= tw {
                let va = vld1q_u32(a.add(x).cast::<u32>());
                let vb = vld1q_u32(b.add(x).cast::<u32>());
                let diff = vandq_u32(veorq_u32(va, vb), mask_rgb);
                if vmaxvq_u32(diff) != 0 {
                    let eq_bits = vaddvq_u32(vandq_u32(vceqzq_u32(diff), lane_bits));
                    let ne_bits = (!eq_bits) & 0xF;
                    return (x + ne_bits.trailing_zeros() as usize) as u16;
                }
                x += 4;
            }
            if x < tw {
                return x as u16 + row_first_diff_x_rgb_scalar(a.add(x), b.add(x), tw - x);
            }
        }
        tw as u16
    }

    #[inline(always)]
    unsafe fn row_last_diff_end_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        let mut rem = tw;
        // SAFETY: NEON is mandatory on AArch64; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe {
            let mask_rgb = vdupq_n_u32(0x00FF_FFFF);
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            while rem >= 4 {
                let base = rem - 4;
                let va = vld1q_u32(a.add(base).cast::<u32>());
                let vb = vld1q_u32(b.add(base).cast::<u32>());
                let diff = vandq_u32(veorq_u32(va, vb), mask_rgb);
                if vmaxvq_u32(diff) != 0 {
                    let eq_bits = vaddvq_u32(vandq_u32(vceqzq_u32(diff), lane_bits));
                    let ne_bits = (!eq_bits) & 0xF;
                    return (base + (32 - ne_bits.leading_zeros() as usize)) as u16;
                }
                rem = base;
            }
            if rem > 0 {
                return row_last_diff_end_rgb_scalar(a, b, rem);
            }
        }
        0
    }

    #[inline(always)]
    fn build_side_rep_words<const IS_LEFT: bool>(
        self,
        bounds: &[u16; TILE_H],
        bh: usize,
        sx: u16,
    ) -> [u64; 4] {
        let mut out = [0u64; 4];
        let words = bh.div_ceil(64).min(4);
        // SAFETY: NEON is mandatory on AArch64; `w * 64 + i * 8 + 8 <= 256 == TILE_H`.
        unsafe {
            let vsx = vdupq_n_u16(sx);
            let bit_weights = vld1_u8([1u8, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            for (w, slot) in out.iter_mut().enumerate().take(words) {
                let mut acc = 0u64;
                for i in 0..8 {
                    let v = vld1q_u16(bounds.as_ptr().add(w * 64 + i * 8));
                    let cmp = if IS_LEFT {
                        vcgeq_u16(v, vsx)
                    } else {
                        vcleq_u16(v, vsx)
                    };
                    let bits = vaddv_u8(vand_u8(vmovn_u16(cmp), bit_weights));
                    acc |= u64::from(bits) << (i * 8);
                }
                *slot = acc & valid_row_mask(w, bh);
            }
        }
        out
    }

    #[inline(always)]
    fn bgra_to_subgreen_bgr3_subbg(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        sub_sg: [u8; 3],
    ) {
        bgra_to_subgreen_bgr3_impl::<false, true>(src, dst_bgr, &mut [], sub_sg);
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: Caller upholds all `subgreen_bgr3_addbg_to_bgra` preconditions.
        unsafe {
            subgreen_bgr3_to_bgra_impl::<STREAM, true, true>(src_bgr, &[], 0xFF, add_sg, dst);
        }
    }

    #[inline(always)]
    unsafe fn encode_sc_band<const SUB_BG: bool>(
        self,
        src_base: *const Vec4u8,
        stride_px: usize,
        tw: usize,
        bh: usize,
        pad_h: usize,
        tmpl_row: Option<*const Vec4u8>,
        solid_rgb: [u8; 3],
        mask_out: &mut [u8],
        dst: &mut [u8],
    ) -> usize {
        assert!(bh >= 1 && bh <= pad_h && pad_h <= 48);
        let col_b = pad_h * 3;
        let mut out_pos = 0usize;
        let mut xb = 0usize;

        // SAFETY: NEON is mandatory on AArch64; caller upholds all preconditions.
        unsafe {
            let mask_rgb = vdupq_n_u32(0x00FF_FFFF);
            let zero = vdupq_n_u32(0);
            let zero_u8 = vdupq_n_u8(0);
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let shuf_g = vld1q_u8(
                [
                    1u8, 0xFF, 1, 0xFF, 5, 0xFF, 5, 0xFF, 9, 0xFF, 9, 0xFF, 13, 0xFF, 13, 0xFF,
                ]
                .as_ptr(),
            );
            let shuf_pack = vld1q_u8(
                [
                    0u8, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0xFF, 0xFF, 0xFF, 0xFF,
                ]
                .as_ptr(),
            );
            let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
            let vsolid = vdupq_n_u32(solid_bgrx);
            let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
            let vdict_sg = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([
                dict_sg[0], dict_sg[1], dict_sg[2], 0,
            ])));
            let mut col4 = MaybeUninit::<ColBuf4>::uninit();
            let col4_base = col4.as_mut_ptr().cast::<u8>();
            let dst_ptr = dst.as_mut_ptr();

            while xb + 4 <= tw {
                let vref = match tmpl_row {
                    Some(tp) => vld1q_u32(tp.add(xb).cast::<u32>()),
                    None => vsolid,
                };
                let mut acc = zero;
                for k in 0..bh {
                    let v = vld1q_u32(src_base.add(k * stride_px + xb).cast::<u32>());
                    acc = vorrq_u32(acc, veorq_u32(v, vref));
                }
                let acc_rgb = vandq_u32(acc, mask_rgb);
                let blank4 = vaddvq_u32(vandq_u32(vceqzq_u32(acc_rgb), lane_bits)) as u8;
                if (xb & 4) == 0 {
                    mask_out[xb >> 3] = blank4;
                } else {
                    mask_out[xb >> 3] |= blank4 << 4;
                }
                let act_m = (!u32::from(blank4)) & 0xF;
                if act_m == 0 {
                    xb += 4;
                    continue;
                }

                let mut sgt = [0u32; 4];
                if !SUB_BG {
                    let vref_b = vreinterpretq_u8_u32(vref);
                    let vref_sg = vsubq_u8(vref_b, vqtbl1q_u8(vref_b, shuf_g));
                    vst1q_u32(sgt.as_mut_ptr(), vreinterpretq_u32_u8(vref_sg));
                } else if pad_h > bh {
                    let vref_b = vreinterpretq_u8_u32(vref);
                    let vref_sg = vsubq_u8(vref_b, vqtbl1q_u8(vref_b, shuf_g));
                    let vpad_sg = vsubq_u8(vref_sg, vdict_sg);
                    vst1q_u32(sgt.as_mut_ptr(), vreinterpretq_u32_u8(vpad_sg));
                }

                let mut y = 0usize;
                while y < bh {
                    let mut r = [zero; 4];
                    let yp = src_base.add(y * stride_px + xb);
                    let lim = (bh - y).min(4);
                    for (k, slot) in r.iter_mut().enumerate().take(lim) {
                        *slot = vld1q_u32(yp.add(k * stride_px).cast::<u32>());
                    }
                    transpose4x4_u32_neon(&mut r);
                    let mut m = act_m;
                    let yoff = y * 3;
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let vs = if SUB_BG {
                            vdict_sg
                        } else {
                            vreinterpretq_u8_u32(vdupq_n_u32(sgt[c] & 0x00FF_FFFF))
                        };
                        let rb = vreinterpretq_u8_u32(r[c]);
                        let sg = vsubq_u8(vsubq_u8(rb, vqtbl1q_u8(rb, shuf_g)), vs);
                        let pk = vqtbl1q_u8(sg, shuf_pack);
                        vst1q_u8(col4_base.add(c * 160 + yoff), pk);
                    }
                    y += 4;
                }

                let mut m = act_m;
                let pad_start = bh * 3;
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let col_ptr = col4_base.add(c * 160);
                    if pad_h > bh {
                        if SUB_BG && (sgt[c] & 0x00FF_FFFF) != 0 {
                            pad_col_3b_neon(col_ptr, bh, pad_h, sgt[c]);
                        } else {
                            zero_pad_col_neon(col_ptr, pad_start, col_b, zero_u8);
                        }
                    }
                    copy_col_bytes_neon(col_ptr, dst_ptr.add(out_pos), col_b);
                    out_pos += col_b;
                }
                xb += 4;
            }

            if xb < tw {
                out_pos += encode_sc_band_tail_cold::<SUB_BG>(
                    src_base,
                    stride_px,
                    tw,
                    bh,
                    pad_h,
                    tmpl_row,
                    solid_rgb,
                    xb,
                    mask_out,
                    &mut dst[out_pos..],
                );
            }
        }

        out_pos
    }

    #[inline(always)]
    unsafe fn decode_sc_band<const SUB_BG: bool>(
        self,
        src: &[u8],
        mask_in: &[u8],
        dst_base: *mut MaybeUninit<Vec4u8>,
        stride_px: usize,
        tw: usize,
        bh: usize,
        pad_h: usize,
        tmpl_row: Option<*const Vec4u8>,
        solid_rgb: [u8; 3],
    ) -> usize {
        let col_b = pad_h * 3;
        let mut in_pos = 0usize;
        let mut xb = 0usize;

        // SAFETY: NEON is mandatory on AArch64; caller upholds all preconditions.
        unsafe {
            let shuf_unpk = vld1q_u8(
                [
                    0u8, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF,
                ]
                .as_ptr(),
            );
            let shuf_g = vld1q_u8(
                [
                    1u8, 0xFF, 1, 0xFF, 5, 0xFF, 5, 0xFF, 9, 0xFF, 9, 0xFF, 13, 0xFF, 13, 0xFF,
                ]
                .as_ptr(),
            );
            let am = vdupq_n_u32(0xFF00_0000);
            let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
            let vsolid = vdupq_n_u32(solid_bgrx);
            let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
            let vdict_sg = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([
                dict_sg[0], dict_sg[1], dict_sg[2], 0,
            ])));
            let mut col_bgra = MaybeUninit::<ColBgra4>::uninit();
            let col_bgra_base = col_bgra.as_mut_ptr().cast::<u32>();

            while xb + 4 <= tw {
                let blank4 = u32::from((mask_in[xb >> 3] >> (xb & 4)) & 0xF);
                let act_m = (!blank4) & 0xF;
                let vref = match tmpl_row {
                    Some(tp) => vorrq_u32(vld1q_u32(tp.add(xb).cast::<u32>()), am),
                    None => vsolid,
                };
                if act_m == 0 {
                    for k in 0..bh {
                        vst1q_u32(dst_base.add(k * stride_px + xb).cast::<u32>(), vref);
                    }
                    xb += 4;
                    continue;
                }

                let mut ref4 = [0u32; 4];
                let mut sgt = [0u32; 4];
                vst1q_u32(ref4.as_mut_ptr(), vref);
                if !SUB_BG {
                    let vref_b = vreinterpretq_u8_u32(vref);
                    let vref_sg = vsubq_u8(vref_b, vqtbl1q_u8(vref_b, shuf_g));
                    vst1q_u32(sgt.as_mut_ptr(), vreinterpretq_u32_u8(vref_sg));
                }

                for c in 0..4 {
                    let col_ptr = col_bgra_base.add(c * 48);
                    if ((act_m >> c) & 1) != 0 {
                        let vs = if SUB_BG {
                            vdict_sg
                        } else {
                            vreinterpretq_u8_u32(vdupq_n_u32(sgt[c] & 0x00FF_FFFF))
                        };
                        let mut y = 0usize;
                        while y < bh {
                            let off = in_pos + y * 3;
                            let v_in = if off + 16 <= src.len() {
                                vld1q_u8(src.as_ptr().add(off))
                            } else {
                                load_16_tail_neon(src, off, (bh - y).min(4) * 3)
                            };
                            let u = vaddq_u8(vqtbl1q_u8(v_in, shuf_unpk), vs);
                            let px4 = vorrq_u32(
                                vreinterpretq_u32_u8(vaddq_u8(u, vqtbl1q_u8(u, shuf_g))),
                                am,
                            );
                            vst1q_u32(col_ptr.add(y), px4);
                            y += 4;
                        }
                        in_pos += col_b;
                    } else {
                        let vr = vdupq_n_u32(ref4[c]);
                        let mut y = 0usize;
                        while y < bh {
                            vst1q_u32(col_ptr.add(y), vr);
                            y += 4;
                        }
                    }
                }

                let mut y = 0usize;
                while y < bh {
                    let mut r = [vdupq_n_u32(0); 4];
                    for (c, slot) in r.iter_mut().enumerate() {
                        *slot = vld1q_u32(col_bgra_base.add(c * 48 + y));
                    }
                    transpose4x4_u32_neon(&mut r);
                    let lim = (bh - y).min(4);
                    for (k, &row_v) in r.iter().take(lim).enumerate() {
                        vst1q_u32(dst_base.add((y + k) * stride_px + xb).cast::<u32>(), row_v);
                    }
                    y += 4;
                }
                xb += 4;
            }

            if xb < tw {
                in_pos += decode_sc_band_tail_cold::<SUB_BG>(
                    &src[in_pos..],
                    mask_in,
                    dst_base,
                    stride_px,
                    tw,
                    bh,
                    pad_h,
                    tmpl_row,
                    solid_rgb,
                    xb,
                );
            }
        }

        in_pos
    }
}

#[inline(always)]
unsafe fn merge_bgrx_alpha_row_ptr<const CONST_ALPHA: bool>(
    src: *const Vec4u8,
    alpha_p: *const u8,
    const_alpha: u8,
    dst: *mut MaybeUninit<Vec4u8>,
    tw: usize,
) {
    let lim16 = (tw / 16) * 16;
    let lim8 = (tw / 8) * 8;
    // SAFETY: NEON is mandatory on AArch64; caller guarantees `src` readable and
    // `dst` writable for `tw` pixels (identical pointers allowed) and `alpha_p`
    // readable for `tw` bytes when `!CONST_ALPHA`.
    unsafe {
        let src_b = src.cast::<u8>();
        let dst_b = dst.cast::<u8>();
        let const_a16 = vdupq_n_u8(const_alpha);
        let mut x = 0usize;
        while x < lim16 {
            let mut px = vld4q_u8(src_b.add(x * 4));
            px.3 = if CONST_ALPHA {
                const_a16
            } else {
                vld1q_u8(alpha_p.add(x))
            };
            vst4q_u8(dst_b.add(x * 4), px);
            x += 16;
        }
        if x < lim8 {
            let mut px = vld4_u8(src_b.add(x * 4));
            px.3 = if CONST_ALPHA {
                vdup_n_u8(const_alpha)
            } else {
                vld1_u8(alpha_p.add(x))
            };
            vst4_u8(dst_b.add(x * 4), px);
            x += 8;
        }
        while x < tw {
            let px = src.add(x).read();
            let a = if CONST_ALPHA {
                const_alpha
            } else {
                *alpha_p.add(x)
            };
            dst.add(x)
                .write(MaybeUninit::new(Vec4u8(px.0, px.1, px.2, a)));
            x += 1;
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(in crate::filtering) struct Tier;

impl Tier {
    #[inline(always)]
    pub(in crate::filtering) const fn detect() -> Self {
        Self
    }

    #[inline(always)]
    pub(in crate::filtering) const fn stream_align(self) -> usize {
        Kernel::STREAM_ALIGN
    }

    #[inline(always)]
    pub(in crate::filtering) fn dispatch<V: WithRowKernel>(self, visitor: V) -> V::Output {
        visitor.call(Kernel(()))
    }

    #[inline(never)]
    pub(in crate::filtering) fn dispatch_out_of_line<V: WithRowKernel>(
        self,
        visitor: V,
    ) -> V::Output {
        visitor.call(Kernel(()))
    }

    /// # Safety
    /// Caller must uphold all safety preconditions required by `V::call`.
    #[inline(always)]
    pub(in crate::filtering) unsafe fn dispatch_unsafe<V: UnsafeWithRowKernel>(
        self,
        visitor: V,
    ) -> V::Output {
        // SAFETY: Caller upholds all safety preconditions required by `V::call`.
        unsafe { visitor.call(Kernel(())) }
    }

    /// # Safety
    /// Caller must uphold all safety preconditions required by `V::call`.
    #[inline(never)]
    pub(in crate::filtering) unsafe fn dispatch_unsafe_out_of_line<V: UnsafeWithRowKernel>(
        self,
        visitor: V,
    ) -> V::Output {
        // SAFETY: Caller upholds all safety preconditions required by `V::call`.
        unsafe { visitor.call(Kernel(())) }
    }

    #[cfg(test)]
    pub(in crate::filtering) fn supported_tiers() -> Vec<Self> {
        vec![Self]
    }

    #[cfg(test)]
    pub(in crate::filtering) const fn label(self) -> &'static str {
        "neon"
    }
}

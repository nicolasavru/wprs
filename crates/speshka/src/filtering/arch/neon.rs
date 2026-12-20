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

use std::arch::aarch64::int16x8_t;
use std::arch::aarch64::uint8x8_t;
use std::arch::aarch64::uint8x8x3_t;
use std::arch::aarch64::uint8x8x4_t;
use std::arch::aarch64::uint8x16_t;
use std::arch::aarch64::uint8x16x3_t;
use std::arch::aarch64::uint8x16x4_t;
use std::arch::aarch64::uint32x4_t;
use std::arch::aarch64::vabsq_s8;
use std::arch::aarch64::vabsq_s16;
use std::arch::aarch64::vadd_u8;
use std::arch::aarch64::vaddq_s16;
use std::arch::aarch64::vaddq_u8;
use std::arch::aarch64::vaddq_u32;
use std::arch::aarch64::vaddq_u64;
use std::arch::aarch64::vaddv_u8;
use std::arch::aarch64::vaddvq_s32;
use std::arch::aarch64::vaddvq_u16;
use std::arch::aarch64::vaddvq_u32;
use std::arch::aarch64::vand_u8;
use std::arch::aarch64::vandq_s16;
use std::arch::aarch64::vandq_u8;
use std::arch::aarch64::vandq_u32;
use std::arch::aarch64::vbicq_u32;
use std::arch::aarch64::vbslq_u8;
use std::arch::aarch64::vbslq_u32;
use std::arch::aarch64::vceq_u8;
use std::arch::aarch64::vceqq_u8;
use std::arch::aarch64::vceqq_u32;
use std::arch::aarch64::vceqzq_u32;
use std::arch::aarch64::vcgeq_u16;
use std::arch::aarch64::vcgeq_u32;
use std::arch::aarch64::vcgtq_s16;
use std::arch::aarch64::vcleq_u16;
use std::arch::aarch64::vcltq_u32;
use std::arch::aarch64::vcombine_u8;
use std::arch::aarch64::vdup_n_u8;
use std::arch::aarch64::vdupq_laneq_u8;
use std::arch::aarch64::vdupq_laneq_u32;
use std::arch::aarch64::vdupq_n_s16;
use std::arch::aarch64::vdupq_n_u8;
use std::arch::aarch64::vdupq_n_u16;
use std::arch::aarch64::vdupq_n_u32;
use std::arch::aarch64::veorq_s16;
use std::arch::aarch64::veorq_u32;
use std::arch::aarch64::veorq_u64;
use std::arch::aarch64::vextq_u8;
use std::arch::aarch64::vextq_u32;
use std::arch::aarch64::vget_high_u8;
use std::arch::aarch64::vget_low_u8;
use std::arch::aarch64::vget_low_u32;
use std::arch::aarch64::vgetq_lane_u32;
use std::arch::aarch64::vgetq_lane_u64;
use std::arch::aarch64::vld1_u8;
use std::arch::aarch64::vld1q_s16;
use std::arch::aarch64::vld1q_u8;
use std::arch::aarch64::vld1q_u16;
use std::arch::aarch64::vld1q_u32;
use std::arch::aarch64::vld3_u8;
use std::arch::aarch64::vld3q_u8;
use std::arch::aarch64::vld4_u8;
use std::arch::aarch64::vld4q_u8;
use std::arch::aarch64::vmaxq_s16;
use std::arch::aarch64::vmaxvq_u32;
use std::arch::aarch64::vmin_u8;
use std::arch::aarch64::vminq_s16;
use std::arch::aarch64::vminq_u8;
use std::arch::aarch64::vmovl_s8;
use std::arch::aarch64::vmovl_u8;
use std::arch::aarch64::vmovn_u16;
use std::arch::aarch64::vmull_high_u32;
use std::arch::aarch64::vmull_u32;
use std::arch::aarch64::vmulq_u32;
#[cfg(not(miri))]
use std::arch::aarch64::vnegq_s32;
use std::arch::aarch64::vorrq_u8;
use std::arch::aarch64::vorrq_u32;
use std::arch::aarch64::vpadd_u8;
use std::arch::aarch64::vpaddlq_u8;
use std::arch::aarch64::vpaddq_u8;
use std::arch::aarch64::vqsubq_u8;
use std::arch::aarch64::vqtbl1q_u8;
use std::arch::aarch64::vreinterpret_s8_u8;
use std::arch::aarch64::vreinterpretq_s8_u8;
use std::arch::aarch64::vreinterpretq_s16_u16;
use std::arch::aarch64::vreinterpretq_s32_u32;
use std::arch::aarch64::vreinterpretq_u8_s8;
use std::arch::aarch64::vreinterpretq_u8_u16;
use std::arch::aarch64::vreinterpretq_u8_u32;
use std::arch::aarch64::vreinterpretq_u16_s16;
use std::arch::aarch64::vreinterpretq_u16_u8;
use std::arch::aarch64::vreinterpretq_u32_u8;
use std::arch::aarch64::vreinterpretq_u32_u16;
use std::arch::aarch64::vreinterpretq_u32_u64;
use std::arch::aarch64::vreinterpretq_u64_u32;
use std::arch::aarch64::vshlq_n_s16;
use std::arch::aarch64::vshlq_n_u8;
use std::arch::aarch64::vshlq_n_u32;
#[cfg(not(miri))]
use std::arch::aarch64::vshlq_u32;
use std::arch::aarch64::vshr_n_u8;
use std::arch::aarch64::vshrq_n_s16;
use std::arch::aarch64::vshrq_n_u8;
use std::arch::aarch64::vshrq_n_u16;
use std::arch::aarch64::vshrq_n_u32;
use std::arch::aarch64::vst1_u8;
use std::arch::aarch64::vst1q_u8;
use std::arch::aarch64::vst1q_u32;
use std::arch::aarch64::vst3_u8;
use std::arch::aarch64::vst3q_u8;
use std::arch::aarch64::vst4_u8;
use std::arch::aarch64::vst4q_u8;
use std::arch::aarch64::vsub_u8;
use std::arch::aarch64::vsubq_s16;
use std::arch::aarch64::vsubq_u8;
use std::arch::aarch64::vsubq_u32;
use std::arch::aarch64::vtrn1q_u32;
use std::arch::aarch64::vtrn1q_u64;
use std::arch::aarch64::vtrn2q_u32;
use std::arch::aarch64::vtrn2q_u64;
use std::arch::aarch64::vtstq_u8;
use std::arch::aarch64::vtstq_u32;
use std::arch::aarch64::vuzp1q_s16;
use std::arch::aarch64::vuzp1q_u32;
use std::arch::aarch64::vuzp2q_s16;
use std::arch::aarch64::vuzp2q_u32;
use std::arch::aarch64::vzip1q_u8;
use std::arch::aarch64::vzip1q_u16;
use std::arch::aarch64::vzip2q_u16;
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
use crate::filtering::StripRansKernel;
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
use crate::filtering::palette::CHROMA_BLEED_U_THRESH;
use crate::filtering::palette::CHROMA_BLEED_V_THRESH;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_1bpp_scalar;
use crate::filtering::palette::decode_palette_2bpp_scalar;
use crate::filtering::palette::decode_palette_4bpp_scalar;
use crate::filtering::palette::decode_palette_8bpp_scalar;
use crate::filtering::palette::has_chroma_bleed_2x2_row_pair_scalar;
use crate::filtering::palette::pack_palette_indices_scalar;
use crate::filtering::palette::scan_bimodal_row_scalar;
use crate::filtering::palette::scan_guillotine_strip_row_scalar;
use crate::filtering::strip_rans::BANDS;
use crate::filtering::strip_rans::ESC_SYM;
use crate::filtering::strip_rans::MAX_BH;
use crate::filtering::strip_rans::MAX_GROUP_WORDS;
use crate::filtering::strip_rans::MAX_PLANE_BYTES;
use crate::filtering::strip_rans::MAX_PW;
use crate::filtering::strip_rans::N_CTX;
use crate::filtering::strip_rans::N_GROUPS;
use crate::filtering::strip_rans::N_LANES;
use crate::filtering::strip_rans::PROB_BITS;
use crate::filtering::strip_rans::PROB_MASK;
use crate::filtering::strip_rans::PROB_SCALE;
use crate::filtering::strip_rans::RANS_L;
use crate::filtering::strip_rans::StripRansDecScratch;
use crate::filtering::strip_rans::StripRansEncScratch;
use crate::filtering::strip_rans::TABLES;
use crate::filtering::strip_rans::bgra_to_planes_scalar;
use crate::filtering::strip_rans::planes_to_bgra_scalar;
use crate::filtering::strip_rans::unpack_escapes32_checked;
use crate::filtering::strip_rans::validate_row_ctx_active;
use crate::filtering::strip_rans::verify_decode_eos;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
use crate::format::TILE_H;
use crate::format::packed_palette_indices_len;
use crate::prelude::*;
use crate::vec4u8::Vec4u8;

/// Table indices repeating pixel 3 (`bytes 9, 10, 11`) across all four 3-byte
/// pixel slots inside a 16-byte NEON vector.
const LAST3_TBL: [u8; 16] = [9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9];

/// Max 16-byte vectors accumulated in a `uint8x16_t` capped-SAD accumulator
/// before folding via `vpaddlq_u8` + `vaddvq_u16` (`31 * ROW_COST_CAP = 248 <= 255`).
const COST_CHUNK_VECS: usize = (u8::MAX / ROW_COST_CAP) as usize;

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[inline]
#[target_feature(enable = "neon")]
fn abs_signed_u8(v: uint8x16_t) -> uint8x16_t {
    // `vabsq_s8(-128)` wraps to `-128` (`0x80`), which reinterpreted as `u8`
    // is `128 == (-128i8).unsigned_abs()`.
    vreinterpretq_u8_s8(vabsq_s8(vreinterpretq_s8_u8(v)))
}

#[derive(Copy, Clone)]
pub(super) struct Kernel(());

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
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
    fn diff_and_update_copied_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        prev_shadow: &[Vec4u8],
        dst_shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe {
            simd_bytes::diff_and_update_copied_row::<NeonBytes, HAS_ALPHA>(
                src,
                prev_shadow,
                dst_shadow,
            )
        }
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

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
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
    let src_base = src.ptr().cast::<u8>();
    let sb16 = vdupq_n_u8(sub_sg[0]);
    let sg16 = vdupq_n_u8(sub_sg[1]);
    let sr16 = vdupq_n_u8(sub_sg[2]);
    while x < lim {
        // SAFETY: `x + 16 <= lim <= tw == src.len()`.
        let px = unsafe { vld4q_u8(src_base.add(x * 4)) };
        let mut b = vsubq_u8(px.0, px.1);
        let mut g = px.1;
        let mut r = vsubq_u8(px.2, px.1);
        if SUB_BG {
            b = vsubq_u8(b, sb16);
            g = vsubq_u8(g, sg16);
            r = vsubq_u8(r, sr16);
        }
        // SAFETY: `x + 16 <= tw` so `(x + 16) * 3 <= dst_bgr.len()`, and `dst_alpha.len() == tw` when `HAS_ALPHA`.
        unsafe {
            vst3q_u8(dst_bgr.as_mut_ptr().add(x * 3), uint8x16x3_t(b, g, r));
            if HAS_ALPHA {
                vst1q_u8(dst_alpha.as_mut_ptr().add(x), px.3);
            }
        }
        x += 16;
    }
    if x + 8 <= tw {
        // SAFETY: `x + 8 <= tw == src.len()`.
        let px = unsafe { vld4_u8(src_base.add(x * 4)) };
        let mut b = vsub_u8(px.0, px.1);
        let mut g = px.1;
        let mut r = vsub_u8(px.2, px.1);
        if SUB_BG {
            b = vsub_u8(b, vdup_n_u8(sub_sg[0]));
            g = vsub_u8(g, vdup_n_u8(sub_sg[1]));
            r = vsub_u8(r, vdup_n_u8(sub_sg[2]));
        }
        // SAFETY: `x + 8 <= tw` so `(x + 8) * 3 <= dst_bgr.len()`, and `dst_alpha.len() == tw` when `HAS_ALPHA`.
        unsafe {
            vst3_u8(dst_bgr.as_mut_ptr().add(x * 3), uint8x8x3_t(b, g, r));
            if HAS_ALPHA {
                vst1_u8(dst_alpha.as_mut_ptr().add(x), px.3);
            }
        }
        x += 8;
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

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn subgreen_bgr3_to_bgra_impl<const CONST_ALPHA: bool, const ADD_BG: bool>(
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
    let const_a = vdupq_n_u8(const_alpha);
    let ab16 = vdupq_n_u8(add_sg[0]);
    let ag16 = vdupq_n_u8(add_sg[1]);
    let ar16 = vdupq_n_u8(add_sg[2]);
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    while x < lim {
        // SAFETY: `x + 16 <= lim <= tw` guarantees `(x + 16) * 3 <= src_bgr.len()`.
        let bgr = unsafe { vld3q_u8(src_bgr.as_ptr().add(x * 3)) };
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
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 16 <= tw`.
            unsafe { vld1q_u8(alpha_row.as_ptr().add(x)) }
        };
        // SAFETY: `x + 16 <= tw == dst.len()`.
        unsafe { vst4q_u8(dst_base.add(x * 4), uint8x16x4_t(b, g, r, a)) };
        x += 16;
    }
    if x + 8 <= tw {
        // SAFETY: `x + 8 <= tw` guarantees `(x + 8) * 3 <= src_bgr.len()`.
        let bgr = unsafe { vld3_u8(src_bgr.as_ptr().add(x * 3)) };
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
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 8 <= tw`.
            unsafe { vld1_u8(alpha_row.as_ptr().add(x)) }
        };
        // SAFETY: `x + 8 <= tw == dst.len()`.
        unsafe { vst4_u8(dst_base.add(x * 4), uint8x8x4_t(b, g, r, a)) };
        x += 8;
    }
    let bgr_tail = src_bgr[x * 3..].as_chunks::<3>().0;
    if CONST_ALPHA {
        for (out, &[b_g, g, r_g]) in dst[x..].iter_mut().zip(bgr_tail) {
            let (db, g, dr) = if ADD_BG {
                (
                    b_g.wrapping_add(add_sg[0]),
                    g.wrapping_add(add_sg[1]),
                    r_g.wrapping_add(add_sg[2]),
                )
            } else {
                (b_g, g, r_g)
            };
            out.write(Vec4u8(
                db.wrapping_add(g),
                g,
                dr.wrapping_add(g),
                const_alpha,
            ));
        }
    } else {
        for ((out, &[b_g, g, r_g]), &a) in dst[x..].iter_mut().zip(bgr_tail).zip(&alpha_row[x..]) {
            let (db, g, dr) = if ADD_BG {
                (
                    b_g.wrapping_add(add_sg[0]),
                    g.wrapping_add(add_sg[1]),
                    r_g.wrapping_add(add_sg[2]),
                )
            } else {
                (b_g, g, r_g)
            };
            out.write(Vec4u8(db.wrapping_add(g), g, dr.wrapping_add(g), a));
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_sub3_forward_and_costs_impl(cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
    let len = cur.len().min(dst.len());
    let cur = &cur[..len];
    let dst = &mut dst[..len];
    let v_cap = vdupq_n_u8(ROW_COST_CAP);
    let zero = vdupq_n_u8(0);
    let mut s_none = 0u64;
    let mut s_sub = 0u64;
    let mut prev = zero;
    let lim = {
        let cur_chunks = cur.as_chunks::<16>().0;
        let dst_chunks = dst.as_chunks_mut::<16>().0;
        let n_vecs = cur_chunks.len();
        let mut vi = 0usize;
        while vi < n_vecs {
            let end = (vi + COST_CHUNK_VECS).min(n_vecs);
            let mut acc_none = zero;
            let mut acc_sub = zero;
            for (src_chunk, dst_chunk) in cur_chunks[vi..end].iter().zip(&mut dst_chunks[vi..end]) {
                let c: uint8x16_t = bytemuck::cast(*src_chunk);
                let shifted = vextq_u8::<13>(prev, c);
                let sub = vsubq_u8(c, shifted);
                prev = c;
                *dst_chunk = bytemuck::cast(sub);
                acc_none = vaddq_u8(acc_none, vminq_u8(abs_signed_u8(c), v_cap));
                acc_sub = vaddq_u8(acc_sub, vminq_u8(abs_signed_u8(sub), v_cap));
            }
            s_none += u64::from(vaddvq_u16(vpaddlq_u8(acc_none)));
            s_sub += u64::from(vaddvq_u16(vpaddlq_u8(acc_sub)));
            vi = end;
        }
        n_vecs * 16
    };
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

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_up_forward_and_costs_all4_impl(cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
    let len = cur.len().min(prev.len()).min(dst_up.len());
    let cur = &cur[..len];
    let prev = &prev[..len];
    let dst_up = &mut dst_up[..len];
    let v_cap = vdupq_n_u8(ROW_COST_CAP);
    let zero = vdupq_n_u8(0);
    let mut sums = [0u64; 4];
    let mut prev_c = zero;
    let mut prev_up = zero;
    let lim = {
        let cur_chunks = cur.as_chunks::<16>().0;
        let prev_chunks = prev.as_chunks::<16>().0;
        let dst_chunks = dst_up.as_chunks_mut::<16>().0;
        let n_vecs = cur_chunks.len();
        let mut vi = 0usize;
        while vi < n_vecs {
            let end = (vi + COST_CHUNK_VECS).min(n_vecs);
            let mut acc0 = zero;
            let mut acc1 = zero;
            let mut acc2 = zero;
            let mut acc3 = zero;
            for ((cur_chunk, prev_chunk), dst_chunk) in cur_chunks[vi..end]
                .iter()
                .zip(&prev_chunks[vi..end])
                .zip(&mut dst_chunks[vi..end])
            {
                let c: uint8x16_t = bytemuck::cast(*cur_chunk);
                let u: uint8x16_t = bytemuck::cast(*prev_chunk);
                let up = vsubq_u8(c, u);
                *dst_chunk = bytemuck::cast(up);
                let sub = vsubq_u8(c, vextq_u8::<13>(prev_c, c));
                let su = vsubq_u8(up, vextq_u8::<13>(prev_up, up));
                prev_c = c;
                prev_up = up;
                acc0 = vaddq_u8(acc0, vminq_u8(abs_signed_u8(c), v_cap));
                acc1 = vaddq_u8(acc1, vminq_u8(abs_signed_u8(sub), v_cap));
                acc2 = vaddq_u8(acc2, vminq_u8(abs_signed_u8(up), v_cap));
                acc3 = vaddq_u8(acc3, vminq_u8(abs_signed_u8(su), v_cap));
            }
            sums[0] += u64::from(vaddvq_u16(vpaddlq_u8(acc0)));
            sums[1] += u64::from(vaddvq_u16(vpaddlq_u8(acc1)));
            sums[2] += u64::from(vaddvq_u16(vpaddlq_u8(acc2)));
            sums[3] += u64::from(vaddvq_u16(vpaddlq_u8(acc3)));
            vi = end;
        }
        n_vecs * 16
    };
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
        sums[0] += capped_sad_byte(c);
        sums[1] += capped_sad_byte(sub);
        sums[2] += capped_sad_byte(up);
        sums[3] += capped_sad_byte(su);
    }
    sums
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_sub3_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let src = &src[..len];
    let dst = &mut dst[..len];
    let mut prev = vdupq_n_u8(0);
    let lim = {
        let src_chunks = src.as_chunks::<16>().0;
        let dst_chunks = dst.as_chunks_mut::<16>().0;
        for (src_chunk, dst_chunk) in src_chunks.iter().zip(dst_chunks) {
            let v: uint8x16_t = bytemuck::cast(*src_chunk);
            let shifted = vextq_u8::<13>(prev, v);
            *dst_chunk = bytemuck::cast(vsubq_u8(v, shifted));
            prev = v;
        }
        src_chunks.len() * 16
    };
    for j in lim..len {
        let p = if j >= 3 { src[j - 3] } else { 0 };
        dst[j] = src[j].wrapping_sub(p);
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_sub3_forward_in_place_impl(buf: &mut [u8]) {
    let mut rem = buf;
    while rem.len() >= 19 {
        let n = rem.len();
        let v: uint8x16_t = bytemuck::cast(*rem[n - 16..n].as_array::<16>().unwrap());
        let sh: uint8x16_t = bytemuck::cast(*rem[n - 19..n - 3].as_array::<16>().unwrap());
        *rem[n - 16..n].as_mut_array::<16>().unwrap() = bytemuck::cast(vsubq_u8(v, sh));
        rem = &mut rem[..n - 16];
    }
    if rem.len() >= 16 {
        if rem.len() == 18 {
            rem[17] = rem[17].wrapping_sub(rem[14]);
        }
        if rem.len() >= 17 {
            rem[16] = rem[16].wrapping_sub(rem[13]);
        }
        let head = rem.first_chunk_mut::<16>().unwrap();
        let v0: uint8x16_t = bytemuck::cast(*head);
        let sh0 = vextq_u8::<13>(vdupq_n_u8(0), v0);
        *head = bytemuck::cast(vsubq_u8(v0, sh0));
        return;
    }
    while rem.len() > 3 {
        let n = rem.len();
        rem[n - 1] = rem[n - 1].wrapping_sub(rem[n - 4]);
        rem = &mut rem[..n - 1];
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    assert_eq!(dst.len(), len);
    // Two parallel 12-byte lanes (24 B = 8 px) compute intra-lane prefix sums
    // off the carry critical path, reducing the loop-carried recurrence to a
    // single 16-byte add per 24 B (breaking the serial `add -> add -> tbl`
    // chain) while keeping overlapping 16 B loads/stores in bounds (`rem >= 28`).
    let mut src = src;
    let mut dst = dst;
    let zero = vdupq_n_u8(0);
    let tbl: uint8x16_t = bytemuck::cast(LAST3_TBL);
    let mut carry = zero;
    while let (Some(s28), Some(d28)) = (src.first_chunk::<28>(), dst.first_chunk_mut::<28>()) {
        let mut p0: uint8x16_t = bytemuck::cast(*s28[0..16].as_array::<16>().unwrap());
        let mut p1: uint8x16_t = bytemuck::cast(*s28[12..28].as_array::<16>().unwrap());
        p0 = vaddq_u8(p0, vextq_u8::<13>(zero, p0));
        p1 = vaddq_u8(p1, vextq_u8::<13>(zero, p1));
        p0 = vaddq_u8(p0, vextq_u8::<10>(zero, p0));
        p1 = vaddq_u8(p1, vextq_u8::<10>(zero, p1));
        let b0 = vqtbl1q_u8(p0, tbl);
        let b01 = vqtbl1q_u8(vaddq_u8(p0, p1), tbl);
        let c0 = carry;
        let c1 = vaddq_u8(carry, b0);
        carry = vaddq_u8(carry, b01);
        *d28[0..16].as_mut_array::<16>().unwrap() = bytemuck::cast(vaddq_u8(p0, c0));
        *d28[12..28].as_mut_array::<16>().unwrap() = bytemuck::cast(vaddq_u8(p1, c1));
        src = &src[24..];
        dst = &mut dst[24..];
    }
    if let (Some(s16), Some(d16)) = (src.first_chunk::<16>(), dst.first_chunk_mut::<16>()) {
        let mut v: uint8x16_t = bytemuck::cast(*s16);
        v = vaddq_u8(v, vextq_u8::<13>(zero, v));
        v = vaddq_u8(v, vextq_u8::<10>(zero, v));
        v = vaddq_u8(v, carry);
        carry = vqtbl1q_u8(v, tbl);
        *d16 = bytemuck::cast(v);
        src = &src[12..];
        dst = &mut dst[12..];
    }
    if !src.is_empty() {
        let c: [u8; 16] = bytemuck::cast(carry);
        let mut acc = [c[0], c[1], c[2]];
        let (src_px, src_rem) = src.as_chunks::<3>();
        let (dst_px, dst_rem) = dst.as_chunks_mut::<3>();
        for (s, d) in src_px.iter().zip(dst_px) {
            acc[0] = acc[0].wrapping_add(s[0]);
            d[0] = acc[0];
            acc[1] = acc[1].wrapping_add(s[1]);
            d[1] = acc[1];
            acc[2] = acc[2].wrapping_add(s[2]);
            d[2] = acc[2];
        }
        for ((slot, &s), d) in acc.iter_mut().zip(src_rem).zip(dst_rem) {
            *slot = slot.wrapping_add(s);
            *d = *slot;
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    assert_eq!(src.len(), len);
    assert_eq!(prev.len(), len);
    assert_eq!(dst.len(), len);
    assert!(len.is_multiple_of(3));
    let mut src = src;
    let mut prev = prev;
    let mut dst = dst;
    let zero = vdupq_n_u8(0);
    let tbl: uint8x16_t = bytemuck::cast(LAST3_TBL);
    let mut carry = zero;
    while let (Some(s28), Some(p28), Some(d28)) = (
        src.first_chunk::<28>(),
        prev.first_chunk::<28>(),
        dst.first_chunk_mut::<28>(),
    ) {
        let mut p0: uint8x16_t = bytemuck::cast(*s28[0..16].as_array::<16>().unwrap());
        let mut p1: uint8x16_t = bytemuck::cast(*s28[12..28].as_array::<16>().unwrap());
        p0 = vaddq_u8(p0, vextq_u8::<13>(zero, p0));
        p1 = vaddq_u8(p1, vextq_u8::<13>(zero, p1));
        p0 = vaddq_u8(p0, vextq_u8::<10>(zero, p0));
        p1 = vaddq_u8(p1, vextq_u8::<10>(zero, p1));
        let b0 = vqtbl1q_u8(p0, tbl);
        let b01 = vqtbl1q_u8(vaddq_u8(p0, p1), tbl);
        let c0 = carry;
        let c1 = vaddq_u8(carry, b0);
        carry = vaddq_u8(carry, b01);
        let u0: uint8x16_t = bytemuck::cast(*p28[0..16].as_array::<16>().unwrap());
        let u1: uint8x16_t = bytemuck::cast(*p28[12..28].as_array::<16>().unwrap());
        *d28[0..16].as_mut_array::<16>().unwrap() = bytemuck::cast(vaddq_u8(vaddq_u8(p0, u0), c0));
        *d28[12..28].as_mut_array::<16>().unwrap() = bytemuck::cast(vaddq_u8(vaddq_u8(p1, u1), c1));
        src = &src[24..];
        prev = &prev[24..];
        dst = &mut dst[24..];
    }
    if let (Some(s16), Some(p16), Some(d16)) = (
        src.first_chunk::<16>(),
        prev.first_chunk::<16>(),
        dst.first_chunk_mut::<16>(),
    ) {
        let mut v: uint8x16_t = bytemuck::cast(*s16);
        v = vaddq_u8(v, vextq_u8::<13>(zero, v));
        v = vaddq_u8(v, vextq_u8::<10>(zero, v));
        v = vaddq_u8(v, carry);
        carry = vqtbl1q_u8(v, tbl);
        let u: uint8x16_t = bytemuck::cast(*p16);
        *d16 = bytemuck::cast(vaddq_u8(v, u));
        src = &src[12..];
        prev = &prev[12..];
        dst = &mut dst[12..];
    }
    if !src.is_empty() {
        let c: [u8; 16] = bytemuck::cast(carry);
        let mut acc = [c[0], c[1], c[2]];
        let src_px = src.as_chunks::<3>().0;
        let prev_px = prev.as_chunks::<3>().0;
        let dst_px = dst.as_chunks_mut::<3>().0;
        for ((s, p), d) in src_px.iter().zip(prev_px).zip(dst_px) {
            acc[0] = acc[0].wrapping_add(s[0]);
            d[0] = acc[0].wrapping_add(p[0]);
            acc[1] = acc[1].wrapping_add(s[1]);
            d[1] = acc[1].wrapping_add(p[1]);
            acc[2] = acc[2].wrapping_add(s[2]);
            d[2] = acc[2].wrapping_add(p[2]);
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_up_subgreen_bgr3_to_bgra_impl<const CONST_ALPHA: bool, const WRITE_DEC: bool>(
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
    let const_a = vdupq_n_u8(const_alpha);
    let filt_p = filt_bgr.as_ptr();
    let prev_p = prev_bgr.as_ptr();
    let dec_p = cur_dec.as_mut_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    while x < lim {
        // SAFETY: `x + 16 <= lim <= tw` guarantees `(x + 16) * 3 <= row_b`.
        let (f, u) = unsafe { (vld3q_u8(filt_p.add(x * 3)), vld3q_u8(prev_p.add(x * 3))) };
        let db = vaddq_u8(f.0, u.0);
        let dg = vaddq_u8(f.1, u.1);
        let dr = vaddq_u8(f.2, u.2);
        if WRITE_DEC {
            // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `(x + 16) * 3 <= row_b`.
            unsafe { vst3q_u8(dec_p.add(x * 3), uint8x16x3_t(db, dg, dr)) };
        }
        let b = vaddq_u8(db, dg);
        let r = vaddq_u8(dr, dg);
        let a = if CONST_ALPHA {
            const_a
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 16 <= tw`.
            unsafe { vld1q_u8(alpha_p.add(x)) }
        };
        // SAFETY: `x + 16 <= tw == dst.len()`.
        unsafe { vst4q_u8(dst_base.add(x * 4), uint8x16x4_t(b, dg, r, a)) };
        x += 16;
    }
    if x + 8 <= tw {
        // SAFETY: `x + 8 <= tw` guarantees `(x + 8) * 3 <= row_b`.
        let (f, u) = unsafe { (vld3_u8(filt_p.add(x * 3)), vld3_u8(prev_p.add(x * 3))) };
        let db = vadd_u8(f.0, u.0);
        let dg = vadd_u8(f.1, u.1);
        let dr = vadd_u8(f.2, u.2);
        if WRITE_DEC {
            // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `(x + 8) * 3 <= row_b`.
            unsafe { vst3_u8(dec_p.add(x * 3), uint8x8x3_t(db, dg, dr)) };
        }
        let b = vadd_u8(db, dg);
        let r = vadd_u8(dr, dg);
        let a = if CONST_ALPHA {
            vdup_n_u8(const_alpha)
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 8 <= tw`.
            unsafe { vld1_u8(alpha_p.add(x)) }
        };
        // SAFETY: `x + 8 <= tw == dst.len()`.
        unsafe { vst4_u8(dst_base.add(x * 4), uint8x8x4_t(b, dg, r, a)) };
        x += 8;
    }
    let filt_tail = filt_bgr[x * 3..].as_chunks::<3>().0;
    let prev_tail = prev_bgr[x * 3..].as_chunks::<3>().0;
    let write_px = |out: &mut MaybeUninit<Vec4u8>,
                    f: [u8; 3],
                    p: [u8; 3],
                    dec: Option<&mut [u8; 3]>,
                    a: u8| {
        let db = f[0].wrapping_add(p[0]);
        let dg = f[1].wrapping_add(p[1]);
        let dr = f[2].wrapping_add(p[2]);
        if let Some(d) = dec {
            *d = [db, dg, dr];
        }
        out.write(Vec4u8(db.wrapping_add(dg), dg, dr.wrapping_add(dg), a));
    };
    if WRITE_DEC {
        let dec_tail = cur_dec[x * 3..].as_chunks_mut::<3>().0;
        if CONST_ALPHA {
            for (((out, &f), &p), dec) in dst[x..]
                .iter_mut()
                .zip(filt_tail)
                .zip(prev_tail)
                .zip(dec_tail)
            {
                write_px(out, f, p, Some(dec), const_alpha);
            }
        } else {
            for ((((out, &f), &p), dec), &a) in dst[x..]
                .iter_mut()
                .zip(filt_tail)
                .zip(prev_tail)
                .zip(dec_tail)
                .zip(&alpha_row[x..])
            {
                write_px(out, f, p, Some(dec), a);
            }
        }
    } else if CONST_ALPHA {
        for ((out, &f), &p) in dst[x..].iter_mut().zip(filt_tail).zip(prev_tail) {
            write_px(out, f, p, None, const_alpha);
        }
    } else {
        for (((out, &f), &p), &a) in dst[x..]
            .iter_mut()
            .zip(filt_tail)
            .zip(prev_tail)
            .zip(&alpha_row[x..])
        {
            write_px(out, f, p, None, a);
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len());
    let (src_chunks, src_rem) = src.as_chunks::<16>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let mut v: uint8x16_t = bytemuck::cast(*s);
        v = vaddq_u8(v, vextq_u8::<15>(zero, v));
        v = vaddq_u8(v, vextq_u8::<14>(zero, v));
        v = vaddq_u8(v, vextq_u8::<12>(zero, v));
        v = vaddq_u8(v, vextq_u8::<8>(zero, v));
        v = vaddq_u8(v, carry);
        carry = vdupq_laneq_u8::<15>(v);
        *d = bytemuck::cast(v);
    }
    let mut acc = dst_chunks.last().map_or(0, |c| c[15]);
    for (&s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        acc = acc.wrapping_add(s);
        *d = acc;
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn merge_bgrx_alpha_row_impl<const CONST_ALPHA: bool>(
    src: &[Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(src.len(), tw);
    assert!(CONST_ALPHA || alpha_row.len() == tw);

    if CONST_ALPHA {
        // Contiguous `ldp/ldp + 4x (bic + orr) + stp/stp` avoids both 4-way
        // `ld4`/`st4` deinterleave/reinterleave uOps and LLVM's 2-register
        // `tbl` lowering of constant-mask `vbslq_u8`.
        let alpha_mask = vdupq_n_u32(0xFF00_0000);
        let const_a4 = vdupq_n_u32(u32::from(const_alpha) << 24);
        let (src16, src_rem16) = src.as_chunks::<16>();
        let (dst16, dst_rem16) = dst.as_chunks_mut::<16>();
        for (s_chunk, d_chunk) in src16.iter().zip(dst16.iter_mut()) {
            let [v0, v1, v2, v3]: [uint32x4_t; 4] = bytemuck::cast(*s_chunk);
            let o0 = vorrq_u32(vbicq_u32(v0, alpha_mask), const_a4);
            let o1 = vorrq_u32(vbicq_u32(v1, alpha_mask), const_a4);
            let o2 = vorrq_u32(vbicq_u32(v2, alpha_mask), const_a4);
            let o3 = vorrq_u32(vbicq_u32(v3, alpha_mask), const_a4);
            d_chunk.write_copy_of_slice(&bytemuck::cast::<[uint32x4_t; 4], [Vec4u8; 16]>([
                o0, o1, o2, o3,
            ]));
        }
        let (src4, src_tail) = src_rem16.as_chunks::<4>();
        let (dst4, dst_tail) = dst_rem16.as_chunks_mut::<4>();
        for (s_chunk, d_chunk) in src4.iter().zip(dst4.iter_mut()) {
            let v: uint32x4_t = bytemuck::cast(*s_chunk);
            let out = vorrq_u32(vbicq_u32(v, alpha_mask), const_a4);
            d_chunk.write_copy_of_slice(&bytemuck::cast::<uint32x4_t, [Vec4u8; 4]>(out));
        }
        for (&px, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            d.write(Vec4u8(px.0, px.1, px.2, const_alpha));
        }
    } else {
        let src_b = src.as_ptr().cast::<u8>();
        let dst_b = dst.as_mut_ptr().cast::<u8>();
        let alpha_p = alpha_row.as_ptr();
        let lim16 = tw & !15;
        let lim8 = tw & !7;
        let mut x = 0usize;
        while x < lim16 {
            // SAFETY: `x + 16 <= lim16 <= tw`, matching `src`, `alpha_row`, and `dst`.
            unsafe {
                let mut px = vld4q_u8(src_b.add(x * 4));
                px.3 = vld1q_u8(alpha_p.add(x));
                vst4q_u8(dst_b.add(x * 4), px);
            }
            x += 16;
        }
        if x < lim8 {
            // SAFETY: `x + 8 <= lim8 <= tw`, matching `src`, `alpha_row`, and `dst`.
            unsafe {
                let mut px = vld4_u8(src_b.add(x * 4));
                px.3 = vld1_u8(alpha_p.add(x));
                vst4_u8(dst_b.add(x * 4), px);
            }
            x += 8;
        }
        for ((&px, d), &a) in src[x..]
            .iter()
            .zip(dst[x..].iter_mut())
            .zip(&alpha_row[x..])
        {
            d.write(Vec4u8(px.0, px.1, px.2, a));
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn merge_bgrx_alpha_row_in_place_impl<const CONST_ALPHA: bool>(
    pixels: &mut [Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
) {
    let tw = pixels.len();
    assert!(CONST_ALPHA || alpha_row.len() == tw);

    if CONST_ALPHA {
        let alpha_mask = vdupq_n_u32(0xFF00_0000);
        let const_a4 = vdupq_n_u32(u32::from(const_alpha) << 24);
        let (px16, px_rem16) = pixels.as_chunks_mut::<16>();
        for chunk in px16.iter_mut() {
            let [v0, v1, v2, v3]: [uint32x4_t; 4] = bytemuck::cast(*chunk);
            let o0 = vorrq_u32(vbicq_u32(v0, alpha_mask), const_a4);
            let o1 = vorrq_u32(vbicq_u32(v1, alpha_mask), const_a4);
            let o2 = vorrq_u32(vbicq_u32(v2, alpha_mask), const_a4);
            let o3 = vorrq_u32(vbicq_u32(v3, alpha_mask), const_a4);
            *chunk = bytemuck::cast([o0, o1, o2, o3]);
        }
        let (px4, px_tail) = px_rem16.as_chunks_mut::<4>();
        for chunk in px4.iter_mut() {
            let v: uint32x4_t = bytemuck::cast(*chunk);
            *chunk = bytemuck::cast(vorrq_u32(vbicq_u32(v, alpha_mask), const_a4));
        }
        for px in px_tail.iter_mut() {
            px.3 = const_alpha;
        }
    } else {
        let ptr_b = pixels.as_mut_ptr().cast::<u8>();
        let alpha_p = alpha_row.as_ptr();
        let lim16 = tw & !15;
        let lim8 = tw & !7;
        let mut x = 0usize;
        while x < lim16 {
            // SAFETY: `x + 16 <= lim16 <= tw`, matching `pixels` and `alpha_row`.
            unsafe {
                let mut px = vld4q_u8(ptr_b.add(x * 4));
                px.3 = vld1q_u8(alpha_p.add(x));
                vst4q_u8(ptr_b.add(x * 4), px);
            }
            x += 16;
        }
        if x < lim8 {
            // SAFETY: `x + 8 <= lim8 <= tw`, matching `pixels` and `alpha_row`.
            unsafe {
                let mut px = vld4_u8(ptr_b.add(x * 4));
                px.3 = vld1_u8(alpha_p.add(x));
                vst4_u8(ptr_b.add(x * 4), px);
            }
            x += 8;
        }
        for (px, &a) in pixels[x..].iter_mut().zip(&alpha_row[x..]) {
            px.3 = a;
        }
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
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA, false>(src, dst_bgr, dst_alpha, [0; 3]) };
    }

    #[inline(always)]
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { row_sub3_forward_and_costs_impl(cur, dst) }
    }

    #[inline(always)]
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { row_up_forward_and_costs_all4_impl(cur, prev, dst_up) }
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { row_sub3_forward_impl(src, dst) };
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { row_sub3_forward_in_place_impl(buf) };
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { row_sub3_inverse_impl(src, dst) };
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { simd_bytes::row_up_inverse::<NeonBytes>(src, prev, dst) };
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { row_subup3_inverse_impl(src, prev, dst) };
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe {
            subgreen_bgr3_to_bgra_impl::<CONST_ALPHA, false>(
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
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe {
            row_up_subgreen_bgr3_to_bgra_impl::<CONST_ALPHA, WRITE_DEC>(
                filt_bgr,
                prev_bgr,
                cur_dec,
                alpha_row,
                const_alpha,
                dst,
            );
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
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { merge_bgrx_alpha_row_impl::<CONST_ALPHA>(src, alpha_row, const_alpha, dst) };
    }

    #[inline(always)]
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    ) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe {
            merge_bgrx_alpha_row_in_place_impl::<CONST_ALPHA>(pixels, alpha_row, const_alpha)
        };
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

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { row_sub1_inverse_impl(src, dst) };
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn pack_palette_indices_impl(indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    }
    if n_colors <= 2 {
        // Pairwise-add tree packs 64 pixels -> 8 bytes per iteration
        // with zero horizontal `addv` SIMD->GPR stalls.
        let (in_chunks, in_rem) = indices.as_chunks::<64>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 8);
        let ones = vdupq_n_u8(1);
        let weights: uint8x16_t = bytemuck::cast(BIT_WEIGHTS);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<8>().0) {
            let [v0, v1, v2, v3]: [uint8x16_t; 4] = bytemuck::cast(*src_chunk);
            let w0 = vandq_u8(vtstq_u8(v0, ones), weights);
            let w1 = vandq_u8(vtstq_u8(v1, ones), weights);
            let w2 = vandq_u8(vtstq_u8(v2, ones), weights);
            let w3 = vandq_u8(vtstq_u8(v3, ones), weights);
            let p01 = vpaddq_u8(w0, w1);
            let p23 = vpaddq_u8(w2, w3);
            let q = vpaddq_u8(p01, p23);
            *dst_chunk = bytemuck::cast(vpadd_u8(vget_low_u8(q), vget_high_u8(q)));
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 2, out_rem);
        }
    } else if n_colors <= 4 {
        let (in_chunks, in_rem) = indices.as_chunks::<64>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 16);
        let m3 = vdupq_n_u8(3);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<16>().0) {
            // SAFETY: `src_chunk` is a valid `[u8; 64]`.
            let q = unsafe { vld4q_u8(src_chunk.as_ptr()) };
            let lo = vorrq_u8(vandq_u8(q.0, m3), vshlq_n_u8::<2>(vandq_u8(q.1, m3)));
            let hi = vorrq_u8(vshlq_n_u8::<4>(vandq_u8(q.2, m3)), vshlq_n_u8::<6>(q.3));
            *dst_chunk = bytemuck::cast(vorrq_u8(lo, hi));
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 4, out_rem);
        }
    } else if n_colors <= 16 {
        let (in_chunks, in_rem) = indices.as_chunks::<32>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 16);
        let m0f = vdupq_n_u8(0x0F);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<16>().0) {
            // SAFETY: `src_chunk` is a valid `[u8; 32]`.
            let q = unsafe { vld2q_u8(src_chunk.as_ptr()) };
            *dst_chunk = bytemuck::cast(vorrq_u8(vandq_u8(q.0, m0f), vshlq_n_u8::<4>(q.1)));
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 16, out_rem);
        }
    } else {
        packed[..n].copy_from_slice(indices);
    }
    out_len
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn decode_palette_1bpp_row_impl(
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
        let bi = pos >> 3;
        let n_bytes = (tw - x) / 8;
        let end = x + n_bytes * 8;
        let vc0 = vdupq_n_u32(u32::from_ne_bytes([c0.0, c0.1, c0.2, c0.3]));
        let vc1 = vdupq_n_u32(u32::from_ne_bytes([c1.0, c1.1, c1.2, c1.3]));
        let bits_lo: uint32x4_t = bytemuck::cast(BITS_LO);
        let bits_hi: uint32x4_t = bytemuck::cast(BITS_HI);
        for (&byte, out_chunk) in packed[bi..bi + n_bytes]
            .iter()
            .zip(dst[x..end].as_chunks_mut::<8>().0)
        {
            let v = vdupq_n_u32(u32::from(byte));
            let p0 = vbslq_u32(vtstq_u32(v, bits_lo), vc1, vc0);
            let p1 = vbslq_u32(vtstq_u32(v, bits_hi), vc1, vc0);
            out_chunk
                .write_copy_of_slice(&bytemuck::cast::<[uint32x4_t; 2], [Vec4u8; 8]>([p0, p1]));
        }
        x = end;
        pos = (bi + n_bytes) << 3;
    }
    if x < tw {
        decode_palette_1bpp_scalar(c0, c1, packed, pos, &mut dst[x..]);
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn decode_palette_2bpp_row_impl(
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
        let bi = pos >> 2;
        let n_chunks = (tw - x) / 16;
        let end = x + n_chunks * 16;
        let b_lut: uint8x16_t = bytemuck::cast([
            lut[0].0, lut[1].0, lut[2].0, lut[3].0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let g_lut: uint8x16_t = bytemuck::cast([
            lut[0].1, lut[1].1, lut[2].1, lut[3].1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let r_lut: uint8x16_t = bytemuck::cast([
            lut[0].2, lut[1].2, lut[2].2, lut[3].2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let a_lut: uint8x16_t = bytemuck::cast([
            lut[0].3, lut[1].3, lut[2].3, lut[3].3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let m3 = vdupq_n_u8(3);
        for (&src_chunk, out_chunk) in packed[bi..bi + n_chunks * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst[x..end].as_chunks_mut::<16>().0)
        {
            let w = u32::from_le_bytes(src_chunk);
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
            // SAFETY: `out_chunk` is a writable `[MaybeUninit<Vec4u8>; 16]` (`64 B`).
            unsafe {
                vst4q_u8(
                    out_chunk.as_mut_ptr().cast::<u8>(),
                    uint8x16x4_t(b, g, r, a),
                )
            };
        }
        x = end;
        pos = (bi + n_chunks * 4) << 2;
    }
    if x < tw {
        decode_palette_2bpp_scalar(lut, packed, pos, &mut dst[x..]);
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn decode_palette_4bpp_row_impl(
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
        let bi = pos >> 1;
        let n_chunks = (tw - x) / 16;
        let end = x + n_chunks * 16;
        let b_lut: uint8x16_t = bytemuck::cast(lut.b);
        let g_lut: uint8x16_t = bytemuck::cast(lut.g);
        let r_lut: uint8x16_t = bytemuck::cast(lut.r);
        let a_lut: uint8x16_t = bytemuck::cast(lut.a);
        let mask_0f = vdup_n_u8(0x0F);
        for (&src_chunk, out_chunk) in packed[bi..bi + n_chunks * 8]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(dst[x..end].as_chunks_mut::<16>().0)
        {
            let raw: uint8x8_t = bytemuck::cast(src_chunk);
            let lo = vand_u8(raw, mask_0f);
            let hi = vshr_n_u8::<4>(raw);
            let idx = vzip1q_u8(vcombine_u8(lo, lo), vcombine_u8(hi, hi));
            let b = vqtbl1q_u8(b_lut, idx);
            let g = vqtbl1q_u8(g_lut, idx);
            let r = vqtbl1q_u8(r_lut, idx);
            let a = vqtbl1q_u8(a_lut, idx);
            // SAFETY: `out_chunk` is a writable `[MaybeUninit<Vec4u8>; 16]` (`64 B`).
            unsafe {
                vst4q_u8(
                    out_chunk.as_mut_ptr().cast::<u8>(),
                    uint8x16x4_t(b, g, r, a),
                )
            };
        }
        x = end;
        pos = (bi + n_chunks * 8) << 1;
    }
    if x < tw {
        decode_palette_4bpp_scalar(&lut.colors, packed, pos, &mut dst[x..]);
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
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { pack_palette_indices_impl(indices, n_colors, packed) }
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
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { decode_palette_1bpp_row_impl(c0, c1, packed, idx_pos, dst) };
    }

    #[inline(always)]
    unsafe fn decode_palette_2bpp_row<const STREAM: bool>(
        self,
        lut: &[Vec4u8; 4],
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { decode_palette_2bpp_row_impl(lut, packed, idx_pos, dst) };
    }

    #[inline(always)]
    unsafe fn decode_palette_4bpp_row<const STREAM: bool>(
        self,
        lut: &PaletteLut4,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { decode_palette_4bpp_row_impl(lut, packed, idx_pos, dst) };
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
    fn scan_bimodal_row(self, row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
        let tw = row.len();
        assert!(tw >= 2, "scan_bimodal_row requires at least 2 pixels.");
        if tw < 5 {
            return scan_bimodal_row_scalar(row);
        }
        let row_ptr = row.ptr();
        // SAFETY: NEON is enabled via module `cfg`; `row` is valid for `tw >= 5`
        // pixels so every 4-pixel (`16 B`) load at `x - 1` and `x`
        // (`1 <= x <= tw - 4`) and tail loads at `tw - 5` and `tw - 4` stay
        // strictly inside `[0..tw)`.
        unsafe {
            // Folding `0xFF` into alpha byte 3 makes `vqsubq_u8(alpha_diff, 0xFF)`
            // unconditionally zero, avoiding a per-iteration RGB mask `vandq_u8`.
            let sm_b = u32::from(BIMODAL_SMOOTH_MAX_DELTA);
            let sh_b = u32::from(BIMODAL_SHARP_MIN_DELTA - 1);
            let v_smooth =
                vreinterpretq_u8_u32(vdupq_n_u32(0xFF00_0000 | (sm_b << 16) | (sm_b << 8) | sm_b));
            let v_sharp_m1 =
                vreinterpretq_u8_u32(vdupq_n_u32(0xFF00_0000 | (sh_b << 16) | (sh_b << 8) | sh_b));
            let mut v_smooth_acc = vdupq_n_u32(0);
            let mut v_not_sh_acc = vdupq_n_u32(0);
            let mut v_runs_acc = vdupq_n_u32(0);
            let mut prev_not_sh = vdupq_n_u32(u32::MAX);
            let mut x = 1usize;

            // Keep rising-edge detection and all three counters strictly in
            // NEON registers (zero SIMD<->GPR `fmov`/`cnt` crossings per loop).
            while x + 4 <= tw {
                let a = vld1q_u8(row_ptr.add(x - 1).cast::<u8>());
                let b = vld1q_u8(row_ptr.add(x).cast::<u8>());
                let diff = vabdq_u8(a, b);
                let sm_lane = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_smooth)));
                let not_sh = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_sharp_m1)));
                let shifted_prev = vextq_u32::<3>(prev_not_sh, not_sh);
                let rising = vbicq_u32(shifted_prev, not_sh);
                v_smooth_acc = vsubq_u32(v_smooth_acc, sm_lane);
                v_not_sh_acc = vsubq_u32(v_not_sh_acc, not_sh);
                v_runs_acc = vsubq_u32(v_runs_acc, rising);
                prev_not_sh = not_sh;
                x += 4;
            }

            let mut smooth = vaddvq_u32(v_smooth_acc) as usize;
            let mut sharp = (x - 1) - vaddvq_u32(v_not_sh_acc) as usize;
            let mut runs = vaddvq_u32(v_runs_acc) as usize;

            if x < tw {
                let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
                let prev_sharp = u32::from(vgetq_lane_u32::<3>(prev_not_sh) == 0);
                let shift = 4 - (tw - x);
                let a = vld1q_u8(row_ptr.add(tw - 5).cast::<u8>());
                let b = vld1q_u8(row_ptr.add(tw - 4).cast::<u8>());
                let diff = vabdq_u8(a, b);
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

    #[inline(always)]
    unsafe fn has_chroma_bleed_2x2_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> bool {
        let w2 = tw & !1;
        if w2 < 8 {
            // SAFETY: Caller guarantees `r0` and `r1` are each valid for `tw >= w2` reads.
            return unsafe { has_chroma_bleed_2x2_row_pair_scalar(r0, r1, w2) };
        }
        // SAFETY: NEON is mandatory on AArch64; `w2 >= 8` guarantees every
        // 8-pixel (`32 B`) `vld4_u8` load at `x` (`x + 8 <= w2`) or `w2 - 8`
        // stays strictly inside `[0..w2)`. Because `w2` is even, `w2 - 8` is
        // even and stays aligned to the `2x2` block grid.
        unsafe {
            const TH: [i16; 8] = [
                CHROMA_BLEED_U_THRESH - 1,
                CHROMA_BLEED_U_THRESH - 1,
                CHROMA_BLEED_U_THRESH - 1,
                CHROMA_BLEED_U_THRESH - 1,
                CHROMA_BLEED_V_THRESH - 1,
                CHROMA_BLEED_V_THRESH - 1,
                CHROMA_BLEED_V_THRESH - 1,
                CHROMA_BLEED_V_THRESH - 1,
            ];
            let vth = vld1q_s16(TH.as_ptr());
            let check_8px = |p0: *const Vec4u8, p1: *const Vec4u8| -> bool {
                let s0 = vld4_u8(p0.cast::<u8>());
                let s1 = vld4_u8(p1.cast::<u8>());
                let g0 = vreinterpretq_s16_u16(vmovl_u8(s0.1));
                let bg0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(s0.0)), g0);
                let rg0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(s0.2)), g0);
                let u0 = vsubq_s16(vaddq_s16(vaddq_s16(bg0, bg0), bg0), rg0);
                let v0 = vsubq_s16(vaddq_s16(vaddq_s16(rg0, rg0), rg0), bg0);

                let g1 = vreinterpretq_s16_u16(vmovl_u8(s1.1));
                let bg1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(s1.0)), g1);
                let rg1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(s1.2)), g1);
                let u1 = vsubq_s16(vaddq_s16(vaddq_s16(bg1, bg1), bg1), rg1);
                let v1 = vsubq_s16(vaddq_s16(vaddq_s16(rg1, rg1), rg1), bg1);

                let umin = vminq_s16(u0, u1);
                let umax = vmaxq_s16(u0, u1);
                let vmin = vminq_s16(v0, v1);
                let vmax = vmaxq_s16(v0, v1);
                let bmin = vminq_s16(vuzp1q_s16(umin, vmin), vuzp2q_s16(umin, vmin));
                let bmax = vmaxq_s16(vuzp1q_s16(umax, vmax), vuzp2q_s16(umax, vmax));
                let gt = vcgtq_s16(vsubq_s16(bmax, bmin), vth);
                vmaxvq_u32(vreinterpretq_u32_u16(gt)) != 0
            };

            let mut x = 0usize;
            while x + 8 <= w2 {
                if check_8px(r0.add(x), r1.add(x)) {
                    return true;
                }
                x += 8;
            }
            if x < w2 {
                return check_8px(r0.add(w2 - 8), r1.add(w2 - 8));
            }
            false
        }
    }

    #[inline(always)]
    unsafe fn scan_guillotine_strip_row(
        self,
        row_ptr: *const Vec4u8,
        tw: usize,
        shift: u32,
        sx_sm: &mut [u16; 16],
        sx_mid: &mut [u16; 16],
        sx_sh: &mut [u16; 16],
    ) -> (usize, usize, usize, usize) {
        assert!((2..=128).contains(&tw) && (shift == 3 || shift == 4));
        if tw < 5 {
            // SAFETY: Caller guarantees `row_ptr` valid for `tw` reads.
            return unsafe {
                scan_guillotine_strip_row_scalar(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh)
            };
        }
        // SAFETY: NEON is mandatory on AArch64; `tw >= 5` guarantees every
        // 4-pixel (`16 B`) load at `x - 1` and `x` (`1 <= x <= tw - 4`) stays
        // strictly inside `[0..tw)`.
        unsafe {
            let mask_rgb = vreinterpretq_u8_u32(vdupq_n_u32(0x00FF_FFFF));
            let v_smooth = vdupq_n_u8(BIMODAL_SMOOTH_MAX_DELTA);
            let v_sharp_m1 = vdupq_n_u8(BIMODAL_SHARP_MIN_DELTA - 1);
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());

            let eval_4px = |a: uint8x16_t, b: uint8x16_t| -> (u32, u32) {
                let diff = vandq_u8(vabdq_u8(a, b), mask_rgb);
                let sm_lane = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_smooth)));
                let nsh_lane = vceqzq_u32(vreinterpretq_u32_u8(vqsubq_u8(diff, v_sharp_m1)));
                let sm = vaddvq_u32(vandq_u32(sm_lane, lane_bits));
                let nsh = vaddvq_u32(vandq_u32(nsh_lane, lane_bits));
                (sm, nsh)
            };

            let (sm0, nsh0) = eval_4px(
                vld1q_u8(row_ptr.cast::<u8>()),
                vld1q_u8(row_ptr.add(1).cast::<u8>()),
            );
            let sm = sm0 & 0x7;
            let mid = (nsh0 & !sm0) & 0x7;
            let sh = (nsh0 ^ 0xF) & 0x7;
            let sm_c = sm.count_ones() as usize;
            let mid_c = mid.count_ones() as usize;
            let sh_c = sh.count_ones() as usize;
            sx_sm[0] += sm_c as u16;
            sx_mid[0] += mid_c as u16;
            sx_sh[0] += sh_c as u16;
            let mut row_sm = sm_c;
            let mut row_mid = mid_c;
            let mut row_sh = sh_c;
            let mut row_runs = (sh & !(sh << 1)).count_ones() as usize;
            let mut prev_sh = (sh >> 2) & 1;

            let mut x = 4usize;
            while x + 4 <= tw {
                let (sm_raw, nsh_raw) = eval_4px(
                    vld1q_u8(row_ptr.add(x - 1).cast::<u8>()),
                    vld1q_u8(row_ptr.add(x).cast::<u8>()),
                );
                let mid_m = nsh_raw & !sm_raw;
                let sh_m = nsh_raw ^ 0xF;
                let sm_c = sm_raw.count_ones() as usize;
                let mid_c = mid_m.count_ones() as usize;
                let sh_c = sh_m.count_ones() as usize;
                let bx = x >> shift;
                sx_sm[bx] += sm_c as u16;
                sx_mid[bx] += mid_c as u16;
                sx_sh[bx] += sh_c as u16;
                row_sm += sm_c;
                row_mid += mid_c;
                row_sh += sh_c;
                row_runs += (sh_m & !((sh_m << 1) | prev_sh)).count_ones() as usize;
                prev_sh = sh_m >> 3;
                x += 4;
            }

            if x < tw {
                let drop_bits = 4 - (tw - x);
                let (sm_raw, nsh_raw) = eval_4px(
                    vld1q_u8(row_ptr.add(tw - 5).cast::<u8>()),
                    vld1q_u8(row_ptr.add(tw - 4).cast::<u8>()),
                );
                let sm_m = sm_raw >> drop_bits;
                let mid_m = (nsh_raw & !sm_raw) >> drop_bits;
                let sh_m = (nsh_raw ^ 0xF) >> drop_bits;
                let sm_c = sm_m.count_ones() as usize;
                let mid_c = mid_m.count_ones() as usize;
                let sh_c = sh_m.count_ones() as usize;
                let bx = x >> shift;
                sx_sm[bx] += sm_c as u16;
                sx_mid[bx] += mid_c as u16;
                sx_sh[bx] += sh_c as u16;
                row_sm += sm_c;
                row_mid += mid_c;
                row_sh += sh_c;
                row_runs += (sh_m & !((sh_m << 1) | prev_sh)).count_ones() as usize;
            }

            (row_sm, row_mid, row_sh, row_runs)
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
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

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[cold]
#[inline(never)]
unsafe fn load_16_tail_neon(src: &[u8], off: usize, rem_b: usize) -> uint8x16_t {
    let mut tmp = [0u8; 16];
    tmp[..rem_b].copy_from_slice(&src[off..off + rem_b]);
    // SAFETY: NEON is mandatory on AArch64 and `tmp` has 16 initialized bytes.
    unsafe { vld1q_u8(tmp.as_ptr()) }
}

/// # Safety
/// Caller must ensure NEON is supported, `len <= 144`, `src` is valid for
/// `len` readable bytes, and `dst` is valid for `len` writable bytes.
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

/// # Safety
/// Caller must ensure NEON is supported, `col_ptr` is valid for 160 writable
/// bytes, and `start < col_b <= 144`.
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

/// # Safety
/// Caller must ensure `col_ptr` is valid for 160 writable bytes and
/// `bh < pad_h <= 48`.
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
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe { bgra_to_subgreen_bgr3_impl::<false, true>(src, dst_bgr, &mut [], sub_sg) };
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: NEON is architecturally mandatory on AArch64.
        unsafe {
            subgreen_bgr3_to_bgra_impl::<true, true>(src_bgr, &[], 0xFF, add_sg, dst);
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

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn ctx8_8x16_neon(gs: int16x8_t) -> int16x8_t {
    let mut c = vdupq_n_s16(0);
    c = vsubq_s16(c, vreinterpretq_s16_u16(vcgtq_s16(gs, vdupq_n_s16(0))));
    c = vsubq_s16(c, vreinterpretq_s16_u16(vcgtq_s16(gs, vdupq_n_s16(2))));
    c = vsubq_s16(c, vreinterpretq_s16_u16(vcgtq_s16(gs, vdupq_n_s16(5))));
    c = vsubq_s16(c, vreinterpretq_s16_u16(vcgtq_s16(gs, vdupq_n_s16(11))));
    c = vsubq_s16(c, vreinterpretq_s16_u16(vcgtq_s16(gs, vdupq_n_s16(23))));
    c = vsubq_s16(c, vreinterpretq_s16_u16(vcgtq_s16(gs, vdupq_n_s16(47))));
    c = vsubq_s16(c, vreinterpretq_s16_u16(vcgtq_s16(gs, vdupq_n_s16(95))));
    c
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU and `ptr` is valid
/// for reading 8 contiguous bytes.
#[target_feature(enable = "neon")]
#[inline]
fn load_i16x8_neon(ptr: *const u8, signed: bool) -> int16x8_t {
    // SAFETY: Caller guarantees `ptr` is readable for 8 bytes.
    let v8 = unsafe { vld1_u8(ptr) };
    if signed {
        vmovl_s8(vreinterpret_s8_u8(v8))
    } else {
        vreinterpretq_s16_u16(vmovl_u8(v8))
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn tbl8_from_16_neon(tbl: uint8x16_t, idx: uint8x8_t) -> uint8x8_t {
    vget_low_u8(vqtbl1q_u8(tbl, vcombine_u8(idx, idx)))
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn strip_rans_bgra_to_planes_neon(
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    planes: &mut [[u8; MAX_PLANE_BYTES]; 3],
) {
    if !tw.is_multiple_of(4) || !th.is_multiple_of(BANDS) {
        bgra_to_planes_scalar(img, x0, y0, tw, th, planes);
        return;
    }
    let bh = th / BANDS;
    assert!(bh <= MAX_BH && tw <= MAX_PW);
    // SAFETY: Static 16-byte shuffle index arrays.
    let (shuf_b, shuf_g, shuf_r) = unsafe {
        (
            vld1q_u8(
                [
                    0u8, 4, 8, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                    0x80, 0x80,
                ]
                .as_ptr(),
            ),
            vld1q_u8(
                [
                    1u8, 5, 9, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                    0x80, 0x80,
                ]
                .as_ptr(),
            ),
            vld1q_u8(
                [
                    2u8, 6, 10, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                    0x80, 0x80,
                ]
                .as_ptr(),
            ),
        )
    };
    let p0 = planes[0].as_mut_ptr();
    let p1 = planes[1].as_mut_ptr();
    let p2 = planes[2].as_mut_ptr();
    let zero = vdupq_n_u32(0);
    for dy in 0..bh {
        let row_base = dy * tw * BANDS;
        for bx in (0..tw).step_by(4) {
            let mut lo = [zero; 4];
            let mut hi = [zero; 4];
            for b in 0..4 {
                let row_lo = img.sub_row(y0 + b * bh + dy, x0 + bx, 4);
                let row_hi = img.sub_row(y0 + (b + 4) * bh + dy, x0 + bx, 4);
                // SAFETY: Each `sub_row` has 4 `Vec4u8` (`16` bytes).
                unsafe {
                    lo[b] = vld1q_u32(row_lo.ptr().cast());
                    hi[b] = vld1q_u32(row_hi.ptr().cast());
                }
            }
            // SAFETY: NEON is enabled on this function.
            unsafe {
                transpose4x4_u32_neon(&mut lo);
                transpose4x4_u32_neon(&mut hi);
            }
            for k in 0..4 {
                let lb = vreinterpretq_u8_u32(lo[k]);
                let hb = vreinterpretq_u8_u32(hi[k]);
                let g8 = vget_low_u8(vreinterpretq_u8_u32(vtrn1q_u32(
                    vreinterpretq_u32_u8(vqtbl1q_u8(lb, shuf_g)),
                    vreinterpretq_u32_u8(vqtbl1q_u8(hb, shuf_g)),
                )));
                let b8 = vget_low_u8(vreinterpretq_u8_u32(vtrn1q_u32(
                    vreinterpretq_u32_u8(vqtbl1q_u8(lb, shuf_b)),
                    vreinterpretq_u32_u8(vqtbl1q_u8(hb, shuf_b)),
                )));
                let r8 = vget_low_u8(vreinterpretq_u8_u32(vtrn1q_u32(
                    vreinterpretq_u32_u8(vqtbl1q_u8(lb, shuf_r)),
                    vreinterpretq_u32_u8(vqtbl1q_u8(hb, shuf_r)),
                )));
                let vb = vsub_u8(b8, g8);
                let vr = vsub_u8(r8, g8);
                let dst = row_base + (bx + k) * BANDS;
                // SAFETY: `dst + 8 <= MAX_PLANE_BYTES`.
                unsafe {
                    vst1_u8(p0.add(dst), g8);
                    vst1_u8(p1.add(dst), vb);
                    vst1_u8(p2.add(dst), vr);
                }
            }
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn compute_row_north_ctx8_neon(
    ch_plane: &[u8; MAX_PLANE_BYTES],
    ae_plane: &[u8; MAX_PLANE_BYTES],
    aeg_plane: &[u8; MAX_PLANE_BYTES],
    c: usize,
    dy: usize,
    pw: usize,
    ctx_out: &mut [u8],
) {
    let row_len = pw * BANDS;
    assert!(pw >= 4 && pw.is_multiple_of(4) && pw <= MAX_PW && dy < MAX_BH);
    assert!(ctx_out.len() >= row_len);
    let out_ptr = ctx_out.as_mut_ptr();
    if dy == 0 {
        if c == 0 {
            let v3 = vdupq_n_u8(3);
            for off in (0..row_len).step_by(16) {
                // SAFETY: `row_len` is a multiple of 16 and `off + 16 <= ctx_out.len()`.
                unsafe { vst1q_u8(out_ptr.add(off), v3) };
            }
            return;
        }
        let aeg_ptr = aeg_plane.as_ptr();
        for x in 0..pw {
            // SAFETY: `x * 8 + 8 <= row_len <= MAX_PLANE_BYTES` and `ctx_out.len()`.
            unsafe {
                let eg = load_i16x8_neon(aeg_ptr.add(x * BANDS), false);
                let cx = ctx8_8x16_neon(eg);
                vst1_u8(out_ptr.add(x * BANDS), vmovn_u16(vreinterpretq_u16_s16(cx)));
            }
        }
        return;
    }

    let signed = c > 0;
    // SAFETY: `1 <= dy < MAX_BH` and `pw <= MAX_PW`, so all offsets stay inside `MAX_PLANE_BYTES`.
    unsafe {
        let ch_prev = ch_plane.as_ptr().add((dy - 1) * row_len);
        let ae_prev = ae_plane.as_ptr().add((dy - 1) * row_len);
        let aeg_cur = aeg_plane.as_ptr().add(dy * row_len);
        for x in 0..pw {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(pw - 1);
            let vn = load_i16x8_neon(ch_prev.add(x * BANDS), signed);
            let vnw = load_i16x8_neon(ch_prev.add(xm * BANDS), signed);
            let vne = load_i16x8_neon(ch_prev.add(xp * BANDS), signed);
            let en = load_i16x8_neon(ae_prev.add(x * BANDS), false);
            let enw = load_i16x8_neon(ae_prev.add(xm * BANDS), false);
            let ene = load_i16x8_neon(ae_prev.add(xp * BANDS), false);
            let half_enw_ene =
                vreinterpretq_s16_u16(vshrq_n_u16::<1>(vreinterpretq_u16_s16(vaddq_s16(enw, ene))));
            let mut g = vaddq_s16(
                vaddq_s16(vabsq_s16(vsubq_s16(vn, vnw)), vabsq_s16(vsubq_s16(vne, vn))),
                vaddq_s16(en, half_enw_ene),
            );
            if signed {
                let eg = load_i16x8_neon(aeg_cur.add(x * BANDS), false);
                g = vaddq_s16(g, vshlq_n_s16::<1>(eg));
            }
            let gs = vreinterpretq_s16_u16(vshrq_n_u16::<1>(vreinterpretq_u16_s16(g)));
            let cx = ctx8_8x16_neon(gs);
            vst1_u8(out_ptr.add(x * BANDS), vmovn_u16(vreinterpretq_u16_s16(cx)));
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn strip_rans_forward_med_and_ctx_neon(
    bh: usize,
    pw: usize,
    sc: &mut StripRansEncScratch,
) -> [usize; 3] {
    assert!(bh <= MAX_BH && pw >= 4 && pw.is_multiple_of(4) && pw <= MAX_PW);
    let row_len = pw * BANDS;
    let zero = vdupq_n_s16(0);
    let v_31 = vdup_n_u8(ESC_SYM);
    // SAFETY: Static 8-byte bit weight array.
    let bit_weights = unsafe { vld1_u8([1u8, 2, 4, 8, 16, 32, 64, 128].as_ptr()) };
    let mut esc_lens = [0usize; 3];

    for (c, esc_len) in esc_lens.iter_mut().enumerate() {
        let signed = c > 0;
        let mut epos = 0usize;
        let ch_ptr = sc.planes[c].as_ptr();
        let sym_ptr = sc.sym_buf[c].as_mut_ptr();
        let ae_ptr = match c {
            0 => sc.abs_err_g.as_mut_ptr(),
            1 => sc.abs_err_b.as_mut_ptr(),
            _ => sc.abs_err_r.as_mut_ptr(),
        };
        let esc_ptr = sc.esc_buf[c].as_mut_ptr();
        for dy in 0..bh {
            let mut vw = zero;
            let mut vnw = zero;
            let row_cur = dy * row_len;
            let row_prv = if dy > 0 { (dy - 1) * row_len } else { 0 };
            for x in 0..pw {
                let off = row_cur + x * BANDS;
                // SAFETY: `off + 8 <= MAX_PLANE_BYTES` and `epos + 8 < MAX_ESC_BUF_BYTES`.
                unsafe {
                    let vcur = load_i16x8_neon(ch_ptr.add(off), signed);
                    let vn = if dy > 0 {
                        load_i16x8_neon(ch_ptr.add(row_prv + x * BANDS), signed)
                    } else {
                        zero
                    };
                    let vpred = if dy == 0 {
                        vw
                    } else if x == 0 {
                        vn
                    } else {
                        let mn = vminq_s16(vw, vn);
                        let mx = vmaxq_s16(vw, vn);
                        let gr = vsubq_s16(vaddq_s16(vw, vn), vnw);
                        vminq_s16(vmaxq_s16(gr, mn), mx)
                    };
                    let vres = vshrq_n_s16::<8>(vshlq_n_s16::<8>(vsubq_s16(vcur, vpred)));
                    let vabs = vabsq_s16(vres);
                    let vu = veorq_s16(vshlq_n_s16::<1>(vres), vshrq_n_s16::<15>(vres));
                    let u8v = vmovn_u16(vreinterpretq_u16_s16(vu));
                    let sym8 = vmin_u8(u8v, v_31);
                    vst1_u8(sym_ptr.add(off), sym8);
                    let emask8 = usize::from(vaddv_u8(vand_u8(vceq_u8(sym8, v_31), bit_weights)));
                    if emask8 != 0 {
                        let idx = vld1_u8(TABLES.enc_esc_shuf8[emask8].as_ptr());
                        let compacted = tbl8_from_16_neon(vcombine_u8(u8v, u8v), idx);
                        vst1_u8(esc_ptr.add(epos), compacted);
                        epos += usize::from(TABLES.popcnt[emask8]);
                    }
                    vst1_u8(ae_ptr.add(off), vmovn_u16(vreinterpretq_u16_s16(vabs)));
                    vnw = vn;
                    vw = vcur;
                }
            }
        }
        *esc_len = epos;
    }

    for c in 0..3 {
        let ae_src = match c {
            0 => &sc.abs_err_g,
            1 => &sc.abs_err_b,
            _ => &sc.abs_err_r,
        };
        for dy in 0..bh {
            let off = dy * row_len;
            compute_row_north_ctx8_neon(
                &sc.planes[c],
                ae_src,
                &sc.abs_err_g,
                c,
                dy,
                pw,
                &mut sc.ctx_buf[c][off..off + row_len],
            );
        }
    }

    esc_lens
}

/// # Safety
/// Caller must ensure NEON is supported and every lane of `sh` is `< 32`.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn vshr_var_u32_neon(a: uint32x4_t, sh: uint32x4_t) -> uint32x4_t {
    #[cfg(not(miri))]
    {
        vshlq_u32(a, vnegq_s32(vreinterpretq_s32_u32(sh)))
    }
    #[cfg(miri)]
    {
        let mut aa = [0u32; 4];
        let mut ss = [0u32; 4];
        // SAFETY: `aa` and `ss` are 4-element `u32` arrays; `sh` lanes are in `0..32`.
        unsafe {
            vst1q_u32(aa.as_mut_ptr(), a);
            vst1q_u32(ss.as_mut_ptr(), sh);
            let out = [
                aa[0] >> ss[0],
                aa[1] >> ss[1],
                aa[2] >> ss[2],
                aa[3] >> ss[3],
            ];
            vld1q_u32(out.as_ptr())
        }
    }
}

/// # Safety
/// Caller must ensure NEON is supported, `cp` and `sp` are valid for 4
/// readable bytes (`ctx < 8`, `sym < 32`), `enc_rcp` and `enc_fs` each point
/// to 256 initialized `u32`s, and `*rp_ptr` has at least 4 writable `u16`
/// elements preceding it.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn rans4_enc_step_neon(
    v_st: &mut uint32x4_t,
    rp_ptr: &mut *mut u16,
    enc_rcp: *const u32,
    enc_fs: *const u32,
    cp: *const u8,
    sp: *const u8,
    lane_bits: uint32x4_t,
    shuf_lo16: uint8x16_t,
) {
    let mut r_arr = [0u32; 4];
    let mut fs_arr = [0u32; 4];
    // SAFETY: Caller guarantees `cp`/`sp` valid for 4 bytes (`ctx < 8`, `sym < 32`),
    // `enc_rcp`/`enc_fs` have 256 entries, and `rp_ptr` has `>= 4` writable `u16`s below it.
    unsafe {
        for b in 0..4 {
            let key = (usize::from(*cp.add(b)) << 5) | usize::from(*sp.add(b));
            r_arr[b] = *enc_rcp.add(key);
            fs_arr[b] = *enc_fs.add(key);
        }
        let v_rcp = vld1q_u32(r_arr.as_ptr());
        let v_fs = vld1q_u32(fs_arr.as_ptr());
        let v_freq = vandq_u32(v_fs, vdupq_n_u32(0x3FF));
        let v_start = vandq_u32(vshrq_n_u32::<10>(v_fs), vdupq_n_u32(0x1FF));
        let v_sh = vshrq_n_u32::<19>(v_fs);

        let mut v_x = *v_st;
        let v_xmax = vshlq_n_u32::<22>(v_freq);
        let v_need = vcgeq_u32(v_x, v_xmax);
        let rmask = vaddvq_u32(vandq_u32(v_need, lane_bits)) as usize;
        let lo16 = vqtbl1q_u8(vreinterpretq_u8_u32(v_x), shuf_lo16);
        let shuf = vld1q_u8(TABLES.enc_shuf_u16_4[rmask].as_ptr());
        vst1_u8((*rp_ptr).sub(4).cast(), vget_low_u8(vqtbl1q_u8(lo16, shuf)));
        *rp_ptr = (*rp_ptr).sub(usize::from(TABLES.popcnt[rmask]));
        v_x = vbslq_u32(v_need, vshrq_n_u32::<16>(v_x), v_x);

        let prod_lo = vmull_u32(vget_low_u32(v_x), vget_low_u32(v_rcp));
        let prod_hi = vmull_high_u32(v_x, v_rcp);
        let q_hi = vuzp2q_u32(
            vreinterpretq_u32_u64(prod_lo),
            vreinterpretq_u32_u64(prod_hi),
        );
        let v_q_div = vshr_var_u32_neon(q_hi, v_sh);
        let v_q = vbslq_u32(vceqq_u32(v_freq, vdupq_n_u32(1)), v_x, v_q_div);
        let v_rem = vsubq_u32(v_x, vmulq_u32(v_q, v_freq));
        *v_st = vaddq_u32(
            vshlq_n_u32::<{ PROB_BITS as i32 }>(v_q),
            vaddq_u32(v_start, v_rem),
        );
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn strip_rans_encode_32way_neon(
    n_steps: usize,
    sc: &mut StripRansEncScratch,
) -> ([u32; N_LANES], [usize; N_GROUPS]) {
    assert!(n_steps <= MAX_PLANE_BYTES / N_LANES);
    let mut st = [[vdupq_n_u32(RANS_L); 2]; N_GROUPS];
    // SAFETY: Static 16-byte tables and `n_steps <= 2048` leaves `>= 16` words of headroom.
    unsafe {
        let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let shuf_lo16 = vld1q_u8(
            [
                0u8, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
            ]
            .as_ptr(),
        );
        let ends = [
            sc.rans_tmp[0].as_mut_ptr().add(MAX_GROUP_WORDS),
            sc.rans_tmp[1].as_mut_ptr().add(MAX_GROUP_WORDS),
            sc.rans_tmp[2].as_mut_ptr().add(MAX_GROUP_WORDS),
            sc.rans_tmp[3].as_mut_ptr().add(MAX_GROUP_WORDS),
        ];
        let mut rps = ends;
        for c in (0..3).rev() {
            let sp = sc.sym_buf[c].as_ptr();
            let cp = sc.ctx_buf[c].as_ptr();
            let rcp = sc.enc_rcp[c].as_ptr();
            let fs = sc.enc_fs[c].as_ptr();
            for step in (0..n_steps).rev() {
                let base = step * N_LANES;
                for g in 0..N_GROUPS {
                    let g_off = base + g * BANDS;
                    rans4_enc_step_neon(
                        &mut st[g][1],
                        &mut rps[g],
                        rcp,
                        fs,
                        cp.add(g_off + 4),
                        sp.add(g_off + 4),
                        lane_bits,
                        shuf_lo16,
                    );
                    rans4_enc_step_neon(
                        &mut st[g][0],
                        &mut rps[g],
                        rcp,
                        fs,
                        cp.add(g_off),
                        sp.add(g_off),
                        lane_bits,
                        shuf_lo16,
                    );
                }
            }
        }
        let mut states = [0u32; N_LANES];
        let mut counts = [0usize; N_GROUPS];
        for g in 0..N_GROUPS {
            vst1q_u32(states.as_mut_ptr().add(g * BANDS), st[g][0]);
            vst1q_u32(states.as_mut_ptr().add(g * BANDS + 4), st[g][1]);
            counts[g] = ends[g].offset_from(rps[g]) as usize;
        }
        (states, counts)
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[cold]
#[target_feature(enable = "neon")]
#[inline(never)]
fn rans4_dec_refill_tail_neon(
    st: uint32x4_t,
    v_need: uint32x4_t,
    rmask: usize,
    stream: &[u8],
    pos: &mut usize,
) -> Result<uint32x4_t> {
    let need_bytes = usize::from(TABLES.popcnt[rmask]) * 2;
    let rem = stream.len().saturating_sub(*pos);
    if need_bytes > rem {
        bail!("Truncated StripRans rANS group stream.");
    }
    let mut tmp = [0u8; 16];
    tmp[..need_bytes].copy_from_slice(&stream[*pos..*pos + need_bytes]);
    *pos += need_bytes;
    // SAFETY: `tmp` and `TABLES.dec_shuf_u32_4[rmask]` are 16 bytes.
    unsafe {
        let raw16 = vld1q_u8(tmp.as_ptr());
        let shuf = vld1q_u8(TABLES.dec_shuf_u32_4[rmask].as_ptr());
        let vals32 = vreinterpretq_u32_u8(vqtbl1q_u8(raw16, shuf));
        Ok(vbslq_u32(
            v_need,
            vorrq_u32(vshlq_n_u32::<16>(st), vals32),
            st,
        ))
    }
}

/// # Safety
/// Caller must ensure NEON is supported and `ctx4` is valid for 4 readable
/// bytes each in `0..8`.
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn rans4_dec_step_neon(
    v_st: &mut uint32x4_t,
    stream: &[u8],
    pos: &mut usize,
    clut: &[u32; N_CTX * PROB_SCALE],
    ctx4: *const u8,
    v_prob_mask: uint32x4_t,
    v_freq_mask: uint32x4_t,
    v_rans_l: uint32x4_t,
    lane_bits: uint32x4_t,
) -> Result<[u8; 4]> {
    let mut st_arr = [0u32; 4];
    let mut en = [0u32; 4];
    // SAFETY: Caller guarantees `ctx4` is valid for 4 bytes in `0..8`.
    unsafe {
        vst1q_u32(st_arr.as_mut_ptr(), *v_st);
        let clut_ptr = clut.as_ptr();
        for b in 0..4 {
            let idx = (usize::from(*ctx4.add(b)) << PROB_BITS) | ((st_arr[b] & PROB_MASK) as usize);
            en[b] = *clut_ptr.add(idx);
        }
        let v_ent = vld1q_u32(en.as_ptr());
        let v_freq = vandq_u32(v_ent, v_freq_mask);
        let v_bias = vandq_u32(vshrq_n_u32::<10>(v_ent), v_prob_mask);
        let mut st = vaddq_u32(
            vmulq_u32(vshrq_n_u32::<{ PROB_BITS as i32 }>(*v_st), v_freq),
            v_bias,
        );
        let v_need = vcltq_u32(st, v_rans_l);
        let rmask = vaddvq_u32(vandq_u32(v_need, lane_bits)) as usize;
        if *pos + 8 <= stream.len() {
            let raw8 = vld1_u8(stream.as_ptr().add(*pos));
            let shuf = vld1q_u8(TABLES.dec_shuf_u32_4[rmask].as_ptr());
            let vals32 = vreinterpretq_u32_u8(vqtbl1q_u8(vcombine_u8(raw8, raw8), shuf));
            st = vbslq_u32(v_need, vorrq_u32(vshlq_n_u32::<16>(st), vals32), st);
            *pos += usize::from(TABLES.popcnt[rmask]) * 2;
        } else {
            st = rans4_dec_refill_tail_neon(st, v_need, rmask, stream, pos).location(loc!())?;
        }
        *v_st = st;
        Ok([
            (en[0] >> 24) as u8,
            (en[1] >> 24) as u8,
            (en[2] >> 24) as u8,
            (en[3] >> 24) as u8,
        ])
    }
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn strip_rans_decode_channels_neon(
    bh: usize,
    pw: usize,
    init_states: [u32; N_LANES],
    group_streams: [&[u8]; N_GROUPS],
    esc_stream: &[u8],
    active_masks: [u8; 3],
    sc: &mut StripRansDecScratch,
) -> Result<()> {
    assert!(bh <= MAX_BH && pw >= 4 && pw.is_multiple_of(4) && pw <= MAX_PW);
    let row_len = pw * BANDS;
    let steps_per_row = row_len / N_LANES;
    let v_prob_mask = vdupq_n_u32(PROB_MASK);
    let v_freq_mask = vdupq_n_u32(0x3FF);
    let v_rans_l = vdupq_n_u32(RANS_L);
    let v_31_16 = vdupq_n_u8(ESC_SYM);
    let v_zero = vdupq_n_s16(0);
    let v_one = vdupq_n_s16(1);
    let v_mask_ff = vdupq_n_s16(0xFF);
    // SAFETY: Static arrays and `init_states` has 32 `u32` elements.
    let (lane_bits, bit_weights, mut st) = unsafe {
        let lb = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let bw = vld1_u8([1u8, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let mut s = [[vdupq_n_u32(0); 2]; N_GROUPS];
        let p = init_states.as_ptr();
        for (g, slot) in s.iter_mut().enumerate() {
            slot[0] = vld1q_u32(p.add(g * BANDS));
            slot[1] = vld1q_u32(p.add(g * BANDS + 4));
        }
        (lb, bw, s)
    };
    let mut gpos = [0usize; N_GROUPS];
    let mut esc_pos = 0usize;

    for (c, &active_mask) in active_masks.iter().enumerate() {
        let signed = c > 0;
        for dy in 0..bh {
            let ae_src = if c == 0 {
                &sc.abs_err_g
            } else {
                &sc.abs_err_cur
            };
            compute_row_north_ctx8_neon(
                &sc.planes[c],
                ae_src,
                &sc.abs_err_g,
                c,
                dy,
                pw,
                &mut sc.row_ctx[..row_len],
            );
            validate_row_ctx_active(&sc.row_ctx[..row_len], active_mask).location(loc!())?;

            let ctx_ptr = sc.row_ctx.as_ptr();
            let rup = sc.row_u.as_mut_ptr();
            let clut = &sc.dec_lut[c];
            for step in 0..steps_per_row {
                let base = step * N_LANES;
                let mut syms32 = [0u8; N_LANES];
                // SAFETY: `base + 32 <= row_len <= MAX_PW * BANDS`.
                unsafe {
                    for g in 0..N_GROUPS {
                        let g_off = base + g * BANDS;
                        let s_lo = rans4_dec_step_neon(
                            &mut st[g][0],
                            group_streams[g],
                            &mut gpos[g],
                            clut,
                            ctx_ptr.add(g_off),
                            v_prob_mask,
                            v_freq_mask,
                            v_rans_l,
                            lane_bits,
                        )
                        .location(loc!())?;
                        let s_hi = rans4_dec_step_neon(
                            &mut st[g][1],
                            group_streams[g],
                            &mut gpos[g],
                            clut,
                            ctx_ptr.add(g_off + 4),
                            v_prob_mask,
                            v_freq_mask,
                            v_rans_l,
                            lane_bits,
                        )
                        .location(loc!())?;
                        syms32[g * BANDS..g * BANDS + 4].copy_from_slice(&s_lo);
                        syms32[g * BANDS + 4..g * BANDS + 8].copy_from_slice(&s_hi);
                    }
                    let v0 = vld1q_u8(syms32.as_ptr());
                    let v1 = vld1q_u8(syms32.as_ptr().add(16));
                    let cmp0 = vceqq_u8(v0, v_31_16);
                    let cmp1 = vceqq_u8(v1, v_31_16);
                    let m0 = usize::from(vaddv_u8(vand_u8(vget_low_u8(cmp0), bit_weights)));
                    let m1 = usize::from(vaddv_u8(vand_u8(vget_high_u8(cmp0), bit_weights)));
                    let m2 = usize::from(vaddv_u8(vand_u8(vget_low_u8(cmp1), bit_weights)));
                    let m3 = usize::from(vaddv_u8(vand_u8(vget_high_u8(cmp1), bit_weights)));
                    let dst = rup.add(base);
                    if (m0 | m1 | m2 | m3) == 0 {
                        vst1q_u8(dst, v0);
                        vst1q_u8(dst.add(16), v1);
                    } else if esc_pos + 32 <= esc_stream.len() {
                        let mut ep = esc_stream.as_ptr().add(esc_pos);
                        let raw0 = vld1_u8(ep);
                        let e0 = tbl8_from_16_neon(
                            vcombine_u8(raw0, raw0),
                            vld1_u8(TABLES.dec_esc_shuf8[m0].as_ptr()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m0]));
                        let raw1 = vld1_u8(ep);
                        let e1 = tbl8_from_16_neon(
                            vcombine_u8(raw1, raw1),
                            vld1_u8(TABLES.dec_esc_shuf8[m1].as_ptr()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m1]));
                        let raw2 = vld1_u8(ep);
                        let e2 = tbl8_from_16_neon(
                            vcombine_u8(raw2, raw2),
                            vld1_u8(TABLES.dec_esc_shuf8[m2].as_ptr()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m2]));
                        let raw3 = vld1_u8(ep);
                        let e3 = tbl8_from_16_neon(
                            vcombine_u8(raw3, raw3),
                            vld1_u8(TABLES.dec_esc_shuf8[m3].as_ptr()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m3]));
                        esc_pos = ep.offset_from(esc_stream.as_ptr()) as usize;
                        vst1q_u8(dst, vbslq_u8(cmp0, vcombine_u8(e0, e1), v0));
                        vst1q_u8(dst.add(16), vbslq_u8(cmp1, vcombine_u8(e2, e3), v1));
                    } else {
                        vst1q_u8(dst, v0);
                        vst1q_u8(dst.add(16), v1);
                        unpack_escapes32_checked(
                            std::slice::from_raw_parts_mut(dst, N_LANES),
                            esc_stream,
                            &mut esc_pos,
                        )
                        .location(loc!())?;
                    }
                }
            }

            let mut vw = v_zero;
            let mut vnw = v_zero;
            let row_cur = dy * row_len;
            let row_prv = if dy > 0 { (dy - 1) * row_len } else { 0 };
            let ch_mut = sc.planes[c].as_mut_ptr();
            let ae_mut = if c == 0 {
                sc.abs_err_g.as_mut_ptr()
            } else {
                sc.abs_err_cur.as_mut_ptr()
            };
            let rup = sc.row_u.as_ptr();
            for x in 0..pw {
                let off = row_cur + x * BANDS;
                // SAFETY: `off + 8 <= MAX_PLANE_BYTES` and `x * 8 + 8 <= row_len <= sc.row_u.len()`.
                unsafe {
                    let vu = load_i16x8_neon(rup.add(x * BANDS), false);
                    let half_u = vreinterpretq_s16_u16(vshrq_n_u16::<1>(vreinterpretq_u16_s16(vu)));
                    let vres = veorq_s16(half_u, vsubq_s16(v_zero, vandq_s16(vu, v_one)));
                    let vn = if dy > 0 {
                        load_i16x8_neon(ch_mut.add(row_prv + x * BANDS), signed)
                    } else {
                        v_zero
                    };
                    let vpred = if dy == 0 {
                        vw
                    } else if x == 0 {
                        vn
                    } else {
                        let mn = vminq_s16(vw, vn);
                        let mx = vmaxq_s16(vw, vn);
                        let gr = vsubq_s16(vaddq_s16(vw, vn), vnw);
                        vminq_s16(vmaxq_s16(gr, mn), mx)
                    };
                    let vsum = vaddq_s16(vpred, vres);
                    let vcur = if signed {
                        vshrq_n_s16::<8>(vshlq_n_s16::<8>(vsum))
                    } else {
                        vandq_s16(vsum, v_mask_ff)
                    };
                    let vabs = vabsq_s16(vres);
                    let c8: uint8x8_t = vmovn_u16(vreinterpretq_u16_s16(vcur));
                    vst1_u8(ch_mut.add(off), c8);
                    vst1_u8(ae_mut.add(off), vmovn_u16(vreinterpretq_u16_s16(vabs)));
                    vnw = vn;
                    vw = vcur;
                }
            }
        }
    }

    let mut flat_st = [0u32; N_LANES];
    // SAFETY: `flat_st` has 32 `u32` elements.
    unsafe {
        let p = flat_st.as_mut_ptr();
        for (g, slot) in st.iter().enumerate() {
            vst1q_u32(p.add(g * BANDS), slot[0]);
            vst1q_u32(p.add(g * BANDS + 4), slot[1]);
        }
    }
    verify_decode_eos(gpos, group_streams, esc_pos, esc_stream, flat_st)
}

/// # Safety
/// Caller must ensure NEON is supported on the current CPU.
#[target_feature(enable = "neon")]
#[inline]
fn strip_rans_planes_to_bgra_neon(
    planes: &[[u8; MAX_PLANE_BYTES]; 3],
    const_alpha: u8,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
) {
    let tw = dst.width();
    let th = dst.height();
    if !tw.is_multiple_of(4) || !th.is_multiple_of(BANDS) {
        planes_to_bgra_scalar(planes, const_alpha, dst);
        return;
    }
    let bh = th / BANDS;
    assert!(bh <= MAX_BH && tw <= MAX_PW);
    let v_a = vdup_n_u8(const_alpha);
    let p0 = planes[0].as_ptr();
    let p1 = planes[1].as_ptr();
    let p2 = planes[2].as_ptr();
    let zero = vdupq_n_u32(0);
    for dy in 0..bh {
        let row_base = dy * tw * BANDS;
        for bx in (0..tw).step_by(4) {
            let mut lo = [zero; 4];
            let mut hi = [zero; 4];
            for k in 0..4 {
                let src = row_base + (bx + k) * BANDS;
                // SAFETY: `src + 8 <= MAX_PLANE_BYTES`.
                let (vg, vbg, vrg) = unsafe {
                    (
                        vld1_u8(p0.add(src)),
                        vld1_u8(p1.add(src)),
                        vld1_u8(p2.add(src)),
                    )
                };
                let vb = vadd_u8(vbg, vg);
                let vr = vadd_u8(vrg, vg);
                let bg = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(vb, vb), vcombine_u8(vg, vg)));
                let ra =
                    vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(vr, vr), vcombine_u8(v_a, v_a)));
                lo[k] = vreinterpretq_u32_u8(vreinterpretq_u8_u16(vzip1q_u16(bg, ra)));
                hi[k] = vreinterpretq_u32_u8(vreinterpretq_u8_u16(vzip2q_u16(bg, ra)));
            }
            // SAFETY: NEON is enabled on this function.
            unsafe {
                transpose4x4_u32_neon(&mut lo);
                transpose4x4_u32_neon(&mut hi);
            }
            for b in 0..4 {
                let ptr_lo = dst.row_mut(b * bh + dy).as_mut_ptr();
                let ptr_hi = dst.row_mut((b + 4) * bh + dy).as_mut_ptr();
                // SAFETY: `bx + 4 <= tw`.
                unsafe {
                    vst1q_u32(ptr_lo.add(bx).cast(), lo[b]);
                    vst1q_u32(ptr_hi.add(bx).cast(), hi[b]);
                }
            }
        }
    }
}

impl StripRansKernel for Kernel {
    #[inline(always)]
    fn strip_rans_bgra_to_planes(
        self,
        img: ImagePointer<'_, Vec4u8>,
        x0: usize,
        y0: usize,
        tw: usize,
        th: usize,
        planes: &mut [[u8; MAX_PLANE_BYTES]; 3],
    ) {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { strip_rans_bgra_to_planes_neon(img, x0, y0, tw, th, planes) };
    }

    #[inline(always)]
    fn strip_rans_forward_med_and_ctx(
        self,
        bh: usize,
        pw: usize,
        sc: &mut StripRansEncScratch,
    ) -> [usize; 3] {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { strip_rans_forward_med_and_ctx_neon(bh, pw, sc) }
    }

    #[inline(always)]
    fn strip_rans_encode_32way(
        self,
        n_steps: usize,
        sc: &mut StripRansEncScratch,
    ) -> ([u32; N_LANES], [usize; N_GROUPS]) {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { strip_rans_encode_32way_neon(n_steps, sc) }
    }

    #[inline(always)]
    fn strip_rans_decode_channels(
        self,
        bh: usize,
        pw: usize,
        init_states: [u32; N_LANES],
        group_streams: [&[u8]; N_GROUPS],
        esc_stream: &[u8],
        active_masks: [u8; 3],
        sc: &mut StripRansDecScratch,
    ) -> Result<()> {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            strip_rans_decode_channels_neon(
                bh,
                pw,
                init_states,
                group_streams,
                esc_stream,
                active_masks,
                sc,
            )
        }
    }

    #[inline(always)]
    unsafe fn strip_rans_planes_to_bgra<const STREAM: bool>(
        self,
        planes: &[[u8; MAX_PLANE_BYTES]; 3],
        const_alpha: u8,
        dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    ) {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { strip_rans_planes_to_bgra_neon(planes, const_alpha, dst) };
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

    pub(in crate::filtering) const fn label(self) -> &'static str {
        "neon"
    }
}

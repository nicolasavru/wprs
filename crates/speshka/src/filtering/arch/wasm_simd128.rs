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

//! WebAssembly 128-bit SIMD (`wasm32 +simd128`) decode [`RowKernel`] backend.
//!
//! Accelerates every browser decode hot path (`AosZstd` predictors + fused
//! `Up`/`SubGreen` BGR3->BGRA unpack, JPEG/lossless alpha merging, palette
//! validation and 1/2/4/8 bpp decoding, `BandRepRow` `AddBg` and `_SC`
//! column-major decode, and `StripRans` 32-way rANS + MED + transpose) using
//! portable baseline WebAssembly `simd128` instructions (`v128`). Encode-only
//! trait methods delegate to [`ScalarKernel`] so decode-only WASM builds carry
//! zero dead encode SIMD code.

use core::arch::wasm32::i8x16_add;
use core::arch::wasm32::i8x16_bitmask;
use core::arch::wasm32::i8x16_eq;
use core::arch::wasm32::i8x16_narrow_i16x8;
use core::arch::wasm32::i8x16_splat;
use core::arch::wasm32::i8x16_sub;
use core::arch::wasm32::i8x16_swizzle;
use core::arch::wasm32::i16x8_abs;
use core::arch::wasm32::i16x8_add;
use core::arch::wasm32::i16x8_extend_low_i8x16;
use core::arch::wasm32::i16x8_extend_low_u8x16;
use core::arch::wasm32::i16x8_gt;
use core::arch::wasm32::i16x8_max;
use core::arch::wasm32::i16x8_min;
use core::arch::wasm32::i16x8_shl;
use core::arch::wasm32::i16x8_shr;
use core::arch::wasm32::i16x8_splat;
use core::arch::wasm32::i16x8_sub;
use core::arch::wasm32::i32x4_add;
use core::arch::wasm32::i32x4_mul;
use core::arch::wasm32::u8x16;
use core::arch::wasm32::u8x16_gt;
use core::arch::wasm32::u8x16_narrow_i16x8;
use core::arch::wasm32::u8x16_shuffle;
use core::arch::wasm32::u8x16_splat;
use core::arch::wasm32::u16x8_shr;
use core::arch::wasm32::u16x8_shuffle;
use core::arch::wasm32::u32x4;
use core::arch::wasm32::u32x4_bitmask;
use core::arch::wasm32::u32x4_eq;
use core::arch::wasm32::u32x4_extract_lane;
use core::arch::wasm32::u32x4_lt;
use core::arch::wasm32::u32x4_shl;
use core::arch::wasm32::u32x4_shr;
use core::arch::wasm32::u32x4_shuffle;
use core::arch::wasm32::u32x4_splat;
use core::arch::wasm32::u64x2;
use core::arch::wasm32::u64x2_shuffle;
use core::arch::wasm32::v128;
use core::arch::wasm32::v128_and;
use core::arch::wasm32::v128_any_true;
use core::arch::wasm32::v128_bitselect;
use core::arch::wasm32::v128_load;
use core::arch::wasm32::v128_load32_zero;
use core::arch::wasm32::v128_load64_zero;
use core::arch::wasm32::v128_or;
use core::arch::wasm32::v128_store;
use core::arch::wasm32::v128_store32_lane;
use core::arch::wasm32::v128_store64_lane;
use core::arch::wasm32::v128_xor;
use std::mem::MaybeUninit;
use std::ptr;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::BandRepRowKernel;
use crate::filtering::PaletteKernel;
use crate::filtering::RowDiffKernel;
#[cfg(doc)]
use crate::filtering::RowKernel;
use crate::filtering::StripRansKernel;
use crate::filtering::arch::ScalarKernel;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::band_reprow::SelS8RowCounts;
use crate::filtering::band_reprow::decode_sc_band_tail_cold;
use crate::filtering::band_reprow::subgreen_fwd_rgb;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_1bpp_scalar;
use crate::filtering::palette::decode_palette_2bpp_scalar;
use crate::filtering::palette::decode_palette_4bpp_scalar;
use crate::filtering::palette::decode_palette_8bpp_scalar;
use crate::filtering::palette::validate_palette_indices_scalar;
use crate::filtering::strip_rans::BANDS;
use crate::filtering::strip_rans::ESC_SYM;
use crate::filtering::strip_rans::MAX_BH;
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
use crate::filtering::strip_rans::planes_to_bgra_scalar;
use crate::filtering::strip_rans::unpack_escapes32_checked;
use crate::filtering::strip_rans::validate_row_ctx_active;
use crate::filtering::strip_rans::verify_decode_eos;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
use crate::format::TILE_H;
use crate::prelude::*;
use crate::vec4u8::Vec4u8;

#[inline(always)]
fn zero_v128() -> v128 {
    u32x4_splat(0)
}

/// Loads exactly 12 bytes into lanes `0..12` of a `v128` (lanes `12..16` zeroed).
#[inline(always)]
fn load_12(src: &[u8; 12]) -> v128 {
    let p = src.as_ptr();
    // SAFETY: `src` is a 12-byte array, so bytes `0..8` and `8..12` are valid
    // for unaligned `u64` and `u32` reads.
    unsafe {
        let lo = v128_load64_zero(p.cast::<u64>());
        let hi = v128_load32_zero(p.add(8).cast::<u32>());
        u32x4_shuffle::<0, 1, 4, 3>(lo, hi)
    }
}

/// Stores lanes `0..12` of `v` into `dst`.
#[inline(always)]
fn store_12(dst: &mut [u8; 12], v: v128) {
    let p = dst.as_mut_ptr();
    // SAFETY: `dst` is a 12-byte mutable array, so bytes `0..8` and `8..12`
    // are valid for unaligned `u64` and `u32` writes.
    unsafe {
        v128_store64_lane::<0>(v, p.cast::<u64>());
        v128_store32_lane::<2>(v, p.add(8).cast::<u32>());
    }
}

/// Loads `n` bytes (`1..=16`) from `src[off..]` into lanes `0..n` of a `v128`.
#[cold]
#[inline(never)]
fn load_16_tail(src: &[u8], off: usize, n: usize) -> v128 {
    let mut tmp = [0u8; 16];
    let copy_len = n.min(src.len().saturating_sub(off)).min(16);
    tmp[..copy_len].copy_from_slice(&src[off..off + copy_len]);
    // SAFETY: `tmp` is a 16-byte stack array valid for `v128_load`.
    unsafe { v128_load(tmp.as_ptr().cast::<v128>()) }
}

/// Transposes a 4x4 matrix of `u32` lanes in place.
#[inline(always)]
fn transpose_4x4_u32(r: &mut [v128; 4]) {
    let t0 = u32x4_shuffle::<0, 4, 1, 5>(r[0], r[1]);
    let t1 = u32x4_shuffle::<2, 6, 3, 7>(r[0], r[1]);
    let t2 = u32x4_shuffle::<0, 4, 1, 5>(r[2], r[3]);
    let t3 = u32x4_shuffle::<2, 6, 3, 7>(r[2], r[3]);
    r[0] = u64x2_shuffle::<0, 2>(t0, t2);
    r[1] = u64x2_shuffle::<1, 3>(t0, t2);
    r[2] = u64x2_shuffle::<0, 2>(t1, t3);
    r[3] = u64x2_shuffle::<1, 3>(t1, t3);
}

#[inline(always)]
fn splat_row_wasm(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    let lim = dst.len() & !3;
    let word = u32::from_le_bytes([pixel.0, pixel.1, pixel.2, pixel.3]);
    let v = u32x4_splat(word);
    let base = dst.as_mut_ptr().cast::<u8>();
    let mut x = 0usize;
    while x < lim {
        // SAFETY: `x + 4 <= lim <= dst.len()`, so `base.add(x * 4)` is valid
        // for a 16-byte `v128_store`.
        unsafe { v128_store(base.add(x * 4).cast::<v128>(), v) };
        x += 4;
    }
    dst[lim..].fill(MaybeUninit::new(pixel));
}

#[inline(always)]
fn row_up_inverse_wasm(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    let lim = len & !15;
    let sp = src.as_ptr();
    let pp = prev.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < lim {
        // SAFETY: `i + 16 <= lim <= len <= min(src.len(), prev.len(), dst.len())`.
        unsafe {
            let s = v128_load(sp.add(i).cast::<v128>());
            let p = v128_load(pp.add(i).cast::<v128>());
            v128_store(dp.add(i).cast::<v128>(), i8x16_add(s, p));
        }
        i += 16;
    }
    for j in lim..len {
        dst[j] = src[j].wrapping_add(prev[j]);
    }
}

#[inline(always)]
fn shl_bytes_3(v: v128, zero: v128) -> v128 {
    u8x16_shuffle::<16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12>(v, zero)
}

#[inline(always)]
fn shl_bytes_6(v: v128, zero: v128) -> v128 {
    u8x16_shuffle::<16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9>(v, zero)
}

#[inline(always)]
fn bcast_last3_of_12(v: v128) -> v128 {
    u8x16_shuffle::<9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9>(v, v)
}

#[inline(always)]
fn row_sub3_inverse_wasm(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let mut src = &src[..len];
    let mut dst = &mut dst[..len];
    let zero = zero_v128();
    let mut prev_px = zero;
    while let (Some(s), Some(d)) = (src.first_chunk::<16>(), dst.first_chunk_mut::<16>()) {
        // SAFETY: `s` and `d` are 16-byte arrays valid for `v128_load`/`v128_store`.
        let mut v = unsafe { v128_load(s.as_ptr().cast::<v128>()) };
        v = i8x16_add(v, shl_bytes_3(v, zero));
        v = i8x16_add(v, shl_bytes_6(v, zero));
        v = i8x16_add(v, prev_px);
        prev_px = bcast_last3_of_12(v);
        // SAFETY: `d` is a 16-byte mutable array valid for `v128_store`.
        unsafe { v128_store(d.as_mut_ptr().cast::<v128>(), v) };
        src = &src[12..];
        dst = &mut dst[12..];
    }
    if let (Some(s12), Some(d12)) = (src.first_chunk::<12>(), dst.first_chunk_mut::<12>()) {
        let mut v = load_12(s12);
        v = i8x16_add(v, shl_bytes_3(v, zero));
        v = i8x16_add(v, shl_bytes_6(v, zero));
        v = i8x16_add(v, prev_px);
        prev_px = bcast_last3_of_12(v);
        store_12(d12, v);
        src = &src[12..];
        dst = &mut dst[12..];
    }
    if !src.is_empty() {
        let c32 = u32x4_extract_lane::<0>(prev_px);
        let mut acc = [c32 as u8, (c32 >> 8) as u8, (c32 >> 16) as u8];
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

#[inline(always)]
fn row_subup3_inverse_wasm(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    let mut src = &src[..len];
    let mut prev = &prev[..len];
    let mut dst = &mut dst[..len];
    let zero = zero_v128();
    let mut prev_px = zero;
    while let (Some(s), Some(p), Some(d)) = (
        src.first_chunk::<16>(),
        prev.first_chunk::<16>(),
        dst.first_chunk_mut::<16>(),
    ) {
        // SAFETY: `s`, `p`, and `d` are 16-byte arrays valid for `v128` load/store.
        unsafe {
            let mut v = v128_load(s.as_ptr().cast::<v128>());
            v = i8x16_add(v, shl_bytes_3(v, zero));
            v = i8x16_add(v, shl_bytes_6(v, zero));
            v = i8x16_add(v, prev_px);
            prev_px = bcast_last3_of_12(v);
            let u = v128_load(p.as_ptr().cast::<v128>());
            v128_store(d.as_mut_ptr().cast::<v128>(), i8x16_add(v, u));
        }
        src = &src[12..];
        prev = &prev[12..];
        dst = &mut dst[12..];
    }
    if let (Some(s12), Some(p12), Some(d12)) = (
        src.first_chunk::<12>(),
        prev.first_chunk::<12>(),
        dst.first_chunk_mut::<12>(),
    ) {
        let mut v = load_12(s12);
        v = i8x16_add(v, shl_bytes_3(v, zero));
        v = i8x16_add(v, shl_bytes_6(v, zero));
        v = i8x16_add(v, prev_px);
        prev_px = bcast_last3_of_12(v);
        let u = load_12(p12);
        store_12(d12, i8x16_add(v, u));
        src = &src[12..];
        prev = &prev[12..];
        dst = &mut dst[12..];
    }
    if !src.is_empty() {
        let c32 = u32x4_extract_lane::<0>(prev_px);
        let mut acc = [c32 as u8, (c32 >> 8) as u8, (c32 >> 16) as u8];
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

#[inline(always)]
fn row_sub1_inverse_wasm(src: &[u8], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len());
    let (src_chunks, src_rem) = src.as_chunks::<16>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
    let zero = zero_v128();
    let mut prev = zero;
    for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        // SAFETY: `s` is a 16-byte array valid for `v128_load`.
        let mut v = unsafe { v128_load(s.as_ptr().cast::<v128>()) };
        v = i8x16_add(
            v,
            u8x16_shuffle::<16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(v, zero),
        );
        v = i8x16_add(
            v,
            u8x16_shuffle::<16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>(v, zero),
        );
        v = i8x16_add(
            v,
            u8x16_shuffle::<16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>(v, zero),
        );
        v = i8x16_add(
            v,
            u8x16_shuffle::<16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7>(v, zero),
        );
        v = i8x16_add(v, prev);
        prev =
            u8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(v, v);
        // SAFETY: `d` is a 16-byte mutable array valid for `v128_store`.
        unsafe { v128_store(d.as_mut_ptr().cast::<v128>(), v) };
    }
    let mut acc = dst_chunks.last().map_or(0, |c| c[15]);
    for (&s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        acc = acc.wrapping_add(s);
        *d = acc;
    }
}

/// Converts 4 unpacked `[B-G, G, R-G, _]` pixels in `sg` to `[B, G, R, A]`,
/// optionally adding `add_sg_vec` before the `SubGreen` inverse.
#[inline(always)]
fn finalize_4px_subgreen<const ADD_BG: bool>(
    mut sg: v128,
    add_sg_vec: v128,
    alpha_vec: v128,
    alpha_mask: v128,
    zero: v128,
) -> v128 {
    if ADD_BG {
        sg = i8x16_add(sg, add_sg_vec);
    }
    let g_add = u8x16_shuffle::<1, 16, 1, 16, 5, 16, 5, 16, 9, 16, 9, 16, 13, 16, 13, 16>(sg, zero);
    v128_bitselect(alpha_vec, i8x16_add(sg, g_add), alpha_mask)
}

/// Expands 16 packed BGR3 pixels (`48 B` in `v0`, `v1`, `v2`) to 4×`v128` BGRA
/// (`64 B`) and stores them at `dst_p`.
///
/// # Safety
/// `dst_p` must be valid for writes of 16 `Vec4u8` (`64 B`) pixels.
#[inline(always)]
unsafe fn store_16px_bgr3_to_bgra<const CONST_ALPHA: bool, const ADD_BG: bool>(
    v0: v128,
    v1: v128,
    v2: v128,
    add_sg_vec: v128,
    const_alpha_vec: v128,
    alpha_mask: v128,
    zero: v128,
    alpha16: v128,
    dst_p: *mut MaybeUninit<Vec4u8>,
) {
    let sg0 = u8x16_shuffle::<0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0>(v0, v0);
    let sg1 = u8x16_shuffle::<12, 13, 14, 0, 15, 16, 17, 0, 18, 19, 20, 0, 21, 22, 23, 0>(v0, v1);
    let sg2 = u8x16_shuffle::<8, 9, 10, 0, 11, 12, 13, 0, 14, 15, 16, 0, 17, 18, 19, 0>(v1, v2);
    let sg3 = u8x16_shuffle::<4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 0, 13, 14, 15, 0>(v2, v2);

    let (a0, a1, a2, a3) = if CONST_ALPHA {
        (
            const_alpha_vec,
            const_alpha_vec,
            const_alpha_vec,
            const_alpha_vec,
        )
    } else {
        (
            u8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3>(alpha16, alpha16),
            u8x16_shuffle::<0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7>(alpha16, alpha16),
            u8x16_shuffle::<0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0, 11>(alpha16, alpha16),
            u8x16_shuffle::<0, 0, 0, 12, 0, 0, 0, 13, 0, 0, 0, 14, 0, 0, 0, 15>(alpha16, alpha16),
        )
    };

    let p0 = finalize_4px_subgreen::<ADD_BG>(sg0, add_sg_vec, a0, alpha_mask, zero);
    let p1 = finalize_4px_subgreen::<ADD_BG>(sg1, add_sg_vec, a1, alpha_mask, zero);
    let p2 = finalize_4px_subgreen::<ADD_BG>(sg2, add_sg_vec, a2, alpha_mask, zero);
    let p3 = finalize_4px_subgreen::<ADD_BG>(sg3, add_sg_vec, a3, alpha_mask, zero);

    // SAFETY: Caller guarantees `dst_p` is valid for writes of 16 `Vec4u8` (`64 B`).
    unsafe {
        v128_store(dst_p.cast::<v128>(), p0);
        v128_store(dst_p.add(4).cast::<v128>(), p1);
        v128_store(dst_p.add(8).cast::<v128>(), p2);
        v128_store(dst_p.add(12).cast::<v128>(), p3);
    }
}

#[inline(always)]
fn subgreen_bgr3_to_bgra_wasm<const CONST_ALPHA: bool, const ADD_BG: bool>(
    src_bgr: &[u8],
    alpha_row: &[u8],
    const_alpha: u8,
    add_sg: [u8; 3],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(src_bgr.len(), tw * 3);
    assert!(CONST_ALPHA || alpha_row.len() == tw);

    let zero = zero_v128();
    let alpha_mask = u32x4_splat(0xFF00_0000);
    let const_alpha_vec = u32x4_splat(u32::from(const_alpha) << 24);
    let add_sg_vec = u32x4_splat(u32::from_le_bytes([add_sg[0], add_sg[1], add_sg[2], 0]));

    let src_p = src_bgr.as_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr();
    let mut x = 0usize;
    let mut si = 0usize;

    let lim16 = tw & !15;
    while x < lim16 {
        // SAFETY: `x + 16 <= tw` implies `si + 48 <= tw * 3 == src_bgr.len()`,
        // and when `!CONST_ALPHA`, `x + 16 <= alpha_row.len()`.
        unsafe {
            let v0 = v128_load(src_p.add(si).cast::<v128>());
            let v1 = v128_load(src_p.add(si + 16).cast::<v128>());
            let v2 = v128_load(src_p.add(si + 32).cast::<v128>());
            let alpha16 = if CONST_ALPHA {
                zero
            } else {
                v128_load(alpha_p.add(x).cast::<v128>())
            };
            store_16px_bgr3_to_bgra::<CONST_ALPHA, ADD_BG>(
                v0,
                v1,
                v2,
                add_sg_vec,
                const_alpha_vec,
                alpha_mask,
                zero,
                alpha16,
                dst_p.add(x),
            );
        }
        x += 16;
        si += 48;
    }

    let lim4 = tw & !3;
    while x < lim4 {
        // SAFETY: `x + 4 <= tw` implies `si + 12 <= tw * 3 == src_bgr.len()`.
        let v = load_12(unsafe { &*src_p.add(si).cast::<[u8; 12]>() });
        let sg = u8x16_shuffle::<0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0>(v, v);
        let alpha_vec = if CONST_ALPHA {
            const_alpha_vec
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
            let a4 = unsafe { v128_load32_zero(alpha_p.add(x).cast::<u32>()) };
            u8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3>(a4, a4)
        };
        let bgra = finalize_4px_subgreen::<ADD_BG>(sg, add_sg_vec, alpha_vec, alpha_mask, zero);
        // SAFETY: `x + 4 <= tw == dst.len()`.
        unsafe { v128_store(dst_p.add(x).cast::<v128>(), bgra) };
        x += 4;
        si += 12;
    }

    while x < tw {
        // SAFETY: `si + 3 <= tw * 3 == src_bgr.len()`.
        let (s0, s1, s2) = unsafe { (*src_p.add(si), *src_p.add(si + 1), *src_p.add(si + 2)) };
        let (b_g, g, r_g) = if ADD_BG {
            (
                s0.wrapping_add(add_sg[0]),
                s1.wrapping_add(add_sg[1]),
                s2.wrapping_add(add_sg[2]),
            )
        } else {
            (s0, s1, s2)
        };
        let a = if CONST_ALPHA {
            const_alpha
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x < tw`.
            unsafe { *alpha_p.add(x) }
        };
        // SAFETY: `x < tw == dst.len()`.
        unsafe {
            dst_p.add(x).write(MaybeUninit::new(Vec4u8(
                b_g.wrapping_add(g),
                g,
                r_g.wrapping_add(g),
                a,
            )));
        }
        x += 1;
        si += 3;
    }
}

#[inline(always)]
fn row_up_subgreen_bgr3_to_bgra_wasm<const CONST_ALPHA: bool, const WRITE_DEC: bool>(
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

    let zero = zero_v128();
    let alpha_mask = u32x4_splat(0xFF00_0000);
    let const_alpha_vec = u32x4_splat(u32::from(const_alpha) << 24);

    let filt_p = filt_bgr.as_ptr();
    let prev_p = prev_bgr.as_ptr();
    let dec_p = cur_dec.as_mut_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr();
    let mut x = 0usize;
    let mut si = 0usize;

    let lim16 = tw & !15;
    while x < lim16 {
        // SAFETY: `x + 16 <= tw` implies `si + 48 <= row_b`, `x + 16 <= dst.len()`,
        // and when `WRITE_DEC` / `!CONST_ALPHA`, `cur_dec` / `alpha_row` cover the range.
        unsafe {
            let d0 = i8x16_add(
                v128_load(filt_p.add(si).cast::<v128>()),
                v128_load(prev_p.add(si).cast::<v128>()),
            );
            let d1 = i8x16_add(
                v128_load(filt_p.add(si + 16).cast::<v128>()),
                v128_load(prev_p.add(si + 16).cast::<v128>()),
            );
            let d2 = i8x16_add(
                v128_load(filt_p.add(si + 32).cast::<v128>()),
                v128_load(prev_p.add(si + 32).cast::<v128>()),
            );
            if WRITE_DEC {
                v128_store(dec_p.add(si).cast::<v128>(), d0);
                v128_store(dec_p.add(si + 16).cast::<v128>(), d1);
                v128_store(dec_p.add(si + 32).cast::<v128>(), d2);
            }
            let alpha16 = if CONST_ALPHA {
                zero
            } else {
                v128_load(alpha_p.add(x).cast::<v128>())
            };
            store_16px_bgr3_to_bgra::<CONST_ALPHA, false>(
                d0,
                d1,
                d2,
                zero,
                const_alpha_vec,
                alpha_mask,
                zero,
                alpha16,
                dst_p.add(x),
            );
        }
        x += 16;
        si += 48;
    }

    let lim4 = tw & !3;
    while x < lim4 {
        // SAFETY: `x + 4 <= tw` implies `si + 12 <= row_b`.
        let (f, p) = unsafe {
            (
                load_12(&*filt_p.add(si).cast::<[u8; 12]>()),
                load_12(&*prev_p.add(si).cast::<[u8; 12]>()),
            )
        };
        let dec = i8x16_add(f, p);
        if WRITE_DEC {
            // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `si + 12 <= row_b`.
            store_12(unsafe { &mut *dec_p.add(si).cast::<[u8; 12]>() }, dec);
        }
        let sg = u8x16_shuffle::<0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0>(dec, dec);
        let alpha_vec = if CONST_ALPHA {
            const_alpha_vec
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
            let a4 = unsafe { v128_load32_zero(alpha_p.add(x).cast::<u32>()) };
            u8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3>(a4, a4)
        };
        let bgra = finalize_4px_subgreen::<false>(sg, zero, alpha_vec, alpha_mask, zero);
        // SAFETY: `x + 4 <= tw == dst.len()`.
        unsafe { v128_store(dst_p.add(x).cast::<v128>(), bgra) };
        x += 4;
        si += 12;
    }

    while x < tw {
        // SAFETY: `si + 3 <= row_b`.
        let (db, dg, dr) = unsafe {
            (
                (*filt_p.add(si)).wrapping_add(*prev_p.add(si)),
                (*filt_p.add(si + 1)).wrapping_add(*prev_p.add(si + 1)),
                (*filt_p.add(si + 2)).wrapping_add(*prev_p.add(si + 2)),
            )
        };
        if WRITE_DEC {
            // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `si + 3 <= row_b`.
            unsafe {
                *dec_p.add(si) = db;
                *dec_p.add(si + 1) = dg;
                *dec_p.add(si + 2) = dr;
            }
        }
        let a = if CONST_ALPHA {
            const_alpha
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x < tw`.
            unsafe { *alpha_p.add(x) }
        };
        // SAFETY: `x < tw == dst.len()`.
        unsafe {
            dst_p.add(x).write(MaybeUninit::new(Vec4u8(
                db.wrapping_add(dg),
                dg,
                dr.wrapping_add(dg),
                a,
            )));
        }
        x += 1;
        si += 3;
    }
}

#[inline(always)]
fn merge_4px_alpha_wasm<const CONST_ALPHA: bool>(
    v: v128,
    alpha_mask: v128,
    const_alpha_vec: v128,
    alpha_bytes: [u8; 4],
) -> v128 {
    let alpha_vec = if CONST_ALPHA {
        const_alpha_vec
    } else {
        let a4 = u32x4(u32::from_le_bytes(alpha_bytes), 0, 0, 0);
        u8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3>(a4, a4)
    };
    v128_bitselect(alpha_vec, v, alpha_mask)
}

#[inline(always)]
fn merge_bgrx_alpha_row_wasm<const CONST_ALPHA: bool>(
    src: &[Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(src.len(), tw);
    assert!(CONST_ALPHA || alpha_row.len() == tw);

    let alpha_mask = u32x4_splat(0xFF00_0000);
    let const_alpha_vec = u32x4_splat(u32::from(const_alpha) << 24);
    let (src_chunks, src_tail) = src.as_chunks::<4>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    if CONST_ALPHA {
        for (s_chunk, d_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            // SAFETY: `s_chunk` and `d_chunk` are 4-pixel (`16 B`) arrays.
            unsafe {
                let v = v128_load(s_chunk.as_ptr().cast::<v128>());
                let out = merge_4px_alpha_wasm::<true>(v, alpha_mask, const_alpha_vec, [0; 4]);
                v128_store(d_chunk.as_mut_ptr().cast::<v128>(), out);
            }
        }
        for (&px, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            d.write(Vec4u8(px.0, px.1, px.2, const_alpha));
        }
    } else {
        let (alpha_chunks, alpha_tail) = alpha_row.as_chunks::<4>();
        for ((s_chunk, d_chunk), &a_in) in src_chunks
            .iter()
            .zip(dst_chunks.iter_mut())
            .zip(alpha_chunks)
        {
            // SAFETY: `s_chunk` and `d_chunk` are 4-pixel (`16 B`) arrays.
            unsafe {
                let v = v128_load(s_chunk.as_ptr().cast::<v128>());
                let out = merge_4px_alpha_wasm::<false>(v, alpha_mask, const_alpha_vec, a_in);
                v128_store(d_chunk.as_mut_ptr().cast::<v128>(), out);
            }
        }
        for ((&px, d), &a) in src_tail.iter().zip(dst_tail.iter_mut()).zip(alpha_tail) {
            d.write(Vec4u8(px.0, px.1, px.2, a));
        }
    }
}

#[inline(always)]
fn merge_bgrx_alpha_row_in_place_wasm<const CONST_ALPHA: bool>(
    pixels: &mut [Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
) {
    assert!(CONST_ALPHA || alpha_row.len() == pixels.len());

    let alpha_mask = u32x4_splat(0xFF00_0000);
    let const_alpha_vec = u32x4_splat(u32::from(const_alpha) << 24);
    let (px_chunks, px_tail) = pixels.as_chunks_mut::<4>();
    if CONST_ALPHA {
        for chunk in px_chunks.iter_mut() {
            // SAFETY: `chunk` is a 4-pixel (`16 B`) mutable array.
            unsafe {
                let v = v128_load(chunk.as_ptr().cast::<v128>());
                let out = merge_4px_alpha_wasm::<true>(v, alpha_mask, const_alpha_vec, [0; 4]);
                v128_store(chunk.as_mut_ptr().cast::<v128>(), out);
            }
        }
        for px in px_tail.iter_mut() {
            px.3 = const_alpha;
        }
    } else {
        let (alpha_chunks, alpha_tail) = alpha_row.as_chunks::<4>();
        for (chunk, &a_in) in px_chunks.iter_mut().zip(alpha_chunks) {
            // SAFETY: `chunk` is a 4-pixel (`16 B`) mutable array.
            unsafe {
                let v = v128_load(chunk.as_ptr().cast::<v128>());
                let out = merge_4px_alpha_wasm::<false>(v, alpha_mask, const_alpha_vec, a_in);
                v128_store(chunk.as_mut_ptr().cast::<v128>(), out);
            }
        }
        for (px, &a) in px_tail.iter_mut().zip(alpha_tail) {
            px.3 = a;
        }
    }
}

#[inline(always)]
fn validate_palette_indices_wasm(n_colors: usize, packed: &[u8]) -> bool {
    if n_colors <= 2 || n_colors == 4 || n_colors == 16 || n_colors >= MAX_PALETTE_COLORS {
        return true;
    }
    let (chunks, tail) = packed.as_chunks::<16>();
    if n_colors == 3 {
        let mask55 = u8x16_splat(0x55);
        for chunk in chunks {
            // SAFETY: `chunk` is a 16-byte array valid for `v128_load`.
            let v = unsafe { v128_load(chunk.as_ptr().cast::<v128>()) };
            let bad = v128_and(v128_and(v, u16x8_shr(v, 1)), mask55);
            if v128_any_true(bad) {
                return false;
            }
        }
    } else if n_colors < 16 {
        let mask0f = u8x16_splat(0x0F);
        let lim = u8x16_splat((n_colors - 1) as u8);
        for chunk in chunks {
            // SAFETY: `chunk` is a 16-byte array valid for `v128_load`.
            let v = unsafe { v128_load(chunk.as_ptr().cast::<v128>()) };
            let lo = v128_and(v, mask0f);
            let hi = v128_and(u16x8_shr(v, 4), mask0f);
            if v128_any_true(v128_or(u8x16_gt(lo, lim), u8x16_gt(hi, lim))) {
                return false;
            }
        }
    } else {
        let lim = u8x16_splat((n_colors - 1) as u8);
        for chunk in chunks {
            // SAFETY: `chunk` is a 16-byte array valid for `v128_load`.
            let v = unsafe { v128_load(chunk.as_ptr().cast::<v128>()) };
            if v128_any_true(u8x16_gt(v, lim)) {
                return false;
            }
        }
    }
    validate_palette_indices_scalar(n_colors, tail)
}

#[inline(always)]
fn expand_16_indexed_bgra_wasm(
    b_lut: v128,
    g_lut: v128,
    r_lut: v128,
    a_lut: v128,
    idx: v128,
) -> [v128; 4] {
    let b = i8x16_swizzle(b_lut, idx);
    let g = i8x16_swizzle(g_lut, idx);
    let r = i8x16_swizzle(r_lut, idx);
    let a = i8x16_swizzle(a_lut, idx);
    let bg_lo = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b, g);
    let bg_hi = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(b, g);
    let ra_lo = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r, a);
    let ra_hi = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(r, a);
    [
        u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(bg_lo, ra_lo),
        u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(bg_lo, ra_lo),
        u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(bg_hi, ra_hi),
        u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(bg_hi, ra_hi),
    ]
}

#[inline(always)]
fn decode_palette_1bpp_row_wasm(
    c0: Vec4u8,
    c1: Vec4u8,
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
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
        let mut bi = pos >> 3;
        let end = x + ((tw - x) & !7);
        let vc0 = u32x4_splat(u32::from_le_bytes([c0.0, c0.1, c0.2, c0.3]));
        let vc1 = u32x4_splat(u32::from_le_bytes([c1.0, c1.1, c1.2, c1.3]));
        let bits_lo = u32x4(1, 2, 4, 8);
        let bits_hi = u32x4(16, 32, 64, 128);
        let src = packed.as_ptr();
        let out = dst.as_mut_ptr();
        while x < end {
            // SAFETY: Asserted `packed.len() >= (idx_pos + tw).div_ceil(8)` and `bi < (idx_pos + end) >> 3`.
            let byte = unsafe { *src.add(bi) };
            let b = u32x4_splat(u32::from(byte));
            let m0 = u32x4_eq(v128_and(b, bits_lo), bits_lo);
            let m1 = u32x4_eq(v128_and(b, bits_hi), bits_hi);
            let p0 = v128_bitselect(vc1, vc0, m0);
            let p1 = v128_bitselect(vc1, vc0, m1);
            // SAFETY: `x + 8 <= end <= tw == dst.len()`.
            unsafe {
                v128_store(out.add(x).cast::<v128>(), p0);
                v128_store(out.add(x + 4).cast::<v128>(), p1);
            }
            x += 8;
            bi += 1;
        }
        pos = bi << 3;
    }
    if x < tw {
        decode_palette_1bpp_scalar(c0, c1, packed, pos, &mut dst[x..]);
    }
}

#[inline(always)]
fn decode_palette_2bpp_row_wasm(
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
        let mut bi = pos >> 2;
        let end = x + ((tw - x) & !15);
        let b_lut = u8x16(
            lut[0].0, lut[1].0, lut[2].0, lut[3].0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let g_lut = u8x16(
            lut[0].1, lut[1].1, lut[2].1, lut[3].1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let r_lut = u8x16(
            lut[0].2, lut[1].2, lut[2].2, lut[3].2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let a_lut = u8x16(
            lut[0].3, lut[1].3, lut[2].3, lut[3].3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        let mask3 = u8x16_splat(3);
        let src = packed.as_ptr();
        let out = dst.as_mut_ptr();
        while x < end {
            // SAFETY: Asserted `packed.len() >= (idx_pos + tw).div_ceil(4)` and `bi + 4 <= (idx_pos + end) >> 2`.
            let v = unsafe { v128_load32_zero(src.add(bi).cast::<u32>()) };
            let p0 = v128_and(v, mask3);
            let p1 = v128_and(u16x8_shr(v, 2), mask3);
            let p2 = v128_and(u16x8_shr(v, 4), mask3);
            let p3 = v128_and(u16x8_shr(v, 6), mask3);
            let p01 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 0, 0, 0, 0, 0, 0, 0, 0>(p0, p1);
            let p23 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 0, 0, 0, 0, 0, 0, 0, 0>(p2, p3);
            let idx = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p01, p23);
            let px = expand_16_indexed_bgra_wasm(b_lut, g_lut, r_lut, a_lut, idx);
            // SAFETY: `x + 16 <= end <= tw == dst.len()`.
            unsafe {
                v128_store(out.add(x).cast::<v128>(), px[0]);
                v128_store(out.add(x + 4).cast::<v128>(), px[1]);
                v128_store(out.add(x + 8).cast::<v128>(), px[2]);
                v128_store(out.add(x + 12).cast::<v128>(), px[3]);
            }
            x += 16;
            bi += 4;
        }
        pos = bi << 2;
    }
    if x < tw {
        decode_palette_2bpp_scalar(lut, packed, pos, &mut dst[x..]);
    }
}

#[inline(always)]
fn decode_palette_4bpp_row_wasm(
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
        let mut bi = pos >> 1;
        let end = x + ((tw - x) & !15);
        // SAFETY: `lut.{b,g,r,a}` are 16-byte arrays valid for `v128_load`.
        let (b_lut, g_lut, r_lut, a_lut) = unsafe {
            (
                v128_load(lut.b.as_ptr().cast::<v128>()),
                v128_load(lut.g.as_ptr().cast::<v128>()),
                v128_load(lut.r.as_ptr().cast::<v128>()),
                v128_load(lut.a.as_ptr().cast::<v128>()),
            )
        };
        let mask_0f = u8x16_splat(0x0F);
        let src = packed.as_ptr();
        let out = dst.as_mut_ptr();
        while x < end {
            // SAFETY: Asserted `packed.len() >= (idx_pos + tw).div_ceil(2)` and `bi + 8 <= (idx_pos + end) >> 1`.
            let raw64 = unsafe { v128_load64_zero(src.add(bi).cast::<u64>()) };
            let lo = v128_and(raw64, mask_0f);
            let hi = v128_and(u16x8_shr(raw64, 4), mask_0f);
            let idx =
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
            let px = expand_16_indexed_bgra_wasm(b_lut, g_lut, r_lut, a_lut, idx);
            // SAFETY: `x + 16 <= end <= tw == dst.len()`.
            unsafe {
                v128_store(out.add(x).cast::<v128>(), px[0]);
                v128_store(out.add(x + 4).cast::<v128>(), px[1]);
                v128_store(out.add(x + 8).cast::<v128>(), px[2]);
                v128_store(out.add(x + 12).cast::<v128>(), px[3]);
            }
            x += 16;
            bi += 8;
        }
        pos = bi << 1;
    }
    if x < tw {
        decode_palette_4bpp_scalar(&lut.colors, packed, pos, &mut dst[x..]);
    }
}

#[inline(always)]
fn decode_palette_8bpp_row_wasm(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(packed_row.len(), tw);
    let (src_chunks, src_tail) = packed_row.as_chunks::<4>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    for (&chunk, out_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let w = u32::from_le_bytes(chunk);
        let q0 = u64::from(lut[(w & 0xFF) as usize])
            | (u64::from(lut[((w >> 8) & 0xFF) as usize]) << 32);
        let q1 = u64::from(lut[((w >> 16) & 0xFF) as usize])
            | (u64::from(lut[(w >> 24) as usize]) << 32);
        // SAFETY: `out_chunk` is a 4-pixel (`16 B`) mutable array.
        unsafe { v128_store(out_chunk.as_mut_ptr().cast::<v128>(), u64x2(q0, q1)) };
    }
    if !src_tail.is_empty() {
        decode_palette_8bpp_scalar(lut, src_tail, dst_tail);
    }
}

#[repr(align(16))]
struct ColBgra4([u32; 4 * 48]);

/// # Safety
/// Caller guarantees `1 <= bh <= pad_h <= 48`, validated `mask_in`,
/// `src.len() >= active_cols * pad_h * 3`, `dst_base` valid for exclusive
/// writes of `bh` rows of `tw` pixels at `stride_px`, and `tmpl_row` (when
/// `Some`) disjoint from `dst_base` and readable for `tw` pixels.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn decode_sc_band_wasm<const SUB_BG: bool>(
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

    let zero = zero_v128();
    let am = u32x4_splat(0xFF00_0000);
    let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
    let vsolid = u32x4_splat(solid_bgrx);
    let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
    let vdict_sg = u32x4_splat(u32::from_le_bytes([dict_sg[0], dict_sg[1], dict_sg[2], 0]));
    let mut col_bgra = MaybeUninit::<ColBgra4>::uninit();
    let col_bgra_base = col_bgra.as_mut_ptr().cast::<u32>();

    // SAFETY: Caller upholds all `decode_sc_band` pointer, length, and
    // disjointness preconditions; `ColBgra4` holds `4 * 48` `u32` slots and
    // `bh <= 48`, so every `y` (`0..bh`, step 4) writes/reads strictly within
    // `0..48` per column.
    unsafe {
        while xb + 4 <= tw {
            let blank4 = u32::from((mask_in[xb >> 3] >> (xb & 4)) & 0xF);
            let act_m = (!blank4) & 0xF;
            let vref = match tmpl_row {
                Some(tp) => v128_or(v128_load(tp.add(xb).cast::<v128>()), am),
                None => vsolid,
            };
            if act_m == 0 {
                for k in 0..bh {
                    v128_store(dst_base.add(k * stride_px + xb).cast::<v128>(), vref);
                }
                xb += 4;
                continue;
            }

            let mut ref4 = [0u32; 4];
            let mut sgt = [0u32; 4];
            v128_store(ref4.as_mut_ptr().cast::<v128>(), vref);
            if !SUB_BG {
                let g_ref = u8x16_shuffle::<1, 16, 1, 16, 5, 16, 5, 16, 9, 16, 9, 16, 13, 16, 13, 16>(
                    vref, zero,
                );
                let vref_sg = i8x16_sub(vref, g_ref);
                v128_store(sgt.as_mut_ptr().cast::<v128>(), vref_sg);
            }

            for c in 0..4 {
                let col_ptr = col_bgra_base.add(c * 48);
                if ((act_m >> c) & 1) != 0 {
                    let vs = if SUB_BG {
                        vdict_sg
                    } else {
                        u32x4_splat(sgt[c] & 0x00FF_FFFF)
                    };
                    let mut y = 0usize;
                    while y < bh {
                        let off = in_pos + y * 3;
                        let v_in = if off + 16 <= src.len() {
                            v128_load(src.as_ptr().add(off).cast::<v128>())
                        } else {
                            load_16_tail(src, off, (bh - y).min(4) * 3)
                        };
                        let unpk =
                            u8x16_shuffle::<0, 1, 2, 16, 3, 4, 5, 16, 6, 7, 8, 16, 9, 10, 11, 16>(
                                v_in, zero,
                            );
                        let u = i8x16_add(unpk, vs);
                        let g = u8x16_shuffle::<
                            1,
                            16,
                            1,
                            16,
                            5,
                            16,
                            5,
                            16,
                            9,
                            16,
                            9,
                            16,
                            13,
                            16,
                            13,
                            16,
                        >(u, zero);
                        let px4 = v128_or(i8x16_add(u, g), am);
                        v128_store(col_ptr.add(y).cast::<v128>(), px4);
                        y += 4;
                    }
                    in_pos += col_b;
                } else {
                    let vr = u32x4_splat(ref4[c]);
                    let mut y = 0usize;
                    while y < bh {
                        v128_store(col_ptr.add(y).cast::<v128>(), vr);
                        y += 4;
                    }
                }
            }

            let mut y = 0usize;
            while y < bh {
                let mut r = [zero; 4];
                for (c, slot) in r.iter_mut().enumerate() {
                    *slot = v128_load(col_bgra_base.add(c * 48 + y).cast::<v128>());
                }
                transpose_4x4_u32(&mut r);
                let lim = (bh - y).min(4);
                for (k, &row_v) in r.iter().take(lim).enumerate() {
                    v128_store(dst_base.add((y + k) * stride_px + xb).cast::<v128>(), row_v);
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

#[inline(always)]
fn ctx8_8x16_wasm(gs: v128) -> v128 {
    let mut c = zero_v128();
    c = i16x8_sub(c, i16x8_gt(gs, zero_v128()));
    c = i16x8_sub(c, i16x8_gt(gs, i16x8_splat(2)));
    c = i16x8_sub(c, i16x8_gt(gs, i16x8_splat(5)));
    c = i16x8_sub(c, i16x8_gt(gs, i16x8_splat(11)));
    c = i16x8_sub(c, i16x8_gt(gs, i16x8_splat(23)));
    c = i16x8_sub(c, i16x8_gt(gs, i16x8_splat(47)));
    c = i16x8_sub(c, i16x8_gt(gs, i16x8_splat(95)));
    c
}

#[inline]
fn compute_row_north_ctx8_wasm(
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
            let v3 = u8x16_splat(3);
            for off in (0..row_len).step_by(16) {
                // SAFETY: `row_len = pw * 8` is a multiple of 32 and `off + 16 <= ctx_out.len()`.
                unsafe { v128_store(out_ptr.add(off).cast::<v128>(), v3) };
            }
            return;
        }
        let aeg_ptr = aeg_plane.as_ptr();
        for x in 0..pw {
            // SAFETY: `x < pw <= MAX_PW`, so `x * 8 + 8 <= MAX_PLANE_BYTES` and `ctx_out.len()`.
            unsafe {
                let eg =
                    i16x8_extend_low_u8x16(v128_load64_zero(aeg_ptr.add(x * BANDS).cast::<u64>()));
                let cx = ctx8_8x16_wasm(eg);
                v128_store64_lane::<0>(
                    u8x16_narrow_i16x8(cx, cx),
                    out_ptr.add(x * BANDS).cast::<u64>(),
                );
            }
        }
        return;
    }

    // SAFETY: `1 <= dy < MAX_BH` and `pw <= MAX_PW`, so all offsets stay inside `MAX_PLANE_BYTES`.
    unsafe {
        let ch_prev = ch_plane.as_ptr().add((dy - 1) * row_len);
        let ae_prev = ae_plane.as_ptr().add((dy - 1) * row_len);
        let aeg_cur = aeg_plane.as_ptr().add(dy * row_len);
        for x in 0..pw {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(pw - 1);
            let n8 = v128_load64_zero(ch_prev.add(x * BANDS).cast::<u64>());
            let nw8 = v128_load64_zero(ch_prev.add(xm * BANDS).cast::<u64>());
            let ne8 = v128_load64_zero(ch_prev.add(xp * BANDS).cast::<u64>());
            let (vn, vnw, vne) = if c == 0 {
                (
                    i16x8_extend_low_u8x16(n8),
                    i16x8_extend_low_u8x16(nw8),
                    i16x8_extend_low_u8x16(ne8),
                )
            } else {
                (
                    i16x8_extend_low_i8x16(n8),
                    i16x8_extend_low_i8x16(nw8),
                    i16x8_extend_low_i8x16(ne8),
                )
            };
            let en = i16x8_extend_low_u8x16(v128_load64_zero(ae_prev.add(x * BANDS).cast::<u64>()));
            let enw =
                i16x8_extend_low_u8x16(v128_load64_zero(ae_prev.add(xm * BANDS).cast::<u64>()));
            let ene =
                i16x8_extend_low_u8x16(v128_load64_zero(ae_prev.add(xp * BANDS).cast::<u64>()));
            let mut g = i16x8_add(
                i16x8_add(i16x8_abs(i16x8_sub(vn, vnw)), i16x8_abs(i16x8_sub(vne, vn))),
                i16x8_add(en, u16x8_shr(i16x8_add(enw, ene), 1)),
            );
            if c > 0 {
                let eg =
                    i16x8_extend_low_u8x16(v128_load64_zero(aeg_cur.add(x * BANDS).cast::<u64>()));
                g = i16x8_add(g, i16x8_shl(eg, 1));
            }
            let cx = ctx8_8x16_wasm(u16x8_shr(g, 1));
            v128_store64_lane::<0>(
                u8x16_narrow_i16x8(cx, cx),
                out_ptr.add(x * BANDS).cast::<u64>(),
            );
        }
    }
}

#[cold]
#[inline(never)]
fn rans4_dec_refill_tail_wasm(
    st: v128,
    v_need: v128,
    rmask: usize,
    stream: &[u8],
    pos: &mut usize,
) -> Result<v128> {
    let need_bytes = usize::from(TABLES.popcnt[rmask]) * 2;
    let rem = stream.len().saturating_sub(*pos);
    if need_bytes > rem {
        bail!("Truncated StripRans rANS group stream.");
    }
    let mut tmp = [0u8; 8];
    tmp[..need_bytes].copy_from_slice(&stream[*pos..*pos + need_bytes]);
    *pos += need_bytes;
    // SAFETY: `tmp` has 8 bytes and `TABLES.dec_shuf_u32_4[rmask]` is 16 bytes.
    unsafe {
        let raw8 = v128_load64_zero(tmp.as_ptr().cast::<u64>());
        let shuf = v128_load(TABLES.dec_shuf_u32_4[rmask].as_ptr().cast::<v128>());
        let vals32 = i8x16_swizzle(raw8, shuf);
        Ok(v128_bitselect(
            v128_or(u32x4_shl(st, 16), vals32),
            st,
            v_need,
        ))
    }
}

/// # Safety
/// `ctx4` must be valid for reads of 4 bytes each strictly in `0..8`.
#[inline(always)]
unsafe fn rans4_dec_step_wasm(
    v_st: &mut v128,
    stream: &[u8],
    pos: &mut usize,
    clut: &[u32; N_CTX * PROB_SCALE],
    ctx4: *const u8,
    v_prob_mask: v128,
    v_freq_mask: v128,
    v_rans_l: v128,
) -> Result<[u8; 4]> {
    let mut st_arr = [0u32; 4];
    let mut en = [0u32; 4];
    // SAFETY: Caller guarantees `ctx4` is valid for 4 bytes in `0..8`, so
    // `idx < N_CTX * PROB_SCALE`.
    unsafe {
        v128_store(st_arr.as_mut_ptr().cast::<v128>(), *v_st);
        let clut_ptr = clut.as_ptr();
        for b in 0..4 {
            let idx = (usize::from(*ctx4.add(b)) << PROB_BITS) | ((st_arr[b] & PROB_MASK) as usize);
            en[b] = *clut_ptr.add(idx);
        }
        let v_ent = v128_load(en.as_ptr().cast::<v128>());
        let v_freq = v128_and(v_ent, v_freq_mask);
        let v_bias = v128_and(u32x4_shr(v_ent, 10), v_prob_mask);
        let mut st = i32x4_add(i32x4_mul(u32x4_shr(*v_st, PROB_BITS), v_freq), v_bias);
        let v_need = u32x4_lt(st, v_rans_l);
        let rmask = u32x4_bitmask(v_need) as usize;
        if *pos + 8 <= stream.len() {
            let raw8 = v128_load64_zero(stream.as_ptr().add(*pos).cast::<u64>());
            let shuf = v128_load(TABLES.dec_shuf_u32_4[rmask].as_ptr().cast::<v128>());
            let vals32 = i8x16_swizzle(raw8, shuf);
            st = v128_bitselect(v128_or(u32x4_shl(st, 16), vals32), st, v_need);
            *pos += usize::from(TABLES.popcnt[rmask]) * 2;
        } else {
            st = rans4_dec_refill_tail_wasm(st, v_need, rmask, stream, pos).location(loc!())?;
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

#[inline]
fn strip_rans_decode_channels_wasm(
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
    let v_prob_mask = u32x4_splat(PROB_MASK);
    let v_freq_mask = u32x4_splat(0x3FF);
    let v_rans_l = u32x4_splat(RANS_L);
    let v_31_8 = i8x16_splat(ESC_SYM as i8);
    let v_one = i16x8_splat(1);
    let v_zero = zero_v128();
    let v_mask_ff = i16x8_splat(0xFF);

    let mut st = [[v_zero; 2]; N_GROUPS];
    // SAFETY: `init_states` has 32 `u32` elements.
    unsafe {
        let p = init_states.as_ptr();
        for (g, slot) in st.iter_mut().enumerate() {
            slot[0] = v128_load(p.add(g * BANDS).cast::<v128>());
            slot[1] = v128_load(p.add(g * BANDS + 4).cast::<v128>());
        }
    }
    let mut gpos = [0usize; N_GROUPS];
    let mut esc_pos = 0usize;

    for (c, &active_mask) in active_masks.iter().enumerate() {
        for dy in 0..bh {
            let ae_src = if c == 0 {
                &sc.abs_err_g
            } else {
                &sc.abs_err_cur
            };
            compute_row_north_ctx8_wasm(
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
                        let s_lo = rans4_dec_step_wasm(
                            &mut st[g][0],
                            group_streams[g],
                            &mut gpos[g],
                            clut,
                            ctx_ptr.add(g_off),
                            v_prob_mask,
                            v_freq_mask,
                            v_rans_l,
                        )
                        .location(loc!())?;
                        let s_hi = rans4_dec_step_wasm(
                            &mut st[g][1],
                            group_streams[g],
                            &mut gpos[g],
                            clut,
                            ctx_ptr.add(g_off + 4),
                            v_prob_mask,
                            v_freq_mask,
                            v_rans_l,
                        )
                        .location(loc!())?;
                        syms32[g * BANDS..g * BANDS + 4].copy_from_slice(&s_lo);
                        syms32[g * BANDS + 4..g * BANDS + 8].copy_from_slice(&s_hi);
                    }
                    let v0 = v128_load(syms32.as_ptr().cast::<v128>());
                    let v1 = v128_load(syms32.as_ptr().add(16).cast::<v128>());
                    let cmp0 = i8x16_eq(v0, v_31_8);
                    let cmp1 = i8x16_eq(v1, v_31_8);
                    let em0 = u32::from(i8x16_bitmask(cmp0));
                    let em1 = u32::from(i8x16_bitmask(cmp1));
                    let em32 = em0 | (em1 << 16);
                    let dst = rup.add(base);
                    if em32 == 0 {
                        v128_store(dst.cast::<v128>(), v0);
                        v128_store(dst.add(16).cast::<v128>(), v1);
                    } else if esc_pos + 32 <= esc_stream.len() {
                        let m0 = (em32 & 0xFF) as usize;
                        let m1 = ((em32 >> 8) & 0xFF) as usize;
                        let m2 = ((em32 >> 16) & 0xFF) as usize;
                        let m3 = ((em32 >> 24) & 0xFF) as usize;
                        let mut ep = esc_stream.as_ptr().add(esc_pos);
                        let e0 = i8x16_swizzle(
                            v128_load64_zero(ep.cast::<u64>()),
                            v128_load64_zero(TABLES.dec_esc_shuf8[m0].as_ptr().cast::<u64>()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m0]));
                        let e1 = i8x16_swizzle(
                            v128_load64_zero(ep.cast::<u64>()),
                            v128_load64_zero(TABLES.dec_esc_shuf8[m1].as_ptr().cast::<u64>()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m1]));
                        let e2 = i8x16_swizzle(
                            v128_load64_zero(ep.cast::<u64>()),
                            v128_load64_zero(TABLES.dec_esc_shuf8[m2].as_ptr().cast::<u64>()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m2]));
                        let e3 = i8x16_swizzle(
                            v128_load64_zero(ep.cast::<u64>()),
                            v128_load64_zero(TABLES.dec_esc_shuf8[m3].as_ptr().cast::<u64>()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m3]));
                        esc_pos = ep.offset_from(esc_stream.as_ptr()) as usize;
                        v128_store(
                            dst.cast::<v128>(),
                            v128_bitselect(u64x2_shuffle::<0, 2>(e0, e1), v0, cmp0),
                        );
                        v128_store(
                            dst.add(16).cast::<v128>(),
                            v128_bitselect(u64x2_shuffle::<0, 2>(e2, e3), v1, cmp1),
                        );
                    } else {
                        v128_store(dst.cast::<v128>(), v0);
                        v128_store(dst.add(16).cast::<v128>(), v1);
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
                    let vu =
                        i16x8_extend_low_u8x16(v128_load64_zero(rup.add(x * BANDS).cast::<u64>()));
                    let vres = v128_xor(u16x8_shr(vu, 1), i16x8_sub(v_zero, v128_and(vu, v_one)));
                    let vn = if dy > 0 {
                        let raw_n = v128_load64_zero(ch_mut.add(row_prv + x * BANDS).cast::<u64>());
                        if c == 0 {
                            i16x8_extend_low_u8x16(raw_n)
                        } else {
                            i16x8_extend_low_i8x16(raw_n)
                        }
                    } else {
                        v_zero
                    };
                    let vpred = if dy == 0 {
                        vw
                    } else if x == 0 {
                        vn
                    } else {
                        let mn = i16x8_min(vw, vn);
                        let mx = i16x8_max(vw, vn);
                        let gr = i16x8_sub(i16x8_add(vw, vn), vnw);
                        i16x8_min(i16x8_max(gr, mn), mx)
                    };
                    let vsum = i16x8_add(vpred, vres);
                    let vcur = if c == 0 {
                        v128_and(vsum, v_mask_ff)
                    } else {
                        i16x8_shr(i16x8_shl(vsum, 8), 8)
                    };
                    let vabs = i16x8_abs(vres);
                    let c8 = if c == 0 {
                        u8x16_narrow_i16x8(vcur, vcur)
                    } else {
                        i8x16_narrow_i16x8(vcur, vcur)
                    };
                    let a8 = u8x16_narrow_i16x8(vabs, vabs);
                    v128_store64_lane::<0>(c8, ch_mut.add(off).cast::<u64>());
                    v128_store64_lane::<0>(a8, ae_mut.add(off).cast::<u64>());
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
            v128_store(p.add(g * BANDS).cast::<v128>(), slot[0]);
            v128_store(p.add(g * BANDS + 4).cast::<v128>(), slot[1]);
        }
    }
    verify_decode_eos(gpos, group_streams, esc_pos, esc_stream, flat_st)
}

#[inline]
fn strip_rans_planes_to_bgra_wasm(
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
    let v_a = u8x16_splat(const_alpha);
    let p0 = planes[0].as_ptr();
    let p1 = planes[1].as_ptr();
    let p2 = planes[2].as_ptr();
    for dy in 0..bh {
        let row_base = dy * tw * BANDS;
        for bx in (0..tw).step_by(4) {
            let mut lo = [zero_v128(); 4];
            let mut hi = [zero_v128(); 4];
            for k in 0..4 {
                let src = row_base + (bx + k) * BANDS;
                // SAFETY: `src + 8 <= bh * tw * 8 <= MAX_PLANE_BYTES`.
                let (vg, vbg, vrg) = unsafe {
                    (
                        v128_load64_zero(p0.add(src).cast::<u64>()),
                        v128_load64_zero(p1.add(src).cast::<u64>()),
                        v128_load64_zero(p2.add(src).cast::<u64>()),
                    )
                };
                let vb = i8x16_add(vbg, vg);
                let vr = i8x16_add(vrg, vg);
                let bg =
                    u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(vb, vg);
                let ra = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                    vr, v_a,
                );
                lo[k] = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(bg, ra);
                hi[k] = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(bg, ra);
            }
            transpose_4x4_u32(&mut lo);
            transpose_4x4_u32(&mut hi);
            for b in 0..4 {
                let ptr_lo = dst.row_mut(b * bh + dy).as_mut_ptr();
                let ptr_hi = dst.row_mut((b + 4) * bh + dy).as_mut_ptr();
                // SAFETY: `bx + 4 <= tw`, so 4 `Vec4u8` (`16 B`) stores stay in-bounds.
                unsafe {
                    v128_store(ptr_lo.add(bx).cast::<v128>(), lo[b]);
                    v128_store(ptr_hi.add(bx).cast::<v128>(), hi[b]);
                }
            }
        }
    }
}

/// Zero-sized capability token witnessing compile-time `wasm32 +simd128`.
#[derive(Copy, Clone)]
struct Kernel(());

impl RowDiffKernel for Kernel {
    // WebAssembly linear memory has no non-temporal streaming stores; `1`
    // avoids redundant `STREAM = true` monomorphizations in `.wasm` codegen.
    const STREAM_ALIGN: usize = 1;

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        splat_row_wasm(dst, pixel);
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
        ScalarKernel.diff_and_update_row::<HAS_ALPHA>(src, shadow)
    }

    #[inline(always)]
    fn diff_and_update_copied_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        prev_shadow: &[Vec4u8],
        dst_shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        ScalarKernel.diff_and_update_copied_row::<HAS_ALPHA>(src, prev_shadow, dst_shadow)
    }

    #[inline(always)]
    unsafe fn copy_and_scan_row<const HAS_ALPHA: bool>(
        self,
        src: *const u8,
        dst: *mut u8,
        n_px: usize,
        first_word: u32,
    ) -> (bool, bool) {
        // SAFETY: Caller upholds `copy_and_scan_row` pointer preconditions.
        unsafe { ScalarKernel.copy_and_scan_row::<HAS_ALPHA>(src, dst, n_px, first_word) }
    }

    #[inline(always)]
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool> {
        // SAFETY: Caller guarantees 16 readable pixels at `curr` and `prev`.
        unsafe { ScalarKernel.probe_strip_activity::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>) {
        // SAFETY: Caller guarantees 16 readable pixels at `curr` and `prev`.
        unsafe { ScalarKernel.probe_curr_strip_hash::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64> {
        // SAFETY: Caller guarantees 16 readable pixels at `prev`.
        unsafe { ScalarKernel.hash_prev_strip_non_uniform::<HAS_ALPHA>(prev) }
    }

    #[inline(always)]
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32 {
        // SAFETY: Caller guarantees 16 readable pixels at all three pointers.
        unsafe { ScalarKernel.score_strip_row::<HAS_ALPHA>(curr, prev_src, prev_dst) }
    }

    #[inline(always)]
    fn fence_stream(self) {}
}

impl AosKernel for Kernel {
    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        ScalarKernel.bgra_to_subgreen_bgr3::<HAS_ALPHA>(src, dst_bgr, dst_alpha);
    }

    #[inline(always)]
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        ScalarKernel.row_sub3_forward_and_costs(cur, dst)
    }

    #[inline(always)]
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        ScalarKernel.row_up_forward_and_costs_all4(cur, prev, dst_up)
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        ScalarKernel.row_sub3_forward(src, dst);
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        ScalarKernel.row_sub3_forward_in_place(buf);
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        row_sub3_inverse_wasm(src, dst);
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        row_up_inverse_wasm(src, prev, dst);
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        row_subup3_inverse_wasm(src, prev, dst);
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        subgreen_bgr3_to_bgra_wasm::<CONST_ALPHA, false>(
            src_bgr,
            alpha_row,
            const_alpha,
            [0; 3],
            dst,
        );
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
        row_up_subgreen_bgr3_to_bgra_wasm::<CONST_ALPHA, WRITE_DEC>(
            filt_bgr,
            prev_bgr,
            cur_dec,
            alpha_row,
            const_alpha,
            dst,
        );
    }

    #[inline(always)]
    unsafe fn merge_bgrx_alpha_row<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src: &[Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        merge_bgrx_alpha_row_wasm::<CONST_ALPHA>(src, alpha_row, const_alpha, dst);
    }

    #[inline(always)]
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    ) {
        merge_bgrx_alpha_row_in_place_wasm::<CONST_ALPHA>(pixels, alpha_row, const_alpha);
    }

    #[inline(always)]
    fn is_constant_plane(self, data: &[u8]) -> Option<u8> {
        ScalarKernel.is_constant_plane(data)
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        ScalarKernel.row_sub1_forward(src, dst);
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        ScalarKernel.row_up_forward(cur, prev, dst);
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        row_sub1_inverse_wasm(src, dst);
    }
}

impl PaletteKernel for Kernel {
    #[inline(always)]
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool {
        validate_palette_indices_wasm(n_colors, packed)
    }

    #[inline(always)]
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
        ScalarKernel.pack_palette_indices(indices, n_colors, packed)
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
        decode_palette_1bpp_row_wasm(c0, c1, packed, idx_pos, dst);
    }

    #[inline(always)]
    unsafe fn decode_palette_2bpp_row<const STREAM: bool>(
        self,
        lut: &[Vec4u8; 4],
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        decode_palette_2bpp_row_wasm(lut, packed, idx_pos, dst);
    }

    #[inline(always)]
    unsafe fn decode_palette_4bpp_row<const STREAM: bool>(
        self,
        lut: &PaletteLut4,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        decode_palette_4bpp_row_wasm(lut, packed, idx_pos, dst);
    }

    #[inline(always)]
    unsafe fn decode_palette_8bpp_row<const STREAM: bool>(
        self,
        lut: &[u32; MAX_PALETTE_COLORS],
        packed_row: &[u8],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        decode_palette_8bpp_row_wasm(lut, packed_row, dst);
    }

    #[inline(always)]
    fn scan_bimodal_row(self, row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
        ScalarKernel.scan_bimodal_row(row)
    }

    #[inline(always)]
    unsafe fn has_chroma_bleed_2x2_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> bool {
        // SAFETY: Caller guarantees `r0` and `r1` are valid for `tw` reads.
        unsafe { ScalarKernel.has_chroma_bleed_2x2_row_pair(r0, r1, tw) }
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
        // SAFETY: Caller guarantees `row_ptr` valid for `tw` reads and `shift` in `{3, 4}`.
        unsafe { ScalarKernel.scan_guillotine_strip_row(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh) }
    }
}

impl BandRepRowKernel for Kernel {
    #[inline(always)]
    unsafe fn scan_sel_s8_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> SelS8RowCounts {
        // SAFETY: Caller guarantees `r0` and `r1` valid for `tw >= 2` reads.
        unsafe { ScalarKernel.scan_sel_s8_row_pair(r0, r1, tw) }
    }

    #[inline(always)]
    unsafe fn rows_eq_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
        // SAFETY: Caller guarantees `a` and `b` valid for `tw` reads.
        unsafe { ScalarKernel.rows_eq_rgb(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_first_diff_x_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: Caller guarantees `a` and `b` valid for `tw` reads.
        unsafe { ScalarKernel.row_first_diff_x_rgb(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_last_diff_end_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: Caller guarantees `a` and `b` valid for `tw` reads.
        unsafe { ScalarKernel.row_last_diff_end_rgb(a, b, tw) }
    }

    #[inline(always)]
    fn build_side_rep_words<const IS_LEFT: bool>(
        self,
        bounds: &[u16; TILE_H],
        bh: usize,
        sx: u16,
    ) -> [u64; 4] {
        ScalarKernel.build_side_rep_words::<IS_LEFT>(bounds, bh, sx)
    }

    #[inline(always)]
    fn bgra_to_subgreen_bgr3_subbg(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        sub_sg: [u8; 3],
    ) {
        ScalarKernel.bgra_to_subgreen_bgr3_subbg(src, dst_bgr, sub_sg);
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        subgreen_bgr3_to_bgra_wasm::<true, true>(src_bgr, &[], 0xFF, add_sg, dst);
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
        // SAFETY: Caller upholds all `encode_sc_band` preconditions.
        unsafe {
            ScalarKernel.encode_sc_band::<SUB_BG>(
                src_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb, mask_out, dst,
            )
        }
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
        // SAFETY: Caller upholds all `decode_sc_band` preconditions.
        unsafe {
            decode_sc_band_wasm::<SUB_BG>(
                src, mask_in, dst_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb,
            )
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
        ScalarKernel.strip_rans_bgra_to_planes(img, x0, y0, tw, th, planes);
    }

    #[inline(always)]
    fn strip_rans_forward_med_and_ctx(
        self,
        bh: usize,
        pw: usize,
        sc: &mut StripRansEncScratch,
    ) -> [usize; 3] {
        ScalarKernel.strip_rans_forward_med_and_ctx(bh, pw, sc)
    }

    #[inline(always)]
    fn strip_rans_encode_32way(
        self,
        n_steps: usize,
        sc: &mut StripRansEncScratch,
    ) -> ([u32; N_LANES], [usize; N_GROUPS]) {
        ScalarKernel.strip_rans_encode_32way(n_steps, sc)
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
        strip_rans_decode_channels_wasm(
            bh,
            pw,
            init_states,
            group_streams,
            esc_stream,
            active_masks,
            sc,
        )
    }

    #[inline(always)]
    unsafe fn strip_rans_planes_to_bgra<const STREAM: bool>(
        self,
        planes: &[[u8; MAX_PLANE_BYTES]; 3],
        const_alpha: u8,
        dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    ) {
        strip_rans_planes_to_bgra_wasm(planes, const_alpha, dst);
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
        "wasm-simd128"
    }
}

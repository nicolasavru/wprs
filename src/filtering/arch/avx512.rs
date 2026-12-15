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

//! AVX-512 (`512-bit`, `avx512bw + avx512vl + avx512vbmi`) x86_64 row kernels
//! for direct 3-byte `SubGreen(BGR)` AoS filtering, tile unfiltering, and
//! shadow diffing.
//!
//! Main horizontal encode and decode loops operate on unmasked `192 B`
//! (`64 px` = `3 x 64 B` `vmovdqu64`) blocks with unmasked `48 B` (`16 px` =
//! `32 B + 16 B`) remainders so inner loops avoid microcoded masked byte
//! loads/stores and preserve 64-byte store-to-load forwarding (STLF), reserving
//! masked byte ops strictly for the `< 16 px` / `< 48 B` end-of-row tail.

use std::arch::x86_64::__m128i;
use std::arch::x86_64::__m256i;
use std::arch::x86_64::__m512i;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_cvtsi128_si64;
use std::arch::x86_64::_mm_extract_epi64;
use std::arch::x86_64::_mm_loadl_epi64;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_srli_epi16;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_unpacklo_epi8;
use std::arch::x86_64::_mm_xor_si128;
use std::arch::x86_64::_mm256_add_epi8;
use std::arch::x86_64::_mm256_add_epi64;
use std::arch::x86_64::_mm256_andnot_si256;
use std::arch::x86_64::_mm256_castsi256_ps;
use std::arch::x86_64::_mm256_castsi256_si128;
use std::arch::x86_64::_mm256_cmpeq_epi32;
use std::arch::x86_64::_mm256_extracti128_si256;
use std::arch::x86_64::_mm256_loadu_si256;
use std::arch::x86_64::_mm256_movemask_ps;
use std::arch::x86_64::_mm256_or_si256;
use std::arch::x86_64::_mm256_permute2x128_si256;
use std::arch::x86_64::_mm256_set_m128i;
use std::arch::x86_64::_mm256_set1_epi32;
use std::arch::x86_64::_mm256_setr_epi8;
use std::arch::x86_64::_mm256_setr_epi32;
use std::arch::x86_64::_mm256_setzero_si256;
use std::arch::x86_64::_mm256_shuffle_epi8;
use std::arch::x86_64::_mm256_storeu_si256;
use std::arch::x86_64::_mm256_sub_epi8;
use std::arch::x86_64::_mm256_unpackhi_epi32;
use std::arch::x86_64::_mm256_unpackhi_epi64;
use std::arch::x86_64::_mm256_unpacklo_epi32;
use std::arch::x86_64::_mm256_unpacklo_epi64;
use std::arch::x86_64::_mm256_xor_si256;
use std::arch::x86_64::_mm512_abs_epi8;
use std::arch::x86_64::_mm512_add_epi8;
use std::arch::x86_64::_mm512_add_epi64;
use std::arch::x86_64::_mm512_alignr_epi32;
use std::arch::x86_64::_mm512_and_si512;
use std::arch::x86_64::_mm512_broadcast_i32x4;
use std::arch::x86_64::_mm512_broadcastd_epi32;
use std::arch::x86_64::_mm512_bslli_epi128;
use std::arch::x86_64::_mm512_castsi256_si512;
use std::arch::x86_64::_mm512_castsi512_si128;
use std::arch::x86_64::_mm512_castsi512_si256;
use std::arch::x86_64::_mm512_cmpeq_epi32_mask;
use std::arch::x86_64::_mm512_cmpge_epu16_mask;
use std::arch::x86_64::_mm512_cmple_epu16_mask;
use std::arch::x86_64::_mm512_cmpneq_epi32_mask;
use std::arch::x86_64::_mm512_cvtepi16_epi8;
use std::arch::x86_64::_mm512_cvtepi32_epi8;
use std::arch::x86_64::_mm512_cvtepu8_epi32;
use std::arch::x86_64::_mm512_extracti32x4_epi32;
use std::arch::x86_64::_mm512_extracti64x4_epi64;
use std::arch::x86_64::_mm512_inserti32x4;
use std::arch::x86_64::_mm512_inserti64x4;
use std::arch::x86_64::_mm512_loadu_si512;
use std::arch::x86_64::_mm512_madd_epi16;
use std::arch::x86_64::_mm512_maddubs_epi16;
use std::arch::x86_64::_mm512_mask_alignr_epi32;
use std::arch::x86_64::_mm512_mask_blend_epi8;
use std::arch::x86_64::_mm512_mask_blend_epi32;
use std::arch::x86_64::_mm512_mask_cmpneq_epi32_mask;
use std::arch::x86_64::_mm512_mask_storeu_epi8;
use std::arch::x86_64::_mm512_mask_sub_epi32;
use std::arch::x86_64::_mm512_mask_test_epi8_mask;
use std::arch::x86_64::_mm512_maskz_loadu_epi8;
use std::arch::x86_64::_mm512_maskz_loadu_epi32;
use std::arch::x86_64::_mm512_maskz_permutexvar_epi8;
use std::arch::x86_64::_mm512_maskz_sub_epi8;
use std::arch::x86_64::_mm512_max_epu8;
use std::arch::x86_64::_mm512_min_epu8;
use std::arch::x86_64::_mm512_mul_epu32;
use std::arch::x86_64::_mm512_permutex2var_epi8;
use std::arch::x86_64::_mm512_permutexvar_epi8;
use std::arch::x86_64::_mm512_permutexvar_epi32;
use std::arch::x86_64::_mm512_reduce_add_epi32;
use std::arch::x86_64::_mm512_reduce_add_epi64;
use std::arch::x86_64::_mm512_sad_epu8;
use std::arch::x86_64::_mm512_set1_epi8;
use std::arch::x86_64::_mm512_set1_epi16;
use std::arch::x86_64::_mm512_set1_epi32;
use std::arch::x86_64::_mm512_setr_epi64;
use std::arch::x86_64::_mm512_setzero_si512;
use std::arch::x86_64::_mm512_shuffle_epi8;
use std::arch::x86_64::_mm512_srli_epi64;
use std::arch::x86_64::_mm512_storeu_si512;
use std::arch::x86_64::_mm512_sub_epi8;
use std::arch::x86_64::_mm512_subs_epu8;
use std::arch::x86_64::_mm512_ternarylogic_epi32;
use std::arch::x86_64::_mm512_test_epi8_mask;
use std::arch::x86_64::_mm512_test_epi32_mask;
use std::arch::x86_64::_mm512_xor_si512;
use std::arch::x86_64::_mm512_zextsi128_si512;
use std::arch::x86_64::_mm512_zextsi256_si512;
use std::mem::MaybeUninit;

use super::intrinsics::_mm_sfence;
use super::intrinsics::_mm512_srlv_epi32;
use super::intrinsics::_mm512_stream_si512;
use super::simd_bytes;
use super::simd_bytes::Avx512Bytes;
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
use crate::filtering::band_reprow::scan_sel_s8_row_pair_scalar;
use crate::filtering::band_reprow::subgreen_fwd_rgb;
use crate::filtering::band_reprow::valid_row_mask;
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
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::QuadBbox;
use crate::filtering::tile_hash;
use crate::serialization::framing::TILE_H;
use crate::serialization::framing::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

const SHIFTS_2BPP_512: [u32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];

/// Opmask selecting byte `3` (alpha) of every 4-byte pixel in a 64-byte ZMM register.
const MASK_ALPHA_BYTE: u64 = 0x8888_8888_8888_8888;

/// In-lane `vpshufb` mask replicating each BGRA pixel's green channel into its
/// B and R slots while zeroing G and A (`0x80`).
const SHUF_G: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut p = 0;
    while p < 16 {
        let g = ((p & 3) * 4 + 1) as u8;
        t[p * 4] = g;
        t[p * 4 + 1] = 0x80;
        t[p * 4 + 2] = g;
        t[p * 4 + 3] = 0x80;
        p += 1;
    }
    t
};

/// Cross-lane `vpermb` indices packing 16 `SubGreen` BGRA pixels into 48
/// contiguous BGR bytes (`0..48`) followed by 16 alpha bytes (`48..64`).
const PACK_BGR_ALPHA_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut p = 0;
    while p < 16 {
        t[p * 3] = (p * 4) as u8;
        t[p * 3 + 1] = (p * 4 + 1) as u8;
        t[p * 3 + 2] = (p * 4 + 2) as u8;
        t[48 + p] = (p * 4 + 3) as u8;
        p += 1;
    }
    t
};

/// Cross-lane `vpermb` indices unpacking 48 BGR bytes (`0..48`) into 16 BGRA
/// pixels; byte `3` of each pixel is overwritten via `vpternlogd` so lanes
/// `48..64` are never read.
const UNPACK_BGR_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut p = 0;
    while p < 16 {
        t[p * 4] = (p * 3) as u8;
        t[p * 4 + 1] = (p * 3 + 1) as u8;
        t[p * 4 + 2] = (p * 3 + 2) as u8;
        t[p * 4 + 3] = 0;
        p += 1;
    }
    t
};

/// Cross-lane `vpermt2b` indices unpacking 48 BGR bytes (`0..48` from source `a`)
/// and 16 alpha bytes (`64..80` from source `b`) into 16 BGRA pixels.
const UNPACK_BGRA_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut p = 0;
    while p < 16 {
        t[p * 4] = (p * 3) as u8;
        t[p * 4 + 1] = (p * 3 + 1) as u8;
        t[p * 4 + 2] = (p * 3 + 2) as u8;
        t[p * 4 + 3] = (64 + p) as u8;
        p += 1;
    }
    t
};

/// Cross-lane `vpermt2b` indices keeping B, G, R bytes (`4*p..4*p+3` from
/// source `a`) and replacing byte `3` of each pixel with `alpha[p]`
/// (`64 + p` from source `b`).
const MERGE_BGRX_ALPHA_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut p = 0;
    while p < 16 {
        t[p * 4] = (p * 4) as u8;
        t[p * 4 + 1] = (p * 4 + 1) as u8;
        t[p * 4 + 2] = (p * 4 + 2) as u8;
        t[p * 4 + 3] = (64 + p) as u8;
        p += 1;
    }
    t
};

/// Shifts the 128-byte concatenation `(prev, cur)` left by 3 bytes
/// (`prev[61..64]` followed by `cur[0..61]`).
const SHIFT_LEFT3_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 64 {
        t[j] = (61 + j) as u8;
        j += 1;
    }
    t
};

/// Builds a `vpermb` index table shifting a 64-byte vector left by `shift` bytes
/// (lanes `< shift` are zeroed via opmask `u64::MAX << shift`).
const fn intra_shift_left_idx(shift: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut j = shift;
    while j < 64 {
        t[j] = (j - shift) as u8;
        j += 1;
    }
    t
}

const PREFIX_SH3_IDX: [u8; 64] = intra_shift_left_idx(3);
const PREFIX_SH6_IDX: [u8; 64] = intra_shift_left_idx(6);
const PREFIX_SH12_IDX: [u8; 64] = intra_shift_left_idx(12);
const PREFIX_SH24_IDX: [u8; 64] = intra_shift_left_idx(24);

/// Repeats pixel 15 (`bytes 45, 46, 47`) across all 16 3-byte pixel slots (`0..48`).
const CARRY_LAST3_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 64 {
        t[j] = (45 + (j % 3)) as u8;
        j += 1;
    }
    t
};

/// Broadcasts byte `15` across lanes `16..32` and byte `47` across lanes `48..64`
/// for the first cross-lane step of the 64-byte `Sub1` prefix sum.
const SUB1_STEP5_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut j = 16;
    while j < 32 {
        t[j] = 15;
        j += 1;
    }
    j = 48;
    while j < 64 {
        t[j] = 47;
        j += 1;
    }
    t
};

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_table(table: &[u8; 64]) -> __m512i {
    bytemuck::cast(*table)
}

/// Loads 48 contiguous bytes without a masked byte load (`vmovdqu ymm` +
/// `vmovdqu xmm` + `vinserti32x4`), leaving lanes `48..64` zeroed.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_48(src: &[u8; 48]) -> __m512i {
    let lo: __m256i = bytemuck::cast(*src.first_chunk::<32>().unwrap());
    let hi: __m128i = bytemuck::cast(*src.last_chunk::<16>().unwrap());
    _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo), hi)
}

/// Stores the lower 48 bytes of `v` without a masked byte store (`vmovdqu ymm`
/// + `vextracti32x4` memory store), matching [`load_48`] for exact STLF.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn store_48(dst: &mut [u8; 48], v: __m512i) {
    *dst.first_chunk_mut::<32>().unwrap() = bytemuck::cast(_mm512_castsi512_si256(v));
    *dst.last_chunk_mut::<16>().unwrap() = bytemuck::cast(_mm512_extracti32x4_epi32::<2>(v));
}

/// Zero-extended masked load of `< 64` tail bytes.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn maskz_loadu_512(src: &[u8]) -> __m512i {
    assert!(src.len() < 64);
    let mask = (1u64 << src.len()) - 1;
    // SAFETY: `mask` enables strictly bits `0..src.len()` (`< 64`), so the
    // masked load reads only in-bounds bytes of `src`.
    unsafe { _mm512_maskz_loadu_epi8(mask, src.as_ptr().cast()) }
}

/// Masked store of `< 64` tail bytes.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn mask_storeu_512(dst: &mut [u8], v: __m512i) {
    assert!(dst.len() < 64);
    let mask = (1u64 << dst.len()) - 1;
    // SAFETY: `mask` enables strictly bits `0..dst.len()` (`< 64`), so the
    // masked store writes only in-bounds bytes of `dst`.
    unsafe { _mm512_mask_storeu_epi8(dst.as_mut_ptr().cast(), mask, v) };
}

/// Splits `3 x 64 B` (`192 B`) contiguous vectors into `4 x 48 B` chunks in
/// lanes `0..48` via three 1-cycle `valignd` register shifts (lanes `48..64`
/// hold arbitrary non-zero bytes).
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn split_192_to_4x48(v0: __m512i, v1: __m512i, v2: __m512i) -> [__m512i; 4] {
    [
        v0,
        _mm512_alignr_epi32::<12>(v1, v0),
        _mm512_alignr_epi32::<8>(v2, v1),
        _mm512_alignr_epi32::<4>(v2, v2),
    ]
}

/// Packs `4 x 48 B` chunks (valid in lanes `0..48`, arbitrary in `48..64`) into
/// `3 x 64 B` (`192 B`) contiguous vectors via five 1-cycle `valignd` shifts.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn pack_4x48_to_192(o0: __m512i, o1: __m512i, o2: __m512i, o3: __m512i) -> [__m512i; 3] {
    // `w0 = [o0[0..12], o1[0..4]]`
    let w0 = _mm512_mask_alignr_epi32::<4>(o0, 0xF000, o1, o1);
    // `o1_hi[8..16] = o1[4..12]` -> `w1 = [o1[4..12], o2[0..8]]`
    let w1 = _mm512_alignr_epi32::<8>(o2, _mm512_alignr_epi32::<12>(o1, o1));
    // `o2_hi[12..16] = o2[8..12]` -> `w2 = [o2[8..12], o3[0..12]]`
    let w2 = _mm512_alignr_epi32::<12>(o3, _mm512_alignr_epi32::<12>(o2, o2));
    [w0, w1, w2]
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn prefix_sum_sub3_48(
    mut v: __m512i,
    sh3: __m512i,
    sh6: __m512i,
    sh12: __m512i,
    sh24: __m512i,
) -> __m512i {
    // `u64::MAX << shift` zero-masks lanes `< shift` (which LLVM lowers to
    // hoisted `vpandq` masks with zero in-loop `kmovq`), and for every lane
    // `j in shift..48`, `PREFIX_SH*_IDX[j] = j - shift < 45`, so non-zero upper
    // bytes in lanes `48..64` never affect output lanes `0..48`.
    v = _mm512_add_epi8(v, _mm512_maskz_permutexvar_epi8(u64::MAX << 3, sh3, v));
    v = _mm512_add_epi8(v, _mm512_maskz_permutexvar_epi8(u64::MAX << 6, sh6, v));
    v = _mm512_add_epi8(v, _mm512_maskz_permutexvar_epi8(u64::MAX << 12, sh12, v));
    _mm512_add_epi8(v, _mm512_maskz_permutexvar_epi8(u64::MAX << 24, sh24, v))
}

/// Computes four parallel 48 B (`192 B`) `Sub3` inverse chunks with a single
/// 1-cycle carry recurrence per 192 B, updating `carry` and returning packed
/// `3 x 64 B` contiguous vectors `[w0, w1, w2]`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn sub3_inverse_192(
    v0: __m512i,
    v1: __m512i,
    v2: __m512i,
    carry: &mut __m512i,
    sh3: __m512i,
    sh6: __m512i,
    sh12: __m512i,
    sh24: __m512i,
    carry_idx: __m512i,
) -> [__m512i; 3] {
    let [c0, c1, c2, c3] = split_192_to_4x48(v0, v1, v2);
    let p0 = prefix_sum_sub3_48(c0, sh3, sh6, sh12, sh24);
    let p1 = prefix_sum_sub3_48(c1, sh3, sh6, sh12, sh24);
    let p2 = prefix_sum_sub3_48(c2, sh3, sh6, sh12, sh24);
    let p3 = prefix_sum_sub3_48(c3, sh3, sh6, sh12, sh24);
    let b0 = _mm512_permutexvar_epi8(carry_idx, p0);
    let b1 = _mm512_permutexvar_epi8(carry_idx, p1);
    let b2 = _mm512_permutexvar_epi8(carry_idx, p2);
    let b3 = _mm512_permutexvar_epi8(carry_idx, p3);
    let b01 = _mm512_add_epi8(b0, b1);
    let b23 = _mm512_add_epi8(b2, b3);
    let b012 = _mm512_add_epi8(b01, b2);
    let b0123 = _mm512_add_epi8(b01, b23);
    let c = *carry;
    let o0 = _mm512_add_epi8(p0, c);
    let o1 = _mm512_add_epi8(p1, _mm512_add_epi8(c, b0));
    let o2 = _mm512_add_epi8(p2, _mm512_add_epi8(c, b01));
    let o3 = _mm512_add_epi8(p3, _mm512_add_epi8(c, b012));
    *carry = _mm512_add_epi8(c, b0123);
    pack_4x48_to_192(o0, o1, o2, o3)
}

/// Applies `SubGreen` (`B-G, G, R-G, A`) to 16 BGRA pixels (optionally
/// subtracting `sub_sg_vec` when `SUB_BG` is `true`) and packs the 48 BGR bytes
/// into lanes `0..48` and 16 alpha bytes into lanes `48..64`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn subgreen_pack_16px<const SUB_BG: bool>(
    v: __m512i,
    shuf_g: __m512i,
    pack_idx: __m512i,
    sub_sg_vec: __m512i,
) -> __m512i {
    let g = _mm512_shuffle_epi8(v, shuf_g);
    let mut sg = _mm512_sub_epi8(v, g);
    if SUB_BG {
        sg = _mm512_sub_epi8(sg, sub_sg_vec);
    }
    _mm512_permutexvar_epi8(pack_idx, sg)
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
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

    // Main `64 px` (`4 x 64 B BGRA -> 3 x 64 B` unmasked `vmovdqu64` BGR) loop
    // avoids microcoded 48 B masked byte stores into `raw_row_a`/`raw_row_b`
    // and matches the 64 B loads of `select_and_filter_row` for exact STLF.
    // Unmasked `32 B + 16 B` (`store_48`) handles `16..=48 px` remainders and
    // masked byte ops run strictly on the `< 16 px` tail.
    let lim64 = tw & !63;
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut di = 0usize;

    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; `x + 64 <= tw` and
    // `di + 192 <= dst_bgr.len()` in the main loop, `x + 16 <= tw` and
    // `di + 48 <= dst_bgr.len()` in the 48 B loop, `dst_alpha.len() == tw`
    // when `HAS_ALPHA`, and the masked tail accesses strictly `lim16..tw`
    // (`rem <= 15`).
    unsafe {
        let shuf_g = load_table(&SHUF_G);
        let pack_idx = load_table(&PACK_BGR_ALPHA_IDX);
        let sub_sg_vec = _mm512_set1_epi32(
            u32::from_le_bytes([sub_sg[0], sub_sg[1], sub_sg[2], 0]).cast_signed(),
        );
        let src_p = src.ptr();
        let bgr_p = dst_bgr.as_mut_ptr();
        let alpha_p = dst_alpha.as_mut_ptr();

        while x < lim64 {
            let p0 = subgreen_pack_16px::<SUB_BG>(
                _mm512_loadu_si512(src_p.add(x).cast()),
                shuf_g,
                pack_idx,
                sub_sg_vec,
            );
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(p0),
                );
            }

            let p1 = subgreen_pack_16px::<SUB_BG>(
                _mm512_loadu_si512(src_p.add(x + 16).cast()),
                shuf_g,
                pack_idx,
                sub_sg_vec,
            );
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x + 16).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(p1),
                );
            }

            let p2 = subgreen_pack_16px::<SUB_BG>(
                _mm512_loadu_si512(src_p.add(x + 32).cast()),
                shuf_g,
                pack_idx,
                sub_sg_vec,
            );
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x + 32).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(p2),
                );
            }

            let p3 = subgreen_pack_16px::<SUB_BG>(
                _mm512_loadu_si512(src_p.add(x + 48).cast()),
                shuf_g,
                pack_idx,
                sub_sg_vec,
            );
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x + 48).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(p3),
                );
            }

            let [w0, w1, w2] = pack_4x48_to_192(p0, p1, p2, p3);
            _mm512_storeu_si512(bgr_p.add(di).cast(), w0);
            _mm512_storeu_si512(bgr_p.add(di + 64).cast(), w1);
            _mm512_storeu_si512(bgr_p.add(di + 128).cast(), w2);

            x += 64;
            di += 192;
        }
        while x < lim16 {
            let packed = subgreen_pack_16px::<SUB_BG>(
                _mm512_loadu_si512(src_p.add(x).cast()),
                shuf_g,
                pack_idx,
                sub_sg_vec,
            );
            store_48(&mut *bgr_p.add(di).cast::<[u8; 48]>(), packed);
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(packed),
                );
            }
            x += 16;
            di += 48;
        }
        let rem = tw - lim16;
        if rem != 0 {
            let src_mask = (1u64 << (rem * 4)) - 1;
            let bgr_mask = (1u64 << (rem * 3)) - 1;
            let packed = subgreen_pack_16px::<SUB_BG>(
                _mm512_maskz_loadu_epi8(src_mask, src_p.add(lim16).cast()),
                shuf_g,
                pack_idx,
                sub_sg_vec,
            );
            _mm512_mask_storeu_epi8(bgr_p.add(di).cast(), bgr_mask, packed);
            if HAS_ALPHA {
                let alpha_mask = (1u64 << rem) - 1;
                let a128 = _mm512_extracti32x4_epi32::<3>(packed);
                _mm512_mask_storeu_epi8(
                    alpha_p.add(lim16).cast(),
                    alpha_mask,
                    _mm512_zextsi128_si512(a128),
                );
            }
        }
    }
}

/// Max 64-byte vectors accumulated into `u8` capped-SAD lanes before folding to
/// `u64` (`31 * ROW_COST_CAP = 248 <= 255`).
const COST_CHUNK_VECS: usize = (u8::MAX / ROW_COST_CAP) as usize;

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_sub3_forward_and_costs_impl(cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
    let len = cur.len().min(dst.len());
    debug_assert_eq!(cur.len(), dst.len());
    let (cur_chunks, cur_rem) = cur[..len].as_chunks::<64>();
    let (dst_chunks, dst_rem) = dst[..len].as_chunks_mut::<64>();
    let zero = _mm512_setzero_si512();
    let shift_idx = load_table(&SHIFT_LEFT3_IDX);
    let v_cap = _mm512_set1_epi8(ROW_COST_CAP as i8);
    let mut acc_none = zero;
    let mut acc_sub = zero;
    let mut prev = zero;
    let n_vecs = cur_chunks.len();
    let mut vi = 0usize;
    while vi < n_vecs {
        let end = (vi + COST_CHUNK_VECS).min(n_vecs);
        let mut u8_none = zero;
        let mut u8_sub = zero;
        for (src_chunk, dst_chunk) in cur_chunks[vi..end].iter().zip(&mut dst_chunks[vi..end]) {
            let c: __m512i = bytemuck::cast(*src_chunk);
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, c);
            let sub = _mm512_sub_epi8(c, shifted);
            prev = c;
            *dst_chunk = bytemuck::cast(sub);
            u8_none = _mm512_add_epi8(u8_none, _mm512_min_epu8(_mm512_abs_epi8(c), v_cap));
            u8_sub = _mm512_add_epi8(u8_sub, _mm512_min_epu8(_mm512_abs_epi8(sub), v_cap));
        }
        acc_none = _mm512_add_epi64(acc_none, _mm512_sad_epu8(u8_none, zero));
        acc_sub = _mm512_add_epi64(acc_sub, _mm512_sad_epu8(u8_sub, zero));
        vi = end;
    }
    if !cur_rem.is_empty() {
        let mask = (1u64 << cur_rem.len()) - 1;
        let c = maskz_loadu_512(cur_rem);
        let shifted = _mm512_permutex2var_epi8(prev, shift_idx, c);
        let sub = _mm512_maskz_sub_epi8(mask, c, shifted);
        mask_storeu_512(dst_rem, sub);
        acc_none = _mm512_add_epi64(
            acc_none,
            _mm512_sad_epu8(_mm512_min_epu8(_mm512_abs_epi8(c), v_cap), zero),
        );
        acc_sub = _mm512_add_epi64(
            acc_sub,
            _mm512_sad_epu8(_mm512_min_epu8(_mm512_abs_epi8(sub), v_cap), zero),
        );
    }
    (
        _mm512_reduce_add_epi64(acc_none) as u64,
        _mm512_reduce_add_epi64(acc_sub) as u64,
    )
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_up_forward_and_costs_all4_impl(cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
    let len = cur.len().min(prev.len()).min(dst_up.len());
    debug_assert_eq!(prev.len(), cur.len());
    debug_assert_eq!(dst_up.len(), cur.len());
    let (cur_chunks, cur_rem) = cur[..len].as_chunks::<64>();
    let (prev_chunks, prev_rem) = prev[..len].as_chunks::<64>();
    let (dst_chunks, dst_rem) = dst_up[..len].as_chunks_mut::<64>();
    let zero = _mm512_setzero_si512();
    let shift_idx = load_table(&SHIFT_LEFT3_IDX);
    let v_cap = _mm512_set1_epi8(ROW_COST_CAP as i8);
    let mut acc0 = zero;
    let mut acc1 = zero;
    let mut acc2 = zero;
    let mut acc3 = zero;
    let mut prev_c = zero;
    let mut prev_up = zero;
    let n_vecs = cur_chunks.len();
    let mut vi = 0usize;
    while vi < n_vecs {
        let end = (vi + COST_CHUNK_VECS).min(n_vecs);
        let mut u8_0 = zero;
        let mut u8_1 = zero;
        let mut u8_2 = zero;
        let mut u8_3 = zero;
        for ((cur_chunk, prev_chunk), dst_chunk) in cur_chunks[vi..end]
            .iter()
            .zip(&prev_chunks[vi..end])
            .zip(&mut dst_chunks[vi..end])
        {
            let c: __m512i = bytemuck::cast(*cur_chunk);
            let u: __m512i = bytemuck::cast(*prev_chunk);
            let up = _mm512_sub_epi8(c, u);
            *dst_chunk = bytemuck::cast(up);
            let sub = _mm512_sub_epi8(c, _mm512_permutex2var_epi8(prev_c, shift_idx, c));
            let su = _mm512_sub_epi8(up, _mm512_permutex2var_epi8(prev_up, shift_idx, up));
            prev_c = c;
            prev_up = up;
            u8_0 = _mm512_add_epi8(u8_0, _mm512_min_epu8(_mm512_abs_epi8(c), v_cap));
            u8_1 = _mm512_add_epi8(u8_1, _mm512_min_epu8(_mm512_abs_epi8(sub), v_cap));
            u8_2 = _mm512_add_epi8(u8_2, _mm512_min_epu8(_mm512_abs_epi8(up), v_cap));
            u8_3 = _mm512_add_epi8(u8_3, _mm512_min_epu8(_mm512_abs_epi8(su), v_cap));
        }
        acc0 = _mm512_add_epi64(acc0, _mm512_sad_epu8(u8_0, zero));
        acc1 = _mm512_add_epi64(acc1, _mm512_sad_epu8(u8_1, zero));
        acc2 = _mm512_add_epi64(acc2, _mm512_sad_epu8(u8_2, zero));
        acc3 = _mm512_add_epi64(acc3, _mm512_sad_epu8(u8_3, zero));
        vi = end;
    }
    if !cur_rem.is_empty() {
        let mask = (1u64 << cur_rem.len()) - 1;
        let c = maskz_loadu_512(cur_rem);
        let u = maskz_loadu_512(prev_rem);
        let up = _mm512_sub_epi8(c, u);
        mask_storeu_512(dst_rem, up);
        let sub = _mm512_maskz_sub_epi8(mask, c, _mm512_permutex2var_epi8(prev_c, shift_idx, c));
        let su = _mm512_maskz_sub_epi8(mask, up, _mm512_permutex2var_epi8(prev_up, shift_idx, up));
        acc0 = _mm512_add_epi64(
            acc0,
            _mm512_sad_epu8(_mm512_min_epu8(_mm512_abs_epi8(c), v_cap), zero),
        );
        acc1 = _mm512_add_epi64(
            acc1,
            _mm512_sad_epu8(_mm512_min_epu8(_mm512_abs_epi8(sub), v_cap), zero),
        );
        acc2 = _mm512_add_epi64(
            acc2,
            _mm512_sad_epu8(_mm512_min_epu8(_mm512_abs_epi8(up), v_cap), zero),
        );
        acc3 = _mm512_add_epi64(
            acc3,
            _mm512_sad_epu8(_mm512_min_epu8(_mm512_abs_epi8(su), v_cap), zero),
        );
    }
    [
        _mm512_reduce_add_epi64(acc0) as u64,
        _mm512_reduce_add_epi64(acc1) as u64,
        _mm512_reduce_add_epi64(acc2) as u64,
        _mm512_reduce_add_epi64(acc3) as u64,
    ]
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_sub3_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    debug_assert_eq!(src.len(), dst.len());
    let (src_chunks, src_rem) = src[..len].as_chunks::<64>();
    let (dst_chunks, dst_rem) = dst[..len].as_chunks_mut::<64>();
    let shift_idx = load_table(&SHIFT_LEFT3_IDX);
    let mut prev = _mm512_setzero_si512();
    for (src_chunk, dst_chunk) in src_chunks.iter().zip(dst_chunks) {
        let v: __m512i = bytemuck::cast(*src_chunk);
        let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
        *dst_chunk = bytemuck::cast(_mm512_sub_epi8(v, shifted));
        prev = v;
    }
    if !src_rem.is_empty() {
        let v = maskz_loadu_512(src_rem);
        let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
        mask_storeu_512(dst_rem, _mm512_sub_epi8(v, shifted));
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_sub3_forward_in_place_impl(buf: &mut [u8]) {
    let (chunks, rem) = buf.as_chunks_mut::<64>();
    let shift_idx = load_table(&SHIFT_LEFT3_IDX);
    let mut prev = _mm512_setzero_si512();
    for chunk in chunks {
        let v: __m512i = bytemuck::cast(*chunk);
        let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
        *chunk = bytemuck::cast(_mm512_sub_epi8(v, shifted));
        prev = v;
    }
    if !rem.is_empty() {
        let v = maskz_loadu_512(rem);
        let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
        mask_storeu_512(rem, _mm512_sub_epi8(v, shifted));
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(dst.len(), len);
    let sh3 = load_table(&PREFIX_SH3_IDX);
    let sh6 = load_table(&PREFIX_SH6_IDX);
    let sh12 = load_table(&PREFIX_SH12_IDX);
    let sh24 = load_table(&PREFIX_SH24_IDX);
    // TODO(https://github.com/llvm/llvm-project/issues/224266): Remove once
    // the toolchain ships LLVM 24 (or a backport of
    // llvm/llvm-project#224265); prevents LLVM 23 from folding this table
    // load into a shufflevector that loops in SelectionDAG::Legalize.
    let carry_idx = load_table(std::hint::black_box(&CARRY_LAST3_IDX));
    let mut carry = _mm512_setzero_si512();
    let (src_192, src_rem192) = src[..len].as_chunks::<192>();
    let (dst_192, dst_rem192) = dst[..len].as_chunks_mut::<192>();
    for (s_chunk, d_chunk) in src_192.iter().zip(dst_192) {
        let [v0, v1, v2]: [__m512i; 3] = bytemuck::cast(*s_chunk);
        let [w0, w1, w2] =
            sub3_inverse_192(v0, v1, v2, &mut carry, sh3, sh6, sh12, sh24, carry_idx);
        *d_chunk = bytemuck::cast([w0, w1, w2]);
    }
    let (src_48, src_tail) = src_rem192.as_chunks::<48>();
    let (dst_48, dst_tail) = dst_rem192.as_chunks_mut::<48>();
    for (s_chunk, d_chunk) in src_48.iter().zip(dst_48) {
        let v = load_48(s_chunk);
        let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
        let out = _mm512_add_epi8(v, carry);
        carry = _mm512_add_epi8(carry, _mm512_permutexvar_epi8(carry_idx, v));
        store_48(d_chunk, out);
    }
    if !src_tail.is_empty() {
        let v = maskz_loadu_512(src_tail);
        let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
        let v = _mm512_add_epi8(v, carry);
        mask_storeu_512(dst_tail, v);
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::row_up_inverse::<Avx512Bytes>(src, prev, dst) };
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    debug_assert!(len.is_multiple_of(3));
    let sh3 = load_table(&PREFIX_SH3_IDX);
    let sh6 = load_table(&PREFIX_SH6_IDX);
    let sh12 = load_table(&PREFIX_SH12_IDX);
    let sh24 = load_table(&PREFIX_SH24_IDX);
    // TODO(https://github.com/llvm/llvm-project/issues/224266): Remove once
    // the toolchain ships LLVM 24 (or a backport of
    // llvm/llvm-project#224265); prevents LLVM 23 from folding this table
    // load into a shufflevector that loops in SelectionDAG::Legalize.
    let carry_idx = load_table(std::hint::black_box(&CARRY_LAST3_IDX));
    let mut carry = _mm512_setzero_si512();
    let (src_192, src_rem192) = src[..len].as_chunks::<192>();
    let (prev_192, prev_rem192) = prev[..len].as_chunks::<192>();
    let (dst_192, dst_rem192) = dst[..len].as_chunks_mut::<192>();
    for ((s_chunk, p_chunk), d_chunk) in src_192.iter().zip(prev_192).zip(dst_192) {
        let [v0, v1, v2]: [__m512i; 3] = bytemuck::cast(*s_chunk);
        let [w0, w1, w2] =
            sub3_inverse_192(v0, v1, v2, &mut carry, sh3, sh6, sh12, sh24, carry_idx);
        let [u0, u1, u2]: [__m512i; 3] = bytemuck::cast(*p_chunk);
        *d_chunk = bytemuck::cast([
            _mm512_add_epi8(w0, u0),
            _mm512_add_epi8(w1, u1),
            _mm512_add_epi8(w2, u2),
        ]);
    }
    let (src_48, src_tail) = src_rem192.as_chunks::<48>();
    let (prev_48, prev_tail) = prev_rem192.as_chunks::<48>();
    let (dst_48, dst_tail) = dst_rem192.as_chunks_mut::<48>();
    for ((s_chunk, p_chunk), d_chunk) in src_48.iter().zip(prev_48).zip(dst_48) {
        let v = load_48(s_chunk);
        let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
        let out = _mm512_add_epi8(v, carry);
        carry = _mm512_add_epi8(carry, _mm512_permutexvar_epi8(carry_idx, v));
        let u = load_48(p_chunk);
        store_48(d_chunk, _mm512_add_epi8(out, u));
    }
    if !src_tail.is_empty() {
        let v = maskz_loadu_512(src_tail);
        let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
        let v = _mm512_add_epi8(v, carry);
        let u = maskz_loadu_512(prev_tail);
        mask_storeu_512(dst_tail, _mm512_add_epi8(v, u));
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn unpack_16px_bgr_to_bgra<
    const STREAM: bool,
    const CONST_ALPHA: bool,
    const ADD_BG: bool,
>(
    bgr: __m512i,
    shuf_g: __m512i,
    unpack_bgr: __m512i,
    unpack_bgra: __m512i,
    add_sg_vec: __m512i,
    rgb_mask: __m512i,
    const_alpha_vec: __m512i,
    alpha_p: *const u8,
    dst_p: *mut Vec4u8,
    x: usize,
) {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, `x + 16 <= dst.len()`,
    // `x + 16 <= alpha.len()` when `!CONST_ALPHA`, and 64-byte alignment on
    // `dst_p.add(x)` when `STREAM` is `true`.
    unsafe {
        let bgra = if CONST_ALPHA {
            let mut sg = _mm512_permutexvar_epi8(unpack_bgr, bgr);
            if ADD_BG {
                sg = _mm512_add_epi8(sg, add_sg_vec);
            }
            let g = _mm512_shuffle_epi8(sg, shuf_g);
            // `(A & B) | C` (`0xEA`): preserves B, G, R and overwrites alpha
            // byte `3` with `const_alpha` using zero opmask registers.
            _mm512_ternarylogic_epi32::<0xEA>(_mm512_add_epi8(sg, g), rgb_mask, const_alpha_vec)
        } else {
            let a128 = _mm_loadu_si128(alpha_p.add(x).cast::<__m128i>());
            let mut sg = _mm512_permutex2var_epi8(bgr, unpack_bgra, _mm512_zextsi128_si512(a128));
            if ADD_BG {
                sg = _mm512_add_epi8(sg, add_sg_vec);
            }
            let g = _mm512_shuffle_epi8(sg, shuf_g);
            _mm512_add_epi8(sg, g)
        };
        let p = dst_p.add(x).cast::<__m512i>();
        if STREAM {
            _mm512_stream_si512(p, bgra);
        } else {
            _mm512_storeu_si512(p.cast(), bgra);
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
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
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(64));

    // Main `64 px` (`192 B` = `3 x 64 B` unmasked loads) loop matches the 64 B
    // store geometry of `row_sub3_inverse`, `row_up_inverse`, and
    // `row_subup3_inverse` for exact STLF, followed by an unmasked `16 px`
    // (`48 B` = `32 B + 16 B`) remainder loop and a masked tail strictly for
    // `1..=15` trailing pixels.
    let lim64 = tw & !63;
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; `si + 192 <= src_bgr.len()`
    // and `x + 64 <= tw` in the main loop, `si + 48 <= src_bgr.len()` and
    // `x + 16 <= tw` in the 48 B loop, `alpha_row.len() == tw` when
    // `!CONST_ALPHA`, caller upholds 64-byte alignment on `dst` when `STREAM`
    // is `true`, and the masked tail accesses strictly `lim16..tw` (`rem <= 15`).
    unsafe {
        let shuf_g = load_table(&SHUF_G);
        let unpack_bgr = load_table(&UNPACK_BGR_IDX);
        let unpack_bgra = load_table(&UNPACK_BGRA_IDX);
        let add_sg_vec = _mm512_set1_epi32(
            u32::from_le_bytes([add_sg[0], add_sg[1], add_sg[2], 0]).cast_signed(),
        );
        let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32.cast_signed());
        let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24).cast_signed());
        let src_p = src_bgr.as_ptr();
        let alpha_p = alpha_row.as_ptr();
        let dst_p = dst.as_mut_ptr().cast::<Vec4u8>();

        while x < lim64 {
            let v0 = _mm512_loadu_si512(src_p.add(si).cast());
            let v1 = _mm512_loadu_si512(src_p.add(si + 64).cast());
            let v2 = _mm512_loadu_si512(src_p.add(si + 128).cast());
            let [c0, c1, c2, c3] = split_192_to_4x48(v0, v1, v2);
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, ADD_BG>(
                c0,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                add_sg_vec,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, ADD_BG>(
                c1,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                add_sg_vec,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 16,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, ADD_BG>(
                c2,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                add_sg_vec,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 32,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, ADD_BG>(
                c3,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                add_sg_vec,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 48,
            );
            x += 64;
            si += 192;
        }
        while x < lim16 {
            let bgr = load_48(&*src_p.add(si).cast::<[u8; 48]>());
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, ADD_BG>(
                bgr,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                add_sg_vec,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x,
            );
            x += 16;
            si += 48;
        }
        let rem = tw - lim16;
        if rem != 0 {
            let bgr_mask = (1u64 << (rem * 3)) - 1;
            let dst_mask = (1u64 << (rem * 4)) - 1;
            let bgr = _mm512_maskz_loadu_epi8(bgr_mask, src_p.add(si).cast());
            let bgra = if CONST_ALPHA {
                let mut sg = _mm512_permutexvar_epi8(unpack_bgr, bgr);
                if ADD_BG {
                    sg = _mm512_add_epi8(sg, add_sg_vec);
                }
                let g = _mm512_shuffle_epi8(sg, shuf_g);
                _mm512_ternarylogic_epi32::<0xEA>(_mm512_add_epi8(sg, g), rgb_mask, const_alpha_vec)
            } else {
                let alpha_mask = (1u64 << rem) - 1;
                let a = _mm512_maskz_loadu_epi8(alpha_mask, alpha_p.add(lim16).cast());
                let mut sg = _mm512_permutex2var_epi8(bgr, unpack_bgra, a);
                if ADD_BG {
                    sg = _mm512_add_epi8(sg, add_sg_vec);
                }
                let g = _mm512_shuffle_epi8(sg, shuf_g);
                _mm512_add_epi8(sg, g)
            };
            _mm512_mask_storeu_epi8(dst_p.add(lim16).cast(), dst_mask, bgra);
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_up_subgreen_bgr3_to_bgra_impl<
    const STREAM: bool,
    const CONST_ALPHA: bool,
    const WRITE_DEC: bool,
>(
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
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(64));

    // Main `64 px` (`192 B` = `3 x 64 B` unmasked `vmovdqu64`) loop avoids
    // microcoded 48 B masked byte loads/stores into `cur_dec`, preserving
    // exact 64B-to-64B store-to-load forwarding across consecutive `Up`
    // rows. Unmasked `32 B + 16 B` handles `16..=48 px` remainders and
    // masked byte ops run strictly on the `< 16 px` end-of-row tail.
    let lim64 = tw & !63;
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; `si + 192 <= row_b` and
    // `x + 64 <= tw` in the main loop, `si + 48 <= row_b` and `x + 16 <= tw`
    // in the 48 B loop, `cur_dec.len() == row_b` when `WRITE_DEC`,
    // `alpha_row.len() == tw` when `!CONST_ALPHA`, caller upholds 64-byte
    // alignment on `dst` when `STREAM` is `true`, and the masked tail
    // accesses strictly `lim16..tw` (`rem <= 15`).
    unsafe {
        let shuf_g = load_table(&SHUF_G);
        let unpack_bgr = load_table(&UNPACK_BGR_IDX);
        let unpack_bgra = load_table(&UNPACK_BGRA_IDX);
        let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32.cast_signed());
        let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24).cast_signed());
        let filt_p = filt_bgr.as_ptr();
        let prev_p = prev_bgr.as_ptr();
        let dec_p = cur_dec.as_mut_ptr();
        let alpha_p = alpha_row.as_ptr();
        let dst_p = dst.as_mut_ptr().cast::<Vec4u8>();

        while x < lim64 {
            let d0 = _mm512_add_epi8(
                _mm512_loadu_si512(filt_p.add(si).cast()),
                _mm512_loadu_si512(prev_p.add(si).cast()),
            );
            let d1 = _mm512_add_epi8(
                _mm512_loadu_si512(filt_p.add(si + 64).cast()),
                _mm512_loadu_si512(prev_p.add(si + 64).cast()),
            );
            let d2 = _mm512_add_epi8(
                _mm512_loadu_si512(filt_p.add(si + 128).cast()),
                _mm512_loadu_si512(prev_p.add(si + 128).cast()),
            );
            if WRITE_DEC {
                _mm512_storeu_si512(dec_p.add(si).cast(), d0);
                _mm512_storeu_si512(dec_p.add(si + 64).cast(), d1);
                _mm512_storeu_si512(dec_p.add(si + 128).cast(), d2);
            }
            let [c0, c1, c2, c3] = split_192_to_4x48(d0, d1, d2);
            let zero_bg = _mm512_setzero_si512();
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, false>(
                c0,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                zero_bg,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, false>(
                c1,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                zero_bg,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 16,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, false>(
                c2,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                zero_bg,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 32,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, false>(
                c3,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                zero_bg,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 48,
            );
            x += 64;
            si += 192;
        }
        while x < lim16 {
            let d_lo = _mm256_add_epi8(
                _mm256_loadu_si256(filt_p.add(si).cast::<__m256i>()),
                _mm256_loadu_si256(prev_p.add(si).cast::<__m256i>()),
            );
            let d_hi = _mm_add_epi8(
                _mm_loadu_si128(filt_p.add(si + 32).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si + 32).cast::<__m128i>()),
            );
            if WRITE_DEC {
                _mm256_storeu_si256(dec_p.add(si).cast::<__m256i>(), d_lo);
                _mm_storeu_si128(dec_p.add(si + 32).cast::<__m128i>(), d_hi);
            }
            let dec = _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(d_lo), d_hi);
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA, false>(
                dec,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                _mm512_setzero_si512(),
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x,
            );
            x += 16;
            si += 48;
        }
        let rem = tw - lim16;
        if rem != 0 {
            let bgr_mask = (1u64 << (rem * 3)) - 1;
            let dst_mask = (1u64 << (rem * 4)) - 1;
            let f = _mm512_maskz_loadu_epi8(bgr_mask, filt_p.add(si).cast());
            let u = _mm512_maskz_loadu_epi8(bgr_mask, prev_p.add(si).cast());
            let dec = _mm512_add_epi8(f, u);
            if WRITE_DEC {
                _mm512_mask_storeu_epi8(dec_p.add(si).cast(), bgr_mask, dec);
            }
            let bgra = if CONST_ALPHA {
                let sg = _mm512_permutexvar_epi8(unpack_bgr, dec);
                let g = _mm512_shuffle_epi8(sg, shuf_g);
                _mm512_ternarylogic_epi32::<0xEA>(_mm512_add_epi8(sg, g), rgb_mask, const_alpha_vec)
            } else {
                let alpha_mask = (1u64 << rem) - 1;
                let a = _mm512_maskz_loadu_epi8(alpha_mask, alpha_p.add(lim16).cast());
                let sg = _mm512_permutex2var_epi8(dec, unpack_bgra, a);
                let g = _mm512_shuffle_epi8(sg, shuf_g);
                _mm512_add_epi8(sg, g)
            };
            _mm512_mask_storeu_epi8(dst_p.add(lim16).cast(), dst_mask, bgra);
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(64));
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and 64-byte alignment when
    // `STREAM` is `true`.
    unsafe { simd_bytes::splat_row::<Avx512Bytes, STREAM>(dst, pixel) };
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, 64-byte alignment, and
    // 16-pixel multiple length.
    unsafe { simd_bytes::copy_row_stream::<Avx512Bytes>(src, dst) };
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn merge_bgrx_alpha_row_ptr<const STREAM: bool, const CONST_ALPHA: bool>(
    src: *const Vec4u8,
    alpha_p: *const u8,
    const_alpha: u8,
    dst: *mut MaybeUninit<Vec4u8>,
    tw: usize,
) {
    assert!(!STREAM || (dst as usize).is_multiple_of(64));
    let lim = (tw / 16) * 16;
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, `src` readable and `dst`
    // writable for `tw` pixels (identical pointers permitted when `!STREAM`),
    // `alpha_p` readable for `tw` bytes when `!CONST_ALPHA`, and 64-byte
    // alignment on `dst` when `STREAM` is `true`.
    unsafe {
        let const_alpha_vec = _mm512_set1_epi8(const_alpha as i8);
        let merge_idx = load_table(&MERGE_BGRX_ALPHA_IDX);
        let mut x = 0usize;
        while x < lim {
            let v = _mm512_loadu_si512(src.add(x).cast());
            let out = if CONST_ALPHA {
                _mm512_mask_blend_epi8(MASK_ALPHA_BYTE, v, const_alpha_vec)
            } else {
                let a128 = _mm_loadu_si128(alpha_p.add(x).cast::<__m128i>());
                _mm512_permutex2var_epi8(v, merge_idx, _mm512_zextsi128_si512(a128))
            };
            let p = dst.add(x).cast::<__m512i>();
            if STREAM {
                _mm512_stream_si512(p, out);
            } else {
                _mm512_storeu_si512(p.cast(), out);
            }
            x += 16;
        }
        let rem = tw - lim;
        if rem != 0 {
            let px_mask = (1u64 << (rem * 4)) - 1;
            let v = _mm512_maskz_loadu_epi8(px_mask, src.add(lim).cast());
            let out = if CONST_ALPHA {
                _mm512_mask_blend_epi8(MASK_ALPHA_BYTE, v, const_alpha_vec)
            } else {
                let alpha_mask = (1u64 << rem) - 1;
                let a = _mm512_maskz_loadu_epi8(alpha_mask, alpha_p.add(lim).cast());
                _mm512_permutex2var_epi8(v, merge_idx, a)
            };
            _mm512_mask_storeu_epi8(dst.add(lim).cast(), px_mask, out);
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::is_constant_plane::<Avx512Bytes>(data) }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_sub1_forward_impl(src: &[u8], dst: &mut [u8]) {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::row_sub1_forward::<Avx512Bytes>(src, dst) };
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::row_up_forward::<Avx512Bytes>(cur, prev, dst) };
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    assert_eq!(dst.len(), len);
    let (src_chunks, src_rem) = src.as_chunks::<64>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<64>();
    let step5_idx = load_table(&SUB1_STEP5_IDX);
    let bcast_31 = _mm512_set1_epi8(31);
    let bcast_63 = _mm512_set1_epi8(63);
    let mut carry = _mm512_setzero_si512();
    for (s_chunk, d_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let mut v: __m512i = bytemuck::cast(*s_chunk);
        // In-lane 128-bit prefix sums (4 independent 16-byte lanes).
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<1>(v));
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<2>(v));
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<4>(v));
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<8>(v));
        // Propagate lane 0 tail (`v[15]`) into lane 1 (`16..32`) and
        // lane 2 tail (`v[47]`) into lane 3 (`48..64`).
        v = _mm512_add_epi8(
            v,
            _mm512_maskz_permutexvar_epi8(0xFFFF_0000_FFFF_0000, step5_idx, v),
        );
        // Propagate lower-half tail (`v[31]`) into upper half (`32..64`).
        v = _mm512_add_epi8(
            v,
            _mm512_maskz_permutexvar_epi8(0xFFFF_FFFF_0000_0000, bcast_31, v),
        );
        v = _mm512_add_epi8(v, carry);
        carry = _mm512_permutexvar_epi8(bcast_63, v);
        *d_chunk = bytemuck::cast(v);
    }
    let mut acc = dst_chunks.last().map_or(0, |c| c[63]);
    for (&s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        acc = acc.wrapping_add(s);
        *d = acc;
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::diff_and_update_row::<Avx512Bytes, HAS_ALPHA>(src, shadow) }
}

/// Zero-sized capability token witnessing runtime-verified AVX-512
/// (`avx512bw + avx512vl + avx512vbmi`) CPU support.
#[derive(Copy, Clone)]
pub(super) struct Kernel(());

impl Kernel {
    #[inline]
    #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn new() -> Self {
        Self(())
    }
}

/// Opmask selecting B, G, R bytes (`0, 1, 2`) of every 4-byte pixel while ignoring byte `3`.
const MASK_RGB: u64 = 0x7777_7777_7777_7777;

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn avx512_diff_mask<const HAS_ALPHA: bool>(diff: __m512i) -> u64 {
    if HAS_ALPHA {
        _mm512_test_epi8_mask(diff, diff)
    } else {
        _mm512_mask_test_epi8_mask(MASK_RGB, diff, diff)
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn hash_strip_avx512<const HAS_ALPHA: bool>(c: __m512i) -> u64 {
    const M: [u32; 16] = crate::filtering::scroll::STRIP_HASH_MULS;
    let cm = if HAS_ALPHA {
        c
    } else {
        _mm512_and_si512(c, _mm512_set1_epi32(0x00FF_FFFFu32 as i32))
    };
    let me = _mm512_setr_epi64(
        M[0] as i64,
        M[2] as i64,
        M[4] as i64,
        M[6] as i64,
        M[8] as i64,
        M[10] as i64,
        M[12] as i64,
        M[14] as i64,
    );
    let mo = _mm512_setr_epi64(
        M[1] as i64,
        M[3] as i64,
        M[5] as i64,
        M[7] as i64,
        M[9] as i64,
        M[11] as i64,
        M[13] as i64,
        M[15] as i64,
    );
    let even = _mm512_mul_epu32(cm, me);
    let odd = _mm512_mul_epu32(_mm512_srli_epi64::<32>(cm), mo);
    let a0 = _mm512_castsi512_si256(even);
    let b0 = _mm512_extracti64x4_epi64::<1>(even);
    let a1 = _mm512_castsi512_si256(odd);
    let b1 = _mm512_extracti64x4_epi64::<1>(odd);
    let t = _mm256_add_epi64(_mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1));
    let v128 = _mm_xor_si128(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
    let x0 = _mm_cvtsi128_si64(v128) as u64;
    let x1 = _mm_extract_epi64::<1>(v128) as u64;
    crate::filtering::scroll::finalize_strip_hash(x0, x1)
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn probe_strip_activity_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> Option<bool> {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and 16 readable pixels.
    unsafe {
        let c = _mm512_loadu_si512(curr.cast());
        let p = _mm512_loadu_si512(prev.cast());
        let diff = _mm512_xor_si512(c, p);
        if avx512_diff_mask::<HAS_ALPHA>(diff) == 0 {
            return None;
        }
        let first = _mm512_broadcastd_epi32(_mm512_castsi512_si128(c));
        let uniform = _mm512_xor_si512(c, first);
        Some(avx512_diff_mask::<HAS_ALPHA>(uniform) != 0)
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn probe_curr_strip_hash_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> (bool, Option<u64>) {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and 16 readable pixels.
    unsafe {
        let c = _mm512_loadu_si512(curr.cast());
        let p = _mm512_loadu_si512(prev.cast());
        let diff = _mm512_xor_si512(c, p);
        if avx512_diff_mask::<HAS_ALPHA>(diff) == 0 {
            return (false, None);
        }
        let first = _mm512_broadcastd_epi32(_mm512_castsi512_si128(c));
        let uniform = _mm512_xor_si512(c, first);
        if avx512_diff_mask::<HAS_ALPHA>(uniform) == 0 {
            return (true, None);
        }
        (true, Some(hash_strip_avx512::<HAS_ALPHA>(c)))
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn hash_prev_strip_non_uniform_impl<const HAS_ALPHA: bool>(
    prev: *const Vec4u8,
) -> Option<u64> {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and 16 readable pixels.
    unsafe {
        let p = _mm512_loadu_si512(prev.cast());
        let first = _mm512_broadcastd_epi32(_mm512_castsi512_si128(p));
        let uniform = _mm512_xor_si512(p, first);
        if avx512_diff_mask::<HAS_ALPHA>(uniform) == 0 {
            return None;
        }
        Some(hash_strip_avx512::<HAS_ALPHA>(p))
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn score_strip_row_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev_src: *const Vec4u8,
    prev_dst: *const Vec4u8,
) -> i32 {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32 as i32);
        let c_raw = _mm512_loadu_si512(curr.cast());
        let ps_raw = _mm512_loadu_si512(prev_src.cast());
        let (cm, psm) = if HAS_ALPHA {
            (c_raw, ps_raw)
        } else {
            (
                _mm512_and_si512(c_raw, rgb_mask),
                _mm512_and_si512(ps_raw, rgb_mask),
            )
        };
        let eq_ps = _mm512_cmpeq_epi32_mask(cm, psm);
        if eq_ps.count_ones() < 12 {
            return -4;
        }
        let p0_raw = _mm512_loadu_si512(prev_dst.cast());
        let p0m = if HAS_ALPHA {
            p0_raw
        } else {
            _mm512_and_si512(p0_raw, rgb_mask)
        };
        let moved = _mm512_mask_cmpneq_epi32_mask(eq_ps, cm, p0m);
        if moved != 0 { 3 } else { 0 }
    }
}

impl RowDiffKernel for Kernel {
    const STREAM_ALIGN: usize = 64;

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        // SAFETY: `Kernel` witnesses AVX-512 support and caller upholds alignment.
        unsafe { splat_row_impl::<STREAM>(dst, pixel) };
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        // SAFETY: `Kernel` witnesses AVX-512 support and caller upholds alignment.
        unsafe { copy_row_stream_impl(src, dst) };
    }

    #[inline(always)]
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller guarantees non-overlapping ranges.
        unsafe { simd_bytes::copy_bytes_stream::<Avx512Bytes>(src, dst, len) };
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { diff_and_update_row_impl::<HAS_ALPHA>(src, shadow) }
    }

    #[inline(always)]
    unsafe fn copy_and_scan_row<const HAS_ALPHA: bool>(
        self,
        src: *const u8,
        dst: *mut u8,
        n_px: usize,
        first_word: u32,
    ) -> (bool, bool) {
        // SAFETY: `Kernel` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds pointer bounds and non-overlapping invariants.
        unsafe {
            simd_bytes::copy_and_scan_row::<Avx512Bytes, HAS_ALPHA>(src, dst, n_px, first_word)
        }
    }

    #[inline(always)]
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool> {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller guarantees 16 readable pixels.
        unsafe { probe_strip_activity_impl::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>) {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller guarantees 16 readable pixels.
        unsafe { probe_curr_strip_hash_impl::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64> {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller guarantees 16 readable pixels.
        unsafe { hash_prev_strip_non_uniform_impl::<HAS_ALPHA>(prev) }
    }

    #[inline(always)]
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32 {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller guarantees 16 readable pixels.
        unsafe { score_strip_row_impl::<HAS_ALPHA>(curr, prev_src, prev_dst) }
    }

    #[inline(always)]
    fn detect_copy_rects_after_tier0<const HAS_ALPHA: bool>(
        self,
        curr: crate::filtering::view::ImagePointer<'_, Vec4u8>,
        prev: &[Vec4u8],
        band_y0: usize,
        band_y1: usize,
        grid: &crate::filtering::scroll::Tier0Grid,
        hints: &crate::filtering::scroll::FrameHints,
        out: &mut Vec<crate::serialization::framing::CopyRect>,
    ) {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI.
        unsafe {
            detect_copy_rects_after_tier0_impl::<HAS_ALPHA>(
                self, curr, prev, band_y0, band_y1, grid, hints, out,
            );
        }
    }

    #[inline(always)]
    fn fence_stream(self) {
        // SAFETY: `_mm_sfence` is baseline SSE (mandatory on all x86_64 CPUs).
        unsafe { _mm_sfence() };
    }

    #[inline(always)]
    unsafe fn diff_and_update_row_band_2d<const HAS_ALPHA: bool>(self, ctx: &ActiveRowBandCtx<'_>) {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller upholds disjoint-row invariants.
        unsafe { diff_and_update_row_band_2d_impl::<HAS_ALPHA>(self, ctx) };
    }

    #[inline(always)]
    unsafe fn finish_active_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        qx_bboxes: &mut [QuadBbox],
        trigger_y: usize,
        full_count: usize,
    ) {
        if let Some(scans) = ctx.slot_scans {
            if tile_hash::has_hw_vaes() {
                // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_vaes()`
                // verified `vaes + avx2 + aes`, and caller upholds disjoint-row
                // shadow invariants.
                unsafe {
                    diff_and_update_active_band_vaes::<HAS_ALPHA>(
                        self, ctx, scans, qx_bboxes, trigger_y, full_count,
                    );
                }
                return;
            }
            if tile_hash::has_hw_aes() {
                // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_aes()`
                // verified AES-NI, and caller upholds disjoint-row shadow invariants.
                unsafe {
                    diff_and_update_active_band_aes::<HAS_ALPHA>(
                        self, ctx, scans, qx_bboxes, trigger_y, full_count,
                    );
                }
                return;
            }
        }
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI and caller upholds disjoint-row invariants.
        unsafe {
            diff_and_update_active_band_fallback::<HAS_ALPHA>(
                self, ctx, qx_bboxes, trigger_y, full_count,
            );
        }
    }

    #[inline(always)]
    unsafe fn screen_and_diff_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        scans: &crate::filtering::tile_cache::SlotScans,
        prev_hashes: &mut [tile_hash::TileHash],
    ) -> bool {
        if tile_hash::has_hw_vaes() {
            // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_vaes()` verified `vaes + avx2 + aes`,
            // and caller upholds disjoint-row shadow and hash-slice invariants.
            return unsafe {
                screen_and_diff_row_band_vaes256::<HAS_ALPHA>(self, ctx, scans, prev_hashes)
            };
        }
        if tile_hash::has_hw_aes() {
            // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_aes()` verified AES-NI,
            // and caller upholds disjoint-row shadow and hash-slice invariants.
            return unsafe {
                screen_and_diff_row_band_aes::<HAS_ALPHA>(self, ctx, scans, prev_hashes)
            };
        }
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI and caller upholds disjoint-row invariants.
        unsafe { screen_and_diff_row_band_fallback::<HAS_ALPHA>(self, ctx, scans, prev_hashes) }
    }
}

impl_finish_active_row_band_aes!(
    "avx512bw,avx512vl,avx512vbmi",
    "avx512bw,avx512vl,avx512vbmi,aes"
);
impl_finish_active_row_band_vaes!("avx512bw,avx512vl,avx512vbmi,vaes,aes");

impl AosKernel for Kernel {
    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA, false>(src, dst_bgr, dst_alpha, [0; 3]) };
    }

    #[inline(always)]
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_sub3_forward_and_costs_impl(cur, dst) }
    }

    #[inline(always)]
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_up_forward_and_costs_all4_impl(cur, prev, dst_up) }
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_sub3_forward_impl(src, dst) };
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_sub3_forward_in_place_impl(buf) };
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_sub3_inverse_impl(src, dst) };
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_up_inverse_impl(src, prev, dst) };
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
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
        // SAFETY: `Kernel` witnesses AVX-512 support and caller upholds alignment.
        unsafe {
            subgreen_bgr3_to_bgra_impl::<STREAM, CONST_ALPHA, false>(
                src_bgr,
                alpha_row,
                const_alpha,
                [0; 3],
                dst,
            )
        };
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
        // SAFETY: `Kernel` witnesses AVX-512 support and caller upholds alignment.
        unsafe {
            row_up_subgreen_bgr3_to_bgra_impl::<STREAM, CONST_ALPHA, WRITE_DEC>(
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
        let tw = dst.len();
        assert_eq!(src.len(), tw);
        assert!(CONST_ALPHA || alpha_row.len() == tw);
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds 64-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            merge_bgrx_alpha_row_ptr::<STREAM, CONST_ALPHA>(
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // both `src` and `dst` derive from the single mutable pointer `ptr`,
        // and `merge_bgrx_alpha_row_ptr` loads each vector before storing back.
        unsafe {
            merge_bgrx_alpha_row_ptr::<false, CONST_ALPHA>(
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
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { is_constant_plane_impl(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_sub1_forward_impl(src, dst) };
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_up_forward_impl(cur, prev, dst) };
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { row_sub1_inverse_impl(src, dst) };
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn validate_palette_indices_impl(n_colors: usize, packed: &[u8]) -> bool {
    // SAFETY: This function requires `avx512bw,avx512vl,avx512vbmi`.
    unsafe { simd_bytes::validate_palette_indices::<Avx512Bytes>(n_colors, packed) }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn pack_palette_indices_impl(indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    }
    if n_colors <= 2 {
        let (in_chunks, in_rem) = indices.as_chunks::<64>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 8);
        let ones = _mm512_set1_epi8(1);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<8>().0) {
            let v: __m512i = bytemuck::cast(*src_chunk);
            let mask = _mm512_test_epi8_mask(v, ones);
            *dst_chunk = mask.to_le_bytes();
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 2, out_rem);
        }
    } else if n_colors <= 4 {
        let (in_chunks, in_rem) = indices.as_chunks::<64>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 16);
        let mask3 = _mm512_set1_epi8(3);
        let mul1 = _mm512_set1_epi16(0x0401);
        let mul2 = _mm512_set1_epi32(0x0010_0001);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<16>().0) {
            let v = _mm512_and_si512(bytemuck::cast(*src_chunk), mask3);
            let t1 = _mm512_maddubs_epi16(v, mul1);
            let t2 = _mm512_madd_epi16(t1, mul2);
            *dst_chunk = bytemuck::cast(_mm512_cvtepi32_epi8(t2));
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 4, out_rem);
        }
    } else if n_colors <= 16 {
        let (in_chunks, in_rem) = indices.as_chunks::<64>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 32);
        let mask_0f = _mm512_set1_epi8(0x0F);
        let mul16 = _mm512_set1_epi16(0x1001);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<32>().0) {
            let v = _mm512_and_si512(bytemuck::cast(*src_chunk), mask_0f);
            let t = _mm512_maddubs_epi16(v, mul16);
            *dst_chunk = bytemuck::cast(_mm512_cvtepi16_epi8(t));
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 16, out_rem);
        }
    } else {
        packed[..n].copy_from_slice(indices);
    }
    out_len
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn decode_palette_1bpp_row_impl<const STREAM: bool>(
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
    debug_assert!(
        !STREAM
            || ((dst.as_mut_ptr() as usize).is_multiple_of(64)
                && tw.is_multiple_of(16)
                && (idx_pos & 7) == 0)
    );
    let head = if STREAM {
        0
    } else {
        let h = ((8 - (idx_pos & 7)) & 7).min(tw);
        if h != 0 {
            decode_palette_1bpp_scalar(c0, c1, packed, idx_pos, &mut dst[..h]);
        }
        h
    };
    let mut x = head;
    let mut pos = idx_pos + head;
    if x + 16 <= tw {
        debug_assert_eq!(pos & 7, 0);
        let mut bi = pos >> 3;
        let end = if STREAM { tw } else { x + ((tw - x) / 16) * 16 };
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 64-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            let vc0 = _mm512_set1_epi32(u32::from_le_bytes([c0.0, c0.1, c0.2, c0.3]) as i32);
            let vc1 = _mm512_set1_epi32(u32::from_le_bytes([c1.0, c1.1, c1.2, c1.3]) as i32);
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end {
                let mask = u16::from_le(src.add(bi).cast::<u16>().read_unaligned());
                let px = _mm512_mask_blend_epi32(mask, vc0, vc1);
                let p = out.add(x).cast::<__m512i>();
                if STREAM {
                    _mm512_stream_si512(p, px);
                } else {
                    _mm512_storeu_si512(p.cast(), px);
                }
                x += 16;
                bi += 2;
            }
        }
        pos = bi << 3;
    }
    if !STREAM && x < tw {
        decode_palette_1bpp_scalar(c0, c1, packed, pos, &mut dst[x..]);
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn decode_palette_2bpp_row_impl<const STREAM: bool>(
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
    debug_assert!(
        !STREAM
            || ((dst.as_mut_ptr() as usize).is_multiple_of(64)
                && tw.is_multiple_of(16)
                && (idx_pos & 3) == 0)
    );
    let head = if STREAM {
        0
    } else {
        let h = ((4 - (idx_pos & 3)) & 3).min(tw);
        if h != 0 {
            decode_palette_2bpp_scalar(lut, packed, idx_pos, &mut dst[..h]);
        }
        h
    };
    let mut x = head;
    let mut pos = idx_pos + head;
    if x + 16 <= tw {
        debug_assert_eq!(pos & 3, 0);
        let mut bi = pos >> 2;
        let end = if STREAM { tw } else { x + ((tw - x) / 16) * 16 };
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 64-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            // Replicating `[c0, c1, c2, c3]` 4x across all 16 lanes makes
            // `vpermd` (`idx[3:0]`) wrap modulo 4 with zero `vpand` mask.
            let lut_512 = _mm512_broadcast_i32x4(_mm_loadu_si128(lut.as_ptr().cast()));
            let shifts = _mm512_loadu_si512(SHIFTS_2BPP_512.as_ptr().cast());
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end {
                let w = u32::from_le(src.add(bi).cast::<u32>().read_unaligned());
                let idx = _mm512_srlv_epi32(_mm512_set1_epi32(w as i32), shifts);
                let px = _mm512_permutexvar_epi32(idx, lut_512);
                let p = out.add(x).cast::<__m512i>();
                if STREAM {
                    _mm512_stream_si512(p, px);
                } else {
                    _mm512_storeu_si512(p.cast(), px);
                }
                x += 16;
                bi += 4;
            }
        }
        pos = bi << 2;
    }
    if !STREAM && x < tw {
        decode_palette_2bpp_scalar(lut, packed, pos, &mut dst[x..]);
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn decode_palette_4bpp_row_impl<const STREAM: bool>(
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
    debug_assert!(
        !STREAM
            || ((dst.as_mut_ptr() as usize).is_multiple_of(64)
                && tw.is_multiple_of(16)
                && (idx_pos & 1) == 0)
    );
    let head = if STREAM {
        0
    } else {
        let h = (idx_pos & 1).min(tw);
        if h != 0 {
            decode_palette_4bpp_scalar(&lut.colors, packed, idx_pos, &mut dst[..h]);
        }
        h
    };
    let mut x = head;
    let mut pos = idx_pos + head;
    if x + 16 <= tw {
        debug_assert_eq!(pos & 1, 0);
        let mut bi = pos >> 1;
        let end = if STREAM { tw } else { x + ((tw - x) / 16) * 16 };
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 64-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            let lut_512 = _mm512_loadu_si512(lut.colors.as_ptr().cast());
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end {
                // `vpermd` uses only bits `[3:0]` of each 32-bit index lane,
                // so `raw64` and `raw64 >> 4` need no `0x0F` masking.
                let raw64 = _mm_loadl_epi64(src.add(bi).cast());
                let hi = _mm_srli_epi16::<4>(raw64);
                let idx16 = _mm_unpacklo_epi8(raw64, hi);
                let idx32 = _mm512_cvtepu8_epi32(idx16);
                let px = _mm512_permutexvar_epi32(idx32, lut_512);
                let p = out.add(x).cast::<__m512i>();
                if STREAM {
                    _mm512_stream_si512(p, px);
                } else {
                    _mm512_storeu_si512(p.cast(), px);
                }
                x += 16;
                bi += 8;
            }
        }
        pos = bi << 1;
    }
    if !STREAM && x < tw {
        decode_palette_4bpp_scalar(&lut.colors, packed, pos, &mut dst[x..]);
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn scan_bimodal_row_impl(row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
    debug_assert!(tw >= 2);
    if tw < 17 {
        // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
        return unsafe { scan_bimodal_row_scalar(row_ptr, tw) };
    }
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and `row_ptr` valid for
    // `tw >= 17` pixels; every 16-pixel (`64 B`) load at `x - 1` and `x`
    // (`1 <= x <= tw - 16`) stays strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm512_set1_epi32(0x00FF_FFFF);
        let v_smooth = _mm512_set1_epi8(BIMODAL_SMOOTH_MAX_DELTA.cast_signed());
        let v_sharp_m1 = _mm512_set1_epi8((BIMODAL_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm512_setzero_si512();

        let mut smooth = 0usize;
        let mut sharp = 0usize;
        let mut runs = 0usize;
        let mut prev_sharp = 0u16;
        let mut x = 1usize;

        while x + 16 <= tw {
            let a = _mm512_loadu_si512(row_ptr.add(x - 1).cast::<__m512i>());
            let b = _mm512_loadu_si512(row_ptr.add(x).cast::<__m512i>());
            let diff = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b)),
                mask_rgb,
            );
            let sm = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_smooth), zero);
            let sh = _mm512_cmpneq_epi32_mask(_mm512_subs_epu8(diff, v_sharp_m1), zero);
            smooth += sm.count_ones() as usize;
            sharp += sh.count_ones() as usize;
            runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
            prev_sharp = sh >> 15;
            x += 16;
        }

        if x < tw {
            let shift = 16 - (tw - x);
            let a = _mm512_loadu_si512(row_ptr.add(tw - 17).cast::<__m512i>());
            let b = _mm512_loadu_si512(row_ptr.add(tw - 16).cast::<__m512i>());
            let diff = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b)),
                mask_rgb,
            );
            let sm = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_smooth), zero) >> shift;
            let sh = _mm512_cmpneq_epi32_mask(_mm512_subs_epu8(diff, v_sharp_m1), zero) >> shift;
            smooth += sm.count_ones() as usize;
            sharp += sh.count_ones() as usize;
            runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
        }

        (smooth, sharp, runs)
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn decode_palette_8bpp_row_impl<const STREAM: bool>(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(packed_row.len(), tw);
    debug_assert!(
        !STREAM || ((dst.as_mut_ptr() as usize).is_multiple_of(64) && tw.is_multiple_of(16))
    );
    let lim = if STREAM { tw } else { (tw / 16) * 16 };
    // SAFETY: `packed_row.len() == tw` was asserted above, and caller guarantees
    // 64-byte alignment on `dst` when `STREAM` is `true`.
    unsafe {
        let src = packed_row.as_ptr();
        let out = dst.as_mut_ptr();
        let mut x = 0usize;
        while x < lim {
            let w0 = u32::from_le(src.add(x).cast::<u32>().read_unaligned());
            let w1 = u32::from_le(src.add(x + 4).cast::<u32>().read_unaligned());
            let w2 = u32::from_le(src.add(x + 8).cast::<u32>().read_unaligned());
            let w3 = u32::from_le(src.add(x + 12).cast::<u32>().read_unaligned());
            let v0 = _mm256_setr_epi32(
                lut[(w0 & 0xFF) as usize] as i32,
                lut[((w0 >> 8) & 0xFF) as usize] as i32,
                lut[((w0 >> 16) & 0xFF) as usize] as i32,
                lut[(w0 >> 24) as usize] as i32,
                lut[(w1 & 0xFF) as usize] as i32,
                lut[((w1 >> 8) & 0xFF) as usize] as i32,
                lut[((w1 >> 16) & 0xFF) as usize] as i32,
                lut[(w1 >> 24) as usize] as i32,
            );
            let v1 = _mm256_setr_epi32(
                lut[(w2 & 0xFF) as usize] as i32,
                lut[((w2 >> 8) & 0xFF) as usize] as i32,
                lut[((w2 >> 16) & 0xFF) as usize] as i32,
                lut[(w2 >> 24) as usize] as i32,
                lut[(w3 & 0xFF) as usize] as i32,
                lut[((w3 >> 8) & 0xFF) as usize] as i32,
                lut[((w3 >> 16) & 0xFF) as usize] as i32,
                lut[(w3 >> 24) as usize] as i32,
            );
            if STREAM {
                let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(v0), v1);
                _mm512_stream_si512(out.add(x).cast::<__m512i>(), v);
            } else {
                let p = out.add(x).cast::<__m256i>();
                _mm256_storeu_si256(p, v0);
                _mm256_storeu_si256(p.add(1), v1);
            }
            x += 16;
        }
    }
    if !STREAM && lim < tw {
        decode_palette_8bpp_scalar(lut, &packed_row[lim..], &mut dst[lim..]);
    }
}

impl PaletteKernel for Kernel {
    #[inline(always)]
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { validate_palette_indices_impl(n_colors, packed) }
    }

    #[inline(always)]
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds `packed` and `STREAM` alignment invariants.
        unsafe { decode_palette_1bpp_row_impl::<STREAM>(c0, c1, packed, idx_pos, dst) }
    }

    #[inline(always)]
    unsafe fn decode_palette_2bpp_row<const STREAM: bool>(
        self,
        lut: &[Vec4u8; 4],
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds `packed` and `STREAM` alignment invariants.
        unsafe { decode_palette_2bpp_row_impl::<STREAM>(lut, packed, idx_pos, dst) }
    }

    #[inline(always)]
    unsafe fn decode_palette_4bpp_row<const STREAM: bool>(
        self,
        lut: &PaletteLut4,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds `packed` and `STREAM` alignment invariants.
        unsafe { decode_palette_4bpp_row_impl::<STREAM>(lut, packed, idx_pos, dst) }
    }

    #[inline(always)]
    unsafe fn decode_palette_8bpp_row<const STREAM: bool>(
        self,
        lut: &[u32; MAX_PALETTE_COLORS],
        packed_row: &[u8],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds `packed_row` and `STREAM` alignment invariants.
        unsafe { decode_palette_8bpp_row_impl::<STREAM>(lut, packed_row, dst) }
    }

    #[inline(always)]
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller guarantees `row_ptr` is valid for `tw >= 2`.
        unsafe { scan_bimodal_row_impl(row_ptr, tw) }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn scan_sel_s8_row_pair_impl(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> SelS8RowCounts {
    if tw < 17 {
        // SAFETY: Caller guarantees `r0` and `r1` are valid for `tw >= 2` reads.
        return unsafe { scan_sel_s8_row_pair_scalar(r0, r1, tw) };
    }
    // SAFETY: Caller guarantees AVX-512BW+VL+VBMI and `r0`/`r1` valid for
    // `tw >= 17` pixels; every 16-pixel (`64 B`) load stays strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm512_set1_epi32(0x00FF_FFFF);
        let v_s8 = _mm512_set1_epi8(SEL_S8_SMALL_MAX_DELTA.cast_signed());
        let v_sh24_m1 = _mm512_set1_epi8((SEL_S8_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm512_setzero_si512();
        let neg1 = _mm512_set1_epi32(-1);

        let mut h_zero_acc = zero;
        let mut h_le8_acc = zero;
        let mut h_lt24_acc = zero;
        let mut x = 1usize;
        while x + 16 <= tw {
            let a = _mm512_loadu_si512(r0.add(x - 1).cast::<__m512i>());
            let b = _mm512_loadu_si512(r0.add(x).cast::<__m512i>());
            let diff = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b)),
                mask_rgb,
            );
            let m_z = _mm512_cmpeq_epi32_mask(diff, zero);
            let m_le8 = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_s8), zero);
            let m_lt24 = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_sh24_m1), zero);
            h_zero_acc = _mm512_mask_sub_epi32(h_zero_acc, m_z, h_zero_acc, neg1);
            h_le8_acc = _mm512_mask_sub_epi32(h_le8_acc, m_le8, h_le8_acc, neg1);
            h_lt24_acc = _mm512_mask_sub_epi32(h_lt24_acc, m_lt24, h_lt24_acc, neg1);
            x += 16;
        }
        let mut h_zero = _mm512_reduce_add_epi32(h_zero_acc).cast_unsigned() as usize;
        let mut h_le8 = _mm512_reduce_add_epi32(h_le8_acc).cast_unsigned() as usize;
        let mut h_lt24 = _mm512_reduce_add_epi32(h_lt24_acc).cast_unsigned() as usize;
        if x < tw {
            let shift = 16 - (tw - x);
            let a = _mm512_loadu_si512(r0.add(tw - 17).cast::<__m512i>());
            let b = _mm512_loadu_si512(r0.add(tw - 16).cast::<__m512i>());
            let diff = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b)),
                mask_rgb,
            );
            h_zero += (_mm512_cmpeq_epi32_mask(diff, zero) >> shift).count_ones() as usize;
            h_le8 += (_mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_s8), zero) >> shift)
                .count_ones() as usize;
            h_lt24 += (_mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_sh24_m1), zero) >> shift)
                .count_ones() as usize;
        }

        let mut v_zero_acc = zero;
        let mut v_le8_acc = zero;
        let mut vx = 0usize;
        while vx + 16 <= tw {
            let a = _mm512_loadu_si512(r0.add(vx).cast::<__m512i>());
            let b = _mm512_loadu_si512(r1.add(vx).cast::<__m512i>());
            let diff = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b)),
                mask_rgb,
            );
            let m_z = _mm512_cmpeq_epi32_mask(diff, zero);
            let m_le8 = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_s8), zero);
            v_zero_acc = _mm512_mask_sub_epi32(v_zero_acc, m_z, v_zero_acc, neg1);
            v_le8_acc = _mm512_mask_sub_epi32(v_le8_acc, m_le8, v_le8_acc, neg1);
            vx += 16;
        }
        let mut v_zero = _mm512_reduce_add_epi32(v_zero_acc).cast_unsigned() as usize;
        let mut v_le8 = _mm512_reduce_add_epi32(v_le8_acc).cast_unsigned() as usize;
        if vx < tw {
            let shift = 16 - (tw - vx);
            let a = _mm512_loadu_si512(r0.add(tw - 16).cast::<__m512i>());
            let b = _mm512_loadu_si512(r1.add(tw - 16).cast::<__m512i>());
            let diff = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b)),
                mask_rgb,
            );
            v_zero += (_mm512_cmpeq_epi32_mask(diff, zero) >> shift).count_ones() as usize;
            v_le8 += (_mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_s8), zero) >> shift)
                .count_ones() as usize;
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

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn rows_eq_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
    let mut x = 0usize;
    // SAFETY: Caller guarantees AVX-512BW+VL+VBMI and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm512_set1_epi32(0x00FF_FFFF);
        while x + 16 <= tw {
            let va = _mm512_loadu_si512(a.add(x).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.add(x).cast::<__m512i>());
            if _mm512_test_epi32_mask(_mm512_xor_si512(va, vb), mask_rgb) != 0 {
                return false;
            }
            x += 16;
        }
        if x < tw {
            let k = (1u16 << (tw - x)) - 1;
            let va = _mm512_maskz_loadu_epi32(k, a.add(x).cast::<i32>());
            let vb = _mm512_maskz_loadu_epi32(k, b.add(x).cast::<i32>());
            if _mm512_test_epi32_mask(_mm512_xor_si512(va, vb), mask_rgb) != 0 {
                return false;
            }
        }
    }
    true
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn transpose8x8_u32_avx512(r: &mut [__m256i; 8]) {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    let s0 = _mm256_unpacklo_epi64(t0, t2);
    let s1 = _mm256_unpackhi_epi64(t0, t2);
    let s2 = _mm256_unpacklo_epi64(t1, t3);
    let s3 = _mm256_unpackhi_epi64(t1, t3);
    let s4 = _mm256_unpacklo_epi64(t4, t6);
    let s5 = _mm256_unpackhi_epi64(t4, t6);
    let s6 = _mm256_unpacklo_epi64(t5, t7);
    let s7 = _mm256_unpackhi_epi64(t5, t7);

    r[0] = _mm256_permute2x128_si256::<0x20>(s0, s4);
    r[1] = _mm256_permute2x128_si256::<0x20>(s1, s5);
    r[2] = _mm256_permute2x128_si256::<0x20>(s2, s6);
    r[3] = _mm256_permute2x128_si256::<0x20>(s3, s7);
    r[4] = _mm256_permute2x128_si256::<0x31>(s0, s4);
    r[5] = _mm256_permute2x128_si256::<0x31>(s1, s5);
    r[6] = _mm256_permute2x128_si256::<0x31>(s2, s6);
    r[7] = _mm256_permute2x128_si256::<0x31>(s3, s7);
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn store_sg_bgr3_sub_8px_avx512(
    v: __m256i,
    dst: *mut u8,
    shuf_g: __m256i,
    shuf_pack: __m256i,
    sub_sg: __m256i,
) {
    let g = _mm256_shuffle_epi8(v, shuf_g);
    let sg = _mm256_sub_epi8(_mm256_sub_epi8(v, g), sub_sg);
    let pk = _mm256_shuffle_epi8(sg, shuf_pack);
    // SAFETY: Caller guarantees `dst` has at least 28 writable bytes.
    unsafe {
        _mm_storeu_si128(dst.cast::<__m128i>(), _mm256_castsi256_si128(pk));
        _mm_storeu_si128(
            dst.add(12).cast::<__m128i>(),
            _mm256_extracti128_si256::<1>(pk),
        );
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn load_sg_bgr3_add_8px_avx512(
    src: *const u8,
    shuf_unpk: __m256i,
    shuf_g: __m256i,
    amask: __m256i,
    add_sg: __m256i,
) -> __m256i {
    // SAFETY: Caller guarantees `src` has at least 28 readable bytes.
    let (lo, hi) = unsafe {
        (
            _mm_loadu_si128(src.cast::<__m128i>()),
            _mm_loadu_si128(src.add(12).cast::<__m128i>()),
        )
    };
    let u = _mm256_add_epi8(
        _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf_unpk),
        add_sg,
    );
    let g = _mm256_shuffle_epi8(u, shuf_g);
    _mm256_or_si256(_mm256_add_epi8(u, g), amask)
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[cold]
#[inline(never)]
unsafe fn load_sg_bgr3_add_tail_avx512(
    src: &[u8],
    off: usize,
    rem_b: usize,
    shuf_unpk: __m256i,
    shuf_g: __m256i,
    amask: __m256i,
    add_sg: __m256i,
) -> __m256i {
    let mut tail = [0u8; 28];
    tail[..rem_b].copy_from_slice(&src[off..off + rem_b]);
    // SAFETY: `tail` has 28 initialized readable bytes and AVX-512BW+VL+VBMI is enabled.
    unsafe { load_sg_bgr3_add_8px_avx512(tail.as_ptr(), shuf_unpk, shuf_g, amask, add_sg) }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn copy_col_bytes_avx512(src: *const u8, dst: *mut u8, len: usize) {
    // Loop-free overlapping stores keep LLVM's loop-idiom pass from turning
    // short (`3..=144` B) column copies into `vzeroupper` + `memcpy` calls.
    // SAFETY: Caller guarantees `src` is readable and `dst` is writable for `len <= 144` bytes.
    unsafe {
        if len >= 32 {
            _mm256_storeu_si256(
                dst.cast::<__m256i>(),
                _mm256_loadu_si256(src.cast::<__m256i>()),
            );
            if len > 64 {
                _mm256_storeu_si256(
                    dst.add(32).cast::<__m256i>(),
                    _mm256_loadu_si256(src.add(32).cast::<__m256i>()),
                );
                if len > 96 {
                    _mm256_storeu_si256(
                        dst.add(64).cast::<__m256i>(),
                        _mm256_loadu_si256(src.add(64).cast::<__m256i>()),
                    );
                    if len > 128 {
                        _mm256_storeu_si256(
                            dst.add(96).cast::<__m256i>(),
                            _mm256_loadu_si256(src.add(96).cast::<__m256i>()),
                        );
                    }
                }
            }
            if len > 32 {
                let tail = len - 32;
                _mm256_storeu_si256(
                    dst.add(tail).cast::<__m256i>(),
                    _mm256_loadu_si256(src.add(tail).cast::<__m256i>()),
                );
            }
            return;
        }
        if len >= 16 {
            _mm_storeu_si128(
                dst.cast::<__m128i>(),
                _mm_loadu_si128(src.cast::<__m128i>()),
            );
            let tail = len - 16;
            _mm_storeu_si128(
                dst.add(tail).cast::<__m128i>(),
                _mm_loadu_si128(src.add(tail).cast::<__m128i>()),
            );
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

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn zero_pad_col_avx512(col_ptr: *mut u8, start: usize, col_b: usize, zero: __m256i) {
    // SAFETY: Caller guarantees `col_ptr` is writable for 176 bytes and `start < col_b <= 144`.
    unsafe {
        _mm256_storeu_si256(col_ptr.add(start).cast::<__m256i>(), zero);
        if start + 32 < col_b {
            _mm256_storeu_si256(col_ptr.add(start + 32).cast::<__m256i>(), zero);
            if start + 64 < col_b {
                _mm256_storeu_si256(col_ptr.add(start + 64).cast::<__m256i>(), zero);
                if start + 96 < col_b {
                    _mm256_storeu_si256(col_ptr.add(start + 96).cast::<__m256i>(), zero);
                    if start + 128 < col_b {
                        _mm256_storeu_si256(col_ptr.add(start + 128).cast::<__m256i>(), zero);
                    }
                }
            }
        }
    }
}

#[repr(align(32))]
struct ColBuf8 {
    _data: [[u8; 176]; 8],
}

#[repr(align(32))]
struct ColBgra8 {
    _data: [[u32; 48]; 8],
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_first_diff_x_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
    let mut x = 0usize;
    // SAFETY: Caller guarantees AVX-512BW+VL+VBMI and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm512_set1_epi32(0x00FF_FFFF);
        while x + 16 <= tw {
            let va = _mm512_loadu_si512(a.add(x).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.add(x).cast::<__m512i>());
            let neq = _mm512_test_epi32_mask(_mm512_xor_si512(va, vb), mask_rgb);
            if neq != 0 {
                return (x + neq.trailing_zeros() as usize) as u16;
            }
            x += 16;
        }
        if x < tw {
            let k = (1u16 << (tw - x)) - 1;
            let va = _mm512_maskz_loadu_epi32(k, a.add(x).cast::<i32>());
            let vb = _mm512_maskz_loadu_epi32(k, b.add(x).cast::<i32>());
            let neq = _mm512_test_epi32_mask(_mm512_xor_si512(va, vb), mask_rgb);
            if neq != 0 {
                return (x + neq.trailing_zeros() as usize) as u16;
            }
        }
    }
    tw as u16
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_last_diff_end_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
    let mut x = tw;
    // SAFETY: Caller guarantees AVX-512BW+VL+VBMI and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm512_set1_epi32(0x00FF_FFFF);
        while x >= 16 {
            x -= 16;
            let va = _mm512_loadu_si512(a.add(x).cast::<__m512i>());
            let vb = _mm512_loadu_si512(b.add(x).cast::<__m512i>());
            let neq = _mm512_test_epi32_mask(_mm512_xor_si512(va, vb), mask_rgb);
            if neq != 0 {
                return (x + (16 - neq.leading_zeros() as usize)) as u16;
            }
        }
        if x > 0 {
            let k = (1u16 << x) - 1;
            let va = _mm512_maskz_loadu_epi32(k, a.cast::<i32>());
            let vb = _mm512_maskz_loadu_epi32(k, b.cast::<i32>());
            let neq = _mm512_test_epi32_mask(_mm512_xor_si512(va, vb), mask_rgb);
            if neq != 0 {
                return (16 - neq.leading_zeros() as usize) as u16;
            }
        }
    }
    0
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn build_side_rep_words_impl<const IS_LEFT: bool>(
    bounds: &[u16; TILE_H],
    bh: usize,
    sx: u16,
) -> [u64; 4] {
    assert!(bh <= TILE_H);
    let mut words = [0u64; 4];
    let n_words = bh.div_ceil(64);
    let vsx = _mm512_set1_epi16(sx.cast_signed());
    let base = bounds.as_ptr();
    // SAFETY: `bounds` has `TILE_H = 256` initialized `u16`s, so every
    // 32-element (`64 B`) load at `w_idx * 64 + {0, 32}` (`w_idx < 4`) is
    // strictly in bounds.
    unsafe {
        for (w_idx, slot) in words.iter_mut().enumerate().take(n_words) {
            let p = base.add(w_idx * 64);
            let v0 = _mm512_loadu_si512(p.cast::<__m512i>());
            let v1 = _mm512_loadu_si512(p.add(32).cast::<__m512i>());
            let (lo32, hi32) = if IS_LEFT {
                (
                    _mm512_cmpge_epu16_mask(v0, vsx),
                    _mm512_cmpge_epu16_mask(v1, vsx),
                )
            } else {
                (
                    _mm512_cmple_epu16_mask(v0, vsx),
                    _mm512_cmple_epu16_mask(v1, vsx),
                )
            };
            *slot = (u64::from(lo32) | (u64::from(hi32) << 32)) & valid_row_mask(w_idx, bh);
        }
    }
    words
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn pad_col_3b_avx512(col_ptr: *mut u8, bh: usize, pad_h: usize, pad_u32: u32) {
    // SAFETY: Caller guarantees `col_ptr` is writable for 176 bytes and `bh < pad_h <= 48`.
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

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn encode_sc_band_subtmpl_impl<const SUB_BG: bool>(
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

    // SAFETY: Caller guarantees AVX-512BW+VL+VBMI, `1 <= bh <= pad_h <= 48`,
    // `src_base` valid for `bh` rows of `tw` pixels at `stride_px`, `tmpl_row`
    // (when `Some`) valid for `tw` reads, `mask_out.len() == tw.div_ceil(8)`,
    // and `dst.len() >= tw * pad_h * 3`.
    unsafe {
        let am = _mm256_set1_epi32(0xFF00_0000u32.cast_signed());
        let zero = _mm256_setzero_si256();
        let shuf_g = _mm256_setr_epi8(
            1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1,
            9, -1, 9, -1, 13, -1, 13, -1,
        );
        let shuf_pack = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12,
            13, 14, -1, -1, -1, -1,
        );
        let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
        let vsolid = _mm256_set1_epi32(solid_bgrx.cast_signed());
        let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
        let vdict_sg = _mm256_set1_epi32(
            u32::from_le_bytes([dict_sg[0], dict_sg[1], dict_sg[2], 0]).cast_signed(),
        );
        let mut col8 = MaybeUninit::<ColBuf8>::uninit();
        let col8_base = col8.as_mut_ptr().cast::<u8>();
        let dst_ptr = dst.as_mut_ptr();

        while xb + 8 <= tw {
            let vref = match tmpl_row {
                Some(tp) => _mm256_loadu_si256(tp.add(xb).cast::<__m256i>()),
                None => vsolid,
            };
            let mut acc = zero;
            for k in 0..bh {
                let v = _mm256_loadu_si256(src_base.add(k * stride_px + xb).cast::<__m256i>());
                acc = _mm256_or_si256(acc, _mm256_xor_si256(v, vref));
            }
            let acc_rgb = _mm256_andnot_si256(am, acc);
            let blank_m =
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(acc_rgb, zero)))
                    .cast_unsigned();
            mask_out[xb >> 3] = blank_m as u8;
            let act_m = (!blank_m) & 0xFF;
            if act_m == 0 {
                xb += 8;
                continue;
            }

            let mut sgt = [0u32; 8];
            if !SUB_BG {
                let vref_sg = _mm256_sub_epi8(vref, _mm256_shuffle_epi8(vref, shuf_g));
                _mm256_storeu_si256(sgt.as_mut_ptr().cast::<__m256i>(), vref_sg);
            } else if pad_h > bh {
                let vref_sg = _mm256_sub_epi8(vref, _mm256_shuffle_epi8(vref, shuf_g));
                let vpad_sg = _mm256_sub_epi8(vref_sg, vdict_sg);
                _mm256_storeu_si256(sgt.as_mut_ptr().cast::<__m256i>(), vpad_sg);
            }

            let mut y = 0usize;
            while y < bh {
                let mut r = [zero; 8];
                let yp = src_base.add(y * stride_px + xb);
                let lim = (bh - y).min(8);
                for (k, slot) in r.iter_mut().enumerate().take(lim) {
                    *slot = _mm256_loadu_si256(yp.add(k * stride_px).cast::<__m256i>());
                }
                transpose8x8_u32_avx512(&mut r);
                let mut m = act_m;
                let yoff = y * 3;
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let vs = if SUB_BG {
                        vdict_sg
                    } else {
                        _mm256_set1_epi32((sgt[c] & 0x00FF_FFFF).cast_signed())
                    };
                    store_sg_bgr3_sub_8px_avx512(
                        r[c],
                        col8_base.add(c * 176 + yoff),
                        shuf_g,
                        shuf_pack,
                        vs,
                    );
                }
                y += 8;
            }

            let mut m = act_m;
            let pad_start = bh * 3;
            while m != 0 {
                let c = m.trailing_zeros() as usize;
                m &= m - 1;
                let col_ptr = col8_base.add(c * 176);
                if pad_h > bh {
                    if SUB_BG && (sgt[c] & 0x00FF_FFFF) != 0 {
                        pad_col_3b_avx512(col_ptr, bh, pad_h, sgt[c]);
                    } else {
                        zero_pad_col_avx512(col_ptr, pad_start, col_b, zero);
                    }
                }
                copy_col_bytes_avx512(col_ptr, dst_ptr.add(out_pos), col_b);
                out_pos += col_b;
            }
            xb += 8;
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

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_sc_band_subtmpl_impl<const SUB_BG: bool>(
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

    // SAFETY: Caller guarantees AVX-512BW+VL+VBMI, `1 <= bh <= pad_h <= 48`,
    // validated `mask_in`, `src.len() >= active_cols * col_b`, `dst_base` valid
    // for exclusive writes, and `tmpl_row` (when `Some`) disjoint from `dst_base`.
    unsafe {
        let shuf_unpk = _mm256_setr_epi8(
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7,
            8, -1, 9, 10, 11, -1,
        );
        let shuf_g = _mm256_setr_epi8(
            1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1,
            9, -1, 9, -1, 13, -1, 13, -1,
        );
        let am = _mm256_set1_epi32(0xFF00_0000u32.cast_signed());
        let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
        let vsolid = _mm256_set1_epi32(solid_bgrx.cast_signed());
        let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
        let vdict_sg = _mm256_set1_epi32(
            u32::from_le_bytes([dict_sg[0], dict_sg[1], dict_sg[2], 0]).cast_signed(),
        );
        let mut col_bgra = MaybeUninit::<ColBgra8>::uninit();
        let col_bgra_base = col_bgra.as_mut_ptr().cast::<u32>();

        while xb + 8 <= tw {
            let blank_m = u32::from(mask_in[xb >> 3]);
            let act_m = (!blank_m) & 0xFF;
            let vref = match tmpl_row {
                Some(tp) => _mm256_or_si256(_mm256_loadu_si256(tp.add(xb).cast::<__m256i>()), am),
                None => vsolid,
            };
            if act_m == 0 {
                for k in 0..bh {
                    _mm256_storeu_si256(dst_base.add(k * stride_px + xb).cast::<__m256i>(), vref);
                }
                xb += 8;
                continue;
            }

            let mut ref8 = [0u32; 8];
            let mut sgt = [0u32; 8];
            _mm256_storeu_si256(ref8.as_mut_ptr().cast::<__m256i>(), vref);
            if !SUB_BG {
                let vref_sg = _mm256_sub_epi8(vref, _mm256_shuffle_epi8(vref, shuf_g));
                _mm256_storeu_si256(sgt.as_mut_ptr().cast::<__m256i>(), vref_sg);
            }

            for c in 0..8 {
                let col_ptr = col_bgra_base.add(c * 48);
                if ((act_m >> c) & 1) != 0 {
                    let vs = if SUB_BG {
                        vdict_sg
                    } else {
                        _mm256_set1_epi32((sgt[c] & 0x00FF_FFFF).cast_signed())
                    };
                    let mut y = 0usize;
                    while y < bh {
                        let off = in_pos + y * 3;
                        let px8 = if off + 28 <= src.len() {
                            load_sg_bgr3_add_8px_avx512(
                                src.as_ptr().add(off),
                                shuf_unpk,
                                shuf_g,
                                am,
                                vs,
                            )
                        } else {
                            load_sg_bgr3_add_tail_avx512(
                                src,
                                off,
                                (bh - y).min(8) * 3,
                                shuf_unpk,
                                shuf_g,
                                am,
                                vs,
                            )
                        };
                        _mm256_storeu_si256(col_ptr.add(y).cast::<__m256i>(), px8);
                        y += 8;
                    }
                    in_pos += col_b;
                } else {
                    let vr = _mm256_set1_epi32(ref8[c].cast_signed());
                    let mut y = 0usize;
                    while y < bh {
                        _mm256_storeu_si256(col_ptr.add(y).cast::<__m256i>(), vr);
                        y += 8;
                    }
                }
            }

            let mut y = 0usize;
            while y < bh {
                let mut r = [_mm256_setzero_si256(); 8];
                for (c, slot) in r.iter_mut().enumerate() {
                    *slot = _mm256_loadu_si256(col_bgra_base.add(c * 48 + y).cast::<__m256i>());
                }
                transpose8x8_u32_avx512(&mut r);
                let lim = (bh - y).min(8);
                for (k, &row_v) in r.iter().take(lim).enumerate() {
                    _mm256_storeu_si256(
                        dst_base.add((y + k) * stride_px + xb).cast::<__m256i>(),
                        row_v,
                    );
                }
                y += 8;
            }
            xb += 8;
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

impl BandRepRowKernel for Kernel {
    #[inline(always)]
    unsafe fn scan_sel_s8_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> SelS8RowCounts {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller guarantees `r0`/`r1` valid for `tw >= 2`.
        unsafe { scan_sel_s8_row_pair_impl(r0, r1, tw) }
    }

    #[inline(always)]
    unsafe fn rows_eq_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { rows_eq_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_first_diff_x_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { row_first_diff_x_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_last_diff_end_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { row_last_diff_end_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    fn build_side_rep_words<const IS_LEFT: bool>(
        self,
        bounds: &[u16; TILE_H],
        bh: usize,
        sx: u16,
    ) -> [u64; 4] {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { build_side_rep_words_impl::<IS_LEFT>(bounds, bh, sx) }
    }

    #[inline(always)]
    fn bgra_to_subgreen_bgr3_subbg(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        sub_sg: [u8; 3],
    ) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { bgra_to_subgreen_bgr3_impl::<false, true>(src, dst_bgr, &mut [], sub_sg) };
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller upholds alignment.
        unsafe {
            subgreen_bgr3_to_bgra_impl::<STREAM, true, true>(src_bgr, &[], 0xFF, add_sg, dst)
        };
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller upholds all preconditions.
        unsafe {
            encode_sc_band_subtmpl_impl::<SUB_BG>(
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller upholds all preconditions.
        unsafe {
            decode_sc_band_subtmpl_impl::<SUB_BG>(
                src, mask_in, dst_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb,
            )
        }
    }
}

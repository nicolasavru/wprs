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
use std::arch::x86_64::_mm_abs_epi16;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_add_epi16;
use std::arch::x86_64::_mm_and_si128;
use std::arch::x86_64::_mm_cmpeq_epi8;
use std::arch::x86_64::_mm_cmpgt_epi16;
use std::arch::x86_64::_mm_cvtepi8_epi16;
use std::arch::x86_64::_mm_cvtepu8_epi16;
use std::arch::x86_64::_mm_cvtsi64_si128;
use std::arch::x86_64::_mm_cvtsi128_si32;
use std::arch::x86_64::_mm_cvtsi128_si64;
use std::arch::x86_64::_mm_extract_epi64;
use std::arch::x86_64::_mm_load_si128;
use std::arch::x86_64::_mm_loadl_epi64;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_max_epi16;
use std::arch::x86_64::_mm_min_epi16;
use std::arch::x86_64::_mm_min_epu8;
use std::arch::x86_64::_mm_movemask_epi8;
use std::arch::x86_64::_mm_packs_epi16;
use std::arch::x86_64::_mm_packus_epi16;
use std::arch::x86_64::_mm_packus_epi32;
use std::arch::x86_64::_mm_set1_epi8;
use std::arch::x86_64::_mm_set1_epi16;
use std::arch::x86_64::_mm_set1_epi32;
use std::arch::x86_64::_mm_setr_epi8;
use std::arch::x86_64::_mm_setzero_si128;
use std::arch::x86_64::_mm_shuffle_epi8;
use std::arch::x86_64::_mm_slli_epi16;
use std::arch::x86_64::_mm_srai_epi16;
use std::arch::x86_64::_mm_srli_epi16;
use std::arch::x86_64::_mm_srli_si128;
use std::arch::x86_64::_mm_storel_epi64;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_sub_epi8;
use std::arch::x86_64::_mm_sub_epi16;
use std::arch::x86_64::_mm_unpackhi_epi16;
use std::arch::x86_64::_mm_unpacklo_epi8;
use std::arch::x86_64::_mm_unpacklo_epi16;
use std::arch::x86_64::_mm_unpacklo_epi64;
use std::arch::x86_64::_mm_xor_si128;
use std::arch::x86_64::_mm256_abs_epi16;
use std::arch::x86_64::_mm256_add_epi8;
use std::arch::x86_64::_mm256_add_epi16;
use std::arch::x86_64::_mm256_add_epi32;
use std::arch::x86_64::_mm256_add_epi64;
use std::arch::x86_64::_mm256_and_si256;
use std::arch::x86_64::_mm256_andnot_si256;
use std::arch::x86_64::_mm256_blend_epi32;
use std::arch::x86_64::_mm256_castsi128_si256;
use std::arch::x86_64::_mm256_castsi256_ps;
use std::arch::x86_64::_mm256_castsi256_si128;
use std::arch::x86_64::_mm256_cmpeq_epi8_mask;
use std::arch::x86_64::_mm256_cmpeq_epi32;
use std::arch::x86_64::_mm256_cmpeq_epi32_mask;
use std::arch::x86_64::_mm256_cmpgt_epi32_mask;
use std::arch::x86_64::_mm256_cvtepi8_epi16;
use std::arch::x86_64::_mm256_cvtepu8_epi32;
use std::arch::x86_64::_mm256_cvtepu16_epi32;
use std::arch::x86_64::_mm256_cvtsi256_si32;
use std::arch::x86_64::_mm256_extracti128_si256;
use std::arch::x86_64::_mm256_inserti128_si256;
use std::arch::x86_64::_mm256_loadu_si256;
use std::arch::x86_64::_mm256_mask_blend_epi8;
use std::arch::x86_64::_mm256_mask_blend_epi32;
use std::arch::x86_64::_mm256_max_epi16;
use std::arch::x86_64::_mm256_min_epi16;
use std::arch::x86_64::_mm256_movemask_ps;
use std::arch::x86_64::_mm256_mul_epu32;
use std::arch::x86_64::_mm256_mullo_epi32;
use std::arch::x86_64::_mm256_or_si256;
use std::arch::x86_64::_mm256_packus_epi16;
use std::arch::x86_64::_mm256_packus_epi32;
use std::arch::x86_64::_mm256_permute2x128_si256;
use std::arch::x86_64::_mm256_permutevar8x32_epi32;
use std::arch::x86_64::_mm256_set_m128i;
use std::arch::x86_64::_mm256_set1_epi8;
use std::arch::x86_64::_mm256_set1_epi32;
use std::arch::x86_64::_mm256_setr_epi8;
use std::arch::x86_64::_mm256_setr_epi32;
use std::arch::x86_64::_mm256_setzero_si256;
use std::arch::x86_64::_mm256_shuffle_epi8;
use std::arch::x86_64::_mm256_slli_epi16;
use std::arch::x86_64::_mm256_slli_epi32;
use std::arch::x86_64::_mm256_srai_epi16;
use std::arch::x86_64::_mm256_srli_epi32;
use std::arch::x86_64::_mm256_srli_epi64;
use std::arch::x86_64::_mm256_srlv_epi32;
use std::arch::x86_64::_mm256_storeu_si256;
use std::arch::x86_64::_mm256_sub_epi8;
use std::arch::x86_64::_mm256_sub_epi16;
use std::arch::x86_64::_mm256_sub_epi32;
use std::arch::x86_64::_mm256_unpackhi_epi32;
use std::arch::x86_64::_mm256_unpackhi_epi64;
use std::arch::x86_64::_mm256_unpacklo_epi32;
use std::arch::x86_64::_mm256_unpacklo_epi64;
use std::arch::x86_64::_mm256_xor_si256;
use std::arch::x86_64::_mm512_abs_epi8;
use std::arch::x86_64::_mm512_abs_epi16;
use std::arch::x86_64::_mm512_add_epi8;
use std::arch::x86_64::_mm512_add_epi16;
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
use std::arch::x86_64::_mm512_cmpgt_epi16_mask;
use std::arch::x86_64::_mm512_cmple_epu16_mask;
use std::arch::x86_64::_mm512_cmpneq_epi32_mask;
use std::arch::x86_64::_mm512_cvtepi8_epi16;
use std::arch::x86_64::_mm512_cvtepi16_epi8;
use std::arch::x86_64::_mm512_cvtepi32_epi8;
use std::arch::x86_64::_mm512_cvtepu8_epi16;
use std::arch::x86_64::_mm512_cvtepu8_epi32;
use std::arch::x86_64::_mm512_extracti32x4_epi32;
use std::arch::x86_64::_mm512_extracti64x4_epi64;
use std::arch::x86_64::_mm512_inserti32x4;
use std::arch::x86_64::_mm512_inserti64x4;
use std::arch::x86_64::_mm512_loadu_si512;
use std::arch::x86_64::_mm512_madd_epi16;
use std::arch::x86_64::_mm512_maddubs_epi16;
use std::arch::x86_64::_mm512_mask_add_epi16;
use std::arch::x86_64::_mm512_mask_alignr_epi32;
use std::arch::x86_64::_mm512_mask_blend_epi32;
use std::arch::x86_64::_mm512_mask_cmpneq_epi32_mask;
use std::arch::x86_64::_mm512_mask_storeu_epi8;
use std::arch::x86_64::_mm512_mask_storeu_epi32;
use std::arch::x86_64::_mm512_mask_sub_epi32;
use std::arch::x86_64::_mm512_mask_test_epi8_mask;
use std::arch::x86_64::_mm512_maskz_loadu_epi8;
use std::arch::x86_64::_mm512_maskz_loadu_epi32;
use std::arch::x86_64::_mm512_maskz_permutexvar_epi8;
use std::arch::x86_64::_mm512_maskz_sub_epi8;
use std::arch::x86_64::_mm512_max_epi16;
use std::arch::x86_64::_mm512_max_epu8;
use std::arch::x86_64::_mm512_min_epi16;
use std::arch::x86_64::_mm512_min_epu8;
use std::arch::x86_64::_mm512_mul_epu32;
use std::arch::x86_64::_mm512_or_si512;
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
use std::arch::x86_64::_mm512_shuffle_epi32;
use std::arch::x86_64::_mm512_slli_epi16;
use std::arch::x86_64::_mm512_srli_epi16;
use std::arch::x86_64::_mm512_srli_epi64;
use std::arch::x86_64::_mm512_storeu_si512;
use std::arch::x86_64::_mm512_sub_epi8;
use std::arch::x86_64::_mm512_sub_epi16;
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
use crate::filtering::StripRansKernel;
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
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::QuadBbox;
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
use crate::filtering::tile_hash;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
use crate::format::TILE_H;
use crate::format::packed_palette_indices_len;
use crate::prelude::*;
use crate::vec4u8::Vec4u8;

const SHIFTS_2BPP_512: [u32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];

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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_table(table: &[u8; 64]) -> __m512i {
    bytemuck::cast(*table)
}

/// Loads 48 contiguous bytes without a masked byte load (`vmovdqu ymm` +
/// `vmovdqu xmm` + `vinserti32x4`), leaving lanes `48..64` zeroed.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_48(src: &[u8; 48]) -> __m512i {
    let lo: __m256i = bytemuck::cast(*src.first_chunk::<32>().unwrap());
    let hi: __m128i = bytemuck::cast(*src.last_chunk::<16>().unwrap());
    _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo), hi)
}

/// Stores the lower 48 bytes of `v` without a masked byte store (`vmovdqu ymm`
/// + `vextracti32x4` memory store), matching [`load_48`] for exact STLF.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn store_48(dst: &mut [u8; 48], v: __m512i) {
    *dst.first_chunk_mut::<32>().unwrap() = bytemuck::cast(_mm512_castsi512_si256(v));
    *dst.last_chunk_mut::<16>().unwrap() = bytemuck::cast(_mm512_extracti32x4_epi32::<2>(v));
}

/// Zero-extended masked load of `< 16` `Vec4u8` tail pixels via 32-bit lanes.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512f`.
#[target_feature(enable = "avx512f")]
#[inline]
fn maskz_loadu_512_px(src: &[Vec4u8]) -> __m512i {
    assert!(src.len() < 16);
    let px_mask = (1u16 << src.len()) - 1;
    // SAFETY: `px_mask` enables strictly pixels `0..src.len()`, all within `src`.
    unsafe { _mm512_maskz_loadu_epi32(px_mask, src.as_ptr().cast()) }
}

/// Masked store of `< 16` `Vec4u8` tail pixels into initialized storage via
/// 32-bit lanes.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512f`.
#[target_feature(enable = "avx512f")]
#[inline]
fn mask_storeu_512_px(dst: &mut [Vec4u8], v: __m512i) {
    assert!(dst.len() < 16);
    let px_mask = (1u16 << dst.len()) - 1;
    // SAFETY: `px_mask` enables strictly pixels `0..dst.len()`, all within `dst`.
    unsafe { _mm512_mask_storeu_epi32(dst.as_mut_ptr().cast(), px_mask, v) };
}

/// Masked store of `< 16` `Vec4u8` tail pixels into `MaybeUninit<Vec4u8>`
/// storage via 32-bit lanes.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512f`.
#[target_feature(enable = "avx512f")]
#[inline]
fn mask_storeu_512_uninit(dst: &mut [MaybeUninit<Vec4u8>], v: __m512i) {
    assert!(dst.len() < 16);
    let px_mask = (1u16 << dst.len()) - 1;
    // SAFETY: `px_mask` enables strictly pixels `0..dst.len()`, all within `dst`.
    unsafe { _mm512_mask_storeu_epi32(dst.as_mut_ptr().cast(), px_mask, v) };
}

/// Stores 16 `Vec4u8` pixels (`64 B`) into `dst`, using a non-temporal store
/// when `STREAM` is `true`.
///
/// # Safety
/// When `STREAM` is `true`, `dst` must be 64-byte aligned and the caller must
/// issue `_mm_sfence` before any subsequent read of `dst`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_16px_bgra<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>; 16], v: __m512i) {
    if STREAM {
        // SAFETY: Caller guarantees 64-byte alignment on `dst` and will fence.
        unsafe { _mm512_stream_si512(dst.as_mut_ptr().cast(), v) };
    } else {
        dst.write_copy_of_slice(&bytemuck::cast::<__m512i, [Vec4u8; 16]>(v));
    }
}

/// Stores 16 `Vec4u8` pixels (`64 B`) to raw `dst`, using a non-temporal store
/// when `STREAM` is `true`.
///
/// # Safety
/// `dst` must be valid for writes of 16 `Vec4u8` (`64 B`) pixels; when
/// `STREAM` is `true`, `dst` must be 64-byte aligned and the caller must issue
/// `_mm_sfence` before any subsequent read of `dst`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_16px_bgra_ptr<const STREAM: bool>(dst: *mut Vec4u8, v: __m512i) {
    let p = dst.cast::<__m512i>();
    if STREAM {
        // SAFETY: Caller guarantees writable 64-byte aligned `dst` and fence.
        unsafe { _mm512_stream_si512(p, v) };
    } else {
        // SAFETY: Caller guarantees `dst` is writable for 64 bytes.
        unsafe { _mm512_storeu_si512(p.cast(), v) };
    }
}

/// Zero-extended masked load of `< 64` tail bytes.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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
///
/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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
    let shuf_g = load_table(&SHUF_G);
    let pack_idx = load_table(&PACK_BGR_ALPHA_IDX);
    let sub_sg_vec =
        _mm512_set1_epi32(u32::from_le_bytes([sub_sg[0], sub_sg[1], sub_sg[2], 0]).cast_signed());
    let src_p = src.ptr();
    let bgr_p = dst_bgr.as_mut_ptr();
    let alpha_p = dst_alpha.as_mut_ptr();
    let lim64 = tw & !63;
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut di = 0usize;

    while x < lim64 {
        // SAFETY: `x + 64 <= tw`, so all four 16-pixel loads stay inside `src`.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm512_loadu_si512(src_p.add(x).cast()),
                _mm512_loadu_si512(src_p.add(x + 16).cast()),
                _mm512_loadu_si512(src_p.add(x + 32).cast()),
                _mm512_loadu_si512(src_p.add(x + 48).cast()),
            )
        };
        let p0 = subgreen_pack_16px::<SUB_BG>(v0, shuf_g, pack_idx, sub_sg_vec);
        let p1 = subgreen_pack_16px::<SUB_BG>(v1, shuf_g, pack_idx, sub_sg_vec);
        let p2 = subgreen_pack_16px::<SUB_BG>(v2, shuf_g, pack_idx, sub_sg_vec);
        let p3 = subgreen_pack_16px::<SUB_BG>(v3, shuf_g, pack_idx, sub_sg_vec);
        if HAS_ALPHA {
            let a0 = _mm512_extracti32x4_epi32::<3>(p0);
            let a1 = _mm512_extracti32x4_epi32::<3>(p1);
            let a2 = _mm512_extracti32x4_epi32::<3>(p2);
            let a3 = _mm512_extracti32x4_epi32::<3>(p3);
            // SAFETY: `x + 64 <= tw == dst_alpha.len()`.
            unsafe {
                _mm_storeu_si128(alpha_p.add(x).cast::<__m128i>(), a0);
                _mm_storeu_si128(alpha_p.add(x + 16).cast::<__m128i>(), a1);
                _mm_storeu_si128(alpha_p.add(x + 32).cast::<__m128i>(), a2);
                _mm_storeu_si128(alpha_p.add(x + 48).cast::<__m128i>(), a3);
            }
        }
        let [w0, w1, w2] = pack_4x48_to_192(p0, p1, p2, p3);
        // SAFETY: `di + 192 <= tw * 3 == dst_bgr.len()`.
        unsafe {
            _mm512_storeu_si512(bgr_p.add(di).cast(), w0);
            _mm512_storeu_si512(bgr_p.add(di + 64).cast(), w1);
            _mm512_storeu_si512(bgr_p.add(di + 128).cast(), w2);
        }
        x += 64;
        di += 192;
    }

    while x < lim16 {
        // SAFETY: `x + 16 <= tw`, so the 16-pixel load stays inside `src`.
        let v = unsafe { _mm512_loadu_si512(src_p.add(x).cast()) };
        let packed = subgreen_pack_16px::<SUB_BG>(v, shuf_g, pack_idx, sub_sg_vec);
        // SAFETY: `di + 48 <= tw * 3 == dst_bgr.len()`.
        store_48(unsafe { &mut *bgr_p.add(di).cast::<[u8; 48]>() }, packed);
        if HAS_ALPHA {
            let a = _mm512_extracti32x4_epi32::<3>(packed);
            // SAFETY: `x + 16 <= tw == dst_alpha.len()`.
            unsafe { _mm_storeu_si128(alpha_p.add(x).cast::<__m128i>(), a) };
        }
        x += 16;
        di += 48;
    }

    let rem = tw - lim16;
    if rem != 0 {
        let src_mask = (1u64 << (rem * 4)) - 1;
        let bgr_mask = (1u64 << (rem * 3)) - 1;
        // SAFETY: `rem <= 15` and `lim16 + rem == tw`, so `src_mask` accesses
        // strictly in-bounds bytes of `src`.
        let v = unsafe { _mm512_maskz_loadu_epi8(src_mask, src_p.add(lim16).cast()) };
        let packed = subgreen_pack_16px::<SUB_BG>(v, shuf_g, pack_idx, sub_sg_vec);
        // SAFETY: `di + rem * 3 == tw * 3 == dst_bgr.len()`.
        unsafe { _mm512_mask_storeu_epi8(bgr_p.add(di).cast(), bgr_mask, packed) };
        if HAS_ALPHA {
            let alpha_mask = (1u64 << rem) - 1;
            let a = _mm512_zextsi128_si512(_mm512_extracti32x4_epi32::<3>(packed));
            // SAFETY: `lim16 + rem == tw == dst_alpha.len()`.
            unsafe { _mm512_mask_storeu_epi8(alpha_p.add(lim16).cast(), alpha_mask, a) };
        }
    }
}

/// Max 64-byte vectors accumulated into `u8` capped-SAD lanes before folding to
/// `u64` (`31 * ROW_COST_CAP = 248 <= 255`).
const COST_CHUNK_VECS: usize = (u8::MAX / ROW_COST_CAP) as usize;

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::row_up_inverse::<Avx512Bytes>(src, prev, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn unpack_16px_bgr_to_bgra<const CONST_ALPHA: bool, const ADD_BG: bool>(
    bgr: __m512i,
    shuf_g: __m512i,
    unpack_bgr: __m512i,
    unpack_bgra: __m512i,
    add_sg_vec: __m512i,
    rgb_mask: __m512i,
    const_alpha_vec: __m512i,
    alpha_vec: __m512i,
) -> __m512i {
    if CONST_ALPHA {
        let mut sg = _mm512_permutexvar_epi8(unpack_bgr, bgr);
        if ADD_BG {
            sg = _mm512_add_epi8(sg, add_sg_vec);
        }
        let g = _mm512_shuffle_epi8(sg, shuf_g);
        // `(A & B) | C` (`0xEA`): preserves B, G, R and overwrites alpha
        // byte `3` with `const_alpha` using zero opmask registers.
        _mm512_ternarylogic_epi32::<0xEA>(_mm512_add_epi8(sg, g), rgb_mask, const_alpha_vec)
    } else {
        let mut sg = _mm512_permutex2var_epi8(bgr, unpack_bgra, alpha_vec);
        if ADD_BG {
            sg = _mm512_add_epi8(sg, add_sg_vec);
        }
        let g = _mm512_shuffle_epi8(sg, shuf_g);
        _mm512_add_epi8(sg, g)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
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

    // Main `64 px` (`192 B` = `3 x 64 B` unmasked loads) loop matches the 64 B
    // store geometry of `row_sub3_inverse`, `row_up_inverse`, and
    // `row_subup3_inverse` for exact STLF, followed by an unmasked `16 px`
    // (`48 B` = `32 B + 16 B`) remainder loop and a masked tail strictly for
    // `1..=15` trailing pixels.
    let shuf_g = load_table(&SHUF_G);
    let unpack_bgr = load_table(&UNPACK_BGR_IDX);
    let unpack_bgra = load_table(&UNPACK_BGRA_IDX);
    let add_sg_vec =
        _mm512_set1_epi32(u32::from_le_bytes([add_sg[0], add_sg[1], add_sg[2], 0]).cast_signed());
    let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32.cast_signed());
    let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24).cast_signed());
    let zero = _mm512_setzero_si512();
    let src_p = src_bgr.as_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr().cast::<Vec4u8>();
    let lim64 = tw & !63;
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut si = 0usize;

    while x < lim64 {
        // SAFETY: `si + 192 <= tw * 3 == src_bgr.len()`.
        let (v0, v1, v2) = unsafe {
            (
                _mm512_loadu_si512(src_p.add(si).cast()),
                _mm512_loadu_si512(src_p.add(si + 64).cast()),
                _mm512_loadu_si512(src_p.add(si + 128).cast()),
            )
        };
        let [c0, c1, c2, c3] = split_192_to_4x48(v0, v1, v2);
        for (k, c) in [c0, c1, c2, c3].into_iter().enumerate() {
            let off = x + k * 16;
            let a_vec = if CONST_ALPHA {
                zero
            } else {
                // SAFETY: `off + 16 <= tw == alpha_row.len()`.
                _mm512_zextsi128_si512(unsafe { _mm_loadu_si128(alpha_p.add(off).cast()) })
            };
            let bgra = unpack_16px_bgr_to_bgra::<CONST_ALPHA, ADD_BG>(
                c,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                add_sg_vec,
                rgb_mask,
                const_alpha_vec,
                a_vec,
            );
            // SAFETY: `off + 16 <= tw == dst.len()`, caller guarantees 64-byte
            // alignment on `dst` when `STREAM` (preserved by `+ 16` px = `+ 64 B`)
            // and fences.
            unsafe { store_16px_bgra_ptr::<STREAM>(dst_p.add(off), bgra) };
        }
        x += 64;
        si += 192;
    }

    while x < lim16 {
        // SAFETY: `si + 48 <= tw * 3 == src_bgr.len()`.
        let bgr = load_48(unsafe { &*src_p.add(si).cast::<[u8; 48]>() });
        let a_vec = if CONST_ALPHA {
            zero
        } else {
            // SAFETY: `x + 16 <= tw == alpha_row.len()`.
            _mm512_zextsi128_si512(unsafe { _mm_loadu_si128(alpha_p.add(x).cast()) })
        };
        let bgra = unpack_16px_bgr_to_bgra::<CONST_ALPHA, ADD_BG>(
            bgr,
            shuf_g,
            unpack_bgr,
            unpack_bgra,
            add_sg_vec,
            rgb_mask,
            const_alpha_vec,
            a_vec,
        );
        // SAFETY: `x + 16 <= tw == dst.len()`, caller guarantees 64-byte
        // alignment on `dst` when `STREAM` and fences.
        unsafe { store_16px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
        x += 16;
        si += 48;
    }

    let rem = tw - lim16;
    if rem != 0 {
        let bgr_mask = (1u64 << (rem * 3)) - 1;
        let dst_mask = (1u64 << (rem * 4)) - 1;
        // SAFETY: `rem <= 15` and `si + rem * 3 == src_bgr.len()`.
        let bgr = unsafe { _mm512_maskz_loadu_epi8(bgr_mask, src_p.add(si).cast()) };
        let a_vec = if CONST_ALPHA {
            zero
        } else {
            let alpha_mask = (1u64 << rem) - 1;
            // SAFETY: `lim16 + rem == tw == alpha_row.len()`.
            unsafe { _mm512_maskz_loadu_epi8(alpha_mask, alpha_p.add(lim16).cast()) }
        };
        let bgra = unpack_16px_bgr_to_bgra::<CONST_ALPHA, ADD_BG>(
            bgr,
            shuf_g,
            unpack_bgr,
            unpack_bgra,
            add_sg_vec,
            rgb_mask,
            const_alpha_vec,
            a_vec,
        );
        // SAFETY: `lim16 + rem == tw == dst.len()`.
        unsafe { _mm512_mask_storeu_epi8(dst_p.add(lim16).cast(), dst_mask, bgra) };
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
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

    // Main `64 px` (`192 B` = `3 x 64 B` unmasked `vmovdqu64`) loop avoids
    // microcoded 48 B masked byte loads/stores into `cur_dec`, preserving
    // exact 64B-to-64B store-to-load forwarding across consecutive `Up`
    // rows. Unmasked `32 B + 16 B` handles `16..=48 px` remainders and
    // masked byte ops run strictly on the `< 16 px` end-of-row tail.
    let shuf_g = load_table(&SHUF_G);
    let unpack_bgr = load_table(&UNPACK_BGR_IDX);
    let unpack_bgra = load_table(&UNPACK_BGRA_IDX);
    let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32.cast_signed());
    let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24).cast_signed());
    let zero_bg = _mm512_setzero_si512();
    let filt_p = filt_bgr.as_ptr();
    let prev_p = prev_bgr.as_ptr();
    let dec_p = cur_dec.as_mut_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr().cast::<Vec4u8>();
    let lim64 = tw & !63;
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut si = 0usize;

    while x < lim64 {
        // SAFETY: `si + 192 <= row_b == filt_bgr.len() == prev_bgr.len()`.
        let (f0, f1, f2, p0, p1, p2) = unsafe {
            (
                _mm512_loadu_si512(filt_p.add(si).cast()),
                _mm512_loadu_si512(filt_p.add(si + 64).cast()),
                _mm512_loadu_si512(filt_p.add(si + 128).cast()),
                _mm512_loadu_si512(prev_p.add(si).cast()),
                _mm512_loadu_si512(prev_p.add(si + 64).cast()),
                _mm512_loadu_si512(prev_p.add(si + 128).cast()),
            )
        };
        let d0 = _mm512_add_epi8(f0, p0);
        let d1 = _mm512_add_epi8(f1, p1);
        let d2 = _mm512_add_epi8(f2, p2);
        if WRITE_DEC {
            // SAFETY: `si + 192 <= row_b == cur_dec.len()`.
            unsafe {
                _mm512_storeu_si512(dec_p.add(si).cast(), d0);
                _mm512_storeu_si512(dec_p.add(si + 64).cast(), d1);
                _mm512_storeu_si512(dec_p.add(si + 128).cast(), d2);
            }
        }
        let [c0, c1, c2, c3] = split_192_to_4x48(d0, d1, d2);
        for (k, c) in [c0, c1, c2, c3].into_iter().enumerate() {
            let off = x + k * 16;
            let a_vec = if CONST_ALPHA {
                zero_bg
            } else {
                // SAFETY: `off + 16 <= tw == alpha_row.len()`.
                _mm512_zextsi128_si512(unsafe { _mm_loadu_si128(alpha_p.add(off).cast()) })
            };
            let bgra = unpack_16px_bgr_to_bgra::<CONST_ALPHA, false>(
                c,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                zero_bg,
                rgb_mask,
                const_alpha_vec,
                a_vec,
            );
            // SAFETY: `off + 16 <= tw == dst.len()`, caller guarantees 64-byte
            // alignment on `dst` when `STREAM` and fences.
            unsafe { store_16px_bgra_ptr::<STREAM>(dst_p.add(off), bgra) };
        }
        x += 64;
        si += 192;
    }

    while x < lim16 {
        // SAFETY: `si + 48 <= row_b == filt_bgr.len() == prev_bgr.len()`.
        let (f_lo, f_hi, p_lo, p_hi) = unsafe {
            (
                _mm256_loadu_si256(filt_p.add(si).cast::<__m256i>()),
                _mm_loadu_si128(filt_p.add(si + 32).cast::<__m128i>()),
                _mm256_loadu_si256(prev_p.add(si).cast::<__m256i>()),
                _mm_loadu_si128(prev_p.add(si + 32).cast::<__m128i>()),
            )
        };
        let d_lo = _mm256_add_epi8(f_lo, p_lo);
        let d_hi = _mm_add_epi8(f_hi, p_hi);
        if WRITE_DEC {
            // SAFETY: `si + 48 <= row_b == cur_dec.len()`.
            unsafe {
                _mm256_storeu_si256(dec_p.add(si).cast::<__m256i>(), d_lo);
                _mm_storeu_si128(dec_p.add(si + 32).cast::<__m128i>(), d_hi);
            }
        }
        let dec = _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(d_lo), d_hi);
        let a_vec = if CONST_ALPHA {
            zero_bg
        } else {
            // SAFETY: `x + 16 <= tw == alpha_row.len()`.
            _mm512_zextsi128_si512(unsafe { _mm_loadu_si128(alpha_p.add(x).cast()) })
        };
        let bgra = unpack_16px_bgr_to_bgra::<CONST_ALPHA, false>(
            dec,
            shuf_g,
            unpack_bgr,
            unpack_bgra,
            zero_bg,
            rgb_mask,
            const_alpha_vec,
            a_vec,
        );
        // SAFETY: `x + 16 <= tw == dst.len()`, caller guarantees 64-byte
        // alignment on `dst` when `STREAM` and fences.
        unsafe { store_16px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
        x += 16;
        si += 48;
    }

    let rem = tw - lim16;
    if rem != 0 {
        let bgr_mask = (1u64 << (rem * 3)) - 1;
        let dst_mask = (1u64 << (rem * 4)) - 1;
        // SAFETY: `rem <= 15` and `si + rem * 3 == row_b`.
        let (f, u) = unsafe {
            (
                _mm512_maskz_loadu_epi8(bgr_mask, filt_p.add(si).cast()),
                _mm512_maskz_loadu_epi8(bgr_mask, prev_p.add(si).cast()),
            )
        };
        let dec = _mm512_add_epi8(f, u);
        if WRITE_DEC {
            // SAFETY: `si + rem * 3 == row_b == cur_dec.len()`.
            unsafe { _mm512_mask_storeu_epi8(dec_p.add(si).cast(), bgr_mask, dec) };
        }
        let a_vec = if CONST_ALPHA {
            zero_bg
        } else {
            let alpha_mask = (1u64 << rem) - 1;
            // SAFETY: `lim16 + rem == tw == alpha_row.len()`.
            unsafe { _mm512_maskz_loadu_epi8(alpha_mask, alpha_p.add(lim16).cast()) }
        };
        let bgra = unpack_16px_bgr_to_bgra::<CONST_ALPHA, false>(
            dec,
            shuf_g,
            unpack_bgr,
            unpack_bgra,
            zero_bg,
            rgb_mask,
            const_alpha_vec,
            a_vec,
        );
        // SAFETY: `lim16 + rem == tw == dst.len()`.
        unsafe { _mm512_mask_storeu_epi8(dst_p.add(lim16).cast(), dst_mask, bgra) };
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(64));
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and 64-byte alignment when
    // `STREAM` is `true`.
    unsafe { simd_bytes::splat_row::<Avx512Bytes, STREAM>(dst, pixel) };
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `dst` is aligned to this tier's stream alignment, `dst.len()` is a multiple of 16 pixels, and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, 64-byte alignment, and
    // 16-pixel multiple length.
    unsafe { simd_bytes::copy_row_stream::<Avx512Bytes>(src, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn merge_16px_alpha<const CONST_ALPHA: bool>(
    v: __m512i,
    rgb_mask: __m512i,
    const_alpha_vec: __m512i,
    merge_idx: __m512i,
    alpha_vec: __m512i,
) -> __m512i {
    if CONST_ALPHA {
        // Unmasked 32-bit mask+or avoids both masked byte stores in-place
        // (`vmovdqu8 {%k1}`) and per-iteration `kmovq` reloads in streaming.
        _mm512_or_si512(_mm512_and_si512(v, rgb_mask), const_alpha_vec)
    } else {
        _mm512_permutex2var_epi8(v, merge_idx, alpha_vec)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn merge_bgrx_alpha_row_impl<const STREAM: bool, const CONST_ALPHA: bool>(
    src: &[Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(src.len(), tw);
    assert!(CONST_ALPHA || alpha_row.len() == tw);
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(64));

    let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32 as i32);
    let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let merge_idx = if CONST_ALPHA {
        _mm512_setzero_si512()
    } else {
        load_table(&MERGE_BGRX_ALPHA_IDX)
    };

    let (src_chunks, src_tail) = src.as_chunks::<16>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
    if CONST_ALPHA {
        let zero = _mm512_setzero_si512();
        for (s_chunk, d_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let out = merge_16px_alpha::<true>(
                bytemuck::cast(*s_chunk),
                rgb_mask,
                const_alpha_vec,
                merge_idx,
                zero,
            );
            // SAFETY: Asserted 64-byte alignment on `dst` when `STREAM`, each
            // 16-pixel chunk advances by 64 bytes, and caller fences.
            unsafe { store_16px_bgra::<STREAM>(d_chunk, out) };
        }
        if !dst_tail.is_empty() {
            let v = maskz_loadu_512_px(src_tail);
            let out = merge_16px_alpha::<true>(v, rgb_mask, const_alpha_vec, merge_idx, zero);
            mask_storeu_512_uninit(dst_tail, out);
        }
    } else {
        let (alpha_chunks, alpha_tail) = alpha_row.as_chunks::<16>();
        for ((s_chunk, d_chunk), a_in) in src_chunks
            .iter()
            .zip(dst_chunks.iter_mut())
            .zip(alpha_chunks)
        {
            let a_vec = _mm512_zextsi128_si512(bytemuck::cast::<[u8; 16], __m128i>(*a_in));
            let out = merge_16px_alpha::<false>(
                bytemuck::cast(*s_chunk),
                rgb_mask,
                const_alpha_vec,
                merge_idx,
                a_vec,
            );
            // SAFETY: Asserted 64-byte alignment on `dst` when `STREAM`, each
            // 16-pixel chunk advances by 64 bytes, and caller fences.
            unsafe { store_16px_bgra::<STREAM>(d_chunk, out) };
        }
        if !dst_tail.is_empty() {
            let v = maskz_loadu_512_px(src_tail);
            let a_vec = maskz_loadu_512(alpha_tail);
            let out = merge_16px_alpha::<false>(v, rgb_mask, const_alpha_vec, merge_idx, a_vec);
            mask_storeu_512_uninit(dst_tail, out);
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn merge_bgrx_alpha_row_in_place_impl<const CONST_ALPHA: bool>(
    pixels: &mut [Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
) {
    assert!(CONST_ALPHA || alpha_row.len() == pixels.len());

    let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32 as i32);
    let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let merge_idx = if CONST_ALPHA {
        _mm512_setzero_si512()
    } else {
        load_table(&MERGE_BGRX_ALPHA_IDX)
    };

    let (px_chunks, px_tail) = pixels.as_chunks_mut::<16>();
    if CONST_ALPHA {
        let zero = _mm512_setzero_si512();
        for chunk in px_chunks.iter_mut() {
            let out = merge_16px_alpha::<true>(
                bytemuck::cast(*chunk),
                rgb_mask,
                const_alpha_vec,
                merge_idx,
                zero,
            );
            *chunk = bytemuck::cast(out);
        }
        if !px_tail.is_empty() {
            let v = maskz_loadu_512_px(px_tail);
            let out = merge_16px_alpha::<true>(v, rgb_mask, const_alpha_vec, merge_idx, zero);
            mask_storeu_512_px(px_tail, out);
        }
    } else {
        let (alpha_chunks, alpha_tail) = alpha_row.as_chunks::<16>();
        for (chunk, a_in) in px_chunks.iter_mut().zip(alpha_chunks) {
            let a_vec = _mm512_zextsi128_si512(bytemuck::cast::<[u8; 16], __m128i>(*a_in));
            let out = merge_16px_alpha::<false>(
                bytemuck::cast(*chunk),
                rgb_mask,
                const_alpha_vec,
                merge_idx,
                a_vec,
            );
            *chunk = bytemuck::cast(out);
        }
        if !px_tail.is_empty() {
            let v = maskz_loadu_512_px(px_tail);
            let a_vec = maskz_loadu_512(alpha_tail);
            let out = merge_16px_alpha::<false>(v, rgb_mask, const_alpha_vec, merge_idx, a_vec);
            mask_storeu_512_px(px_tail, out);
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::is_constant_plane::<Avx512Bytes>(data) }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::row_up_forward::<Avx512Bytes>(cur, prev, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe { simd_bytes::diff_and_update_row::<Avx512Bytes, HAS_ALPHA>(src, shadow) }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn diff_and_update_copied_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    prev_shadow: &[Vec4u8],
    dst_shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: This function requires AVX-512BW/VL/VBMI via `#[target_feature]`.
    unsafe {
        simd_bytes::diff_and_update_copied_row::<Avx512Bytes, HAS_ALPHA>(
            src,
            prev_shadow,
            dst_shadow,
        )
    }
}

/// Zero-sized capability token witnessing runtime-verified AVX-512
/// (`avx512bw + avx512vl + avx512vbmi`) CPU support.
#[derive(Copy, Clone)]
pub(super) struct Kernel(());

impl Kernel {
    /// # Safety
    /// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
    #[inline]
    #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
    pub(super) fn new() -> Self {
        Self(())
    }
}

/// Opmask selecting B, G, R bytes (`0, 1, 2`) of every 4-byte pixel while ignoring byte `3`.
const MASK_RGB: u64 = 0x7777_7777_7777_7777;

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn avx512_diff_mask<const HAS_ALPHA: bool>(diff: __m512i) -> u64 {
    if HAS_ALPHA {
        _mm512_test_epi8_mask(diff, diff)
    } else {
        _mm512_mask_test_epi8_mask(MASK_RGB, diff, diff)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `curr` and `prev` are each valid for 16 consecutive initialized `Vec4u8` reads.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `curr` and `prev` are each valid for 16 consecutive initialized `Vec4u8` reads.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `prev` is valid for 16 consecutive initialized `Vec4u8` reads.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `curr`, `prev_src`, and `prev_dst` are each valid for 16 consecutive initialized `Vec4u8` reads.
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
    fn diff_and_update_copied_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        prev_shadow: &[Vec4u8],
        dst_shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { diff_and_update_copied_row_impl::<HAS_ALPHA>(src, prev_shadow, dst_shadow) }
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
        out: &mut Vec<crate::format::CopyRect>,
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
    unsafe fn diff_and_update_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        band_scratch: &mut tile_hash::BandHasherScratch,
    ) {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller upholds disjoint-row invariants.
        unsafe { diff_and_update_row_band_2d_impl::<HAS_ALPHA>(self, ctx, band_scratch) };
    }

    #[inline(always)]
    unsafe fn finish_active_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        qx_bboxes: &mut [QuadBbox],
        trigger_y: usize,
        full_count: usize,
        band_scratch: &mut tile_hash::BandHasherScratch,
    ) {
        if let Some(scans) = ctx.slot_scans {
            if tile_hash::has_hw_vaes() {
                // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_vaes()`
                // verified `vaes + avx2 + aes`, and caller upholds disjoint-row
                // shadow invariants.
                unsafe {
                    diff_and_update_active_band_vaes::<HAS_ALPHA>(
                        self,
                        ctx,
                        scans,
                        qx_bboxes,
                        trigger_y,
                        full_count,
                        band_scratch,
                    );
                }
                return;
            }
            if tile_hash::has_hw_aes() {
                // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_aes()`
                // verified AES-NI, and caller upholds disjoint-row shadow invariants.
                unsafe {
                    diff_and_update_active_band_aes::<HAS_ALPHA>(
                        self,
                        ctx,
                        scans,
                        qx_bboxes,
                        trigger_y,
                        full_count,
                        band_scratch,
                    );
                }
                return;
            }
        }
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI and caller upholds disjoint-row invariants.
        unsafe {
            diff_and_update_active_band_fallback::<HAS_ALPHA>(
                self,
                ctx,
                qx_bboxes,
                trigger_y,
                full_count,
                band_scratch,
            );
        }
    }

    #[inline(always)]
    unsafe fn screen_and_diff_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        scans: &crate::filtering::tile_cache::SlotScans,
        prev_hashes: &mut [tile_hash::TileHash],
        band_scratch: &mut tile_hash::BandHasherScratch,
    ) -> bool {
        if tile_hash::has_hw_vaes() {
            // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_vaes()` verified `vaes + avx2 + aes`,
            // and caller upholds disjoint-row shadow and hash-slice invariants.
            return unsafe {
                screen_and_diff_row_band_vaes256::<HAS_ALPHA>(
                    self,
                    ctx,
                    scans,
                    prev_hashes,
                    band_scratch,
                )
            };
        }
        if tile_hash::has_hw_aes() {
            // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_aes()` verified AES-NI,
            // and caller upholds disjoint-row shadow and hash-slice invariants.
            return unsafe {
                screen_and_diff_row_band_aes::<HAS_ALPHA>(
                    self,
                    ctx,
                    scans,
                    prev_hashes,
                    band_scratch,
                )
            };
        }
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI and caller upholds disjoint-row invariants.
        unsafe {
            screen_and_diff_row_band_fallback::<HAS_ALPHA>(
                self,
                ctx,
                scans,
                prev_hashes,
                band_scratch,
            )
        }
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds 64-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            merge_bgrx_alpha_row_impl::<STREAM, CONST_ALPHA>(src, alpha_row, const_alpha, dst)
        }
    }

    #[inline(always)]
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    ) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { merge_bgrx_alpha_row_in_place_impl::<CONST_ALPHA>(pixels, alpha_row, const_alpha) }
    }

    #[inline(always)]
    fn is_constant_plane(self, data: &[u8]) -> Option<u8> {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { is_constant_plane_impl(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX-512 support.
        unsafe { simd_bytes::row_sub1_forward::<Avx512Bytes>(src, dst) };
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must guarantee `avx512bw,avx512vl,avx512vbmi` support and satisfy
/// `packed` / `STREAM` alignment preconditions of
/// [`PaletteKernel::decode_palette_1bpp_row`].
#[inline(always)]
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

/// # Safety
/// Caller must guarantee `avx512bw,avx512vl,avx512vbmi` support and satisfy
/// `packed` / `STREAM` alignment preconditions of
/// [`PaletteKernel::decode_palette_2bpp_row`].
#[inline(always)]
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

/// # Safety
/// Caller must guarantee `avx512bw,avx512vl,avx512vbmi` support and satisfy
/// `packed` / `STREAM` alignment preconditions of
/// [`PaletteKernel::decode_palette_4bpp_row`].
#[inline(always)]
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn scan_bimodal_row_impl(row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
    let tw = row.len();
    assert!(tw >= 2, "scan_bimodal_row requires at least 2 pixels.");
    if tw < 17 {
        return scan_bimodal_row_scalar(row);
    }
    let row_ptr = row.ptr();
    // SAFETY: `#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]` is
    // active, and `row` is valid for `tw >= 17` pixels so every 16-pixel
    // (`64 B`) load at `x - 1` and `x` (`1 <= x <= tw - 16`) and tail loads at
    // `tw - 17` and `tw - 16` stay strictly inside `[0..tw)`.
    unsafe {
        // Folding `0xFF` into alpha byte 3 makes `subs_epu8(alpha_diff, 0xFF)`
        // unconditionally zero, avoiding a per-iteration RGB mask `vpandq`.
        let sm_b = u32::from(BIMODAL_SMOOTH_MAX_DELTA);
        let sh_b = u32::from(BIMODAL_SHARP_MIN_DELTA - 1);
        let v_smooth =
            _mm512_set1_epi32((0xFF00_0000u32 | (sm_b << 16) | (sm_b << 8) | sm_b).cast_signed());
        let v_sharp_m1 =
            _mm512_set1_epi32((0xFF00_0000u32 | (sh_b << 16) | (sh_b << 8) | sh_b).cast_signed());
        let zero = _mm512_setzero_si512();
        let neg1 = _mm512_set1_epi32(-1);

        // Accumulating all three counts in ZMM lanes via masked subtract-of-`-1`
        // avoids LLVM's SLP XMM nibble-LUT popcount miscompilation.
        let mut v_smooth_acc = zero;
        let mut v_sharp_acc = zero;
        let mut v_runs_acc = zero;
        let mut prev_sharp = 0u16;
        let mut x = 1usize;

        while x + 16 <= tw {
            let a = _mm512_loadu_si512(row_ptr.add(x - 1).cast::<__m512i>());
            let b = _mm512_loadu_si512(row_ptr.add(x).cast::<__m512i>());
            let diff = _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b));
            let sm = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_smooth), zero);
            let sh = _mm512_cmpneq_epi32_mask(_mm512_subs_epu8(diff, v_sharp_m1), zero);
            let rn = sh & !((sh << 1) | prev_sharp);
            v_smooth_acc = _mm512_mask_sub_epi32(v_smooth_acc, sm, v_smooth_acc, neg1);
            v_sharp_acc = _mm512_mask_sub_epi32(v_sharp_acc, sh, v_sharp_acc, neg1);
            v_runs_acc = _mm512_mask_sub_epi32(v_runs_acc, rn, v_runs_acc, neg1);
            prev_sharp = sh >> 15;
            x += 16;
        }

        if x < tw {
            let shift = 16 - (tw - x);
            let a = _mm512_loadu_si512(row_ptr.add(tw - 17).cast::<__m512i>());
            let b = _mm512_loadu_si512(row_ptr.add(tw - 16).cast::<__m512i>());
            let diff = _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b));
            let sm = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_smooth), zero) >> shift;
            let sh = _mm512_cmpneq_epi32_mask(_mm512_subs_epu8(diff, v_sharp_m1), zero) >> shift;
            let rn = sh & !((sh << 1) | prev_sharp);
            v_smooth_acc = _mm512_mask_sub_epi32(v_smooth_acc, sm, v_smooth_acc, neg1);
            v_sharp_acc = _mm512_mask_sub_epi32(v_sharp_acc, sh, v_sharp_acc, neg1);
            v_runs_acc = _mm512_mask_sub_epi32(v_runs_acc, rn, v_runs_acc, neg1);
        }

        (
            _mm512_reduce_add_epi32(v_smooth_acc).cast_unsigned() as usize,
            _mm512_reduce_add_epi32(v_sharp_acc).cast_unsigned() as usize,
            _mm512_reduce_add_epi32(v_runs_acc).cast_unsigned() as usize,
        )
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `r0` and `r1` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn has_chroma_bleed_2x2_row_pair_impl(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> bool {
    let w2 = tw & !1;
    if w2 < 16 {
        // SAFETY: Caller guarantees `r0` and `r1` are each valid for `tw >= w2` reads.
        return unsafe { has_chroma_bleed_2x2_row_pair_scalar(r0, r1, w2) };
    }
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and `r0`/`r1` valid for
    // `tw >= w2 >= 16` reads; every 16-pixel (`64 B`) load at `x` (`x + 16 <= w2`)
    // or `w2 - 16` stays strictly inside `[0..w2)`. Because `w2` is even,
    // `w2 - 16` is even and stays aligned to the `2x2` block grid.
    unsafe {
        let m_br = _mm512_set1_epi32(0x00FF_00FF);
        let shuf_g = _mm512_broadcast_i32x4(_mm_setr_epi8(
            1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1,
        ));
        let shuf_swap16 = _mm512_broadcast_i32x4(_mm_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        ));
        let vth = _mm512_set1_epi32(
            (i32::from(CHROMA_BLEED_V_THRESH - 1) << 16) | i32::from(CHROMA_BLEED_U_THRESH - 1),
        );
        let check_16px = |p0: __m512i, p1: __m512i| -> u32 {
            let c0 = _mm512_sub_epi16(_mm512_and_si512(p0, m_br), _mm512_shuffle_epi8(p0, shuf_g));
            let c1 = _mm512_sub_epi16(_mm512_and_si512(p1, m_br), _mm512_shuffle_epi8(p1, shuf_g));
            let uv0 = _mm512_sub_epi16(
                _mm512_add_epi16(_mm512_add_epi16(c0, c0), c0),
                _mm512_shuffle_epi8(c0, shuf_swap16),
            );
            let uv1 = _mm512_sub_epi16(
                _mm512_add_epi16(_mm512_add_epi16(c1, c1), c1),
                _mm512_shuffle_epi8(c1, shuf_swap16),
            );
            let vmin = _mm512_min_epi16(uv0, uv1);
            let vmax = _mm512_max_epi16(uv0, uv1);
            let bmin = _mm512_min_epi16(vmin, _mm512_shuffle_epi32::<0xB1>(vmin));
            let bmax = _mm512_max_epi16(vmax, _mm512_shuffle_epi32::<0xB1>(vmax));
            _mm512_cmpgt_epi16_mask(_mm512_sub_epi16(bmax, bmin), vth)
        };

        let mut x = 0usize;
        while x + 16 <= w2 {
            let mask = check_16px(
                _mm512_loadu_si512(r0.add(x).cast::<__m512i>()),
                _mm512_loadu_si512(r1.add(x).cast::<__m512i>()),
            );
            if mask != 0 {
                return true;
            }
            x += 16;
        }
        if x < w2 {
            let mask = check_16px(
                _mm512_loadu_si512(r0.add(w2 - 16).cast::<__m512i>()),
                _mm512_loadu_si512(r1.add(w2 - 16).cast::<__m512i>()),
            );
            return mask != 0;
        }
        false
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `row_ptr` is valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn scan_guillotine_strip_row_impl(
    row_ptr: *const Vec4u8,
    tw: usize,
    shift: u32,
    sx_sm: &mut [u16; 16],
    sx_mid: &mut [u16; 16],
    sx_sh: &mut [u16; 16],
) -> (usize, usize, usize, usize) {
    assert!((2..=128).contains(&tw) && (shift == 3 || shift == 4));
    if tw < 17 {
        // SAFETY: Caller guarantees `row_ptr` valid for `tw` reads.
        return unsafe {
            scan_guillotine_strip_row_scalar(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh)
        };
    }
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and `row_ptr` valid for
    // `tw >= 17` pixels; every 16-pixel (`64 B`) load at `x - 1` and `x`
    // (`1 <= x <= tw - 16`) stays strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm512_set1_epi32(0x00FF_FFFF);
        let v_smooth = _mm512_set1_epi8(BIMODAL_SMOOTH_MAX_DELTA.cast_signed());
        let v_sharp_m1 = _mm512_set1_epi8((BIMODAL_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm512_setzero_si512();

        let eval_16px = |a: __m512i, b: __m512i| -> (u16, u16) {
            let diff = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_max_epu8(a, b), _mm512_min_epu8(a, b)),
                mask_rgb,
            );
            let sm = _mm512_cmpeq_epi32_mask(_mm512_subs_epu8(diff, v_smooth), zero);
            let sh = _mm512_cmpneq_epi32_mask(_mm512_subs_epu8(diff, v_sharp_m1), zero);
            (sm, sh)
        };

        // Prefix `x = 1..16` (15 pairs): bits 0..7 -> strip 0, bits 7..15 -> strip `8 >> shift`.
        let (sm0, sh0) = eval_16px(
            _mm512_loadu_si512(row_ptr.cast::<__m512i>()),
            _mm512_loadu_si512(row_ptr.add(1).cast::<__m512i>()),
        );
        let sm = sm0 & 0x7FFF;
        let sh = sh0 & 0x7FFF;
        let mid = (!(sm0 | sh0)) & 0x7FFF;
        let bx_hi0 = 8usize >> shift;
        sx_sm[0] += (sm & 0x7F).count_ones() as u16;
        sx_mid[0] += (mid & 0x7F).count_ones() as u16;
        sx_sh[0] += (sh & 0x7F).count_ones() as u16;
        sx_sm[bx_hi0] += (sm >> 7).count_ones() as u16;
        sx_mid[bx_hi0] += (mid >> 7).count_ones() as u16;
        sx_sh[bx_hi0] += (sh >> 7).count_ones() as u16;
        let mut row_sm = sm.count_ones() as usize;
        let mut row_mid = mid.count_ones() as usize;
        let mut row_sh = sh.count_ones() as usize;
        let mut row_runs = (sh & !(sh << 1)).count_ones() as usize;
        let mut prev_sh = (sh >> 14) & 1;

        let mut x = 16usize;
        while x + 16 <= tw {
            let (sm_m, sh_m) = eval_16px(
                _mm512_loadu_si512(row_ptr.add(x - 1).cast::<__m512i>()),
                _mm512_loadu_si512(row_ptr.add(x).cast::<__m512i>()),
            );
            let mid_m = !(sm_m | sh_m);
            let bx0 = x >> shift;
            let bx1 = (x + 8) >> shift;
            sx_sm[bx0] += (sm_m & 0xFF).count_ones() as u16;
            sx_mid[bx0] += (mid_m & 0xFF).count_ones() as u16;
            sx_sh[bx0] += (sh_m & 0xFF).count_ones() as u16;
            sx_sm[bx1] += (sm_m >> 8).count_ones() as u16;
            sx_mid[bx1] += (mid_m >> 8).count_ones() as u16;
            sx_sh[bx1] += (sh_m >> 8).count_ones() as u16;
            row_sm += sm_m.count_ones() as usize;
            row_mid += mid_m.count_ones() as usize;
            row_sh += sh_m.count_ones() as usize;
            row_runs += (sh_m & !((sh_m << 1) | prev_sh)).count_ones() as usize;
            prev_sh = sh_m >> 15;
            x += 16;
        }

        if x < tw {
            let drop_bits = 16 - (tw - x);
            let (sm_raw, sh_raw) = eval_16px(
                _mm512_loadu_si512(row_ptr.add(tw - 17).cast::<__m512i>()),
                _mm512_loadu_si512(row_ptr.add(tw - 16).cast::<__m512i>()),
            );
            let sm_m = sm_raw >> drop_bits;
            let sh_m = sh_raw >> drop_bits;
            let mid_m = (!(sm_raw | sh_raw)) >> drop_bits;
            let bx0 = x >> shift;
            let bx1 = (x + 8) >> shift;
            sx_sm[bx0] += (sm_m & 0xFF).count_ones() as u16;
            sx_mid[bx0] += (mid_m & 0xFF).count_ones() as u16;
            sx_sh[bx0] += (sh_m & 0xFF).count_ones() as u16;
            sx_sm[bx1] += (sm_m >> 8).count_ones() as u16;
            sx_mid[bx1] += (mid_m >> 8).count_ones() as u16;
            sx_sh[bx1] += (sh_m >> 8).count_ones() as u16;
            row_sm += sm_m.count_ones() as usize;
            row_mid += mid_m.count_ones() as usize;
            row_sh += sh_m.count_ones() as usize;
            row_runs += (sh_m & !((sh_m << 1) | prev_sh)).count_ones() as usize;
        }

        (row_sm, row_mid, row_sh, row_runs)
    }
}

/// # Safety
/// Caller must guarantee `avx512bw,avx512vl,avx512vbmi` support and satisfy
/// `packed_row` / `STREAM` alignment preconditions of
/// [`PaletteKernel::decode_palette_8bpp_row`].
#[inline(always)]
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
        unsafe { simd_bytes::validate_palette_indices::<Avx512Bytes>(n_colors, packed) }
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
    fn scan_bimodal_row(self, row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { scan_bimodal_row_impl(row) }
    }

    #[inline(always)]
    unsafe fn has_chroma_bleed_2x2_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> bool {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller guarantees `r0` and `r1` are valid for `tw`.
        unsafe { has_chroma_bleed_2x2_row_pair_impl(r0, r1, tw) }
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller guarantees `row_ptr` valid for `tw` reads.
        unsafe { scan_guillotine_strip_row_impl(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh) }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `r0` and `r1` are each valid for `tw` consecutive initialized `Vec4u8` reads.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `dst` is valid for 28 consecutive writable bytes.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `src` is valid for 28 consecutive initialized readable bytes.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `rem_b <= 28` and `off + rem_b <= src.len()`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `len <= 144`, `src` is valid for `len` readable bytes, and `dst` is valid for `len` writable bytes.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `col_ptr` is valid for 176 writable bytes and `start < col_b <= 144`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `col_ptr` is valid for 176 writable bytes and `bh < pad_h <= 48`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `1 <= bh <= pad_h <= 48`, `src_base` is valid for `bh` rows of `tw` pixels at `stride_px`, `tmpl_row` (when `Some`) is valid for `tw` reads, `mask_out.len() == tw.div_ceil(8)`, and `dst.len() >= tw * pad_h * 3`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `1 <= bh <= pad_h <= 48`, `mask_in` has trailing bits zeroed with `src.len() >= active_cols * pad_h * 3`, `dst_base` is valid for exclusive writes to `bh` rows of `tw` pixels at `stride_px`, and `tmpl_row` (when `Some`) is valid for `tw` initialized reads disjoint from `dst_base`.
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn transpose_8x8_u32_avx512(r: &mut [__m256i; 8]) {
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

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn ctx8_32x16_avx512(gs: __m512i) -> __m256i {
    let one = _mm512_set1_epi16(1);
    let mut c = _mm512_setzero_si512();
    c = _mm512_mask_add_epi16(
        c,
        _mm512_cmpgt_epi16_mask(gs, _mm512_setzero_si512()),
        c,
        one,
    );
    c = _mm512_mask_add_epi16(c, _mm512_cmpgt_epi16_mask(gs, _mm512_set1_epi16(2)), c, one);
    c = _mm512_mask_add_epi16(c, _mm512_cmpgt_epi16_mask(gs, _mm512_set1_epi16(5)), c, one);
    c = _mm512_mask_add_epi16(
        c,
        _mm512_cmpgt_epi16_mask(gs, _mm512_set1_epi16(11)),
        c,
        one,
    );
    c = _mm512_mask_add_epi16(
        c,
        _mm512_cmpgt_epi16_mask(gs, _mm512_set1_epi16(23)),
        c,
        one,
    );
    c = _mm512_mask_add_epi16(
        c,
        _mm512_cmpgt_epi16_mask(gs, _mm512_set1_epi16(47)),
        c,
        one,
    );
    c = _mm512_mask_add_epi16(
        c,
        _mm512_cmpgt_epi16_mask(gs, _mm512_set1_epi16(95)),
        c,
        one,
    );
    _mm512_cvtepi16_epi8(c)
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn ctx8_8x16_avx512(gs: __m128i) -> __m128i {
    let mut c = _mm_setzero_si128();
    c = _mm_sub_epi16(c, _mm_cmpgt_epi16(gs, _mm_setzero_si128()));
    c = _mm_sub_epi16(c, _mm_cmpgt_epi16(gs, _mm_set1_epi16(2)));
    c = _mm_sub_epi16(c, _mm_cmpgt_epi16(gs, _mm_set1_epi16(5)));
    c = _mm_sub_epi16(c, _mm_cmpgt_epi16(gs, _mm_set1_epi16(11)));
    c = _mm_sub_epi16(c, _mm_cmpgt_epi16(gs, _mm_set1_epi16(23)));
    c = _mm_sub_epi16(c, _mm_cmpgt_epi16(gs, _mm_set1_epi16(47)));
    c = _mm_sub_epi16(c, _mm_cmpgt_epi16(gs, _mm_set1_epi16(95)));
    c
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn strip_rans_bgra_to_planes_avx512(
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    planes: &mut [[u8; MAX_PLANE_BYTES]; 3],
) {
    if !tw.is_multiple_of(8) || !th.is_multiple_of(BANDS) {
        bgra_to_planes_scalar(img, x0, y0, tw, th, planes);
        return;
    }
    let bh = th / BANDS;
    assert!(bh <= MAX_BH && tw <= MAX_PW);
    let shuf_b = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let shuf_g = _mm256_setr_epi8(
        1, 5, 9, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 5, 9, 13, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let shuf_r = _mm256_setr_epi8(
        2, 6, 10, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 6, 10, 14, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let p0 = planes[0].as_mut_ptr();
    let p1 = planes[1].as_mut_ptr();
    let p2 = planes[2].as_mut_ptr();
    for dy in 0..bh {
        let row_base = dy * tw * BANDS;
        for bx in (0..tw).step_by(8) {
            let mut r = [_mm256_setzero_si256(); 8];
            for (b, slot) in r.iter_mut().enumerate() {
                let row = img.sub_row(y0 + b * bh + dy, x0 + bx, 8);
                // SAFETY: `row.len() == 8` `Vec4u8` (`32` bytes).
                *slot = unsafe { _mm256_loadu_si256(row.ptr().cast()) };
            }
            transpose_8x8_u32_avx512(&mut r);
            for (k, &px) in r.iter().enumerate() {
                let pb = _mm256_shuffle_epi8(px, shuf_b);
                let pg = _mm256_shuffle_epi8(px, shuf_g);
                let pr = _mm256_shuffle_epi8(px, shuf_r);
                let g8 = u64::from(_mm256_cvtsi256_si32(pg) as u32)
                    | (u64::from(_mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(pg)) as u32)
                        << 32);
                let b8 = u64::from(_mm256_cvtsi256_si32(pb) as u32)
                    | (u64::from(_mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(pb)) as u32)
                        << 32);
                let r8 = u64::from(_mm256_cvtsi256_si32(pr) as u32)
                    | (u64::from(_mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(pr)) as u32)
                        << 32);
                let vg = _mm_cvtsi64_si128(g8 as i64);
                let vb = _mm_sub_epi8(_mm_cvtsi64_si128(b8 as i64), vg);
                let vr = _mm_sub_epi8(_mm_cvtsi64_si128(r8 as i64), vg);
                let dst = row_base + (bx + k) * BANDS;
                // SAFETY: `dst + 8 <= MAX_PLANE_BYTES`.
                unsafe {
                    _mm_storel_epi64(p0.add(dst).cast(), vg);
                    _mm_storel_epi64(p1.add(dst).cast(), vb);
                    _mm_storel_epi64(p2.add(dst).cast(), vr);
                }
            }
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn compute_row_north_ctx8_avx512(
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
            let v3 = _mm256_set1_epi8(3);
            for off in (0..row_len).step_by(32) {
                // SAFETY: `row_len` is a multiple of 32 and `off + 32 <= ctx_out.len()`.
                unsafe { _mm256_storeu_si256(out_ptr.add(off).cast(), v3) };
            }
            return;
        }
        let aeg_ptr = aeg_plane.as_ptr();
        for x in (0..pw).step_by(4) {
            // SAFETY: `x + 4 <= pw <= MAX_PW`, so `(x + 4) * 8 <= MAX_PLANE_BYTES` and `ctx_out.len()`.
            unsafe {
                let eg = _mm512_cvtepu8_epi16(_mm256_loadu_si256(aeg_ptr.add(x * BANDS).cast()));
                _mm256_storeu_si256(out_ptr.add(x * BANDS).cast(), ctx8_32x16_avx512(eg));
            }
        }
        return;
    }

    // SAFETY: `1 <= dy < MAX_BH` and `pw <= MAX_PW`, so all offsets stay inside `MAX_PLANE_BYTES`.
    unsafe {
        let ch_prev = ch_plane.as_ptr().add((dy - 1) * row_len);
        let ae_prev = ae_plane.as_ptr().add((dy - 1) * row_len);
        let aeg_cur = aeg_plane.as_ptr().add(dy * row_len);
        {
            let (vn, vnw, vne) = if c == 0 {
                let n = _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_prev.cast()));
                (
                    n,
                    n,
                    _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_prev.add(8).cast())),
                )
            } else {
                let n = _mm_cvtepi8_epi16(_mm_loadl_epi64(ch_prev.cast()));
                (
                    n,
                    n,
                    _mm_cvtepi8_epi16(_mm_loadl_epi64(ch_prev.add(8).cast())),
                )
            };
            let en = _mm_cvtepu8_epi16(_mm_loadl_epi64(ae_prev.cast()));
            let ene = _mm_cvtepu8_epi16(_mm_loadl_epi64(ae_prev.add(8).cast()));
            let mut g = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_abs_epi16(_mm_sub_epi16(vn, vnw)),
                    _mm_abs_epi16(_mm_sub_epi16(vne, vn)),
                ),
                _mm_add_epi16(en, _mm_srli_epi16::<1>(_mm_add_epi16(en, ene))),
            );
            if c > 0 {
                let eg = _mm_cvtepu8_epi16(_mm_loadl_epi64(aeg_cur.cast()));
                g = _mm_add_epi16(g, _mm_slli_epi16::<1>(eg));
            }
            let cx = ctx8_8x16_avx512(_mm_srli_epi16::<1>(g));
            _mm_storel_epi64(out_ptr.cast(), _mm_packus_epi16(cx, cx));
        }

        let mut x = 1usize;
        while x + 4 < pw {
            let (vn, vnw, vne) = if c == 0 {
                (
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256(ch_prev.add(x * BANDS).cast())),
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256(ch_prev.add((x - 1) * BANDS).cast())),
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256(ch_prev.add((x + 1) * BANDS).cast())),
                )
            } else {
                (
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(ch_prev.add(x * BANDS).cast())),
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(ch_prev.add((x - 1) * BANDS).cast())),
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(ch_prev.add((x + 1) * BANDS).cast())),
                )
            };
            let en = _mm512_cvtepu8_epi16(_mm256_loadu_si256(ae_prev.add(x * BANDS).cast()));
            let enw = _mm512_cvtepu8_epi16(_mm256_loadu_si256(ae_prev.add((x - 1) * BANDS).cast()));
            let ene = _mm512_cvtepu8_epi16(_mm256_loadu_si256(ae_prev.add((x + 1) * BANDS).cast()));
            let mut g = _mm512_add_epi16(
                _mm512_add_epi16(
                    _mm512_abs_epi16(_mm512_sub_epi16(vn, vnw)),
                    _mm512_abs_epi16(_mm512_sub_epi16(vne, vn)),
                ),
                _mm512_add_epi16(en, _mm512_srli_epi16::<1>(_mm512_add_epi16(enw, ene))),
            );
            if c > 0 {
                let eg = _mm512_cvtepu8_epi16(_mm256_loadu_si256(aeg_cur.add(x * BANDS).cast()));
                g = _mm512_add_epi16(g, _mm512_slli_epi16::<1>(eg));
            }
            _mm256_storeu_si256(
                out_ptr.add(x * BANDS).cast(),
                ctx8_32x16_avx512(_mm512_srli_epi16::<1>(g)),
            );
            x += 4;
        }

        while x < pw {
            let xm = x - 1;
            let xp = (x + 1).min(pw - 1);
            let (vn, vnw, vne) = if c == 0 {
                (
                    _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_prev.add(x * BANDS).cast())),
                    _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_prev.add(xm * BANDS).cast())),
                    _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_prev.add(xp * BANDS).cast())),
                )
            } else {
                (
                    _mm_cvtepi8_epi16(_mm_loadl_epi64(ch_prev.add(x * BANDS).cast())),
                    _mm_cvtepi8_epi16(_mm_loadl_epi64(ch_prev.add(xm * BANDS).cast())),
                    _mm_cvtepi8_epi16(_mm_loadl_epi64(ch_prev.add(xp * BANDS).cast())),
                )
            };
            let en = _mm_cvtepu8_epi16(_mm_loadl_epi64(ae_prev.add(x * BANDS).cast()));
            let enw = _mm_cvtepu8_epi16(_mm_loadl_epi64(ae_prev.add(xm * BANDS).cast()));
            let ene = _mm_cvtepu8_epi16(_mm_loadl_epi64(ae_prev.add(xp * BANDS).cast()));
            let mut g = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_abs_epi16(_mm_sub_epi16(vn, vnw)),
                    _mm_abs_epi16(_mm_sub_epi16(vne, vn)),
                ),
                _mm_add_epi16(en, _mm_srli_epi16::<1>(_mm_add_epi16(enw, ene))),
            );
            if c > 0 {
                let eg = _mm_cvtepu8_epi16(_mm_loadl_epi64(aeg_cur.add(x * BANDS).cast()));
                g = _mm_add_epi16(g, _mm_slli_epi16::<1>(eg));
            }
            let cx = ctx8_8x16_avx512(_mm_srli_epi16::<1>(g));
            _mm_storel_epi64(out_ptr.add(x * BANDS).cast(), _mm_packus_epi16(cx, cx));
            x += 1;
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn strip_rans_forward_med_and_ctx_avx512(
    bh: usize,
    pw: usize,
    sc: &mut StripRansEncScratch,
) -> [usize; 3] {
    assert!(bh <= MAX_BH && pw >= 4 && pw.is_multiple_of(4) && pw <= MAX_PW);
    let row_len = pw * BANDS;
    let v_zero128 = _mm_setzero_si128();
    let v_zero256 = _mm256_setzero_si256();
    let v_31_8 = _mm_set1_epi8(ESC_SYM as i8);

    let mut epos_g = 0usize;
    let ch_g = sc.planes[0].as_ptr();
    let sym_g = sc.sym_buf[0].as_mut_ptr();
    let aeg_mut = sc.abs_err_g.as_mut_ptr();
    let esc_g = sc.esc_buf[0].as_mut_ptr();
    for dy in 0..bh {
        let mut vw = v_zero128;
        let mut vnw = v_zero128;
        let row_cur = dy * row_len;
        let row_prv = if dy > 0 { (dy - 1) * row_len } else { 0 };
        for x in 0..pw {
            let off = row_cur + x * BANDS;
            // SAFETY: `off + 8 <= MAX_PLANE_BYTES` and `epos_g + 8 < MAX_ESC_BUF_BYTES`.
            unsafe {
                let vcur = _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_g.add(off).cast()));
                let vn = if dy > 0 {
                    _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_g.add(row_prv + x * BANDS).cast()))
                } else {
                    v_zero128
                };
                let vpred = if dy == 0 {
                    vw
                } else if x == 0 {
                    vn
                } else {
                    let mn = _mm_min_epi16(vw, vn);
                    let mx = _mm_max_epi16(vw, vn);
                    let gr = _mm_sub_epi16(_mm_add_epi16(vw, vn), vnw);
                    _mm_min_epi16(_mm_max_epi16(gr, mn), mx)
                };
                let vres = _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(_mm_sub_epi16(vcur, vpred)));
                let vabs = _mm_abs_epi16(vres);
                let vu = _mm_xor_si128(_mm_slli_epi16::<1>(vres), _mm_srai_epi16::<15>(vres));
                let u8v = _mm_packus_epi16(vu, vu);
                let sym8 = _mm_min_epu8(u8v, v_31_8);
                _mm_storel_epi64(sym_g.add(off).cast(), sym8);
                let emask8 = (_mm_movemask_epi8(_mm_cmpeq_epi8(sym8, v_31_8)) & 0xFF) as usize;
                if emask8 != 0 {
                    _mm_storel_epi64(
                        esc_g.add(epos_g).cast(),
                        _mm_shuffle_epi8(
                            u8v,
                            _mm_loadl_epi64(TABLES.enc_esc_shuf8[emask8].as_ptr().cast()),
                        ),
                    );
                    epos_g += usize::from(TABLES.popcnt[emask8]);
                }
                _mm_storel_epi64(aeg_mut.add(off).cast(), _mm_packus_epi16(vabs, vabs));
                vnw = vn;
                vw = vcur;
            }
        }
    }

    let mut epos_b = 0usize;
    let mut epos_r = 0usize;
    let ch_b = sc.planes[1].as_ptr();
    let ch_r = sc.planes[2].as_ptr();
    let sym_b = sc.sym_buf[1].as_mut_ptr();
    let sym_r = sc.sym_buf[2].as_mut_ptr();
    let aeb_mut = sc.abs_err_b.as_mut_ptr();
    let aer_mut = sc.abs_err_r.as_mut_ptr();
    let esc_b = sc.esc_buf[1].as_mut_ptr();
    let esc_r = sc.esc_buf[2].as_mut_ptr();
    for dy in 0..bh {
        let mut vw = v_zero256;
        let mut vnw = v_zero256;
        let row_cur = dy * row_len;
        let row_prv = if dy > 0 { (dy - 1) * row_len } else { 0 };
        for x in 0..pw {
            let off = row_cur + x * BANDS;
            // SAFETY: `off + 8 <= MAX_PLANE_BYTES` and `epos_{b,r} + 8 < MAX_ESC_BUF_BYTES`.
            unsafe {
                let cb = _mm_loadl_epi64(ch_b.add(off).cast());
                let cr = _mm_loadl_epi64(ch_r.add(off).cast());
                let vcur = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(cb, cr));
                let vn = if dy > 0 {
                    let poff = row_prv + x * BANDS;
                    let nb = _mm_loadl_epi64(ch_b.add(poff).cast());
                    let nr = _mm_loadl_epi64(ch_r.add(poff).cast());
                    _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(nb, nr))
                } else {
                    v_zero256
                };
                let vpred = if dy == 0 {
                    vw
                } else if x == 0 {
                    vn
                } else {
                    let mn = _mm256_min_epi16(vw, vn);
                    let mx = _mm256_max_epi16(vw, vn);
                    let gr = _mm256_sub_epi16(_mm256_add_epi16(vw, vn), vnw);
                    _mm256_min_epi16(_mm256_max_epi16(gr, mn), mx)
                };
                let vres =
                    _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(_mm256_sub_epi16(vcur, vpred)));
                let vabs = _mm256_abs_epi16(vres);
                let vu =
                    _mm256_xor_si256(_mm256_slli_epi16::<1>(vres), _mm256_srai_epi16::<15>(vres));
                let u8v = _mm_packus_epi16(
                    _mm256_castsi256_si128(vu),
                    _mm256_extracti128_si256::<1>(vu),
                );
                let sym8 = _mm_min_epu8(u8v, v_31_8);
                _mm_storel_epi64(sym_b.add(off).cast(), sym8);
                _mm_storel_epi64(sym_r.add(off).cast(), _mm_srli_si128::<8>(sym8));
                let emask16 = _mm_movemask_epi8(_mm_cmpeq_epi8(sym8, v_31_8)) as usize;
                if emask16 != 0 {
                    let lo_m = emask16 & 0xFF;
                    let hi_m = (emask16 >> 8) & 0xFF;
                    if lo_m != 0 {
                        _mm_storel_epi64(
                            esc_b.add(epos_b).cast(),
                            _mm_shuffle_epi8(
                                u8v,
                                _mm_loadl_epi64(TABLES.enc_esc_shuf8[lo_m].as_ptr().cast()),
                            ),
                        );
                        epos_b += usize::from(TABLES.popcnt[lo_m]);
                    }
                    if hi_m != 0 {
                        let u8_hi = _mm_srli_si128::<8>(u8v);
                        _mm_storel_epi64(
                            esc_r.add(epos_r).cast(),
                            _mm_shuffle_epi8(
                                u8_hi,
                                _mm_loadl_epi64(TABLES.enc_esc_shuf8[hi_m].as_ptr().cast()),
                            ),
                        );
                        epos_r += usize::from(TABLES.popcnt[hi_m]);
                    }
                }
                let a8 = _mm_packus_epi16(
                    _mm256_castsi256_si128(vabs),
                    _mm256_extracti128_si256::<1>(vabs),
                );
                _mm_storel_epi64(aeb_mut.add(off).cast(), a8);
                _mm_storel_epi64(aer_mut.add(off).cast(), _mm_srli_si128::<8>(a8));
                vnw = vn;
                vw = vcur;
            }
        }
    }

    for c in 0..3 {
        let ae_src = match c {
            0 => &sc.abs_err_g,
            1 => &sc.abs_err_b,
            _ => &sc.abs_err_r,
        };
        for dy in 0..bh {
            let off = dy * row_len;
            compute_row_north_ctx8_avx512(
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

    [epos_g, epos_b, epos_r]
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `cp` and `sp` are valid for 8 readable bytes (`ctx < 8`, `sym < 32`), `enc_rcp` and `enc_fs` each point to 256 initialized `u32`s, and `*rp_ptr` has at least 8 writable `u16` elements preceding it.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn rans8_enc_step_avx512(
    v_st: &mut __m256i,
    rp_ptr: &mut *mut u16,
    enc_rcp: *const u32,
    enc_fs: *const u32,
    cp: *const u8,
    sp: *const u8,
) {
    let mut r_arr = [0u32; 8];
    let mut fs_arr = [0u32; 8];
    // SAFETY: Caller guarantees `cp`/`sp` valid for 8 bytes (`ctx < 8`, `sym < 32`),
    // `enc_rcp`/`enc_fs` have 256 entries, and `rp_ptr` has `>= 8` writable `u16`s below it.
    unsafe {
        for b in 0..8 {
            let key = (usize::from(*cp.add(b)) << 5) | usize::from(*sp.add(b));
            r_arr[b] = *enc_rcp.add(key);
            fs_arr[b] = *enc_fs.add(key);
        }
        let v_rcp = _mm256_loadu_si256(r_arr.as_ptr().cast());
        let v_fs = _mm256_loadu_si256(fs_arr.as_ptr().cast());
        let v_freq = _mm256_and_si256(v_fs, _mm256_set1_epi32(0x3FF));
        let v_start = _mm256_and_si256(_mm256_srli_epi32::<10>(v_fs), _mm256_set1_epi32(0x1FF));
        let v_sh = _mm256_srli_epi32::<19>(v_fs);

        let mut v_x = *v_st;
        let v_xmax = _mm256_slli_epi32::<22>(v_freq);
        let k_need = _mm256_cmpgt_epi32_mask(v_x, _mm256_sub_epi32(v_xmax, _mm256_set1_epi32(1)));
        let rmask = usize::from(k_need);
        let lo16 = _mm_packus_epi32(
            _mm_and_si128(_mm256_castsi256_si128(v_x), _mm_set1_epi32(0xFFFF)),
            _mm_and_si128(_mm256_extracti128_si256::<1>(v_x), _mm_set1_epi32(0xFFFF)),
        );
        let shuf = _mm_load_si128(TABLES.enc_shuf_u16_8[rmask].as_ptr().cast());
        _mm_storeu_si128((*rp_ptr).sub(8).cast(), _mm_shuffle_epi8(lo16, shuf));
        *rp_ptr = (*rp_ptr).sub(usize::from(TABLES.popcnt[rmask]));
        v_x = _mm256_mask_blend_epi32(k_need, v_x, _mm256_srli_epi32::<16>(v_x));

        let prod_even = _mm256_mul_epu32(v_x, v_rcp);
        let prod_odd =
            _mm256_mul_epu32(_mm256_srli_epi64::<32>(v_x), _mm256_srli_epi64::<32>(v_rcp));
        let q_hi = _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<32>(prod_even), prod_odd);
        let v_q = _mm256_mask_blend_epi32(
            _mm256_cmpeq_epi32_mask(v_freq, _mm256_set1_epi32(1)),
            _mm256_srlv_epi32(q_hi, v_sh),
            v_x,
        );
        let v_rem = _mm256_sub_epi32(v_x, _mm256_mullo_epi32(v_q, v_freq));
        *v_st = _mm256_add_epi32(
            _mm256_slli_epi32::<{ PROB_BITS as i32 }>(v_q),
            _mm256_add_epi32(v_start, v_rem),
        );
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn strip_rans_encode_32way_avx512(
    n_steps: usize,
    sc: &mut StripRansEncScratch,
) -> ([u32; N_LANES], [usize; N_GROUPS]) {
    assert!(n_steps <= MAX_PLANE_BYTES / N_LANES);
    let mut st0 = _mm256_set1_epi32(RANS_L as i32);
    let mut st1 = _mm256_set1_epi32(RANS_L as i32);
    let mut st2 = _mm256_set1_epi32(RANS_L as i32);
    let mut st3 = _mm256_set1_epi32(RANS_L as i32);
    // SAFETY: `n_steps <= 2048` leaves `>= 16` `u16` words of headroom at the
    // start of each `sc.rans_tmp[g]`.
    unsafe {
        let e0 = sc.rans_tmp[0].as_mut_ptr().add(MAX_GROUP_WORDS);
        let e1 = sc.rans_tmp[1].as_mut_ptr().add(MAX_GROUP_WORDS);
        let e2 = sc.rans_tmp[2].as_mut_ptr().add(MAX_GROUP_WORDS);
        let e3 = sc.rans_tmp[3].as_mut_ptr().add(MAX_GROUP_WORDS);
        let (mut rp0, mut rp1, mut rp2, mut rp3) = (e0, e1, e2, e3);
        for c in (0..3).rev() {
            let sp = sc.sym_buf[c].as_ptr();
            let cp = sc.ctx_buf[c].as_ptr();
            let rcp = sc.enc_rcp[c].as_ptr();
            let fs = sc.enc_fs[c].as_ptr();
            for step in (0..n_steps).rev() {
                let base = step * N_LANES;
                rans8_enc_step_avx512(&mut st0, &mut rp0, rcp, fs, cp.add(base), sp.add(base));
                rans8_enc_step_avx512(
                    &mut st1,
                    &mut rp1,
                    rcp,
                    fs,
                    cp.add(base + 8),
                    sp.add(base + 8),
                );
                rans8_enc_step_avx512(
                    &mut st2,
                    &mut rp2,
                    rcp,
                    fs,
                    cp.add(base + 16),
                    sp.add(base + 16),
                );
                rans8_enc_step_avx512(
                    &mut st3,
                    &mut rp3,
                    rcp,
                    fs,
                    cp.add(base + 24),
                    sp.add(base + 24),
                );
            }
        }
        let mut states = [0u32; N_LANES];
        _mm256_storeu_si256(states.as_mut_ptr().cast(), st0);
        _mm256_storeu_si256(states.as_mut_ptr().add(8).cast(), st1);
        _mm256_storeu_si256(states.as_mut_ptr().add(16).cast(), st2);
        _mm256_storeu_si256(states.as_mut_ptr().add(24).cast(), st3);
        let counts = [
            e0.offset_from(rp0) as usize,
            e1.offset_from(rp1) as usize,
            e2.offset_from(rp2) as usize,
            e3.offset_from(rp3) as usize,
        ];
        (states, counts)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[cold]
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn rans8_dec_refill_tail_avx512(
    st: __m256i,
    k_need: u8,
    stream: &[u8],
    pos: &mut usize,
    truncated: &mut bool,
) -> __m256i {
    let rmask = usize::from(k_need);
    let need_bytes = usize::from(TABLES.popcnt[rmask]) * 2;
    let rem = stream.len().saturating_sub(*pos);
    if need_bytes > rem {
        *truncated = true;
        return st;
    }
    let mut tmp = [0u8; 16];
    tmp[..need_bytes].copy_from_slice(&stream[*pos..*pos + need_bytes]);
    *pos += need_bytes;
    // SAFETY: `tmp` is 16 bytes and `TABLES.dec_shuf_u16_8[rmask]` is 16-byte aligned.
    unsafe {
        let raw16 = _mm_loadu_si128(tmp.as_ptr().cast());
        let shuf = _mm_load_si128(TABLES.dec_shuf_u16_8[rmask].as_ptr().cast());
        let vals32 = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(raw16, shuf));
        _mm256_mask_blend_epi32(
            k_need,
            st,
            _mm256_or_si256(_mm256_slli_epi32::<16>(st), vals32),
        )
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and every lane of `v_ctx` is in `0..8` so lookup indices stay within `clut`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn rans8_dec_step_avx512(
    v_st: &mut __m256i,
    stream: &[u8],
    pos: &mut usize,
    truncated: &mut bool,
    clut: &[u32; N_CTX * PROB_SCALE],
    v_ctx: __m256i,
    v_prob_mask: __m256i,
    v_freq_mask: __m256i,
    v_rans_l: __m256i,
) -> __m256i {
    let v_idx = _mm256_or_si256(
        _mm256_slli_epi32::<{ PROB_BITS as i32 }>(v_ctx),
        _mm256_and_si256(*v_st, v_prob_mask),
    );
    let mut id = [0u32; 8];
    let mut en = [0u32; 8];
    // SAFETY: Every lane of `v_ctx` is in `0..8` and `v_st & 511` is in `0..512`,
    // so every index `id[k] < 4096 == clut.len()`.
    unsafe {
        _mm256_storeu_si256(id.as_mut_ptr().cast(), v_idx);
        let clut_ptr = clut.as_ptr();
        en[0] = *clut_ptr.add(id[0] as usize);
        en[1] = *clut_ptr.add(id[1] as usize);
        en[2] = *clut_ptr.add(id[2] as usize);
        en[3] = *clut_ptr.add(id[3] as usize);
        en[4] = *clut_ptr.add(id[4] as usize);
        en[5] = *clut_ptr.add(id[5] as usize);
        en[6] = *clut_ptr.add(id[6] as usize);
        en[7] = *clut_ptr.add(id[7] as usize);
        let v_ent = _mm256_loadu_si256(en.as_ptr().cast());

        let v_freq = _mm256_and_si256(v_ent, v_freq_mask);
        let v_bias = _mm256_and_si256(_mm256_srli_epi32::<10>(v_ent), v_prob_mask);
        let v_sym = _mm256_srli_epi32::<24>(v_ent);
        let mut st = _mm256_add_epi32(
            _mm256_mullo_epi32(_mm256_srli_epi32::<{ PROB_BITS as i32 }>(*v_st), v_freq),
            v_bias,
        );

        let k_need = _mm256_cmpgt_epi32_mask(v_rans_l, st);
        let rmask = usize::from(k_need);
        if *pos + 16 <= stream.len() {
            let raw16 = _mm_loadu_si128(stream.as_ptr().add(*pos).cast());
            let shuf = _mm_load_si128(TABLES.dec_shuf_u16_8[rmask].as_ptr().cast());
            let vals32 = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(raw16, shuf));
            st = _mm256_mask_blend_epi32(
                k_need,
                st,
                _mm256_or_si256(_mm256_slli_epi32::<16>(st), vals32),
            );
            *pos += usize::from(TABLES.popcnt[rmask]) * 2;
        } else {
            st = rans8_dec_refill_tail_avx512(st, k_need, stream, pos, truncated);
        }
        *v_st = st;
        v_sym
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `(dy + 1) * row_len <= MAX_PLANE_BYTES`, `pw * BANDS == row_len`, `rup` is valid for `row_len` readable bytes, and `ch_mut` and `ae_mut` are disjoint buffers valid for `(dy + 1) * row_len` bytes.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn inv_med_row_avx512<const IS_GREEN: bool>(
    dy: usize,
    pw: usize,
    row_len: usize,
    rup: *const u8,
    ch_mut: *mut u8,
    ae_mut: *mut u8,
) {
    let v_one = _mm_set1_epi16(1);
    let v_zero = _mm_setzero_si128();
    let v_mask_ff = _mm_set1_epi16(0xFF);
    let row_cur = dy * row_len;

    // SAFETY: Caller guarantees `row_cur + pw * BANDS <= MAX_PLANE_BYTES`,
    // `pw >= 4`, and `rup` readable for `pw * BANDS` bytes.
    unsafe {
        if dy == 0 {
            let mut vw = v_zero;
            for x in 0..pw {
                let off = row_cur + x * BANDS;
                let vu = _mm_cvtepu8_epi16(_mm_loadl_epi64(rup.add(x * BANDS).cast()));
                let vres = _mm_xor_si128(
                    _mm_srli_epi16::<1>(vu),
                    _mm_sub_epi16(v_zero, _mm_and_si128(vu, v_one)),
                );
                let vsum = _mm_add_epi16(vw, vres);
                let vcur = if IS_GREEN {
                    _mm_and_si128(vsum, v_mask_ff)
                } else {
                    _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(vsum))
                };
                let c8 = if IS_GREEN {
                    _mm_packus_epi16(vcur, vcur)
                } else {
                    _mm_packs_epi16(vcur, vcur)
                };
                let a8 = _mm_packus_epi16(_mm_abs_epi16(vres), v_zero);
                _mm_storel_epi64(ch_mut.add(off).cast(), c8);
                _mm_storel_epi64(ae_mut.add(off).cast(), a8);
                vw = vcur;
            }
            return;
        }

        let row_prv = (dy - 1) * row_len;
        let vu0 = _mm_cvtepu8_epi16(_mm_loadl_epi64(rup.cast()));
        let vres0 = _mm_xor_si128(
            _mm_srli_epi16::<1>(vu0),
            _mm_sub_epi16(v_zero, _mm_and_si128(vu0, v_one)),
        );
        let vn0 = if IS_GREEN {
            _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_mut.add(row_prv).cast()))
        } else {
            _mm_cvtepi8_epi16(_mm_loadl_epi64(ch_mut.add(row_prv).cast()))
        };
        let vsum0 = _mm_add_epi16(vn0, vres0);
        let vcur0 = if IS_GREEN {
            _mm_and_si128(vsum0, v_mask_ff)
        } else {
            _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(vsum0))
        };
        let c8_0 = if IS_GREEN {
            _mm_packus_epi16(vcur0, vcur0)
        } else {
            _mm_packs_epi16(vcur0, vcur0)
        };
        _mm_storel_epi64(ch_mut.add(row_cur).cast(), c8_0);
        _mm_storel_epi64(
            ae_mut.add(row_cur).cast(),
            _mm_packus_epi16(_mm_abs_epi16(vres0), v_zero),
        );

        let mut vnw = vn0;
        let mut vw = vcur0;
        for x in 1..pw {
            let off = row_cur + x * BANDS;
            let poff = row_prv + x * BANDS;
            let vu = _mm_cvtepu8_epi16(_mm_loadl_epi64(rup.add(x * BANDS).cast()));
            let vres = _mm_xor_si128(
                _mm_srli_epi16::<1>(vu),
                _mm_sub_epi16(v_zero, _mm_and_si128(vu, v_one)),
            );
            let vn = if IS_GREEN {
                _mm_cvtepu8_epi16(_mm_loadl_epi64(ch_mut.add(poff).cast()))
            } else {
                _mm_cvtepi8_epi16(_mm_loadl_epi64(ch_mut.add(poff).cast()))
            };
            let mn = _mm_min_epi16(vw, vn);
            let mx = _mm_max_epi16(vw, vn);
            let gr = _mm_sub_epi16(_mm_add_epi16(vw, vn), vnw);
            let vpred = _mm_min_epi16(_mm_max_epi16(gr, mn), mx);
            let vsum = _mm_add_epi16(vpred, vres);
            let vcur = if IS_GREEN {
                _mm_and_si128(vsum, v_mask_ff)
            } else {
                _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(vsum))
            };
            let c8 = if IS_GREEN {
                _mm_packus_epi16(vcur, vcur)
            } else {
                _mm_packs_epi16(vcur, vcur)
            };
            let a8 = _mm_packus_epi16(_mm_abs_epi16(vres), v_zero);
            _mm_storel_epi64(ch_mut.add(off).cast(), c8);
            _mm_storel_epi64(ae_mut.add(off).cast(), a8);
            vnw = vn;
            vw = vcur;
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn strip_rans_decode_channels_avx512(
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
    let v_prob_mask = _mm256_set1_epi32(PROB_MASK as i32);
    let v_freq_mask = _mm256_set1_epi32(0x3FF);
    let v_rans_l = _mm256_set1_epi32(RANS_L as i32);
    let v_31_8 = _mm256_set1_epi8(ESC_SYM as i8);
    let perm_pack = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    // SAFETY: `init_states` has 32 `u32` elements.
    let (mut st0, mut st1, mut st2, mut st3) = unsafe {
        let p = init_states.as_ptr();
        (
            _mm256_loadu_si256(p.cast()),
            _mm256_loadu_si256(p.add(8).cast()),
            _mm256_loadu_si256(p.add(16).cast()),
            _mm256_loadu_si256(p.add(24).cast()),
        )
    };
    let mut gpos = [0usize; N_GROUPS];
    let mut esc_pos = 0usize;
    let mut truncated = false;

    for (c, &active_mask) in active_masks.iter().enumerate() {
        for dy in 0..bh {
            let ae_src = if c == 0 {
                &sc.abs_err_g
            } else {
                &sc.abs_err_cur
            };
            compute_row_north_ctx8_avx512(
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
                // SAFETY: `base + 32 <= row_len <= MAX_PW * BANDS`, and `esc_pos + 32 <= esc_stream.len()`
                // is checked before the SIMD escape loads.
                unsafe {
                    let cp = ctx_ptr.add(base);
                    let c0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.cast()));
                    let c1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(8).cast()));
                    let c2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(16).cast()));
                    let c3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(24).cast()));
                    let s0 = rans8_dec_step_avx512(
                        &mut st0,
                        group_streams[0],
                        &mut gpos[0],
                        &mut truncated,
                        clut,
                        c0,
                        v_prob_mask,
                        v_freq_mask,
                        v_rans_l,
                    );
                    let s1 = rans8_dec_step_avx512(
                        &mut st1,
                        group_streams[1],
                        &mut gpos[1],
                        &mut truncated,
                        clut,
                        c1,
                        v_prob_mask,
                        v_freq_mask,
                        v_rans_l,
                    );
                    let s2 = rans8_dec_step_avx512(
                        &mut st2,
                        group_streams[2],
                        &mut gpos[2],
                        &mut truncated,
                        clut,
                        c2,
                        v_prob_mask,
                        v_freq_mask,
                        v_rans_l,
                    );
                    let s3 = rans8_dec_step_avx512(
                        &mut st3,
                        group_streams[3],
                        &mut gpos[3],
                        &mut truncated,
                        clut,
                        c3,
                        v_prob_mask,
                        v_freq_mask,
                        v_rans_l,
                    );
                    let p01 = _mm256_packus_epi32(s0, s1);
                    let p23 = _mm256_packus_epi32(s2, s3);
                    let p8 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm_pack);
                    let em32 = _mm256_cmpeq_epi8_mask(p8, v_31_8);
                    let dst = rup.add(base);
                    if em32 == 0 {
                        _mm256_storeu_si256(dst.cast(), p8);
                    } else if esc_pos + 32 <= esc_stream.len() {
                        let m0 = (em32 & 0xFF) as usize;
                        let m1 = ((em32 >> 8) & 0xFF) as usize;
                        let m2 = ((em32 >> 16) & 0xFF) as usize;
                        let m3 = ((em32 >> 24) & 0xFF) as usize;
                        let mut ep = esc_stream.as_ptr().add(esc_pos);
                        let e0 = _mm_shuffle_epi8(
                            _mm_loadl_epi64(ep.cast()),
                            _mm_loadl_epi64(TABLES.dec_esc_shuf8[m0].as_ptr().cast()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m0]));
                        let e1 = _mm_shuffle_epi8(
                            _mm_loadl_epi64(ep.cast()),
                            _mm_loadl_epi64(TABLES.dec_esc_shuf8[m1].as_ptr().cast()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m1]));
                        let e2 = _mm_shuffle_epi8(
                            _mm_loadl_epi64(ep.cast()),
                            _mm_loadl_epi64(TABLES.dec_esc_shuf8[m2].as_ptr().cast()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m2]));
                        let e3 = _mm_shuffle_epi8(
                            _mm_loadl_epi64(ep.cast()),
                            _mm_loadl_epi64(TABLES.dec_esc_shuf8[m3].as_ptr().cast()),
                        );
                        ep = ep.add(usize::from(TABLES.popcnt[m3]));
                        esc_pos = ep.offset_from(esc_stream.as_ptr()) as usize;
                        let e256 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_unpacklo_epi64(e0, e1)),
                            _mm_unpacklo_epi64(e2, e3),
                        );
                        _mm256_storeu_si256(dst.cast(), _mm256_mask_blend_epi8(em32, p8, e256));
                    } else {
                        _mm256_storeu_si256(dst.cast(), p8);
                        unpack_escapes32_checked(
                            std::slice::from_raw_parts_mut(dst, N_LANES),
                            esc_stream,
                            &mut esc_pos,
                        )
                        .location(loc!())?;
                    }
                }
            }
            if truncated {
                bail!("Truncated StripRans rANS group stream.");
            }

            let ch_mut = sc.planes[c].as_mut_ptr();
            let ae_mut = if c == 0 {
                sc.abs_err_g.as_mut_ptr()
            } else {
                sc.abs_err_cur.as_mut_ptr()
            };
            let rup = sc.row_u.as_ptr();
            // SAFETY: `dy < bh <= MAX_BH`, `pw <= MAX_PW`, `row_len == pw * BANDS`,
            // and `rup`, `ch_mut`, `ae_mut` are disjoint arrays inside `sc`.
            unsafe {
                if c == 0 {
                    inv_med_row_avx512::<true>(dy, pw, row_len, rup, ch_mut, ae_mut);
                } else {
                    inv_med_row_avx512::<false>(dy, pw, row_len, rup, ch_mut, ae_mut);
                }
            }
        }
    }

    let mut flat_st = [0u32; N_LANES];
    // SAFETY: `flat_st` has 32 `u32` elements.
    unsafe {
        let p = flat_st.as_mut_ptr();
        _mm256_storeu_si256(p.cast(), st0);
        _mm256_storeu_si256(p.add(8).cast(), st1);
        _mm256_storeu_si256(p.add(16).cast(), st2);
        _mm256_storeu_si256(p.add(24).cast(), st3);
    }
    verify_decode_eos(gpos, group_streams, esc_pos, esc_stream, flat_st)
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and `p0`, `p1`, and `p2` are each valid for `row_base + (bx + 8) * BANDS` readable bytes.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn unpack_8x8_block_avx512(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    row_base: usize,
    bx: usize,
    v_a: __m128i,
) -> [__m256i; 8] {
    let mut r = [_mm256_setzero_si256(); 8];
    for (k, slot) in r.iter_mut().enumerate() {
        let src = row_base + (bx + k) * BANDS;
        // SAFETY: Caller guarantees `src + 8 <= MAX_PLANE_BYTES`.
        let (vg, vbg, vrg) = unsafe {
            (
                _mm_loadl_epi64(p0.add(src).cast()),
                _mm_loadl_epi64(p1.add(src).cast()),
                _mm_loadl_epi64(p2.add(src).cast()),
            )
        };
        let vb = _mm_add_epi8(vbg, vg);
        let vr = _mm_add_epi8(vrg, vg);
        let bg = _mm_unpacklo_epi8(vb, vg);
        let ra = _mm_unpacklo_epi8(vr, v_a);
        *slot = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi16(bg, ra)),
            _mm_unpackhi_epi16(bg, ra),
        );
    }
    transpose_8x8_u32_avx512(&mut r);
    r
}

/// # Safety
/// Caller must ensure the CPU supports `avx512bw`, `avx512vl`, and `avx512vbmi` and when `STREAM` is `true`, every row of `dst` is 32-byte aligned and the caller issues `_mm_sfence` before any subsequent read of `dst`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn strip_rans_planes_to_bgra_avx512<const STREAM: bool>(
    planes: &[[u8; MAX_PLANE_BYTES]; 3],
    const_alpha: u8,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
) {
    let tw = dst.width();
    let th = dst.height();
    if !tw.is_multiple_of(8) || !th.is_multiple_of(BANDS) {
        planes_to_bgra_scalar(planes, const_alpha, dst);
        return;
    }
    let bh = th / BANDS;
    assert!(bh <= MAX_BH && tw <= MAX_PW);
    let v_a = _mm_set1_epi8(const_alpha as i8);
    let p0 = planes[0].as_ptr();
    let p1 = planes[1].as_ptr();
    let p2 = planes[2].as_ptr();
    if STREAM {
        assert!(tw.is_multiple_of(16));
        for dy in 0..bh {
            let row_base = dy * tw * BANDS;
            for bx in (0..tw).step_by(16) {
                // SAFETY: `bx + 16 <= tw <= MAX_PW`, `dy < bh <= MAX_BH`.
                let lo = unsafe { unpack_8x8_block_avx512(p0, p1, p2, row_base, bx, v_a) };
                // SAFETY: `bx + 16 <= tw <= MAX_PW`, `dy < bh <= MAX_BH`.
                let hi = unsafe { unpack_8x8_block_avx512(p0, p1, p2, row_base, bx + 8, v_a) };
                for b in 0..8 {
                    let row_ptr = dst.row_mut(b * bh + dy).as_mut_ptr();
                    let full = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo[b]), hi[b]);
                    // SAFETY: Caller guarantees every row pointer is 64-byte
                    // aligned and `bx * 4` is a multiple of 64 bytes.
                    unsafe { _mm512_stream_si512(row_ptr.add(bx).cast(), full) };
                }
            }
        }
    } else {
        for dy in 0..bh {
            let row_base = dy * tw * BANDS;
            for bx in (0..tw).step_by(8) {
                // SAFETY: `bx + 8 <= tw <= MAX_PW`, `dy < bh <= MAX_BH`.
                let r = unsafe { unpack_8x8_block_avx512(p0, p1, p2, row_base, bx, v_a) };
                for (b, &vec_row) in r.iter().enumerate() {
                    let row_ptr = dst.row_mut(b * bh + dy).as_mut_ptr();
                    // SAFETY: `bx + 8 <= tw`.
                    unsafe { _mm256_storeu_si256(row_ptr.add(bx).cast(), vec_row) };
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { strip_rans_bgra_to_planes_avx512(img, x0, y0, tw, th, planes) };
    }

    #[inline(always)]
    fn strip_rans_forward_med_and_ctx(
        self,
        bh: usize,
        pw: usize,
        sc: &mut StripRansEncScratch,
    ) -> [usize; 3] {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { strip_rans_forward_med_and_ctx_avx512(bh, pw, sc) }
    }

    #[inline(always)]
    fn strip_rans_encode_32way(
        self,
        n_steps: usize,
        sc: &mut StripRansEncScratch,
    ) -> ([u32; N_LANES], [usize; N_GROUPS]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { strip_rans_encode_32way_avx512(n_steps, sc) }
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe {
            strip_rans_decode_channels_avx512(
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support;
        // caller upholds `STREAM` 64-byte alignment.
        unsafe { strip_rans_planes_to_bgra_avx512::<STREAM>(planes, const_alpha, dst) };
    }
}

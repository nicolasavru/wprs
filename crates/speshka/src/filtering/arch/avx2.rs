// Copyright 2024 Google LLC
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

//! AVX2 (`256-bit`) x86_64 row kernels for direct 3-byte `SubGreen(BGR)` AoS
//! filtering, tile unfiltering, and shadow diffing.

use std::arch::x86_64::__m128i;
use std::arch::x86_64::__m256i;
use std::arch::x86_64::_mm_abs_epi16;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_add_epi16;
use std::arch::x86_64::_mm_add_epi32;
use std::arch::x86_64::_mm_add_epi64;
use std::arch::x86_64::_mm_alignr_epi8;
use std::arch::x86_64::_mm_and_si128;
use std::arch::x86_64::_mm_blend_epi32;
use std::arch::x86_64::_mm_cmpeq_epi8;
use std::arch::x86_64::_mm_cmpgt_epi16;
use std::arch::x86_64::_mm_cvtepi8_epi16;
use std::arch::x86_64::_mm_cvtepu8_epi16;
use std::arch::x86_64::_mm_cvtsi32_si128;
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
use std::arch::x86_64::_mm_or_si128;
use std::arch::x86_64::_mm_packs_epi16;
use std::arch::x86_64::_mm_packus_epi16;
use std::arch::x86_64::_mm_packus_epi32;
use std::arch::x86_64::_mm_set_epi8;
use std::arch::x86_64::_mm_set1_epi8;
use std::arch::x86_64::_mm_set1_epi16;
use std::arch::x86_64::_mm_set1_epi32;
use std::arch::x86_64::_mm_setr_epi8;
use std::arch::x86_64::_mm_setzero_si128;
use std::arch::x86_64::_mm_shuffle_epi8;
use std::arch::x86_64::_mm_slli_epi16;
use std::arch::x86_64::_mm_slli_si128;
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
use std::arch::x86_64::_mm_unpacklo_epi32;
use std::arch::x86_64::_mm_unpacklo_epi64;
use std::arch::x86_64::_mm_xor_si128;
use std::arch::x86_64::_mm256_abs_epi8;
use std::arch::x86_64::_mm256_abs_epi16;
use std::arch::x86_64::_mm256_add_epi8;
use std::arch::x86_64::_mm256_add_epi16;
use std::arch::x86_64::_mm256_add_epi32;
use std::arch::x86_64::_mm256_add_epi64;
use std::arch::x86_64::_mm256_alignr_epi8;
use std::arch::x86_64::_mm256_and_si256;
use std::arch::x86_64::_mm256_andnot_si256;
use std::arch::x86_64::_mm256_blend_epi32;
use std::arch::x86_64::_mm256_blendv_epi8;
use std::arch::x86_64::_mm256_blendv_ps;
use std::arch::x86_64::_mm256_broadcastd_epi32;
use std::arch::x86_64::_mm256_broadcastsi128_si256;
use std::arch::x86_64::_mm256_castps_si256;
use std::arch::x86_64::_mm256_castsi128_si256;
use std::arch::x86_64::_mm256_castsi256_ps;
use std::arch::x86_64::_mm256_castsi256_si128;
use std::arch::x86_64::_mm256_cmpeq_epi8;
use std::arch::x86_64::_mm256_cmpeq_epi16;
use std::arch::x86_64::_mm256_cmpeq_epi32;
use std::arch::x86_64::_mm256_cmpgt_epi16;
use std::arch::x86_64::_mm256_cmpgt_epi32;
use std::arch::x86_64::_mm256_cvtepi8_epi16;
use std::arch::x86_64::_mm256_cvtepu8_epi16;
use std::arch::x86_64::_mm256_cvtepu8_epi32;
use std::arch::x86_64::_mm256_cvtepu16_epi32;
use std::arch::x86_64::_mm256_cvtsi256_si32;
use std::arch::x86_64::_mm256_extracti128_si256;
use std::arch::x86_64::_mm256_inserti128_si256;
use std::arch::x86_64::_mm256_loadu_si256;
use std::arch::x86_64::_mm256_madd_epi16;
use std::arch::x86_64::_mm256_maddubs_epi16;
use std::arch::x86_64::_mm256_max_epi16;
use std::arch::x86_64::_mm256_max_epu8;
use std::arch::x86_64::_mm256_max_epu16;
use std::arch::x86_64::_mm256_min_epi16;
use std::arch::x86_64::_mm256_min_epu8;
use std::arch::x86_64::_mm256_min_epu16;
use std::arch::x86_64::_mm256_movemask_epi8;
use std::arch::x86_64::_mm256_movemask_ps;
use std::arch::x86_64::_mm256_mul_epu32;
use std::arch::x86_64::_mm256_mullo_epi32;
use std::arch::x86_64::_mm256_or_si256;
use std::arch::x86_64::_mm256_packs_epi16;
use std::arch::x86_64::_mm256_packus_epi16;
use std::arch::x86_64::_mm256_packus_epi32;
use std::arch::x86_64::_mm256_permute2x128_si256;
use std::arch::x86_64::_mm256_permute4x64_epi64;
use std::arch::x86_64::_mm256_permutevar8x32_epi32;
use std::arch::x86_64::_mm256_sad_epu8;
use std::arch::x86_64::_mm256_set_epi8;
use std::arch::x86_64::_mm256_set_m128i;
use std::arch::x86_64::_mm256_set1_epi8;
use std::arch::x86_64::_mm256_set1_epi16;
use std::arch::x86_64::_mm256_set1_epi32;
use std::arch::x86_64::_mm256_set1_epi64x;
use std::arch::x86_64::_mm256_setr_epi8;
use std::arch::x86_64::_mm256_setr_epi32;
use std::arch::x86_64::_mm256_setr_epi64x;
use std::arch::x86_64::_mm256_setzero_si256;
use std::arch::x86_64::_mm256_shuffle_epi8;
use std::arch::x86_64::_mm256_shuffle_epi32;
use std::arch::x86_64::_mm256_slli_epi16;
use std::arch::x86_64::_mm256_slli_epi32;
use std::arch::x86_64::_mm256_slli_si256;
use std::arch::x86_64::_mm256_sllv_epi32;
use std::arch::x86_64::_mm256_srai_epi16;
use std::arch::x86_64::_mm256_srli_epi16;
use std::arch::x86_64::_mm256_srli_epi32;
use std::arch::x86_64::_mm256_srli_epi64;
use std::arch::x86_64::_mm256_srlv_epi32;
use std::arch::x86_64::_mm256_storeu_si256;
use std::arch::x86_64::_mm256_sub_epi8;
use std::arch::x86_64::_mm256_sub_epi16;
use std::arch::x86_64::_mm256_sub_epi32;
use std::arch::x86_64::_mm256_subs_epu8;
use std::arch::x86_64::_mm256_testz_si256;
use std::arch::x86_64::_mm256_unpackhi_epi8;
use std::arch::x86_64::_mm256_unpackhi_epi16;
use std::arch::x86_64::_mm256_unpackhi_epi32;
use std::arch::x86_64::_mm256_unpackhi_epi64;
use std::arch::x86_64::_mm256_unpacklo_epi8;
use std::arch::x86_64::_mm256_unpacklo_epi16;
use std::arch::x86_64::_mm256_unpacklo_epi32;
use std::arch::x86_64::_mm256_unpacklo_epi64;
use std::arch::x86_64::_mm256_xor_si256;
use std::arch::x86_64::_mm256_zextsi128_si256;
use std::mem::MaybeUninit;

use super::intrinsics::_mm_sfence;
use super::intrinsics::_mm256_stream_si256;
use super::simd_bytes;
use super::simd_bytes::Avx2Bytes;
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

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn hsum2_epi64(a0: __m256i, a1: __m256i) -> (u64, u64) {
    let s01 = _mm256_add_epi64(_mm256_unpacklo_epi64(a0, a1), _mm256_unpackhi_epi64(a0, a1));
    let v01 = _mm_add_epi64(
        _mm256_castsi256_si128(s01),
        _mm256_extracti128_si256::<1>(s01),
    );
    (
        _mm_cvtsi128_si64(v01) as u64,
        _mm_extract_epi64::<1>(v01) as u64,
    )
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn hsum4_epi64(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> [u64; 4] {
    let (s0, s1) = hsum2_epi64(a0, a1);
    let (s2, s3) = hsum2_epi64(a2, a3);
    [s0, s1, s2, s3]
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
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

    // Main 8-pixel loop writes overlapping 16 B at `di` and `di + 12` (fast
    // single-instruction `vextracti128` memory store, safe for `di + 28 <= tw * 3`,
    // i.e. `x < lim`). Any trailing full 8-pixel block (`x < full8`, e.g. the
    // final 8 px of `tw = 8, 24, 40, 72, 120, 256`) uses strictly in-bounds
    // non-overlapping 16 B + 8 B stores, followed by an optional 4-pixel SSE
    // block (`full8 < full4`) so at most `0..=3` scalar tail pixels remain.
    let full8 = tw & !7;
    let full4 = tw & !3;
    let lim = if tw >= 10 { ((tw - 2) / 8) * 8 } else { 0 };
    let mut x = 0usize;
    let mut di = 0usize;

    let shuf_g = _mm256_set_epi8(
        -1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1, -1, 13, -1, 13, -1, 9, -1, 9, -1,
        5, -1, 5, -1, 1, -1, 1,
    );
    let pack12 = _mm256_set_epi8(
        -1, -1, -1, -1, 14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0, -1, -1, -1, -1, 14, 13, 12, 10, 9,
        8, 6, 5, 4, 2, 1, 0,
    );
    let shuf_a = _mm256_set_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15, 11, 7, 3, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, 15, 11, 7, 3,
    );
    let sub_sg_vec =
        _mm256_set1_epi32(u32::from_le_bytes([sub_sg[0], sub_sg[1], sub_sg[2], 0]).cast_signed());
    let src_p = src.ptr();
    let dst_p = dst_bgr.as_mut_ptr();
    let alpha_p = dst_alpha.as_mut_ptr();

    while x < lim {
        // SAFETY: `x + 8 <= lim <= tw == src.len()`.
        let v = unsafe { _mm256_loadu_si256(src_p.add(x).cast::<__m256i>()) };
        let g = _mm256_shuffle_epi8(v, shuf_g);
        let mut sg = _mm256_sub_epi8(v, g);
        if SUB_BG {
            sg = _mm256_sub_epi8(sg, sub_sg_vec);
        }
        let pk = _mm256_shuffle_epi8(sg, pack12);
        // SAFETY: `x < lim` guarantees `di + 28 <= tw * 3 == dst_bgr.len()`.
        unsafe {
            _mm_storeu_si128(dst_p.add(di).cast::<__m128i>(), _mm256_castsi256_si128(pk));
            _mm_storeu_si128(
                dst_p.add(di + 12).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(pk),
            );
        }
        if HAS_ALPHA {
            let a_pk = _mm256_shuffle_epi8(v, shuf_a);
            let a8 = _mm_unpacklo_epi32(
                _mm256_castsi256_si128(a_pk),
                _mm256_extracti128_si256::<1>(a_pk),
            );
            // SAFETY: `HAS_ALPHA` asserted `dst_alpha.len() == tw` and `x + 8 <= tw`.
            unsafe { _mm_storel_epi64(alpha_p.add(x).cast::<__m128i>(), a8) };
        }
        x += 8;
        di += 24;
    }
    if x < full8 {
        // SAFETY: `x + 8 <= full8 <= tw == src.len()`.
        let v = unsafe { _mm256_loadu_si256(src_p.add(x).cast::<__m256i>()) };
        let g = _mm256_shuffle_epi8(v, shuf_g);
        let mut sg = _mm256_sub_epi8(v, g);
        if SUB_BG {
            sg = _mm256_sub_epi8(sg, sub_sg_vec);
        }
        let pk = _mm256_shuffle_epi8(sg, pack12);
        let lo = _mm256_castsi256_si128(pk);
        let hi = _mm256_extracti128_si256::<1>(pk);
        let b0_15 = _mm_or_si128(lo, _mm_slli_si128::<12>(hi));
        let b16_23 = _mm_srli_si128::<4>(hi);
        // SAFETY: `x + 8 <= full8 <= tw`, so `di + 24 <= dst_bgr.len()`.
        unsafe {
            _mm_storeu_si128(dst_p.add(di).cast::<__m128i>(), b0_15);
            _mm_storel_epi64(dst_p.add(di + 16).cast::<__m128i>(), b16_23);
        }
        if HAS_ALPHA {
            let a_pk = _mm256_shuffle_epi8(v, shuf_a);
            let a8 = _mm_unpacklo_epi32(
                _mm256_castsi256_si128(a_pk),
                _mm256_extracti128_si256::<1>(a_pk),
            );
            // SAFETY: `HAS_ALPHA` asserted `dst_alpha.len() == tw` and `x + 8 <= tw`.
            unsafe { _mm_storel_epi64(alpha_p.add(x).cast::<__m128i>(), a8) };
        }
        x += 8;
        di += 24;
    }
    if full8 < full4 {
        // SAFETY: `x == full8` and `x + 4 == full4 <= tw == src.len()`.
        let v = unsafe { _mm_loadu_si128(src_p.add(x).cast::<__m128i>()) };
        let g = _mm_shuffle_epi8(v, _mm256_castsi256_si128(shuf_g));
        let mut sg = _mm_sub_epi8(v, g);
        if SUB_BG {
            sg = _mm_sub_epi8(sg, _mm256_castsi256_si128(sub_sg_vec));
        }
        let pk = _mm_shuffle_epi8(sg, _mm256_castsi256_si128(pack12));
        let last4 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(pk)) as u32;
        // SAFETY: `x + 4 <= tw`, so `di + 12 <= dst_bgr.len()`.
        unsafe {
            _mm_storel_epi64(dst_p.add(di).cast::<__m128i>(), pk);
            dst_p
                .add(di + 8)
                .cast::<u32>()
                .write_unaligned(last4.to_le());
        }
        if HAS_ALPHA {
            let a4 = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, _mm256_castsi256_si128(shuf_a))) as u32;
            // SAFETY: `HAS_ALPHA` asserted `dst_alpha.len() == tw` and `x + 4 <= tw`.
            unsafe { alpha_p.add(x).cast::<u32>().write_unaligned(a4.to_le()) };
        }
        x += 4;
        di += 12;
    }
    for _ in 0..(tw & 3) {
        // SAFETY: `x < tw == src.len()`.
        let px = unsafe { src_p.add(x).read() };
        let b = px.0.wrapping_sub(px.1);
        let g = px.1;
        let r = px.2.wrapping_sub(px.1);
        let (ob, og, or) = if SUB_BG {
            (
                b.wrapping_sub(sub_sg[0]),
                g.wrapping_sub(sub_sg[1]),
                r.wrapping_sub(sub_sg[2]),
            )
        } else {
            (b, g, r)
        };
        // SAFETY: `di + 3 <= tw * 3 == dst_bgr.len()`, and `x < tw == dst_alpha.len()` when `HAS_ALPHA`.
        unsafe {
            let out = dst_p.add(di);
            out.write(ob);
            out.add(1).write(og);
            out.add(2).write(or);
            if HAS_ALPHA {
                alpha_p.add(x).write(px.3);
            }
        }
        x += 1;
        di += 3;
    }
}

/// Max 32-byte vectors accumulated into `u8` capped-SAD lanes before folding to
/// `u64` (`31 * ROW_COST_CAP = 248 <= 255`).
const COST_CHUNK_VECS: usize = (u8::MAX / ROW_COST_CAP) as usize;

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn row_sub3_forward_and_costs_impl(cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
    let len = cur.len().min(dst.len());
    debug_assert_eq!(cur.len(), dst.len());
    let cur = &cur[..len];
    let dst = &mut dst[..len];
    let zero = _mm256_setzero_si256();
    let v_cap = _mm256_set1_epi8(ROW_COST_CAP as i8);
    let mut s_none = 0u64;
    let mut s_sub = 0u64;
    let mut prev = zero;
    let tail_start = {
        let cur_chunks = cur.as_chunks::<32>().0;
        let dst_chunks = dst.as_chunks_mut::<32>().0;
        let n_vecs = cur_chunks.len();
        let mut vi = 0usize;
        while vi < n_vecs {
            let end = (vi + COST_CHUNK_VECS).min(n_vecs);
            let mut acc_none = zero;
            let mut acc_sub = zero;
            for (src_chunk, dst_chunk) in cur_chunks[vi..end].iter().zip(&mut dst_chunks[vi..end]) {
                let c: __m256i = bytemuck::cast(*src_chunk);
                let sub = _mm256_sub_epi8(
                    c,
                    _mm256_alignr_epi8::<13>(c, _mm256_permute2x128_si256::<0x21>(prev, c)),
                );
                prev = c;
                *dst_chunk = bytemuck::cast(sub);
                acc_none = _mm256_add_epi8(acc_none, _mm256_min_epu8(_mm256_abs_epi8(c), v_cap));
                acc_sub = _mm256_add_epi8(acc_sub, _mm256_min_epu8(_mm256_abs_epi8(sub), v_cap));
            }
            let (cn, cs) = hsum2_epi64(
                _mm256_sad_epu8(acc_none, zero),
                _mm256_sad_epu8(acc_sub, zero),
            );
            s_none += cn;
            s_sub += cs;
            vi = end;
        }
        n_vecs * 32
    };
    for j in tail_start..len {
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
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn row_up_forward_and_costs_all4_impl(cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
    let len = cur.len().min(prev.len()).min(dst_up.len());
    debug_assert_eq!(prev.len(), cur.len());
    debug_assert_eq!(dst_up.len(), cur.len());
    let cur = &cur[..len];
    let prev = &prev[..len];
    let dst_up = &mut dst_up[..len];
    let zero = _mm256_setzero_si256();
    let v_cap = _mm256_set1_epi8(ROW_COST_CAP as i8);
    let mut sums = [0u64; 4];
    let mut prev_c = zero;
    let mut prev_up = zero;
    let tail_start = {
        let cur_chunks = cur.as_chunks::<32>().0;
        let prev_chunks = prev.as_chunks::<32>().0;
        let dst_chunks = dst_up.as_chunks_mut::<32>().0;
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
                let c: __m256i = bytemuck::cast(*cur_chunk);
                let u: __m256i = bytemuck::cast(*prev_chunk);
                let up = _mm256_sub_epi8(c, u);
                *dst_chunk = bytemuck::cast(up);
                let sub = _mm256_sub_epi8(
                    c,
                    _mm256_alignr_epi8::<13>(c, _mm256_permute2x128_si256::<0x21>(prev_c, c)),
                );
                let su = _mm256_sub_epi8(
                    up,
                    _mm256_alignr_epi8::<13>(up, _mm256_permute2x128_si256::<0x21>(prev_up, up)),
                );
                prev_c = c;
                prev_up = up;

                acc0 = _mm256_add_epi8(acc0, _mm256_min_epu8(_mm256_abs_epi8(c), v_cap));
                acc1 = _mm256_add_epi8(acc1, _mm256_min_epu8(_mm256_abs_epi8(sub), v_cap));
                acc2 = _mm256_add_epi8(acc2, _mm256_min_epu8(_mm256_abs_epi8(up), v_cap));
                acc3 = _mm256_add_epi8(acc3, _mm256_min_epu8(_mm256_abs_epi8(su), v_cap));
            }
            let grp = hsum4_epi64(
                _mm256_sad_epu8(acc0, zero),
                _mm256_sad_epu8(acc1, zero),
                _mm256_sad_epu8(acc2, zero),
                _mm256_sad_epu8(acc3, zero),
            );
            sums[0] += grp[0];
            sums[1] += grp[1];
            sums[2] += grp[2];
            sums[3] += grp[3];
            vi = end;
        }
        n_vecs * 32
    };
    for j in tail_start..len {
        let c = cur[j];
        let up = c.wrapping_sub(prev[j]);
        dst_up[j] = up;
        let (pc, pu) = if j >= 3 {
            let cp = cur[j - 3];
            (cp, cp.wrapping_sub(prev[j - 3]))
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
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn row_sub3_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let src = &src[..len];
    let dst = &mut dst[..len];
    if len >= 32 {
        let (src0, _) = src.split_first_chunk::<32>().unwrap();
        let (dst0, mut d_rem) = dst.split_first_chunk_mut::<32>().unwrap();
        let v0: __m256i = bytemuck::cast(*src0);
        let prev_lane = _mm256_permute2x128_si256::<0x21>(_mm256_setzero_si256(), v0);
        let sh0 = _mm256_alignr_epi8::<13>(v0, prev_lane);
        *dst0 = bytemuck::cast(_mm256_sub_epi8(v0, sh0));

        let mut s_rem = &src[29..];
        while d_rem.len() >= 32 && s_rem.len() >= 35 {
            let v: __m256i = bytemuck::cast(*s_rem[3..35].as_array::<32>().unwrap());
            let sh: __m256i = bytemuck::cast(*s_rem[0..32].as_array::<32>().unwrap());
            *d_rem[0..32].as_mut_array::<32>().unwrap() = bytemuck::cast(_mm256_sub_epi8(v, sh));
            s_rem = &s_rem[32..];
            d_rem = &mut d_rem[32..];
        }
        if d_rem.len() >= 16 && s_rem.len() >= 19 {
            let v: __m128i = bytemuck::cast(*s_rem[3..19].as_array::<16>().unwrap());
            let sh: __m128i = bytemuck::cast(*s_rem[0..16].as_array::<16>().unwrap());
            *d_rem[0..16].as_mut_array::<16>().unwrap() = bytemuck::cast(_mm_sub_epi8(v, sh));
            s_rem = &s_rem[16..];
            d_rem = &mut d_rem[16..];
        }
        while let (Some(&s), Some(&p), Some((d, d_next))) =
            (s_rem.get(3), s_rem.first(), d_rem.split_first_mut())
        {
            *d = s.wrapping_sub(p);
            s_rem = &s_rem[1..];
            d_rem = d_next;
        }
        return;
    }
    let mut i = 0usize;
    if let (Some(s16), Some(d16)) = (src.first_chunk::<16>(), dst.first_chunk_mut::<16>()) {
        let v: __m128i = bytemuck::cast(*s16);
        let sh = _mm_slli_si128::<3>(v);
        *d16 = bytemuck::cast(_mm_sub_epi8(v, sh));
        i = 16;
    }
    for j in i..len {
        let p = if j >= 3 { src[j - 3] } else { 0 };
        dst[j] = src[j].wrapping_sub(p);
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn row_sub3_forward_in_place_impl(buf: &mut [u8]) {
    let mut rem = buf;
    while rem.len() >= 35 {
        let n = rem.len();
        let v: __m256i = bytemuck::cast(*rem[n - 32..n].as_array::<32>().unwrap());
        let sh: __m256i = bytemuck::cast(*rem[n - 35..n - 3].as_array::<32>().unwrap());
        *rem[n - 32..n].as_mut_array::<32>().unwrap() = bytemuck::cast(_mm256_sub_epi8(v, sh));
        rem = &mut rem[..n - 32];
    }
    if rem.len() >= 32 {
        // `rem.len()` is in `32..=34`; handle the `0..=2` bytes above `32` first.
        if rem.len() == 34 {
            rem[33] = rem[33].wrapping_sub(rem[30]);
        }
        if rem.len() >= 33 {
            rem[32] = rem[32].wrapping_sub(rem[29]);
        }
        let head = rem.first_chunk_mut::<32>().unwrap();
        let v0: __m256i = bytemuck::cast(*head);
        let prev_lane = _mm256_permute2x128_si256::<0x21>(_mm256_setzero_si256(), v0);
        let sh0 = _mm256_alignr_epi8::<13>(v0, prev_lane);
        *head = bytemuck::cast(_mm256_sub_epi8(v0, sh0));
        return;
    }
    if rem.len() >= 19 {
        let n = rem.len();
        let v: __m128i = bytemuck::cast(*rem[n - 16..n].as_array::<16>().unwrap());
        let sh: __m128i = bytemuck::cast(*rem[n - 19..n - 3].as_array::<16>().unwrap());
        *rem[n - 16..n].as_mut_array::<16>().unwrap() = bytemuck::cast(_mm_sub_epi8(v, sh));
        rem = &mut rem[..n - 16];
    }
    while rem.len() > 3 {
        let n = rem.len();
        rem[n - 1] = rem[n - 1].wrapping_sub(rem[n - 4]);
        rem = &mut rem[..n - 1];
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn load_12(src: &[u8; 12]) -> __m128i {
    let lo8 = _mm_cvtsi64_si128(i64::from_ne_bytes(*src.first_chunk::<8>().unwrap()));
    let hi4 = _mm_cvtsi32_si128(i32::from_ne_bytes(*src.last_chunk::<4>().unwrap()));
    _mm_unpacklo_epi64(lo8, hi4)
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn store_12(dst: &mut [u8; 12], v: __m128i) {
    *dst.first_chunk_mut::<8>().unwrap() = _mm_cvtsi128_si64(v).to_ne_bytes();
    *dst.last_chunk_mut::<4>().unwrap() = _mm_cvtsi128_si32(_mm_srli_si128::<8>(v)).to_ne_bytes();
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn load_24_lanes(src: &[u8; 24]) -> (__m128i, __m128i) {
    // Non-overlapping 16 B + 8 B loads matching `store_24_exact` give
    // exact store-to-load forwarding across consecutive rows (no Zen 3
    // split-STLF replays) and never read past `src + 24`.
    let b0_15: __m128i = bytemuck::cast(*src.first_chunk::<16>().unwrap());
    let b16_23 = _mm_cvtsi64_si128(i64::from_ne_bytes(*src.last_chunk::<8>().unwrap()));
    (b0_15, _mm_alignr_epi8::<12>(b16_23, b0_15))
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn store_24_exact(dst: &mut [u8; 24], lo: __m128i, hi: __m128i) {
    // Non-overlapping 16 B (`lo[0..12] || hi[0..4]`) + 8 B (`hi[4..12]`)
    // stores match `load_24_lanes` for exact store-to-load forwarding and
    // never write past `dst + 24`.
    let b0_15 = _mm_blend_epi32::<0x8>(lo, _mm_slli_si128::<12>(hi));
    let b16_23 = _mm_srli_si128::<4>(hi);
    *dst.first_chunk_mut::<16>().unwrap() = bytemuck::cast(b0_15);
    *dst.last_chunk_mut::<8>().unwrap() = _mm_cvtsi128_si64(b16_23).to_ne_bytes();
}

/// # Safety
/// Caller must guarantee AVX2 support on the current CPU.
#[inline(always)]
unsafe fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    debug_assert_eq!(src.len(), dst.len());
    // Four parallel 128-bit lanes (48 B = 16 px) compute independent
    // 4-pixel prefix sums with a single 1-cycle carry recurrence per 48 B
    // and zero cross-lane `vinserti128`/`vextracti128` latency, while
    // keeping overlapping 16 B loads/stores strictly in-bounds
    // (`i + 52 <= len`), matching `subgreen_bgr3_to_bgra`'s 16-px / 8-px
    // load geometry for clean Zen 3 store-to-load forwarding.
    let lim48 = if len >= 52 { ((len - 4) / 48) * 48 } else { 0 };
    // SAFETY: This function requires AVX2; `i + 52 <= len` in main loop,
    // `i + 28 <= len` in 24 B overlapping step, `i + 24 <= len` in exact
    // 24 B tail, `i + 12 <= len` in 12 B tail, and `i..len` in the
    // `0..11` B remainder.
    unsafe {
        let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
        let src_p = src.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut carry = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim48 {
            let mut p0 = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let mut p1 = _mm_loadu_si128(src_p.add(i + 12).cast::<__m128i>());
            let mut p2 = _mm_loadu_si128(src_p.add(i + 24).cast::<__m128i>());
            let mut p3 = _mm_loadu_si128(src_p.add(i + 36).cast::<__m128i>());
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p2 = _mm_add_epi8(p2, _mm_slli_si128::<3>(p2));
            p3 = _mm_add_epi8(p3, _mm_slli_si128::<3>(p3));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            p2 = _mm_add_epi8(p2, _mm_slli_si128::<6>(p2));
            p3 = _mm_add_epi8(p3, _mm_slli_si128::<6>(p3));
            let s01 = _mm_add_epi8(p0, p1);
            let s23 = _mm_add_epi8(p2, p3);
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let b01 = _mm_shuffle_epi8(s01, shuf_last3);
            let b012 = _mm_shuffle_epi8(_mm_add_epi8(s01, p2), shuf_last3);
            let b0123 = _mm_shuffle_epi8(_mm_add_epi8(s01, s23), shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            let c2 = _mm_add_epi8(carry, b01);
            let c3 = _mm_add_epi8(carry, b012);
            carry = _mm_add_epi8(carry, b0123);
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), _mm_add_epi8(p0, c0));
            _mm_storeu_si128(dst_p.add(i + 12).cast::<__m128i>(), _mm_add_epi8(p1, c1));
            _mm_storeu_si128(dst_p.add(i + 24).cast::<__m128i>(), _mm_add_epi8(p2, c2));
            _mm_storeu_si128(dst_p.add(i + 36).cast::<__m128i>(), _mm_add_epi8(p3, c3));
            i += 48;
        }
        if i + 28 <= len {
            let mut p0 = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let mut p1 = _mm_loadu_si128(src_p.add(i + 12).cast::<__m128i>());
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            carry = _mm_add_epi8(carry, _mm_shuffle_epi8(_mm_add_epi8(p0, p1), shuf_last3));
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), _mm_add_epi8(p0, c0));
            _mm_storeu_si128(dst_p.add(i + 12).cast::<__m128i>(), _mm_add_epi8(p1, c1));
            i += 24;
        }
        if i + 24 <= len {
            let (mut p0, mut p1) = load_24_lanes(&*src_p.add(i).cast::<[u8; 24]>());
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            carry = _mm_add_epi8(carry, _mm_shuffle_epi8(_mm_add_epi8(p0, p1), shuf_last3));
            store_24_exact(
                &mut *dst_p.add(i).cast::<[u8; 24]>(),
                _mm_add_epi8(p0, c0),
                _mm_add_epi8(p1, c1),
            );
            i += 24;
        }
        if i + 12 <= len {
            let mut v = load_12(&*src_p.add(i).cast::<[u8; 12]>());
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, carry);
            carry = _mm_shuffle_epi8(v, shuf_last3);
            store_12(&mut *dst_p.add(i).cast::<[u8; 12]>(), v);
            i += 12;
        }
        if i < len {
            let c32 = _mm_cvtsi128_si32(carry) as u32;
            let mut acc = [c32 as u8, (c32 >> 8) as u8, (c32 >> 16) as u8];
            while i + 3 <= len {
                acc[0] = acc[0].wrapping_add(*src_p.add(i));
                *dst_p.add(i) = acc[0];
                acc[1] = acc[1].wrapping_add(*src_p.add(i + 1));
                *dst_p.add(i + 1) = acc[1];
                acc[2] = acc[2].wrapping_add(*src_p.add(i + 2));
                *dst_p.add(i + 2) = acc[2];
                i += 3;
            }
            for (ch, slot) in acc.iter_mut().enumerate().take(len - i) {
                *slot = slot.wrapping_add(*src_p.add(i + ch));
                *dst_p.add(i + ch) = *slot;
            }
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "avx2")]` is active.
    unsafe { simd_bytes::row_up_inverse::<Avx2Bytes>(src, prev, dst) };
}

/// # Safety
/// Caller must guarantee AVX2 support on the current CPU.
#[inline(always)]
unsafe fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    debug_assert!(len.is_multiple_of(3));
    let lim48 = if len >= 52 { ((len - 4) / 48) * 48 } else { 0 };
    // SAFETY: This function requires AVX2; `i + 52 <= len` in main loop,
    // `i + 28 <= len` in 24 B overlapping step, `i + 24 <= len` in exact
    // 24 B tail, `i + 12 <= len` in 12 B tail, and `i + 3 <= len` in the
    // `0..3`-pixel scalar remainder.
    unsafe {
        let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
        let src_p = src.as_ptr();
        let prev_p = prev.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut carry = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim48 {
            let mut p0 = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let mut p1 = _mm_loadu_si128(src_p.add(i + 12).cast::<__m128i>());
            let mut p2 = _mm_loadu_si128(src_p.add(i + 24).cast::<__m128i>());
            let mut p3 = _mm_loadu_si128(src_p.add(i + 36).cast::<__m128i>());
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p2 = _mm_add_epi8(p2, _mm_slli_si128::<3>(p2));
            p3 = _mm_add_epi8(p3, _mm_slli_si128::<3>(p3));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            p2 = _mm_add_epi8(p2, _mm_slli_si128::<6>(p2));
            p3 = _mm_add_epi8(p3, _mm_slli_si128::<6>(p3));
            let s01 = _mm_add_epi8(p0, p1);
            let s23 = _mm_add_epi8(p2, p3);
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let b01 = _mm_shuffle_epi8(s01, shuf_last3);
            let b012 = _mm_shuffle_epi8(_mm_add_epi8(s01, p2), shuf_last3);
            let b0123 = _mm_shuffle_epi8(_mm_add_epi8(s01, s23), shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            let c2 = _mm_add_epi8(carry, b01);
            let c3 = _mm_add_epi8(carry, b012);
            carry = _mm_add_epi8(carry, b0123);
            let u0 = _mm_loadu_si128(prev_p.add(i).cast::<__m128i>());
            let u1 = _mm_loadu_si128(prev_p.add(i + 12).cast::<__m128i>());
            let u2 = _mm_loadu_si128(prev_p.add(i + 24).cast::<__m128i>());
            let u3 = _mm_loadu_si128(prev_p.add(i + 36).cast::<__m128i>());
            _mm_storeu_si128(
                dst_p.add(i).cast::<__m128i>(),
                _mm_add_epi8(_mm_add_epi8(p0, u0), c0),
            );
            _mm_storeu_si128(
                dst_p.add(i + 12).cast::<__m128i>(),
                _mm_add_epi8(_mm_add_epi8(p1, u1), c1),
            );
            _mm_storeu_si128(
                dst_p.add(i + 24).cast::<__m128i>(),
                _mm_add_epi8(_mm_add_epi8(p2, u2), c2),
            );
            _mm_storeu_si128(
                dst_p.add(i + 36).cast::<__m128i>(),
                _mm_add_epi8(_mm_add_epi8(p3, u3), c3),
            );
            i += 48;
        }
        if i + 28 <= len {
            let mut p0 = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let mut p1 = _mm_loadu_si128(src_p.add(i + 12).cast::<__m128i>());
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            carry = _mm_add_epi8(carry, _mm_shuffle_epi8(_mm_add_epi8(p0, p1), shuf_last3));
            let u0 = _mm_loadu_si128(prev_p.add(i).cast::<__m128i>());
            let u1 = _mm_loadu_si128(prev_p.add(i + 12).cast::<__m128i>());
            _mm_storeu_si128(
                dst_p.add(i).cast::<__m128i>(),
                _mm_add_epi8(_mm_add_epi8(p0, u0), c0),
            );
            _mm_storeu_si128(
                dst_p.add(i + 12).cast::<__m128i>(),
                _mm_add_epi8(_mm_add_epi8(p1, u1), c1),
            );
            i += 24;
        }
        if i + 24 <= len {
            let (mut p0, mut p1) = load_24_lanes(&*src_p.add(i).cast::<[u8; 24]>());
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            carry = _mm_add_epi8(carry, _mm_shuffle_epi8(_mm_add_epi8(p0, p1), shuf_last3));
            let (u0, u1) = load_24_lanes(&*prev_p.add(i).cast::<[u8; 24]>());
            store_24_exact(
                &mut *dst_p.add(i).cast::<[u8; 24]>(),
                _mm_add_epi8(_mm_add_epi8(p0, u0), c0),
                _mm_add_epi8(_mm_add_epi8(p1, u1), c1),
            );
            i += 24;
        }
        if i + 12 <= len {
            let mut v = load_12(&*src_p.add(i).cast::<[u8; 12]>());
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, carry);
            carry = _mm_shuffle_epi8(v, shuf_last3);
            let u = load_12(&*prev_p.add(i).cast::<[u8; 12]>());
            store_12(&mut *dst_p.add(i).cast::<[u8; 12]>(), _mm_add_epi8(v, u));
            i += 12;
        }
        if i < len {
            let c32 = _mm_cvtsi128_si32(carry) as u32;
            let mut acc = [c32 as u8, (c32 >> 8) as u8, (c32 >> 16) as u8];
            while i + 3 <= len {
                acc[0] = acc[0].wrapping_add(*src_p.add(i));
                *dst_p.add(i) = acc[0].wrapping_add(*prev_p.add(i));
                acc[1] = acc[1].wrapping_add(*src_p.add(i + 1));
                *dst_p.add(i + 1) = acc[1].wrapping_add(*prev_p.add(i + 1));
                acc[2] = acc[2].wrapping_add(*src_p.add(i + 2));
                *dst_p.add(i + 2) = acc[2].wrapping_add(*prev_p.add(i + 2));
                i += 3;
            }
        }
    }
}

/// Stores 8 `Vec4u8` (`32 B`) pixels into `dst`, using a non-temporal streaming
/// store when `STREAM` is `true`.
///
/// # Safety
/// When `STREAM` is `true`, `dst` must be 32-byte aligned and the caller must
/// issue `_mm_sfence` before any subsequent read of `dst`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_8px_bgra<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>; 8], v: __m256i) {
    if STREAM {
        // SAFETY: Caller guarantees 32-byte alignment and fence; `dst` is 32 writable bytes.
        unsafe { _mm256_stream_si256(dst.as_mut_ptr().cast::<__m256i>(), v) };
    } else {
        dst.write_copy_of_slice(&bytemuck::cast::<__m256i, [Vec4u8; 8]>(v));
    }
}

/// Stores 8 `Vec4u8` (`32 B`) pixels at raw pointer `dst_p`, using a
/// non-temporal streaming store when `STREAM` is `true`.
///
/// # Safety
/// `dst_p` must be valid for writes of 8 `Vec4u8` (`32 B`) pixels; when
/// `STREAM` is `true`, `dst_p` must be 32-byte aligned and the caller must
/// issue `_mm_sfence` before any subsequent read.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_8px_bgra_ptr<const STREAM: bool>(dst_p: *mut MaybeUninit<Vec4u8>, v: __m256i) {
    let p = dst_p.cast::<__m256i>();
    // SAFETY: Caller guarantees 32 writable bytes at `p` (and 32-byte alignment + fence for `STREAM`).
    unsafe {
        if STREAM {
            _mm256_stream_si256(p, v);
        } else {
            _mm256_storeu_si256(p, v);
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn unpack_8px_bgr_to_bgra<const CONST_ALPHA: bool, const ADD_BG: bool>(
    v: __m256i,
    unpack12: __m256i,
    unpack_g: __m256i,
    add_sg_vec: __m256i,
    shuf_g: __m256i,
    const_alpha_vec: __m256i,
    shuf_a256: __m256i,
    alpha_words: i64,
) -> __m256i {
    let mut sg = _mm256_shuffle_epi8(v, unpack12);
    let g = if ADD_BG {
        sg = _mm256_add_epi8(sg, add_sg_vec);
        _mm256_shuffle_epi8(sg, shuf_g)
    } else {
        _mm256_shuffle_epi8(v, unpack_g)
    };
    let alpha_vec = if CONST_ALPHA {
        const_alpha_vec
    } else {
        let a256 = _mm256_set1_epi64x(alpha_words);
        _mm256_shuffle_epi8(a256, shuf_a256)
    };
    _mm256_or_si256(_mm256_add_epi8(sg, g), alpha_vec)
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx2")]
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

    // 16-pixel (48 B -> 64 B full cache line) main loop uses 12-byte-strided
    // 16 B loads matching `row_sub3_inverse` / `row_subup3_inverse` (zero
    // `vpermd`/`vpermq` shuffles and exact Zen 3 store-to-load forwarding),
    // followed by optional 8-px overlapping, 8-px exact (`load_24_lanes`),
    // 4-px exact (`load_12`), and `0..=3`-px scalar tails.
    let lim16 = if tw >= 18 { ((tw - 2) / 16) * 16 } else { 0 };
    let mut x = 0usize;
    let mut si = 0usize;

    let unpack12 = _mm256_set_epi8(
        -1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0, -1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4,
        3, -1, 2, 1, 0,
    );
    let unpack_g = _mm256_set_epi8(
        -1, 10, -1, 10, -1, 7, -1, 7, -1, 4, -1, 4, -1, 1, -1, 1, -1, 10, -1, 10, -1, 7, -1, 7, -1,
        4, -1, 4, -1, 1, -1, 1,
    );
    let shuf_g = _mm256_setr_epi8(
        1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1, 9,
        -1, 9, -1, 13, -1, 13, -1,
    );
    let add_sg_vec =
        _mm256_set1_epi32(u32::from_le_bytes([add_sg[0], add_sg[1], add_sg[2], 0]).cast_signed());
    let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let shuf_a256 = _mm256_set_epi8(
        7, -1, -1, -1, 6, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1, -1, 3, -1, -1, -1, 2, -1, -1, -1,
        1, -1, -1, -1, 0, -1, -1, -1,
    );
    let src_p = src_bgr.as_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr();

    while x < lim16 {
        // SAFETY: `x < lim16` guarantees `si + 52 <= tw * 3 == src_bgr.len()`.
        let (a0, a1, b0, b1) = unsafe {
            (
                _mm_loadu_si128(src_p.add(si).cast::<__m128i>()),
                _mm_loadu_si128(src_p.add(si + 12).cast::<__m128i>()),
                _mm_loadu_si128(src_p.add(si + 24).cast::<__m128i>()),
                _mm_loadu_si128(src_p.add(si + 36).cast::<__m128i>()),
            )
        };
        let (aw0, aw1) = if CONST_ALPHA {
            (0, 0)
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 16 <= tw`.
            unsafe {
                (
                    alpha_p.add(x).cast::<i64>().read_unaligned(),
                    alpha_p.add(x + 8).cast::<i64>().read_unaligned(),
                )
            }
        };
        let bgra0 = unpack_8px_bgr_to_bgra::<CONST_ALPHA, ADD_BG>(
            _mm256_set_m128i(a1, a0),
            unpack12,
            unpack_g,
            add_sg_vec,
            shuf_g,
            const_alpha_vec,
            shuf_a256,
            aw0,
        );
        let bgra1 = unpack_8px_bgr_to_bgra::<CONST_ALPHA, ADD_BG>(
            _mm256_set_m128i(b1, b0),
            unpack12,
            unpack_g,
            add_sg_vec,
            shuf_g,
            const_alpha_vec,
            shuf_a256,
            aw1,
        );
        // SAFETY: `x + 16 <= tw == dst.len()`, caller guarantees 32-byte
        // alignment on `dst` when `STREAM` and fences.
        unsafe {
            store_8px_bgra_ptr::<STREAM>(dst_p.add(x), bgra0);
            store_8px_bgra_ptr::<STREAM>(dst_p.add(x + 8), bgra1);
        }
        x += 16;
        si += 48;
    }
    if x + 10 <= tw {
        // SAFETY: `x + 10 <= tw` guarantees `si + 28 <= tw * 3 == src_bgr.len()`.
        let (a0, a1) = unsafe {
            (
                _mm_loadu_si128(src_p.add(si).cast::<__m128i>()),
                _mm_loadu_si128(src_p.add(si + 12).cast::<__m128i>()),
            )
        };
        let aw = if CONST_ALPHA {
            0
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 8 <= tw`.
            unsafe { alpha_p.add(x).cast::<i64>().read_unaligned() }
        };
        let bgra = unpack_8px_bgr_to_bgra::<CONST_ALPHA, ADD_BG>(
            _mm256_set_m128i(a1, a0),
            unpack12,
            unpack_g,
            add_sg_vec,
            shuf_g,
            const_alpha_vec,
            shuf_a256,
            aw,
        );
        // SAFETY: `x + 8 <= tw == dst.len()`, caller upholds `STREAM` alignment and fence.
        unsafe { store_8px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
        x += 8;
        si += 24;
    }
    if x + 8 <= tw {
        // SAFETY: `x + 8 <= tw` guarantees `si + 24 <= tw * 3 == src_bgr.len()`.
        let (lo, hi) = load_24_lanes(unsafe { &*src_p.add(si).cast::<[u8; 24]>() });
        let aw = if CONST_ALPHA {
            0
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 8 <= tw`.
            unsafe { alpha_p.add(x).cast::<i64>().read_unaligned() }
        };
        let bgra = unpack_8px_bgr_to_bgra::<CONST_ALPHA, ADD_BG>(
            _mm256_set_m128i(hi, lo),
            unpack12,
            unpack_g,
            add_sg_vec,
            shuf_g,
            const_alpha_vec,
            shuf_a256,
            aw,
        );
        // SAFETY: `x + 8 <= tw == dst.len()`, caller upholds `STREAM` alignment and fence.
        unsafe { store_8px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
        x += 8;
        si += 24;
    }
    if x < tw {
        if x + 4 <= tw {
            // SAFETY: `x + 4 <= tw` guarantees `si + 12 <= tw * 3 == src_bgr.len()`.
            let v = load_12(unsafe { &*src_p.add(si).cast::<[u8; 12]>() });
            let mut sg = _mm_shuffle_epi8(v, _mm256_castsi256_si128(unpack12));
            let g = if ADD_BG {
                sg = _mm_add_epi8(sg, _mm256_castsi256_si128(add_sg_vec));
                _mm_shuffle_epi8(sg, _mm256_castsi256_si128(shuf_g))
            } else {
                _mm_shuffle_epi8(v, _mm256_castsi256_si128(unpack_g))
            };
            let alpha_vec = if CONST_ALPHA {
                _mm256_castsi256_si128(const_alpha_vec)
            } else {
                // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
                let a32 =
                    _mm_cvtsi32_si128(unsafe { alpha_p.add(x).cast::<i32>().read_unaligned() });
                _mm_shuffle_epi8(a32, _mm256_castsi256_si128(shuf_a256))
            };
            let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
            // Always use VEX `vmovdqu` on the 4-px tail (`_mm_stream_si128`
            // emits legacy non-VEX `movntdq` and partial-line WC evictions).
            // SAFETY: `x + 4 <= tw == dst.len()`.
            unsafe { _mm_storeu_si128(dst_p.add(x).cast::<__m128i>(), bgra) };
            x += 4;
            si += 12;
        }
        for _ in 0..(tw & 3) {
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
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx2")]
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

    // 16-pixel (48 B = 3 x 16 B non-overlapping -> 64 B full cache line)
    // loop computes `dec = filt + prev` in three 16 B slices, optionally
    // writes them non-overlapping to `cur_dec` (`WRITE_DEC`, exact STLF
    // match across consecutive `Up` rows), and extracts four 12 B pixel
    // quads using three 1-cycle in-lane ops (`vpalignr $12`, `vpalignr $8`,
    // `vpsrldq $4`) with zero `vpermd`/`vpermq`/`vextracti128` stalls.
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut si = 0usize;

    let unpack12 = _mm256_set_epi8(
        -1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0, -1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4,
        3, -1, 2, 1, 0,
    );
    let unpack_g = _mm256_set_epi8(
        -1, 10, -1, 10, -1, 7, -1, 7, -1, 4, -1, 4, -1, 1, -1, 1, -1, 10, -1, 10, -1, 7, -1, 7, -1,
        4, -1, 4, -1, 1, -1, 1,
    );
    let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let shuf_a256 = _mm256_set_epi8(
        7, -1, -1, -1, 6, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1, -1, 3, -1, -1, -1, 2, -1, -1, -1,
        1, -1, -1, -1, 0, -1, -1, -1,
    );
    let zero_bg = _mm256_setzero_si256();
    let filt_p = filt_bgr.as_ptr();
    let prev_p = prev_bgr.as_ptr();
    let dec_p = cur_dec.as_mut_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr();

    while x < lim16 {
        // SAFETY: `x + 16 <= lim16 <= tw` guarantees `si + 48 <= row_b`.
        let (f0, p0, f1, p1, f2, p2) = unsafe {
            (
                _mm_loadu_si128(filt_p.add(si).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si).cast::<__m128i>()),
                _mm_loadu_si128(filt_p.add(si + 16).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si + 16).cast::<__m128i>()),
                _mm_loadu_si128(filt_p.add(si + 32).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si + 32).cast::<__m128i>()),
            )
        };
        let d0 = _mm_add_epi8(f0, p0);
        let d1 = _mm_add_epi8(f1, p1);
        let d2 = _mm_add_epi8(f2, p2);
        if WRITE_DEC {
            // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `si + 48 <= row_b`.
            unsafe {
                _mm_storeu_si128(dec_p.add(si).cast::<__m128i>(), d0);
                _mm_storeu_si128(dec_p.add(si + 16).cast::<__m128i>(), d1);
                _mm_storeu_si128(dec_p.add(si + 32).cast::<__m128i>(), d2);
            }
        }
        let q1 = _mm_alignr_epi8::<12>(d1, d0);
        let q2 = _mm_alignr_epi8::<8>(d2, d1);
        let q3 = _mm_srli_si128::<4>(d2);
        let (aw0, aw1) = if CONST_ALPHA {
            (0, 0)
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 16 <= tw`.
            unsafe {
                (
                    alpha_p.add(x).cast::<i64>().read_unaligned(),
                    alpha_p.add(x + 8).cast::<i64>().read_unaligned(),
                )
            }
        };
        let bgra0 = unpack_8px_bgr_to_bgra::<CONST_ALPHA, false>(
            _mm256_set_m128i(q1, d0),
            unpack12,
            unpack_g,
            zero_bg,
            zero_bg,
            const_alpha_vec,
            shuf_a256,
            aw0,
        );
        let bgra1 = unpack_8px_bgr_to_bgra::<CONST_ALPHA, false>(
            _mm256_set_m128i(q3, q2),
            unpack12,
            unpack_g,
            zero_bg,
            zero_bg,
            const_alpha_vec,
            shuf_a256,
            aw1,
        );
        // SAFETY: `x + 16 <= tw == dst.len()`, caller upholds `STREAM` alignment and fence.
        unsafe {
            store_8px_bgra_ptr::<STREAM>(dst_p.add(x), bgra0);
            store_8px_bgra_ptr::<STREAM>(dst_p.add(x + 8), bgra1);
        }
        x += 16;
        si += 48;
    }
    if x < tw {
        if x + 8 <= tw {
            // SAFETY: `x + 8 <= tw` guarantees `si + 24 <= row_b`.
            let (f0, p0, f1, p1) = unsafe {
                (
                    _mm_loadu_si128(filt_p.add(si).cast::<__m128i>()),
                    _mm_loadu_si128(prev_p.add(si).cast::<__m128i>()),
                    _mm_loadl_epi64(filt_p.add(si + 16).cast::<__m128i>()),
                    _mm_loadl_epi64(prev_p.add(si + 16).cast::<__m128i>()),
                )
            };
            let d0_15 = _mm_add_epi8(f0, p0);
            let d16_23 = _mm_add_epi8(f1, p1);
            if WRITE_DEC {
                // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `si + 24 <= row_b`.
                unsafe {
                    _mm_storeu_si128(dec_p.add(si).cast::<__m128i>(), d0_15);
                    _mm_storel_epi64(dec_p.add(si + 16).cast::<__m128i>(), d16_23);
                }
            }
            let dec_hi = _mm_alignr_epi8::<12>(d16_23, d0_15);
            let aw = if CONST_ALPHA {
                0
            } else {
                // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 8 <= tw`.
                unsafe { alpha_p.add(x).cast::<i64>().read_unaligned() }
            };
            let bgra = unpack_8px_bgr_to_bgra::<CONST_ALPHA, false>(
                _mm256_set_m128i(dec_hi, d0_15),
                unpack12,
                unpack_g,
                zero_bg,
                zero_bg,
                const_alpha_vec,
                shuf_a256,
                aw,
            );
            // SAFETY: `x + 8 <= tw == dst.len()`, caller upholds `STREAM` alignment and fence.
            unsafe { store_8px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
            x += 8;
            si += 24;
        }
        if x + 4 <= tw {
            // SAFETY: `x + 4 <= tw` guarantees `si + 12 <= row_b`.
            let (f, p) = unsafe {
                (
                    load_12(&*filt_p.add(si).cast::<[u8; 12]>()),
                    load_12(&*prev_p.add(si).cast::<[u8; 12]>()),
                )
            };
            let dec = _mm_add_epi8(f, p);
            if WRITE_DEC {
                // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `si + 12 <= row_b`.
                store_12(unsafe { &mut *dec_p.add(si).cast::<[u8; 12]>() }, dec);
            }
            let sg = _mm_shuffle_epi8(dec, _mm256_castsi256_si128(unpack12));
            let g = _mm_shuffle_epi8(dec, _mm256_castsi256_si128(unpack_g));
            let alpha_vec = if CONST_ALPHA {
                _mm256_castsi256_si128(const_alpha_vec)
            } else {
                // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
                let a32 =
                    _mm_cvtsi32_si128(unsafe { alpha_p.add(x).cast::<i32>().read_unaligned() });
                _mm_shuffle_epi8(a32, _mm256_castsi256_si128(shuf_a256))
            };
            let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
            // Always use VEX `vmovdqu` on the 4-px tail (`_mm_stream_si128`
            // emits legacy non-VEX `movntdq` and partial-line WC evictions).
            // SAFETY: `x + 4 <= tw == dst.len()`.
            unsafe { _mm_storeu_si128(dst_p.add(x).cast::<__m128i>(), bgra) };
            x += 4;
            si += 12;
        }
        for _ in 0..(tw & 3) {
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
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(32));
    // SAFETY: Caller guarantees AVX2 and 32-byte alignment when `STREAM` is `true`.
    unsafe { simd_bytes::splat_row::<Avx2Bytes, STREAM>(dst, pixel) };
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `dst` is aligned to this tier's stream alignment, `dst.len()` is a multiple of 16 pixels, and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    // SAFETY: Caller guarantees AVX2, 32-byte alignment, and 16-pixel multiple length.
    unsafe { simd_bytes::copy_row_stream::<Avx2Bytes>(src, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn merge_8px_alpha<const CONST_ALPHA: bool>(
    v: __m256i,
    rgb_mask: __m256i,
    const_alpha_vec: __m256i,
    alpha_bytes: [u8; 8],
) -> __m256i {
    let alpha_vec = if CONST_ALPHA {
        const_alpha_vec
    } else {
        let a64 = _mm_cvtsi64_si128(i64::from_ne_bytes(alpha_bytes));
        _mm256_slli_epi32::<24>(_mm256_cvtepu8_epi32(a64))
    };
    _mm256_or_si256(_mm256_and_si256(v, rgb_mask), alpha_vec)
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "avx2")]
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
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(32));

    let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
    let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let (src_chunks, src_tail) = src.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<8>();
    if CONST_ALPHA {
        for (s_chunk, d_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let out = merge_8px_alpha::<true>(
                bytemuck::cast(*s_chunk),
                rgb_mask,
                const_alpha_vec,
                [0; 8],
            );
            // SAFETY: Asserted 32-byte alignment on `dst` when `STREAM`, each
            // 8-pixel chunk advances by 32 bytes, and caller fences.
            unsafe { store_8px_bgra::<STREAM>(d_chunk, out) };
        }
        for (&px, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            d.write(Vec4u8(px.0, px.1, px.2, const_alpha));
        }
    } else {
        let (alpha_chunks, alpha_tail) = alpha_row.as_chunks::<8>();
        for ((s_chunk, d_chunk), &a_in) in src_chunks
            .iter()
            .zip(dst_chunks.iter_mut())
            .zip(alpha_chunks)
        {
            let out =
                merge_8px_alpha::<false>(bytemuck::cast(*s_chunk), rgb_mask, const_alpha_vec, a_in);
            // SAFETY: Asserted 32-byte alignment on `dst` when `STREAM`, each
            // 8-pixel chunk advances by 32 bytes, and caller fences.
            unsafe { store_8px_bgra::<STREAM>(d_chunk, out) };
        }
        for ((&px, d), &a) in src_tail.iter().zip(dst_tail.iter_mut()).zip(alpha_tail) {
            d.write(Vec4u8(px.0, px.1, px.2, a));
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn merge_bgrx_alpha_row_in_place_impl<const CONST_ALPHA: bool>(
    pixels: &mut [Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
) {
    assert!(CONST_ALPHA || alpha_row.len() == pixels.len());

    let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
    let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let (px_chunks, px_tail) = pixels.as_chunks_mut::<8>();
    if CONST_ALPHA {
        for chunk in px_chunks.iter_mut() {
            let out =
                merge_8px_alpha::<true>(bytemuck::cast(*chunk), rgb_mask, const_alpha_vec, [0; 8]);
            *chunk = bytemuck::cast(out);
        }
        for px in px_tail.iter_mut() {
            px.3 = const_alpha;
        }
    } else {
        let (alpha_chunks, alpha_tail) = alpha_row.as_chunks::<8>();
        for (chunk, &a_in) in px_chunks.iter_mut().zip(alpha_chunks) {
            let out =
                merge_8px_alpha::<false>(bytemuck::cast(*chunk), rgb_mask, const_alpha_vec, a_in);
            *chunk = bytemuck::cast(out);
        }
        for (px, &a) in px_tail.iter_mut().zip(alpha_tail) {
            px.3 = a;
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    // SAFETY: `#[target_feature(enable = "avx2")]` is active.
    unsafe { simd_bytes::is_constant_plane::<Avx2Bytes>(data) }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "avx2")]` is active.
    unsafe { simd_bytes::row_up_forward::<Avx2Bytes>(cur, prev, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len());
    let (src_chunks, src_rem) = src.as_chunks::<32>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<32>();
    let bcast_last = _mm_set1_epi8(15);
    let mut prev = _mm_setzero_si128();
    for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let mut v: __m256i = bytemuck::cast(*s);
        v = _mm256_add_epi8(v, _mm256_slli_si256::<1>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<2>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<8>(v));
        let lo = _mm_add_epi8(_mm256_castsi256_si128(v), prev);
        prev = _mm_shuffle_epi8(lo, bcast_last);
        let hi = _mm_add_epi8(_mm256_extracti128_si256::<1>(v), prev);
        prev = _mm_shuffle_epi8(hi, bcast_last);
        *d = bytemuck::cast(_mm256_set_m128i(hi, lo));
    }
    let mut acc = dst_chunks.last().map_or(0, |c| c[31]);
    for (&s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        acc = acc.wrapping_add(s);
        *d = acc;
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: `#[target_feature(enable = "avx2")]` is active.
    unsafe { simd_bytes::diff_and_update_row::<Avx2Bytes, HAS_ALPHA>(src, shadow) }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn diff_and_update_copied_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    prev_shadow: &[Vec4u8],
    dst_shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: `#[target_feature(enable = "avx2")]` is active.
    unsafe {
        simd_bytes::diff_and_update_copied_row::<Avx2Bytes, HAS_ALPHA>(src, prev_shadow, dst_shadow)
    }
}

/// Zero-sized capability token witnessing runtime-verified AVX2 CPU support.
#[derive(Copy, Clone)]
pub(super) struct Kernel(());

impl Kernel {
    /// # Safety
    /// Caller must ensure the CPU supports `avx2`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn new() -> Self {
        Self(())
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn hash_strip_avx2<const HAS_ALPHA: bool>(c0: __m256i, c1: __m256i, rgb_mask: __m256i) -> u64 {
    const M: [u32; 16] = crate::filtering::scroll::STRIP_HASH_MULS;
    let (cm0, cm1) = if HAS_ALPHA {
        (c0, c1)
    } else {
        (
            _mm256_and_si256(c0, rgb_mask),
            _mm256_and_si256(c1, rgb_mask),
        )
    };
    let me_lo = _mm256_setr_epi64x(M[0] as i64, M[2] as i64, M[4] as i64, M[6] as i64);
    let mo_lo = _mm256_setr_epi64x(M[1] as i64, M[3] as i64, M[5] as i64, M[7] as i64);
    let me_hi = _mm256_setr_epi64x(M[8] as i64, M[10] as i64, M[12] as i64, M[14] as i64);
    let mo_hi = _mm256_setr_epi64x(M[9] as i64, M[11] as i64, M[13] as i64, M[15] as i64);
    let a0 = _mm256_mul_epu32(cm0, me_lo);
    let a1 = _mm256_mul_epu32(_mm256_srli_epi64::<32>(cm0), mo_lo);
    let b0 = _mm256_mul_epu32(cm1, me_hi);
    let b1 = _mm256_mul_epu32(_mm256_srli_epi64::<32>(cm1), mo_hi);
    let t = _mm256_add_epi64(_mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1));
    let v128 = _mm_xor_si128(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
    let x0 = _mm_cvtsi128_si64(v128) as u64;
    let x1 = _mm_extract_epi64::<1>(v128) as u64;
    crate::filtering::scroll::finalize_strip_hash(x0, x1)
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `curr` and `prev` are each valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn probe_strip_activity_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> Option<bool> {
    // SAFETY: Caller guarantees AVX2 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
        let c0 = _mm256_loadu_si256(curr.cast::<__m256i>());
        let c1 = _mm256_loadu_si256(curr.add(8).cast::<__m256i>());
        let d0 = _mm256_xor_si256(c0, _mm256_loadu_si256(prev.cast::<__m256i>()));
        let d1 = _mm256_xor_si256(c1, _mm256_loadu_si256(prev.add(8).cast::<__m256i>()));
        let diff = _mm256_or_si256(d0, d1);
        let changed = if HAS_ALPHA {
            _mm256_testz_si256(diff, diff) == 0
        } else {
            _mm256_testz_si256(diff, rgb_mask) == 0
        };
        if !changed {
            return None;
        }
        let first = _mm256_broadcastd_epi32(_mm256_castsi256_si128(c0));
        let u = _mm256_or_si256(_mm256_xor_si256(c0, first), _mm256_xor_si256(c1, first));
        let non_uniform = if HAS_ALPHA {
            _mm256_testz_si256(u, u) == 0
        } else {
            _mm256_testz_si256(u, rgb_mask) == 0
        };
        Some(non_uniform)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `curr` and `prev` are each valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn probe_curr_strip_hash_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> (bool, Option<u64>) {
    // SAFETY: Caller guarantees AVX2 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
        let c0 = _mm256_loadu_si256(curr.cast::<__m256i>());
        let c1 = _mm256_loadu_si256(curr.add(8).cast::<__m256i>());
        let d0 = _mm256_xor_si256(c0, _mm256_loadu_si256(prev.cast::<__m256i>()));
        let d1 = _mm256_xor_si256(c1, _mm256_loadu_si256(prev.add(8).cast::<__m256i>()));
        let diff = _mm256_or_si256(d0, d1);
        let changed = if HAS_ALPHA {
            _mm256_testz_si256(diff, diff) == 0
        } else {
            _mm256_testz_si256(diff, rgb_mask) == 0
        };
        if !changed {
            return (false, None);
        }
        let first = _mm256_broadcastd_epi32(_mm256_castsi256_si128(c0));
        let u = _mm256_or_si256(_mm256_xor_si256(c0, first), _mm256_xor_si256(c1, first));
        let non_uniform = if HAS_ALPHA {
            _mm256_testz_si256(u, u) == 0
        } else {
            _mm256_testz_si256(u, rgb_mask) == 0
        };
        if !non_uniform {
            return (true, None);
        }
        (true, Some(hash_strip_avx2::<HAS_ALPHA>(c0, c1, rgb_mask)))
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `prev` is valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hash_prev_strip_non_uniform_impl<const HAS_ALPHA: bool>(
    prev: *const Vec4u8,
) -> Option<u64> {
    // SAFETY: Caller guarantees AVX2 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
        let p0 = _mm256_loadu_si256(prev.cast::<__m256i>());
        let p1 = _mm256_loadu_si256(prev.add(8).cast::<__m256i>());
        let first = _mm256_broadcastd_epi32(_mm256_castsi256_si128(p0));
        let u = _mm256_or_si256(_mm256_xor_si256(p0, first), _mm256_xor_si256(p1, first));
        let non_uniform = if HAS_ALPHA {
            _mm256_testz_si256(u, u) == 0
        } else {
            _mm256_testz_si256(u, rgb_mask) == 0
        };
        if !non_uniform {
            return None;
        }
        Some(hash_strip_avx2::<HAS_ALPHA>(p0, p1, rgb_mask))
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `curr`, `prev_src`, and `prev_dst` are each valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn score_strip_row_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev_src: *const Vec4u8,
    prev_dst: *const Vec4u8,
) -> i32 {
    // SAFETY: Caller guarantees AVX2 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
        let zero = _mm256_setzero_si256();
        let c0 = _mm256_loadu_si256(curr.cast::<__m256i>());
        let c1 = _mm256_loadu_si256(curr.add(8).cast::<__m256i>());
        let d0 = _mm256_xor_si256(c0, _mm256_loadu_si256(prev_src.cast::<__m256i>()));
        let d1 = _mm256_xor_si256(c1, _mm256_loadu_si256(prev_src.add(8).cast::<__m256i>()));
        let (dm0, dm1) = if HAS_ALPHA {
            (d0, d1)
        } else {
            (
                _mm256_and_si256(d0, rgb_mask),
                _mm256_and_si256(d1, rgb_mask),
            )
        };
        let eq0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(dm0, zero))) as u32;
        let eq1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(dm1, zero))) as u32;
        let eq_ps = eq0 | (eq1 << 8);
        if eq_ps.count_ones() < 12 {
            return -4;
        }
        let e0 = _mm256_xor_si256(c0, _mm256_loadu_si256(prev_dst.cast::<__m256i>()));
        let e1 = _mm256_xor_si256(c1, _mm256_loadu_si256(prev_dst.add(8).cast::<__m256i>()));
        let (em0, em1) = if HAS_ALPHA {
            (e0, e1)
        } else {
            (
                _mm256_and_si256(e0, rgb_mask),
                _mm256_and_si256(e1, rgb_mask),
            )
        };
        let eq_p0_0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(em0, zero))) as u32;
        let eq_p0_1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(em1, zero))) as u32;
        let eq_p0 = eq_p0_0 | (eq_p0_1 << 8);
        if (eq_ps & !eq_p0) != 0 { 3 } else { 0 }
    }
}

impl RowDiffKernel for Kernel {
    const STREAM_ALIGN: usize = 32;

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        // SAFETY: `Kernel` witnesses AVX2 support and caller upholds alignment.
        unsafe { splat_row_impl::<STREAM>(dst, pixel) };
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        // SAFETY: `Kernel` witnesses AVX2 support and caller upholds alignment.
        unsafe { copy_row_stream_impl(src, dst) };
    }

    #[inline(always)]
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: `self` witnesses AVX2; caller guarantees non-overlapping ranges.
        unsafe { simd_bytes::copy_bytes_stream::<Avx2Bytes>(src, dst, len) };
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { diff_and_update_row_impl::<HAS_ALPHA>(src, shadow) }
    }

    #[inline(always)]
    fn diff_and_update_copied_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        prev_shadow: &[Vec4u8],
        dst_shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses AVX2 support.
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
        // SAFETY: `Kernel` witnesses `avx2` support, and caller upholds pointer
        // bounds and non-overlapping invariants.
        unsafe { simd_bytes::copy_and_scan_row::<Avx2Bytes, HAS_ALPHA>(src, dst, n_px, first_word) }
    }

    #[inline(always)]
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool> {
        // SAFETY: `self` witnesses AVX2; caller guarantees 16 readable pixels.
        unsafe { probe_strip_activity_impl::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>) {
        // SAFETY: `self` witnesses AVX2; caller guarantees 16 readable pixels.
        unsafe { probe_curr_strip_hash_impl::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64> {
        // SAFETY: `self` witnesses AVX2; caller guarantees 16 readable pixels.
        unsafe { hash_prev_strip_non_uniform_impl::<HAS_ALPHA>(prev) }
    }

    #[inline(always)]
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32 {
        // SAFETY: `self` witnesses AVX2; caller guarantees 16 readable pixels.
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
        // SAFETY: `self` witnesses AVX2.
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
        // SAFETY: `self` witnesses `avx2`; caller upholds disjoint-row shadow invariants.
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
                // SAFETY: `self` witnesses `avx2`, `has_hw_vaes()` verified
                // `vaes + avx2 + aes`, and caller upholds disjoint-row shadow
                // invariants.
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
                // SAFETY: `self` witnesses `avx2`, `has_hw_aes()` verified `aes`,
                // and caller upholds disjoint-row shadow invariants.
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
        // SAFETY: `self` witnesses `avx2` and caller upholds disjoint-row shadow invariants.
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
            // SAFETY: `self` witnesses `avx2`, `has_hw_vaes()` verified `vaes + avx2 + aes`,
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
            // SAFETY: `self` witnesses `avx2`, `has_hw_aes()` verified `aes`,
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
        // SAFETY: `self` witnesses `avx2` and caller upholds disjoint-row shadow invariants.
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

impl_finish_active_row_band_aes!("avx2", "avx2,aes");
impl_finish_active_row_band_vaes!("avx2,vaes,aes");

impl AosKernel for Kernel {
    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA, false>(src, dst_bgr, dst_alpha, [0; 3]) };
    }

    #[inline(always)]
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_sub3_forward_and_costs_impl(cur, dst) }
    }

    #[inline(always)]
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_up_forward_and_costs_all4_impl(cur, prev, dst_up) }
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_sub3_forward_impl(src, dst) };
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_sub3_forward_in_place_impl(buf) };
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_sub3_inverse_impl(src, dst) };
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_up_inverse_impl(src, prev, dst) };
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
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
        // SAFETY: `Kernel` witnesses AVX2 support and caller upholds alignment.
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
        // SAFETY: `Kernel` witnesses AVX2 support and caller upholds alignment.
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
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // 32-byte alignment on `dst` when `STREAM` is `true` and fences.
        unsafe {
            merge_bgrx_alpha_row_impl::<STREAM, CONST_ALPHA>(src, alpha_row, const_alpha, dst);
        }
    }

    #[inline(always)]
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    ) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe {
            merge_bgrx_alpha_row_in_place_impl::<CONST_ALPHA>(pixels, alpha_row, const_alpha)
        };
    }

    #[inline(always)]
    fn is_constant_plane(self, data: &[u8]) -> Option<u8> {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { is_constant_plane_impl(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { simd_bytes::row_sub1_forward::<Avx2Bytes>(src, dst) };
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_up_forward_impl(cur, prev, dst) };
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_sub1_inverse_impl(src, dst) };
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn pack_palette_indices_impl(indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    }
    if n_colors <= 2 {
        let (in_chunks, in_rem) = indices.as_chunks::<32>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 4);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<4>().0) {
            let v: __m256i = bytemuck::cast(*src_chunk);
            let mask = _mm256_movemask_epi8(_mm256_slli_epi16::<7>(v)) as u32;
            *dst_chunk = mask.to_le_bytes();
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 2, out_rem);
        }
    } else if n_colors <= 4 {
        let (in_chunks, in_rem) = indices.as_chunks::<32>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 8);
        let mask3 = _mm256_set1_epi8(3);
        let mul1 = _mm256_set1_epi16(0x0401);
        let mul2 = _mm256_set1_epi32(0x0010_0001);
        let shuf = _mm256_setr_epi8(
            0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1,
        );
        let gather_d = _mm256_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<8>().0) {
            let v = _mm256_and_si256(bytemuck::cast(*src_chunk), mask3);
            let t1 = _mm256_maddubs_epi16(v, mul1);
            let t2 = _mm256_madd_epi16(t1, mul2);
            let pk = _mm256_shuffle_epi8(t2, shuf);
            let pk64 = _mm256_permutevar8x32_epi32(pk, gather_d);
            *dst_chunk = _mm_cvtsi128_si64(_mm256_castsi256_si128(pk64)).to_ne_bytes();
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 4, out_rem);
        }
    } else if n_colors <= 16 {
        let (in_chunks, mut in_rem) = indices.as_chunks::<64>();
        let (out_head, mut out_rem) = packed.split_at_mut(in_chunks.len() * 32);
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mul16 = _mm256_set1_epi16(0x1001);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<32>().0) {
            let [r0, r1]: [__m256i; 2] = bytemuck::cast(*src_chunk);
            let v0 = _mm256_and_si256(r0, mask_0f);
            let v1 = _mm256_and_si256(r1, mask_0f);
            let t0 = _mm256_maddubs_epi16(v0, mul16);
            let t1 = _mm256_maddubs_epi16(v1, mul16);
            let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(t0, t1));
            *dst_chunk = bytemuck::cast(pk);
        }
        if let Some((src32, rest_in)) = in_rem.split_first_chunk::<32>() {
            let (dst16, rest_out) = out_rem.split_at_mut(16);
            let v = _mm256_and_si256(bytemuck::cast(*src32), mask_0f);
            let t = _mm256_maddubs_epi16(v, mul16);
            let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(t, t));
            dst16.copy_from_slice(&bytemuck::cast::<__m128i, [u8; 16]>(
                _mm256_castsi256_si128(pk),
            ));
            in_rem = rest_in;
            out_rem = rest_out;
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
/// Caller must guarantee AVX2 support and satisfy `packed` / `STREAM` alignment
/// preconditions of [`PaletteKernel::decode_palette_1bpp_row`].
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
            || ((dst.as_mut_ptr() as usize).is_multiple_of(32)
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
    if x + 8 <= tw {
        debug_assert_eq!(pos & 7, 0);
        let mut bi = pos >> 3;
        let end32 = x + ((tw - x) / 32) * 32;
        let end8 = if STREAM { tw } else { x + ((tw - x) / 8) * 8 };
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 32-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            let vc0 =
                _mm256_castsi256_ps(_mm256_set1_epi32(
                    u32::from_le_bytes([c0.0, c0.1, c0.2, c0.3]) as i32,
                ));
            let vc1 =
                _mm256_castsi256_ps(_mm256_set1_epi32(
                    u32::from_le_bytes([c1.0, c1.1, c1.2, c1.3]) as i32,
                ));
            let sh0 = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
            let sh1 = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
            let sh2 = _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8);
            let sh3 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end32 {
                let w = _mm256_set1_epi32(
                    u32::from_le(src.add(bi).cast::<u32>().read_unaligned()) as i32
                );
                let p0 = _mm256_castps_si256(_mm256_blendv_ps(
                    vc0,
                    vc1,
                    _mm256_castsi256_ps(_mm256_sllv_epi32(w, sh0)),
                ));
                let p1 = _mm256_castps_si256(_mm256_blendv_ps(
                    vc0,
                    vc1,
                    _mm256_castsi256_ps(_mm256_sllv_epi32(w, sh1)),
                ));
                let p2 = _mm256_castps_si256(_mm256_blendv_ps(
                    vc0,
                    vc1,
                    _mm256_castsi256_ps(_mm256_sllv_epi32(w, sh2)),
                ));
                let p3 = _mm256_castps_si256(_mm256_blendv_ps(
                    vc0,
                    vc1,
                    _mm256_castsi256_ps(_mm256_sllv_epi32(w, sh3)),
                ));
                let p = out.add(x).cast::<__m256i>();
                if STREAM {
                    _mm256_stream_si256(p, p0);
                    _mm256_stream_si256(p.add(1), p1);
                    _mm256_stream_si256(p.add(2), p2);
                    _mm256_stream_si256(p.add(3), p3);
                } else {
                    _mm256_storeu_si256(p, p0);
                    _mm256_storeu_si256(p.add(1), p1);
                    _mm256_storeu_si256(p.add(2), p2);
                    _mm256_storeu_si256(p.add(3), p3);
                }
                x += 32;
                bi += 4;
            }
            while x < end8 {
                let b = _mm256_set1_epi8(*src.add(bi) as i8);
                let px = _mm256_castps_si256(_mm256_blendv_ps(
                    vc0,
                    vc1,
                    _mm256_castsi256_ps(_mm256_sllv_epi32(b, sh0)),
                ));
                let p = out.add(x).cast::<__m256i>();
                if STREAM {
                    _mm256_stream_si256(p, px);
                } else {
                    _mm256_storeu_si256(p, px);
                }
                x += 8;
                bi += 1;
            }
        }
        pos = bi << 3;
    }
    if !STREAM && x < tw {
        decode_palette_1bpp_scalar(c0, c1, packed, pos, &mut dst[x..]);
    }
}

/// # Safety
/// Caller must guarantee AVX2 support and satisfy `packed` / `STREAM` alignment
/// preconditions of [`PaletteKernel::decode_palette_2bpp_row`].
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
            || ((dst.as_mut_ptr() as usize).is_multiple_of(32)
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
    if x + 8 <= tw {
        debug_assert_eq!(pos & 3, 0);
        let mut bi = pos >> 2;
        let end16 = if STREAM { tw } else { x + ((tw - x) / 16) * 16 };
        let end8 = x + ((tw - x) / 8) * 8;
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 32-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            // Replicating `[c0, c1, c2, c3]` into both 128-bit halves makes
            // `vpermd` (`idx[2:0]`) wrap modulo 4 with zero `vpand` mask.
            let lut_256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.as_ptr().cast()));
            let sh0 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            let sh1 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end16 {
                let w = _mm256_set1_epi32(
                    u32::from_le(src.add(bi).cast::<u32>().read_unaligned()) as i32
                );
                let p0 = _mm256_permutevar8x32_epi32(lut_256, _mm256_srlv_epi32(w, sh0));
                let p1 = _mm256_permutevar8x32_epi32(lut_256, _mm256_srlv_epi32(w, sh1));
                let p = out.add(x).cast::<__m256i>();
                if STREAM {
                    _mm256_stream_si256(p, p0);
                    _mm256_stream_si256(p.add(1), p1);
                } else {
                    _mm256_storeu_si256(p, p0);
                    _mm256_storeu_si256(p.add(1), p1);
                }
                x += 16;
                bi += 4;
            }
            if !STREAM && x < end8 {
                let w = _mm256_set1_epi32(i32::from(u16::from_le(
                    src.add(bi).cast::<u16>().read_unaligned(),
                )));
                let p0 = _mm256_permutevar8x32_epi32(lut_256, _mm256_srlv_epi32(w, sh0));
                let p = out.add(x).cast::<__m256i>();
                _mm256_storeu_si256(p, p0);
                x += 8;
                bi += 2;
            }
        }
        pos = bi << 2;
    }
    if !STREAM && x < tw {
        decode_palette_2bpp_scalar(lut, packed, pos, &mut dst[x..]);
    }
}

/// # Safety
/// Caller must guarantee AVX2 support and satisfy `packed` / `STREAM` alignment
/// preconditions of [`PaletteKernel::decode_palette_4bpp_row`].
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
            || ((dst.as_mut_ptr() as usize).is_multiple_of(32)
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
        let end32 = x + ((tw - x) / 32) * 32;
        let end16 = if STREAM { tw } else { x + ((tw - x) / 16) * 16 };
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 32-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            let b_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.b.as_ptr().cast()));
            let g_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.g.as_ptr().cast()));
            let r_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.r.as_ptr().cast()));
            let a_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.a.as_ptr().cast()));
            // De-interleave 16-bit pairs into even/odd halves so in-lane
            // AVX2 `unpacklo/hi` yields `[P0..7, P8..15, P16..23, P24..31]`
            // with zero cross-lane output shuffles.
            let deint_w = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
            let mask_0f = _mm256_set1_epi8(0x0F);
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end32 {
                let raw = _mm_loadu_si128(src.add(bi).cast());
                let grouped = _mm_shuffle_epi8(raw, deint_w);
                let g256 = _mm256_permute4x64_epi64::<0x10>(_mm256_zextsi128_si256(grouped));
                let lo = _mm256_and_si256(g256, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(g256), mask_0f);
                let idx = _mm256_unpacklo_epi8(lo, hi);

                let b = _mm256_shuffle_epi8(b_lut, idx);
                let g = _mm256_shuffle_epi8(g_lut, idx);
                let r = _mm256_shuffle_epi8(r_lut, idx);
                let a = _mm256_shuffle_epi8(a_lut, idx);

                let bg_lo = _mm256_unpacklo_epi8(b, g);
                let bg_hi = _mm256_unpackhi_epi8(b, g);
                let ra_lo = _mm256_unpacklo_epi8(r, a);
                let ra_hi = _mm256_unpackhi_epi8(r, a);

                let out0 = _mm256_unpacklo_epi16(bg_lo, ra_lo);
                let out1 = _mm256_unpackhi_epi16(bg_lo, ra_lo);
                let out2 = _mm256_unpacklo_epi16(bg_hi, ra_hi);
                let out3 = _mm256_unpackhi_epi16(bg_hi, ra_hi);

                let p = out.add(x).cast::<__m256i>();
                if STREAM {
                    _mm256_stream_si256(p, out0);
                    _mm256_stream_si256(p.add(1), out1);
                    _mm256_stream_si256(p.add(2), out2);
                    _mm256_stream_si256(p.add(3), out3);
                } else {
                    _mm256_storeu_si256(p, out0);
                    _mm256_storeu_si256(p.add(1), out1);
                    _mm256_storeu_si256(p.add(2), out2);
                    _mm256_storeu_si256(p.add(3), out3);
                }
                x += 32;
                bi += 16;
            }
            if x < end16 {
                let raw = _mm_loadl_epi64(src.add(bi).cast());
                let grouped = _mm_shuffle_epi8(raw, deint_w);
                let g256 = _mm256_permute4x64_epi64::<0x10>(_mm256_zextsi128_si256(grouped));
                let lo = _mm256_and_si256(g256, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(g256), mask_0f);
                let idx = _mm256_unpacklo_epi8(lo, hi);

                let b = _mm256_shuffle_epi8(b_lut, idx);
                let g = _mm256_shuffle_epi8(g_lut, idx);
                let r = _mm256_shuffle_epi8(r_lut, idx);
                let a = _mm256_shuffle_epi8(a_lut, idx);

                let bg_lo = _mm256_unpacklo_epi8(b, g);
                let ra_lo = _mm256_unpacklo_epi8(r, a);
                let out0 = _mm256_unpacklo_epi16(bg_lo, ra_lo);
                let out1 = _mm256_unpackhi_epi16(bg_lo, ra_lo);

                let p = out.add(x).cast::<__m256i>();
                if STREAM {
                    _mm256_stream_si256(p, out0);
                    _mm256_stream_si256(p.add(1), out1);
                } else {
                    _mm256_storeu_si256(p, out0);
                    _mm256_storeu_si256(p.add(1), out1);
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
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn scan_bimodal_row_impl(row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
    let tw = row.len();
    assert!(tw >= 2, "scan_bimodal_row requires at least 2 pixels.");
    if tw < 9 {
        return scan_bimodal_row_scalar(row);
    }
    let row_ptr = row.ptr();
    // SAFETY: `#[target_feature(enable = "avx2")]` is active, and `row` is
    // valid for `tw >= 9` pixels so every 8-pixel (`32 B`) load at `x - 1` and
    // `x` (`1 <= x <= tw - 8`) and tail loads at `tw - 9` and `tw - 8` stay
    // strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm256_set1_epi32(0x00FF_FFFF);
        let v_smooth = _mm256_set1_epi8(BIMODAL_SMOOTH_MAX_DELTA.cast_signed());
        let v_sharp_m1 = _mm256_set1_epi8((BIMODAL_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm256_setzero_si256();
        let mut v_smooth_acc = zero;

        let mut sharp = 0usize;
        let mut runs = 0usize;
        let mut prev_sharp = 0u32;
        let mut x = 1usize;

        while x + 8 <= tw {
            let a = _mm256_loadu_si256(row_ptr.add(x - 1).cast::<__m256i>());
            let b = _mm256_loadu_si256(row_ptr.add(x).cast::<__m256i>());
            let diff = _mm256_and_si256(
                _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b)),
                mask_rgb,
            );
            let sm_lane = _mm256_cmpeq_epi32(_mm256_subs_epu8(diff, v_smooth), zero);
            v_smooth_acc = _mm256_sub_epi32(v_smooth_acc, sm_lane);
            let not_sh = _mm256_cmpeq_epi32(_mm256_subs_epu8(diff, v_sharp_m1), zero);
            let sh = _mm256_movemask_ps(_mm256_castsi256_ps(not_sh)).cast_unsigned() ^ 0xFF;
            sharp += sh.count_ones() as usize;
            runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
            prev_sharp = sh >> 7;
            x += 8;
        }

        let lo = _mm256_castsi256_si128(v_smooth_acc);
        let hi = _mm256_extracti128_si256::<1>(v_smooth_acc);
        let sum4 = _mm_add_epi32(lo, hi);
        let sum2 = _mm_add_epi32(sum4, _mm_srli_si128::<8>(sum4));
        let sum1 = _mm_add_epi32(sum2, _mm_srli_si128::<4>(sum2));
        let mut smooth = _mm_cvtsi128_si32(sum1).cast_unsigned() as usize;

        if x < tw {
            let shift = 8 - (tw - x);
            let a = _mm256_loadu_si256(row_ptr.add(tw - 9).cast::<__m256i>());
            let b = _mm256_loadu_si256(row_ptr.add(tw - 8).cast::<__m256i>());
            let diff = _mm256_and_si256(
                _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b)),
                mask_rgb,
            );
            let sm_lane = _mm256_cmpeq_epi32(_mm256_subs_epu8(diff, v_smooth), zero);
            let sm = _mm256_movemask_ps(_mm256_castsi256_ps(sm_lane)).cast_unsigned() >> shift;
            let not_sh = _mm256_cmpeq_epi32(_mm256_subs_epu8(diff, v_sharp_m1), zero);
            let sh =
                (_mm256_movemask_ps(_mm256_castsi256_ps(not_sh)).cast_unsigned() ^ 0xFF) >> shift;
            smooth += sm.count_ones() as usize;
            sharp += sh.count_ones() as usize;
            runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
        }

        (smooth, sharp, runs)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `r0` and `r1` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn has_chroma_bleed_2x2_row_pair_impl(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> bool {
    let w2 = tw & !1;
    if w2 < 8 {
        // SAFETY: Caller guarantees `r0` and `r1` are each valid for `tw >= w2` reads.
        return unsafe { has_chroma_bleed_2x2_row_pair_scalar(r0, r1, w2) };
    }
    // SAFETY: Caller guarantees AVX2 and `r0`/`r1` valid for `tw >= w2 >= 8`
    // reads; every 8-pixel (`32 B`) load at `x` (`x + 8 <= w2`) or `w2 - 8`
    // stays strictly inside `[0..w2)`. Because `w2` is even, `w2 - 8` is even
    // and stays aligned to the `2x2` block grid.
    unsafe {
        let m_br = _mm256_set1_epi32(0x00FF_00FF);
        let shuf_g = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1,
        ));
        let shuf_swap16 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        ));
        let vth = _mm256_set1_epi32(
            (i32::from(CHROMA_BLEED_V_THRESH - 1) << 16) | i32::from(CHROMA_BLEED_U_THRESH - 1),
        );
        let check_8px = |p0: __m256i, p1: __m256i| -> __m256i {
            let c0 = _mm256_sub_epi16(_mm256_and_si256(p0, m_br), _mm256_shuffle_epi8(p0, shuf_g));
            let c1 = _mm256_sub_epi16(_mm256_and_si256(p1, m_br), _mm256_shuffle_epi8(p1, shuf_g));
            let uv0 = _mm256_sub_epi16(
                _mm256_add_epi16(_mm256_add_epi16(c0, c0), c0),
                _mm256_shuffle_epi8(c0, shuf_swap16),
            );
            let uv1 = _mm256_sub_epi16(
                _mm256_add_epi16(_mm256_add_epi16(c1, c1), c1),
                _mm256_shuffle_epi8(c1, shuf_swap16),
            );
            let vmin = _mm256_min_epi16(uv0, uv1);
            let vmax = _mm256_max_epi16(uv0, uv1);
            let bmin = _mm256_min_epi16(vmin, _mm256_shuffle_epi32::<0xB1>(vmin));
            let bmax = _mm256_max_epi16(vmax, _mm256_shuffle_epi32::<0xB1>(vmax));
            _mm256_cmpgt_epi16(_mm256_sub_epi16(bmax, bmin), vth)
        };

        let mut x = 0usize;
        while x + 16 <= w2 {
            let gt0 = check_8px(
                _mm256_loadu_si256(r0.add(x).cast::<__m256i>()),
                _mm256_loadu_si256(r1.add(x).cast::<__m256i>()),
            );
            let gt1 = check_8px(
                _mm256_loadu_si256(r0.add(x + 8).cast::<__m256i>()),
                _mm256_loadu_si256(r1.add(x + 8).cast::<__m256i>()),
            );
            if _mm256_movemask_epi8(_mm256_or_si256(gt0, gt1)) != 0 {
                return true;
            }
            x += 16;
        }
        if x + 8 <= w2 {
            let gt = check_8px(
                _mm256_loadu_si256(r0.add(x).cast::<__m256i>()),
                _mm256_loadu_si256(r1.add(x).cast::<__m256i>()),
            );
            if _mm256_movemask_epi8(gt) != 0 {
                return true;
            }
            x += 8;
        }
        if x < w2 {
            let gt = check_8px(
                _mm256_loadu_si256(r0.add(w2 - 8).cast::<__m256i>()),
                _mm256_loadu_si256(r1.add(w2 - 8).cast::<__m256i>()),
            );
            return _mm256_movemask_epi8(gt) != 0;
        }
        false
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `row_ptr` is valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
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
    if tw < 9 {
        // SAFETY: Caller guarantees `row_ptr` valid for `tw` reads.
        return unsafe {
            scan_guillotine_strip_row_scalar(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh)
        };
    }
    // SAFETY: Caller guarantees AVX2 and `row_ptr` valid for `tw >= 9` pixels;
    // every 8-pixel (`32 B`) load at `x - 1` and `x` (`1 <= x <= tw - 8`) stays
    // strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm256_set1_epi32(0x00FF_FFFF);
        let v_smooth = _mm256_set1_epi8(BIMODAL_SMOOTH_MAX_DELTA.cast_signed());
        let v_sharp_m1 = _mm256_set1_epi8((BIMODAL_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm256_setzero_si256();

        let eval_8px = |a: __m256i, b: __m256i| -> (u32, u32) {
            let diff = _mm256_and_si256(
                _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b)),
                mask_rgb,
            );
            let sm = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_subs_epu8(diff, v_smooth),
                zero,
            )))
            .cast_unsigned();
            let nsh = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_subs_epu8(diff, v_sharp_m1),
                zero,
            )))
            .cast_unsigned();
            (sm, nsh)
        };

        // Prefix `x = 1..8` (7 pairs, all in strip 0).
        let (sm0, nsh0) = eval_8px(
            _mm256_loadu_si256(row_ptr.cast::<__m256i>()),
            _mm256_loadu_si256(row_ptr.add(1).cast::<__m256i>()),
        );
        let sm = sm0 & 0x7F;
        let sh = (nsh0 ^ 0xFF) & 0x7F;
        let sm_c = sm.count_ones() as usize;
        let sh_c = sh.count_ones() as usize;
        sx_sm[0] += sm_c as u16;
        sx_mid[0] += (7 - sm_c - sh_c) as u16;
        sx_sh[0] += sh_c as u16;
        let mut row_sm = sm_c;
        let mut row_sh = sh_c;
        let mut row_runs = (sh & !(sh << 1)).count_ones() as usize;
        let mut prev_sh = (sh >> 6) & 1;

        let mut x = 8usize;
        if shift == 4 && x + 8 <= tw {
            // Complete strip 0 (`x = 8..16`) so the 16-pixel loop below aligns
            // each iteration to a single 16-pixel strip (`x >> 4`).
            let (sm_raw, nsh_raw) = eval_8px(
                _mm256_loadu_si256(row_ptr.add(7).cast::<__m256i>()),
                _mm256_loadu_si256(row_ptr.add(8).cast::<__m256i>()),
            );
            let sh_m = nsh_raw ^ 0xFF;
            let sm_c = sm_raw.count_ones() as usize;
            let sh_c = sh_m.count_ones() as usize;
            sx_sm[0] += sm_c as u16;
            sx_mid[0] += (8 - sm_c - sh_c) as u16;
            sx_sh[0] += sh_c as u16;
            row_sm += sm_c;
            row_sh += sh_c;
            row_runs += (sh_m & !((sh_m << 1) | prev_sh)).count_ones() as usize;
            prev_sh = sh_m >> 7;
            x = 16;
            while x + 16 <= tw {
                let (sm_a, nsh_a) = eval_8px(
                    _mm256_loadu_si256(row_ptr.add(x - 1).cast::<__m256i>()),
                    _mm256_loadu_si256(row_ptr.add(x).cast::<__m256i>()),
                );
                let (sm_b, nsh_b) = eval_8px(
                    _mm256_loadu_si256(row_ptr.add(x + 7).cast::<__m256i>()),
                    _mm256_loadu_si256(row_ptr.add(x + 8).cast::<__m256i>()),
                );
                let sh_16 = (nsh_a ^ 0xFF) | ((nsh_b ^ 0xFF) << 8);
                let sm_c = (sm_a | (sm_b << 8)).count_ones() as usize;
                let sh_c = sh_16.count_ones() as usize;
                let bx = (x >> 4) & 7;
                sx_sm[bx] += sm_c as u16;
                sx_mid[bx] += (16 - sm_c - sh_c) as u16;
                sx_sh[bx] += sh_c as u16;
                row_sm += sm_c;
                row_sh += sh_c;
                row_runs += (sh_16 & !((sh_16 << 1) | prev_sh)).count_ones() as usize;
                prev_sh = sh_16 >> 15;
                x += 16;
            }
        }
        while x + 8 <= tw {
            let (sm_raw, nsh_raw) = eval_8px(
                _mm256_loadu_si256(row_ptr.add(x - 1).cast::<__m256i>()),
                _mm256_loadu_si256(row_ptr.add(x).cast::<__m256i>()),
            );
            let sh_m = nsh_raw ^ 0xFF;
            let sm_c = sm_raw.count_ones() as usize;
            let sh_c = sh_m.count_ones() as usize;
            // `x < tw <= 128` and `shift >= 3`, so `x >> shift < 16`.
            let bx = (x >> shift) & 15;
            sx_sm[bx] += sm_c as u16;
            sx_mid[bx] += (8 - sm_c - sh_c) as u16;
            sx_sh[bx] += sh_c as u16;
            row_sm += sm_c;
            row_sh += sh_c;
            row_runs += (sh_m & !((sh_m << 1) | prev_sh)).count_ones() as usize;
            prev_sh = sh_m >> 7;
            x += 8;
        }

        if x < tw {
            let rem = tw - x;
            let drop_bits = 8 - rem;
            let (sm_raw, nsh_raw) = eval_8px(
                _mm256_loadu_si256(row_ptr.add(tw - 9).cast::<__m256i>()),
                _mm256_loadu_si256(row_ptr.add(tw - 8).cast::<__m256i>()),
            );
            let sm_m = sm_raw >> drop_bits;
            let sh_m = (nsh_raw ^ 0xFF) >> drop_bits;
            let sm_c = sm_m.count_ones() as usize;
            let sh_c = sh_m.count_ones() as usize;
            let bx = (x >> shift) & 15;
            sx_sm[bx] += sm_c as u16;
            sx_mid[bx] += (rem - sm_c - sh_c) as u16;
            sx_sh[bx] += sh_c as u16;
            row_sm += sm_c;
            row_sh += sh_c;
            row_runs += (sh_m & !((sh_m << 1) | prev_sh)).count_ones() as usize;
        }

        (row_sm, (tw - 1) - row_sm - row_sh, row_sh, row_runs)
    }
}

/// # Safety
/// Caller must guarantee AVX2 support and satisfy `packed_row` / `STREAM`
/// alignment preconditions of [`PaletteKernel::decode_palette_8bpp_row`].
#[inline(always)]
unsafe fn decode_palette_8bpp_row_impl<const STREAM: bool>(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(packed_row.len(), tw);
    debug_assert!(
        !STREAM || ((dst.as_mut_ptr() as usize).is_multiple_of(32) && tw.is_multiple_of(16))
    );
    let lim = if STREAM { tw } else { (tw / 8) * 8 };
    // SAFETY: `packed_row.len() == tw` was asserted above, and caller guarantees
    // 32-byte alignment on `dst` when `STREAM` is `true`.
    unsafe {
        let src = packed_row.as_ptr();
        let out = dst.as_mut_ptr();
        let mut x = 0usize;
        while x < lim {
            let w0 = u32::from_le(src.add(x).cast::<u32>().read_unaligned());
            let w1 = u32::from_le(src.add(x + 4).cast::<u32>().read_unaligned());
            let v = _mm256_setr_epi32(
                lut[(w0 & 0xFF) as usize] as i32,
                lut[((w0 >> 8) & 0xFF) as usize] as i32,
                lut[((w0 >> 16) & 0xFF) as usize] as i32,
                lut[(w0 >> 24) as usize] as i32,
                lut[(w1 & 0xFF) as usize] as i32,
                lut[((w1 >> 8) & 0xFF) as usize] as i32,
                lut[((w1 >> 16) & 0xFF) as usize] as i32,
                lut[(w1 >> 24) as usize] as i32,
            );
            let p = out.add(x).cast::<__m256i>();
            if STREAM {
                _mm256_stream_si256(p, v);
            } else {
                _mm256_storeu_si256(p, v);
            }
            x += 8;
        }
    }
    if !STREAM && lim < tw {
        decode_palette_8bpp_scalar(lut, &packed_row[lim..], &mut dst[lim..]);
    }
}

impl PaletteKernel for Kernel {
    #[inline(always)]
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { simd_bytes::validate_palette_indices::<Avx2Bytes>(n_colors, packed) }
    }

    #[inline(always)]
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
        // SAFETY: `self` witnesses `avx2` support.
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
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // `packed` and `STREAM` alignment invariants.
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
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // `packed` and `STREAM` alignment invariants.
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
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // `packed` and `STREAM` alignment invariants.
        unsafe { decode_palette_4bpp_row_impl::<STREAM>(lut, packed, idx_pos, dst) }
    }

    #[inline(always)]
    unsafe fn decode_palette_8bpp_row<const STREAM: bool>(
        self,
        lut: &[u32; MAX_PALETTE_COLORS],
        packed_row: &[u8],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // `packed_row` and `STREAM` alignment invariants.
        unsafe { decode_palette_8bpp_row_impl::<STREAM>(lut, packed_row, dst) }
    }

    #[inline(always)]
    fn scan_bimodal_row(self, row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { scan_bimodal_row_impl(row) }
    }

    #[inline(always)]
    unsafe fn has_chroma_bleed_2x2_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> bool {
        // SAFETY: `self` witnesses `avx2` support; caller guarantees `r0` and `r1` are valid for `tw`.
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
        // SAFETY: `self` witnesses `avx2` support; caller guarantees `row_ptr` valid for `tw` reads.
        unsafe { scan_guillotine_strip_row_impl(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh) }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn hsum_epi32_256(v: __m256i) -> usize {
    let sum4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let sum2 = _mm_add_epi32(sum4, _mm_srli_si128::<8>(sum4));
    let sum1 = _mm_add_epi32(sum2, _mm_srli_si128::<4>(sum2));
    _mm_cvtsi128_si32(sum1).cast_unsigned() as usize
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `r0` and `r1` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scan_sel_s8_row_pair_impl(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> SelS8RowCounts {
    if tw < 9 {
        // SAFETY: Caller guarantees `r0` and `r1` are valid for `tw >= 2` reads.
        return unsafe { scan_sel_s8_row_pair_scalar(r0, r1, tw) };
    }
    // SAFETY: Caller guarantees AVX2 and `r0`/`r1` valid for `tw >= 9` pixels;
    // every 8-pixel (`32 B`) load stays strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm256_set1_epi32(0x00FF_FFFF);
        let v_s8 = _mm256_set1_epi8(SEL_S8_SMALL_MAX_DELTA.cast_signed());
        let v_sh24_m1 = _mm256_set1_epi8((SEL_S8_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm256_setzero_si256();

        let mut h_zero_acc = zero;
        let mut h_le8_acc = zero;
        let mut h_lt24_acc = zero;
        let mut x = 1usize;
        while x + 8 <= tw {
            let a = _mm256_loadu_si256(r0.add(x - 1).cast::<__m256i>());
            let b = _mm256_loadu_si256(r0.add(x).cast::<__m256i>());
            let diff = _mm256_and_si256(
                _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b)),
                mask_rgb,
            );
            h_zero_acc = _mm256_sub_epi32(h_zero_acc, _mm256_cmpeq_epi32(diff, zero));
            h_le8_acc = _mm256_sub_epi32(
                h_le8_acc,
                _mm256_cmpeq_epi32(_mm256_subs_epu8(diff, v_s8), zero),
            );
            h_lt24_acc = _mm256_sub_epi32(
                h_lt24_acc,
                _mm256_cmpeq_epi32(_mm256_subs_epu8(diff, v_sh24_m1), zero),
            );
            x += 8;
        }
        let mut h_zero = hsum_epi32_256(h_zero_acc);
        let mut h_le8 = hsum_epi32_256(h_le8_acc);
        let mut h_lt24 = hsum_epi32_256(h_lt24_acc);
        if x < tw {
            let shift = 8 - (tw - x);
            let a = _mm256_loadu_si256(r0.add(tw - 9).cast::<__m256i>());
            let b = _mm256_loadu_si256(r0.add(tw - 8).cast::<__m256i>());
            let diff = _mm256_and_si256(
                _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b)),
                mask_rgb,
            );
            let m_z = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(diff, zero)))
                .cast_unsigned()
                >> shift;
            let m_le8 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_subs_epu8(diff, v_s8),
                zero,
            )))
            .cast_unsigned()
                >> shift;
            let m_lt24 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_subs_epu8(diff, v_sh24_m1),
                zero,
            )))
            .cast_unsigned()
                >> shift;
            h_zero += m_z.count_ones() as usize;
            h_le8 += m_le8.count_ones() as usize;
            h_lt24 += m_lt24.count_ones() as usize;
        }

        let mut v_zero_acc = zero;
        let mut v_le8_acc = zero;
        let mut vx = 0usize;
        while vx + 8 <= tw {
            let a = _mm256_loadu_si256(r0.add(vx).cast::<__m256i>());
            let b = _mm256_loadu_si256(r1.add(vx).cast::<__m256i>());
            let diff = _mm256_and_si256(
                _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b)),
                mask_rgb,
            );
            v_zero_acc = _mm256_sub_epi32(v_zero_acc, _mm256_cmpeq_epi32(diff, zero));
            v_le8_acc = _mm256_sub_epi32(
                v_le8_acc,
                _mm256_cmpeq_epi32(_mm256_subs_epu8(diff, v_s8), zero),
            );
            vx += 8;
        }
        let mut v_zero = hsum_epi32_256(v_zero_acc);
        let mut v_le8 = hsum_epi32_256(v_le8_acc);
        if vx < tw {
            let shift = 8 - (tw - vx);
            let a = _mm256_loadu_si256(r0.add(tw - 8).cast::<__m256i>());
            let b = _mm256_loadu_si256(r1.add(tw - 8).cast::<__m256i>());
            let diff = _mm256_and_si256(
                _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b)),
                mask_rgb,
            );
            let m_z = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(diff, zero)))
                .cast_unsigned()
                >> shift;
            let m_le8 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_subs_epu8(diff, v_s8),
                zero,
            )))
            .cast_unsigned()
                >> shift;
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

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rows_eq_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
    let mut x = 0usize;
    // SAFETY: Caller guarantees AVX2 and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm256_set1_epi32(0x00FF_FFFF);
        while x + 8 <= tw {
            let va = _mm256_loadu_si256(a.add(x).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.add(x).cast::<__m256i>());
            if _mm256_testz_si256(_mm256_xor_si256(va, vb), mask_rgb) == 0 {
                return false;
            }
            x += 8;
        }
        if x < tw {
            return rows_eq_rgb_scalar(a.add(x), b.add(x), tw - x);
        }
    }
    true
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn transpose8x8_u32_avx2(r: &mut [__m256i; 8]) {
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
/// Caller must ensure the CPU supports `avx2` and `dst` is valid for 28 consecutive writable bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_sg_bgr3_sub_8px_avx2(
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
/// Caller must ensure the CPU supports `avx2` and `src` is valid for 28 consecutive initialized readable bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_sg_bgr3_add_8px_avx2(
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
/// Caller must ensure the CPU supports `avx2` and `rem_b <= 28` and `off + rem_b <= src.len()`.
#[target_feature(enable = "avx2")]
#[cold]
#[inline(never)]
unsafe fn load_sg_bgr3_add_tail_avx2(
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
    // SAFETY: `tail` has 28 initialized readable bytes and AVX2 is enabled.
    unsafe { load_sg_bgr3_add_8px_avx2(tail.as_ptr(), shuf_unpk, shuf_g, amask, add_sg) }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `len <= 144`, `src` is valid for `len` readable bytes, and `dst` is valid for `len` writable bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_col_bytes_avx2(src: *const u8, dst: *mut u8, len: usize) {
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
/// Caller must ensure the CPU supports `avx2` and `col_ptr` is valid for 176 writable bytes and `start < col_b <= 144`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn zero_pad_col_avx2(col_ptr: *mut u8, start: usize, col_b: usize, zero: __m256i) {
    // Loop-free 32-byte zero stores prevent `LoopIdiomRecognize` from emitting
    // `vzeroupper` + `memset`. Each `start + k * 32 < col_b <= 144` writes at
    // most up to byte `175 < 176` inside the `ColBuf8` slot.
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
/// Caller must ensure the CPU supports `avx2` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_first_diff_x_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
    let mut x = 0usize;
    // SAFETY: Caller guarantees AVX2 and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm256_set1_epi32(0x00FF_FFFF);
        let zero = _mm256_setzero_si256();
        while x + 8 <= tw {
            let va = _mm256_loadu_si256(a.add(x).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.add(x).cast::<__m256i>());
            let diff = _mm256_and_si256(_mm256_xor_si256(va, vb), mask_rgb);
            let eq = _mm256_cmpeq_epi32(diff, zero);
            let neq = (_mm256_movemask_ps(_mm256_castsi256_ps(eq)).cast_unsigned() ^ 0xFF) & 0xFF;
            if neq != 0 {
                return (x + neq.trailing_zeros() as usize) as u16;
            }
            x += 8;
        }
        if x < tw {
            return (x as u16) + row_first_diff_x_rgb_scalar(a.add(x), b.add(x), tw - x);
        }
    }
    tw as u16
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_last_diff_end_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
    let mut x = tw;
    // SAFETY: Caller guarantees AVX2 and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm256_set1_epi32(0x00FF_FFFF);
        let zero = _mm256_setzero_si256();
        while x >= 8 {
            x -= 8;
            let va = _mm256_loadu_si256(a.add(x).cast::<__m256i>());
            let vb = _mm256_loadu_si256(b.add(x).cast::<__m256i>());
            let diff = _mm256_and_si256(_mm256_xor_si256(va, vb), mask_rgb);
            let eq = _mm256_cmpeq_epi32(diff, zero);
            let neq = (_mm256_movemask_ps(_mm256_castsi256_ps(eq)).cast_unsigned() ^ 0xFF) & 0xFF;
            if neq != 0 {
                return (x + (32 - neq.leading_zeros() as usize)) as u16;
            }
        }
        if x > 0 {
            return row_last_diff_end_rgb_scalar(a, b, x);
        }
    }
    0
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn build_side_rep_words_impl<const IS_LEFT: bool>(
    bounds: &[u16; TILE_H],
    bh: usize,
    sx: u16,
) -> [u64; 4] {
    assert!(bh <= TILE_H);
    let mut words = [0u64; 4];
    let n_words = bh.div_ceil(64);
    let vsx = _mm256_set1_epi16(sx.cast_signed());
    let base = bounds.as_ptr();
    // SAFETY: `bounds` has `TILE_H = 256` initialized `u16`s, so every
    // 16-element (`32 B`) load at `w_idx * 64 + {0, 16, 32, 48}` (`w_idx < 4`)
    // is strictly in bounds.
    unsafe {
        for (w_idx, slot) in words.iter_mut().enumerate().take(n_words) {
            let p = base.add(w_idx * 64);
            let v0 = _mm256_loadu_si256(p.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p.add(16).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(p.add(32).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(p.add(48).cast::<__m256i>());
            let (c0, c1, c2, c3) = if IS_LEFT {
                (
                    _mm256_cmpeq_epi16(_mm256_min_epu16(v0, vsx), vsx),
                    _mm256_cmpeq_epi16(_mm256_min_epu16(v1, vsx), vsx),
                    _mm256_cmpeq_epi16(_mm256_min_epu16(v2, vsx), vsx),
                    _mm256_cmpeq_epi16(_mm256_min_epu16(v3, vsx), vsx),
                )
            } else {
                (
                    _mm256_cmpeq_epi16(_mm256_max_epu16(v0, vsx), vsx),
                    _mm256_cmpeq_epi16(_mm256_max_epu16(v1, vsx), vsx),
                    _mm256_cmpeq_epi16(_mm256_max_epu16(v2, vsx), vsx),
                    _mm256_cmpeq_epi16(_mm256_max_epu16(v3, vsx), vsx),
                )
            };
            let lo32 =
                _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(c0, c1)))
                    .cast_unsigned();
            let hi32 =
                _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(c2, c3)))
                    .cast_unsigned();
            *slot = (u64::from(lo32) | (u64::from(hi32) << 32)) & valid_row_mask(w_idx, bh);
        }
    }
    words
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `col_ptr` is valid for 176 writable bytes and `bh < pad_h <= 48`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pad_col_3b_avx2(col_ptr: *mut u8, bh: usize, pad_h: usize, pad_u32: u32) {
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
/// Caller must ensure the CPU supports `avx2` and `1 <= bh <= pad_h <= 48`, `src_base` is valid for `bh` rows of `tw` pixels at `stride_px`, `tmpl_row` (when `Some`) is valid for `tw` reads, `mask_out.len() == tw.div_ceil(8)`, and `dst.len() >= tw * pad_h * 3`.
#[target_feature(enable = "avx2")]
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

    // SAFETY: Caller guarantees AVX2, `1 <= bh <= pad_h <= 48`, `src_base` valid
    // for `bh` rows of `tw` pixels at `stride_px`, `tmpl_row` (when `Some`)
    // valid for `tw` reads, `mask_out.len() == tw.div_ceil(8)`, and
    // `dst.len() >= tw * pad_h * 3`.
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
                transpose8x8_u32_avx2(&mut r);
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
                    store_sg_bgr3_sub_8px_avx2(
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
                        pad_col_3b_avx2(col_ptr, bh, pad_h, sgt[c]);
                    } else {
                        zero_pad_col_avx2(col_ptr, pad_start, col_b, zero);
                    }
                }
                copy_col_bytes_avx2(col_ptr, dst_ptr.add(out_pos), col_b);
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
/// Caller must ensure the CPU supports `avx2` and `1 <= bh <= pad_h <= 48`, `mask_in` has trailing bits zeroed with `src.len() >= active_cols * pad_h * 3`, `dst_base` is valid for exclusive writes to `bh` rows of `tw` pixels at `stride_px`, and `tmpl_row` (when `Some`) is valid for `tw` initialized reads disjoint from `dst_base`.
#[target_feature(enable = "avx2")]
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

    // SAFETY: Caller guarantees AVX2, `1 <= bh <= pad_h <= 48`, `mask_in`
    // validated with trailing zero bits, `src.len() >= active_cols * col_b`,
    // `dst_base` valid for exclusive writes to `bh` rows at `stride_px`, and
    // `tmpl_row` (when `Some`) valid for `tw` initialized reads disjoint from
    // `dst_base[0..bh]`.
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
                            load_sg_bgr3_add_8px_avx2(
                                src.as_ptr().add(off),
                                shuf_unpk,
                                shuf_g,
                                am,
                                vs,
                            )
                        } else {
                            load_sg_bgr3_add_tail_avx2(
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
                transpose8x8_u32_avx2(&mut r);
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
        // SAFETY: `self` witnesses `avx2` support; caller guarantees `r0`/`r1` valid for `tw >= 2`.
        unsafe { scan_sel_s8_row_pair_impl(r0, r1, tw) }
    }

    #[inline(always)]
    unsafe fn rows_eq_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
        // SAFETY: `self` witnesses `avx2` support; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { rows_eq_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_first_diff_x_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: `self` witnesses `avx2` support; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { row_first_diff_x_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_last_diff_end_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: `self` witnesses `avx2` support; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { row_last_diff_end_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    fn build_side_rep_words<const IS_LEFT: bool>(
        self,
        bounds: &[u16; TILE_H],
        bh: usize,
        sx: u16,
    ) -> [u64; 4] {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { build_side_rep_words_impl::<IS_LEFT>(bounds, bh, sx) }
    }

    #[inline(always)]
    fn bgra_to_subgreen_bgr3_subbg(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        sub_sg: [u8; 3],
    ) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { bgra_to_subgreen_bgr3_impl::<false, true>(src, dst_bgr, &mut [], sub_sg) };
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `avx2` support; caller upholds alignment.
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
        // SAFETY: `self` witnesses `avx2` support; caller upholds all preconditions.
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
        // SAFETY: `self` witnesses `avx2` support; caller upholds all preconditions.
        unsafe {
            decode_sc_band_subtmpl_impl::<SUB_BG>(
                src, mask_in, dst_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb,
            )
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn transpose_8x8_u32_avx2(r: &mut [__m256i; 8]) {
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
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn ctx8_16x16_avx2(gs: __m256i) -> __m256i {
    let mut c = _mm256_setzero_si256();
    c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(gs, _mm256_setzero_si256()));
    c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(gs, _mm256_set1_epi16(2)));
    c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(gs, _mm256_set1_epi16(5)));
    c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(gs, _mm256_set1_epi16(11)));
    c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(gs, _mm256_set1_epi16(23)));
    c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(gs, _mm256_set1_epi16(47)));
    c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(gs, _mm256_set1_epi16(95)));
    c
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn ctx8_8x16_avx2(gs: __m128i) -> __m128i {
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
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn strip_rans_bgra_to_planes_avx2(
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
                // SAFETY: `row.len() == 8` `Vec4u8` (`32` bytes), valid for an unaligned 256-bit load.
                *slot = unsafe { _mm256_loadu_si256(row.ptr().cast()) };
            }
            transpose_8x8_u32_avx2(&mut r);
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
                // SAFETY: `dy < bh <= MAX_BH` and `bx + k < tw <= MAX_PW`, so `dst + 8 <= MAX_PLANE_BYTES`.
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
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn compute_row_north_ctx8_avx2(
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
                // SAFETY: `row_len = pw * 8` is a multiple of 32 and `off + 32 <= ctx_out.len()`.
                unsafe { _mm256_storeu_si256(out_ptr.add(off).cast(), v3) };
            }
            return;
        }
        let aeg_ptr = aeg_plane.as_ptr();
        for x in (0..pw).step_by(2) {
            // SAFETY: `x + 2 <= pw <= MAX_PW`, so `(x + 2) * 8 <= MAX_PLANE_BYTES` and `ctx_out.len()`.
            unsafe {
                let eg = _mm256_cvtepu8_epi16(_mm_loadu_si128(aeg_ptr.add(x * BANDS).cast()));
                let cx = ctx8_16x16_avx2(eg);
                _mm_storeu_si128(
                    out_ptr.add(x * BANDS).cast(),
                    _mm_packus_epi16(
                        _mm256_castsi256_si128(cx),
                        _mm256_extracti128_si256::<1>(cx),
                    ),
                );
            }
        }
        return;
    }

    // SAFETY: `1 <= dy < MAX_BH` and `pw <= MAX_PW`, so `(dy - 1) * row_len + pw * 8 <= MAX_PLANE_BYTES`
    // and `dy * row_len + pw * 8 <= MAX_PLANE_BYTES`.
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
            let cx = ctx8_8x16_avx2(_mm_srli_epi16::<1>(g));
            _mm_storel_epi64(out_ptr.cast(), _mm_packus_epi16(cx, cx));
        }

        let mut x = 1usize;
        while x + 2 < pw {
            let (vn, vnw, vne) = if c == 0 {
                (
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(ch_prev.add(x * BANDS).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(ch_prev.add((x - 1) * BANDS).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(ch_prev.add((x + 1) * BANDS).cast())),
                )
            } else {
                (
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(ch_prev.add(x * BANDS).cast())),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(ch_prev.add((x - 1) * BANDS).cast())),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(ch_prev.add((x + 1) * BANDS).cast())),
                )
            };
            let en = _mm256_cvtepu8_epi16(_mm_loadu_si128(ae_prev.add(x * BANDS).cast()));
            let enw = _mm256_cvtepu8_epi16(_mm_loadu_si128(ae_prev.add((x - 1) * BANDS).cast()));
            let ene = _mm256_cvtepu8_epi16(_mm_loadu_si128(ae_prev.add((x + 1) * BANDS).cast()));
            let mut g = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_abs_epi16(_mm256_sub_epi16(vn, vnw)),
                    _mm256_abs_epi16(_mm256_sub_epi16(vne, vn)),
                ),
                _mm256_add_epi16(en, _mm256_srli_epi16::<1>(_mm256_add_epi16(enw, ene))),
            );
            if c > 0 {
                let eg = _mm256_cvtepu8_epi16(_mm_loadu_si128(aeg_cur.add(x * BANDS).cast()));
                g = _mm256_add_epi16(g, _mm256_slli_epi16::<1>(eg));
            }
            let cx = ctx8_16x16_avx2(_mm256_srli_epi16::<1>(g));
            _mm_storeu_si128(
                out_ptr.add(x * BANDS).cast(),
                _mm_packus_epi16(
                    _mm256_castsi256_si128(cx),
                    _mm256_extracti128_si256::<1>(cx),
                ),
            );
            x += 2;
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
            let cx = ctx8_8x16_avx2(_mm_srli_epi16::<1>(g));
            _mm_storel_epi64(out_ptr.add(x * BANDS).cast(), _mm_packus_epi16(cx, cx));
            x += 1;
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn strip_rans_forward_med_and_ctx_avx2(
    bh: usize,
    pw: usize,
    sc: &mut StripRansEncScratch,
) -> [usize; 3] {
    assert!(bh <= MAX_BH && pw >= 4 && pw.is_multiple_of(4) && pw <= MAX_PW);
    let row_len = pw * BANDS;
    let v_zero128 = _mm_setzero_si128();
    let v_zero256 = _mm256_setzero_si256();
    let v_31_8 = _mm_set1_epi8(ESC_SYM as i8);

    // G channel forward MED (`8 x i16` xmm).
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
            // SAFETY: `off + 8 <= bh * pw * 8 <= MAX_PLANE_BYTES`, `epos_g + 8 <= MAX_PLANE_BYTES + 8 < MAX_ESC_BUF_BYTES`.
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

    // Paired `B-G` and `R-G` forward MED in one `16 x i16` ymm pass.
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
            // SAFETY: `off + 8 <= MAX_PLANE_BYTES`, `epos_{b,r} + 8 < MAX_ESC_BUF_BYTES`, and all planes/buffers are distinct fields of `sc`.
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
            compute_row_north_ctx8_avx2(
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
/// Caller must ensure the CPU supports `avx2` and `cp` and `sp` are valid for 8 readable bytes (`ctx < 8`, `sym < 32`), `enc_rcp` and `enc_fs` each point to 256 initialized `u32`s, and `*rp_ptr` has at least 8 writable `u16` elements preceding it.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rans8_enc_step_avx2(
    v_st: &mut __m256i,
    rp_ptr: &mut *mut u16,
    enc_rcp: *const u32,
    enc_fs: *const u32,
    cp: *const u8,
    sp: *const u8,
) {
    let mut r_arr = [0u32; 8];
    let mut fs_arr = [0u32; 8];
    // SAFETY: Caller guarantees `cp` and `sp` are valid for 8 bytes with values
    // `ctx < 8` and `sym < 32`, `enc_rcp`/`enc_fs` have 256 entries, and `rp_ptr`
    // has at least 8 writable `u16` elements preceding it.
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
        let v_need = _mm256_cmpgt_epi32(v_x, _mm256_sub_epi32(v_xmax, _mm256_set1_epi32(1)));
        let rmask = _mm256_movemask_ps(_mm256_castsi256_ps(v_need)) as usize;
        let lo16 = _mm_packus_epi32(
            _mm_and_si128(_mm256_castsi256_si128(v_x), _mm_set1_epi32(0xFFFF)),
            _mm_and_si128(_mm256_extracti128_si256::<1>(v_x), _mm_set1_epi32(0xFFFF)),
        );
        let shuf = _mm_load_si128(TABLES.enc_shuf_u16_8[rmask].as_ptr().cast());
        _mm_storeu_si128((*rp_ptr).sub(8).cast(), _mm_shuffle_epi8(lo16, shuf));
        *rp_ptr = (*rp_ptr).sub(usize::from(TABLES.popcnt[rmask]));
        v_x = _mm256_blendv_epi8(v_x, _mm256_srli_epi32::<16>(v_x), v_need);

        let prod_even = _mm256_mul_epu32(v_x, v_rcp);
        let prod_odd =
            _mm256_mul_epu32(_mm256_srli_epi64::<32>(v_x), _mm256_srli_epi64::<32>(v_rcp));
        let q_hi = _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<32>(prod_even), prod_odd);
        let mut v_q = _mm256_srlv_epi32(q_hi, v_sh);
        v_q = _mm256_blendv_epi8(v_q, v_x, _mm256_cmpeq_epi32(v_freq, _mm256_set1_epi32(1)));

        let v_rem = _mm256_sub_epi32(v_x, _mm256_mullo_epi32(v_q, v_freq));
        *v_st = _mm256_add_epi32(
            _mm256_slli_epi32::<{ PROB_BITS as i32 }>(v_q),
            _mm256_add_epi32(v_start, v_rem),
        );
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn strip_rans_encode_32way_avx2(
    n_steps: usize,
    sc: &mut StripRansEncScratch,
) -> ([u32; N_LANES], [usize; N_GROUPS]) {
    assert!(n_steps <= MAX_PLANE_BYTES / N_LANES);
    let mut st0 = _mm256_set1_epi32(RANS_L as i32);
    let mut st1 = _mm256_set1_epi32(RANS_L as i32);
    let mut st2 = _mm256_set1_epi32(RANS_L as i32);
    let mut st3 = _mm256_set1_epi32(RANS_L as i32);
    // SAFETY: `n_steps <= 2048` -> at most `3 * 2048 * 8 = 49_152` `u16` writes
    // per group; `MAX_GROUP_WORDS = 49_168` leaves `>= 16` words of headroom so
    // `rp.sub(8)` always remains inside `sc.rans_tmp[g]`.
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
                rans8_enc_step_avx2(&mut st0, &mut rp0, rcp, fs, cp.add(base), sp.add(base));
                rans8_enc_step_avx2(
                    &mut st1,
                    &mut rp1,
                    rcp,
                    fs,
                    cp.add(base + 8),
                    sp.add(base + 8),
                );
                rans8_enc_step_avx2(
                    &mut st2,
                    &mut rp2,
                    rcp,
                    fs,
                    cp.add(base + 16),
                    sp.add(base + 16),
                );
                rans8_enc_step_avx2(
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
/// Caller must ensure the CPU supports `avx2`.
#[cold]
#[target_feature(enable = "avx2")]
#[inline(never)]
fn rans8_dec_refill_tail_avx2(
    st: __m256i,
    v_need: __m256i,
    rmask: usize,
    stream: &[u8],
    pos: &mut usize,
    truncated: &mut bool,
) -> __m256i {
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
        _mm256_blendv_epi8(
            st,
            _mm256_or_si256(_mm256_slli_epi32::<16>(st), vals32),
            v_need,
        )
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and every lane of `v_ctx` is in `0..8` so lookup indices stay within `clut`.
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn rans8_dec_step_avx2(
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

        let v_need = _mm256_cmpgt_epi32(v_rans_l, st);
        let rmask = _mm256_movemask_ps(_mm256_castsi256_ps(v_need)) as usize;
        if *pos + 16 <= stream.len() {
            let raw16 = _mm_loadu_si128(stream.as_ptr().add(*pos).cast());
            let shuf = _mm_load_si128(TABLES.dec_shuf_u16_8[rmask].as_ptr().cast());
            let vals32 = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(raw16, shuf));
            st = _mm256_blendv_epi8(
                st,
                _mm256_or_si256(_mm256_slli_epi32::<16>(st), vals32),
                v_need,
            );
            *pos += usize::from(TABLES.popcnt[rmask]) * 2;
        } else {
            st = rans8_dec_refill_tail_avx2(st, v_need, rmask, stream, pos, truncated);
        }
        *v_st = st;
        v_sym
    }
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and `(dy + 1) * row_len <= MAX_PLANE_BYTES`, `pw * BANDS == row_len`, `rup` is valid for `row_len` readable bytes, and `ch_mut` and `ae_mut` are disjoint buffers valid for `(dy + 1) * row_len` bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn inv_med_row_avx2<const IS_GREEN: bool>(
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
                let vabs = _mm_abs_epi16(vres);
                let c8 = if IS_GREEN {
                    _mm_packus_epi16(vcur, vcur)
                } else {
                    _mm_packs_epi16(vcur, vcur)
                };
                let a8 = _mm_packus_epi16(vabs, vabs);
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
/// Caller must ensure the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline]
fn strip_rans_decode_channels_avx2(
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

    // SAFETY: `init_states` has 32 `u32` elements (128 bytes).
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
            compute_row_north_ctx8_avx2(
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
                // SAFETY: `base + 32 <= row_len <= MAX_PW * BANDS`, `clut` has 4096 entries,
                // and `esc_pos + 32 <= esc_stream.len()` is checked before the SIMD escape load.
                unsafe {
                    let cp = ctx_ptr.add(base);
                    let c0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.cast()));
                    let c1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(8).cast()));
                    let c2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(16).cast()));
                    let c3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(24).cast()));
                    let s0 = rans8_dec_step_avx2(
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
                    let s1 = rans8_dec_step_avx2(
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
                    let s2 = rans8_dec_step_avx2(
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
                    let s3 = rans8_dec_step_avx2(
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
                    let cmp = _mm256_cmpeq_epi8(p8, v_31_8);
                    let em32 = _mm256_movemask_epi8(cmp) as u32;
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
                        _mm256_storeu_si256(dst.cast(), _mm256_blendv_epi8(p8, e256, cmp));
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
                    inv_med_row_avx2::<true>(dy, pw, row_len, rup, ch_mut, ae_mut);
                } else {
                    inv_med_row_avx2::<false>(dy, pw, row_len, rup, ch_mut, ae_mut);
                }
            }
        }
    }

    let mut flat_st = [0u32; N_LANES];
    // SAFETY: `flat_st` has 32 `u32` elements (128 bytes).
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
/// Caller must ensure the CPU supports `avx2` and `p0`, `p1`, and `p2` are each valid for `row_base + (bx + 8) * BANDS` readable bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_8x8_block_avx2(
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
    transpose_8x8_u32_avx2(&mut r);
    r
}

/// # Safety
/// Caller must ensure the CPU supports `avx2` and when `STREAM` is `true`, every row of `dst` is 32-byte aligned and the caller issues `_mm_sfence` before any subsequent read of `dst`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn strip_rans_planes_to_bgra_avx2<const STREAM: bool>(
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
                let lo = unsafe { unpack_8x8_block_avx2(p0, p1, p2, row_base, bx, v_a) };
                // SAFETY: `bx + 16 <= tw <= MAX_PW`, `dy < bh <= MAX_BH`.
                let hi = unsafe { unpack_8x8_block_avx2(p0, p1, p2, row_base, bx + 8, v_a) };
                for b in 0..8 {
                    let row_ptr = dst.row_mut(b * bh + dy).as_mut_ptr();
                    // SAFETY: Caller guarantees every row pointer is 32-byte
                    // aligned and `bx * 4` is a multiple of 64 bytes; writing
                    // two adjacent 32-byte halves fills one full 64 B WC line.
                    unsafe {
                        _mm256_stream_si256(row_ptr.add(bx).cast::<__m256i>(), lo[b]);
                        _mm256_stream_si256(row_ptr.add(bx + 8).cast::<__m256i>(), hi[b]);
                    }
                }
            }
        }
    } else {
        for dy in 0..bh {
            let row_base = dy * tw * BANDS;
            for bx in (0..tw).step_by(8) {
                // SAFETY: `bx + 8 <= tw <= MAX_PW`, `dy < bh <= MAX_BH`.
                let r = unsafe { unpack_8x8_block_avx2(p0, p1, p2, row_base, bx, v_a) };
                for (b, &vec_row) in r.iter().enumerate() {
                    let row_ptr = dst.row_mut(b * bh + dy).as_mut_ptr();
                    // SAFETY: `bx + 8 <= tw`.
                    unsafe { _mm256_storeu_si256(row_ptr.add(bx).cast::<__m256i>(), vec_row) };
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
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { strip_rans_bgra_to_planes_avx2(img, x0, y0, tw, th, planes) };
    }

    #[inline(always)]
    fn strip_rans_forward_med_and_ctx(
        self,
        bh: usize,
        pw: usize,
        sc: &mut StripRansEncScratch,
    ) -> [usize; 3] {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { strip_rans_forward_med_and_ctx_avx2(bh, pw, sc) }
    }

    #[inline(always)]
    fn strip_rans_encode_32way(
        self,
        n_steps: usize,
        sc: &mut StripRansEncScratch,
    ) -> ([u32; N_LANES], [usize; N_GROUPS]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { strip_rans_encode_32way_avx2(n_steps, sc) }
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
        // SAFETY: `self` witnesses `avx2` support.
        unsafe {
            strip_rans_decode_channels_avx2(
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
        // SAFETY: `self` witnesses `avx2` support; caller upholds `STREAM` alignment.
        unsafe { strip_rans_planes_to_bgra_avx2::<STREAM>(planes, const_alpha, dst) };
    }
}

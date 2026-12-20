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

//! SSSE3 (`128-bit`) x86_64 row kernels for direct 3-byte `SubGreen(BGR)` AoS
//! filtering, tile unfiltering, and shadow diffing.

use std::arch::x86_64::__m128i;
use std::arch::x86_64::_mm_abs_epi8;
use std::arch::x86_64::_mm_abs_epi16;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_add_epi16;
use std::arch::x86_64::_mm_add_epi32;
use std::arch::x86_64::_mm_add_epi64;
use std::arch::x86_64::_mm_alignr_epi8;
use std::arch::x86_64::_mm_and_si128;
use std::arch::x86_64::_mm_andnot_si128;
use std::arch::x86_64::_mm_castsi128_ps;
use std::arch::x86_64::_mm_cmpeq_epi8;
use std::arch::x86_64::_mm_cmpeq_epi32;
use std::arch::x86_64::_mm_cmpgt_epi16;
use std::arch::x86_64::_mm_cmpgt_epi32;
use std::arch::x86_64::_mm_cvtsi32_si128;
use std::arch::x86_64::_mm_cvtsi64_si128;
use std::arch::x86_64::_mm_cvtsi128_si32;
use std::arch::x86_64::_mm_cvtsi128_si64;
use std::arch::x86_64::_mm_load_si128;
use std::arch::x86_64::_mm_loadl_epi64;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_madd_epi16;
use std::arch::x86_64::_mm_maddubs_epi16;
use std::arch::x86_64::_mm_max_epi16;
use std::arch::x86_64::_mm_max_epu8;
use std::arch::x86_64::_mm_min_epi16;
use std::arch::x86_64::_mm_min_epu8;
use std::arch::x86_64::_mm_movemask_epi8;
use std::arch::x86_64::_mm_movemask_ps;
use std::arch::x86_64::_mm_mul_epu32;
use std::arch::x86_64::_mm_or_si128;
use std::arch::x86_64::_mm_packs_epi16;
use std::arch::x86_64::_mm_packus_epi16;
use std::arch::x86_64::_mm_sad_epu8;
use std::arch::x86_64::_mm_set_epi8;
use std::arch::x86_64::_mm_set_epi64x;
use std::arch::x86_64::_mm_set1_epi8;
use std::arch::x86_64::_mm_set1_epi16;
use std::arch::x86_64::_mm_set1_epi32;
use std::arch::x86_64::_mm_setr_epi8;
use std::arch::x86_64::_mm_setr_epi32;
use std::arch::x86_64::_mm_setzero_si128;
use std::arch::x86_64::_mm_shuffle_epi8;
use std::arch::x86_64::_mm_shuffle_epi32;
use std::arch::x86_64::_mm_slli_epi16;
use std::arch::x86_64::_mm_slli_epi32;
use std::arch::x86_64::_mm_slli_si128;
use std::arch::x86_64::_mm_srai_epi16;
use std::arch::x86_64::_mm_srli_epi16;
use std::arch::x86_64::_mm_srli_epi32;
use std::arch::x86_64::_mm_srli_epi64;
use std::arch::x86_64::_mm_srli_si128;
use std::arch::x86_64::_mm_storel_epi64;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_sub_epi8;
use std::arch::x86_64::_mm_sub_epi16;
use std::arch::x86_64::_mm_sub_epi32;
use std::arch::x86_64::_mm_subs_epu8;
use std::arch::x86_64::_mm_unpackhi_epi8;
use std::arch::x86_64::_mm_unpackhi_epi16;
use std::arch::x86_64::_mm_unpackhi_epi32;
use std::arch::x86_64::_mm_unpackhi_epi64;
use std::arch::x86_64::_mm_unpacklo_epi8;
use std::arch::x86_64::_mm_unpacklo_epi16;
use std::arch::x86_64::_mm_unpacklo_epi32;
use std::arch::x86_64::_mm_unpacklo_epi64;
use std::arch::x86_64::_mm_xor_si128;
use std::mem::MaybeUninit;

use super::intrinsics::_mm_sfence;
use super::intrinsics::_mm_stream_si128;
use super::simd_bytes;
use super::simd_bytes::Ssse3Bytes;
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
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn hsum2_epi64_128(a0: __m128i, a1: __m128i) -> (u64, u64) {
    let s01 = _mm_add_epi64(_mm_unpacklo_epi64(a0, a1), _mm_unpackhi_epi64(a0, a1));
    (
        _mm_cvtsi128_si64(s01) as u64,
        _mm_cvtsi128_si64(_mm_srli_si128::<8>(s01)) as u64,
    )
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn hsum4_epi64_128(a0: __m128i, a1: __m128i, a2: __m128i, a3: __m128i) -> [u64; 4] {
    let (s0, s1) = hsum2_epi64_128(a0, a1);
    let (s2, s3) = hsum2_epi64_128(a2, a3);
    [s0, s1, s2, s3]
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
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

    // Main 4-pixel loop stores 16 B (`di + 16 <= tw * 3` for `x < lim`), and
    // any trailing full 4-pixel block (`x < full4`) writes strictly in-bounds
    // 8 B + 4 B, leaving at most `0..=3` scalar tail pixels.
    let full4 = tw & !3;
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let mut x = 0usize;
    let mut di = 0usize;

    let shuf_g = _mm_set_epi8(-1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1);
    let pack12 = _mm_set_epi8(-1, -1, -1, -1, 14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0);
    let shuf_a = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15, 11, 7, 3);
    let sub_sg_vec =
        _mm_set1_epi32(u32::from_le_bytes([sub_sg[0], sub_sg[1], sub_sg[2], 0]).cast_signed());
    let src_p = src.ptr();
    let dst_p = dst_bgr.as_mut_ptr();
    let alpha_p = dst_alpha.as_mut_ptr();

    while x < lim {
        // SAFETY: `x + 4 <= lim <= tw == src.len()`.
        let v = unsafe { _mm_loadu_si128(src_p.add(x).cast::<__m128i>()) };
        let g = _mm_shuffle_epi8(v, shuf_g);
        let mut sg = _mm_sub_epi8(v, g);
        if SUB_BG {
            sg = _mm_sub_epi8(sg, sub_sg_vec);
        }
        let pk = _mm_shuffle_epi8(sg, pack12);
        // SAFETY: `x < lim` guarantees `di + 16 <= tw * 3 == dst_bgr.len()`.
        unsafe { _mm_storeu_si128(dst_p.add(di).cast::<__m128i>(), pk) };
        if HAS_ALPHA {
            let a = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, shuf_a)) as u32;
            // SAFETY: `HAS_ALPHA` asserted `dst_alpha.len() == tw` and `x + 4 <= tw`.
            unsafe { alpha_p.add(x).cast::<u32>().write_unaligned(a.to_le()) };
        }
        x += 4;
        di += 12;
    }
    if x < full4 {
        // SAFETY: `x + 4 <= full4 <= tw == src.len()`.
        let v = unsafe { _mm_loadu_si128(src_p.add(x).cast::<__m128i>()) };
        let g = _mm_shuffle_epi8(v, shuf_g);
        let mut sg = _mm_sub_epi8(v, g);
        if SUB_BG {
            sg = _mm_sub_epi8(sg, sub_sg_vec);
        }
        let pk = _mm_shuffle_epi8(sg, pack12);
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
            let a = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, shuf_a)) as u32;
            // SAFETY: `HAS_ALPHA` asserted `dst_alpha.len() == tw` and `x + 4 <= tw`.
            unsafe { alpha_p.add(x).cast::<u32>().write_unaligned(a.to_le()) };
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

/// Max 16-byte vectors accumulated into `u8` capped-SAD lanes before folding to
/// `u64` (`31 * ROW_COST_CAP = 248 <= 255`).
const COST_CHUNK_VECS: usize = (u8::MAX / ROW_COST_CAP) as usize;

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_sub3_forward_and_costs_impl(cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
    let len = cur.len().min(dst.len());
    assert_eq!(cur.len(), dst.len());
    let cur = &cur[..len];
    let dst = &mut dst[..len];
    let zero = _mm_setzero_si128();
    let v_cap = _mm_set1_epi8(ROW_COST_CAP as i8);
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
                let c: __m128i = bytemuck::cast(*src_chunk);
                let sub = _mm_sub_epi8(c, _mm_alignr_epi8::<13>(c, prev));
                prev = c;
                *dst_chunk = bytemuck::cast(sub);
                acc_none = _mm_add_epi8(acc_none, _mm_min_epu8(_mm_abs_epi8(c), v_cap));
                acc_sub = _mm_add_epi8(acc_sub, _mm_min_epu8(_mm_abs_epi8(sub), v_cap));
            }
            let (cn, cs) =
                hsum2_epi64_128(_mm_sad_epu8(acc_none, zero), _mm_sad_epu8(acc_sub, zero));
            s_none += cn;
            s_sub += cs;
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
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_up_forward_and_costs_all4_impl(cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
    let len = cur.len().min(prev.len()).min(dst_up.len());
    assert_eq!(prev.len(), cur.len());
    assert_eq!(dst_up.len(), cur.len());
    let cur = &cur[..len];
    let prev = &prev[..len];
    let dst_up = &mut dst_up[..len];
    let zero = _mm_setzero_si128();
    let v_cap = _mm_set1_epi8(ROW_COST_CAP as i8);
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
                let c: __m128i = bytemuck::cast(*cur_chunk);
                let u: __m128i = bytemuck::cast(*prev_chunk);
                let up = _mm_sub_epi8(c, u);
                *dst_chunk = bytemuck::cast(up);
                let sub = _mm_sub_epi8(c, _mm_alignr_epi8::<13>(c, prev_c));
                let su = _mm_sub_epi8(up, _mm_alignr_epi8::<13>(up, prev_up));
                prev_c = c;
                prev_up = up;
                acc0 = _mm_add_epi8(acc0, _mm_min_epu8(_mm_abs_epi8(c), v_cap));
                acc1 = _mm_add_epi8(acc1, _mm_min_epu8(_mm_abs_epi8(sub), v_cap));
                acc2 = _mm_add_epi8(acc2, _mm_min_epu8(_mm_abs_epi8(up), v_cap));
                acc3 = _mm_add_epi8(acc3, _mm_min_epu8(_mm_abs_epi8(su), v_cap));
            }
            let grp = hsum4_epi64_128(
                _mm_sad_epu8(acc0, zero),
                _mm_sad_epu8(acc1, zero),
                _mm_sad_epu8(acc2, zero),
                _mm_sad_epu8(acc3, zero),
            );
            sums[0] += grp[0];
            sums[1] += grp[1];
            sums[2] += grp[2];
            sums[3] += grp[3];
            vi = end;
        }
        n_vecs * 16
    };
    for j in lim..len {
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
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_sub3_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    assert_eq!(src.len(), dst.len());
    let src = &src[..len];
    let dst = &mut dst[..len];
    let mut prev = _mm_setzero_si128();
    let lim = {
        let src_chunks = src.as_chunks::<16>().0;
        let dst_chunks = dst.as_chunks_mut::<16>().0;
        for (src_chunk, dst_chunk) in src_chunks.iter().zip(dst_chunks) {
            let v: __m128i = bytemuck::cast(*src_chunk);
            let shifted = _mm_alignr_epi8::<13>(v, prev);
            *dst_chunk = bytemuck::cast(_mm_sub_epi8(v, shifted));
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
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_sub3_forward_in_place_impl(buf: &mut [u8]) {
    let mut rem = buf;
    while rem.len() >= 19 {
        let n = rem.len();
        let v: __m128i = bytemuck::cast(*rem[n - 16..n].as_array::<16>().unwrap());
        let sh: __m128i = bytemuck::cast(*rem[n - 19..n - 3].as_array::<16>().unwrap());
        *rem[n - 16..n].as_mut_array::<16>().unwrap() = bytemuck::cast(_mm_sub_epi8(v, sh));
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
        let v0: __m128i = bytemuck::cast(*head);
        let sh0 = _mm_slli_si128::<3>(v0);
        *head = bytemuck::cast(_mm_sub_epi8(v0, sh0));
        return;
    }
    while rem.len() > 3 {
        let n = rem.len();
        rem[n - 1] = rem[n - 1].wrapping_sub(rem[n - 4]);
        rem = &mut rem[..n - 1];
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn load_12(src: &[u8; 12]) -> __m128i {
    let lo8 = _mm_cvtsi64_si128(i64::from_ne_bytes(*src.first_chunk::<8>().unwrap()));
    let hi4 = _mm_cvtsi32_si128(i32::from_ne_bytes(*src.last_chunk::<4>().unwrap()));
    _mm_unpacklo_epi64(lo8, hi4)
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn store_12(dst: &mut [u8; 12], v: __m128i) {
    *dst.first_chunk_mut::<8>().unwrap() = _mm_cvtsi128_si64(v).to_ne_bytes();
    *dst.last_chunk_mut::<4>().unwrap() = _mm_cvtsi128_si32(_mm_srli_si128::<8>(v)).to_ne_bytes();
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let mut src = &src[..len];
    let mut dst = &mut dst[..len];
    let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
    let mut prev_px = _mm_setzero_si128();
    while let (Some(s), Some(d)) = (src.first_chunk::<16>(), dst.first_chunk_mut::<16>()) {
        let mut v: __m128i = bytemuck::cast(*s);
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi8(v, prev_px);
        prev_px = _mm_shuffle_epi8(v, shuf_last3);
        *d = bytemuck::cast(v);
        src = &src[12..];
        dst = &mut dst[12..];
    }
    if let (Some(s12), Some(d12)) = (src.first_chunk::<12>(), dst.first_chunk_mut::<12>()) {
        let mut v = load_12(s12);
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi8(v, prev_px);
        prev_px = _mm_shuffle_epi8(v, shuf_last3);
        store_12(d12, v);
        src = &src[12..];
        dst = &mut dst[12..];
    }
    if !src.is_empty() {
        let c32 = _mm_cvtsi128_si32(prev_px) as u32;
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

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::row_up_inverse::<Ssse3Bytes>(src, prev, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    let mut src = &src[..len];
    let mut prev = &prev[..len];
    let mut dst = &mut dst[..len];
    let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
    let mut prev_px = _mm_setzero_si128();
    while let (Some(s), Some(p), Some(d)) = (
        src.first_chunk::<16>(),
        prev.first_chunk::<16>(),
        dst.first_chunk_mut::<16>(),
    ) {
        let mut v: __m128i = bytemuck::cast(*s);
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi8(v, prev_px);
        prev_px = _mm_shuffle_epi8(v, shuf_last3);
        let u: __m128i = bytemuck::cast(*p);
        *d = bytemuck::cast(_mm_add_epi8(v, u));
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
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi8(v, prev_px);
        prev_px = _mm_shuffle_epi8(v, shuf_last3);
        let u = load_12(p12);
        store_12(d12, _mm_add_epi8(v, u));
        src = &src[12..];
        prev = &prev[12..];
        dst = &mut dst[12..];
    }
    if !src.is_empty() {
        let c32 = _mm_cvtsi128_si32(prev_px) as u32;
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

/// Stores 4 `Vec4u8` (`16 B`) pixels into `dst`, using a non-temporal streaming
/// store when `STREAM` is `true`.
///
/// # Safety
/// When `STREAM` is `true`, `dst` must be 16-byte aligned and the caller must
/// issue `_mm_sfence` before any subsequent read of `dst`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn store_4px_bgra<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>; 4], v: __m128i) {
    if STREAM {
        // SAFETY: Caller guarantees 16-byte alignment and fence; `dst` is 16 writable bytes.
        unsafe { _mm_stream_si128(dst.as_mut_ptr().cast::<__m128i>(), v) };
    } else {
        dst.write_copy_of_slice(&bytemuck::cast::<__m128i, [Vec4u8; 4]>(v));
    }
}

/// Stores 4 `Vec4u8` (`16 B`) pixels at raw pointer `dst_p`, using a
/// non-temporal streaming store when `STREAM` is `true`.
///
/// # Safety
/// `dst_p` must be valid for writes of 4 `Vec4u8` (`16 B`) pixels; when
/// `STREAM` is `true`, `dst_p` must be 16-byte aligned and the caller must
/// issue `_mm_sfence` before any subsequent read.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn store_4px_bgra_ptr<const STREAM: bool>(dst_p: *mut MaybeUninit<Vec4u8>, v: __m128i) {
    let p = dst_p.cast::<__m128i>();
    // SAFETY: Caller guarantees 16 writable bytes at `p` (and 16-byte alignment + fence for `STREAM`).
    unsafe {
        if STREAM {
            _mm_stream_si128(p, v);
        } else {
            _mm_storeu_si128(p, v);
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "ssse3")]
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

    let full4 = tw & !3;
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let mut x = 0usize;
    let mut si = 0usize;

    let unpack12 = _mm_set_epi8(-1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0);
    let unpack_g = _mm_set_epi8(-1, 10, -1, 10, -1, 7, -1, 7, -1, 4, -1, 4, -1, 1, -1, 1);
    let shuf_g = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
    let add_sg_vec =
        _mm_set1_epi32(u32::from_le_bytes([add_sg[0], add_sg[1], add_sg[2], 0]).cast_signed());
    let const_alpha_vec = _mm_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let shuf_a = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);
    let src_p = src_bgr.as_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr();

    while x < lim {
        // SAFETY: `x < lim` guarantees `si + 16 <= tw * 3 == src_bgr.len()`.
        let v = unsafe { _mm_loadu_si128(src_p.add(si).cast::<__m128i>()) };
        let mut sg = _mm_shuffle_epi8(v, unpack12);
        let g = if ADD_BG {
            sg = _mm_add_epi8(sg, add_sg_vec);
            _mm_shuffle_epi8(sg, shuf_g)
        } else {
            _mm_shuffle_epi8(v, unpack_g)
        };
        let alpha_vec = if CONST_ALPHA {
            const_alpha_vec
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
            let a32 = _mm_cvtsi32_si128(unsafe { alpha_p.add(x).cast::<i32>().read_unaligned() });
            _mm_shuffle_epi8(a32, shuf_a)
        };
        let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
        // SAFETY: `x + 4 <= tw == dst.len()`, caller upholds 16-byte `STREAM` alignment and fence.
        unsafe { store_4px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
        x += 4;
        si += 12;
    }
    if x < full4 {
        // SAFETY: `x + 4 <= full4 <= tw` guarantees `si + 12 <= src_bgr.len()`.
        let v = load_12(unsafe { &*src_p.add(si).cast::<[u8; 12]>() });
        let mut sg = _mm_shuffle_epi8(v, unpack12);
        let g = if ADD_BG {
            sg = _mm_add_epi8(sg, add_sg_vec);
            _mm_shuffle_epi8(sg, shuf_g)
        } else {
            _mm_shuffle_epi8(v, unpack_g)
        };
        let alpha_vec = if CONST_ALPHA {
            const_alpha_vec
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
            let a32 = _mm_cvtsi32_si128(unsafe { alpha_p.add(x).cast::<i32>().read_unaligned() });
            _mm_shuffle_epi8(a32, shuf_a)
        };
        let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
        // SAFETY: `x + 4 <= tw == dst.len()`, caller upholds 16-byte `STREAM` alignment and fence.
        unsafe { store_4px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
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

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "ssse3")]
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

    let full4 = tw & !3;
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let mut x = 0usize;
    let mut si = 0usize;

    let unpack12 = _mm_set_epi8(-1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0);
    let unpack_g = _mm_set_epi8(-1, 10, -1, 10, -1, 7, -1, 7, -1, 4, -1, 4, -1, 1, -1, 1);
    let const_alpha_vec = _mm_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let shuf_a = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);
    let filt_p = filt_bgr.as_ptr();
    let prev_p = prev_bgr.as_ptr();
    let dec_p = cur_dec.as_mut_ptr();
    let alpha_p = alpha_row.as_ptr();
    let dst_p = dst.as_mut_ptr();

    while x < lim {
        // SAFETY: `x < lim` guarantees `si + 16 <= row_b`.
        let (f, p) = unsafe {
            (
                _mm_loadu_si128(filt_p.add(si).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si).cast::<__m128i>()),
            )
        };
        let dec = _mm_add_epi8(f, p);
        if WRITE_DEC {
            // SAFETY: `WRITE_DEC` asserted `cur_dec.len() == row_b` and `si + 16 <= row_b`.
            unsafe { _mm_storeu_si128(dec_p.add(si).cast::<__m128i>(), dec) };
        }
        let sg = _mm_shuffle_epi8(dec, unpack12);
        let g = _mm_shuffle_epi8(dec, unpack_g);
        let alpha_vec = if CONST_ALPHA {
            const_alpha_vec
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
            let a32 = _mm_cvtsi32_si128(unsafe { alpha_p.add(x).cast::<i32>().read_unaligned() });
            _mm_shuffle_epi8(a32, shuf_a)
        };
        let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
        // SAFETY: `x + 4 <= tw == dst.len()`, caller upholds 16-byte `STREAM` alignment and fence.
        unsafe { store_4px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
        x += 4;
        si += 12;
    }
    if x < full4 {
        // SAFETY: `x + 4 <= full4 <= tw` guarantees `si + 12 <= row_b`.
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
        let sg = _mm_shuffle_epi8(dec, unpack12);
        let g = _mm_shuffle_epi8(dec, unpack_g);
        let alpha_vec = if CONST_ALPHA {
            const_alpha_vec
        } else {
            // SAFETY: `!CONST_ALPHA` asserted `alpha_row.len() == tw` and `x + 4 <= tw`.
            let a32 = _mm_cvtsi32_si128(unsafe { alpha_p.add(x).cast::<i32>().read_unaligned() });
            _mm_shuffle_epi8(a32, shuf_a)
        };
        let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
        // SAFETY: `x + 4 <= tw == dst.len()`, caller upholds 16-byte `STREAM` alignment and fence.
        unsafe { store_4px_bgra_ptr::<STREAM>(dst_p.add(x), bgra) };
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

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));
    // SAFETY: Caller guarantees SSSE3 and 16-byte alignment when `STREAM` is `true`.
    unsafe { simd_bytes::splat_row::<Ssse3Bytes, STREAM>(dst, pixel) };
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `dst` is aligned to this tier's stream alignment, `dst.len()` is a multiple of 16 pixels, and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    // SAFETY: Caller guarantees SSSE3, 16-byte alignment, and 16-pixel multiple length.
    unsafe { simd_bytes::copy_row_stream::<Ssse3Bytes>(src, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn merge_4px_alpha<const CONST_ALPHA: bool>(
    v: __m128i,
    rgb_mask: __m128i,
    const_alpha_vec: __m128i,
    shuf_a: __m128i,
    alpha_bytes: [u8; 4],
) -> __m128i {
    let alpha_vec = if CONST_ALPHA {
        const_alpha_vec
    } else {
        let a32 = _mm_cvtsi32_si128(i32::from_ne_bytes(alpha_bytes));
        _mm_shuffle_epi8(a32, shuf_a)
    };
    _mm_or_si128(_mm_and_si128(v, rgb_mask), alpha_vec)
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is aligned to this tier's stream alignment and the caller issues a store fence before any subsequent read of `dst`.
#[target_feature(enable = "ssse3")]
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
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));

    let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
    let const_alpha_vec = _mm_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let shuf_a = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);
    let (src_chunks, src_tail) = src.as_chunks::<4>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    if CONST_ALPHA {
        for (s_chunk, d_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let out = merge_4px_alpha::<true>(
                bytemuck::cast(*s_chunk),
                rgb_mask,
                const_alpha_vec,
                shuf_a,
                [0; 4],
            );
            // SAFETY: Asserted 16-byte alignment on `dst` when `STREAM`, each
            // 4-pixel chunk advances by 16 bytes, and caller fences.
            unsafe { store_4px_bgra::<STREAM>(d_chunk, out) };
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
            let out = merge_4px_alpha::<false>(
                bytemuck::cast(*s_chunk),
                rgb_mask,
                const_alpha_vec,
                shuf_a,
                a_in,
            );
            // SAFETY: Asserted 16-byte alignment on `dst` when `STREAM`, each
            // 4-pixel chunk advances by 16 bytes, and caller fences.
            unsafe { store_4px_bgra::<STREAM>(d_chunk, out) };
        }
        for ((&px, d), &a) in src_tail.iter().zip(dst_tail.iter_mut()).zip(alpha_tail) {
            d.write(Vec4u8(px.0, px.1, px.2, a));
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn merge_bgrx_alpha_row_in_place_impl<const CONST_ALPHA: bool>(
    pixels: &mut [Vec4u8],
    alpha_row: &[u8],
    const_alpha: u8,
) {
    assert!(CONST_ALPHA || alpha_row.len() == pixels.len());

    let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
    let const_alpha_vec = _mm_set1_epi32((u32::from(const_alpha) << 24) as i32);
    let shuf_a = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);
    let (px_chunks, px_tail) = pixels.as_chunks_mut::<4>();
    if CONST_ALPHA {
        for chunk in px_chunks.iter_mut() {
            let out = merge_4px_alpha::<true>(
                bytemuck::cast(*chunk),
                rgb_mask,
                const_alpha_vec,
                shuf_a,
                [0; 4],
            );
            *chunk = bytemuck::cast(out);
        }
        for px in px_tail.iter_mut() {
            px.3 = const_alpha;
        }
    } else {
        let (alpha_chunks, alpha_tail) = alpha_row.as_chunks::<4>();
        for (chunk, &a_in) in px_chunks.iter_mut().zip(alpha_chunks) {
            let out = merge_4px_alpha::<false>(
                bytemuck::cast(*chunk),
                rgb_mask,
                const_alpha_vec,
                shuf_a,
                a_in,
            );
            *chunk = bytemuck::cast(out);
        }
        for (px, &a) in px_tail.iter_mut().zip(alpha_tail) {
            px.3 = a;
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::is_constant_plane::<Ssse3Bytes>(data) }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_sub1_forward_impl(src: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::row_sub1_forward::<Ssse3Bytes>(src, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::row_up_forward::<Ssse3Bytes>(cur, prev, dst) };
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len());
    let (src_chunks, src_rem) = src.as_chunks::<16>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
    let bcast_last = _mm_set1_epi8(15);
    let mut prev = _mm_setzero_si128();
    for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let mut v: __m128i = bytemuck::cast(*s);
        v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        v = _mm_add_epi8(v, prev);
        prev = _mm_shuffle_epi8(v, bcast_last);
        *d = bytemuck::cast(v);
    }
    let mut acc = dst_chunks.last().map_or(0, |c| c[15]);
    for (&s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        acc = acc.wrapping_add(s);
        *d = acc;
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::diff_and_update_row::<Ssse3Bytes, HAS_ALPHA>(src, shadow) }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn diff_and_update_copied_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    prev_shadow: &[Vec4u8],
    dst_shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe {
        simd_bytes::diff_and_update_copied_row::<Ssse3Bytes, HAS_ALPHA>(
            src,
            prev_shadow,
            dst_shadow,
        )
    }
}

/// Zero-sized capability token witnessing runtime-verified SSSE3 CPU support.
#[derive(Copy, Clone)]
pub(super) struct Kernel(());

impl Kernel {
    /// # Safety
    /// Caller must ensure the CPU supports `ssse3`.
    #[inline]
    #[target_feature(enable = "ssse3")]
    pub(super) fn new() -> Self {
        Self(())
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn ssse3_any_nonzero<const HAS_ALPHA: bool>(v: __m128i, rgb_mask: __m128i, zero: __m128i) -> bool {
    let masked = if HAS_ALPHA {
        v
    } else {
        _mm_and_si128(v, rgb_mask)
    };
    _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(masked, zero))) != 0xF
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn hash_strip_ssse3<const HAS_ALPHA: bool>(
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
    rgb_mask: __m128i,
) -> u64 {
    const M: [u32; 16] = crate::filtering::scroll::STRIP_HASH_MULS;
    let (c0, c1, c2, c3) = if HAS_ALPHA {
        (v0, v1, v2, v3)
    } else {
        (
            _mm_and_si128(v0, rgb_mask),
            _mm_and_si128(v1, rgb_mask),
            _mm_and_si128(v2, rgb_mask),
            _mm_and_si128(v3, rgb_mask),
        )
    };
    let a0_lo = _mm_mul_epu32(c0, _mm_set_epi64x(M[2] as i64, M[0] as i64));
    let a1_lo = _mm_mul_epu32(
        _mm_srli_epi64::<32>(c0),
        _mm_set_epi64x(M[3] as i64, M[1] as i64),
    );
    let b0_lo = _mm_mul_epu32(c2, _mm_set_epi64x(M[10] as i64, M[8] as i64));
    let b1_lo = _mm_mul_epu32(
        _mm_srli_epi64::<32>(c2),
        _mm_set_epi64x(M[11] as i64, M[9] as i64),
    );
    let t_lo = _mm_add_epi64(_mm_xor_si128(a0_lo, b0_lo), _mm_xor_si128(a1_lo, b1_lo));

    let a0_hi = _mm_mul_epu32(c1, _mm_set_epi64x(M[6] as i64, M[4] as i64));
    let a1_hi = _mm_mul_epu32(
        _mm_srli_epi64::<32>(c1),
        _mm_set_epi64x(M[7] as i64, M[5] as i64),
    );
    let b0_hi = _mm_mul_epu32(c3, _mm_set_epi64x(M[14] as i64, M[12] as i64));
    let b1_hi = _mm_mul_epu32(
        _mm_srli_epi64::<32>(c3),
        _mm_set_epi64x(M[15] as i64, M[13] as i64),
    );
    let t_hi = _mm_add_epi64(_mm_xor_si128(a0_hi, b0_hi), _mm_xor_si128(a1_hi, b1_hi));

    let v128 = _mm_xor_si128(t_lo, t_hi);
    let x0 = _mm_cvtsi128_si64(v128) as u64;
    let x1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(v128, v128)) as u64;
    crate::filtering::scroll::finalize_strip_hash(x0, x1)
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `curr` and `prev` are each valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn probe_strip_activity_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> Option<bool> {
    // SAFETY: Caller guarantees SSSE3 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
        let zero = _mm_setzero_si128();
        let c0 = _mm_loadu_si128(curr.cast::<__m128i>());
        let c1 = _mm_loadu_si128(curr.add(4).cast::<__m128i>());
        let c2 = _mm_loadu_si128(curr.add(8).cast::<__m128i>());
        let c3 = _mm_loadu_si128(curr.add(12).cast::<__m128i>());
        let d0 = _mm_xor_si128(c0, _mm_loadu_si128(prev.cast::<__m128i>()));
        let d1 = _mm_xor_si128(c1, _mm_loadu_si128(prev.add(4).cast::<__m128i>()));
        let d2 = _mm_xor_si128(c2, _mm_loadu_si128(prev.add(8).cast::<__m128i>()));
        let d3 = _mm_xor_si128(c3, _mm_loadu_si128(prev.add(12).cast::<__m128i>()));
        let diff = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
        if !ssse3_any_nonzero::<HAS_ALPHA>(diff, rgb_mask, zero) {
            return None;
        }
        let first = _mm_shuffle_epi32::<0x00>(c0);
        let u = _mm_or_si128(
            _mm_or_si128(_mm_xor_si128(c0, first), _mm_xor_si128(c1, first)),
            _mm_or_si128(_mm_xor_si128(c2, first), _mm_xor_si128(c3, first)),
        );
        Some(ssse3_any_nonzero::<HAS_ALPHA>(u, rgb_mask, zero))
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `curr` and `prev` are each valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn probe_curr_strip_hash_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev: *const Vec4u8,
) -> (bool, Option<u64>) {
    // SAFETY: Caller guarantees SSSE3 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
        let zero = _mm_setzero_si128();
        let c0 = _mm_loadu_si128(curr.cast::<__m128i>());
        let c1 = _mm_loadu_si128(curr.add(4).cast::<__m128i>());
        let c2 = _mm_loadu_si128(curr.add(8).cast::<__m128i>());
        let c3 = _mm_loadu_si128(curr.add(12).cast::<__m128i>());
        let d0 = _mm_xor_si128(c0, _mm_loadu_si128(prev.cast::<__m128i>()));
        let d1 = _mm_xor_si128(c1, _mm_loadu_si128(prev.add(4).cast::<__m128i>()));
        let d2 = _mm_xor_si128(c2, _mm_loadu_si128(prev.add(8).cast::<__m128i>()));
        let d3 = _mm_xor_si128(c3, _mm_loadu_si128(prev.add(12).cast::<__m128i>()));
        let diff = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
        if !ssse3_any_nonzero::<HAS_ALPHA>(diff, rgb_mask, zero) {
            return (false, None);
        }
        let first = _mm_shuffle_epi32::<0x00>(c0);
        let u = _mm_or_si128(
            _mm_or_si128(_mm_xor_si128(c0, first), _mm_xor_si128(c1, first)),
            _mm_or_si128(_mm_xor_si128(c2, first), _mm_xor_si128(c3, first)),
        );
        if !ssse3_any_nonzero::<HAS_ALPHA>(u, rgb_mask, zero) {
            return (true, None);
        }
        (
            true,
            Some(hash_strip_ssse3::<HAS_ALPHA>(c0, c1, c2, c3, rgb_mask)),
        )
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `prev` is valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn hash_prev_strip_non_uniform_impl<const HAS_ALPHA: bool>(
    prev: *const Vec4u8,
) -> Option<u64> {
    // SAFETY: Caller guarantees SSSE3 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
        let zero = _mm_setzero_si128();
        let p0 = _mm_loadu_si128(prev.cast::<__m128i>());
        let p1 = _mm_loadu_si128(prev.add(4).cast::<__m128i>());
        let p2 = _mm_loadu_si128(prev.add(8).cast::<__m128i>());
        let p3 = _mm_loadu_si128(prev.add(12).cast::<__m128i>());
        let first = _mm_shuffle_epi32::<0x00>(p0);
        let u = _mm_or_si128(
            _mm_or_si128(_mm_xor_si128(p0, first), _mm_xor_si128(p1, first)),
            _mm_or_si128(_mm_xor_si128(p2, first), _mm_xor_si128(p3, first)),
        );
        if !ssse3_any_nonzero::<HAS_ALPHA>(u, rgb_mask, zero) {
            return None;
        }
        Some(hash_strip_ssse3::<HAS_ALPHA>(p0, p1, p2, p3, rgb_mask))
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `curr`, `prev_src`, and `prev_dst` are each valid for 16 consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn score_strip_row_impl<const HAS_ALPHA: bool>(
    curr: *const Vec4u8,
    prev_src: *const Vec4u8,
    prev_dst: *const Vec4u8,
) -> i32 {
    // SAFETY: Caller guarantees SSSE3 and 16 readable pixels.
    unsafe {
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
        let zero = _mm_setzero_si128();
        let c0 = _mm_loadu_si128(curr.cast::<__m128i>());
        let c1 = _mm_loadu_si128(curr.add(4).cast::<__m128i>());
        let c2 = _mm_loadu_si128(curr.add(8).cast::<__m128i>());
        let c3 = _mm_loadu_si128(curr.add(12).cast::<__m128i>());
        let eq4 = |a: __m128i, b: __m128i| -> u32 {
            let d = _mm_xor_si128(a, b);
            let dm = if HAS_ALPHA {
                d
            } else {
                _mm_and_si128(d, rgb_mask)
            };
            _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(dm, zero))) as u32
        };
        let eq_ps = eq4(c0, _mm_loadu_si128(prev_src.cast::<__m128i>()))
            | (eq4(c1, _mm_loadu_si128(prev_src.add(4).cast::<__m128i>())) << 4)
            | (eq4(c2, _mm_loadu_si128(prev_src.add(8).cast::<__m128i>())) << 8)
            | (eq4(c3, _mm_loadu_si128(prev_src.add(12).cast::<__m128i>())) << 12);
        if eq_ps.count_ones() < 12 {
            return -4;
        }
        let eq_p0 = eq4(c0, _mm_loadu_si128(prev_dst.cast::<__m128i>()))
            | (eq4(c1, _mm_loadu_si128(prev_dst.add(4).cast::<__m128i>())) << 4)
            | (eq4(c2, _mm_loadu_si128(prev_dst.add(8).cast::<__m128i>())) << 8)
            | (eq4(c3, _mm_loadu_si128(prev_dst.add(12).cast::<__m128i>())) << 12);
        if (eq_ps & !eq_p0) != 0 { 3 } else { 0 }
    }
}

impl RowDiffKernel for Kernel {
    const STREAM_ALIGN: usize = 16;

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        // SAFETY: `Kernel` witnesses SSSE3 support and caller upholds alignment.
        unsafe { splat_row_impl::<STREAM>(dst, pixel) };
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        // SAFETY: `Kernel` witnesses SSSE3 support and caller upholds alignment.
        unsafe { copy_row_stream_impl(src, dst) };
    }

    #[inline(always)]
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: `self` witnesses SSSE3; caller guarantees non-overlapping ranges.
        unsafe { simd_bytes::copy_bytes_stream::<Ssse3Bytes>(src, dst, len) };
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { diff_and_update_row_impl::<HAS_ALPHA>(src, shadow) }
    }

    #[inline(always)]
    fn diff_and_update_copied_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        prev_shadow: &[Vec4u8],
        dst_shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses SSSE3 support.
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
        // SAFETY: `Kernel` witnesses `ssse3` support, and caller upholds pointer
        // bounds and non-overlapping invariants.
        unsafe {
            simd_bytes::copy_and_scan_row::<Ssse3Bytes, HAS_ALPHA>(src, dst, n_px, first_word)
        }
    }

    #[inline(always)]
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool> {
        // SAFETY: `self` witnesses SSSE3; caller guarantees 16 readable pixels.
        unsafe { probe_strip_activity_impl::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>) {
        // SAFETY: `self` witnesses SSSE3; caller guarantees 16 readable pixels.
        unsafe { probe_curr_strip_hash_impl::<HAS_ALPHA>(curr, prev) }
    }

    #[inline(always)]
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64> {
        // SAFETY: `self` witnesses SSSE3; caller guarantees 16 readable pixels.
        unsafe { hash_prev_strip_non_uniform_impl::<HAS_ALPHA>(prev) }
    }

    #[inline(always)]
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32 {
        // SAFETY: `self` witnesses SSSE3; caller guarantees 16 readable pixels.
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
        // SAFETY: `self` witnesses SSSE3.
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
        // SAFETY: `self` witnesses `ssse3`; caller upholds disjoint-row shadow invariants.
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
        if let Some(scans) = ctx.slot_scans
            && tile_hash::has_hw_aes()
            && !tile_hash::has_hw_vaes()
        {
            // SAFETY: `self` witnesses `ssse3`, `has_hw_aes()` verified `aes`,
            // `!has_hw_vaes()` ensures the CPU's active tile_hash tier is
            // `AEGIS-128L`, and caller upholds disjoint-row shadow invariants.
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
        } else {
            // SAFETY: `self` witnesses `ssse3` and caller upholds disjoint-row shadow invariants.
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
    }

    #[inline(always)]
    unsafe fn screen_and_diff_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        scans: &crate::filtering::tile_cache::SlotScans,
        prev_hashes: &mut [tile_hash::TileHash],
        band_scratch: &mut tile_hash::BandHasherScratch,
    ) -> bool {
        if tile_hash::has_hw_aes() && !tile_hash::has_hw_vaes() {
            // SAFETY: `self` witnesses `ssse3`, `has_hw_aes()` verified `aes`,
            // `!has_hw_vaes()` ensures active tile_hash tier is `AEGIS-128L`,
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
        // SAFETY: `self` witnesses `ssse3` and caller upholds disjoint-row shadow invariants.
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

impl_finish_active_row_band_aes!("ssse3", "ssse3,aes");

impl AosKernel for Kernel {
    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA, false>(src, dst_bgr, dst_alpha, [0; 3]) };
    }

    #[inline(always)]
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_sub3_forward_and_costs_impl(cur, dst) }
    }

    #[inline(always)]
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_up_forward_and_costs_all4_impl(cur, prev, dst_up) }
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_sub3_forward_impl(src, dst) };
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_sub3_forward_in_place_impl(buf) };
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_sub3_inverse_impl(src, dst) };
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_up_inverse_impl(src, prev, dst) };
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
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
        // SAFETY: `Kernel` witnesses SSSE3 support and caller upholds alignment.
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
        // SAFETY: `Kernel` witnesses SSSE3 support and caller upholds alignment.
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // 16-byte alignment on `dst` when `STREAM` is `true` and fences.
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
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe {
            merge_bgrx_alpha_row_in_place_impl::<CONST_ALPHA>(pixels, alpha_row, const_alpha)
        };
    }

    #[inline(always)]
    fn is_constant_plane(self, data: &[u8]) -> Option<u8> {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { is_constant_plane_impl(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_sub1_forward_impl(src, dst) };
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_up_forward_impl(cur, prev, dst) };
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_sub1_inverse_impl(src, dst) };
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn validate_palette_indices_impl(n_colors: usize, packed: &[u8]) -> bool {
    // SAFETY: This function requires `ssse3`.
    unsafe { simd_bytes::validate_palette_indices::<Ssse3Bytes>(n_colors, packed) }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn pack_palette_indices_impl(indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    }
    if n_colors <= 2 {
        let (in_chunks, in_rem) = indices.as_chunks::<16>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 2);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<2>().0) {
            let v: __m128i = bytemuck::cast(*src_chunk);
            let mask = _mm_movemask_epi8(_mm_slli_epi16::<7>(v)) as u16;
            *dst_chunk = mask.to_le_bytes();
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 2, out_rem);
        }
    } else if n_colors <= 4 {
        let (in_chunks, in_rem) = indices.as_chunks::<16>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 4);
        let mask3 = _mm_set1_epi8(3);
        let mul1 = _mm_set1_epi16(0x0401);
        let mul2 = _mm_set1_epi32(0x0010_0001);
        let shuf = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<4>().0) {
            let v = _mm_and_si128(bytemuck::cast(*src_chunk), mask3);
            let t1 = _mm_maddubs_epi16(v, mul1);
            let t2 = _mm_madd_epi16(t1, mul2);
            let pk = _mm_shuffle_epi8(t2, shuf);
            *dst_chunk = _mm_cvtsi128_si32(pk).to_ne_bytes();
        }
        if !in_rem.is_empty() {
            pack_palette_indices_scalar(in_rem, 4, out_rem);
        }
    } else if n_colors <= 16 {
        let (in_chunks, in_rem) = indices.as_chunks::<32>();
        let (out_head, out_rem) = packed.split_at_mut(in_chunks.len() * 16);
        let mask_0f = _mm_set1_epi8(0x0F);
        let mul16 = _mm_set1_epi16(0x1001);
        for (src_chunk, dst_chunk) in in_chunks.iter().zip(out_head.as_chunks_mut::<16>().0) {
            let [r0, r1]: [__m128i; 2] = bytemuck::cast(*src_chunk);
            let v0 = _mm_and_si128(r0, mask_0f);
            let v1 = _mm_and_si128(r1, mask_0f);
            let t0 = _mm_maddubs_epi16(v0, mul16);
            let t1 = _mm_maddubs_epi16(v1, mul16);
            *dst_chunk = bytemuck::cast(_mm_packus_epi16(t0, t1));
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
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is 16-byte aligned with `dst.len()` a multiple of 16, `(idx_pos & 7) == 0`, and the caller issues `_mm_sfence` before reading `dst`.
#[target_feature(enable = "ssse3")]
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
    assert!(
        !STREAM
            || ((dst.as_mut_ptr() as usize).is_multiple_of(16)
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
        let mut bi = pos >> 3;
        let end = if STREAM { tw } else { x + ((tw - x) / 8) * 8 };
        let vc0 = _mm_set1_epi32(u32::from_le_bytes([c0.0, c0.1, c0.2, c0.3]) as i32);
        let vc1 = _mm_set1_epi32(u32::from_le_bytes([c1.0, c1.1, c1.2, c1.3]) as i32);
        let xdiff = _mm_xor_si128(vc0, vc1);
        let bits_lo = _mm_setr_epi32(1, 2, 4, 8);
        let bits_hi = _mm_setr_epi32(16, 32, 64, 128);
        let src = packed.as_ptr();
        let out = dst.as_mut_ptr();
        while x < end {
            // SAFETY: Asserted `packed.len() >= (idx_pos + tw).div_ceil(8)` and `bi < (idx_pos + end) >> 3`.
            let byte = unsafe { *src.add(bi) };
            let b = _mm_set1_epi32(i32::from(byte));
            let m0 = _mm_cmpeq_epi32(_mm_and_si128(b, bits_lo), bits_lo);
            let m1 = _mm_cmpeq_epi32(_mm_and_si128(b, bits_hi), bits_hi);
            let p0 = _mm_xor_si128(vc0, _mm_and_si128(m0, xdiff));
            let p1 = _mm_xor_si128(vc0, _mm_and_si128(m1, xdiff));
            // SAFETY: `x + 8 <= end <= tw == dst.len()`, caller upholds 16-byte `STREAM` alignment and fence.
            unsafe {
                store_4px_bgra_ptr::<STREAM>(out.add(x), p0);
                store_4px_bgra_ptr::<STREAM>(out.add(x + 4), p1);
            }
            x += 8;
            bi += 1;
        }
        pos = bi << 3;
    }
    if !STREAM && x < tw {
        decode_palette_1bpp_scalar(c0, c1, packed, pos, &mut dst[x..]);
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn expand_16_indexed_bgra(
    b_lut: __m128i,
    g_lut: __m128i,
    r_lut: __m128i,
    a_lut: __m128i,
    idx: __m128i,
) -> [__m128i; 4] {
    let b = _mm_shuffle_epi8(b_lut, idx);
    let g = _mm_shuffle_epi8(g_lut, idx);
    let r = _mm_shuffle_epi8(r_lut, idx);
    let a = _mm_shuffle_epi8(a_lut, idx);
    let bg_lo = _mm_unpacklo_epi8(b, g);
    let bg_hi = _mm_unpackhi_epi8(b, g);
    let ra_lo = _mm_unpacklo_epi8(r, a);
    let ra_hi = _mm_unpackhi_epi8(r, a);
    [
        _mm_unpacklo_epi16(bg_lo, ra_lo),
        _mm_unpackhi_epi16(bg_lo, ra_lo),
        _mm_unpacklo_epi16(bg_hi, ra_hi),
        _mm_unpackhi_epi16(bg_hi, ra_hi),
    ]
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is 16-byte aligned with `dst.len()` a multiple of 16, `(idx_pos & 3) == 0`, and the caller issues `_mm_sfence` before reading `dst`.
#[target_feature(enable = "ssse3")]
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
        let mut bi = pos >> 2;
        let end = if STREAM { tw } else { x + ((tw - x) / 16) * 16 };
        let b_lut = _mm_setr_epi8(
            lut[0].0 as i8,
            lut[1].0 as i8,
            lut[2].0 as i8,
            lut[3].0 as i8,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        );
        let g_lut = _mm_setr_epi8(
            lut[0].1 as i8,
            lut[1].1 as i8,
            lut[2].1 as i8,
            lut[3].1 as i8,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        );
        let r_lut = _mm_setr_epi8(
            lut[0].2 as i8,
            lut[1].2 as i8,
            lut[2].2 as i8,
            lut[3].2 as i8,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        );
        let a_lut = _mm_setr_epi8(
            lut[0].3 as i8,
            lut[1].3 as i8,
            lut[2].3 as i8,
            lut[3].3 as i8,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        );
        let mask3 = _mm_set1_epi8(3);
        let src = packed.as_ptr();
        let out = dst.as_mut_ptr();
        while x < end {
            // SAFETY: Asserted `packed.len() >= (idx_pos + tw).div_ceil(4)` and `bi + 4 <= (idx_pos + end) >> 2`.
            let w = u32::from_le(unsafe { src.add(bi).cast::<u32>().read_unaligned() });
            let v = _mm_cvtsi32_si128(w as i32);
            let p0 = _mm_and_si128(v, mask3);
            let p1 = _mm_and_si128(_mm_srli_epi16::<2>(v), mask3);
            let p2 = _mm_and_si128(_mm_srli_epi16::<4>(v), mask3);
            let p3 = _mm_and_si128(_mm_srli_epi16::<6>(v), mask3);
            let idx = _mm_unpacklo_epi16(_mm_unpacklo_epi8(p0, p1), _mm_unpacklo_epi8(p2, p3));
            let px = expand_16_indexed_bgra(b_lut, g_lut, r_lut, a_lut, idx);
            // SAFETY: `x + 16 <= end <= tw == dst.len()`, caller upholds 16-byte `STREAM` alignment and fence.
            unsafe {
                store_4px_bgra_ptr::<STREAM>(out.add(x), px[0]);
                store_4px_bgra_ptr::<STREAM>(out.add(x + 4), px[1]);
                store_4px_bgra_ptr::<STREAM>(out.add(x + 8), px[2]);
                store_4px_bgra_ptr::<STREAM>(out.add(x + 12), px[3]);
            }
            x += 16;
            bi += 4;
        }
        pos = bi << 2;
    }
    if !STREAM && x < tw {
        decode_palette_2bpp_scalar(lut, packed, pos, &mut dst[x..]);
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is 16-byte aligned with `dst.len()` a multiple of 16, `(idx_pos & 1) == 0`, and the caller issues `_mm_sfence` before reading `dst`.
#[target_feature(enable = "ssse3")]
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
        let mut bi = pos >> 1;
        let end = if STREAM { tw } else { x + ((tw - x) / 16) * 16 };
        let b_lut: __m128i = bytemuck::cast(lut.b);
        let g_lut: __m128i = bytemuck::cast(lut.g);
        let r_lut: __m128i = bytemuck::cast(lut.r);
        let a_lut: __m128i = bytemuck::cast(lut.a);
        let mask_0f = _mm_set1_epi8(0x0F);
        let src = packed.as_ptr();
        let out = dst.as_mut_ptr();
        while x < end {
            // SAFETY: Asserted `packed.len() >= (idx_pos + tw).div_ceil(2)` and `bi + 8 <= (idx_pos + end) >> 1`.
            let raw64 = unsafe { _mm_loadl_epi64(src.add(bi).cast()) };
            let lo = _mm_and_si128(raw64, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw64), mask_0f);
            let idx = _mm_unpacklo_epi8(lo, hi);
            let px = expand_16_indexed_bgra(b_lut, g_lut, r_lut, a_lut, idx);
            // SAFETY: `x + 16 <= end <= tw == dst.len()`, caller upholds 16-byte `STREAM` alignment and fence.
            unsafe {
                store_4px_bgra_ptr::<STREAM>(out.add(x), px[0]);
                store_4px_bgra_ptr::<STREAM>(out.add(x + 4), px[1]);
                store_4px_bgra_ptr::<STREAM>(out.add(x + 8), px[2]);
                store_4px_bgra_ptr::<STREAM>(out.add(x + 12), px[3]);
            }
            x += 16;
            bi += 8;
        }
        pos = bi << 1;
    }
    if !STREAM && x < tw {
        decode_palette_4bpp_scalar(&lut.colors, packed, pos, &mut dst[x..]);
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn scan_bimodal_row_impl(row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
    let tw = row.len();
    assert!(tw >= 2, "scan_bimodal_row requires at least 2 pixels.");
    if tw < 5 {
        return scan_bimodal_row_scalar(row);
    }
    let row_ptr = row.ptr();
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active, and `row` is
    // valid for `tw >= 5` pixels so every 4-pixel (`16 B`) load at `x - 1` and
    // `x` (`1 <= x <= tw - 4`) and tail loads at `tw - 5` and `tw - 4` stay
    // strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm_set1_epi32(0x00FF_FFFF);
        let v_smooth = _mm_set1_epi8(BIMODAL_SMOOTH_MAX_DELTA.cast_signed());
        let v_sharp_m1 = _mm_set1_epi8((BIMODAL_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm_setzero_si128();
        let mut v_smooth_acc = zero;

        let mut sharp = 0usize;
        let mut runs = 0usize;
        let mut prev_sharp = 0u32;
        let mut x = 1usize;

        while x + 4 <= tw {
            let a = _mm_loadu_si128(row_ptr.add(x - 1).cast::<__m128i>());
            let b = _mm_loadu_si128(row_ptr.add(x).cast::<__m128i>());
            let diff = _mm_and_si128(
                _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)),
                mask_rgb,
            );
            let sm_lane = _mm_cmpeq_epi32(_mm_subs_epu8(diff, v_smooth), zero);
            v_smooth_acc = _mm_sub_epi32(v_smooth_acc, sm_lane);
            let not_sh = _mm_cmpeq_epi32(_mm_subs_epu8(diff, v_sharp_m1), zero);
            let sh = _mm_movemask_ps(_mm_castsi128_ps(not_sh)).cast_unsigned() ^ 0xF;
            sharp += sh.count_ones() as usize;
            runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
            prev_sharp = sh >> 3;
            x += 4;
        }

        let sum2 = _mm_add_epi32(v_smooth_acc, _mm_srli_si128::<8>(v_smooth_acc));
        let sum1 = _mm_add_epi32(sum2, _mm_srli_si128::<4>(sum2));
        let mut smooth = _mm_cvtsi128_si32(sum1).cast_unsigned() as usize;

        if x < tw {
            let shift = 4 - (tw - x);
            let a = _mm_loadu_si128(row_ptr.add(tw - 5).cast::<__m128i>());
            let b = _mm_loadu_si128(row_ptr.add(tw - 4).cast::<__m128i>());
            let diff = _mm_and_si128(
                _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)),
                mask_rgb,
            );
            let sm_lane = _mm_cmpeq_epi32(_mm_subs_epu8(diff, v_smooth), zero);
            let sm = _mm_movemask_ps(_mm_castsi128_ps(sm_lane)).cast_unsigned() >> shift;
            let not_sh = _mm_cmpeq_epi32(_mm_subs_epu8(diff, v_sharp_m1), zero);
            let sh = (_mm_movemask_ps(_mm_castsi128_ps(not_sh)).cast_unsigned() ^ 0xF) >> shift;
            smooth += sm.count_ones() as usize;
            sharp += sh.count_ones() as usize;
            runs += (sh & !((sh << 1) | prev_sharp)).count_ones() as usize;
        }

        (smooth, sharp, runs)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `r0` and `r1` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn has_chroma_bleed_2x2_row_pair_impl(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> bool {
    let w2 = tw & !1;
    if w2 < 4 {
        // SAFETY: Caller guarantees `r0` and `r1` are each valid for `tw >= w2` reads.
        return unsafe { has_chroma_bleed_2x2_row_pair_scalar(r0, r1, w2) };
    }
    // SAFETY: Caller guarantees SSSE3 and `r0`/`r1` valid for `tw >= w2 >= 4`
    // reads; every 4-pixel (`16 B`) load at `x` (`x + 4 <= w2`) or `w2 - 4`
    // stays strictly inside `[0..w2)`. Because `w2` is even, `w2 - 4` is even
    // and stays aligned to the `2x2` block grid.
    unsafe {
        let m_br = _mm_set1_epi32(0x00FF_00FF);
        let shuf_g = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
        let shuf_swap16 = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        let vth = _mm_set1_epi32(
            (i32::from(CHROMA_BLEED_V_THRESH - 1) << 16) | i32::from(CHROMA_BLEED_U_THRESH - 1),
        );
        let check_4px = |p0: __m128i, p1: __m128i| -> __m128i {
            let c0 = _mm_sub_epi16(_mm_and_si128(p0, m_br), _mm_shuffle_epi8(p0, shuf_g));
            let c1 = _mm_sub_epi16(_mm_and_si128(p1, m_br), _mm_shuffle_epi8(p1, shuf_g));
            let uv0 = _mm_sub_epi16(
                _mm_add_epi16(_mm_add_epi16(c0, c0), c0),
                _mm_shuffle_epi8(c0, shuf_swap16),
            );
            let uv1 = _mm_sub_epi16(
                _mm_add_epi16(_mm_add_epi16(c1, c1), c1),
                _mm_shuffle_epi8(c1, shuf_swap16),
            );
            let vmin = _mm_min_epi16(uv0, uv1);
            let vmax = _mm_max_epi16(uv0, uv1);
            let bmin = _mm_min_epi16(vmin, _mm_shuffle_epi32::<0xB1>(vmin));
            let bmax = _mm_max_epi16(vmax, _mm_shuffle_epi32::<0xB1>(vmax));
            _mm_cmpgt_epi16(_mm_sub_epi16(bmax, bmin), vth)
        };

        let mut x = 0usize;
        while x + 8 <= w2 {
            let gt0 = check_4px(
                _mm_loadu_si128(r0.add(x).cast::<__m128i>()),
                _mm_loadu_si128(r1.add(x).cast::<__m128i>()),
            );
            let gt1 = check_4px(
                _mm_loadu_si128(r0.add(x + 4).cast::<__m128i>()),
                _mm_loadu_si128(r1.add(x + 4).cast::<__m128i>()),
            );
            if _mm_movemask_epi8(_mm_or_si128(gt0, gt1)) != 0 {
                return true;
            }
            x += 8;
        }
        if x + 4 <= w2 {
            let gt = check_4px(
                _mm_loadu_si128(r0.add(x).cast::<__m128i>()),
                _mm_loadu_si128(r1.add(x).cast::<__m128i>()),
            );
            if _mm_movemask_epi8(gt) != 0 {
                return true;
            }
            x += 4;
        }
        if x < w2 {
            let gt = check_4px(
                _mm_loadu_si128(r0.add(w2 - 4).cast::<__m128i>()),
                _mm_loadu_si128(r1.add(w2 - 4).cast::<__m128i>()),
            );
            return _mm_movemask_epi8(gt) != 0;
        }
        false
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `row_ptr` is valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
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
    if tw < 5 {
        // SAFETY: Caller guarantees `row_ptr` valid for `tw` reads.
        return unsafe {
            scan_guillotine_strip_row_scalar(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh)
        };
    }
    // SAFETY: Caller guarantees SSSE3 and `row_ptr` valid for `tw >= 5` pixels;
    // every 4-pixel (`16 B`) load at `x - 1` and `x` (`1 <= x <= tw - 4`) stays
    // strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm_set1_epi32(0x00FF_FFFF);
        let v_smooth = _mm_set1_epi8(BIMODAL_SMOOTH_MAX_DELTA.cast_signed());
        let v_sharp_m1 = _mm_set1_epi8((BIMODAL_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm_setzero_si128();

        let eval_4px = |a: __m128i, b: __m128i| -> (u32, u32) {
            let diff = _mm_and_si128(
                _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)),
                mask_rgb,
            );
            let sm = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                _mm_subs_epu8(diff, v_smooth),
                zero,
            )))
            .cast_unsigned();
            let nsh = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                _mm_subs_epu8(diff, v_sharp_m1),
                zero,
            )))
            .cast_unsigned();
            (sm, nsh)
        };

        // Prefix `x = 1..4` (3 pairs, all in strip 0).
        let (sm0, nsh0) = eval_4px(
            _mm_loadu_si128(row_ptr.cast::<__m128i>()),
            _mm_loadu_si128(row_ptr.add(1).cast::<__m128i>()),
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
                _mm_loadu_si128(row_ptr.add(x - 1).cast::<__m128i>()),
                _mm_loadu_si128(row_ptr.add(x).cast::<__m128i>()),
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
                _mm_loadu_si128(row_ptr.add(tw - 5).cast::<__m128i>()),
                _mm_loadu_si128(row_ptr.add(tw - 4).cast::<__m128i>()),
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

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, `dst` is 16-byte aligned with `dst.len()` a multiple of 16 and the caller issues `_mm_sfence` before reading `dst`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn decode_palette_8bpp_row_impl<const STREAM: bool>(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(packed_row.len(), tw);
    assert!(!STREAM || ((dst.as_mut_ptr() as usize).is_multiple_of(16) && tw.is_multiple_of(16)));
    let (src_chunks, src_tail) = packed_row.as_chunks::<4>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    for (&chunk, out_chunk) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        let w = u32::from_le_bytes(chunk);
        let q0 = u64::from(lut[(w & 0xFF) as usize])
            | (u64::from(lut[((w >> 8) & 0xFF) as usize]) << 32);
        let q1 = u64::from(lut[((w >> 16) & 0xFF) as usize])
            | (u64::from(lut[(w >> 24) as usize]) << 32);
        if STREAM {
            // SAFETY: Asserted 16-byte alignment on `dst` when `STREAM`, each
            // 4-pixel chunk advances by 16 bytes, and caller fences.
            unsafe {
                _mm_stream_si128(
                    out_chunk.as_mut_ptr().cast::<__m128i>(),
                    _mm_set_epi64x(q1 as i64, q0 as i64),
                );
            }
        } else {
            out_chunk.write_copy_of_slice(&bytemuck::cast::<[u64; 2], [Vec4u8; 4]>([q0, q1]));
        }
    }
    if !STREAM && !src_tail.is_empty() {
        decode_palette_8bpp_scalar(lut, src_tail, dst_tail);
    }
}

impl PaletteKernel for Kernel {
    #[inline(always)]
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { validate_palette_indices_impl(n_colors, packed) }
    }

    #[inline(always)]
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
        // SAFETY: `self` witnesses `ssse3` support.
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // `packed_row` and `STREAM` alignment invariants.
        unsafe { decode_palette_8bpp_row_impl::<STREAM>(lut, packed_row, dst) }
    }

    #[inline(always)]
    fn scan_bimodal_row(self, row: BufferPointer<Vec4u8>) -> (usize, usize, usize) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { scan_bimodal_row_impl(row) }
    }

    #[inline(always)]
    unsafe fn has_chroma_bleed_2x2_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> bool {
        // SAFETY: `self` witnesses `ssse3` support; caller guarantees `r0` and `r1` are valid for `tw`.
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
        // SAFETY: `self` witnesses `ssse3` support; caller guarantees `row_ptr` valid for `tw` reads.
        unsafe { scan_guillotine_strip_row_impl(row_ptr, tw, shift, sx_sm, sx_mid, sx_sh) }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn hsum_epi32_128(v: __m128i) -> usize {
    let sum2 = _mm_add_epi32(v, _mm_srli_si128::<8>(v));
    let sum1 = _mm_add_epi32(sum2, _mm_srli_si128::<4>(sum2));
    _mm_cvtsi128_si32(sum1).cast_unsigned() as usize
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `r0` and `r1` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn scan_sel_s8_row_pair_impl(
    r0: *const Vec4u8,
    r1: *const Vec4u8,
    tw: usize,
) -> SelS8RowCounts {
    if tw < 5 {
        // SAFETY: Caller guarantees `r0` and `r1` are valid for `tw >= 2` reads.
        return unsafe { scan_sel_s8_row_pair_scalar(r0, r1, tw) };
    }
    // SAFETY: Caller guarantees SSSE3 and `r0`/`r1` valid for `tw >= 5` pixels;
    // every 4-pixel (`16 B`) load stays strictly inside `[0..tw)`.
    unsafe {
        let mask_rgb = _mm_set1_epi32(0x00FF_FFFF);
        let v_s8 = _mm_set1_epi8(SEL_S8_SMALL_MAX_DELTA.cast_signed());
        let v_sh24_m1 = _mm_set1_epi8((SEL_S8_SHARP_MIN_DELTA - 1).cast_signed());
        let zero = _mm_setzero_si128();

        let mut h_zero_acc = zero;
        let mut h_le8_acc = zero;
        let mut h_lt24_acc = zero;
        let mut x = 1usize;
        while x + 4 <= tw {
            let a = _mm_loadu_si128(r0.add(x - 1).cast::<__m128i>());
            let b = _mm_loadu_si128(r0.add(x).cast::<__m128i>());
            let diff = _mm_and_si128(
                _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)),
                mask_rgb,
            );
            h_zero_acc = _mm_sub_epi32(h_zero_acc, _mm_cmpeq_epi32(diff, zero));
            h_le8_acc = _mm_sub_epi32(h_le8_acc, _mm_cmpeq_epi32(_mm_subs_epu8(diff, v_s8), zero));
            h_lt24_acc = _mm_sub_epi32(
                h_lt24_acc,
                _mm_cmpeq_epi32(_mm_subs_epu8(diff, v_sh24_m1), zero),
            );
            x += 4;
        }
        let mut h_zero = hsum_epi32_128(h_zero_acc);
        let mut h_le8 = hsum_epi32_128(h_le8_acc);
        let mut h_lt24 = hsum_epi32_128(h_lt24_acc);
        if x < tw {
            let shift = 4 - (tw - x);
            let a = _mm_loadu_si128(r0.add(tw - 5).cast::<__m128i>());
            let b = _mm_loadu_si128(r0.add(tw - 4).cast::<__m128i>());
            let diff = _mm_and_si128(
                _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)),
                mask_rgb,
            );
            let m_z = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(diff, zero)))
                .cast_unsigned()
                >> shift;
            let m_le8 = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                _mm_subs_epu8(diff, v_s8),
                zero,
            )))
            .cast_unsigned()
                >> shift;
            let m_lt24 = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                _mm_subs_epu8(diff, v_sh24_m1),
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
        while vx + 4 <= tw {
            let a = _mm_loadu_si128(r0.add(vx).cast::<__m128i>());
            let b = _mm_loadu_si128(r1.add(vx).cast::<__m128i>());
            let diff = _mm_and_si128(
                _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)),
                mask_rgb,
            );
            v_zero_acc = _mm_sub_epi32(v_zero_acc, _mm_cmpeq_epi32(diff, zero));
            v_le8_acc = _mm_sub_epi32(v_le8_acc, _mm_cmpeq_epi32(_mm_subs_epu8(diff, v_s8), zero));
            vx += 4;
        }
        let mut v_zero = hsum_epi32_128(v_zero_acc);
        let mut v_le8 = hsum_epi32_128(v_le8_acc);
        if vx < tw {
            let shift = 4 - (tw - vx);
            let a = _mm_loadu_si128(r0.add(tw - 4).cast::<__m128i>());
            let b = _mm_loadu_si128(r1.add(tw - 4).cast::<__m128i>());
            let diff = _mm_and_si128(
                _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)),
                mask_rgb,
            );
            let m_z = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(diff, zero)))
                .cast_unsigned()
                >> shift;
            let m_le8 = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                _mm_subs_epu8(diff, v_s8),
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
/// Caller must ensure the CPU supports `ssse3` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn rows_eq_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
    let mut x = 0usize;
    // SAFETY: Caller guarantees SSSE3 and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm_set1_epi32(0x00FF_FFFF);
        let zero = _mm_setzero_si128();
        while x + 4 <= tw {
            let va = _mm_loadu_si128(a.add(x).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.add(x).cast::<__m128i>());
            let diff = _mm_and_si128(_mm_xor_si128(va, vb), mask_rgb);
            if _mm_movemask_epi8(_mm_cmpeq_epi32(diff, zero)) != 0xFFFF {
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

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn transpose4x4_u32_ssse3(r: &mut [__m128i; 4]) {
    let t0 = _mm_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm_unpackhi_epi32(r[2], r[3]);
    r[0] = _mm_unpacklo_epi64(t0, t2);
    r[1] = _mm_unpackhi_epi64(t0, t2);
    r[2] = _mm_unpacklo_epi64(t1, t3);
    r[3] = _mm_unpackhi_epi64(t1, t3);
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `rem_b <= 16` and `off + rem_b <= src.len()`.
#[target_feature(enable = "ssse3")]
#[cold]
#[inline(never)]
unsafe fn load_16_tail_ssse3(src: &[u8], off: usize, rem_b: usize) -> __m128i {
    let mut tmp = [0u8; 16];
    tmp[..rem_b].copy_from_slice(&src[off..off + rem_b]);
    // SAFETY: `tmp` has 16 initialized bytes and SSSE3 is enabled.
    unsafe { _mm_loadu_si128(tmp.as_ptr().cast::<__m128i>()) }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `len <= 144`, `src` is valid for `len` readable bytes, and `dst` is valid for `len` writable bytes.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn copy_col_bytes_ssse3(src: *const u8, dst: *mut u8, len: usize) {
    // Loop-free overlapping stores keep LLVM's loop-idiom pass from turning
    // short (`3..=144` B) column copies into `memcpy` calls.
    // SAFETY: Caller guarantees `src` is readable and `dst` is writable for `len <= 144` bytes.
    unsafe {
        if len >= 16 {
            _mm_storeu_si128(
                dst.cast::<__m128i>(),
                _mm_loadu_si128(src.cast::<__m128i>()),
            );
            if len > 32 {
                _mm_storeu_si128(
                    dst.add(16).cast::<__m128i>(),
                    _mm_loadu_si128(src.add(16).cast::<__m128i>()),
                );
                if len > 48 {
                    _mm_storeu_si128(
                        dst.add(32).cast::<__m128i>(),
                        _mm_loadu_si128(src.add(32).cast::<__m128i>()),
                    );
                    if len > 64 {
                        _mm_storeu_si128(
                            dst.add(48).cast::<__m128i>(),
                            _mm_loadu_si128(src.add(48).cast::<__m128i>()),
                        );
                        if len > 80 {
                            _mm_storeu_si128(
                                dst.add(64).cast::<__m128i>(),
                                _mm_loadu_si128(src.add(64).cast::<__m128i>()),
                            );
                            if len > 96 {
                                _mm_storeu_si128(
                                    dst.add(80).cast::<__m128i>(),
                                    _mm_loadu_si128(src.add(80).cast::<__m128i>()),
                                );
                                if len > 112 {
                                    _mm_storeu_si128(
                                        dst.add(96).cast::<__m128i>(),
                                        _mm_loadu_si128(src.add(96).cast::<__m128i>()),
                                    );
                                    if len > 128 {
                                        _mm_storeu_si128(
                                            dst.add(112).cast::<__m128i>(),
                                            _mm_loadu_si128(src.add(112).cast::<__m128i>()),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if len > 16 {
                let tail = len - 16;
                _mm_storeu_si128(
                    dst.add(tail).cast::<__m128i>(),
                    _mm_loadu_si128(src.add(tail).cast::<__m128i>()),
                );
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
/// Caller must ensure the CPU supports `ssse3` and `col_ptr` is valid for 160 writable bytes and `start < col_b <= 144`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn zero_pad_col_ssse3(col_ptr: *mut u8, start: usize, col_b: usize, zero: __m128i) {
    // SAFETY: Caller guarantees `col_ptr` is writable for 160 bytes and `start < col_b <= 144`.
    unsafe {
        _mm_storeu_si128(col_ptr.add(start).cast::<__m128i>(), zero);
        if start + 16 < col_b {
            _mm_storeu_si128(col_ptr.add(start + 16).cast::<__m128i>(), zero);
            if start + 32 < col_b {
                _mm_storeu_si128(col_ptr.add(start + 32).cast::<__m128i>(), zero);
                if start + 48 < col_b {
                    _mm_storeu_si128(col_ptr.add(start + 48).cast::<__m128i>(), zero);
                    if start + 64 < col_b {
                        _mm_storeu_si128(col_ptr.add(start + 64).cast::<__m128i>(), zero);
                        if start + 80 < col_b {
                            _mm_storeu_si128(col_ptr.add(start + 80).cast::<__m128i>(), zero);
                            if start + 96 < col_b {
                                _mm_storeu_si128(col_ptr.add(start + 96).cast::<__m128i>(), zero);
                                if start + 112 < col_b {
                                    _mm_storeu_si128(
                                        col_ptr.add(start + 112).cast::<__m128i>(),
                                        zero,
                                    );
                                    if start + 128 < col_b {
                                        _mm_storeu_si128(
                                            col_ptr.add(start + 128).cast::<__m128i>(),
                                            zero,
                                        );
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

#[repr(align(16))]
struct ColBuf4 {
    _data: [[u8; 160]; 4],
}

#[repr(align(16))]
struct ColBgra4 {
    _data: [[u32; 48]; 4],
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_first_diff_x_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
    let mut x = 0usize;
    // SAFETY: Caller guarantees SSSE3 and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm_set1_epi32(0x00FF_FFFF);
        let zero = _mm_setzero_si128();
        while x + 4 <= tw {
            let va = _mm_loadu_si128(a.add(x).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.add(x).cast::<__m128i>());
            let diff = _mm_and_si128(_mm_xor_si128(va, vb), mask_rgb);
            let eq = _mm_cmpeq_epi32(diff, zero);
            let neq = (_mm_movemask_ps(_mm_castsi128_ps(eq)).cast_unsigned() ^ 0xF) & 0xF;
            if neq != 0 {
                return (x + neq.trailing_zeros() as usize) as u16;
            }
            x += 4;
        }
        if x < tw {
            return (x as u16) + row_first_diff_x_rgb_scalar(a.add(x), b.add(x), tw - x);
        }
    }
    tw as u16
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `a` and `b` are each valid for `tw` consecutive initialized `Vec4u8` reads.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_last_diff_end_rgb_impl(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
    let mut x = tw;
    // SAFETY: Caller guarantees SSSE3 and `a`/`b` valid for `tw` reads.
    unsafe {
        let mask_rgb = _mm_set1_epi32(0x00FF_FFFF);
        let zero = _mm_setzero_si128();
        while x >= 4 {
            x -= 4;
            let va = _mm_loadu_si128(a.add(x).cast::<__m128i>());
            let vb = _mm_loadu_si128(b.add(x).cast::<__m128i>());
            let diff = _mm_and_si128(_mm_xor_si128(va, vb), mask_rgb);
            let eq = _mm_cmpeq_epi32(diff, zero);
            let neq = (_mm_movemask_ps(_mm_castsi128_ps(eq)).cast_unsigned() ^ 0xF) & 0xF;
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
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn build_side_rep_words_impl<const IS_LEFT: bool>(
    bounds: &[u16; TILE_H],
    bh: usize,
    sx: u16,
) -> [u64; 4] {
    assert!(bh <= TILE_H);
    let mut words = [0u64; 4];
    let n_words = bh.div_ceil(64);
    let bias = _mm_set1_epi16(i16::MIN);
    let vsx_b = _mm_xor_si128(_mm_set1_epi16(sx.cast_signed()), bias);
    let base = bounds.as_ptr();
    // SAFETY: `bounds` has `TILE_H = 256` initialized `u16`s, so every
    // 8-element (`16 B`) load at `w_idx * 64 + j * 16 + {0, 8}` (`w_idx < 4`,
    // `j < 4`) is strictly in bounds.
    unsafe {
        for (w_idx, slot) in words.iter_mut().enumerate().take(n_words) {
            let mut acc = 0u64;
            for j in 0..4 {
                let p = base.add(w_idx * 64 + j * 16);
                let b0 = _mm_xor_si128(_mm_loadu_si128(p.cast::<__m128i>()), bias);
                let b1 = _mm_xor_si128(_mm_loadu_si128(p.add(8).cast::<__m128i>()), bias);
                let (gt0, gt1) = if IS_LEFT {
                    (_mm_cmpgt_epi16(vsx_b, b0), _mm_cmpgt_epi16(vsx_b, b1))
                } else {
                    (_mm_cmpgt_epi16(b0, vsx_b), _mm_cmpgt_epi16(b1, vsx_b))
                };
                let m16 = (_mm_movemask_epi8(_mm_packs_epi16(gt0, gt1)).cast_unsigned() ^ 0xFFFF)
                    & 0xFFFF;
                acc |= u64::from(m16) << (j * 16);
            }
            *slot = acc & valid_row_mask(w_idx, bh);
        }
    }
    words
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `col_ptr` is valid for 160 writable bytes and `bh < pad_h <= 48`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn pad_col_3b_ssse3(col_ptr: *mut u8, bh: usize, pad_h: usize, pad_u32: u32) {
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

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `1 <= bh <= pad_h <= 48`, `src_base` is valid for `bh` rows of `tw` pixels at `stride_px`, `tmpl_row` (when `Some`) is valid for `tw` reads, `mask_out.len() == tw.div_ceil(8)`, and `dst.len() >= tw * pad_h * 3`.
#[target_feature(enable = "ssse3")]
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

    // SAFETY: Caller guarantees SSSE3, `1 <= bh <= pad_h <= 48`, `src_base`
    // valid for `bh` rows of `tw` pixels at `stride_px`, `tmpl_row` (when
    // `Some`) valid for `tw` reads, `mask_out.len() == tw.div_ceil(8)`, and
    // `dst.len() >= tw * pad_h * 3`.
    unsafe {
        let am = _mm_set1_epi32(0xFF00_0000u32.cast_signed());
        let zero = _mm_setzero_si128();
        let shuf_g = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
        let shuf_pack = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
        let vsolid = _mm_set1_epi32(solid_bgrx.cast_signed());
        let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
        let vdict_sg = _mm_set1_epi32(
            u32::from_le_bytes([dict_sg[0], dict_sg[1], dict_sg[2], 0]).cast_signed(),
        );
        let mut col4 = MaybeUninit::<ColBuf4>::uninit();
        let col4_base = col4.as_mut_ptr().cast::<u8>();
        let dst_ptr = dst.as_mut_ptr();

        while xb + 4 <= tw {
            let vref = match tmpl_row {
                Some(tp) => _mm_loadu_si128(tp.add(xb).cast::<__m128i>()),
                None => vsolid,
            };
            let mut acc = zero;
            for k in 0..bh {
                let v = _mm_loadu_si128(src_base.add(k * stride_px + xb).cast::<__m128i>());
                acc = _mm_or_si128(acc, _mm_xor_si128(v, vref));
            }
            let acc_rgb = _mm_andnot_si128(am, acc);
            let blank4 = (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(acc_rgb, zero)))
                .cast_unsigned()
                & 0xF) as u8;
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
                let vref_sg = _mm_sub_epi8(vref, _mm_shuffle_epi8(vref, shuf_g));
                _mm_storeu_si128(sgt.as_mut_ptr().cast::<__m128i>(), vref_sg);
            } else if pad_h > bh {
                let vref_sg = _mm_sub_epi8(vref, _mm_shuffle_epi8(vref, shuf_g));
                let vpad_sg = _mm_sub_epi8(vref_sg, vdict_sg);
                _mm_storeu_si128(sgt.as_mut_ptr().cast::<__m128i>(), vpad_sg);
            }

            let mut y = 0usize;
            while y < bh {
                let mut r = [zero; 4];
                let yp = src_base.add(y * stride_px + xb);
                let lim = (bh - y).min(4);
                for (k, slot) in r.iter_mut().enumerate().take(lim) {
                    *slot = _mm_loadu_si128(yp.add(k * stride_px).cast::<__m128i>());
                }
                transpose4x4_u32_ssse3(&mut r);
                let mut m = act_m;
                let yoff = y * 3;
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let vs = if SUB_BG {
                        vdict_sg
                    } else {
                        _mm_set1_epi32((sgt[c] & 0x00FF_FFFF).cast_signed())
                    };
                    let g = _mm_shuffle_epi8(r[c], shuf_g);
                    let sg = _mm_sub_epi8(_mm_sub_epi8(r[c], g), vs);
                    let pk = _mm_shuffle_epi8(sg, shuf_pack);
                    _mm_storeu_si128(col4_base.add(c * 160 + yoff).cast::<__m128i>(), pk);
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
                        pad_col_3b_ssse3(col_ptr, bh, pad_h, sgt[c]);
                    } else {
                        zero_pad_col_ssse3(col_ptr, pad_start, col_b, zero);
                    }
                }
                copy_col_bytes_ssse3(col_ptr, dst_ptr.add(out_pos), col_b);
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

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `1 <= bh <= pad_h <= 48`, `mask_in` has trailing bits zeroed with `src.len() >= active_cols * pad_h * 3`, `dst_base` is valid for exclusive writes to `bh` rows of `tw` pixels at `stride_px`, and `tmpl_row` (when `Some`) is valid for `tw` initialized reads disjoint from `dst_base`.
#[target_feature(enable = "ssse3")]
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

    // SAFETY: Caller guarantees SSSE3, `1 <= bh <= pad_h <= 48`, validated
    // `mask_in`, `src.len() >= active_cols * col_b`, `dst_base` valid for
    // exclusive writes, and `tmpl_row` (when `Some`) disjoint from `dst_base`.
    unsafe {
        let shuf_unpk = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        let shuf_g = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
        let am = _mm_set1_epi32(0xFF00_0000u32.cast_signed());
        let solid_bgrx = u32::from_le_bytes([solid_rgb[0], solid_rgb[1], solid_rgb[2], 0xFF]);
        let vsolid = _mm_set1_epi32(solid_bgrx.cast_signed());
        let dict_sg = subgreen_fwd_rgb(solid_rgb[0], solid_rgb[1], solid_rgb[2]);
        let vdict_sg = _mm_set1_epi32(
            u32::from_le_bytes([dict_sg[0], dict_sg[1], dict_sg[2], 0]).cast_signed(),
        );
        let mut col_bgra = MaybeUninit::<ColBgra4>::uninit();
        let col_bgra_base = col_bgra.as_mut_ptr().cast::<u32>();

        while xb + 4 <= tw {
            let blank4 = u32::from((mask_in[xb >> 3] >> (xb & 4)) & 0xF);
            let act_m = (!blank4) & 0xF;
            let vref = match tmpl_row {
                Some(tp) => _mm_or_si128(_mm_loadu_si128(tp.add(xb).cast::<__m128i>()), am),
                None => vsolid,
            };
            if act_m == 0 {
                for k in 0..bh {
                    _mm_storeu_si128(dst_base.add(k * stride_px + xb).cast::<__m128i>(), vref);
                }
                xb += 4;
                continue;
            }

            let mut ref4 = [0u32; 4];
            let mut sgt = [0u32; 4];
            _mm_storeu_si128(ref4.as_mut_ptr().cast::<__m128i>(), vref);
            if !SUB_BG {
                let vref_sg = _mm_sub_epi8(vref, _mm_shuffle_epi8(vref, shuf_g));
                _mm_storeu_si128(sgt.as_mut_ptr().cast::<__m128i>(), vref_sg);
            }

            for c in 0..4 {
                let col_ptr = col_bgra_base.add(c * 48);
                if ((act_m >> c) & 1) != 0 {
                    let vs = if SUB_BG {
                        vdict_sg
                    } else {
                        _mm_set1_epi32((sgt[c] & 0x00FF_FFFF).cast_signed())
                    };
                    let mut y = 0usize;
                    while y < bh {
                        let off = in_pos + y * 3;
                        let v_in = if off + 16 <= src.len() {
                            _mm_loadu_si128(src.as_ptr().add(off).cast::<__m128i>())
                        } else {
                            load_16_tail_ssse3(src, off, (bh - y).min(4) * 3)
                        };
                        let u = _mm_add_epi8(_mm_shuffle_epi8(v_in, shuf_unpk), vs);
                        let g = _mm_shuffle_epi8(u, shuf_g);
                        let px4 = _mm_or_si128(_mm_add_epi8(u, g), am);
                        _mm_storeu_si128(col_ptr.add(y).cast::<__m128i>(), px4);
                        y += 4;
                    }
                    in_pos += col_b;
                } else {
                    let vr = _mm_set1_epi32(ref4[c].cast_signed());
                    let mut y = 0usize;
                    while y < bh {
                        _mm_storeu_si128(col_ptr.add(y).cast::<__m128i>(), vr);
                        y += 4;
                    }
                }
            }

            let mut y = 0usize;
            while y < bh {
                let mut r = [_mm_setzero_si128(); 4];
                for (c, slot) in r.iter_mut().enumerate() {
                    *slot = _mm_loadu_si128(col_bgra_base.add(c * 48 + y).cast::<__m128i>());
                }
                transpose4x4_u32_ssse3(&mut r);
                let lim = (bh - y).min(4);
                for (k, &row_v) in r.iter().take(lim).enumerate() {
                    _mm_storeu_si128(
                        dst_base.add((y + k) * stride_px + xb).cast::<__m128i>(),
                        row_v,
                    );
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

impl BandRepRowKernel for Kernel {
    #[inline(always)]
    unsafe fn scan_sel_s8_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> SelS8RowCounts {
        // SAFETY: `self` witnesses `ssse3` support; caller guarantees `r0`/`r1` valid for `tw >= 2`.
        unsafe { scan_sel_s8_row_pair_impl(r0, r1, tw) }
    }

    #[inline(always)]
    unsafe fn rows_eq_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
        // SAFETY: `self` witnesses `ssse3` support; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { rows_eq_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_first_diff_x_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: `self` witnesses `ssse3` support; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { row_first_diff_x_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    unsafe fn row_last_diff_end_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16 {
        // SAFETY: `self` witnesses `ssse3` support; caller guarantees `a`/`b` valid for `tw` reads.
        unsafe { row_last_diff_end_rgb_impl(a, b, tw) }
    }

    #[inline(always)]
    fn build_side_rep_words<const IS_LEFT: bool>(
        self,
        bounds: &[u16; TILE_H],
        bh: usize,
        sx: u16,
    ) -> [u64; 4] {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { build_side_rep_words_impl::<IS_LEFT>(bounds, bh, sx) }
    }

    #[inline(always)]
    fn bgra_to_subgreen_bgr3_subbg(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        sub_sg: [u8; 3],
    ) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { bgra_to_subgreen_bgr3_impl::<false, true>(src, dst_bgr, &mut [], sub_sg) };
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `ssse3` support; caller upholds alignment.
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
        // SAFETY: `self` witnesses `ssse3` support; caller upholds all preconditions.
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
        // SAFETY: `self` witnesses `ssse3` support; caller upholds all preconditions.
        unsafe {
            decode_sc_band_subtmpl_impl::<SUB_BG>(
                src, mask_in, dst_base, stride_px, tw, bh, pad_h, tmpl_row, solid_rgb,
            )
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn blend_sse2(a: __m128i, b: __m128i, mask: __m128i) -> __m128i {
    _mm_or_si128(_mm_andnot_si128(mask, a), _mm_and_si128(mask, b))
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn mullo_epi32_sse2(a: __m128i, b: __m128i) -> __m128i {
    let even = _mm_mul_epu32(a, b);
    let odd = _mm_mul_epu32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b));
    let lo = _mm_shuffle_epi32::<0x08>(even);
    let hi = _mm_shuffle_epi32::<0x08>(odd);
    _mm_unpacklo_epi32(lo, hi)
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn transpose_4x4_u32_ssse3(r: &mut [__m128i; 4]) {
    let t0 = _mm_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm_unpackhi_epi32(r[2], r[3]);
    r[0] = _mm_unpacklo_epi64(t0, t2);
    r[1] = _mm_unpackhi_epi64(t0, t2);
    r[2] = _mm_unpacklo_epi64(t1, t3);
    r[3] = _mm_unpackhi_epi64(t1, t3);
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn ctx8_8x16_ssse3(gs: __m128i) -> __m128i {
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
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn strip_rans_bgra_to_planes_ssse3(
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
    let shuf_b = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let shuf_g = _mm_setr_epi8(1, 5, 9, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let shuf_r = _mm_setr_epi8(2, 6, 10, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let p0 = planes[0].as_mut_ptr();
    let p1 = planes[1].as_mut_ptr();
    let p2 = planes[2].as_mut_ptr();
    for dy in 0..bh {
        let row_base = dy * tw * BANDS;
        for bx in (0..tw).step_by(4) {
            let mut lo = [_mm_setzero_si128(); 4];
            let mut hi = [_mm_setzero_si128(); 4];
            for b in 0..4 {
                let row_lo = img.sub_row(y0 + b * bh + dy, x0 + bx, 4);
                let row_hi = img.sub_row(y0 + (b + 4) * bh + dy, x0 + bx, 4);
                // SAFETY: Each `sub_row` has length `4` `Vec4u8` (`16` bytes).
                unsafe {
                    lo[b] = _mm_loadu_si128(row_lo.ptr().cast());
                    hi[b] = _mm_loadu_si128(row_hi.ptr().cast());
                }
            }
            transpose_4x4_u32_ssse3(&mut lo);
            transpose_4x4_u32_ssse3(&mut hi);
            for k in 0..4 {
                let g8 = _mm_unpacklo_epi32(
                    _mm_shuffle_epi8(lo[k], shuf_g),
                    _mm_shuffle_epi8(hi[k], shuf_g),
                );
                let b8 = _mm_unpacklo_epi32(
                    _mm_shuffle_epi8(lo[k], shuf_b),
                    _mm_shuffle_epi8(hi[k], shuf_b),
                );
                let r8 = _mm_unpacklo_epi32(
                    _mm_shuffle_epi8(lo[k], shuf_r),
                    _mm_shuffle_epi8(hi[k], shuf_r),
                );
                let vb = _mm_sub_epi8(b8, g8);
                let vr = _mm_sub_epi8(r8, g8);
                let dst = row_base + (bx + k) * BANDS;
                // SAFETY: `dy < bh <= MAX_BH` and `bx + k < tw <= MAX_PW`, so `dst + 8 <= MAX_PLANE_BYTES`.
                unsafe {
                    _mm_storel_epi64(p0.add(dst).cast(), g8);
                    _mm_storel_epi64(p1.add(dst).cast(), vb);
                    _mm_storel_epi64(p2.add(dst).cast(), vr);
                }
            }
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn compute_row_north_ctx8_ssse3(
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
    let zero = _mm_setzero_si128();
    let out_ptr = ctx_out.as_mut_ptr();
    if dy == 0 {
        if c == 0 {
            let v3 = _mm_set1_epi8(3);
            for off in (0..row_len).step_by(16) {
                // SAFETY: `row_len = pw * 8` is a multiple of 16 and `off + 16 <= ctx_out.len()`.
                unsafe { _mm_storeu_si128(out_ptr.add(off).cast(), v3) };
            }
            return;
        }
        let aeg_ptr = aeg_plane.as_ptr();
        for x in 0..pw {
            // SAFETY: `x < pw <= MAX_PW`, so `x * 8 + 8 <= MAX_PLANE_BYTES` and `ctx_out.len()`.
            unsafe {
                let eg = _mm_unpacklo_epi8(_mm_loadl_epi64(aeg_ptr.add(x * BANDS).cast()), zero);
                let cx = ctx8_8x16_ssse3(eg);
                _mm_storel_epi64(out_ptr.add(x * BANDS).cast(), _mm_packus_epi16(cx, cx));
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
            let n8 = _mm_loadl_epi64(ch_prev.add(x * BANDS).cast());
            let nw8 = _mm_loadl_epi64(ch_prev.add(xm * BANDS).cast());
            let ne8 = _mm_loadl_epi64(ch_prev.add(xp * BANDS).cast());
            let (vn, vnw, vne) = if c == 0 {
                (
                    _mm_unpacklo_epi8(n8, zero),
                    _mm_unpacklo_epi8(nw8, zero),
                    _mm_unpacklo_epi8(ne8, zero),
                )
            } else {
                (
                    _mm_srai_epi16::<8>(_mm_unpacklo_epi8(zero, n8)),
                    _mm_srai_epi16::<8>(_mm_unpacklo_epi8(zero, nw8)),
                    _mm_srai_epi16::<8>(_mm_unpacklo_epi8(zero, ne8)),
                )
            };
            let en = _mm_unpacklo_epi8(_mm_loadl_epi64(ae_prev.add(x * BANDS).cast()), zero);
            let enw = _mm_unpacklo_epi8(_mm_loadl_epi64(ae_prev.add(xm * BANDS).cast()), zero);
            let ene = _mm_unpacklo_epi8(_mm_loadl_epi64(ae_prev.add(xp * BANDS).cast()), zero);
            let mut g = _mm_add_epi16(
                _mm_add_epi16(
                    _mm_abs_epi16(_mm_sub_epi16(vn, vnw)),
                    _mm_abs_epi16(_mm_sub_epi16(vne, vn)),
                ),
                _mm_add_epi16(en, _mm_srli_epi16::<1>(_mm_add_epi16(enw, ene))),
            );
            if c > 0 {
                let eg = _mm_unpacklo_epi8(_mm_loadl_epi64(aeg_cur.add(x * BANDS).cast()), zero);
                g = _mm_add_epi16(g, _mm_slli_epi16::<1>(eg));
            }
            let cx = ctx8_8x16_ssse3(_mm_srli_epi16::<1>(g));
            _mm_storel_epi64(out_ptr.add(x * BANDS).cast(), _mm_packus_epi16(cx, cx));
        }
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn strip_rans_forward_med_and_ctx_ssse3(
    bh: usize,
    pw: usize,
    sc: &mut StripRansEncScratch,
) -> [usize; 3] {
    assert!(bh <= MAX_BH && pw >= 4 && pw.is_multiple_of(4) && pw <= MAX_PW);
    let row_len = pw * BANDS;
    let zero = _mm_setzero_si128();
    let v_31_8 = _mm_set1_epi8(ESC_SYM as i8);
    let mut esc_lens = [0usize; 3];

    for (c, esc_len) in esc_lens.iter_mut().enumerate() {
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
                    let raw_cur = _mm_loadl_epi64(ch_ptr.add(off).cast());
                    let vcur = if c == 0 {
                        _mm_unpacklo_epi8(raw_cur, zero)
                    } else {
                        _mm_srai_epi16::<8>(_mm_unpacklo_epi8(zero, raw_cur))
                    };
                    let vn = if dy > 0 {
                        let raw_n = _mm_loadl_epi64(ch_ptr.add(row_prv + x * BANDS).cast());
                        if c == 0 {
                            _mm_unpacklo_epi8(raw_n, zero)
                        } else {
                            _mm_srai_epi16::<8>(_mm_unpacklo_epi8(zero, raw_n))
                        }
                    } else {
                        zero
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
                    _mm_storel_epi64(sym_ptr.add(off).cast(), sym8);
                    let emask8 = (_mm_movemask_epi8(_mm_cmpeq_epi8(sym8, v_31_8)) & 0xFF) as usize;
                    if emask8 != 0 {
                        _mm_storel_epi64(
                            esc_ptr.add(epos).cast(),
                            _mm_shuffle_epi8(
                                u8v,
                                _mm_loadl_epi64(TABLES.enc_esc_shuf8[emask8].as_ptr().cast()),
                            ),
                        );
                        epos += usize::from(TABLES.popcnt[emask8]);
                    }
                    _mm_storel_epi64(ae_ptr.add(off).cast(), _mm_packus_epi16(vabs, vabs));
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
            compute_row_north_ctx8_ssse3(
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
/// Caller must ensure the CPU supports `ssse3` and `cp` and `sp` are valid for 4 readable bytes (`ctx < 8`, `sym < 32`), `enc_rcp` and `enc_fs` each point to 256 initialized `u32`s, and `*rp_ptr` has at least 4 writable `u16` elements preceding it.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn rans4_enc_step_ssse3(
    v_st: &mut __m128i,
    rp_ptr: &mut *mut u16,
    enc_rcp: *const u32,
    enc_fs: *const u32,
    cp: *const u8,
    sp: *const u8,
) {
    let shuf_lo16 = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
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
        let v_rcp = _mm_loadu_si128(r_arr.as_ptr().cast());
        let v_fs = _mm_loadu_si128(fs_arr.as_ptr().cast());
        let v_freq = _mm_and_si128(v_fs, _mm_set1_epi32(0x3FF));
        let v_start = _mm_and_si128(_mm_srli_epi32::<10>(v_fs), _mm_set1_epi32(0x1FF));

        let mut v_x = *v_st;
        let v_xmax = _mm_slli_epi32::<22>(v_freq);
        let v_need = _mm_cmpgt_epi32(v_x, _mm_sub_epi32(v_xmax, _mm_set1_epi32(1)));
        let rmask = _mm_movemask_ps(_mm_castsi128_ps(v_need)) as usize;
        let lo16 = _mm_shuffle_epi8(v_x, shuf_lo16);
        let shuf = _mm_load_si128(TABLES.enc_shuf_u16_4[rmask].as_ptr().cast());
        _mm_storel_epi64((*rp_ptr).sub(4).cast(), _mm_shuffle_epi8(lo16, shuf));
        *rp_ptr = (*rp_ptr).sub(usize::from(TABLES.popcnt[rmask]));
        v_x = blend_sse2(v_x, _mm_srli_epi32::<16>(v_x), v_need);

        let prod_even = _mm_mul_epu32(v_x, v_rcp);
        let prod_odd = _mm_mul_epu32(_mm_srli_epi64::<32>(v_x), _mm_srli_epi64::<32>(v_rcp));
        let q_lo = _mm_shuffle_epi32::<0x0D>(prod_even);
        let q_hi = _mm_shuffle_epi32::<0x0D>(prod_odd);
        let q_top = _mm_unpacklo_epi32(q_lo, q_hi);
        let mut q_arr = [0u32; 4];
        let mut x_arr = [0u32; 4];
        _mm_storeu_si128(q_arr.as_mut_ptr().cast(), q_top);
        _mm_storeu_si128(x_arr.as_mut_ptr().cast(), v_x);
        for b in 0..4 {
            let freq = fs_arr[b] & 0x3FF;
            let sh = fs_arr[b] >> 19;
            q_arr[b] = if freq == 1 { x_arr[b] } else { q_arr[b] >> sh };
        }
        let v_q = _mm_loadu_si128(q_arr.as_ptr().cast());
        let v_rem = _mm_sub_epi32(v_x, mullo_epi32_sse2(v_q, v_freq));
        *v_st = _mm_add_epi32(
            _mm_slli_epi32::<{ PROB_BITS as i32 }>(v_q),
            _mm_add_epi32(v_start, v_rem),
        );
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn strip_rans_encode_32way_ssse3(
    n_steps: usize,
    sc: &mut StripRansEncScratch,
) -> ([u32; N_LANES], [usize; N_GROUPS]) {
    assert!(n_steps <= MAX_PLANE_BYTES / N_LANES);
    let mut st = [[_mm_set1_epi32(RANS_L as i32); 2]; N_GROUPS];
    // SAFETY: `n_steps <= 2048` leaves `>= 16` `u16` words of headroom at the
    // start of each `sc.rans_tmp[g]`, so `rp.sub(4)` stays in-bounds.
    unsafe {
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
                    // Emit high half (lanes 4..8) before low half (lanes 0..4)
                    // so forward decode reads ascending lane order `0..8`.
                    rans4_enc_step_ssse3(
                        &mut st[g][1],
                        &mut rps[g],
                        rcp,
                        fs,
                        cp.add(g_off + 4),
                        sp.add(g_off + 4),
                    );
                    rans4_enc_step_ssse3(
                        &mut st[g][0],
                        &mut rps[g],
                        rcp,
                        fs,
                        cp.add(g_off),
                        sp.add(g_off),
                    );
                }
            }
        }
        let mut states = [0u32; N_LANES];
        let mut counts = [0usize; N_GROUPS];
        for g in 0..N_GROUPS {
            _mm_storeu_si128(states.as_mut_ptr().add(g * BANDS).cast(), st[g][0]);
            _mm_storeu_si128(states.as_mut_ptr().add(g * BANDS + 4).cast(), st[g][1]);
            counts[g] = ends[g].offset_from(rps[g]) as usize;
        }
        (states, counts)
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3`.
#[cold]
#[target_feature(enable = "ssse3")]
#[inline(never)]
fn rans4_dec_refill_tail_ssse3(
    st: __m128i,
    v_need: __m128i,
    rmask: usize,
    stream: &[u8],
    pos: &mut usize,
) -> Result<__m128i> {
    let need_bytes = usize::from(TABLES.popcnt[rmask]) * 2;
    let rem = stream.len().saturating_sub(*pos);
    if need_bytes > rem {
        bail!("Truncated StripRans rANS group stream.");
    }
    let mut tmp = [0u8; 8];
    tmp[..need_bytes].copy_from_slice(&stream[*pos..*pos + need_bytes]);
    *pos += need_bytes;
    // SAFETY: `tmp` has 8 bytes and `TABLES.dec_shuf_u32_4[rmask]` is 16-byte aligned.
    unsafe {
        let raw8 = _mm_loadl_epi64(tmp.as_ptr().cast());
        let shuf = _mm_load_si128(TABLES.dec_shuf_u32_4[rmask].as_ptr().cast());
        let vals32 = _mm_shuffle_epi8(raw8, shuf);
        Ok(blend_sse2(
            st,
            _mm_or_si128(_mm_slli_epi32::<16>(st), vals32),
            v_need,
        ))
    }
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and `ctx4` is valid for 4 readable bytes each in `0..8`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn rans4_dec_step_ssse3(
    v_st: &mut __m128i,
    stream: &[u8],
    pos: &mut usize,
    clut: &[u32; N_CTX * PROB_SCALE],
    ctx4: *const u8,
    v_prob_mask: __m128i,
    v_freq_mask: __m128i,
    v_rans_l: __m128i,
) -> Result<[u8; 4]> {
    let mut st_arr = [0u32; 4];
    let mut en = [0u32; 4];
    // SAFETY: Caller guarantees `ctx4` is valid for 4 bytes in `0..8`.
    unsafe {
        _mm_storeu_si128(st_arr.as_mut_ptr().cast(), *v_st);
        let clut_ptr = clut.as_ptr();
        for b in 0..4 {
            let idx = (usize::from(*ctx4.add(b)) << PROB_BITS) | ((st_arr[b] & PROB_MASK) as usize);
            en[b] = *clut_ptr.add(idx);
        }
        let v_ent = _mm_loadu_si128(en.as_ptr().cast());
        let v_freq = _mm_and_si128(v_ent, v_freq_mask);
        let v_bias = _mm_and_si128(_mm_srli_epi32::<10>(v_ent), v_prob_mask);
        let mut st = _mm_add_epi32(
            mullo_epi32_sse2(_mm_srli_epi32::<{ PROB_BITS as i32 }>(*v_st), v_freq),
            v_bias,
        );
        let v_need = _mm_cmpgt_epi32(v_rans_l, st);
        let rmask = _mm_movemask_ps(_mm_castsi128_ps(v_need)) as usize;
        if *pos + 8 <= stream.len() {
            let raw8 = _mm_loadl_epi64(stream.as_ptr().add(*pos).cast());
            let shuf = _mm_load_si128(TABLES.dec_shuf_u32_4[rmask].as_ptr().cast());
            let vals32 = _mm_shuffle_epi8(raw8, shuf);
            st = blend_sse2(st, _mm_or_si128(_mm_slli_epi32::<16>(st), vals32), v_need);
            *pos += usize::from(TABLES.popcnt[rmask]) * 2;
        } else {
            st = rans4_dec_refill_tail_ssse3(st, v_need, rmask, stream, pos).location(loc!())?;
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
/// Caller must ensure the CPU supports `ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
fn strip_rans_decode_channels_ssse3(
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
    let v_prob_mask = _mm_set1_epi32(PROB_MASK as i32);
    let v_freq_mask = _mm_set1_epi32(0x3FF);
    let v_rans_l = _mm_set1_epi32(RANS_L as i32);
    let v_31_8 = _mm_set1_epi8(ESC_SYM as i8);
    let v_one = _mm_set1_epi16(1);
    let v_zero = _mm_setzero_si128();
    let v_mask_ff = _mm_set1_epi16(0xFF);

    let mut st = [[v_zero; 2]; N_GROUPS];
    // SAFETY: `init_states` has 32 `u32` elements.
    unsafe {
        let p = init_states.as_ptr();
        for (g, slot) in st.iter_mut().enumerate() {
            slot[0] = _mm_loadu_si128(p.add(g * BANDS).cast());
            slot[1] = _mm_loadu_si128(p.add(g * BANDS + 4).cast());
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
            compute_row_north_ctx8_ssse3(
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
                        let s_lo = rans4_dec_step_ssse3(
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
                        let s_hi = rans4_dec_step_ssse3(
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
                    let v0 = _mm_loadu_si128(syms32.as_ptr().cast());
                    let v1 = _mm_loadu_si128(syms32.as_ptr().add(16).cast());
                    let cmp0 = _mm_cmpeq_epi8(v0, v_31_8);
                    let cmp1 = _mm_cmpeq_epi8(v1, v_31_8);
                    let em0 = _mm_movemask_epi8(cmp0) as u32;
                    let em1 = _mm_movemask_epi8(cmp1) as u32;
                    let em32 = em0 | (em1 << 16);
                    let dst = rup.add(base);
                    if em32 == 0 {
                        _mm_storeu_si128(dst.cast(), v0);
                        _mm_storeu_si128(dst.add(16).cast(), v1);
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
                        _mm_storeu_si128(
                            dst.cast(),
                            blend_sse2(v0, _mm_unpacklo_epi64(e0, e1), cmp0),
                        );
                        _mm_storeu_si128(
                            dst.add(16).cast(),
                            blend_sse2(v1, _mm_unpacklo_epi64(e2, e3), cmp1),
                        );
                    } else {
                        _mm_storeu_si128(dst.cast(), v0);
                        _mm_storeu_si128(dst.add(16).cast(), v1);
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
                    let vu = _mm_unpacklo_epi8(_mm_loadl_epi64(rup.add(x * BANDS).cast()), v_zero);
                    let vres = _mm_xor_si128(
                        _mm_srli_epi16::<1>(vu),
                        _mm_sub_epi16(v_zero, _mm_and_si128(vu, v_one)),
                    );
                    let vn = if dy > 0 {
                        let raw_n = _mm_loadl_epi64(ch_mut.add(row_prv + x * BANDS).cast());
                        if c == 0 {
                            _mm_unpacklo_epi8(raw_n, v_zero)
                        } else {
                            _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v_zero, raw_n))
                        }
                    } else {
                        v_zero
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
                    let vsum = _mm_add_epi16(vpred, vres);
                    let vcur = if c == 0 {
                        _mm_and_si128(vsum, v_mask_ff)
                    } else {
                        _mm_srai_epi16::<8>(_mm_slli_epi16::<8>(vsum))
                    };
                    let vabs = _mm_abs_epi16(vres);
                    let c8 = if c == 0 {
                        _mm_packus_epi16(vcur, vcur)
                    } else {
                        _mm_packs_epi16(vcur, vcur)
                    };
                    let a8 = _mm_packus_epi16(vabs, vabs);
                    _mm_storel_epi64(ch_mut.add(off).cast(), c8);
                    _mm_storel_epi64(ae_mut.add(off).cast(), a8);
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
            _mm_storeu_si128(p.add(g * BANDS).cast(), slot[0]);
            _mm_storeu_si128(p.add(g * BANDS + 4).cast(), slot[1]);
        }
    }
    verify_decode_eos(gpos, group_streams, esc_pos, esc_stream, flat_st)
}

/// # Safety
/// Caller must ensure the CPU supports `ssse3` and when `STREAM` is `true`, every row of `dst` is 16-byte aligned and the caller issues `_mm_sfence` before any subsequent read of `dst`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn strip_rans_planes_to_bgra_ssse3<const STREAM: bool>(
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
    let v_a = _mm_set1_epi8(const_alpha as i8);
    let p0 = planes[0].as_ptr();
    let p1 = planes[1].as_ptr();
    let p2 = planes[2].as_ptr();
    for dy in 0..bh {
        let row_base = dy * tw * BANDS;
        for bx in (0..tw).step_by(4) {
            let mut lo = [_mm_setzero_si128(); 4];
            let mut hi = [_mm_setzero_si128(); 4];
            for k in 0..4 {
                let src = row_base + (bx + k) * BANDS;
                // SAFETY: `src + 8 <= bh * tw * 8 <= MAX_PLANE_BYTES`.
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
                lo[k] = _mm_unpacklo_epi16(bg, ra);
                hi[k] = _mm_unpackhi_epi16(bg, ra);
            }
            transpose_4x4_u32_ssse3(&mut lo);
            transpose_4x4_u32_ssse3(&mut hi);
            for b in 0..4 {
                let ptr_lo = dst.row_mut(b * bh + dy).as_mut_ptr();
                let ptr_hi = dst.row_mut((b + 4) * bh + dy).as_mut_ptr();
                // SAFETY: `bx + 4 <= tw`, and when `STREAM` is `true`, caller
                // guarantees every row pointer is 16-byte aligned and `bx * 4`
                // is a multiple of 16 bytes.
                unsafe {
                    if STREAM {
                        _mm_stream_si128(ptr_lo.add(bx).cast(), lo[b]);
                        _mm_stream_si128(ptr_hi.add(bx).cast(), hi[b]);
                    } else {
                        _mm_storeu_si128(ptr_lo.add(bx).cast(), lo[b]);
                        _mm_storeu_si128(ptr_hi.add(bx).cast(), hi[b]);
                    }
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
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { strip_rans_bgra_to_planes_ssse3(img, x0, y0, tw, th, planes) };
    }

    #[inline(always)]
    fn strip_rans_forward_med_and_ctx(
        self,
        bh: usize,
        pw: usize,
        sc: &mut StripRansEncScratch,
    ) -> [usize; 3] {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { strip_rans_forward_med_and_ctx_ssse3(bh, pw, sc) }
    }

    #[inline(always)]
    fn strip_rans_encode_32way(
        self,
        n_steps: usize,
        sc: &mut StripRansEncScratch,
    ) -> ([u32; N_LANES], [usize; N_GROUPS]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { strip_rans_encode_32way_ssse3(n_steps, sc) }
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
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe {
            strip_rans_decode_channels_ssse3(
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
        // SAFETY: `self` witnesses `ssse3` support; caller upholds `STREAM` alignment.
        unsafe { strip_rans_planes_to_bgra_ssse3::<STREAM>(planes, const_alpha, dst) };
    }
}

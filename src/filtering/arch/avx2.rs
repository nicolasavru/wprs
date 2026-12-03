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

//! AVX2 (`256-bit`) x86_64 SIMD row kernels for direct 3-byte `SubGreen(BGR)`
//! AoS filtering, tile unfiltering, and shadow diffing.
//!
//! Compiled unless static AVX-512 (`avx512bw + avx512vl + avx512vbmi`) is
//! enabled; uses 256-bit AVX2 + parallel two-128b-lane (24-byte) 3-byte prefix
//! sum + fused `Up+SubGreen->BGRA` + 32-byte `_mm256_stream_si256` stores.

use std::arch::x86_64::__m128i;
use std::arch::x86_64::__m256i;
use std::arch::x86_64::_mm_abs_epi8;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_add_epi32;
use std::arch::x86_64::_mm_add_epi64;
use std::arch::x86_64::_mm_alignr_epi8;
use std::arch::x86_64::_mm_blend_epi32;
use std::arch::x86_64::_mm_cvtsi32_si128;
use std::arch::x86_64::_mm_cvtsi128_si32;
use std::arch::x86_64::_mm_cvtsi128_si64;
use std::arch::x86_64::_mm_extract_epi64;
use std::arch::x86_64::_mm_loadl_epi64;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_or_si128;
use std::arch::x86_64::_mm_sad_epu8;
use std::arch::x86_64::_mm_set_epi8;
use std::arch::x86_64::_mm_set1_epi8;
use std::arch::x86_64::_mm_setr_epi8;
use std::arch::x86_64::_mm_setzero_si128;
use std::arch::x86_64::_mm_sfence;
use std::arch::x86_64::_mm_shuffle_epi8;
use std::arch::x86_64::_mm_slli_si128;
use std::arch::x86_64::_mm_srli_si128;
use std::arch::x86_64::_mm_storel_epi64;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_stream_si128;
use std::arch::x86_64::_mm_sub_epi8;
use std::arch::x86_64::_mm_unpacklo_epi32;
use std::arch::x86_64::_mm_unpacklo_epi64;
use std::arch::x86_64::_mm_xor_si128;
use std::arch::x86_64::_mm256_abs_epi8;
use std::arch::x86_64::_mm256_add_epi8;
use std::arch::x86_64::_mm256_add_epi64;
use std::arch::x86_64::_mm256_alignr_epi8;
use std::arch::x86_64::_mm256_and_si256;
use std::arch::x86_64::_mm256_andnot_si256;
use std::arch::x86_64::_mm256_blendv_ps;
use std::arch::x86_64::_mm256_broadcastd_epi32;
use std::arch::x86_64::_mm256_broadcastsi128_si256;
use std::arch::x86_64::_mm256_castps_si256;
use std::arch::x86_64::_mm256_castsi256_ps;
use std::arch::x86_64::_mm256_castsi256_si128;
use std::arch::x86_64::_mm256_cmpeq_epi8;
use std::arch::x86_64::_mm256_cmpeq_epi32;
use std::arch::x86_64::_mm256_cvtepu8_epi32;
use std::arch::x86_64::_mm256_extracti128_si256;
use std::arch::x86_64::_mm256_loadu_si256;
use std::arch::x86_64::_mm256_madd_epi16;
use std::arch::x86_64::_mm256_maddubs_epi16;
use std::arch::x86_64::_mm256_max_epu8;
use std::arch::x86_64::_mm256_min_epu8;
use std::arch::x86_64::_mm256_movemask_epi8;
use std::arch::x86_64::_mm256_movemask_ps;
use std::arch::x86_64::_mm256_mul_epu32;
use std::arch::x86_64::_mm256_or_si256;
use std::arch::x86_64::_mm256_packus_epi16;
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
use std::arch::x86_64::_mm256_setzero_si256;
use std::arch::x86_64::_mm256_shuffle_epi8;
use std::arch::x86_64::_mm256_slli_epi16;
use std::arch::x86_64::_mm256_slli_epi32;
use std::arch::x86_64::_mm256_slli_si256;
use std::arch::x86_64::_mm256_sllv_epi32;
use std::arch::x86_64::_mm256_srli_epi16;
use std::arch::x86_64::_mm256_srli_epi64;
use std::arch::x86_64::_mm256_srlv_epi32;
use std::arch::x86_64::_mm256_storeu_si256;
use std::arch::x86_64::_mm256_stream_si256;
use std::arch::x86_64::_mm256_sub_epi8;
use std::arch::x86_64::_mm256_sub_epi32;
use std::arch::x86_64::_mm256_subs_epu8;
use std::arch::x86_64::_mm256_testz_si256;
use std::arch::x86_64::_mm256_unpackhi_epi8;
use std::arch::x86_64::_mm256_unpackhi_epi16;
use std::arch::x86_64::_mm256_unpackhi_epi64;
use std::arch::x86_64::_mm256_unpacklo_epi8;
use std::arch::x86_64::_mm256_unpacklo_epi16;
use std::arch::x86_64::_mm256_unpacklo_epi64;
use std::arch::x86_64::_mm256_xor_si256;
use std::arch::x86_64::_mm256_zextsi128_si256;
use std::mem::MaybeUninit;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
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
use crate::filtering::palette::validate_palette_indices_scalar;
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::QuadBbox;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
use crate::serialization::framing::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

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

#[target_feature(enable = "avx2")]
#[inline]
fn hsum4_epi64(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> [u64; 4] {
    let (s0, s1) = hsum2_epi64(a0, a1);
    let (s2, s3) = hsum2_epi64(a2, a3);
    [s0, s1, s2, s3]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bgra_to_subgreen_bgr3_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    dst_bgr: &mut [u8],
    dst_alpha: &mut [u8],
) {
    let tw = src.len();
    debug_assert_eq!(dst_bgr.len(), tw * 3);
    debug_assert!(!HAS_ALPHA || dst_alpha.len() == tw);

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

    // SAFETY: Caller guarantees AVX2; `di + 28 <= dst_bgr.len()` for `x < lim`,
    // `di + 24 <= dst_bgr.len()` for `x < full8`, `di + 12 <= dst_bgr.len()`
    // for `full8 < full4`, `di + 3 <= dst_bgr.len()` in the `tw & 3` tail,
    // and `dst_alpha.len() == tw` when `HAS_ALPHA`.
    unsafe {
        let shuf_g = _mm256_set_epi8(
            -1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1, -1, 13, -1, 13, -1, 9, -1, 9,
            -1, 5, -1, 5, -1, 1, -1, 1,
        );
        let pack12 = _mm256_set_epi8(
            -1, -1, -1, -1, 14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0, -1, -1, -1, -1, 14, 13, 12, 10,
            9, 8, 6, 5, 4, 2, 1, 0,
        );
        let shuf_a = _mm256_set_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15, 11, 7, 3, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, 15, 11, 7, 3,
        );
        let dst_p = dst_bgr.as_mut_ptr();
        let alpha_p = dst_alpha.as_mut_ptr();

        while x < lim {
            let v = _mm256_loadu_si256(src.ptr().add(x).cast::<__m256i>());
            let g = _mm256_shuffle_epi8(v, shuf_g);
            let sg = _mm256_sub_epi8(v, g);
            let pk = _mm256_shuffle_epi8(sg, pack12);
            _mm_storeu_si128(dst_p.add(di).cast::<__m128i>(), _mm256_castsi256_si128(pk));
            _mm_storeu_si128(
                dst_p.add(di + 12).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(pk),
            );
            if HAS_ALPHA {
                let a_pk = _mm256_shuffle_epi8(v, shuf_a);
                let a8 = _mm_unpacklo_epi32(
                    _mm256_castsi256_si128(a_pk),
                    _mm256_extracti128_si256::<1>(a_pk),
                );
                _mm_storel_epi64(alpha_p.add(x).cast::<__m128i>(), a8);
            }
            x += 8;
            di += 24;
        }
        if x < full8 {
            let v = _mm256_loadu_si256(src.ptr().add(x).cast::<__m256i>());
            let g = _mm256_shuffle_epi8(v, shuf_g);
            let sg = _mm256_sub_epi8(v, g);
            let pk = _mm256_shuffle_epi8(sg, pack12);
            let lo = _mm256_castsi256_si128(pk);
            let hi = _mm256_extracti128_si256::<1>(pk);
            let b0_15 = _mm_or_si128(lo, _mm_slli_si128::<12>(hi));
            let b16_23 = _mm_srli_si128::<4>(hi);
            _mm_storeu_si128(dst_p.add(di).cast::<__m128i>(), b0_15);
            _mm_storel_epi64(dst_p.add(di + 16).cast::<__m128i>(), b16_23);
            if HAS_ALPHA {
                let a_pk = _mm256_shuffle_epi8(v, shuf_a);
                let a8 = _mm_unpacklo_epi32(
                    _mm256_castsi256_si128(a_pk),
                    _mm256_extracti128_si256::<1>(a_pk),
                );
                _mm_storel_epi64(alpha_p.add(x).cast::<__m128i>(), a8);
            }
            x += 8;
            di += 24;
        }
        if full8 < full4 {
            let v = _mm_loadu_si128(src.ptr().add(x).cast::<__m128i>());
            let g = _mm_shuffle_epi8(v, _mm256_castsi256_si128(shuf_g));
            let sg = _mm_sub_epi8(v, g);
            let pk = _mm_shuffle_epi8(sg, _mm256_castsi256_si128(pack12));
            _mm_storel_epi64(dst_p.add(di).cast::<__m128i>(), pk);
            let last4 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(pk)) as u32;
            dst_p
                .add(di + 8)
                .cast::<u32>()
                .write_unaligned(last4.to_le());
            if HAS_ALPHA {
                let a4 =
                    _mm_cvtsi128_si32(_mm_shuffle_epi8(v, _mm256_castsi256_si128(shuf_a))) as u32;
                alpha_p.add(x).cast::<u32>().write_unaligned(a4.to_le());
            }
            x += 4;
            di += 12;
        }
        for _ in 0..(tw & 3) {
            let px = src.ptr().add(x).read();
            let out = dst_p.add(di);
            out.write(px.0.wrapping_sub(px.1));
            out.add(1).write(px.1);
            out.add(2).write(px.2.wrapping_sub(px.1));
            if HAS_ALPHA {
                alpha_p.add(x).write(px.3);
            }
            x += 1;
            di += 3;
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub3_forward_and_sads_impl(cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
    let len = cur.len();
    debug_assert_eq!(dst.len(), len);
    let lim32 = (len / 32) * 32;
    let mut i = 0usize;
    // SAFETY: Caller guarantees AVX2, `i + 32 <= len` in main loop,
    // `i + 16 <= len` in 16-byte tail, and `j < len` in scalar tail.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut acc_none = zero;
        let mut acc_sub = zero;
        let mut prev = zero;
        let cur_p = cur.as_ptr();
        let dst_p = dst.as_mut_ptr();
        while i < lim32 {
            let c = _mm256_loadu_si256(cur_p.add(i).cast::<__m256i>());
            let sub = _mm256_sub_epi8(
                c,
                _mm256_alignr_epi8::<13>(c, _mm256_permute2x128_si256::<0x21>(prev, c)),
            );
            prev = c;
            _mm256_storeu_si256(dst_p.add(i).cast::<__m256i>(), sub);
            acc_none = _mm256_add_epi64(acc_none, _mm256_sad_epu8(_mm256_abs_epi8(c), zero));
            acc_sub = _mm256_add_epi64(acc_sub, _mm256_sad_epu8(_mm256_abs_epi8(sub), zero));
            i += 32;
        }
        if i + 16 <= len {
            let z128 = _mm_setzero_si128();
            let c128 = _mm_loadu_si128(cur_p.add(i).cast::<__m128i>());
            let prev128 = _mm256_extracti128_si256::<1>(prev);
            let sub128 = _mm_sub_epi8(c128, _mm_alignr_epi8::<13>(c128, prev128));
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), sub128);
            acc_none = _mm256_add_epi64(
                acc_none,
                _mm256_zextsi128_si256(_mm_sad_epu8(_mm_abs_epi8(c128), z128)),
            );
            acc_sub = _mm256_add_epi64(
                acc_sub,
                _mm256_zextsi128_si256(_mm_sad_epu8(_mm_abs_epi8(sub128), z128)),
            );
            i += 16;
        }
        let (mut s_none, mut s_sub) = hsum2_epi64(acc_none, acc_sub);
        for j in i..len {
            let c = *cur_p.add(j);
            let p = if j >= 3 { *cur_p.add(j - 3) } else { 0 };
            let sub = c.wrapping_sub(p);
            *dst_p.add(j) = sub;
            s_none += u64::from((c as i8).unsigned_abs());
            s_sub += u64::from((sub as i8).unsigned_abs());
        }
        (s_none, s_sub)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_up_forward_and_sads_all4_impl(
    cur: &[u8],
    prev: &[u8],
    dst_up: &mut [u8],
) -> [u64; 4] {
    let len = cur.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst_up.len(), len);
    let lim32 = (len / 32) * 32;
    let mut i = 0usize;
    // SAFETY: Caller guarantees AVX2, `i + 32 <= len` in main loop,
    // `i + 16 <= len` in 16-byte tail, and `j < len` in scalar tail.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        let mut prev_c = zero;
        let mut prev_up = zero;
        let cur_p = cur.as_ptr();
        let prev_p = prev.as_ptr();
        let dst_p = dst_up.as_mut_ptr();
        while i < lim32 {
            let c = _mm256_loadu_si256(cur_p.add(i).cast::<__m256i>());
            let u = _mm256_loadu_si256(prev_p.add(i).cast::<__m256i>());
            let up = _mm256_sub_epi8(c, u);
            _mm256_storeu_si256(dst_p.add(i).cast::<__m256i>(), up);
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

            acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(_mm256_abs_epi8(c), zero));
            acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(_mm256_abs_epi8(sub), zero));
            acc2 = _mm256_add_epi64(acc2, _mm256_sad_epu8(_mm256_abs_epi8(up), zero));
            acc3 = _mm256_add_epi64(acc3, _mm256_sad_epu8(_mm256_abs_epi8(su), zero));
            i += 32;
        }
        if i + 16 <= len {
            let z128 = _mm_setzero_si128();
            let c128 = _mm_loadu_si128(cur_p.add(i).cast::<__m128i>());
            let u128 = _mm_loadu_si128(prev_p.add(i).cast::<__m128i>());
            let up128 = _mm_sub_epi8(c128, u128);
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), up128);
            let sub128 = _mm_sub_epi8(
                c128,
                _mm_alignr_epi8::<13>(c128, _mm256_extracti128_si256::<1>(prev_c)),
            );
            let su128 = _mm_sub_epi8(
                up128,
                _mm_alignr_epi8::<13>(up128, _mm256_extracti128_si256::<1>(prev_up)),
            );
            acc0 = _mm256_add_epi64(
                acc0,
                _mm256_zextsi128_si256(_mm_sad_epu8(_mm_abs_epi8(c128), z128)),
            );
            acc1 = _mm256_add_epi64(
                acc1,
                _mm256_zextsi128_si256(_mm_sad_epu8(_mm_abs_epi8(sub128), z128)),
            );
            acc2 = _mm256_add_epi64(
                acc2,
                _mm256_zextsi128_si256(_mm_sad_epu8(_mm_abs_epi8(up128), z128)),
            );
            acc3 = _mm256_add_epi64(
                acc3,
                _mm256_zextsi128_si256(_mm_sad_epu8(_mm_abs_epi8(su128), z128)),
            );
            i += 16;
        }
        let mut sums = hsum4_epi64(acc0, acc1, acc2, acc3);
        for j in i..len {
            let c = *cur_p.add(j);
            let up = c.wrapping_sub(*prev_p.add(j));
            *dst_p.add(j) = up;
            let (pc, pu) = if j >= 3 {
                let cp = *cur_p.add(j - 3);
                (cp, cp.wrapping_sub(*prev_p.add(j - 3)))
            } else {
                (0, 0)
            };
            let sub = c.wrapping_sub(pc);
            let su = up.wrapping_sub(pu);
            sums[0] += u64::from((c as i8).unsigned_abs());
            sums[1] += u64::from((sub as i8).unsigned_abs());
            sums[2] += u64::from((up as i8).unsigned_abs());
            sums[3] += u64::from((su as i8).unsigned_abs());
        }
        sums
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub3_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim32 = (len / 32) * 32;
    let mut i = 0usize;
    // SAFETY: Caller guarantees AVX2; `i + 32 <= len` in main loop,
    // `i - 3 >= 29` for `i >= 32`, `i + 16 <= len` in 16-byte tail, and
    // `j < len` in scalar tail.
    unsafe {
        let src_p = src.as_ptr();
        let dst_p = dst.as_mut_ptr();
        if lim32 >= 32 {
            let v0 = _mm256_loadu_si256(src_p.cast::<__m256i>());
            let prev_lane = _mm256_permute2x128_si256::<0x21>(_mm256_setzero_si256(), v0);
            let sh0 = _mm256_alignr_epi8::<13>(v0, prev_lane);
            _mm256_storeu_si256(dst_p.cast::<__m256i>(), _mm256_sub_epi8(v0, sh0));
            i = 32;
            while i < lim32 {
                let v = _mm256_loadu_si256(src_p.add(i).cast::<__m256i>());
                let sh = _mm256_loadu_si256(src_p.add(i - 3).cast::<__m256i>());
                _mm256_storeu_si256(dst_p.add(i).cast::<__m256i>(), _mm256_sub_epi8(v, sh));
                i += 32;
            }
        }
        if i + 16 <= len {
            let v = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let sh = if i >= 3 {
                _mm_loadu_si128(src_p.add(i - 3).cast::<__m128i>())
            } else {
                _mm_slli_si128::<3>(v)
            };
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), _mm_sub_epi8(v, sh));
            i += 16;
        }
        for j in i..len {
            let p = if j >= 3 { *src_p.add(j - 3) } else { 0 };
            *dst_p.add(j) = (*src_p.add(j)).wrapping_sub(p);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub3_forward_in_place_impl(buf: &mut [u8]) {
    let len = buf.len();
    let mut i = len;
    // SAFETY: Caller guarantees AVX2; backwards 32-byte and 16-byte steps
    // write `i..i + step` strictly above all subsequent reads `..i` with
    // `i >= 3`, and `0..32` stays in bounds when `i >= 32` (`i <= 34`).
    unsafe {
        let p = buf.as_mut_ptr();
        while i >= 35 {
            i -= 32;
            let v = _mm256_loadu_si256(p.add(i).cast::<__m256i>());
            let sh = _mm256_loadu_si256(p.add(i - 3).cast::<__m256i>());
            _mm256_storeu_si256(p.add(i).cast::<__m256i>(), _mm256_sub_epi8(v, sh));
        }
        if i >= 32 {
            // `i` is in `32..=34`; handle the `0..=2` bytes above `32` first.
            if i == 34 {
                *p.add(33) = (*p.add(33)).wrapping_sub(*p.add(30));
            }
            if i >= 33 {
                *p.add(32) = (*p.add(32)).wrapping_sub(*p.add(29));
            }
            let v0 = _mm256_loadu_si256(p.cast::<__m256i>());
            let prev_lane = _mm256_permute2x128_si256::<0x21>(_mm256_setzero_si256(), v0);
            let sh0 = _mm256_alignr_epi8::<13>(v0, prev_lane);
            _mm256_storeu_si256(p.cast::<__m256i>(), _mm256_sub_epi8(v0, sh0));
            return;
        }
        if i >= 19 {
            i -= 16;
            let v = _mm_loadu_si128(p.add(i).cast::<__m128i>());
            let sh = _mm_loadu_si128(p.add(i - 3).cast::<__m128i>());
            _mm_storeu_si128(p.add(i).cast::<__m128i>(), _mm_sub_epi8(v, sh));
        }
        for j in (3..i).rev() {
            *p.add(j) = (*p.add(j)).wrapping_sub(*p.add(j - 3));
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_12(p: *const u8) -> __m128i {
    // SAFETY: Caller guarantees AVX2 and `p` is readable for at least 12 bytes.
    unsafe {
        let lo8 = _mm_loadl_epi64(p.cast::<__m128i>());
        let hi4 = _mm_cvtsi32_si128(p.add(8).cast::<u32>().read_unaligned() as i32);
        _mm_unpacklo_epi64(lo8, hi4)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_12(p: *mut u8, v: __m128i) {
    // SAFETY: Caller guarantees AVX2 and `p` is writable for at least 12 bytes.
    unsafe {
        _mm_storel_epi64(p.cast::<__m128i>(), v);
        let hi4 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(v)) as u32;
        p.add(8).cast::<u32>().write_unaligned(hi4.to_le());
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_24_lanes(p: *const u8) -> (__m128i, __m128i) {
    // Non-overlapping 16 B + 8 B loads matching `store_24_exact` give
    // exact store-to-load forwarding across consecutive rows (no Zen 3
    // split-STLF replays) and never read past `p + 24`.
    // SAFETY: Caller guarantees AVX2 and `p` is readable for at least 24 bytes.
    unsafe {
        let b0_15 = _mm_loadu_si128(p.cast::<__m128i>());
        let b16_23 = _mm_loadl_epi64(p.add(16).cast::<__m128i>());
        (b0_15, _mm_alignr_epi8::<12>(b16_23, b0_15))
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_24_exact(p: *mut u8, lo: __m128i, hi: __m128i) {
    // Non-overlapping 16 B (`lo[0..12] || hi[0..4]`) + 8 B (`hi[4..12]`)
    // stores match `load_24_lanes` for exact store-to-load forwarding and
    // never write past `p + 24`.
    // SAFETY: Caller guarantees AVX2 and `p` is writable for at least 24 bytes.
    unsafe {
        let b0_15 = _mm_blend_epi32::<0x8>(lo, _mm_slli_si128::<12>(hi));
        let b16_23 = _mm_srli_si128::<4>(hi);
        _mm_storeu_si128(p.cast::<__m128i>(), b0_15);
        _mm_storel_epi64(p.add(16).cast::<__m128i>(), b16_23);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    // Four parallel 128-bit lanes (48 B = 16 px) compute independent
    // 4-pixel prefix sums with a single 1-cycle carry recurrence per 48 B
    // and zero cross-lane `vinserti128`/`vextracti128` latency, while
    // keeping overlapping 16 B loads/stores strictly in-bounds
    // (`i + 52 <= len`), matching `subgreen_bgr3_to_bgra`'s 16-px / 8-px
    // load geometry for clean Zen 3 store-to-load forwarding.
    let lim48 = if len >= 52 { ((len - 4) / 48) * 48 } else { 0 };
    // SAFETY: Caller guarantees AVX2; `i + 52 <= len` in main loop,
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
            let (mut p0, mut p1) = load_24_lanes(src_p.add(i));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            carry = _mm_add_epi8(carry, _mm_shuffle_epi8(_mm_add_epi8(p0, p1), shuf_last3));
            store_24_exact(dst_p.add(i), _mm_add_epi8(p0, c0), _mm_add_epi8(p1, c1));
            i += 24;
        }
        if i + 12 <= len {
            let mut v = load_12(src_p.add(i));
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, carry);
            carry = _mm_shuffle_epi8(v, shuf_last3);
            store_12(dst_p.add(i), v);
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 32) * 32;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= len`.
    unsafe {
        let mut i = 0usize;
        while i < lim {
            let d = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
            let u = _mm256_loadu_si256(prev.as_ptr().add(i).cast::<__m256i>());
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_add_epi8(d, u),
            );
            i += 32;
        }
    }
    for j in lim..len {
        dst[j] = src[j].wrapping_add(prev[j]);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    debug_assert!(len.is_multiple_of(3));
    let lim48 = if len >= 52 { ((len - 4) / 48) * 48 } else { 0 };
    // SAFETY: Caller guarantees AVX2; `i + 52 <= len` in main loop,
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
            let (mut p0, mut p1) = load_24_lanes(src_p.add(i));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<3>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<3>(p1));
            p0 = _mm_add_epi8(p0, _mm_slli_si128::<6>(p0));
            p1 = _mm_add_epi8(p1, _mm_slli_si128::<6>(p1));
            let b0 = _mm_shuffle_epi8(p0, shuf_last3);
            let c0 = carry;
            let c1 = _mm_add_epi8(carry, b0);
            carry = _mm_add_epi8(carry, _mm_shuffle_epi8(_mm_add_epi8(p0, p1), shuf_last3));
            let (u0, u1) = load_24_lanes(prev_p.add(i));
            store_24_exact(
                dst_p.add(i),
                _mm_add_epi8(_mm_add_epi8(p0, u0), c0),
                _mm_add_epi8(_mm_add_epi8(p1, u1), c1),
            );
            i += 24;
        }
        if i + 12 <= len {
            let mut v = load_12(src_p.add(i));
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, carry);
            carry = _mm_shuffle_epi8(v, shuf_last3);
            let u = load_12(prev_p.add(i));
            store_12(dst_p.add(i), _mm_add_epi8(v, u));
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_8px_bgr_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
    v: __m256i,
    unpack12: __m256i,
    unpack_g: __m256i,
    const_alpha_vec: __m256i,
    shuf_a256: __m256i,
    alpha_p: *const u8,
    dst_p: *mut MaybeUninit<Vec4u8>,
    x: usize,
) {
    // SAFETY: Caller guarantees AVX2, `x + 8 <= dst.len()`, `x + 8 <= alpha.len()`
    // when `!CONST_ALPHA`, and 32-byte alignment on `dst_p.add(x)` when `STREAM`.
    unsafe {
        let sg = _mm256_shuffle_epi8(v, unpack12);
        let g = _mm256_shuffle_epi8(v, unpack_g);
        let alpha_vec = if CONST_ALPHA {
            const_alpha_vec
        } else {
            let a256 = _mm256_set1_epi64x(alpha_p.add(x).cast::<i64>().read_unaligned());
            _mm256_shuffle_epi8(a256, shuf_a256)
        };
        let bgra = _mm256_or_si256(_mm256_add_epi8(sg, g), alpha_vec);
        let p = dst_p.add(x).cast::<__m256i>();
        if STREAM {
            _mm256_stream_si256(p, bgra);
        } else {
            _mm256_storeu_si256(p, bgra);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn subgreen_bgr3_to_bgra_impl<const STREAM: bool, const CONST_ALPHA: bool>(
    src_bgr: &[u8],
    alpha_row: &[u8],
    const_alpha: u8,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    debug_assert_eq!(src_bgr.len(), tw * 3);
    debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(32));

    // 16-pixel (48 B -> 64 B full cache line) main loop uses 12-byte-strided
    // 16 B loads matching `row_sub3_inverse` / `row_subup3_inverse` (zero
    // `vpermd`/`vpermq` shuffles and exact Zen 3 store-to-load forwarding),
    // followed by optional 8-px overlapping, 8-px exact (`load_24_lanes`),
    // 4-px exact (`load_12`), and `0..=3`-px scalar tails.
    let lim16 = if tw >= 18 { ((tw - 2) / 16) * 16 } else { 0 };
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees AVX2; `si + 52 <= src_bgr.len()` inside
    // `x < lim16`, `si + 28 <= src_bgr.len()` in 8-px overlapping step,
    // `si + 24 <= src_bgr.len()` in 8-px exact tail, `si + 12 <= src_bgr.len()`
    // in 4-px tail, `si + 3 <= src_bgr.len()` in `tw & 3`, `alpha_row.len() == tw`
    // when `!CONST_ALPHA`, and caller upholds 32-byte alignment on `dst` when
    // `STREAM` is `true`.
    unsafe {
        let unpack12 = _mm256_set_epi8(
            -1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0, -1, 11, 10, 9, -1, 8, 7, 6, -1,
            5, 4, 3, -1, 2, 1, 0,
        );
        let unpack_g = _mm256_set_epi8(
            -1, 10, -1, 10, -1, 7, -1, 7, -1, 4, -1, 4, -1, 1, -1, 1, -1, 10, -1, 10, -1, 7, -1, 7,
            -1, 4, -1, 4, -1, 1, -1, 1,
        );
        let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let shuf_a256 = _mm256_set_epi8(
            7, -1, -1, -1, 6, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1, -1, 3, -1, -1, -1, 2, -1, -1,
            -1, 1, -1, -1, -1, 0, -1, -1, -1,
        );
        let src_p = src_bgr.as_ptr();
        let alpha_p = alpha_row.as_ptr();
        let dst_p = dst.as_mut_ptr();

        while x < lim16 {
            let a0 = _mm_loadu_si128(src_p.add(si).cast::<__m128i>());
            let a1 = _mm_loadu_si128(src_p.add(si + 12).cast::<__m128i>());
            let b0 = _mm_loadu_si128(src_p.add(si + 24).cast::<__m128i>());
            let b1 = _mm_loadu_si128(src_p.add(si + 36).cast::<__m128i>());
            unpack_8px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                _mm256_set_m128i(a1, a0),
                unpack12,
                unpack_g,
                const_alpha_vec,
                shuf_a256,
                alpha_p,
                dst_p,
                x,
            );
            unpack_8px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                _mm256_set_m128i(b1, b0),
                unpack12,
                unpack_g,
                const_alpha_vec,
                shuf_a256,
                alpha_p,
                dst_p,
                x + 8,
            );
            x += 16;
            si += 48;
        }
        if x + 10 <= tw {
            let a0 = _mm_loadu_si128(src_p.add(si).cast::<__m128i>());
            let a1 = _mm_loadu_si128(src_p.add(si + 12).cast::<__m128i>());
            unpack_8px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                _mm256_set_m128i(a1, a0),
                unpack12,
                unpack_g,
                const_alpha_vec,
                shuf_a256,
                alpha_p,
                dst_p,
                x,
            );
            x += 8;
            si += 24;
        }
        if x + 8 <= tw {
            let (lo, hi) = load_24_lanes(src_p.add(si));
            unpack_8px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                _mm256_set_m128i(hi, lo),
                unpack12,
                unpack_g,
                const_alpha_vec,
                shuf_a256,
                alpha_p,
                dst_p,
                x,
            );
            x += 8;
            si += 24;
        }
        if x < tw {
            if x + 4 <= tw {
                let v = load_12(src_p.add(si));
                let sg = _mm_shuffle_epi8(v, _mm256_castsi256_si128(unpack12));
                let g = _mm_shuffle_epi8(v, _mm256_castsi256_si128(unpack_g));
                let alpha_vec = if CONST_ALPHA {
                    _mm256_castsi256_si128(const_alpha_vec)
                } else {
                    let a32 = _mm_cvtsi32_si128(alpha_p.add(x).cast::<i32>().read_unaligned());
                    _mm_shuffle_epi8(a32, _mm256_castsi256_si128(shuf_a256))
                };
                let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
                let p = dst_p.add(x).cast::<__m128i>();
                if STREAM {
                    _mm_stream_si128(p, bgra);
                } else {
                    _mm_storeu_si128(p, bgra);
                }
                x += 4;
                si += 12;
            }
            for _ in 0..(tw & 3) {
                let g = *src_p.add(si + 1);
                let a = if CONST_ALPHA {
                    const_alpha
                } else {
                    *alpha_p.add(x)
                };
                dst_p.add(x).write(MaybeUninit::new(Vec4u8(
                    (*src_p.add(si)).wrapping_add(g),
                    g,
                    (*src_p.add(si + 2)).wrapping_add(g),
                    a,
                )));
                x += 1;
                si += 3;
            }
        }
    }
}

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
    debug_assert_eq!(filt_bgr.len(), row_b);
    debug_assert_eq!(prev_bgr.len(), row_b);
    debug_assert!(!WRITE_DEC || cur_dec.len() == row_b);
    debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(32));

    // 16-pixel (48 B = 3 x 16 B non-overlapping -> 64 B full cache line)
    // loop computes `dec = filt + prev` in three 16 B slices, optionally
    // writes them non-overlapping to `cur_dec` (`WRITE_DEC`, exact STLF
    // match across consecutive `Up` rows), and extracts four 12 B pixel
    // quads using three 1-cycle in-lane ops (`vpalignr $12`, `vpalignr $8`,
    // `vpsrldq $4`) with zero `vpermd`/`vpermq`/`vextracti128` stalls.
    let lim16 = tw & !15;
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees AVX2; `si + 48 <= row_b` inside `x < lim16`,
    // `si + 24 <= row_b` in 8-px tail, `si + 12 <= row_b` in 4-px tail,
    // `si + 3 <= row_b` in `tw & 3`, `cur_dec.len() == row_b` when
    // `WRITE_DEC`, `alpha_row.len() == tw` when `!CONST_ALPHA`, and caller
    // upholds 32-byte alignment on `dst` when `STREAM` is `true`.
    unsafe {
        let unpack12 = _mm256_set_epi8(
            -1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0, -1, 11, 10, 9, -1, 8, 7, 6, -1,
            5, 4, 3, -1, 2, 1, 0,
        );
        let unpack_g = _mm256_set_epi8(
            -1, 10, -1, 10, -1, 7, -1, 7, -1, 4, -1, 4, -1, 1, -1, 1, -1, 10, -1, 10, -1, 7, -1, 7,
            -1, 4, -1, 4, -1, 1, -1, 1,
        );
        let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let shuf_a256 = _mm256_set_epi8(
            7, -1, -1, -1, 6, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1, -1, 3, -1, -1, -1, 2, -1, -1,
            -1, 1, -1, -1, -1, 0, -1, -1, -1,
        );
        let filt_p = filt_bgr.as_ptr();
        let prev_p = prev_bgr.as_ptr();
        let dec_p = cur_dec.as_mut_ptr();
        let alpha_p = alpha_row.as_ptr();
        let dst_p = dst.as_mut_ptr();

        while x < lim16 {
            let d0 = _mm_add_epi8(
                _mm_loadu_si128(filt_p.add(si).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si).cast::<__m128i>()),
            );
            let d1 = _mm_add_epi8(
                _mm_loadu_si128(filt_p.add(si + 16).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si + 16).cast::<__m128i>()),
            );
            let d2 = _mm_add_epi8(
                _mm_loadu_si128(filt_p.add(si + 32).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si + 32).cast::<__m128i>()),
            );
            if WRITE_DEC {
                _mm_storeu_si128(dec_p.add(si).cast::<__m128i>(), d0);
                _mm_storeu_si128(dec_p.add(si + 16).cast::<__m128i>(), d1);
                _mm_storeu_si128(dec_p.add(si + 32).cast::<__m128i>(), d2);
            }
            let q1 = _mm_alignr_epi8::<12>(d1, d0);
            let q2 = _mm_alignr_epi8::<8>(d2, d1);
            let q3 = _mm_srli_si128::<4>(d2);
            unpack_8px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                _mm256_set_m128i(q1, d0),
                unpack12,
                unpack_g,
                const_alpha_vec,
                shuf_a256,
                alpha_p,
                dst_p,
                x,
            );
            unpack_8px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                _mm256_set_m128i(q3, q2),
                unpack12,
                unpack_g,
                const_alpha_vec,
                shuf_a256,
                alpha_p,
                dst_p,
                x + 8,
            );
            x += 16;
            si += 48;
        }
        if x < tw {
            if x + 8 <= tw {
                let d0_15 = _mm_add_epi8(
                    _mm_loadu_si128(filt_p.add(si).cast::<__m128i>()),
                    _mm_loadu_si128(prev_p.add(si).cast::<__m128i>()),
                );
                let d16_23 = _mm_add_epi8(
                    _mm_loadl_epi64(filt_p.add(si + 16).cast::<__m128i>()),
                    _mm_loadl_epi64(prev_p.add(si + 16).cast::<__m128i>()),
                );
                if WRITE_DEC {
                    _mm_storeu_si128(dec_p.add(si).cast::<__m128i>(), d0_15);
                    _mm_storel_epi64(dec_p.add(si + 16).cast::<__m128i>(), d16_23);
                }
                let dec_hi = _mm_alignr_epi8::<12>(d16_23, d0_15);
                unpack_8px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                    _mm256_set_m128i(dec_hi, d0_15),
                    unpack12,
                    unpack_g,
                    const_alpha_vec,
                    shuf_a256,
                    alpha_p,
                    dst_p,
                    x,
                );
                x += 8;
                si += 24;
            }
            if x + 4 <= tw {
                let dec = _mm_add_epi8(load_12(filt_p.add(si)), load_12(prev_p.add(si)));
                if WRITE_DEC {
                    store_12(dec_p.add(si), dec);
                }
                let sg = _mm_shuffle_epi8(dec, _mm256_castsi256_si128(unpack12));
                let g = _mm_shuffle_epi8(dec, _mm256_castsi256_si128(unpack_g));
                let alpha_vec = if CONST_ALPHA {
                    _mm256_castsi256_si128(const_alpha_vec)
                } else {
                    let a32 = _mm_cvtsi32_si128(alpha_p.add(x).cast::<i32>().read_unaligned());
                    _mm_shuffle_epi8(a32, _mm256_castsi256_si128(shuf_a256))
                };
                let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
                let p = dst_p.add(x).cast::<__m128i>();
                if STREAM {
                    _mm_stream_si128(p, bgra);
                } else {
                    _mm_storeu_si128(p, bgra);
                }
                x += 4;
                si += 12;
            }
            for _ in 0..(tw & 3) {
                let db = (*filt_p.add(si)).wrapping_add(*prev_p.add(si));
                let dg = (*filt_p.add(si + 1)).wrapping_add(*prev_p.add(si + 1));
                let dr = (*filt_p.add(si + 2)).wrapping_add(*prev_p.add(si + 2));
                if WRITE_DEC {
                    *dec_p.add(si) = db;
                    *dec_p.add(si + 1) = dg;
                    *dec_p.add(si + 2) = dr;
                }
                let a = if CONST_ALPHA {
                    const_alpha
                } else {
                    *alpha_p.add(x)
                };
                dst_p.add(x).write(MaybeUninit::new(Vec4u8(
                    db.wrapping_add(dg),
                    dg,
                    dr.wrapping_add(dg),
                    a,
                )));
                x += 1;
                si += 3;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(32));
    let lim = (dst.len() / 8) * 8;
    // SAFETY: Caller guarantees AVX2; each iteration writes 8 `Vec4u8` (32 bytes),
    // and caller upholds 32-byte alignment when `STREAM` is `true`.
    unsafe {
        let word = u32::from_le_bytes([pixel.0, pixel.1, pixel.2, pixel.3]) as i32;
        let vec = _mm256_set1_epi32(word);
        let mut x = 0usize;
        while x < lim {
            let p = dst.as_mut_ptr().add(x).cast::<__m256i>();
            if STREAM {
                _mm256_stream_si256(p, vec);
            } else {
                _mm256_storeu_si256(p, vec);
            }
            x += 8;
        }
    }
    dst[lim..].fill(MaybeUninit::new(pixel));
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert!(n.is_multiple_of(16));
    debug_assert!((dst.as_mut_ptr() as usize).is_multiple_of(32));
    // SAFETY: Caller guarantees AVX2, 32-byte alignment on `dst`, and `n % 16 == 0`.
    unsafe {
        let mut x = 0usize;
        while x < n {
            let v0 = _mm256_loadu_si256(src.as_ptr().add(x).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.as_ptr().add(x + 8).cast::<__m256i>());
            _mm256_stream_si256(dst.as_mut_ptr().add(x).cast::<__m256i>(), v0);
            _mm256_stream_si256(dst.as_mut_ptr().add(x + 8).cast::<__m256i>(), v1);
            x += 16;
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn merge_bgrx_alpha_row_ptr<const STREAM: bool, const CONST_ALPHA: bool>(
    src: *const Vec4u8,
    alpha_p: *const u8,
    const_alpha: u8,
    dst: *mut MaybeUninit<Vec4u8>,
    tw: usize,
) {
    debug_assert!(!STREAM || (dst as usize).is_multiple_of(32));
    let lim = (tw / 8) * 8;
    // SAFETY: Caller guarantees AVX2, `src` readable and `dst` writable for
    // `tw` pixels (identical pointers permitted when `!STREAM`), `alpha_p`
    // readable for `tw` bytes when `!CONST_ALPHA`, and 32-byte alignment on
    // `dst` when `STREAM` is `true`.
    unsafe {
        let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
        let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let mut x = 0usize;
        while x < lim {
            let v = _mm256_loadu_si256(src.add(x).cast::<__m256i>());
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a64 = _mm_loadl_epi64(alpha_p.add(x).cast::<__m128i>());
                _mm256_slli_epi32::<24>(_mm256_cvtepu8_epi32(a64))
            };
            let out = _mm256_or_si256(_mm256_and_si256(v, rgb_mask), alpha_vec);
            let p = dst.add(x).cast::<__m256i>();
            if STREAM {
                _mm256_stream_si256(p, out);
            } else {
                _mm256_storeu_si256(p, out);
            }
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hash_strip_avx2<const HAS_ALPHA: bool>(
    c0: __m256i,
    c1: __m256i,
    rgb_mask: __m256i,
) -> u64 {
    const M: [u32; 16] = crate::filtering::scroll::STRIP_HASH_MULS;
    const MUL_EVEN_LO: [u64; 4] = [M[0] as u64, M[2] as u64, M[4] as u64, M[6] as u64];
    const MUL_ODD_LO: [u64; 4] = [M[1] as u64, M[3] as u64, M[5] as u64, M[7] as u64];
    const MUL_EVEN_HI: [u64; 4] = [M[8] as u64, M[10] as u64, M[12] as u64, M[14] as u64];
    const MUL_ODD_HI: [u64; 4] = [M[9] as u64, M[11] as u64, M[13] as u64, M[15] as u64];
    // SAFETY: Caller guarantees AVX2.
    unsafe {
        let (cm0, cm1) = if HAS_ALPHA {
            (c0, c1)
        } else {
            (
                _mm256_and_si256(c0, rgb_mask),
                _mm256_and_si256(c1, rgb_mask),
            )
        };
        let me_lo = _mm256_loadu_si256(MUL_EVEN_LO.as_ptr().cast::<__m256i>());
        let mo_lo = _mm256_loadu_si256(MUL_ODD_LO.as_ptr().cast::<__m256i>());
        let me_hi = _mm256_loadu_si256(MUL_EVEN_HI.as_ptr().cast::<__m256i>());
        let mo_hi = _mm256_loadu_si256(MUL_ODD_HI.as_ptr().cast::<__m256i>());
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
}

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

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn copy_lt64_avx2(src: *const u8, dst: *mut u8, len: usize) {
    debug_assert!(len > 0 && len < 64);
    // SAFETY: Caller guarantees AVX2, `1 <= len < 64`, and valid non-overlapping ranges.
    unsafe {
        if len >= 32 {
            let a = _mm256_loadu_si256(src.cast::<__m256i>());
            let b = _mm256_loadu_si256(src.add(len - 32).cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), a);
            _mm256_storeu_si256(dst.add(len - 32).cast::<__m256i>(), b);
        } else if len >= 16 {
            let a = _mm_loadu_si128(src.cast::<__m128i>());
            let b = _mm_loadu_si128(src.add(len - 16).cast::<__m128i>());
            _mm_storeu_si128(dst.cast::<__m128i>(), a);
            _mm_storeu_si128(dst.add(len - 16).cast::<__m128i>(), b);
        } else if len >= 8 {
            let a = src.cast::<u64>().read_unaligned();
            let b = src.add(len - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(a);
            dst.add(len - 8).cast::<u64>().write_unaligned(b);
        } else if len >= 4 {
            let a = src.cast::<u32>().read_unaligned();
            let b = src.add(len - 4).cast::<u32>().read_unaligned();
            dst.cast::<u32>().write_unaligned(a);
            dst.add(len - 4).cast::<u32>().write_unaligned(b);
        } else if len >= 2 {
            let a = src.cast::<u16>().read_unaligned();
            let b = src.add(len - 2).cast::<u16>().read_unaligned();
            dst.cast::<u16>().write_unaligned(a);
            dst.add(len - 2).cast::<u16>().write_unaligned(b);
        } else {
            *dst = *src;
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_bytes_stream_impl(src: *const u8, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: Caller guarantees AVX2 and valid non-overlapping ranges.
    unsafe {
        if len < 128 {
            if len < 64 {
                copy_lt64_avx2(src, dst, len);
            } else {
                let a = _mm256_loadu_si256(src.cast::<__m256i>());
                let b = _mm256_loadu_si256(src.add(32).cast::<__m256i>());
                let c = _mm256_loadu_si256(src.add(len - 64).cast::<__m256i>());
                let d = _mm256_loadu_si256(src.add(len - 32).cast::<__m256i>());
                _mm256_storeu_si256(dst.cast::<__m256i>(), a);
                _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), b);
                _mm256_storeu_si256(dst.add(len - 64).cast::<__m256i>(), c);
                _mm256_storeu_si256(dst.add(len - 32).cast::<__m256i>(), d);
            }
            return;
        }
        let head = (64 - (dst as usize & 63)) & 63;
        if head != 0 {
            copy_lt64_avx2(src, dst, head);
        }
        let s = src.add(head);
        let d = dst.add(head);
        let rem = len - head;
        let lim128 = rem & !127;
        let lim64 = rem & !63;
        let mut i = 0usize;
        while i < lim128 {
            let v0 = _mm256_loadu_si256(s.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(s.add(i + 32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(s.add(i + 64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(s.add(i + 96).cast::<__m256i>());
            _mm256_stream_si256(d.add(i).cast::<__m256i>(), v0);
            _mm256_stream_si256(d.add(i + 32).cast::<__m256i>(), v1);
            _mm256_stream_si256(d.add(i + 64).cast::<__m256i>(), v2);
            _mm256_stream_si256(d.add(i + 96).cast::<__m256i>(), v3);
            i += 128;
        }
        if i < lim64 {
            let v0 = _mm256_loadu_si256(s.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(s.add(i + 32).cast::<__m256i>());
            _mm256_stream_si256(d.add(i).cast::<__m256i>(), v0);
            _mm256_stream_si256(d.add(i + 32).cast::<__m256i>(), v1);
            i += 64;
        }
        let tail = rem - lim64;
        if tail != 0 {
            copy_lt64_avx2(s.add(i), d.add(i), tail);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scan_bimodal_row_impl(row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
    debug_assert!(tw >= 2);
    if tw < 9 {
        // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
        return unsafe { scan_bimodal_row_scalar(row_ptr, tw) };
    }
    // SAFETY: Caller guarantees AVX2 and `row_ptr` valid for `tw >= 9`
    // pixels; every 8-pixel (`32 B`) load at `x - 1` and `x`
    // (`1 <= x <= tw - 8`) stays strictly inside `[0..tw)`.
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    let first = *data.first()?;
    let lim = (data.len() / 32) * 32;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= data.len()`.
    unsafe {
        let target = _mm256_set1_epi8(first as i8);
        let mut i = 0usize;
        while i < lim {
            let v = _mm256_loadu_si256(data.as_ptr().add(i).cast::<__m256i>());
            let diff = _mm256_xor_si256(v, target);
            if _mm256_testz_si256(diff, diff) == 0 {
                return None;
            }
            i += 32;
        }
    }
    data[lim..].iter().all(|&b| b == first).then_some(first)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub1_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 32) * 32;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= len`.
    unsafe {
        let mut prev = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < lim {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
            let prev_lane = _mm256_permute2x128_si256::<0x21>(prev, v);
            let shifted = _mm256_alignr_epi8::<15>(v, prev_lane);
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_sub_epi8(v, shifted),
            );
            prev = v;
            i += 32;
        }
    }
    let mut p = if lim > 0 { src[lim - 1] } else { 0 };
    for j in lim..len {
        let cur = src[j];
        dst[j] = cur.wrapping_sub(p);
        p = cur;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = cur.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 32) * 32;
    let mut i = 0usize;
    // SAFETY: Caller guarantees AVX2, `i + 32 <= len` in main loop, and
    // `i + 16 <= len` in optional 16-byte tail.
    unsafe {
        let cur_p = cur.as_ptr();
        let prev_p = prev.as_ptr();
        let dst_p = dst.as_mut_ptr();
        while i < lim {
            let c = _mm256_loadu_si256(cur_p.add(i).cast::<__m256i>());
            let u = _mm256_loadu_si256(prev_p.add(i).cast::<__m256i>());
            _mm256_storeu_si256(dst_p.add(i).cast::<__m256i>(), _mm256_sub_epi8(c, u));
            i += 32;
        }
        if i + 16 <= len {
            let c = _mm_loadu_si128(cur_p.add(i).cast::<__m128i>());
            let u = _mm_loadu_si128(prev_p.add(i).cast::<__m128i>());
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), _mm_sub_epi8(c, u));
            i += 16;
        }
    }
    for j in i..len {
        dst[j] = cur[j].wrapping_sub(prev[j]);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 32) * 32;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= len`.
    unsafe {
        let bcast_last = _mm_set1_epi8(15);
        let mut prev = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim {
            let mut v = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
            v = _mm256_add_epi8(v, _mm256_slli_si256::<1>(v));
            v = _mm256_add_epi8(v, _mm256_slli_si256::<2>(v));
            v = _mm256_add_epi8(v, _mm256_slli_si256::<4>(v));
            v = _mm256_add_epi8(v, _mm256_slli_si256::<8>(v));
            let lo = _mm_add_epi8(_mm256_castsi256_si128(v), prev);
            prev = _mm_shuffle_epi8(lo, bcast_last);
            let hi = _mm_add_epi8(_mm256_extracti128_si256::<1>(v), prev);
            prev = _mm_shuffle_epi8(hi, bcast_last);
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i).cast::<__m256i>(),
                _mm256_set_m128i(hi, lo),
            );
            i += 32;
        }
    }
    let mut acc = if lim > 0 { dst[lim - 1] } else { 0 };
    for j in lim..len {
        acc = acc.wrapping_add(src[j]);
        dst[j] = acc;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn avx2_px_neq_mask8<const HAS_ALPHA: bool>(
    diff: __m256i,
    rgb_mask: __m256i,
    zero: __m256i,
) -> u32 {
    let masked = if HAS_ALPHA {
        diff
    } else {
        _mm256_and_si256(diff, rgb_mask)
    };
    let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(masked, zero))) as u32;
    (!eq) & 0xFF
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    let n = src.len();
    debug_assert_eq!(shadow.len(), n);
    let src_p = src.ptr();
    let dst_p = shadow.as_mut_ptr();
    let lim32 = n & !31;
    let lim8 = n & !7;
    let mut first = usize::MAX;
    let mut last_end = 0usize;
    // SAFETY: Caller guarantees AVX2, `src_p` and `dst_p` are valid for `n`
    // `Vec4u8`s and non-overlapping (`src` is shm/caller, `shadow` is
    // exclusively borrowed), and all offsets remain strictly `< n`.
    unsafe {
        let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
        let zero = _mm256_setzero_si256();
        let mut i = 0usize;

        // 4-vector OR-screened scan (128 B = 32 px/iter). Keeps `s0..s3` in
        // YMM registers so a mismatch commits those exact loads without
        // ever re-reading `src_p` (TOCTOU-safe under concurrent `wl_shm`
        // mutation), and packs all 32 pixel-diff bits into a single `u32`
        // via `vmovmskps` for branchless `first`/`last_end` extraction.
        while i < lim32 {
            let s0 = _mm256_loadu_si256(src_p.add(i).cast::<__m256i>());
            let x0 = _mm256_xor_si256(s0, _mm256_loadu_si256(dst_p.add(i).cast::<__m256i>()));
            let s1 = _mm256_loadu_si256(src_p.add(i + 8).cast::<__m256i>());
            let x1 = _mm256_xor_si256(s1, _mm256_loadu_si256(dst_p.add(i + 8).cast::<__m256i>()));
            let s2 = _mm256_loadu_si256(src_p.add(i + 16).cast::<__m256i>());
            let x2 = _mm256_xor_si256(s2, _mm256_loadu_si256(dst_p.add(i + 16).cast::<__m256i>()));
            let s3 = _mm256_loadu_si256(src_p.add(i + 24).cast::<__m256i>());
            let x3 = _mm256_xor_si256(s3, _mm256_loadu_si256(dst_p.add(i + 24).cast::<__m256i>()));
            let any = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
            let is_dirty = if HAS_ALPHA {
                _mm256_testz_si256(any, any) == 0
            } else {
                _mm256_testz_si256(any, rgb_mask) == 0
            };
            if is_dirty {
                let m0 = avx2_px_neq_mask8::<HAS_ALPHA>(x0, rgb_mask, zero);
                let m1 = avx2_px_neq_mask8::<HAS_ALPHA>(x1, rgb_mask, zero);
                let m2 = avx2_px_neq_mask8::<HAS_ALPHA>(x2, rgb_mask, zero);
                let m3 = avx2_px_neq_mask8::<HAS_ALPHA>(x3, rgb_mask, zero);
                if m0 != 0 {
                    _mm256_storeu_si256(dst_p.add(i).cast::<__m256i>(), s0);
                }
                if m1 != 0 {
                    _mm256_storeu_si256(dst_p.add(i + 8).cast::<__m256i>(), s1);
                }
                if m2 != 0 {
                    _mm256_storeu_si256(dst_p.add(i + 16).cast::<__m256i>(), s2);
                }
                if m3 != 0 {
                    _mm256_storeu_si256(dst_p.add(i + 24).cast::<__m256i>(), s3);
                }
                let mask32 = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
                debug_assert_ne!(mask32, 0);
                if first == usize::MAX {
                    first = i + mask32.trailing_zeros() as usize;
                }
                last_end = i + (32 - mask32.leading_zeros() as usize);
            }
            i += 32;
        }

        while i < lim8 {
            let s = _mm256_loadu_si256(src_p.add(i).cast::<__m256i>());
            let diff = _mm256_xor_si256(s, _mm256_loadu_si256(dst_p.add(i).cast::<__m256i>()));
            let is_dirty = if HAS_ALPHA {
                _mm256_testz_si256(diff, diff) == 0
            } else {
                _mm256_testz_si256(diff, rgb_mask) == 0
            };
            if is_dirty {
                _mm256_storeu_si256(dst_p.add(i).cast::<__m256i>(), s);
                let neq = avx2_px_neq_mask8::<HAS_ALPHA>(diff, rgb_mask, zero);
                debug_assert_ne!(neq, 0);
                if first == usize::MAX {
                    first = i + neq.trailing_zeros() as usize;
                }
                last_end = i + (32 - neq.leading_zeros() as usize);
            }
            i += 8;
        }
        for j in lim8..n {
            let s = src_p.add(j).read();
            let d = dst_p.add(j).read();
            let differs = if HAS_ALPHA {
                s != d
            } else {
                s.0 != d.0 || s.1 != d.1 || s.2 != d.2
            };
            if differs {
                dst_p.add(j).write(s);
                if first == usize::MAX {
                    first = j;
                }
                last_end = j + 1;
            }
        }
    }
    (first != usize::MAX).then_some((first, last_end))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_and_scan_row_impl<const HAS_ALPHA: bool>(
    src: *const u8,
    dst: *mut u8,
    n_px: usize,
    first_word: u32,
) -> (bool, bool) {
    let lim = (n_px / 8) * 8;
    // SAFETY: Caller guarantees AVX2, `src` readable and `dst` writable
    // for `n_px * 4` bytes and non-overlapping.
    unsafe {
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let first_vec = _mm256_set1_epi32(first_word as i32);
        let mut dacc = _mm256_setzero_si256();
        let mut aand = _mm256_set1_epi8(-1);
        let mut i = 0usize;
        while i < lim {
            let off = i * 4;
            let r = _mm256_loadu_si256(src.add(off).cast());
            _mm256_storeu_si256(dst.add(off).cast(), r);
            let m = if HAS_ALPHA {
                r
            } else {
                _mm256_or_si256(r, alpha_mask)
            };
            dacc = _mm256_or_si256(dacc, _mm256_xor_si256(m, first_vec));
            if HAS_ALPHA {
                aand = _mm256_and_si256(aand, m);
            }
            i += 8;
        }
        let mut tail_diff = 0u32;
        let mut tail_alpha = u32::MAX;
        for j in lim..n_px {
            let off = j * 4;
            let raw = src.add(off).cast::<u32>().read_unaligned();
            dst.add(off).cast::<u32>().write_unaligned(raw);
            let canon = if HAS_ALPHA {
                raw
            } else {
                raw | XRGB_ALPHA_MASK_U32
            };
            tail_diff |= canon ^ first_word;
            if HAS_ALPHA {
                tail_alpha &= canon;
            }
        }
        let solid = tail_diff == 0 && _mm256_testz_si256(dacc, dacc) != 0;
        let opaque = !HAS_ALPHA
            || ((tail_alpha & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32
                && (_mm256_movemask_epi8(_mm256_cmpeq_epi8(aand, _mm256_set1_epi8(-1))) as u32
                    & 0x8888_8888)
                    == 0x8888_8888);
        (solid, opaque)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn validate_palette_indices_impl(n_colors: usize, packed: &[u8]) -> bool {
    let len = packed.len();
    // SAFETY: Caller guarantees AVX2 and all loads stay in `0..len`.
    unsafe {
        if n_colors == 3 {
            let lim64 = (len / 64) * 64;
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i < lim64 {
                let v0 = _mm256_loadu_si256(packed.as_ptr().add(i).cast());
                let v1 = _mm256_loadu_si256(packed.as_ptr().add(i + 32).cast());
                acc0 = _mm256_or_si256(acc0, _mm256_and_si256(v0, _mm256_srli_epi16::<1>(v0)));
                acc1 = _mm256_or_si256(acc1, _mm256_and_si256(v1, _mm256_srli_epi16::<1>(v1)));
                i += 64;
            }
            if i + 32 <= len {
                let v = _mm256_loadu_si256(packed.as_ptr().add(i).cast());
                acc0 = _mm256_or_si256(acc0, _mm256_and_si256(v, _mm256_srli_epi16::<1>(v)));
                i += 32;
            }
            let acc = _mm256_or_si256(acc0, acc1);
            if _mm256_testz_si256(acc, _mm256_set1_epi8(0x55)) == 0 {
                return false;
            }
            validate_palette_indices_scalar(3, &packed[i..])
        } else if (5..16).contains(&n_colors) {
            let lim = (len / 32) * 32;
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mut max_lo = _mm256_setzero_si256();
            let mut max_hi = _mm256_setzero_si256();
            let mut i = 0usize;
            while i < lim {
                let v = _mm256_loadu_si256(packed.as_ptr().add(i).cast());
                max_lo = _mm256_max_epu8(max_lo, _mm256_and_si256(v, mask_0f));
                max_hi = _mm256_max_epu8(max_hi, _mm256_andnot_si256(mask_0f, v));
                i += 32;
            }
            let combined = _mm256_max_epu8(max_lo, _mm256_srli_epi16::<4>(max_hi));
            let excess = _mm256_subs_epu8(combined, _mm256_set1_epi8((n_colors - 1) as i8));
            if _mm256_testz_si256(excess, excess) == 0 {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[lim..])
        } else if (17..MAX_PALETTE_COLORS).contains(&n_colors) {
            let lim64 = (len / 64) * 64;
            let mut max0 = _mm256_setzero_si256();
            let mut max1 = _mm256_setzero_si256();
            let mut i = 0usize;
            while i < lim64 {
                max0 = _mm256_max_epu8(max0, _mm256_loadu_si256(packed.as_ptr().add(i).cast()));
                max1 =
                    _mm256_max_epu8(max1, _mm256_loadu_si256(packed.as_ptr().add(i + 32).cast()));
                i += 64;
            }
            if i + 32 <= len {
                max0 = _mm256_max_epu8(max0, _mm256_loadu_si256(packed.as_ptr().add(i).cast()));
                i += 32;
            }
            let combined = _mm256_max_epu8(max0, max1);
            let excess = _mm256_subs_epu8(combined, _mm256_set1_epi8((n_colors - 1) as i8));
            if _mm256_testz_si256(excess, excess) == 0 {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[i..])
        } else {
            true
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_palette_indices_impl(indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    debug_assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    }
    // SAFETY: Caller guarantees AVX2 and `packed.len() >= out_len`.
    unsafe {
        let src = indices.as_ptr();
        let dst = packed.as_mut_ptr();
        if n_colors <= 2 {
            let lim = (n / 32) * 32;
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v = _mm256_loadu_si256(src.add(i).cast());
                let mask = _mm256_movemask_epi8(_mm256_slli_epi16::<7>(v)) as u32;
                dst.add(oi).cast::<u32>().write_unaligned(mask.to_le());
                i += 32;
                oi += 4;
            }
            if lim < n {
                pack_palette_indices_scalar(&indices[lim..], 2, &mut packed[oi..]);
            }
        } else if n_colors <= 4 {
            let lim = (n / 32) * 32;
            let mask3 = _mm256_set1_epi8(3);
            let mul1 = _mm256_set1_epi16(0x0401);
            let mul2 = _mm256_set1_epi32(0x0010_0001);
            let shuf = _mm256_setr_epi8(
                0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1,
                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            let gather_d = _mm256_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0);
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v = _mm256_and_si256(_mm256_loadu_si256(src.add(i).cast()), mask3);
                let t1 = _mm256_maddubs_epi16(v, mul1);
                let t2 = _mm256_madd_epi16(t1, mul2);
                let pk = _mm256_shuffle_epi8(t2, shuf);
                let pk64 = _mm256_permutevar8x32_epi32(pk, gather_d);
                _mm_storel_epi64(dst.add(oi).cast(), _mm256_castsi256_si128(pk64));
                i += 32;
                oi += 8;
            }
            if lim < n {
                pack_palette_indices_scalar(&indices[lim..], 4, &mut packed[oi..]);
            }
        } else if n_colors <= 16 {
            let lim64 = (n / 64) * 64;
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mul16 = _mm256_set1_epi16(0x1001);
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim64 {
                let v0 = _mm256_and_si256(_mm256_loadu_si256(src.add(i).cast()), mask_0f);
                let v1 = _mm256_and_si256(_mm256_loadu_si256(src.add(i + 32).cast()), mask_0f);
                let t0 = _mm256_maddubs_epi16(v0, mul16);
                let t1 = _mm256_maddubs_epi16(v1, mul16);
                let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(t0, t1));
                _mm256_storeu_si256(dst.add(oi).cast(), pk);
                i += 64;
                oi += 32;
            }
            if i + 32 <= n {
                let v = _mm256_and_si256(_mm256_loadu_si256(src.add(i).cast()), mask_0f);
                let t = _mm256_maddubs_epi16(v, mul16);
                let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(t, t));
                _mm_storeu_si128(dst.add(oi).cast(), _mm256_castsi256_si128(pk));
                i += 32;
                oi += 16;
            }
            if i < n {
                pack_palette_indices_scalar(&indices[i..], 16, &mut packed[oi..]);
            }
        } else {
            packed[..n].copy_from_slice(indices);
        }
    }
    out_len
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_palette_1bpp_row_impl<const STREAM: bool>(
    c0: Vec4u8,
    c1: Vec4u8,
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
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
        // SAFETY: Caller guarantees AVX2, `packed` bounds, and 32-byte
        // alignment on `dst` when `STREAM` is `true`.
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_palette_2bpp_row_impl<const STREAM: bool>(
    lut: &[Vec4u8; 4],
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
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
        // SAFETY: Caller guarantees AVX2, `packed` bounds, and 32-byte
        // alignment on `dst` when `STREAM` is `true`.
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_palette_4bpp_row_impl<const STREAM: bool>(
    lut: &PaletteLut4,
    packed: &[u8],
    idx_pos: usize,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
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
        // SAFETY: Caller guarantees AVX2, `packed` bounds, and 32-byte
        // alignment on `dst` when `STREAM` is `true`.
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_palette_8bpp_row_impl<const STREAM: bool>(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    debug_assert_eq!(packed_row.len(), tw);
    debug_assert!(
        !STREAM || ((dst.as_mut_ptr() as usize).is_multiple_of(32) && tw.is_multiple_of(16))
    );
    let lim = if STREAM { tw } else { (tw / 8) * 8 };
    // SAFETY: Caller guarantees AVX2, `packed_row.len() == tw`, and 32-byte
    // alignment on `dst` when `STREAM` is `true`.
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

#[derive(Copy, Clone)]
pub(super) struct Kernel(());

impl Kernel {
    /// # Safety
    /// Caller must have verified CPU support for `avx2`.
    #[inline(always)]
    pub(super) unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

impl RowKernel for Kernel {
    const STREAM_ALIGN: usize = 32;

    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA>(src, dst_bgr, dst_alpha) }
    }

    #[inline(always)]
    fn row_sub3_forward_and_sads(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_sub3_forward_and_sads_impl(cur, dst) }
    }

    #[inline(always)]
    fn row_up_forward_and_sads_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_up_forward_and_sads_all4_impl(cur, prev, dst_up) }
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_sub3_forward_impl(src, dst) }
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_sub3_forward_in_place_impl(buf) }
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_sub3_inverse_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_up_inverse_impl(src, prev, dst) }
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_subup3_inverse_impl(src, prev, dst) }
    }

    #[inline(always)]
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    ) {
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // 32-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            subgreen_bgr3_to_bgra_impl::<STREAM, CONST_ALPHA>(src_bgr, alpha_row, const_alpha, dst)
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
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // 32-byte alignment on `dst` when `STREAM` is `true`.
        unsafe {
            row_up_subgreen_bgr3_to_bgra_impl::<STREAM, CONST_ALPHA, WRITE_DEC>(
                filt_bgr,
                prev_bgr,
                cur_dec,
                alpha_row,
                const_alpha,
                dst,
            )
        }
    }

    #[inline(always)]
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // 32-byte alignment on `dst` when `STREAM` is `true`.
        unsafe { splat_row_impl::<STREAM>(dst, pixel) }
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // 32-byte alignment and 16-pixel multiple length.
        unsafe { copy_row_stream_impl(src, dst) }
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
        debug_assert_eq!(src.len(), tw);
        debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // 32-byte alignment on `dst` when `STREAM` is `true`.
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
        debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
        // SAFETY: `self` witnesses `avx2` support, and
        // `merge_bgrx_alpha_row_ptr` loads each vector before storing back.
        unsafe {
            merge_bgrx_alpha_row_ptr::<false, CONST_ALPHA>(
                pixels.as_ptr(),
                alpha_row.as_ptr(),
                const_alpha,
                pixels.as_mut_ptr().cast::<MaybeUninit<Vec4u8>>(),
                tw,
            );
        }
    }

    #[inline(always)]
    fn is_constant_plane(self, data: &[u8]) -> Option<u8> {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { is_constant_plane_impl(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_sub1_forward_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_up_forward_impl(cur, prev, dst) }
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { row_sub1_inverse_impl(src, dst) }
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `self` witnesses `avx2` support.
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
        // SAFETY: `self` witnesses `avx2` support, and caller upholds
        // pointer bounds and non-overlapping invariants.
        unsafe { copy_and_scan_row_impl::<HAS_ALPHA>(src, dst, n_px, first_word) }
    }

    #[inline(always)]
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool {
        // SAFETY: `self` witnesses `avx2` support.
        unsafe { validate_palette_indices_impl(n_colors, packed) }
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
    fn fence_stream(self) {
        // SAFETY: `_mm_sfence` is baseline SSE (mandatory on all x86_64 CPUs).
        unsafe { _mm_sfence() };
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
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: `self` witnesses AVX2; caller guarantees non-overlapping ranges.
        unsafe { copy_bytes_stream_impl(src, dst, len) }
    }

    #[inline(always)]
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
        // SAFETY: `self` witnesses AVX2; caller guarantees `row_ptr` valid for `tw >= 2`.
        unsafe { scan_bimodal_row_impl(row_ptr, tw) }
    }

    #[inline(always)]
    unsafe fn detect_copy_rects_after_tier0<const HAS_ALPHA: bool>(
        self,
        aos: BufferPointer<Vec4u8>,
        prev: &[Vec4u8],
        width: usize,
        stride_px: usize,
        band_y0: usize,
        band_y1: usize,
        grid: &crate::filtering::scroll::Tier0Grid,
        hints: &crate::filtering::scroll::FrameHints,
        out: &mut Vec<crate::serialization::framing::CopyRect>,
    ) {
        // SAFETY: `self` witnesses AVX2; caller upholds band bounds invariants.
        unsafe {
            detect_copy_rects_after_tier0_impl::<HAS_ALPHA>(
                self, aos, prev, width, stride_px, band_y0, band_y1, grid, hints, out,
            );
        }
    }

    #[inline(always)]
    unsafe fn diff_and_update_row_band_2d<const HAS_ALPHA: bool>(self, ctx: &ActiveRowBandCtx<'_>) {
        // SAFETY: `self` witnesses this tier's SIMD support, and caller upholds
        // disjoint-row shadow bounds invariants.
        unsafe {
            diff_and_update_row_band_2d_impl::<HAS_ALPHA>(self, ctx);
        }
    }

    #[inline(always)]
    unsafe fn finish_active_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        qx_bboxes: &mut [QuadBbox],
        trigger_y: usize,
        full_count: usize,
    ) {
        if let Some(scans) = ctx.slot_scans
            && tile_hash::has_hw_aes()
        {
            // SAFETY: `self` witnesses this tier's SIMD support, `has_hw_aes()`
            // verified `aes`, and caller upholds disjoint-row shadow bounds.
            unsafe {
                diff_and_update_active_band_aes::<HAS_ALPHA>(
                    ctx, scans, qx_bboxes, trigger_y, full_count,
                );
            }
            return;
        }
        // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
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
        if tile_hash::has_hw_aes() {
            // SAFETY: `self` witnesses this tier's SIMD support, `has_hw_aes()`
            // verified `aes`, and caller upholds disjoint-row shadow bounds.
            return unsafe {
                screen_and_diff_row_band_aes::<HAS_ALPHA>(self, ctx, scans, prev_hashes)
            };
        }
        // SAFETY: Caller upholds disjoint-row shadow bounds and hash-slice invariants.
        unsafe { screen_and_diff_row_band_fallback::<HAS_ALPHA>(self, ctx, scans, prev_hashes) }
    }
}

impl_finish_active_row_band_aes!("avx2", "avx2,aes");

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

//! SSSE3 (`128-bit`) x86_64 SIMD row kernels for direct 3-byte `SubGreen(BGR)`
//! AoS filtering, tile unfiltering, and shadow diffing.
//!
//! Compiled unless `avx2` (or static AVX-512) is enabled; uses 128-bit SSSE3
//! intrinsics and 16-byte `_mm_stream_si128` non-temporal stores.

use std::arch::x86_64::__m128i;
use std::arch::x86_64::_mm_abs_epi8;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_add_epi32;
use std::arch::x86_64::_mm_add_epi64;
use std::arch::x86_64::_mm_alignr_epi8;
use std::arch::x86_64::_mm_and_si128;
use std::arch::x86_64::_mm_andnot_si128;
use std::arch::x86_64::_mm_castsi128_ps;
use std::arch::x86_64::_mm_cmpeq_epi8;
use std::arch::x86_64::_mm_cmpeq_epi32;
use std::arch::x86_64::_mm_cvtsi32_si128;
use std::arch::x86_64::_mm_cvtsi128_si32;
use std::arch::x86_64::_mm_cvtsi128_si64;
use std::arch::x86_64::_mm_loadl_epi64;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_madd_epi16;
use std::arch::x86_64::_mm_maddubs_epi16;
use std::arch::x86_64::_mm_max_epu8;
use std::arch::x86_64::_mm_min_epu8;
use std::arch::x86_64::_mm_movemask_epi8;
use std::arch::x86_64::_mm_movemask_ps;
use std::arch::x86_64::_mm_mul_epu32;
use std::arch::x86_64::_mm_or_si128;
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
use std::arch::x86_64::_mm_sfence;
use std::arch::x86_64::_mm_shuffle_epi8;
use std::arch::x86_64::_mm_shuffle_epi32;
use std::arch::x86_64::_mm_slli_epi16;
use std::arch::x86_64::_mm_slli_si128;
use std::arch::x86_64::_mm_srli_epi16;
use std::arch::x86_64::_mm_srli_epi64;
use std::arch::x86_64::_mm_srli_si128;
use std::arch::x86_64::_mm_storel_epi64;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_stream_si128;
use std::arch::x86_64::_mm_sub_epi8;
use std::arch::x86_64::_mm_sub_epi32;
use std::arch::x86_64::_mm_subs_epu8;
use std::arch::x86_64::_mm_unpackhi_epi8;
use std::arch::x86_64::_mm_unpackhi_epi16;
use std::arch::x86_64::_mm_unpackhi_epi64;
use std::arch::x86_64::_mm_unpacklo_epi8;
use std::arch::x86_64::_mm_unpacklo_epi16;
use std::arch::x86_64::_mm_unpacklo_epi64;
use std::arch::x86_64::_mm_xor_si128;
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

#[target_feature(enable = "ssse3")]
#[inline]
fn hsum2_epi64_128(a0: __m128i, a1: __m128i) -> (u64, u64) {
    let s01 = _mm_add_epi64(_mm_unpacklo_epi64(a0, a1), _mm_unpackhi_epi64(a0, a1));
    (
        _mm_cvtsi128_si64(s01) as u64,
        _mm_cvtsi128_si64(_mm_srli_si128::<8>(s01)) as u64,
    )
}

#[target_feature(enable = "ssse3")]
#[inline]
fn hsum4_epi64_128(a0: __m128i, a1: __m128i, a2: __m128i, a3: __m128i) -> [u64; 4] {
    let (s0, s1) = hsum2_epi64_128(a0, a1);
    let (s2, s3) = hsum2_epi64_128(a2, a3);
    [s0, s1, s2, s3]
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn bgra_to_subgreen_bgr3_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    dst_bgr: &mut [u8],
    dst_alpha: &mut [u8],
) {
    let tw = src.len();
    debug_assert_eq!(dst_bgr.len(), tw * 3);
    debug_assert!(!HAS_ALPHA || dst_alpha.len() == tw);

    // Main 4-pixel loop stores 16 B (`di + 16 <= tw * 3` for `x < lim`), and
    // any trailing full 4-pixel block (`x < full4`) writes strictly in-bounds
    // 8 B + 4 B, leaving at most `0..=3` scalar tail pixels.
    let full4 = tw & !3;
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let mut x = 0usize;
    let mut di = 0usize;

    // SAFETY: Caller guarantees SSSE3; `di + 16 <= dst_bgr.len()` for `x < lim`,
    // `di + 12 <= dst_bgr.len()` for `x < full4`, `di + 3 <= dst_bgr.len()`
    // in the `tw & 3` tail, and `dst_alpha.len() == tw` when `HAS_ALPHA`.
    unsafe {
        let shuf_g = _mm_set_epi8(-1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1);
        let pack12 = _mm_set_epi8(-1, -1, -1, -1, 14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0);
        let shuf_a = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15, 11, 7, 3);
        let dst_p = dst_bgr.as_mut_ptr();
        let alpha_p = dst_alpha.as_mut_ptr();

        while x < lim {
            let v = _mm_loadu_si128(src.ptr().add(x).cast::<__m128i>());
            let g = _mm_shuffle_epi8(v, shuf_g);
            let sg = _mm_sub_epi8(v, g);
            let pk = _mm_shuffle_epi8(sg, pack12);
            _mm_storeu_si128(dst_p.add(di).cast::<__m128i>(), pk);
            if HAS_ALPHA {
                let a = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, shuf_a)) as u32;
                alpha_p.add(x).cast::<u32>().write_unaligned(a.to_le());
            }
            x += 4;
            di += 12;
        }
        if x < full4 {
            let v = _mm_loadu_si128(src.ptr().add(x).cast::<__m128i>());
            let g = _mm_shuffle_epi8(v, shuf_g);
            let sg = _mm_sub_epi8(v, g);
            let pk = _mm_shuffle_epi8(sg, pack12);
            _mm_storel_epi64(dst_p.add(di).cast::<__m128i>(), pk);
            let last4 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(pk)) as u32;
            dst_p
                .add(di + 8)
                .cast::<u32>()
                .write_unaligned(last4.to_le());
            if HAS_ALPHA {
                let a = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, shuf_a)) as u32;
                alpha_p.add(x).cast::<u32>().write_unaligned(a.to_le());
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub3_forward_and_sads_impl(cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
    let len = cur.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    // SAFETY: Caller guarantees SSSE3, `i + 16 <= len` in loop, and `j < len` in tail.
    unsafe {
        let zero = _mm_setzero_si128();
        let mut acc_none = zero;
        let mut acc_sub = zero;
        let mut prev = zero;
        let cur_p = cur.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < lim {
            let c = _mm_loadu_si128(cur_p.add(i).cast::<__m128i>());
            let sub = _mm_sub_epi8(c, _mm_alignr_epi8::<13>(c, prev));
            prev = c;
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), sub);
            acc_none = _mm_add_epi64(acc_none, _mm_sad_epu8(_mm_abs_epi8(c), zero));
            acc_sub = _mm_add_epi64(acc_sub, _mm_sad_epu8(_mm_abs_epi8(sub), zero));
            i += 16;
        }
        let (mut s_none, mut s_sub) = hsum2_epi64_128(acc_none, acc_sub);
        for j in lim..len {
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_up_forward_and_sads_all4_impl(
    cur: &[u8],
    prev: &[u8],
    dst_up: &mut [u8],
) -> [u64; 4] {
    let len = cur.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst_up.len(), len);
    let lim = (len / 16) * 16;
    // SAFETY: Caller guarantees SSSE3, `i + 16 <= len` in loop, and `j < len` in tail.
    unsafe {
        let zero = _mm_setzero_si128();
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        let mut prev_c = zero;
        let mut prev_up = zero;
        let cur_p = cur.as_ptr();
        let prev_p = prev.as_ptr();
        let dst_p = dst_up.as_mut_ptr();
        let mut i = 0usize;
        while i < lim {
            let c = _mm_loadu_si128(cur_p.add(i).cast::<__m128i>());
            let u = _mm_loadu_si128(prev_p.add(i).cast::<__m128i>());
            let up = _mm_sub_epi8(c, u);
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), up);
            let sub = _mm_sub_epi8(c, _mm_alignr_epi8::<13>(c, prev_c));
            let su = _mm_sub_epi8(up, _mm_alignr_epi8::<13>(up, prev_up));
            prev_c = c;
            prev_up = up;
            acc0 = _mm_add_epi64(acc0, _mm_sad_epu8(_mm_abs_epi8(c), zero));
            acc1 = _mm_add_epi64(acc1, _mm_sad_epu8(_mm_abs_epi8(sub), zero));
            acc2 = _mm_add_epi64(acc2, _mm_sad_epu8(_mm_abs_epi8(up), zero));
            acc3 = _mm_add_epi64(acc3, _mm_sad_epu8(_mm_abs_epi8(su), zero));
            i += 16;
        }
        let mut sums = hsum4_epi64_128(acc0, acc1, acc2, acc3);
        for j in lim..len {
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub3_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    // SAFETY: Caller guarantees SSSE3 and `i + 16 <= len`.
    unsafe {
        let mut prev = _mm_setzero_si128();
        let src_p = src.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < lim {
            let v = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let shifted = _mm_alignr_epi8::<13>(v, prev);
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), _mm_sub_epi8(v, shifted));
            prev = v;
            i += 16;
        }
    }
    for j in lim..len {
        let p = if j >= 3 { src[j - 3] } else { 0 };
        dst[j] = src[j].wrapping_sub(p);
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub3_forward_in_place_impl(buf: &mut [u8]) {
    let len = buf.len();
    let mut i = len;
    // SAFETY: Caller guarantees SSSE3; backwards 16-byte steps write
    // `i..i + 16` strictly above all subsequent reads `..i` with `i >= 3`,
    // and `0..16` stays in bounds when `i >= 16`.
    unsafe {
        let p = buf.as_mut_ptr();
        while i >= 19 {
            i -= 16;
            let v = _mm_loadu_si128(p.add(i).cast::<__m128i>());
            let sh = _mm_loadu_si128(p.add(i - 3).cast::<__m128i>());
            _mm_storeu_si128(p.add(i).cast::<__m128i>(), _mm_sub_epi8(v, sh));
        }
        if i >= 16 {
            if i == 18 {
                *p.add(17) = (*p.add(17)).wrapping_sub(*p.add(14));
            }
            if i >= 17 {
                *p.add(16) = (*p.add(16)).wrapping_sub(*p.add(13));
            }
            let v0 = _mm_loadu_si128(p.cast::<__m128i>());
            let sh0 = _mm_slli_si128::<3>(v0);
            _mm_storeu_si128(p.cast::<__m128i>(), _mm_sub_epi8(v0, sh0));
            return;
        }
        for j in (3..i).rev() {
            *p.add(j) = (*p.add(j)).wrapping_sub(*p.add(j - 3));
        }
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn load_12(p: *const u8) -> __m128i {
    // SAFETY: Caller guarantees SSSE3 and `p` is readable for at least 12 bytes.
    unsafe {
        let lo8 = _mm_loadl_epi64(p.cast::<__m128i>());
        let hi4 = _mm_cvtsi32_si128(p.add(8).cast::<u32>().read_unaligned() as i32);
        _mm_unpacklo_epi64(lo8, hi4)
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn store_12(p: *mut u8, v: __m128i) {
    // SAFETY: Caller guarantees SSSE3 and `p` is writable for at least 12 bytes.
    unsafe {
        _mm_storel_epi64(p.cast::<__m128i>(), v);
        let hi4 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(v)) as u32;
        p.add(8).cast::<u32>().write_unaligned(hi4.to_le());
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
    // SAFETY: Caller guarantees SSSE3; `i + 16 <= len` in main loop,
    // `i + 12 <= len` in 12 B tail, and `i..len` in remainder.
    unsafe {
        let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
        let src_p = src.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut prev_px = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim {
            let mut v = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, prev_px);
            prev_px = _mm_shuffle_epi8(v, shuf_last3);
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), v);
            i += 12;
        }
        if i + 12 <= len {
            let mut v = load_12(src_p.add(i));
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, prev_px);
            prev_px = _mm_shuffle_epi8(v, shuf_last3);
            store_12(dst_p.add(i), v);
            i += 12;
        }
        if i < len {
            let c32 = _mm_cvtsi128_si32(prev_px) as u32;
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    // SAFETY: SSE2 is mandatory on x86_64 and `i + 16 <= len`.
    unsafe {
        let mut i = 0usize;
        while i < lim {
            let d = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            let u = _mm_loadu_si128(prev.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_add_epi8(d, u),
            );
            i += 16;
        }
    }
    for j in lim..len {
        dst[j] = src[j].wrapping_add(prev[j]);
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    debug_assert!(len.is_multiple_of(3));
    let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
    // SAFETY: Caller guarantees SSSE3; `i + 16 <= len` in main loop,
    // `i + 12 <= len` in 12 B tail, and `i + 3 <= len` in remainder.
    unsafe {
        let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
        let src_p = src.as_ptr();
        let prev_p = prev.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut prev_px = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim {
            let mut v = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, prev_px);
            prev_px = _mm_shuffle_epi8(v, shuf_last3);
            let u = _mm_loadu_si128(prev_p.add(i).cast::<__m128i>());
            _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), _mm_add_epi8(v, u));
            i += 12;
        }
        if i + 12 <= len {
            let mut v = load_12(src_p.add(i));
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, prev_px);
            prev_px = _mm_shuffle_epi8(v, shuf_last3);
            let u = load_12(prev_p.add(i));
            store_12(dst_p.add(i), _mm_add_epi8(v, u));
            i += 12;
        }
        if i < len {
            let c32 = _mm_cvtsi128_si32(prev_px) as u32;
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

#[target_feature(enable = "ssse3")]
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
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));

    let full4 = tw & !3;
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees SSSE3; `si + 16 <= src_bgr.len()` inside
    // `x < lim`, `si + 12 <= src_bgr.len()` in `x < full4`, `si + 3 <= src_bgr.len()`
    // in `tw & 3`, and caller upholds 16-byte alignment on `dst` when `STREAM`.
    unsafe {
        let unpack12 = _mm_set_epi8(-1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0);
        let unpack_g = _mm_set_epi8(-1, 10, -1, 10, -1, 7, -1, 7, -1, 4, -1, 4, -1, 1, -1, 1);
        let const_alpha_vec = _mm_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let shuf_a = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);
        let src_p = src_bgr.as_ptr();
        let alpha_p = alpha_row.as_ptr();
        let dst_p = dst.as_mut_ptr();

        while x < lim {
            let v = _mm_loadu_si128(src_p.add(si).cast::<__m128i>());
            let sg = _mm_shuffle_epi8(v, unpack12);
            let g = _mm_shuffle_epi8(v, unpack_g);
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a32 = _mm_cvtsi32_si128(alpha_p.add(x).cast::<i32>().read_unaligned());
                _mm_shuffle_epi8(a32, shuf_a)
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
        if x < full4 {
            let v = load_12(src_p.add(si));
            let sg = _mm_shuffle_epi8(v, unpack12);
            let g = _mm_shuffle_epi8(v, unpack_g);
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a32 = _mm_cvtsi32_si128(alpha_p.add(x).cast::<i32>().read_unaligned());
                _mm_shuffle_epi8(a32, shuf_a)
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
    debug_assert_eq!(filt_bgr.len(), row_b);
    debug_assert_eq!(prev_bgr.len(), row_b);
    debug_assert!(!WRITE_DEC || cur_dec.len() == row_b);
    debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));

    let full4 = tw & !3;
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees SSSE3; `si + 16 <= row_b` inside `x < lim`,
    // `si + 12 <= row_b` in `x < full4`, `si + 3 <= row_b` in `tw & 3`,
    // `cur_dec.len() == row_b` when `WRITE_DEC`, and caller upholds 16-byte
    // alignment on `dst` when `STREAM` is `true`.
    unsafe {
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
            let dec = _mm_add_epi8(
                _mm_loadu_si128(filt_p.add(si).cast::<__m128i>()),
                _mm_loadu_si128(prev_p.add(si).cast::<__m128i>()),
            );
            if WRITE_DEC {
                _mm_storeu_si128(dec_p.add(si).cast::<__m128i>(), dec);
            }
            let sg = _mm_shuffle_epi8(dec, unpack12);
            let g = _mm_shuffle_epi8(dec, unpack_g);
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a32 = _mm_cvtsi32_si128(alpha_p.add(x).cast::<i32>().read_unaligned());
                _mm_shuffle_epi8(a32, shuf_a)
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
        if x < full4 {
            let dec = _mm_add_epi8(load_12(filt_p.add(si)), load_12(prev_p.add(si)));
            if WRITE_DEC {
                store_12(dec_p.add(si), dec);
            }
            let sg = _mm_shuffle_epi8(dec, unpack12);
            let g = _mm_shuffle_epi8(dec, unpack_g);
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a32 = _mm_cvtsi32_si128(alpha_p.add(x).cast::<i32>().read_unaligned());
                _mm_shuffle_epi8(a32, shuf_a)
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));
    let lim = (dst.len() / 4) * 4;
    // SAFETY: SSE2 is mandatory on x86_64; each iteration writes 4 `Vec4u8` (16 bytes),
    // and caller upholds 16-byte alignment when `STREAM` is `true`.
    unsafe {
        let word = u32::from_le_bytes([pixel.0, pixel.1, pixel.2, pixel.3]) as i32;
        let vec = _mm_set1_epi32(word);
        let mut x = 0usize;
        while x < lim {
            let p = dst.as_mut_ptr().add(x).cast::<__m128i>();
            if STREAM {
                _mm_stream_si128(p, vec);
            } else {
                _mm_storeu_si128(p, vec);
            }
            x += 4;
        }
    }
    dst[lim..].fill(MaybeUninit::new(pixel));
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert!(n.is_multiple_of(16));
    debug_assert!((dst.as_mut_ptr() as usize).is_multiple_of(16));
    // SAFETY: SSE2 is mandatory on x86_64, caller guarantees 16-byte
    // alignment on `dst` and `n % 16 == 0`.
    unsafe {
        let mut x = 0usize;
        while x < n {
            let v0 = _mm_loadu_si128(src.as_ptr().add(x).cast::<__m128i>());
            let v1 = _mm_loadu_si128(src.as_ptr().add(x + 4).cast::<__m128i>());
            let v2 = _mm_loadu_si128(src.as_ptr().add(x + 8).cast::<__m128i>());
            let v3 = _mm_loadu_si128(src.as_ptr().add(x + 12).cast::<__m128i>());
            _mm_stream_si128(dst.as_mut_ptr().add(x).cast::<__m128i>(), v0);
            _mm_stream_si128(dst.as_mut_ptr().add(x + 4).cast::<__m128i>(), v1);
            _mm_stream_si128(dst.as_mut_ptr().add(x + 8).cast::<__m128i>(), v2);
            _mm_stream_si128(dst.as_mut_ptr().add(x + 12).cast::<__m128i>(), v3);
            x += 16;
        }
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn merge_bgrx_alpha_row_ptr<const STREAM: bool, const CONST_ALPHA: bool>(
    src: *const Vec4u8,
    alpha_p: *const u8,
    const_alpha: u8,
    dst: *mut MaybeUninit<Vec4u8>,
    tw: usize,
) {
    debug_assert!(!STREAM || (dst as usize).is_multiple_of(16));
    let lim = (tw / 4) * 4;
    // SAFETY: Caller guarantees SSSE3, `src` readable and `dst` writable for
    // `tw` pixels (identical pointers permitted when `!STREAM`), `alpha_p`
    // readable for `tw` bytes when `!CONST_ALPHA`, and 16-byte alignment on
    // `dst` when `STREAM` is `true`.
    unsafe {
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
        let const_alpha_vec = _mm_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let shuf_a = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);
        let mut x = 0usize;
        while x < lim {
            let v = _mm_loadu_si128(src.add(x).cast::<__m128i>());
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a32 = _mm_cvtsi32_si128(alpha_p.add(x).cast::<i32>().read_unaligned());
                _mm_shuffle_epi8(a32, shuf_a)
            };
            let out = _mm_or_si128(_mm_and_si128(v, rgb_mask), alpha_vec);
            let p = dst.add(x).cast::<__m128i>();
            if STREAM {
                _mm_stream_si128(p, out);
            } else {
                _mm_storeu_si128(p, out);
            }
            x += 4;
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn hash_strip_ssse3<const HAS_ALPHA: bool>(
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
    rgb_mask: __m128i,
) -> u64 {
    const M: [u32; 16] = crate::filtering::scroll::STRIP_HASH_MULS;
    const ME0: [u64; 2] = [M[0] as u64, M[2] as u64];
    const MO0: [u64; 2] = [M[1] as u64, M[3] as u64];
    const ME1: [u64; 2] = [M[4] as u64, M[6] as u64];
    const MO1: [u64; 2] = [M[5] as u64, M[7] as u64];
    const ME2: [u64; 2] = [M[8] as u64, M[10] as u64];
    const MO2: [u64; 2] = [M[9] as u64, M[11] as u64];
    const ME3: [u64; 2] = [M[12] as u64, M[14] as u64];
    const MO3: [u64; 2] = [M[13] as u64, M[15] as u64];
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe {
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
        let a0_lo = _mm_mul_epu32(c0, _mm_loadu_si128(ME0.as_ptr().cast::<__m128i>()));
        let a1_lo = _mm_mul_epu32(
            _mm_srli_epi64::<32>(c0),
            _mm_loadu_si128(MO0.as_ptr().cast::<__m128i>()),
        );
        let b0_lo = _mm_mul_epu32(c2, _mm_loadu_si128(ME2.as_ptr().cast::<__m128i>()));
        let b1_lo = _mm_mul_epu32(
            _mm_srli_epi64::<32>(c2),
            _mm_loadu_si128(MO2.as_ptr().cast::<__m128i>()),
        );
        let t_lo = _mm_add_epi64(_mm_xor_si128(a0_lo, b0_lo), _mm_xor_si128(a1_lo, b1_lo));

        let a0_hi = _mm_mul_epu32(c1, _mm_loadu_si128(ME1.as_ptr().cast::<__m128i>()));
        let a1_hi = _mm_mul_epu32(
            _mm_srli_epi64::<32>(c1),
            _mm_loadu_si128(MO1.as_ptr().cast::<__m128i>()),
        );
        let b0_hi = _mm_mul_epu32(c3, _mm_loadu_si128(ME3.as_ptr().cast::<__m128i>()));
        let b1_hi = _mm_mul_epu32(
            _mm_srli_epi64::<32>(c3),
            _mm_loadu_si128(MO3.as_ptr().cast::<__m128i>()),
        );
        let t_hi = _mm_add_epi64(_mm_xor_si128(a0_hi, b0_hi), _mm_xor_si128(a1_hi, b1_hi));

        let v128 = _mm_xor_si128(t_lo, t_hi);
        let x0 = _mm_cvtsi128_si64(v128) as u64;
        let x1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(v128, v128)) as u64;
        crate::filtering::scroll::finalize_strip_hash(x0, x1)
    }
}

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

#[cold]
#[inline(never)]
#[target_feature(enable = "ssse3")]
unsafe fn copy_lt64_ssse3(src: *const u8, dst: *mut u8, len: usize) {
    debug_assert!(len > 0 && len < 64);
    // SAFETY: SSE2 is mandatory on x86_64; `1 <= len < 64` and non-overlapping.
    unsafe {
        let mut off = 0usize;
        while off + 16 <= len {
            let v = _mm_loadu_si128(src.add(off).cast::<__m128i>());
            _mm_storeu_si128(dst.add(off).cast::<__m128i>(), v);
            off += 16;
        }
        let rem = len - off;
        if rem != 0 {
            if len >= 16 {
                let v = _mm_loadu_si128(src.add(len - 16).cast::<__m128i>());
                _mm_storeu_si128(dst.add(len - 16).cast::<__m128i>(), v);
            } else if rem >= 8 {
                let a = src.cast::<u64>().read_unaligned();
                let b = src.add(rem - 8).cast::<u64>().read_unaligned();
                dst.cast::<u64>().write_unaligned(a);
                dst.add(rem - 8).cast::<u64>().write_unaligned(b);
            } else if rem >= 4 {
                let a = src.cast::<u32>().read_unaligned();
                let b = src.add(rem - 4).cast::<u32>().read_unaligned();
                dst.cast::<u32>().write_unaligned(a);
                dst.add(rem - 4).cast::<u32>().write_unaligned(b);
            } else if rem >= 2 {
                let a = src.cast::<u16>().read_unaligned();
                let b = src.add(rem - 2).cast::<u16>().read_unaligned();
                dst.cast::<u16>().write_unaligned(a);
                dst.add(rem - 2).cast::<u16>().write_unaligned(b);
            } else {
                *dst = *src;
            }
        }
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn copy_bytes_stream_impl(src: *const u8, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: SSE2 is mandatory on x86_64; caller guarantees valid non-overlapping ranges.
    unsafe {
        if len < 128 {
            if len < 64 {
                copy_lt64_ssse3(src, dst, len);
            } else {
                let a = _mm_loadu_si128(src.cast::<__m128i>());
                let b = _mm_loadu_si128(src.add(16).cast::<__m128i>());
                let c = _mm_loadu_si128(src.add(32).cast::<__m128i>());
                let d = _mm_loadu_si128(src.add(48).cast::<__m128i>());
                let e = _mm_loadu_si128(src.add(len - 64).cast::<__m128i>());
                let f = _mm_loadu_si128(src.add(len - 48).cast::<__m128i>());
                let g = _mm_loadu_si128(src.add(len - 32).cast::<__m128i>());
                let h = _mm_loadu_si128(src.add(len - 16).cast::<__m128i>());
                _mm_storeu_si128(dst.cast::<__m128i>(), a);
                _mm_storeu_si128(dst.add(16).cast::<__m128i>(), b);
                _mm_storeu_si128(dst.add(32).cast::<__m128i>(), c);
                _mm_storeu_si128(dst.add(48).cast::<__m128i>(), d);
                _mm_storeu_si128(dst.add(len - 64).cast::<__m128i>(), e);
                _mm_storeu_si128(dst.add(len - 48).cast::<__m128i>(), f);
                _mm_storeu_si128(dst.add(len - 32).cast::<__m128i>(), g);
                _mm_storeu_si128(dst.add(len - 16).cast::<__m128i>(), h);
            }
            return;
        }
        let head = (64 - (dst as usize & 63)) & 63;
        if head != 0 {
            copy_lt64_ssse3(src, dst, head);
        }
        let s = src.add(head);
        let d = dst.add(head);
        let rem = len - head;
        let lim64 = rem & !63;
        let mut i = 0usize;
        while i < lim64 {
            let v0 = _mm_loadu_si128(s.add(i).cast::<__m128i>());
            let v1 = _mm_loadu_si128(s.add(i + 16).cast::<__m128i>());
            let v2 = _mm_loadu_si128(s.add(i + 32).cast::<__m128i>());
            let v3 = _mm_loadu_si128(s.add(i + 48).cast::<__m128i>());
            _mm_stream_si128(d.add(i).cast::<__m128i>(), v0);
            _mm_stream_si128(d.add(i + 16).cast::<__m128i>(), v1);
            _mm_stream_si128(d.add(i + 32).cast::<__m128i>(), v2);
            _mm_stream_si128(d.add(i + 48).cast::<__m128i>(), v3);
            i += 64;
        }
        let tail = rem - lim64;
        if tail != 0 {
            copy_lt64_ssse3(s.add(i), d.add(i), tail);
        }
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn scan_bimodal_row_impl(row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
    debug_assert!(tw >= 2);
    if tw < 5 {
        // SAFETY: Caller guarantees `row_ptr` is valid for `tw >= 2` reads.
        return unsafe { scan_bimodal_row_scalar(row_ptr, tw) };
    }
    // SAFETY: Caller guarantees SSSE3 and `row_ptr` valid for `tw >= 5`
    // pixels; every 4-pixel (`16 B`) load at `x - 1` and `x`
    // (`1 <= x <= tw - 4`) stays strictly inside `[0..tw)`.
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    let first = *data.first()?;
    let lim = (data.len() / 16) * 16;
    // SAFETY: SSE2 is mandatory on x86_64 and `i + 16 <= data.len()`.
    unsafe {
        let target = _mm_set1_epi8(first as i8);
        let mut i = 0usize;
        while i < lim {
            let v = _mm_loadu_si128(data.as_ptr().add(i).cast::<__m128i>());
            if _mm_movemask_epi8(_mm_cmpeq_epi8(v, target)) != 0xFFFF {
                return None;
            }
            i += 16;
        }
    }
    data[lim..].iter().all(|&b| b == first).then_some(first)
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub1_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    // SAFETY: Caller guarantees SSSE3 and `i + 16 <= len`.
    unsafe {
        let mut prev = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim {
            let v = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            let shifted = _mm_alignr_epi8::<15>(v, prev);
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_sub_epi8(v, shifted),
            );
            prev = v;
            i += 16;
        }
    }
    let mut p = if lim > 0 { src[lim - 1] } else { 0 };
    for j in lim..len {
        let cur = src[j];
        dst[j] = cur.wrapping_sub(p);
        p = cur;
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = cur.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    // SAFETY: SSE2 is mandatory on x86_64 and `i + 16 <= len`.
    unsafe {
        let mut i = 0usize;
        while i < lim {
            let c = _mm_loadu_si128(cur.as_ptr().add(i).cast::<__m128i>());
            let u = _mm_loadu_si128(prev.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_sub_epi8(c, u),
            );
            i += 16;
        }
    }
    for j in lim..len {
        dst[j] = cur[j].wrapping_sub(prev[j]);
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    // SAFETY: Caller guarantees SSSE3 and `i + 16 <= len`.
    unsafe {
        let bcast_last = _mm_set1_epi8(15);
        let mut prev = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim {
            let mut v = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
            v = _mm_add_epi8(v, prev);
            prev = _mm_shuffle_epi8(v, bcast_last);
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), v);
            i += 16;
        }
    }
    let mut acc = if lim > 0 { dst[lim - 1] } else { 0 };
    for j in lim..len {
        acc = acc.wrapping_add(src[j]);
        dst[j] = acc;
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn ssse3_px_neq_mask4<const HAS_ALPHA: bool>(
    diff: __m128i,
    rgb_mask: __m128i,
    zero: __m128i,
) -> u32 {
    let masked = if HAS_ALPHA {
        diff
    } else {
        _mm_and_si128(diff, rgb_mask)
    };
    let eq = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(masked, zero))) as u32;
    (!eq) & 0xF
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    let n = src.len();
    debug_assert_eq!(shadow.len(), n);
    let src_p = src.ptr();
    let dst_p = shadow.as_mut_ptr();
    let lim16 = n & !15;
    let lim4 = n & !3;
    let mut first = usize::MAX;
    let mut last_end = 0usize;
    // SAFETY: Caller guarantees SSSE3, `src_p` and `dst_p` are valid for
    // `n` `Vec4u8`s and non-overlapping, and all offsets remain `< n`.
    unsafe {
        let zero = _mm_setzero_si128();
        let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
        let mut i = 0usize;

        // 4-vector OR-screened scan (64 B = 16 px/iter). Keeps `s0..s3` in
        // XMM registers so a mismatch commits those exact loads without
        // ever re-reading `src_p` (TOCTOU-safe).
        while i < lim16 {
            let s0 = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let x0 = _mm_xor_si128(s0, _mm_loadu_si128(dst_p.add(i).cast::<__m128i>()));
            let s1 = _mm_loadu_si128(src_p.add(i + 4).cast::<__m128i>());
            let x1 = _mm_xor_si128(s1, _mm_loadu_si128(dst_p.add(i + 4).cast::<__m128i>()));
            let s2 = _mm_loadu_si128(src_p.add(i + 8).cast::<__m128i>());
            let x2 = _mm_xor_si128(s2, _mm_loadu_si128(dst_p.add(i + 8).cast::<__m128i>()));
            let s3 = _mm_loadu_si128(src_p.add(i + 12).cast::<__m128i>());
            let x3 = _mm_xor_si128(s3, _mm_loadu_si128(dst_p.add(i + 12).cast::<__m128i>()));
            let any = _mm_or_si128(_mm_or_si128(x0, x1), _mm_or_si128(x2, x3));
            if ssse3_px_neq_mask4::<HAS_ALPHA>(any, rgb_mask, zero) != 0 {
                let m0 = ssse3_px_neq_mask4::<HAS_ALPHA>(x0, rgb_mask, zero);
                let m1 = ssse3_px_neq_mask4::<HAS_ALPHA>(x1, rgb_mask, zero);
                let m2 = ssse3_px_neq_mask4::<HAS_ALPHA>(x2, rgb_mask, zero);
                let m3 = ssse3_px_neq_mask4::<HAS_ALPHA>(x3, rgb_mask, zero);
                if m0 != 0 {
                    _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), s0);
                }
                if m1 != 0 {
                    _mm_storeu_si128(dst_p.add(i + 4).cast::<__m128i>(), s1);
                }
                if m2 != 0 {
                    _mm_storeu_si128(dst_p.add(i + 8).cast::<__m128i>(), s2);
                }
                if m3 != 0 {
                    _mm_storeu_si128(dst_p.add(i + 12).cast::<__m128i>(), s3);
                }
                let mask16 = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
                debug_assert_ne!(mask16, 0);
                if first == usize::MAX {
                    first = i + mask16.trailing_zeros() as usize;
                }
                last_end = i + (32 - mask16.leading_zeros() as usize);
            }
            i += 16;
        }

        while i < lim4 {
            let s = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
            let diff = _mm_xor_si128(s, _mm_loadu_si128(dst_p.add(i).cast::<__m128i>()));
            let neq = ssse3_px_neq_mask4::<HAS_ALPHA>(diff, rgb_mask, zero);
            if neq != 0 {
                _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), s);
                if first == usize::MAX {
                    first = i + neq.trailing_zeros() as usize;
                }
                last_end = i + (32 - neq.leading_zeros() as usize);
            }
            i += 4;
        }
        for j in lim4..n {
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn copy_and_scan_row_impl<const HAS_ALPHA: bool>(
    src: *const u8,
    dst: *mut u8,
    n_px: usize,
    first_word: u32,
) -> (bool, bool) {
    let lim = (n_px / 4) * 4;
    // SAFETY: Caller guarantees SSSE3, `src` readable and `dst` writable
    // for `n_px * 4` bytes and non-overlapping.
    unsafe {
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let first_vec = _mm_set1_epi32(first_word as i32);
        let mut dacc = _mm_setzero_si128();
        let mut aand = _mm_set1_epi8(-1);
        let mut i = 0usize;
        while i < lim {
            let off = i * 4;
            let r = _mm_loadu_si128(src.add(off).cast());
            _mm_storeu_si128(dst.add(off).cast(), r);
            let m = if HAS_ALPHA {
                r
            } else {
                _mm_or_si128(r, alpha_mask)
            };
            dacc = _mm_or_si128(dacc, _mm_xor_si128(m, first_vec));
            if HAS_ALPHA {
                aand = _mm_and_si128(aand, m);
            }
            i += 4;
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
        let solid = tail_diff == 0
            && _mm_movemask_epi8(_mm_cmpeq_epi8(dacc, _mm_setzero_si128())) == 0xFFFF;
        let opaque = !HAS_ALPHA
            || ((tail_alpha & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32
                && (_mm_movemask_epi8(_mm_cmpeq_epi8(aand, _mm_set1_epi8(-1))) & 0x8888) == 0x8888);
        (solid, opaque)
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn validate_palette_indices_impl(n_colors: usize, packed: &[u8]) -> bool {
    let len = packed.len();
    // SAFETY: Caller guarantees SSSE3 and all loads stay in `0..len`.
    unsafe {
        let zero = _mm_setzero_si128();
        if n_colors == 3 {
            let lim = (len / 16) * 16;
            let mut acc = zero;
            let mut i = 0usize;
            while i < lim {
                let v = _mm_loadu_si128(packed.as_ptr().add(i).cast());
                acc = _mm_or_si128(acc, _mm_and_si128(v, _mm_srli_epi16::<1>(v)));
                i += 16;
            }
            let masked = _mm_and_si128(acc, _mm_set1_epi8(0x55));
            if _mm_movemask_epi8(_mm_cmpeq_epi8(masked, zero)) != 0xFFFF {
                return false;
            }
            validate_palette_indices_scalar(3, &packed[lim..])
        } else if (5..16).contains(&n_colors) {
            let lim = (len / 16) * 16;
            let mask_0f = _mm_set1_epi8(0x0F);
            let mut max_lo = zero;
            let mut max_hi = zero;
            let mut i = 0usize;
            while i < lim {
                let v = _mm_loadu_si128(packed.as_ptr().add(i).cast());
                max_lo = _mm_max_epu8(max_lo, _mm_and_si128(v, mask_0f));
                max_hi = _mm_max_epu8(max_hi, _mm_andnot_si128(mask_0f, v));
                i += 16;
            }
            let combined = _mm_max_epu8(max_lo, _mm_srli_epi16::<4>(max_hi));
            let excess = _mm_subs_epu8(combined, _mm_set1_epi8((n_colors - 1) as i8));
            if _mm_movemask_epi8(_mm_cmpeq_epi8(excess, zero)) != 0xFFFF {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[lim..])
        } else if (17..MAX_PALETTE_COLORS).contains(&n_colors) {
            let lim = (len / 16) * 16;
            let mut max_v = zero;
            let mut i = 0usize;
            while i < lim {
                max_v = _mm_max_epu8(max_v, _mm_loadu_si128(packed.as_ptr().add(i).cast()));
                i += 16;
            }
            let excess = _mm_subs_epu8(max_v, _mm_set1_epi8((n_colors - 1) as i8));
            if _mm_movemask_epi8(_mm_cmpeq_epi8(excess, zero)) != 0xFFFF {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[lim..])
        } else {
            true
        }
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn pack_palette_indices_impl(indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    debug_assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    }
    // SAFETY: Caller guarantees SSSE3 and `packed.len() >= out_len`.
    unsafe {
        let src = indices.as_ptr();
        let dst = packed.as_mut_ptr();
        if n_colors <= 2 {
            let lim = (n / 16) * 16;
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v = _mm_loadu_si128(src.add(i).cast());
                let mask = _mm_movemask_epi8(_mm_slli_epi16::<7>(v)) as u16;
                dst.add(oi).cast::<u16>().write_unaligned(mask.to_le());
                i += 16;
                oi += 2;
            }
            if lim < n {
                pack_palette_indices_scalar(&indices[lim..], 2, &mut packed[oi..]);
            }
        } else if n_colors <= 4 {
            let lim = (n / 16) * 16;
            let mask3 = _mm_set1_epi8(3);
            let mul1 = _mm_set1_epi16(0x0401);
            let mul2 = _mm_set1_epi32(0x0010_0001);
            let shuf = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v = _mm_and_si128(_mm_loadu_si128(src.add(i).cast()), mask3);
                let t1 = _mm_maddubs_epi16(v, mul1);
                let t2 = _mm_madd_epi16(t1, mul2);
                let pk = _mm_shuffle_epi8(t2, shuf);
                dst.add(oi)
                    .cast::<u32>()
                    .write_unaligned((_mm_cvtsi128_si32(pk) as u32).to_le());
                i += 16;
                oi += 4;
            }
            if lim < n {
                pack_palette_indices_scalar(&indices[lim..], 4, &mut packed[oi..]);
            }
        } else if n_colors <= 16 {
            let lim = (n / 32) * 32;
            let mask_0f = _mm_set1_epi8(0x0F);
            let mul16 = _mm_set1_epi16(0x1001);
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v0 = _mm_and_si128(_mm_loadu_si128(src.add(i).cast()), mask_0f);
                let v1 = _mm_and_si128(_mm_loadu_si128(src.add(i + 16).cast()), mask_0f);
                let t0 = _mm_maddubs_epi16(v0, mul16);
                let t1 = _mm_maddubs_epi16(v1, mul16);
                _mm_storeu_si128(dst.add(oi).cast(), _mm_packus_epi16(t0, t1));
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
    debug_assert!(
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
        debug_assert_eq!(pos & 7, 0);
        let mut bi = pos >> 3;
        let end = if STREAM { tw } else { x + ((tw - x) / 8) * 8 };
        // SAFETY: Caller guarantees SSSE3, `packed` bounds, and 16-byte
        // alignment on `dst` when `STREAM` is `true`.
        unsafe {
            let vc0 = _mm_set1_epi32(u32::from_le_bytes([c0.0, c0.1, c0.2, c0.3]) as i32);
            let vc1 = _mm_set1_epi32(u32::from_le_bytes([c1.0, c1.1, c1.2, c1.3]) as i32);
            let xdiff = _mm_xor_si128(vc0, vc1);
            let bits_lo = _mm_setr_epi32(1, 2, 4, 8);
            let bits_hi = _mm_setr_epi32(16, 32, 64, 128);
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end {
                let b = _mm_set1_epi32(i32::from(*src.add(bi)));
                let m0 = _mm_cmpeq_epi32(_mm_and_si128(b, bits_lo), bits_lo);
                let m1 = _mm_cmpeq_epi32(_mm_and_si128(b, bits_hi), bits_hi);
                let p0 = _mm_xor_si128(vc0, _mm_and_si128(m0, xdiff));
                let p1 = _mm_xor_si128(vc0, _mm_and_si128(m1, xdiff));
                let p = out.add(x).cast::<__m128i>();
                if STREAM {
                    _mm_stream_si128(p, p0);
                    _mm_stream_si128(p.add(1), p1);
                } else {
                    _mm_storeu_si128(p, p0);
                    _mm_storeu_si128(p.add(1), p1);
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn store_16_indexed_bgra<const STREAM: bool>(
    b_lut: __m128i,
    g_lut: __m128i,
    r_lut: __m128i,
    a_lut: __m128i,
    idx: __m128i,
    out_p: *mut __m128i,
) {
    // SAFETY: Caller guarantees SSSE3, `out_p` writable for 64 bytes, and
    // 16-byte alignment when `STREAM` is `true`.
    unsafe {
        let b = _mm_shuffle_epi8(b_lut, idx);
        let g = _mm_shuffle_epi8(g_lut, idx);
        let r = _mm_shuffle_epi8(r_lut, idx);
        let a = _mm_shuffle_epi8(a_lut, idx);
        let bg_lo = _mm_unpacklo_epi8(b, g);
        let bg_hi = _mm_unpackhi_epi8(b, g);
        let ra_lo = _mm_unpacklo_epi8(r, a);
        let ra_hi = _mm_unpackhi_epi8(r, a);
        let p0 = _mm_unpacklo_epi16(bg_lo, ra_lo);
        let p1 = _mm_unpackhi_epi16(bg_lo, ra_lo);
        let p2 = _mm_unpacklo_epi16(bg_hi, ra_hi);
        let p3 = _mm_unpackhi_epi16(bg_hi, ra_hi);
        if STREAM {
            _mm_stream_si128(out_p, p0);
            _mm_stream_si128(out_p.add(1), p1);
            _mm_stream_si128(out_p.add(2), p2);
            _mm_stream_si128(out_p.add(3), p3);
        } else {
            _mm_storeu_si128(out_p, p0);
            _mm_storeu_si128(out_p.add(1), p1);
            _mm_storeu_si128(out_p.add(2), p2);
            _mm_storeu_si128(out_p.add(3), p3);
        }
    }
}

#[target_feature(enable = "ssse3")]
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
            || ((dst.as_mut_ptr() as usize).is_multiple_of(16)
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
        // SAFETY: Caller guarantees SSSE3, `packed` bounds, and 16-byte
        // alignment on `dst` when `STREAM` is `true`.
        unsafe {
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
                let w = u32::from_le(src.add(bi).cast::<u32>().read_unaligned());
                let v = _mm_cvtsi32_si128(w as i32);
                let p0 = _mm_and_si128(v, mask3);
                let p1 = _mm_and_si128(_mm_srli_epi16::<2>(v), mask3);
                let p2 = _mm_and_si128(_mm_srli_epi16::<4>(v), mask3);
                let p3 = _mm_and_si128(_mm_srli_epi16::<6>(v), mask3);
                let idx = _mm_unpacklo_epi16(_mm_unpacklo_epi8(p0, p1), _mm_unpacklo_epi8(p2, p3));
                store_16_indexed_bgra::<STREAM>(
                    b_lut,
                    g_lut,
                    r_lut,
                    a_lut,
                    idx,
                    out.add(x).cast::<__m128i>(),
                );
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

#[target_feature(enable = "ssse3")]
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
            || ((dst.as_mut_ptr() as usize).is_multiple_of(16)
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
        // SAFETY: Caller guarantees SSSE3, `packed` bounds, and 16-byte
        // alignment on `dst` when `STREAM` is `true`.
        unsafe {
            let b_lut = _mm_loadu_si128(lut.b.as_ptr().cast());
            let g_lut = _mm_loadu_si128(lut.g.as_ptr().cast());
            let r_lut = _mm_loadu_si128(lut.r.as_ptr().cast());
            let a_lut = _mm_loadu_si128(lut.a.as_ptr().cast());
            let mask_0f = _mm_set1_epi8(0x0F);
            let src = packed.as_ptr();
            let out = dst.as_mut_ptr();
            while x < end {
                let raw64 = _mm_loadl_epi64(src.add(bi).cast());
                let lo = _mm_and_si128(raw64, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw64), mask_0f);
                let idx = _mm_unpacklo_epi8(lo, hi);
                store_16_indexed_bgra::<STREAM>(
                    b_lut,
                    g_lut,
                    r_lut,
                    a_lut,
                    idx,
                    out.add(x).cast::<__m128i>(),
                );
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn decode_palette_8bpp_row_impl<const STREAM: bool>(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    debug_assert_eq!(packed_row.len(), tw);
    debug_assert!(
        !STREAM || ((dst.as_mut_ptr() as usize).is_multiple_of(16) && tw.is_multiple_of(16))
    );
    let lim = if STREAM { tw } else { (tw / 4) * 4 };
    // SAFETY: Caller guarantees SSSE3, `packed_row.len() == tw`, and 16-byte
    // alignment on `dst` when `STREAM` is `true`.
    unsafe {
        let src = packed_row.as_ptr();
        let out = dst.as_mut_ptr();
        let mut x = 0usize;
        while x < lim {
            let w = u32::from_le(src.add(x).cast::<u32>().read_unaligned());
            let q0 = u64::from(lut[(w & 0xFF) as usize])
                | (u64::from(lut[((w >> 8) & 0xFF) as usize]) << 32);
            let q1 = u64::from(lut[((w >> 16) & 0xFF) as usize])
                | (u64::from(lut[(w >> 24) as usize]) << 32);
            if STREAM {
                _mm_stream_si128(
                    out.add(x).cast::<__m128i>(),
                    _mm_set_epi64x(q1 as i64, q0 as i64),
                );
            } else {
                let p = out.add(x).cast::<u64>();
                p.write_unaligned(q0);
                p.add(1).write_unaligned(q1);
            }
            x += 4;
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
    /// Caller must have verified CPU support for `ssse3`.
    #[inline(always)]
    pub(super) unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

impl RowKernel for Kernel {
    const STREAM_ALIGN: usize = 16;

    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA>(src, dst_bgr, dst_alpha) }
    }

    #[inline(always)]
    fn row_sub3_forward_and_sads(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_sub3_forward_and_sads_impl(cur, dst) }
    }

    #[inline(always)]
    fn row_up_forward_and_sads_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_up_forward_and_sads_all4_impl(cur, prev, dst_up) }
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_sub3_forward_impl(src, dst) }
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_sub3_forward_in_place_impl(buf) }
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_sub3_inverse_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_up_inverse_impl(src, prev, dst) }
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // 16-byte alignment on `dst` when `STREAM` is `true`.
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // 16-byte alignment on `dst` when `STREAM` is `true`.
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // 16-byte alignment on `dst` when `STREAM` is `true`.
        unsafe { splat_row_impl::<STREAM>(dst, pixel) }
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // 16-byte alignment and 16-pixel multiple length.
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // 16-byte alignment on `dst` when `STREAM` is `true`.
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
        // SAFETY: `self` witnesses `ssse3` support, and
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
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { is_constant_plane_impl(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_sub1_forward_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_up_forward_impl(cur, prev, dst) }
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `ssse3` support.
        unsafe { row_sub1_inverse_impl(src, dst) }
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `self` witnesses `ssse3` support.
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
        // SAFETY: `self` witnesses `ssse3` support, and caller upholds
        // pointer bounds and non-overlapping invariants.
        unsafe { copy_and_scan_row_impl::<HAS_ALPHA>(src, dst, n_px, first_word) }
    }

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
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: `self` witnesses SSSE3; caller guarantees non-overlapping ranges.
        unsafe { copy_bytes_stream_impl(src, dst, len) }
    }

    #[inline(always)]
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
        // SAFETY: `self` witnesses SSSE3; caller guarantees `row_ptr` valid for `tw >= 2`.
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
        // SAFETY: `self` witnesses SSSE3; caller upholds band bounds invariants.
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

impl_finish_active_row_band_aes!("ssse3", "ssse3,aes");

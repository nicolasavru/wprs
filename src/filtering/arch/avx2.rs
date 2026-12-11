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
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_cvtsi64_si128;
use std::arch::x86_64::_mm_cvtsi128_si32;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_set_epi8;
use std::arch::x86_64::_mm_set1_epi8;
use std::arch::x86_64::_mm_setzero_si128;
use std::arch::x86_64::_mm_sfence;
use std::arch::x86_64::_mm_shuffle_epi8;
use std::arch::x86_64::_mm_slli_si128;
use std::arch::x86_64::_mm_srli_si128;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm256_abs_epi8;
use std::arch::x86_64::_mm256_add_epi8;
use std::arch::x86_64::_mm256_add_epi64;
use std::arch::x86_64::_mm256_alignr_epi8;
use std::arch::x86_64::_mm256_castsi256_si128;
use std::arch::x86_64::_mm256_extracti128_si256;
use std::arch::x86_64::_mm256_loadu_si256;
use std::arch::x86_64::_mm256_or_si256;
use std::arch::x86_64::_mm256_permute2x128_si256;
use std::arch::x86_64::_mm256_sad_epu8;
use std::arch::x86_64::_mm256_set_epi8;
use std::arch::x86_64::_mm256_set_m128i;
use std::arch::x86_64::_mm256_set1_epi32;
use std::arch::x86_64::_mm256_setzero_si256;
use std::arch::x86_64::_mm256_shuffle_epi8;
use std::arch::x86_64::_mm256_slli_si256;
use std::arch::x86_64::_mm256_storeu_si256;
use std::arch::x86_64::_mm256_stream_si256;
use std::arch::x86_64::_mm256_sub_epi8;
use std::mem::MaybeUninit;

use super::simd_bytes;
use super::simd_bytes::Avx2Bytes;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::RowDiffKernel;
use crate::vec4u8::Vec4u8;

#[target_feature(enable = "avx2")]
#[inline]
fn hsum_epi64(acc: __m256i) -> u64 {
    let mut tmp = [0u64; 4];
    // SAFETY: `tmp` is 32 bytes and this function enables AVX2.
    unsafe {
        _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), acc);
    }
    tmp[0] + tmp[1] + tmp[2] + tmp[3]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bgra_to_subgreen_bgr3_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    dst_bgr: &mut [u8],
    dst_alpha: &mut [u8],
) {
    let tw = src.len();
    assert_eq!(dst_bgr.len(), tw * 3);
    assert!(!HAS_ALPHA || dst_alpha.len() == tw);

    // Each 8-pixel iteration writes 16 bytes at `di` and 16 bytes at `di + 12`
    // (reaching `di + 28`). Stopping at `lim <= tw - 2` ensures `di + 28 <= tw * 3`
    // with zero out-of-row writes and no slack bytes required.
    let lim = if tw >= 10 { ((tw - 2) / 8) * 8 } else { 0 };
    let mut x = 0usize;
    let mut di = 0usize;

    // SAFETY: Caller guarantees AVX2; `x + 8 <= tw` and `di + 28 <= dst_bgr.len()`
    // for all iterations `x < lim`.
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

        while x < lim {
            let v = _mm256_loadu_si256(src.ptr().add(x).cast::<__m256i>());
            let g = _mm256_shuffle_epi8(v, shuf_g);
            let sg = _mm256_sub_epi8(v, g);
            let pk = _mm256_shuffle_epi8(sg, pack12);
            _mm_storeu_si128(
                dst_bgr.as_mut_ptr().add(di).cast::<__m128i>(),
                _mm256_castsi256_si128(pk),
            );
            _mm_storeu_si128(
                dst_bgr.as_mut_ptr().add(di + 12).cast::<__m128i>(),
                _mm256_extracti128_si256::<1>(pk),
            );
            if HAS_ALPHA {
                let a_pk = _mm256_shuffle_epi8(v, shuf_a);
                let a_lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(a_pk)) as u32;
                let a_hi = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(a_pk)) as u32;
                dst_alpha[x..x + 4].copy_from_slice(&a_lo.to_le_bytes());
                dst_alpha[x + 4..x + 8].copy_from_slice(&a_hi.to_le_bytes());
            }
            x += 8;
            di += 24;
        }
    }

    for (off, bgr) in dst_bgr[lim * 3..]
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        let i = lim + off;
        // SAFETY: `i < tw == src.len()`.
        let px = unsafe { src.ptr().add(i).read() };
        bgr[0] = px.0.wrapping_sub(px.1);
        bgr[1] = px.1;
        bgr[2] = px.2.wrapping_sub(px.1);
        if HAS_ALPHA {
            dst_alpha[i] = px.3;
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sad_signed_bytes_impl(data: &[u8]) -> u64 {
    let lim = (data.len() / 32) * 32;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= data.len()`.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < lim {
            let v = _mm256_loadu_si256(data.as_ptr().add(i).cast::<__m256i>());
            let ab = _mm256_abs_epi8(v);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(ab, zero));
            i += 32;
        }
        sum += hsum_epi64(acc);
    }
    for &b in &data[lim..] {
        sum += u64::from((b as i8).unsigned_abs());
    }
    sum
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub3_forward_sad_impl(src: &[u8], dst: &mut [u8]) -> u64 {
    let len = src.len();
    assert_eq!(dst.len(), len);
    let lim = (len / 32) * 32;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= len`.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let mut prev = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < lim {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
            let prev_lane = _mm256_permute2x128_si256::<0x21>(prev, v);
            let shifted = _mm256_alignr_epi8::<13>(v, prev_lane);
            let diff = _mm256_sub_epi8(v, shifted);
            prev = v;
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast::<__m256i>(), diff);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_abs_epi8(diff), zero));
            i += 32;
        }
        sum += hsum_epi64(acc);
    }
    for j in lim..len {
        let p = if j >= 3 { src[j - 3] } else { 0 };
        let d = src[j].wrapping_sub(p);
        dst[j] = d;
        sum += u64::from((d as i8).unsigned_abs());
    }
    sum
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_up_forward_sad_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
    let len = cur.len();
    assert_eq!(prev.len(), len);
    assert_eq!(dst.len(), len);
    let lim = (len / 32) * 32;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= len`.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < lim {
            let c = _mm256_loadu_si256(cur.as_ptr().add(i).cast::<__m256i>());
            let u = _mm256_loadu_si256(prev.as_ptr().add(i).cast::<__m256i>());
            let diff = _mm256_sub_epi8(c, u);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast::<__m256i>(), diff);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_abs_epi8(diff), zero));
            i += 32;
        }
        sum += hsum_epi64(acc);
    }
    for j in lim..len {
        let d = cur[j].wrapping_sub(prev[j]);
        dst[j] = d;
        sum += u64::from((d as i8).unsigned_abs());
    }
    sum
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_subup3_forward_sad_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
    let len = cur.len();
    assert_eq!(prev.len(), len);
    assert_eq!(dst.len(), len);
    let lim = (len / 32) * 32;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees AVX2 and `i + 32 <= len`.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        let mut prev_up = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < lim {
            let c = _mm256_loadu_si256(cur.as_ptr().add(i).cast::<__m256i>());
            let u = _mm256_loadu_si256(prev.as_ptr().add(i).cast::<__m256i>());
            let up = _mm256_sub_epi8(c, u);
            let prev_lane = _mm256_permute2x128_si256::<0x21>(prev_up, up);
            let shifted = _mm256_alignr_epi8::<13>(up, prev_lane);
            let diff = _mm256_sub_epi8(up, shifted);
            prev_up = up;
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast::<__m256i>(), diff);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_abs_epi8(diff), zero));
            i += 32;
        }
        sum += hsum_epi64(acc);
    }
    for j in lim..len {
        let up = cur[j].wrapping_sub(prev[j]);
        let prev_u = if j >= 3 {
            cur[j - 3].wrapping_sub(prev[j - 3])
        } else {
            0
        };
        let d = up.wrapping_sub(prev_u);
        dst[j] = d;
        sum += u64::from((d as i8).unsigned_abs());
    }
    sum
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    assert_eq!(dst.len(), len);
    // Step by 12 bytes (4 RGB pixels) while guaranteeing 16-byte loads/stores
    // stay strictly inside `0..len` (`i + 16 <= len`).
    let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
    // SAFETY: AVX2 implies SSSE3; for `i < lim`, `i + 16 <= lim + 4 <= len`.
    unsafe {
        // Repeats pixel 3 (`bytes 9, 10, 11`) across all four 3-byte pixel slots.
        let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
        let mut prev_px = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim {
            let mut v = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, prev_px);
            prev_px = _mm_shuffle_epi8(v, shuf_last3);
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), v);
            i += 12;
        }
    }
    for j in lim..len {
        let p = if j >= 3 { dst[j - 3] } else { 0 };
        dst[j] = src[j].wrapping_add(p);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: Caller guarantees AVX2.
    unsafe { simd_bytes::row_up_inverse::<Avx2Bytes>(src, prev, dst) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    assert_eq!(src.len(), len);
    assert_eq!(prev.len(), len);
    assert_eq!(dst.len(), len);
    assert!(len.is_multiple_of(3));
    let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
    // SAFETY: AVX2 implies SSSE3; for `i < lim`, `i + 16 <= lim + 4 <= len`.
    unsafe {
        let shuf_last3 = _mm_set_epi8(9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9, 11, 10, 9);
        let mut prev_px = _mm_setzero_si128();
        let mut i = 0usize;
        while i < lim {
            let mut v = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, prev_px);
            prev_px = _mm_shuffle_epi8(v, shuf_last3);
            let u = _mm_loadu_si128(prev.as_ptr().add(i).cast::<__m128i>());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_add_epi8(v, u),
            );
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn subgreen_bgr3_to_bgra_impl<const STREAM: bool, const CONST_ALPHA: bool>(
    src_bgr: &[u8],
    alpha_row: &[u8],
    const_alpha: u8,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    assert_eq!(src_bgr.len(), tw * 3);
    assert!(CONST_ALPHA || alpha_row.len() == tw);
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(32));

    let full8 = (tw / 8) * 8;
    let lim = if tw >= 10 { ((tw - 2) / 8) * 8 } else { 0 };
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees AVX2; `si + 28 <= src_bgr.len()` inside the
    // main loop, the optional final 8-pixel block reads `si..si + 24 <= src_bgr.len()`,
    // and caller upholds 32-byte alignment on `dst` when `STREAM` is `true`.
    unsafe {
        let shuf_g = _mm256_set_epi8(
            -1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1, -1, 13, -1, 13, -1, 9, -1, 9,
            -1, 5, -1, 5, -1, 1, -1, 1,
        );
        let unpack12 = _mm256_set_epi8(
            -1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0, -1, 11, 10, 9, -1, 8, 7, 6, -1,
            5, 4, 3, -1, 2, 1, 0,
        );
        let const_alpha_vec = _mm256_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let shuf_a_lo = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);
        let shuf_a_hi = _mm_set_epi8(7, -1, -1, -1, 6, -1, -1, -1, 5, -1, -1, -1, 4, -1, -1, -1);

        while x < lim {
            let lo = _mm_loadu_si128(src_bgr.as_ptr().add(si).cast::<__m128i>());
            let hi = _mm_loadu_si128(src_bgr.as_ptr().add(si + 12).cast::<__m128i>());
            let v = _mm256_set_m128i(hi, lo);
            let sg = _mm256_shuffle_epi8(v, unpack12);
            let g = _mm256_shuffle_epi8(sg, shuf_g);
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a64 =
                    _mm_cvtsi64_si128(i64::from_le_bytes(alpha_row[x..x + 8].try_into().unwrap()));
                _mm256_set_m128i(
                    _mm_shuffle_epi8(a64, shuf_a_hi),
                    _mm_shuffle_epi8(a64, shuf_a_lo),
                )
            };
            let bgra = _mm256_or_si256(_mm256_add_epi8(sg, g), alpha_vec);
            let p = dst.as_mut_ptr().add(x).cast::<__m256i>();
            if STREAM {
                _mm256_stream_si256(p, bgra);
            } else {
                _mm256_storeu_si256(p, bgra);
            }
            x += 8;
            si += 24;
        }
        if x < full8 {
            // Final 8-pixel block: load `si + 8..si + 24` in bounds and shift
            // right 4 bytes so lanes `0..12` hold `si + 12..si + 24`, keeping
            // `STREAM` rows 100% non-temporal with zero WC/cached split.
            let lo = _mm_loadu_si128(src_bgr.as_ptr().add(si).cast::<__m128i>());
            let hi = _mm_srli_si128::<4>(_mm_loadu_si128(
                src_bgr.as_ptr().add(si + 8).cast::<__m128i>(),
            ));
            let v = _mm256_set_m128i(hi, lo);
            let sg = _mm256_shuffle_epi8(v, unpack12);
            let g = _mm256_shuffle_epi8(sg, shuf_g);
            let alpha_vec = if CONST_ALPHA {
                const_alpha_vec
            } else {
                let a64 =
                    _mm_cvtsi64_si128(i64::from_le_bytes(alpha_row[x..x + 8].try_into().unwrap()));
                _mm256_set_m128i(
                    _mm_shuffle_epi8(a64, shuf_a_hi),
                    _mm_shuffle_epi8(a64, shuf_a_lo),
                )
            };
            let bgra = _mm256_or_si256(_mm256_add_epi8(sg, g), alpha_vec);
            let p = dst.as_mut_ptr().add(x).cast::<__m256i>();
            if STREAM {
                _mm256_stream_si256(p, bgra);
            } else {
                _mm256_storeu_si256(p, bgra);
            }
        }
    }

    for i in full8..tw {
        let s = i * 3;
        let g = src_bgr[s + 1];
        let a = if CONST_ALPHA {
            const_alpha
        } else {
            alpha_row[i]
        };
        dst[i].write(Vec4u8(
            src_bgr[s].wrapping_add(g),
            g,
            src_bgr[s + 2].wrapping_add(g),
            a,
        ));
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(32));
    // SAFETY: Caller guarantees AVX2 and 32-byte alignment when `STREAM` is `true`.
    unsafe { simd_bytes::splat_row::<Avx2Bytes, STREAM>(dst, pixel) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    // SAFETY: Caller guarantees AVX2, 32-byte alignment, and 16-pixel multiple length.
    unsafe { simd_bytes::copy_row_stream::<Avx2Bytes>(src, dst) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    // SAFETY: Caller guarantees AVX2.
    unsafe { simd_bytes::is_constant_plane::<Avx2Bytes>(data) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub1_forward_impl(src: &[u8], dst: &mut [u8]) {
    // SAFETY: Caller guarantees AVX2.
    unsafe { simd_bytes::row_sub1_forward::<Avx2Bytes>(src, dst) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: Caller guarantees AVX2.
    unsafe { simd_bytes::row_up_forward::<Avx2Bytes>(cur, prev, dst) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    assert_eq!(dst.len(), len);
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
unsafe fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: Caller guarantees AVX2.
    unsafe { simd_bytes::diff_and_update_row::<Avx2Bytes, HAS_ALPHA>(src, shadow) }
}

/// Zero-sized capability token witnessing runtime-verified AVX2 CPU support.
#[derive(Copy, Clone)]
pub(super) struct Kernel;

impl Kernel {
    /// # Safety
    /// Caller must only invoke this after verifying AVX2 CPU support.
    #[inline(always)]
    pub(super) unsafe fn new_unchecked() -> Self {
        Self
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
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses AVX2 support.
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
        // SAFETY: `Kernel` witnesses `avx2` support, and caller upholds pointer
        // bounds and non-overlapping invariants.
        unsafe { simd_bytes::copy_and_scan_row::<Avx2Bytes, HAS_ALPHA>(src, dst, n_px, first_word) }
    }

    #[inline(always)]
    fn fence_stream(self) {
        // SAFETY: `_mm_sfence` is baseline SSE (mandatory on all x86_64 CPUs).
        unsafe { _mm_sfence() };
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
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA>(src, dst_bgr, dst_alpha) };
    }

    #[inline(always)]
    fn sad_signed_bytes(self, data: &[u8]) -> u64 {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { sad_signed_bytes_impl(data) }
    }

    #[inline(always)]
    fn row_sub3_forward_sad(self, src: &[u8], dst: &mut [u8]) -> u64 {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_sub3_forward_sad_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_forward_sad(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_up_forward_sad_impl(cur, prev, dst) }
    }

    #[inline(always)]
    fn row_subup3_forward_sad(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
        // SAFETY: `Kernel` witnesses AVX2 support.
        unsafe { row_subup3_forward_sad_impl(cur, prev, dst) }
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
            subgreen_bgr3_to_bgra_impl::<STREAM, CONST_ALPHA>(src_bgr, alpha_row, const_alpha, dst)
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
        unsafe { row_sub1_forward_impl(src, dst) };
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

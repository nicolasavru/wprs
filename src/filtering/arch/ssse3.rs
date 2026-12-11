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

//! SSSE3 (128-bit) x86_64 row kernels for direct 3-byte `SubGreen(BGR)` AoS filtering.

use std::arch::x86_64::__m128i;
use std::arch::x86_64::_mm_abs_epi8;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_add_epi64;
use std::arch::x86_64::_mm_alignr_epi8;
use std::arch::x86_64::_mm_and_si128;
use std::arch::x86_64::_mm_cmpeq_epi8;
use std::arch::x86_64::_mm_cvtsi32_si128;
use std::arch::x86_64::_mm_cvtsi128_si32;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_movemask_epi8;
use std::arch::x86_64::_mm_or_si128;
use std::arch::x86_64::_mm_sad_epu8;
use std::arch::x86_64::_mm_set_epi8;
use std::arch::x86_64::_mm_set1_epi8;
use std::arch::x86_64::_mm_set1_epi32;
use std::arch::x86_64::_mm_setzero_si128;
use std::arch::x86_64::_mm_sfence;
use std::arch::x86_64::_mm_shuffle_epi8;
use std::arch::x86_64::_mm_slli_si128;
use std::arch::x86_64::_mm_srli_si128;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_stream_si128;
use std::arch::x86_64::_mm_sub_epi8;
use std::arch::x86_64::_mm_xor_si128;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
use crate::vec4u8::Vec4u8;

#[inline]
fn hsum_epi64_128(acc: __m128i) -> u64 {
    let mut tmp = [0u64; 2];
    // SAFETY: `tmp` is 16 bytes and SSE2 is statically enabled.
    unsafe {
        _mm_storeu_si128(tmp.as_mut_ptr().cast::<__m128i>(), acc);
    }
    tmp[0] + tmp[1]
}

pub(crate) struct Kernel;

impl RowKernel for Kernel {
    const STREAM_ALIGN: usize = 16;

    #[inline]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        let tw = src.len();
        debug_assert_eq!(dst_bgr.len(), tw * 3);
        debug_assert!(!HAS_ALPHA || dst_alpha.len() == tw);

        // Each 4-pixel iteration stores 16 bytes at `di = x * 3`, reaching `di + 16`.
        // Stopping at `lim <= tw - 2` ensures `di + 16 <= tw * 3`.
        let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
        let mut x = 0usize;
        let mut di = 0usize;

        // SAFETY: SSSE3 is statically enabled; `x + 4 <= tw` and `di + 16 <= dst_bgr.len()`.
        unsafe {
            let shuf_g = _mm_set_epi8(-1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1);
            let pack12 = _mm_set_epi8(-1, -1, -1, -1, 14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0);
            let shuf_a = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15, 11, 7, 3);

            while x < lim {
                let v = _mm_loadu_si128(src.ptr().add(x).cast::<__m128i>());
                let g = _mm_shuffle_epi8(v, shuf_g);
                let sg = _mm_sub_epi8(v, g);
                let pk = _mm_shuffle_epi8(sg, pack12);
                _mm_storeu_si128(dst_bgr.as_mut_ptr().add(di).cast::<__m128i>(), pk);
                if HAS_ALPHA {
                    let a = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, shuf_a)) as u32;
                    dst_alpha[x..x + 4].copy_from_slice(&a.to_le_bytes());
                }
                x += 4;
                di += 12;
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

    #[inline]
    fn sad_signed_bytes(data: &[u8]) -> u64 {
        let lim = (data.len() / 16) * 16;
        let mut sum = 0u64;
        // SAFETY: SSSE3 is statically enabled and `i + 16 <= data.len()`.
        unsafe {
            let zero = _mm_setzero_si128();
            let mut acc = _mm_setzero_si128();
            let mut i = 0usize;
            while i < lim {
                let v = _mm_loadu_si128(data.as_ptr().add(i).cast::<__m128i>());
                acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_abs_epi8(v), zero));
                i += 16;
            }
            sum += hsum_epi64_128(acc);
        }
        for &b in &data[lim..] {
            sum += u64::from((b as i8).unsigned_abs());
        }
        sum
    }

    #[inline]
    fn row_sub3_forward_sad(src: &[u8], dst: &mut [u8]) -> u64 {
        let len = src.len();
        debug_assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        let mut sum = 0u64;
        // SAFETY: SSSE3 is statically enabled and `i + 16 <= len`.
        unsafe {
            let zero = _mm_setzero_si128();
            let mut acc = _mm_setzero_si128();
            let mut prev = _mm_setzero_si128();
            let mut i = 0usize;
            while i < lim {
                let v = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
                let shifted = _mm_alignr_epi8::<13>(v, prev);
                let diff = _mm_sub_epi8(v, shifted);
                prev = v;
                _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), diff);
                acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_abs_epi8(diff), zero));
                i += 16;
            }
            sum += hsum_epi64_128(acc);
        }
        for j in lim..len {
            let p = if j >= 3 { src[j - 3] } else { 0 };
            let d = src[j].wrapping_sub(p);
            dst[j] = d;
            sum += u64::from((d as i8).unsigned_abs());
        }
        sum
    }

    #[inline]
    fn row_up_forward_sad(cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
        let len = cur.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        let mut sum = 0u64;
        // SAFETY: SSSE3 is statically enabled and `i + 16 <= len`.
        unsafe {
            let zero = _mm_setzero_si128();
            let mut acc = _mm_setzero_si128();
            let mut i = 0usize;
            while i < lim {
                let c = _mm_loadu_si128(cur.as_ptr().add(i).cast::<__m128i>());
                let u = _mm_loadu_si128(prev.as_ptr().add(i).cast::<__m128i>());
                let diff = _mm_sub_epi8(c, u);
                _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), diff);
                acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_abs_epi8(diff), zero));
                i += 16;
            }
            sum += hsum_epi64_128(acc);
        }
        for j in lim..len {
            let d = cur[j].wrapping_sub(prev[j]);
            dst[j] = d;
            sum += u64::from((d as i8).unsigned_abs());
        }
        sum
    }

    #[inline]
    fn row_subup3_forward_sad(cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
        let len = cur.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        let mut sum = 0u64;
        // SAFETY: SSSE3 is statically enabled and `i + 16 <= len`.
        unsafe {
            let zero = _mm_setzero_si128();
            let mut acc = _mm_setzero_si128();
            let mut prev_up = _mm_setzero_si128();
            let mut i = 0usize;
            while i < lim {
                let c = _mm_loadu_si128(cur.as_ptr().add(i).cast::<__m128i>());
                let u = _mm_loadu_si128(prev.as_ptr().add(i).cast::<__m128i>());
                let up = _mm_sub_epi8(c, u);
                let shifted = _mm_alignr_epi8::<13>(up, prev_up);
                let diff = _mm_sub_epi8(up, shifted);
                prev_up = up;
                _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), diff);
                acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_abs_epi8(diff), zero));
                i += 16;
            }
            sum += hsum_epi64_128(acc);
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

    #[inline]
    fn row_sub3_inverse(src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(dst.len(), len);
        let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
        // SAFETY: SSSE3 is statically enabled; for `i < lim`, `i + 16 <= lim + 4 <= len`.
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
                _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), v);
                i += 12;
            }
        }
        for j in lim..len {
            let p = if j >= 3 { dst[j - 3] } else { 0 };
            dst[j] = src[j].wrapping_add(p);
        }
    }

    #[inline]
    fn row_up_inverse(src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        // SAFETY: SSE2 is statically enabled and `i + 16 <= len`.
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

    #[inline]
    fn row_subup3_inverse(src: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        debug_assert!(len.is_multiple_of(3));
        let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
        // SAFETY: SSSE3 is statically enabled; for `i < lim`, `i + 16 <= lim + 4 <= len`.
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
        let mut acc = [0u8; 3];
        if lim >= 3 {
            for ch in 0..3 {
                acc[ch] = dst[lim - 3 + ch].wrapping_sub(prev[lim - 3 + ch]);
            }
        }
        for j in lim..len {
            let ch = j % 3;
            acc[ch] = acc[ch].wrapping_add(src[j]);
            dst[j] = acc[ch].wrapping_add(prev[j]);
        }
    }

    #[inline]
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [Vec4u8],
    ) {
        let tw = dst.len();
        debug_assert_eq!(src_bgr.len(), tw * 3);
        debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
        debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));

        let full4 = if tw >= 8 { (tw / 4) * 4 } else { 0 };
        let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
        let end = full4.max(lim);
        let mut x = 0usize;
        let mut si = 0usize;

        // SAFETY: SSSE3 is statically enabled; `si + 16 <= src_bgr.len()` inside `x < lim`,
        // and for the final 4-pixel block (`x >= 4`, `si >= 12`), `si - 4..si + 12` stays
        // in bounds and shifts right 4 bytes to align lanes `0..12`.
        unsafe {
            let shuf_g = _mm_set_epi8(-1, 13, -1, 13, -1, 9, -1, 9, -1, 5, -1, 5, -1, 1, -1, 1);
            let unpack12 = _mm_set_epi8(-1, 11, 10, 9, -1, 8, 7, 6, -1, 5, 4, 3, -1, 2, 1, 0);
            let const_alpha_vec = _mm_set1_epi32((u32::from(const_alpha) << 24) as i32);
            let shuf_a = _mm_set_epi8(3, -1, -1, -1, 2, -1, -1, -1, 1, -1, -1, -1, 0, -1, -1, -1);

            while x < lim {
                let v = _mm_loadu_si128(src_bgr.as_ptr().add(si).cast::<__m128i>());
                let sg = _mm_shuffle_epi8(v, unpack12);
                let g = _mm_shuffle_epi8(sg, shuf_g);
                let alpha_vec = if CONST_ALPHA {
                    const_alpha_vec
                } else {
                    let a32 = _mm_cvtsi32_si128(i32::from_le_bytes(
                        alpha_row[x..x + 4].try_into().unwrap(),
                    ));
                    _mm_shuffle_epi8(a32, shuf_a)
                };
                let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
                let p = dst.as_mut_ptr().add(x).cast::<__m128i>();
                if STREAM {
                    _mm_stream_si128(p, bgra);
                } else {
                    _mm_storeu_si128(p, bgra);
                }
                x += 4;
                si += 12;
            }
            if x < end {
                let v = _mm_srli_si128::<4>(_mm_loadu_si128(
                    src_bgr.as_ptr().add(si - 4).cast::<__m128i>(),
                ));
                let sg = _mm_shuffle_epi8(v, unpack12);
                let g = _mm_shuffle_epi8(sg, shuf_g);
                let alpha_vec = if CONST_ALPHA {
                    const_alpha_vec
                } else {
                    let a32 = _mm_cvtsi32_si128(i32::from_le_bytes(
                        alpha_row[x..x + 4].try_into().unwrap(),
                    ));
                    _mm_shuffle_epi8(a32, shuf_a)
                };
                let bgra = _mm_or_si128(_mm_add_epi8(sg, g), alpha_vec);
                let p = dst.as_mut_ptr().add(x).cast::<__m128i>();
                if STREAM {
                    _mm_stream_si128(p, bgra);
                } else {
                    _mm_storeu_si128(p, bgra);
                }
            }
        }

        for i in end..tw {
            let s = i * 3;
            let g = src_bgr[s + 1];
            let a = if CONST_ALPHA {
                const_alpha
            } else {
                alpha_row[i]
            };
            dst[i] = Vec4u8(
                src_bgr[s].wrapping_add(g),
                g,
                src_bgr[s + 2].wrapping_add(g),
                a,
            );
        }
    }

    #[inline]
    unsafe fn splat_row<const STREAM: bool>(dst: &mut [Vec4u8], pixel: Vec4u8) {
        debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));
        let lim = (dst.len() / 4) * 4;
        // SAFETY: SSE2 is statically enabled; each iteration writes 4 `Vec4u8` (16 bytes),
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
        dst[lim..].fill(pixel);
    }

    #[inline]
    fn is_constant_plane(data: &[u8]) -> Option<u8> {
        let first = *data.first()?;
        let lim = (data.len() / 16) * 16;
        // SAFETY: SSE2 is statically enabled and `i + 16 <= data.len()`.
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

    #[inline]
    fn row_sub1_forward(src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        // SAFETY: SSSE3 is statically enabled and `i + 16 <= len`.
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

    #[inline]
    fn row_up_forward(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let len = cur.len();
        debug_assert_eq!(prev.len(), len);
        debug_assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        // SAFETY: SSE2 is statically enabled and `i + 16 <= len`.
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

    #[inline]
    fn row_sub1_inverse(src: &[u8], dst: &mut [u8]) {
        let len = src.len();
        debug_assert_eq!(dst.len(), len);
        let lim = (len / 16) * 16;
        // SAFETY: SSSE3 is statically enabled and `i + 16 <= len`.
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

    #[inline]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> bool {
        let n = src.len();
        assert_eq!(shadow.len(), n);
        let src_p = src.ptr();
        let dst_p = shadow.as_mut_ptr();
        let lim = (n / 4) * 4;
        // SAFETY: SSE2/SSSE3 are statically enabled, `src_p` and `dst_p` are
        // valid for `n` `Vec4u8`s and non-overlapping, and `i + 4 <= n`.
        unsafe {
            let zero = _mm_setzero_si128();
            let rgb_mask = _mm_set1_epi32(0x00FF_FFFFu32 as i32);
            let mut i = 0usize;
            while i < lim {
                let s = _mm_loadu_si128(src_p.add(i).cast::<__m128i>());
                let d = _mm_loadu_si128(dst_p.add(i).cast::<__m128i>());
                let diff = _mm_xor_si128(s, d);
                let masked = if HAS_ALPHA {
                    diff
                } else {
                    _mm_and_si128(diff, rgb_mask)
                };
                if _mm_movemask_epi8(_mm_cmpeq_epi8(masked, zero)) != 0xFFFF {
                    _mm_storeu_si128(dst_p.add(i).cast::<__m128i>(), s);
                    if i + 4 < n {
                        src.split_at(i + 4)
                            .1
                            .copy_to_nonoverlapping(&mut shadow[i + 4..]);
                    }
                    return true;
                }
                i += 4;
            }
            for j in lim..n {
                let s = src_p.add(j).read();
                let d = dst_p.add(j).read();
                let differs = if HAS_ALPHA {
                    s != d
                } else {
                    s.0 != d.0 || s.1 != d.1 || s.2 != d.2
                };
                if differs {
                    dst_p.add(j).write(s);
                    if j + 1 < n {
                        src.split_at(j + 1)
                            .1
                            .copy_to_nonoverlapping(&mut shadow[j + 1..]);
                    }
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn fence_stream() {
        // SAFETY: `_mm_sfence` is baseline SSE (mandatory on all x86_64 CPUs).
        unsafe { _mm_sfence() };
    }
}

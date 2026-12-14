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
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_add_epi64;
use std::arch::x86_64::_mm_alignr_epi8;
use std::arch::x86_64::_mm_and_si128;
use std::arch::x86_64::_mm_cmpeq_epi32;
use std::arch::x86_64::_mm_cvtsi32_si128;
use std::arch::x86_64::_mm_cvtsi128_si32;
use std::arch::x86_64::_mm_loadl_epi64;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_madd_epi16;
use std::arch::x86_64::_mm_maddubs_epi16;
use std::arch::x86_64::_mm_movemask_epi8;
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
use std::arch::x86_64::_mm_slli_epi16;
use std::arch::x86_64::_mm_slli_si128;
use std::arch::x86_64::_mm_srli_epi16;
use std::arch::x86_64::_mm_srli_si128;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_stream_si128;
use std::arch::x86_64::_mm_sub_epi8;
use std::arch::x86_64::_mm_unpackhi_epi8;
use std::arch::x86_64::_mm_unpackhi_epi16;
use std::arch::x86_64::_mm_unpacklo_epi8;
use std::arch::x86_64::_mm_unpacklo_epi16;
use std::arch::x86_64::_mm_xor_si128;
use std::mem::MaybeUninit;

use super::simd_bytes;
use super::simd_bytes::Ssse3Bytes;
use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::PaletteKernel;
use crate::filtering::RowDiffKernel;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::palette::decode_palette_1bpp_scalar;
use crate::filtering::palette::decode_palette_2bpp_scalar;
use crate::filtering::palette::decode_palette_4bpp_scalar;
use crate::filtering::palette::decode_palette_8bpp_scalar;
use crate::filtering::palette::pack_palette_indices_scalar;
use crate::serialization::framing::packed_palette_indices_len;
use crate::vec4u8::Vec4u8;

#[target_feature(enable = "ssse3")]
#[inline]
fn hsum_epi64_128(acc: __m128i) -> u64 {
    let mut tmp = [0u64; 2];
    // SAFETY: `tmp` is 16 bytes and SSE2 is baseline on x86_64.
    unsafe {
        _mm_storeu_si128(tmp.as_mut_ptr().cast::<__m128i>(), acc);
    }
    tmp[0] + tmp[1]
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn bgra_to_subgreen_bgr3_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    dst_bgr: &mut [u8],
    dst_alpha: &mut [u8],
) {
    let tw = src.len();
    assert_eq!(dst_bgr.len(), tw * 3);
    assert!(!HAS_ALPHA || dst_alpha.len() == tw);

    // Each 4-pixel iteration stores 16 bytes at `di = x * 3`, reaching `di + 16`.
    // Stopping at `lim <= tw - 2` ensures `di + 16 <= tw * 3`.
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let mut x = 0usize;
    let mut di = 0usize;

    // SAFETY: Caller guarantees SSSE3; `x + 4 <= tw` and `di + 16 <= dst_bgr.len()`.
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn sad_signed_bytes_impl(data: &[u8]) -> u64 {
    let lim = (data.len() / 16) * 16;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees SSSE3 and `i + 16 <= data.len()`.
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub3_forward_sad_impl(src: &[u8], dst: &mut [u8]) -> u64 {
    let len = src.len();
    assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees SSSE3 and `i + 16 <= len`.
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_up_forward_sad_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
    let len = cur.len();
    assert_eq!(prev.len(), len);
    assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees SSSE3 and `i + 16 <= len`.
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_subup3_forward_sad_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
    let len = cur.len();
    assert_eq!(prev.len(), len);
    assert_eq!(dst.len(), len);
    let lim = (len / 16) * 16;
    let mut sum = 0u64;
    // SAFETY: Caller guarantees SSSE3 and `i + 16 <= len`.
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

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    assert_eq!(dst.len(), len);
    let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
    // SAFETY: Caller guarantees SSSE3; for `i < lim`, `i + 16 <= lim + 4 <= len`.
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

#[target_feature(enable = "ssse3")]
#[inline]
fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::row_up_inverse::<Ssse3Bytes>(src, prev, dst) };
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    assert_eq!(src.len(), len);
    assert_eq!(prev.len(), len);
    assert_eq!(dst.len(), len);
    assert!(len.is_multiple_of(3));
    let lim = if len >= 16 { ((len - 4) / 12) * 12 } else { 0 };
    // SAFETY: Caller guarantees SSSE3; for `i < lim`, `i + 16 <= lim + 4 <= len`.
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

#[target_feature(enable = "ssse3")]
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
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));

    let full4 = if tw >= 8 { (tw / 4) * 4 } else { 0 };
    let lim = if tw >= 6 { ((tw - 2) / 4) * 4 } else { 0 };
    let end = full4.max(lim);
    let mut x = 0usize;
    let mut si = 0usize;

    // SAFETY: Caller guarantees SSSE3; `si + 16 <= src_bgr.len()` inside `x < lim`,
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
                let a32 =
                    _mm_cvtsi32_si128(i32::from_le_bytes(alpha_row[x..x + 4].try_into().unwrap()));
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
                let a32 =
                    _mm_cvtsi32_si128(i32::from_le_bytes(alpha_row[x..x + 4].try_into().unwrap()));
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
        dst[i].write(Vec4u8(
            src_bgr[s].wrapping_add(g),
            g,
            src_bgr[s + 2].wrapping_add(g),
            a,
        ));
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn splat_row_impl<const STREAM: bool>(dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8) {
    assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(16));
    // SAFETY: Caller guarantees SSSE3 and 16-byte alignment when `STREAM` is `true`.
    unsafe { simd_bytes::splat_row::<Ssse3Bytes, STREAM>(dst, pixel) };
}

#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    // SAFETY: Caller guarantees SSSE3, 16-byte alignment, and 16-pixel multiple length.
    unsafe { simd_bytes::copy_row_stream::<Ssse3Bytes>(src, dst) };
}

#[target_feature(enable = "ssse3")]
#[inline]
fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::is_constant_plane::<Ssse3Bytes>(data) }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn row_sub1_forward_impl(src: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::row_sub1_forward::<Ssse3Bytes>(src, dst) };
}

#[target_feature(enable = "ssse3")]
#[inline]
fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::row_up_forward::<Ssse3Bytes>(cur, prev, dst) };
}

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

#[target_feature(enable = "ssse3")]
#[inline]
fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    // SAFETY: `#[target_feature(enable = "ssse3")]` is active.
    unsafe { simd_bytes::diff_and_update_row::<Ssse3Bytes, HAS_ALPHA>(src, shadow) }
}

/// Zero-sized capability token witnessing runtime-verified SSSE3 CPU support.
#[derive(Copy, Clone)]
pub(super) struct Kernel(());

impl Kernel {
    #[inline]
    #[target_feature(enable = "ssse3")]
    pub(super) fn new() -> Self {
        Self(())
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
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `Kernel` witnesses SSSE3 support.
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
        // SAFETY: `Kernel` witnesses `ssse3` support, and caller upholds pointer
        // bounds and non-overlapping invariants.
        unsafe {
            simd_bytes::copy_and_scan_row::<Ssse3Bytes, HAS_ALPHA>(src, dst, n_px, first_word)
        }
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
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA>(src, dst_bgr, dst_alpha) };
    }

    #[inline(always)]
    fn sad_signed_bytes(self, data: &[u8]) -> u64 {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { sad_signed_bytes_impl(data) }
    }

    #[inline(always)]
    fn row_sub3_forward_sad(self, src: &[u8], dst: &mut [u8]) -> u64 {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_sub3_forward_sad_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_forward_sad(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_up_forward_sad_impl(cur, prev, dst) }
    }

    #[inline(always)]
    fn row_subup3_forward_sad(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) -> u64 {
        // SAFETY: `Kernel` witnesses SSSE3 support.
        unsafe { row_subup3_forward_sad_impl(cur, prev, dst) }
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
            subgreen_bgr3_to_bgra_impl::<STREAM, CONST_ALPHA>(src_bgr, alpha_row, const_alpha, dst)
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

#[target_feature(enable = "ssse3")]
#[inline]
fn validate_palette_indices_impl(n_colors: usize, packed: &[u8]) -> bool {
    // SAFETY: This function requires `ssse3`.
    unsafe { simd_bytes::validate_palette_indices::<Ssse3Bytes>(n_colors, packed) }
}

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
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 16-byte alignment on `dst` when `STREAM` is `true`.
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
    assert!(
        idx_pos
            .checked_add(tw)
            .is_some_and(|end| packed.len() >= end.div_ceil(4))
    );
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
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 16-byte alignment on `dst` when `STREAM` is `true`.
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
    assert!(
        idx_pos
            .checked_add(tw)
            .is_some_and(|end| packed.len() >= end.div_ceil(2))
    );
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
        // SAFETY: `packed` bounds were asserted above, and caller guarantees
        // 16-byte alignment on `dst` when `STREAM` is `true`.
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
    assert_eq!(packed_row.len(), tw);
    debug_assert!(
        !STREAM || ((dst.as_mut_ptr() as usize).is_multiple_of(16) && tw.is_multiple_of(16))
    );
    let lim = if STREAM { tw } else { (tw / 4) * 4 };
    // SAFETY: `packed_row.len() == tw` was asserted above, and caller guarantees
    // 16-byte alignment on `dst` when `STREAM` is `true`.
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
}

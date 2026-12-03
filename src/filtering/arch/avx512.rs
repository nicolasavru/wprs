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

//! AVX-512 (`avx512bw + avx512vl + avx512vbmi`) x86_64 SIMD row kernels for
//! direct 3-byte `SubGreen(BGR)` AoS filtering, tile unfiltering, and shadow
//! diffing.
//!
//! Uses 512-bit `vpermb`/`vpermt2b`, unmasked 192-byte (`3 x 64 B`) 3-byte
//! prefix sum & fused `Up+SubGreen->BGRA` (`48 B` `32 B + 16 B` remainder,
//! masked `< 48 B` tail only), and 64-byte-aligned `_mm512_stream_si512`
//! non-temporal stores.

use std::arch::x86_64::__m128i;
use std::arch::x86_64::__m256i;
use std::arch::x86_64::__m512i;
use std::arch::x86_64::_mm_add_epi8;
use std::arch::x86_64::_mm_cvtsi128_si64;
use std::arch::x86_64::_mm_extract_epi64;
use std::arch::x86_64::_mm_loadl_epi64;
use std::arch::x86_64::_mm_loadu_si128;
use std::arch::x86_64::_mm_sfence;
use std::arch::x86_64::_mm_srli_epi16;
use std::arch::x86_64::_mm_storeu_si128;
use std::arch::x86_64::_mm_unpacklo_epi8;
use std::arch::x86_64::_mm_xor_si128;
use std::arch::x86_64::_mm256_add_epi8;
use std::arch::x86_64::_mm256_add_epi64;
use std::arch::x86_64::_mm256_castsi256_si128;
use std::arch::x86_64::_mm256_extracti128_si256;
use std::arch::x86_64::_mm256_loadu_si256;
use std::arch::x86_64::_mm256_setr_epi32;
use std::arch::x86_64::_mm256_storeu_si256;
use std::arch::x86_64::_mm256_xor_si256;
use std::arch::x86_64::_mm512_abs_epi8;
use std::arch::x86_64::_mm512_add_epi8;
use std::arch::x86_64::_mm512_add_epi64;
use std::arch::x86_64::_mm512_alignr_epi32;
use std::arch::x86_64::_mm512_and_si512;
use std::arch::x86_64::_mm512_andnot_si512;
use std::arch::x86_64::_mm512_broadcast_i32x4;
use std::arch::x86_64::_mm512_broadcastd_epi32;
use std::arch::x86_64::_mm512_bslli_epi128;
use std::arch::x86_64::_mm512_castsi256_si512;
use std::arch::x86_64::_mm512_castsi512_si128;
use std::arch::x86_64::_mm512_castsi512_si256;
use std::arch::x86_64::_mm512_cmpeq_epi8_mask;
use std::arch::x86_64::_mm512_cmpeq_epi32_mask;
use std::arch::x86_64::_mm512_cmpneq_epi8_mask;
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
use std::arch::x86_64::_mm512_mask_test_epi8_mask;
use std::arch::x86_64::_mm512_maskz_loadu_epi8;
use std::arch::x86_64::_mm512_maskz_permutexvar_epi8;
use std::arch::x86_64::_mm512_maskz_sub_epi8;
use std::arch::x86_64::_mm512_max_epu8;
use std::arch::x86_64::_mm512_min_epu8;
use std::arch::x86_64::_mm512_mul_epu32;
use std::arch::x86_64::_mm512_or_si512;
use std::arch::x86_64::_mm512_permutex2var_epi8;
use std::arch::x86_64::_mm512_permutexvar_epi8;
use std::arch::x86_64::_mm512_permutexvar_epi32;
use std::arch::x86_64::_mm512_reduce_add_epi64;
use std::arch::x86_64::_mm512_sad_epu8;
use std::arch::x86_64::_mm512_set1_epi8;
use std::arch::x86_64::_mm512_set1_epi16;
use std::arch::x86_64::_mm512_set1_epi32;
use std::arch::x86_64::_mm512_setzero_si512;
use std::arch::x86_64::_mm512_shuffle_epi8;
use std::arch::x86_64::_mm512_srli_epi16;
use std::arch::x86_64::_mm512_srli_epi64;
use std::arch::x86_64::_mm512_srlv_epi32;
use std::arch::x86_64::_mm512_storeu_si512;
use std::arch::x86_64::_mm512_stream_si512;
use std::arch::x86_64::_mm512_sub_epi8;
use std::arch::x86_64::_mm512_subs_epu8;
use std::arch::x86_64::_mm512_ternarylogic_epi32;
use std::arch::x86_64::_mm512_test_epi8_mask;
use std::arch::x86_64::_mm512_xor_si512;
use std::arch::x86_64::_mm512_zextsi128_si512;
use std::arch::x86_64::_mm512_zextsi256_si512;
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

const SHIFTS_2BPP_512: [u32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];

/// Opmask selecting B, G, R bytes (`0, 1, 2`) of every 4-byte pixel while ignoring byte `3`.
const MASK_RGB: u64 = 0x7777_7777_7777_7777;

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

/// Builds a `vpermt2b` index table shifting the 128-byte concatenation `(prev, cur)`
/// left by `shift` bytes (`0..64` selects `prev`, `64..128` selects `cur`).
const fn concat_shift_left_idx(shift: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 64 {
        t[j] = (64 - shift + j) as u8;
        j += 1;
    }
    t
}

/// Shifts `(prev, cur)` left by 3 bytes (`prev[61..64]` followed by `cur[0..61]`).
const SHIFT_LEFT3_IDX: [u8; 64] = concat_shift_left_idx(3);

/// Shifts `(prev, cur)` left by 1 byte (`prev[63]` followed by `cur[0..63]`).
const SHIFT_LEFT1_IDX: [u8; 64] = concat_shift_left_idx(1);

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
    // SAFETY: `table` is 64 bytes and caller guarantees AVX-512BW/VL/VBMI.
    unsafe { _mm512_loadu_si512(table.as_ptr().cast()) }
}

/// Loads 48 contiguous bytes without a masked byte load (`vmovdqu ymm` +
/// `vmovdqu xmm` + `vinserti32x4`), leaving lanes `48..64` zeroed.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn load_48(p: *const u8) -> __m512i {
    // SAFETY: Caller guarantees AVX-512VL and `p` is readable for at least 48 bytes.
    unsafe {
        let lo = _mm256_loadu_si256(p.cast::<__m256i>());
        let hi = _mm_loadu_si128(p.add(32).cast::<__m128i>());
        _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo), hi)
    }
}

/// Stores the lower 48 bytes of `v` without a masked byte store (`vmovdqu ymm`
/// + `vextracti32x4` memory store), matching [`load_48`] for exact STLF.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn store_48(p: *mut u8, v: __m512i) {
    // SAFETY: Caller guarantees AVX-512VL and `p` is writable for at least 48 bytes.
    unsafe {
        _mm256_storeu_si256(p.cast::<__m256i>(), _mm512_castsi512_si256(v));
        _mm_storeu_si128(
            p.add(32).cast::<__m128i>(),
            _mm512_extracti32x4_epi32::<2>(v),
        );
    }
}

/// Splits 3 x 64 B (`192 B`) contiguous vectors into 4 x 48 B chunks in lanes
/// `0..48` via three 1-cycle `valignd` register shifts (lanes `48..64` hold
/// arbitrary non-zero bytes).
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

/// Packs 4 x 48 B chunks (valid in lanes `0..48`, arbitrary in `48..64`) into
/// 3 x 64 B (`192 B`) contiguous vectors via five 1-cycle `valignd` shifts.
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
    // `j in shift..48`, `PREFIX_SH*_IDX[j] = j - shift < 45`, so non-zero
    // upper bytes in lanes `48..64` never affect output lanes `0..48`.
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

/// Applies `SubGreen` (`B-G, G, R-G, A`) to 16 BGRA pixels and packs the
/// 48 BGR bytes into lanes `0..48` and 16 alpha bytes into lanes `48..64`.
#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn subgreen_pack_16px(v: __m512i, shuf_g: __m512i, pack_idx: __m512i) -> __m512i {
    let g = _mm512_shuffle_epi8(v, shuf_g);
    let sg = _mm512_sub_epi8(v, g);
    _mm512_permutexvar_epi8(pack_idx, sg)
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn bgra_to_subgreen_bgr3_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    dst_bgr: &mut [u8],
    dst_alpha: &mut [u8],
) {
    let tw = src.len();
    debug_assert_eq!(dst_bgr.len(), tw * 3);
    debug_assert!(!HAS_ALPHA || dst_alpha.len() == tw);

    // Main `64 px` (`4 x 64 B BGRA -> 3 x 64 B` unmasked `vmovdqu64` BGR)
    // loop avoids microcoded 48 B masked byte stores into `raw_row_a`/
    // `raw_row_b` and matches the 64 B loads of `select_and_filter_row` for
    // exact STLF. Unmasked `32 B + 16 B` (`store_48`) handles `16..=48 px`
    // remainders and masked byte ops run strictly on the `< 16 px` tail.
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
        let src_p = src.ptr();
        let bgr_p = dst_bgr.as_mut_ptr();
        let alpha_p = dst_alpha.as_mut_ptr();

        while x < lim64 {
            let p0 = subgreen_pack_16px(_mm512_loadu_si512(src_p.add(x).cast()), shuf_g, pack_idx);
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(p0),
                );
            }

            let p1 = subgreen_pack_16px(
                _mm512_loadu_si512(src_p.add(x + 16).cast()),
                shuf_g,
                pack_idx,
            );
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x + 16).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(p1),
                );
            }

            let p2 = subgreen_pack_16px(
                _mm512_loadu_si512(src_p.add(x + 32).cast()),
                shuf_g,
                pack_idx,
            );
            if HAS_ALPHA {
                _mm_storeu_si128(
                    alpha_p.add(x + 32).cast::<__m128i>(),
                    _mm512_extracti32x4_epi32::<3>(p2),
                );
            }

            let p3 = subgreen_pack_16px(
                _mm512_loadu_si512(src_p.add(x + 48).cast()),
                shuf_g,
                pack_idx,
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
            let packed =
                subgreen_pack_16px(_mm512_loadu_si512(src_p.add(x).cast()), shuf_g, pack_idx);
            store_48(bgr_p.add(di), packed);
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
            let packed = subgreen_pack_16px(
                _mm512_maskz_loadu_epi8(src_mask, src_p.add(lim16).cast()),
                shuf_g,
                pack_idx,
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

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_sub3_forward_and_sads_impl(cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
    let len = cur.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; full iterations access
    // `i..i + 64 <= len` and the masked tail accesses strictly `lim..len`.
    unsafe {
        let zero = _mm512_setzero_si512();
        let shift_idx = load_table(&SHIFT_LEFT3_IDX);
        let mut acc_none = zero;
        let mut acc_sub = zero;
        let mut prev = zero;
        let cur_p = cur.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < lim {
            let c = _mm512_loadu_si512(cur_p.add(i).cast());
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, c);
            let sub = _mm512_sub_epi8(c, shifted);
            prev = c;
            _mm512_storeu_si512(dst_p.add(i).cast(), sub);
            acc_none = _mm512_add_epi64(acc_none, _mm512_sad_epu8(_mm512_abs_epi8(c), zero));
            acc_sub = _mm512_add_epi64(acc_sub, _mm512_sad_epu8(_mm512_abs_epi8(sub), zero));
            i += 64;
        }
        let rem = len - lim;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            let c = _mm512_maskz_loadu_epi8(mask, cur_p.add(lim).cast());
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, c);
            let sub = _mm512_maskz_sub_epi8(mask, c, shifted);
            _mm512_mask_storeu_epi8(dst_p.add(lim).cast(), mask, sub);
            acc_none = _mm512_add_epi64(acc_none, _mm512_sad_epu8(_mm512_abs_epi8(c), zero));
            acc_sub = _mm512_add_epi64(acc_sub, _mm512_sad_epu8(_mm512_abs_epi8(sub), zero));
        }
        (
            _mm512_reduce_add_epi64(acc_none) as u64,
            _mm512_reduce_add_epi64(acc_sub) as u64,
        )
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_up_forward_and_sads_all4_impl(
    cur: &[u8],
    prev: &[u8],
    dst_up: &mut [u8],
) -> [u64; 4] {
    let len = cur.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst_up.len(), len);
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; full iterations access
    // `i..i + 64 <= len` and the masked tail accesses strictly `lim..len`.
    unsafe {
        let zero = _mm512_setzero_si512();
        let shift_idx = load_table(&SHIFT_LEFT3_IDX);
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
            let c = _mm512_loadu_si512(cur_p.add(i).cast());
            let u = _mm512_loadu_si512(prev_p.add(i).cast());
            let up = _mm512_sub_epi8(c, u);
            _mm512_storeu_si512(dst_p.add(i).cast(), up);
            let sub = _mm512_sub_epi8(c, _mm512_permutex2var_epi8(prev_c, shift_idx, c));
            let su = _mm512_sub_epi8(up, _mm512_permutex2var_epi8(prev_up, shift_idx, up));
            prev_c = c;
            prev_up = up;
            acc0 = _mm512_add_epi64(acc0, _mm512_sad_epu8(_mm512_abs_epi8(c), zero));
            acc1 = _mm512_add_epi64(acc1, _mm512_sad_epu8(_mm512_abs_epi8(sub), zero));
            acc2 = _mm512_add_epi64(acc2, _mm512_sad_epu8(_mm512_abs_epi8(up), zero));
            acc3 = _mm512_add_epi64(acc3, _mm512_sad_epu8(_mm512_abs_epi8(su), zero));
            i += 64;
        }
        let rem = len - lim;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            let c = _mm512_maskz_loadu_epi8(mask, cur_p.add(lim).cast());
            let u = _mm512_maskz_loadu_epi8(mask, prev_p.add(lim).cast());
            let up = _mm512_sub_epi8(c, u);
            _mm512_mask_storeu_epi8(dst_p.add(lim).cast(), mask, up);
            let sub =
                _mm512_maskz_sub_epi8(mask, c, _mm512_permutex2var_epi8(prev_c, shift_idx, c));
            let su =
                _mm512_maskz_sub_epi8(mask, up, _mm512_permutex2var_epi8(prev_up, shift_idx, up));
            acc0 = _mm512_add_epi64(acc0, _mm512_sad_epu8(_mm512_abs_epi8(c), zero));
            acc1 = _mm512_add_epi64(acc1, _mm512_sad_epu8(_mm512_abs_epi8(sub), zero));
            acc2 = _mm512_add_epi64(acc2, _mm512_sad_epu8(_mm512_abs_epi8(up), zero));
            acc3 = _mm512_add_epi64(acc3, _mm512_sad_epu8(_mm512_abs_epi8(su), zero));
        }
        [
            _mm512_reduce_add_epi64(acc0) as u64,
            _mm512_reduce_add_epi64(acc1) as u64,
            _mm512_reduce_add_epi64(acc2) as u64,
            _mm512_reduce_add_epi64(acc3) as u64,
        ]
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_sub3_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; full iterations access
    // `i..i + 64 <= len` and the masked tail accesses strictly `lim..len`.
    unsafe {
        let shift_idx = load_table(&SHIFT_LEFT3_IDX);
        let mut prev = _mm512_setzero_si512();
        let src_p = src.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < lim {
            let v = _mm512_loadu_si512(src_p.add(i).cast());
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
            _mm512_storeu_si512(dst_p.add(i).cast(), _mm512_sub_epi8(v, shifted));
            prev = v;
            i += 64;
        }
        let rem = len - lim;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            let v = _mm512_maskz_loadu_epi8(mask, src_p.add(lim).cast());
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
            _mm512_mask_storeu_epi8(dst_p.add(lim).cast(), mask, _mm512_sub_epi8(v, shifted));
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_sub3_forward_in_place_impl(buf: &mut [u8]) {
    let len = buf.len();
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; full iterations load `v`
    // before overwriting `i..i + 64 <= len`, and the masked tail uses the
    // pre-overwrite `prev` register while accessing strictly `lim..len`.
    unsafe {
        let shift_idx = load_table(&SHIFT_LEFT3_IDX);
        let mut prev = _mm512_setzero_si512();
        let p = buf.as_mut_ptr();
        let mut i = 0usize;
        while i < lim {
            let v = _mm512_loadu_si512(p.add(i).cast());
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
            _mm512_storeu_si512(p.add(i).cast(), _mm512_sub_epi8(v, shifted));
            prev = v;
            i += 64;
        }
        let rem = len - lim;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            let v = _mm512_maskz_loadu_epi8(mask, p.add(lim).cast());
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
            _mm512_mask_storeu_epi8(p.add(lim).cast(), mask, _mm512_sub_epi8(v, shifted));
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_sub3_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(dst.len(), len);
    let lim192 = (len / 192) * 192;
    let lim48 = (len / 48) * 48;
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; `192 B` iterations
    // access `i..i + 192 <= len` via unmasked 64 B loads/stores, `48 B`
    // iterations access `i..i + 48 <= len` via unmasked 32 B + 16 B
    // loads/stores, and the masked tail accesses strictly `lim48..len`
    // (`rem <= 47`).
    unsafe {
        let sh3 = load_table(&PREFIX_SH3_IDX);
        let sh6 = load_table(&PREFIX_SH6_IDX);
        let sh12 = load_table(&PREFIX_SH12_IDX);
        let sh24 = load_table(&PREFIX_SH24_IDX);
        let carry_idx = load_table(&CARRY_LAST3_IDX);
        let src_p = src.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut carry = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < lim192 {
            let v0 = _mm512_loadu_si512(src_p.add(i).cast());
            let v1 = _mm512_loadu_si512(src_p.add(i + 64).cast());
            let v2 = _mm512_loadu_si512(src_p.add(i + 128).cast());
            let [w0, w1, w2] =
                sub3_inverse_192(v0, v1, v2, &mut carry, sh3, sh6, sh12, sh24, carry_idx);
            _mm512_storeu_si512(dst_p.add(i).cast(), w0);
            _mm512_storeu_si512(dst_p.add(i + 64).cast(), w1);
            _mm512_storeu_si512(dst_p.add(i + 128).cast(), w2);
            i += 192;
        }
        while i < lim48 {
            let v = load_48(src_p.add(i));
            let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
            let out = _mm512_add_epi8(v, carry);
            carry = _mm512_add_epi8(carry, _mm512_permutexvar_epi8(carry_idx, v));
            store_48(dst_p.add(i), out);
            i += 48;
        }
        let rem = len - lim48;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            let v = _mm512_maskz_loadu_epi8(mask, src_p.add(lim48).cast());
            let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
            let v = _mm512_add_epi8(v, carry);
            _mm512_mask_storeu_epi8(dst_p.add(lim48).cast(), mask, v);
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_up_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW and `i + 64 <= len`.
    unsafe {
        let mut i = 0usize;
        while i < lim {
            let d = _mm512_loadu_si512(src.as_ptr().add(i).cast());
            let u = _mm512_loadu_si512(prev.as_ptr().add(i).cast());
            _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), _mm512_add_epi8(d, u));
            i += 64;
        }
    }
    for j in lim..len {
        dst[j] = src[j].wrapping_add(prev[j]);
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_subup3_inverse_impl(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    debug_assert!(len.is_multiple_of(3));
    let lim192 = (len / 192) * 192;
    let lim48 = (len / 48) * 48;
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI; `192 B` iterations
    // access `i..i + 192 <= len` via unmasked 64 B loads/stores, `48 B`
    // iterations access `i..i + 48 <= len` via unmasked 32 B + 16 B
    // loads/stores, and the masked tail accesses strictly `lim48..len`
    // (`rem <= 47`).
    unsafe {
        let sh3 = load_table(&PREFIX_SH3_IDX);
        let sh6 = load_table(&PREFIX_SH6_IDX);
        let sh12 = load_table(&PREFIX_SH12_IDX);
        let sh24 = load_table(&PREFIX_SH24_IDX);
        let carry_idx = load_table(&CARRY_LAST3_IDX);
        let src_p = src.as_ptr();
        let prev_p = prev.as_ptr();
        let dst_p = dst.as_mut_ptr();
        let mut carry = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < lim192 {
            let v0 = _mm512_loadu_si512(src_p.add(i).cast());
            let v1 = _mm512_loadu_si512(src_p.add(i + 64).cast());
            let v2 = _mm512_loadu_si512(src_p.add(i + 128).cast());
            let [w0, w1, w2] =
                sub3_inverse_192(v0, v1, v2, &mut carry, sh3, sh6, sh12, sh24, carry_idx);
            let u0 = _mm512_loadu_si512(prev_p.add(i).cast());
            let u1 = _mm512_loadu_si512(prev_p.add(i + 64).cast());
            let u2 = _mm512_loadu_si512(prev_p.add(i + 128).cast());
            _mm512_storeu_si512(dst_p.add(i).cast(), _mm512_add_epi8(w0, u0));
            _mm512_storeu_si512(dst_p.add(i + 64).cast(), _mm512_add_epi8(w1, u1));
            _mm512_storeu_si512(dst_p.add(i + 128).cast(), _mm512_add_epi8(w2, u2));
            i += 192;
        }
        while i < lim48 {
            let v = load_48(src_p.add(i));
            let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
            let out = _mm512_add_epi8(v, carry);
            carry = _mm512_add_epi8(carry, _mm512_permutexvar_epi8(carry_idx, v));
            let u = load_48(prev_p.add(i));
            store_48(dst_p.add(i), _mm512_add_epi8(out, u));
            i += 48;
        }
        let rem = len - lim48;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            let v = _mm512_maskz_loadu_epi8(mask, src_p.add(lim48).cast());
            let v = prefix_sum_sub3_48(v, sh3, sh6, sh12, sh24);
            let v = _mm512_add_epi8(v, carry);
            let u = _mm512_maskz_loadu_epi8(mask, prev_p.add(lim48).cast());
            _mm512_mask_storeu_epi8(dst_p.add(lim48).cast(), mask, _mm512_add_epi8(v, u));
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn unpack_16px_bgr_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
    bgr: __m512i,
    shuf_g: __m512i,
    unpack_bgr: __m512i,
    unpack_bgra: __m512i,
    rgb_mask: __m512i,
    const_alpha_vec: __m512i,
    alpha_p: *const u8,
    dst_p: *mut MaybeUninit<Vec4u8>,
    x: usize,
) {
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, `x + 16 <= dst.len()`,
    // `x + 16 <= alpha.len()` when `!CONST_ALPHA`, and 64-byte alignment on
    // `dst_p.add(x)` when `STREAM` is `true`.
    unsafe {
        let bgra = if CONST_ALPHA {
            let sg = _mm512_permutexvar_epi8(unpack_bgr, bgr);
            let g = _mm512_shuffle_epi8(sg, shuf_g);
            // `(A & B) | C` (`0xEA`): preserves B, G, R and overwrites alpha
            // byte `3` with `const_alpha` using zero opmask registers.
            _mm512_ternarylogic_epi32::<0xEA>(_mm512_add_epi8(sg, g), rgb_mask, const_alpha_vec)
        } else {
            let a128 = _mm_loadu_si128(alpha_p.add(x).cast::<__m128i>());
            let sg = _mm512_permutex2var_epi8(bgr, unpack_bgra, _mm512_zextsi128_si512(a128));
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
unsafe fn subgreen_bgr3_to_bgra_impl<const STREAM: bool, const CONST_ALPHA: bool>(
    src_bgr: &[u8],
    alpha_row: &[u8],
    const_alpha: u8,
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    debug_assert_eq!(src_bgr.len(), tw * 3);
    debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(64));

    // Main `64 px` (`192 B` = `3 x 64 B` unmasked loads) loop matches the
    // 64 B store geometry of `row_sub3_inverse`, `row_subup3_inverse`, and
    // `row_up_subgreen_bgr3_to_bgra` for exact STLF, followed by an unmasked
    // `16 px` (`48 B` = `32 B + 16 B`) remainder loop and a masked tail
    // strictly for `1..=15` trailing pixels.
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
        let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32 as i32);
        let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let src_p = src_bgr.as_ptr();
        let alpha_p = alpha_row.as_ptr();
        let dst_p = dst.as_mut_ptr();

        while x < lim64 {
            let v0 = _mm512_loadu_si512(src_p.add(si).cast());
            let v1 = _mm512_loadu_si512(src_p.add(si + 64).cast());
            let v2 = _mm512_loadu_si512(src_p.add(si + 128).cast());
            let [c0, c1, c2, c3] = split_192_to_4x48(v0, v1, v2);
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c0,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c1,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 16,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c2,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 32,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c3,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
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
            let bgr = load_48(src_p.add(si));
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                bgr,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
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
                let sg = _mm512_permutexvar_epi8(unpack_bgr, bgr);
                let g = _mm512_shuffle_epi8(sg, shuf_g);
                _mm512_ternarylogic_epi32::<0xEA>(_mm512_add_epi8(sg, g), rgb_mask, const_alpha_vec)
            } else {
                let alpha_mask = (1u64 << rem) - 1;
                let a = _mm512_maskz_loadu_epi8(alpha_mask, alpha_p.add(lim16).cast());
                let sg = _mm512_permutex2var_epi8(bgr, unpack_bgra, a);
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
    debug_assert_eq!(filt_bgr.len(), row_b);
    debug_assert_eq!(prev_bgr.len(), row_b);
    debug_assert!(!WRITE_DEC || cur_dec.len() == row_b);
    debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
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
        let rgb_mask = _mm512_set1_epi32(0x00FF_FFFFu32 as i32);
        let const_alpha_vec = _mm512_set1_epi32((u32::from(const_alpha) << 24) as i32);
        let filt_p = filt_bgr.as_ptr();
        let prev_p = prev_bgr.as_ptr();
        let dec_p = cur_dec.as_mut_ptr();
        let alpha_p = alpha_row.as_ptr();
        let dst_p = dst.as_mut_ptr();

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
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c0,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c1,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 16,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c2,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
                rgb_mask,
                const_alpha_vec,
                alpha_p,
                dst_p,
                x + 32,
            );
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                c3,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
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
            unpack_16px_bgr_to_bgra::<STREAM, CONST_ALPHA>(
                dec,
                shuf_g,
                unpack_bgr,
                unpack_bgra,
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
    debug_assert!(!STREAM || (dst.as_mut_ptr() as usize).is_multiple_of(64));
    let lim = (dst.len() / 16) * 16;
    // SAFETY: Caller guarantees AVX-512F; each iteration writes 16 `Vec4u8`
    // (64 bytes), and caller upholds 64-byte alignment when `STREAM` is `true`.
    unsafe {
        let word = u32::from_le_bytes([pixel.0, pixel.1, pixel.2, pixel.3]) as i32;
        let vec = _mm512_set1_epi32(word);
        let mut x = 0usize;
        while x < lim {
            let p = dst.as_mut_ptr().add(x).cast::<__m512i>();
            if STREAM {
                _mm512_stream_si512(p, vec);
            } else {
                _mm512_storeu_si512(p.cast(), vec);
            }
            x += 16;
        }
    }
    dst[lim..].fill(MaybeUninit::new(pixel));
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn copy_row_stream_impl(src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert!(n.is_multiple_of(16));
    debug_assert!((dst.as_mut_ptr() as usize).is_multiple_of(64));
    // SAFETY: Caller guarantees AVX-512F, 64-byte alignment on `dst`, and `n % 16 == 0`.
    unsafe {
        let mut x = 0usize;
        while x < n {
            let v = _mm512_loadu_si512(src.as_ptr().add(x).cast());
            _mm512_stream_si512(dst.as_mut_ptr().add(x).cast::<__m512i>(), v);
            x += 16;
        }
    }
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
    debug_assert!(!STREAM || (dst as usize).is_multiple_of(64));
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
unsafe fn hash_strip_avx512<const HAS_ALPHA: bool>(c: __m512i) -> u64 {
    const M: [u32; 16] = crate::filtering::scroll::STRIP_HASH_MULS;
    const MUL_EVEN: [u64; 8] = [
        M[0] as u64,
        M[2] as u64,
        M[4] as u64,
        M[6] as u64,
        M[8] as u64,
        M[10] as u64,
        M[12] as u64,
        M[14] as u64,
    ];
    const MUL_ODD: [u64; 8] = [
        M[1] as u64,
        M[3] as u64,
        M[5] as u64,
        M[7] as u64,
        M[9] as u64,
        M[11] as u64,
        M[13] as u64,
        M[15] as u64,
    ];
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI.
    unsafe {
        let cm = if HAS_ALPHA {
            c
        } else {
            _mm512_and_si512(c, _mm512_set1_epi32(0x00FF_FFFFu32 as i32))
        };
        let me = _mm512_loadu_si512(MUL_EVEN.as_ptr().cast());
        let mo = _mm512_loadu_si512(MUL_ODD.as_ptr().cast());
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

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn copy_bytes_stream_impl(src: *const u8, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and valid non-overlapping ranges.
    unsafe {
        if len < 128 {
            if len <= 64 {
                let mask = if len == 64 {
                    u64::MAX
                } else {
                    (1u64 << len) - 1
                };
                let v = _mm512_maskz_loadu_epi8(mask, src.cast());
                _mm512_mask_storeu_epi8(dst.cast(), mask, v);
            } else {
                let v0 = _mm512_loadu_si512(src.cast());
                let rem = len - 64;
                let mask = (1u64 << rem) - 1;
                let v1 = _mm512_maskz_loadu_epi8(mask, src.add(64).cast());
                _mm512_storeu_si512(dst.cast(), v0);
                _mm512_mask_storeu_epi8(dst.add(64).cast(), mask, v1);
            }
            return;
        }
        let head = (64 - (dst as usize & 63)) & 63;
        if head != 0 {
            let mask = (1u64 << head) - 1;
            let v = _mm512_maskz_loadu_epi8(mask, src.cast());
            _mm512_mask_storeu_epi8(dst.cast(), mask, v);
        }
        let s = src.add(head);
        let d = dst.add(head);
        let rem = len - head;
        let lim256 = rem & !255;
        let lim64 = rem & !63;
        let mut i = 0usize;
        while i < lim256 {
            let v0 = _mm512_loadu_si512(s.add(i).cast());
            let v1 = _mm512_loadu_si512(s.add(i + 64).cast());
            let v2 = _mm512_loadu_si512(s.add(i + 128).cast());
            let v3 = _mm512_loadu_si512(s.add(i + 192).cast());
            _mm512_stream_si512(d.add(i).cast::<__m512i>(), v0);
            _mm512_stream_si512(d.add(i + 64).cast::<__m512i>(), v1);
            _mm512_stream_si512(d.add(i + 128).cast::<__m512i>(), v2);
            _mm512_stream_si512(d.add(i + 192).cast::<__m512i>(), v3);
            i += 256;
        }
        while i < lim64 {
            let v = _mm512_loadu_si512(s.add(i).cast());
            _mm512_stream_si512(d.add(i).cast::<__m512i>(), v);
            i += 64;
        }
        let tail = rem - lim64;
        if tail != 0 {
            let mask = (1u64 << tail) - 1;
            let v = _mm512_maskz_loadu_epi8(mask, s.add(i).cast());
            _mm512_mask_storeu_epi8(d.add(i).cast(), mask, v);
        }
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
unsafe fn is_constant_plane_impl(data: &[u8]) -> Option<u8> {
    let first = *data.first()?;
    let lim = (data.len() / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW and `i + 64 <= data.len()`.
    unsafe {
        let target = _mm512_set1_epi8(first as i8);
        let mut i = 0usize;
        while i < lim {
            let v = _mm512_loadu_si512(data.as_ptr().add(i).cast());
            if _mm512_cmpeq_epi8_mask(v, target) != u64::MAX {
                return None;
            }
            i += 64;
        }
    }
    data[lim..].iter().all(|&b| b == first).then_some(first)
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_sub1_forward_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW/VBMI and `i + 64 <= len`.
    unsafe {
        let shift_idx = load_table(&SHIFT_LEFT1_IDX);
        let mut prev = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < lim {
            let v = _mm512_loadu_si512(src.as_ptr().add(i).cast());
            let shifted = _mm512_permutex2var_epi8(prev, shift_idx, v);
            _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), _mm512_sub_epi8(v, shifted));
            prev = v;
            i += 64;
        }
    }
    let mut p = if lim > 0 { src[lim - 1] } else { 0 };
    for j in lim..len {
        let cur = src[j];
        dst[j] = cur.wrapping_sub(p);
        p = cur;
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_up_forward_impl(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = cur.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW and `i + 64 <= len`.
    unsafe {
        let mut i = 0usize;
        while i < lim {
            let c = _mm512_loadu_si512(cur.as_ptr().add(i).cast());
            let u = _mm512_loadu_si512(prev.as_ptr().add(i).cast());
            _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), _mm512_sub_epi8(c, u));
            i += 64;
        }
    }
    for j in lim..len {
        dst[j] = cur[j].wrapping_sub(prev[j]);
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn row_sub1_inverse_impl(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let lim = (len / 64) * 64;
    // SAFETY: Caller guarantees AVX-512BW/VBMI and `i + 64 <= len`.
    unsafe {
        let step5_idx = load_table(&SUB1_STEP5_IDX);
        let bcast_31 = _mm512_set1_epi8(31);
        let bcast_63 = _mm512_set1_epi8(63);
        let mut carry = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < lim {
            let mut v = _mm512_loadu_si512(src.as_ptr().add(i).cast());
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
            _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), v);
            i += 64;
        }
    }
    let mut acc = if lim > 0 { dst[lim - 1] } else { 0 };
    for j in lim..len {
        acc = acc.wrapping_add(src[j]);
        dst[j] = acc;
    }
}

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
unsafe fn diff_and_update_row_impl<const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    let n = src.len();
    debug_assert_eq!(shadow.len(), n);
    let src_p = src.ptr();
    let dst_p = shadow.as_mut_ptr();
    let lim64 = n & !63;
    let lim16 = n & !15;
    let mut first = usize::MAX;
    let mut last_end = 0usize;
    // SAFETY: Caller guarantees AVX-512BW, `src_p` and `dst_p` are valid
    // for `n` `Vec4u8`s and non-overlapping (`src` is shm/caller, `shadow`
    // is exclusively borrowed), and all offsets remain strictly `< n`.
    unsafe {
        let mut i = 0usize;

        // 4-vector OR-screened scan (256 B = 64 px/iter). Keeps `s0..s3` in
        // ZMM registers so a mismatch commits those exact loads without
        // ever re-reading `src_p` (TOCTOU-safe under concurrent `wl_shm`
        // mutation).
        while i < lim64 {
            let s0 = _mm512_loadu_si512(src_p.add(i).cast());
            let x0 = _mm512_xor_si512(s0, _mm512_loadu_si512(dst_p.add(i).cast()));
            let s1 = _mm512_loadu_si512(src_p.add(i + 16).cast());
            let x1 = _mm512_xor_si512(s1, _mm512_loadu_si512(dst_p.add(i + 16).cast()));
            let s2 = _mm512_loadu_si512(src_p.add(i + 32).cast());
            let x2 = _mm512_xor_si512(s2, _mm512_loadu_si512(dst_p.add(i + 32).cast()));
            let s3 = _mm512_loadu_si512(src_p.add(i + 48).cast());
            let x3 = _mm512_xor_si512(s3, _mm512_loadu_si512(dst_p.add(i + 48).cast()));
            let any = _mm512_or_si512(_mm512_or_si512(x0, x1), _mm512_or_si512(x2, x3));
            if avx512_diff_mask::<HAS_ALPHA>(any) != 0 {
                let m0 = avx512_diff_mask::<HAS_ALPHA>(x0);
                let m1 = avx512_diff_mask::<HAS_ALPHA>(x1);
                let m2 = avx512_diff_mask::<HAS_ALPHA>(x2);
                let m3 = avx512_diff_mask::<HAS_ALPHA>(x3);
                if m0 != 0 {
                    _mm512_storeu_si512(dst_p.add(i).cast(), s0);
                    if first == usize::MAX {
                        first = i + (m0.trailing_zeros() as usize >> 2);
                    }
                    last_end = i + ((63 - m0.leading_zeros() as usize) >> 2) + 1;
                }
                if m1 != 0 {
                    _mm512_storeu_si512(dst_p.add(i + 16).cast(), s1);
                    if first == usize::MAX {
                        first = i + 16 + (m1.trailing_zeros() as usize >> 2);
                    }
                    last_end = i + 16 + ((63 - m1.leading_zeros() as usize) >> 2) + 1;
                }
                if m2 != 0 {
                    _mm512_storeu_si512(dst_p.add(i + 32).cast(), s2);
                    if first == usize::MAX {
                        first = i + 32 + (m2.trailing_zeros() as usize >> 2);
                    }
                    last_end = i + 32 + ((63 - m2.leading_zeros() as usize) >> 2) + 1;
                }
                if m3 != 0 {
                    _mm512_storeu_si512(dst_p.add(i + 48).cast(), s3);
                    if first == usize::MAX {
                        first = i + 48 + (m3.trailing_zeros() as usize >> 2);
                    }
                    last_end = i + 48 + ((63 - m3.leading_zeros() as usize) >> 2) + 1;
                }
            }
            i += 64;
        }

        while i < lim16 {
            let s = _mm512_loadu_si512(src_p.add(i).cast());
            let x = _mm512_xor_si512(s, _mm512_loadu_si512(dst_p.add(i).cast()));
            let neq = avx512_diff_mask::<HAS_ALPHA>(x);
            if neq != 0 {
                _mm512_storeu_si512(dst_p.add(i).cast(), s);
                if first == usize::MAX {
                    first = i + (neq.trailing_zeros() as usize >> 2);
                }
                last_end = i + ((63 - neq.leading_zeros() as usize) >> 2) + 1;
            }
            i += 16;
        }
        for j in lim16..n {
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

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn copy_and_scan_row_impl<const HAS_ALPHA: bool>(
    src: *const u8,
    dst: *mut u8,
    n_px: usize,
    first_word: u32,
) -> (bool, bool) {
    let lim = (n_px / 16) * 16;
    // SAFETY: Caller guarantees AVX-512BW, `src` readable and `dst` writable
    // for `n_px * 4` bytes and non-overlapping.
    unsafe {
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let first_vec = _mm512_set1_epi32(first_word as i32);
        let mut dacc = _mm512_setzero_si512();
        let mut aand = _mm512_set1_epi8(-1);
        let mut i = 0usize;
        while i < lim {
            let off = i * 4;
            let r = _mm512_loadu_si512(src.add(off).cast());
            _mm512_storeu_si512(dst.add(off).cast(), r);
            let m = if HAS_ALPHA {
                r
            } else {
                _mm512_or_si512(r, alpha_mask)
            };
            dacc = _mm512_or_si512(dacc, _mm512_xor_si512(m, first_vec));
            if HAS_ALPHA {
                aand = _mm512_and_si512(aand, m);
            }
            i += 16;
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
        let solid = tail_diff == 0 && _mm512_cmpneq_epi8_mask(dacc, _mm512_setzero_si512()) == 0;
        let opaque = !HAS_ALPHA
            || ((tail_alpha & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32
                && (_mm512_cmpeq_epi8_mask(aand, _mm512_set1_epi8(-1)) & 0x8888_8888_8888_8888)
                    == 0x8888_8888_8888_8888);
        (solid, opaque)
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn validate_palette_indices_impl(n_colors: usize, packed: &[u8]) -> bool {
    let len = packed.len();
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and all loads stay in `0..len`.
    unsafe {
        if n_colors == 3 {
            let lim = (len / 64) * 64;
            let mut acc = _mm512_setzero_si512();
            let mut i = 0usize;
            while i < lim {
                let v = _mm512_loadu_si512(packed.as_ptr().add(i).cast());
                acc = _mm512_or_si512(acc, _mm512_and_si512(v, _mm512_srli_epi16::<1>(v)));
                i += 64;
            }
            if _mm512_test_epi8_mask(acc, _mm512_set1_epi8(0x55)) != 0 {
                return false;
            }
            validate_palette_indices_scalar(3, &packed[lim..])
        } else if (5..16).contains(&n_colors) {
            let lim = (len / 64) * 64;
            let mask_0f = _mm512_set1_epi8(0x0F);
            let mut max_lo = _mm512_setzero_si512();
            let mut max_hi = _mm512_setzero_si512();
            let mut i = 0usize;
            while i < lim {
                let v = _mm512_loadu_si512(packed.as_ptr().add(i).cast());
                max_lo = _mm512_max_epu8(max_lo, _mm512_and_si512(v, mask_0f));
                max_hi = _mm512_max_epu8(max_hi, _mm512_andnot_si512(mask_0f, v));
                i += 64;
            }
            let combined = _mm512_max_epu8(max_lo, _mm512_srli_epi16::<4>(max_hi));
            let excess = _mm512_subs_epu8(combined, _mm512_set1_epi8((n_colors - 1) as i8));
            if _mm512_cmpneq_epi8_mask(excess, _mm512_setzero_si512()) != 0 {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[lim..])
        } else if (17..MAX_PALETTE_COLORS).contains(&n_colors) {
            let lim128 = (len / 128) * 128;
            let mut max0 = _mm512_setzero_si512();
            let mut max1 = _mm512_setzero_si512();
            let mut i = 0usize;
            while i < lim128 {
                max0 = _mm512_max_epu8(max0, _mm512_loadu_si512(packed.as_ptr().add(i).cast()));
                max1 =
                    _mm512_max_epu8(max1, _mm512_loadu_si512(packed.as_ptr().add(i + 64).cast()));
                i += 128;
            }
            if i + 64 <= len {
                max0 = _mm512_max_epu8(max0, _mm512_loadu_si512(packed.as_ptr().add(i).cast()));
                i += 64;
            }
            let combined = _mm512_max_epu8(max0, max1);
            let excess = _mm512_subs_epu8(combined, _mm512_set1_epi8((n_colors - 1) as i8));
            if _mm512_cmpneq_epi8_mask(excess, _mm512_setzero_si512()) != 0 {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[i..])
        } else {
            true
        }
    }
}

#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn pack_palette_indices_impl(indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize {
    let n = indices.len();
    let out_len = packed_palette_indices_len(n, n_colors);
    debug_assert!(packed.len() >= out_len);
    if n_colors <= 1 {
        return 0;
    }
    // SAFETY: Caller guarantees AVX-512BW/VL/VBMI and `packed.len() >= out_len`.
    unsafe {
        let src = indices.as_ptr();
        let dst = packed.as_mut_ptr();
        if n_colors <= 2 {
            let lim = (n / 64) * 64;
            let ones = _mm512_set1_epi8(1);
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v = _mm512_loadu_si512(src.add(i).cast());
                let mask = _mm512_test_epi8_mask(v, ones);
                dst.add(oi).cast::<u64>().write_unaligned(mask.to_le());
                i += 64;
                oi += 8;
            }
            if lim < n {
                pack_palette_indices_scalar(&indices[lim..], 2, &mut packed[oi..]);
            }
        } else if n_colors <= 4 {
            let lim = (n / 64) * 64;
            let mask3 = _mm512_set1_epi8(3);
            let mul1 = _mm512_set1_epi16(0x0401);
            let mul2 = _mm512_set1_epi32(0x0010_0001);
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v = _mm512_and_si512(_mm512_loadu_si512(src.add(i).cast()), mask3);
                let t1 = _mm512_maddubs_epi16(v, mul1);
                let t2 = _mm512_madd_epi16(t1, mul2);
                _mm_storeu_si128(dst.add(oi).cast(), _mm512_cvtepi32_epi8(t2));
                i += 64;
                oi += 16;
            }
            if lim < n {
                pack_palette_indices_scalar(&indices[lim..], 4, &mut packed[oi..]);
            }
        } else if n_colors <= 16 {
            let lim = (n / 64) * 64;
            let mask_0f = _mm512_set1_epi8(0x0F);
            let mul16 = _mm512_set1_epi16(0x1001);
            let mut i = 0usize;
            let mut oi = 0usize;
            while i < lim {
                let v = _mm512_and_si512(_mm512_loadu_si512(src.add(i).cast()), mask_0f);
                let t = _mm512_maddubs_epi16(v, mul16);
                _mm256_storeu_si256(dst.add(oi).cast::<__m256i>(), _mm512_cvtepi16_epi8(t));
                i += 64;
                oi += 32;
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
        // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, `packed` bounds, and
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
        // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, `packed` bounds, and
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
        // SAFETY: Caller guarantees AVX-512BW/VL/VBMI, `packed` bounds, and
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
unsafe fn decode_palette_8bpp_row_impl<const STREAM: bool>(
    lut: &[u32; MAX_PALETTE_COLORS],
    packed_row: &[u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let tw = dst.len();
    debug_assert_eq!(packed_row.len(), tw);
    debug_assert!(
        !STREAM || ((dst.as_mut_ptr() as usize).is_multiple_of(64) && tw.is_multiple_of(16))
    );
    let lim = if STREAM { tw } else { (tw / 16) * 16 };
    // SAFETY: Caller guarantees AVX-512F, `packed_row.len() == tw`, and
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

#[derive(Copy, Clone)]
pub(super) struct Kernel(());

impl Kernel {
    /// # Safety
    /// Caller must have verified CPU support for `avx512bw + avx512vl + avx512vbmi`.
    #[inline(always)]
    pub(super) unsafe fn new_unchecked() -> Self {
        Self(())
    }
}

impl RowKernel for Kernel {
    const STREAM_ALIGN: usize = 64;

    #[inline(always)]
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    ) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { bgra_to_subgreen_bgr3_impl::<HAS_ALPHA>(src, dst_bgr, dst_alpha) }
    }

    #[inline(always)]
    fn row_sub3_forward_and_sads(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_sub3_forward_and_sads_impl(cur, dst) }
    }

    #[inline(always)]
    fn row_up_forward_and_sads_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4] {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_up_forward_and_sads_all4_impl(cur, prev, dst_up) }
    }

    #[inline(always)]
    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_sub3_forward_impl(src, dst) }
    }

    #[inline(always)]
    fn row_sub3_forward_in_place(self, buf: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_sub3_forward_in_place_impl(buf) }
    }

    #[inline(always)]
    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_sub3_inverse_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_up_inverse_impl(src, prev, dst) }
    }

    #[inline(always)]
    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds 64-byte alignment on `dst` when `STREAM` is `true`.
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds 64-byte alignment on `dst` when `STREAM` is `true`.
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds 64-byte alignment on `dst` when `STREAM` is `true`.
        unsafe { splat_row_impl::<STREAM>(dst, pixel) }
    }

    #[inline(always)]
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds 64-byte alignment and 16-pixel multiple length.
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
        debug_assert!(CONST_ALPHA || alpha_row.len() == tw);
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and `merge_bgrx_alpha_row_ptr` loads each vector before storing back.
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { is_constant_plane_impl(data) }
    }

    #[inline(always)]
    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_sub1_forward_impl(src, dst) }
    }

    #[inline(always)]
    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_up_forward_impl(cur, prev, dst) }
    }

    #[inline(always)]
    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]) {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
        unsafe { row_sub1_inverse_impl(src, dst) }
    }

    #[inline(always)]
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)> {
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support.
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
        // SAFETY: `self` witnesses `avx512bw + avx512vl + avx512vbmi` support,
        // and caller upholds pointer bounds and non-overlapping invariants.
        unsafe { copy_and_scan_row_impl::<HAS_ALPHA>(src, dst, n_px, first_word) }
    }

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
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller guarantees non-overlapping ranges.
        unsafe { copy_bytes_stream_impl(src, dst, len) }
    }

    #[inline(always)]
    unsafe fn scan_bimodal_row(self, row_ptr: *const Vec4u8, tw: usize) -> (usize, usize, usize) {
        // SAFETY: `self` witnesses AVX-512BW/VL/VBMI; caller guarantees `row_ptr` valid for `tw >= 2`.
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
        // SAFETY: `self` witnesses CPU features; caller upholds band bounds invariants.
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
        if let Some(scans) = ctx.slot_scans {
            if tile_hash::has_hw_vaes() {
                // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_vaes()`
                // verified `avx512f + avx512bw + avx512vl + vaes + aes`, and
                // caller upholds disjoint-row shadow bounds.
                unsafe {
                    diff_and_update_active_band_vaes::<HAS_ALPHA>(
                        ctx, scans, qx_bboxes, trigger_y, full_count,
                    );
                }
                return;
            }
            if tile_hash::has_hw_aes() {
                // SAFETY: `self` witnesses this tier's SIMD support, `has_hw_aes()`
                // verified `aes`, and caller upholds disjoint-row shadow bounds.
                unsafe {
                    diff_and_update_active_band_aes::<HAS_ALPHA>(
                        ctx, scans, qx_bboxes, trigger_y, full_count,
                    );
                }
                return;
            }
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
        if tile_hash::has_hw_vaes() {
            // SAFETY: `self` witnesses AVX-512BW/VL/VBMI, `has_hw_vaes()`
            // verified `avx512f + avx512bw + avx512vl + vaes + aes`, and
            // caller upholds disjoint-row shadow bounds.
            return unsafe {
                screen_and_diff_row_band_vaes::<HAS_ALPHA>(self, ctx, scans, prev_hashes)
            };
        }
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

impl_finish_active_row_band_aes!(
    "avx512bw,avx512vl,avx512vbmi",
    "avx512bw,avx512vl,avx512vbmi,aes"
);

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,vaes")]
unsafe fn diff_and_update_active_band_vaes<const HAS_ALPHA: bool>(
    ctx: &ActiveRowBandCtx<'_>,
    scans: &crate::filtering::tile_cache::SlotScans,
    qx_bboxes: &mut [QuadBbox],
    trigger_y: usize,
    mut full_count: usize,
) {
    use std::ptr;
    use std::slice;
    use std::sync::atomic::Ordering;

    use crate::filtering::phase_a::CROP_CACHE_LOOKUP_MIN_PIXELS;
    use crate::filtering::phase_a::CROP_MAX_AREA_PCT;
    use crate::filtering::phase_a::STACK_HASH_CAP;
    use crate::filtering::phase_a::SlotDirty;
    use crate::filtering::tile_hash::BandRowAction;
    use crate::filtering::tile_hash::RowTileHasher;
    use crate::filtering::tile_hash::x86_vaes;
    use crate::serialization::framing::SUBTILE_W;

    let width = ctx.width;
    let stride = ctx.stride;
    let stride_px = stride / 4;
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    let ch = y1 - y0;
    let n_qx = ctx.dirty_slots.len();
    let key = scans.key();

    let mut stack_actions = [BandRowAction::Skip; STACK_HASH_CAP];
    let mut heap_actions;
    let qx_actions: &mut [BandRowAction] = if n_qx <= STACK_HASH_CAP {
        &mut stack_actions[..n_qx]
    } else {
        heap_actions = vec![BandRowAction::Skip; n_qx];
        &mut heap_actions
    };
    let mut stack_hashers = [MaybeUninit::<RowTileHasher>::uninit(); STACK_HASH_CAP];
    let mut heap_hashers;
    let qx_hashers: &mut [MaybeUninit<RowTileHasher>] = if n_qx <= STACK_HASH_CAP {
        &mut stack_hashers[..n_qx]
    } else {
        heap_hashers = vec![MaybeUninit::<RowTileHasher>::uninit(); n_qx];
        &mut heap_hashers
    };

    let absorbed_init = (trigger_y - y0) + 1;
    let mut x = 0usize;
    for ((bbox, act), slot_h) in qx_bboxes
        .iter()
        .zip(qx_actions.iter_mut())
        .zip(qx_hashers.iter_mut())
    {
        let cw = (width - x).min(SUBTILE_W);
        let start_next = if bbox.full {
            Some(BandRowAction::CopyAndAbsorb)
        } else if ctx.cache_non_empty && bbox.is_dirty() {
            let area = usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
            (area >= CROP_CACHE_LOOKUP_MIN_PIXELS).then_some(BandRowAction::AbsorbShadow)
        } else {
            None
        };
        if let Some(next) = start_next {
            // SAFETY: Rows `[y0, trigger_y]` are finalized in `shadow`.
            let h = unsafe {
                x86_vaes::start_row_hasher_from_shadow::<HAS_ALPHA>(
                    key,
                    ctx.shadow.base.cast_const(),
                    stride,
                    x * 4,
                    y0,
                    cw,
                    ch,
                    absorbed_init,
                )
            };
            slot_h.write(h);
            *act = next;
        }
        x += cw;
    }

    if trigger_y + 1 < y1 && width > 0 {
        let last_end = (y1 - 1) * stride + width * 4;
        assert!(last_end <= ctx.data.len());
    }

    let rk = x86_vaes::load_round_key(key);
    let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
    let src_base = ctx.data.ptr();

    for y in (trigger_y + 1)..y1 {
        if full_count == n_qx {
            // SAFETY: Bounds validated above; every hasher slot is initialized.
            unsafe {
                x86_vaes::copy_and_absorb_band_rows::<HAS_ALPHA, false>(
                    key,
                    src_base,
                    ctx.shadow.base,
                    stride,
                    width,
                    y,
                    y1,
                    qx_hashers,
                );
            }
            break;
        }

        let ry = y - y0;
        let row_off = y * stride;
        // SAFETY: `[y0, y1)` bounds validated above; `shadow` is exclusively owned.
        let src_row_base = unsafe { src_base.add(row_off) };
        let sh_row_base = unsafe { ctx.shadow.base.add(row_off) };
        let (_, row_after) = ctx.aos.split_at(y * stride_px);
        let (mut rem_aos, _) = row_after.split_at(width);
        let dst_row = unsafe { slice::from_raw_parts_mut(sh_row_base.cast::<Vec4u8>(), width) };

        let mut x = 0usize;
        for ((bbox, act), slot_h) in qx_bboxes
            .iter_mut()
            .zip(qx_actions.iter_mut())
            .zip(qx_hashers.iter_mut())
        {
            let cw = (width - x).min(SUBTILE_W);
            let (src_chunk, rest_aos) = rem_aos.split_at(cw);
            rem_aos = rest_aos;
            let x_bytes = x * 4;
            if bbox.full {
                // SAFETY: `bbox.full` guarantees `slot_h` was initialized and
                // transitioned to `CopyAndAbsorb` on an earlier row.
                let h = unsafe { slot_h.assume_init_mut() };
                // SAFETY: Caller verified VAES support and exclusive row bounds.
                unsafe {
                    x86_vaes::x86_vaes_absorb_one_hasher_row!(
                        HAS_ALPHA,
                        true,
                        false,
                        h,
                        src_row_base.add(x_bytes),
                        sh_row_base.add(x_bytes),
                        rk,
                        alpha_mask
                    );
                }
            } else {
                let dst_chunk = &mut dst_row[x..x + cw];
                let mut became_full = false;
                let mut dirty = false;
                // SAFETY: Caller guarantees AVX-512BW/VL/VBMI is enabled.
                if let Some((fx, lx)) =
                    unsafe { diff_and_update_row_impl::<HAS_ALPHA>(src_chunk, dst_chunk) }
                {
                    dirty = true;
                    let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
                    became_full = bbox.record_row(ry, fx, lx, max_crop_area);
                    if became_full {
                        full_count += 1;
                    }
                }
                if *act != BandRowAction::Skip {
                    // SAFETY: Non-`Skip` guarantees `slot_h` is initialized;
                    // `sh_row_base + x_bytes` is L1d-hot from the diff above.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: Caller verified VAES support and exclusive row bounds.
                    unsafe {
                        x86_vaes::x86_vaes_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            false,
                            false,
                            h,
                            sh_row_base.cast_const().add(x_bytes),
                            ptr::null_mut(),
                            rk,
                            alpha_mask
                        );
                    }
                    if became_full {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                } else if dirty {
                    let area =
                        usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                    if became_full || (ctx.cache_non_empty && area >= CROP_CACHE_LOOKUP_MIN_PIXELS)
                    {
                        // SAFETY: Rows `[y0, y]` are finalized in `shadow`.
                        let h = unsafe {
                            x86_vaes::start_row_hasher_from_shadow::<HAS_ALPHA>(
                                key,
                                ctx.shadow.base.cast_const(),
                                stride,
                                x_bytes,
                                y0,
                                cw,
                                ch,
                                ry + 1,
                            )
                        };
                        slot_h.write(h);
                        *act = if became_full {
                            BandRowAction::CopyAndAbsorb
                        } else {
                            BandRowAction::AbsorbShadow
                        };
                    }
                }
            }
            x += cw;
        }
    }

    // SAFETY: Every non-`Skip` slot was initialized and absorbed all `ch` rows.
    unsafe {
        x86_vaes::finish_band_hashers(key, qx_actions, qx_hashers, ctx.slot_base, scans);
    }

    for (slot, bbox) in ctx.dirty_slots.iter().zip(qx_bboxes.iter()) {
        if bbox.full {
            slot.store(SlotDirty::FULL_RAW, Ordering::Relaxed);
        } else if bbox.is_dirty() {
            let crop_area =
                usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
            let has_quad_hash = ctx.cache_non_empty && crop_area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
            slot.store(
                SlotDirty::encode_cropped(
                    bbox.min_x,
                    bbox.max_x,
                    bbox.min_y,
                    bbox.max_y,
                    has_quad_hash,
                ),
                Ordering::Relaxed,
            );
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,vaes")]
unsafe fn screen_and_diff_row_band_vaes<const HAS_ALPHA: bool>(
    kernel: Kernel,
    ctx: &ActiveRowBandCtx<'_>,
    scans: &crate::filtering::tile_cache::SlotScans,
    prev_hashes: &mut [tile_hash::TileHash],
) -> bool {
    use std::arch::x86_64::_mm512_aesenc_epi128;

    use crate::filtering::phase_a::SCREEN_MAX_MISMATCHES;
    use crate::filtering::tile_hash::leaf_meta;
    use crate::filtering::tile_hash::x86_vaes;
    use crate::serialization::framing::SUBTILE_W;
    use crate::serialization::framing::TileRect;

    let width = ctx.width;
    let stride = ctx.stride;
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    let ch = y1 - y0;
    let n_qx = ctx.dirty_slots.len();
    debug_assert_eq!(prev_hashes.len(), n_qx);
    if width == 0 || ch == 0 {
        return true;
    }
    let last_end = (y1 - 1) * stride + width * 4;
    assert!(last_end <= ctx.data.len());

    let key = scans.key();
    let rk = x86_vaes::load_round_key(key);
    let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
    let src_base = ctx.data.ptr();
    let (full_meta_lo, full_meta_hi) = leaf_meta(SUBTILE_W as u32, ch as u32);
    let mut mismatches = 0usize;

    // Screen one `<= 128x128` quadrant at a time using 1× 512-bit `vaesenc`
    // per 64 B (`8` rounds per 512 B row instead of `32` 128-bit rounds).
    for qx in 0..n_qx {
        let x0 = qx * SUBTILE_W;
        let cw = (width - x0).min(SUBTILE_W);
        let q_hash = if cw == SUBTILE_W {
            let (mut state, meta) = x86_vaes::init_state(key, full_meta_lo, full_meta_hi);
            // SAFETY: Validated `last_end <= ctx.data.len()` above.
            let mut row_ptr = unsafe { src_base.add(y0 * stride + x0 * 4) };
            for _ in 0..ch {
                // SAFETY: `cw == SUBTILE_W == 128` (`512` bytes) is strictly in bounds.
                unsafe {
                    for off in [0usize, 64, 128, 192, 256, 320, 384, 448] {
                        let mut v = _mm512_loadu_si512(row_ptr.add(off).cast());
                        if !HAS_ALPHA {
                            v = _mm512_or_si512(v, alpha_mask);
                        }
                        state = _mm512_aesenc_epi128(_mm512_xor_si512(state, v), rk);
                    }
                    row_ptr = row_ptr.add(stride);
                }
            }
            x86_vaes::finalize(key, state, meta)
        } else {
            let qrect = TileRect {
                x: x0 as u32,
                y: y0 as u32,
                w: cw as u32,
                h: ch as u32,
            };
            // SAFETY: Validated `last_end <= ctx.data.len()` above.
            unsafe { x86_vaes::hash_rect_only_raw::<HAS_ALPHA>(key, src_base, stride, qrect) }
        };

        if q_hash != prev_hashes[qx] {
            // SAFETY: Quadrant `qx` over `[y0, y1)` is exclusively owned.
            let dirty = unsafe {
                diff_and_update_single_quad_impl::<HAS_ALPHA>(
                    kernel,
                    ctx,
                    scans,
                    qx,
                    &mut prev_hashes[qx],
                )
            };
            if dirty {
                mismatches += 1;
                if mismatches > SCREEN_MAX_MISMATCHES && qx + 1 < n_qx {
                    // SAFETY: `qx + 1 < n_qx` and band is exclusively owned.
                    return unsafe {
                        finish_screen_bailout_impl::<HAS_ALPHA>(
                            kernel,
                            ctx,
                            scans,
                            qx + 1,
                            prev_hashes,
                        )
                    };
                }
            }
        }
    }
    true
}

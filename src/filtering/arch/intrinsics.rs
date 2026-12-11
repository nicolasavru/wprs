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

//! Leaf SIMD intrinsic wrappers for intrinsics not yet emulated by Miri.
//!
//! On non-Miri builds, every item re-exports the exact `std::arch` intrinsic
//! directly so release assembly and target-feature checking are completely
//! unchanged. Under `#[cfg(miri)]`, each shim preserves the hardware contract
//! (alignment assertions for non-temporal streaming stores, exact Intel SDM
//! lane shift semantics, and exact ARMv8 Crypto `AESE`/`AESMC` round math) so
//! Miri verifies all x86_64 and AArch64 SIMD kernels end-to-end.

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(in crate::filtering) use std::arch::x86_64::_mm_sfence;
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(unused_imports)]
pub(in crate::filtering) use std::arch::x86_64::_mm_stream_si128;
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(unused_imports)]
pub(in crate::filtering) use std::arch::x86_64::_mm256_stream_si256;
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(in crate::filtering) use std::arch::x86_64::_mm512_srlv_epi32;
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(in crate::filtering) use std::arch::x86_64::_mm512_stream_si512;

#[cfg(all(target_arch = "x86_64", miri))]
mod x86_miri {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::__m512i;
    use std::arch::x86_64::_mm512_loadu_si512;
    use std::arch::x86_64::_mm512_storeu_si512;
    use std::ptr;

    /// Miri shim for `_mm_stream_si128` (`MOVNTDQ m128, xmm`).
    ///
    /// # Safety
    /// Caller must ensure `mem_addr` is 16-byte aligned and valid for an
    /// aligned write of 16 bytes with no concurrent conflicting accesses.
    #[inline]
    #[target_feature(enable = "sse2")]
    #[allow(dead_code)]
    pub(in crate::filtering) unsafe fn _mm_stream_si128(mem_addr: *mut __m128i, a: __m128i) {
        const { assert!(align_of::<__m128i>() == 16) };
        assert!(
            mem_addr.is_aligned(),
            "`_mm_stream_si128` requires a 16-byte aligned destination pointer: {mem_addr:p}"
        );
        // SAFETY: `mem_addr` is verified 16-byte aligned above; caller
        // guarantees `mem_addr` is valid for an aligned 16-byte write.
        unsafe { ptr::write(mem_addr, a) };
    }

    /// Miri shim for `_mm256_stream_si256` (`VMOVNTDQ m256, ymm`).
    ///
    /// # Safety
    /// Caller must ensure `mem_addr` is 32-byte aligned and valid for an
    /// aligned write of 32 bytes with no concurrent conflicting accesses.
    #[inline]
    #[target_feature(enable = "avx")]
    #[allow(dead_code)]
    pub(in crate::filtering) unsafe fn _mm256_stream_si256(mem_addr: *mut __m256i, a: __m256i) {
        const { assert!(align_of::<__m256i>() == 32) };
        assert!(
            mem_addr.is_aligned(),
            "`_mm256_stream_si256` requires a 32-byte aligned destination pointer: {mem_addr:p}"
        );
        // SAFETY: `mem_addr` is verified 32-byte aligned above; caller
        // guarantees `mem_addr` is valid for an aligned 32-byte write.
        unsafe { ptr::write(mem_addr, a) };
    }

    /// Miri shim for `_mm512_stream_si512` (`VMOVNTDQ m512, zmm`).
    ///
    /// # Safety
    /// Caller must ensure `mem_addr` is 64-byte aligned and valid for an
    /// aligned write of 64 bytes with no concurrent conflicting accesses.
    #[inline]
    #[target_feature(enable = "avx512f")]
    #[allow(dead_code)]
    pub(in crate::filtering) unsafe fn _mm512_stream_si512(mem_addr: *mut __m512i, a: __m512i) {
        const { assert!(align_of::<__m512i>() == 64) };
        assert!(
            mem_addr.is_aligned(),
            "`_mm512_stream_si512` requires a 64-byte aligned destination pointer: {mem_addr:p}"
        );
        // SAFETY: `mem_addr` is verified 64-byte aligned above; caller
        // guarantees `mem_addr` is valid for an aligned 64-byte write.
        unsafe { ptr::write(mem_addr, a) };
    }

    /// Miri shim for `_mm_sfence`.
    ///
    /// Sound no-op under Miri: the `#[cfg(miri)]` streaming-store shims above
    /// perform ordinary synchronous aligned writes (not weakly-ordered WC
    /// stores). Do NOT replace this with `atomic::fence(SeqCst)`, which would
    /// fabricate cross-thread happens-before edges and could hide real data
    /// races.
    #[inline]
    #[target_feature(enable = "sse")]
    #[allow(dead_code)]
    pub(in crate::filtering) fn _mm_sfence() {}

    /// Miri shim for `_mm512_srlv_epi32` (`VPSRLVD zmm, zmm, zmm`).
    ///
    /// Exact Intel SDM semantics: shifts each of the 16 unsigned 32-bit lanes
    /// right by the corresponding lane of `count`, yielding `0` whenever the
    /// shift count is `>= 32`.
    // TODO(https://github.com/rust-lang/miri/issues/5725): remove once Miri
    // implements `_mm512_srlv_epi32`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    #[allow(dead_code)]
    pub(in crate::filtering) fn _mm512_srlv_epi32(a: __m512i, count: __m512i) -> __m512i {
        let mut a_lanes = [0u32; 16];
        let mut c_lanes = [0u32; 16];
        // SAFETY: Both arrays are 64-byte stack buffers valid for unaligned
        // 512-bit stores, and this function enables `avx512f`.
        unsafe {
            _mm512_storeu_si512(a_lanes.as_mut_ptr().cast(), a);
            _mm512_storeu_si512(c_lanes.as_mut_ptr().cast(), count);
        }
        let mut out = [0u32; 16];
        for i in 0..16 {
            out[i] = a_lanes[i].checked_shr(c_lanes[i]).unwrap_or(0);
        }
        // SAFETY: `out` is a 64-byte initialized stack array valid for an
        // unaligned 512-bit load, and this function enables `avx512f`.
        unsafe { _mm512_loadu_si512(out.as_ptr().cast()) }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(in crate::filtering) use std::arch::aarch64::vabdq_u8;
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(in crate::filtering) use std::arch::aarch64::vaeseq_u8;
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(in crate::filtering) use std::arch::aarch64::vaesmcq_u8;
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(in crate::filtering) use std::arch::aarch64::vld2q_u8;

#[cfg(all(target_arch = "x86_64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use x86_miri::_mm_sfence;
#[cfg(all(target_arch = "x86_64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use x86_miri::_mm_stream_si128;
#[cfg(all(target_arch = "x86_64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use x86_miri::_mm256_stream_si256;
#[cfg(all(target_arch = "x86_64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use x86_miri::_mm512_srlv_epi32;
#[cfg(all(target_arch = "x86_64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use x86_miri::_mm512_stream_si512;

#[cfg(all(target_arch = "aarch64", miri))]
mod aarch64_miri {
    use std::arch::aarch64::uint8x16_t;
    use std::arch::aarch64::uint8x16x2_t;
    use std::arch::aarch64::vandq_u8;
    use std::arch::aarch64::vdupq_n_u8;
    use std::arch::aarch64::veorq_u8;
    use std::arch::aarch64::vld1q_u8;
    use std::arch::aarch64::vmaxq_u8;
    use std::arch::aarch64::vminq_u8;
    use std::arch::aarch64::vqtbl1q_u8;
    use std::arch::aarch64::vshlq_n_u8;
    use std::arch::aarch64::vshrq_n_u8;
    use std::arch::aarch64::vsubq_u8;
    use std::arch::aarch64::vuzp1q_u8;
    use std::arch::aarch64::vuzp2q_u8;
    use std::mem;

    /// Standard FIPS-197 AES SubBytes lookup table.
    const AES_SBOX: [u8; 256] = [
        0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB,
        0x76, 0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4,
        0x72, 0xC0, 0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71,
        0xD8, 0x31, 0x15, 0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2,
        0xEB, 0x27, 0xB2, 0x75, 0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6,
        0xB3, 0x29, 0xE3, 0x2F, 0x84, 0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB,
        0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF, 0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45,
        0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8, 0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5,
        0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2, 0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44,
        0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73, 0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A,
        0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB, 0xE0, 0x32, 0x3A, 0x0A, 0x49,
        0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79, 0xE7, 0xC8, 0x37, 0x6D,
        0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08, 0xBA, 0x78, 0x25,
        0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A, 0x70, 0x3E,
        0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E, 0xE1,
        0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
        0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB,
        0x16,
    ];

    /// Miri shim for `vabdq_u8` (`UABD Vd.16B, Vn.16B, Vm.16B`).
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(dead_code)]
    pub(in crate::filtering) fn vabdq_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vsubq_u8(vmaxq_u8(a, b), vminq_u8(a, b))
    }

    /// Miri shim for `vld2q_u8` (`LD2 {Vt.16B, Vt2.16B}, [Xn]`).
    ///
    /// De-interleaves 32 bytes from `a` into two 16-byte vectors containing the
    /// even-indexed and odd-indexed bytes respectively.
    ///
    /// # Safety
    /// Caller must ensure `a` is valid for reads of 32 consecutive initialized
    /// `u8` bytes.
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(dead_code)]
    pub(in crate::filtering) unsafe fn vld2q_u8(a: *const u8) -> uint8x16x2_t {
        // SAFETY: Caller guarantees `a` is valid for reads of 32 bytes.
        let (lo, hi) = unsafe { (vld1q_u8(a), vld1q_u8(a.add(16))) };
        uint8x16x2_t(vuzp1q_u8(lo, hi), vuzp2q_u8(lo, hi))
    }

    /// Miri shim for ARMv8 Crypto `vaeseq_u8` (`AESE Vd.16B, Vn.16B`):
    /// `SubBytes(ShiftRows(AddRoundKey(data, key)))`.
    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(dead_code)]
    pub(in crate::filtering) fn vaeseq_u8(data: uint8x16_t, key: uint8x16_t) -> uint8x16_t {
        // SAFETY: `uint8x16_t` and `[u8; 16]` have identical 16-byte lane-0..15
        // representation on little-endian AArch64.
        let x: [u8; 16] = unsafe { mem::transmute(veorq_u8(data, key)) };
        // Column-major ShiftRows permutation (`[0, 5, 10, 15, 4, 9, ...]`)
        // fused with FIPS-197 SubBytes.
        let out = [
            AES_SBOX[usize::from(x[0])],
            AES_SBOX[usize::from(x[5])],
            AES_SBOX[usize::from(x[10])],
            AES_SBOX[usize::from(x[15])],
            AES_SBOX[usize::from(x[4])],
            AES_SBOX[usize::from(x[9])],
            AES_SBOX[usize::from(x[14])],
            AES_SBOX[usize::from(x[3])],
            AES_SBOX[usize::from(x[8])],
            AES_SBOX[usize::from(x[13])],
            AES_SBOX[usize::from(x[2])],
            AES_SBOX[usize::from(x[7])],
            AES_SBOX[usize::from(x[12])],
            AES_SBOX[usize::from(x[1])],
            AES_SBOX[usize::from(x[6])],
            AES_SBOX[usize::from(x[11])],
        ];
        // SAFETY: Same 16-byte SIMD lane representation as above.
        unsafe { mem::transmute(out) }
    }

    /// Miri shim for ARMv8 Crypto `vaesmcq_u8` (`AESMC Vd.16B, Vn.16B`):
    /// AES `MixColumns` over the four 4-byte columns of `data`.
    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(dead_code)]
    pub(in crate::filtering) fn vaesmcq_u8(data: uint8x16_t) -> uint8x16_t {
        // Per-column cyclic byte rotations by 1, 2, and 3 positions.
        // SAFETY: `[u8; 16]` and `uint8x16_t` have identical 16-byte layout.
        let (idx1, idx2, idx3): (uint8x16_t, uint8x16_t, uint8x16_t) = unsafe {
            (
                mem::transmute([1u8, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12]),
                mem::transmute([2u8, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13]),
                mem::transmute([3u8, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14]),
            )
        };
        let r1 = vqtbl1q_u8(data, idx1);
        let r2 = vqtbl1q_u8(data, idx2);
        let r3 = vqtbl1q_u8(data, idx3);
        let d = veorq_u8(data, r1);
        // `xtime(d)` in GF(2^8) modulo `x^8 + x^4 + x^3 + x + 1` (`0x1B`).
        let hi_mask = vsubq_u8(vdupq_n_u8(0), vshrq_n_u8::<7>(d));
        let x2_d = veorq_u8(vshlq_n_u8::<1>(d), vandq_u8(hi_mask, vdupq_n_u8(0x1B)));
        // `2*s0 ^ 3*s1 ^ s2 ^ s3 == xtime(s0 ^ s1) ^ s1 ^ s2 ^ s3` per lane.
        veorq_u8(veorq_u8(x2_d, r1), veorq_u8(r2, r3))
    }
}

#[cfg(all(target_arch = "aarch64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use aarch64_miri::vabdq_u8;
#[cfg(all(target_arch = "aarch64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use aarch64_miri::vaeseq_u8;
#[cfg(all(target_arch = "aarch64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use aarch64_miri::vaesmcq_u8;
#[cfg(all(target_arch = "aarch64", miri))]
#[allow(unused_imports)]
pub(in crate::filtering) use aarch64_miri::vld2q_u8;

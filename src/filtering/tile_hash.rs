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

//! Keyed 128-bit fused SIMD tile hasher for the inter-frame tile cache.
//!
//! Replaces intermediate-buffer hashing with an in-register, row-oriented
//! absorption primitive so `copy_and_hash_rect_to_shadow` reads each `wl_shm`
//! pixel once, stores raw bytes directly into (potentially uninitialized)
//! shadow memory, optionally masks `Xrgb8888` byte 3 to `0xFF` in-register,
//! and folds pixels directly into the MAC state without any scratch buffer.
//!
//! Backends (digests are strictly server-local to one [`TileHashKey`] and never
//! cross the wire):
//! - `x86_64` VAES-256 (`vaes + avx2 + aes`): RFC 10032 `AEGIS-128X2` MAC
//!   (2048-bit state in 8 YMM registers, 64 B/step, zero round-key registers).
//! - `x86_64` AES-NI (`aes`): RFC 10032 `AEGIS-128L` MAC (1024-bit state in 8
//!   XMM registers, 32 B/step unrolled 2× to 64 B/iter).
//! - `aarch64` ARMv8 AES (`aes` + NEON): 2-lane RFC 10032 `AEGIS-128X2` MAC
//!   (16 NEON registers), bit-identical to `x86_vaes256`.
//! - Portable fallback (non-AES CPUs and `wasm32`): inline `SipHash-2-4-128`
//!   (256-bit state, 128-bit key, full 128-bit cryptographic PRF).
//!
//! `combine_quad_hashes` uses RFC 10032 `AEGIS-128L` MAC on all hardware AES
//! tiers and `SipHash-2-4-128` on the portable tier.

#[cfg(target_arch = "wasm32")]
use std::collections::hash_map::RandomState;
#[cfg(target_arch = "wasm32")]
use std::hash::BuildHasher;

use crate::buffer_pointer::BufferPointer;
use crate::serialization::framing::TileRect;
use crate::vec4u8::Vec4u8;

/// 128-bit keyed digest of canonical tile pixels or combined quadrant digests.
pub type TileHash = [u8; 16];

const DOMAIN_LEAF: u64 = b'L' as u64;
const DOMAIN_PARENT: u64 = b'P' as u64;

const XRGB_ALPHA_MASK_U32: u32 = u32::from_le_bytes([0, 0, 0, 0xFF]);
const XRGB_ALPHA_MASK_U64: u64 = u64::from_le_bytes([0, 0, 0, 0xFF, 0, 0, 0, 0xFF]);

/// RFC 10032 Section 2 constant `C0`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
const AEGIS_C0: [u8; 16] = [
    0x00, 0x01, 0x01, 0x02, 0x03, 0x05, 0x08, 0x0d, 0x15, 0x22, 0x37, 0x59, 0x90, 0xe9, 0x79, 0x62,
];

/// RFC 10032 Section 2 constant `C1`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
const AEGIS_C1: [u8; 16] = [
    0xdb, 0x3d, 0x18, 0x55, 0x6d, 0xc2, 0x2f, 0xf1, 0x20, 0x11, 0x31, 0x42, 0x73, 0xb5, 0x28, 0xdd,
];

/// Pure-Rust FIPS-197 AES round: `MixColumns(ShiftRows(SubBytes(state))) ^ rk`.
///
/// Used once per connection to precompute [`TileHashKey`] AEGIS initial states
/// without any target-feature dependency, and in tests to verify RFC 10032
/// reference parity.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
fn aesenc_soft(state: [u8; 16], rk: [u8; 16]) -> [u8; 16] {
    const SBOX: [u8; 256] = [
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
    #[inline(always)]
    fn xtime(b: u8) -> u8 {
        (b << 1) ^ if (b & 0x80) != 0 { 0x1b } else { 0 }
    }
    let s = [
        SBOX[state[0] as usize],
        SBOX[state[5] as usize],
        SBOX[state[10] as usize],
        SBOX[state[15] as usize],
        SBOX[state[4] as usize],
        SBOX[state[9] as usize],
        SBOX[state[14] as usize],
        SBOX[state[3] as usize],
        SBOX[state[8] as usize],
        SBOX[state[13] as usize],
        SBOX[state[2] as usize],
        SBOX[state[7] as usize],
        SBOX[state[12] as usize],
        SBOX[state[1] as usize],
        SBOX[state[6] as usize],
        SBOX[state[11] as usize],
    ];
    let mut out = [0u8; 16];
    for c in 0..4 {
        let i = c * 4;
        let a0 = s[i];
        let a1 = s[i + 1];
        let a2 = s[i + 2];
        let a3 = s[i + 3];
        let t = a0 ^ a1 ^ a2 ^ a3;
        out[i] = a0 ^ t ^ xtime(a0 ^ a1) ^ rk[i];
        out[i + 1] = a1 ^ t ^ xtime(a1 ^ a2) ^ rk[i + 1];
        out[i + 2] = a2 ^ t ^ xtime(a2 ^ a3) ^ rk[i + 2];
        out[i + 3] = a3 ^ t ^ xtime(a3 ^ a0) ^ rk[i + 3];
    }
    out
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
#[inline(always)]
fn xor16(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = a[i] ^ b[i];
    }
    out
}

/// Pure-Rust RFC 10032 Section 3.3 `AEGIS-128L Update(M0, M1)`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
fn aegis128l_update_soft(s: &mut [[u8; 16]; 8], m0: [u8; 16], m1: [u8; 16]) {
    let t = s[7];
    s[7] = aesenc_soft(s[6], s[7]);
    s[6] = aesenc_soft(s[5], s[6]);
    s[5] = aesenc_soft(s[4], s[5]);
    s[4] = aesenc_soft(s[3], xor16(s[4], m1));
    s[3] = aesenc_soft(s[2], s[3]);
    s[2] = aesenc_soft(s[1], s[2]);
    s[1] = aesenc_soft(s[0], s[1]);
    s[0] = aesenc_soft(t, xor16(s[0], m0));
}

/// Per-connection random secret key for the 128-bit fused tile hasher.
///
/// Keyed randomly per connection from the OS CSPRNG (`getrandom`) so untrusted
/// pixels cannot construct offline or adaptive collisions. Precomputes RFC
/// 10032 `Init(key, nonce)` states once per connection so per-tile setup needs
/// zero AES key-schedule or init rounds.
#[repr(C, align(32))]
#[derive(Debug, Copy, Clone)]
pub struct TileHashKey {
    /// 128-bit secret key (also used directly by the `SipHash-2-4-128` portable
    /// fallback).
    raw_key: [u8; 16],
    /// Precomputed RFC 10032 `AEGIS-128L Init(key, nonce)` state (`8 × 16 B`).
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
    init_128l: [[u8; 16]; 8],
    /// Precomputed RFC 10032 `AEGIS-128X2 Init(key, nonce)` state (`8 × 32 B`,
    /// lane 0 in `[0..16]`, lane 1 in `[16..32]`).
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
    init_128x2: [[u8; 32]; 8],
}

impl TileHashKey {
    /// Constructs a key from an explicit 128-bit secret key and 128-bit nonce.
    fn from_key_nonce(key: [u8; 16], nonce: [u8; 16]) -> Self {
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", test)))]
        let _ = nonce;

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
        let (init_128l, init_128x2) = {
            // RFC 10032 Section 3.4: AEGIS-128L Init(key, nonce).
            let mut s_128l = [
                xor16(key, nonce),
                AEGIS_C1,
                AEGIS_C0,
                AEGIS_C1,
                xor16(key, nonce),
                xor16(key, AEGIS_C0),
                xor16(key, AEGIS_C1),
                xor16(key, AEGIS_C0),
            ];
            for _ in 0..10 {
                aegis128l_update_soft(&mut s_128l, nonce, key);
            }

            // RFC 10032 Section 5.4.2: AEGIS-128X2 Init(key, nonce), D = 2.
            let mut ctx0 = [0u8; 16];
            ctx0[0] = 0;
            ctx0[1] = 1;
            let mut ctx1 = [0u8; 16];
            ctx1[0] = 1;
            ctx1[1] = 1;

            let mut lane0 = [
                xor16(key, nonce),
                AEGIS_C1,
                AEGIS_C0,
                AEGIS_C1,
                xor16(key, nonce),
                xor16(key, AEGIS_C0),
                xor16(key, AEGIS_C1),
                xor16(key, AEGIS_C0),
            ];
            let mut lane1 = lane0;
            for _ in 0..10 {
                lane0[3] = xor16(lane0[3], ctx0);
                lane0[7] = xor16(lane0[7], ctx0);
                aegis128l_update_soft(&mut lane0, nonce, key);

                lane1[3] = xor16(lane1[3], ctx1);
                lane1[7] = xor16(lane1[7], ctx1);
                aegis128l_update_soft(&mut lane1, nonce, key);
            }

            let mut s_128x2 = [[0u8; 32]; 8];
            for i in 0..8 {
                s_128x2[i][..16].copy_from_slice(&lane0[i]);
                s_128x2[i][16..].copy_from_slice(&lane1[i]);
            }
            (s_128l, s_128x2)
        };

        Self {
            raw_key: key,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
            init_128l,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
            init_128x2,
        }
    }

    /// Generates a fresh per-connection random key from the OS CSPRNG.
    pub fn new_random() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut seed = [0u8; 32];
            getrandom::fill(&mut seed).expect("OS CSPRNG failed while generating TileHashKey");
            let key: [u8; 16] = *seed.first_chunk::<16>().unwrap();
            let nonce: [u8; 16] = *seed.last_chunk::<16>().unwrap();
            Self::from_key_nonce(key, nonce)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let s0 = RandomState::new();
            let s1 = RandomState::new();
            let mut key = [0u8; 16];
            let mut nonce = [0u8; 16];
            key[..8].copy_from_slice(&s0.hash_one(0x243F_6A88_85A3_08D3u64).to_le_bytes());
            key[8..].copy_from_slice(&s0.hash_one(0x1319_8A2E_0370_7344u64).to_le_bytes());
            nonce[..8].copy_from_slice(&s1.hash_one(0xA409_3822_299F_31D0u64).to_le_bytes());
            nonce[8..].copy_from_slice(&s1.hash_one(0x082E_FA98_EC4E_6C89u64).to_le_bytes());
            Self::from_key_nonce(key, nonce)
        }
    }

    #[cfg(test)]
    pub(crate) fn from_seed(mut state: u64) -> Self {
        let mut next_u64 = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut key = [0u8; 16];
        let mut nonce = [0u8; 16];
        key[..8].copy_from_slice(&next_u64().to_le_bytes());
        key[8..].copy_from_slice(&next_u64().to_le_bytes());
        nonce[..8].copy_from_slice(&next_u64().to_le_bytes());
        nonce[8..].copy_from_slice(&next_u64().to_le_bytes());
        Self::from_key_nonce(key, nonce)
    }
}

#[inline(always)]
fn leaf_meta(w: u32, h: u32) -> (u64, u64) {
    ((u64::from(w) << 32) | u64::from(h), DOMAIN_LEAF)
}

#[inline(always)]
fn parent_meta(w: u32, h: u32, n_quads: usize) -> (u64, u64) {
    (
        (u64::from(w) << 32) | u64::from(h),
        DOMAIN_PARENT | ((n_quads as u64) << 8),
    )
}

#[cfg(target_arch = "x86_64")]
mod x86_detect {
    #[cfg(not(all(
        target_feature = "vaes",
        target_feature = "avx2",
        target_feature = "aes",
    )))]
    use std::sync::atomic::AtomicU8;
    #[cfg(not(all(
        target_feature = "vaes",
        target_feature = "avx2",
        target_feature = "aes",
    )))]
    use std::sync::atomic::Ordering;

    #[cfg(not(all(
        target_feature = "vaes",
        target_feature = "avx2",
        target_feature = "aes",
    )))]
    const TIER_PORTABLE: u8 = 1;
    pub(super) const TIER_AES: u8 = 2;
    pub(super) const TIER_VAES256: u8 = 3;

    #[cfg(not(all(
        target_feature = "vaes",
        target_feature = "avx2",
        target_feature = "aes",
    )))]
    static CACHED_TIER: AtomicU8 = AtomicU8::new(0);

    #[cfg(not(all(
        target_feature = "vaes",
        target_feature = "avx2",
        target_feature = "aes",
    )))]
    #[cold]
    #[inline(never)]
    fn detect_uncached() -> u8 {
        let tier = if std::arch::is_x86_feature_detected!("vaes")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("aes")
        {
            TIER_VAES256
        } else if std::arch::is_x86_feature_detected!("aes") {
            TIER_AES
        } else {
            TIER_PORTABLE
        };
        CACHED_TIER.store(tier, Ordering::Relaxed);
        tier
    }

    #[inline(always)]
    pub(super) fn detect_tier() -> u8 {
        #[cfg(all(
            target_feature = "vaes",
            target_feature = "avx2",
            target_feature = "aes",
        ))]
        {
            TIER_VAES256
        }
        #[cfg(not(all(
            target_feature = "vaes",
            target_feature = "avx2",
            target_feature = "aes",
        )))]
        {
            let t = CACHED_TIER.load(Ordering::Relaxed);
            if t != 0 { t } else { detect_uncached() }
        }
    }
}

/// Returns whether the current CPU supports hardware AES tile hashing.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_hw_aes() -> bool {
    #[cfg(target_feature = "aes")]
    {
        true
    }
    #[cfg(not(target_feature = "aes"))]
    {
        x86_detect::detect_tier() >= x86_detect::TIER_AES
    }
}

/// Returns whether the current `x86_64` CPU supports 256-bit VAES tile hashing.
#[cfg(all(test, target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn has_hw_vaes() -> bool {
    x86_detect::detect_tier() == x86_detect::TIER_VAES256
}

/// Returns whether the current CPU supports hardware AES tile hashing.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
pub(crate) fn has_hw_aes() -> bool {
    #[cfg(target_feature = "aes")]
    {
        true
    }
    #[cfg(not(target_feature = "aes"))]
    {
        std::arch::is_aarch64_feature_detected!("aes")
    }
}

/// Returns whether the current CPU supports hardware AES tile hashing.
#[cfg(all(
    test,
    not(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))
))]
#[inline(always)]
pub(crate) fn has_hw_aes() -> bool {
    false
}

/// `x86_64` AES-NI backend implementing RFC 10032 `AEGIS-128L` MAC (and the
/// shared `AEGIS-128L` `combine_quad_hashes` for all x86 hardware AES tiers).
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_aes {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::_mm_aesenc_si128;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_or_si128;
    use std::arch::x86_64::_mm_set_epi32;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_set1_epi32;
    use std::arch::x86_64::_mm_setzero_si128;
    use std::arch::x86_64::_mm_storeu_si128;
    use std::arch::x86_64::_mm_xor_si128;
    use std::ptr;

    use super::TileHash;
    use super::TileHashKey;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use crate::serialization::framing::TileRect;

    #[inline]
    #[target_feature(enable = "aes")]
    pub(super) fn aegis128l_step(s: &mut [__m128i; 8], m0: __m128i, m1: __m128i) {
        let t = s[7];
        s[7] = _mm_aesenc_si128(s[6], s[7]);
        s[6] = _mm_aesenc_si128(s[5], s[6]);
        s[5] = _mm_aesenc_si128(s[4], s[5]);
        s[4] = _mm_aesenc_si128(s[3], _mm_xor_si128(s[4], m1));
        s[3] = _mm_aesenc_si128(s[2], s[3]);
        s[2] = _mm_aesenc_si128(s[1], s[2]);
        s[1] = _mm_aesenc_si128(s[0], s[1]);
        s[0] = _mm_aesenc_si128(t, _mm_xor_si128(s[0], m0));
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn load_init_state(key: &TileHashKey) -> [__m128i; 8] {
        [
            bytemuck::cast(key.init_128l[0]),
            bytemuck::cast(key.init_128l[1]),
            bytemuck::cast(key.init_128l[2]),
            bytemuck::cast(key.init_128l[3]),
            bytemuck::cast(key.init_128l[4]),
            bytemuck::cast(key.init_128l[5]),
            bytemuck::cast(key.init_128l[6]),
            bytemuck::cast(key.init_128l[7]),
        ]
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn init_state(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> [__m128i; 8] {
        let mut s = load_init_state(key);
        let m0 = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
        aegis128l_step(&mut s, m0, _mm_setzero_si128());
        s
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn finalize(mut s: [__m128i; 8], data_len_bits: u64) -> TileHash {
        let u = _mm_set_epi64x(128i64, data_len_bits as i64);
        let t = _mm_xor_si128(s[2], u);
        for _ in 0..7 {
            aegis128l_step(&mut s, t, t);
        }
        let tag = _mm_xor_si128(
            _mm_xor_si128(_mm_xor_si128(s[0], s[1]), _mm_xor_si128(s[2], s[3])),
            _mm_xor_si128(_mm_xor_si128(s[4], s[5]), s[6]),
        );
        bytemuck::cast(tag)
    }

    /// Loads `len` bytes (`len` in `{0, 4, 8, 12}`), optionally copies exact raw
    /// bytes to `dst`, masks `Xrgb8888` alpha bytes ONLY for loaded pixels, and
    /// zero-pads bytes `len..16`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes. When `COPY` is `true`, `dst`
    /// must be writable for `len` bytes and disjoint from `src`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn load_copy_tail_16<const HAS_ALPHA: bool, const COPY: bool>(
        src: *const u8,
        dst: *mut u8,
        len: usize,
    ) -> __m128i {
        let mut w0 = 0u32;
        let mut w1 = 0u32;
        let mut w2 = 0u32;
        if len >= 4 {
            // SAFETY: `len >= 4`, so `src` is readable for 4 bytes and (when `COPY`) `dst` is writable.
            let p0 = unsafe {
                let p = src.cast::<u32>().read_unaligned();
                if COPY {
                    dst.cast::<u32>().write_unaligned(p);
                }
                p
            };
            w0 = if HAS_ALPHA {
                p0
            } else {
                p0 | XRGB_ALPHA_MASK_U32
            };
            if len >= 8 {
                // SAFETY: `len >= 8`, so `src + 4` is readable for 4 bytes and `dst + 4` is writable.
                let p1 = unsafe {
                    let p = src.add(4).cast::<u32>().read_unaligned();
                    if COPY {
                        dst.add(4).cast::<u32>().write_unaligned(p);
                    }
                    p
                };
                w1 = if HAS_ALPHA {
                    p1
                } else {
                    p1 | XRGB_ALPHA_MASK_U32
                };
                if len >= 12 {
                    // SAFETY: `len >= 12`, so `src + 8` is readable for 4 bytes and `dst + 8` is writable.
                    let p2 = unsafe {
                        let p = src.add(8).cast::<u32>().read_unaligned();
                        if COPY {
                            dst.add(8).cast::<u32>().write_unaligned(p);
                        }
                        p
                    };
                    w2 = if HAS_ALPHA {
                        p2
                    } else {
                        p2 | XRGB_ALPHA_MASK_U32
                    };
                }
            }
        }
        _mm_set_epi32(0, w2 as i32, w1 as i32, w0 as i32)
    }

    /// Loads `len` bytes (`len` in `{4, 8, ..., 28}`), optionally copies raw
    /// bytes to `dst`, masks `Xrgb8888` alpha bytes ONLY for loaded pixels, and
    /// zero-pads bytes `len..32` into `(m0, m1)`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes (`len < 32`, multiple of 4). When
    /// `COPY` is `true`, `dst` must be writable for `len` bytes and disjoint
    /// from `src`.
    #[inline]
    #[target_feature(enable = "aes")]
    unsafe fn load_copy_tail_32<const HAS_ALPHA: bool, const COPY: bool>(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        alpha_mask: __m128i,
    ) -> (__m128i, __m128i) {
        if len >= 16 {
            // SAFETY: `len >= 16`, so `src` is readable for 16 bytes and (when `COPY`) `dst` is writable.
            let r0 = unsafe {
                let v = _mm_loadu_si128(src.cast::<__m128i>());
                if COPY {
                    _mm_storeu_si128(dst.cast::<__m128i>(), v);
                }
                v
            };
            let m0 = if HAS_ALPHA {
                r0
            } else {
                _mm_or_si128(r0, alpha_mask)
            };
            // SAFETY: Remaining `len - 16` bytes at `src + 16` / `dst + 16` are in bounds.
            let m1 = unsafe {
                load_copy_tail_16::<HAS_ALPHA, COPY>(src.add(16), dst.wrapping_add(16), len - 16)
            };
            (m0, m1)
        } else {
            // SAFETY: `len < 16` bytes at `src` / `dst` are in bounds.
            let m0 = unsafe { load_copy_tail_16::<HAS_ALPHA, COPY>(src, dst, len) };
            (m0, _mm_setzero_si128())
        }
    }

    /// Absorbs one row (`row_bytes` bytes, multiple of 4) into `s`, optionally
    /// storing exact raw bytes into `dst_row` in the same single load pass when
    /// `COPY` is `true`.
    ///
    /// # Safety
    /// `src_row` must be readable for `row_bytes` bytes. When `COPY` is `true`,
    /// `dst_row` must be writable for `row_bytes` bytes and disjoint from
    /// `src_row`.
    #[inline]
    #[target_feature(enable = "aes")]
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        row_bytes: usize,
        alpha_mask: __m128i,
        s: &mut [__m128i; 8],
    ) {
        let full64 = row_bytes & !63;
        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64 <= row_bytes`, within caller-validated row bounds.
            let (r0, r1, r2, r3) = unsafe {
                let r0 = _mm_loadu_si128(src_row.add(off).cast::<__m128i>());
                let r1 = _mm_loadu_si128(src_row.add(off + 16).cast::<__m128i>());
                let r2 = _mm_loadu_si128(src_row.add(off + 32).cast::<__m128i>());
                let r3 = _mm_loadu_si128(src_row.add(off + 48).cast::<__m128i>());
                if COPY {
                    _mm_storeu_si128(dst_row.add(off).cast::<__m128i>(), r0);
                    _mm_storeu_si128(dst_row.add(off + 16).cast::<__m128i>(), r1);
                    _mm_storeu_si128(dst_row.add(off + 32).cast::<__m128i>(), r2);
                    _mm_storeu_si128(dst_row.add(off + 48).cast::<__m128i>(), r3);
                }
                (r0, r1, r2, r3)
            };
            let (m0, m1, m2, m3) = if HAS_ALPHA {
                (r0, r1, r2, r3)
            } else {
                (
                    _mm_or_si128(r0, alpha_mask),
                    _mm_or_si128(r1, alpha_mask),
                    _mm_or_si128(r2, alpha_mask),
                    _mm_or_si128(r3, alpha_mask),
                )
            };
            aegis128l_step(s, m0, m1);
            aegis128l_step(s, m2, m3);
            off += 64;
        }
        if off + 32 <= row_bytes {
            // SAFETY: `off + 32 <= row_bytes`, within caller-validated row bounds.
            let (r0, r1) = unsafe {
                let r0 = _mm_loadu_si128(src_row.add(off).cast::<__m128i>());
                let r1 = _mm_loadu_si128(src_row.add(off + 16).cast::<__m128i>());
                if COPY {
                    _mm_storeu_si128(dst_row.add(off).cast::<__m128i>(), r0);
                    _mm_storeu_si128(dst_row.add(off + 16).cast::<__m128i>(), r1);
                }
                (r0, r1)
            };
            let (m0, m1) = if HAS_ALPHA {
                (r0, r1)
            } else {
                (_mm_or_si128(r0, alpha_mask), _mm_or_si128(r1, alpha_mask))
            };
            aegis128l_step(s, m0, m1);
            off += 32;
        }
        if off < row_bytes {
            // SAFETY: Remaining `row_bytes - off < 32` bytes are in bounds.
            let (m0, m1) = unsafe {
                load_copy_tail_32::<HAS_ALPHA, COPY>(
                    src_row.add(off),
                    dst_row.wrapping_add(off),
                    row_bytes - off,
                    alpha_mask,
                )
            };
            aegis128l_step(s, m0, m1);
        }
    }

    /// # Safety
    /// Caller must verify CPU AES-NI support and uphold
    /// [`super::hash_rect_from_shadow`] bounds invariants.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable.
            let mut row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
            for _ in 0..th {
                // SAFETY: `row_ptr` is readable for `row_bytes`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        row_ptr,
                        ptr::null_mut(),
                        row_bytes,
                        alpha_mask,
                        &mut s,
                    );
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        finalize(s, data_bytes * 8)
    }

    /// # Safety
    /// Caller must verify CPU AES-NI support and uphold
    /// [`super::copy_and_hash_rect_to_shadow`] bounds and exclusivity
    /// invariants.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn copy_and_hash_rect_to_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            let base_off = y0 * stride + x_bytes;

            // SAFETY: Caller guarantees `shadow_base` rows `0..copy_from_ry`
            // are initialized and readable for `row_bytes`.
            let mut sh_ptr = unsafe { shadow_base.add(base_off) };
            for _ in 0..copy_from_ry {
                // SAFETY: `sh_ptr` is readable for `row_bytes`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        sh_ptr.cast_const(),
                        ptr::null_mut(),
                        row_bytes,
                        alpha_mask,
                        &mut s,
                    );
                }
                sh_ptr = sh_ptr.wrapping_add(stride);
            }

            if copy_from_ry < th {
                // SAFETY: Caller validated `src_base` bounds and exclusive
                // `shadow_base` write access for rows `copy_from_ry..th`.
                let mut src_ptr = unsafe { src_base.add(base_off + copy_from_ry * stride) };
                for _ in copy_from_ry..th {
                    // SAFETY: `src_ptr` readable and `sh_ptr` writable for `row_bytes`, disjoint.
                    unsafe {
                        absorb_row::<HAS_ALPHA, true>(
                            src_ptr, sh_ptr, row_bytes, alpha_mask, &mut s,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
            }
        }
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        finalize(s, data_bytes * 8)
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let n = quad_hashes.len();
        let (meta_lo, meta_hi) = parent_meta(w, h, n);
        let mut s = init_state(key, meta_lo, meta_hi);
        match *quad_hashes {
            [q0, q1] => {
                aegis128l_step(&mut s, bytemuck::cast(q0), bytemuck::cast(q1));
            },
            [q0, q1, q2] => {
                aegis128l_step(&mut s, bytemuck::cast(q0), bytemuck::cast(q1));
                aegis128l_step(&mut s, bytemuck::cast(q2), _mm_setzero_si128());
            },
            [q0, q1, q2, q3] => {
                aegis128l_step(&mut s, bytemuck::cast(q0), bytemuck::cast(q1));
                aegis128l_step(&mut s, bytemuck::cast(q2), bytemuck::cast(q3));
            },
            _ => unreachable!("combine_quad_hashes requires 2..=4 quadrant hashes"),
        }
        let data_bytes = 32u64 + (n as u64) * 16;
        finalize(s, data_bytes * 8)
    }

    /// Computes raw RFC 10032 Section 8.1 `AEGISMAC-128L` over an arbitrary
    /// byte slice (used to verify published RFC 10032 Appendix A.8.1 test
    /// vectors directly against the hardware `AES-NI` code).
    #[cfg(test)]
    #[target_feature(enable = "aes")]
    pub(super) fn mac_bytes(key: &TileHashKey, data: &[u8]) -> TileHash {
        let mut s = load_init_state(key);
        let (chunks, rem) = data.as_chunks::<32>();
        for chunk in chunks {
            let m0: __m128i = bytemuck::cast(*chunk.first_chunk::<16>().unwrap());
            let m1: __m128i = bytemuck::cast(*chunk.last_chunk::<16>().unwrap());
            aegis128l_step(&mut s, m0, m1);
        }
        if !rem.is_empty() {
            let mut pad = [0u8; 32];
            pad[..rem.len()].copy_from_slice(rem);
            let m0: __m128i = bytemuck::cast(*pad.first_chunk::<16>().unwrap());
            let m1: __m128i = bytemuck::cast(*pad.last_chunk::<16>().unwrap());
            aegis128l_step(&mut s, m0, m1);
        }
        finalize(s, (data.len() as u64) * 8)
    }
}

/// `x86_64` 256-bit VAES (`vaes + avx2 + aes`) backend implementing RFC 10032
/// `AEGIS-128X2` MAC.
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_vaes256 {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_or_si128;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_setzero_si128;
    use std::arch::x86_64::_mm_storeu_si128;
    use std::arch::x86_64::_mm_xor_si128;
    use std::arch::x86_64::_mm256_aesenc_epi128;
    use std::arch::x86_64::_mm256_castsi256_si128;
    use std::arch::x86_64::_mm256_extracti128_si256;
    use std::arch::x86_64::_mm256_loadu_si256;
    use std::arch::x86_64::_mm256_or_si256;
    use std::arch::x86_64::_mm256_set_m128i;
    use std::arch::x86_64::_mm256_set1_epi32;
    use std::arch::x86_64::_mm256_setzero_si256;
    use std::arch::x86_64::_mm256_storeu_si256;
    use std::arch::x86_64::_mm256_xor_si256;
    use std::ptr;

    use super::TileHash;
    use super::TileHashKey;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::x86_aes;
    use crate::serialization::framing::TileRect;

    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    fn aegis128x2_step(s: &mut [__m256i; 8], m0: __m256i, m1: __m256i) {
        let t = s[7];
        s[7] = _mm256_aesenc_epi128(s[6], s[7]);
        s[6] = _mm256_aesenc_epi128(s[5], s[6]);
        s[5] = _mm256_aesenc_epi128(s[4], s[5]);
        s[4] = _mm256_aesenc_epi128(s[3], _mm256_xor_si256(s[4], m1));
        s[3] = _mm256_aesenc_epi128(s[2], s[3]);
        s[2] = _mm256_aesenc_epi128(s[1], s[2]);
        s[1] = _mm256_aesenc_epi128(s[0], s[1]);
        s[0] = _mm256_aesenc_epi128(t, _mm256_xor_si256(s[0], m0));
    }

    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    fn load_init_state(key: &TileHashKey) -> [__m256i; 8] {
        [
            bytemuck::cast(key.init_128x2[0]),
            bytemuck::cast(key.init_128x2[1]),
            bytemuck::cast(key.init_128x2[2]),
            bytemuck::cast(key.init_128x2[3]),
            bytemuck::cast(key.init_128x2[4]),
            bytemuck::cast(key.init_128x2[5]),
            bytemuck::cast(key.init_128x2[6]),
            bytemuck::cast(key.init_128x2[7]),
        ]
    }

    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    fn init_state(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> [__m256i; 8] {
        let mut s = load_init_state(key);
        let hdr = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
        let m0 = _mm256_set_m128i(hdr, hdr);
        aegis128x2_step(&mut s, m0, _mm256_setzero_si256());
        s
    }

    /// RFC 10032 Section 8.3.2 `FinalizeMac` for `D = 2` (`AEGISMAC-128X2`).
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    fn finalize(mut s: [__m256i; 8], data_len_bits: u64) -> TileHash {
        let u128 = _mm_set_epi64x(128i64, data_len_bits as i64);
        let u = _mm256_set_m128i(u128, u128);
        let t = _mm256_xor_si256(s[2], u);
        for _ in 0..7 {
            aegis128x2_step(&mut s, t, t);
        }
        let tags = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(s[0], s[1]), _mm256_xor_si256(s[2], s[3])),
            _mm256_xor_si256(_mm256_xor_si256(s[4], s[5]), s[6]),
        );
        let tag0 = _mm256_castsi256_si128(tags);
        let tag1 = _mm256_extracti128_si256::<1>(tags);

        let mut st0 = [
            _mm256_castsi256_si128(s[0]),
            _mm256_castsi256_si128(s[1]),
            _mm256_castsi256_si128(s[2]),
            _mm256_castsi256_si128(s[3]),
            _mm256_castsi256_si128(s[4]),
            _mm256_castsi256_si128(s[5]),
            _mm256_castsi256_si128(s[6]),
            _mm256_castsi256_si128(s[7]),
        ];
        x86_aes::aegis128l_step(&mut st0, tag0, tag1);
        let u2 = _mm_set_epi64x(128i64, 2i64);
        let tf = _mm_xor_si128(st0[2], u2);
        for _ in 0..7 {
            x86_aes::aegis128l_step(&mut st0, tf, tf);
        }
        let out = _mm_xor_si128(
            _mm_xor_si128(_mm_xor_si128(st0[0], st0[1]), _mm_xor_si128(st0[2], st0[3])),
            _mm_xor_si128(_mm_xor_si128(st0[4], st0[5]), st0[6]),
        );
        bytemuck::cast(out)
    }

    /// Loads `len` bytes (`len` in `{0, 4, ..., 28}`), optionally copies raw
    /// bytes to `dst`, masks `Xrgb8888` alpha bytes ONLY for loaded pixels, and
    /// zero-pads bytes `len..32` into one `__m256i`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes (`len < 32`, multiple of 4). When
    /// `COPY` is `true`, `dst` must be writable for `len` bytes and disjoint
    /// from `src`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    unsafe fn load_copy_tail_32_ymm<const HAS_ALPHA: bool, const COPY: bool>(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        alpha_mask_128: __m128i,
    ) -> __m256i {
        if len >= 16 {
            // SAFETY: `len >= 16`, so `src` is readable for 16 bytes and (when `COPY`) `dst` is writable.
            let r0 = unsafe {
                let v = _mm_loadu_si128(src.cast::<__m128i>());
                if COPY {
                    _mm_storeu_si128(dst.cast::<__m128i>(), v);
                }
                v
            };
            let lo = if HAS_ALPHA {
                r0
            } else {
                _mm_or_si128(r0, alpha_mask_128)
            };
            // SAFETY: Remaining `len - 16` bytes at `src + 16` / `dst + 16` are in bounds.
            let hi = unsafe {
                x86_aes::load_copy_tail_16::<HAS_ALPHA, COPY>(
                    src.add(16),
                    dst.wrapping_add(16),
                    len - 16,
                )
            };
            _mm256_set_m128i(hi, lo)
        } else {
            // SAFETY: `len < 16` bytes at `src` / `dst` are in bounds.
            let lo = unsafe { x86_aes::load_copy_tail_16::<HAS_ALPHA, COPY>(src, dst, len) };
            _mm256_set_m128i(_mm_setzero_si128(), lo)
        }
    }

    /// Absorbs one row (`full64 + rem` bytes, `rem < 64` and a multiple of 4)
    /// into `s`, optionally storing exact raw bytes into `dst_row` in the same
    /// single load pass when `COPY` is `true`.
    ///
    /// # Safety
    /// `src_row` must be readable for `full64 + rem` bytes. When `COPY` is
    /// `true`, `dst_row` must be writable for `full64 + rem` bytes and disjoint
    /// from `src_row`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        alpha_mask: __m256i,
        s: &mut [__m256i; 8],
    ) {
        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds.
            let (r0, r1) = unsafe {
                let r0 = _mm256_loadu_si256(src_row.add(off).cast::<__m256i>());
                let r1 = _mm256_loadu_si256(src_row.add(off + 32).cast::<__m256i>());
                if COPY {
                    _mm256_storeu_si256(dst_row.add(off).cast::<__m256i>(), r0);
                    _mm256_storeu_si256(dst_row.add(off + 32).cast::<__m256i>(), r1);
                }
                (r0, r1)
            };
            let (m0, m1) = if HAS_ALPHA {
                (r0, r1)
            } else {
                (
                    _mm256_or_si256(r0, alpha_mask),
                    _mm256_or_si256(r1, alpha_mask),
                )
            };
            aegis128x2_step(s, m0, m1);
            off += 64;
        }
        if rem != 0 {
            let alpha_mask_128 = _mm256_castsi256_si128(alpha_mask);
            let (m0, m1) = if rem >= 32 {
                // SAFETY: `off + 32 <= full64 + rem`.
                let r0 = unsafe {
                    let v = _mm256_loadu_si256(src_row.add(off).cast::<__m256i>());
                    if COPY {
                        _mm256_storeu_si256(dst_row.add(off).cast::<__m256i>(), v);
                    }
                    v
                };
                let m0 = if HAS_ALPHA {
                    r0
                } else {
                    _mm256_or_si256(r0, alpha_mask)
                };
                // SAFETY: Remaining `rem - 32` bytes at `off + 32` are in bounds.
                let m1 = unsafe {
                    load_copy_tail_32_ymm::<HAS_ALPHA, COPY>(
                        src_row.add(off + 32),
                        dst_row.wrapping_add(off + 32),
                        rem - 32,
                        alpha_mask_128,
                    )
                };
                (m0, m1)
            } else {
                // SAFETY: Remaining `rem < 32` bytes at `off` are in bounds.
                let m0 = unsafe {
                    load_copy_tail_32_ymm::<HAS_ALPHA, COPY>(
                        src_row.add(off),
                        dst_row.wrapping_add(off),
                        rem,
                        alpha_mask_128,
                    )
                };
                (m0, _mm256_setzero_si256())
            };
            aegis128x2_step(s, m0, m1);
        }
    }

    /// # Safety
    /// Caller must verify CPU `vaes + avx2 + aes` support and uphold
    /// [`super::hash_rect_from_shadow`] bounds invariants.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable.
            let mut row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
            for _ in 0..th {
                // SAFETY: `row_ptr` is readable for `full64 + rem`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        row_ptr,
                        ptr::null_mut(),
                        full64,
                        rem,
                        alpha_mask,
                        &mut s,
                    );
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        finalize(s, data_bytes * 8)
    }

    /// # Safety
    /// Caller must verify CPU `vaes + avx2 + aes` support and uphold
    /// [`super::copy_and_hash_rect_to_shadow`] bounds and exclusivity
    /// invariants.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(super) unsafe fn copy_and_hash_rect_to_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            let base_off = y0 * stride + x_bytes;

            // SAFETY: Caller guarantees `shadow_base` rows `0..copy_from_ry`
            // are initialized and readable for `row_bytes`.
            let mut sh_ptr = unsafe { shadow_base.add(base_off) };
            for _ in 0..copy_from_ry {
                // SAFETY: `sh_ptr` is readable for `row_bytes`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        sh_ptr.cast_const(),
                        ptr::null_mut(),
                        full64,
                        rem,
                        alpha_mask,
                        &mut s,
                    );
                }
                sh_ptr = sh_ptr.wrapping_add(stride);
            }

            if copy_from_ry < th {
                // SAFETY: Caller validated `src_base` bounds and exclusive
                // `shadow_base` write access for rows `copy_from_ry..th`.
                let mut src_ptr = unsafe { src_base.add(base_off + copy_from_ry * stride) };
                for _ in copy_from_ry..th {
                    // SAFETY: `src_ptr` readable and `sh_ptr` writable for `row_bytes`, disjoint.
                    unsafe {
                        absorb_row::<HAS_ALPHA, true>(
                            src_ptr, sh_ptr, full64, rem, alpha_mask, &mut s,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
            }
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        finalize(s, data_bytes * 8)
    }

    /// Computes raw RFC 10032 Section 8.3 `AEGISMAC-128X2` over an arbitrary
    /// byte slice (used to verify published RFC 10032 Appendix A.8.2 test
    /// vectors directly against the hardware `VAES-256` code).
    #[cfg(test)]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(super) fn mac_bytes(key: &TileHashKey, data: &[u8]) -> TileHash {
        let mut s = load_init_state(key);
        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            let m0: __m256i = bytemuck::cast(*chunk.first_chunk::<32>().unwrap());
            let m1: __m256i = bytemuck::cast(*chunk.last_chunk::<32>().unwrap());
            aegis128x2_step(&mut s, m0, m1);
        }
        if !rem.is_empty() {
            let mut pad = [0u8; 64];
            pad[..rem.len()].copy_from_slice(rem);
            let m0: __m256i = bytemuck::cast(*pad.first_chunk::<32>().unwrap());
            let m1: __m256i = bytemuck::cast(*pad.last_chunk::<32>().unwrap());
            aegis128x2_step(&mut s, m0, m1);
        }
        finalize(s, (data.len() as u64) * 8)
    }
}

/// `aarch64` ARMv8 AES (`FEAT_AES` + NEON) backend implementing 2-lane RFC
/// 10032 `AEGIS-128X2` MAC (bit-identical to `x86_vaes256`) and `AEGIS-128L`
/// `combine_quad_hashes` (bit-identical to `x86_aes`).
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(crate) mod aarch64_aes {
    use std::arch::aarch64::uint8x16_t;
    use std::arch::aarch64::vaeseq_u8;
    use std::arch::aarch64::vaesmcq_u8;
    use std::arch::aarch64::vdupq_n_u8;
    use std::arch::aarch64::vdupq_n_u32;
    use std::arch::aarch64::veorq_u8;
    use std::arch::aarch64::vld1q_u8;
    use std::arch::aarch64::vorrq_u8;
    use std::arch::aarch64::vreinterpretq_u8_u32;
    use std::arch::aarch64::vst1q_u8;
    use std::ptr;

    use super::TileHash;
    use super::TileHashKey;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use crate::serialization::framing::TileRect;

    #[inline]
    #[target_feature(enable = "aes")]
    fn u64_pair_to_u8x16(lo: u64, hi: u64) -> uint8x16_t {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&lo.to_le_bytes());
        bytes[8..].copy_from_slice(&hi.to_le_bytes());
        bytemuck::cast(bytes)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn aes_round(state: uint8x16_t, rk: uint8x16_t) -> uint8x16_t {
        // ARMv8 `vaeseq_u8(state, 0)` computes `ShiftRows(SubBytes(state))`;
        // `vaesmcq_u8` adds `MixColumns`, and `veorq_u8(..., rk)` adds `rk`.
        veorq_u8(vaesmcq_u8(vaeseq_u8(state, vdupq_n_u8(0))), rk)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn aegis128l_step(s: &mut [uint8x16_t; 8], m0: uint8x16_t, m1: uint8x16_t) {
        let t = s[7];
        s[7] = aes_round(s[6], s[7]);
        s[6] = aes_round(s[5], s[6]);
        s[5] = aes_round(s[4], s[5]);
        s[4] = aes_round(s[3], veorq_u8(s[4], m1));
        s[3] = aes_round(s[2], s[3]);
        s[2] = aes_round(s[1], s[2]);
        s[1] = aes_round(s[0], s[1]);
        s[0] = aes_round(t, veorq_u8(s[0], m0));
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn load_init_128x2(key: &TileHashKey) -> ([uint8x16_t; 8], [uint8x16_t; 8]) {
        let s0 = [
            bytemuck::cast(*key.init_128x2[0].first_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[1].first_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[2].first_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[3].first_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[4].first_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[5].first_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[6].first_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[7].first_chunk::<16>().unwrap()),
        ];
        let s1 = [
            bytemuck::cast(*key.init_128x2[0].last_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[1].last_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[2].last_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[3].last_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[4].last_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[5].last_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[6].last_chunk::<16>().unwrap()),
            bytemuck::cast(*key.init_128x2[7].last_chunk::<16>().unwrap()),
        ];
        (s0, s1)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn init_state_128x2(
        key: &TileHashKey,
        meta_lo: u64,
        meta_hi: u64,
    ) -> ([uint8x16_t; 8], [uint8x16_t; 8]) {
        let (mut s0, mut s1) = load_init_128x2(key);
        let hdr = u64_pair_to_u8x16(meta_lo, meta_hi);
        let zero = vdupq_n_u8(0);
        aegis128l_step(&mut s0, hdr, zero);
        aegis128l_step(&mut s1, hdr, zero);
        (s0, s1)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn xor_tag_128l(s: &[uint8x16_t; 8]) -> uint8x16_t {
        veorq_u8(
            veorq_u8(veorq_u8(s[0], s[1]), veorq_u8(s[2], s[3])),
            veorq_u8(veorq_u8(s[4], s[5]), s[6]),
        )
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn finalize_128x2(
        mut s0: [uint8x16_t; 8],
        mut s1: [uint8x16_t; 8],
        data_len_bits: u64,
    ) -> TileHash {
        let u = u64_pair_to_u8x16(data_len_bits, 128);
        let t0 = veorq_u8(s0[2], u);
        let t1 = veorq_u8(s1[2], u);
        for _ in 0..7 {
            aegis128l_step(&mut s0, t0, t0);
            aegis128l_step(&mut s1, t1, t1);
        }
        let tag0 = xor_tag_128l(&s0);
        let tag1 = xor_tag_128l(&s1);
        aegis128l_step(&mut s0, tag0, tag1);
        let u2 = u64_pair_to_u8x16(2, 128);
        let tf = veorq_u8(s0[2], u2);
        for _ in 0..7 {
            aegis128l_step(&mut s0, tf, tf);
        }
        bytemuck::cast(xor_tag_128l(&s0))
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn finalize_128l(mut s: [uint8x16_t; 8], data_len_bits: u64) -> TileHash {
        let u = u64_pair_to_u8x16(data_len_bits, 128);
        let t = veorq_u8(s[2], u);
        for _ in 0..7 {
            aegis128l_step(&mut s, t, t);
        }
        bytemuck::cast(xor_tag_128l(&s))
    }

    /// Loads `len` bytes (`len` in `{0, 4, 8, 12}`), optionally copies exact raw
    /// bytes to `dst`, masks `Xrgb8888` alpha bytes ONLY for loaded pixels, and
    /// zero-pads bytes `len..16`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes. When `COPY` is `true`, `dst`
    /// must be writable for `len` bytes and disjoint from `src`.
    #[inline]
    #[target_feature(enable = "aes")]
    unsafe fn load_copy_tail_16<const HAS_ALPHA: bool, const COPY: bool>(
        src: *const u8,
        dst: *mut u8,
        len: usize,
    ) -> uint8x16_t {
        let mut words = [0u32; 4];
        if len >= 4 {
            // SAFETY: `len >= 4`, so `src` is readable for 4 bytes and (when `COPY`) `dst` is writable.
            let p0 = unsafe {
                let p = src.cast::<u32>().read_unaligned();
                if COPY {
                    dst.cast::<u32>().write_unaligned(p);
                }
                p
            };
            words[0] = if HAS_ALPHA {
                p0
            } else {
                p0 | XRGB_ALPHA_MASK_U32
            };
            if len >= 8 {
                // SAFETY: `len >= 8`, so `src + 4` is readable for 4 bytes and `dst + 4` is writable.
                let p1 = unsafe {
                    let p = src.add(4).cast::<u32>().read_unaligned();
                    if COPY {
                        dst.add(4).cast::<u32>().write_unaligned(p);
                    }
                    p
                };
                words[1] = if HAS_ALPHA {
                    p1
                } else {
                    p1 | XRGB_ALPHA_MASK_U32
                };
                if len >= 12 {
                    // SAFETY: `len >= 12`, so `src + 8` is readable for 4 bytes and `dst + 8` is writable.
                    let p2 = unsafe {
                        let p = src.add(8).cast::<u32>().read_unaligned();
                        if COPY {
                            dst.add(8).cast::<u32>().write_unaligned(p);
                        }
                        p
                    };
                    words[2] = if HAS_ALPHA {
                        p2
                    } else {
                        p2 | XRGB_ALPHA_MASK_U32
                    };
                }
            }
        }
        bytemuck::cast(words)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        alpha_mask: uint8x16_t,
        s0: &mut [uint8x16_t; 8],
        s1: &mut [uint8x16_t; 8],
    ) {
        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds.
            let (r0, r1, r2, r3) = unsafe {
                let r0 = vld1q_u8(src_row.add(off));
                let r1 = vld1q_u8(src_row.add(off + 16));
                let r2 = vld1q_u8(src_row.add(off + 32));
                let r3 = vld1q_u8(src_row.add(off + 48));
                if COPY {
                    vst1q_u8(dst_row.add(off), r0);
                    vst1q_u8(dst_row.add(off + 16), r1);
                    vst1q_u8(dst_row.add(off + 32), r2);
                    vst1q_u8(dst_row.add(off + 48), r3);
                }
                (r0, r1, r2, r3)
            };
            let (a0, a1, b0, b1) = if HAS_ALPHA {
                (r0, r1, r2, r3)
            } else {
                (
                    vorrq_u8(r0, alpha_mask),
                    vorrq_u8(r1, alpha_mask),
                    vorrq_u8(r2, alpha_mask),
                    vorrq_u8(r3, alpha_mask),
                )
            };
            // RFC 10032 Section 5.4.1: `M0 = a0 || a1`, `M1 = b0 || b1`.
            aegis128l_step(s0, a0, b0);
            aegis128l_step(s1, a1, b1);
            off += 64;
        }
        if rem != 0 {
            let zero = vdupq_n_u8(0);
            let mut blocks = [zero; 4];
            let mut left = rem;
            let mut bi = 0usize;
            while left >= 16 {
                // SAFETY: `off + 16 <= full64 + rem`.
                let r = unsafe {
                    let v = vld1q_u8(src_row.add(off));
                    if COPY {
                        vst1q_u8(dst_row.add(off), v);
                    }
                    v
                };
                blocks[bi] = if HAS_ALPHA {
                    r
                } else {
                    vorrq_u8(r, alpha_mask)
                };
                off += 16;
                left -= 16;
                bi += 1;
            }
            if left > 0 {
                // SAFETY: `off + left == full64 + rem`, `left` in `{4, 8, 12}`.
                blocks[bi] = unsafe {
                    load_copy_tail_16::<HAS_ALPHA, COPY>(
                        src_row.add(off),
                        dst_row.wrapping_add(off),
                        left,
                    )
                };
            }
            aegis128l_step(s0, blocks[0], blocks[2]);
            aegis128l_step(s1, blocks[1], blocks[3]);
        }
    }

    /// # Safety
    /// Caller must verify CPU ARMv8 AES support and uphold
    /// [`super::hash_rect_from_shadow`] bounds invariants.
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable.
            let mut row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
            for _ in 0..th {
                // SAFETY: `row_ptr` is readable for `full64 + rem`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        row_ptr,
                        ptr::null_mut(),
                        full64,
                        rem,
                        alpha_mask,
                        &mut s0,
                        &mut s1,
                    );
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        finalize_128x2(s0, s1, data_bytes * 8)
    }

    /// # Safety
    /// Caller must verify CPU ARMv8 AES support and uphold
    /// [`super::copy_and_hash_rect_to_shadow`] bounds and exclusivity
    /// invariants.
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn copy_and_hash_rect_to_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            let base_off = y0 * stride + x_bytes;

            // SAFETY: Caller guarantees `shadow_base` rows `0..copy_from_ry`
            // are initialized and readable for `row_bytes`.
            let mut sh_ptr = unsafe { shadow_base.add(base_off) };
            for _ in 0..copy_from_ry {
                // SAFETY: `sh_ptr` is readable for `row_bytes`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        sh_ptr.cast_const(),
                        ptr::null_mut(),
                        full64,
                        rem,
                        alpha_mask,
                        &mut s0,
                        &mut s1,
                    );
                }
                sh_ptr = sh_ptr.wrapping_add(stride);
            }

            if copy_from_ry < th {
                // SAFETY: Caller validated `src_base` bounds and exclusive
                // `shadow_base` write access for rows `copy_from_ry..th`.
                let mut src_ptr = unsafe { src_base.add(base_off + copy_from_ry * stride) };
                for _ in copy_from_ry..th {
                    // SAFETY: `src_ptr` readable and `sh_ptr` writable for `row_bytes`, disjoint.
                    unsafe {
                        absorb_row::<HAS_ALPHA, true>(
                            src_ptr, sh_ptr, full64, rem, alpha_mask, &mut s0, &mut s1,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
            }
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        finalize_128x2(s0, s1, data_bytes * 8)
    }

    #[target_feature(enable = "aes")]
    pub(super) fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let n = quad_hashes.len();
        let (meta_lo, meta_hi) = parent_meta(w, h, n);
        let mut s = [
            bytemuck::cast(key.init_128l[0]),
            bytemuck::cast(key.init_128l[1]),
            bytemuck::cast(key.init_128l[2]),
            bytemuck::cast(key.init_128l[3]),
            bytemuck::cast(key.init_128l[4]),
            bytemuck::cast(key.init_128l[5]),
            bytemuck::cast(key.init_128l[6]),
            bytemuck::cast(key.init_128l[7]),
        ];
        let hdr = u64_pair_to_u8x16(meta_lo, meta_hi);
        let zero = vdupq_n_u8(0);
        aegis128l_step(&mut s, hdr, zero);
        match *quad_hashes {
            [q0, q1] => {
                aegis128l_step(&mut s, bytemuck::cast(q0), bytemuck::cast(q1));
            },
            [q0, q1, q2] => {
                aegis128l_step(&mut s, bytemuck::cast(q0), bytemuck::cast(q1));
                aegis128l_step(&mut s, bytemuck::cast(q2), zero);
            },
            [q0, q1, q2, q3] => {
                aegis128l_step(&mut s, bytemuck::cast(q0), bytemuck::cast(q1));
                aegis128l_step(&mut s, bytemuck::cast(q2), bytemuck::cast(q3));
            },
            _ => unreachable!("combine_quad_hashes requires 2..=4 quadrant hashes"),
        }
        let data_bytes = 32u64 + (n as u64) * 16;
        finalize_128l(s, data_bytes * 8)
    }

    #[cfg(test)]
    #[target_feature(enable = "aes")]
    pub(super) fn mac_bytes_128x2(key: &TileHashKey, data: &[u8]) -> TileHash {
        let (mut s0, mut s1) = load_init_128x2(key);
        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            let a0: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&chunk[0..16]).unwrap());
            let a1: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&chunk[16..32]).unwrap());
            let b0: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&chunk[32..48]).unwrap());
            let b1: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&chunk[48..64]).unwrap());
            aegis128l_step(&mut s0, a0, b0);
            aegis128l_step(&mut s1, a1, b1);
        }
        if !rem.is_empty() {
            let mut pad = [0u8; 64];
            pad[..rem.len()].copy_from_slice(rem);
            let a0: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&pad[0..16]).unwrap());
            let a1: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&pad[16..32]).unwrap());
            let b0: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&pad[32..48]).unwrap());
            let b1: uint8x16_t = bytemuck::cast(<[u8; 16]>::try_from(&pad[48..64]).unwrap());
            aegis128l_step(&mut s0, a0, b0);
            aegis128l_step(&mut s1, a1, b1);
        }
        finalize_128x2(s0, s1, (data.len() as u64) * 8)
    }
}

/// Always-compiled portable `SipHash-2-4-128` fallback (used on CPUs without
/// hardware AES, on `wasm32`, and exercised directly in unit tests).
mod portable {
    use std::ptr;

    use super::TileHash;
    use super::TileHashKey;
    use super::XRGB_ALPHA_MASK_U32;
    use super::XRGB_ALPHA_MASK_U64;
    use super::leaf_meta;
    use super::parent_meta;
    use crate::serialization::framing::TileRect;

    struct Sip128State {
        v0: u64,
        v1: u64,
        v2: u64,
        v3: u64,
        carry_word: u32,
        has_carry: bool,
    }

    impl Sip128State {
        #[inline(always)]
        fn new(key: &TileHashKey) -> Self {
            let k0 = u64::from_le_bytes(*key.raw_key.first_chunk::<8>().unwrap());
            let k1 = u64::from_le_bytes(*key.raw_key.last_chunk::<8>().unwrap());
            Self {
                v0: k0 ^ 0x736f_6d65_7073_6575,
                v1: k1 ^ 0x646f_7261_6e64_6f6d ^ 0xee,
                v2: k0 ^ 0x6c79_6765_6e65_7261,
                v3: k1 ^ 0x7465_6462_7974_6573,
                carry_word: 0,
                has_carry: false,
            }
        }

        #[inline(always)]
        fn sipround(&mut self) {
            self.v0 = self.v0.wrapping_add(self.v1);
            self.v1 = self.v1.rotate_left(13) ^ self.v0;
            self.v0 = self.v0.rotate_left(32);
            self.v2 = self.v2.wrapping_add(self.v3);
            self.v3 = self.v3.rotate_left(16) ^ self.v2;
            self.v0 = self.v0.wrapping_add(self.v3);
            self.v3 = self.v3.rotate_left(21) ^ self.v0;
            self.v2 = self.v2.wrapping_add(self.v1);
            self.v1 = self.v1.rotate_left(17) ^ self.v2;
            self.v2 = self.v2.rotate_left(32);
        }

        #[inline(always)]
        fn absorb_u64(&mut self, m: u64) {
            self.v3 ^= m;
            self.sipround();
            self.sipround();
            self.v0 ^= m;
        }

        #[inline(always)]
        fn finalize(mut self, total_bytes: u64) -> TileHash {
            let b = (total_bytes << 56)
                | if self.has_carry {
                    u64::from(self.carry_word)
                } else {
                    0
                };
            self.absorb_u64(b);
            self.v2 ^= 0xee;
            for _ in 0..4 {
                self.sipround();
            }
            let h1 = self.v0 ^ self.v1 ^ self.v2 ^ self.v3;
            self.v1 ^= 0xdd;
            for _ in 0..4 {
                self.sipround();
            }
            let h2 = self.v0 ^ self.v1 ^ self.v2 ^ self.v3;
            let mut out = [0u8; 16];
            out[..8].copy_from_slice(&h1.to_le_bytes());
            out[8..].copy_from_slice(&h2.to_le_bytes());
            out
        }
    }

    /// Absorbs one row (`row_bytes` bytes, multiple of 4) into `state`,
    /// optionally copying exact raw bytes into `dst_row` when `COPY` is `true`.
    ///
    /// # Safety
    /// `src_row` must be readable for `row_bytes` bytes. When `COPY` is `true`,
    /// `dst_row` must be writable for `row_bytes` bytes and disjoint from
    /// `src_row`.
    #[inline]
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        row_bytes: usize,
        state: &mut Sip128State,
    ) {
        let mut off = 0usize;
        if state.has_carry && row_bytes >= 4 {
            // SAFETY: `row_bytes >= 4`, so `src_row` is readable for 4 bytes and `dst_row` is writable.
            let raw = unsafe {
                let b = src_row.cast::<[u8; 4]>().read();
                if COPY {
                    dst_row.cast::<[u8; 4]>().write(b);
                }
                b
            };
            let mut p = u32::from_le_bytes(raw);
            if !HAS_ALPHA {
                p |= XRGB_ALPHA_MASK_U32;
            }
            let word = u64::from(state.carry_word) | (u64::from(p) << 32);
            state.absorb_u64(word);
            off = 4;
            state.has_carry = false;
        }
        while off + 8 <= row_bytes {
            // SAFETY: `off + 8 <= row_bytes`, within caller-validated row bounds.
            let raw = unsafe {
                let b = src_row.add(off).cast::<[u8; 8]>().read();
                if COPY {
                    dst_row.add(off).cast::<[u8; 8]>().write(b);
                }
                b
            };
            let mut m = u64::from_le_bytes(raw);
            if !HAS_ALPHA {
                m |= XRGB_ALPHA_MASK_U64;
            }
            state.absorb_u64(m);
            off += 8;
        }
        if off < row_bytes {
            // SAFETY: `row_bytes` is a multiple of 4, so `row_bytes - off == 4`.
            let raw = unsafe {
                let b = src_row.add(off).cast::<[u8; 4]>().read();
                if COPY {
                    dst_row.add(off).cast::<[u8; 4]>().write(b);
                }
                b
            };
            let mut p = u32::from_le_bytes(raw);
            if !HAS_ALPHA {
                p |= XRGB_ALPHA_MASK_U32;
            }
            state.carry_word = p;
            state.has_carry = true;
        }
    }

    /// # Safety
    /// Caller must uphold [`super::hash_rect_from_shadow`] bounds invariants.
    #[inline(never)]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable.
            let mut row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
            for _ in 0..th {
                // SAFETY: `row_ptr` is readable for `row_bytes`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(row_ptr, ptr::null_mut(), row_bytes, &mut state);
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        state.finalize(16u64 + (row_bytes as u64) * (th as u64))
    }

    /// # Safety
    /// Caller must uphold [`super::copy_and_hash_rect_to_shadow`] bounds and
    /// exclusivity invariants.
    #[inline(never)]
    pub(super) unsafe fn copy_and_hash_rect_to_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            let base_off = y0 * stride + x_bytes;

            // SAFETY: Caller guarantees `shadow_base` rows `0..copy_from_ry`
            // are initialized and readable for `row_bytes`.
            let mut sh_ptr = unsafe { shadow_base.add(base_off) };
            for _ in 0..copy_from_ry {
                // SAFETY: `sh_ptr` is readable for `row_bytes`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        sh_ptr.cast_const(),
                        ptr::null_mut(),
                        row_bytes,
                        &mut state,
                    );
                }
                sh_ptr = sh_ptr.wrapping_add(stride);
            }

            if copy_from_ry < th {
                // SAFETY: Caller validated `src_base` bounds and exclusive
                // `shadow_base` write access for rows `copy_from_ry..th`.
                let mut src_ptr = unsafe { src_base.add(base_off + copy_from_ry * stride) };
                for _ in copy_from_ry..th {
                    // SAFETY: `src_ptr` readable and `sh_ptr` writable for `row_bytes`, disjoint.
                    unsafe {
                        absorb_row::<HAS_ALPHA, true>(src_ptr, sh_ptr, row_bytes, &mut state);
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
            }
        }
        state.finalize(16u64 + (row_bytes as u64) * (th as u64))
    }

    pub(super) fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let (meta_lo, meta_hi) = parent_meta(w, h, quad_hashes.len());
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);
        for qh in quad_hashes {
            let lo = u64::from_le_bytes(*qh.first_chunk::<8>().unwrap());
            let hi = u64::from_le_bytes(*qh.last_chunk::<8>().unwrap());
            state.absorb_u64(lo);
            state.absorb_u64(hi);
        }
        state.finalize(16u64 + (quad_hashes.len() as u64) * 16)
    }

    /// Computes raw `SipHash-2-4-128` over an arbitrary byte slice (used to
    /// verify published SipHash-2-4-128 reference vectors in unit tests).
    #[cfg(test)]
    pub(super) fn mac_bytes(key: &TileHashKey, data: &[u8]) -> TileHash {
        let mut state = Sip128State::new(key);
        let (chunks, rem) = data.as_chunks::<8>();
        for chunk in chunks {
            state.absorb_u64(u64::from_le_bytes(*chunk));
        }
        let mut last = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            last |= u64::from(b) << (i * 8);
        }
        let b = ((data.len() as u64) << 56) | last;
        state.absorb_u64(b);
        state.v2 ^= 0xee;
        for _ in 0..4 {
            state.sipround();
        }
        let h1 = state.v0 ^ state.v1 ^ state.v2 ^ state.v3;
        state.v1 ^= 0xdd;
        for _ in 0..4 {
            state.sipround();
        }
        let h2 = state.v0 ^ state.v1 ^ state.v2 ^ state.v3;
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&h1.to_le_bytes());
        out[8..].copy_from_slice(&h2.to_le_bytes());
        out
    }
}

/// Computes the keyed 128-bit digest of `rect` inside `shadow_base` (row stride
/// `stride` bytes), normalizing byte 3 (`X`) to `0xFF` in-register when
/// `!HAS_ALPHA` so arbitrary `Xrgb8888` padding never causes false misses.
///
/// # Safety
/// If `rect.w > 0 && rect.h > 0`, `shadow_base` must be readable via raw loads
/// (e.g. from shadow memory or a [`BufferPointer`]) across rows
/// `rect.y..rect.y + rect.h` up to byte offset
/// `(rect.y + rect.h - 1) * stride + (rect.x + rect.w) * 4` without `usize`
/// overflow, with `(rect.x + rect.w) * 4 <= stride` and no concurrent mutable
/// writes to `rect`'s pixels.
#[inline]
pub unsafe fn hash_rect_from_shadow<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    shadow_base: *const u8,
    stride: usize,
    rect: TileRect,
) -> TileHash {
    #[cfg(target_arch = "x86_64")]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES256 => {
            // SAFETY: `TIER_VAES256` verified `vaes + avx2 + aes`; caller upholds bounds invariants.
            return unsafe {
                x86_vaes256::hash_rect_raw::<HAS_ALPHA>(key, shadow_base, stride, rect)
            };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified `aes`; caller upholds bounds invariants.
            return unsafe { x86_aes::hash_rect_raw::<HAS_ALPHA>(key, shadow_base, stride, rect) };
        },
        _ => {},
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; caller upholds bounds invariants.
        return unsafe { aarch64_aes::hash_rect_raw::<HAS_ALPHA>(key, shadow_base, stride, rect) };
    }
    // SAFETY: Caller upholds bounds invariants.
    unsafe { portable::hash_rect_raw::<HAS_ALPHA>(key, shadow_base, stride, rect) }
}

/// Copies `rect` from `src` (`wl_shm` via [`BufferPointer`]) into `shadow_base`
/// for rows `[copy_from_ry..rect.h)` in a single load pass (reading initialized
/// `shadow_base` rows for `[0..copy_from_ry)`) and returns its keyed 128-bit
/// digest directly from registers without any intermediate buffer.
///
/// Stores exact raw bytes from `src` into `shadow_base`, while masking byte 3
/// (`X`) to `0xFF` in-register for the digest when `!HAS_ALPHA`.
///
/// # Safety
/// `shadow_base` must be exclusively writable for `rect` across
/// `(rect.y + rect.h - 1) * stride + (rect.x + rect.w) * 4` bytes (when
/// `rect.w > 0 && rect.h > 0`) with `(rect.x + rect.w) * 4 <= stride`, disjoint
/// from `src`, `copy_from_ry <= rect.h as usize`, and rows `[0..copy_from_ry)`
/// must already be initialized (rows `[copy_from_ry..rect.h)` may be
/// uninitialized spare capacity).
#[inline]
pub unsafe fn copy_and_hash_rect_to_shadow<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src: BufferPointer<u8>,
    shadow_base: *mut u8,
    stride: usize,
    rect: TileRect,
    copy_from_ry: usize,
) -> TileHash {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let row_bytes = tw.checked_mul(4).expect("tile rect row_bytes overflow");
    assert!(copy_from_ry <= th);
    if copy_from_ry == th {
        // SAFETY: All `th` rows are already finalized in `shadow_base`.
        return unsafe {
            hash_rect_from_shadow::<HAS_ALPHA>(key, shadow_base.cast_const(), stride, rect)
        };
    }
    if row_bytes > 0 {
        let x_end = x0
            .checked_add(tw)
            .and_then(|v| v.checked_mul(4))
            .expect("tile rect x_end overflow");
        assert!(x_end <= stride, "tile rect exceeds stride");
        let last_end = y0
            .checked_add(th - 1)
            .and_then(|r| r.checked_mul(stride))
            .and_then(|base| base.checked_add(x_end))
            .expect("tile rect src offset overflow");
        assert!(last_end <= src.len());
    }
    #[cfg(target_arch = "x86_64")]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES256 => {
            // SAFETY: `TIER_VAES256` verified `vaes + avx2 + aes`; `src` bounds checked above;
            // caller upholds `shadow_base` bounds and exclusivity invariants.
            return unsafe {
                x86_vaes256::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified `aes`; `src` bounds checked above;
            // caller upholds `shadow_base` bounds and exclusivity invariants.
            return unsafe {
                x86_aes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        },
        _ => {},
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; `src` bounds checked above;
        // caller upholds `shadow_base` bounds and exclusivity invariants.
        return unsafe {
            aarch64_aes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                key,
                src.ptr(),
                shadow_base,
                stride,
                rect,
                copy_from_ry,
            )
        };
    }
    // SAFETY: `src` bounds checked above; caller upholds `shadow_base` bounds and exclusivity.
    unsafe {
        portable::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
            key,
            src.ptr(),
            shadow_base,
            stride,
            rect,
            copy_from_ry,
        )
    }
}

/// Computes the keyed 128-bit digest of `rect` read through [`BufferPointer`]
/// via raw loads (never creating `&[u8]` over shared memory).
#[inline]
pub fn hash_rect_from_ptr<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
) -> TileHash {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let stride = stride_px.checked_mul(4).expect("stride byte overflow");
    if th > 0 && tw > 0 {
        let x_end_px = x0.checked_add(tw).expect("tile rect x_end overflow");
        assert!(x_end_px <= stride_px, "tile rect exceeds stride");
        let last_end = y0
            .checked_add(th - 1)
            .and_then(|r| r.checked_mul(stride_px))
            .and_then(|base| base.checked_add(x_end_px))
            .expect("tile rect pixel offset overflow");
        assert!(last_end <= aos.len());
    }
    // SAFETY: `aos` bounds validated above for `rect` at byte stride `stride`
    // without `usize` overflow; raw loads never form `&[u8]` over shared memory.
    unsafe { hash_rect_from_shadow::<HAS_ALPHA>(key, aos.ptr().cast::<u8>(), stride, rect) }
}

/// Combines `2..=4` quadrant hashes into a single domain-separated keyed
/// 128-bit parent tile digest directly in registers without re-reading pixels.
#[inline]
pub fn combine_quad_hashes(
    key: &TileHashKey,
    w: u32,
    h: u32,
    quad_hashes: &[TileHash],
) -> TileHash {
    assert!((2..=4).contains(&quad_hashes.len()));
    #[cfg(target_arch = "x86_64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified CPU AES-NI support.
        return unsafe { x86_aes::combine_quad_hashes(key, w, h, quad_hashes) };
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified CPU ARMv8 AES support.
        return unsafe { aarch64_aes::combine_quad_hashes(key, w, h, quad_hashes) };
    }
    portable::combine_quad_hashes(key, w, h, quad_hashes)
}

#[cfg(test)]
#[path = "tile_hash_tests.rs"]
mod tests;

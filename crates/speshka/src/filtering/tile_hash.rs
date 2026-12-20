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
//! tracks per-rect uniformity (`solid_px`) and opacity (`all_opaque`) in
//! registers, and folds pixels directly into the MAC state without any scratch
//! buffer.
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
use std::mem::MaybeUninit;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::tile_cache::SlotScans;
use crate::format::SUBTILE_W;
use crate::format::TileRect;
use crate::vec4u8::Vec4u8;

/// 128-bit keyed digest of canonical tile pixels or combined quadrant digests.
pub type TileHash = [u8; 16];

/// Per-rect pixel properties computed in-register during Phase-A hashing or
/// shadow copy (zero extra memory passes).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct RectScanMeta {
    /// Canonical BGRA pixel `[b, g, r, a]` when every pixel in the non-empty
    /// rect is identical (with `a == 0xFF` for `Xrgb8888`), or `None` when
    /// pixels differ or the rect is empty / unscanned.
    pub solid_px: Option<[u8; 4]>,
    /// `true` iff every pixel in the rect is proven to have alpha `0xFF`
    /// (always `true` for `Xrgb8888` when scanned). `false` conservatively
    /// means either some pixel has `alpha != 0xFF` or opacity was not scanned.
    pub all_opaque: bool,
}

impl RectScanMeta {
    /// Conservative fallback when a rect was not scanned in Phase A.
    pub const UNKNOWN: Self = Self {
        solid_px: None,
        all_opaque: false,
    };

    /// Result for an empty (`w == 0 || h == 0`) rectangle.
    pub const EMPTY: Self = Self {
        solid_px: None,
        all_opaque: true,
    };

    /// Combines `1..=4` quadrant scan summaries covering a parent tile in O(1).
    #[inline]
    pub fn combine(quads: &[Self]) -> Self {
        assert!(!quads.is_empty());
        let first_solid = quads[0].solid_px;
        let solid_px = first_solid.filter(|&px| quads[1..].iter().all(|q| q.solid_px == Some(px)));
        let all_opaque = quads.iter().all(|q| q.all_opaque);
        Self {
            solid_px,
            all_opaque,
        }
    }
}

/// Combined output of a single-pass Phase-A tile hash and pixel-property scan.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct TileHashResult {
    pub hash: TileHash,
    pub meta: RectScanMeta,
}

impl TileHashResult {
    pub const EMPTY: Self = Self {
        hash: [0u8; 16],
        meta: RectScanMeta::UNKNOWN,
    };
}

/// Incremental row-oriented 128-bit keyed tile hasher state (`272 B`, 16-byte
/// aligned).
///
/// Stores the 256-byte `AEGIS-128X2` state (`x86_vaes256` / `aarch64_aes`),
/// the 128-byte `AEGIS-128L` state in the first four rows (`x86_aes`), or the
/// 32-byte `SipHash-2-4-128` state plus pending 4-byte odd-width carry word
/// (`portable`). Produces bit-identical [`TileHashResult`] to
/// [`hash_rect_from_shadow`] and [`copy_and_hash_rect_to_shadow`] across all
/// backends while keeping `RowBand2D` scanning strictly linear row-major with
/// zero vertical-stride re-reads.
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub(crate) struct RowTileHasher {
    state: [[u8; 32]; 8],
    pub(crate) first_word: u32,
    w: u16,
    h: u16,
    carry_word: u32,
    has_carry: bool,
    pub(crate) still_solid: bool,
    pub(crate) still_opaque: bool,
}

const _: () = assert!(std::mem::size_of::<RowTileHasher>() == 272);

/// 32-byte-aligned 256-byte AEGIS band-screening state (4 cache lines, zero
/// split YMM loads/stores).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Copy, Clone)]
pub(crate) struct BandHashState(pub(crate) [[u8; 32]; 8]);

#[cfg(target_arch = "x86_64")]
const _: () = assert!(std::mem::size_of::<BandHashState>() == 256);
#[cfg(target_arch = "x86_64")]
const _: () = assert!(std::mem::align_of::<BandHashState>() == 32);

/// Reusable per-worker Phase-A hasher scratch avoiding per-band heap
/// allocations on 4K+ frames while keeping SIMD stack frames below one 4 KiB
/// guard page.
#[derive(Default)]
pub(crate) struct BandHasherScratch {
    hashers: Vec<MaybeUninit<RowTileHasher>>,
    #[cfg(target_arch = "x86_64")]
    screen_states: Vec<MaybeUninit<BandHashState>>,
    #[cfg(target_arch = "x86_64")]
    screen_hashes: Vec<TileHash>,
}

impl BandHasherScratch {
    #[inline]
    pub(crate) fn ensure_hashers(&mut self, n_qx: usize) -> &mut [MaybeUninit<RowTileHasher>] {
        if self.hashers.len() < n_qx {
            self.hashers.resize_with(n_qx, MaybeUninit::uninit);
        }
        &mut self.hashers[..n_qx]
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn ensure_screen(
        &mut self,
        n_qx: usize,
    ) -> (&mut [MaybeUninit<BandHashState>], &mut [TileHash]) {
        if self.screen_states.len() < n_qx {
            self.screen_states.resize_with(n_qx, MaybeUninit::uninit);
        }
        if self.screen_hashes.len() < n_qx {
            self.screen_hashes.resize(n_qx, [0u8; 16]);
        }
        (
            &mut self.screen_states[..n_qx],
            &mut self.screen_hashes[..n_qx],
        )
    }
}

impl RowTileHasher {
    #[inline(always)]
    pub(crate) const fn width(&self) -> u16 {
        self.w
    }
}

/// Per-quadrant row action tag for [`process_band_row`].
#[repr(u8)]
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(crate) enum BandRowAction {
    /// Clean or below hash threshold — skip.
    Skip = 0,
    /// Active hasher, `!bbox.full`: absorb row `y` from L1d-hot `shadow`.
    AbsorbShadow = 1,
    /// Active hasher that just escalated to `bbox.full` on row `y`: absorb
    /// row `y` from L1d-hot `shadow`, then transition to `CopyAndAbsorb`.
    AbsorbShadowThenFull = 2,
    /// Active hasher, `bbox.full`: copy row `y` from `src` to `shadow` and
    /// absorb in-register in one linear pass.
    CopyAndAbsorb = 3,
    /// Newly crossed hash threshold on row `y` (`!bbox.full`): initialize
    /// hasher, absorb L2-hot rows `0..=ry` from `shadow`, then transition to
    /// `AbsorbShadow`.
    StartAbsorb = 4,
    /// Newly escalated to `bbox.full` on row `y` without a prior hasher:
    /// initialize hasher, absorb L2-hot rows `0..=ry` from `shadow`, then
    /// transition to `CopyAndAbsorb`.
    StartFull = 5,
}

const DOMAIN_LEAF: u64 = b'L' as u64;
const DOMAIN_PARENT: u64 = b'P' as u64;

pub(crate) const XRGB_ALPHA_MASK_U32: u32 = u32::from_ne_bytes([0, 0, 0, 0xFF]);

const XRGB_ALPHA_MASK_LE_U32: u32 = u32::from_le_bytes([0, 0, 0, 0xFF]);
const XRGB_ALPHA_MASK_LE_U64: u64 = u64::from_le_bytes([0, 0, 0, 0xFF, 0, 0, 0, 0xFF]);

/// Conservative O(1) 3-point pre-probe (`(0, 0)`, `(w / 2, h / 2)`,
/// `(w - 1, h - 1)`) returning `(canonical_first_word, maybe_solid, maybe_opaque)`.
///
/// Short-circuits `read_last` whenever the first two pixels already rule out
/// both uniformity and (when `HAS_ALPHA`) full opacity, avoiding the third
/// far-stride cache line read on non-solid `Xrgb8888` and translucent `Argb8888`
/// tiles.
///
/// Always TOCTOU-sound under concurrent `wl_shm` mutation: a false negative
/// conservatively disables the fast skip (falling back to normal Phase-B
/// encoding), while a positive probe still verifies every single pixel actually
/// copied into `shadow` in-register.
#[inline(always)]
pub(crate) fn probe_three_pixels<const HAS_ALPHA: bool>(
    first_raw: u32,
    mid_raw: u32,
    read_last: impl FnOnce() -> u32,
) -> (u32, bool, bool) {
    let first_word = if HAS_ALPHA {
        first_raw
    } else {
        first_raw | XRGB_ALPHA_MASK_U32
    };
    let mid_word = if HAS_ALPHA {
        mid_raw
    } else {
        mid_raw | XRGB_ALPHA_MASK_U32
    };
    let eq01 = first_word == mid_word;
    let op01 = !HAS_ALPHA || ((first_word & mid_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32);
    if !eq01 && (!HAS_ALPHA || !op01) {
        return (first_word, false, !HAS_ALPHA);
    }
    let last_raw = read_last();
    let last_word = if HAS_ALPHA {
        last_raw
    } else {
        last_raw | XRGB_ALPHA_MASK_U32
    };
    let maybe_solid = eq01 && first_word == last_word;
    let maybe_opaque =
        op01 && (!HAS_ALPHA || (last_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32);
    (first_word, maybe_solid, maybe_opaque)
}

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
        let mut raw_key = [0u8; 16];
        #[cfg(not(target_arch = "wasm32"))]
        {
            getrandom::fill(&mut raw_key).expect("OS CSPRNG failed while generating TileHashKey.");
        }
        #[cfg(target_arch = "wasm32")]
        {
            let state = RandomState::new();
            raw_key[..8].copy_from_slice(&state.hash_one(0x243F_6A88_85A3_08D3u64).to_le_bytes());
            raw_key[8..].copy_from_slice(&state.hash_one(0x1319_8A2E_0370_7344u64).to_le_bytes());
        }
        Self::from_key_nonce(raw_key, [0u8; 16])
    }

    #[inline]
    pub(crate) fn fingerprint(&self) -> [u8; 16] {
        self.raw_key
    }

    #[cfg(kani)]
    pub(crate) const fn from_kani_raw(raw_key: [u8; 16]) -> Self {
        Self {
            raw_key,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
            init_128l: [[0u8; 16]; 8],
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
            init_128x2: [[0u8; 32]; 8],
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
        key[..8].copy_from_slice(&next_u64().to_le_bytes());
        key[8..].copy_from_slice(&next_u64().to_le_bytes());
        Self::from_key_nonce(key, [0u8; 16])
    }
}

#[inline(always)]
pub(crate) fn leaf_meta(w: u32, h: u32) -> (u64, u64) {
    (DOMAIN_LEAF, (u64::from(w) << 32) | u64::from(h))
}

#[inline(always)]
fn parent_meta(w: u32, h: u32, n_quads: usize) -> (u64, u64) {
    (
        DOMAIN_PARENT | ((n_quads as u64) << 8),
        (u64::from(w) << 32) | u64::from(h),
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
    const UNINIT: u8 = 0;
    #[cfg(not(target_feature = "aes"))]
    pub(super) const TIER_PORTABLE: u8 = 1;
    pub(super) const TIER_AES: u8 = 2;
    pub(super) const TIER_VAES256: u8 = 3;

    #[cfg(not(all(
        target_feature = "vaes",
        target_feature = "avx2",
        target_feature = "aes",
    )))]
    static CACHED: AtomicU8 = AtomicU8::new(UNINIT);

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
        } else {
            #[cfg(target_feature = "aes")]
            {
                TIER_AES
            }
            #[cfg(not(target_feature = "aes"))]
            if std::arch::is_x86_feature_detected!("aes") {
                TIER_AES
            } else {
                TIER_PORTABLE
            }
        };
        CACHED.store(tier, Ordering::Relaxed);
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
            let v = CACHED.load(Ordering::Relaxed);
            if v != UNINIT { v } else { detect_uncached() }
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
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_hw_vaes() -> bool {
    x86_detect::detect_tier() == x86_detect::TIER_VAES256
}

/// Returns whether the current CPU supports hardware AES tile hashing.
#[cfg(target_arch = "aarch64")]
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
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
pub(crate) fn has_hw_aes() -> bool {
    false
}

/// `x86_64` AES-NI backend implementing RFC 10032 `AEGIS-128L` MAC (and the
/// shared `AEGIS-128L` `combine_quad_hashes` for all x86 hardware AES tiers).
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_aes {
    use std::arch::x86_64::__m128i;
    #[cfg(target_feature = "avx")]
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm_aesenc_si128;
    use std::arch::x86_64::_mm_and_si128;
    use std::arch::x86_64::_mm_cmpeq_epi8;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_movemask_epi8;
    use std::arch::x86_64::_mm_or_si128;
    use std::arch::x86_64::_mm_set_epi32;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_set1_epi8;
    use std::arch::x86_64::_mm_set1_epi32;
    use std::arch::x86_64::_mm_setzero_si128;
    use std::arch::x86_64::_mm_storeu_si128;
    use std::arch::x86_64::_mm_xor_si128;
    #[cfg(target_feature = "avx")]
    use std::arch::x86_64::_mm256_set_m128i;
    use std::mem::MaybeUninit;
    use std::ptr;

    use super::BandRowAction;
    use super::RectScanMeta;
    use super::RowTileHasher;
    use super::TileHash;
    use super::TileHashKey;
    use super::TileHashResult;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use super::probe_three_pixels;
    use crate::filtering::arch::intrinsics::_mm_sfence;
    #[cfg(not(target_feature = "avx"))]
    use crate::filtering::arch::intrinsics::_mm_stream_si128;
    #[cfg(target_feature = "avx")]
    use crate::filtering::arch::intrinsics::_mm256_stream_si256;
    use crate::filtering::tile_cache::SlotScans;
    use crate::format::SUBTILE_W;
    use crate::format::TileRect;

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn aegis128l_step(s: &mut [__m128i; 8], m0: __m128i, m1: __m128i) {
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

    /// Absorbs one full 128-pixel (`512`-byte) row into `s`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `row_ptr` is readable for
    /// `512` bytes.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn absorb_512b<const HAS_ALPHA: bool>(
        s: &mut [__m128i; 8],
        row_ptr: *const u8,
        alpha_mask: __m128i,
    ) {
        for off in [0usize, 64, 128, 192, 256, 320, 384, 448] {
            // SAFETY: Caller guarantees `row_ptr` is readable for `512` bytes.
            unsafe {
                let mut m0 = _mm_loadu_si128(row_ptr.add(off).cast());
                let mut m1 = _mm_loadu_si128(row_ptr.add(off + 16).cast());
                if !HAS_ALPHA {
                    m0 = _mm_or_si128(m0, alpha_mask);
                    m1 = _mm_or_si128(m1, alpha_mask);
                }
                aegis128l_step(s, m0, m1);

                let mut m2 = _mm_loadu_si128(row_ptr.add(off + 32).cast());
                let mut m3 = _mm_loadu_si128(row_ptr.add(off + 48).cast());
                if !HAS_ALPHA {
                    m2 = _mm_or_si128(m2, alpha_mask);
                    m3 = _mm_or_si128(m3, alpha_mask);
                }
                aegis128l_step(s, m2, m3);
            }
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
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

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn init_state(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> [__m128i; 8] {
        let mut s = load_init_state(key);
        let m0 = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
        aegis128l_step(&mut s, m0, _mm_setzero_si128());
        s
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(super) fn init_band_state(key: &TileHashKey, cw: usize, ch: usize) -> [[u8; 32]; 8] {
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let s = init_state(key, meta_lo, meta_hi);
        let mut out = [[0u8; 32]; 8];
        out[0] = bytemuck::cast([s[0], s[1]]);
        out[1] = bytemuck::cast([s[2], s[3]]);
        out[2] = bytemuck::cast([s[4], s[5]]);
        out[3] = bytemuck::cast([s[6], s[7]]);
        out
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn finalize(mut s: [__m128i; 8], data_len_bits: u64) -> TileHash {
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

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn xmm_all_opaque(aand: __m128i) -> bool {
        (_mm_movemask_epi8(_mm_cmpeq_epi8(aand, _mm_set1_epi8(-1))) & 0x8888) == 0x8888
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn xmm_is_zero(v: __m128i) -> bool {
        _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) == 0xFFFF
    }

    /// Loads `len` bytes (`len` in `{0, 4, 8, 12}`), optionally copies exact raw
    /// bytes to `dst`, masks `Xrgb8888` alpha bytes ONLY for loaded pixels,
    /// updates optional solid/opaque scalar accumulators ONLY for loaded
    /// pixels, and zero-pads bytes `len..16`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes. When `COPY` is `true`, `dst`
    /// must be writable for `len` bytes and disjoint from `src`.
    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn load_copy_tail_16<
        const HAS_ALPHA: bool,
        const COPY: bool,
        const TRACK_SOLID: bool,
        const TRACK_OPAQUE: bool,
    >(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        first_word: u32,
        dacc_u32: &mut u32,
        aand_u32: &mut u32,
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
            if TRACK_SOLID {
                *dacc_u32 |= w0 ^ first_word;
            }
            if TRACK_OPAQUE {
                *aand_u32 &= w0;
            }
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
                if TRACK_SOLID {
                    *dacc_u32 |= w1 ^ first_word;
                }
                if TRACK_OPAQUE {
                    *aand_u32 &= w1;
                }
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
                    if TRACK_SOLID {
                        *dacc_u32 |= w2 ^ first_word;
                    }
                    if TRACK_OPAQUE {
                        *aand_u32 &= w2;
                    }
                }
            }
        }
        _mm_set_epi32(0, w2 as i32, w1 as i32, w0 as i32)
    }

    /// Loads `len` bytes (`0 < len < 32`, multiple of 4) into `(m0, m1)`,
    /// optionally copies raw bytes to `dst`, masks `Xrgb8888` byte 3 only on
    /// loaded pixels, tracks optional solid/opaque accumulators only on loaded
    /// pixels, and zero-pads bytes `len..32`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes. When `COPY` is `true`, `dst`
    /// must be writable for `len` bytes and disjoint from `src`.
    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn load_copy_tail_32<
        const HAS_ALPHA: bool,
        const COPY: bool,
        const TRACK_SOLID: bool,
        const TRACK_OPAQUE: bool,
    >(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        alpha_mask: __m128i,
        first_word: u32,
        first_px: __m128i,
        cur_dacc: &mut __m128i,
        cur_aand: &mut __m128i,
    ) -> (__m128i, __m128i) {
        let mut dacc_u32 = 0u32;
        let mut aand_u32 = u32::MAX;
        let out = if len >= 16 {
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
            if TRACK_SOLID {
                *cur_dacc = _mm_or_si128(*cur_dacc, _mm_xor_si128(m0, first_px));
            }
            if TRACK_OPAQUE {
                *cur_aand = _mm_and_si128(*cur_aand, m0);
            }
            // SAFETY: Remaining `len - 16` bytes at `src + 16` / `dst + 16` are in bounds.
            let m1 = unsafe {
                load_copy_tail_16::<HAS_ALPHA, COPY, TRACK_SOLID, TRACK_OPAQUE>(
                    src.add(16),
                    dst.wrapping_add(16),
                    len - 16,
                    first_word,
                    &mut dacc_u32,
                    &mut aand_u32,
                )
            };
            (m0, m1)
        } else {
            // SAFETY: `len < 16` bytes at `src` / `dst` are in bounds.
            let m0 = unsafe {
                load_copy_tail_16::<HAS_ALPHA, COPY, TRACK_SOLID, TRACK_OPAQUE>(
                    src,
                    dst,
                    len,
                    first_word,
                    &mut dacc_u32,
                    &mut aand_u32,
                )
            };
            (m0, _mm_setzero_si128())
        };
        if TRACK_SOLID {
            *cur_dacc = _mm_or_si128(*cur_dacc, _mm_set1_epi32(dacc_u32 as i32));
        }
        if TRACK_OPAQUE {
            *cur_aand = _mm_and_si128(*cur_aand, _mm_set1_epi32(aand_u32 as i32));
        }
        out
    }

    /// Absorbs one row (`row_bytes` bytes, multiple of 4) into `s`, optionally
    /// storing exact raw bytes into `dst_row` (`COPY`), using non-temporal
    /// streaming stores on 16-byte-aligned 32 B chunks (`NT_STORE`), tracking
    /// solid-color differences (`TRACK_SOLID`), and/or tracking alpha opacity
    /// (`TRACK_OPAQUE`).
    ///
    /// # Safety
    /// `src_row` must be readable for `row_bytes` bytes. When `COPY` is `true`,
    /// `dst_row` must be writable for `row_bytes` bytes and disjoint from
    /// `src_row`. When `COPY && NT_STORE` is `true`, the caller must execute
    /// `_mm_sfence()` before any other thread observes `dst_row`.
    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn absorb_row<
        const HAS_ALPHA: bool,
        const COPY: bool,
        const TRACK_SOLID: bool,
        const TRACK_OPAQUE: bool,
        const NT_STORE: bool,
    >(
        src_row: *const u8,
        dst_row: *mut u8,
        row_bytes: usize,
        alpha_mask: __m128i,
        first_word: u32,
        first_px: __m128i,
        s: &mut [__m128i; 8],
        dacc: &mut __m128i,
        aand: &mut __m128i,
    ) {
        let mut cur_dacc = *dacc;
        let mut cur_aand = *aand;
        #[cfg(target_feature = "avx")]
        let stream_aligned = COPY && NT_STORE && dst_row.addr().is_multiple_of(32);
        #[cfg(not(target_feature = "avx"))]
        let stream_aligned = COPY && NT_STORE && dst_row.addr().is_multiple_of(16);
        let full32 = row_bytes & !31;
        let mut off = 0usize;
        while off < full32 {
            // SAFETY: `off + 32 <= full32 <= row_bytes`, within caller-validated row bounds;
            // when `stream_aligned` holds, `off` is a multiple of 32 and `dst_row` is
            // 32-byte aligned under `avx` (16-byte aligned otherwise), satisfying the
            // streaming store alignment contract.
            let (r0, r1) = unsafe {
                let r0 = _mm_loadu_si128(src_row.add(off).cast::<__m128i>());
                let r1 = _mm_loadu_si128(src_row.add(off + 16).cast::<__m128i>());
                if COPY {
                    if stream_aligned {
                        #[cfg(target_feature = "avx")]
                        {
                            // Emit VEX `vmovntdq ymm` via `_mm256_stream_si256`
                            // (avoids legacy non-VEX SSE `movntdq` from
                            // `_mm_stream_si128` under baseline AVX).
                            _mm256_stream_si256(
                                dst_row.add(off).cast::<__m256i>(),
                                _mm256_set_m128i(r1, r0),
                            );
                        }
                        #[cfg(not(target_feature = "avx"))]
                        {
                            _mm_stream_si128(dst_row.add(off).cast::<__m128i>(), r0);
                            _mm_stream_si128(dst_row.add(off + 16).cast::<__m128i>(), r1);
                        }
                    } else {
                        _mm_storeu_si128(dst_row.add(off).cast::<__m128i>(), r0);
                        _mm_storeu_si128(dst_row.add(off + 16).cast::<__m128i>(), r1);
                    }
                }
                (r0, r1)
            };
            let (m0, m1) = if HAS_ALPHA {
                (r0, r1)
            } else {
                (_mm_or_si128(r0, alpha_mask), _mm_or_si128(r1, alpha_mask))
            };
            if TRACK_SOLID {
                cur_dacc = _mm_or_si128(cur_dacc, _mm_xor_si128(m0, first_px));
                cur_dacc = _mm_or_si128(cur_dacc, _mm_xor_si128(m1, first_px));
            }
            if TRACK_OPAQUE {
                cur_aand = _mm_and_si128(cur_aand, m0);
                cur_aand = _mm_and_si128(cur_aand, m1);
            }
            aegis128l_step(s, m0, m1);
            off += 32;
        }
        if off < row_bytes {
            // SAFETY: Remaining `row_bytes - off < 32` bytes are in bounds.
            let (m0, m1) = unsafe {
                load_copy_tail_32::<HAS_ALPHA, COPY, TRACK_SOLID, TRACK_OPAQUE>(
                    src_row.add(off),
                    dst_row.wrapping_add(off),
                    row_bytes - off,
                    alpha_mask,
                    first_word,
                    first_px,
                    &mut cur_dacc,
                    &mut cur_aand,
                )
            };
            aegis128l_step(s, m0, m1);
        }
        if TRACK_SOLID {
            *dacc = cur_dacc;
        }
        if TRACK_OPAQUE {
            *aand = cur_aand;
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    fn empty_rect_result(key: &TileHashKey, rect: TileRect) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let s = init_state(key, meta_lo, meta_hi);
        TileHashResult {
            hash: finalize(s, 32u64 * 8),
            meta: RectScanMeta::EMPTY,
        }
    }

    macro_rules! x86_aes_absorb_rows_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $row_bytes:expr, $has_alpha:expr, $copy:expr,
            $alpha_mask:expr, $state:expr, $still_opaque:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let mut dummy_dacc = _mm_setzero_si128();
            let zero_px = _mm_setzero_si128();
            let row_bytes = $row_bytes;
            let pf_strided =
                $stride > row_bytes && $stride >= crate::filtering::prefetch::MIN_PAGE_STRIDE_BYTES;
            let pf_copy = $copy && pf_strided;
            let pf_read = !$copy && pf_strided;
            if $has_alpha && $still_opaque {
                let mut aand = _mm_set1_epi8(-1);
                for ry in 0..n_rows {
                    if pf_copy && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    } else if pf_read
                        && ry + crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_t0(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    }
                    absorb_row::<true, $copy, false, true, false>(
                        src_ptr,
                        dst_ptr,
                        $row_bytes,
                        $alpha_mask,
                        0,
                        zero_px,
                        $state,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    src_ptr = src_ptr.wrapping_add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.wrapping_add($stride);
                    }
                }
                xmm_all_opaque(aand)
            } else {
                let mut dummy_aand = _mm_setzero_si128();
                for ry in 0..n_rows {
                    if pf_copy && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    } else if pf_read
                        && ry + crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_t0(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    }
                    absorb_row::<$has_alpha, $copy, false, false, false>(
                        src_ptr,
                        dst_ptr,
                        $row_bytes,
                        $alpha_mask,
                        0,
                        zero_px,
                        $state,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                    src_ptr = src_ptr.wrapping_add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.wrapping_add($stride);
                    }
                }
                !$has_alpha
            }
        }};
    }

    macro_rules! x86_aes_absorb_rows_solid_then_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $row_bytes:expr, $has_alpha:expr, $copy:expr,
            $alpha_mask:expr, $first_word:expr, $state:expr, $still_opaque_in:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let first_word: u32 = $first_word;
            let first_px = _mm_set1_epi32(first_word as i32);
            let mut dacc = _mm_setzero_si128();
            let mut aand = _mm_set1_epi8(-1);
            let mut ry = 0usize;
            let mut still_solid = true;
            let mut still_opaque: bool = $still_opaque_in;
            while ry < n_rows {
                absorb_row::<$has_alpha, $copy, true, $has_alpha, false>(
                    src_ptr,
                    dst_ptr,
                    $row_bytes,
                    $alpha_mask,
                    first_word,
                    first_px,
                    $state,
                    &mut dacc,
                    &mut aand,
                );
                src_ptr = src_ptr.wrapping_add($stride);
                if $copy {
                    dst_ptr = dst_ptr.wrapping_add($stride);
                }
                ry += 1;
                if !xmm_is_zero(dacc) {
                    still_solid = false;
                    if $has_alpha && still_opaque {
                        still_opaque = xmm_all_opaque(aand);
                    }
                    break;
                }
            }
            if ry < n_rows {
                still_opaque = x86_aes_absorb_rows_fast!(
                    src_ptr,
                    dst_ptr,
                    n_rows - ry,
                    $stride,
                    $row_bytes,
                    $has_alpha,
                    $copy,
                    $alpha_mask,
                    $state,
                    still_opaque
                );
            }
            (still_solid, !$has_alpha || still_opaque)
        }};
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `row_ptr` is valid for `h` rows of `w * 4` readable bytes at `stride` where `w = (w_h >> 32) as usize > 0` and `h = w_h as u32 as usize > 0`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn hash_rect_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        row_ptr: *const u8,
        stride: usize,
        w_h: u64,
        first_word: u32,
    ) -> TileHashResult {
        let w = (w_h >> 32) as u32;
        let h = w_h as u32;
        let (meta_lo, meta_hi) = leaf_meta(w, h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `row_ptr` is readable for `th` rows of `row_bytes`.
        let (still_solid, all_opaque) = unsafe {
            x86_aes_absorb_rows_solid_then_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                row_bytes,
                HAS_ALPHA,
                false,
                alpha_mask,
                first_word,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `src_ptr` is readable and `sh_ptr` is exclusively writable (disjoint from `src_ptr`) for `h` rows of `w * 4` bytes at `stride` with `w > 0 && h > 0`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn copy_and_hash_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_ptr: *const u8,
        sh_ptr: *mut u8,
        stride: usize,
        w_h: u64,
    ) -> TileHashResult {
        let w = (w_h >> 32) as u32;
        let h = w_h as u32;
        let (meta_lo, meta_hi) = leaf_meta(w, h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        // SAFETY: Caller guarantees `src_ptr` is readable for `th > 0` rows of `w > 0` pixels.
        let first_raw = unsafe { src_ptr.cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `src_ptr` readable and `sh_ptr` writable for `th` rows.
        let (still_solid, all_opaque) = unsafe {
            x86_aes_absorb_rows_solid_then_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                row_bytes,
                HAS_ALPHA,
                true,
                alpha_mask,
                first_word,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `rect.w > 0`, `rect.h > 0`, `0 < copy_from_ry <= rect.h`, `shadow_base` is initialized and readable for rows `0..copy_from_ry` of `rect`, and `src_base` is readable while `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `copy_from_ry..rect.h` at `stride`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn copy_and_hash_with_overlap_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;
        // SAFETY: Caller guarantees `copy_from_ry > 0`, `th > 0 && tw > 0`,
        // `shadow_base` initialized for rows `0..copy_from_ry`, and `src_base`
        // readable / `shadow_base` writable for rows `copy_from_ry..th`.
        let (src_ptr_base, sh_ptr, first_raw) = unsafe {
            let src_ptr_base = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = sh_ptr.cast_const().cast::<u32>().read_unaligned();
            (src_ptr_base, sh_ptr, first_raw)
        };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;

        // SAFETY: Caller guarantees `sh_ptr` is initialized and readable for `0..copy_from_ry`.
        let (mut still_solid, mut all_opaque) = unsafe {
            x86_aes_absorb_rows_solid_then_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                row_bytes,
                HAS_ALPHA,
                false,
                alpha_mask,
                first_word,
                &mut s,
                still_opaque
            )
        };

        if copy_from_ry < th {
            // SAFETY: Caller guarantees `src_ptr_base` readable and `sh_ptr` writable
            // for rows `copy_from_ry..th`.
            let (src_ptr, dst_ptr) = unsafe {
                (
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                )
            };
            let rem_rows = th - copy_from_ry;
            if still_solid {
                // SAFETY: `src_ptr` readable and `dst_ptr` writable for `rem_rows`, disjoint.
                (still_solid, all_opaque) = unsafe {
                    x86_aes_absorb_rows_solid_then_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, row_bytes, HAS_ALPHA, true, alpha_mask,
                        first_word, &mut s, all_opaque
                    )
                };
            } else {
                // SAFETY: `src_ptr` readable and `dst_ptr` writable for `rem_rows`, disjoint.
                all_opaque = unsafe {
                    x86_aes_absorb_rows_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, row_bytes, HAS_ALPHA, true, alpha_mask,
                        &mut s, all_opaque
                    )
                };
            }
        }

        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `rect.w > 0`, `rect.h > 0`, `0 < copy_from_ry <= rect.h`, `shadow_base` is initialized and readable for rows `0..copy_from_ry` of `rect`, and `src_base` is readable while `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `copy_from_ry..rect.h` at `stride`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn copy_and_hash_with_overlap<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;
        // SAFETY: Caller guarantees `copy_from_ry > 0`, `shadow_base` rows
        // `0..copy_from_ry` are initialized and readable, and `src_base` rows
        // `copy_from_ry..th` are readable, with `th > 0 && tw > 0`.
        let (src_ptr_base, sh_ptr, first_raw) = unsafe {
            let src_ptr_base = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = sh_ptr.cast_const().cast::<u32>().read_unaligned();
            (src_ptr_base, sh_ptr, first_raw)
        };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            // SAFETY: `(rx, ry)` is within `(0..tw, 0..th)`, readable from `sh_ptr`
            // for `ry < copy_from_ry` and from `src_ptr_base` otherwise.
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_ptr_base.add(off)
                };
                p.cast::<u32>().read_unaligned()
            }
        };
        let mid_raw = read_probe(th >> 1, tw >> 1);
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || read_probe(th - 1, tw - 1));
        if still_solid {
            // SAFETY: Bounds and exclusivity invariants forwarded from caller.
            return unsafe {
                copy_and_hash_with_overlap_solid_candidate::<HAS_ALPHA>(
                    key,
                    src_base,
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);

        // SAFETY: `sh_ptr` is initialized and readable for `copy_from_ry` rows.
        let mut all_opaque = unsafe {
            x86_aes_absorb_rows_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                row_bytes,
                HAS_ALPHA,
                false,
                alpha_mask,
                &mut s,
                still_opaque
            )
        };
        if copy_from_ry < th {
            // SAFETY: Caller validated `src_base` bounds and exclusive
            // `shadow_base` write access for rows `copy_from_ry..th`.
            all_opaque = unsafe {
                x86_aes_absorb_rows_fast!(
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                    th - copy_from_ry,
                    stride,
                    row_bytes,
                    HAS_ALPHA,
                    true,
                    alpha_mask,
                    &mut s,
                    all_opaque
                )
            };
        }
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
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
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return empty_rect_result(key, rect);
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is
        // readable and `th > 0 && tw > 0`.
        let (row_ptr, first_raw, mid_raw) = unsafe {
            let row_ptr = base.add(y0 * stride + x_bytes);
            let first_raw = row_ptr.cast::<u32>().read_unaligned();
            let mid_raw = row_ptr
                .add((th >> 1) * stride + (tw >> 1) * 4)
                .cast::<u32>()
                .read_unaligned();
            (row_ptr, first_raw, mid_raw)
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
                // SAFETY: `(tw - 1, th - 1)` lies within the caller-validated rect.
                unsafe {
                    row_ptr
                        .add((th - 1) * stride + (tw - 1) * 4)
                        .cast::<u32>()
                        .read_unaligned()
                }
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
            return unsafe {
                hash_rect_solid_candidate::<HAS_ALPHA>(key, row_ptr, stride, w_h, first_word)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
        let all_opaque = unsafe {
            x86_aes_absorb_rows_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                row_bytes,
                HAS_ALPHA,
                false,
                alpha_mask,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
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
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return empty_rect_result(key, rect);
        }
        if copy_from_ry > 0 {
            // SAFETY: Bounds and exclusivity invariants forwarded from caller.
            return unsafe {
                copy_and_hash_with_overlap::<HAS_ALPHA>(
                    key,
                    src_base,
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;

        // SAFETY: `copy_from_ry == 0` and `th > 0 && tw > 0`, so `src_base` is
        // readable and `shadow_base` is exclusively writable for all `th` rows.
        let (src_ptr, sh_ptr, first_raw, mid_raw) = unsafe {
            let src_ptr = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = src_ptr.cast::<u32>().read_unaligned();
            let mid_raw = src_ptr
                .add((th >> 1) * stride + (tw >> 1) * 4)
                .cast::<u32>()
                .read_unaligned();
            (src_ptr, sh_ptr, first_raw, mid_raw)
        };
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
                // SAFETY: `(tw - 1, th - 1)` lies within the caller-validated rect.
                unsafe {
                    src_ptr
                        .add((th - 1) * stride + (tw - 1) * 4)
                        .cast::<u32>()
                        .read_unaligned()
                }
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `src_ptr` readable and `sh_ptr` writable for `th` rows.
            return unsafe {
                copy_and_hash_solid_candidate::<HAS_ALPHA>(key, src_ptr, sh_ptr, stride, w_h)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);

        // SAFETY: Caller validated `src_base` bounds and exclusive `shadow_base`
        // write access for all `th` rows.
        let all_opaque = unsafe {
            x86_aes_absorb_rows_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                row_bytes,
                HAS_ALPHA,
                true,
                alpha_mask,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// Computes only the keyed 128-bit digest of `rect` without solid/opaque
    /// tracking or 3-point probing.
    ///
    /// # Safety
    /// Caller must verify CPU AES-NI support and uphold
    /// [`super::hash_rect_only_from_shadow`] bounds invariants.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn hash_rect_only_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return finalize(s, 32u64 * 8);
        }
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let mut dummy_dacc = _mm_setzero_si128();
        let mut dummy_aand = _mm_setzero_si128();
        let zero_px = _mm_setzero_si128();
        let pf_read =
            stride > row_bytes && stride >= crate::filtering::prefetch::MIN_PAGE_STRIDE_BYTES;
        // SAFETY: Caller guarantees `(rect.y + ry, rect.x * 4 .. rect.x * 4 + row_bytes)` is readable.
        let mut row_ptr = unsafe { base.add(rect.y as usize * stride + rect.x as usize * 4) };
        for ry in 0..th {
            if pf_read && ry + crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                crate::filtering::prefetch::row_t0(
                    row_ptr
                        .wrapping_add(crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD * stride),
                    row_bytes,
                );
            }
            // SAFETY: `row_ptr` is readable for `row_bytes` bytes.
            unsafe {
                absorb_row::<HAS_ALPHA, false, false, false, false>(
                    row_ptr,
                    ptr::null_mut(),
                    row_bytes,
                    alpha_mask,
                    0,
                    zero_px,
                    &mut s,
                    &mut dummy_dacc,
                    &mut dummy_aand,
                );
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
        finalize(s, data_bytes * 8)
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let (meta_lo, meta_hi) = parent_meta(w, h, quad_hashes.len());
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
            _ => unreachable!("Caller validated quad_hashes.len() in 2..=4."),
        }
        let data_bytes = 32u64 + (quad_hashes.len() as u64) * 16;
        finalize(s, data_bytes * 8)
    }

    /// Computes raw RFC 10032 Section 8.1 `AEGISMAC-128L` over an arbitrary
    /// byte slice (used to verify published RFC 10032 Appendix A.8.1 test
    /// vectors directly against the hardware AES-NI code).
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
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

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn load_hasher_state(h: &RowTileHasher) -> [__m128i; 8] {
        let [s0, s1]: [__m128i; 2] = bytemuck::cast(h.state[0]);
        let [s2, s3]: [__m128i; 2] = bytemuck::cast(h.state[1]);
        let [s4, s5]: [__m128i; 2] = bytemuck::cast(h.state[2]);
        let [s6, s7]: [__m128i; 2] = bytemuck::cast(h.state[3]);
        [s0, s1, s2, s3, s4, s5, s6, s7]
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn store_hasher_state(h: &mut RowTileHasher, s: [__m128i; 8]) {
        h.state[0] = bytemuck::cast([s[0], s[1]]);
        h.state[1] = bytemuck::cast([s[2], s[3]]);
        h.state[2] = bytemuck::cast([s[4], s[5]]);
        h.state[3] = bytemuck::cast([s[6], s[7]]);
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `absorbed_rows > 0`, `cw > 0`, and `shadow_base` is initialized and readable for rows `y0..y0 + absorbed_rows` at byte offset `x_bytes..x_bytes + cw * 4` with `stride`.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn start_row_hasher_from_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        shadow_base: *const u8,
        stride: usize,
        x_bytes: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        absorbed_rows: usize,
    ) -> RowTileHasher {
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_bytes = cw * 4;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let mut s = init_state(key, meta_lo, meta_hi);

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let (sh_ptr, first_raw, probe_raw) = unsafe {
            let sh_ptr = shadow_base.add(y0 * stride + x_bytes);
            let first_raw = sh_ptr.cast::<u32>().read_unaligned();
            let probe_ry = absorbed_rows - 1;
            let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
            let probe_raw = sh_ptr
                .add(probe_ry * stride + probe_rx * 4)
                .cast::<u32>()
                .read_unaligned();
            (sh_ptr, first_raw, probe_raw)
        };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_word = if HAS_ALPHA {
            probe_raw
        } else {
            probe_raw | XRGB_ALPHA_MASK_U32
        };
        let maybe_solid = first_word == probe_word;
        let maybe_opaque =
            !HAS_ALPHA || ((first_word & probe_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32);

        let (still_solid, still_opaque) = if maybe_solid {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            unsafe {
                x86_aes_absorb_rows_solid_then_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    row_bytes,
                    HAS_ALPHA,
                    false,
                    alpha_mask,
                    first_word,
                    &mut s,
                    maybe_opaque
                )
            }
        } else {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            let opq = unsafe {
                x86_aes_absorb_rows_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    row_bytes,
                    HAS_ALPHA,
                    false,
                    alpha_mask,
                    &mut s,
                    maybe_opaque
                )
            };
            (false, opq)
        };

        let mut out = RowTileHasher {
            state: [[0; 32]; 8],
            first_word,
            w: cw as u16,
            h: ch as u16,
            carry_word: 0,
            has_carry: false,
            still_solid,
            still_opaque,
        };
        store_hasher_state(&mut out, s);
        out
    }

    /// Expands one quadrant row absorption inline inside a
    /// `#[target_feature(enable = "aes")]` loop so LLVM never outlines a
    /// per-quadrant call or spills `alpha_mask` across quadrants.
    macro_rules! x86_absorb_one_hasher_row {
        ($has_alpha:expr, $copy:expr, $nt_store:expr, $h:expr, $src_row:expr, $dst_row:expr, $alpha_mask:expr) => {{
            let h: &mut crate::filtering::tile_hash::RowTileHasher = $h;
            let src_row: *const u8 = $src_row;
            let dst_row: *mut u8 = $dst_row;
            let alpha_mask = $alpha_mask;
            let row_bytes = usize::from(h.width()) * 4;
            let mut s = crate::filtering::tile_hash::x86_aes::load_hasher_state(h);
            if !h.still_solid {
                let mut dummy_dacc = std::arch::x86_64::_mm_setzero_si128();
                let zero_px = std::arch::x86_64::_mm_setzero_si128();
                if $has_alpha && h.still_opaque {
                    let mut aand = std::arch::x86_64::_mm_set1_epi8(-1);
                    crate::filtering::tile_hash::x86_aes::absorb_row::<
                        true,
                        $copy,
                        false,
                        true,
                        $nt_store,
                    >(
                        src_row,
                        dst_row,
                        row_bytes,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut s,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    h.still_opaque = crate::filtering::tile_hash::x86_aes::xmm_all_opaque(aand);
                } else {
                    let mut dummy_aand = std::arch::x86_64::_mm_setzero_si128();
                    crate::filtering::tile_hash::x86_aes::absorb_row::<
                        $has_alpha,
                        $copy,
                        false,
                        false,
                        $nt_store,
                    >(
                        src_row,
                        dst_row,
                        row_bytes,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut s,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                }
            } else {
                let first_word = h.first_word;
                let first_px = std::arch::x86_64::_mm_set1_epi32(first_word as i32);
                let mut dacc = std::arch::x86_64::_mm_setzero_si128();
                let mut aand = std::arch::x86_64::_mm_set1_epi8(-1);
                crate::filtering::tile_hash::x86_aes::absorb_row::<
                    $has_alpha,
                    $copy,
                    true,
                    $has_alpha,
                    $nt_store,
                >(
                    src_row, dst_row, row_bytes, alpha_mask, first_word, first_px, &mut s,
                    &mut dacc, &mut aand,
                );
                if !crate::filtering::tile_hash::x86_aes::xmm_is_zero(dacc) {
                    h.still_solid = false;
                    if $has_alpha && h.still_opaque {
                        h.still_opaque = crate::filtering::tile_hash::x86_aes::xmm_all_opaque(aand);
                    }
                }
            }
            crate::filtering::tile_hash::x86_aes::store_hasher_state(h, s);
        }};
    }
    pub(crate) use x86_absorb_one_hasher_row;

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for row `y` across `width * 4` bytes (and rows `y0..=y` in `shadow_base` for `Start*` actions), and every `hashers[i]` slot whose `actions[i]` is `AbsorbShadow*` or `CopyAndAbsorb` is already initialized.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn process_band_row<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y0: usize,
        ch: usize,
        y: usize,
        actions: &mut [BandRowAction],
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base` and `shadow_base`.
        let (src_row_base, sh_row_base) =
            unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `sh_row_base + x_bytes` is readable for `cw * 4` bytes.
                    unsafe {
                        x86_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            false,
                            false,
                            h,
                            sh_row_base.add(x_bytes).cast_const(),
                            ptr::null_mut(),
                            alpha_mask
                        );
                    }
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `src_row_base + x_bytes` readable and `sh_row_base + x_bytes`
                    // writable for `cw * 4` bytes.
                    unsafe {
                        x86_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            true,
                            false,
                            h,
                            src_row_base.add(x_bytes),
                            sh_row_base.add(x_bytes),
                            alpha_mask
                        );
                    }
                },
                BandRowAction::StartAbsorb | BandRowAction::StartFull => {
                    let next = if *act == BandRowAction::StartFull {
                        BandRowAction::CopyAndAbsorb
                    } else {
                        BandRowAction::AbsorbShadow
                    };
                    // SAFETY: Rows `[y0..y0 + absorbed_rows)` are finalized in `shadow_base`.
                    let h = unsafe {
                        start_row_hasher_from_shadow::<HAS_ALPHA>(
                            key,
                            shadow_base.cast_const(),
                            stride,
                            x_bytes,
                            y0,
                            cw,
                            ch,
                            absorbed_rows,
                        )
                    };
                    slot_h.write(h);
                    *act = next;
                },
            }
            x += cw;
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `y_start..y_end` across `width * 4` bytes at `stride`, and every slot in `hashers` is initialized.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool, const NT_STORE: bool>(
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base` and `shadow_base`.
            let (src_row_base, sh_row_base) =
                unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
            let mut x = 0usize;
            for slot_h in hashers.iter_mut() {
                let cw = (width - x).min(SUBTILE_W);
                let x_bytes = x * 4;
                // SAFETY: Caller guarantees every slot in `hashers` is initialized.
                let h = unsafe { slot_h.assume_init_mut() };
                // SAFETY: `src_row_base` readable and `sh_row_base` writable for `cw * 4` bytes.
                unsafe {
                    x86_absorb_one_hasher_row!(
                        HAS_ALPHA,
                        true,
                        NT_STORE,
                        h,
                        src_row_base.add(x_bytes),
                        sh_row_base.add(x_bytes),
                        alpha_mask
                    );
                }
                x += cw;
            }
        }
        if NT_STORE {
            _mm_sfence();
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and every slot in `hashers` whose corresponding `actions` entry is not `Skip` is initialized and the caller has exclusive write ownership of `scans` slots `slot_base..slot_base + actions.len()`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn finish_band_hashers(
        actions: &[BandRowAction],
        hashers: &[MaybeUninit<RowTileHasher>],
        slot_base: usize,
        scans: &SlotScans,
    ) {
        for (qx, (&act, slot_h)) in actions.iter().zip(hashers.iter()).enumerate() {
            if act == BandRowAction::Skip {
                continue;
            }
            // SAFETY: Every non-`Skip` slot was initialized by caller.
            let h = unsafe { slot_h.assume_init_ref() };
            let s = load_hasher_state(h);
            let data_bytes = 32u64 + (u64::from(h.w) * 4) * u64::from(h.h);
            let res = TileHashResult {
                hash: finalize(s, data_bytes * 8),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: Caller guarantees exclusive ownership of `slot_base + qx`.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }
}

/// `x86_64` 256-bit VAES (`vaes + avx2 + aes`) backend implementing RFC 10032
/// `AEGIS-128X2` MAC (8 YMM state registers, 64 B/step, zero round-key
/// registers, zero stack spills even with `COPY + TRACK_SOLID + TRACK_OPAQUE`).
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_vaes256 {
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_xor_si128;
    use std::arch::x86_64::_mm256_aesenc_epi128;
    use std::arch::x86_64::_mm256_and_si256;
    use std::arch::x86_64::_mm256_castsi256_si128;
    use std::arch::x86_64::_mm256_cmpeq_epi8;
    use std::arch::x86_64::_mm256_extracti128_si256;
    use std::arch::x86_64::_mm256_loadu_si256;
    use std::arch::x86_64::_mm256_movemask_epi8;
    use std::arch::x86_64::_mm256_or_si256;
    use std::arch::x86_64::_mm256_set_m128i;
    use std::arch::x86_64::_mm256_set1_epi8;
    use std::arch::x86_64::_mm256_set1_epi32;
    use std::arch::x86_64::_mm256_setzero_si256;
    use std::arch::x86_64::_mm256_storeu_si256;
    use std::arch::x86_64::_mm256_testz_si256;
    use std::arch::x86_64::_mm256_xor_si256;
    use std::mem::MaybeUninit;
    use std::ptr;

    use super::BandRowAction;
    use super::RectScanMeta;
    use super::RowTileHasher;
    use super::TileHash;
    use super::TileHashKey;
    use super::TileHashResult;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::probe_three_pixels;
    use super::x86_aes;
    use crate::filtering::arch::intrinsics::_mm_sfence;
    use crate::filtering::arch::intrinsics::_mm256_stream_si256;
    use crate::filtering::tile_cache::SlotScans;
    use crate::format::SUBTILE_W;
    use crate::format::TileRect;

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) fn aegis128x2_step(s: &mut [__m256i; 8], m0: __m256i, m1: __m256i) {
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

    /// Absorbs one full 128-pixel (`512`-byte) row into `s`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`, and
    /// `row_ptr` is readable for `512` bytes.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) unsafe fn absorb_512b<const HAS_ALPHA: bool>(
        s: &mut [__m256i; 8],
        row_ptr: *const u8,
        alpha_mask: __m256i,
    ) {
        for off in [0usize, 64, 128, 192, 256, 320, 384, 448] {
            // SAFETY: Caller guarantees `row_ptr` is readable for `512` bytes.
            unsafe {
                let mut m0 = _mm256_loadu_si256(row_ptr.add(off).cast());
                let mut m1 = _mm256_loadu_si256(row_ptr.add(off + 32).cast());
                if !HAS_ALPHA {
                    m0 = _mm256_or_si256(m0, alpha_mask);
                    m1 = _mm256_or_si256(m1, alpha_mask);
                }
                aegis128x2_step(s, m0, m1);
            }
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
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

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) fn init_state(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> [__m256i; 8] {
        let mut s = load_init_state(key);
        let hdr128 = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
        let m0 = _mm256_set_m128i(hdr128, hdr128);
        aegis128x2_step(&mut s, m0, _mm256_setzero_si256());
        s
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(super) fn init_band_state(key: &TileHashKey, cw: usize, ch: usize) -> [[u8; 32]; 8] {
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let s = init_state(key, meta_lo, meta_hi);
        [
            bytemuck::cast(s[0]),
            bytemuck::cast(s[1]),
            bytemuck::cast(s[2]),
            bytemuck::cast(s[3]),
            bytemuck::cast(s[4]),
            bytemuck::cast(s[5]),
            bytemuck::cast(s[6]),
            bytemuck::cast(s[7]),
        ]
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) fn finalize(mut s: [__m256i; 8], data_len_bits: u64) -> TileHash {
        let u128 = _mm_set_epi64x(128i64, data_len_bits as i64);
        let u = _mm256_set_m128i(u128, u128);
        let t = _mm256_xor_si256(s[2], u);
        for _ in 0..7 {
            aegis128x2_step(&mut s, t, t);
        }
        let tag_both = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(s[0], s[1]), _mm256_xor_si256(s[2], s[3])),
            _mm256_xor_si256(_mm256_xor_si256(s[4], s[5]), s[6]),
        );
        let tag0 = _mm256_castsi256_si128(tag_both);
        let tag1 = _mm256_extracti128_si256::<1>(tag_both);

        let mut lane0 = [
            _mm256_castsi256_si128(s[0]),
            _mm256_castsi256_si128(s[1]),
            _mm256_castsi256_si128(s[2]),
            _mm256_castsi256_si128(s[3]),
            _mm256_castsi256_si128(s[4]),
            _mm256_castsi256_si128(s[5]),
            _mm256_castsi256_si128(s[6]),
            _mm256_castsi256_si128(s[7]),
        ];
        x86_aes::aegis128l_step(&mut lane0, tag0, tag1);
        let u2 = _mm_set_epi64x(128i64, 2i64);
        let tf = _mm_xor_si128(lane0[2], u2);
        for _ in 0..7 {
            x86_aes::aegis128l_step(&mut lane0, tf, tf);
        }
        let final_tag = _mm_xor_si128(
            _mm_xor_si128(
                _mm_xor_si128(lane0[0], lane0[1]),
                _mm_xor_si128(lane0[2], lane0[3]),
            ),
            _mm_xor_si128(_mm_xor_si128(lane0[4], lane0[5]), lane0[6]),
        );
        bytemuck::cast(final_tag)
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) fn ymm_all_opaque(aand: __m256i) -> bool {
        (_mm256_movemask_epi8(_mm256_cmpeq_epi8(aand, _mm256_set1_epi8(-1))).cast_unsigned()
            & 0x8888_8888)
            == 0x8888_8888
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) fn ymm_is_zero(v: __m256i) -> bool {
        _mm256_testz_si256(v, v) != 0
    }

    /// Absorbs one row (`full64 + rem` bytes, `rem < 64` and a multiple of 4)
    /// into `s`, optionally storing exact raw bytes into `dst_row` (`COPY`),
    /// tracking solid-color differences (`TRACK_SOLID`), and/or tracking alpha
    /// opacity (`TRACK_OPAQUE`). When `COPY && NT_STORE` is `true`, uses VEX
    /// `_mm256_stream_si256` on 32-byte-aligned rows.
    ///
    /// # Safety
    /// `src_row` must be readable for `full64 + rem` bytes. When `COPY` is
    /// `true`, `dst_row` must be writable for `full64 + rem` bytes and disjoint
    /// from `src_row`. When `COPY && NT_STORE` is `true`, the caller must
    /// execute `_mm_sfence()` before any other thread observes `dst_row`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn absorb_row<
        const HAS_ALPHA: bool,
        const COPY: bool,
        const TRACK_SOLID: bool,
        const TRACK_OPAQUE: bool,
        const NT_STORE: bool,
    >(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        alpha_mask: __m256i,
        first_word: u32,
        first_px: __m256i,
        s: &mut [__m256i; 8],
        dacc: &mut __m256i,
        aand: &mut __m256i,
    ) {
        let mut cur_dacc = *dacc;
        let mut cur_aand = *aand;
        let stream_aligned = COPY && NT_STORE && dst_row.addr().is_multiple_of(32);
        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds;
            // when `stream_aligned` holds, `dst_row` is 32-byte aligned and `off`
            // is a multiple of 64, so both streaming stores are 32-byte aligned.
            let (r0, r1) = unsafe {
                let r0 = _mm256_loadu_si256(src_row.add(off).cast::<__m256i>());
                let r1 = _mm256_loadu_si256(src_row.add(off + 32).cast::<__m256i>());
                if COPY {
                    if stream_aligned {
                        _mm256_stream_si256(dst_row.add(off).cast::<__m256i>(), r0);
                        _mm256_stream_si256(dst_row.add(off + 32).cast::<__m256i>(), r1);
                    } else {
                        _mm256_storeu_si256(dst_row.add(off).cast::<__m256i>(), r0);
                        _mm256_storeu_si256(dst_row.add(off + 32).cast::<__m256i>(), r1);
                    }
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
            if TRACK_SOLID {
                cur_dacc = _mm256_or_si256(cur_dacc, _mm256_xor_si256(m0, first_px));
                cur_dacc = _mm256_or_si256(cur_dacc, _mm256_xor_si256(m1, first_px));
            }
            if TRACK_OPAQUE {
                cur_aand = _mm256_and_si256(cur_aand, m0);
                cur_aand = _mm256_and_si256(cur_aand, m1);
            }
            aegis128x2_step(s, m0, m1);
            off += 64;
        }
        if rem != 0 {
            let mut pad = [0u32; 16];
            let n_px = rem >> 2;
            let mut dacc_u32 = 0u32;
            let mut aand_u32 = u32::MAX;
            for (i, slot) in pad.iter_mut().take(n_px).enumerate() {
                // SAFETY: `off + i * 4 + 4 <= full64 + rem`, within caller-validated row bounds.
                let raw = unsafe {
                    let p = src_row.add(off + i * 4).cast::<u32>().read_unaligned();
                    if COPY {
                        dst_row.add(off + i * 4).cast::<u32>().write_unaligned(p);
                    }
                    p
                };
                let w = if HAS_ALPHA {
                    raw
                } else {
                    raw | XRGB_ALPHA_MASK_U32
                };
                *slot = w;
                if TRACK_SOLID {
                    dacc_u32 |= w ^ first_word;
                }
                if TRACK_OPAQUE {
                    aand_u32 &= w;
                }
            }
            if TRACK_SOLID {
                cur_dacc = _mm256_or_si256(cur_dacc, _mm256_set1_epi32(dacc_u32 as i32));
            }
            if TRACK_OPAQUE {
                cur_aand = _mm256_and_si256(cur_aand, _mm256_set1_epi32(aand_u32 as i32));
            }
            let m0: __m256i = bytemuck::cast(*pad.first_chunk::<8>().unwrap());
            let m1: __m256i = bytemuck::cast(*pad.last_chunk::<8>().unwrap());
            aegis128x2_step(s, m0, m1);
        }
        if TRACK_SOLID {
            *dacc = cur_dacc;
        }
        if TRACK_OPAQUE {
            *aand = cur_aand;
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    fn empty_rect_result(key: &TileHashKey, rect: TileRect) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let s = init_state(key, meta_lo, meta_hi);
        TileHashResult {
            hash: finalize(s, 64u64 * 8),
            meta: RectScanMeta::EMPTY,
        }
    }

    macro_rules! x86_vaes256_absorb_rows_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $alpha_mask:expr, $state:expr, $still_opaque:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let mut dummy_dacc = _mm256_setzero_si256();
            let zero_px = _mm256_setzero_si256();
            let row_bytes = $full64 + $rem;
            let pf_strided =
                $stride > row_bytes && $stride >= crate::filtering::prefetch::MIN_PAGE_STRIDE_BYTES;
            let pf_copy = $copy && pf_strided;
            let pf_read = !$copy && pf_strided;
            if $has_alpha && $still_opaque {
                let mut aand = _mm256_set1_epi8(-1);
                for ry in 0..n_rows {
                    if pf_copy && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    } else if pf_read
                        && ry + crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_t0(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    }
                    absorb_row::<true, $copy, false, true, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $alpha_mask,
                        0,
                        zero_px,
                        $state,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    src_ptr = src_ptr.wrapping_add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.wrapping_add($stride);
                    }
                }
                ymm_all_opaque(aand)
            } else {
                let mut dummy_aand = _mm256_setzero_si256();
                for ry in 0..n_rows {
                    if pf_copy && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    } else if pf_read
                        && ry + crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_t0(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    }
                    absorb_row::<$has_alpha, $copy, false, false, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $alpha_mask,
                        0,
                        zero_px,
                        $state,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                    src_ptr = src_ptr.wrapping_add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.wrapping_add($stride);
                    }
                }
                !$has_alpha
            }
        }};
    }

    macro_rules! x86_vaes256_absorb_rows_solid_then_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $alpha_mask:expr, $first_word:expr, $state:expr, $still_opaque_in:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let first_word: u32 = $first_word;
            let first_px = _mm256_set1_epi32(first_word as i32);
            let mut dacc = _mm256_setzero_si256();
            let mut aand = _mm256_set1_epi8(-1);
            let mut ry = 0usize;
            let mut still_solid = true;
            let mut still_opaque: bool = $still_opaque_in;
            while ry < n_rows {
                absorb_row::<$has_alpha, $copy, true, $has_alpha, false>(
                    src_ptr,
                    dst_ptr,
                    $full64,
                    $rem,
                    $alpha_mask,
                    first_word,
                    first_px,
                    $state,
                    &mut dacc,
                    &mut aand,
                );
                src_ptr = src_ptr.wrapping_add($stride);
                if $copy {
                    dst_ptr = dst_ptr.wrapping_add($stride);
                }
                ry += 1;
                if !ymm_is_zero(dacc) {
                    still_solid = false;
                    if $has_alpha && still_opaque {
                        still_opaque = ymm_all_opaque(aand);
                    }
                    break;
                }
            }
            if ry < n_rows {
                still_opaque = x86_vaes256_absorb_rows_fast!(
                    src_ptr,
                    dst_ptr,
                    n_rows - ry,
                    $stride,
                    $full64,
                    $rem,
                    $has_alpha,
                    $copy,
                    $alpha_mask,
                    $state,
                    still_opaque
                );
            }
            (still_solid, !$has_alpha || still_opaque)
        }};
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and `row_ptr` is valid for `h` rows of `w * 4` readable bytes at `stride` where `w = (w_h >> 32) as usize > 0` and `h = w_h as u32 as usize > 0`.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    unsafe fn hash_rect_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        row_ptr: *const u8,
        stride: usize,
        w_h: u64,
        first_word: u32,
    ) -> TileHashResult {
        let w = (w_h >> 32) as u32;
        let h = w_h as u32;
        let (meta_lo, meta_hi) = leaf_meta(w, h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `row_ptr` is readable for `th` rows of `row_bytes`.
        let (still_solid, all_opaque) = unsafe {
            x86_vaes256_absorb_rows_solid_then_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                first_word,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and `src_ptr` is readable and `sh_ptr` is exclusively writable (disjoint from `src_ptr`) for `h` rows of `w * 4` bytes at `stride` with `w > 0 && h > 0`.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    unsafe fn copy_and_hash_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_ptr: *const u8,
        sh_ptr: *mut u8,
        stride: usize,
        w_h: u64,
    ) -> TileHashResult {
        let w = (w_h >> 32) as u32;
        let h = w_h as u32;
        let (meta_lo, meta_hi) = leaf_meta(w, h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // SAFETY: Caller guarantees `src_ptr` is readable for `th > 0` rows of `w > 0` pixels.
        let first_raw = unsafe { src_ptr.cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `src_ptr` readable and `sh_ptr` writable for `th` rows.
        let (still_solid, all_opaque) = unsafe {
            x86_vaes256_absorb_rows_solid_then_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                alpha_mask,
                first_word,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and `rect.w > 0`, `rect.h > 0`, `0 < copy_from_ry <= rect.h`, `shadow_base` is initialized and readable for rows `0..copy_from_ry` of `rect`, and `src_base` is readable while `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `copy_from_ry..rect.h` at `stride`.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    unsafe fn copy_and_hash_with_overlap_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;
        // SAFETY: Caller guarantees `copy_from_ry > 0`, `th > 0 && tw > 0`,
        // `shadow_base` initialized for rows `0..copy_from_ry`, and `src_base`
        // readable / `shadow_base` writable for rows `copy_from_ry..th`.
        let (src_ptr_base, sh_ptr, first_raw) = unsafe {
            let src_ptr_base = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = sh_ptr.cast_const().cast::<u32>().read_unaligned();
            (src_ptr_base, sh_ptr, first_raw)
        };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;

        // SAFETY: Caller guarantees `sh_ptr` is initialized and readable for `0..copy_from_ry`.
        let (mut still_solid, mut all_opaque) = unsafe {
            x86_vaes256_absorb_rows_solid_then_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                first_word,
                &mut s,
                still_opaque
            )
        };

        if copy_from_ry < th {
            // SAFETY: Caller guarantees `src_ptr_base` readable and `sh_ptr` writable
            // for rows `copy_from_ry..th`.
            let (src_ptr, dst_ptr) = unsafe {
                (
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                )
            };
            let rem_rows = th - copy_from_ry;
            if still_solid {
                // SAFETY: `src_ptr` readable and `dst_ptr` writable for `rem_rows`, disjoint.
                (still_solid, all_opaque) = unsafe {
                    x86_vaes256_absorb_rows_solid_then_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true,
                        alpha_mask, first_word, &mut s, all_opaque
                    )
                };
            } else {
                // SAFETY: `src_ptr` readable and `dst_ptr` writable for `rem_rows`, disjoint.
                all_opaque = unsafe {
                    x86_vaes256_absorb_rows_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true,
                        alpha_mask, &mut s, all_opaque
                    )
                };
            }
        }

        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and `rect.w > 0`, `rect.h > 0`, `0 < copy_from_ry <= rect.h`, `shadow_base` is initialized and readable for rows `0..copy_from_ry` of `rect`, and `src_base` is readable while `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `copy_from_ry..rect.h` at `stride`.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    unsafe fn copy_and_hash_with_overlap<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;
        // SAFETY: Caller guarantees `copy_from_ry > 0`, `shadow_base` rows
        // `0..copy_from_ry` are initialized and readable, and `src_base` rows
        // `copy_from_ry..th` are readable, with `th > 0 && tw > 0`.
        let (src_ptr_base, sh_ptr, first_raw) = unsafe {
            let src_ptr_base = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = sh_ptr.cast_const().cast::<u32>().read_unaligned();
            (src_ptr_base, sh_ptr, first_raw)
        };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            // SAFETY: `(rx, ry)` is within `(0..tw, 0..th)`, readable from `sh_ptr`
            // for `ry < copy_from_ry` and from `src_ptr_base` otherwise.
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_ptr_base.add(off)
                };
                p.cast::<u32>().read_unaligned()
            }
        };
        let mid_raw = read_probe(th >> 1, tw >> 1);
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || read_probe(th - 1, tw - 1));
        if still_solid {
            // SAFETY: Bounds and exclusivity invariants forwarded from caller.
            return unsafe {
                copy_and_hash_with_overlap_solid_candidate::<HAS_ALPHA>(
                    key,
                    src_base,
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: `sh_ptr` is initialized and readable for `copy_from_ry` rows.
        let mut all_opaque = unsafe {
            x86_vaes256_absorb_rows_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                &mut s,
                still_opaque
            )
        };
        if copy_from_ry < th {
            // SAFETY: Caller validated `src_base` bounds and exclusive
            // `shadow_base` write access for rows `copy_from_ry..th`.
            all_opaque = unsafe {
                x86_vaes256_absorb_rows_fast!(
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                    th - copy_from_ry,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    true,
                    alpha_mask,
                    &mut s,
                    all_opaque
                )
            };
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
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
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return empty_rect_result(key, rect);
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is
        // readable and `th > 0 && tw > 0`.
        let (row_ptr, first_raw, mid_raw) = unsafe {
            let row_ptr = base.add(y0 * stride + x_bytes);
            let first_raw = row_ptr.cast::<u32>().read_unaligned();
            let mid_raw = row_ptr
                .add((th >> 1) * stride + (tw >> 1) * 4)
                .cast::<u32>()
                .read_unaligned();
            (row_ptr, first_raw, mid_raw)
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
                // SAFETY: `(tw - 1, th - 1)` lies within the caller-validated rect.
                unsafe {
                    row_ptr
                        .add((th - 1) * stride + (tw - 1) * 4)
                        .cast::<u32>()
                        .read_unaligned()
                }
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
            return unsafe {
                hash_rect_solid_candidate::<HAS_ALPHA>(key, row_ptr, stride, w_h, first_word)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // SAFETY: `row_ptr` is readable for `th` rows of `full64 + rem` bytes.
        let all_opaque = unsafe {
            x86_vaes256_absorb_rows_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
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
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return empty_rect_result(key, rect);
        }
        if copy_from_ry > 0 {
            // SAFETY: Bounds and exclusivity invariants forwarded from caller.
            return unsafe {
                copy_and_hash_with_overlap::<HAS_ALPHA>(
                    key,
                    src_base,
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;

        // SAFETY: `copy_from_ry == 0` and `th > 0 && tw > 0`, so `src_base` is
        // readable and `shadow_base` is exclusively writable for all `th` rows.
        let (src_ptr, sh_ptr, first_raw, mid_raw) = unsafe {
            let src_ptr = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = src_ptr.cast::<u32>().read_unaligned();
            let mid_raw = src_ptr
                .add((th >> 1) * stride + (tw >> 1) * 4)
                .cast::<u32>()
                .read_unaligned();
            (src_ptr, sh_ptr, first_raw, mid_raw)
        };
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
                // SAFETY: `(tw - 1, th - 1)` lies within the caller-validated rect.
                unsafe {
                    src_ptr
                        .add((th - 1) * stride + (tw - 1) * 4)
                        .cast::<u32>()
                        .read_unaligned()
                }
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `src_ptr` readable and `sh_ptr` writable for `th` rows.
            return unsafe {
                copy_and_hash_solid_candidate::<HAS_ALPHA>(key, src_ptr, sh_ptr, stride, w_h)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: Caller validated `src_base` bounds and exclusive `shadow_base`
        // write access for all `th` rows.
        let all_opaque = unsafe {
            x86_vaes256_absorb_rows_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                alpha_mask,
                &mut s,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize(s, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// Computes only the keyed 128-bit digest of `rect` without solid/opaque
    /// tracking or 3-point probing.
    ///
    /// # Safety
    /// Caller must verify CPU `vaes + avx2 + aes` support and uphold
    /// [`super::hash_rect_only_from_shadow`] bounds invariants.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) unsafe fn hash_rect_only_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut s = init_state(key, meta_lo, meta_hi);
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return finalize(s, 64u64 * 8);
        }
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let mut dummy_dacc = _mm256_setzero_si256();
        let mut dummy_aand = _mm256_setzero_si256();
        let zero_px = _mm256_setzero_si256();
        let pf_read =
            stride > row_bytes && stride >= crate::filtering::prefetch::MIN_PAGE_STRIDE_BYTES;
        // SAFETY: Caller guarantees `(rect.y + ry, rect.x * 4 .. rect.x * 4 + row_bytes)` is readable.
        let mut row_ptr = unsafe { base.add(rect.y as usize * stride + rect.x as usize * 4) };
        for ry in 0..th {
            if pf_read && ry + crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD < th {
                crate::filtering::prefetch::row_t0(
                    row_ptr
                        .wrapping_add(crate::filtering::prefetch::PHASE_B_ROW_LOOKAHEAD * stride),
                    row_bytes,
                );
            }
            // SAFETY: `row_ptr` is readable for `full64 + rem` bytes.
            unsafe {
                absorb_row::<HAS_ALPHA, false, false, false, false>(
                    row_ptr,
                    ptr::null_mut(),
                    full64,
                    rem,
                    alpha_mask,
                    0,
                    zero_px,
                    &mut s,
                    &mut dummy_dacc,
                    &mut dummy_aand,
                );
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        finalize(s, data_bytes * 8)
    }

    /// Computes raw RFC 10032 Section 8.3 `AEGISMAC-128X2` over an arbitrary
    /// byte slice (used to verify published RFC 10032 Appendix A.8.2 test
    /// vectors directly against the hardware `VAES-256` code).
    ///
    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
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

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) fn load_hasher_state(h: &RowTileHasher) -> [__m256i; 8] {
        [
            bytemuck::cast(h.state[0]),
            bytemuck::cast(h.state[1]),
            bytemuck::cast(h.state[2]),
            bytemuck::cast(h.state[3]),
            bytemuck::cast(h.state[4]),
            bytemuck::cast(h.state[5]),
            bytemuck::cast(h.state[6]),
            bytemuck::cast(h.state[7]),
        ]
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes`.
    #[inline]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) fn store_hasher_state(h: &mut RowTileHasher, s: [__m256i; 8]) {
        h.state[0] = bytemuck::cast(s[0]);
        h.state[1] = bytemuck::cast(s[1]);
        h.state[2] = bytemuck::cast(s[2]);
        h.state[3] = bytemuck::cast(s[3]);
        h.state[4] = bytemuck::cast(s[4]);
        h.state[5] = bytemuck::cast(s[5]);
        h.state[6] = bytemuck::cast(s[6]);
        h.state[7] = bytemuck::cast(s[7]);
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and `absorbed_rows > 0`, `cw > 0`, and `shadow_base` is initialized and readable for rows `y0..y0 + absorbed_rows` at byte offset `x_bytes..x_bytes + cw * 4` with `stride`.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn start_row_hasher_from_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        shadow_base: *const u8,
        stride: usize,
        x_bytes: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        absorbed_rows: usize,
    ) -> RowTileHasher {
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_bytes = cw * 4;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let mut s = init_state(key, meta_lo, meta_hi);

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let (sh_ptr, first_raw, probe_raw) = unsafe {
            let sh_ptr = shadow_base.add(y0 * stride + x_bytes);
            let first_raw = sh_ptr.cast::<u32>().read_unaligned();
            let probe_ry = absorbed_rows - 1;
            let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
            let probe_raw = sh_ptr
                .add(probe_ry * stride + probe_rx * 4)
                .cast::<u32>()
                .read_unaligned();
            (sh_ptr, first_raw, probe_raw)
        };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_word = if HAS_ALPHA {
            probe_raw
        } else {
            probe_raw | XRGB_ALPHA_MASK_U32
        };
        let maybe_solid = first_word == probe_word;
        let maybe_opaque =
            !HAS_ALPHA || ((first_word & probe_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32);

        let (still_solid, still_opaque) = if maybe_solid {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            unsafe {
                x86_vaes256_absorb_rows_solid_then_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    alpha_mask,
                    first_word,
                    &mut s,
                    maybe_opaque
                )
            }
        } else {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            let opq = unsafe {
                x86_vaes256_absorb_rows_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    alpha_mask,
                    &mut s,
                    maybe_opaque
                )
            };
            (false, opq)
        };

        let mut out = RowTileHasher {
            state: [[0; 32]; 8],
            first_word,
            w: cw as u16,
            h: ch as u16,
            carry_word: 0,
            has_carry: false,
            still_solid,
            still_opaque,
        };
        store_hasher_state(&mut out, s);
        out
    }

    /// Expands one quadrant row absorption inline inside a
    /// `#[target_feature(enable = "vaes,avx2,aes")]` loop so LLVM never
    /// outlines a per-quadrant call or spills `alpha_mask` across quadrants.
    macro_rules! x86_vaes256_absorb_one_hasher_row {
        ($has_alpha:expr, $copy:expr, $nt_store:expr, $h:expr, $src_row:expr, $dst_row:expr, $alpha_mask:expr) => {{
            let h: &mut crate::filtering::tile_hash::RowTileHasher = $h;
            let src_row: *const u8 = $src_row;
            let dst_row: *mut u8 = $dst_row;
            let alpha_mask = $alpha_mask;
            let row_bytes = usize::from(h.width()) * 4;
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let mut s = crate::filtering::tile_hash::x86_vaes256::load_hasher_state(h);
            if !h.still_solid {
                let mut dummy_dacc = std::arch::x86_64::_mm256_setzero_si256();
                let zero_px = std::arch::x86_64::_mm256_setzero_si256();
                if $has_alpha && h.still_opaque {
                    let mut aand = std::arch::x86_64::_mm256_set1_epi8(-1);
                    crate::filtering::tile_hash::x86_vaes256::absorb_row::<
                        true,
                        $copy,
                        false,
                        true,
                        $nt_store,
                    >(
                        src_row,
                        dst_row,
                        full64,
                        rem,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut s,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    h.still_opaque = crate::filtering::tile_hash::x86_vaes256::ymm_all_opaque(aand);
                } else {
                    let mut dummy_aand = std::arch::x86_64::_mm256_setzero_si256();
                    crate::filtering::tile_hash::x86_vaes256::absorb_row::<
                        $has_alpha,
                        $copy,
                        false,
                        false,
                        $nt_store,
                    >(
                        src_row,
                        dst_row,
                        full64,
                        rem,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut s,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                }
            } else {
                let first_word = h.first_word;
                let first_px = std::arch::x86_64::_mm256_set1_epi32(first_word as i32);
                let mut dacc = std::arch::x86_64::_mm256_setzero_si256();
                let mut aand = std::arch::x86_64::_mm256_set1_epi8(-1);
                crate::filtering::tile_hash::x86_vaes256::absorb_row::<
                    $has_alpha,
                    $copy,
                    true,
                    $has_alpha,
                    $nt_store,
                >(
                    src_row, dst_row, full64, rem, alpha_mask, first_word, first_px, &mut s,
                    &mut dacc, &mut aand,
                );
                if !crate::filtering::tile_hash::x86_vaes256::ymm_is_zero(dacc) {
                    h.still_solid = false;
                    if $has_alpha && h.still_opaque {
                        h.still_opaque =
                            crate::filtering::tile_hash::x86_vaes256::ymm_all_opaque(aand);
                    }
                }
            }
            crate::filtering::tile_hash::x86_vaes256::store_hasher_state(h, s);
        }};
    }
    pub(crate) use x86_vaes256_absorb_one_hasher_row;

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for row `y` across `width * 4` bytes (and rows `y0..=y` in `shadow_base` for `Start*` actions), and every `hashers[i]` slot whose `actions[i]` is `AbsorbShadow*` or `CopyAndAbsorb` is already initialized.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn process_band_row<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y0: usize,
        ch: usize,
        y: usize,
        actions: &mut [BandRowAction],
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base` and `shadow_base`.
        let (src_row_base, sh_row_base) =
            unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `sh_row_base + x_bytes` is readable for `cw * 4` bytes.
                    unsafe {
                        x86_vaes256_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            false,
                            false,
                            h,
                            sh_row_base.add(x_bytes).cast_const(),
                            ptr::null_mut(),
                            alpha_mask
                        );
                    }
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `src_row_base + x_bytes` readable and `sh_row_base + x_bytes`
                    // writable for `cw * 4` bytes.
                    unsafe {
                        x86_vaes256_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            true,
                            false,
                            h,
                            src_row_base.add(x_bytes),
                            sh_row_base.add(x_bytes),
                            alpha_mask
                        );
                    }
                },
                BandRowAction::StartAbsorb | BandRowAction::StartFull => {
                    let next = if *act == BandRowAction::StartFull {
                        BandRowAction::CopyAndAbsorb
                    } else {
                        BandRowAction::AbsorbShadow
                    };
                    // SAFETY: Rows `[y0..y0 + absorbed_rows)` are finalized in `shadow_base`.
                    let h = unsafe {
                        start_row_hasher_from_shadow::<HAS_ALPHA>(
                            key,
                            shadow_base.cast_const(),
                            stride,
                            x_bytes,
                            y0,
                            cw,
                            ch,
                            absorbed_rows,
                        )
                    };
                    slot_h.write(h);
                    *act = next;
                },
            }
            x += cw;
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `y_start..y_end` across `width * 4` bytes at `stride`, and every slot in `hashers` is initialized.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool, const NT_STORE: bool>(
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base` and `shadow_base`.
            let (src_row_base, sh_row_base) =
                unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
            let mut x = 0usize;
            for slot_h in hashers.iter_mut() {
                let cw = (width - x).min(SUBTILE_W);
                let x_bytes = x * 4;
                // SAFETY: Caller guarantees every slot in `hashers` is initialized.
                let h = unsafe { slot_h.assume_init_mut() };
                // SAFETY: `src_row_base` readable and `sh_row_base` writable for `cw * 4` bytes.
                unsafe {
                    x86_vaes256_absorb_one_hasher_row!(
                        HAS_ALPHA,
                        true,
                        NT_STORE,
                        h,
                        src_row_base.add(x_bytes),
                        sh_row_base.add(x_bytes),
                        alpha_mask
                    );
                }
                x += cw;
            }
        }
        if NT_STORE {
            _mm_sfence();
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `vaes`, `avx2`, and `aes` and every slot in `hashers` whose corresponding `actions` entry is not `Skip` is initialized and the caller has exclusive write ownership of `scans` slots `slot_base..slot_base + actions.len()`.
    #[inline(never)]
    #[target_feature(enable = "vaes,avx2,aes")]
    pub(crate) unsafe fn finish_band_hashers(
        actions: &[BandRowAction],
        hashers: &[MaybeUninit<RowTileHasher>],
        slot_base: usize,
        scans: &SlotScans,
    ) {
        for (qx, (&act, slot_h)) in actions.iter().zip(hashers.iter()).enumerate() {
            if act == BandRowAction::Skip {
                continue;
            }
            // SAFETY: Every non-`Skip` slot was initialized by caller.
            let h = unsafe { slot_h.assume_init_ref() };
            let s = load_hasher_state(h);
            let data_bytes = 64u64 + (u64::from(h.w) * 4) * u64::from(h.h);
            let res = TileHashResult {
                hash: finalize(s, data_bytes * 8),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: Caller guarantees exclusive ownership of `slot_base + qx`.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }
}

/// `aarch64` ARMv8 AES (`FEAT_AES` + NEON) backend implementing 2-lane RFC
/// 10032 `AEGIS-128X2` MAC (bit-identical to `x86_vaes256`) and `AEGIS-128L`
/// `combine_quad_hashes` (bit-identical to `x86_aes`).
#[cfg(target_arch = "aarch64")]
pub(crate) mod aarch64_aes {
    use std::arch::aarch64::uint8x16_t;
    use std::arch::aarch64::vandq_u8;
    use std::arch::aarch64::vdupq_n_u8;
    use std::arch::aarch64::vdupq_n_u32;
    use std::arch::aarch64::veorq_u8;
    use std::arch::aarch64::vld1q_u8;
    use std::arch::aarch64::vmaxvq_u8;
    use std::arch::aarch64::vorrq_u8;
    use std::arch::aarch64::vreinterpretq_u8_u32;
    use std::arch::aarch64::vst1q_u8;
    use std::mem::MaybeUninit;
    use std::ptr;

    use super::BandRowAction;
    use super::RectScanMeta;
    use super::RowTileHasher;
    use super::TileHash;
    use super::TileHashKey;
    use super::TileHashResult;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use super::probe_three_pixels;
    use crate::filtering::arch::intrinsics::vaeseq_u8;
    use crate::filtering::arch::intrinsics::vaesmcq_u8;
    use crate::filtering::tile_cache::SlotScans;
    use crate::format::SUBTILE_W;
    use crate::format::TileRect;

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    fn u64_pair_to_u8x16(lo: u64, hi: u64) -> uint8x16_t {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&lo.to_le_bytes());
        bytes[8..].copy_from_slice(&hi.to_le_bytes());
        bytemuck::cast(bytes)
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    fn aes_round(state: uint8x16_t, rk: uint8x16_t) -> uint8x16_t {
        // ARMv8 `vaeseq_u8(state, 0)` computes `ShiftRows(SubBytes(state))`;
        // `vaesmcq_u8` adds `MixColumns`, and `veorq_u8(..., rk)` adds `rk`.
        veorq_u8(vaesmcq_u8(vaeseq_u8(state, vdupq_n_u8(0))), rk)
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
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

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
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

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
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

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(super) fn init_band_state(key: &TileHashKey, cw: usize, ch: usize) -> [[u8; 32]; 8] {
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let (s0, s1) = init_state_128x2(key, meta_lo, meta_hi);
        let mut out = [[0u8; 32]; 8];
        for i in 0..8 {
            out[i] = bytemuck::cast([s0[i], s1[i]]);
        }
        out
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    fn xor_tag_128l(s: &[uint8x16_t; 8]) -> uint8x16_t {
        veorq_u8(
            veorq_u8(veorq_u8(s[0], s[1]), veorq_u8(s[2], s[3])),
            veorq_u8(veorq_u8(s[4], s[5]), s[6]),
        )
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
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

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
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

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    fn neon_all_opaque(aand: uint8x16_t, alpha_mask: uint8x16_t) -> bool {
        vmaxvq_u8(veorq_u8(vandq_u8(aand, alpha_mask), alpha_mask)) == 0
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    fn neon_is_zero(v: uint8x16_t) -> bool {
        vmaxvq_u8(v) == 0
    }

    /// Loads `len` bytes (`len` in `{0, 4, 8, 12}`), optionally copies raw
    /// bytes to `dst`, masks `Xrgb8888` byte 3 only on loaded pixels, updates
    /// optional solid/opaque scalar accumulators only on loaded pixels, and
    /// zero-pads bytes `len..16`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes. When `COPY` is `true`, `dst`
    /// must be writable for `len` bytes and disjoint from `src`.
    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn load_copy_tail_16<
        const HAS_ALPHA: bool,
        const COPY: bool,
        const TRACK_SOLID: bool,
        const TRACK_OPAQUE: bool,
    >(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        first_word: u32,
        dacc_u32: &mut u32,
        aand_u32: &mut u32,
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
            if TRACK_SOLID {
                *dacc_u32 |= words[0] ^ first_word;
            }
            if TRACK_OPAQUE {
                *aand_u32 &= words[0];
            }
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
                if TRACK_SOLID {
                    *dacc_u32 |= words[1] ^ first_word;
                }
                if TRACK_OPAQUE {
                    *aand_u32 &= words[1];
                }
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
                    if TRACK_SOLID {
                        *dacc_u32 |= words[2] ^ first_word;
                    }
                    if TRACK_OPAQUE {
                        *aand_u32 &= words[2];
                    }
                }
            }
        }
        bytemuck::cast(words)
    }

    /// Absorbs one row (`full64 + rem` bytes, `rem < 64` and a multiple of 4)
    /// into 2-lane `AEGIS-128X2` state `(s0, s1)`.
    ///
    /// # Safety
    /// `src_row` must be readable for `full64 + rem` bytes. When `COPY` is
    /// `true`, `dst_row` must be writable for `full64 + rem` bytes and disjoint
    /// from `src_row`.
    #[inline]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn absorb_row<
        const HAS_ALPHA: bool,
        const COPY: bool,
        const TRACK_SOLID: bool,
        const TRACK_OPAQUE: bool,
    >(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        alpha_mask: uint8x16_t,
        first_word: u32,
        first_px: uint8x16_t,
        s0: &mut [uint8x16_t; 8],
        s1: &mut [uint8x16_t; 8],
        dacc: &mut uint8x16_t,
        aand: &mut uint8x16_t,
    ) {
        let mut cur_dacc = *dacc;
        let mut cur_aand = *aand;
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
            if TRACK_SOLID {
                let d01 = vorrq_u8(veorq_u8(a0, first_px), veorq_u8(a1, first_px));
                let d23 = vorrq_u8(veorq_u8(b0, first_px), veorq_u8(b1, first_px));
                cur_dacc = vorrq_u8(cur_dacc, vorrq_u8(d01, d23));
            }
            if TRACK_OPAQUE {
                cur_aand = vandq_u8(cur_aand, vandq_u8(vandq_u8(a0, a1), vandq_u8(b0, b1)));
            }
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
                let m = if HAS_ALPHA {
                    r
                } else {
                    vorrq_u8(r, alpha_mask)
                };
                if TRACK_SOLID {
                    cur_dacc = vorrq_u8(cur_dacc, veorq_u8(m, first_px));
                }
                if TRACK_OPAQUE {
                    cur_aand = vandq_u8(cur_aand, m);
                }
                blocks[bi] = m;
                off += 16;
                left -= 16;
                bi += 1;
            }
            if left > 0 {
                let mut dacc_u32 = 0u32;
                let mut aand_u32 = u32::MAX;
                // SAFETY: `off + left == full64 + rem`, `left` in `{4, 8, 12}`.
                blocks[bi] = unsafe {
                    load_copy_tail_16::<HAS_ALPHA, COPY, TRACK_SOLID, TRACK_OPAQUE>(
                        src_row.add(off),
                        dst_row.wrapping_add(off),
                        left,
                        first_word,
                        &mut dacc_u32,
                        &mut aand_u32,
                    )
                };
                if TRACK_SOLID {
                    cur_dacc = vorrq_u8(cur_dacc, vreinterpretq_u8_u32(vdupq_n_u32(dacc_u32)));
                }
                if TRACK_OPAQUE {
                    cur_aand = vandq_u8(cur_aand, vreinterpretq_u8_u32(vdupq_n_u32(aand_u32)));
                }
            }
            aegis128l_step(s0, blocks[0], blocks[2]);
            aegis128l_step(s1, blocks[1], blocks[3]);
        }
        if TRACK_SOLID {
            *dacc = cur_dacc;
        }
        if TRACK_OPAQUE {
            *aand = cur_aand;
        }
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    fn empty_rect_result(key: &TileHashKey, rect: TileRect) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (s0, s1) = init_state_128x2(key, meta_lo, meta_hi);
        TileHashResult {
            hash: finalize_128x2(s0, s1, 64u64 * 8),
            meta: RectScanMeta::EMPTY,
        }
    }

    macro_rules! a64_absorb_rows_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $alpha_mask:expr, $s0:expr, $s1:expr, $still_opaque:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let mut dummy_dacc = vdupq_n_u8(0);
            let zero_px = vdupq_n_u8(0);
            let row_bytes = $full64 + $rem;
            let pf_rows = $copy
                && $stride > row_bytes
                && $stride >= crate::filtering::prefetch::MIN_PAGE_STRIDE_BYTES;
            if $has_alpha && $still_opaque {
                let mut aand = vdupq_n_u8(0xFF);
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    }
                    absorb_row::<true, $copy, false, true>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $alpha_mask,
                        0,
                        zero_px,
                        $s0,
                        $s1,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    src_ptr = src_ptr.wrapping_add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.wrapping_add($stride);
                    }
                }
                neon_all_opaque(aand, $alpha_mask)
            } else {
                let mut dummy_aand = vdupq_n_u8(0);
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr.wrapping_add(
                                crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride,
                            ),
                            row_bytes,
                        );
                    }
                    absorb_row::<$has_alpha, $copy, false, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $alpha_mask,
                        0,
                        zero_px,
                        $s0,
                        $s1,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                    src_ptr = src_ptr.wrapping_add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.wrapping_add($stride);
                    }
                }
                !$has_alpha
            }
        }};
    }

    macro_rules! a64_absorb_rows_solid_then_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $alpha_mask:expr, $first_word:expr, $s0:expr, $s1:expr, $still_opaque_in:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let first_word: u32 = $first_word;
            let first_px = vreinterpretq_u8_u32(vdupq_n_u32(first_word));
            let mut dacc = vdupq_n_u8(0);
            let mut aand = vdupq_n_u8(0xFF);
            let mut ry = 0usize;
            let mut still_solid = true;
            let mut still_opaque: bool = $still_opaque_in;
            while ry < n_rows {
                absorb_row::<$has_alpha, $copy, true, $has_alpha>(
                    src_ptr,
                    dst_ptr,
                    $full64,
                    $rem,
                    $alpha_mask,
                    first_word,
                    first_px,
                    $s0,
                    $s1,
                    &mut dacc,
                    &mut aand,
                );
                src_ptr = src_ptr.wrapping_add($stride);
                if $copy {
                    dst_ptr = dst_ptr.wrapping_add($stride);
                }
                ry += 1;
                if !neon_is_zero(dacc) {
                    still_solid = false;
                    if $has_alpha && still_opaque {
                        still_opaque = neon_all_opaque(aand, $alpha_mask);
                    }
                    break;
                }
            }
            if ry < n_rows {
                still_opaque = a64_absorb_rows_fast!(
                    src_ptr,
                    dst_ptr,
                    n_rows - ry,
                    $stride,
                    $full64,
                    $rem,
                    $has_alpha,
                    $copy,
                    $alpha_mask,
                    $s0,
                    $s1,
                    still_opaque
                );
            }
            (still_solid, !$has_alpha || still_opaque)
        }};
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `row_ptr` is valid for `h` rows of `w * 4` readable bytes at `stride` where `w = (w_h >> 32) as usize > 0` and `h = w_h as u32 as usize > 0`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn hash_rect_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        row_ptr: *const u8,
        stride: usize,
        w_h: u64,
        first_word: u32,
    ) -> TileHashResult {
        let w = (w_h >> 32) as u32;
        let h = w_h as u32;
        let (meta_lo, meta_hi) = leaf_meta(w, h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `row_ptr` is readable for `th` rows of `row_bytes`.
        let (still_solid, all_opaque) = unsafe {
            a64_absorb_rows_solid_then_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                first_word,
                &mut s0,
                &mut s1,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize_128x2(s0, s1, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `src_ptr` is readable and `sh_ptr` is exclusively writable (disjoint from `src_ptr`) for `h` rows of `w * 4` bytes at `stride` with `w > 0 && h > 0`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn copy_and_hash_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_ptr: *const u8,
        sh_ptr: *mut u8,
        stride: usize,
        w_h: u64,
    ) -> TileHashResult {
        let w = (w_h >> 32) as u32;
        let h = w_h as u32;
        let (meta_lo, meta_hi) = leaf_meta(w, h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // SAFETY: Caller guarantees `src_ptr` is readable for `th > 0` rows of `w > 0` pixels.
        let first_raw = unsafe { src_ptr.cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `src_ptr` readable and `sh_ptr` writable for `th` rows.
        let (still_solid, all_opaque) = unsafe {
            a64_absorb_rows_solid_then_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                alpha_mask,
                first_word,
                &mut s0,
                &mut s1,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize_128x2(s0, s1, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `rect.w > 0`, `rect.h > 0`, `0 < copy_from_ry <= rect.h`, `shadow_base` is initialized and readable for rows `0..copy_from_ry` of `rect`, and `src_base` is readable while `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `copy_from_ry..rect.h` at `stride`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn copy_and_hash_with_overlap_solid_candidate<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;
        // SAFETY: Caller guarantees `copy_from_ry > 0`, `th > 0 && tw > 0`,
        // `shadow_base` initialized for rows `0..copy_from_ry`, and `src_base`
        // readable / `shadow_base` writable for rows `copy_from_ry..th`.
        let (src_ptr_base, sh_ptr, first_raw) = unsafe {
            let src_ptr_base = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = sh_ptr.cast_const().cast::<u32>().read_unaligned();
            (src_ptr_base, sh_ptr, first_raw)
        };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;

        // SAFETY: Caller guarantees `sh_ptr` is initialized and readable for `0..copy_from_ry`.
        let (mut still_solid, mut all_opaque) = unsafe {
            a64_absorb_rows_solid_then_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                first_word,
                &mut s0,
                &mut s1,
                still_opaque
            )
        };

        if copy_from_ry < th {
            // SAFETY: Caller guarantees `src_ptr_base` readable and `sh_ptr` writable
            // for rows `copy_from_ry..th`.
            let (src_ptr, dst_ptr) = unsafe {
                (
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                )
            };
            let rem_rows = th - copy_from_ry;
            if still_solid {
                // SAFETY: `src_ptr` readable and `dst_ptr` writable for `rem_rows`, disjoint.
                (still_solid, all_opaque) = unsafe {
                    a64_absorb_rows_solid_then_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true,
                        alpha_mask, first_word, &mut s0, &mut s1, all_opaque
                    )
                };
            } else {
                // SAFETY: `src_ptr` readable and `dst_ptr` writable for `rem_rows`, disjoint.
                all_opaque = unsafe {
                    a64_absorb_rows_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true,
                        alpha_mask, &mut s0, &mut s1, all_opaque
                    )
                };
            }
        }

        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize_128x2(s0, s1, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `rect.w > 0`, `rect.h > 0`, `0 < copy_from_ry <= rect.h`, `shadow_base` is initialized and readable for rows `0..copy_from_ry` of `rect`, and `src_base` is readable while `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `copy_from_ry..rect.h` at `stride`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn copy_and_hash_with_overlap<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;
        // SAFETY: Caller guarantees `copy_from_ry > 0`, `shadow_base` rows
        // `0..copy_from_ry` are initialized and readable, and `src_base` rows
        // `copy_from_ry..th` are readable, with `th > 0 && tw > 0`.
        let (src_ptr_base, sh_ptr, first_raw) = unsafe {
            let src_ptr_base = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = sh_ptr.cast_const().cast::<u32>().read_unaligned();
            (src_ptr_base, sh_ptr, first_raw)
        };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            // SAFETY: `(rx, ry)` is within `(0..tw, 0..th)`, readable from `sh_ptr`
            // for `ry < copy_from_ry` and from `src_ptr_base` otherwise.
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_ptr_base.add(off)
                };
                p.cast::<u32>().read_unaligned()
            }
        };
        let mid_raw = read_probe(th >> 1, tw >> 1);
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || read_probe(th - 1, tw - 1));
        if still_solid {
            // SAFETY: Bounds and exclusivity invariants forwarded from caller.
            return unsafe {
                copy_and_hash_with_overlap_solid_candidate::<HAS_ALPHA>(
                    key,
                    src_base,
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: `sh_ptr` is initialized and readable for `copy_from_ry` rows.
        let mut all_opaque = unsafe {
            a64_absorb_rows_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                &mut s0,
                &mut s1,
                still_opaque
            )
        };
        if copy_from_ry < th {
            // SAFETY: Caller validated `src_base` bounds and exclusive
            // `shadow_base` write access for rows `copy_from_ry..th`.
            all_opaque = unsafe {
                a64_absorb_rows_fast!(
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                    th - copy_from_ry,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    true,
                    alpha_mask,
                    &mut s0,
                    &mut s1,
                    all_opaque
                )
            };
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize_128x2(s0, s1, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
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
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return empty_rect_result(key, rect);
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is
        // readable and `th > 0 && tw > 0`.
        let (row_ptr, first_raw, mid_raw) = unsafe {
            let row_ptr = base.add(y0 * stride + x_bytes);
            let first_raw = row_ptr.cast::<u32>().read_unaligned();
            let mid_raw = row_ptr
                .add((th >> 1) * stride + (tw >> 1) * 4)
                .cast::<u32>()
                .read_unaligned();
            (row_ptr, first_raw, mid_raw)
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
                // SAFETY: `(tw - 1, th - 1)` lies within the caller-validated rect.
                unsafe {
                    row_ptr
                        .add((th - 1) * stride + (tw - 1) * 4)
                        .cast::<u32>()
                        .read_unaligned()
                }
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
            return unsafe {
                hash_rect_solid_candidate::<HAS_ALPHA>(key, row_ptr, stride, w_h, first_word)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // SAFETY: `row_ptr` is readable for `th` rows of `full64 + rem` bytes.
        let all_opaque = unsafe {
            a64_absorb_rows_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                alpha_mask,
                &mut s0,
                &mut s1,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize_128x2(s0, s1, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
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
    ) -> TileHashResult {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return empty_rect_result(key, rect);
        }
        if copy_from_ry > 0 {
            // SAFETY: Bounds and exclusivity invariants forwarded from caller.
            return unsafe {
                copy_and_hash_with_overlap::<HAS_ALPHA>(
                    key,
                    src_base,
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            };
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;

        // SAFETY: `copy_from_ry == 0` and `th > 0 && tw > 0`, so `src_base` is
        // readable and `shadow_base` is exclusively writable for all `th` rows.
        let (src_ptr, sh_ptr, first_raw, mid_raw) = unsafe {
            let src_ptr = src_base.add(base_off);
            let sh_ptr = shadow_base.add(base_off);
            let first_raw = src_ptr.cast::<u32>().read_unaligned();
            let mid_raw = src_ptr
                .add((th >> 1) * stride + (tw >> 1) * 4)
                .cast::<u32>()
                .read_unaligned();
            (src_ptr, sh_ptr, first_raw, mid_raw)
        };
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
                // SAFETY: `(tw - 1, th - 1)` lies within the caller-validated rect.
                unsafe {
                    src_ptr
                        .add((th - 1) * stride + (tw - 1) * 4)
                        .cast::<u32>()
                        .read_unaligned()
                }
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `src_ptr` readable and `sh_ptr` writable for `th` rows.
            return unsafe {
                copy_and_hash_solid_candidate::<HAS_ALPHA>(key, src_ptr, sh_ptr, stride, w_h)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: Caller validated `src_base` bounds and exclusive `shadow_base`
        // write access for all `th` rows.
        let all_opaque = unsafe {
            a64_absorb_rows_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                alpha_mask,
                &mut s0,
                &mut s1,
                still_opaque
            )
        };
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        TileHashResult {
            hash: finalize_128x2(s0, s1, data_bytes * 8),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// Computes only the keyed 128-bit digest of `rect` without solid/opaque
    /// tracking or 3-point probing.
    ///
    /// # Safety
    /// Caller must verify CPU ARMv8 AES support and uphold
    /// [`super::hash_rect_only_from_shadow`] bounds invariants.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn hash_rect_only_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return finalize_128x2(s0, s1, 64u64 * 8);
        }
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let mut dummy_dacc = vdupq_n_u8(0);
        let mut dummy_aand = vdupq_n_u8(0);
        let zero_px = vdupq_n_u8(0);
        // SAFETY: Caller guarantees `(rect.y + ry, rect.x * 4 .. rect.x * 4 + row_bytes)` is readable.
        let mut row_ptr = unsafe { base.add(rect.y as usize * stride + rect.x as usize * 4) };
        for _ in 0..th {
            // SAFETY: `row_ptr` is readable for `full64 + rem` bytes.
            unsafe {
                absorb_row::<HAS_ALPHA, false, false, false>(
                    row_ptr,
                    ptr::null_mut(),
                    full64,
                    rem,
                    alpha_mask,
                    0,
                    zero_px,
                    &mut s0,
                    &mut s1,
                    &mut dummy_dacc,
                    &mut dummy_aand,
                );
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
        finalize_128x2(s0, s1, data_bytes * 8)
    }
    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[target_feature(enable = "aes")]
    pub(super) fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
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
        let (meta_lo, meta_hi) = parent_meta(w, h, quad_hashes.len());
        let zero = vdupq_n_u8(0);
        aegis128l_step(&mut s, u64_pair_to_u8x16(meta_lo, meta_hi), zero);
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
            _ => unreachable!("Caller validated quad_hashes.len() in 2..=4."),
        }
        let data_bytes = 32u64 + (quad_hashes.len() as u64) * 16;
        finalize_128l(s, data_bytes * 8)
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[cfg(test)]
    #[target_feature(enable = "aes")]
    pub(super) fn mac_bytes_128x2(key: &TileHashKey, data: &[u8]) -> TileHash {
        let (mut s0, mut s1) = load_init_128x2(key);
        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            let a0: uint8x16_t = bytemuck::cast(*chunk[0..16].as_array::<16>().unwrap());
            let a1: uint8x16_t = bytemuck::cast(*chunk[16..32].as_array::<16>().unwrap());
            let b0: uint8x16_t = bytemuck::cast(*chunk[32..48].as_array::<16>().unwrap());
            let b1: uint8x16_t = bytemuck::cast(*chunk[48..64].as_array::<16>().unwrap());
            aegis128l_step(&mut s0, a0, b0);
            aegis128l_step(&mut s1, a1, b1);
        }
        if !rem.is_empty() {
            let mut pad = [0u8; 64];
            pad[..rem.len()].copy_from_slice(rem);
            let a0: uint8x16_t = bytemuck::cast(*pad[0..16].as_array::<16>().unwrap());
            let a1: uint8x16_t = bytemuck::cast(*pad[16..32].as_array::<16>().unwrap());
            let b0: uint8x16_t = bytemuck::cast(*pad[32..48].as_array::<16>().unwrap());
            let b1: uint8x16_t = bytemuck::cast(*pad[48..64].as_array::<16>().unwrap());
            aegis128l_step(&mut s0, a0, b0);
            aegis128l_step(&mut s1, a1, b1);
        }
        finalize_128x2(s0, s1, (data.len() as u64) * 8)
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    fn load_hasher_state(h: &RowTileHasher) -> ([uint8x16_t; 8], [uint8x16_t; 8]) {
        let mut s0 = [vdupq_n_u8(0); 8];
        let mut s1 = [vdupq_n_u8(0); 8];
        for i in 0..8 {
            let [a, b]: [uint8x16_t; 2] = bytemuck::cast(h.state[i]);
            s0[i] = a;
            s1[i] = b;
        }
        (s0, s1)
    }

    /// # Safety
    /// Caller must ensure AArch64 AES and NEON are supported on the current CPU.
    #[inline]
    #[target_feature(enable = "aes")]
    fn store_hasher_state(h: &mut RowTileHasher, s0: [uint8x16_t; 8], s1: [uint8x16_t; 8]) {
        for i in 0..8 {
            h.state[i] = bytemuck::cast([s0[i], s1[i]]);
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `absorbed_rows > 0`, `cw > 0`, and `shadow_base` is initialized and readable for rows `y0..y0 + absorbed_rows` at byte offset `x_bytes..x_bytes + cw * 4` with `stride`.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn start_row_hasher_from_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        shadow_base: *const u8,
        stride: usize,
        x_bytes: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        absorbed_rows: usize,
    ) -> RowTileHasher {
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let row_bytes = cw * 4;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let (mut s0, mut s1) = init_state_128x2(key, meta_lo, meta_hi);

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let (sh_ptr, first_raw, probe_raw) = unsafe {
            let sh_ptr = shadow_base.add(y0 * stride + x_bytes);
            let first_raw = sh_ptr.cast::<u32>().read_unaligned();
            let probe_ry = absorbed_rows - 1;
            let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
            let probe_raw = sh_ptr
                .add(probe_ry * stride + probe_rx * 4)
                .cast::<u32>()
                .read_unaligned();
            (sh_ptr, first_raw, probe_raw)
        };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_word = if HAS_ALPHA {
            probe_raw
        } else {
            probe_raw | XRGB_ALPHA_MASK_U32
        };
        let maybe_solid = first_word == probe_word;
        let maybe_opaque =
            !HAS_ALPHA || ((first_word & probe_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32);

        let (still_solid, still_opaque) = if maybe_solid {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            unsafe {
                a64_absorb_rows_solid_then_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    alpha_mask,
                    first_word,
                    &mut s0,
                    &mut s1,
                    maybe_opaque
                )
            }
        } else {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            let opq = unsafe {
                a64_absorb_rows_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    alpha_mask,
                    &mut s0,
                    &mut s1,
                    maybe_opaque
                )
            };
            (false, opq)
        };

        let mut out = RowTileHasher {
            state: [[0; 32]; 8],
            first_word,
            w: cw as u16,
            h: ch as u16,
            carry_word: 0,
            has_carry: false,
            still_solid,
            still_opaque,
        };
        store_hasher_state(&mut out, s0, s1);
        out
    }

    macro_rules! a64_absorb_one_hasher_row {
        ($has_alpha:expr, $copy:expr, $h:expr, $src_row:expr, $dst_row:expr, $alpha_mask:expr) => {{
            let h: &mut RowTileHasher = $h;
            let src_row: *const u8 = $src_row;
            let dst_row: *mut u8 = $dst_row;
            let alpha_mask = $alpha_mask;
            let row_bytes = usize::from(h.width()) * 4;
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let (mut s0, mut s1) = load_hasher_state(h);
            if !h.still_solid {
                let mut dummy_dacc = vdupq_n_u8(0);
                let zero_px = vdupq_n_u8(0);
                if $has_alpha && h.still_opaque {
                    let mut aand = vdupq_n_u8(0xFF);
                    absorb_row::<true, $copy, false, true>(
                        src_row,
                        dst_row,
                        full64,
                        rem,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut s0,
                        &mut s1,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    h.still_opaque = neon_all_opaque(aand, alpha_mask);
                } else {
                    let mut dummy_aand = vdupq_n_u8(0);
                    absorb_row::<$has_alpha, $copy, false, false>(
                        src_row,
                        dst_row,
                        full64,
                        rem,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut s0,
                        &mut s1,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                }
            } else {
                let first_word = h.first_word;
                let first_px = vreinterpretq_u8_u32(vdupq_n_u32(first_word));
                let mut dacc = vdupq_n_u8(0);
                let mut aand = vdupq_n_u8(0xFF);
                absorb_row::<$has_alpha, $copy, true, $has_alpha>(
                    src_row, dst_row, full64, rem, alpha_mask, first_word, first_px, &mut s0,
                    &mut s1, &mut dacc, &mut aand,
                );
                if !neon_is_zero(dacc) {
                    h.still_solid = false;
                    if $has_alpha && h.still_opaque {
                        h.still_opaque = neon_all_opaque(aand, alpha_mask);
                    }
                }
            }
            store_hasher_state(h, s0, s1);
        }};
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for row `y` across `width * 4` bytes (and rows `y0..=y` in `shadow_base` for `Start*` actions), and every `hashers[i]` slot whose `actions[i]` is `AbsorbShadow*` or `CopyAndAbsorb` is already initialized.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn process_band_row<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y0: usize,
        ch: usize,
        y: usize,
        actions: &mut [BandRowAction],
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base` and `shadow_base`.
        let (src_row_base, sh_row_base) =
            unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `sh_row_base + x_bytes` is readable for `cw * 4` bytes.
                    unsafe {
                        a64_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            false,
                            h,
                            sh_row_base.add(x_bytes).cast_const(),
                            ptr::null_mut(),
                            alpha_mask
                        );
                    }
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `src_row_base + x_bytes` readable and `sh_row_base + x_bytes`
                    // writable for `cw * 4` bytes.
                    unsafe {
                        a64_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            true,
                            h,
                            src_row_base.add(x_bytes),
                            sh_row_base.add(x_bytes),
                            alpha_mask
                        );
                    }
                },
                BandRowAction::StartAbsorb | BandRowAction::StartFull => {
                    let next = if *act == BandRowAction::StartFull {
                        BandRowAction::CopyAndAbsorb
                    } else {
                        BandRowAction::AbsorbShadow
                    };
                    // SAFETY: Rows `[y0..y0 + absorbed_rows)` are finalized in `shadow_base`.
                    let h = unsafe {
                        start_row_hasher_from_shadow::<HAS_ALPHA>(
                            key,
                            shadow_base.cast_const(),
                            stride,
                            x_bytes,
                            y0,
                            cw,
                            ch,
                            absorbed_rows,
                        )
                    };
                    slot_h.write(h);
                    *act = next;
                },
            }
            x += cw;
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `y_start..y_end` across `width * 4` bytes at `stride`, and every slot in `hashers` is initialized.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool>(
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base` and `shadow_base`.
            let (src_row_base, sh_row_base) =
                unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
            let mut x = 0usize;
            for slot_h in hashers.iter_mut() {
                let cw = (width - x).min(SUBTILE_W);
                let x_bytes = x * 4;
                // SAFETY: Caller guarantees every slot in `hashers` is initialized.
                let h = unsafe { slot_h.assume_init_mut() };
                // SAFETY: `src_row_base` readable and `sh_row_base` writable for `cw * 4` bytes.
                unsafe {
                    a64_absorb_one_hasher_row!(
                        HAS_ALPHA,
                        true,
                        h,
                        src_row_base.add(x_bytes),
                        sh_row_base.add(x_bytes),
                        alpha_mask
                    );
                }
                x += cw;
            }
        }
    }

    /// # Safety
    /// Caller must ensure the CPU supports `aes` and every slot in `hashers` whose corresponding `actions` entry is not `Skip` is initialized and the caller has exclusive write ownership of `scans` slots `slot_base..slot_base + actions.len()`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn finish_band_hashers(
        actions: &[BandRowAction],
        hashers: &[MaybeUninit<RowTileHasher>],
        slot_base: usize,
        scans: &SlotScans,
    ) {
        for (qx, (&act, slot_h)) in actions.iter().zip(hashers.iter()).enumerate() {
            if act == BandRowAction::Skip {
                continue;
            }
            // SAFETY: Every non-`Skip` slot was initialized by caller.
            let h = unsafe { slot_h.assume_init_ref() };
            let (s0, s1) = load_hasher_state(h);
            let data_bytes = 64u64 + (u64::from(h.w) * 4) * u64::from(h.h);
            let res = TileHashResult {
                hash: finalize_128x2(s0, s1, data_bytes * 8),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: Caller guarantees exclusive ownership of `slot_base + qx`.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }
}

/// Portable `SipHash-2-4-128` fallback (non-AES CPUs and `wasm32`).
mod portable {
    use std::mem::MaybeUninit;
    use std::ptr;

    use super::BandRowAction;
    use super::RectScanMeta;
    use super::RowTileHasher;
    use super::SUBTILE_W;
    use super::SlotScans;
    use super::TileHash;
    use super::TileHashKey;
    use super::TileHashResult;
    use super::XRGB_ALPHA_MASK_LE_U32;
    use super::XRGB_ALPHA_MASK_LE_U64;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use super::probe_three_pixels;
    use crate::format::TileRect;

    const K0_INIT: u64 = 0x736f_6d65_7073_6575;
    const K1_INIT: u64 = 0x646f_7261_6e64_6f6d;
    const K2_INIT: u64 = 0x6c79_6765_6e65_7261;
    const K3_INIT: u64 = 0x7465_6462_7974_6573;

    #[derive(Copy, Clone)]
    struct Sip128State {
        v0: u64,
        v1: u64,
        v2: u64,
        v3: u64,
        /// Pending 4-byte pixel carried across odd-width rows so streaming
        /// absorption processes exact 8-byte little-endian SipHash blocks.
        carry_word: u32,
        has_carry: bool,
    }

    impl Sip128State {
        #[inline(always)]
        fn new(key: &TileHashKey) -> Self {
            let k0 = u64::from_le_bytes(*key.raw_key.first_chunk::<8>().unwrap());
            let k1 = u64::from_le_bytes(*key.raw_key.last_chunk::<8>().unwrap());
            Self {
                v0: k0 ^ K0_INIT,
                // SipHash-2-4-128 distinguishes 128-bit output by XORing 0xee into v1.
                v1: k1 ^ K1_INIT ^ 0xee,
                v2: k0 ^ K2_INIT,
                v3: k1 ^ K3_INIT,
                carry_word: 0,
                has_carry: false,
            }
        }

        #[inline(always)]
        fn sipround(&mut self) {
            self.v0 = self.v0.wrapping_add(self.v1);
            self.v1 = self.v1.rotate_left(13);
            self.v1 ^= self.v0;
            self.v0 = self.v0.rotate_left(32);
            self.v2 = self.v2.wrapping_add(self.v3);
            self.v3 = self.v3.rotate_left(16);
            self.v3 ^= self.v2;
            self.v0 = self.v0.wrapping_add(self.v3);
            self.v3 = self.v3.rotate_left(21);
            self.v3 ^= self.v0;
            self.v2 = self.v2.wrapping_add(self.v1);
            self.v1 = self.v1.rotate_left(17);
            self.v1 ^= self.v2;
            self.v2 = self.v2.rotate_left(32);
        }

        #[inline(always)]
        fn absorb_u64(&mut self, m: u64) {
            self.v3 ^= m;
            self.sipround();
            self.sipround();
            self.v0 ^= m;
        }

        #[inline]
        fn finalize(mut self, total_bytes: u64) -> TileHash {
            let last_lo = if self.has_carry {
                u64::from(self.carry_word)
            } else {
                0
            };
            let b = (total_bytes << 56) | last_lo;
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

    #[inline(always)]
    fn dup_u32_to_u64(word: u32) -> u64 {
        u64::from(word) | (u64::from(word) << 32)
    }

    /// Absorbs one row (`row_bytes` bytes, multiple of 4) into `state`,
    /// optionally copying exact raw bytes into `dst_row` (`COPY`), tracking
    /// solid-color differences (`TRACK_SOLID`), and/or tracking alpha opacity
    /// (`TRACK_OPAQUE`).
    ///
    /// # Safety
    /// `src_row` must be readable for `row_bytes` bytes. When `COPY` is `true`,
    /// `dst_row` must be writable for `row_bytes` bytes and disjoint from
    /// `src_row`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn absorb_row<
        const HAS_ALPHA: bool,
        const COPY: bool,
        const TRACK_SOLID: bool,
        const TRACK_OPAQUE: bool,
    >(
        src_row: *const u8,
        dst_row: *mut u8,
        row_bytes: usize,
        first_word_le: u32,
        first_pair_le: u64,
        state: &mut Sip128State,
        diff_acc: &mut u64,
        alpha_and: &mut u64,
    ) {
        let mut dacc = *diff_acc;
        let mut aand = *alpha_and;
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
                p |= XRGB_ALPHA_MASK_LE_U32;
            }
            if TRACK_SOLID {
                dacc |= u64::from(p ^ first_word_le);
            }
            if TRACK_OPAQUE {
                aand &= dup_u32_to_u64(p);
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
                m |= XRGB_ALPHA_MASK_LE_U64;
            }
            if TRACK_SOLID {
                dacc |= m ^ first_pair_le;
            }
            if TRACK_OPAQUE {
                aand &= m;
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
                p |= XRGB_ALPHA_MASK_LE_U32;
            }
            if TRACK_SOLID {
                dacc |= u64::from(p ^ first_word_le);
            }
            if TRACK_OPAQUE {
                aand &= dup_u32_to_u64(p);
            }
            state.carry_word = p;
            state.has_carry = true;
        }
        if TRACK_SOLID {
            *diff_acc = dacc;
        }
        if TRACK_OPAQUE {
            *alpha_and = aand;
        }
    }

    /// # Safety
    /// Caller must ensure `src_ptr` is readable for `n_rows` rows of `row_bytes` bytes at `stride`, and when `COPY` is `true`, `dst_ptr` is exclusively writable and disjoint from `src_ptr` over the same extent.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn absorb_rows_phased<const HAS_ALPHA: bool, const COPY: bool>(
        mut src_ptr: *const u8,
        mut dst_ptr: *mut u8,
        n_rows: usize,
        stride: usize,
        row_bytes: usize,
        first_word_le: u32,
        first_pair_le: u64,
        state: &mut Sip128State,
        mut still_solid: bool,
        mut still_opaque: bool,
    ) -> (bool, bool) {
        let mut ry = 0usize;
        if still_solid {
            let mut diff_acc = 0u64;
            let mut alpha_and = u64::MAX;
            while ry < n_rows {
                // SAFETY: Caller guarantees `src_ptr` readable and (when `COPY`)
                // `dst_ptr` writable for `row_bytes` across `n_rows`.
                unsafe {
                    absorb_row::<HAS_ALPHA, COPY, true, HAS_ALPHA>(
                        src_ptr,
                        dst_ptr,
                        row_bytes,
                        first_word_le,
                        first_pair_le,
                        state,
                        &mut diff_acc,
                        &mut alpha_and,
                    );
                }
                src_ptr = src_ptr.wrapping_add(stride);
                if COPY {
                    dst_ptr = dst_ptr.wrapping_add(stride);
                }
                ry += 1;
                if diff_acc != 0 {
                    still_solid = false;
                    if HAS_ALPHA && still_opaque {
                        still_opaque =
                            (alpha_and & XRGB_ALPHA_MASK_LE_U64) == XRGB_ALPHA_MASK_LE_U64;
                    }
                    break;
                }
            }
        }
        if ry < n_rows {
            let mut dummy_diff = 0u64;
            if HAS_ALPHA && still_opaque {
                let mut alpha_and = u64::MAX;
                while ry < n_rows {
                    // SAFETY: Remaining rows lie within caller-validated bounds.
                    unsafe {
                        absorb_row::<true, COPY, false, true>(
                            src_ptr,
                            dst_ptr,
                            row_bytes,
                            0,
                            0,
                            state,
                            &mut dummy_diff,
                            &mut alpha_and,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    if COPY {
                        dst_ptr = dst_ptr.wrapping_add(stride);
                    }
                    ry += 1;
                }
                still_opaque = (alpha_and & XRGB_ALPHA_MASK_LE_U64) == XRGB_ALPHA_MASK_LE_U64;
            } else {
                let mut dummy_alpha = u64::MAX;
                while ry < n_rows {
                    // SAFETY: Remaining rows lie within caller-validated bounds.
                    unsafe {
                        absorb_row::<HAS_ALPHA, COPY, false, false>(
                            src_ptr,
                            dst_ptr,
                            row_bytes,
                            0,
                            0,
                            state,
                            &mut dummy_diff,
                            &mut dummy_alpha,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    if COPY {
                        dst_ptr = dst_ptr.wrapping_add(stride);
                    }
                    ry += 1;
                }
            }
        }
        (still_solid, !HAS_ALPHA || still_opaque)
    }

    /// # Safety
    /// Caller must uphold [`super::hash_rect_from_shadow`] bounds invariants.
    #[inline(never)]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return TileHashResult {
                hash: state.finalize(16),
                meta: RectScanMeta::EMPTY,
            };
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is
        // readable and `th > 0 && tw > 0`.
        let (row_ptr, first_raw, mid_raw) = unsafe {
            let row_ptr = base.add(y0 * stride + x_bytes);
            let first_raw = u32::from_ne_bytes(row_ptr.cast::<[u8; 4]>().read());
            let mid_raw = u32::from_ne_bytes(
                row_ptr
                    .add((th >> 1) * stride + (tw >> 1) * 4)
                    .cast::<[u8; 4]>()
                    .read(),
            );
            (row_ptr, first_raw, mid_raw)
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
                // SAFETY: `(tw - 1, th - 1)` lies within the caller-validated rect.
                unsafe {
                    u32::from_ne_bytes(
                        row_ptr
                            .add((th - 1) * stride + (tw - 1) * 4)
                            .cast::<[u8; 4]>()
                            .read(),
                    )
                }
            });
        let first_word_le = u32::from_le_bytes(first_word.to_ne_bytes());
        let first_pair_le = dup_u32_to_u64(first_word_le);
        // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
        let (solid, all_opaque) = unsafe {
            absorb_rows_phased::<HAS_ALPHA, false>(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                row_bytes,
                first_word_le,
                first_pair_le,
                &mut state,
                still_solid,
                still_opaque,
            )
        };
        TileHashResult {
            hash: state.finalize(16u64 + (row_bytes as u64) * (th as u64)),
            meta: RectScanMeta {
                solid_px: solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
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
    ) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return TileHashResult {
                hash: state.finalize(16),
                meta: RectScanMeta::EMPTY,
            };
        }
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;

        // SAFETY: Caller guarantees `shadow_base` rows `0..copy_from_ry` are
        // initialized and readable, and `src_base` rows `copy_from_ry..th` are
        // readable and `shadow_base` exclusively writable, with `th > 0 && tw > 0`.
        let (src_ptr_base, sh_ptr) = unsafe { (src_base.add(base_off), shadow_base.add(base_off)) };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            // SAFETY: `(rx, ry)` is within `(0..tw, 0..th)`, readable from `sh_ptr`
            // for `ry < copy_from_ry` and from `src_ptr_base` otherwise.
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_ptr_base.add(off)
                };
                u32::from_ne_bytes(p.cast::<[u8; 4]>().read())
            }
        };
        let first_raw = read_probe(0, 0);
        let mid_raw = read_probe(th >> 1, tw >> 1);
        let (first_word, mut still_solid, mut still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || read_probe(th - 1, tw - 1));
        let first_word_le = u32::from_le_bytes(first_word.to_ne_bytes());
        let first_pair_le = dup_u32_to_u64(first_word_le);

        if copy_from_ry > 0 {
            // SAFETY: `sh_ptr` is initialized and readable for `copy_from_ry` rows.
            (still_solid, still_opaque) = unsafe {
                absorb_rows_phased::<HAS_ALPHA, false>(
                    sh_ptr.cast_const(),
                    ptr::null_mut(),
                    copy_from_ry,
                    stride,
                    row_bytes,
                    first_word_le,
                    first_pair_le,
                    &mut state,
                    still_solid,
                    still_opaque,
                )
            };
        }
        if copy_from_ry < th {
            // SAFETY: Caller validated `src_base` bounds and exclusive
            // `shadow_base` write access for rows `copy_from_ry..th`.
            (still_solid, still_opaque) = unsafe {
                absorb_rows_phased::<HAS_ALPHA, true>(
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                    th - copy_from_ry,
                    stride,
                    row_bytes,
                    first_word_le,
                    first_pair_le,
                    &mut state,
                    still_solid,
                    still_opaque,
                )
            };
        }
        TileHashResult {
            hash: state.finalize(16u64 + (row_bytes as u64) * (th as u64)),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque: still_opaque,
            },
        }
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

    #[inline]
    pub(super) fn init_band_state(key: &TileHashKey, cw: usize, ch: usize) -> [[u8; 32]; 8] {
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);
        let mut out = [[0u8; 32]; 8];
        out[0] = bytemuck::cast([state.v0, state.v1, state.v2, state.v3]);
        out
    }

    #[inline(always)]
    fn load_hasher_state(h: &RowTileHasher) -> Sip128State {
        let [v0, v1, v2, v3]: [u64; 4] = bytemuck::cast(h.state[0]);
        Sip128State {
            v0,
            v1,
            v2,
            v3,
            carry_word: h.carry_word,
            has_carry: h.has_carry,
        }
    }

    #[inline(always)]
    fn store_hasher_state(h: &mut RowTileHasher, s: Sip128State) {
        h.state[0] = bytemuck::cast([s.v0, s.v1, s.v2, s.v3]);
        h.carry_word = s.carry_word;
        h.has_carry = s.has_carry;
    }

    /// # Safety
    /// Caller must ensure `absorbed_rows > 0`, `cw > 0`, and `shadow_base` is initialized and readable for rows `y0..y0 + absorbed_rows` at byte offset `x_bytes..x_bytes + cw * 4` with `stride`.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn start_row_hasher_from_shadow<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        shadow_base: *const u8,
        stride: usize,
        x_bytes: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        absorbed_rows: usize,
    ) -> RowTileHasher {
        let row_bytes = cw * 4;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let (sh_ptr, first_raw, probe_raw) = unsafe {
            let sh_ptr = shadow_base.add(y0 * stride + x_bytes);
            let first_raw = u32::from_ne_bytes(sh_ptr.cast::<[u8; 4]>().read());
            let probe_ry = absorbed_rows - 1;
            let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
            let probe_raw = u32::from_ne_bytes(
                sh_ptr
                    .add(probe_ry * stride + probe_rx * 4)
                    .cast::<[u8; 4]>()
                    .read(),
            );
            (sh_ptr, first_raw, probe_raw)
        };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_word = if HAS_ALPHA {
            probe_raw
        } else {
            probe_raw | XRGB_ALPHA_MASK_U32
        };
        let maybe_solid = first_word == probe_word;
        let maybe_opaque =
            !HAS_ALPHA || ((first_word & probe_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32);
        let first_word_le = u32::from_le_bytes(first_word.to_ne_bytes());
        let first_pair_le = dup_u32_to_u64(first_word_le);

        // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
        let (still_solid, still_opaque) = unsafe {
            absorb_rows_phased::<HAS_ALPHA, false>(
                sh_ptr,
                ptr::null_mut(),
                absorbed_rows,
                stride,
                row_bytes,
                first_word_le,
                first_pair_le,
                &mut state,
                maybe_solid,
                maybe_opaque,
            )
        };

        let mut out = RowTileHasher {
            state: [[0; 32]; 8],
            first_word,
            w: cw as u16,
            h: ch as u16,
            carry_word: 0,
            has_carry: false,
            still_solid,
            still_opaque,
        };
        store_hasher_state(&mut out, state);
        out
    }

    /// # Safety
    /// Caller must ensure `src_row` is readable for `usize::from(h.width()) * 4` bytes, and when `COPY` is `true`, `dst_row` is exclusively writable and disjoint from `src_row` over the same length.
    #[inline(always)]
    unsafe fn absorb_one_hasher_row<const HAS_ALPHA: bool, const COPY: bool>(
        h: &mut RowTileHasher,
        src_row: *const u8,
        dst_row: *mut u8,
    ) {
        let row_bytes = usize::from(h.width()) * 4;
        let mut state = load_hasher_state(h);
        if !h.still_solid {
            let mut dummy_diff = 0u64;
            if HAS_ALPHA && h.still_opaque {
                let mut alpha_and = u64::MAX;
                // SAFETY: Caller guarantees row bounds.
                unsafe {
                    absorb_row::<true, COPY, false, true>(
                        src_row,
                        dst_row,
                        row_bytes,
                        0,
                        0,
                        &mut state,
                        &mut dummy_diff,
                        &mut alpha_and,
                    );
                }
                h.still_opaque = (alpha_and & XRGB_ALPHA_MASK_LE_U64) == XRGB_ALPHA_MASK_LE_U64;
            } else {
                let mut dummy_alpha = u64::MAX;
                // SAFETY: Caller guarantees row bounds.
                unsafe {
                    absorb_row::<HAS_ALPHA, COPY, false, false>(
                        src_row,
                        dst_row,
                        row_bytes,
                        0,
                        0,
                        &mut state,
                        &mut dummy_diff,
                        &mut dummy_alpha,
                    );
                }
            }
        } else {
            let first_word_le = u32::from_le_bytes(h.first_word.to_ne_bytes());
            let first_pair_le = dup_u32_to_u64(first_word_le);
            let mut diff_acc = 0u64;
            let mut alpha_and = u64::MAX;
            // SAFETY: Caller guarantees row bounds.
            unsafe {
                absorb_row::<HAS_ALPHA, COPY, true, HAS_ALPHA>(
                    src_row,
                    dst_row,
                    row_bytes,
                    first_word_le,
                    first_pair_le,
                    &mut state,
                    &mut diff_acc,
                    &mut alpha_and,
                );
            }
            if diff_acc != 0 {
                h.still_solid = false;
                if HAS_ALPHA && h.still_opaque {
                    h.still_opaque = (alpha_and & XRGB_ALPHA_MASK_LE_U64) == XRGB_ALPHA_MASK_LE_U64;
                }
            }
        }
        store_hasher_state(h, state);
    }

    /// # Safety
    /// Caller must ensure `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for row `y` across `width * 4` bytes (and rows `y0..=y` in `shadow_base` for `Start*` actions), and every `hashers[i]` slot whose `actions[i]` is `AbsorbShadow*` or `CopyAndAbsorb` is already initialized.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn process_band_row<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y0: usize,
        ch: usize,
        y: usize,
        actions: &mut [BandRowAction],
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base` and `shadow_base`.
        let (src_row_base, sh_row_base) =
            unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `sh_row_base + x_bytes` is readable for `cw * 4` bytes.
                    unsafe {
                        absorb_one_hasher_row::<HAS_ALPHA, false>(
                            h,
                            sh_row_base.add(x_bytes).cast_const(),
                            ptr::null_mut(),
                        );
                    }
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: Active action guarantees `slot_h` was initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `src_row_base + x_bytes` readable and `sh_row_base + x_bytes`
                    // writable for `cw * 4` bytes.
                    unsafe {
                        absorb_one_hasher_row::<HAS_ALPHA, true>(
                            h,
                            src_row_base.add(x_bytes),
                            sh_row_base.add(x_bytes),
                        );
                    }
                },
                BandRowAction::StartAbsorb | BandRowAction::StartFull => {
                    let next = if *act == BandRowAction::StartFull {
                        BandRowAction::CopyAndAbsorb
                    } else {
                        BandRowAction::AbsorbShadow
                    };
                    // SAFETY: Rows `[y0..y0 + absorbed_rows)` are finalized in `shadow_base`.
                    let h = unsafe {
                        start_row_hasher_from_shadow::<HAS_ALPHA>(
                            key,
                            shadow_base.cast_const(),
                            stride,
                            x_bytes,
                            y0,
                            cw,
                            ch,
                            absorbed_rows,
                        )
                    };
                    slot_h.write(h);
                    *act = next;
                },
            }
            x += cw;
        }
    }

    /// # Safety
    /// Caller must ensure `src_base` is readable and `shadow_base` is exclusively writable (disjoint from `src_base`) for rows `y_start..y_end` across `width * 4` bytes at `stride`, and every slot in `hashers` is initialized.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool>(
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base` and `shadow_base`.
            let (src_row_base, sh_row_base) =
                unsafe { (src_base.add(row_off), shadow_base.add(row_off)) };
            let mut x = 0usize;
            for slot_h in hashers.iter_mut() {
                let cw = (width - x).min(SUBTILE_W);
                let x_bytes = x * 4;
                // SAFETY: Caller guarantees every slot in `hashers` is initialized.
                let h = unsafe { slot_h.assume_init_mut() };
                // SAFETY: `src_row_base` readable and `sh_row_base` writable for `cw * 4` bytes.
                unsafe {
                    absorb_one_hasher_row::<HAS_ALPHA, true>(
                        h,
                        src_row_base.add(x_bytes),
                        sh_row_base.add(x_bytes),
                    );
                }
                x += cw;
            }
        }
    }

    /// # Safety
    /// Caller must ensure every slot in `hashers` whose corresponding `actions` entry is not `Skip` is initialized and the caller has exclusive write ownership of `scans` slots `slot_base..slot_base + actions.len()`.
    #[inline(never)]
    pub(super) unsafe fn finish_band_hashers(
        actions: &[BandRowAction],
        hashers: &[MaybeUninit<RowTileHasher>],
        slot_base: usize,
        scans: &SlotScans,
    ) {
        for (qx, (&act, slot_h)) in actions.iter().zip(hashers.iter()).enumerate() {
            if act == BandRowAction::Skip {
                continue;
            }
            // SAFETY: Every non-`Skip` slot was initialized by caller.
            let h = unsafe { slot_h.assume_init_ref() };
            let state = load_hasher_state(h);
            let data_bytes = 16u64 + (u64::from(h.w) * 4) * u64::from(h.h);
            let res = TileHashResult {
                hash: state.finalize(data_bytes),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: Caller guarantees exclusive ownership of `slot_base + qx`.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }
    /// # Safety
    /// Caller must uphold [`super::hash_rect_only_from_shadow`] bounds invariants.
    #[inline(never)]
    pub(super) unsafe fn hash_rect_only_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut state = Sip128State::new(key);
        state.absorb_u64(meta_lo);
        state.absorb_u64(meta_hi);
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return state.finalize(16);
        }
        let mut dummy_diff = 0u64;
        let mut dummy_alpha = u64::MAX;
        // SAFETY: Caller guarantees `(rect.y + ry, rect.x * 4 .. rect.x * 4 + row_bytes)` is readable.
        let mut row_ptr = unsafe { base.add(rect.y as usize * stride + rect.x as usize * 4) };
        for _ in 0..th {
            // SAFETY: `row_ptr` is readable for `row_bytes` bytes.
            unsafe {
                absorb_row::<HAS_ALPHA, false, false, false>(
                    row_ptr,
                    ptr::null_mut(),
                    row_bytes,
                    0,
                    0,
                    &mut state,
                    &mut dummy_diff,
                    &mut dummy_alpha,
                );
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        state.finalize(16u64 + (row_bytes as u64) * (th as u64))
    }
}

/// Computes the keyed 128-bit digest and in-register pixel scan metadata of
/// `rect` inside `shadow_base` (row stride `stride` bytes), normalizing byte 3
/// (`X`) to `0xFF` in-register when `!HAS_ALPHA` so arbitrary `Xrgb8888`
/// padding never causes false misses.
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
) -> TileHashResult {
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
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; caller upholds bounds invariants.
        return unsafe { aarch64_aes::hash_rect_raw::<HAS_ALPHA>(key, shadow_base, stride, rect) };
    }
    // SAFETY: Caller upholds bounds invariants.
    unsafe { portable::hash_rect_raw::<HAS_ALPHA>(key, shadow_base, stride, rect) }
}

/// Computes only the keyed 128-bit digest of `rect` inside `shadow_base` (no
/// solid/opaque tracking or 3-point probing).
///
/// # Safety
/// If `rect.w > 0 && rect.h > 0`, `shadow_base` must be readable via raw loads
/// across rows `rect.y..rect.y + rect.h` up to byte offset
/// `(rect.y + rect.h - 1) * stride + (rect.x + rect.w) * 4` without `usize`
/// overflow, with `(rect.x + rect.w) * 4 <= stride` and no concurrent mutable
/// writes to `rect`'s pixels.
#[inline]
pub(crate) unsafe fn hash_rect_only_from_shadow<const HAS_ALPHA: bool>(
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
                x86_vaes256::hash_rect_only_raw::<HAS_ALPHA>(key, shadow_base, stride, rect)
            };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified `aes`; caller upholds bounds invariants.
            return unsafe {
                x86_aes::hash_rect_only_raw::<HAS_ALPHA>(key, shadow_base, stride, rect)
            };
        },
        _ => {},
    }
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; caller upholds bounds invariants.
        return unsafe {
            aarch64_aes::hash_rect_only_raw::<HAS_ALPHA>(key, shadow_base, stride, rect)
        };
    }
    // SAFETY: Caller upholds bounds invariants.
    unsafe { portable::hash_rect_only_raw::<HAS_ALPHA>(key, shadow_base, stride, rect) }
}

/// Computes only the keyed 128-bit digest of `rect` read through
/// [`BufferPointer`] via raw loads (no solid/opaque tracking or 3-point probe).
#[inline]
pub(crate) fn hash_rect_only_from_ptr<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src: BufferPointer<u8>,
    stride: usize,
    rect: TileRect,
) -> TileHash {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let row_bytes = tw.checked_mul(4).expect("tile rect row_bytes overflow.");
    if th > 0 && row_bytes > 0 {
        let x_bytes = x0.checked_mul(4).expect("tile rect x_bytes overflow.");
        let x_end_bytes = x_bytes
            .checked_add(row_bytes)
            .expect("tile rect x_end overflow.");
        assert!(x_end_bytes <= stride, "tile rect exceeds stride.");
        let last_end = y0
            .checked_add(th - 1)
            .and_then(|r| r.checked_mul(stride))
            .and_then(|base| base.checked_add(x_end_bytes))
            .expect("tile rect byte offset overflow.");
        assert!(last_end <= src.len());
    }
    // SAFETY: `src` bounds validated above for `rect` at byte stride `stride`
    // without `usize` overflow; raw loads never form `&[u8]` over shared memory.
    unsafe { hash_rect_only_from_shadow::<HAS_ALPHA>(key, src.ptr(), stride, rect) }
}

/// Copies `rect` from `src` (`wl_shm` via [`BufferPointer`]) into `shadow_base`
/// for rows `[copy_from_ry..rect.h)` in a single load pass (reading initialized
/// `shadow_base` rows for `[0..copy_from_ry)`) and returns its keyed 128-bit
/// digest plus in-register [`RectScanMeta`] directly from registers without any
/// intermediate buffer.
///
/// Stores exact raw bytes from `src` into `shadow_base`, while masking byte 3
/// (`X`) to `0xFF` in-register for the digest and scan metadata when
/// `!HAS_ALPHA`.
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
) -> TileHashResult {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let row_bytes = tw.checked_mul(4).expect("tile rect row_bytes overflow.");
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
            .expect("tile rect x_end overflow.");
        assert!(x_end <= stride, "tile rect exceeds stride.");
        let last_end = y0
            .checked_add(th - 1)
            .and_then(|r| r.checked_mul(stride))
            .and_then(|base| base.checked_add(x_end))
            .expect("tile rect src offset overflow.");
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
    #[cfg(target_arch = "aarch64")]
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

/// Computes the keyed 128-bit digest and in-register pixel scan metadata of
/// `rect` read through [`BufferPointer`] via raw loads (never creating `&[u8]`
/// over shared memory).
#[inline]
pub fn hash_rect_from_ptr<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
) -> TileHashResult {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let stride = stride_px.checked_mul(4).expect("stride byte overflow.");
    if th > 0 && tw > 0 {
        let x_end_px = x0.checked_add(tw).expect("tile rect x_end overflow.");
        assert!(x_end_px <= stride_px, "tile rect exceeds stride.");
        let last_end = y0
            .checked_add(th - 1)
            .and_then(|r| r.checked_mul(stride_px))
            .and_then(|base| base.checked_add(x_end_px))
            .expect("tile rect pixel offset overflow.");
        assert!(last_end <= aos.len());
    }
    // SAFETY: `aos` bounds validated above for `rect` at byte stride `stride`
    // without `usize` overflow; raw loads never form `&[u8]` over shared memory.
    unsafe { hash_rect_from_shadow::<HAS_ALPHA>(key, aos.ptr().cast::<u8>(), stride, rect) }
}

/// Updates all active [`RowTileHasher`] slots across one row `y` of a
/// `RowBand2D` (`[y0..y0 + ch)`), initializing newly triggered hashers from
/// L2-hot `shadow` rows `[y0..=y]`, absorbing `!bbox.full` active quadrants
/// from L1d-hot `shadow`, and copying+absorbing `bbox.full` quadrants from
/// `src` to `shadow` in one pass.
///
/// # Safety
/// Caller must ensure:
/// - `y0 <= y < y0 + ch` and `ch <= u16::MAX as usize`.
/// - Every active (non-`Skip`, non-`Start*`) slot `qx` in `hashers` is already
///   initialized with `h.width() as usize == cw` (where `cw = (width - qx *
///   SUBTILE_W).min(SUBTILE_W)`).
/// - `shadow_base` is exclusively writable for rows `[y0..y0 + ch)` across
///   `width * 4 <= stride` bytes, disjoint from `src`, with rows `[y0..=y]`
///   initialized for every `Start*`/`AbsorbShadow*` quadrant.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn process_band_row<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src: BufferPointer<u8>,
    shadow_base: *mut u8,
    stride: usize,
    width: usize,
    y0: usize,
    ch: usize,
    y: usize,
    actions: &mut [BandRowAction],
    hashers: &mut [MaybeUninit<RowTileHasher>],
) {
    let n_qx = width.div_ceil(SUBTILE_W);
    assert_eq!(actions.len(), n_qx);
    assert_eq!(hashers.len(), n_qx);
    if width == 0 {
        return;
    }
    assert!(ch <= u16::MAX as usize);
    assert!(y >= y0 && (y - y0) < ch);
    let row_bytes = width.checked_mul(4).expect("band row_bytes overflow.");
    assert!(row_bytes <= stride, "band width exceeds stride.");
    let row_end = y
        .checked_mul(stride)
        .and_then(|off| off.checked_add(row_bytes))
        .expect("band src offset overflow.");
    assert!(row_end <= src.len());

    #[cfg(target_arch = "x86_64")]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES256 => {
            // SAFETY: `TIER_VAES256` verified `vaes + avx2 + aes`; `src` bounds checked above.
            unsafe {
                x86_vaes256::process_band_row::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    width,
                    y0,
                    ch,
                    y,
                    actions,
                    hashers,
                );
            }
            return;
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified `aes`; `src` bounds checked above.
            unsafe {
                x86_aes::process_band_row::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    width,
                    y0,
                    ch,
                    y,
                    actions,
                    hashers,
                );
            }
            return;
        },
        _ => {},
    }
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; `src` bounds checked above.
        unsafe {
            aarch64_aes::process_band_row::<HAS_ALPHA>(
                key,
                src.ptr(),
                shadow_base,
                stride,
                width,
                y0,
                ch,
                y,
                actions,
                hashers,
            );
        }
        return;
    }
    // SAFETY: `src` bounds checked above; caller upholds `shadow_base` invariants.
    unsafe {
        portable::process_band_row::<HAS_ALPHA>(
            key,
            src.ptr(),
            shadow_base,
            stride,
            width,
            y0,
            ch,
            y,
            actions,
            hashers,
        );
    }
}

/// Streams remaining rows `[y_start, y_end)` of a fully-escalated `RowBand2D`
/// linearly row-major, copying `src -> shadow` (optionally using non-temporal
/// streaming stores + `_mm_sfence()` on `x86_64` when `NT_STORE == true`) and
/// absorbing every quadrant hasher in-register in one contiguous pass.
///
/// # Safety
/// Every entry `qx` in `hashers` must already be initialized with
/// `h.width() as usize == (width - qx * SUBTILE_W).min(SUBTILE_W)`, and
/// `shadow_base` must be exclusively writable for `[y_start, y_end)` across
/// `width * 4 <= stride` bytes, disjoint from `src`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool, const NT_STORE: bool>(
    src: BufferPointer<u8>,
    shadow_base: *mut u8,
    stride: usize,
    width: usize,
    y_start: usize,
    y_end: usize,
    hashers: &mut [MaybeUninit<RowTileHasher>],
) {
    assert_eq!(hashers.len(), width.div_ceil(SUBTILE_W));
    if y_start >= y_end || width == 0 {
        return;
    }
    let row_bytes = width.checked_mul(4).expect("band row_bytes overflow.");
    assert!(row_bytes <= stride, "band width exceeds stride.");
    let last_end = (y_end - 1)
        .checked_mul(stride)
        .and_then(|off| off.checked_add(row_bytes))
        .expect("band src offset overflow.");
    assert!(last_end <= src.len());

    #[cfg(target_arch = "x86_64")]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES256 => {
            // SAFETY: `TIER_VAES256` verified `vaes + avx2 + aes`; `src` bounds checked above.
            unsafe {
                x86_vaes256::copy_and_absorb_band_rows::<HAS_ALPHA, NT_STORE>(
                    src.ptr(),
                    shadow_base,
                    stride,
                    width,
                    y_start,
                    y_end,
                    hashers,
                );
            }
            return;
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified `aes`; `src` bounds checked above.
            unsafe {
                x86_aes::copy_and_absorb_band_rows::<HAS_ALPHA, NT_STORE>(
                    src.ptr(),
                    shadow_base,
                    stride,
                    width,
                    y_start,
                    y_end,
                    hashers,
                );
            }
            return;
        },
        _ => {},
    }
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; `src` bounds checked above.
        unsafe {
            aarch64_aes::copy_and_absorb_band_rows::<HAS_ALPHA>(
                src.ptr(),
                shadow_base,
                stride,
                width,
                y_start,
                y_end,
                hashers,
            );
        }
        return;
    }
    // SAFETY: `src` bounds checked above; caller upholds `shadow_base` invariants.
    unsafe {
        portable::copy_and_absorb_band_rows::<HAS_ALPHA>(
            src.ptr(),
            shadow_base,
            stride,
            width,
            y_start,
            y_end,
            hashers,
        );
    }
}

/// Finalizes every active quadrant hasher in `hashers` directly from registers
/// and writes its [`TileHashResult`] into `scans[slot_base + qx]`.
///
/// # Safety
/// Every non-[`BandRowAction::Skip`] slot in `hashers` must be initialized,
/// and `slot_base..slot_base + actions.len()` in `scans` must be exclusively
/// owned by this worker.
#[inline]
pub(crate) unsafe fn finish_band_hashers(
    actions: &[BandRowAction],
    hashers: &[MaybeUninit<RowTileHasher>],
    slot_base: usize,
    scans: &SlotScans,
) {
    assert_eq!(actions.len(), hashers.len());
    #[cfg(target_arch = "x86_64")]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES256 => {
            // SAFETY: `TIER_VAES256` verified `vaes + avx2 + aes`; caller upholds slot invariants.
            unsafe { x86_vaes256::finish_band_hashers(actions, hashers, slot_base, scans) };
            return;
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified `aes`; caller upholds slot invariants.
            unsafe { x86_aes::finish_band_hashers(actions, hashers, slot_base, scans) };
            return;
        },
        _ => {},
    }
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; caller upholds slot invariants.
        unsafe { aarch64_aes::finish_band_hashers(actions, hashers, slot_base, scans) };
        return;
    }
    // SAFETY: Caller upholds slot invariants.
    unsafe { portable::finish_band_hashers(actions, hashers, slot_base, scans) };
}

/// Initializes one fresh [`RowTileHasher`] per quadrant column in `qx_hashers`
/// for a full `[y0, y1)` band overwrite, reading each quadrant's first pixel
/// from `src_row0` and copying `full_state` into full-width quadrants and
/// `last_state` into the trailing quadrant.
#[inline]
fn init_full_band_hashers<const HAS_ALPHA: bool>(
    src_row0: BufferPointer<u8>,
    width: usize,
    ch: usize,
    full_state: &[[u8; 32]; 8],
    last_state: &[[u8; 32]; 8],
    qx_hashers: &mut [MaybeUninit<RowTileHasher>],
) {
    assert!(width > 0 && ch > 0);
    assert_eq!(qx_hashers.len(), width.div_ceil(SUBTILE_W));
    assert!(width.checked_mul(4).is_some_and(|b| b <= src_row0.len()));
    let last_qx = qx_hashers.len() - 1;
    let mut x = 0usize;
    for (qx, slot_h) in qx_hashers.iter_mut().enumerate() {
        let cw = (width - x).min(SUBTILE_W);
        let mut px = [0u8; 4];
        src_row0
            .split_at(x * 4)
            .1
            .split_at(4)
            .0
            .copy_to_nonoverlapping(&mut px);
        let first_raw = u32::from_ne_bytes(px);
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let state = if qx == last_qx {
            *last_state
        } else {
            *full_state
        };
        // CRITICAL: `still_opaque` must reflect `first_word` upfront because
        // the per-row absorb helpers only update `still_opaque` when
        // `still_solid` transitions `true -> false`; a solid translucent
        // quadrant relies on `still_opaque` starting `false`.
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        slot_h.write(RowTileHasher {
            state,
            first_word,
            w: cw as u16,
            h: ch as u16,
            carry_word: 0,
            has_carry: false,
            still_solid: true,
            still_opaque,
        });
        x += cw;
    }
}

/// Static action slice (`32 B`, covering widths up to `32 * 128 = 4096 px`) so
/// 4K full-band overwrites never allocate an action vector.
const FULL_BAND_ACTIONS: [BandRowAction; 32] = [BandRowAction::CopyAndAbsorb; 32];

#[inline]
fn active_band_init_states(
    key: &TileHashKey,
    full_cw: usize,
    last_cw: usize,
    ch: usize,
) -> ([[u8; 32]; 8], [[u8; 32]; 8]) {
    #[cfg(target_arch = "x86_64")]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES256 => {
            // SAFETY: `TIER_VAES256` verified `vaes + avx2 + aes`.
            let full = unsafe { x86_vaes256::init_band_state(key, full_cw, ch) };
            let last = if last_cw == full_cw {
                full
            } else {
                // SAFETY: `TIER_VAES256` verified `vaes + avx2 + aes`.
                unsafe { x86_vaes256::init_band_state(key, last_cw, ch) }
            };
            return (full, last);
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified `aes`.
            let full = unsafe { x86_aes::init_band_state(key, full_cw, ch) };
            let last = if last_cw == full_cw {
                full
            } else {
                // SAFETY: `TIER_AES` verified `aes`.
                unsafe { x86_aes::init_band_state(key, last_cw, ch) }
            };
            return (full, last);
        },
        _ => {},
    }
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES.
        let full = unsafe { aarch64_aes::init_band_state(key, full_cw, ch) };
        let last = if last_cw == full_cw {
            full
        } else {
            // SAFETY: `has_hw_aes()` verified ARMv8 AES.
            unsafe { aarch64_aes::init_band_state(key, last_cw, ch) }
        };
        return (full, last);
    }
    let full = portable::init_band_state(key, full_cw, ch);
    let last = if last_cw == full_cw {
        full
    } else {
        portable::init_band_state(key, last_cw, ch)
    };
    (full, last)
}

/// Streams an entire `RowBand2D` (`[y0, y1)`) linearly row-major from `src`
/// into `shadow_base` with zero old-shadow reads (using non-temporal streaming
/// stores + `_mm_sfence()` on x86_64) while computing every quadrant's keyed
/// 128-bit digest and [`RectScanMeta`] in-register into `scans[slot_base + qx]`.
///
/// # Safety
/// `shadow_base` must be exclusively writable for rows `[y0, y1)` across
/// `width * 4 <= stride` bytes, disjoint from `src`, and
/// `slot_base..slot_base + width.div_ceil(SUBTILE_W)` in `scans` must be
/// exclusively owned by this worker.
///
/// On return, all `[y0, y1)` rows in `shadow_base` are globally visible and
/// `scans[slot_base..slot_base + width.div_ceil(SUBTILE_W)]` are populated.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn overwrite_and_hash_band_row_major<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src: BufferPointer<u8>,
    shadow_base: *mut u8,
    stride: usize,
    width: usize,
    y0: usize,
    y1: usize,
    slot_base: usize,
    scans: &SlotScans,
    band_scratch: &mut BandHasherScratch,
) {
    if y0 >= y1 || width == 0 {
        return;
    }
    let row_bytes = width.checked_mul(4).expect("band row_bytes overflow.");
    assert!(row_bytes <= stride, "band width exceeds stride.");
    let last_end = (y1 - 1)
        .checked_mul(stride)
        .and_then(|off| off.checked_add(row_bytes))
        .expect("band src offset overflow.");
    assert!(last_end <= src.len());

    let ch = y1 - y0;
    let n_qx = width.div_ceil(SUBTILE_W);
    let qx_hashers = band_scratch.ensure_hashers(n_qx);

    {
        let full_cw = width.min(SUBTILE_W);
        let last_cw = width - (n_qx - 1) * SUBTILE_W;
        let (full_state, last_state) = active_band_init_states(key, full_cw, last_cw, ch);
        init_full_band_hashers::<HAS_ALPHA>(
            src.split_at(y0 * stride).1,
            width,
            ch,
            &full_state,
            &last_state,
            qx_hashers,
        );
    }
    // SAFETY: Every slot in `qx_hashers` was initialized above for the active
    // backend; caller upholds `shadow_base` exclusivity and disjointness.
    unsafe {
        copy_and_absorb_band_rows::<HAS_ALPHA, true>(
            src,
            shadow_base,
            stride,
            width,
            y0,
            y1,
            qx_hashers,
        );
    }

    let heap_actions;
    let actions: &[BandRowAction] = if n_qx <= FULL_BAND_ACTIONS.len() {
        &FULL_BAND_ACTIONS[..n_qx]
    } else {
        heap_actions = vec![BandRowAction::CopyAndAbsorb; n_qx];
        &heap_actions
    };
    // SAFETY: Every slot in `qx_hashers` was initialized and absorbed above;
    // `slot_base..slot_base + n_qx` in `scans` is exclusively owned.
    unsafe { finish_band_hashers(actions, qx_hashers, slot_base, scans) };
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
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified CPU ARMv8 AES support.
        return unsafe { aarch64_aes::combine_quad_hashes(key, w, h, quad_hashes) };
    }
    portable::combine_quad_hashes(key, w, h, quad_hashes)
}

#[cfg(kani)]
#[path = "tile_hash_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "tile_hash_tests.rs"]
mod tests;

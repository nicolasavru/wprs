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

//! Keyed 128-bit fused SIMD tile hasher for [`crate::filtering::ServerTileCache`].
//!
//! Replaces intermediate-buffer hashing with an in-register, row-oriented 4-lane
//! absorption primitive so `copy_and_hash_rect_to_shadow` reads each `wl_shm`
//! pixel once, stores raw bytes directly into (potentially uninitialized) shadow
//! memory, optionally masks `Xrgb8888` byte 3 to `0xFF` in-register, and folds
//! pixels directly into four 128-bit state lanes without touching any scratch
//! buffer.
//!
//! Backends (digests are strictly server-local to one [`TileHashKey`] and never
//! cross the wire):
//! - `x86_64` 512-bit VAES (`avx512f + avx512bw + avx512vl + vaes + aes`): maps
//!   the 4 × 128-bit state lanes 1:1 onto a single `__m512i` register using
//!   `_mm512_aesenc_epi128(_mm512_xor_si512(state, msg), rk)` (`vaesenc zmm`),
//!   producing bit-identical digests and [`RectScanMeta`] to `x86_aes`.
//! - `x86_64` AES-NI (`is_x86_feature_detected!("aes")`, `#[target_feature(enable = "aes")]`):
//!   4-lane `_mm_aesenc_si128(_mm_xor_si128(s_i, m_i), round_key)` with a
//!   multi-round key-separated AES finalizer.
//! - `aarch64` ARMv8 AES (`is_aarch64_feature_detected!("aes")`,
//!   `#[target_feature(enable = "aes")]`): mathematically identical 4-lane
//!   `veorq_u8(vaesmcq_u8(vaeseq_u8(s_i, m_i)), round_key)`.
//! - Portable 128-bit keyed fallback (non-AES CPUs and Miri): 4-lane 64-bit
//!   state (256-bit internal state) with widened `u128` multiply-xor-fold
//!   absorption and 4-round cross-coupled 128-bit finalization.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::mem::MaybeUninit;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::tile_cache::SlotScans;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::TileRect;
use crate::vec4u8::Vec4u8;

/// 128-bit keyed digest of canonical tile pixels or combined quadrant digests.
pub(crate) type TileHash = [u8; 16];

/// Pixel uniformity and opacity metadata computed in-register during Phase-A
/// scanning with zero extra memory passes.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct RectScanMeta {
    /// `Some([b, g, r, a])` iff the rectangle is non-empty and every pixel
    /// equals this exact canonical pixel (with byte 3 normalized to `0xFF` for
    /// `Xrgb8888`).
    pub(crate) solid_px: Option<[u8; 4]>,
    /// `true` iff every pixel in the rectangle has alpha byte `0xFF` (always
    /// `true` for `Xrgb8888` and for empty rectangles).
    pub(crate) all_opaque: bool,
}

impl RectScanMeta {
    /// Conservative metadata when exact pixel properties were not scanned for
    /// a rectangle (e.g. unhashed tiny cropped patches or direct no-shadow
    /// full frames).
    pub(crate) const UNKNOWN: Self = Self {
        solid_px: None,
        all_opaque: false,
    };

    /// Exact metadata for an empty rectangle (`w == 0 || h == 0`).
    pub(crate) const EMPTY: Self = Self {
        solid_px: None,
        all_opaque: true,
    };

    /// Combines `1..=4` child quadrant metadata entries into the exact
    /// metadata for their parent rectangle in O(1).
    #[inline]
    pub(crate) fn combine(quads: &[Self]) -> Self {
        debug_assert!(!quads.is_empty());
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
pub(crate) struct TileHashResult {
    pub(crate) hash: TileHash,
    pub(crate) meta: RectScanMeta,
}

impl TileHashResult {
    pub(crate) const EMPTY: Self = Self {
        hash: [0u8; 16],
        meta: RectScanMeta::UNKNOWN,
    };
}

/// Incremental row-oriented 128-bit keyed tile hasher state (`80 B`, 16-byte
/// aligned so `30` quadrants across a 4K band fit in `< 2.4 KiB` of L1d).
///
/// Produces bit-identical [`TileHashResult`] to [`hash_rect_from_shadow`] and
/// [`copy_and_hash_rect_to_shadow`] across all backends (`x86_vaes`, `x86_aes`,
/// `aarch64_aes`, `portable`) while keeping `RowBand2D` scanning strictly
/// linear row-major with zero vertical-stride re-reads.
#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub(crate) struct RowTileHasher {
    lanes: [[u64; 2]; 4],
    pub(crate) first_word: u32,
    pub(crate) w: u16,
    h: u16,
    pub(crate) still_solid: bool,
    pub(crate) still_opaque: bool,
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

const XRGB_ALPHA_MASK_U64: u64 = u64::from_ne_bytes([0, 0, 0, 0xFF, 0, 0, 0, 0xFF]);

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

/// Per-connection random secret key for the 128-bit fused tile hasher.
///
/// Keyed randomly per [`crate::filtering::ServerTileCache`] via
/// [`RandomState`] so untrusted pixels cannot construct offline collisions.
#[derive(Debug, Copy, Clone)]
pub(crate) struct TileHashKey {
    /// Four independent 128-bit lane IVs.
    iv: [[u64; 2]; 4],
    /// 128-bit secret round key mixed into every absorption step.
    pub(crate) round_key: [u64; 2],
    /// Six independent 128-bit secret keys for lane folding and finalization.
    final_keys: [[u64; 2]; 6],
}

#[inline]
fn random_block() -> [u64; 2] {
    let state = RandomState::new();
    [
        state.hash_one(0x243F_6A88_85A3_08D3u64),
        state.hash_one(0x1319_8A2E_0370_7344u64),
    ]
}

impl TileHashKey {
    /// Generates a fresh per-connection random key from [`RandomState`].
    pub(crate) fn new_random() -> Self {
        Self {
            iv: [
                random_block(),
                random_block(),
                random_block(),
                random_block(),
            ],
            round_key: random_block(),
            final_keys: [
                random_block(),
                random_block(),
                random_block(),
                random_block(),
                random_block(),
                random_block(),
            ],
        }
    }

    #[inline]
    pub(crate) fn fingerprint(&self) -> ([u64; 2], [u64; 2]) {
        (self.round_key, self.iv[0])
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
        let mut next_block = || [next_u64(), next_u64()];
        Self {
            iv: [next_block(), next_block(), next_block(), next_block()],
            round_key: next_block(),
            final_keys: [
                next_block(),
                next_block(),
                next_block(),
                next_block(),
                next_block(),
                next_block(),
            ],
        }
    }
}

#[inline(always)]
pub(crate) fn leaf_meta(w: u32, h: u32) -> (u64, u64) {
    ((u64::from(w) << 32) | u64::from(h), DOMAIN_LEAF)
}

#[inline(always)]
fn parent_meta(w: u32, h: u32, n_quads: usize) -> (u64, u64) {
    (
        (u64::from(w) << 32) | u64::from(h),
        DOMAIN_PARENT | ((n_quads as u64) << 8),
    )
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_detect {
    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vaes",
    )))]
    use std::sync::atomic::AtomicU8;
    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vaes",
    )))]
    use std::sync::atomic::Ordering;

    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vaes",
    )))]
    const TIER_PORTABLE: u8 = 1;
    pub(super) const TIER_AES: u8 = 2;
    pub(super) const TIER_VAES512: u8 = 3;

    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vaes",
    )))]
    static CACHED_TIER: AtomicU8 = AtomicU8::new(0);

    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "vaes",
    )))]
    #[cold]
    #[inline(never)]
    fn detect_uncached() -> u8 {
        let tier = if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("vaes")
            && std::arch::is_x86_feature_detected!("aes")
        {
            TIER_VAES512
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
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "vaes",
        ))]
        {
            TIER_VAES512
        }
        #[cfg(not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "vaes",
        )))]
        {
            let t = CACHED_TIER.load(Ordering::Relaxed);
            if t != 0 { t } else { detect_uncached() }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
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

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
pub(crate) fn has_hw_vaes() -> bool {
    x86_detect::detect_tier() == x86_detect::TIER_VAES512
}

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

#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
#[inline(always)]
pub(crate) fn has_hw_aes() -> bool {
    false
}

/// Stack capacity for per-band quadrant hashers (`32 * 128 = 4096 px` 4K width)
/// before spilling to a heap `Vec`, keeping stack frames under 4 KiB (no
/// `probestack`).
const BAND_STACK_QX_CAP: usize = 32;

const FULL_BAND_ACTIONS: [BandRowAction; BAND_STACK_QX_CAP] =
    [BandRowAction::CopyAndAbsorb; BAND_STACK_QX_CAP];

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) mod x86_aes {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::_mm_aesenc_si128;
    use std::arch::x86_64::_mm_and_si128;
    use std::arch::x86_64::_mm_cmpeq_epi8;
    use std::arch::x86_64::_mm_cvtsi32_si128;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_movemask_epi8;
    use std::arch::x86_64::_mm_or_si128;
    use std::arch::x86_64::_mm_set_epi32;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_set1_epi8;
    use std::arch::x86_64::_mm_set1_epi32;
    use std::arch::x86_64::_mm_setzero_si128;
    use std::arch::x86_64::_mm_sfence;
    use std::arch::x86_64::_mm_storeu_si128;
    #[cfg(not(target_feature = "avx"))]
    use std::arch::x86_64::_mm_stream_si128;
    use std::arch::x86_64::_mm_xor_si128;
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
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use super::probe_three_pixels;
    use crate::serialization::framing::TileRect;

    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn load_key_block(block: &[u64; 2]) -> __m128i {
        // SAFETY: `[u64; 2]` is 16 readable initialized bytes.
        unsafe { _mm_loadu_si128(block.as_ptr().cast::<__m128i>()) }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn init_lanes(
        key: &TileHashKey,
        meta_lo: u64,
        meta_hi: u64,
    ) -> ([__m128i; 4], __m128i) {
        let meta = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
        let lanes = [
            _mm_xor_si128(load_key_block(&key.iv[0]), meta),
            _mm_xor_si128(load_key_block(&key.iv[1]), meta),
            _mm_xor_si128(load_key_block(&key.iv[2]), meta),
            _mm_xor_si128(load_key_block(&key.iv[3]), meta),
        ];
        (lanes, meta)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn finalize(key: &TileHashKey, lanes: [__m128i; 4], meta: __m128i) -> TileHash {
        let fk0 = load_key_block(&key.final_keys[0]);
        let fk1 = load_key_block(&key.final_keys[1]);
        let fk2 = load_key_block(&key.final_keys[2]);
        let fk3 = load_key_block(&key.final_keys[3]);
        let fk4 = load_key_block(&key.final_keys[4]);
        let fk5 = load_key_block(&key.final_keys[5]);

        // Separate lanes with distinct keys before folding so equal lanes never
        // cancel symmetrically.
        let s0 = _mm_aesenc_si128(lanes[0], fk0);
        let s1 = _mm_aesenc_si128(lanes[1], fk1);
        let s2 = _mm_aesenc_si128(lanes[2], fk2);
        let s3 = _mm_aesenc_si128(lanes[3], fk3);

        let t0 = _mm_aesenc_si128(_mm_xor_si128(s0, s1), fk4);
        let t1 = _mm_aesenc_si128(_mm_xor_si128(s2, s3), fk5);

        let mut h = _mm_xor_si128(_mm_xor_si128(t0, t1), meta);
        h = _mm_aesenc_si128(h, fk0);
        h = _mm_aesenc_si128(h, fk1);
        h = _mm_aesenc_si128(h, fk2);
        h = _mm_aesenc_si128(h, fk3);
        h = _mm_aesenc_si128(h, fk4);
        h = _mm_aesenc_si128(h, fk5);

        let mut out = [0u8; 16];
        // SAFETY: `out` is 16 writable bytes.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), h) };
        out
    }

    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn alpha_lanes_all_opaque(aand0: __m128i, aand1: __m128i) -> bool {
        let combined = _mm_and_si128(aand0, aand1);
        (_mm_movemask_epi8(_mm_cmpeq_epi8(combined, _mm_set1_epi8(-1))) & 0x8888) == 0x8888
    }

    /// Absorbs one row (`full64 + rem` bytes, `rem < 64` and a multiple of 4)
    /// into `lanes`, optionally storing raw bytes into `dst_row` (`COPY`),
    /// using non-temporal streaming stores on 16-byte-aligned 64 B chunks
    /// (`NT_STORE`), tracking solid-color differences (`TRACK_SOLID`), and/or
    /// tracking alpha opacity (`TRACK_OPAQUE`). Keeps a single compact 64 B
    /// inner loop so LLVM chooses optimal unrolling per specialization and fits
    /// cleanly in L1i / µop cache.
    ///
    /// # Safety
    /// `src_row` must be readable for `full64 + rem` bytes. When `COPY` is
    /// `true`, `dst_row` must be writable for `full64 + rem` bytes and disjoint
    /// from `src_row`. When `COPY && NT_STORE` is `true`, the caller must
    /// execute `_mm_sfence()` before any other thread observes `dst_row`.
    #[inline]
    #[target_feature(enable = "aes")]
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
        rk: __m128i,
        alpha_mask: __m128i,
        first_word: u32,
        first_px: __m128i,
        lanes: &mut [__m128i; 4],
        dacc: &mut __m128i,
        aand0: &mut __m128i,
        aand1: &mut __m128i,
    ) {
        let mut s0 = lanes[0];
        let mut s1 = lanes[1];
        let mut s2 = lanes[2];
        let mut s3 = lanes[3];
        let mut cur_dacc = *dacc;
        let mut a0 = *aand0;
        let mut a1 = *aand1;

        let stream_aligned = COPY && NT_STORE && (dst_row as usize).is_multiple_of(16);
        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds;
            // when `stream_aligned` holds, `dst_row` is 16-byte aligned and
            // `off` is a multiple of 64, so each `_mm_stream_si128` target is
            // 16-byte aligned.
            let (r0, r1, r2, r3) = unsafe {
                let r0 = _mm_loadu_si128(src_row.add(off).cast::<__m128i>());
                let r1 = _mm_loadu_si128(src_row.add(off + 16).cast::<__m128i>());
                let r2 = _mm_loadu_si128(src_row.add(off + 32).cast::<__m128i>());
                let r3 = _mm_loadu_si128(src_row.add(off + 48).cast::<__m128i>());
                if COPY {
                    if stream_aligned {
                        #[cfg(target_feature = "avx")]
                        {
                            let d = dst_row.add(off);
                            // Emit VEX `vmovntdq` directly to avoid legacy SSE
                            // `movntdq` + wasted per-lane `lea`s on AVX targets.
                            std::arch::asm!(
                                "vmovntdq xmmword ptr [{d}], {r0}",
                                "vmovntdq xmmword ptr [{d} + 16], {r1}",
                                "vmovntdq xmmword ptr [{d} + 32], {r2}",
                                "vmovntdq xmmword ptr [{d} + 48], {r3}",
                                d = in(reg) d,
                                r0 = in(xmm_reg) r0,
                                r1 = in(xmm_reg) r1,
                                r2 = in(xmm_reg) r2,
                                r3 = in(xmm_reg) r3,
                                options(nostack, preserves_flags),
                            );
                        }
                        #[cfg(not(target_feature = "avx"))]
                        {
                            _mm_stream_si128(dst_row.add(off).cast::<__m128i>(), r0);
                            _mm_stream_si128(dst_row.add(off + 16).cast::<__m128i>(), r1);
                            _mm_stream_si128(dst_row.add(off + 32).cast::<__m128i>(), r2);
                            _mm_stream_si128(dst_row.add(off + 48).cast::<__m128i>(), r3);
                        }
                    } else {
                        _mm_storeu_si128(dst_row.add(off).cast::<__m128i>(), r0);
                        _mm_storeu_si128(dst_row.add(off + 16).cast::<__m128i>(), r1);
                        _mm_storeu_si128(dst_row.add(off + 32).cast::<__m128i>(), r2);
                        _mm_storeu_si128(dst_row.add(off + 48).cast::<__m128i>(), r3);
                    }
                }
                (r0, r1, r2, r3)
            };
            let m0 = if HAS_ALPHA {
                r0
            } else {
                _mm_or_si128(r0, alpha_mask)
            };
            let m1 = if HAS_ALPHA {
                r1
            } else {
                _mm_or_si128(r1, alpha_mask)
            };
            let m2 = if HAS_ALPHA {
                r2
            } else {
                _mm_or_si128(r2, alpha_mask)
            };
            let m3 = if HAS_ALPHA {
                r3
            } else {
                _mm_or_si128(r3, alpha_mask)
            };
            if TRACK_SOLID {
                let d01 = _mm_or_si128(_mm_xor_si128(m0, first_px), _mm_xor_si128(m1, first_px));
                let d23 = _mm_or_si128(_mm_xor_si128(m2, first_px), _mm_xor_si128(m3, first_px));
                cur_dacc = _mm_or_si128(cur_dacc, _mm_or_si128(d01, d23));
            }
            if TRACK_OPAQUE {
                a0 = _mm_and_si128(a0, m0);
                a1 = _mm_and_si128(a1, m1);
                a0 = _mm_and_si128(a0, m2);
                a1 = _mm_and_si128(a1, m3);
            }
            s0 = _mm_aesenc_si128(_mm_xor_si128(s0, m0), rk);
            s1 = _mm_aesenc_si128(_mm_xor_si128(s1, m1), rk);
            s2 = _mm_aesenc_si128(_mm_xor_si128(s2, m2), rk);
            s3 = _mm_aesenc_si128(_mm_xor_si128(s3, m3), rk);
            off += 64;
        }

        if rem != 0 {
            let mut left = rem;
            if left >= 16 {
                // SAFETY: `off + 16 <= full64 + rem`.
                let r0 = unsafe {
                    let v = _mm_loadu_si128(src_row.add(off).cast::<__m128i>());
                    if COPY {
                        _mm_storeu_si128(dst_row.add(off).cast::<__m128i>(), v);
                    }
                    v
                };
                let m0 = if HAS_ALPHA {
                    r0
                } else {
                    _mm_or_si128(r0, alpha_mask)
                };
                if TRACK_SOLID {
                    cur_dacc = _mm_or_si128(cur_dacc, _mm_xor_si128(m0, first_px));
                }
                if TRACK_OPAQUE {
                    a0 = _mm_and_si128(a0, m0);
                }
                s0 = _mm_aesenc_si128(_mm_xor_si128(s0, m0), rk);
                off += 16;
                left -= 16;

                if left >= 16 {
                    // SAFETY: `off + 16 <= full64 + rem`.
                    let r1 = unsafe {
                        let v = _mm_loadu_si128(src_row.add(off).cast::<__m128i>());
                        if COPY {
                            _mm_storeu_si128(dst_row.add(off).cast::<__m128i>(), v);
                        }
                        v
                    };
                    let m1 = if HAS_ALPHA {
                        r1
                    } else {
                        _mm_or_si128(r1, alpha_mask)
                    };
                    if TRACK_SOLID {
                        cur_dacc = _mm_or_si128(cur_dacc, _mm_xor_si128(m1, first_px));
                    }
                    if TRACK_OPAQUE {
                        a1 = _mm_and_si128(a1, m1);
                    }
                    s1 = _mm_aesenc_si128(_mm_xor_si128(s1, m1), rk);
                    off += 16;
                    left -= 16;

                    if left >= 16 {
                        // SAFETY: `off + 16 <= full64 + rem`.
                        let r2 = unsafe {
                            let v = _mm_loadu_si128(src_row.add(off).cast::<__m128i>());
                            if COPY {
                                _mm_storeu_si128(dst_row.add(off).cast::<__m128i>(), v);
                            }
                            v
                        };
                        let m2 = if HAS_ALPHA {
                            r2
                        } else {
                            _mm_or_si128(r2, alpha_mask)
                        };
                        if TRACK_SOLID {
                            cur_dacc = _mm_or_si128(cur_dacc, _mm_xor_si128(m2, first_px));
                        }
                        if TRACK_OPAQUE {
                            a0 = _mm_and_si128(a0, m2);
                        }
                        s2 = _mm_aesenc_si128(_mm_xor_si128(s2, m2), rk);
                        off += 16;
                        left -= 16;
                    }
                }
            }

            if left > 0 {
                debug_assert!(left < 16 && left.is_multiple_of(4));
                // SAFETY: `off + left == full64 + rem`, `left` is 4, 8, or 12.
                let (p0, p1, p2) = unsafe {
                    let p0 = src_row.add(off).cast::<u32>().read_unaligned();
                    if COPY {
                        dst_row.add(off).cast::<u32>().write_unaligned(p0);
                    }
                    let mut p1 = 0u32;
                    let mut p2 = 0u32;
                    if left >= 8 {
                        p1 = src_row.add(off + 4).cast::<u32>().read_unaligned();
                        if COPY {
                            dst_row.add(off + 4).cast::<u32>().write_unaligned(p1);
                        }
                        if left == 12 {
                            p2 = src_row.add(off + 8).cast::<u32>().read_unaligned();
                            if COPY {
                                dst_row.add(off + 8).cast::<u32>().write_unaligned(p2);
                            }
                        }
                    }
                    (p0, p1, p2)
                };
                if TRACK_SOLID || TRACK_OPAQUE {
                    let c0 = if HAS_ALPHA {
                        p0
                    } else {
                        p0 | XRGB_ALPHA_MASK_U32
                    };
                    let mut td = c0 ^ first_word;
                    let mut ta = c0;
                    if left >= 8 {
                        let c1 = if HAS_ALPHA {
                            p1
                        } else {
                            p1 | XRGB_ALPHA_MASK_U32
                        };
                        td |= c1 ^ first_word;
                        if TRACK_OPAQUE {
                            ta &= c1;
                        }
                        if left == 12 {
                            let c2 = if HAS_ALPHA {
                                p2
                            } else {
                                p2 | XRGB_ALPHA_MASK_U32
                            };
                            td |= c2 ^ first_word;
                            if TRACK_OPAQUE {
                                ta &= c2;
                            }
                        }
                    }
                    if TRACK_SOLID {
                        cur_dacc = _mm_or_si128(cur_dacc, _mm_cvtsi32_si128(td as i32));
                    }
                    if TRACK_OPAQUE {
                        a0 = _mm_and_si128(a0, _mm_set1_epi32(ta as i32));
                    }
                }

                let rt = _mm_set_epi32(0, p2 as i32, p1 as i32, p0 as i32);
                let mt = if HAS_ALPHA {
                    rt
                } else {
                    _mm_or_si128(rt, alpha_mask)
                };
                s3 = _mm_aesenc_si128(_mm_xor_si128(s3, mt), rk);
            }
        }

        lanes[0] = s0;
        lanes[1] = s1;
        lanes[2] = s2;
        lanes[3] = s3;
        if TRACK_SOLID {
            *dacc = cur_dacc;
        }
        if TRACK_OPAQUE {
            *aand0 = a0;
            *aand1 = a1;
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "aes")]
    fn empty_rect_result(key: &TileHashKey, rect: TileRect) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta::EMPTY,
        }
    }

    /// Expands the non-solid row loop inline inside a
    /// `#[target_feature(enable = "aes")]` function so LLVM never outlines it
    /// across a call boundary or spills the 4 AES lane registers to stack.
    macro_rules! x86_absorb_rows_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $rk:expr, $alpha_mask:expr, $lanes:expr, $still_opaque:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let mut dummy_dacc = _mm_setzero_si128();
            let zero_px = _mm_setzero_si128();
            let row_bytes = $full64 + $rem;
            let pf_rows = $copy
                && $stride > row_bytes
                && $stride >= crate::filtering::prefetch::MIN_PAGE_STRIDE_BYTES;
            if $has_alpha && $still_opaque {
                let mut aand0 = _mm_set1_epi8(-1);
                let mut aand1 = _mm_set1_epi8(-1);
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr
                                .add(crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride),
                            row_bytes,
                        );
                    }
                    absorb_row::<true, $copy, false, true, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $rk,
                        $alpha_mask,
                        0,
                        zero_px,
                        $lanes,
                        &mut dummy_dacc,
                        &mut aand0,
                        &mut aand1,
                    );
                    src_ptr = src_ptr.add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.add($stride);
                    }
                }
                alpha_lanes_all_opaque(aand0, aand1)
            } else {
                let mut dummy_a0 = _mm_setzero_si128();
                let mut dummy_a1 = _mm_setzero_si128();
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr
                                .add(crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride),
                            row_bytes,
                        );
                    }
                    absorb_row::<$has_alpha, $copy, false, false, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $rk,
                        $alpha_mask,
                        0,
                        zero_px,
                        $lanes,
                        &mut dummy_dacc,
                        &mut dummy_a0,
                        &mut dummy_a1,
                    );
                    src_ptr = src_ptr.add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.add($stride);
                    }
                }
                !$has_alpha
            }
        }};
    }

    /// Expands the solid-candidate row scan inline inside a
    /// `#[target_feature(enable = "aes")]` function so solid-candidate
    /// quadrants never pay a second call boundary or spill the 4 AES lane
    /// registers to stack. Tracks pixel uniformity row-by-row and drops
    /// immediately into `x86_absorb_rows_fast!` if any row contains a differing
    /// pixel.
    macro_rules! x86_absorb_rows_solid_then_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $rk:expr, $alpha_mask:expr, $first_word:expr, $lanes:expr,
            $still_opaque_in:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let first_word: u32 = $first_word;
            let first_px = _mm_set1_epi32(first_word as i32);
            let mut dacc = _mm_setzero_si128();
            let mut aand0 = _mm_set1_epi8(-1);
            let mut aand1 = _mm_set1_epi8(-1);
            let mut ry = 0usize;
            let mut still_solid = true;
            let mut still_opaque: bool = $still_opaque_in;
            while ry < n_rows {
                absorb_row::<$has_alpha, $copy, true, $has_alpha, false>(
                    src_ptr,
                    dst_ptr,
                    $full64,
                    $rem,
                    $rk,
                    $alpha_mask,
                    first_word,
                    first_px,
                    $lanes,
                    &mut dacc,
                    &mut aand0,
                    &mut aand1,
                );
                src_ptr = src_ptr.add($stride);
                if $copy {
                    dst_ptr = dst_ptr.add($stride);
                }
                ry += 1;
                if _mm_movemask_epi8(_mm_cmpeq_epi8(dacc, _mm_setzero_si128())) != 0xFFFF {
                    still_solid = false;
                    if $has_alpha && still_opaque {
                        still_opaque = alpha_lanes_all_opaque(aand0, aand1);
                    }
                    break;
                }
            }
            if ry < n_rows {
                still_opaque = x86_absorb_rows_fast!(
                    src_ptr,
                    dst_ptr,
                    n_rows - ry,
                    $stride,
                    $full64,
                    $rem,
                    $has_alpha,
                    $copy,
                    $rk,
                    $alpha_mask,
                    $lanes,
                    still_opaque
                );
            }
            (still_solid, !$has_alpha || still_opaque)
        }};
    }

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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `row_ptr` is readable for `th` rows of `row_bytes`.
        let (still_solid, all_opaque) = unsafe {
            x86_absorb_rows_solid_then_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                first_word,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // Re-reading `(0, 0)` (already hot in L1 from the caller's pre-probe)
        // keeps this function at 5 explicit args (+ sret = 6 register args) so
        // `copy_and_hash_rect_to_shadow` can emit a zero-overhead tail-call
        // `jmp`. Still TOCTOU-sound: every copied pixel is verified against
        // `first_word` in-register.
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
            x86_absorb_rows_solid_then_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                rk,
                alpha_mask,
                first_word,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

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
        let src_ptr_base = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let first_raw = unsafe { sh_ptr.cast_const().cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;

        // SAFETY: Caller guarantees `sh_ptr` is initialized and readable for `0..copy_from_ry`.
        let (mut still_solid, mut all_opaque) = unsafe {
            x86_absorb_rows_solid_then_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                first_word,
                &mut lanes,
                still_opaque
            )
        };

        if copy_from_ry < th {
            // SAFETY: Caller guarantees `src_ptr_base` readable and `sh_ptr` writable
            // for rows `copy_from_ry..th`.
            let src_ptr = unsafe { src_ptr_base.add(copy_from_ry * stride) };
            let dst_ptr = unsafe { sh_ptr.add(copy_from_ry * stride) };
            let rem_rows = th - copy_from_ry;
            if still_solid {
                (still_solid, all_opaque) = unsafe {
                    x86_absorb_rows_solid_then_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true, rk,
                        alpha_mask, first_word, &mut lanes, all_opaque
                    )
                };
            } else {
                all_opaque = unsafe {
                    x86_absorb_rows_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true, rk,
                        alpha_mask, &mut lanes, all_opaque
                    )
                };
            }
        }

        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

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
        let src_ptr_base = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_ptr_base.add(off)
                };
                p.cast::<u32>().read_unaligned()
            }
        };
        let first_raw = unsafe { sh_ptr.cast_const().cast::<u32>().read_unaligned() };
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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: `sh_ptr` is initialized and readable for `copy_from_ry` rows.
        let mut all_opaque = unsafe {
            x86_absorb_rows_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                &mut lanes,
                still_opaque
            )
        };
        if copy_from_ry < th {
            // SAFETY: Caller validated `src_base` bounds and exclusive
            // `shadow_base` write access for rows `copy_from_ry..th`.
            all_opaque = unsafe {
                x86_absorb_rows_fast!(
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                    th - copy_from_ry,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    true,
                    rk,
                    alpha_mask,
                    &mut lanes,
                    all_opaque
                )
            };
        }
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must verify CPU AES-NI support and uphold [`super::hash_rect_from_shadow`]
    /// bounds invariants.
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
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable
        // and `th > 0 && tw > 0`, so `(0, 0)`, `(tw/2, th/2)`, and `(tw-1, th-1)` are in-bounds.
        let row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
        let (first_raw, mid_raw) = unsafe {
            (
                row_ptr.cast::<u32>().read_unaligned(),
                row_ptr
                    .add((th >> 1) * stride + (tw >> 1) * 4)
                    .cast::<u32>()
                    .read_unaligned(),
            )
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || unsafe {
                row_ptr
                    .add((th - 1) * stride + (tw - 1) * 4)
                    .cast::<u32>()
                    .read_unaligned()
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
            return unsafe {
                hash_rect_solid_candidate::<HAS_ALPHA>(key, row_ptr, stride, w_h, first_word)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // SAFETY: `row_ptr` is readable for `th` rows of `full64 + rem` bytes.
        let all_opaque = unsafe {
            x86_absorb_rows_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must verify CPU AES-NI support and uphold
    /// [`super::copy_and_hash_rect_to_shadow`] bounds and exclusivity invariants.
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
        let src_ptr = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let (first_raw, mid_raw) = unsafe {
            (
                src_ptr.cast::<u32>().read_unaligned(),
                src_ptr
                    .add((th >> 1) * stride + (tw >> 1) * 4)
                    .cast::<u32>()
                    .read_unaligned(),
            )
        };
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || unsafe {
                src_ptr
                    .add((th - 1) * stride + (tw - 1) * 4)
                    .cast::<u32>()
                    .read_unaligned()
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `src_ptr` readable and `sh_ptr` writable for `th` rows.
            return unsafe {
                copy_and_hash_solid_candidate::<HAS_ALPHA>(key, src_ptr, sh_ptr, stride, w_h)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: Caller validated `src_base` bounds and exclusive `shadow_base`
        // write access for all `th` rows.
        let all_opaque = unsafe {
            x86_absorb_rows_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                rk,
                alpha_mask,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn load_hasher_lanes(h: &RowTileHasher) -> [__m128i; 4] {
        // SAFETY: `h.lanes` is `[ [u64; 2]; 4 ]` (64 readable bytes, 16-byte aligned).
        unsafe {
            [
                _mm_loadu_si128(h.lanes[0].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(h.lanes[1].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(h.lanes[2].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(h.lanes[3].as_ptr().cast::<__m128i>()),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn store_hasher_lanes(h: &mut RowTileHasher, lanes: [__m128i; 4]) {
        // SAFETY: `h.lanes` is `[ [u64; 2]; 4 ]` (64 writable bytes, 16-byte aligned).
        unsafe {
            _mm_storeu_si128(h.lanes[0].as_mut_ptr().cast::<__m128i>(), lanes[0]);
            _mm_storeu_si128(h.lanes[1].as_mut_ptr().cast::<__m128i>(), lanes[1]);
            _mm_storeu_si128(h.lanes[2].as_mut_ptr().cast::<__m128i>(), lanes[2]);
            _mm_storeu_si128(h.lanes[3].as_mut_ptr().cast::<__m128i>(), lanes[3]);
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "aes")]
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
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_bytes = cw * 4;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let (mut lanes, _) = init_lanes(key, meta_lo, meta_hi);

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let sh_ptr = unsafe { shadow_base.add(y0 * stride + x_bytes) };
        let first_raw = unsafe { sh_ptr.cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_ry = absorbed_rows - 1;
        let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
        let probe_raw = unsafe {
            sh_ptr
                .add(probe_ry * stride + probe_rx * 4)
                .cast::<u32>()
                .read_unaligned()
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
                x86_absorb_rows_solid_then_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    rk,
                    alpha_mask,
                    first_word,
                    &mut lanes,
                    maybe_opaque
                )
            }
        } else {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            let opq = unsafe {
                x86_absorb_rows_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    rk,
                    alpha_mask,
                    &mut lanes,
                    maybe_opaque
                )
            };
            (false, opq)
        };

        let mut out = RowTileHasher {
            lanes: [[0; 2]; 4],
            first_word,
            w: cw as u16,
            h: ch as u16,
            still_solid,
            still_opaque,
        };
        // SAFETY: `out.lanes` is valid for 64 bytes.
        unsafe { store_hasher_lanes(&mut out, lanes) };
        out
    }

    /// Expands one quadrant row absorption inline inside a
    /// `#[target_feature(enable = "aes")]` loop so LLVM never outlines a
    /// per-quadrant call or spills `rk`/`alpha_mask` across quadrants.
    macro_rules! x86_absorb_one_hasher_row {
        ($has_alpha:expr, $copy:expr, $nt_store:expr, $h:expr, $src_row:expr, $dst_row:expr, $rk:expr, $alpha_mask:expr) => {{
            let h: &mut crate::filtering::tile_hash::RowTileHasher = $h;
            let src_row: *const u8 = $src_row;
            let dst_row: *mut u8 = $dst_row;
            let rk = $rk;
            let alpha_mask = $alpha_mask;
            let row_bytes = usize::from(h.w) * 4;
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let mut lanes = crate::filtering::tile_hash::x86_aes::load_hasher_lanes(h);
            if !h.still_solid {
                let mut dummy_dacc = std::arch::x86_64::_mm_setzero_si128();
                let zero_px = std::arch::x86_64::_mm_setzero_si128();
                if $has_alpha && h.still_opaque {
                    let mut aand0 = std::arch::x86_64::_mm_set1_epi8(-1);
                    let mut aand1 = std::arch::x86_64::_mm_set1_epi8(-1);
                    crate::filtering::tile_hash::x86_aes::absorb_row::<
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
                        rk,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut lanes,
                        &mut dummy_dacc,
                        &mut aand0,
                        &mut aand1,
                    );
                    h.still_opaque =
                        crate::filtering::tile_hash::x86_aes::alpha_lanes_all_opaque(aand0, aand1);
                } else {
                    let mut dummy_a0 = std::arch::x86_64::_mm_setzero_si128();
                    let mut dummy_a1 = std::arch::x86_64::_mm_setzero_si128();
                    crate::filtering::tile_hash::x86_aes::absorb_row::<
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
                        rk,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut lanes,
                        &mut dummy_dacc,
                        &mut dummy_a0,
                        &mut dummy_a1,
                    );
                }
            } else {
                let first_word = h.first_word;
                let first_px = std::arch::x86_64::_mm_set1_epi32(first_word as i32);
                let mut dacc = std::arch::x86_64::_mm_setzero_si128();
                let mut aand0 = std::arch::x86_64::_mm_set1_epi8(-1);
                let mut aand1 = std::arch::x86_64::_mm_set1_epi8(-1);
                crate::filtering::tile_hash::x86_aes::absorb_row::<
                    $has_alpha,
                    $copy,
                    true,
                    $has_alpha,
                    $nt_store,
                >(
                    src_row, dst_row, full64, rem, rk, alpha_mask, first_word, first_px,
                    &mut lanes, &mut dacc, &mut aand0, &mut aand1,
                );
                if std::arch::x86_64::_mm_movemask_epi8(std::arch::x86_64::_mm_cmpeq_epi8(
                    dacc,
                    std::arch::x86_64::_mm_setzero_si128(),
                )) != 0xFFFF
                {
                    h.still_solid = false;
                    if $has_alpha && h.still_opaque {
                        h.still_opaque =
                            crate::filtering::tile_hash::x86_aes::alpha_lanes_all_opaque(
                                aand0, aand1,
                            );
                    }
                }
            }
            crate::filtering::tile_hash::x86_aes::store_hasher_lanes(h, lanes);
        }};
    }
    pub(crate) use x86_absorb_one_hasher_row;

    #[inline(never)]
    #[target_feature(enable = "aes")]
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
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base`.
        let src_row_base = unsafe { src_base.add(row_off) };
        // SAFETY: Caller validated row `y` exclusive bounds in `shadow_base`.
        let sh_row_base = unsafe { shadow_base.add(row_off) };

        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                    // SAFETY: Non-`Skip` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `sh_row_base + x_bytes` is readable for `cw * 4` bytes.
                    unsafe {
                        x86_absorb_one_hasher_row!(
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
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: `CopyAndAbsorb` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `src_row_base` readable and `sh_row_base` writable for `cw * 4` bytes.
                    unsafe {
                        x86_absorb_one_hasher_row!(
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
                },
                BandRowAction::StartAbsorb | BandRowAction::StartFull => {
                    let next = if *act == BandRowAction::StartFull {
                        BandRowAction::CopyAndAbsorb
                    } else {
                        BandRowAction::AbsorbShadow
                    };
                    // SAFETY: Rows `0..absorbed_rows` are finalized in `shadow_base`.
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

    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool, const NT_STORE: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base`.
            let src_row_base = unsafe { src_base.add(row_off) };
            // SAFETY: Caller validated `[y_start, y_end)` exclusive bounds in `shadow_base`.
            let sh_row_base = unsafe { shadow_base.add(row_off) };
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
                        rk,
                        alpha_mask
                    );
                }
                x += cw;
            }
        }
        if NT_STORE {
            // Order all prior non-temporal stores globally before returning to
            // Phase B or other threads.
            _mm_sfence();
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn finish_band_hashers(
        key: &TileHashKey,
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
            // SAFETY: `h.lanes` is initialized and AES-NI is active.
            let lanes = unsafe { load_hasher_lanes(h) };
            let (meta_lo, meta_hi) = leaf_meta(u32::from(h.w), u32::from(h.h));
            let meta = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
            let res = TileHashResult {
                hash: finalize(key, lanes, meta),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: `slot_base + qx` is exclusively owned by this worker.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }

    /// Pure keyed 128-bit digest of `rect` without solid/opaque metadata
    /// tracking or 3-point probing.
    ///
    /// # Safety
    /// Caller must verify CPU AES-NI support and uphold
    /// [`super::hash_rect_only_from_shadow`] bounds invariants.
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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return finalize(key, lanes, meta);
        }
        let rk = load_key_block(&key.round_key);
        let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let mut dummy0 = _mm_setzero_si128();
        let mut dummy1 = _mm_setzero_si128();
        let mut dummy2 = _mm_setzero_si128();
        let zero_px = _mm_setzero_si128();
        // SAFETY: Caller guarantees `(rect.y + ry, rect.x * 4 .. rect.x * 4 + row_bytes)` is readable.
        let mut row_ptr = unsafe { base.add(rect.y as usize * stride + rect.x as usize * 4) };
        for _ in 0..th {
            // SAFETY: `row_ptr` is readable for `full64 + rem` bytes.
            unsafe {
                absorb_row::<HAS_ALPHA, false, false, false, false>(
                    row_ptr,
                    ptr::null_mut(),
                    full64,
                    rem,
                    rk,
                    alpha_mask,
                    0,
                    zero_px,
                    &mut lanes,
                    &mut dummy0,
                    &mut dummy1,
                    &mut dummy2,
                );
                row_ptr = row_ptr.add(stride);
            }
        }
        finalize(key, lanes, meta)
    }

    /// # Safety
    /// Caller must verify CPU AES-NI support.
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let (meta_lo, meta_hi) = parent_meta(w, h, quad_hashes.len());
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
        for (lane, qh) in lanes.iter_mut().zip(quad_hashes.iter()) {
            // SAFETY: `TileHash` is `[u8; 16]`.
            let q = unsafe { _mm_loadu_si128(qh.as_ptr().cast::<__m128i>()) };
            *lane = _mm_aesenc_si128(_mm_xor_si128(*lane, q), rk);
        }
        finalize(key, lanes, meta)
    }
}

/// 512-bit VAES (`avx512f + avx512bw + avx512vl + vaes + aes`) backend mapping
/// the 4 × 128-bit state lanes `[s0, s1, s2, s3]` 1:1 onto a single `__m512i`
/// register so each 64-byte pixel block executes in one `vaesenc zmm` round,
/// producing bit-identical digests and [`RectScanMeta`] to [`x86_aes`].
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) mod x86_vaes {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::__m512i;
    use std::arch::x86_64::_mm_aesenc_si128;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_sfence;
    use std::arch::x86_64::_mm_storeu_si128;
    use std::arch::x86_64::_mm_xor_si128;
    use std::arch::x86_64::_mm512_aesenc_epi128;
    use std::arch::x86_64::_mm512_and_si512;
    use std::arch::x86_64::_mm512_andnot_si512;
    use std::arch::x86_64::_mm512_broadcast_i32x4;
    use std::arch::x86_64::_mm512_castsi512_si128;
    use std::arch::x86_64::_mm512_extracti32x4_epi32;
    use std::arch::x86_64::_mm512_loadu_si512;
    use std::arch::x86_64::_mm512_mask_and_epi32;
    use std::arch::x86_64::_mm512_mask_blend_epi32;
    use std::arch::x86_64::_mm512_mask_storeu_epi32;
    use std::arch::x86_64::_mm512_maskz_loadu_epi32;
    use std::arch::x86_64::_mm512_maskz_xor_epi32;
    use std::arch::x86_64::_mm512_or_si512;
    use std::arch::x86_64::_mm512_permutexvar_epi32;
    use std::arch::x86_64::_mm512_set1_epi32;
    use std::arch::x86_64::_mm512_setzero_si512;
    use std::arch::x86_64::_mm512_storeu_si512;
    use std::arch::x86_64::_mm512_stream_si512;
    use std::arch::x86_64::_mm512_test_epi32_mask;
    use std::arch::x86_64::_mm512_xor_si512;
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
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use super::probe_three_pixels;
    use crate::serialization::framing::TileRect;

    #[repr(C, align(64))]
    struct AlignedTailPerms([[i32; 16]; 4]);

    /// `vpermd` lane routing for `< 64 B` row tails (`rem = 4..=60`), indexed
    /// by `full16 = rem >> 4` (`0..=3`). Preserves full 128-bit lanes
    /// `0..full16` in place and routes lane `full16` (holding any `4/8/12 B`
    /// zero-padded sub-16B tail) into lane `3`, matching [`super::x86_aes`]
    /// lane-for-lane under `lane_mask`.
    const TAIL_LANE_PERM: AlignedTailPerms = AlignedTailPerms([
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 8, 9, 10, 11],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    ]);

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) fn load_round_key(key: &TileHashKey) -> __m512i {
        // SAFETY: `key.round_key` is `[u64; 2]` (16 readable initialized bytes).
        unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(key.round_key.as_ptr().cast::<__m128i>())) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) fn init_state(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> (__m512i, __m128i) {
        let meta = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
        // SAFETY: `key.iv` is `[[u64; 2]; 4]` (64 readable initialized bytes).
        let iv = unsafe { _mm512_loadu_si512(key.iv.as_ptr().cast()) };
        let state = _mm512_xor_si512(iv, _mm512_broadcast_i32x4(meta));
        (state, meta)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) fn finalize(key: &TileHashKey, state: __m512i, meta: __m128i) -> TileHash {
        // SAFETY: `key.final_keys` is `[[u64; 2]; 6]` (96 readable initialized bytes).
        let fk03 = unsafe { _mm512_loadu_si512(key.final_keys.as_ptr().cast()) };
        // Separate all 4 lanes with distinct keys in one 512-bit `vaesenc`.
        let sep = _mm512_aesenc_epi128(state, fk03);
        let s0 = _mm512_castsi512_si128(sep);
        let s1 = _mm512_extracti32x4_epi32::<1>(sep);
        let s2 = _mm512_extracti32x4_epi32::<2>(sep);
        let s3 = _mm512_extracti32x4_epi32::<3>(sep);

        // SAFETY: `key.final_keys[0..6]` are each 16 readable initialized bytes.
        let (fk0, fk1, fk2, fk3, fk4, fk5) = unsafe {
            (
                _mm_loadu_si128(key.final_keys[0].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(key.final_keys[1].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(key.final_keys[2].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(key.final_keys[3].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(key.final_keys[4].as_ptr().cast::<__m128i>()),
                _mm_loadu_si128(key.final_keys[5].as_ptr().cast::<__m128i>()),
            )
        };

        let t0 = _mm_aesenc_si128(_mm_xor_si128(s0, s1), fk4);
        let t1 = _mm_aesenc_si128(_mm_xor_si128(s2, s3), fk5);

        let mut h = _mm_xor_si128(_mm_xor_si128(t0, t1), meta);
        h = _mm_aesenc_si128(h, fk0);
        h = _mm_aesenc_si128(h, fk1);
        h = _mm_aesenc_si128(h, fk2);
        h = _mm_aesenc_si128(h, fk3);
        h = _mm_aesenc_si128(h, fk4);
        h = _mm_aesenc_si128(h, fk5);

        let mut out = [0u8; 16];
        // SAFETY: `out` is 16 writable bytes.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), h) };
        out
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) fn zmm_all_opaque(aand: __m512i) -> bool {
        let missing = _mm512_andnot_si512(aand, _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32));
        _mm512_test_epi32_mask(missing, missing) == 0
    }

    /// Absorbs one row (`full64 + rem` bytes, `rem < 64` and a multiple of 4)
    /// into 512-bit `state` using 1× `vaesenc zmm` per 64 B chunk and a
    /// branchless masked ZMM tail that matches [`super::x86_aes::absorb_row`]
    /// bit-for-bit across all widths. When `COPY && NT_STORE` is `true`, uses
    /// 64-byte `_mm512_stream_si512` (or 4× VEX `vmovntdq` on 16-byte aligned
    /// buffers such as `Vec<u8>` allocations) for full 64 B chunks.
    ///
    /// # Safety
    /// `src_row` must be readable for `full64 + rem` bytes. When `COPY` is
    /// `true`, `dst_row` must be writable for `full64 + rem` bytes and disjoint
    /// from `src_row`. When `COPY && NT_STORE` is `true`, the caller must
    /// execute `_mm_sfence()` before any other thread observes `dst_row`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        rk: __m512i,
        alpha_mask: __m512i,
        first_px: __m512i,
        state: &mut __m512i,
        dacc: &mut __m512i,
        aand: &mut __m512i,
    ) {
        let mut cur_state = *state;
        let mut cur_dacc = *dacc;
        let mut cur_aand = *aand;

        let stream_align64 = COPY && NT_STORE && (dst_row as usize).is_multiple_of(64);
        let stream_align16 =
            COPY && NT_STORE && !stream_align64 && (dst_row as usize).is_multiple_of(16);
        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds;
            // `off` is a multiple of 64, so `stream_align64` guarantees 64-byte
            // alignment for `_mm512_stream_si512` and `stream_align16` guarantees
            // 16-byte alignment for `_mm_stream_si128`.
            let r = unsafe {
                let v = _mm512_loadu_si512(src_row.add(off).cast());
                if COPY {
                    if stream_align64 {
                        _mm512_stream_si512(dst_row.add(off).cast::<__m512i>(), v);
                    } else if stream_align16 {
                        let d = dst_row.add(off);
                        let v0 = _mm512_castsi512_si128(v);
                        let v1 = _mm512_extracti32x4_epi32::<1>(v);
                        let v2 = _mm512_extracti32x4_epi32::<2>(v);
                        let v3 = _mm512_extracti32x4_epi32::<3>(v);
                        // Emit VEX `vmovntdq` rather than `_mm_stream_si128`,
                        // which lowers to legacy non-VEX `movntdq` and triggers
                        // AVX-512 <-> SSE transition stalls with live ZMMs.
                        std::arch::asm!(
                            "vmovntdq xmmword ptr [{d}], {v0}",
                            "vmovntdq xmmword ptr [{d} + 16], {v1}",
                            "vmovntdq xmmword ptr [{d} + 32], {v2}",
                            "vmovntdq xmmword ptr [{d} + 48], {v3}",
                            d = in(reg) d,
                            v0 = in(xmm_reg) v0,
                            v1 = in(xmm_reg) v1,
                            v2 = in(xmm_reg) v2,
                            v3 = in(xmm_reg) v3,
                            options(nostack, preserves_flags),
                        );
                    } else {
                        _mm512_storeu_si512(dst_row.add(off).cast(), v);
                    }
                }
                v
            };
            let m = if HAS_ALPHA {
                r
            } else {
                _mm512_or_si512(r, alpha_mask)
            };
            if TRACK_SOLID {
                cur_dacc = _mm512_or_si512(cur_dacc, _mm512_xor_si512(m, first_px));
            }
            if TRACK_OPAQUE {
                cur_aand = _mm512_and_si512(cur_aand, m);
            }
            cur_state = _mm512_aesenc_epi128(_mm512_xor_si512(cur_state, m), rk);
            off += 64;
        }

        if rem != 0 {
            debug_assert!(rem < 64 && rem.is_multiple_of(4));
            let px_mask = ((1u32 << ((rem >> 2) & 15)) - 1) as u16;
            // SAFETY: `off + rem == full64 + rem`; masked dword load/store
            // suppresses faults and accesses strictly `rem` bytes.
            let r = unsafe {
                let v = _mm512_maskz_loadu_epi32(px_mask, src_row.add(off).cast());
                if COPY {
                    _mm512_mask_storeu_epi32(dst_row.add(off).cast(), px_mask, v);
                }
                v
            };
            let m = if HAS_ALPHA {
                r
            } else {
                _mm512_or_si512(r, alpha_mask)
            };
            if TRACK_SOLID {
                cur_dacc = _mm512_or_si512(cur_dacc, _mm512_maskz_xor_epi32(px_mask, m, first_px));
            }
            if TRACK_OPAQUE {
                cur_aand = _mm512_mask_and_epi32(cur_aand, px_mask, cur_aand, m);
            }
            let full16 = (rem >> 4) & 3;
            let has_sub16 = (rem & 15) != 0;
            let lane_mask =
                (((1u32 << (full16 * 4)) - 1) as u16) | if has_sub16 { 0xF000 } else { 0 };
            // SAFETY: `full16 <= 3`; each entry is 64 readable bytes.
            let perm = unsafe { _mm512_loadu_si512(TAIL_LANE_PERM.0[full16].as_ptr().cast()) };
            let tail_msg = _mm512_permutexvar_epi32(perm, m);
            let next = _mm512_aesenc_epi128(_mm512_xor_si512(cur_state, tail_msg), rk);
            cur_state = _mm512_mask_blend_epi32(lane_mask, cur_state, next);
        }

        *state = cur_state;
        if TRACK_SOLID {
            *dacc = cur_dacc;
        }
        if TRACK_OPAQUE {
            *aand = cur_aand;
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    fn empty_rect_result(key: &TileHashKey, rect: TileRect) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (state, meta) = init_state(key, meta_lo, meta_hi);
        TileHashResult {
            hash: finalize(key, state, meta),
            meta: RectScanMeta::EMPTY,
        }
    }

    macro_rules! x86_vaes_absorb_rows_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $rk:expr, $alpha_mask:expr, $state:expr, $still_opaque:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let mut dummy_dacc = _mm512_setzero_si512();
            let zero_px = _mm512_setzero_si512();
            let row_bytes = $full64 + $rem;
            let pf_rows = $copy
                && $stride > row_bytes
                && $stride >= crate::filtering::prefetch::MIN_PAGE_STRIDE_BYTES;
            if $has_alpha && $still_opaque {
                let mut aand = _mm512_set1_epi32(-1);
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr
                                .add(crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride),
                            row_bytes,
                        );
                    }
                    absorb_row::<true, $copy, false, true, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $rk,
                        $alpha_mask,
                        zero_px,
                        $state,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    src_ptr = src_ptr.add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.add($stride);
                    }
                }
                zmm_all_opaque(aand)
            } else {
                let mut dummy_aand = _mm512_setzero_si512();
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr
                                .add(crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride),
                            row_bytes,
                        );
                    }
                    absorb_row::<$has_alpha, $copy, false, false, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $rk,
                        $alpha_mask,
                        zero_px,
                        $state,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                    src_ptr = src_ptr.add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.add($stride);
                    }
                }
                !$has_alpha
            }
        }};
    }

    macro_rules! x86_vaes_absorb_rows_solid_then_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $rk:expr, $alpha_mask:expr, $first_word:expr, $state:expr,
            $still_opaque_in:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let first_word: u32 = $first_word;
            let first_px = _mm512_set1_epi32(first_word as i32);
            let mut dacc = _mm512_setzero_si512();
            let mut aand = _mm512_set1_epi32(-1);
            let mut ry = 0usize;
            let mut still_solid = true;
            let mut still_opaque: bool = $still_opaque_in;
            while ry < n_rows {
                absorb_row::<$has_alpha, $copy, true, $has_alpha, false>(
                    src_ptr,
                    dst_ptr,
                    $full64,
                    $rem,
                    $rk,
                    $alpha_mask,
                    first_px,
                    $state,
                    &mut dacc,
                    &mut aand,
                );
                src_ptr = src_ptr.add($stride);
                if $copy {
                    dst_ptr = dst_ptr.add($stride);
                }
                ry += 1;
                if _mm512_test_epi32_mask(dacc, dacc) != 0 {
                    still_solid = false;
                    if $has_alpha && still_opaque {
                        still_opaque = zmm_all_opaque(aand);
                    }
                    break;
                }
            }
            if ry < n_rows {
                still_opaque = x86_vaes_absorb_rows_fast!(
                    src_ptr,
                    dst_ptr,
                    n_rows - ry,
                    $stride,
                    $full64,
                    $rem,
                    $has_alpha,
                    $copy,
                    $rk,
                    $alpha_mask,
                    $state,
                    still_opaque
                );
            }
            (still_solid, !$has_alpha || still_opaque)
        }};
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        // SAFETY: Caller guarantees `row_ptr` is readable for `th` rows of `row_bytes`.
        let (still_solid, all_opaque) = unsafe {
            x86_vaes_absorb_rows_solid_then_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                first_word,
                &mut state,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, state, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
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
            x86_vaes_absorb_rows_solid_then_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                rk,
                alpha_mask,
                first_word,
                &mut state,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, state, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        let src_ptr_base = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let first_raw = unsafe { sh_ptr.cast_const().cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;

        // SAFETY: Caller guarantees `sh_ptr` is initialized and readable for `0..copy_from_ry`.
        let (mut still_solid, mut all_opaque) = unsafe {
            x86_vaes_absorb_rows_solid_then_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                first_word,
                &mut state,
                still_opaque
            )
        };

        if copy_from_ry < th {
            // SAFETY: Caller guarantees `src_ptr_base` readable and `sh_ptr` writable
            // for rows `copy_from_ry..th`.
            let src_ptr = unsafe { src_ptr_base.add(copy_from_ry * stride) };
            let dst_ptr = unsafe { sh_ptr.add(copy_from_ry * stride) };
            let rem_rows = th - copy_from_ry;
            if still_solid {
                (still_solid, all_opaque) = unsafe {
                    x86_vaes_absorb_rows_solid_then_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true, rk,
                        alpha_mask, first_word, &mut state, all_opaque
                    )
                };
            } else {
                all_opaque = unsafe {
                    x86_vaes_absorb_rows_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true, rk,
                        alpha_mask, &mut state, all_opaque
                    )
                };
            }
        }

        TileHashResult {
            hash: finalize(key, state, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        let src_ptr_base = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_ptr_base.add(off)
                };
                p.cast::<u32>().read_unaligned()
            }
        };
        let first_raw = unsafe { sh_ptr.cast_const().cast::<u32>().read_unaligned() };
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
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: `sh_ptr` is initialized and readable for `copy_from_ry` rows.
        let mut all_opaque = unsafe {
            x86_vaes_absorb_rows_fast!(
                sh_ptr.cast_const(),
                ptr::null_mut(),
                copy_from_ry,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                &mut state,
                still_opaque
            )
        };
        if copy_from_ry < th {
            // SAFETY: Caller validated `src_base` bounds and exclusive
            // `shadow_base` write access for rows `copy_from_ry..th`.
            all_opaque = unsafe {
                x86_vaes_absorb_rows_fast!(
                    src_ptr_base.add(copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                    th - copy_from_ry,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    true,
                    rk,
                    alpha_mask,
                    &mut state,
                    all_opaque
                )
            };
        }
        TileHashResult {
            hash: finalize(key, state, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must verify CPU `avx512f + avx512bw + avx512vl + vaes + aes`
    /// support and uphold [`super::hash_rect_from_shadow`] bounds invariants.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable
        // and `th > 0 && tw > 0`, so `(0, 0)`, `(tw/2, th/2)`, and `(tw-1, th-1)` are in-bounds.
        let row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
        let (first_raw, mid_raw) = unsafe {
            (
                row_ptr.cast::<u32>().read_unaligned(),
                row_ptr
                    .add((th >> 1) * stride + (tw >> 1) * 4)
                    .cast::<u32>()
                    .read_unaligned(),
            )
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || unsafe {
                row_ptr
                    .add((th - 1) * stride + (tw - 1) * 4)
                    .cast::<u32>()
                    .read_unaligned()
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
            return unsafe {
                hash_rect_solid_candidate::<HAS_ALPHA>(key, row_ptr, stride, w_h, first_word)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // SAFETY: `row_ptr` is readable for `th` rows of `full64 + rem` bytes.
        let all_opaque = unsafe {
            x86_vaes_absorb_rows_fast!(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                false,
                rk,
                alpha_mask,
                &mut state,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, state, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must verify CPU `avx512f + avx512bw + avx512vl + vaes + aes`
    /// support and uphold [`super::copy_and_hash_rect_to_shadow`] bounds and
    /// exclusivity invariants.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        let src_ptr = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let (first_raw, mid_raw) = unsafe {
            (
                src_ptr.cast::<u32>().read_unaligned(),
                src_ptr
                    .add((th >> 1) * stride + (tw >> 1) * 4)
                    .cast::<u32>()
                    .read_unaligned(),
            )
        };
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || unsafe {
                src_ptr
                    .add((th - 1) * stride + (tw - 1) * 4)
                    .cast::<u32>()
                    .read_unaligned()
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `src_ptr` readable and `sh_ptr` writable for `th` rows.
            return unsafe {
                copy_and_hash_solid_candidate::<HAS_ALPHA>(key, src_ptr, sh_ptr, stride, w_h)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;

        // SAFETY: Caller validated `src_base` bounds and exclusive `shadow_base`
        // write access for all `th` rows.
        let all_opaque = unsafe {
            x86_vaes_absorb_rows_fast!(
                src_ptr,
                sh_ptr,
                th,
                stride,
                full64,
                rem,
                HAS_ALPHA,
                true,
                rk,
                alpha_mask,
                &mut state,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, state, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) unsafe fn load_hasher_state(h: &RowTileHasher) -> __m512i {
        // SAFETY: `h.lanes` is `[[u64; 2]; 4]` (64 readable bytes, 16-byte aligned).
        unsafe { _mm512_loadu_si512(h.lanes.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) unsafe fn store_hasher_state(h: &mut RowTileHasher, state: __m512i) {
        // SAFETY: `h.lanes` is `[[u64; 2]; 4]` (64 writable bytes, 16-byte aligned).
        unsafe { _mm512_storeu_si512(h.lanes.as_mut_ptr().cast(), state) };
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_bytes = cw * 4;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let (mut state, _) = init_state(key, meta_lo, meta_hi);

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let sh_ptr = unsafe { shadow_base.add(y0 * stride + x_bytes) };
        let first_raw = unsafe { sh_ptr.cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_ry = absorbed_rows - 1;
        let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
        let probe_raw = unsafe {
            sh_ptr
                .add(probe_ry * stride + probe_rx * 4)
                .cast::<u32>()
                .read_unaligned()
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
                x86_vaes_absorb_rows_solid_then_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    rk,
                    alpha_mask,
                    first_word,
                    &mut state,
                    maybe_opaque
                )
            }
        } else {
            // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
            let opq = unsafe {
                x86_vaes_absorb_rows_fast!(
                    sh_ptr,
                    ptr::null_mut(),
                    absorbed_rows,
                    stride,
                    full64,
                    rem,
                    HAS_ALPHA,
                    false,
                    rk,
                    alpha_mask,
                    &mut state,
                    maybe_opaque
                )
            };
            (false, opq)
        };

        let mut out = RowTileHasher {
            lanes: [[0; 2]; 4],
            first_word,
            w: cw as u16,
            h: ch as u16,
            still_solid,
            still_opaque,
        };
        // SAFETY: `out.lanes` is valid for 64 bytes.
        unsafe { store_hasher_state(&mut out, state) };
        out
    }

    /// Expands one quadrant row absorption inline inside a
    /// `#[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]` loop so
    /// LLVM keeps `state`, `rk`, and `alpha_mask` in ZMM registers with zero
    /// per-quadrant call boundaries.
    macro_rules! x86_vaes_absorb_one_hasher_row {
        ($has_alpha:expr, $copy:expr, $nt_store:expr, $h:expr, $src_row:expr, $dst_row:expr, $rk:expr, $alpha_mask:expr) => {{
            let h: &mut crate::filtering::tile_hash::RowTileHasher = $h;
            let src_row: *const u8 = $src_row;
            let dst_row: *mut u8 = $dst_row;
            let rk = $rk;
            let alpha_mask = $alpha_mask;
            let row_bytes = usize::from(h.w) * 4;
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let mut state = crate::filtering::tile_hash::x86_vaes::load_hasher_state(h);
            if !h.still_solid {
                let mut dummy_dacc = std::arch::x86_64::_mm512_setzero_si512();
                let zero_px = std::arch::x86_64::_mm512_setzero_si512();
                if $has_alpha && h.still_opaque {
                    let mut aand = std::arch::x86_64::_mm512_set1_epi32(-1);
                    crate::filtering::tile_hash::x86_vaes::absorb_row::<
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
                        rk,
                        alpha_mask,
                        zero_px,
                        &mut state,
                        &mut dummy_dacc,
                        &mut aand,
                    );
                    h.still_opaque = crate::filtering::tile_hash::x86_vaes::zmm_all_opaque(aand);
                } else {
                    let mut dummy_aand = std::arch::x86_64::_mm512_setzero_si512();
                    crate::filtering::tile_hash::x86_vaes::absorb_row::<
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
                        rk,
                        alpha_mask,
                        zero_px,
                        &mut state,
                        &mut dummy_dacc,
                        &mut dummy_aand,
                    );
                }
            } else {
                let first_px = std::arch::x86_64::_mm512_set1_epi32(h.first_word as i32);
                let mut dacc = std::arch::x86_64::_mm512_setzero_si512();
                let mut aand = std::arch::x86_64::_mm512_set1_epi32(-1);
                crate::filtering::tile_hash::x86_vaes::absorb_row::<
                    $has_alpha,
                    $copy,
                    true,
                    $has_alpha,
                    $nt_store,
                >(
                    src_row, dst_row, full64, rem, rk, alpha_mask, first_px, &mut state, &mut dacc,
                    &mut aand,
                );
                if std::arch::x86_64::_mm512_test_epi32_mask(dacc, dacc) != 0 {
                    h.still_solid = false;
                    if $has_alpha && h.still_opaque {
                        h.still_opaque =
                            crate::filtering::tile_hash::x86_vaes::zmm_all_opaque(aand);
                    }
                }
            }
            crate::filtering::tile_hash::x86_vaes::store_hasher_state(h, state);
        }};
    }
    pub(crate) use x86_vaes_absorb_one_hasher_row;

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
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
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base`.
        let src_row_base = unsafe { src_base.add(row_off) };
        // SAFETY: Caller validated row `y` exclusive bounds in `shadow_base`.
        let sh_row_base = unsafe { shadow_base.add(row_off) };

        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                    // SAFETY: Non-`Skip` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `sh_row_base + x_bytes` is readable for `cw * 4` bytes.
                    unsafe {
                        x86_vaes_absorb_one_hasher_row!(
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
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: `CopyAndAbsorb` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    // SAFETY: `src_row_base` readable and `sh_row_base` writable for `cw * 4` bytes.
                    unsafe {
                        x86_vaes_absorb_one_hasher_row!(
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
                },
                BandRowAction::StartAbsorb | BandRowAction::StartFull => {
                    let next = if *act == BandRowAction::StartFull {
                        BandRowAction::CopyAndAbsorb
                    } else {
                        BandRowAction::AbsorbShadow
                    };
                    // SAFETY: Rows `0..absorbed_rows` are finalized in `shadow_base`.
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

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool, const NT_STORE: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base`.
            let src_row_base = unsafe { src_base.add(row_off) };
            // SAFETY: Caller validated `[y_start, y_end)` exclusive bounds in `shadow_base`.
            let sh_row_base = unsafe { shadow_base.add(row_off) };
            let mut x = 0usize;
            for slot_h in hashers.iter_mut() {
                let cw = (width - x).min(SUBTILE_W);
                let x_bytes = x * 4;
                // SAFETY: Caller guarantees every slot in `hashers` is initialized.
                let h = unsafe { slot_h.assume_init_mut() };
                // SAFETY: `src_row_base` readable and `sh_row_base` writable for `cw * 4` bytes.
                unsafe {
                    x86_vaes_absorb_one_hasher_row!(
                        HAS_ALPHA,
                        true,
                        NT_STORE,
                        h,
                        src_row_base.add(x_bytes),
                        sh_row_base.add(x_bytes),
                        rk,
                        alpha_mask
                    );
                }
                x += cw;
            }
        }
        if NT_STORE {
            // Order all prior non-temporal stores globally before returning.
            _mm_sfence();
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) unsafe fn finish_band_hashers(
        key: &TileHashKey,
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
            // SAFETY: `h.lanes` is initialized and AVX-512+VAES is active.
            let state = unsafe { load_hasher_state(h) };
            let (meta_lo, meta_hi) = leaf_meta(u32::from(h.w), u32::from(h.h));
            let meta = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
            let res = TileHashResult {
                hash: finalize(key, state, meta),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: `slot_base + qx` is exclusively owned by this worker.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }

    /// Pure keyed 128-bit digest of `rect` without solid/opaque metadata
    /// tracking or 3-point probing.
    ///
    /// # Safety
    /// Caller must verify CPU `avx512f + avx512bw + avx512vl + vaes + aes`
    /// support and uphold [`super::hash_rect_only_from_shadow`] bounds
    /// invariants.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(crate) unsafe fn hash_rect_only_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return finalize(key, state, meta);
        }
        let rk = load_round_key(key);
        let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let mut dummy0 = _mm512_setzero_si512();
        let mut dummy1 = _mm512_setzero_si512();
        let zero_px = _mm512_setzero_si512();
        // SAFETY: Caller guarantees `(rect.y + ry, rect.x * 4 .. rect.x * 4 + row_bytes)` is readable.
        let mut row_ptr = unsafe { base.add(rect.y as usize * stride + rect.x as usize * 4) };
        for _ in 0..th {
            // SAFETY: `row_ptr` is readable for `full64 + rem` bytes.
            unsafe {
                absorb_row::<HAS_ALPHA, false, false, false, false>(
                    row_ptr,
                    ptr::null_mut(),
                    full64,
                    rem,
                    rk,
                    alpha_mask,
                    zero_px,
                    &mut state,
                    &mut dummy0,
                    &mut dummy1,
                );
                row_ptr = row_ptr.add(stride);
            }
        }
        finalize(key, state, meta)
    }

    /// # Safety
    /// Caller must verify CPU `avx512f + avx512bw + avx512vl + vaes + aes`
    /// support.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    pub(super) unsafe fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let n = quad_hashes.len().min(4);
        let (meta_lo, meta_hi) = parent_meta(w, h, n);
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let rk = load_round_key(key);
        if n > 0 {
            let lane_mask = ((1u32 << (n * 4)) - 1) as u16;
            // SAFETY: `quad_hashes` has `n * 16` readable bytes; masked load
            // touches strictly `n * 4` dwords (`n * 16` bytes).
            let q = unsafe { _mm512_maskz_loadu_epi32(lane_mask, quad_hashes.as_ptr().cast()) };
            let next = _mm512_aesenc_epi128(_mm512_xor_si512(state, q), rk);
            state = _mm512_mask_blend_epi32(lane_mask, state, next);
        }
        finalize(key, state, meta)
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod aarch64_aes {
    use std::arch::aarch64::uint8x16_t;
    use std::arch::aarch64::vaeseq_u8;
    use std::arch::aarch64::vaesmcq_u8;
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
    use super::SUBTILE_W;
    use super::SlotScans;
    use super::TileHash;
    use super::TileHashKey;
    use super::TileHashResult;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
    use super::probe_three_pixels;
    use crate::serialization::framing::TileRect;

    #[inline]
    #[target_feature(enable = "aes")]
    fn load_key_block(block: &[u64; 2]) -> uint8x16_t {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&block[0].to_le_bytes());
        bytes[8..].copy_from_slice(&block[1].to_le_bytes());
        // SAFETY: `bytes` is 16 readable initialized bytes.
        unsafe { vld1q_u8(bytes.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn init_lanes(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> ([uint8x16_t; 4], uint8x16_t) {
        let meta = load_key_block(&[meta_lo, meta_hi]);
        let lanes = [
            veorq_u8(load_key_block(&key.iv[0]), meta),
            veorq_u8(load_key_block(&key.iv[1]), meta),
            veorq_u8(load_key_block(&key.iv[2]), meta),
            veorq_u8(load_key_block(&key.iv[3]), meta),
        ];
        (lanes, meta)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn aes_step(state: uint8x16_t, msg: uint8x16_t, rk: uint8x16_t) -> uint8x16_t {
        // ARMv8 `vaeseq_u8(state, msg)` computes `ShiftRows(SubBytes(state ^ msg))`;
        // `vaesmcq_u8` adds `MixColumns`, and `veorq_u8(..., rk)` mixes `round_key`.
        veorq_u8(vaesmcq_u8(vaeseq_u8(state, msg)), rk)
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn finalize(key: &TileHashKey, lanes: [uint8x16_t; 4], meta: uint8x16_t) -> TileHash {
        let zero = vdupq_n_u8(0);
        let fk0 = load_key_block(&key.final_keys[0]);
        let fk1 = load_key_block(&key.final_keys[1]);
        let fk2 = load_key_block(&key.final_keys[2]);
        let fk3 = load_key_block(&key.final_keys[3]);
        let fk4 = load_key_block(&key.final_keys[4]);
        let fk5 = load_key_block(&key.final_keys[5]);

        let s0 = aes_step(lanes[0], zero, fk0);
        let s1 = aes_step(lanes[1], zero, fk1);
        let s2 = aes_step(lanes[2], zero, fk2);
        let s3 = aes_step(lanes[3], zero, fk3);

        let t0 = aes_step(veorq_u8(s0, s1), zero, fk4);
        let t1 = aes_step(veorq_u8(s2, s3), zero, fk5);

        let mut h = veorq_u8(veorq_u8(t0, t1), meta);
        h = aes_step(h, zero, fk0);
        h = aes_step(h, zero, fk1);
        h = aes_step(h, zero, fk2);
        h = aes_step(h, zero, fk3);
        h = aes_step(h, zero, fk4);
        h = aes_step(h, zero, fk5);

        let mut out = [0u8; 16];
        // SAFETY: `out` is 16 writable bytes.
        unsafe { vst1q_u8(out.as_mut_ptr(), h) };
        out
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn alpha_lanes_all_opaque(
        aand0: uint8x16_t,
        aand1: uint8x16_t,
        alpha_mask: uint8x16_t,
    ) -> bool {
        let combined = vandq_u8(aand0, aand1);
        vmaxvq_u8(veorq_u8(vandq_u8(combined, alpha_mask), alpha_mask)) == 0
    }

    #[inline]
    #[target_feature(enable = "aes")]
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
        rk: uint8x16_t,
        alpha_mask: uint8x16_t,
        first_word: u32,
        first_px: uint8x16_t,
        lanes: &mut [uint8x16_t; 4],
        dacc: &mut uint8x16_t,
        aand0: &mut uint8x16_t,
        aand1: &mut uint8x16_t,
    ) {
        let mut s0 = lanes[0];
        let mut s1 = lanes[1];
        let mut s2 = lanes[2];
        let mut s3 = lanes[3];
        let mut cur_dacc = *dacc;
        let mut a0 = *aand0;
        let mut a1 = *aand1;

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
            let m0 = if HAS_ALPHA {
                r0
            } else {
                vorrq_u8(r0, alpha_mask)
            };
            let m1 = if HAS_ALPHA {
                r1
            } else {
                vorrq_u8(r1, alpha_mask)
            };
            let m2 = if HAS_ALPHA {
                r2
            } else {
                vorrq_u8(r2, alpha_mask)
            };
            let m3 = if HAS_ALPHA {
                r3
            } else {
                vorrq_u8(r3, alpha_mask)
            };
            if TRACK_SOLID {
                let d01 = vorrq_u8(veorq_u8(m0, first_px), veorq_u8(m1, first_px));
                let d23 = vorrq_u8(veorq_u8(m2, first_px), veorq_u8(m3, first_px));
                cur_dacc = vorrq_u8(cur_dacc, vorrq_u8(d01, d23));
            }
            if TRACK_OPAQUE {
                a0 = vandq_u8(a0, m0);
                a1 = vandq_u8(a1, m1);
                a0 = vandq_u8(a0, m2);
                a1 = vandq_u8(a1, m3);
            }
            s0 = aes_step(s0, m0, rk);
            s1 = aes_step(s1, m1, rk);
            s2 = aes_step(s2, m2, rk);
            s3 = aes_step(s3, m3, rk);
            off += 64;
        }

        if rem != 0 {
            let mut left = rem;
            if left >= 16 {
                // SAFETY: `off + 16 <= full64 + rem`.
                let r0 = unsafe {
                    let v = vld1q_u8(src_row.add(off));
                    if COPY {
                        vst1q_u8(dst_row.add(off), v);
                    }
                    v
                };
                let m0 = if HAS_ALPHA {
                    r0
                } else {
                    vorrq_u8(r0, alpha_mask)
                };
                if TRACK_SOLID {
                    cur_dacc = vorrq_u8(cur_dacc, veorq_u8(m0, first_px));
                }
                if TRACK_OPAQUE {
                    a0 = vandq_u8(a0, m0);
                }
                s0 = aes_step(s0, m0, rk);
                off += 16;
                left -= 16;

                if left >= 16 {
                    // SAFETY: `off + 16 <= full64 + rem`.
                    let r1 = unsafe {
                        let v = vld1q_u8(src_row.add(off));
                        if COPY {
                            vst1q_u8(dst_row.add(off), v);
                        }
                        v
                    };
                    let m1 = if HAS_ALPHA {
                        r1
                    } else {
                        vorrq_u8(r1, alpha_mask)
                    };
                    if TRACK_SOLID {
                        cur_dacc = vorrq_u8(cur_dacc, veorq_u8(m1, first_px));
                    }
                    if TRACK_OPAQUE {
                        a1 = vandq_u8(a1, m1);
                    }
                    s1 = aes_step(s1, m1, rk);
                    off += 16;
                    left -= 16;

                    if left >= 16 {
                        // SAFETY: `off + 16 <= full64 + rem`.
                        let r2 = unsafe {
                            let v = vld1q_u8(src_row.add(off));
                            if COPY {
                                vst1q_u8(dst_row.add(off), v);
                            }
                            v
                        };
                        let m2 = if HAS_ALPHA {
                            r2
                        } else {
                            vorrq_u8(r2, alpha_mask)
                        };
                        if TRACK_SOLID {
                            cur_dacc = vorrq_u8(cur_dacc, veorq_u8(m2, first_px));
                        }
                        if TRACK_OPAQUE {
                            a0 = vandq_u8(a0, m2);
                        }
                        s2 = aes_step(s2, m2, rk);
                        off += 16;
                        left -= 16;
                    }
                }
            }

            if left > 0 {
                debug_assert!(left < 16 && left.is_multiple_of(4));
                let mut tail_words = [0u32; 4];
                // SAFETY: `off + left == full64 + rem`, `left` is 4, 8, or 12.
                let (p0, p1, p2) = unsafe {
                    let p0 = src_row.add(off).cast::<u32>().read_unaligned();
                    tail_words[0] = p0;
                    if COPY {
                        dst_row.add(off).cast::<u32>().write_unaligned(p0);
                    }
                    let mut p1 = 0u32;
                    let mut p2 = 0u32;
                    if left >= 8 {
                        p1 = src_row.add(off + 4).cast::<u32>().read_unaligned();
                        tail_words[1] = p1;
                        if COPY {
                            dst_row.add(off + 4).cast::<u32>().write_unaligned(p1);
                        }
                        if left == 12 {
                            p2 = src_row.add(off + 8).cast::<u32>().read_unaligned();
                            tail_words[2] = p2;
                            if COPY {
                                dst_row.add(off + 8).cast::<u32>().write_unaligned(p2);
                            }
                        }
                    }
                    (p0, p1, p2)
                };
                if TRACK_SOLID || TRACK_OPAQUE {
                    let c0 = if HAS_ALPHA {
                        p0
                    } else {
                        p0 | XRGB_ALPHA_MASK_U32
                    };
                    let mut td = c0 ^ first_word;
                    let mut ta = c0;
                    if left >= 8 {
                        let c1 = if HAS_ALPHA {
                            p1
                        } else {
                            p1 | XRGB_ALPHA_MASK_U32
                        };
                        td |= c1 ^ first_word;
                        if TRACK_OPAQUE {
                            ta &= c1;
                        }
                        if left == 12 {
                            let c2 = if HAS_ALPHA {
                                p2
                            } else {
                                p2 | XRGB_ALPHA_MASK_U32
                            };
                            td |= c2 ^ first_word;
                            if TRACK_OPAQUE {
                                ta &= c2;
                            }
                        }
                    }
                    if TRACK_SOLID {
                        cur_dacc = vorrq_u8(cur_dacc, vreinterpretq_u8_u32(vdupq_n_u32(td)));
                    }
                    if TRACK_OPAQUE {
                        a0 = vandq_u8(a0, vreinterpretq_u8_u32(vdupq_n_u32(ta)));
                    }
                }

                // SAFETY: `tail_words` is 16 initialized bytes.
                let rt = unsafe { vld1q_u8(tail_words.as_ptr().cast::<u8>()) };
                let mt = if HAS_ALPHA {
                    rt
                } else {
                    vorrq_u8(rt, alpha_mask)
                };
                s3 = aes_step(s3, mt, rk);
            }
        }

        lanes[0] = s0;
        lanes[1] = s1;
        lanes[2] = s2;
        lanes[3] = s3;
        if TRACK_SOLID {
            *dacc = cur_dacc;
        }
        if TRACK_OPAQUE {
            *aand0 = a0;
            *aand1 = a1;
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "aes")]
    fn empty_rect_result(key: &TileHashKey, rect: TileRect) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta::EMPTY,
        }
    }

    macro_rules! a64_absorb_rows_fast {
        (
            $src_start:expr, $dst_start:expr, $n_rows:expr, $stride:expr,
            $full64:expr, $rem:expr, $has_alpha:expr, $copy:expr,
            $rk:expr, $alpha_mask:expr, $lanes:expr, $still_opaque:expr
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
                let mut aand0 = vdupq_n_u8(0xFF);
                let mut aand1 = vdupq_n_u8(0xFF);
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr
                                .add(crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride),
                            row_bytes,
                        );
                    }
                    absorb_row::<true, $copy, false, true>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $rk,
                        $alpha_mask,
                        0,
                        zero_px,
                        $lanes,
                        &mut dummy_dacc,
                        &mut aand0,
                        &mut aand1,
                    );
                    src_ptr = src_ptr.add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.add($stride);
                    }
                }
                alpha_lanes_all_opaque(aand0, aand1, $alpha_mask)
            } else {
                let mut dummy_a0 = vdupq_n_u8(0);
                let mut dummy_a1 = vdupq_n_u8(0);
                for ry in 0..n_rows {
                    if pf_rows && ry + crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD < n_rows
                    {
                        crate::filtering::prefetch::row_nta(
                            src_ptr
                                .add(crate::filtering::prefetch::COLD_FILL_ROW_LOOKAHEAD * $stride),
                            row_bytes,
                        );
                    }
                    absorb_row::<$has_alpha, $copy, false, false>(
                        src_ptr,
                        dst_ptr,
                        $full64,
                        $rem,
                        $rk,
                        $alpha_mask,
                        0,
                        zero_px,
                        $lanes,
                        &mut dummy_dacc,
                        &mut dummy_a0,
                        &mut dummy_a1,
                    );
                    src_ptr = src_ptr.add($stride);
                    if $copy {
                        dst_ptr = dst_ptr.add($stride);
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
            $rk:expr, $alpha_mask:expr, $first_word:expr, $lanes:expr,
            $still_opaque_in:expr
        ) => {{
            let mut src_ptr: *const u8 = $src_start;
            let mut dst_ptr: *mut u8 = $dst_start;
            let n_rows: usize = $n_rows;
            let first_word: u32 = $first_word;
            let first_px = vreinterpretq_u8_u32(vdupq_n_u32(first_word));
            let mut dacc = vdupq_n_u8(0);
            let mut aand0 = vdupq_n_u8(0xFF);
            let mut aand1 = vdupq_n_u8(0xFF);
            let mut ry = 0usize;
            let mut still_solid = true;
            let mut still_opaque: bool = $still_opaque_in;
            while ry < n_rows {
                absorb_row::<$has_alpha, $copy, true, $has_alpha>(
                    src_ptr,
                    dst_ptr,
                    $full64,
                    $rem,
                    $rk,
                    $alpha_mask,
                    first_word,
                    first_px,
                    $lanes,
                    &mut dacc,
                    &mut aand0,
                    &mut aand1,
                );
                src_ptr = src_ptr.add($stride);
                if $copy {
                    dst_ptr = dst_ptr.add($stride);
                }
                ry += 1;
                if vmaxvq_u8(dacc) != 0 {
                    still_solid = false;
                    if $has_alpha && still_opaque {
                        still_opaque = alpha_lanes_all_opaque(aand0, aand1, $alpha_mask);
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
                    $rk,
                    $alpha_mask,
                    $lanes,
                    still_opaque
                );
            }
            (still_solid, !$has_alpha || still_opaque)
        }};
    }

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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let rk = load_key_block(&key.round_key);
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
                rk,
                alpha_mask,
                first_word,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = w as usize * 4;
        let th = h as usize;
        let rk = load_key_block(&key.round_key);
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
                rk,
                alpha_mask,
                first_word,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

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
        let src_ptr_base = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let first_raw = unsafe { sh_ptr.cast_const().cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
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
                rk,
                alpha_mask,
                first_word,
                &mut lanes,
                still_opaque
            )
        };

        if copy_from_ry < th {
            // SAFETY: Caller guarantees `src_ptr_base` readable and `sh_ptr` writable
            // for rows `copy_from_ry..th`.
            let src_ptr = unsafe { src_ptr_base.add(copy_from_ry * stride) };
            let dst_ptr = unsafe { sh_ptr.add(copy_from_ry * stride) };
            let rem_rows = th - copy_from_ry;
            if still_solid {
                (still_solid, all_opaque) = unsafe {
                    a64_absorb_rows_solid_then_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true, rk,
                        alpha_mask, first_word, &mut lanes, all_opaque
                    )
                };
            } else {
                all_opaque = unsafe {
                    a64_absorb_rows_fast!(
                        src_ptr, dst_ptr, rem_rows, stride, full64, rem, HAS_ALPHA, true, rk,
                        alpha_mask, &mut lanes, all_opaque
                    )
                };
            }
        }

        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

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
        let src_ptr_base = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_ptr_base.add(off)
                };
                p.cast::<u32>().read_unaligned()
            }
        };
        let first_raw = unsafe { sh_ptr.cast_const().cast::<u32>().read_unaligned() };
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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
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
                rk,
                alpha_mask,
                &mut lanes,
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
                    rk,
                    alpha_mask,
                    &mut lanes,
                    all_opaque
                )
            };
        }
        TileHashResult {
            hash: finalize(key, lanes, meta),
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
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable
        // and `th > 0 && tw > 0`.
        let row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
        let (first_raw, mid_raw) = unsafe {
            (
                row_ptr.cast::<u32>().read_unaligned(),
                row_ptr
                    .add((th >> 1) * stride + (tw >> 1) * 4)
                    .cast::<u32>()
                    .read_unaligned(),
            )
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || unsafe {
                row_ptr
                    .add((th - 1) * stride + (tw - 1) * 4)
                    .cast::<u32>()
                    .read_unaligned()
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
            return unsafe {
                hash_rect_solid_candidate::<HAS_ALPHA>(key, row_ptr, stride, w_h, first_word)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes == full64 + rem`.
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
                rk,
                alpha_mask,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    /// # Safety
    /// Caller must verify CPU ARMv8 AES support and uphold
    /// [`super::copy_and_hash_rect_to_shadow`] bounds and exclusivity invariants.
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
        let src_ptr = unsafe { src_base.add(base_off) };
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let (first_raw, mid_raw) = unsafe {
            (
                src_ptr.cast::<u32>().read_unaligned(),
                src_ptr
                    .add((th >> 1) * stride + (tw >> 1) * 4)
                    .cast::<u32>()
                    .read_unaligned(),
            )
        };
        let (_, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || unsafe {
                src_ptr
                    .add((th - 1) * stride + (tw - 1) * 4)
                    .cast::<u32>()
                    .read_unaligned()
            });
        let w_h = (u64::from(rect.w) << 32) | u64::from(rect.h);
        if still_solid {
            // SAFETY: `src_ptr` readable and `sh_ptr` writable for `th` rows.
            return unsafe {
                copy_and_hash_solid_candidate::<HAS_ALPHA>(key, src_ptr, sh_ptr, stride, w_h)
            };
        }

        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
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
                rk,
                alpha_mask,
                &mut lanes,
                still_opaque
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta),
            meta: RectScanMeta {
                solid_px: None,
                all_opaque,
            },
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    unsafe fn load_hasher_lanes(h: &RowTileHasher) -> [uint8x16_t; 4] {
        // SAFETY: `h.lanes` is `[ [u64; 2]; 4 ]` (64 readable bytes).
        unsafe {
            [
                vld1q_u8(h.lanes[0].as_ptr().cast::<u8>()),
                vld1q_u8(h.lanes[1].as_ptr().cast::<u8>()),
                vld1q_u8(h.lanes[2].as_ptr().cast::<u8>()),
                vld1q_u8(h.lanes[3].as_ptr().cast::<u8>()),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    unsafe fn store_hasher_lanes(h: &mut RowTileHasher, lanes: [uint8x16_t; 4]) {
        // SAFETY: `h.lanes` is `[ [u64; 2]; 4 ]` (64 writable bytes).
        unsafe {
            vst1q_u8(h.lanes[0].as_mut_ptr().cast::<u8>(), lanes[0]);
            vst1q_u8(h.lanes[1].as_mut_ptr().cast::<u8>(), lanes[1]);
            vst1q_u8(h.lanes[2].as_mut_ptr().cast::<u8>(), lanes[2]);
            vst1q_u8(h.lanes[3].as_mut_ptr().cast::<u8>(), lanes[3]);
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "aes")]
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
        let rk = load_key_block(&key.round_key);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let row_bytes = cw * 4;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let (mut lanes, _) = init_lanes(key, meta_lo, meta_hi);

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let sh_ptr = unsafe { shadow_base.add(y0 * stride + x_bytes) };
        let first_raw = unsafe { sh_ptr.cast::<u32>().read_unaligned() };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_ry = absorbed_rows - 1;
        let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
        let probe_raw = unsafe {
            sh_ptr
                .add(probe_ry * stride + probe_rx * 4)
                .cast::<u32>()
                .read_unaligned()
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
                    rk,
                    alpha_mask,
                    first_word,
                    &mut lanes,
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
                    rk,
                    alpha_mask,
                    &mut lanes,
                    maybe_opaque
                )
            };
            (false, opq)
        };

        let mut out = RowTileHasher {
            lanes: [[0; 2]; 4],
            first_word,
            w: cw as u16,
            h: ch as u16,
            still_solid,
            still_opaque,
        };
        // SAFETY: `out.lanes` is valid for 64 bytes.
        unsafe { store_hasher_lanes(&mut out, lanes) };
        out
    }

    macro_rules! a64_absorb_one_hasher_row {
        ($has_alpha:expr, $copy:expr, $h:expr, $src_row:expr, $dst_row:expr, $rk:expr, $alpha_mask:expr) => {{
            let h: &mut RowTileHasher = $h;
            let src_row: *const u8 = $src_row;
            let dst_row: *mut u8 = $dst_row;
            let rk = $rk;
            let alpha_mask = $alpha_mask;
            let row_bytes = usize::from(h.w) * 4;
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let mut lanes = load_hasher_lanes(h);
            if !h.still_solid {
                let mut dummy_dacc = vdupq_n_u8(0);
                let zero_px = vdupq_n_u8(0);
                if $has_alpha && h.still_opaque {
                    let mut aand0 = vdupq_n_u8(0xFF);
                    let mut aand1 = vdupq_n_u8(0xFF);
                    absorb_row::<true, $copy, false, true>(
                        src_row,
                        dst_row,
                        full64,
                        rem,
                        rk,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut lanes,
                        &mut dummy_dacc,
                        &mut aand0,
                        &mut aand1,
                    );
                    h.still_opaque = alpha_lanes_all_opaque(aand0, aand1, alpha_mask);
                } else {
                    let mut dummy_a0 = vdupq_n_u8(0);
                    let mut dummy_a1 = vdupq_n_u8(0);
                    absorb_row::<$has_alpha, $copy, false, false>(
                        src_row,
                        dst_row,
                        full64,
                        rem,
                        rk,
                        alpha_mask,
                        0,
                        zero_px,
                        &mut lanes,
                        &mut dummy_dacc,
                        &mut dummy_a0,
                        &mut dummy_a1,
                    );
                }
            } else {
                let first_word = h.first_word;
                let first_px = vreinterpretq_u8_u32(vdupq_n_u32(first_word));
                let mut dacc = vdupq_n_u8(0);
                let mut aand0 = vdupq_n_u8(0xFF);
                let mut aand1 = vdupq_n_u8(0xFF);
                absorb_row::<$has_alpha, $copy, true, $has_alpha>(
                    src_row, dst_row, full64, rem, rk, alpha_mask, first_word, first_px,
                    &mut lanes, &mut dacc, &mut aand0, &mut aand1,
                );
                if vmaxvq_u8(dacc) != 0 {
                    h.still_solid = false;
                    if $has_alpha && h.still_opaque {
                        h.still_opaque = alpha_lanes_all_opaque(aand0, aand1, alpha_mask);
                    }
                }
            }
            store_hasher_lanes(h, lanes);
        }};
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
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
        let rk = load_key_block(&key.round_key);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base`.
        let src_row_base = unsafe { src_base.add(row_off) };
        // SAFETY: Caller validated row `y` exclusive bounds in `shadow_base`.
        let sh_row_base = unsafe { shadow_base.add(row_off) };

        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                    // SAFETY: Non-`Skip` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    unsafe {
                        a64_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            false,
                            h,
                            sh_row_base.cast_const().add(x_bytes),
                            ptr::null_mut(),
                            rk,
                            alpha_mask
                        );
                    }
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: `CopyAndAbsorb` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    unsafe {
                        a64_absorb_one_hasher_row!(
                            HAS_ALPHA,
                            true,
                            h,
                            src_row_base.add(x_bytes),
                            sh_row_base.add(x_bytes),
                            rk,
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
                    // SAFETY: Rows `0..absorbed_rows` are finalized in `shadow_base`.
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

    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let rk = load_key_block(&key.round_key);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base`.
            let src_row_base = unsafe { src_base.add(row_off) };
            // SAFETY: Caller validated `[y_start, y_end)` exclusive bounds in `shadow_base`.
            let sh_row_base = unsafe { shadow_base.add(row_off) };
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
                        rk,
                        alpha_mask
                    );
                }
                x += cw;
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn finish_band_hashers(
        key: &TileHashKey,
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
            // SAFETY: `h.lanes` is initialized and ARMv8 AES is active.
            let lanes = unsafe { load_hasher_lanes(h) };
            let (meta_lo, meta_hi) = leaf_meta(u32::from(h.w), u32::from(h.h));
            let meta = load_key_block(&[meta_lo, meta_hi]);
            let res = TileHashResult {
                hash: finalize(key, lanes, meta),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: `slot_base + qx` is exclusively owned by this worker.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }

    /// # Safety
    /// Caller must verify CPU ARMv8 AES support and uphold
    /// [`super::hash_rect_only_from_shadow`] bounds invariants.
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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return finalize(key, lanes, meta);
        }
        let rk = load_key_block(&key.round_key);
        let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let mut dummy0 = vdupq_n_u8(0);
        let mut dummy1 = vdupq_n_u8(0);
        let mut dummy2 = vdupq_n_u8(0);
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
                    rk,
                    alpha_mask,
                    0,
                    zero_px,
                    &mut lanes,
                    &mut dummy0,
                    &mut dummy1,
                    &mut dummy2,
                );
                row_ptr = row_ptr.add(stride);
            }
        }
        finalize(key, lanes, meta)
    }

    /// # Safety
    /// Caller must verify CPU ARMv8 AES support.
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let (meta_lo, meta_hi) = parent_meta(w, h, quad_hashes.len());
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let rk = load_key_block(&key.round_key);
        for (lane, qh) in lanes.iter_mut().zip(quad_hashes.iter()) {
            // SAFETY: `TileHash` is `[u8; 16]`.
            let q = unsafe { vld1q_u8(qh.as_ptr()) };
            *lane = aes_step(*lane, q, rk);
        }
        finalize(key, lanes, meta)
    }
}

/// Always-compiled portable 128-bit keyed fallback (used on CPUs without
/// hardware AES, under Miri, and exercised directly in unit tests).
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
    use super::XRGB_ALPHA_MASK_U32;
    use super::XRGB_ALPHA_MASK_U64;
    use super::leaf_meta;
    use super::parent_meta;
    use super::probe_three_pixels;
    use crate::serialization::framing::TileRect;

    const P_K0: u64 = 0xA076_1D64_78BD_642F;
    const P_K1: u64 = 0xE703_7ED1_A0B4_28DB;
    const P_K2: u64 = 0x8EBC_6AF0_9C88_C6E3;
    const P_K3: u64 = 0x5899_65CC_7537_4CC3;

    #[inline(always)]
    fn mum(a: u64, b: u64) -> u64 {
        let p = u128::from(a).wrapping_mul(u128::from(b));
        (p as u64) ^ ((p >> 64) as u64)
    }

    #[inline(always)]
    fn step(s: u64, lo: u64, hi: u64, rk0: u64, rk1: u64) -> u64 {
        let m0 = mum(s ^ lo ^ rk0, (hi ^ rk1 ^ P_K0) | 1);
        let m1 = mum(m0 ^ hi, P_K1);
        m1.wrapping_add(s.rotate_left(29) ^ lo)
    }

    #[inline(always)]
    pub(super) fn init_lanes(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> [u64; 4] {
        [
            key.iv[0][0] ^ key.iv[0][1].rotate_left(17) ^ meta_lo,
            key.iv[1][0] ^ key.iv[1][1].rotate_left(23) ^ meta_hi,
            key.iv[2][0] ^ key.iv[2][1].rotate_left(31) ^ meta_lo.wrapping_add(P_K2),
            key.iv[3][0] ^ key.iv[3][1].rotate_left(41) ^ meta_hi.wrapping_add(P_K3),
        ]
    }

    #[inline(always)]
    fn finalize(key: &TileHashKey, lanes: [u64; 4], meta_lo: u64, meta_hi: u64) -> TileHash {
        let s0 = mum(
            lanes[0] ^ key.final_keys[0][0],
            (key.final_keys[0][1] ^ P_K0) | 1,
        );
        let s1 = mum(
            lanes[1] ^ key.final_keys[1][0],
            (key.final_keys[1][1] ^ P_K1) | 1,
        );
        let s2 = mum(
            lanes[2] ^ key.final_keys[2][0],
            (key.final_keys[2][1] ^ P_K2) | 1,
        );
        let s3 = mum(
            lanes[3] ^ key.final_keys[3][0],
            (key.final_keys[3][1] ^ P_K3) | 1,
        );

        let mut h0 = (s0 ^ s2 ^ meta_lo).wrapping_add(key.final_keys[4][0]);
        let mut h1 = (s1 ^ s3 ^ meta_hi).wrapping_add(key.final_keys[4][1]);

        for &(fk0, fk1) in &[
            (key.final_keys[0][0], key.final_keys[1][1]),
            (key.final_keys[2][0], key.final_keys[3][1]),
            (key.final_keys[4][0], key.final_keys[4][1]),
            (key.final_keys[5][0], key.final_keys[5][1]),
        ] {
            let p0 = u128::from(h0 ^ fk0).wrapping_mul(u128::from(P_K0));
            let p1 = u128::from(h1 ^ fk1).wrapping_mul(u128::from(P_K1));
            let nh0 = ((p0 as u64) ^ ((p1 >> 64) as u64)).wrapping_add(h1.rotate_left(27));
            let nh1 = ((p1 as u64) ^ ((p0 >> 64) as u64)).wrapping_add(h0.rotate_left(31));
            h0 = nh0 ^ (nh0 >> 33);
            h1 = nh1 ^ (nh1 >> 29);
        }

        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&h0.to_le_bytes());
        out[8..].copy_from_slice(&h1.to_le_bytes());
        out
    }

    #[inline(always)]
    fn dup_u32_to_u64(word: u32) -> u64 {
        (u64::from(word) << 32) | u64::from(word)
    }

    #[inline(always)]
    unsafe fn load_and_maybe_copy_16<const HAS_ALPHA: bool, const COPY: bool>(
        src: *const u8,
        dst: *mut u8,
    ) -> (u64, u64) {
        // SAFETY: Caller guarantees `src` is readable for 16 bytes, and when
        // `COPY` is `true`, `dst` is writable for 16 bytes.
        let (r0, r1) = unsafe {
            let r0 = src.cast::<u64>().read_unaligned();
            let r1 = src.add(8).cast::<u64>().read_unaligned();
            if COPY {
                dst.cast::<u64>().write_unaligned(r0);
                dst.add(8).cast::<u64>().write_unaligned(r1);
            }
            (r0, r1)
        };
        if HAS_ALPHA {
            (r0, r1)
        } else {
            (r0 | XRGB_ALPHA_MASK_U64, r1 | XRGB_ALPHA_MASK_U64)
        }
    }

    #[inline(always)]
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
        rk0: u64,
        rk1: u64,
        first_word: u32,
        first_pair: u64,
        lanes: &mut [u64; 4],
        diff_acc: &mut u64,
        alpha_and: &mut u64,
    ) {
        let mut s0 = lanes[0];
        let mut s1 = lanes[1];
        let mut s2 = lanes[2];
        let mut s3 = lanes[3];
        let mut dacc = *diff_acc;
        let mut aand = *alpha_and;

        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds.
            unsafe {
                let (m0l, m0h) =
                    load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row.add(off), dst_row.add(off));
                let (m1l, m1h) = load_and_maybe_copy_16::<HAS_ALPHA, COPY>(
                    src_row.add(off + 16),
                    dst_row.add(off + 16),
                );
                let (m2l, m2h) = load_and_maybe_copy_16::<HAS_ALPHA, COPY>(
                    src_row.add(off + 32),
                    dst_row.add(off + 32),
                );
                let (m3l, m3h) = load_and_maybe_copy_16::<HAS_ALPHA, COPY>(
                    src_row.add(off + 48),
                    dst_row.add(off + 48),
                );
                if TRACK_SOLID {
                    dacc |= (m0l ^ first_pair)
                        | (m0h ^ first_pair)
                        | (m1l ^ first_pair)
                        | (m1h ^ first_pair)
                        | (m2l ^ first_pair)
                        | (m2h ^ first_pair)
                        | (m3l ^ first_pair)
                        | (m3h ^ first_pair);
                }
                if TRACK_OPAQUE {
                    aand &= m0l & m0h & m1l & m1h & m2l & m2h & m3l & m3h;
                }
                s0 = step(s0, m0l, m0h, rk0, rk1);
                s1 = step(s1, m1l, m1h, rk0, rk1);
                s2 = step(s2, m2l, m2h, rk0, rk1);
                s3 = step(s3, m3l, m3h, rk0, rk1);
            }
            off += 64;
        }

        if rem != 0 {
            let mut left = rem;
            if left >= 16 {
                // SAFETY: `off + 16 <= full64 + rem`.
                let (ml, mh) = unsafe {
                    load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row.add(off), dst_row.add(off))
                };
                if TRACK_SOLID {
                    dacc |= (ml ^ first_pair) | (mh ^ first_pair);
                }
                if TRACK_OPAQUE {
                    aand &= ml & mh;
                }
                s0 = step(s0, ml, mh, rk0, rk1);
                off += 16;
                left -= 16;

                if left >= 16 {
                    // SAFETY: `off + 16 <= full64 + rem`.
                    let (ml, mh) = unsafe {
                        load_and_maybe_copy_16::<HAS_ALPHA, COPY>(
                            src_row.add(off),
                            dst_row.add(off),
                        )
                    };
                    if TRACK_SOLID {
                        dacc |= (ml ^ first_pair) | (mh ^ first_pair);
                    }
                    if TRACK_OPAQUE {
                        aand &= ml & mh;
                    }
                    s1 = step(s1, ml, mh, rk0, rk1);
                    off += 16;
                    left -= 16;

                    if left >= 16 {
                        // SAFETY: `off + 16 <= full64 + rem`.
                        let (ml, mh) = unsafe {
                            load_and_maybe_copy_16::<HAS_ALPHA, COPY>(
                                src_row.add(off),
                                dst_row.add(off),
                            )
                        };
                        if TRACK_SOLID {
                            dacc |= (ml ^ first_pair) | (mh ^ first_pair);
                        }
                        if TRACK_OPAQUE {
                            aand &= ml & mh;
                        }
                        s2 = step(s2, ml, mh, rk0, rk1);
                        off += 16;
                        left -= 16;
                    }
                }
            }

            if left > 0 {
                debug_assert!(left < 16 && left.is_multiple_of(4));
                let mut tail = [0u8; 16];
                let mut td = 0u32;
                let mut ta = u32::MAX;
                // SAFETY: `off + left == full64 + rem`, `left` is 4, 8, or 12.
                unsafe {
                    let p0 = src_row.add(off).cast::<[u8; 4]>().read();
                    tail[0..4].copy_from_slice(&p0);
                    if COPY {
                        dst_row.add(off).cast::<[u8; 4]>().write(p0);
                    }
                    if TRACK_SOLID || TRACK_OPAQUE {
                        let c0 = u32::from_ne_bytes(p0)
                            | if HAS_ALPHA { 0 } else { XRGB_ALPHA_MASK_U32 };
                        td |= c0 ^ first_word;
                        if TRACK_OPAQUE {
                            ta &= c0;
                        }
                    }
                    if left >= 8 {
                        let p1 = src_row.add(off + 4).cast::<[u8; 4]>().read();
                        tail[4..8].copy_from_slice(&p1);
                        if COPY {
                            dst_row.add(off + 4).cast::<[u8; 4]>().write(p1);
                        }
                        if TRACK_SOLID || TRACK_OPAQUE {
                            let c1 = u32::from_ne_bytes(p1)
                                | if HAS_ALPHA { 0 } else { XRGB_ALPHA_MASK_U32 };
                            td |= c1 ^ first_word;
                            if TRACK_OPAQUE {
                                ta &= c1;
                            }
                        }
                        if left == 12 {
                            let p2 = src_row.add(off + 8).cast::<[u8; 4]>().read();
                            tail[8..12].copy_from_slice(&p2);
                            if COPY {
                                dst_row.add(off + 8).cast::<[u8; 4]>().write(p2);
                            }
                            if TRACK_SOLID || TRACK_OPAQUE {
                                let c2 = u32::from_ne_bytes(p2)
                                    | if HAS_ALPHA { 0 } else { XRGB_ALPHA_MASK_U32 };
                                td |= c2 ^ first_word;
                                if TRACK_OPAQUE {
                                    ta &= c2;
                                }
                            }
                        }
                    }
                }
                if TRACK_SOLID {
                    dacc |= u64::from(td);
                }
                if TRACK_OPAQUE {
                    aand &= dup_u32_to_u64(ta);
                }

                let mut lo = u64::from_ne_bytes(tail[..8].try_into().unwrap());
                let mut hi = u64::from_ne_bytes(tail[8..].try_into().unwrap());
                if !HAS_ALPHA {
                    lo |= XRGB_ALPHA_MASK_U64;
                    hi |= XRGB_ALPHA_MASK_U64;
                }
                s3 = step(s3, lo, hi, rk0, rk1);
            }
        }

        lanes[0] = s0;
        lanes[1] = s1;
        lanes[2] = s2;
        lanes[3] = s3;
        if TRACK_SOLID {
            *diff_acc = dacc;
        }
        if TRACK_OPAQUE {
            *alpha_and = aand;
        }
    }

    #[inline(always)]
    unsafe fn absorb_rows_phased<const HAS_ALPHA: bool, const COPY: bool>(
        mut src_ptr: *const u8,
        mut dst_ptr: *mut u8,
        n_rows: usize,
        stride: usize,
        full64: usize,
        rem: usize,
        rk0: u64,
        rk1: u64,
        first_word: u32,
        first_pair: u64,
        lanes: &mut [u64; 4],
        mut still_solid: bool,
        mut still_opaque: bool,
    ) -> (bool, bool) {
        let mut ry = 0usize;
        if still_solid {
            let mut diff_acc = 0u64;
            let mut alpha_and = u64::MAX;
            while ry < n_rows {
                // SAFETY: Caller guarantees `src_ptr` readable and (when `COPY`)
                // `dst_ptr` writable for `full64 + rem` bytes across `n_rows`.
                unsafe {
                    absorb_row::<HAS_ALPHA, COPY, true, HAS_ALPHA>(
                        src_ptr,
                        dst_ptr,
                        full64,
                        rem,
                        rk0,
                        rk1,
                        first_word,
                        first_pair,
                        lanes,
                        &mut diff_acc,
                        &mut alpha_and,
                    );
                    src_ptr = src_ptr.add(stride);
                    if COPY {
                        dst_ptr = dst_ptr.add(stride);
                    }
                }
                ry += 1;
                if diff_acc != 0 {
                    still_solid = false;
                    if HAS_ALPHA && still_opaque {
                        still_opaque = (alpha_and & XRGB_ALPHA_MASK_U64) == XRGB_ALPHA_MASK_U64;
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
                            full64,
                            rem,
                            rk0,
                            rk1,
                            0,
                            0,
                            lanes,
                            &mut dummy_diff,
                            &mut alpha_and,
                        );
                        src_ptr = src_ptr.add(stride);
                        if COPY {
                            dst_ptr = dst_ptr.add(stride);
                        }
                    }
                    ry += 1;
                }
                still_opaque = (alpha_and & XRGB_ALPHA_MASK_U64) == XRGB_ALPHA_MASK_U64;
            } else {
                let mut dummy_alpha = u64::MAX;
                while ry < n_rows {
                    // SAFETY: Remaining rows lie within caller-validated bounds.
                    unsafe {
                        absorb_row::<HAS_ALPHA, COPY, false, false>(
                            src_ptr,
                            dst_ptr,
                            full64,
                            rem,
                            rk0,
                            rk1,
                            0,
                            0,
                            lanes,
                            &mut dummy_diff,
                            &mut dummy_alpha,
                        );
                        src_ptr = src_ptr.add(stride);
                        if COPY {
                            dst_ptr = dst_ptr.add(stride);
                        }
                    }
                    ry += 1;
                }
            }
        }
        (still_solid, !HAS_ALPHA || still_opaque)
    }

    #[inline(never)]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHashResult {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut lanes = init_lanes(key, meta_lo, meta_hi);
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return TileHashResult {
                hash: finalize(key, lanes, meta_lo, meta_hi),
                meta: RectScanMeta::EMPTY,
            };
        }
        let [rk0, rk1] = key.round_key;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable
        // and `th > 0 && tw > 0`.
        let row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
        let (first_raw, mid_raw) = unsafe {
            (
                u32::from_ne_bytes(row_ptr.cast::<[u8; 4]>().read()),
                u32::from_ne_bytes(
                    row_ptr
                        .add((th >> 1) * stride + (tw >> 1) * 4)
                        .cast::<[u8; 4]>()
                        .read(),
                ),
            )
        };
        let (first_word, still_solid, still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || unsafe {
                u32::from_ne_bytes(
                    row_ptr
                        .add((th - 1) * stride + (tw - 1) * 4)
                        .cast::<[u8; 4]>()
                        .read(),
                )
            });
        let first_pair = dup_u32_to_u64(first_word);
        // SAFETY: `row_ptr` is readable for `th` rows of `row_bytes`.
        let (solid, all_opaque) = unsafe {
            absorb_rows_phased::<HAS_ALPHA, false>(
                row_ptr,
                ptr::null_mut(),
                th,
                stride,
                full64,
                rem,
                rk0,
                rk1,
                first_word,
                first_pair,
                &mut lanes,
                still_solid,
                still_opaque,
            )
        };
        TileHashResult {
            hash: finalize(key, lanes, meta_lo, meta_hi),
            meta: RectScanMeta {
                solid_px: solid.then(|| first_word.to_ne_bytes()),
                all_opaque,
            },
        }
    }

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
        let mut lanes = init_lanes(key, meta_lo, meta_hi);
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return TileHashResult {
                hash: finalize(key, lanes, meta_lo, meta_hi),
                meta: RectScanMeta::EMPTY,
            };
        }
        let [rk0, rk1] = key.round_key;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let x_bytes = rect.x as usize * 4;
        let y0 = rect.y as usize;
        let base_off = y0 * stride + x_bytes;

        // SAFETY: Caller guarantees `shadow_base` rows `0..copy_from_ry`
        // are initialized and readable for `row_bytes`, and `src_base` rows
        // `copy_from_ry..th` are readable for `row_bytes`.
        let sh_ptr = unsafe { shadow_base.add(base_off) };
        let read_probe = |ry: usize, rx: usize| -> u32 {
            let off = ry * stride + rx * 4;
            unsafe {
                let p = if ry < copy_from_ry {
                    sh_ptr.cast_const().add(off)
                } else {
                    src_base.add(base_off + off)
                };
                u32::from_ne_bytes(p.cast::<[u8; 4]>().read())
            }
        };
        let (first_word, mut still_solid, mut still_opaque) =
            probe_three_pixels::<HAS_ALPHA>(read_probe(0, 0), read_probe(th >> 1, tw >> 1), || {
                read_probe(th - 1, tw - 1)
            });
        let first_pair = dup_u32_to_u64(first_word);

        if copy_from_ry > 0 {
            // SAFETY: `sh_ptr` is initialized and readable for `copy_from_ry` rows.
            (still_solid, still_opaque) = unsafe {
                absorb_rows_phased::<HAS_ALPHA, false>(
                    sh_ptr.cast_const(),
                    ptr::null_mut(),
                    copy_from_ry,
                    stride,
                    full64,
                    rem,
                    rk0,
                    rk1,
                    first_word,
                    first_pair,
                    &mut lanes,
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
                    src_base.add(base_off + copy_from_ry * stride),
                    sh_ptr.add(copy_from_ry * stride),
                    th - copy_from_ry,
                    stride,
                    full64,
                    rem,
                    rk0,
                    rk1,
                    first_word,
                    first_pair,
                    &mut lanes,
                    still_solid,
                    still_opaque,
                )
            };
        }
        TileHashResult {
            hash: finalize(key, lanes, meta_lo, meta_hi),
            meta: RectScanMeta {
                solid_px: still_solid.then(|| first_word.to_ne_bytes()),
                all_opaque: !HAS_ALPHA || still_opaque,
            },
        }
    }

    #[cold]
    #[inline(never)]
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
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let mut lanes = init_lanes(key, meta_lo, meta_hi);
        let [rk0, rk1] = key.round_key;

        // SAFETY: Caller guarantees `absorbed_rows > 0`, `cw > 0`, and
        // `[y0..y0 + absorbed_rows)` is readable for `row_bytes` at `x_bytes`.
        let sh_ptr = unsafe { shadow_base.add(y0 * stride + x_bytes) };
        let first_raw = unsafe { u32::from_ne_bytes(sh_ptr.cast::<[u8; 4]>().read()) };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let probe_ry = absorbed_rows - 1;
        let probe_rx = if absorbed_rows > 1 { cw >> 1 } else { cw - 1 };
        let probe_raw = unsafe {
            u32::from_ne_bytes(
                sh_ptr
                    .add(probe_ry * stride + probe_rx * 4)
                    .cast::<[u8; 4]>()
                    .read(),
            )
        };
        let probe_word = if HAS_ALPHA {
            probe_raw
        } else {
            probe_raw | XRGB_ALPHA_MASK_U32
        };
        let maybe_solid = first_word == probe_word;
        let maybe_opaque =
            !HAS_ALPHA || ((first_word & probe_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32);
        let first_pair = dup_u32_to_u64(first_word);

        // SAFETY: `sh_ptr` is readable for `absorbed_rows` rows of `row_bytes`.
        let (still_solid, still_opaque) = unsafe {
            absorb_rows_phased::<HAS_ALPHA, false>(
                sh_ptr,
                ptr::null_mut(),
                absorbed_rows,
                stride,
                full64,
                rem,
                rk0,
                rk1,
                first_word,
                first_pair,
                &mut lanes,
                maybe_solid,
                maybe_opaque,
            )
        };

        RowTileHasher {
            lanes: [[lanes[0], 0], [lanes[1], 0], [lanes[2], 0], [lanes[3], 0]],
            first_word,
            w: cw as u16,
            h: ch as u16,
            still_solid,
            still_opaque,
        }
    }

    #[inline(always)]
    unsafe fn absorb_one_hasher_row<const HAS_ALPHA: bool, const COPY: bool>(
        h: &mut RowTileHasher,
        src_row: *const u8,
        dst_row: *mut u8,
        rk0: u64,
        rk1: u64,
    ) {
        let row_bytes = usize::from(h.w) * 4;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let mut lanes = [h.lanes[0][0], h.lanes[1][0], h.lanes[2][0], h.lanes[3][0]];
        let first_pair = dup_u32_to_u64(h.first_word);
        // SAFETY: Caller guarantees `src_row` readable and (when `COPY`) `dst_row` writable.
        let (still_solid, still_opaque) = unsafe {
            absorb_rows_phased::<HAS_ALPHA, COPY>(
                src_row,
                dst_row,
                1,
                0,
                full64,
                rem,
                rk0,
                rk1,
                h.first_word,
                first_pair,
                &mut lanes,
                h.still_solid,
                h.still_opaque,
            )
        };
        h.lanes = [[lanes[0], 0], [lanes[1], 0], [lanes[2], 0], [lanes[3], 0]];
        h.still_solid = still_solid;
        h.still_opaque = still_opaque;
    }

    #[inline(never)]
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
        let [rk0, rk1] = key.round_key;
        let row_off = y * stride;
        let absorbed_rows = (y - y0) + 1;
        // SAFETY: Caller validated row `y` bounds in `src_base`.
        let src_row_base = unsafe { src_base.add(row_off) };
        // SAFETY: Caller validated row `y` exclusive bounds in `shadow_base`.
        let sh_row_base = unsafe { shadow_base.add(row_off) };

        let mut x = 0usize;
        for (act, slot_h) in actions.iter_mut().zip(hashers.iter_mut()) {
            let cw = (width - x).min(SUBTILE_W);
            let x_bytes = x * 4;
            match *act {
                BandRowAction::Skip => {},
                BandRowAction::AbsorbShadow | BandRowAction::AbsorbShadowThenFull => {
                    if *act == BandRowAction::AbsorbShadowThenFull {
                        *act = BandRowAction::CopyAndAbsorb;
                    }
                    // SAFETY: Non-`Skip` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    unsafe {
                        absorb_one_hasher_row::<HAS_ALPHA, false>(
                            h,
                            sh_row_base.cast_const().add(x_bytes),
                            ptr::null_mut(),
                            rk0,
                            rk1,
                        );
                    }
                },
                BandRowAction::CopyAndAbsorb => {
                    // SAFETY: `CopyAndAbsorb` guarantees `slot_h` is initialized.
                    let h = unsafe { slot_h.assume_init_mut() };
                    unsafe {
                        absorb_one_hasher_row::<HAS_ALPHA, true>(
                            h,
                            src_row_base.add(x_bytes),
                            sh_row_base.add(x_bytes),
                            rk0,
                            rk1,
                        );
                    }
                },
                BandRowAction::StartAbsorb | BandRowAction::StartFull => {
                    let next = if *act == BandRowAction::StartFull {
                        BandRowAction::CopyAndAbsorb
                    } else {
                        BandRowAction::AbsorbShadow
                    };
                    // SAFETY: Rows `0..absorbed_rows` are finalized in `shadow_base`.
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

    #[inline(never)]
    pub(super) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        src_base: *const u8,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y_start: usize,
        y_end: usize,
        hashers: &mut [MaybeUninit<RowTileHasher>],
    ) {
        let [rk0, rk1] = key.round_key;
        for y in y_start..y_end {
            let row_off = y * stride;
            // SAFETY: Caller validated `[y_start, y_end)` bounds in `src_base`.
            let src_row_base = unsafe { src_base.add(row_off) };
            // SAFETY: Caller validated `[y_start, y_end)` exclusive bounds in `shadow_base`.
            let sh_row_base = unsafe { shadow_base.add(row_off) };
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
                        rk0,
                        rk1,
                    );
                }
                x += cw;
            }
        }
    }

    #[inline(never)]
    pub(super) unsafe fn finish_band_hashers(
        key: &TileHashKey,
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
            let lanes = [h.lanes[0][0], h.lanes[1][0], h.lanes[2][0], h.lanes[3][0]];
            let (meta_lo, meta_hi) = leaf_meta(u32::from(h.w), u32::from(h.h));
            let res = TileHashResult {
                hash: finalize(key, lanes, meta_lo, meta_hi),
                meta: RectScanMeta {
                    solid_px: h.still_solid.then(|| h.first_word.to_ne_bytes()),
                    all_opaque: h.still_opaque,
                },
            };
            // SAFETY: `slot_base + qx` is exclusively owned by this worker.
            unsafe { scans.write(slot_base + qx, res) };
        }
    }

    #[inline(never)]
    pub(super) unsafe fn hash_rect_only_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut lanes = init_lanes(key, meta_lo, meta_hi);
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let row_bytes = tw * 4;
        if th == 0 || row_bytes == 0 {
            return finalize(key, lanes, meta_lo, meta_hi);
        }
        let [rk0, rk1] = key.round_key;
        let full64 = row_bytes & !63;
        let rem = row_bytes & 63;
        let mut dummy_diff = 0u64;
        let mut dummy_alpha = u64::MAX;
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
                    rk0,
                    rk1,
                    0,
                    0,
                    &mut lanes,
                    &mut dummy_diff,
                    &mut dummy_alpha,
                );
                row_ptr = row_ptr.add(stride);
            }
        }
        finalize(key, lanes, meta_lo, meta_hi)
    }

    pub(super) fn combine_quad_hashes(
        key: &TileHashKey,
        w: u32,
        h: u32,
        quad_hashes: &[TileHash],
    ) -> TileHash {
        let (meta_lo, meta_hi) = parent_meta(w, h, quad_hashes.len());
        let mut lanes = init_lanes(key, meta_lo, meta_hi);
        let [rk0, rk1] = key.round_key;
        for (lane, qh) in lanes.iter_mut().zip(quad_hashes.iter()) {
            let lo = u64::from_ne_bytes(qh[..8].try_into().unwrap());
            let hi = u64::from_ne_bytes(qh[8..].try_into().unwrap());
            *lane = step(*lane, lo, hi, rk0, rk1);
        }
        finalize(key, lanes, meta_lo, meta_hi)
    }
}

/// Computes only the keyed 128-bit digest of `rect` inside `shadow_base` (no
/// solid/opaque tracking or 3-point probing).
///
/// # Safety
/// `shadow_base` must be readable for `(rect.y + rect.h) * stride` bytes and
/// `(rect.x + rect.w) * 4 <= stride`, with no concurrent mutable writes to
/// `rect`'s pixels.
#[inline]
pub(crate) unsafe fn hash_rect_only_from_shadow<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    shadow_base: *const u8,
    stride: usize,
    rect: TileRect,
) -> TileHash {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified `avx512f + avx512bw + avx512vl + vaes + aes`;
            // caller upholds bounds invariants.
            return unsafe {
                x86_vaes::hash_rect_only_raw::<HAS_ALPHA>(key, shadow_base, stride, rect)
            };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified AES-NI; caller upholds bounds invariants.
            return unsafe {
                x86_aes::hash_rect_only_raw::<HAS_ALPHA>(key, shadow_base, stride, rect)
            };
        },
        _ => {},
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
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
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let row_bytes = tw * 4;
    if th > 0 && row_bytes > 0 {
        let last_end = (rect.y as usize + th - 1) * stride + rect.x as usize * 4 + row_bytes;
        assert!(last_end <= src.len());
    }
    let base = src.ptr();
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES; `src` bounds checked above.
            return unsafe { x86_vaes::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect) };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified AES-NI; `src` bounds checked above.
            return unsafe { x86_aes::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect) };
        },
        _ => {},
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; `src` bounds checked above.
        return unsafe { aarch64_aes::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect) };
    }
    // SAFETY: `src` bounds checked above.
    unsafe { portable::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect) }
}

/// Computes the keyed 128-bit digest and in-register pixel scan metadata of
/// `rect` inside `shadow_base` (row stride `stride` bytes), normalizing byte 3
/// (`X`) to `0xFF` in-register when `!HAS_ALPHA` so arbitrary `Xrgb8888`
/// padding never causes false misses.
///
/// # Safety
/// `shadow_base` must be readable for `(rect.y + rect.h) * stride` bytes and
/// `(rect.x + rect.w) * 4 <= stride`, with no concurrent mutable writes to
/// `rect`'s pixels.
#[inline]
pub(crate) unsafe fn hash_rect_from_shadow<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    shadow_base: *const u8,
    stride: usize,
    rect: TileRect,
) -> TileHashResult {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES; caller upholds bounds invariants.
            return unsafe { x86_vaes::hash_rect_raw::<HAS_ALPHA>(key, shadow_base, stride, rect) };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified AES-NI; caller upholds bounds invariants.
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
/// digest plus in-register [`RectScanMeta`] directly from registers without any
/// intermediate buffer.
///
/// Stores exact raw bytes from `src` into `shadow_base`, while masking byte 3
/// (`X`) to `0xFF` in-register for the digest and uniformity check when
/// `!HAS_ALPHA`.
///
/// # Safety
/// `shadow_base` must be exclusively writable for `rect` across `(rect.y +
/// rect.h) * stride` bytes with `(rect.x + rect.w) * 4 <= stride`, disjoint
/// from `src`, `copy_from_ry <= rect.h as usize`, and rows `[0..copy_from_ry)`
/// must already be initialized (rows `[copy_from_ry..rect.h)` may be
/// uninitialized spare capacity).
#[inline]
pub(crate) unsafe fn copy_and_hash_rect_to_shadow<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src: BufferPointer<u8>,
    shadow_base: *mut u8,
    stride: usize,
    rect: TileRect,
    copy_from_ry: usize,
) -> TileHashResult {
    let th = rect.h as usize;
    let row_bytes = rect.w as usize * 4;
    debug_assert!(copy_from_ry <= th);
    if copy_from_ry >= th {
        // SAFETY: All `th` rows are already finalized in `shadow_base`.
        return unsafe {
            hash_rect_from_shadow::<HAS_ALPHA>(key, shadow_base.cast_const(), stride, rect)
        };
    }
    if row_bytes > 0 {
        let last_end = (rect.y as usize + th - 1) * stride + rect.x as usize * 4 + row_bytes;
        assert!(last_end <= src.len());
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES; `src` bounds checked above;
            // caller upholds `shadow_base` bounds and exclusivity invariants.
            return unsafe {
                x86_vaes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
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
            // SAFETY: `TIER_AES` verified AES-NI; `src` bounds checked above;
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

/// Computes the keyed 128-bit digest and in-register pixel scan metadata of
/// `rect` read through [`BufferPointer`] via raw loads (never creating `&[u8]`
/// over shared memory).
#[inline]
pub(crate) fn hash_rect_from_ptr<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
) -> TileHashResult {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if th > 0 && tw > 0 {
        let last_end = (y0 + th - 1) * stride_px + x0 + tw;
        assert!(last_end <= aos.len());
    }
    let stride = stride_px * 4;
    let base = aos.ptr().cast::<u8>();
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES; `aos` bounds validated above.
            return unsafe { x86_vaes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect) };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified AES-NI; `aos` bounds validated above.
            return unsafe { x86_aes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect) };
        },
        _ => {},
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; `aos` bounds validated above.
        return unsafe { aarch64_aes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect) };
    }
    // SAFETY: `aos` bounds validated above.
    unsafe { portable::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect) }
}

/// Processes one horizontal row `y` of active/starting quadrant hashers inside
/// a `RowBand2D`, absorbing L1d-hot `shadow` rows for still-diffing quadrants,
/// copying+absorbing `src -> shadow` linearly in-register for `bbox.full`
/// quadrants, and initializing newly triggered quadrants from L2-hot `shadow`
/// rows `0..=(y - y0)`.
///
/// # Safety
/// `shadow_base` must be exclusively writable for `[y0, y0 + ch)` across
/// `width * 4 <= stride` bytes, disjoint from `src`, `actions.len() ==
/// hashers.len() == width.div_ceil(SUBTILE_W)`, and every non-`Skip`/non-`Start*`
/// entry in `hashers` must already be initialized.
#[inline]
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
    assert_eq!(actions.len(), hashers.len());
    assert!(y >= y0 && y < y0 + ch);
    if width > 0 {
        let row_end = y * stride + width * 4;
        assert!(row_end <= src.len());
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES; `src` bounds checked above.
            unsafe {
                x86_vaes::process_band_row::<HAS_ALPHA>(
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
            // SAFETY: `TIER_AES` verified AES-NI; `src` bounds checked above.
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
    #[cfg(all(target_arch = "aarch64", not(miri)))]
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
/// linearly row-major, copying `src -> shadow` and absorbing every quadrant
/// hasher in-register in one contiguous pass.
///
/// # Safety
/// Every entry in `hashers` must already be initialized, and `shadow_base`
/// must be exclusively writable for `[y_start, y_end)` across `width * 4 <=
/// stride` bytes, disjoint from `src`. When `NT_STORE` is `true` on x86_64,
/// issues `_mm_sfence()` before returning so streamed writes are globally
/// visible.
#[inline]
pub(crate) unsafe fn copy_and_absorb_band_rows<const HAS_ALPHA: bool, const NT_STORE: bool>(
    key: &TileHashKey,
    src: BufferPointer<u8>,
    shadow_base: *mut u8,
    stride: usize,
    width: usize,
    y_start: usize,
    y_end: usize,
    hashers: &mut [MaybeUninit<RowTileHasher>],
) {
    if y_start >= y_end || width == 0 {
        return;
    }
    let last_end = (y_end - 1) * stride + width * 4;
    assert!(last_end <= src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES; `src` bounds checked above.
            unsafe {
                x86_vaes::copy_and_absorb_band_rows::<HAS_ALPHA, NT_STORE>(
                    key,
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
            // SAFETY: `TIER_AES` verified AES-NI; `src` bounds checked above.
            unsafe {
                x86_aes::copy_and_absorb_band_rows::<HAS_ALPHA, NT_STORE>(
                    key,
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
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; `src` bounds checked above.
        unsafe {
            aarch64_aes::copy_and_absorb_band_rows::<HAS_ALPHA>(
                key,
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
            key,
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
    key: &TileHashKey,
    actions: &[BandRowAction],
    hashers: &[MaybeUninit<RowTileHasher>],
    slot_base: usize,
    scans: &SlotScans,
) {
    assert_eq!(actions.len(), hashers.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES; caller upholds slot invariants.
            unsafe { x86_vaes::finish_band_hashers(key, actions, hashers, slot_base, scans) };
            return;
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified AES-NI; caller upholds slot invariants.
            unsafe { x86_aes::finish_band_hashers(key, actions, hashers, slot_base, scans) };
            return;
        },
        _ => {},
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES; caller upholds slot invariants.
        unsafe { aarch64_aes::finish_band_hashers(key, actions, hashers, slot_base, scans) };
        return;
    }
    // SAFETY: Caller upholds slot invariants.
    unsafe { portable::finish_band_hashers(key, actions, hashers, slot_base, scans) };
}

/// Initializes one fresh [`RowTileHasher`] per quadrant column in `qx_hashers`
/// for a full `[y0, y1)` band overwrite, reading each quadrant's first pixel
/// from `src_row0` and matching the lane layout of either the hardware-AES
/// backends (`use_hw_aes == true`) or [`portable`] (`use_hw_aes == false`).
///
/// # Safety
/// `src_row0` must be readable for `width * 4` bytes, `width > 0`, `ch > 0`,
/// and `qx_hashers.len() == width.div_ceil(SUBTILE_W)`.
#[inline]
unsafe fn init_full_band_hashers<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src_row0: *const u8,
    width: usize,
    ch: usize,
    use_hw_aes: bool,
    qx_hashers: &mut [MaybeUninit<RowTileHasher>],
) {
    let mut x = 0usize;
    for slot_h in qx_hashers.iter_mut() {
        let cw = (width - x).min(SUBTILE_W);
        // SAFETY: `x < width` and `cw >= 1`, so `src_row0.add(x * 4)` is
        // readable for 4 bytes.
        let first_raw = unsafe { u32::from_ne_bytes(src_row0.add(x * 4).cast::<[u8; 4]>().read()) };
        let first_word = if HAS_ALPHA {
            first_raw
        } else {
            first_raw | XRGB_ALPHA_MASK_U32
        };
        let (meta_lo, meta_hi) = leaf_meta(cw as u32, ch as u32);
        let lanes = if use_hw_aes {
            [
                [key.iv[0][0] ^ meta_lo, key.iv[0][1] ^ meta_hi],
                [key.iv[1][0] ^ meta_lo, key.iv[1][1] ^ meta_hi],
                [key.iv[2][0] ^ meta_lo, key.iv[2][1] ^ meta_hi],
                [key.iv[3][0] ^ meta_lo, key.iv[3][1] ^ meta_hi],
            ]
        } else {
            let p = portable::init_lanes(key, meta_lo, meta_hi);
            [[p[0], 0], [p[1], 0], [p[2], 0], [p[3], 0]]
        };
        // CRITICAL: `still_opaque` must reflect `first_word` upfront because
        // the per-row absorb helpers only update `still_opaque` when
        // `still_solid` transitions `true -> false`; a solid translucent
        // quadrant relies on `still_opaque` starting `false`.
        let still_opaque = !HAS_ALPHA || (first_word & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32;
        slot_h.write(RowTileHasher {
            lanes,
            first_word,
            w: cw as u16,
            h: ch as u16,
            still_solid: true,
            still_opaque,
        });
        x += cw;
    }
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
) {
    if y0 >= y1 || width == 0 {
        return;
    }
    let last_end = (y1 - 1) * stride + width * 4;
    assert!(last_end <= src.len());

    let ch = y1 - y0;
    let n_qx = width.div_ceil(SUBTILE_W);
    let mut stack_hashers = [MaybeUninit::<RowTileHasher>::uninit(); BAND_STACK_QX_CAP];
    let mut heap_hashers;
    let qx_hashers: &mut [MaybeUninit<RowTileHasher>] = if n_qx <= BAND_STACK_QX_CAP {
        &mut stack_hashers[..n_qx]
    } else {
        heap_hashers = vec![MaybeUninit::<RowTileHasher>::uninit(); n_qx];
        &mut heap_hashers
    };

    // SAFETY: `y0 < y1`, `width > 0`, and `last_end <= src.len()` checked
    // above guarantee row `y0` is readable for `width * 4` bytes.
    unsafe {
        init_full_band_hashers::<HAS_ALPHA>(
            key,
            src.ptr().add(y0 * stride),
            width,
            ch,
            has_hw_aes(),
            qx_hashers,
        );
    }
    // SAFETY: Every slot in `qx_hashers` was initialized above for the active
    // backend; caller upholds `shadow_base` exclusivity and disjointness.
    unsafe {
        copy_and_absorb_band_rows::<HAS_ALPHA, true>(
            key,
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
    let actions: &[BandRowAction] = if n_qx <= BAND_STACK_QX_CAP {
        &FULL_BAND_ACTIONS[..n_qx]
    } else {
        heap_actions = vec![BandRowAction::CopyAndAbsorb; n_qx];
        &heap_actions
    };
    // SAFETY: Every slot in `qx_hashers` was initialized and absorbed above;
    // `slot_base..slot_base + n_qx` in `scans` is exclusively owned.
    unsafe { finish_band_hashers(key, actions, qx_hashers, slot_base, scans) };
}

/// Combines `2..=4` quadrant hashes into a single domain-separated keyed
/// 128-bit parent tile digest directly in registers without re-reading pixels.
#[inline]
pub(crate) fn combine_quad_hashes(
    key: &TileHashKey,
    w: u32,
    h: u32,
    quad_hashes: &[TileHash],
) -> TileHash {
    assert!((2..=4).contains(&quad_hashes.len()));
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    match x86_detect::detect_tier() {
        x86_detect::TIER_VAES512 => {
            // SAFETY: `TIER_VAES512` verified VAES.
            return unsafe { x86_vaes::combine_quad_hashes(key, w, h, quad_hashes) };
        },
        x86_detect::TIER_AES => {
            // SAFETY: `TIER_AES` verified AES-NI.
            return unsafe { x86_aes::combine_quad_hashes(key, w, h, quad_hashes) };
        },
        _ => {},
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified ARMv8 AES.
        return unsafe { aarch64_aes::combine_quad_hashes(key, w, h, quad_hashes) };
    }
    portable::combine_quad_hashes(key, w, h, quad_hashes)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::ptr;

    use super::*;

    #[derive(Copy, Clone)]
    enum Backend {
        Portable,
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        X86Aes,
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        X86Vaes,
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        Aarch64Aes,
    }

    impl Backend {
        fn all_supported() -> Vec<Self> {
            #[cfg(any(
                all(target_arch = "x86_64", not(miri)),
                all(target_arch = "aarch64", not(miri)),
            ))]
            {
                let mut v = vec![Self::Portable];
                #[cfg(target_arch = "x86_64")]
                if has_hw_aes() {
                    v.push(Self::X86Aes);
                }
                #[cfg(target_arch = "x86_64")]
                if has_hw_vaes() {
                    v.push(Self::X86Vaes);
                }
                #[cfg(target_arch = "aarch64")]
                if has_hw_aes() {
                    v.push(Self::Aarch64Aes);
                }
                v
            }
            #[cfg(not(any(
                all(target_arch = "x86_64", not(miri)),
                all(target_arch = "aarch64", not(miri)),
            )))]
            {
                vec![Self::Portable]
            }
        }

        fn name(self) -> &'static str {
            match self {
                Self::Portable => "portable",
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Aes => "x86_aes",
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Vaes => "x86_vaes",
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                Self::Aarch64Aes => "aarch64_aes",
            }
        }

        unsafe fn overwrite_and_hash_band<const HAS_ALPHA: bool>(
            self,
            key: &TileHashKey,
            src_base: *const u8,
            shadow_base: *mut u8,
            stride: usize,
            width: usize,
            y0: usize,
            y1: usize,
            slot_base: usize,
            scans: &SlotScans,
        ) {
            let ch = y1 - y0;
            let n_qx = width.div_ceil(SUBTILE_W);
            let mut qx_hashers = vec![MaybeUninit::<RowTileHasher>::uninit(); n_qx];
            let actions = vec![BandRowAction::CopyAndAbsorb; n_qx];
            let use_hw_aes = !matches!(self, Self::Portable);
            // SAFETY: Caller guarantees `src_base` readable over `[y0, y1)` and
            // `shadow_base` exclusively writable and disjoint.
            unsafe {
                init_full_band_hashers::<HAS_ALPHA>(
                    key,
                    src_base.add(y0 * stride),
                    width,
                    ch,
                    use_hw_aes,
                    &mut qx_hashers,
                );
                match self {
                    Self::Portable => {
                        portable::copy_and_absorb_band_rows::<HAS_ALPHA>(
                            key,
                            src_base,
                            shadow_base,
                            stride,
                            width,
                            y0,
                            y1,
                            &mut qx_hashers,
                        );
                        portable::finish_band_hashers(key, &actions, &qx_hashers, slot_base, scans);
                    },
                    #[cfg(all(target_arch = "x86_64", not(miri)))]
                    Self::X86Aes => {
                        x86_aes::copy_and_absorb_band_rows::<HAS_ALPHA, true>(
                            key,
                            src_base,
                            shadow_base,
                            stride,
                            width,
                            y0,
                            y1,
                            &mut qx_hashers,
                        );
                        x86_aes::finish_band_hashers(key, &actions, &qx_hashers, slot_base, scans);
                    },
                    #[cfg(all(target_arch = "x86_64", not(miri)))]
                    Self::X86Vaes => {
                        x86_vaes::copy_and_absorb_band_rows::<HAS_ALPHA, true>(
                            key,
                            src_base,
                            shadow_base,
                            stride,
                            width,
                            y0,
                            y1,
                            &mut qx_hashers,
                        );
                        x86_vaes::finish_band_hashers(key, &actions, &qx_hashers, slot_base, scans);
                    },
                    #[cfg(all(target_arch = "aarch64", not(miri)))]
                    Self::Aarch64Aes => {
                        aarch64_aes::copy_and_absorb_band_rows::<HAS_ALPHA>(
                            key,
                            src_base,
                            shadow_base,
                            stride,
                            width,
                            y0,
                            y1,
                            &mut qx_hashers,
                        );
                        aarch64_aes::finish_band_hashers(
                            key,
                            &actions,
                            &qx_hashers,
                            slot_base,
                            scans,
                        );
                    },
                }
            }
        }

        unsafe fn hash_shadow<const HAS_ALPHA: bool>(
            self,
            key: &TileHashKey,
            base: *const u8,
            stride: usize,
            rect: TileRect,
        ) -> TileHashResult {
            match self {
                Self::Portable => unsafe {
                    portable::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect)
                },
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Aes => unsafe {
                    x86_aes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect)
                },
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Vaes => unsafe {
                    x86_vaes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect)
                },
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                Self::Aarch64Aes => unsafe {
                    aarch64_aes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect)
                },
            }
        }

        unsafe fn copy_and_hash<const HAS_ALPHA: bool>(
            self,
            key: &TileHashKey,
            src: BufferPointer<u8>,
            shadow_base: *mut u8,
            stride: usize,
            rect: TileRect,
            copy_from_ry: usize,
        ) -> TileHashResult {
            match self {
                Self::Portable => unsafe {
                    portable::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                        key,
                        src.ptr(),
                        shadow_base,
                        stride,
                        rect,
                        copy_from_ry,
                    )
                },
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Aes => unsafe {
                    x86_aes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                        key,
                        src.ptr(),
                        shadow_base,
                        stride,
                        rect,
                        copy_from_ry,
                    )
                },
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Vaes => unsafe {
                    x86_vaes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                        key,
                        src.ptr(),
                        shadow_base,
                        stride,
                        rect,
                        copy_from_ry,
                    )
                },
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                Self::Aarch64Aes => unsafe {
                    aarch64_aes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                        key,
                        src.ptr(),
                        shadow_base,
                        stride,
                        rect,
                        copy_from_ry,
                    )
                },
            }
        }

        fn combine(self, key: &TileHashKey, w: u32, h: u32, quads: &[TileHash]) -> TileHash {
            match self {
                Self::Portable => portable::combine_quad_hashes(key, w, h, quads),
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Aes => unsafe { x86_aes::combine_quad_hashes(key, w, h, quads) },
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                Self::X86Vaes => unsafe { x86_vaes::combine_quad_hashes(key, w, h, quads) },
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                Self::Aarch64Aes => unsafe { aarch64_aes::combine_quad_hashes(key, w, h, quads) },
            }
        }
    }

    fn fill_pseudo_random(buf: &mut [u8], mut seed: u64) {
        for chunk in buf.chunks_mut(8) {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let b = z.to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
    }

    fn hamming_distance(a: TileHash, b: TileHash) -> u32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x ^ y).count_ones())
            .sum()
    }

    fn check_rect_parity_case(
        backend: Backend,
        key: &TileHashKey,
        tw: usize,
        th: usize,
        x0: usize,
        y0: usize,
        pad_px: usize,
    ) {
        let full_w = x0 + tw + pad_px;
        let full_h = y0 + th + 2;
        let stride_px = full_w;
        let stride = stride_px * 4;
        let byte_len = full_h * stride;

        let mut src = vec![0u8; byte_len];
        fill_pseudo_random(
            &mut src,
            (tw as u64) << 16 | (th as u64) << 4 | pad_px as u64,
        );

        let mut src_garbage_x = src.clone();
        for px in src_garbage_x.as_chunks_mut::<4>().0 {
            px[3] = px[3].wrapping_mul(37).wrapping_add(0xA5);
        }

        let rect = TileRect {
            x: x0 as u32,
            y: y0 as u32,
            w: tw as u32,
            h: th as u32,
        };
        let src_ptr = src.as_ptr();
        let src_bp = unsafe { BufferPointer::new(&src_ptr, byte_len) };
        let aos_bp = unsafe { src_bp.cast::<Vec4u8>() };

        let x_ptr = src_garbage_x.as_ptr();
        let x_bp = unsafe { BufferPointer::new(&x_ptr, byte_len) };
        let x_aos_bp = unsafe { x_bp.cast::<Vec4u8>() };

        // Xrgb8888 (`HAS_ALPHA = false`)
        let h_shadow_xrgb =
            unsafe { backend.hash_shadow::<false>(key, src.as_ptr(), stride, rect) };
        let h_ptr_xrgb =
            unsafe { backend.hash_shadow::<false>(key, aos_bp.ptr().cast::<u8>(), stride, rect) };
        let h_garbage_xrgb =
            unsafe { backend.hash_shadow::<false>(key, x_aos_bp.ptr().cast::<u8>(), stride, rect) };
        assert_eq!(
            h_shadow_xrgb,
            h_ptr_xrgb,
            "{}: Xrgb shadow vs ptr mismatch on {tw}x{th}",
            backend.name()
        );
        assert_eq!(
            h_shadow_xrgb,
            h_garbage_xrgb,
            "{}: Xrgb garbage byte 3 changed hash on {tw}x{th}",
            backend.name()
        );

        // Argb8888 (`HAS_ALPHA = true`)
        let h_shadow_argb = unsafe { backend.hash_shadow::<true>(key, src.as_ptr(), stride, rect) };
        let h_ptr_argb =
            unsafe { backend.hash_shadow::<true>(key, aos_bp.ptr().cast::<u8>(), stride, rect) };
        assert_eq!(
            h_shadow_argb,
            h_ptr_argb,
            "{}: Argb shadow vs ptr mismatch on {tw}x{th}",
            backend.name()
        );

        // Flip 1 alpha bit inside `rect`: Argb must change, Xrgb must not.
        let mut src_alpha_flip = src.clone();
        let mid_off = (y0 + th / 2) * stride + (x0 + tw / 2) * 4 + 3;
        src_alpha_flip[mid_off] ^= 0x01;
        let h_flip_xrgb =
            unsafe { backend.hash_shadow::<false>(key, src_alpha_flip.as_ptr(), stride, rect) };
        let h_flip_argb =
            unsafe { backend.hash_shadow::<true>(key, src_alpha_flip.as_ptr(), stride, rect) };
        assert_eq!(h_flip_xrgb, h_shadow_xrgb);
        assert_ne!(
            h_flip_argb.hash,
            h_shadow_argb.hash,
            "{}: Argb missed 1-bit alpha flip on {tw}x{th}",
            backend.name()
        );

        // `copy_and_hash_rect_to_shadow` across `copy_from_ry = 0, th / 2, th`,
        // writing into genuinely uninitialized spare capacity for rows `copy_from_ry..th`
        // and verifying raw pixels are preserved verbatim in `shadow`.
        for copy_from_ry in [0usize, th / 2, th] {
            for (has_alpha, expected) in [(false, h_shadow_xrgb), (true, h_shadow_argb)] {
                let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
                let sh_ptr = shadow.as_mut_ptr();
                // Initialize rows `0..copy_from_ry` of `rect` inside `shadow`.
                for ry in 0..copy_from_ry {
                    let row_off = (y0 + ry) * stride + x0 * 4;
                    unsafe {
                        ptr::copy_nonoverlapping(
                            src.as_ptr().add(row_off),
                            sh_ptr.add(row_off),
                            tw * 4,
                        );
                    }
                }
                let got = if has_alpha {
                    unsafe {
                        backend.copy_and_hash::<true>(
                            key,
                            src_bp,
                            sh_ptr,
                            stride,
                            rect,
                            copy_from_ry,
                        )
                    }
                } else {
                    unsafe {
                        backend.copy_and_hash::<false>(
                            key,
                            x_bp,
                            sh_ptr,
                            stride,
                            rect,
                            copy_from_ry,
                        )
                    }
                };
                assert_eq!(
                    got,
                    expected,
                    "{}: copy_and_hash mismatch (has_alpha={has_alpha}, copy_from_ry={copy_from_ry}) on {tw}x{th}",
                    backend.name()
                );

                // Verify every copied row in `shadow` received exact raw bytes
                // (including raw X bytes on `Xrgb8888`, never overwritten with `0xFF`).
                let expected_raw_src = if has_alpha { &src } else { &src_garbage_x };
                for ry in copy_from_ry..th {
                    let row_off = (y0 + ry) * stride + x0 * 4;
                    let mut actual_row = vec![0u8; tw * 4];
                    unsafe {
                        ptr::copy_nonoverlapping(
                            sh_ptr.add(row_off),
                            actual_row.as_mut_ptr(),
                            tw * 4,
                        );
                    }
                    assert_eq!(
                        actual_row.as_slice(),
                        &expected_raw_src[row_off..row_off + tw * 4],
                        "{}: raw shadow bytes corrupted at ry={ry} on {tw}x{th}",
                        backend.name()
                    );
                }
            }
        }
    }

    fn check_solid_and_opaque_case(
        backend: Backend,
        key: &TileHashKey,
        tw: usize,
        th: usize,
        x0: usize,
        y0: usize,
        pad_px: usize,
    ) {
        let full_w = x0 + tw + pad_px;
        let full_h = y0 + th + 2;
        let stride = full_w * 4;
        let byte_len = full_h * stride;
        let rect = TileRect {
            x: x0 as u32,
            y: y0 as u32,
            w: tw as u32,
            h: th as u32,
        };
        let verify_both = |buf: &[u8], has_alpha: bool, expected: RectScanMeta, label: &str| {
            let bp_ptr = buf.as_ptr();
            let bp = unsafe { BufferPointer::new(&bp_ptr, byte_len) };
            let r_sh = if has_alpha {
                unsafe { backend.hash_shadow::<true>(key, buf.as_ptr(), stride, rect) }
            } else {
                unsafe { backend.hash_shadow::<false>(key, buf.as_ptr(), stride, rect) }
            };
            assert_eq!(
                r_sh.meta,
                expected,
                "{}: shadow meta mismatch ({label}) on {tw}x{th}",
                backend.name()
            );
            for copy_from_ry in [0usize, th / 2, th] {
                let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
                let sh_ptr = shadow.as_mut_ptr();
                for ry in 0..copy_from_ry {
                    let row_off = (y0 + ry) * stride + x0 * 4;
                    unsafe {
                        ptr::copy_nonoverlapping(
                            buf.as_ptr().add(row_off),
                            sh_ptr.add(row_off),
                            tw * 4,
                        );
                    }
                }
                let r_cp = if has_alpha {
                    unsafe {
                        backend.copy_and_hash::<true>(key, bp, sh_ptr, stride, rect, copy_from_ry)
                    }
                } else {
                    unsafe {
                        backend.copy_and_hash::<false>(key, bp, sh_ptr, stride, rect, copy_from_ry)
                    }
                };
                assert_eq!(
                    r_cp,
                    r_sh,
                    "{}: copy_and_hash mismatch ({label}, copy_from_ry={copy_from_ry}) on {tw}x{th}",
                    backend.name()
                );
            }
        };

        // 1. Solid Xrgb8888 with varying garbage byte 3 on every pixel ->
        //    canonical Solid([b, g, r, 0xFF]), all_opaque = true.
        let base_rgb = [0x24u8, 0x7A, 0xD1, 0xFF];
        let mut buf = vec![0x99u8; byte_len];
        for ry in 0..th {
            for rx in 0..tw {
                let off = (y0 + ry) * stride + (x0 + rx) * 4;
                buf[off] = base_rgb[0];
                buf[off + 1] = base_rgb[1];
                buf[off + 2] = base_rgb[2];
                buf[off + 3] = ((ry * 31 + rx * 17 + 5) & 0xFF) as u8;
            }
        }
        verify_both(
            &buf,
            false,
            RectScanMeta {
                solid_px: Some(base_rgb),
                all_opaque: true,
            },
            "xrgb_solid_garbage_x",
        );

        // 2. Solid opaque Argb8888 (`alpha = 0xFF`).
        for ry in 0..th {
            for rx in 0..tw {
                let off = (y0 + ry) * stride + (x0 + rx) * 4;
                buf[off..off + 4].copy_from_slice(&base_rgb);
            }
        }
        verify_both(
            &buf,
            true,
            RectScanMeta {
                solid_px: Some(base_rgb),
                all_opaque: true,
            },
            "argb_solid_opaque",
        );

        // 3. Solid translucent Argb8888 (`alpha = 0x80`): solid_px = Some, all_opaque = false.
        let translucent = [0x24u8, 0x7A, 0xD1, 0x80];
        for ry in 0..th {
            for rx in 0..tw {
                let off = (y0 + ry) * stride + (x0 + rx) * 4;
                buf[off..off + 4].copy_from_slice(&translucent);
            }
        }
        verify_both(
            &buf,
            true,
            RectScanMeta {
                solid_px: Some(translucent),
                all_opaque: false,
            },
            "argb_solid_translucent",
        );

        // 4. Single-pixel perturbations at the 3 pre-probe coordinates PLUS
        //    non-probe 4th pixels (verifying that matching `(0,0)`, `(tw/2,th/2)`,
        //    and `(tw-1,th-1)` still detects a differing 4th pixel as non-solid /
        //    non-opaque across both `copy_from_ry == 0` and overlap paths).
        let mut positions = vec![(0, 0), (tw / 2, th / 2), (tw - 1, th - 1)];
        for cand in [
            (tw - 1, 0),
            (0, th - 1),
            (1.min(tw - 1), 0),
            (0, 1.min(th - 1)),
        ] {
            if !positions.contains(&cand) {
                positions.push(cand);
            }
        }
        let is_single_px = tw == 1 && th == 1;
        for (px_x, px_y) in positions {
            // Reset to solid opaque.
            for ry in 0..th {
                for rx in 0..tw {
                    let off = (y0 + ry) * stride + (x0 + rx) * 4;
                    buf[off..off + 4].copy_from_slice(&base_rgb);
                }
            }
            let diff_off = (y0 + px_y) * stride + (x0 + px_x) * 4;

            // (a) Single-pixel RGB diff: non-solid (when >1 px), still all_opaque.
            buf[diff_off + 1] ^= 0x01;
            let expected_rgb_diff = RectScanMeta {
                solid_px: is_single_px
                    .then(|| [base_rgb[0], base_rgb[1] ^ 0x01, base_rgb[2], 0xFF]),
                all_opaque: true,
            };
            verify_both(&buf, false, expected_rgb_diff, "xrgb_single_rgb_diff");
            verify_both(&buf, true, expected_rgb_diff, "argb_single_rgb_diff");
            buf[diff_off + 1] ^= 0x01;

            // (b) Single-pixel alpha = 0xFE with identical RGB:
            //     Xrgb still solid + opaque; Argb non-opaque (and non-solid when >1 px).
            buf[diff_off + 3] = 0xFE;
            verify_both(
                &buf,
                false,
                RectScanMeta {
                    solid_px: Some(base_rgb),
                    all_opaque: true,
                },
                "xrgb_single_alpha_fe",
            );
            verify_both(
                &buf,
                true,
                RectScanMeta {
                    solid_px: is_single_px.then(|| [base_rgb[0], base_rgb[1], base_rgb[2], 0xFE]),
                    all_opaque: false,
                },
                "argb_single_alpha_fe",
            );
            buf[diff_off + 3] = 0xFF;

            // (c) Non-solid opaque probe points (`still_solid = false, still_opaque = true`)
            //     with a single non-probe translucent pixel (`alpha = 0xFE`):
            //     verifies the `!still_solid && still_opaque` fast loop catches `0xFE`.
            if !is_single_px && (px_x, px_y) != (0, 0) {
                let first_off = y0 * stride + x0 * 4;
                buf[first_off] ^= 0x10;
                buf[diff_off + 3] = 0xFE;
                verify_both(
                    &buf,
                    true,
                    RectScanMeta {
                        solid_px: None,
                        all_opaque: false,
                    },
                    "argb_nonsolid_single_alpha_fe",
                );
                buf[first_off] ^= 0x10;
                buf[diff_off + 3] = 0xFF;
            }

            // (d) Solid translucent probe points (`still_solid = true, still_opaque = false`)
            //     with a single differing RGB pixel -> non-solid + non-opaque.
            if !is_single_px {
                for ry in 0..th {
                    for rx in 0..tw {
                        let off = (y0 + ry) * stride + (x0 + rx) * 4;
                        buf[off..off + 4].copy_from_slice(&translucent);
                    }
                }
                buf[diff_off + 2] ^= 0x01;
                verify_both(
                    &buf,
                    true,
                    RectScanMeta {
                        solid_px: None,
                        all_opaque: false,
                    },
                    "argb_translucent_single_rgb_diff",
                );
            }
        }
    }

    /// Miri-safe parity and uninitialized-shadow soundness test (runs under both
    /// standard test execution and Miri).
    #[test]
    fn test_tile_hash_miri_uninit_and_edge_widths() {
        let key = TileHashKey::from_seed(0xC0FF_EE42);
        for backend in Backend::all_supported() {
            // Empty rect metadata check.
            let empty_buf = [0u8; 16];
            for r in [
                TileRect {
                    x: 0,
                    y: 0,
                    w: 0,
                    h: 4,
                },
                TileRect {
                    x: 0,
                    y: 0,
                    w: 4,
                    h: 0,
                },
            ] {
                let res_x =
                    unsafe { backend.hash_shadow::<false>(&key, empty_buf.as_ptr(), 16, r) };
                let res_a = unsafe { backend.hash_shadow::<true>(&key, empty_buf.as_ptr(), 16, r) };
                assert_eq!(res_x.meta, RectScanMeta::EMPTY);
                assert_eq!(res_a.meta, RectScanMeta::EMPTY);
            }

            for &tw in &[1usize, 2, 3, 4, 5, 15, 16, 17, 33] {
                for &th in &[1usize, 3] {
                    check_rect_parity_case(backend, &key, tw, th, 0, 0, 0);
                    check_rect_parity_case(backend, &key, tw, th, 3, 1, 7);
                    check_solid_and_opaque_case(backend, &key, tw, th, 0, 0, 0);
                    check_solid_and_opaque_case(backend, &key, tw, th, 2, 1, 5);
                }
            }
        }

        // `RectScanMeta::combine` algebraic invariants.
        let s1 = RectScanMeta {
            solid_px: Some([1, 2, 3, 0xFF]),
            all_opaque: true,
        };
        let s2 = RectScanMeta {
            solid_px: Some([4, 5, 6, 0xFF]),
            all_opaque: true,
        };
        let st = RectScanMeta {
            solid_px: Some([1, 2, 3, 0x80]),
            all_opaque: false,
        };
        let opq = RectScanMeta {
            solid_px: None,
            all_opaque: true,
        };
        assert_eq!(RectScanMeta::combine(&[s1, s1, s1, s1]), s1);
        assert_eq!(RectScanMeta::combine(&[s1, s2]), opq);
        assert_eq!(RectScanMeta::combine(&[s1, opq]), opq);
        assert_eq!(RectScanMeta::combine(&[st, st]), st);
        assert_eq!(RectScanMeta::combine(&[s1, st]), RectScanMeta::UNKNOWN);
        assert_eq!(
            RectScanMeta::combine(&[opq, RectScanMeta::UNKNOWN]),
            RectScanMeta::UNKNOWN
        );

        // Verify public dispatch wrappers end-to-end against uninitialized shadow.
        let tw = 19usize;
        let th = 5usize;
        let stride = (tw + 3) * 4;
        let byte_len = th * stride;
        let mut src = vec![0u8; byte_len];
        fill_pseudo_random(&mut src, 0x1234_5678);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: tw as u32,
            h: th as u32,
        };
        let ptr = src.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
        let aos = unsafe { bp.cast::<Vec4u8>() };

        let h_ptr = hash_rect_from_ptr::<false>(&key, aos, tw + 3, rect);
        let h_sh = unsafe { hash_rect_from_shadow::<false>(&key, src.as_ptr(), stride, rect) };
        let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
        let h_copy = unsafe {
            copy_and_hash_rect_to_shadow::<false>(&key, bp, shadow.as_mut_ptr(), stride, rect, 0)
        };
        assert_eq!(h_ptr, h_sh);
        assert_eq!(h_ptr, h_copy);
    }

    /// Full solid-color and `all_opaque` detection sweep across all widths,
    /// heights, strides, formats, and backends.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_tile_hash_solid_and_all_opaque_detection() {
        let key = TileHashKey::new_random();
        let widths = [
            1usize, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256,
        ];
        let heights = [1usize, 3, 16, 128];

        for backend in Backend::all_supported() {
            for &tw in &widths {
                for &th in &heights {
                    check_solid_and_opaque_case(backend, &key, tw, th, 0, 0, 0);
                    check_solid_and_opaque_case(backend, &key, tw, th, 5, 2, 11);
                }
            }
        }
    }

    /// Full parity sweep across all required widths/heights, packed & padded
    /// strides, both `Xrgb8888` and `Argb8888`, on both hardware AES and portable.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_tile_hash_full_width_height_parity() {
        let key = TileHashKey::new_random();
        let widths = [
            1usize, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256,
        ];
        let heights = [1usize, 3, 16, 128];

        for backend in Backend::all_supported() {
            for &tw in &widths {
                for &th in &heights {
                    check_rect_parity_case(backend, &key, tw, th, 0, 0, 0);
                    check_rect_parity_case(backend, &key, tw, th, 5, 2, 11);
                }
            }
        }

        // Exact end-of-allocation boundary check (no over-read past the last byte).
        for &tw in &widths {
            let th = 3usize;
            let stride = tw * 4;
            let mut src = vec![0u8; th * stride];
            fill_pseudo_random(&mut src, tw as u64);
            let rect = TileRect {
                x: 0,
                y: 0,
                w: tw as u32,
                h: th as u32,
            };
            let ptr = src.as_ptr();
            let bp = unsafe { BufferPointer::new(&ptr, src.len()) };
            let aos = unsafe { bp.cast::<Vec4u8>() };
            let mut shadow = Vec::with_capacity(src.len());
            let h1 = hash_rect_from_ptr::<true>(&key, aos, tw, rect);
            let h2 = unsafe { hash_rect_from_shadow::<true>(&key, src.as_ptr(), stride, rect) };
            let h3 = unsafe {
                copy_and_hash_rect_to_shadow::<true>(&key, bp, shadow.as_mut_ptr(), stride, rect, 0)
            };
            assert_eq!(h1, h2);
            assert_eq!(h1, h3);
        }
    }

    /// Strict Avalanche Criterion (SAC), zero stuck bits, and zero collisions
    /// across pixels, dimensions, and `combine_quad_hashes` on every backend.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_tile_hash_avalanche_and_collision_resistance() {
        let key = TileHashKey::from_seed(0xDEAD_BEEF_CAFE_BABE);

        for backend in Backend::all_supported() {
            // 1. Pixel single-bit flips across a 37x19 tile (exercises full
            //    64B lanes, 16B remainder lanes, and 4B tail lane).
            let tw = 37usize;
            let th = 19usize;
            let stride = tw * 4;
            let mut base = vec![0u8; th * stride];
            fill_pseudo_random(&mut base, 0x55AA_1122);
            let rect = TileRect {
                x: 0,
                y: 0,
                w: tw as u32,
                h: th as u32,
            };
            let base_hash =
                unsafe { backend.hash_shadow::<true>(&key, base.as_ptr(), stride, rect) }.hash;

            let mut total_flips = 0u64;
            let mut n_trials = 0u64;
            let mut or_diff = [0u8; 16];
            let byte_positions = [
                0,
                1,
                2,
                3,
                15,
                16,
                31,
                47,
                63,
                64,
                127,
                128,
                144,
                147,
                stride * (th / 2) + 5,
                stride * (th - 1),
                stride * (th - 1) + 64,
                stride * (th - 1) + 128,
                stride * (th - 1) + 144,
                stride * th - 1,
            ];
            for &pos in &byte_positions {
                for bit in 0..8u8 {
                    base[pos] ^= 1u8 << bit;
                    let h =
                        unsafe { backend.hash_shadow::<true>(&key, base.as_ptr(), stride, rect) }
                            .hash;
                    base[pos] ^= 1u8 << bit;
                    let dist = hamming_distance(base_hash, h);
                    assert!(
                        dist >= 34,
                        "{}: weak avalanche ({dist}/128 bits) flipping byte {pos} bit {bit}",
                        backend.name()
                    );
                    for i in 0..16 {
                        or_diff[i] |= base_hash[i] ^ h[i];
                    }
                    total_flips += u64::from(dist);
                    n_trials += 1;
                }
            }
            let mean_flips = total_flips as f64 / n_trials as f64;
            assert!(
                (58.0..=70.0).contains(&mean_flips),
                "{}: pixel SAC mean {mean_flips:.2} outside [58, 70]",
                backend.name()
            );
            assert_eq!(
                or_diff,
                [0xFF; 16],
                "{}: stuck output bit(s) in pixel SAC",
                backend.name()
            );

            // 2. `combine_quad_hashes` single-bit flips across all 4 quadrants.
            let mut quads = [[0u8; 16]; 4];
            for (q, slot) in quads.iter_mut().enumerate() {
                fill_pseudo_random(slot, 0x9000 + q as u64);
            }
            let base_parent = backend.combine(&key, 256, 256, &quads);
            let mut parent_flips = 0u64;
            let mut parent_trials = 0u64;
            let mut parent_or = [0u8; 16];
            for q in 0..4 {
                for byte in 0..16 {
                    for bit in [0u8, 3, 7] {
                        quads[q][byte] ^= 1u8 << bit;
                        let h = backend.combine(&key, 256, 256, &quads);
                        quads[q][byte] ^= 1u8 << bit;
                        let dist = hamming_distance(base_parent, h);
                        assert!(
                            dist >= 32,
                            "{}: weak parent avalanche ({dist}/128) at quad {q} byte {byte} bit {bit}",
                            backend.name()
                        );
                        for i in 0..16 {
                            parent_or[i] |= base_parent[i] ^ h[i];
                        }
                        parent_flips += u64::from(dist);
                        parent_trials += 1;
                    }
                }
            }
            let parent_mean = parent_flips as f64 / parent_trials as f64;
            assert!(
                (58.0..=70.0).contains(&parent_mean),
                "{}: parent SAC mean {parent_mean:.2} outside [58, 70]",
                backend.name()
            );
            assert_eq!(
                parent_or,
                [0xFF; 16],
                "{}: stuck output bit(s) in parent SAC",
                backend.name()
            );

            // 2b. Dimension `(w, h)` single-bit flips (across both leaf hashing
            //     and `combine_quad_hashes` metadata words).
            let mut dim_flips = 0u64;
            let mut dim_trials = 0u64;
            let mut dim_or = [0u8; 16];
            for bit in 0..32u32 {
                let hw = backend.combine(&key, 256 ^ (1u32 << bit), 256, &quads);
                let hh = backend.combine(&key, 256, 256 ^ (1u32 << bit), &quads);
                for h in [hw, hh] {
                    let dist = hamming_distance(base_parent, h);
                    assert!(
                        dist >= 32,
                        "{}: weak dim avalanche ({dist}/128) at bit {bit}",
                        backend.name()
                    );
                    for i in 0..16 {
                        dim_or[i] |= base_parent[i] ^ h[i];
                    }
                    dim_flips += u64::from(dist);
                    dim_trials += 1;
                }
            }
            let dim_mean = dim_flips as f64 / dim_trials as f64;
            assert!(
                (56.0..=72.0).contains(&dim_mean),
                "{}: dimension SAC mean {dim_mean:.2} outside [56, 72]",
                backend.name()
            );
            assert_eq!(
                dim_or,
                [0xFF; 16],
                "{}: stuck output bit(s) in dimension SAC",
                backend.name()
            );

            // 3. Zero collisions across 4,096 distinct tiles (near-identical
            //    1-bit-diff neighbors, solid tiles, and all-zero varying dims).
            let mut seen: HashSet<TileHash> = HashSet::with_capacity(5000);
            let mut tile = vec![0u8; 16 * 16 * 4];
            let r16 = TileRect {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
            };
            // 2,048 single-bit neighbors of an all-zero 16x16 tile.
            assert!(
                seen.insert(
                    unsafe { backend.hash_shadow::<true>(&key, tile.as_ptr(), 64, r16) }.hash
                )
            );
            for bit_idx in 0..2048usize {
                tile[bit_idx / 8] ^= 1u8 << (bit_idx % 8);
                let h = unsafe { backend.hash_shadow::<true>(&key, tile.as_ptr(), 64, r16) }.hash;
                assert!(
                    seen.insert(h),
                    "{}: collision on 1-bit neighbor {bit_idx}",
                    backend.name()
                );
                tile[bit_idx / 8] ^= 1u8 << (bit_idx % 8);
            }
            // 1,024 distinct solid-color 16x16 tiles.
            for c in 1..=1024u32 {
                let px = [
                    (c & 0xFF) as u8,
                    ((c >> 8) & 0xFF) as u8,
                    (c.wrapping_mul(37) & 0xFF) as u8,
                    0xFF,
                ];
                for dst in tile.as_chunks_mut::<4>().0 {
                    dst.copy_from_slice(&px);
                }
                let h = unsafe { backend.hash_shadow::<true>(&key, tile.as_ptr(), 64, r16) }.hash;
                assert!(
                    seen.insert(h),
                    "{}: collision on solid tile {c}",
                    backend.name()
                );
            }
            // 1,024 distinct all-zero dimensions `w in 1..=32, h in 1..=32`.
            let zeros = vec![0u8; 32 * 32 * 4];
            for w in 1..=32u32 {
                for h in 1..=32u32 {
                    if w == 16 && h == 16 {
                        continue;
                    }
                    let r = TileRect { x: 0, y: 0, w, h };
                    let digest = unsafe {
                        backend.hash_shadow::<true>(&key, zeros.as_ptr(), w as usize * 4, r)
                    }
                    .hash;
                    assert!(
                        seen.insert(digest),
                        "{}: collision on zero tile {w}x{h}",
                        backend.name()
                    );
                }
            }
        }
    }

    /// Domain separation (dimensions, leaf vs parent, quadrant order/count) and
    /// independent random keying across both backends.
    #[test]
    fn test_tile_hash_domain_separation_and_keying() {
        let key_a = TileHashKey::new_random();
        let key_b = TileHashKey::new_random();

        let mut buf = vec![0u8; 128 * 64 * 4];
        fill_pseudo_random(&mut buf, 0xFACE_B00C);

        for backend in Backend::all_supported() {
            // Same exact byte stream at 128x64 vs 64x128 must hash differently.
            let h_128x64 = unsafe {
                backend.hash_shadow::<true>(
                    &key_a,
                    buf.as_ptr(),
                    128 * 4,
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 128,
                        h: 64,
                    },
                )
            }
            .hash;
            let h_64x128 = unsafe {
                backend.hash_shadow::<true>(
                    &key_a,
                    buf.as_ptr(),
                    64 * 4,
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 64,
                        h: 128,
                    },
                )
            }
            .hash;
            assert_ne!(
                h_128x64,
                h_64x128,
                "{}: 128x64 collided with 64x128",
                backend.name()
            );

            // Different random keys must produce different digests for identical input.
            let h_key_b = unsafe {
                backend.hash_shadow::<true>(
                    &key_b,
                    buf.as_ptr(),
                    128 * 4,
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 128,
                        h: 64,
                    },
                )
            }
            .hash;
            assert_ne!(
                h_128x64,
                h_key_b,
                "{}: distinct random keys produced identical digest",
                backend.name()
            );

            // Leaf vs `combine_quad_hashes` domain separation even when raw bytes match.
            let q0 = [0x11u8; 16];
            let q1 = [0x22u8; 16];
            let q2 = [0x33u8; 16];
            let q3 = [0x44u8; 16];
            let mut quad_as_pixels = [0u8; 64];
            quad_as_pixels[0..16].copy_from_slice(&q0);
            quad_as_pixels[16..32].copy_from_slice(&q1);
            quad_as_pixels[32..48].copy_from_slice(&q2);
            quad_as_pixels[48..64].copy_from_slice(&q3);

            let leaf_16x1 = unsafe {
                backend.hash_shadow::<true>(
                    &key_a,
                    quad_as_pixels.as_ptr(),
                    64,
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 16,
                        h: 1,
                    },
                )
            }
            .hash;
            let parent_16x1 = backend.combine(&key_a, 16, 1, &[q0, q1, q2, q3]);
            assert_ne!(
                leaf_16x1,
                parent_16x1,
                "{}: leaf collided with combine_quad_hashes",
                backend.name()
            );

            // Quadrant order, count, dimensions, and key all separate parent hashes.
            let p_ab = backend.combine(&key_a, 256, 128, &[q0, q1]);
            let p_ba = backend.combine(&key_a, 256, 128, &[q1, q0]);
            let p_abc = backend.combine(&key_a, 256, 128, &[q0, q1, q2]);
            let p_dim = backend.combine(&key_a, 128, 256, &[q0, q1]);
            let p_key_b = backend.combine(&key_b, 256, 128, &[q0, q1]);
            assert_ne!(p_ab, p_ba);
            assert_ne!(p_ab, p_abc);
            assert_ne!(p_ab, p_dim);
            assert_ne!(p_ab, p_key_b);
        }
    }

    /// Verifies that incremental row-major [`RowTileHasher`] streaming
    /// (`process_band_row`, `copy_and_absorb_band_rows`, and
    /// `finish_band_hashers`) produces bit-identical 128-bit digests,
    /// [`RectScanMeta`], and raw shadow bytes to [`hash_rect_from_shadow`]
    /// across every supported backend (`Portable`, `X86Aes`, `Aarch64Aes`) and
    /// Miri.
    #[test]
    fn test_row_tile_hasher_streaming_parity() {
        let key = TileHashKey::from_seed(0x9876_5432_10FE_DCBA);

        #[cfg(not(miri))]
        let shapes = [
            (1usize, 1usize),
            (7, 8),
            (63, 19),
            (128, 128),
            (129, 17),
            (300, 32),
        ];
        #[cfg(miri)]
        let shapes = [(7usize, 4usize), (129, 6)];

        for backend in Backend::all_supported() {
            for &(width, ch) in &shapes {
                let stride = (width + 3) * 4;
                let y0 = 2usize;
                let total_h = y0 + ch + 1;
                let n_qx = width.div_ceil(SUBTILE_W);

                for has_alpha in [false, true] {
                    // Build a mixed source frame: Q0 non-solid, Q1 solid opaque,
                    // Q2 solid translucent (or garbage-X when `!has_alpha`).
                    let mut src = vec![0xAAu8; total_h * stride];
                    fill_pseudo_random(&mut src, (width as u64) * 97 + ch as u64);
                    if n_qx >= 2 {
                        let cw1 = (width - SUBTILE_W).min(SUBTILE_W);
                        for ry in 0..ch {
                            for rx in 0..cw1 {
                                let off = (y0 + ry) * stride + (SUBTILE_W + rx) * 4;
                                src[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0xFF]);
                            }
                        }
                    }
                    if n_qx >= 3 {
                        let cw2 = (width - 2 * SUBTILE_W).min(SUBTILE_W);
                        for ry in 0..ch {
                            for rx in 0..cw2 {
                                let off = (y0 + ry) * stride + (2 * SUBTILE_W + rx) * 4;
                                src[off] = 0x77;
                                src[off + 1] = 0x88;
                                src[off + 2] = 0x99;
                                src[off + 3] = if has_alpha {
                                    0x80
                                } else {
                                    ((ry * 13 + rx * 7) & 0xFF) as u8
                                };
                            }
                        }
                    }

                    // Reference hashes over `src` directly.
                    let mut expected = Vec::with_capacity(n_qx);
                    for qx in 0..n_qx {
                        let x0 = qx * SUBTILE_W;
                        let cw = (width - x0).min(SUBTILE_W);
                        let qrect = TileRect {
                            x: x0 as u32,
                            y: y0 as u32,
                            w: cw as u32,
                            h: ch as u32,
                        };
                        let res = if has_alpha {
                            unsafe {
                                backend.hash_shadow::<true>(&key, src.as_ptr(), stride, qrect)
                            }
                        } else {
                            unsafe {
                                backend.hash_shadow::<false>(&key, src.as_ptr(), stride, qrect)
                            }
                        };
                        expected.push(res);
                    }

                    // Test transitions: start at row 0, mid-band, or last row,
                    // escalating to `CopyAndAbsorb` at `start_ry`, mid, or never.
                    let start_rows = [0usize, ch / 2, ch - 1];
                    for &start_ry in &start_rows {
                        for &escalate_full in &[false, true] {
                            let full_ry = if escalate_full {
                                (start_ry + 1).min(ch - 1)
                            } else {
                                ch
                            };
                            let mut shadow = vec![0x55u8; total_h * stride];
                            // Pre-populate rows `0..=start_ry` in shadow.
                            for ry in 0..=start_ry {
                                let off = (y0 + ry) * stride;
                                shadow[off..off + width * 4]
                                    .copy_from_slice(&src[off..off + width * 4]);
                            }
                            let mut actions = vec![
                                if escalate_full && start_ry == full_ry {
                                    BandRowAction::StartFull
                                } else {
                                    BandRowAction::StartAbsorb
                                };
                                n_qx
                            ];
                            let mut hashers = vec![MaybeUninit::<RowTileHasher>::uninit(); n_qx];

                            let run_row =
                                |y: usize,
                                 acts: &mut [BandRowAction],
                                 hs: &mut [MaybeUninit<RowTileHasher>],
                                 sh: &mut [u8]| {
                                    match backend {
                                        Backend::Portable => unsafe {
                                            if has_alpha {
                                                portable::process_band_row::<true>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            } else {
                                                portable::process_band_row::<false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            }
                                        },
                                        #[cfg(all(target_arch = "x86_64", not(miri)))]
                                        Backend::X86Aes => unsafe {
                                            if has_alpha {
                                                x86_aes::process_band_row::<true>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            } else {
                                                x86_aes::process_band_row::<false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            }
                                        },
                                        #[cfg(all(target_arch = "x86_64", not(miri)))]
                                        Backend::X86Vaes => unsafe {
                                            if has_alpha {
                                                x86_vaes::process_band_row::<true>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            } else {
                                                x86_vaes::process_band_row::<false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            }
                                        },
                                        #[cfg(all(target_arch = "aarch64", not(miri)))]
                                        Backend::Aarch64Aes => unsafe {
                                            if has_alpha {
                                                aarch64_aes::process_band_row::<true>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            } else {
                                                aarch64_aes::process_band_row::<false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    sh.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0,
                                                    ch,
                                                    y,
                                                    acts,
                                                    hs,
                                                );
                                            }
                                        },
                                    }
                                };

                            run_row(y0 + start_ry, &mut actions, &mut hashers, &mut shadow);

                            let mut ry = start_ry + 1;
                            while ry < ch {
                                if escalate_full && ry > full_ry {
                                    // Exercise `copy_and_absorb_band_rows` for the remaining tail.
                                    match backend {
                                        Backend::Portable => unsafe {
                                            if has_alpha {
                                                portable::copy_and_absorb_band_rows::<true>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                portable::copy_and_absorb_band_rows::<false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                        #[cfg(all(target_arch = "x86_64", not(miri)))]
                                        Backend::X86Aes => unsafe {
                                            if has_alpha {
                                                x86_aes::copy_and_absorb_band_rows::<true, false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                x86_aes::copy_and_absorb_band_rows::<false, false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                        #[cfg(all(target_arch = "x86_64", not(miri)))]
                                        Backend::X86Vaes => unsafe {
                                            if has_alpha {
                                                x86_vaes::copy_and_absorb_band_rows::<true, false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                x86_vaes::copy_and_absorb_band_rows::<false, false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                        #[cfg(all(target_arch = "aarch64", not(miri)))]
                                        Backend::Aarch64Aes => unsafe {
                                            if has_alpha {
                                                aarch64_aes::copy_and_absorb_band_rows::<true>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                aarch64_aes::copy_and_absorb_band_rows::<false>(
                                                    &key,
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                    }
                                    break;
                                }
                                if ry <= full_ry {
                                    let off = (y0 + ry) * stride;
                                    shadow[off..off + width * 4]
                                        .copy_from_slice(&src[off..off + width * 4]);
                                    if escalate_full && ry == full_ry {
                                        actions.fill(BandRowAction::AbsorbShadowThenFull);
                                    }
                                }
                                run_row(y0 + ry, &mut actions, &mut hashers, &mut shadow);
                                ry += 1;
                            }

                            let mut scans = SlotScans::new(n_qx, key);
                            match backend {
                                Backend::Portable => unsafe {
                                    portable::finish_band_hashers(
                                        &key, &actions, &hashers, 0, &scans,
                                    );
                                },
                                #[cfg(all(target_arch = "x86_64", not(miri)))]
                                Backend::X86Aes => unsafe {
                                    x86_aes::finish_band_hashers(
                                        &key, &actions, &hashers, 0, &scans,
                                    );
                                },
                                #[cfg(all(target_arch = "x86_64", not(miri)))]
                                Backend::X86Vaes => unsafe {
                                    x86_vaes::finish_band_hashers(
                                        &key, &actions, &hashers, 0, &scans,
                                    );
                                },
                                #[cfg(all(target_arch = "aarch64", not(miri)))]
                                Backend::Aarch64Aes => unsafe {
                                    aarch64_aes::finish_band_hashers(
                                        &key, &actions, &hashers, 0, &scans,
                                    );
                                },
                            }

                            let scans_slice = scans.as_slice();
                            for (qx, &exp) in expected.iter().enumerate() {
                                let got = scans_slice[qx];
                                assert_eq!(
                                    got,
                                    exp,
                                    "{}: RowTileHasher mismatch {width}x{ch} qx={qx} has_alpha={has_alpha} start_ry={start_ry} full={escalate_full}",
                                    backend.name()
                                );
                            }
                            for r in 0..ch {
                                let off = (y0 + r) * stride;
                                assert_eq!(
                                    &shadow[off..off + width * 4],
                                    &src[off..off + width * 4],
                                    "{}: shadow copy mismatch {width}x{ch} ry={r}",
                                    backend.name()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Verifies cached x86 feature detection consistency and, on hosts with
    /// `avx512f + avx512bw + avx512vl + vaes + aes`, exhaustive bit-exact
    /// parity between `x86_vaes` and `x86_aes` across every width `1..=256`,
    /// heights `1..=128`, `HAS_ALPHA = false/true`, `hash_rect_only_raw`,
    /// `copy_and_hash_rect_to_shadow`, `RowTileHasher`, and
    /// `combine_quad_hashes`.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn test_tile_hash_x86_vaes_matches_x86_aes() {
        let expected_vaes = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("vaes")
            && std::arch::is_x86_feature_detected!("aes");
        assert_eq!(has_hw_vaes(), expected_vaes);
        assert_eq!(has_hw_aes(), std::arch::is_x86_feature_detected!("aes"));
        if !expected_vaes {
            return;
        }

        let key = TileHashKey::from_seed(0x5120_AE50_1234_5678);
        for tw in 1..=256usize {
            for &th in &[1usize, 3, 16] {
                let stride = (tw + 3) * 4;
                let byte_len = (th + 2) * stride;
                let mut src = vec![0u8; byte_len];
                fill_pseudo_random(&mut src, ((tw as u64) << 12) ^ th as u64);
                let rect = TileRect {
                    x: 1,
                    y: 1,
                    w: tw as u32,
                    h: th as u32,
                };

                let aes_x =
                    unsafe { x86_aes::hash_rect_raw::<false>(&key, src.as_ptr(), stride, rect) };
                let vaes_x =
                    unsafe { x86_vaes::hash_rect_raw::<false>(&key, src.as_ptr(), stride, rect) };
                assert_eq!(vaes_x, aes_x, "Xrgb hash_rect_raw mismatch on {tw}x{th}");

                let aes_a =
                    unsafe { x86_aes::hash_rect_raw::<true>(&key, src.as_ptr(), stride, rect) };
                let vaes_a =
                    unsafe { x86_vaes::hash_rect_raw::<true>(&key, src.as_ptr(), stride, rect) };
                assert_eq!(vaes_a, aes_a, "Argb hash_rect_raw mismatch on {tw}x{th}");

                let aes_ox = unsafe {
                    x86_aes::hash_rect_only_raw::<false>(&key, src.as_ptr(), stride, rect)
                };
                let vaes_ox = unsafe {
                    x86_vaes::hash_rect_only_raw::<false>(&key, src.as_ptr(), stride, rect)
                };
                assert_eq!(vaes_ox, aes_ox, "Xrgb hash_rect_only mismatch on {tw}x{th}");
                assert_eq!(vaes_ox, vaes_x.hash);

                let aes_oa = unsafe {
                    x86_aes::hash_rect_only_raw::<true>(&key, src.as_ptr(), stride, rect)
                };
                let vaes_oa = unsafe {
                    x86_vaes::hash_rect_only_raw::<true>(&key, src.as_ptr(), stride, rect)
                };
                assert_eq!(vaes_oa, aes_oa, "Argb hash_rect_only mismatch on {tw}x{th}");
                assert_eq!(vaes_oa, vaes_a.hash);

                for copy_from_ry in [0usize, th / 2] {
                    let mut sh_aes = vec![0xA5u8; byte_len];
                    let mut sh_vaes = vec![0xA5u8; byte_len];
                    for ry in 0..copy_from_ry {
                        let off = (1 + ry) * stride + 4;
                        sh_aes[off..off + tw * 4].copy_from_slice(&src[off..off + tw * 4]);
                        sh_vaes[off..off + tw * 4].copy_from_slice(&src[off..off + tw * 4]);
                    }
                    let cp_aes = unsafe {
                        x86_aes::copy_and_hash_rect_to_shadow::<false>(
                            &key,
                            src.as_ptr(),
                            sh_aes.as_mut_ptr(),
                            stride,
                            rect,
                            copy_from_ry,
                        )
                    };
                    let cp_vaes = unsafe {
                        x86_vaes::copy_and_hash_rect_to_shadow::<false>(
                            &key,
                            src.as_ptr(),
                            sh_vaes.as_mut_ptr(),
                            stride,
                            rect,
                            copy_from_ry,
                        )
                    };
                    assert_eq!(cp_vaes, cp_aes, "copy_and_hash mismatch on {tw}x{th}");
                    assert_eq!(sh_vaes, sh_aes, "shadow bytes mismatch on {tw}x{th}");
                }
            }
        }

        let mut quads = [[0u8; 16]; 4];
        for (i, q) in quads.iter_mut().enumerate() {
            fill_pseudo_random(q, 0x7000 + i as u64);
        }
        for n in 2..=4usize {
            let aes_p = unsafe { x86_aes::combine_quad_hashes(&key, 256, 256, &quads[..n]) };
            let vaes_p = unsafe { x86_vaes::combine_quad_hashes(&key, 256, 256, &quads[..n]) };
            assert_eq!(vaes_p, aes_p, "combine_quad_hashes mismatch for n={n}");
        }

        // Verify `overwrite_and_hash_band_row_major` matches across VAES and
        // AES-NI on 64-byte, 16-byte, and 4-byte aligned shadow pointers.
        for &(width, ch, pad_px, align_off) in &[
            (256usize, 8usize, 0usize, 0usize),
            (256, 8, 0, 16),
            (300, 17, 3, 4),
            (1313, 5, 0, 0),
        ] {
            let stride = (width + pad_px) * 4;
            let n_qx = width.div_ceil(SUBTILE_W);
            let total_h = ch + 2;
            let mut src = vec![0u8; total_h * stride];
            fill_pseudo_random(&mut src, (width as u64) * 131 + ch as u64);
            let mut sh_aes_buf = vec![0xA5u8; total_h * stride + 64];
            let mut sh_vaes_buf = vec![0xA5u8; total_h * stride + 64];
            let align_ptr = |buf: &mut Vec<u8>| -> usize {
                let base = buf.as_ptr() as usize;
                let to64 = (64 - (base & 63)) & 63;
                to64 + align_off
            };
            let off_a = align_ptr(&mut sh_aes_buf);
            let off_v = align_ptr(&mut sh_vaes_buf);
            let mut scans_aes = SlotScans::new(n_qx, key);
            let mut scans_vaes = SlotScans::new(n_qx, key);
            // SAFETY: Both backends verified above; aligned offsets fit within
            // `total_h * stride + 64` and `y0 = 1, y1 = 1 + ch <= total_h`.
            unsafe {
                Backend::X86Aes.overwrite_and_hash_band::<true>(
                    &key,
                    src.as_ptr(),
                    sh_aes_buf.as_mut_ptr().add(off_a),
                    stride,
                    width,
                    1,
                    1 + ch,
                    0,
                    &scans_aes,
                );
                Backend::X86Vaes.overwrite_and_hash_band::<true>(
                    &key,
                    src.as_ptr(),
                    sh_vaes_buf.as_mut_ptr().add(off_v),
                    stride,
                    width,
                    1,
                    1 + ch,
                    0,
                    &scans_vaes,
                );
            }
            assert_eq!(
                scans_vaes.as_slice(),
                scans_aes.as_slice(),
                "overwrite_and_hash_band_row_major scans mismatch on {width}x{ch} off={align_off}"
            );
            assert_eq!(
                &sh_vaes_buf[off_v..off_v + total_h * stride],
                &sh_aes_buf[off_a..off_a + total_h * stride],
                "overwrite_and_hash_band_row_major shadow mismatch on {width}x{ch} off={align_off}"
            );
        }
    }

    /// Verifies that [`overwrite_and_hash_band_row_major`] (and every compiled
    /// backend directly) matches [`hash_rect_from_shadow`] bit-for-bit across
    /// solid, translucent, mid-band solid->non-solid, opaque->translucent,
    /// garbage-X, non-multiple-of-128 widths, alignment offsets, and genuinely
    /// uninitialized shadow memory (Miri-safe).
    #[test]
    fn test_overwrite_and_hash_band_row_major_parity() {
        let key = TileHashKey::from_seed(0xA1B2_C3D4_E5F6_0718);

        #[cfg(not(miri))]
        let cases: &[(usize, usize, usize, usize)] = &[
            (1, 1, 0, 0),
            (7, 8, 3, 4),
            (33, 17, 1, 16),
            (128, 32, 0, 0),
            (129, 17, 0, 16),
            (640, 16, 0, 0),
            (640, 16, 0, 16),
            (640, 16, 0, 4),
            (1313, 35, 0, 0),
        ];
        #[cfg(miri)]
        let cases: &[(usize, usize, usize, usize)] =
            &[(7, 4, 3, 0), (129, 5, 0, 4), (513, 3, 0, 0)];

        for backend in Backend::all_supported() {
            for &(width, ch, pad_px, align_off) in cases {
                let stride = (width + pad_px) * 4;
                let y0 = 1usize;
                let total_h = y0 + ch + 1;
                let n_qx = width.div_ceil(SUBTILE_W);

                for has_alpha in [false, true] {
                    let mut src = vec![0xAAu8; total_h * stride];
                    fill_pseudo_random(
                        &mut src,
                        (width as u64) * 199 + ch as u64 + u64::from(has_alpha),
                    );

                    // Q1: solid opaque.
                    if n_qx >= 2 {
                        let cw1 = (width - SUBTILE_W).min(SUBTILE_W);
                        for ry in 0..ch {
                            for rx in 0..cw1 {
                                let off = (y0 + ry) * stride + (SUBTILE_W + rx) * 4;
                                src[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0xFF]);
                            }
                        }
                    }
                    // Q2: solid translucent (Argb) or solid with garbage byte 3 (Xrgb).
                    if n_qx >= 3 {
                        let cw2 = (width - 2 * SUBTILE_W).min(SUBTILE_W);
                        for ry in 0..ch {
                            for rx in 0..cw2 {
                                let off = (y0 + ry) * stride + (2 * SUBTILE_W + rx) * 4;
                                src[off] = 0x77;
                                src[off + 1] = 0x88;
                                src[off + 2] = 0x99;
                                src[off + 3] = if has_alpha {
                                    0x80
                                } else {
                                    ((ry * 19 + rx * 11 + 3) & 0xFF) as u8
                                };
                            }
                        }
                    }
                    // Q3: solid through row `ch - 2`, single differing pixel on `ch - 1`.
                    if n_qx >= 4 && ch >= 2 {
                        let cw3 = (width - 3 * SUBTILE_W).min(SUBTILE_W);
                        for ry in 0..ch {
                            for rx in 0..cw3 {
                                let off = (y0 + ry) * stride + (3 * SUBTILE_W + rx) * 4;
                                src[off..off + 4].copy_from_slice(&[0x33, 0x44, 0x55, 0xFF]);
                            }
                        }
                        let diff_off = (y0 + ch - 1) * stride + (3 * SUBTILE_W + cw3 - 1) * 4;
                        src[diff_off + 1] ^= 0x01;
                    }
                    // Q4: non-solid opaque rows `0..ch - 1`, single alpha `0xFE` on `ch - 1`.
                    if n_qx >= 5 && ch >= 2 {
                        let cw4 = (width - 4 * SUBTILE_W).min(SUBTILE_W);
                        for ry in 0..ch {
                            for rx in 0..cw4 {
                                let off = (y0 + ry) * stride + (4 * SUBTILE_W + rx) * 4;
                                src[off + 3] = 0xFF;
                            }
                        }
                        let diff_off = (y0 + ch - 1) * stride + (4 * SUBTILE_W) * 4;
                        src[diff_off + 3] = 0xFE;
                    }

                    let mut expected = Vec::with_capacity(n_qx);
                    for qx in 0..n_qx {
                        let x0 = qx * SUBTILE_W;
                        let cw = (width - x0).min(SUBTILE_W);
                        let qrect = TileRect {
                            x: x0 as u32,
                            y: y0 as u32,
                            w: cw as u32,
                            h: ch as u32,
                        };
                        // SAFETY: `qrect` lies within `src`.
                        let res = if has_alpha {
                            unsafe {
                                backend.hash_shadow::<true>(&key, src.as_ptr(), stride, qrect)
                            }
                        } else {
                            unsafe {
                                backend.hash_shadow::<false>(&key, src.as_ptr(), stride, qrect)
                            }
                        };
                        expected.push(res);
                    }

                    // Write into genuinely uninitialized spare capacity at the
                    // requested alignment offset so Miri catches any old-shadow read.
                    let alloc_len = total_h * stride + 64 + align_off;
                    let mut shadow: Vec<u8> = Vec::with_capacity(alloc_len);
                    let base_addr = shadow.as_mut_ptr() as usize;
                    let lead = ((64 - (base_addr & 63)) & 63) + align_off;
                    // SAFETY: `lead + total_h * stride <= alloc_len`.
                    let sh_ptr = unsafe { shadow.as_mut_ptr().add(lead) };
                    let mut scans = SlotScans::new(n_qx, key);

                    // SAFETY: `src` is readable and `sh_ptr` is exclusively
                    // writable for `total_h * stride` bytes; `scans` has `n_qx` slots.
                    unsafe {
                        if has_alpha {
                            backend.overwrite_and_hash_band::<true>(
                                &key,
                                src.as_ptr(),
                                sh_ptr,
                                stride,
                                width,
                                y0,
                                y0 + ch,
                                0,
                                &scans,
                            );
                        } else {
                            backend.overwrite_and_hash_band::<false>(
                                &key,
                                src.as_ptr(),
                                sh_ptr,
                                stride,
                                width,
                                y0,
                                y0 + ch,
                                0,
                                &scans,
                            );
                        }
                    }

                    assert_eq!(
                        scans.as_slice(),
                        expected.as_slice(),
                        "{}: overwrite_and_hash_band_row_major mismatch {width}x{ch} has_alpha={has_alpha} align_off={align_off}",
                        backend.name()
                    );
                    for r in 0..ch {
                        let off = (y0 + r) * stride;
                        let mut got_row = vec![0u8; width * 4];
                        // SAFETY: Row `y0 + r` was initialized for `width * 4` bytes above.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                sh_ptr.add(off),
                                got_row.as_mut_ptr(),
                                width * 4,
                            );
                        }
                        assert_eq!(
                            got_row.as_slice(),
                            &src[off..off + width * 4],
                            "{}: raw shadow bytes mismatch {width}x{ch} ry={r} align_off={align_off}",
                            backend.name()
                        );
                    }
                }
            }
        }

        // Exercise top-level runtime dispatcher directly (including empty guard
        // and heap-fallback width `> BAND_STACK_QX_CAP * SUBTILE_W`).
        let top_cases: &[(usize, usize)] = if cfg!(miri) {
            &[(140, 4)]
        } else {
            &[(140, 4), (4224, 2)]
        };
        for &(width, ch) in top_cases {
            let stride = width * 4;
            let n_qx = width.div_ceil(SUBTILE_W);
            let mut src = vec![0u8; ch * stride];
            fill_pseudo_random(&mut src, 0xFACE_0123 + width as u64);
            let p = src.as_ptr();
            // SAFETY: `p` points to `src.len()` live bytes for the duration of `bp`.
            let bp = unsafe { BufferPointer::new(&p, src.len()) };
            let mut shadow: Vec<u8> = Vec::with_capacity(src.len());
            let mut scans = SlotScans::new(n_qx, key);
            // SAFETY: `shadow` has capacity `src.len()`, disjoint from `bp`; `scans` has `n_qx` slots.
            unsafe {
                overwrite_and_hash_band_row_major::<false>(
                    &key,
                    bp,
                    shadow.as_mut_ptr(),
                    stride,
                    width,
                    0,
                    0,
                    0,
                    &scans,
                );
                overwrite_and_hash_band_row_major::<false>(
                    &key,
                    bp,
                    shadow.as_mut_ptr(),
                    stride,
                    width,
                    0,
                    ch,
                    0,
                    &scans,
                );
            }
            for qx in 0..n_qx {
                let x0 = qx * SUBTILE_W;
                let cw = (width - x0).min(SUBTILE_W);
                let qrect = TileRect {
                    x: x0 as u32,
                    y: 0,
                    w: cw as u32,
                    h: ch as u32,
                };
                // SAFETY: `qrect` lies within `src`.
                let exp =
                    unsafe { hash_rect_from_shadow::<false>(&key, src.as_ptr(), stride, qrect) };
                assert_eq!(scans.as_slice()[qx], exp);
            }
        }
    }
}

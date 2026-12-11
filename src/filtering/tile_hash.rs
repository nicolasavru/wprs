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
//! Replaces intermediate-buffer hashing with an in-register, row-oriented 4-lane
//! absorption primitive so `copy_and_hash_rect_to_shadow` reads each `wl_shm`
//! pixel once, stores raw bytes directly into (potentially uninitialized) shadow
//! memory, optionally masks `Xrgb8888` byte 3 to `0xFF` in-register, and folds
//! pixels directly into four 128-bit state lanes without touching any scratch
//! buffer.
//!
//! Backends (digests are strictly server-local to one [`TileHashKey`] and never
//! cross the wire):
//! - `x86_64` 512-bit VAES (`avx512f + avx512bw + avx512vl + vaes + aes`):
//!   maps all 4 lanes onto one ZMM register with 1× `_mm512_aesenc_epi128` per
//!   64 B chunk and a branchless masked ZMM tail, producing bit-identical
//!   digests to `x86_aes` and `aarch64_aes`.
//! - `x86_64` AES-NI (`is_x86_feature_detected!("aes")`,
//!   `#[target_feature(enable = "aes")]`): 4-lane
//!   `_mm_aesenc_si128(_mm_xor_si128(s_i, m_i), round_key)` with a multi-round
//!   key-separated AES finalizer.
//! - `aarch64` ARMv8 AES (`is_aarch64_feature_detected!("aes")`,
//!   `#[target_feature(enable = "aes")]`): mathematically identical 4-lane
//!   `veorq_u8(vaesmcq_u8(vaeseq_u8(s_i, m_i)), round_key)`.
//! - Portable 128-bit keyed fallback (non-AES CPUs and Miri): 4-lane 64-bit
//!   state (256-bit internal state) with widened `u128` multiply-xor-fold
//!   absorption and 4-round cross-coupled 128-bit finalization.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;

use crate::buffer_pointer::BufferPointer;
use crate::serialization::framing::TileRect;
use crate::vec4u8::Vec4u8;

/// 128-bit keyed digest of canonical tile pixels or combined quadrant digests.
pub type TileHash = [u8; 16];

const DOMAIN_LEAF: u64 = b'L' as u64;
const DOMAIN_PARENT: u64 = b'P' as u64;

#[cfg(any(
    all(target_arch = "x86_64", not(miri)),
    all(target_arch = "aarch64", not(miri)),
))]
const XRGB_ALPHA_MASK_U32: u32 = u32::from_ne_bytes([0, 0, 0, 0xFF]);

const XRGB_ALPHA_MASK_U64: u64 = u64::from_ne_bytes([0, 0, 0, 0xFF, 0, 0, 0, 0xFF]);

/// Per-connection random secret key for the 128-bit fused tile hasher.
///
/// Keyed randomly per connection via [`RandomState`] so untrusted pixels cannot
/// construct offline collisions.
#[derive(Debug, Copy, Clone)]
pub struct TileHashKey {
    /// Four independent 128-bit lane IVs.
    iv: [[u64; 2]; 4],
    /// 128-bit secret round key mixed into every absorption step.
    round_key: [u64; 2],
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
    pub fn new_random() -> Self {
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

/// Returns whether the current CPU supports hardware AES tile hashing.
#[cfg(all(test, target_arch = "x86_64", not(miri)))]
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

/// Returns whether the current `x86_64` CPU supports 512-bit VAES tile hashing.
#[cfg(all(test, target_arch = "x86_64", not(miri)))]
#[inline(always)]
pub(crate) fn has_hw_vaes() -> bool {
    x86_detect::detect_tier() == x86_detect::TIER_VAES512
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
    not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))
))]
#[inline(always)]
pub(crate) fn has_hw_aes() -> bool {
    false
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) mod x86_aes {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::_mm_aesenc_si128;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_or_si128;
    use std::arch::x86_64::_mm_set_epi32;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_set1_epi32;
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
    fn load_key_block(block: &[u64; 2]) -> __m128i {
        // SAFETY: `[u64; 2]` is 16 readable initialized bytes.
        unsafe { _mm_loadu_si128(block.as_ptr().cast::<__m128i>()) }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn init_lanes(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> ([__m128i; 4], __m128i) {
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
    fn finalize(key: &TileHashKey, lanes: [__m128i; 4], meta: __m128i) -> TileHash {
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

    /// Absorbs one row (`full64 + rem` bytes, `rem < 64` and a multiple of 4)
    /// into `lanes`, optionally storing exact raw bytes into `dst_row` in the
    /// same single load pass when `COPY` is `true`.
    ///
    /// # Safety
    /// `src_row` must be readable for `full64 + rem` bytes. When `COPY` is
    /// `true`, `dst_row` must be writable for `full64 + rem` bytes and disjoint
    /// from `src_row`.
    #[inline]
    #[target_feature(enable = "aes")]
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        rk: __m128i,
        alpha_mask: __m128i,
        lanes: &mut [__m128i; 4],
    ) {
        let mut s0 = lanes[0];
        let mut s1 = lanes[1];
        let mut s2 = lanes[2];
        let mut s3 = lanes[3];

        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds.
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
                        s2 = _mm_aesenc_si128(_mm_xor_si128(s2, m2), rk);
                        off += 16;
                        left -= 16;
                    }
                }
            }

            if left > 0 {
                // SAFETY: `off + left == full64 + rem`, `left` is 4, 8, or 12.
                // Scalar 4-byte reads avoid `memcpy` calls, stack spills, and
                // duplicate `wl_shm` loads.
                let rt = unsafe {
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
                    _mm_set_epi32(0, p2 as i32, p1 as i32, p0 as i32)
                };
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
    }

    /// # Safety
    /// Caller must verify CPU AES-NI support and uphold
    /// [`super::hash_rect_from_shadow`] bounds invariants.
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let rk = load_key_block(&key.round_key);
            let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable.
            let mut row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
            for _ in 0..th {
                // SAFETY: `row_ptr` is readable for `row_bytes == full64 + rem`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        row_ptr,
                        ptr::null_mut(),
                        full64,
                        rem,
                        rk,
                        alpha_mask,
                        &mut lanes,
                    );
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        finalize(key, lanes, meta)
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
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let rk = load_key_block(&key.round_key);
            let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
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
                        rk,
                        alpha_mask,
                        &mut lanes,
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
                            src_ptr, sh_ptr, full64, rem, rk, alpha_mask, &mut lanes,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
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

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) mod x86_vaes {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::__m512i;
    use std::arch::x86_64::_mm_aesenc_si128;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_set_epi64x;
    use std::arch::x86_64::_mm_storeu_si128;
    use std::arch::x86_64::_mm_xor_si128;
    use std::arch::x86_64::_mm512_aesenc_epi128;
    use std::arch::x86_64::_mm512_broadcast_i32x4;
    use std::arch::x86_64::_mm512_castsi512_si128;
    use std::arch::x86_64::_mm512_extracti32x4_epi32;
    use std::arch::x86_64::_mm512_loadu_si512;
    use std::arch::x86_64::_mm512_mask_blend_epi32;
    use std::arch::x86_64::_mm512_mask_storeu_epi32;
    use std::arch::x86_64::_mm512_maskz_loadu_epi32;
    use std::arch::x86_64::_mm512_or_si512;
    use std::arch::x86_64::_mm512_permutexvar_epi32;
    use std::arch::x86_64::_mm512_set1_epi32;
    use std::arch::x86_64::_mm512_storeu_si512;
    use std::arch::x86_64::_mm512_xor_si512;
    use std::ptr;

    use super::TileHash;
    use super::TileHashKey;
    use super::XRGB_ALPHA_MASK_U32;
    use super::leaf_meta;
    use super::parent_meta;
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
    fn load_round_key(key: &TileHashKey) -> __m512i {
        // SAFETY: `key.round_key` is `[u64; 2]` (16 readable initialized bytes).
        unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(key.round_key.as_ptr().cast::<__m128i>())) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    fn init_state(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> (__m512i, __m128i) {
        let meta = _mm_set_epi64x(meta_hi as i64, meta_lo as i64);
        // SAFETY: `key.iv` is `[[u64; 2]; 4]` (64 readable initialized bytes).
        let iv = unsafe { _mm512_loadu_si512(key.iv.as_ptr().cast()) };
        let state = _mm512_xor_si512(iv, _mm512_broadcast_i32x4(meta));
        (state, meta)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    fn finalize(key: &TileHashKey, state: __m512i, meta: __m128i) -> TileHash {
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

    /// Absorbs one row (`full64 + rem` bytes, `rem < 64` and a multiple of 4)
    /// into 512-bit `state` using 1× `vaesenc zmm` per 64 B chunk and a
    /// branchless masked ZMM tail that matches [`super::x86_aes::absorb_row`]
    /// bit-for-bit across all widths.
    ///
    /// # Safety
    /// `src_row` must be readable for `full64 + rem` bytes. When `COPY` is
    /// `true`, `dst_row` must be writable for `full64 + rem` bytes and disjoint
    /// from `src_row`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,vaes")]
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        rk: __m512i,
        alpha_mask: __m512i,
        state: &mut __m512i,
    ) {
        let mut cur_state = *state;

        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds.
            let r = unsafe {
                let v = _mm512_loadu_si512(src_row.add(off).cast());
                if COPY {
                    _mm512_storeu_si512(dst_row.add(off).cast(), v);
                }
                v
            };
            let m = if HAS_ALPHA {
                r
            } else {
                _mm512_or_si512(r, alpha_mask)
            };
            cur_state = _mm512_aesenc_epi128(_mm512_xor_si512(cur_state, m), rk);
            off += 64;
        }

        if rem != 0 {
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
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let rk = load_round_key(key);
            let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable.
            let mut row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
            for _ in 0..th {
                // SAFETY: `row_ptr` is readable for `row_bytes == full64 + rem`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        row_ptr,
                        ptr::null_mut(),
                        full64,
                        rem,
                        rk,
                        alpha_mask,
                        &mut state,
                    );
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        finalize(key, state, meta)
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
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut state, meta) = init_state(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let rk = load_round_key(key);
            let alpha_mask = _mm512_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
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
                        rk,
                        alpha_mask,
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
                        absorb_row::<HAS_ALPHA, true>(
                            src_ptr, sh_ptr, full64, rem, rk, alpha_mask, &mut state,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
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
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        rk: uint8x16_t,
        alpha_mask: uint8x16_t,
        lanes: &mut [uint8x16_t; 4],
    ) {
        let mut s0 = lanes[0];
        let mut s1 = lanes[1];
        let mut s2 = lanes[2];
        let mut s3 = lanes[3];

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
                        s2 = aes_step(s2, m2, rk);
                        off += 16;
                        left -= 16;
                    }
                }
            }

            if left > 0 {
                let mut tail_words = [0u32; 4];
                // SAFETY: `off + left == full64 + rem`, `left` is 4, 8, or 12.
                let rt = unsafe {
                    let p0 = src_row.add(off).cast::<u32>().read_unaligned();
                    tail_words[0] = p0;
                    if COPY {
                        dst_row.add(off).cast::<u32>().write_unaligned(p0);
                    }
                    if left >= 8 {
                        let p1 = src_row.add(off + 4).cast::<u32>().read_unaligned();
                        tail_words[1] = p1;
                        if COPY {
                            dst_row.add(off + 4).cast::<u32>().write_unaligned(p1);
                        }
                        if left == 12 {
                            let p2 = src_row.add(off + 8).cast::<u32>().read_unaligned();
                            tail_words[2] = p2;
                            if COPY {
                                dst_row.add(off + 8).cast::<u32>().write_unaligned(p2);
                            }
                        }
                    }
                    vld1q_u8(tail_words.as_ptr().cast::<u8>())
                };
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
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let rk = load_key_block(&key.round_key);
            let alpha_mask = vreinterpretq_u8_u32(vdupq_n_u32(XRGB_ALPHA_MASK_U32));
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
            let x_bytes = rect.x as usize * 4;
            let y0 = rect.y as usize;
            // SAFETY: Caller guarantees `(y0 + ry, x_bytes..x_bytes + row_bytes)` is readable.
            let mut row_ptr = unsafe { base.add(y0 * stride + x_bytes) };
            for _ in 0..th {
                // SAFETY: `row_ptr` is readable for `row_bytes == full64 + rem`.
                unsafe {
                    absorb_row::<HAS_ALPHA, false>(
                        row_ptr,
                        ptr::null_mut(),
                        full64,
                        rem,
                        rk,
                        alpha_mask,
                        &mut lanes,
                    );
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        finalize(key, lanes, meta)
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
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let (mut lanes, meta) = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let rk = load_key_block(&key.round_key);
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
                        rk,
                        alpha_mask,
                        &mut lanes,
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
                            src_ptr, sh_ptr, full64, rem, rk, alpha_mask, &mut lanes,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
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
    use std::ptr;

    use super::TileHash;
    use super::TileHashKey;
    use super::XRGB_ALPHA_MASK_U64;
    use super::leaf_meta;
    use super::parent_meta;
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
    fn init_lanes(key: &TileHashKey, meta_lo: u64, meta_hi: u64) -> [u64; 4] {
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
    unsafe fn load_and_maybe_copy_16<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        off: usize,
    ) -> (u64, u64) {
        // SAFETY: Caller guarantees `src_row.add(off)` is readable for 16 bytes,
        // and when `COPY` is `true`, `dst_row.add(off)` is writable for 16 bytes.
        let (r0, r1) = unsafe {
            let src = src_row.add(off);
            let r0 = src.cast::<u64>().read_unaligned();
            let r1 = src.add(8).cast::<u64>().read_unaligned();
            if COPY {
                let dst = dst_row.add(off);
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
    unsafe fn absorb_row<const HAS_ALPHA: bool, const COPY: bool>(
        src_row: *const u8,
        dst_row: *mut u8,
        full64: usize,
        rem: usize,
        rk0: u64,
        rk1: u64,
        lanes: &mut [u64; 4],
    ) {
        let mut s0 = lanes[0];
        let mut s1 = lanes[1];
        let mut s2 = lanes[2];
        let mut s3 = lanes[3];

        let mut off = 0usize;
        while off < full64 {
            // SAFETY: `off + 64 <= full64`, within caller-validated row bounds.
            unsafe {
                let (m0l, m0h) = load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row, dst_row, off);
                let (m1l, m1h) =
                    load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row, dst_row, off + 16);
                let (m2l, m2h) =
                    load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row, dst_row, off + 32);
                let (m3l, m3h) =
                    load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row, dst_row, off + 48);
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
                let (ml, mh) =
                    unsafe { load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row, dst_row, off) };
                s0 = step(s0, ml, mh, rk0, rk1);
                off += 16;
                left -= 16;

                if left >= 16 {
                    // SAFETY: `off + 16 <= full64 + rem`.
                    let (ml, mh) =
                        unsafe { load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row, dst_row, off) };
                    s1 = step(s1, ml, mh, rk0, rk1);
                    off += 16;
                    left -= 16;

                    if left >= 16 {
                        // SAFETY: `off + 16 <= full64 + rem`.
                        let (ml, mh) = unsafe {
                            load_and_maybe_copy_16::<HAS_ALPHA, COPY>(src_row, dst_row, off)
                        };
                        s2 = step(s2, ml, mh, rk0, rk1);
                        off += 16;
                        left -= 16;
                    }
                }
            }

            if left > 0 {
                let mut tail = [0u8; 16];
                // SAFETY: `off + left == full64 + rem`, `left` is 4, 8, or 12.
                unsafe {
                    let p0 = src_row.add(off).cast::<[u8; 4]>().read();
                    tail[0..4].copy_from_slice(&p0);
                    if COPY {
                        dst_row.add(off).cast::<[u8; 4]>().write(p0);
                    }
                    if left >= 8 {
                        let p1 = src_row.add(off + 4).cast::<[u8; 4]>().read();
                        tail[4..8].copy_from_slice(&p1);
                        if COPY {
                            dst_row.add(off + 4).cast::<[u8; 4]>().write(p1);
                        }
                        if left == 12 {
                            let p2 = src_row.add(off + 8).cast::<[u8; 4]>().read();
                            tail[8..12].copy_from_slice(&p2);
                            if COPY {
                                dst_row.add(off + 8).cast::<[u8; 4]>().write(p2);
                            }
                        }
                    }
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
    }

    #[inline(never)]
    pub(super) unsafe fn hash_rect_raw<const HAS_ALPHA: bool>(
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
        let mut lanes = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let [rk0, rk1] = key.round_key;
            let full64 = row_bytes & !63;
            let rem = row_bytes & 63;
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
                        full64,
                        rem,
                        rk0,
                        rk1,
                        &mut lanes,
                    );
                }
                row_ptr = row_ptr.wrapping_add(stride);
            }
        }
        finalize(key, lanes, meta_lo, meta_hi)
    }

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
        let mut lanes = init_lanes(key, meta_lo, meta_hi);
        let row_bytes = rect.w as usize * 4;
        let th = rect.h as usize;
        if th > 0 && row_bytes > 0 {
            let [rk0, rk1] = key.round_key;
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
                        rk0,
                        rk1,
                        &mut lanes,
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
                            src_ptr, sh_ptr, full64, rem, rk0, rk1, &mut lanes,
                        );
                    }
                    src_ptr = src_ptr.wrapping_add(stride);
                    sh_ptr = sh_ptr.wrapping_add(stride);
                }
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

/// Computes the keyed 128-bit digest of `rect` inside `shadow_base` (row stride
/// `stride` bytes), normalizing byte 3 (`X`) to `0xFF` in-register when
/// `!HAS_ALPHA` so arbitrary `Xrgb8888` padding never causes false misses.
///
/// # Safety
/// `shadow_base` must be readable for `(rect.y + rect.h) * stride` bytes and
/// `(rect.x + rect.w) * 4 <= stride`, with no concurrent mutable writes to
/// `rect`'s pixels.
#[inline]
pub unsafe fn hash_rect_from_shadow<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    shadow_base: *const u8,
    stride: usize,
    rect: TileRect,
) -> TileHash {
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
/// digest directly from registers without any intermediate buffer.
///
/// Stores exact raw bytes from `src` into `shadow_base`, while masking byte 3
/// (`X`) to `0xFF` in-register for the digest when `!HAS_ALPHA`.
///
/// # Safety
/// `shadow_base` must be exclusively writable for `rect` across `(rect.y +
/// rect.h) * stride` bytes with `(rect.x + rect.w) * 4 <= stride`, disjoint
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
    let th = rect.h as usize;
    let row_bytes = rect.w as usize * 4;
    assert!(copy_from_ry <= th);
    if copy_from_ry == th {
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
#[path = "tile_hash_tests.rs"]
mod tests;

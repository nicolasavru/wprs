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

//! Minimal lane-agnostic SIMD byte vector abstraction and shared elementwise
//! row kernels for `x86_64` (SSSE3 / AVX2 / AVX-512) and `aarch64` (NEON).
//!
//! Only genuinely lane-agnostic elementwise loops live here; byte-shuffle,
//! prefix-sum, and SAD kernels stay hand-written per architecture.

use std::mem::MaybeUninit;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::validate_palette_indices_scalar;
use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
use crate::vec4u8::Vec4u8;

/// Lane-agnostic fixed-width byte vector implemented by `Avx512Bytes` (64 B),
/// `Avx2Bytes` (32 B), `Ssse3Bytes` (16 B), and `NeonBytes` (16 B).
///
/// # Safety
/// Implementors must guarantee:
/// - `Self::BYTES` is one of `{16, 32, 64}`.
/// - `Self::PIXELS` is NOT overridden (remains `Self::BYTES / 4`).
/// - Every method's hardware instructions are valid whenever the calling tier's
///   `#[target_feature]` context is active.
/// - `loadu(ptr)` reads strictly `Self::BYTES` bytes at alignment 1 without
///   forming an intermediate `&[u8]` reference (preserving `BufferPointer` /
///   `wl_shm` TOCTOU safety).
/// - `storeu(self, ptr)` writes strictly `Self::BYTES` bytes at alignment 1.
/// - `store_stream(self, ptr)` writes strictly `Self::BYTES` bytes when `ptr`
///   is aligned to `Self::BYTES` (or `1` on backends without streaming stores).
pub(super) unsafe trait SimdBytes: Copy {
    const BYTES: usize;
    const PIXELS: usize = Self::BYTES / 4;

    /// # Safety
    /// Caller must run under the implementor's required target features and
    /// guarantee `ptr` is valid for reads of `Self::BYTES` initialized bytes.
    unsafe fn loadu(ptr: *const u8) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features and
    /// guarantee `ptr` is valid for writes of `Self::BYTES` bytes.
    unsafe fn storeu(self, ptr: *mut u8);

    /// # Safety
    /// Caller must run under the implementor's required target features,
    /// guarantee `ptr` is valid for writes of `Self::BYTES` bytes and aligned
    /// to `Self::BYTES`, and issue a streaming-store fence (`_mm_sfence` on
    /// x86) before any subsequent read of `ptr` (including on the same thread).
    unsafe fn store_stream(self, ptr: *mut u8);

    /// Copies `1..64` non-overlapping bytes from `src` to `dst`.
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features and
    /// guarantee `1 <= len < 64`, `src` is readable for `len` bytes, `dst` is
    /// writable for `len` bytes, and `[src, src + len)` does not overlap
    /// `[dst, dst + len)`.
    #[cfg(target_arch = "x86_64")]
    unsafe fn copy_lt64(src: *const u8, dst: *mut u8, len: usize);

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn zero() -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn splat_u8(v: u8) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn splat_u32(v: u32) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn add_u8(self, rhs: Self) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn sub_u8(self, rhs: Self) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn xor(self, rhs: Self) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn or(self, rhs: Self) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn and(self, rhs: Self) -> Self;

    /// Computes `(!self) & rhs`.
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn andnot(self, rhs: Self) -> Self;

    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn max_u8(self, rhs: Self) -> Self;

    /// Logically shifts each 16-bit lane right by 1 bit; bits shifted into bit
    /// 7 of each byte are unspecified and masked by the caller.
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn shr_u16_1(self) -> Self;

    /// Logically shifts each byte whose low nibble is already zero right by 4
    /// bits.
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn shr_u16_4_hi_nibbles(self) -> Self;

    /// Prepends `prev[Self::BYTES - 1]` into lane 0 and shifts `self` up by 1
    /// byte (`out[0] = prev[BYTES - 1]`, `out[k] = self[k - 1]`).
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn shift_in_last_byte(self, prev: Self) -> Self;

    /// Returns `true` iff every byte of `self` equals the corresponding byte
    /// of `other`.
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn all_eq(self, other: Self) -> bool;

    /// Returns `true` iff any bit in `self` is non-zero.
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn any_nonzero(self) -> bool;

    /// Returns `true` iff any unsigned byte of `self` is strictly greater than
    /// `limit`.
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn any_gt_u8(self, limit: u8) -> bool;

    /// Returns `true` iff any 4-byte pixel lane in `self` is non-zero
    /// (ignoring byte 3 when `!HAS_ALPHA`).
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn any_px_nonzero<const HAS_ALPHA: bool>(self) -> bool;

    /// Returns a bitmask in bits `0..Self::PIXELS` where bit `k` is `1` iff
    /// 4-byte pixel lane `k` of `self` is non-zero (ignoring byte 3 when
    /// `!HAS_ALPHA`).
    ///
    /// # Safety
    /// Caller must run under the implementor's required target features.
    unsafe fn px_neq_mask<const HAS_ALPHA: bool>(self) -> u64;
}

/// Shared elementwise `Up` forward filter (`dst[i] = cur[i].wrapping_sub(prev[i])`).
///
/// # Safety
/// Caller must run under `V`'s required target features.
#[inline(always)]
pub(super) unsafe fn row_up_forward<V: SimdBytes>(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = cur.len().min(prev.len()).min(dst.len());
    let lim = len & !(V::BYTES - 1);
    let mut i = 0usize;
    while i < lim {
        // SAFETY: `i + V::BYTES <= lim <= len <= min(cur.len(), prev.len(), dst.len())`,
        // `SimdBytes` requires `V::BYTES` to be a power of two, and caller runs
        // under `V`'s required target features.
        unsafe {
            let c = V::loadu(cur.as_ptr().add(i));
            let u = V::loadu(prev.as_ptr().add(i));
            c.sub_u8(u).storeu(dst.as_mut_ptr().add(i));
        }
        i += V::BYTES;
    }
    for j in lim..len {
        dst[j] = cur[j].wrapping_sub(prev[j]);
    }
}

/// Shared elementwise `Up` inverse filter (`dst[i] = src[i].wrapping_add(prev[i])`).
///
/// # Safety
/// Caller must run under `V`'s required target features.
#[inline(always)]
pub(super) unsafe fn row_up_inverse<V: SimdBytes>(src: &[u8], prev: &[u8], dst: &mut [u8]) {
    let len = src.len().min(prev.len()).min(dst.len());
    let lim = len & !(V::BYTES - 1);
    let mut i = 0usize;
    while i < lim {
        // SAFETY: `i + V::BYTES <= lim <= len <= min(src.len(), prev.len(), dst.len())`,
        // `SimdBytes` requires `V::BYTES` to be a power of two, and caller runs
        // under `V`'s required target features.
        unsafe {
            let d = V::loadu(src.as_ptr().add(i));
            let u = V::loadu(prev.as_ptr().add(i));
            d.add_u8(u).storeu(dst.as_mut_ptr().add(i));
        }
        i += V::BYTES;
    }
    for j in lim..len {
        dst[j] = src[j].wrapping_add(prev[j]);
    }
}

/// Shared elementwise `Sub1` forward filter (`dst[i] = src[i].wrapping_sub(src[i - 1])`).
///
/// # Safety
/// Caller must run under `V`'s required target features.
#[inline(always)]
pub(super) unsafe fn row_sub1_forward<V: SimdBytes>(src: &[u8], dst: &mut [u8]) {
    let len = src.len().min(dst.len());
    let lim = len & !(V::BYTES - 1);
    // SAFETY: Caller runs under `V`'s required target features, and
    // `i + V::BYTES <= lim <= len <= min(src.len(), dst.len())` on every iteration.
    unsafe {
        let mut prev = V::zero();
        let mut i = 0usize;
        while i < lim {
            let v = V::loadu(src.as_ptr().add(i));
            let shifted = v.shift_in_last_byte(prev);
            v.sub_u8(shifted).storeu(dst.as_mut_ptr().add(i));
            prev = v;
            i += V::BYTES;
        }
    }
    let mut p = if lim > 0 { src[lim - 1] } else { 0 };
    for j in lim..len {
        let cur = src[j];
        dst[j] = cur.wrapping_sub(p);
        p = cur;
    }
}

/// Shared constant-plane detector returning `Some(b)` iff every byte in `data`
/// equals `b` (and `data` is non-empty).
///
/// # Safety
/// Caller must run under `V`'s required target features.
#[inline(always)]
pub(super) unsafe fn is_constant_plane<V: SimdBytes>(data: &[u8]) -> Option<u8> {
    let first = *data.first()?;
    let lim = data.len() & !(V::BYTES - 1);
    // SAFETY: Caller runs under `V`'s required target features, and
    // `i + V::BYTES <= lim <= data.len()` on every iteration.
    unsafe {
        let target = V::splat_u8(first);
        let mut i = 0usize;
        while i < lim {
            let v = V::loadu(data.as_ptr().add(i));
            if !v.all_eq(target) {
                return None;
            }
            i += V::BYTES;
        }
    }
    data[lim..].iter().all(|&b| b == first).then_some(first)
}

/// Shared solid-pixel row fill with optional non-temporal streaming stores.
///
/// # Safety
/// Caller must run under `V`'s required target features. When `STREAM` is
/// `true`, `dst.as_mut_ptr()` must be aligned to `V::BYTES`, and the caller
/// must issue a streaming-store fence (`_mm_sfence` on x86) before any
/// subsequent read of `dst` (including on the same thread).
#[inline(always)]
pub(super) unsafe fn splat_row<V: SimdBytes, const STREAM: bool>(
    dst: &mut [MaybeUninit<Vec4u8>],
    pixel: Vec4u8,
) {
    let lim = dst.len() & !(V::PIXELS - 1);
    let word = u32::from_ne_bytes([pixel.0, pixel.1, pixel.2, pixel.3]);
    // SAFETY: Caller runs under `V`'s required target features; each iteration
    // writes `V::PIXELS` (`V::BYTES` bytes) strictly inside `dst`, and `dst`
    // alignment (`V::BYTES`) is preserved across `V::PIXELS * 4 == V::BYTES`
    // increments when `STREAM` is `true`.
    unsafe {
        let vec = V::splat_u32(word);
        let base = dst.as_mut_ptr().cast::<u8>();
        let mut x = 0usize;
        while x < lim {
            let p = base.add(x * 4);
            if STREAM {
                vec.store_stream(p);
            } else {
                vec.storeu(p);
            }
            x += V::PIXELS;
        }
    }
    dst[lim..].fill(MaybeUninit::new(pixel));
}

/// Shared non-temporal streaming row copy (`64 B` per loop iteration).
///
/// # Safety
/// Caller must run under `V`'s required target features and guarantee
/// `src.len() == dst.len()`, `dst.len() % 16 == 0`, and `dst.as_mut_ptr()` is
/// aligned to `V::BYTES`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn copy_row_stream<V: SimdBytes>(
    src: &[Vec4u8],
    dst: &mut [MaybeUninit<Vec4u8>],
) {
    let n = src.len();
    assert_eq!(dst.len(), n);
    assert!(n.is_multiple_of(16));
    assert!((dst.as_mut_ptr() as usize).is_multiple_of(V::BYTES));
    let src_p = src.as_ptr().cast::<u8>();
    let mut dst_p = dst.as_mut_ptr().cast::<u8>();
    let byte_len = n * 4;
    let mut off = 0usize;
    // SAFETY: Asserted `src.len() == dst.len() == n`, `n % 16 == 0`
    // (`byte_len % 64 == 0`), `dst` aligned to `V::BYTES`, and caller runs
    // under `V`'s required target features. `SimdBytes` guarantees `V::BYTES`
    // is 16, 32, or 64.
    unsafe {
        while off < byte_len {
            match V::BYTES {
                64 => {
                    let v0 = V::loadu(src_p.add(off));
                    v0.store_stream(dst_p);
                },
                32 => {
                    let v0 = V::loadu(src_p.add(off));
                    let v1 = V::loadu(src_p.add(off + 32));
                    v0.store_stream(dst_p);
                    v1.store_stream(dst_p.add(32));
                },
                16 => {
                    let v0 = V::loadu(src_p.add(off));
                    let v1 = V::loadu(src_p.add(off + 16));
                    let v2 = V::loadu(src_p.add(off + 32));
                    let v3 = V::loadu(src_p.add(off + 48));
                    v0.store_stream(dst_p);
                    v1.store_stream(dst_p.add(16));
                    v2.store_stream(dst_p.add(32));
                    v3.store_stream(dst_p.add(48));
                },
                _ => unreachable!("SimdBytes::BYTES must be 16, 32, or 64"),
            }
            dst_p = dst_p.add(64);
            off += 64;
        }
    }
}

/// Shared cache-line-aligned streaming byte copy (`4 * V::BYTES` unrolled
/// interior burst with unaligned head/tail handling) for `x86_64` tiers.
///
/// # Safety
/// Caller must run under `V`'s required target features, guarantee `src` is
/// readable for `len` bytes, `dst` is writable for `len` bytes, and
/// `[src, src + len)` does not overlap `[dst, dst + len)`, and issue a
/// streaming-store fence (`_mm_sfence` on x86) before any subsequent read of
/// `dst` (including on the same thread).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn copy_bytes_stream<V: SimdBytes>(src: *const u8, dst: *mut u8, len: usize) {
    const {
        assert!(matches!(V::BYTES, 16 | 32 | 64) && V::PIXELS == V::BYTES / 4);
    }
    if len == 0 {
        return;
    }
    // SAFETY: Caller guarantees `V`'s target features and valid non-overlapping
    // `[src, src + len)` / `[dst, dst + len)` ranges.
    unsafe {
        if len < 128 {
            if len < 64 {
                V::copy_lt64(src, dst, len);
            } else {
                // Overlapping front + back 64-byte copies (load all before
                // storing) cover `64..128` with zero masked byte memory ops.
                let tail_off = len - 64;
                match V::BYTES {
                    64 => {
                        let a = V::loadu(src);
                        let b = V::loadu(src.add(tail_off));
                        a.storeu(dst);
                        b.storeu(dst.add(tail_off));
                    },
                    32 => {
                        let a = V::loadu(src);
                        let b = V::loadu(src.add(32));
                        let c = V::loadu(src.add(tail_off));
                        let d = V::loadu(src.add(tail_off + 32));
                        a.storeu(dst);
                        b.storeu(dst.add(32));
                        c.storeu(dst.add(tail_off));
                        d.storeu(dst.add(tail_off + 32));
                    },
                    16 => {
                        let a = V::loadu(src);
                        let b = V::loadu(src.add(16));
                        let c = V::loadu(src.add(32));
                        let d = V::loadu(src.add(48));
                        let e = V::loadu(src.add(tail_off));
                        let f = V::loadu(src.add(tail_off + 16));
                        let g = V::loadu(src.add(tail_off + 32));
                        let h = V::loadu(src.add(tail_off + 48));
                        a.storeu(dst);
                        b.storeu(dst.add(16));
                        c.storeu(dst.add(32));
                        d.storeu(dst.add(48));
                        e.storeu(dst.add(tail_off));
                        f.storeu(dst.add(tail_off + 16));
                        g.storeu(dst.add(tail_off + 32));
                        h.storeu(dst.add(tail_off + 48));
                    },
                    _ => unreachable!("SimdBytes::BYTES must be 16, 32, or 64"),
                }
            }
            return;
        }
        let head = (64 - (dst as usize & 63)) & 63;
        if head != 0 {
            V::copy_lt64(src, dst, head);
        }
        let mut s = src.add(head);
        let mut d = dst.add(head);
        let rem = len - head;
        let stride4 = 4 * V::BYTES;
        let lim4 = rem & !(stride4 - 1);
        let lim64 = rem & !63;
        let s_end4 = s.add(lim4);
        let s_end64 = s.add(lim64);
        while s < s_end4 {
            let v0 = V::loadu(s);
            let v1 = V::loadu(s.add(V::BYTES));
            let v2 = V::loadu(s.add(2 * V::BYTES));
            let v3 = V::loadu(s.add(3 * V::BYTES));
            v0.store_stream(d);
            v1.store_stream(d.add(V::BYTES));
            v2.store_stream(d.add(2 * V::BYTES));
            v3.store_stream(d.add(3 * V::BYTES));
            s = s.add(stride4);
            d = d.add(stride4);
        }
        while s < s_end64 {
            match V::BYTES {
                64 => {
                    let v0 = V::loadu(s);
                    v0.store_stream(d);
                },
                32 => {
                    let v0 = V::loadu(s);
                    let v1 = V::loadu(s.add(32));
                    v0.store_stream(d);
                    v1.store_stream(d.add(32));
                },
                16 => unreachable!("16-byte tier already drains to 64-byte alignment in lim4"),
                _ => unreachable!("SimdBytes::BYTES must be 16, 32, or 64"),
            }
            s = s.add(64);
            d = d.add(64);
        }
        let tail = rem - lim64;
        if tail != 0 {
            V::copy_lt64(s, d, tail);
        }
    }
}

/// Shared TOCTOU-safe row diff and shadow update with tight horizontal span
/// extraction.
///
/// Shared 4-vector OR-screened TOCTOU-safe row diff and shadow update.
///
/// Keeps `s0..s3` in SIMD registers so a mismatch commits those exact single
/// reads into `shadow` without ever re-reading `src` (`wl_shm`), and packs all
/// differing pixel bits into a single `u64` for branchless `(first, last_end)`
/// span extraction.
///
/// # Safety
/// Caller must run under `V`'s required target features.
#[inline(always)]
pub(super) unsafe fn diff_and_update_row<V: SimdBytes, const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    const {
        assert!(matches!(V::BYTES, 16 | 32 | 64) && V::PIXELS == V::BYTES / 4);
    }
    let n = src.len();
    assert_eq!(shadow.len(), n);
    let src_p = src.ptr();
    let dst_p = shadow.as_mut_ptr();
    let lim4 = n & !(4 * V::PIXELS - 1);
    let lim1 = n & !(V::PIXELS - 1);
    let mut first = usize::MAX;
    let mut last_end = 0usize;
    // SAFETY: Caller runs under `V`'s required target features; `src_p` and
    // `dst_p` are valid for `n` `Vec4u8` pixels (`n * 4` bytes) and
    // non-overlapping (`shadow` is exclusively borrowed), and `lim4 <= lim1 <= n`
    // keeps every vector load/store strictly in bounds.
    unsafe {
        let mut i = 0usize;
        while i < lim4 {
            let s0 = V::loadu(src_p.add(i).cast::<u8>());
            let x0 = s0.xor(V::loadu(dst_p.add(i).cast::<u8>()));
            let s1 = V::loadu(src_p.add(i + V::PIXELS).cast::<u8>());
            let x1 = s1.xor(V::loadu(dst_p.add(i + V::PIXELS).cast::<u8>()));
            let s2 = V::loadu(src_p.add(i + 2 * V::PIXELS).cast::<u8>());
            let x2 = s2.xor(V::loadu(dst_p.add(i + 2 * V::PIXELS).cast::<u8>()));
            let s3 = V::loadu(src_p.add(i + 3 * V::PIXELS).cast::<u8>());
            let x3 = s3.xor(V::loadu(dst_p.add(i + 3 * V::PIXELS).cast::<u8>()));
            let any = x0.or(x1).or(x2.or(x3));
            if any.any_px_nonzero::<HAS_ALPHA>() {
                let m0 = x0.px_neq_mask::<HAS_ALPHA>();
                let m1 = x1.px_neq_mask::<HAS_ALPHA>();
                let m2 = x2.px_neq_mask::<HAS_ALPHA>();
                let m3 = x3.px_neq_mask::<HAS_ALPHA>();
                if m0 != 0 {
                    s0.storeu(dst_p.add(i).cast::<u8>());
                }
                if m1 != 0 {
                    s1.storeu(dst_p.add(i + V::PIXELS).cast::<u8>());
                }
                if m2 != 0 {
                    s2.storeu(dst_p.add(i + 2 * V::PIXELS).cast::<u8>());
                }
                if m3 != 0 {
                    s3.storeu(dst_p.add(i + 3 * V::PIXELS).cast::<u8>());
                }
                let mask =
                    m0 | (m1 << V::PIXELS) | (m2 << (2 * V::PIXELS)) | (m3 << (3 * V::PIXELS));
                if first == usize::MAX {
                    first = i + mask.trailing_zeros() as usize;
                }
                last_end = i + (64 - mask.leading_zeros() as usize);
            }
            i += 4 * V::PIXELS;
        }

        while i < lim1 {
            let s = V::loadu(src_p.add(i).cast::<u8>());
            let diff = s.xor(V::loadu(dst_p.add(i).cast::<u8>()));
            if diff.any_px_nonzero::<HAS_ALPHA>() {
                s.storeu(dst_p.add(i).cast::<u8>());
                let neq = diff.px_neq_mask::<HAS_ALPHA>();
                if first == usize::MAX {
                    first = i + neq.trailing_zeros() as usize;
                }
                last_end = i + (64 - neq.leading_zeros() as usize);
            }
            i += V::PIXELS;
        }

        for j in lim1..n {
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

/// Fused single-pass scroll-copy + TOCTOU-safe row diff and shadow update.
///
/// Semantically bit-identical to copying `prev_shadow -> dst_shadow` followed
/// by [`diff_and_update_row`] on `(src, dst_shadow)`, without the intermediate
/// `memcpy` call, re-read of `dst_shadow`, or double store on dirty pixels.
///
/// # Safety
/// Caller must run under `V`'s required target features.
#[inline(always)]
pub(super) unsafe fn diff_and_update_copied_row<V: SimdBytes, const HAS_ALPHA: bool>(
    src: BufferPointer<Vec4u8>,
    prev_shadow: &[Vec4u8],
    dst_shadow: &mut [Vec4u8],
) -> Option<(usize, usize)> {
    const {
        assert!(matches!(V::BYTES, 16 | 32 | 64) && V::PIXELS == V::BYTES / 4);
    }
    let n = src.len();
    assert_eq!(prev_shadow.len(), n);
    assert_eq!(dst_shadow.len(), n);
    let src_p = src.ptr();
    let prev_p = prev_shadow.as_ptr();
    let dst_p = dst_shadow.as_mut_ptr();
    let lim4 = n & !(4 * V::PIXELS - 1);
    let lim1 = n & !(V::PIXELS - 1);
    let mut first = usize::MAX;
    let mut last_end = 0usize;
    // SAFETY: Caller runs under `V`'s required target features; `src_p`,
    // `prev_p`, and `dst_p` are valid for `n` `Vec4u8` pixels (`n * 4` bytes),
    // `dst_shadow` is exclusively borrowed (disjoint from `prev_shadow` and
    // `src`), and `lim4 <= lim1 <= n` keeps every vector op strictly in bounds.
    unsafe {
        let mut i = 0usize;
        while i < lim4 {
            let s0 = V::loadu(src_p.add(i).cast::<u8>());
            let p0 = V::loadu(prev_p.add(i).cast::<u8>());
            let x0 = s0.xor(p0);
            let s1 = V::loadu(src_p.add(i + V::PIXELS).cast::<u8>());
            let p1 = V::loadu(prev_p.add(i + V::PIXELS).cast::<u8>());
            let x1 = s1.xor(p1);
            let s2 = V::loadu(src_p.add(i + 2 * V::PIXELS).cast::<u8>());
            let p2 = V::loadu(prev_p.add(i + 2 * V::PIXELS).cast::<u8>());
            let x2 = s2.xor(p2);
            let s3 = V::loadu(src_p.add(i + 3 * V::PIXELS).cast::<u8>());
            let p3 = V::loadu(prev_p.add(i + 3 * V::PIXELS).cast::<u8>());
            let x3 = s3.xor(p3);
            let any = x0.or(x1).or(x2.or(x3));
            if any.any_px_nonzero::<HAS_ALPHA>() {
                let m0 = x0.px_neq_mask::<HAS_ALPHA>();
                let m1 = x1.px_neq_mask::<HAS_ALPHA>();
                let m2 = x2.px_neq_mask::<HAS_ALPHA>();
                let m3 = x3.px_neq_mask::<HAS_ALPHA>();
                (if m0 != 0 { s0 } else { p0 }).storeu(dst_p.add(i).cast::<u8>());
                (if m1 != 0 { s1 } else { p1 }).storeu(dst_p.add(i + V::PIXELS).cast::<u8>());
                (if m2 != 0 { s2 } else { p2 }).storeu(dst_p.add(i + 2 * V::PIXELS).cast::<u8>());
                (if m3 != 0 { s3 } else { p3 }).storeu(dst_p.add(i + 3 * V::PIXELS).cast::<u8>());
                let mask =
                    m0 | (m1 << V::PIXELS) | (m2 << (2 * V::PIXELS)) | (m3 << (3 * V::PIXELS));
                if first == usize::MAX {
                    first = i + mask.trailing_zeros() as usize;
                }
                last_end = i + (64 - mask.leading_zeros() as usize);
            } else {
                p0.storeu(dst_p.add(i).cast::<u8>());
                p1.storeu(dst_p.add(i + V::PIXELS).cast::<u8>());
                p2.storeu(dst_p.add(i + 2 * V::PIXELS).cast::<u8>());
                p3.storeu(dst_p.add(i + 3 * V::PIXELS).cast::<u8>());
            }
            i += 4 * V::PIXELS;
        }

        while i < lim1 {
            let s = V::loadu(src_p.add(i).cast::<u8>());
            let p = V::loadu(prev_p.add(i).cast::<u8>());
            let diff = s.xor(p);
            if diff.any_px_nonzero::<HAS_ALPHA>() {
                s.storeu(dst_p.add(i).cast::<u8>());
                let neq = diff.px_neq_mask::<HAS_ALPHA>();
                if first == usize::MAX {
                    first = i + neq.trailing_zeros() as usize;
                }
                last_end = i + (64 - neq.leading_zeros() as usize);
            } else {
                p.storeu(dst_p.add(i).cast::<u8>());
            }
            i += V::PIXELS;
        }

        for j in lim1..n {
            let s = src_p.add(j).read();
            let d = prev_p.add(j).read();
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
            } else {
                dst_p.add(j).write(d);
            }
        }
    }
    (first != usize::MAX).then_some((first, last_end))
}

/// Copies `n_px` 4-byte pixels from `src` into `dst` while checking in-register
/// whether every canonical pixel equals `first_word` and (when `HAS_ALPHA`)
/// whether every alpha byte equals `0xFF`.
///
/// # Safety
/// Caller must run under `V`'s required target features and guarantee
/// non-overlapping `src` (readable) and `dst` (writable) for `n_px * 4` bytes.
#[inline(always)]
pub(super) unsafe fn copy_and_scan_row<V: SimdBytes, const HAS_ALPHA: bool>(
    src: *const u8,
    dst: *mut u8,
    n_px: usize,
    first_word: u32,
) -> (bool, bool) {
    let lim = n_px & !(V::PIXELS - 1);
    // SAFETY: Caller runs under `V`'s required target features and guarantees
    // non-overlapping `src` (readable) and `dst` (writable) for `n_px * 4` bytes.
    unsafe {
        let alpha_mask = V::splat_u32(XRGB_ALPHA_MASK_U32);
        let first_vec = V::splat_u32(first_word);
        let mut dacc = V::zero();
        let mut aand = V::splat_u8(0xFF);
        let mut i = 0usize;
        while i < lim {
            let off = i * 4;
            let r = V::loadu(src.add(off));
            r.storeu(dst.add(off));
            let m = if HAS_ALPHA { r } else { r.or(alpha_mask) };
            dacc = dacc.or(m.xor(first_vec));
            if HAS_ALPHA {
                aand = aand.and(m);
            }
            i += V::PIXELS;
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
        let solid = tail_diff == 0 && !dacc.any_nonzero();
        let opaque = !HAS_ALPHA
            || ((tail_alpha & XRGB_ALPHA_MASK_U32) == XRGB_ALPHA_MASK_U32
                && !aand.andnot(alpha_mask).any_nonzero());
        (solid, opaque)
    }
}

/// Shared packed palette-index bounds validator for non-power-of-two palette
/// counts (`3`, `5..=15`, `17..=255`).
///
/// # Safety
/// Caller must run under `V`'s required target features.
#[inline(always)]
pub(super) unsafe fn validate_palette_indices<V: SimdBytes>(
    n_colors: usize,
    packed: &[u8],
) -> bool {
    let len = packed.len();
    // SAFETY: Caller runs under `V`'s required target features and all vector
    // offsets stay strictly within `0..len`.
    unsafe {
        if n_colors == 3 {
            let lim2 = len & !(2 * V::BYTES - 1);
            let mut acc0 = V::zero();
            let mut acc1 = V::zero();
            let mut i = 0usize;
            while i < lim2 {
                let v0 = V::loadu(packed.as_ptr().add(i));
                let v1 = V::loadu(packed.as_ptr().add(i + V::BYTES));
                acc0 = acc0.or(v0.and(v0.shr_u16_1()));
                acc1 = acc1.or(v1.and(v1.shr_u16_1()));
                i += 2 * V::BYTES;
            }
            if i + V::BYTES <= len {
                let v = V::loadu(packed.as_ptr().add(i));
                acc0 = acc0.or(v.and(v.shr_u16_1()));
                i += V::BYTES;
            }
            if acc0.or(acc1).and(V::splat_u8(0x55)).any_nonzero() {
                return false;
            }
            validate_palette_indices_scalar(3, &packed[i..])
        } else if (5..16).contains(&n_colors) {
            let lim = len & !(V::BYTES - 1);
            let mask_0f = V::splat_u8(0x0F);
            let mut max_lo = V::zero();
            let mut max_hi = V::zero();
            let mut i = 0usize;
            while i < lim {
                let v = V::loadu(packed.as_ptr().add(i));
                max_lo = max_lo.max_u8(v.and(mask_0f));
                // Unsigned byte max is lexicographic in `(hi_nibble, lo_nibble)`,
                // so `max(a, b) >> 4 == max(a >> 4, b >> 4)`; mask low nibbles
                // once after the loop before `shr_u16_4_hi_nibbles`.
                max_hi = max_hi.max_u8(v);
                i += V::BYTES;
            }
            let combined = max_lo.max_u8(mask_0f.andnot(max_hi).shr_u16_4_hi_nibbles());
            if combined.any_gt_u8((n_colors - 1) as u8) {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[lim..])
        } else if (17..MAX_PALETTE_COLORS).contains(&n_colors) {
            let lim2 = len & !(2 * V::BYTES - 1);
            let mut max0 = V::zero();
            let mut max1 = V::zero();
            let mut i = 0usize;
            while i < lim2 {
                max0 = max0.max_u8(V::loadu(packed.as_ptr().add(i)));
                max1 = max1.max_u8(V::loadu(packed.as_ptr().add(i + V::BYTES)));
                i += 2 * V::BYTES;
            }
            if i + V::BYTES <= len {
                max0 = max0.max_u8(V::loadu(packed.as_ptr().add(i)));
                i += V::BYTES;
            }
            if max0.max_u8(max1).any_gt_u8((n_colors - 1) as u8) {
                return false;
            }
            validate_palette_indices_scalar(n_colors, &packed[i..])
        } else {
            true
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_avx512 {
    use std::arch::x86_64::__m512i;
    use std::arch::x86_64::_mm512_add_epi8;
    use std::arch::x86_64::_mm512_and_si512;
    use std::arch::x86_64::_mm512_andnot_si512;
    use std::arch::x86_64::_mm512_cmpeq_epi8_mask;
    use std::arch::x86_64::_mm512_cmpneq_epi8_mask;
    use std::arch::x86_64::_mm512_loadu_si512;
    use std::arch::x86_64::_mm512_mask_storeu_epi8;
    use std::arch::x86_64::_mm512_maskz_loadu_epi8;
    use std::arch::x86_64::_mm512_max_epu8;
    use std::arch::x86_64::_mm512_or_si512;
    use std::arch::x86_64::_mm512_permutex2var_epi8;
    use std::arch::x86_64::_mm512_set1_epi8;
    use std::arch::x86_64::_mm512_set1_epi32;
    use std::arch::x86_64::_mm512_setzero_si512;
    use std::arch::x86_64::_mm512_srli_epi16;
    use std::arch::x86_64::_mm512_storeu_si512;
    use std::arch::x86_64::_mm512_sub_epi8;
    use std::arch::x86_64::_mm512_subs_epu8;
    use std::arch::x86_64::_mm512_test_epi32_mask;
    use std::arch::x86_64::_mm512_xor_si512;

    use super::SimdBytes;
    use crate::filtering::arch::intrinsics::_mm512_stream_si512;

    const SHIFT_LEFT1_IDX: [u8; 64] = {
        let mut t = [0u8; 64];
        t[0] = 63;
        let mut i = 1usize;
        while i < 64 {
            t[i] = (64 + i - 1) as u8;
            i += 1;
        }
        t
    };

    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub(in crate::filtering::arch) struct Avx512Bytes(__m512i);

    // SAFETY: `BYTES == 64` satisfies all power-of-two/alignment invariants;
    // every method carries `#[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]`
    // and honors `loadu`/`storeu`/`store_stream` contracts.
    unsafe impl SimdBytes for Avx512Bytes {
        const BYTES: usize = 64;

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn loadu(ptr: *const u8) -> Self {
            // SAFETY: Caller guarantees `ptr` is readable for 64 bytes.
            Self(unsafe { _mm512_loadu_si512(ptr.cast()) })
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn storeu(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is writable for 64 bytes.
            unsafe { _mm512_storeu_si512(ptr.cast(), self.0) };
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn store_stream(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is 64-byte aligned and writable for 64 bytes.
            unsafe { _mm512_stream_si512(ptr.cast::<__m512i>(), self.0) };
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn copy_lt64(src: *const u8, dst: *mut u8, len: usize) {
            let mask = (1u64 << len) - 1;
            // SAFETY: Caller guarantees `1 <= len < 64` and non-overlapping
            // readable `src` / writable `dst`; `mask` enables strictly `0..len`.
            unsafe {
                let v = _mm512_maskz_loadu_epi8(mask, src.cast());
                _mm512_mask_storeu_epi8(dst.cast(), mask, v);
            }
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn zero() -> Self {
            Self(_mm512_setzero_si512())
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn splat_u8(v: u8) -> Self {
            Self(_mm512_set1_epi8(v.cast_signed()))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn splat_u32(v: u32) -> Self {
            Self(_mm512_set1_epi32(v.cast_signed()))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn add_u8(self, rhs: Self) -> Self {
            Self(_mm512_add_epi8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn sub_u8(self, rhs: Self) -> Self {
            Self(_mm512_sub_epi8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn xor(self, rhs: Self) -> Self {
            Self(_mm512_xor_si512(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn or(self, rhs: Self) -> Self {
            Self(_mm512_or_si512(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn and(self, rhs: Self) -> Self {
            Self(_mm512_and_si512(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn andnot(self, rhs: Self) -> Self {
            Self(_mm512_andnot_si512(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn max_u8(self, rhs: Self) -> Self {
            Self(_mm512_max_epu8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn shr_u16_1(self) -> Self {
            Self(_mm512_srli_epi16::<1>(self.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn shr_u16_4_hi_nibbles(self) -> Self {
            Self(_mm512_srli_epi16::<4>(self.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn shift_in_last_byte(self, prev: Self) -> Self {
            let idx: __m512i = bytemuck::cast(SHIFT_LEFT1_IDX);
            Self(_mm512_permutex2var_epi8(prev.0, idx, self.0))
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn all_eq(self, other: Self) -> bool {
            _mm512_cmpeq_epi8_mask(self.0, other.0) == u64::MAX
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn any_nonzero(self) -> bool {
            _mm512_cmpneq_epi8_mask(self.0, _mm512_setzero_si512()) != 0
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn any_gt_u8(self, limit: u8) -> bool {
            let excess = _mm512_subs_epu8(self.0, _mm512_set1_epi8(limit.cast_signed()));
            _mm512_cmpneq_epi8_mask(excess, _mm512_setzero_si512()) != 0
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn any_px_nonzero<const HAS_ALPHA: bool>(self) -> bool {
            let mask16 = if HAS_ALPHA {
                _mm512_test_epi32_mask(self.0, self.0)
            } else {
                _mm512_test_epi32_mask(self.0, _mm512_set1_epi32(0x00FF_FFFFu32.cast_signed()))
            };
            mask16 != 0
        }

        #[inline]
        #[target_feature(enable = "avx512bw,avx512vl,avx512vbmi")]
        unsafe fn px_neq_mask<const HAS_ALPHA: bool>(self) -> u64 {
            let mask16 = if HAS_ALPHA {
                _mm512_test_epi32_mask(self.0, self.0)
            } else {
                _mm512_test_epi32_mask(self.0, _mm512_set1_epi32(0x00FF_FFFFu32.cast_signed()))
            };
            u64::from(mask16)
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) use x86_avx512::Avx512Bytes;

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
mod x86_avx2 {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_storeu_si128;
    use std::arch::x86_64::_mm256_add_epi8;
    use std::arch::x86_64::_mm256_alignr_epi8;
    use std::arch::x86_64::_mm256_and_si256;
    use std::arch::x86_64::_mm256_andnot_si256;
    use std::arch::x86_64::_mm256_castsi256_ps;
    use std::arch::x86_64::_mm256_cmpeq_epi32;
    use std::arch::x86_64::_mm256_loadu_si256;
    use std::arch::x86_64::_mm256_max_epu8;
    use std::arch::x86_64::_mm256_movemask_ps;
    use std::arch::x86_64::_mm256_or_si256;
    use std::arch::x86_64::_mm256_permute2x128_si256;
    use std::arch::x86_64::_mm256_set1_epi8;
    use std::arch::x86_64::_mm256_set1_epi32;
    use std::arch::x86_64::_mm256_setzero_si256;
    use std::arch::x86_64::_mm256_srli_epi16;
    use std::arch::x86_64::_mm256_storeu_si256;
    use std::arch::x86_64::_mm256_sub_epi8;
    use std::arch::x86_64::_mm256_subs_epu8;
    use std::arch::x86_64::_mm256_testz_si256;
    use std::arch::x86_64::_mm256_xor_si256;

    use super::SimdBytes;
    use crate::filtering::arch::intrinsics::_mm256_stream_si256;

    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub(in crate::filtering::arch) struct Avx2Bytes(__m256i);

    // SAFETY: `BYTES == 32` satisfies all power-of-two/alignment invariants;
    // every method carries `#[target_feature(enable = "avx2")]` and honors
    // `loadu`/`storeu`/`store_stream` contracts.
    unsafe impl SimdBytes for Avx2Bytes {
        const BYTES: usize = 32;

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn loadu(ptr: *const u8) -> Self {
            // SAFETY: Caller guarantees `ptr` is readable for 32 bytes.
            Self(unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) })
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn storeu(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is writable for 32 bytes.
            unsafe { _mm256_storeu_si256(ptr.cast::<__m256i>(), self.0) };
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn store_stream(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is 32-byte aligned and writable for 32 bytes.
            unsafe { _mm256_stream_si256(ptr.cast::<__m256i>(), self.0) };
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        unsafe fn copy_lt64(src: *const u8, dst: *mut u8, len: usize) {
            // SAFETY: Caller guarantees `1 <= len < 64` and non-overlapping
            // readable `src` / writable `dst`; each branch accesses strictly
            // inside `[0..len)`.
            unsafe {
                if len >= 32 {
                    let a = _mm256_loadu_si256(src.cast::<__m256i>());
                    let b = _mm256_loadu_si256(src.add(len - 32).cast::<__m256i>());
                    _mm256_storeu_si256(dst.cast::<__m256i>(), a);
                    _mm256_storeu_si256(dst.add(len - 32).cast::<__m256i>(), b);
                } else if len >= 16 {
                    let a = _mm_loadu_si128(src.cast::<__m128i>());
                    let b = _mm_loadu_si128(src.add(len - 16).cast::<__m128i>());
                    _mm_storeu_si128(dst.cast::<__m128i>(), a);
                    _mm_storeu_si128(dst.add(len - 16).cast::<__m128i>(), b);
                } else if len >= 8 {
                    let a = src.cast::<u64>().read_unaligned();
                    let b = src.add(len - 8).cast::<u64>().read_unaligned();
                    dst.cast::<u64>().write_unaligned(a);
                    dst.add(len - 8).cast::<u64>().write_unaligned(b);
                } else if len >= 4 {
                    let a = src.cast::<u32>().read_unaligned();
                    let b = src.add(len - 4).cast::<u32>().read_unaligned();
                    dst.cast::<u32>().write_unaligned(a);
                    dst.add(len - 4).cast::<u32>().write_unaligned(b);
                } else if len >= 2 {
                    let a = src.cast::<u16>().read_unaligned();
                    let b = src.add(len - 2).cast::<u16>().read_unaligned();
                    dst.cast::<u16>().write_unaligned(a);
                    dst.add(len - 2).cast::<u16>().write_unaligned(b);
                } else {
                    *dst = *src;
                }
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn zero() -> Self {
            Self(_mm256_setzero_si256())
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn splat_u8(v: u8) -> Self {
            Self(_mm256_set1_epi8(v.cast_signed()))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn splat_u32(v: u32) -> Self {
            Self(_mm256_set1_epi32(v.cast_signed()))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn add_u8(self, rhs: Self) -> Self {
            Self(_mm256_add_epi8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn sub_u8(self, rhs: Self) -> Self {
            Self(_mm256_sub_epi8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn xor(self, rhs: Self) -> Self {
            Self(_mm256_xor_si256(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn or(self, rhs: Self) -> Self {
            Self(_mm256_or_si256(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn and(self, rhs: Self) -> Self {
            Self(_mm256_and_si256(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn andnot(self, rhs: Self) -> Self {
            Self(_mm256_andnot_si256(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn max_u8(self, rhs: Self) -> Self {
            Self(_mm256_max_epu8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn shr_u16_1(self) -> Self {
            Self(_mm256_srli_epi16::<1>(self.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn shr_u16_4_hi_nibbles(self) -> Self {
            Self(_mm256_srli_epi16::<4>(self.0))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn shift_in_last_byte(self, prev: Self) -> Self {
            let prev_lane = _mm256_permute2x128_si256::<0x21>(prev.0, self.0);
            Self(_mm256_alignr_epi8::<15>(self.0, prev_lane))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn all_eq(self, other: Self) -> bool {
            let diff = _mm256_xor_si256(self.0, other.0);
            _mm256_testz_si256(diff, diff) != 0
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn any_nonzero(self) -> bool {
            _mm256_testz_si256(self.0, self.0) == 0
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn any_gt_u8(self, limit: u8) -> bool {
            let excess = _mm256_subs_epu8(self.0, _mm256_set1_epi8(limit.cast_signed()));
            _mm256_testz_si256(excess, excess) == 0
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn any_px_nonzero<const HAS_ALPHA: bool>(self) -> bool {
            if HAS_ALPHA {
                _mm256_testz_si256(self.0, self.0) == 0
            } else {
                _mm256_testz_si256(self.0, _mm256_set1_epi32(0x00FF_FFFFu32.cast_signed())) == 0
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn px_neq_mask<const HAS_ALPHA: bool>(self) -> u64 {
            let masked = if HAS_ALPHA {
                self.0
            } else {
                _mm256_and_si256(self.0, _mm256_set1_epi32(0x00FF_FFFFu32.cast_signed()))
            };
            let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                masked,
                _mm256_setzero_si256(),
            )))
            .cast_unsigned();
            u64::from((!eq) & 0xFF)
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
pub(super) use x86_avx2::Avx2Bytes;

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
mod x86_ssse3 {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::_mm_add_epi8;
    use std::arch::x86_64::_mm_alignr_epi8;
    use std::arch::x86_64::_mm_and_si128;
    use std::arch::x86_64::_mm_andnot_si128;
    use std::arch::x86_64::_mm_castsi128_ps;
    use std::arch::x86_64::_mm_cmpeq_epi8;
    use std::arch::x86_64::_mm_cmpeq_epi32;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_max_epu8;
    use std::arch::x86_64::_mm_movemask_epi8;
    use std::arch::x86_64::_mm_movemask_ps;
    use std::arch::x86_64::_mm_or_si128;
    use std::arch::x86_64::_mm_set1_epi8;
    use std::arch::x86_64::_mm_set1_epi32;
    use std::arch::x86_64::_mm_setzero_si128;
    use std::arch::x86_64::_mm_srli_epi16;
    use std::arch::x86_64::_mm_storeu_si128;
    use std::arch::x86_64::_mm_sub_epi8;
    use std::arch::x86_64::_mm_subs_epu8;
    use std::arch::x86_64::_mm_xor_si128;

    use super::SimdBytes;
    use crate::filtering::arch::intrinsics::_mm_stream_si128;

    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub(in crate::filtering::arch) struct Ssse3Bytes(__m128i);

    // SAFETY: `BYTES == 16` satisfies all power-of-two/alignment invariants;
    // every method carries `#[target_feature(enable = "ssse3")]` and honors
    // `loadu`/`storeu`/`store_stream` contracts.
    unsafe impl SimdBytes for Ssse3Bytes {
        const BYTES: usize = 16;

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn loadu(ptr: *const u8) -> Self {
            // SAFETY: Caller guarantees `ptr` is readable for 16 bytes.
            Self(unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) })
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn storeu(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is writable for 16 bytes.
            unsafe { _mm_storeu_si128(ptr.cast::<__m128i>(), self.0) };
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn store_stream(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is 16-byte aligned and writable for 16 bytes.
            unsafe { _mm_stream_si128(ptr.cast::<__m128i>(), self.0) };
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = "ssse3")]
        unsafe fn copy_lt64(src: *const u8, dst: *mut u8, len: usize) {
            // SAFETY: Caller guarantees `1 <= len < 64` and non-overlapping
            // readable `src` / writable `dst`; each branch accesses strictly
            // inside `[0..len)`.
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

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn zero() -> Self {
            Self(_mm_setzero_si128())
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn splat_u8(v: u8) -> Self {
            Self(_mm_set1_epi8(v.cast_signed()))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn splat_u32(v: u32) -> Self {
            Self(_mm_set1_epi32(v.cast_signed()))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn add_u8(self, rhs: Self) -> Self {
            Self(_mm_add_epi8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn sub_u8(self, rhs: Self) -> Self {
            Self(_mm_sub_epi8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn xor(self, rhs: Self) -> Self {
            Self(_mm_xor_si128(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn or(self, rhs: Self) -> Self {
            Self(_mm_or_si128(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn and(self, rhs: Self) -> Self {
            Self(_mm_and_si128(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn andnot(self, rhs: Self) -> Self {
            Self(_mm_andnot_si128(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn max_u8(self, rhs: Self) -> Self {
            Self(_mm_max_epu8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn shr_u16_1(self) -> Self {
            Self(_mm_srli_epi16::<1>(self.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn shr_u16_4_hi_nibbles(self) -> Self {
            Self(_mm_srli_epi16::<4>(self.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn shift_in_last_byte(self, prev: Self) -> Self {
            Self(_mm_alignr_epi8::<15>(self.0, prev.0))
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn all_eq(self, other: Self) -> bool {
            _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, other.0)) == 0xFFFF
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn any_nonzero(self) -> bool {
            _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, _mm_setzero_si128())) != 0xFFFF
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn any_gt_u8(self, limit: u8) -> bool {
            let excess = _mm_subs_epu8(self.0, _mm_set1_epi8(limit.cast_signed()));
            _mm_movemask_epi8(_mm_cmpeq_epi8(excess, _mm_setzero_si128())) != 0xFFFF
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn any_px_nonzero<const HAS_ALPHA: bool>(self) -> bool {
            let masked = if HAS_ALPHA {
                self.0
            } else {
                _mm_and_si128(self.0, _mm_set1_epi32(0x00FF_FFFFu32.cast_signed()))
            };
            _mm_movemask_epi8(_mm_cmpeq_epi8(masked, _mm_setzero_si128())) != 0xFFFF
        }

        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn px_neq_mask<const HAS_ALPHA: bool>(self) -> u64 {
            let masked = if HAS_ALPHA {
                self.0
            } else {
                _mm_and_si128(self.0, _mm_set1_epi32(0x00FF_FFFFu32.cast_signed()))
            };
            let eq = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                masked,
                _mm_setzero_si128(),
            )))
            .cast_unsigned();
            u64::from((!eq) & 0xF)
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
pub(super) use x86_ssse3::Ssse3Bytes;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod aarch64_neon {
    use std::arch::aarch64::uint8x16_t;
    use std::arch::aarch64::uint32x4_t;
    use std::arch::aarch64::vaddq_u8;
    use std::arch::aarch64::vaddvq_u32;
    use std::arch::aarch64::vandq_u8;
    use std::arch::aarch64::vandq_u32;
    use std::arch::aarch64::vbicq_u8;
    use std::arch::aarch64::vdupq_n_u8;
    use std::arch::aarch64::vdupq_n_u32;
    use std::arch::aarch64::veorq_u8;
    use std::arch::aarch64::vextq_u8;
    use std::arch::aarch64::vld1q_u8;
    use std::arch::aarch64::vmaxq_u8;
    use std::arch::aarch64::vmaxvq_u8;
    use std::arch::aarch64::vmaxvq_u32;
    use std::arch::aarch64::vorrq_u8;
    use std::arch::aarch64::vreinterpretq_u8_u32;
    use std::arch::aarch64::vreinterpretq_u32_u8;
    use std::arch::aarch64::vshrq_n_u8;
    use std::arch::aarch64::vst1q_u8;
    use std::arch::aarch64::vsubq_u8;
    use std::arch::aarch64::vtstq_u32;

    use super::SimdBytes;

    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub(in crate::filtering::arch) struct NeonBytes(uint8x16_t);

    // SAFETY: `BYTES == 16` satisfies `{16, 32, 64}` and leaves `PIXELS`
    // default; every method carries `#[target_feature(enable = "neon")]` and
    // honors `loadu`/`storeu`/`store_stream` contracts.
    unsafe impl SimdBytes for NeonBytes {
        const BYTES: usize = 16;

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn loadu(ptr: *const u8) -> Self {
            // SAFETY: Caller guarantees `ptr` is readable for 16 bytes.
            Self(unsafe { vld1q_u8(ptr) })
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn storeu(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is writable for 16 bytes.
            unsafe { vst1q_u8(ptr, self.0) };
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn store_stream(self, ptr: *mut u8) {
            // SAFETY: Caller guarantees `ptr` is writable for 16 bytes.
            unsafe { vst1q_u8(ptr, self.0) };
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn zero() -> Self {
            Self(vdupq_n_u8(0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn splat_u8(v: u8) -> Self {
            Self(vdupq_n_u8(v))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn splat_u32(v: u32) -> Self {
            Self(vreinterpretq_u8_u32(vdupq_n_u32(v)))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn add_u8(self, rhs: Self) -> Self {
            Self(vaddq_u8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn sub_u8(self, rhs: Self) -> Self {
            Self(vsubq_u8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn xor(self, rhs: Self) -> Self {
            Self(veorq_u8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn or(self, rhs: Self) -> Self {
            Self(vorrq_u8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn and(self, rhs: Self) -> Self {
            Self(vandq_u8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn andnot(self, rhs: Self) -> Self {
            // `vbicq_u8(a, b)` computes `a & !b`.
            Self(vbicq_u8(rhs.0, self.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn max_u8(self, rhs: Self) -> Self {
            Self(vmaxq_u8(self.0, rhs.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn shr_u16_1(self) -> Self {
            Self(vshrq_n_u8::<1>(self.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn shr_u16_4_hi_nibbles(self) -> Self {
            Self(vshrq_n_u8::<4>(self.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn shift_in_last_byte(self, prev: Self) -> Self {
            Self(vextq_u8::<15>(prev.0, self.0))
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn all_eq(self, other: Self) -> bool {
            vmaxvq_u8(veorq_u8(self.0, other.0)) == 0
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn any_nonzero(self) -> bool {
            vmaxvq_u8(self.0) != 0
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn any_gt_u8(self, limit: u8) -> bool {
            vmaxvq_u8(self.0) > limit
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn any_px_nonzero<const HAS_ALPHA: bool>(self) -> bool {
            let m = if HAS_ALPHA {
                self.0
            } else {
                vandq_u8(self.0, vreinterpretq_u8_u32(vdupq_n_u32(0x00FF_FFFF)))
            };
            vmaxvq_u32(vreinterpretq_u32_u8(m)) != 0
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn px_neq_mask<const HAS_ALPHA: bool>(self) -> u64 {
            const LANE_WEIGHTS: [u32; 4] = [1, 2, 4, 8];
            let m = vreinterpretq_u32_u8(if HAS_ALPHA {
                self.0
            } else {
                vandq_u8(self.0, vreinterpretq_u8_u32(vdupq_n_u32(0x00FF_FFFF)))
            });
            let weights: uint32x4_t = bytemuck::cast(LANE_WEIGHTS);
            u64::from(vaddvq_u32(vandq_u32(vtstq_u32(m, m), weights)))
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub(super) use aarch64_neon::NeonBytes;

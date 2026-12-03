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

//! Architecture-specific SIMD backends and runtime tier selection for pixel
//! filtering, tile unfiltering, and shadow diffing.
//!
//! Platform selection:
//! - `x86_64` (non-Miri): `cfg`-pruned runtime dispatch across `avx512`
//!   (512-bit), `avx2` (256-bit), `ssse3` (128-bit), and `scalar`
//!   (`ScalarKernel`), pruning tiers strictly below the compile-time target
//!   baseline and folding away runtime dispatch completely when compiled
//!   statically with AVX-512. Runtime feature detection caches CPUID in a
//!   relaxed `AtomicU8` after the first call. Each SIMD kernel is a private
//!   zero-sized capability token constructed exclusively inside runtime-verified
//!   `#[target_feature]` dispatch trampolines (`WithRowKernel` /
//!   `UnsafeWithRowKernel`) so every `RowKernel` method inlines directly into
//!   the loop with zero per-row calls and zero ISA leakage into baseline code.
//! - `aarch64` (non-Miri): AArch64 NEON backend in `neon`.
//! - Fallback / Miri: portable scalar backend in `scalar`.

#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;

mod scalar;
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
mod simd_bytes;

#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        not(miri),
        not(target_feature = "ssse3"),
        not(target_feature = "avx2"),
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )),
    ),
))]
pub(crate) use scalar::ScalarKernel;
#[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(super) use scalar::Tier;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;

#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(super) use neon::Tier;

/// Visitor executed inside a verified architecture tier's `#[target_feature]`
/// context with that tier's zero-sized [`RowKernel`] token.
pub(crate) trait WithRowKernel {
    type Output;

    fn call<K: RowKernel>(self, kernel: K) -> Self::Output;
}

/// Unsafe visitor executed inside a verified architecture tier's
/// `#[target_feature]` context when `call` carries caller-upheld memory safety
/// preconditions.
pub(crate) trait UnsafeWithRowKernel {
    type Output;

    /// # Safety
    /// Callers of [`Tier::dispatch_unsafe`] and
    /// [`Tier::dispatch_unsafe_out_of_line`] must uphold all memory-safety
    /// preconditions required by `Self::call`.
    unsafe fn call<K: RowKernel>(self, kernel: K) -> Self::Output;
}

/// Compiled x86_64 SIMD execution tier, pruned to tiers at or above the
/// compile-time baseline target features.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum X86Tier {
    #[cfg(all(
        not(target_feature = "ssse3"),
        not(target_feature = "avx2"),
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )),
    ))]
    Scalar,
    #[cfg(all(
        not(target_feature = "avx2"),
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )),
    ))]
    Ssse3,
    #[cfg(not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )))]
    Avx2,
    Avx512,
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(super) use X86Tier as Tier;

#[cfg(all(
    target_arch = "x86_64",
    not(miri),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
mod detect {
    use std::arch::is_x86_feature_detected;
    use std::sync::atomic::AtomicU8;
    use std::sync::atomic::Ordering;

    use super::X86Tier;

    #[cfg(all(not(target_feature = "ssse3"), not(target_feature = "avx2")))]
    const TIER_SCALAR: u8 = 1;
    #[cfg(not(target_feature = "avx2"))]
    const TIER_SSSE3: u8 = 2;
    const TIER_AVX2: u8 = 3;
    const TIER_AVX512: u8 = 4;

    static CACHED_TIER: AtomicU8 = AtomicU8::new(0);

    #[cold]
    #[inline(never)]
    fn detect_uncached() -> X86Tier {
        let (tier, code) = if is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi")
        {
            (X86Tier::Avx512, TIER_AVX512)
        } else {
            cfg_select! {
                target_feature = "avx2" => (X86Tier::Avx2, TIER_AVX2),
                target_feature = "ssse3" => {
                    if is_x86_feature_detected!("avx2") {
                        (X86Tier::Avx2, TIER_AVX2)
                    } else {
                        (X86Tier::Ssse3, TIER_SSSE3)
                    }
                },
                _ => {
                    if is_x86_feature_detected!("avx2") {
                        (X86Tier::Avx2, TIER_AVX2)
                    } else if is_x86_feature_detected!("ssse3") {
                        (X86Tier::Ssse3, TIER_SSSE3)
                    } else {
                        (X86Tier::Scalar, TIER_SCALAR)
                    }
                },
            }
        };
        CACHED_TIER.store(code, Ordering::Relaxed);
        tier
    }

    #[inline(always)]
    pub(super) fn detect_tier() -> X86Tier {
        match CACHED_TIER.load(Ordering::Relaxed) {
            #[cfg(all(not(target_feature = "ssse3"), not(target_feature = "avx2")))]
            TIER_SCALAR => X86Tier::Scalar,
            #[cfg(not(target_feature = "avx2"))]
            TIER_SSSE3 => X86Tier::Ssse3,
            TIER_AVX2 => X86Tier::Avx2,
            TIER_AVX512 => X86Tier::Avx512,
            _ => detect_uncached(),
        }
    }
}

/// Defines a single-pass `SIMD + aes` active `RowBand2D` finisher inside an
/// x86 SIMD tier module (`avx512`, `avx2`, or `ssse3`). Walks each remaining
/// row strictly contiguously from `x = 0..width` (zero 512 B prefetcher holes),
/// executing `CopyAndAbsorb` in-place on `bbox.full` quadrants and absorbing
/// `!bbox.full` active quadrants directly from the L1d-hot 512 B `shadow` chunk
/// just scanned by `diff_and_update_row`, with VEX `vaesenc` (zero `vzeroupper`
/// transitions on AVX2/AVX-512) and a `copy_and_absorb` fast exit once
/// `full_count == n_qx`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
macro_rules! impl_finish_active_row_band_aes {
    ($base_feat:literal, $aes_feat:literal) => {
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn diff_and_update_row_band_2d_impl<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
        ) {
            // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
            unsafe {
                crate::filtering::phase_a::diff_and_update_row_band_2d_with::<Kernel, HAS_ALPHA>(
                    kernel, ctx,
                );
            }
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn diff_and_update_active_band_fallback<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            qx_bboxes: &mut [crate::filtering::phase_a::QuadBbox],
            trigger_y: usize,
            full_count: usize,
        ) {
            // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
            unsafe {
                crate::filtering::phase_a::finish_active_row_band_2d_with::<Kernel, HAS_ALPHA>(
                    kernel, ctx, qx_bboxes, trigger_y, full_count,
                );
            }
        }

        #[inline(never)]
        #[target_feature(enable = $aes_feat)]
        unsafe fn diff_and_update_active_band_aes<const HAS_ALPHA: bool>(
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            qx_bboxes: &mut [crate::filtering::phase_a::QuadBbox],
            trigger_y: usize,
            mut full_count: usize,
        ) {
            use std::arch::x86_64::_mm_set1_epi32;
            use std::mem::MaybeUninit;
            use std::ptr;
            use std::slice;
            use std::sync::atomic::Ordering;

            use crate::filtering::phase_a::CROP_CACHE_LOOKUP_MIN_PIXELS;
            use crate::filtering::phase_a::CROP_MAX_AREA_PCT;
            use crate::filtering::phase_a::STACK_HASH_CAP;
            use crate::filtering::phase_a::SlotDirty;
            use crate::filtering::tile_hash::BandRowAction;
            use crate::filtering::tile_hash::RowTileHasher;
            use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
            use crate::filtering::tile_hash::x86_aes;
            use crate::serialization::framing::SUBTILE_W;
            use crate::vec4u8::Vec4u8;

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
                    let area =
                        usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                    (area >= CROP_CACHE_LOOKUP_MIN_PIXELS).then_some(BandRowAction::AbsorbShadow)
                } else {
                    None
                };
                if let Some(next) = start_next {
                    // SAFETY: Rows `[y0, trigger_y]` are finalized in `shadow`.
                    let h = unsafe {
                        x86_aes::start_row_hasher_from_shadow::<HAS_ALPHA>(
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

            let rk = x86_aes::load_key_block(&key.round_key);
            let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let src_base = ctx.data.ptr();

            for y in (trigger_y + 1)..y1 {
                if full_count == n_qx {
                    // SAFETY: Bounds validated above; every hasher slot is initialized.
                    unsafe {
                        x86_aes::copy_and_absorb_band_rows::<HAS_ALPHA, false>(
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
                // SAFETY: `[y0, y1)` bounds validated above; `shadow` is exclusively owned.
                let sh_row_base = unsafe { ctx.shadow.base.add(row_off) };
                let (_, row_after) = ctx.aos.split_at(y * stride_px);
                let (mut rem_aos, _) = row_after.split_at(width);
                // SAFETY: `sh_row_base` is valid for `width` exclusively owned `Vec4u8` pixels.
                let dst_row =
                    unsafe { slice::from_raw_parts_mut(sh_row_base.cast::<Vec4u8>(), width) };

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
                        // transitioned to `CopyAndAbsorb` on an earlier row; `src_row_base`
                        // and `sh_row_base` are valid for `width * 4` bytes on row `y`.
                        let h = unsafe { slot_h.assume_init_mut() };
                        // SAFETY: Caller verified AES-NI support and exclusive row bounds.
                        unsafe {
                            x86_aes::x86_absorb_one_hasher_row!(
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
                        // SAFETY: Caller guarantees this tier's SIMD feature is enabled.
                        if let Some((fx, lx)) =
                            crate::filtering::RowDiffKernel::diff_and_update_row::<HAS_ALPHA>(
                                unsafe { Kernel::new_unchecked() },
                                src_chunk,
                                dst_chunk,
                            )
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
                            // SAFETY: Caller verified AES-NI support and exclusive row bounds.
                            unsafe {
                                x86_aes::x86_absorb_one_hasher_row!(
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
                            let area = usize::from(bbox.max_x - bbox.min_x)
                                * usize::from(bbox.max_y - bbox.min_y);
                            if became_full
                                || (ctx.cache_non_empty && area >= CROP_CACHE_LOOKUP_MIN_PIXELS)
                            {
                                // SAFETY: Rows `[y0, y]` are finalized in `shadow`.
                                let h = unsafe {
                                    x86_aes::start_row_hasher_from_shadow::<HAS_ALPHA>(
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
                x86_aes::finish_band_hashers(key, qx_actions, qx_hashers, ctx.slot_base, scans);
            }

            for (slot, bbox) in ctx.dirty_slots.iter().zip(qx_bboxes.iter()) {
                if bbox.full {
                    slot.store(SlotDirty::FULL_RAW, Ordering::Relaxed);
                } else if bbox.is_dirty() {
                    let crop_area =
                        usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                    let has_quad_hash =
                        ctx.cache_non_empty && crop_area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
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

        #[cold]
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn diff_and_update_single_quad_impl<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            qx: usize,
            prev_hash: &mut crate::filtering::tile_hash::TileHash,
        ) -> bool {
            // SAFETY: Caller upholds disjoint-row shadow bounds and exclusive `qx` ownership.
            unsafe {
                crate::filtering::phase_a::diff_and_update_single_quad_with::<Kernel, HAS_ALPHA>(
                    kernel, ctx, scans, qx, prev_hash,
                )
            }
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn screen_and_diff_row_band_fallback<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            prev_hashes: &mut [crate::filtering::tile_hash::TileHash],
        ) -> bool {
            // SAFETY: Caller upholds disjoint-row shadow bounds and hash-slice invariants.
            unsafe {
                crate::filtering::phase_a::screen_and_diff_row_band_2d_with::<Kernel, HAS_ALPHA>(
                    kernel,
                    ctx,
                    scans,
                    prev_hashes,
                )
            }
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn finish_screen_bailout_impl<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            start_qx: usize,
            prev_hashes: &mut [crate::filtering::tile_hash::TileHash],
        ) -> bool {
            use crate::filtering::phase_a::ActiveRowBandCtx;
            use crate::filtering::phase_a::ShadowRows;
            use crate::serialization::framing::SUBTILE_W;

            let x_start = start_qx * SUBTILE_W;
            let (_, shifted_data) = ctx.data.split_at(x_start * 4);
            let (_, shifted_aos) = ctx.aos.split_at(x_start);
            // SAFETY: Caller guarantees `start_qx < n_qx`, so `x_start < ctx.width`.
            let shifted_shadow = ShadowRows {
                base: unsafe { ctx.shadow.base.add(x_start * 4) },
                stride: ctx.stride,
            };
            let rem_ctx = ActiveRowBandCtx {
                data: shifted_data,
                aos: shifted_aos,
                shadow: &shifted_shadow,
                width: ctx.width - x_start,
                stride: ctx.stride,
                y0: ctx.y0,
                y1: ctx.y1,
                slot_base: ctx.slot_base + start_qx,
                dirty_slots: &ctx.dirty_slots[start_qx..],
                slot_scans: ctx.slot_scans,
                cache_non_empty: ctx.cache_non_empty,
            };
            // SAFETY: Shifted `rem_ctx` covers `[x_start, ctx.width) x [ctx.y0, ctx.y1)`
            // exclusively owned by this worker.
            unsafe {
                diff_and_update_row_band_2d_impl::<HAS_ALPHA>(kernel, &rem_ctx);
                crate::filtering::phase_a::sync_band_quad_hashes::<HAS_ALPHA>(
                    ctx,
                    scans,
                    start_qx,
                    prev_hashes,
                    true,
                    true,
                )
            }
        }

        #[inline(never)]
        #[target_feature(enable = $aes_feat)]
        unsafe fn screen_and_diff_row_band_aes<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            prev_hashes: &mut [crate::filtering::tile_hash::TileHash],
        ) -> bool {
            use std::arch::x86_64::_mm_aesenc_si128;
            use std::arch::x86_64::_mm_loadu_si128;
            use std::arch::x86_64::_mm_or_si128;
            use std::arch::x86_64::_mm_set1_epi32;
            use std::arch::x86_64::_mm_xor_si128;

            use crate::filtering::phase_a::SCREEN_MAX_MISMATCHES;
            use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
            use crate::filtering::tile_hash::leaf_meta;
            use crate::filtering::tile_hash::x86_aes;
            use crate::serialization::framing::SUBTILE_W;
            use crate::serialization::framing::TileRect;

            let width = ctx.width;
            let stride = ctx.stride;
            let y0 = ctx.y0;
            let y1 = ctx.y1;
            let ch = y1 - y0;
            let n_qx = ctx.dirty_slots.len();
            assert_eq!(prev_hashes.len(), n_qx);
            if width == 0 || ch == 0 {
                return true;
            }
            let last_end = (y1 - 1) * stride + width * 4;
            assert!(last_end <= ctx.data.len());

            let key = scans.key();
            let rk = x86_aes::load_key_block(&key.round_key);
            let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let src_base = ctx.data.ptr();
            let (full_meta_lo, full_meta_hi) = leaf_meta(SUBTILE_W as u32, ch as u32);
            let mut mismatches = 0usize;

            // Screen one `<= 128x128` quadrant at a time (`64 KiB` L2-hot working
            // set, 4 accumulator lanes + `rk`/`alpha_mask` with zero XMM spills
            // and no software prefetch so hardware L2 stride/stream prefetchers
            // run uncontended across 1T..16C and avoid PC-alignment cliffs).
            for qx in 0..n_qx {
                let x0 = qx * SUBTILE_W;
                let cw = (width - x0).min(SUBTILE_W);
                let q_hash = if cw == SUBTILE_W {
                    let (mut lanes, meta) = x86_aes::init_lanes(key, full_meta_lo, full_meta_hi);
                    // SAFETY: Validated `last_end <= ctx.data.len()` above.
                    let mut row_ptr = unsafe { src_base.add(y0 * stride + x0 * 4) };
                    for _ in 0..ch {
                        // SAFETY: `cw == SUBTILE_W == 128` (`512` bytes) is strictly in bounds.
                        unsafe {
                            for off in [0usize, 64, 128, 192, 256, 320, 384, 448] {
                                let mut v0 = _mm_loadu_si128(row_ptr.add(off).cast());
                                let mut v1 = _mm_loadu_si128(row_ptr.add(off + 16).cast());
                                let mut v2 = _mm_loadu_si128(row_ptr.add(off + 32).cast());
                                let mut v3 = _mm_loadu_si128(row_ptr.add(off + 48).cast());
                                if !HAS_ALPHA {
                                    v0 = _mm_or_si128(v0, alpha_mask);
                                    v1 = _mm_or_si128(v1, alpha_mask);
                                    v2 = _mm_or_si128(v2, alpha_mask);
                                    v3 = _mm_or_si128(v3, alpha_mask);
                                }
                                lanes[0] = _mm_aesenc_si128(_mm_xor_si128(lanes[0], v0), rk);
                                lanes[1] = _mm_aesenc_si128(_mm_xor_si128(lanes[1], v1), rk);
                                lanes[2] = _mm_aesenc_si128(_mm_xor_si128(lanes[2], v2), rk);
                                lanes[3] = _mm_aesenc_si128(_mm_xor_si128(lanes[3], v3), rk);
                            }
                            row_ptr = row_ptr.add(stride);
                        }
                    }
                    x86_aes::finalize(key, lanes, meta)
                } else {
                    let qrect = TileRect {
                        x: x0 as u32,
                        y: y0 as u32,
                        w: cw as u32,
                        h: ch as u32,
                    };
                    // SAFETY: Validated `last_end <= ctx.data.len()` above.
                    unsafe {
                        x86_aes::hash_rect_only_raw::<HAS_ALPHA>(key, src_base, stride, qrect)
                    }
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

        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn detect_copy_rects_after_tier0_impl<const HAS_ALPHA: bool>(
            kernel: Kernel,
            aos: crate::buffer_pointer::BufferPointer<crate::vec4u8::Vec4u8>,
            prev: &[crate::vec4u8::Vec4u8],
            width: usize,
            stride_px: usize,
            band_y0: usize,
            band_y1: usize,
            grid: &crate::filtering::scroll::Tier0Grid,
            hints: &crate::filtering::scroll::FrameHints,
            out: &mut Vec<crate::serialization::framing::CopyRect>,
        ) {
            // SAFETY: Caller upholds band and buffer bounds invariants.
            unsafe {
                crate::filtering::scroll::detect_copy_rects_after_tier0_with::<Kernel, HAS_ALPHA>(
                    kernel, aos, prev, width, stride_px, band_y0, band_y1, grid, hints, out,
                );
            }
        }
    };
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512;

#[cfg(all(
    target_arch = "x86_64",
    not(miri),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
mod avx2;

#[cfg(all(
    target_arch = "x86_64",
    not(miri),
    not(target_feature = "avx2"),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
mod ssse3;

#[cfg(all(target_arch = "x86_64", not(miri)))]
macro_rules! define_tier_dispatch {
    (
        dispatch: $dispatch_fn:ident,
        dispatch_ool: $dispatch_ool_fn:ident,
        dispatch_unsafe: $dispatch_unsafe_fn:ident,
        dispatch_unsafe_ool: $dispatch_unsafe_ool_fn:ident,
        tier_mod: $tier_mod:ident,
        feature: $feat:literal,
    ) => {
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $dispatch_fn<V: WithRowKernel>(visitor: V) -> V::Output {
            // SAFETY: Caller verified `$feat` CPU support via `X86Tier`.
            let kernel = unsafe { $tier_mod::Kernel::new_unchecked() };
            visitor.call(kernel)
        }

        #[inline(never)]
        #[target_feature(enable = $feat)]
        unsafe fn $dispatch_ool_fn<V: WithRowKernel>(visitor: V) -> V::Output {
            // SAFETY: Caller verified `$feat` CPU support via `X86Tier`.
            let kernel = unsafe { $tier_mod::Kernel::new_unchecked() };
            visitor.call(kernel)
        }

        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $dispatch_unsafe_fn<V: UnsafeWithRowKernel>(visitor: V) -> V::Output {
            // SAFETY: Caller verified `$feat` CPU support via `X86Tier` and
            // upholds all safety preconditions required by `V::call`.
            unsafe { visitor.call($tier_mod::Kernel::new_unchecked()) }
        }

        #[inline(never)]
        #[target_feature(enable = $feat)]
        unsafe fn $dispatch_unsafe_ool_fn<V: UnsafeWithRowKernel>(visitor: V) -> V::Output {
            // SAFETY: Caller verified `$feat` CPU support via `X86Tier` and
            // upholds all safety preconditions required by `V::call`.
            unsafe { visitor.call($tier_mod::Kernel::new_unchecked()) }
        }
    };
}

#[cfg(all(
    target_arch = "x86_64",
    not(miri),
    not(target_feature = "ssse3"),
    not(target_feature = "avx2"),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
#[inline(never)]
fn dispatch_scalar_out_of_line<V: WithRowKernel>(visitor: V) -> V::Output {
    visitor.call(ScalarKernel)
}

#[cfg(all(
    target_arch = "x86_64",
    not(miri),
    not(target_feature = "ssse3"),
    not(target_feature = "avx2"),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
#[inline(never)]
unsafe fn dispatch_unsafe_scalar_out_of_line<V: UnsafeWithRowKernel>(visitor: V) -> V::Output {
    // SAFETY: Caller upholds all safety preconditions required by `V::call`.
    unsafe { visitor.call(ScalarKernel) }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
define_tier_dispatch! {
    dispatch: dispatch_avx512,
    dispatch_ool: dispatch_avx512_out_of_line,
    dispatch_unsafe: dispatch_unsafe_avx512,
    dispatch_unsafe_ool: dispatch_unsafe_avx512_out_of_line,
    tier_mod: avx512,
    feature: "avx512bw,avx512vl,avx512vbmi",
}

#[cfg(all(
    target_arch = "x86_64",
    not(miri),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
define_tier_dispatch! {
    dispatch: dispatch_avx2,
    dispatch_ool: dispatch_avx2_out_of_line,
    dispatch_unsafe: dispatch_unsafe_avx2,
    dispatch_unsafe_ool: dispatch_unsafe_avx2_out_of_line,
    tier_mod: avx2,
    feature: "avx2",
}

#[cfg(all(
    target_arch = "x86_64",
    not(miri),
    not(target_feature = "avx2"),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
define_tier_dispatch! {
    dispatch: dispatch_ssse3,
    dispatch_ool: dispatch_ssse3_out_of_line,
    dispatch_unsafe: dispatch_unsafe_ssse3,
    dispatch_unsafe_ool: dispatch_unsafe_ssse3_out_of_line,
    tier_mod: ssse3,
    feature: "ssse3",
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl X86Tier {
    /// Returns the highest compiled x86_64 SIMD tier supported by the current
    /// host CPU, caching CPUID in a relaxed atomic after first detection (or
    /// folding to static [`Self::Avx512`] when compiled with AVX-512).
    #[inline(always)]
    pub(super) fn detect() -> Self {
        cfg_select! {
            all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            ) => Self::Avx512,
            _ => detect::detect_tier(),
        }
    }

    #[inline(always)]
    pub(super) const fn stream_align(self) -> usize {
        match self {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            Self::Scalar => ScalarKernel::STREAM_ALIGN,
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            Self::Ssse3 => ssse3::Kernel::STREAM_ALIGN,
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            Self::Avx2 => avx2::Kernel::STREAM_ALIGN,
            Self::Avx512 => avx512::Kernel::STREAM_ALIGN,
        }
    }

    #[inline(always)]
    pub(super) fn dispatch<V: WithRowKernel>(self, visitor: V) -> V::Output {
        match self {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            Self::Scalar => visitor.call(ScalarKernel),
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`.
            Self::Ssse3 => unsafe { dispatch_ssse3(visitor) },
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`.
            Self::Avx2 => unsafe { dispatch_avx2(visitor) },
            // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`.
            Self::Avx512 => unsafe { dispatch_avx512(visitor) },
        }
    }

    #[inline]
    pub(super) fn dispatch_out_of_line<V: WithRowKernel>(self, visitor: V) -> V::Output {
        match self {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            Self::Scalar => dispatch_scalar_out_of_line(visitor),
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`.
            Self::Ssse3 => unsafe { dispatch_ssse3_out_of_line(visitor) },
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`.
            Self::Avx2 => unsafe { dispatch_avx2_out_of_line(visitor) },
            // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`.
            Self::Avx512 => unsafe { dispatch_avx512_out_of_line(visitor) },
        }
    }

    /// # Safety
    /// Caller must uphold all safety preconditions required by `V::call`.
    #[inline(always)]
    pub(super) unsafe fn dispatch_unsafe<V: UnsafeWithRowKernel>(self, visitor: V) -> V::Output {
        // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`,
        // and caller upholds all `V::call` preconditions.
        unsafe {
            match self {
                #[cfg(all(
                    not(target_feature = "ssse3"),
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                Self::Scalar => visitor.call(ScalarKernel),
                #[cfg(all(
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                Self::Ssse3 => dispatch_unsafe_ssse3(visitor),
                #[cfg(not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )))]
                Self::Avx2 => dispatch_unsafe_avx2(visitor),
                Self::Avx512 => dispatch_unsafe_avx512(visitor),
            }
        }
    }

    /// # Safety
    /// Caller must uphold all safety preconditions required by `V::call`.
    #[inline]
    pub(super) unsafe fn dispatch_unsafe_out_of_line<V: UnsafeWithRowKernel>(
        self,
        visitor: V,
    ) -> V::Output {
        // SAFETY: `self` was produced by `Self::detect()` / `supported_tiers()`,
        // and caller upholds all `V::call` preconditions.
        unsafe {
            match self {
                #[cfg(all(
                    not(target_feature = "ssse3"),
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                Self::Scalar => dispatch_unsafe_scalar_out_of_line(visitor),
                #[cfg(all(
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                Self::Ssse3 => dispatch_unsafe_ssse3_out_of_line(visitor),
                #[cfg(not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )))]
                Self::Avx2 => dispatch_unsafe_avx2_out_of_line(visitor),
                Self::Avx512 => dispatch_unsafe_avx512_out_of_line(visitor),
            }
        }
    }

    /// Returns every compiled x86_64 tier supported by the current host CPU in
    /// ascending order of ISA width.
    #[cfg(test)]
    pub(super) fn supported_tiers() -> Vec<Self> {
        let mut tiers = Vec::new();
        #[cfg(all(
            not(target_feature = "ssse3"),
            not(target_feature = "avx2"),
            not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )),
        ))]
        tiers.push(Self::Scalar);

        #[cfg(all(
            not(target_feature = "avx2"),
            not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )),
        ))]
        if std::arch::is_x86_feature_detected!("ssse3") {
            tiers.push(Self::Ssse3);
        }

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        if std::arch::is_x86_feature_detected!("avx2") {
            tiers.push(Self::Avx2);
        }

        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
        {
            tiers.push(Self::Avx512);
        }

        tiers
    }

    #[cfg(test)]
    pub(super) const fn label(self) -> &'static str {
        match self {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            Self::Scalar => "scalar",
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            Self::Ssse3 => "ssse3",
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }
}

#[cfg(test)]
pub(super) fn verify_all_supported_kernels() -> Vec<Tier> {
    struct VerifyKernel(&'static str);

    impl WithRowKernel for VerifyKernel {
        type Output = ();

        #[inline(always)]
        fn call<K: RowKernel>(self, kernel: K) {
            crate::filtering::tests::verify_kernel_matches_scalar(kernel, self.0);
        }
    }

    let tiers = Tier::supported_tiers();
    for &tier in &tiers {
        tier.dispatch(VerifyKernel(tier.label()));
    }
    tiers
}

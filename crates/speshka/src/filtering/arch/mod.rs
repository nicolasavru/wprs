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

//! Architecture-specific SIMD backends and runtime tier selection for pixel
//! filtering, tile unfiltering, and shadow diffing.
//!
//! Platform selection:
//! - `x86_64`: `cfg`-pruned runtime dispatch across `avx512` (512-bit), `avx2`
//!   (256-bit), `ssse3` (128-bit), and `scalar` (`ScalarKernel`), pruning tiers
//!   strictly below the compile-time target baseline and folding away runtime
//!   dispatch completely when compiled statically with AVX-512. Runtime feature
//!   detection caches CPUID in a relaxed `AtomicU8` after the first call. Each
//!   SIMD kernel is a private zero-sized capability token constructed
//!   exclusively inside runtime-verified `#[target_feature]` dispatch
//!   trampolines (`WithRowKernel` / `UnsafeWithRowKernel`) so every `RowKernel`
//!   method inlines directly into the loop with zero per-row calls and zero ISA
//!   leakage into baseline code.
//! - `aarch64`: AArch64 NEON backend in `neon`.
//! - `wasm32 +simd128`: WebAssembly 128-bit SIMD decode backend in
//!   `wasm_simd128`.
//! - Other architectures: portable scalar backend in `scalar`.

#[cfg(target_arch = "x86_64")]
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(in crate::filtering) mod intrinsics;
mod scalar;
#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
))]
mod simd_bytes;

#[cfg(any(
    test,
    feature = "decode",
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(
        target_arch = "x86_64",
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
#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    all(target_arch = "wasm32", target_feature = "simd128"),
)))]
pub(super) use scalar::Tier;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
))]
mod neon;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
))]
pub(super) use neon::Tier;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd128;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) use wasm_simd128::Tier;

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

#[cfg(target_arch = "x86_64")]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum X86TierKind {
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

/// Sealed, runtime-verified x86_64 SIMD execution tier, pruned to tiers at or
/// above the compile-time baseline target features.
///
/// Constructible only via [`Self::detect`] (and test-only
/// [`Self::supported_tiers`]), so every value witnesses CPU support for its
/// selected tier.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) struct X86Tier(X86TierKind);

#[cfg(target_arch = "x86_64")]
pub(super) use X86Tier as Tier;

#[cfg(all(
    target_arch = "x86_64",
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
    use super::X86TierKind;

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
        let (kind, code) = if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi")
        {
            (X86TierKind::Avx512, TIER_AVX512)
        } else {
            cfg_select! {
                target_feature = "avx2" => (X86TierKind::Avx2, TIER_AVX2),
                target_feature = "ssse3" => {
                    if is_x86_feature_detected!("avx2") {
                        (X86TierKind::Avx2, TIER_AVX2)
                    } else {
                        (X86TierKind::Ssse3, TIER_SSSE3)
                    }
                },
                _ => {
                    if is_x86_feature_detected!("avx2") {
                        (X86TierKind::Avx2, TIER_AVX2)
                    } else if is_x86_feature_detected!("ssse3") {
                        (X86TierKind::Ssse3, TIER_SSSE3)
                    } else {
                        (X86TierKind::Scalar, TIER_SCALAR)
                    }
                },
            }
        };
        CACHED_TIER.store(code, Ordering::Relaxed);
        X86Tier(kind)
    }

    #[inline(always)]
    pub(super) fn detect_tier() -> X86Tier {
        match CACHED_TIER.load(Ordering::Relaxed) {
            #[cfg(all(not(target_feature = "ssse3"), not(target_feature = "avx2")))]
            TIER_SCALAR => X86Tier(X86TierKind::Scalar),
            #[cfg(not(target_feature = "avx2"))]
            TIER_SSSE3 => X86Tier(X86TierKind::Ssse3),
            TIER_AVX2 => X86Tier(X86TierKind::Avx2),
            TIER_AVX512 => X86Tier(X86TierKind::Avx512),
            _ => detect_uncached(),
        }
    }
}

/// Defines a single-pass `SIMD + {aes,vaes}` active `RowBand2D` finisher
/// inside an x86 SIMD tier module (`avx512`, `avx2`, or `ssse3`). Walks each
/// remaining row strictly contiguously from `x = 0..width` (zero 512 B
/// prefetcher holes), executing `CopyAndAbsorb` in-place on `bbox.full`
/// quadrants and absorbing `!bbox.full` active quadrants directly from the
/// L1d-hot 512 B `shadow` chunk just scanned by `diff_and_update_row`, with
/// VEX `vaesenc` (zero `vzeroupper` transitions on AVX2/AVX-512) and a
/// `copy_and_absorb` fast exit once `full_count == n_qx`.
#[cfg(target_arch = "x86_64")]
macro_rules! impl_diff_and_update_active_band_body {
    (
        $fn_name:ident,
        $feat:literal,
        $hash_mod:ident,
        $absorb_macro:ident,
        $alpha_mask:expr
    ) => {
        /// # Safety
        /// Caller must ensure the CPU supports `$feat` and that `ctx` describes
        /// valid, disjoint rows `[ctx.y0, ctx.y1)` in `ctx.src`, `ctx.data`,
        /// and `ctx.shadow` with exclusive access to `ctx.slot_base..`.
        #[inline(never)]
        #[target_feature(enable = $feat)]
        unsafe fn $fn_name<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            qx_bboxes: &mut [crate::filtering::phase_a::QuadBbox],
            trigger_y: usize,
            mut full_count: usize,
            band_scratch: &mut crate::filtering::tile_hash::BandHasherScratch,
        ) {
            use std::ptr;
            use std::slice;
            use std::sync::atomic::Ordering;

            use crate::filtering::phase_a::CROP_CACHE_LOOKUP_MIN_PIXELS;
            use crate::filtering::phase_a::CROP_MAX_AREA_PCT;
            use crate::filtering::phase_a::STACK_QX_CAP;
            use crate::filtering::phase_a::SlotDirty;
            use crate::filtering::tile_hash::$hash_mod;
            use crate::filtering::tile_hash::BandRowAction;
            use crate::format::SUBTILE_W;
            use crate::vec4u8::Vec4u8;

            let width = ctx.src.width();
            let stride = ctx.stride;
            let y0 = ctx.y0;
            let y1 = ctx.y1;
            assert!(y0 <= y1 && y1 <= ctx.src.height());
            assert_eq!(stride, ctx.shadow.stride());
            let n_qx = ctx.dirty_slots.len();
            assert_eq!(n_qx, width.div_ceil(SUBTILE_W));
            assert_eq!(qx_bboxes.len(), n_qx);
            if width == 0 {
                return;
            }
            assert!(y0 <= trigger_y && trigger_y < y1);
            let ch = y1 - y0;
            assert!(ch <= u16::MAX as usize);
            let key = scans.key();

            let mut stack_actions = [BandRowAction::Skip; STACK_QX_CAP];
            let mut heap_actions;
            let qx_actions: &mut [BandRowAction] = if n_qx <= STACK_QX_CAP {
                &mut stack_actions[..n_qx]
            } else {
                heap_actions = vec![BandRowAction::Skip; n_qx];
                &mut heap_actions
            };
            let qx_hashers = band_scratch.ensure_hashers(n_qx);

            let absorbed_init = (trigger_y - y0) + 1;
            let mut init_full_count = 0usize;
            let mut x = 0usize;
            for ((bbox, act), slot_h) in qx_bboxes
                .iter()
                .zip(qx_actions.iter_mut())
                .zip(qx_hashers.iter_mut())
            {
                let cw = (width - x).min(SUBTILE_W);
                let start_next = if bbox.full {
                    init_full_count += 1;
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
                        $hash_mod::start_row_hasher_from_shadow::<HAS_ALPHA>(
                            key,
                            ctx.shadow.as_ptr(),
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
            assert_eq!(full_count, init_full_count);

            if trigger_y + 1 < y1 {
                let row_bytes = width.checked_mul(4).expect("band row_bytes overflow.");
                assert!(row_bytes <= stride);
                let last_row_off = (y1 - 1)
                    .checked_mul(stride)
                    .expect("band data offset overflow.");
                let last_end = last_row_off
                    .checked_add(row_bytes)
                    .expect("band data offset overflow.");
                assert!(last_end <= ctx.data.len());
            }

            let alpha_mask = $alpha_mask;
            let src_base = ctx.data.ptr();

            for y in (trigger_y + 1)..y1 {
                if full_count == n_qx {
                    // SAFETY: Bounds validated above; every hasher slot is initialized.
                    unsafe {
                        $hash_mod::copy_and_absorb_band_rows::<HAS_ALPHA, false>(
                            src_base,
                            ctx.shadow.as_mut_ptr(),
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
                // SAFETY: `[y0, y1)` bounds validated above; `shadow` is exclusively owned.
                let sh_row_base = unsafe { ctx.shadow.row_ptr(y, 0) };
                let mut rem_aos = ctx.src.row(y);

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
                        // transitioned to `CopyAndAbsorb` on an earlier row; `src_chunk`
                        // and `sh_row_base` are valid for `cw * 4` bytes on row `y`.
                        let h = unsafe { slot_h.assume_init_mut() };
                        // SAFETY: Caller verified target features and exclusive row bounds.
                        unsafe {
                            $hash_mod::$absorb_macro!(
                                HAS_ALPHA,
                                true,
                                false,
                                h,
                                src_chunk.ptr().cast::<u8>(),
                                sh_row_base.add(x_bytes),
                                alpha_mask
                            );
                        }
                    } else {
                        // SAFETY: `sh_row_base + x_bytes` is exclusively owned for `cw` `Vec4u8` pixels.
                        let dst_chunk = unsafe {
                            slice::from_raw_parts_mut(sh_row_base.add(x_bytes).cast::<Vec4u8>(), cw)
                        };
                        let mut became_full = false;
                        let mut dirty = false;
                        if let Some((fx, lx)) =
                            crate::filtering::RowDiffKernel::diff_and_update_row::<HAS_ALPHA>(
                                kernel, src_chunk, dst_chunk,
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
                            // `dst_chunk` is L1d-hot from the diff above.
                            let h = unsafe { slot_h.assume_init_mut() };
                            // SAFETY: Caller verified target features and exclusive row bounds.
                            unsafe {
                                $hash_mod::$absorb_macro!(
                                    HAS_ALPHA,
                                    false,
                                    false,
                                    h,
                                    dst_chunk.as_ptr().cast::<u8>(),
                                    ptr::null_mut(),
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
                                    $hash_mod::start_row_hasher_from_shadow::<HAS_ALPHA>(
                                        key,
                                        ctx.shadow.as_ptr(),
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
                $hash_mod::finish_band_hashers(qx_actions, qx_hashers, ctx.slot_base, scans);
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
    };
}

/// Defines `diff_and_update_row_band_2d_impl`, `diff_and_update_active_band_fallback`,
/// and `diff_and_update_active_band_aes` (`AEGIS-128L`) inside an x86 SIMD tier
/// module (`avx512`, `avx2`, or `ssse3`).
#[cfg(target_arch = "x86_64")]
macro_rules! impl_finish_active_row_band_aes {
    ($base_feat:literal, $aes_feat:literal) => {
        /// # Safety
        /// Caller must ensure the CPU supports `$base_feat` and uphold the
        /// disjoint-row shadow bounds invariants of
        /// `diff_and_update_row_band_2d_with`.
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn diff_and_update_row_band_2d_impl<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            band_scratch: &mut crate::filtering::tile_hash::BandHasherScratch,
        ) {
            // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
            unsafe {
                crate::filtering::phase_a::diff_and_update_row_band_2d_with::<Kernel, HAS_ALPHA>(
                    kernel,
                    ctx,
                    band_scratch,
                );
            }
        }

        /// # Safety
        /// Caller must ensure the CPU supports `$base_feat` and uphold the
        /// disjoint-row shadow bounds invariants of
        /// `finish_active_row_band_2d_with`.
        #[cold]
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn diff_and_update_active_band_fallback<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            qx_bboxes: &mut [crate::filtering::phase_a::QuadBbox],
            trigger_y: usize,
            full_count: usize,
            band_scratch: &mut crate::filtering::tile_hash::BandHasherScratch,
        ) {
            // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
            unsafe {
                crate::filtering::phase_a::finish_active_row_band_2d_with::<Kernel, HAS_ALPHA>(
                    kernel,
                    ctx,
                    qx_bboxes,
                    trigger_y,
                    full_count,
                    band_scratch,
                );
            }
        }

        impl_diff_and_update_active_band_body!(
            diff_and_update_active_band_aes,
            $aes_feat,
            x86_aes,
            x86_absorb_one_hasher_row,
            std::arch::x86_64::_mm_set1_epi32(
                crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32 as i32
            )
        );

        /// # Safety
        /// Caller must ensure the CPU supports `$base_feat` and uphold the
        /// disjoint-quadrant shadow bounds invariants of
        /// `diff_and_update_single_quad_with`.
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
            // SAFETY: Caller upholds disjoint-quadrant shadow bounds invariants.
            unsafe {
                crate::filtering::phase_a::diff_and_update_single_quad_with::<Kernel, HAS_ALPHA>(
                    kernel, ctx, scans, qx, prev_hash,
                )
            }
        }

        /// # Safety
        /// Caller must ensure the CPU supports `$base_feat` and uphold the
        /// disjoint-row shadow bounds and hash-slice invariants of
        /// `screen_and_diff_row_band_2d_with`.
        #[cold]
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn screen_and_diff_row_band_fallback<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            prev_hashes: &mut [crate::filtering::tile_hash::TileHash],
            band_scratch: &mut crate::filtering::tile_hash::BandHasherScratch,
        ) -> bool {
            // SAFETY: Caller upholds disjoint-row shadow bounds and hash-slice invariants.
            unsafe {
                crate::filtering::phase_a::screen_and_diff_row_band_2d_with::<Kernel, HAS_ALPHA>(
                    kernel,
                    ctx,
                    scans,
                    prev_hashes,
                    band_scratch,
                )
            }
        }

        /// # Safety
        /// Caller must ensure the CPU supports `$base_feat`, `start_qx < n_qx`,
        /// and rows `[ctx.y0, ctx.y1)` in `ctx.shadow` and `scans` slots from
        /// `ctx.slot_base + start_qx` onward are exclusively owned.
        #[cold]
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        unsafe fn finish_screen_bailout_impl<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            start_qx: usize,
            prev_hashes: &mut [crate::filtering::tile_hash::TileHash],
            band_scratch: &mut crate::filtering::tile_hash::BandHasherScratch,
        ) -> bool {
            use crate::filtering::phase_a::ActiveRowBandCtx;
            use crate::format::SUBTILE_W;

            let x_start = start_qx * SUBTILE_W;
            let (_, shifted_data) = ctx.data.split_at(x_start * 4);
            let shifted_src = ctx.src.crop_x(x_start);
            // SAFETY: Caller guarantees `start_qx < n_qx`, so `x_start < ctx.src.width()`.
            let shifted_shadow = unsafe { ctx.shadow.offset_origin(x_start * 4) };
            let rem_ctx = ActiveRowBandCtx {
                data: shifted_data,
                src: shifted_src,
                shadow: shifted_shadow,
                stride: ctx.stride,
                y0: ctx.y0,
                y1: ctx.y1,
                slot_base: ctx.slot_base + start_qx,
                dirty_slots: &ctx.dirty_slots[start_qx..],
                slot_scans: ctx.slot_scans,
                cache_non_empty: ctx.cache_non_empty,
                thin_hshift: None,
            };
            // SAFETY: Shifted `rem_ctx` covers `[x_start, ctx.src.width()) x [ctx.y0, ctx.y1)`
            // exclusively owned by this worker.
            unsafe {
                diff_and_update_row_band_2d_impl::<HAS_ALPHA>(kernel, &rem_ctx, band_scratch);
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

        /// # Safety
        /// Caller must ensure the CPU supports `$aes_feat` and that rows
        /// `[ctx.y0, ctx.y1)` in `ctx.shadow` and `scans` slots from
        /// `ctx.slot_base` are exclusively owned by this worker.
        #[inline(never)]
        #[target_feature(enable = $aes_feat)]
        unsafe fn screen_and_diff_row_band_aes<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            prev_hashes: &mut [crate::filtering::tile_hash::TileHash],
            band_scratch: &mut crate::filtering::tile_hash::BandHasherScratch,
        ) -> bool {
            use std::arch::x86_64::__m128i;
            use std::arch::x86_64::_mm_load_si128;
            use std::arch::x86_64::_mm_set1_epi32;
            use std::arch::x86_64::_mm_store_si128;

            use crate::filtering::phase_a::SCREEN_MAX_MISMATCHES;
            use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
            use crate::filtering::tile_hash::leaf_meta;
            use crate::filtering::tile_hash::x86_aes;
            use crate::format::SUBTILE_W;
            use crate::format::TileRect;

            let width = ctx.src.width();
            let stride = ctx.stride;
            let y0 = ctx.y0;
            let y1 = ctx.y1;
            assert!(y0 <= y1);
            let ch = y1 - y0;
            let n_qx = ctx.dirty_slots.len();
            assert_eq!(n_qx, width.div_ceil(SUBTILE_W));
            assert_eq!(prev_hashes.len(), n_qx);
            assert_eq!(stride, ctx.shadow.stride());
            if width == 0 || ch == 0 {
                return true;
            }
            let row_bytes = width.checked_mul(4).expect("band row_bytes overflow.");
            assert!(row_bytes <= stride);
            let last_row_off = (y1 - 1)
                .checked_mul(stride)
                .expect("band data offset overflow.");
            let last_end = last_row_off
                .checked_add(row_bytes)
                .expect("band data offset overflow.");
            assert!(last_end <= ctx.data.len());

            let key = scans.key();
            let alpha_mask = _mm_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let src_base = ctx.data.ptr();
            let n_full = width / SUBTILE_W;
            let (states, curr_hashes) = band_scratch.ensure_screen(n_qx);

            // Stream all full 128-px (`512 B`) quadrants linearly row-major
            // across the full band width so the hardware L2 stream prefetcher
            // stays locked with zero per-row TLB page jumps, keeping `n_full`
            // `128 B` AEGIS-128L states L1d-hot (`3.84 KiB` at 4K).
            const { assert!(SUBTILE_W == 128) };
            if n_full > 0 {
                let (full_meta_lo, full_meta_hi) = leaf_meta(SUBTILE_W as u32, ch as u32);
                let full_data_bits = (32u64 + (SUBTILE_W as u64 * 4) * (ch as u64)) * 8;
                let init = x86_aes::init_state(key, full_meta_lo, full_meta_hi);
                // SAFETY: Validated `last_end <= ctx.data.len()` above.
                let mut row_ptr = unsafe { src_base.add(y0 * stride) };
                if ch == 1 {
                    for (qx, hash_slot) in curr_hashes.iter_mut().enumerate().take(n_full) {
                        let mut s = init;
                        // SAFETY: `qx < n_full` implies `(qx + 1) * 512 <= row_bytes`.
                        unsafe {
                            x86_aes::absorb_512b::<HAS_ALPHA>(
                                &mut s,
                                row_ptr.add(qx * 512),
                                alpha_mask,
                            );
                        }
                        *hash_slot = x86_aes::finalize(s, full_data_bits);
                    }
                } else {
                    for (qx, state_slot) in states.iter_mut().enumerate().take(n_full) {
                        let mut s = init;
                        // SAFETY: `qx < n_full` implies `(qx + 1) * 512 <= row_bytes`, and
                        // `BandHashState` is 256 bytes, 32-byte aligned (`>= 16`).
                        unsafe {
                            x86_aes::absorb_512b::<HAS_ALPHA>(
                                &mut s,
                                row_ptr.add(qx * 512),
                                alpha_mask,
                            );
                            let dst = state_slot.as_mut_ptr().cast::<__m128i>();
                            for (k, lane) in s.iter().enumerate() {
                                _mm_store_si128(dst.add(k), *lane);
                            }
                        }
                    }
                    for _ in 1..(ch - 1) {
                        row_ptr = row_ptr.wrapping_add(stride);
                        for (qx, state_slot) in states.iter_mut().enumerate().take(n_full) {
                            // SAFETY: Row 0 initialized all 8 `__m128i` lanes of `state_slot`,
                            // `BandHashState` is 32-byte aligned, and `qx < n_full` is in bounds.
                            unsafe {
                                let st_ptr = state_slot.as_mut_ptr().cast::<__m128i>();
                                let mut s = [
                                    _mm_load_si128(st_ptr),
                                    _mm_load_si128(st_ptr.add(1)),
                                    _mm_load_si128(st_ptr.add(2)),
                                    _mm_load_si128(st_ptr.add(3)),
                                    _mm_load_si128(st_ptr.add(4)),
                                    _mm_load_si128(st_ptr.add(5)),
                                    _mm_load_si128(st_ptr.add(6)),
                                    _mm_load_si128(st_ptr.add(7)),
                                ];
                                x86_aes::absorb_512b::<HAS_ALPHA>(
                                    &mut s,
                                    row_ptr.add(qx * 512),
                                    alpha_mask,
                                );
                                for (k, lane) in s.iter().enumerate() {
                                    _mm_store_si128(st_ptr.add(k), *lane);
                                }
                            }
                        }
                    }
                    row_ptr = row_ptr.wrapping_add(stride);
                    for (qx, (state_slot, hash_slot)) in states
                        .iter()
                        .zip(curr_hashes.iter_mut())
                        .enumerate()
                        .take(n_full)
                    {
                        // SAFETY: Row 0 initialized all 8 `__m128i` lanes of `state_slot`,
                        // `BandHashState` is 32-byte aligned, and `qx < n_full` is in bounds.
                        let s = unsafe {
                            let st_ptr = state_slot.as_ptr().cast::<__m128i>();
                            let mut s = [
                                _mm_load_si128(st_ptr),
                                _mm_load_si128(st_ptr.add(1)),
                                _mm_load_si128(st_ptr.add(2)),
                                _mm_load_si128(st_ptr.add(3)),
                                _mm_load_si128(st_ptr.add(4)),
                                _mm_load_si128(st_ptr.add(5)),
                                _mm_load_si128(st_ptr.add(6)),
                                _mm_load_si128(st_ptr.add(7)),
                            ];
                            x86_aes::absorb_512b::<HAS_ALPHA>(
                                &mut s,
                                row_ptr.add(qx * 512),
                                alpha_mask,
                            );
                            s
                        };
                        *hash_slot = x86_aes::finalize(s, full_data_bits);
                    }
                }
            }
            if n_full < n_qx {
                let x0 = n_full * SUBTILE_W;
                let qrect = TileRect {
                    x: x0 as u32,
                    y: y0 as u32,
                    w: (width - x0) as u32,
                    h: ch as u32,
                };
                // SAFETY: Validated `last_end <= ctx.data.len()` above.
                curr_hashes[n_full] = unsafe {
                    x86_aes::hash_rect_only_raw::<HAS_ALPHA>(key, src_base, stride, qrect)
                };
            }

            let mut mismatches = 0usize;
            let mut thin_probed = false;
            for qx in 0..n_qx {
                let q_hash = curr_hashes[qx];
                if q_hash != prev_hashes[qx] {
                    if !thin_probed
                        && ctx.thin_hshift.is_some()
                        && qx + 1 < n_qx
                        && curr_hashes[qx + 1] != prev_hashes[qx + 1]
                    {
                        thin_probed = true;
                        // SAFETY: Rows `[y0, y1)` and `prev_hashes` are exclusively owned,
                        // and `qx + 1 < n_qx`.
                        if unsafe {
                            crate::filtering::phase_a::try_apply_thin_hshift_on_pair::<HAS_ALPHA>(
                                ctx,
                                scans,
                                qx,
                                prev_hashes,
                            )
                        } && q_hash == prev_hashes[qx]
                        {
                            continue;
                        }
                    }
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
                            let rem_quads = n_qx - (qx + 1);
                            let mut rem_mismatches = 0usize;
                            for (c, p) in curr_hashes[qx + 1..n_qx]
                                .iter()
                                .zip(&prev_hashes[qx + 1..n_qx])
                            {
                                if c != p {
                                    rem_mismatches += 1;
                                }
                            }
                            if rem_mismatches * 2 >= rem_quads {
                                // SAFETY: `qx + 1 < n_qx` and band is exclusively owned.
                                return unsafe {
                                    finish_screen_bailout_impl::<HAS_ALPHA>(
                                        kernel,
                                        ctx,
                                        scans,
                                        qx + 1,
                                        prev_hashes,
                                        band_scratch,
                                    )
                                };
                            }
                        }
                    }
                }
            }
            true
        }

        /// # Safety
        /// Caller must ensure the CPU supports `$base_feat`.
        #[inline(never)]
        #[target_feature(enable = $base_feat)]
        fn detect_copy_rects_after_tier0_impl<const HAS_ALPHA: bool>(
            kernel: Kernel,
            curr: crate::filtering::view::ImagePointer<'_, crate::vec4u8::Vec4u8>,
            prev: &[crate::vec4u8::Vec4u8],
            band_y0: usize,
            band_y1: usize,
            grid: &crate::filtering::scroll::Tier0Grid,
            hints: &crate::filtering::scroll::FrameHints,
            out: &mut Vec<crate::format::CopyRect>,
        ) {
            crate::filtering::scroll::detect_copy_rects_after_tier0_with::<Kernel, HAS_ALPHA>(
                kernel, curr, prev, band_y0, band_y1, grid, hints, out,
            );
        }
    };
}

/// Defines `diff_and_update_active_band_vaes` and
/// `screen_and_diff_row_band_vaes256` (`AEGIS-128X2`, 256-bit VAES) inside an
/// AVX2+ x86 SIMD tier module (`avx2` or `avx512`).
#[cfg(target_arch = "x86_64")]
macro_rules! impl_finish_active_row_band_vaes {
    ($vaes_feat:literal) => {
        impl_diff_and_update_active_band_body!(
            diff_and_update_active_band_vaes,
            $vaes_feat,
            x86_vaes256,
            x86_vaes256_absorb_one_hasher_row,
            std::arch::x86_64::_mm256_set1_epi32(
                crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32 as i32
            )
        );

        /// # Safety
        /// Caller must ensure the CPU supports `vaes`, `aes`, and `avx2` and
        /// that rows `[ctx.y0, ctx.y1)` in `ctx.shadow` and `scans` slots from
        /// `ctx.slot_base` are exclusively owned by this worker.
        #[inline(never)]
        #[target_feature(enable = "vaes,aes,avx2")]
        unsafe fn screen_and_diff_row_band_vaes256<const HAS_ALPHA: bool>(
            kernel: Kernel,
            ctx: &crate::filtering::phase_a::ActiveRowBandCtx<'_>,
            scans: &crate::filtering::tile_cache::SlotScans,
            prev_hashes: &mut [crate::filtering::tile_hash::TileHash],
            band_scratch: &mut crate::filtering::tile_hash::BandHasherScratch,
        ) -> bool {
            use std::arch::x86_64::__m256i;
            use std::arch::x86_64::_mm256_load_si256;
            use std::arch::x86_64::_mm256_set1_epi32;
            use std::arch::x86_64::_mm256_store_si256;

            use crate::filtering::phase_a::SCREEN_MAX_MISMATCHES;
            use crate::filtering::tile_hash::XRGB_ALPHA_MASK_U32;
            use crate::filtering::tile_hash::leaf_meta;
            use crate::filtering::tile_hash::x86_vaes256;
            use crate::format::SUBTILE_W;
            use crate::format::TileRect;

            let width = ctx.src.width();
            let stride = ctx.stride;
            let y0 = ctx.y0;
            let y1 = ctx.y1;
            assert!(y0 <= y1);
            let ch = y1 - y0;
            let n_qx = ctx.dirty_slots.len();
            assert_eq!(n_qx, width.div_ceil(SUBTILE_W));
            assert_eq!(prev_hashes.len(), n_qx);
            assert_eq!(stride, ctx.shadow.stride());
            if width == 0 || ch == 0 {
                return true;
            }
            let row_bytes = width.checked_mul(4).expect("band row_bytes overflow.");
            assert!(row_bytes <= stride);
            let last_row_off = (y1 - 1)
                .checked_mul(stride)
                .expect("band data offset overflow.");
            let last_end = last_row_off
                .checked_add(row_bytes)
                .expect("band data offset overflow.");
            assert!(last_end <= ctx.data.len());

            let key = scans.key();
            let alpha_mask = _mm256_set1_epi32(XRGB_ALPHA_MASK_U32 as i32);
            let src_base = ctx.data.ptr();
            let n_full = width / SUBTILE_W;
            let (states, curr_hashes) = band_scratch.ensure_screen(n_qx);

            // Stream all full 128-px (`512 B`) quadrants linearly row-major
            // across the full band width using 256-bit VAES `AEGIS-128X2` so
            // hardware L2 stream prefetchers stay locked with zero per-row TLB
            // page jumps while `n_full` 32B-aligned `256 B` states stay L1d-hot
            // (`7.68 KiB` at 4K).
            const { assert!(SUBTILE_W == 128) };
            if n_full > 0 {
                let (full_meta_lo, full_meta_hi) = leaf_meta(SUBTILE_W as u32, ch as u32);
                let full_data_bits = (64u64 + (SUBTILE_W as u64 * 4) * (ch as u64)) * 8;
                let init = x86_vaes256::init_state(key, full_meta_lo, full_meta_hi);
                // SAFETY: Validated `last_end <= ctx.data.len()` above.
                let mut row_ptr = unsafe { src_base.add(y0 * stride) };
                if ch == 1 {
                    for (qx, hash_slot) in curr_hashes.iter_mut().enumerate().take(n_full) {
                        let mut s = init;
                        // SAFETY: `qx < n_full` implies `(qx + 1) * 512 <= row_bytes`.
                        unsafe {
                            x86_vaes256::absorb_512b::<HAS_ALPHA>(
                                &mut s,
                                row_ptr.add(qx * 512),
                                alpha_mask,
                            );
                        }
                        *hash_slot = x86_vaes256::finalize(s, full_data_bits);
                    }
                } else {
                    for (qx, state_slot) in states.iter_mut().enumerate().take(n_full) {
                        let mut s = init;
                        // SAFETY: `qx < n_full` implies `(qx + 1) * 512 <= row_bytes`, and
                        // `BandHashState` is 256 bytes, 32-byte aligned.
                        unsafe {
                            x86_vaes256::absorb_512b::<HAS_ALPHA>(
                                &mut s,
                                row_ptr.add(qx * 512),
                                alpha_mask,
                            );
                            let dst = state_slot.as_mut_ptr().cast::<__m256i>();
                            for (k, lane) in s.iter().enumerate() {
                                _mm256_store_si256(dst.add(k), *lane);
                            }
                        }
                    }
                    for _ in 1..(ch - 1) {
                        row_ptr = row_ptr.wrapping_add(stride);
                        for (qx, state_slot) in states.iter_mut().enumerate().take(n_full) {
                            // SAFETY: Row 0 initialized all 8 `__m256i` lanes of `state_slot`,
                            // `BandHashState` is 32-byte aligned, and `qx < n_full` is in bounds.
                            unsafe {
                                let st_ptr = state_slot.as_mut_ptr().cast::<__m256i>();
                                let mut s = [
                                    _mm256_load_si256(st_ptr),
                                    _mm256_load_si256(st_ptr.add(1)),
                                    _mm256_load_si256(st_ptr.add(2)),
                                    _mm256_load_si256(st_ptr.add(3)),
                                    _mm256_load_si256(st_ptr.add(4)),
                                    _mm256_load_si256(st_ptr.add(5)),
                                    _mm256_load_si256(st_ptr.add(6)),
                                    _mm256_load_si256(st_ptr.add(7)),
                                ];
                                x86_vaes256::absorb_512b::<HAS_ALPHA>(
                                    &mut s,
                                    row_ptr.add(qx * 512),
                                    alpha_mask,
                                );
                                for (k, lane) in s.iter().enumerate() {
                                    _mm256_store_si256(st_ptr.add(k), *lane);
                                }
                            }
                        }
                    }
                    row_ptr = row_ptr.wrapping_add(stride);
                    for (qx, (state_slot, hash_slot)) in states
                        .iter()
                        .zip(curr_hashes.iter_mut())
                        .enumerate()
                        .take(n_full)
                    {
                        // SAFETY: Row 0 initialized all 8 `__m256i` lanes of `state_slot`,
                        // `BandHashState` is 32-byte aligned, and `qx < n_full` is in bounds.
                        let s = unsafe {
                            let st_ptr = state_slot.as_ptr().cast::<__m256i>();
                            let mut s = [
                                _mm256_load_si256(st_ptr),
                                _mm256_load_si256(st_ptr.add(1)),
                                _mm256_load_si256(st_ptr.add(2)),
                                _mm256_load_si256(st_ptr.add(3)),
                                _mm256_load_si256(st_ptr.add(4)),
                                _mm256_load_si256(st_ptr.add(5)),
                                _mm256_load_si256(st_ptr.add(6)),
                                _mm256_load_si256(st_ptr.add(7)),
                            ];
                            x86_vaes256::absorb_512b::<HAS_ALPHA>(
                                &mut s,
                                row_ptr.add(qx * 512),
                                alpha_mask,
                            );
                            s
                        };
                        *hash_slot = x86_vaes256::finalize(s, full_data_bits);
                    }
                }
            }
            if n_full < n_qx {
                let x0 = n_full * SUBTILE_W;
                let qrect = TileRect {
                    x: x0 as u32,
                    y: y0 as u32,
                    w: (width - x0) as u32,
                    h: ch as u32,
                };
                // SAFETY: Validated `last_end <= ctx.data.len()` above.
                curr_hashes[n_full] = unsafe {
                    x86_vaes256::hash_rect_only_raw::<HAS_ALPHA>(key, src_base, stride, qrect)
                };
            }

            let mut mismatches = 0usize;
            let mut thin_probed = false;
            for qx in 0..n_qx {
                let q_hash = curr_hashes[qx];
                if q_hash != prev_hashes[qx] {
                    if !thin_probed
                        && ctx.thin_hshift.is_some()
                        && qx + 1 < n_qx
                        && curr_hashes[qx + 1] != prev_hashes[qx + 1]
                    {
                        thin_probed = true;
                        // SAFETY: Rows `[y0, y1)` and `prev_hashes` are exclusively owned,
                        // and `qx + 1 < n_qx`.
                        if unsafe {
                            crate::filtering::phase_a::try_apply_thin_hshift_on_pair::<HAS_ALPHA>(
                                ctx,
                                scans,
                                qx,
                                prev_hashes,
                            )
                        } && q_hash == prev_hashes[qx]
                        {
                            continue;
                        }
                    }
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
                            let rem_quads = n_qx - (qx + 1);
                            let mut rem_mismatches = 0usize;
                            for (c, p) in curr_hashes[qx + 1..n_qx]
                                .iter()
                                .zip(&prev_hashes[qx + 1..n_qx])
                            {
                                if c != p {
                                    rem_mismatches += 1;
                                }
                            }
                            if rem_mismatches * 2 >= rem_quads {
                                // SAFETY: `qx + 1 < n_qx` and band is exclusively owned.
                                return unsafe {
                                    finish_screen_bailout_impl::<HAS_ALPHA>(
                                        kernel,
                                        ctx,
                                        scans,
                                        qx + 1,
                                        prev_hashes,
                                        band_scratch,
                                    )
                                };
                            }
                        }
                    }
                }
            }
            true
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod avx512;

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
mod avx2;

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )),
))]
mod ssse3;

#[cfg(target_arch = "x86_64")]
macro_rules! define_tier_dispatch {
    (
        dispatch: $dispatch_fn:ident,
        dispatch_ool: $dispatch_ool_fn:ident,
        dispatch_unsafe: $dispatch_unsafe_fn:ident,
        dispatch_unsafe_ool: $dispatch_unsafe_ool_fn:ident,
        tier_mod: $tier_mod:ident,
        feature: $feat:literal,
    ) => {
        /// # Safety
        /// Caller must ensure the CPU supports `$feat`.
        #[inline]
        #[target_feature(enable = $feat)]
        fn $dispatch_fn<V: WithRowKernel>(visitor: V) -> V::Output {
            let kernel = $tier_mod::Kernel::new();
            visitor.call(kernel)
        }

        /// # Safety
        /// Caller must ensure the CPU supports `$feat`.
        #[inline(never)]
        #[target_feature(enable = $feat)]
        fn $dispatch_ool_fn<V: WithRowKernel>(visitor: V) -> V::Output {
            let kernel = $tier_mod::Kernel::new();
            visitor.call(kernel)
        }

        /// # Safety
        /// Caller must ensure the CPU supports `$feat` and uphold all safety
        /// preconditions required by `V::call`.
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $dispatch_unsafe_fn<V: UnsafeWithRowKernel>(visitor: V) -> V::Output {
            // SAFETY: Caller upholds all safety preconditions required by `V::call`.
            unsafe { visitor.call($tier_mod::Kernel::new()) }
        }

        /// # Safety
        /// Caller must ensure the CPU supports `$feat` and uphold all safety
        /// preconditions required by `V::call`.
        #[inline(never)]
        #[target_feature(enable = $feat)]
        unsafe fn $dispatch_unsafe_ool_fn<V: UnsafeWithRowKernel>(visitor: V) -> V::Output {
            // SAFETY: Caller upholds all safety preconditions required by `V::call`.
            unsafe { visitor.call($tier_mod::Kernel::new()) }
        }
    };
}

#[cfg(all(
    target_arch = "x86_64",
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

/// # Safety
/// Caller must uphold all safety preconditions required by `V::call`.
#[cfg(all(
    target_arch = "x86_64",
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

#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
impl X86Tier {
    /// Returns the highest compiled x86_64 SIMD tier supported by the current
    /// host CPU, caching CPUID in a relaxed atomic after first detection (or
    /// folding to static AVX-512 when compiled with AVX-512).
    #[inline(always)]
    pub(super) fn detect() -> Self {
        cfg_select! {
            all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            ) => Self(X86TierKind::Avx512),
            _ => detect::detect_tier(),
        }
    }

    /// Returns the streaming-store alignment requirement (`STREAM_ALIGN`) in
    /// bytes for this tier (`1` when non-temporal stores are unavailable).
    #[inline(always)]
    pub(super) const fn stream_align(self) -> usize {
        match self.0 {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            X86TierKind::Scalar => ScalarKernel::STREAM_ALIGN,
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            X86TierKind::Ssse3 => ssse3::Kernel::STREAM_ALIGN,
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            X86TierKind::Avx2 => avx2::Kernel::STREAM_ALIGN,
            X86TierKind::Avx512 => avx512::Kernel::STREAM_ALIGN,
        }
    }

    #[inline(always)]
    pub(super) fn dispatch<V: WithRowKernel>(self, visitor: V) -> V::Output {
        match self.0 {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            X86TierKind::Scalar => visitor.call(ScalarKernel),
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            // SAFETY: `self` is sealed and only constructed after CPUID verified SSSE3.
            X86TierKind::Ssse3 => unsafe { dispatch_ssse3(visitor) },
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            // SAFETY: `self` is sealed and only constructed after CPUID verified AVX2.
            X86TierKind::Avx2 => unsafe { dispatch_avx2(visitor) },
            // SAFETY: `self` is sealed and only constructed after CPUID verified AVX-512.
            X86TierKind::Avx512 => unsafe { dispatch_avx512(visitor) },
        }
    }

    #[inline]
    pub(super) fn dispatch_out_of_line<V: WithRowKernel>(self, visitor: V) -> V::Output {
        match self.0 {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            X86TierKind::Scalar => dispatch_scalar_out_of_line(visitor),
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            // SAFETY: `self` is sealed and only constructed after CPUID verified SSSE3.
            X86TierKind::Ssse3 => unsafe { dispatch_ssse3_out_of_line(visitor) },
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            // SAFETY: `self` is sealed and only constructed after CPUID verified AVX2.
            X86TierKind::Avx2 => unsafe { dispatch_avx2_out_of_line(visitor) },
            // SAFETY: `self` is sealed and only constructed after CPUID verified AVX-512.
            X86TierKind::Avx512 => unsafe { dispatch_avx512_out_of_line(visitor) },
        }
    }

    /// # Safety
    /// Caller must uphold all safety preconditions required by `V::call`.
    #[inline(always)]
    pub(super) unsafe fn dispatch_unsafe<V: UnsafeWithRowKernel>(self, visitor: V) -> V::Output {
        // SAFETY: `self` is sealed and only constructed after CPUID verification,
        // and caller upholds all `V::call` preconditions.
        unsafe {
            match self.0 {
                #[cfg(all(
                    not(target_feature = "ssse3"),
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                X86TierKind::Scalar => visitor.call(ScalarKernel),
                #[cfg(all(
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                X86TierKind::Ssse3 => dispatch_unsafe_ssse3(visitor),
                #[cfg(not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )))]
                X86TierKind::Avx2 => dispatch_unsafe_avx2(visitor),
                X86TierKind::Avx512 => dispatch_unsafe_avx512(visitor),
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
        // SAFETY: `self` is sealed and only constructed after CPUID verification,
        // and caller upholds all `V::call` preconditions.
        unsafe {
            match self.0 {
                #[cfg(all(
                    not(target_feature = "ssse3"),
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                X86TierKind::Scalar => dispatch_unsafe_scalar_out_of_line(visitor),
                #[cfg(all(
                    not(target_feature = "avx2"),
                    not(all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    )),
                ))]
                X86TierKind::Ssse3 => dispatch_unsafe_ssse3_out_of_line(visitor),
                #[cfg(not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )))]
                X86TierKind::Avx2 => dispatch_unsafe_avx2_out_of_line(visitor),
                X86TierKind::Avx512 => dispatch_unsafe_avx512_out_of_line(visitor),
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
        tiers.push(Self(X86TierKind::Scalar));

        #[cfg(all(
            not(target_feature = "avx2"),
            not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )),
        ))]
        if std::arch::is_x86_feature_detected!("ssse3") {
            tiers.push(Self(X86TierKind::Ssse3));
        }

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        if std::arch::is_x86_feature_detected!("avx2") {
            tiers.push(Self(X86TierKind::Avx2));
        }

        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
        {
            tiers.push(Self(X86TierKind::Avx512));
        }

        tiers
    }

    pub(super) const fn label(self) -> &'static str {
        match self.0 {
            #[cfg(all(
                not(target_feature = "ssse3"),
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            X86TierKind::Scalar => "scalar",
            #[cfg(all(
                not(target_feature = "avx2"),
                not(all(
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512vbmi",
                )),
            ))]
            X86TierKind::Ssse3 => "ssse3",
            #[cfg(not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )))]
            X86TierKind::Avx2 => "avx2",
            X86TierKind::Avx512 => "avx512",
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

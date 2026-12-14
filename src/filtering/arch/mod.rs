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
#[cfg(all(
    any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
    ),
    not(miri),
))]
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
#[cfg(any(
    miri,
    not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
    )),
))]
pub(super) use scalar::Tier;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(miri)
))]
mod neon;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(miri)
))]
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

#[cfg(all(target_arch = "x86_64", not(miri)))]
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
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) struct X86Tier(X86TierKind);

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
        fn $dispatch_fn<V: WithRowKernel>(visitor: V) -> V::Output {
            let kernel = $tier_mod::Kernel::new();
            visitor.call(kernel)
        }

        #[inline(never)]
        #[target_feature(enable = $feat)]
        fn $dispatch_ool_fn<V: WithRowKernel>(visitor: V) -> V::Output {
            let kernel = $tier_mod::Kernel::new();
            visitor.call(kernel)
        }

        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $dispatch_unsafe_fn<V: UnsafeWithRowKernel>(visitor: V) -> V::Output {
            // SAFETY: Caller upholds all safety preconditions required by `V::call`.
            unsafe { visitor.call($tier_mod::Kernel::new()) }
        }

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

    #[cfg(test)]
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

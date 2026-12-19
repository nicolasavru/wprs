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

//! Vulkan staging memory-type selection (`HOST_CACHED` write-back preferred
//! over non-cached write-combining) and WC-friendly streaming loads
//! (`vmovntdqa` / `movntdqa` on `x86_64`, runtime-detected with portable scalar
//! fallback).

use ash::vk;

/// Selected Vulkan memory type for host-visible staging readback buffers.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct StagingMemoryChoice {
    pub type_index: u32,
    pub is_cached: bool,
    pub is_coherent: bool,
}

/// Selects the optimal host-visible Vulkan memory type from `memory_types`
/// matching `memory_type_bits`.
///
/// Preference order:
/// 1. `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (write-back, coherent)
/// 2. `HOST_VISIBLE | HOST_CACHED` (write-back, explicit invalidate)
/// 3. `HOST_VISIBLE | HOST_COHERENT` (non-cached write-combining, coherent)
/// 4. `HOST_VISIBLE` (non-cached write-combining, explicit invalidate)
pub fn select_staging_memory_type(
    memory_type_bits: u32,
    memory_types: &[vk::MemoryType],
) -> Option<StagingMemoryChoice> {
    let tiers = [
        vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
    ];

    for required in tiers {
        for (idx, mem_type) in memory_types.iter().enumerate() {
            if idx >= 32 {
                break;
            }
            if (memory_type_bits & (1u32 << idx)) == 0 {
                continue;
            }
            if mem_type.property_flags.contains(required) {
                return Some(StagingMemoryChoice {
                    type_index: idx as u32,
                    is_cached: mem_type
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_CACHED),
                    is_coherent: mem_type
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                });
            }
        }
    }
    None
}

/// Portable scalar copy fallback for non-`x86_64` or CPUs without SSE4.1.
#[inline]
pub fn copy_from_wc_staging_scalar(src: &[u8], dst: &mut [u8]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "WC staging source and destination slice lengths must match"
    );
    dst.copy_from_slice(src);
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_stream {
    pub(super) use std::arch::x86_64::_mm_mfence;
    pub(super) use std::arch::x86_64::_mm_stream_load_si128;
    pub(super) use std::arch::x86_64::_mm256_stream_load_si256;
}

#[cfg(all(target_arch = "x86_64", miri))]
mod x86_stream {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::__m256i;
    use std::ptr;

    #[inline]
    pub(super) fn _mm_mfence() {}

    /// Miri shim for `_mm_stream_load_si128` (`MOVNTDQA xmm, m128`), enforcing
    /// the hardware 16-byte alignment requirement before performing a typed
    /// aligned load.
    ///
    /// # Safety
    /// The caller must ensure `mem_addr` is non-null, 16-byte aligned, valid
    /// for reads of 16 initialized bytes within a single live allocation, and
    /// not concurrently mutated for the duration of the call.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn _mm_stream_load_si128(mem_addr: *const __m128i) -> __m128i {
        const { assert!(align_of::<__m128i>() == 16) };
        assert!(
            mem_addr.is_aligned(),
            "`_mm_stream_load_si128` requires a 16-byte aligned source pointer: {mem_addr:p}"
        );
        // SAFETY:
        // Operation: `ptr::read(mem_addr)`.
        // Contract from `core::ptr::read`: `mem_addr` must be properly aligned
        // for `__m128i` (16 bytes), valid for reads of 16 bytes, and point to
        // an initialized `__m128i` value.
        // Evidence: 16-byte alignment is asserted immediately above; liveness,
        // read validity, initialization, and absence of concurrent mutation are
        // guaranteed by this function's `# Safety` preconditions.
        // Postcondition: returns a bitwise copy of the 16 bytes (`__m128i: Copy`).
        unsafe { ptr::read(mem_addr) }
    }

    /// Miri shim for `_mm256_stream_load_si256` (`VMOVNTDQA ymm, m256`),
    /// enforcing the hardware 32-byte alignment requirement before performing a
    /// typed aligned load.
    ///
    /// # Safety
    /// The caller must ensure `mem_addr` is non-null, 32-byte aligned, valid
    /// for reads of 32 initialized bytes within a single live allocation, and
    /// not concurrently mutated for the duration of the call.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn _mm256_stream_load_si256(mem_addr: *const __m256i) -> __m256i {
        const { assert!(align_of::<__m256i>() == 32) };
        assert!(
            mem_addr.is_aligned(),
            "`_mm256_stream_load_si256` requires a 32-byte aligned source pointer: {mem_addr:p}"
        );
        // SAFETY:
        // Operation: `ptr::read(mem_addr)`.
        // Contract from `core::ptr::read`: `mem_addr` must be properly aligned
        // for `__m256i` (32 bytes), valid for reads of 32 bytes, and point to
        // an initialized `__m256i` value.
        // Evidence: 32-byte alignment is asserted immediately above; liveness,
        // read validity, initialization, and absence of concurrent mutation are
        // guaranteed by this function's `# Safety` preconditions.
        // Postcondition: returns a bitwise copy of the 32 bytes (`__m256i: Copy`).
        unsafe { ptr::read(mem_addr) }
    }
}

/// Copies `src` (mapped as non-cached write-combining memory) into `dst` using
/// SSE4.1 16-byte non-temporal streaming loads (`movntdqa`).
///
/// # Safety
/// Callers without `#[target_feature(enable = "sse4.1")]` must ensure the
/// current CPU supports `sse4.1` before invoking this function.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub fn copy_from_wc_staging_sse41(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::__m128i;
    use std::arch::x86_64::_mm_storeu_si128;

    assert_eq!(
        src.len(),
        dst.len(),
        "WC staging source and destination slice lengths must match"
    );
    let len = src.len();
    if len < 16 {
        dst.copy_from_slice(src);
        return;
    }

    let prefix = src.as_ptr().align_offset(16);
    if prefix >= len || len - prefix < 16 {
        dst.copy_from_slice(src);
        return;
    }

    dst[..prefix].copy_from_slice(&src[..prefix]);
    let rest_src = &src[prefix..];
    let rest_dst = &mut dst[prefix..];
    let chunks = rest_src.len() / 16;
    let vec_bytes = chunks * 16;

    // Order prior writes from other agents before weakly ordered WC `movntdqa`
    // streaming loads per the Intel SDM.
    x86_stream::_mm_mfence();

    let src_base = rest_src.as_ptr();
    let dst_base = rest_dst.as_mut_ptr();
    for i in 0..chunks {
        let byte_off = i * 16;
        // SAFETY:
        // Operations:
        // 1. `src_base.add(byte_off)` and `x86_stream::_mm_stream_load_si128`
        // 2. `dst_base.add(byte_off)` and `_mm_storeu_si128`
        // Contracts:
        // - Pointer arithmetic must stay within one allocation and fit `isize`.
        // - `_mm_stream_load_si128` requires `sse4.1` (enabled by this
        //   function's `#[target_feature(enable = "sse4.1")]`) and a 16-byte
        //   aligned pointer valid for reads of 16 initialized bytes.
        // - `_mm_storeu_si128` requires `sse2` (baseline on `x86_64`) and a
        //   pointer valid for unaligned writes of 16 bytes with no aliasing.
        // Evidence:
        // - `prefix = src.as_ptr().align_offset(16) < len`, so `src_base` is
        //   16-byte aligned; `byte_off = i * 16` preserves 16-byte alignment.
        // - `i < chunks` implies `byte_off + 16 <= vec_bytes <= rest_src.len() == rest_dst.len()`.
        // - `rest_src: &[u8]` and `rest_dst: &mut [u8]` are live, initialized
        //   slices guaranteed non-overlapping by Rust's borrow rules.
        // Postcondition: writes exact 16 initialized bytes to `rest_dst[byte_off..byte_off + 16]`.
        unsafe {
            let v = x86_stream::_mm_stream_load_si128(src_base.add(byte_off).cast::<__m128i>());
            _mm_storeu_si128(dst_base.add(byte_off).cast::<__m128i>(), v);
        }
    }

    rest_dst[vec_bytes..].copy_from_slice(&rest_src[vec_bytes..]);
}

/// Copies `src` (mapped as non-cached write-combining memory) into `dst` using
/// AVX2 32-byte non-temporal streaming loads (`vmovntdqa`).
///
/// # Safety
/// Callers without `#[target_feature(enable = "avx2")]` must ensure the
/// current CPU supports `avx2` before invoking this function.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn copy_from_wc_staging_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::__m256i;
    use std::arch::x86_64::_mm256_storeu_si256;

    assert_eq!(
        src.len(),
        dst.len(),
        "WC staging source and destination slice lengths must match"
    );
    let len = src.len();
    if len < 32 {
        dst.copy_from_slice(src);
        return;
    }

    let prefix = src.as_ptr().align_offset(32);
    if prefix >= len || len - prefix < 32 {
        dst.copy_from_slice(src);
        return;
    }

    dst[..prefix].copy_from_slice(&src[..prefix]);
    let rest_src = &src[prefix..];
    let rest_dst = &mut dst[prefix..];
    let chunks = rest_src.len() / 32;
    let vec_bytes = chunks * 32;

    // Order prior writes from other agents before weakly ordered WC `vmovntdqa`
    // streaming loads per the Intel SDM.
    x86_stream::_mm_mfence();

    let src_base = rest_src.as_ptr();
    let dst_base = rest_dst.as_mut_ptr();
    for i in 0..chunks {
        let byte_off = i * 32;
        // SAFETY:
        // Operations:
        // 1. `src_base.add(byte_off)` and `x86_stream::_mm256_stream_load_si256`
        // 2. `dst_base.add(byte_off)` and `_mm256_storeu_si256`
        // Contracts:
        // - Pointer arithmetic must stay within one allocation and fit `isize`.
        // - `_mm256_stream_load_si256` requires `avx2` (enabled by this
        //   function's `#[target_feature(enable = "avx2")]`) and a 32-byte
        //   aligned pointer valid for reads of 32 initialized bytes.
        // - `_mm256_storeu_si256` requires `avx` (implied by `avx2`) and a
        //   pointer valid for unaligned writes of 32 bytes with no aliasing.
        // Evidence:
        // - `prefix = src.as_ptr().align_offset(32) < len`, so `src_base` is
        //   32-byte aligned; `byte_off = i * 32` preserves 32-byte alignment.
        // - `i < chunks` implies `byte_off + 32 <= vec_bytes <= rest_src.len() == rest_dst.len()`.
        // - `rest_src: &[u8]` and `rest_dst: &mut [u8]` are live, initialized
        //   slices guaranteed non-overlapping by Rust's borrow rules.
        // Postcondition: writes exact 32 initialized bytes to `rest_dst[byte_off..byte_off + 32]`.
        unsafe {
            let v = x86_stream::_mm256_stream_load_si256(src_base.add(byte_off).cast::<__m256i>());
            _mm256_storeu_si256(dst_base.add(byte_off).cast::<__m256i>(), v);
        }
    }

    rest_dst[vec_bytes..].copy_from_slice(&rest_src[vec_bytes..]);
}

/// Copies `src` from non-cached write-combining staging memory into `dst`,
/// dynamically selecting AVX2 `vmovntdqa` -> SSE4.1 `movntdqa` -> portable
/// scalar fallback.
pub fn copy_from_wc_staging(src: &[u8], dst: &mut [u8]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "WC staging source and destination slice lengths must match"
    );
    if src.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY:
            // Operation: `copy_from_wc_staging_avx2(src, dst)`.
            // Contract: CPU must support `avx2`.
            // Evidence: `std::is_x86_feature_detected!("avx2")` just returned true.
            unsafe { copy_from_wc_staging_avx2(src, dst) };
            return;
        }
        if std::is_x86_feature_detected!("sse4.1") {
            // SAFETY:
            // Operation: `copy_from_wc_staging_sse41(src, dst)`.
            // Contract: CPU must support `sse4.1`.
            // Evidence: `std::is_x86_feature_detected!("sse4.1")` just returned true.
            unsafe { copy_from_wc_staging_sse41(src, dst) };
            return;
        }
    }

    copy_from_wc_staging_scalar(src, dst);
}

/// Copies staging bytes into `dst`, using normal write-back copies when
/// `is_cached` is `true` and the WC streaming reader (`vmovntdqa` / `movntdqa`)
/// when `is_cached` is `false`.
#[inline]
pub fn read_staging_bytes(src: &[u8], dst: &mut [u8], is_cached: bool) {
    if is_cached {
        dst.copy_from_slice(src);
    } else {
        copy_from_wc_staging(src, dst);
    }
}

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

//! 16-byte-aligned `ZSTD_customMem` allocator for C `libzstd` contexts.
//!
//! `zstd-sys`'s built-in `wasm-shim` allocator aligns heap blocks to
//! `size_of::<usize>()` (4 bytes on `wasm32`), which violates C11 alignment
//! requirements for 8-byte fields (`u64` / `double` / `max_align_t`) inside
//! `ZSTD_CCtx`, `ZSTD_DCtx`, `ZSTD_CDict`, and `ZSTD_DDict` and defeats SIMD
//! load alignment. Passing [`aligned_zstd_alloc`] and [`aligned_zstd_free`]
//! through `ZSTD_create*_advanced` guarantees 16-byte alignment for every
//! libzstd internal allocation on `wasm32` without forking `zstd-sys`.

use std::alloc::Layout;
use std::alloc::alloc;
use std::alloc::dealloc;
use std::ffi::c_void;
use std::mem;
use std::ptr;

use static_assertions::const_assert;

/// Alignment (in bytes) guaranteed for every block returned by
/// [`aligned_zstd_alloc`]. Satisfies `align_of::<u64>()`, C11 `max_align_t`,
/// and `wasm32` `v128` alignment.
pub const ZSTD_ALLOC_ALIGN: usize = 16;

const_assert!(ZSTD_ALLOC_ALIGN.is_power_of_two());
const_assert!(ZSTD_ALLOC_ALIGN >= mem::size_of::<usize>());
const_assert!(ZSTD_ALLOC_ALIGN >= mem::align_of::<usize>());

/// Allocates `size` bytes aligned to [`ZSTD_ALLOC_ALIGN`] (16 bytes) for
/// `libzstd`'s `ZSTD_customMem::customAlloc` callback, returning `NULL` on
/// overflow or OOM.
///
/// # Safety
/// Every non-null pointer returned by this function must be released at most
/// once via [`aligned_zstd_free`] with no concurrent accesses, and callers must
/// not write before the returned address or past `size` bytes.
pub unsafe extern "C" fn aligned_zstd_alloc(_opaque: *mut c_void, size: usize) -> *mut c_void {
    let Some(total) = size.checked_add(ZSTD_ALLOC_ALIGN) else {
        return ptr::null_mut();
    };
    let Ok(layout) = Layout::from_size_align(total, ZSTD_ALLOC_ALIGN) else {
        return ptr::null_mut();
    };
    // SAFETY: `total >= ZSTD_ALLOC_ALIGN == 16 > 0` and `layout` was validated
    // by `Layout::from_size_align`.
    let raw = unsafe { alloc(layout) };
    if raw.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `raw` is 16-byte aligned (`>= align_of::<usize>()`) and has at
    // least `ZSTD_ALLOC_ALIGN >= size_of::<usize>()` header bytes before the
    // returned payload pointer.
    unsafe {
        raw.cast::<usize>().write(total);
        raw.add(ZSTD_ALLOC_ALIGN).cast::<c_void>()
    }
}

/// Releases a block previously allocated by [`aligned_zstd_alloc`] for
/// `libzstd`'s `ZSTD_customMem::customFree` callback. Passing `NULL` is a
/// no-op.
///
/// # Safety
/// `address` must either be null or be a live pointer previously returned by
/// [`aligned_zstd_alloc`] that has not already been freed, with its 16-byte
/// allocation header intact and no concurrent reads or writes.
pub unsafe extern "C" fn aligned_zstd_free(_opaque: *mut c_void, address: *mut c_void) {
    if address.is_null() {
        return;
    }
    // SAFETY: By `# Safety`, `address` was returned as `raw.add(ZSTD_ALLOC_ALIGN)`
    // from `aligned_zstd_alloc`, so `address.sub(ZSTD_ALLOC_ALIGN)` recovers the
    // original 16-byte-aligned allocation base whose leading `usize` holds the
    // exact `total` size passed to `Layout::from_size_align(total, ZSTD_ALLOC_ALIGN)`.
    unsafe {
        let raw = address.cast::<u8>().sub(ZSTD_ALLOC_ALIGN);
        let total = raw.cast::<usize>().read();
        let layout = Layout::from_size_align_unchecked(total, ZSTD_ALLOC_ALIGN);
        dealloc(raw, layout);
    }
}

/// Returns a `ZSTD_customMem` backed by [`aligned_zstd_alloc`] and
/// [`aligned_zstd_free`] (16-byte alignment on every target).
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
#[inline]
pub fn aligned_zstd_custom_mem() -> zstd::zstd_safe::zstd_sys::ZSTD_customMem {
    zstd::zstd_safe::zstd_sys::ZSTD_customMem {
        customAlloc: Some(aligned_zstd_alloc),
        customFree: Some(aligned_zstd_free),
        opaque: ptr::null_mut(),
    }
}

/// Returns the target-appropriate `ZSTD_customMem`: the 16-byte-aligned Rust
/// allocator on `wasm32` (bypassing `zstd-sys`'s 4-byte-aligned `wasm-shim`)
/// and default system `malloc`/`free` on native targets.
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
#[inline]
pub fn zstd_custom_mem() -> zstd::zstd_safe::zstd_sys::ZSTD_customMem {
    #[cfg(target_arch = "wasm32")]
    {
        aligned_zstd_custom_mem()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        zstd::zstd_safe::zstd_sys::ZSTD_customMem {
            customAlloc: None,
            customFree: None,
            opaque: ptr::null_mut(),
        }
    }
}

#[cfg(test)]
#[path = "zstd_alloc_tests.rs"]
mod tests;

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

//! C `libzstd` framing backend for `ObjectCompressor` and `ObjectDecompressor`,
//! compiling identically on native targets and `wasm32-unknown-unknown`.
//!
//! On `wasm32`, contexts are created via `ZSTD_create{CCtx,DCtx}_advanced` with
//! [`speshka::zstd_alloc::aligned_zstd_alloc`] / `aligned_zstd_free` so every
//! libzstd internal allocation is 16-byte aligned instead of using `zstd-sys`'s
//! 4-byte-aligned `wasm-shim` allocator.

use std::ffi::c_void;
use std::ptr;

use zstd::zstd_safe;
use zstd::zstd_safe::zstd_sys;

use crate::prelude::*;

#[inline]
#[cfg(any(target_arch = "wasm32", test))]
fn aligned_custom_mem() -> zstd_sys::ZSTD_customMem {
    zstd_sys::ZSTD_customMem {
        customAlloc: Some(speshka::zstd_alloc::aligned_zstd_alloc),
        customFree: Some(speshka::zstd_alloc::aligned_zstd_free),
        opaque: ptr::null_mut(),
    }
}

#[inline]
fn default_custom_mem() -> zstd_sys::ZSTD_customMem {
    #[cfg(target_arch = "wasm32")]
    {
        aligned_custom_mem()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        zstd_sys::ZSTD_customMem {
            customAlloc: None,
            customFree: None,
            opaque: ptr::null_mut(),
        }
    }
}

pub(crate) struct ObjectCompressorBackend {
    // Safety invariant: either null (uninitialized prior to the first
    // `compress` call) or a non-null, exclusively owned `ZSTD_CCtx` created by
    // `ZSTD_createCCtx_advanced` and freed once in `Drop`.
    cctx: *mut zstd_sys::ZSTD_CCtx,
    custom_mem: zstd_sys::ZSTD_customMem,
    level: i32,
}

// SAFETY: `ZSTD_CCtx` has no thread affinity once exclusively owned,
// `custom_mem.opaque` is guaranteed null in `new_with_custom_mem`, and all
// mutations require `&mut self`.
unsafe impl Send for ObjectCompressorBackend {}

impl ObjectCompressorBackend {
    pub(crate) fn new(compression_level: i32) -> Result<Self> {
        Self::new_with_custom_mem(compression_level, default_custom_mem())
    }

    fn new_with_custom_mem(
        compression_level: i32,
        custom_mem: zstd_sys::ZSTD_customMem,
    ) -> Result<Self> {
        assert!(
            custom_mem.opaque.is_null(),
            "ObjectCompressorBackend custom_mem.opaque must be null."
        );
        Ok(Self {
            cctx: ptr::null_mut(),
            custom_mem,
            level: compression_level,
        })
    }

    fn ensure_cctx(&mut self) -> Result<*mut zstd_sys::ZSTD_CCtx> {
        if self.cctx.is_null() {
            // SAFETY: `self.custom_mem` either uses libzstd defaults (`None/None`)
            // or `aligned_zstd_alloc`/`aligned_zstd_free` which uphold libzstd's
            // allocator ABI.
            let cctx = unsafe { zstd_sys::ZSTD_createCCtx_advanced(self.custom_mem) };
            if cctx.is_null() {
                bail!("ZSTD_createCCtx_advanced returned null.");
            }
            self.cctx = cctx;
        }
        Ok(self.cctx)
    }

    pub(crate) fn compress(&mut self, data: &[u8], out: &mut Vec<u8>) -> Result<usize> {
        let cctx = self.ensure_cctx()?;
        let bound = zstd_safe::compress_bound(data.len());
        out.clear();
        out.reserve(bound);
        let dst_cap = out.capacity();
        // SAFETY: `cctx` is non-null, exclusively owned, and valid;
        // `out.as_mut_ptr()` is writable for `dst_cap >= bound` bytes and
        // `data` is readable for `data.len()` bytes.
        let code = unsafe {
            zstd_sys::ZSTD_compressCCtx(
                cctx,
                out.as_mut_ptr().cast::<c_void>(),
                dst_cap,
                data.as_ptr().cast::<c_void>(),
                data.len(),
                self.level,
            )
        };
        // SAFETY: `ZSTD_isError` is pure over `code`.
        if unsafe { zstd_sys::ZSTD_isError(code) } != 0 {
            bail!(
                "ZSTD_compressCCtx failed: {}",
                zstd_safe::get_error_name(code)
            );
        }
        assert!(code <= dst_cap, "ZSTD_compressCCtx wrote past capacity");
        // SAFETY: `ZSTD_compressCCtx` succeeded and initialized `out[..code]`.
        unsafe { out.set_len(code) };
        Ok(code)
    }
}

impl Drop for ObjectCompressorBackend {
    fn drop(&mut self) {
        if !self.cctx.is_null() {
            // SAFETY: `self.cctx` is non-null and exclusively owned until drop.
            unsafe {
                zstd_sys::ZSTD_freeCCtx(self.cctx);
            }
        }
    }
}

pub(crate) struct ObjectDecompressorBackend {
    // Safety invariant: either null (uninitialized prior to the first
    // `decompress_exact` call) or a non-null, exclusively owned `ZSTD_DCtx`
    // created by `ZSTD_createDCtx_advanced` and freed once in `Drop`.
    dctx: *mut zstd_sys::ZSTD_DCtx,
    custom_mem: zstd_sys::ZSTD_customMem,
}

// SAFETY: `ZSTD_DCtx` has no thread affinity once exclusively owned,
// `custom_mem.opaque` is guaranteed null in `new_with_custom_mem`, and all
// mutations require `&mut self`.
unsafe impl Send for ObjectDecompressorBackend {}

impl ObjectDecompressorBackend {
    pub(crate) fn new() -> Result<Self> {
        Self::new_with_custom_mem(default_custom_mem())
    }

    fn new_with_custom_mem(custom_mem: zstd_sys::ZSTD_customMem) -> Result<Self> {
        assert!(
            custom_mem.opaque.is_null(),
            "ObjectDecompressorBackend custom_mem.opaque must be null."
        );
        Ok(Self {
            dctx: ptr::null_mut(),
            custom_mem,
        })
    }

    fn ensure_dctx(&mut self) -> Result<*mut zstd_sys::ZSTD_DCtx> {
        if self.dctx.is_null() {
            // SAFETY: `self.custom_mem` either uses libzstd defaults (`None/None`)
            // or `aligned_zstd_alloc`/`aligned_zstd_free` which uphold libzstd's
            // allocator ABI.
            let dctx = unsafe { zstd_sys::ZSTD_createDCtx_advanced(self.custom_mem) };
            if dctx.is_null() {
                bail!("ZSTD_createDCtx_advanced returned null.");
            }
            self.dctx = dctx;
        }
        Ok(self.dctx)
    }

    #[inline]
    pub(crate) fn frame_content_size(&self, compressed: &[u8]) -> Option<u64> {
        zstd_safe::get_frame_content_size(compressed).ok().flatten()
    }

    pub(crate) fn decompress_exact(&mut self, compressed: &[u8], out: &mut [u8]) -> Result<()> {
        let dctx = self.ensure_dctx()?;
        // SAFETY: `dctx` is non-null, exclusively owned, and valid; `out` is
        // writable for `out.len()` bytes and `compressed` is readable for
        // `compressed.len()`.
        let code = unsafe {
            zstd_sys::ZSTD_decompressDCtx(
                dctx,
                out.as_mut_ptr().cast::<c_void>(),
                out.len(),
                compressed.as_ptr().cast::<c_void>(),
                compressed.len(),
            )
        };
        // SAFETY: `ZSTD_isError` is pure over `code`.
        if unsafe { zstd_sys::ZSTD_isError(code) } != 0 {
            bail!(
                "ZSTD_decompressDCtx failed: {}",
                zstd_safe::get_error_name(code)
            );
        }
        if code != out.len() {
            bail!(
                "ZSTD_decompressDCtx produced {code} bytes, expected {}",
                out.len()
            );
        }
        Ok(())
    }
}

impl Drop for ObjectDecompressorBackend {
    fn drop(&mut self) {
        if !self.dctx.is_null() {
            // SAFETY: `self.dctx` is non-null and exclusively owned until drop.
            unsafe {
                zstd_sys::ZSTD_freeDCtx(self.dctx);
            }
        }
    }
}

#[cfg(test)]
#[path = "zstd_codec_tests.rs"]
mod tests;

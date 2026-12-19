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

use std::ptr;

use crate::zstd_alloc::ZSTD_ALLOC_ALIGN;
use crate::zstd_alloc::aligned_zstd_alloc;
use crate::zstd_alloc::aligned_zstd_free;

#[test]
fn aligned_zstd_alloc_guarantees_16_byte_alignment_and_roundtrips() {
    let sizes = [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 64, 4096, 131_072];
    let mut ptrs = Vec::with_capacity(sizes.len());

    for &size in &sizes {
        // SAFETY: Exercising our own custom allocator FFI contract.
        let p = unsafe { aligned_zstd_alloc(ptr::null_mut(), size) };
        assert!(!p.is_null(), "allocation failed for size {size}");
        assert_eq!(
            (p as usize) % ZSTD_ALLOC_ALIGN,
            0,
            "pointer {p:?} for size {size} not 16-byte aligned"
        );
        // SAFETY: `p` is valid and writable for `size` bytes; write and verify
        // a byte pattern to catch header corruption or undersized allocations
        // under Miri SB+TB. For large sizes under Miri, sample strided pages
        // plus head/tail edges so the test stays well under 1 s under TB.
        unsafe {
            let slice = std::slice::from_raw_parts_mut(p.cast::<u8>(), size);
            let pattern = |i: usize| (i as u8).wrapping_mul(31).wrapping_add(size as u8);
            if cfg!(miri) && size > 512 {
                for i in (0..64)
                    .chain((size - 64)..size)
                    .chain((0..size).step_by(2048))
                {
                    slice[i] = pattern(i);
                }
                for i in (0..64)
                    .chain((size - 64)..size)
                    .chain((0..size).step_by(2048))
                {
                    assert_eq!(slice[i], pattern(i));
                }
            } else {
                for (i, b) in slice.iter_mut().enumerate() {
                    *b = pattern(i);
                }
                for (i, &b) in slice.iter().enumerate() {
                    assert_eq!(b, pattern(i));
                }
            }
        }
        ptrs.push(p);
    }

    for p in ptrs {
        // SAFETY: Each `p` came from `aligned_zstd_alloc` and is freed once.
        unsafe { aligned_zstd_free(ptr::null_mut(), p) };
    }
}

#[test]
fn aligned_zstd_free_accepts_null_and_alloc_rejects_overflow() {
    // SAFETY: Null free is explicitly defined as a no-op.
    unsafe { aligned_zstd_free(ptr::null_mut(), ptr::null_mut()) };

    for huge in [usize::MAX, usize::MAX - 15, (isize::MAX as usize) + 1] {
        // SAFETY: Overflowing sizes must return NULL without allocating.
        let p = unsafe { aligned_zstd_alloc(ptr::null_mut(), huge) };
        assert!(p.is_null(), "expected NULL for overflowing size {huge}");
    }
}

#[cfg(all(feature = "encode", feature = "decode", not(miri)))]
#[test]
fn aligned_zstd_custom_mem_roundtrips_cctx_dctx_cdict_and_ddict() {
    use std::ffi::c_void;

    use zstd::zstd_safe::zstd_sys;

    use crate::zstd_alloc::aligned_zstd_custom_mem;

    let cm = aligned_zstd_custom_mem();
    // SAFETY: Creating libzstd contexts with our valid 16B-aligned customMem.
    let cctx = unsafe { zstd_sys::ZSTD_createCCtx_advanced(cm) };
    // SAFETY: Same valid customMem.
    let dctx = unsafe { zstd_sys::ZSTD_createDCtx_advanced(cm) };
    assert!(!cctx.is_null());
    assert!(!dctx.is_null());
    assert_eq!((cctx as usize) % ZSTD_ALLOC_ALIGN, 0);
    assert_eq!((dctx as usize) % ZSTD_ALLOC_ALIGN, 0);

    let dict: Vec<u8> = (0..8192)
        .map(|i| ((i * 7 + (i >> 3)) & 0xFF) as u8)
        .collect();
    let payload: Vec<u8> = (0..4096)
        .map(|i| dict[(i * 3) % dict.len()] ^ ((i & 3) as u8))
        .collect();

    // SAFETY: `dict` is readable for `dict.len()`, `byCopy` copies it.
    let cdict = unsafe {
        zstd_sys::ZSTD_createCDict_advanced(
            dict.as_ptr().cast::<c_void>(),
            dict.len(),
            zstd_sys::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            zstd_sys::ZSTD_dictContentType_e::ZSTD_dct_rawContent,
            zstd_sys::ZSTD_getCParams(1, payload.len() as u64, dict.len()),
            cm,
        )
    };
    // SAFETY: `dict` is readable for `dict.len()`, `byCopy` copies it.
    let ddict = unsafe {
        zstd_sys::ZSTD_createDDict_advanced(
            dict.as_ptr().cast::<c_void>(),
            dict.len(),
            zstd_sys::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
            zstd_sys::ZSTD_dictContentType_e::ZSTD_dct_rawContent,
            cm,
        )
    };
    assert!(!cdict.is_null());
    assert!(!ddict.is_null());
    assert_eq!((cdict as usize) % ZSTD_ALLOC_ALIGN, 0);
    assert_eq!((ddict as usize) % ZSTD_ALLOC_ALIGN, 0);

    let mut compressed = vec![0u8; zstd::zstd_safe::compress_bound(payload.len())];
    // SAFETY: Valid `cctx`, `cdict`, `payload`, and `compressed`.
    let clen = unsafe {
        zstd_sys::ZSTD_compress_usingCDict(
            cctx,
            compressed.as_mut_ptr().cast::<c_void>(),
            compressed.len(),
            payload.as_ptr().cast::<c_void>(),
            payload.len(),
            cdict,
        )
    };
    // SAFETY: `ZSTD_isError` inspects a libzstd status code.
    assert_eq!(unsafe { zstd_sys::ZSTD_isError(clen) }, 0);

    let mut out = vec![0u8; payload.len()];
    // SAFETY: Valid `dctx`, `ddict`, `compressed[..clen]`, and `out`.
    let dlen = unsafe {
        zstd_sys::ZSTD_decompress_usingDDict(
            dctx,
            out.as_mut_ptr().cast::<c_void>(),
            out.len(),
            compressed.as_ptr().cast::<c_void>(),
            clen,
            ddict,
        )
    };
    // SAFETY: `ZSTD_isError` inspects a libzstd status code.
    assert_eq!(unsafe { zstd_sys::ZSTD_isError(dlen) }, 0);
    assert_eq!(dlen, payload.len());
    assert_eq!(out, payload);

    // SAFETY: Free each context exactly once.
    unsafe {
        zstd_sys::ZSTD_freeDDict(ddict);
        zstd_sys::ZSTD_freeCDict(cdict);
        zstd_sys::ZSTD_freeDCtx(dctx);
        zstd_sys::ZSTD_freeCCtx(cctx);
    }
}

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

//! 2D tile decompression, unfiltering, cache-hit resolution, and stream
//! validation.

use std::borrow::Cow;
use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::collections::BinaryHeap;
use std::mem::MaybeUninit;
use std::ptr;
use std::slice;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use zstd::bulk::Decompressor;

use crate::filtering::AosKernel;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::ensure_len;
use crate::filtering::palette::decode_palette_tile;
use crate::filtering::palette::parse_palette_header;
use crate::filtering::tile_cache::ClientTileCache;
use crate::filtering::tile_cache::DirectL2Hit;
use crate::filtering::tile_cache::FramePut;
use crate::filtering::tile_cache::L1PromoteJob;
use crate::filtering::tile_cache::L2HitSource;
use crate::filtering::tile_cache::L2Slot;
use crate::filtering::tile_cache::SyncL1Slots;
use crate::filtering::tile_cache::ValidatedCacheHit;
use crate::prelude::*;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CacheHitRegion;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::MAX_FRAME_TILES;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::framing::validate_copy_rects;
use crate::serialization::framing::validate_split_rects;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::sharding_compression::DecompressorWorkerState;
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

#[inline]
fn predictor_at(predictors: &[u8], ry: usize) -> u8 {
    (predictors[ry >> 2] >> ((ry & 3) * 2)) & 3
}

/// Raw pointer handle to the destination frame buffer (or uninitialized
/// [`ClientTileCache`] slot spare capacity) preserving pointer provenance for
/// disjoint per-row mutable writes across parallel workers.
#[derive(Copy, Clone)]
pub(crate) struct FrameRows {
    pub(crate) base: *mut MaybeUninit<Vec4u8>,
    pub(crate) stride_px: usize,
}

// SAFETY: `unfilter_tiles_parallel` validates every accepted `TileRect` is
// strictly in-bounds and pairwise disjoint before any worker calls `row_ptr`,
// so concurrent workers never alias overlapping pixels.
unsafe impl Send for FrameRows {}
unsafe impl Sync for FrameRows {}

impl FrameRows {
    /// # Safety
    /// Caller must guarantee `(y, x..x + w)` lies within the validated frame
    /// bounds.
    #[inline]
    pub(crate) unsafe fn row_ptr(&self, y: usize, x: usize) -> *mut MaybeUninit<Vec4u8> {
        // SAFETY: Caller upholds in-bounds invariants.
        unsafe { self.base.add(y * self.stride_px + x) }
    }
}

#[inline]
fn decode_encoded_bytes<'a>(
    encoded: &'a EncodedBytes,
    expected_len: usize,
    scratch: &'a mut [u8],
    decompressor: &mut Decompressor<'static>,
) -> Result<&'a [u8]> {
    match encoded {
        EncodedBytes::Uncompressed(data) => {
            if data.len() != expected_len {
                bail!(
                    "uncompressed payload len {} != expected {expected_len}",
                    data.len()
                );
            }
            Ok(data.as_slice())
        },
        EncodedBytes::Zstd(data) => {
            let out = &mut scratch[..expected_len];
            let written = decompressor
                .decompress_to_buffer(data, out)
                .location(loc!())?;
            if written != expected_len {
                bail!("decompressed payload len {written} != expected {expected_len}");
            }
            Ok(out)
        },
    }
}

fn prepare_alpha_decode<'a, const HAS_ALPHA: bool>(
    alpha: &'a AlphaChannel,
    n_px: usize,
    alpha_filt: &'a mut Vec<u8>,
    decompressor: &mut Decompressor<'static>,
) -> Result<(Option<u8>, Option<&'a [u8]>)> {
    match alpha {
        AlphaChannel::Omitted => Ok((Some(0xFF), None)),
        AlphaChannel::Constant(a) => {
            if !HAS_ALPHA {
                bail!("AlphaChannel::Constant on Xrgb8888 buffer");
            }
            Ok((Some(*a), None))
        },
        AlphaChannel::Uncompressed(bytes) => {
            if !HAS_ALPHA {
                bail!("AlphaChannel::Uncompressed on Xrgb8888 buffer");
            }
            if bytes.len() != n_px {
                bail!("uncompressed alpha len {} != expected {n_px}", bytes.len());
            }
            Ok((None, Some(bytes.as_slice())))
        },
        AlphaChannel::Zstd(bytes) => {
            if !HAS_ALPHA {
                bail!("AlphaChannel::Zstd on Xrgb8888 buffer");
            }
            ensure_len(alpha_filt, TILE_PIXELS);
            let written = decompressor
                .decompress_to_buffer(bytes, &mut alpha_filt[..n_px])
                .location(loc!())?;
            if written != n_px {
                bail!("decompressed alpha len {written} != expected {n_px}");
            }
            Ok((None, Some(&alpha_filt[..n_px])))
        },
    }
}

/// # Safety
/// `(x0, y0, tw, th)` must be validated in-bounds within `frame` and disjoint
/// from all other tiles being decoded concurrently; when `STREAM` is `true`,
/// every row pointer `frame.row_ptr(y0 + ry, x0)` must be aligned to
/// `K::STREAM_ALIGN`.
#[inline(always)]
pub(crate) unsafe fn decode_jpeg_alpha_rows_with<
    K: AosKernel,
    const STREAM: bool,
    const CONST_ALPHA: bool,
>(
    kernel: K,
    a_filt: &[u8],
    const_alpha: u8,
    jpeg_rows: &[Vec4u8],
    frame: FrameRows,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    alpha_row_a: &mut Vec<u8>,
    alpha_row_b: &mut Vec<u8>,
) {
    if !CONST_ALPHA {
        ensure_len(alpha_row_a, tw);
        if th > 1 {
            ensure_len(alpha_row_b, tw);
        }
    }
    let mut use_a = true;
    for ry in 0..th {
        let alpha_row: &[u8] = if CONST_ALPHA {
            &[]
        } else {
            let (a_cur, a_prev): (&mut [u8], &[u8]) = if use_a {
                (
                    &mut alpha_row_a[..tw],
                    &alpha_row_b[..if ry > 0 { tw } else { 0 }],
                )
            } else {
                (&mut alpha_row_b[..tw], &alpha_row_a[..tw])
            };
            if ry == 0 {
                kernel.row_sub1_inverse(&a_filt[..tw], a_cur);
            } else {
                kernel.row_up_inverse(&a_filt[ry * tw..(ry + 1) * tw], a_prev, a_cur);
            }
            a_cur
        };
        let src_row = &jpeg_rows[ry * tw..(ry + 1) * tw];
        // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint,
        // and aligned to `K::STREAM_ALIGN` when `STREAM` is `true`.
        let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
        unsafe {
            kernel.merge_bgrx_alpha_row::<STREAM, CONST_ALPHA>(
                src_row,
                alpha_row,
                const_alpha,
                dst_row,
            );
        }
        use_a = !use_a;
    }
}

/// # Safety
/// `(x0, y0, tw, th)` must be validated in-bounds within `frame`, already
/// initialized with decoded `BGRX` pixels, and disjoint from all other tiles
/// being decoded concurrently.
#[inline(always)]
pub(crate) unsafe fn decode_jpeg_alpha_rows_in_place_with<K: AosKernel, const CONST_ALPHA: bool>(
    kernel: K,
    a_filt: &[u8],
    const_alpha: u8,
    frame: FrameRows,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    alpha_row_a: &mut Vec<u8>,
    alpha_row_b: &mut Vec<u8>,
) {
    if !CONST_ALPHA {
        ensure_len(alpha_row_a, tw);
        if th > 1 {
            ensure_len(alpha_row_b, tw);
        }
    }
    let mut use_a = true;
    for ry in 0..th {
        let alpha_row: &[u8] = if CONST_ALPHA {
            &[]
        } else {
            let (a_cur, a_prev): (&mut [u8], &[u8]) = if use_a {
                (
                    &mut alpha_row_a[..tw],
                    &alpha_row_b[..if ry > 0 { tw } else { 0 }],
                )
            } else {
                (&mut alpha_row_b[..tw], &alpha_row_a[..tw])
            };
            if ry == 0 {
                kernel.row_sub1_inverse(&a_filt[..tw], a_cur);
            } else {
                kernel.row_up_inverse(&a_filt[ry * tw..(ry + 1) * tw], a_prev, a_cur);
            }
            a_cur
        };
        // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds, disjoint,
        // and already initialized with `Vec4u8` BGRX pixels by TurboJPEG.
        let dst_row =
            unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0).cast::<Vec4u8>(), tw) };
        kernel.merge_bgrx_alpha_row_in_place::<CONST_ALPHA>(dst_row, alpha_row, const_alpha);
        use_a = !use_a;
    }
}

struct DecodeJpegAlphaRowsInPlace<'a, const CONST_ALPHA: bool> {
    a_filt: &'a [u8],
    const_alpha: u8,
    frame: FrameRows,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    alpha_row_a: &'a mut Vec<u8>,
    alpha_row_b: &'a mut Vec<u8>,
}

impl<const CONST_ALPHA: bool> UnsafeWithRowKernel for DecodeJpegAlphaRowsInPlace<'_, CONST_ALPHA> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller upholds `decode_jpeg_alpha_rows_in_place_with` invariants.
        unsafe {
            decode_jpeg_alpha_rows_in_place_with::<K, CONST_ALPHA>(
                kernel,
                self.a_filt,
                self.const_alpha,
                self.frame,
                self.x0,
                self.y0,
                self.tw,
                self.th,
                self.alpha_row_a,
                self.alpha_row_b,
            );
        }
    }
}

struct DecodeJpegAlphaRows<'a, const STREAM: bool, const CONST_ALPHA: bool> {
    a_filt: &'a [u8],
    const_alpha: u8,
    jpeg_rows: &'a [Vec4u8],
    frame: FrameRows,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    alpha_row_a: &'a mut Vec<u8>,
    alpha_row_b: &'a mut Vec<u8>,
}

impl<const STREAM: bool, const CONST_ALPHA: bool> UnsafeWithRowKernel
    for DecodeJpegAlphaRows<'_, STREAM, CONST_ALPHA>
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        if STREAM && K::STREAM_ALIGN == 1 {
            // SAFETY: Caller upholds `decode_jpeg_alpha_rows_with` invariants.
            unsafe {
                decode_jpeg_alpha_rows_with::<K, false, CONST_ALPHA>(
                    kernel,
                    self.a_filt,
                    self.const_alpha,
                    self.jpeg_rows,
                    self.frame,
                    self.x0,
                    self.y0,
                    self.tw,
                    self.th,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        } else {
            // SAFETY: Caller upholds `decode_jpeg_alpha_rows_with` invariants.
            unsafe {
                decode_jpeg_alpha_rows_with::<K, STREAM, CONST_ALPHA>(
                    kernel,
                    self.a_filt,
                    self.const_alpha,
                    self.jpeg_rows,
                    self.frame,
                    self.x0,
                    self.y0,
                    self.tw,
                    self.th,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        }
    }
}

/// # Safety
/// `rect` shifted by `dst_origin` must already be validated in-bounds within
/// `frame` and disjoint from all other tiles being decoded concurrently.
#[inline(never)]
unsafe fn unfilter_jpeg_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    rect: TileRect,
    dst_origin: (usize, usize),
    allow_stream: bool,
    data: &[u8],
    alpha: &AlphaChannel,
    frame: &FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let x0 = rect.x as usize - dst_origin.0;
    let y0 = rect.y as usize - dst_origin.1;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    if data.is_empty() {
        bail!("empty JPEG payload");
    }
    if !HAS_ALPHA && !matches!(alpha, AlphaChannel::Omitted) {
        bail!("non-omitted AlphaChannel on Xrgb8888 JPEG tile");
    }
    let is_opaque = matches!(alpha, AlphaChannel::Omitted)
        || (HAS_ALPHA && matches!(alpha, AlphaChannel::Constant(0xFF)));
    if is_opaque {
        // Zero-copy strided decode directly into `frame` (owned `ClientTileCache`
        // slot or disjoint rect of shared `wl_shm` output) using `TJPF_BGRA`,
        // which unconditionally sets byte 3 to `0xFF` and issues its own `sfence`
        // after any internal streaming stores.
        // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint
        // within `frame`; `decompress_jpeg_into_raw` uses `*mut u8` (no spanning
        // `&mut [u8]`) and libjpeg-turbo strictly writes `[0..tw * 4]` per row.
        unsafe {
            let dst = frame.row_ptr(y0, x0).cast::<u8>();
            state
                .decompress_jpeg_into_raw(data, tw, th, dst, frame.stride_px * 4)
                .location(loc!())?;
        }
        return Ok(false);
    }

    if !allow_stream {
        // Cached `ClientTileCache` slot target with non-0xFF or varying alpha:
        // decode straight into the exclusively owned slot and merge alpha
        // in-place with SIMD, avoiding `state.jpeg_pixels` allocation/copy and
        // leaving the slot L2-hot for the subsequent `frame` streaming blit.
        // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and
        // exclusively owned inside `frame` (cache slot); `decompress_jpeg_into_raw`
        // initializes all `tw * th` pixels before in-place alpha merge reads them.
        unsafe {
            let dst = frame.row_ptr(y0, x0).cast::<u8>();
            state
                .decompress_jpeg_into_raw(data, tw, th, dst, frame.stride_px * 4)
                .location(loc!())?;
        }
        let (const_alpha, alpha_filt_slice) = prepare_alpha_decode::<HAS_ALPHA>(
            alpha,
            n_px,
            &mut state.alpha_filt,
            &mut state.decompressor,
        )
        .location(loc!())?;
        // SAFETY: `decompress_jpeg_into_raw` initialized all `tw * th` pixels
        // in `(x0, y0, tw, th)` inside exclusively owned `frame`.
        unsafe {
            if let Some(a) = const_alpha {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRowsInPlace::<true> {
                    a_filt: &[],
                    const_alpha: a,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            } else if HAS_ALPHA {
                let a_filt = alpha_filt_slice.unwrap();
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRowsInPlace::<false> {
                    a_filt,
                    const_alpha: 0,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            }
        }
        return Ok(false);
    }

    // Uncached direct `wl_shm` target with non-0xFF or varying alpha: decode
    // BGRX into worker scratch and merge alpha in a single SIMD pass using
    // non-temporal streaming stores (`vmovntdq`) when aligned, avoiding RFO
    // read-modify-write traffic against `wl_shm`.
    state
        .decompress_jpeg_to_scratch(data, tw, th)
        .location(loc!())?;
    let (const_alpha, alpha_filt_slice) = prepare_alpha_decode::<HAS_ALPHA>(
        alpha,
        n_px,
        &mut state.alpha_filt,
        &mut state.decompressor,
    )
    .location(loc!())?;
    let jpeg_rows: &[Vec4u8] = bytemuck::cast_slice(&state.jpeg_pixels[..n_px * 4]);
    let stream_align = tier.stream_align();
    let stream_rows = stream_align > 1
        && tw.is_multiple_of(16)
        // SAFETY: Caller guarantees `(x0, y0)` is in-bounds within `frame`.
        && (unsafe { frame.row_ptr(y0, x0) } as usize).is_multiple_of(stream_align)
        && (frame.stride_px * 4).is_multiple_of(stream_align);

    // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint
    // within `frame`, and `stream_rows` verified alignment of every row.
    unsafe {
        if let Some(a) = const_alpha {
            if stream_rows {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRows::<true, true> {
                    a_filt: &[],
                    const_alpha: a,
                    jpeg_rows,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            } else {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRows::<false, true> {
                    a_filt: &[],
                    const_alpha: a,
                    jpeg_rows,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            }
        } else if HAS_ALPHA {
            let a_filt = alpha_filt_slice.unwrap();
            if stream_rows {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRows::<true, false> {
                    a_filt,
                    const_alpha: 0,
                    jpeg_rows,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            } else {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRows::<false, false> {
                    a_filt,
                    const_alpha: 0,
                    jpeg_rows,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            }
        }
    }
    Ok(stream_rows)
}

/// # Safety
/// `(x0, y0, tw, th)` must be validated in-bounds within `frame` and disjoint
/// from all other tiles being decoded concurrently; when `STREAM` is `true`,
/// every row pointer `frame.row_ptr(y0 + ry, x0)` must be aligned to
/// `K::STREAM_ALIGN` and `tw.is_multiple_of(16)` must hold.
#[inline(always)]
pub(crate) unsafe fn unfilter_aos_zstd_rows_with<
    K: AosKernel,
    const STREAM: bool,
    const CONST_ALPHA: bool,
>(
    kernel: K,
    predictors: &[u8],
    filt_bgr: &[u8],
    alpha_filt: &[u8],
    const_alpha: u8,
    frame: FrameRows,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    dec_row_a: &mut [u8],
    dec_row_b: &mut [u8],
    alpha_row_a: &mut [u8],
    alpha_row_b: &mut [u8],
) {
    let row_b = tw * 3;
    let mut use_a = true;
    for ry in 0..th {
        let c = ry * row_b;
        let filt_row = &filt_bgr[c..c + row_b];
        let p_mode = predictor_at(predictors, ry);
        let next_needs_prev = ry + 1 < th && predictor_at(predictors, ry + 1) >= 2;

        let (cur_dec, prev_dec): (&mut [u8], &[u8]) = if use_a {
            (dec_row_a, if ry > 0 { dec_row_b } else { &[] })
        } else {
            (dec_row_b, dec_row_a)
        };

        // SAFETY: Caller guarantees `(x0, y0, tw, th)` is in-bounds and disjoint.
        let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };

        let alpha_row: &[u8] = if CONST_ALPHA {
            &[]
        } else {
            let (a_cur, a_prev): (&mut [u8], &[u8]) = if use_a {
                (alpha_row_a, if ry > 0 { alpha_row_b } else { &[] })
            } else {
                (alpha_row_b, alpha_row_a)
            };
            if ry == 0 {
                kernel.row_sub1_inverse(&alpha_filt[..tw], a_cur);
            } else {
                kernel.row_up_inverse(&alpha_filt[ry * tw..(ry + 1) * tw], a_prev, a_cur);
            }
            a_cur
        };

        // SAFETY: Caller verified `dst_row` alignment matches `K::STREAM_ALIGN`
        // when `STREAM` is `true`, and row 0 rejects `p_mode >= 2` so
        // `prev_dec.len() == row_b` whenever `p_mode >= 2`.
        if p_mode == 2 {
            unsafe {
                if next_needs_prev {
                    kernel.row_up_subgreen_bgr3_to_bgra::<STREAM, CONST_ALPHA, true>(
                        filt_row,
                        prev_dec,
                        cur_dec,
                        alpha_row,
                        const_alpha,
                        dst_row,
                    );
                } else {
                    kernel.row_up_subgreen_bgr3_to_bgra::<STREAM, CONST_ALPHA, false>(
                        filt_row,
                        prev_dec,
                        &mut [],
                        alpha_row,
                        const_alpha,
                        dst_row,
                    );
                }
            }
        } else {
            let decoded_bgr: &[u8] = match p_mode {
                0 => {
                    if next_needs_prev {
                        cur_dec.copy_from_slice(filt_row);
                    }
                    filt_row
                },
                1 => {
                    kernel.row_sub3_inverse(filt_row, cur_dec);
                    cur_dec
                },
                _ => {
                    kernel.row_subup3_inverse(filt_row, prev_dec, cur_dec);
                    cur_dec
                },
            };
            // SAFETY: Caller verified `dst_row` alignment matches `K::STREAM_ALIGN`
            // when `STREAM` is `true`.
            unsafe {
                kernel.subgreen_bgr3_to_bgra::<STREAM, CONST_ALPHA>(
                    decoded_bgr,
                    alpha_row,
                    const_alpha,
                    dst_row,
                );
            }
        }
        use_a = !use_a;
    }
}

struct UnfilterAosZstdRows<'a, const STREAM: bool, const CONST_ALPHA: bool> {
    predictors: &'a [u8],
    filt_bgr: &'a [u8],
    alpha_filt: &'a [u8],
    const_alpha: u8,
    frame: FrameRows,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    dec_row_a: &'a mut [u8],
    dec_row_b: &'a mut [u8],
    alpha_row_a: &'a mut [u8],
    alpha_row_b: &'a mut [u8],
}

impl<const STREAM: bool, const CONST_ALPHA: bool> UnsafeWithRowKernel
    for UnfilterAosZstdRows<'_, STREAM, CONST_ALPHA>
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        if STREAM && K::STREAM_ALIGN == 1 {
            // SAFETY: Caller upholds `unfilter_aos_zstd_rows_with` invariants.
            unsafe {
                unfilter_aos_zstd_rows_with::<K, false, CONST_ALPHA>(
                    kernel,
                    self.predictors,
                    self.filt_bgr,
                    self.alpha_filt,
                    self.const_alpha,
                    self.frame,
                    self.x0,
                    self.y0,
                    self.tw,
                    self.th,
                    self.dec_row_a,
                    self.dec_row_b,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        } else {
            // SAFETY: Caller upholds `unfilter_aos_zstd_rows_with` invariants.
            unsafe {
                unfilter_aos_zstd_rows_with::<K, STREAM, CONST_ALPHA>(
                    kernel,
                    self.predictors,
                    self.filt_bgr,
                    self.alpha_filt,
                    self.const_alpha,
                    self.frame,
                    self.x0,
                    self.y0,
                    self.tw,
                    self.th,
                    self.dec_row_a,
                    self.dec_row_b,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        }
    }
}

/// # Safety
/// `rect` shifted by `dst_origin` must already be validated in-bounds within
/// `frame` and disjoint from all other tiles being decoded concurrently.
#[inline(never)]
pub(crate) unsafe fn unfilter_aos_zstd_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    rect: TileRect,
    dst_origin: (usize, usize),
    allow_stream: bool,
    predictors: &[u8],
    color: &EncodedBytes,
    alpha: &AlphaChannel,
    frame: &FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let x0 = rect.x as usize - dst_origin.0;
    let y0 = rect.y as usize - dst_origin.1;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;

    let expected_pred_len = th.div_ceil(4);
    if predictors.len() != expected_pred_len {
        bail!(
            "predictors len {} != expected {expected_pred_len}",
            predictors.len()
        );
    }
    let rem_bits = th & 3;
    if rem_bits != 0 && (predictors[th >> 2] >> (rem_bits * 2)) != 0 {
        bail!("non-zero padding bits in row predictors");
    }
    if predictor_at(predictors, 0) >= 2 {
        bail!("invalid row-0 predictor {}", predictor_at(predictors, 0));
    }

    let row_b = tw * 3;
    let total_b = row_b * th;
    let filt_bgr =
        decode_encoded_bytes(color, total_b, &mut state.filt_bgr, &mut state.decompressor)
            .location(loc!())?;

    let (const_alpha, alpha_filt_slice) = prepare_alpha_decode::<HAS_ALPHA>(
        alpha,
        n_px,
        &mut state.alpha_filt,
        &mut state.decompressor,
    )
    .location(loc!())?;

    ensure_len(&mut state.dec_row_a, row_b);
    if th > 1 {
        ensure_len(&mut state.dec_row_b, row_b);
    }
    if alpha_filt_slice.is_some() {
        ensure_len(&mut state.alpha_row_a, tw);
        if th > 1 {
            ensure_len(&mut state.alpha_row_b, tw);
        }
    }

    let dec_row_a = &mut state.dec_row_a[..row_b];
    let dec_row_b = &mut state.dec_row_b[..if th > 1 { row_b } else { 0 }];

    let stream_align = tier.stream_align();
    let stream_rows = allow_stream
        && stream_align > 1
        && tw.is_multiple_of(16)
        // SAFETY: Caller guarantees `(x0, y0)` is in-bounds within `frame`.
        && (unsafe { frame.row_ptr(y0, x0) } as usize).is_multiple_of(stream_align)
        && (frame.stride_px * 4).is_multiple_of(stream_align);

    // SAFETY: Caller guarantees `rect` is in-bounds and disjoint within `frame`,
    // and `stream_rows` verified alignment of every row and `tw % 16 == 0`.
    unsafe {
        if let Some(a) = const_alpha {
            if stream_rows {
                tier.dispatch_unsafe_out_of_line(UnfilterAosZstdRows::<true, true> {
                    predictors,
                    filt_bgr,
                    alpha_filt: &[],
                    const_alpha: a,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    dec_row_a,
                    dec_row_b,
                    alpha_row_a: &mut [],
                    alpha_row_b: &mut [],
                });
            } else {
                tier.dispatch_unsafe_out_of_line(UnfilterAosZstdRows::<false, true> {
                    predictors,
                    filt_bgr,
                    alpha_filt: &[],
                    const_alpha: a,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    dec_row_a,
                    dec_row_b,
                    alpha_row_a: &mut [],
                    alpha_row_b: &mut [],
                });
            }
        } else if HAS_ALPHA {
            let a_filt = alpha_filt_slice.unwrap();
            let alpha_row_a = &mut state.alpha_row_a[..tw];
            let alpha_row_b = &mut state.alpha_row_b[..if th > 1 { tw } else { 0 }];
            if stream_rows {
                tier.dispatch_unsafe_out_of_line(UnfilterAosZstdRows::<true, false> {
                    predictors,
                    filt_bgr,
                    alpha_filt: a_filt,
                    const_alpha: 0,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    dec_row_a,
                    dec_row_b,
                    alpha_row_a,
                    alpha_row_b,
                });
            } else {
                tier.dispatch_unsafe_out_of_line(UnfilterAosZstdRows::<false, false> {
                    predictors,
                    filt_bgr,
                    alpha_filt: a_filt,
                    const_alpha: 0,
                    frame: *frame,
                    x0,
                    y0,
                    tw,
                    th,
                    dec_row_a,
                    dec_row_b,
                    alpha_row_a,
                    alpha_row_b,
                });
            }
        } else {
            unreachable!("prepare_alpha_decode::<false> always returns Some(0xFF)");
        }
    }

    Ok(stream_rows)
}

/// # Safety
/// `rect` shifted by `dst_origin` must already be validated in-bounds within
/// `frame` and disjoint from all other tiles being decoded concurrently.
#[inline(always)]
unsafe fn unfilter_leaf<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    rect: TileRect,
    dst_origin: (usize, usize),
    allow_stream: bool,
    payload: &LeafPayload,
    frame: FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let x0 = rect.x as usize - dst_origin.0;
    let y0 = rect.y as usize - dst_origin.1;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    debug_assert!(n_px > 0 && n_px <= TILE_PIXELS);

    match payload {
        LeafPayload::Solid(px) => {
            if !HAS_ALPHA && px[3] != 0xFF {
                bail!("translucent Solid tile on Xrgb8888 buffer");
            }
            let pixel = Vec4u8(px[0], px[1], px[2], px[3]);
            let mut streamed = false;
            for ry in 0..th {
                // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                if allow_stream
                    && K::STREAM_ALIGN > 1
                    && tw.is_multiple_of(16)
                    && (dst_row.as_mut_ptr() as usize).is_multiple_of(K::STREAM_ALIGN)
                {
                    // SAFETY: Verified `dst_row` alignment matches `K::STREAM_ALIGN`.
                    unsafe { kernel.splat_row::<true>(dst_row, pixel) };
                    streamed = true;
                } else {
                    // SAFETY: `STREAM = false` imposes no extra alignment requirement.
                    unsafe { kernel.splat_row::<false>(dst_row, pixel) };
                }
            }
            Ok(streamed)
        },
        LeafPayload::Palette {
            has_alpha: pal_alpha,
            palette,
            data,
        } => {
            if *pal_alpha && !HAS_ALPHA {
                bail!("translucent Palette tile on Xrgb8888 buffer");
            }
            let (n_colors, expected_len) =
                parse_palette_header(*pal_alpha, palette, n_px).location(loc!())?;
            let packed = decode_encoded_bytes(
                data,
                expected_len,
                &mut state.filt_bgr,
                &mut state.decompressor,
            )
            .location(loc!())?;
            // SAFETY: Caller guarantees `rect` shifted by `dst_origin` is
            // in-bounds and disjoint within `frame`, and `parse_palette_header`
            // validated `palette` and `n_colors`.
            unsafe {
                decode_palette_tile(
                    kernel,
                    *pal_alpha,
                    palette,
                    n_colors,
                    packed,
                    &frame,
                    x0,
                    y0,
                    tw,
                    th,
                    allow_stream,
                )
                .location(loc!())
            }
        },
        LeafPayload::AosZstd {
            predictors,
            color,
            alpha,
        } => {
            // SAFETY: Caller guarantees `rect` shifted by `dst_origin` is in-bounds and disjoint.
            unsafe {
                unfilter_aos_zstd_leaf::<HAS_ALPHA>(
                    tier,
                    rect,
                    dst_origin,
                    allow_stream,
                    predictors,
                    color,
                    alpha,
                    &frame,
                    state,
                )
            }
        },
        LeafPayload::Jpeg { data, alpha } => {
            // SAFETY: Caller guarantees `rect` shifted by `dst_origin` is in-bounds and disjoint.
            unsafe {
                unfilter_jpeg_leaf::<HAS_ALPHA>(
                    tier,
                    rect,
                    dst_origin,
                    allow_stream,
                    data,
                    alpha,
                    &frame,
                    state,
                )
            }
        },
    }
}

/// # Safety
/// `rect` shifted by `dst_origin` must already be validated in-bounds within
/// `frame` and disjoint from all other tiles being decoded concurrently.
#[inline(always)]
unsafe fn unfilter_tile<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    rect: TileRect,
    dst_origin: (usize, usize),
    allow_stream: bool,
    payload: &TilePayload,
    frame: FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let mut idx = 0usize;
    let mut streamed = false;
    loop {
        let (leaf_rect, leaf_payload) = match payload {
            TilePayload::Leaf(leaf) => {
                if idx > 0 {
                    break;
                }
                (rect, leaf)
            },
            TilePayload::Split(sub_tiles) => {
                if idx == 0 {
                    validate_split_rects(rect, sub_tiles).location(loc!())?;
                }
                let Some(sub) = sub_tiles.get(idx) else {
                    break;
                };
                (sub.rect, &sub.payload)
            },
            TilePayload::CacheHit(_) => {
                bail!("unexpected CacheHit inside unfilter_tile");
            },
        };
        // SAFETY: Caller guarantees `rect` shifted by `dst_origin` is in-bounds
        // and disjoint; for `Split`, `validate_split_rects` verified every
        // `sub.rect` is inside `rect` (so `sub.rect.x >= dst_origin.0` and
        // `sub.rect.y >= dst_origin.1`) and pairwise disjoint across siblings.
        streamed |= unsafe {
            unfilter_leaf::<K, HAS_ALPHA>(
                kernel,
                tier,
                leaf_rect,
                dst_origin,
                allow_stream,
                leaf_payload,
                frame,
                state,
            )
            .location(loc!())?
        };
        idx += 1;
    }
    Ok(streamed)
}

/// Copies `rect.w x rect.h` pixels from `src` (row stride `src_stride_px`)
/// into `frame` at `rect`, using non-temporal streaming stores on aligned rows
/// (`K::STREAM_ALIGN > 1 && tw % 16 == 0`). Returns `true` if any non-temporal
/// store was issued (caller must execute `kernel.fence_stream()`).
///
/// # Safety
/// Caller must guarantee `src` contains at least
/// `(rect.h - 1) * src_stride_px + rect.w` pixels and `rect` is in-bounds and
/// disjoint in `frame`.
#[inline(always)]
unsafe fn copy_pixels_to_frame_with<K: RowDiffKernel>(
    kernel: K,
    src: &[Vec4u8],
    src_stride_px: usize,
    rect: TileRect,
    frame: FrameRows,
) -> bool {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let can_stream_width = K::STREAM_ALIGN > 1 && tw.is_multiple_of(16);
    let mut streamed = false;
    for ry in 0..th {
        let src_start = ry * src_stride_px;
        let src_row = &src[src_start..src_start + tw];
        // SAFETY: Caller guarantees `rect` is in-bounds and disjoint in `frame`.
        let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
        if can_stream_width && (dst_row.as_mut_ptr() as usize).is_multiple_of(K::STREAM_ALIGN) {
            // SAFETY: Verified `dst_row` alignment matches `K::STREAM_ALIGN` and `tw % 16 == 0`.
            unsafe { kernel.copy_row_stream(src_row, dst_row) };
            streamed = true;
        } else {
            // SAFETY: `src_row` and `dst_row` have equal length `tw` and do not overlap.
            unsafe {
                ptr::copy_nonoverlapping(
                    src_row.as_ptr(),
                    dst_row.as_mut_ptr().cast::<Vec4u8>(),
                    tw,
                );
            }
        }
    }
    streamed
}

/// Worker loop for Step-2 parallel warm L1 `CacheHit` blits from immutable
/// [`SyncL1Slots`] entries into disjoint rects of `frame`, using non-temporal
/// streaming stores on aligned rows with a single fence per worker.
///
/// # Safety
/// Caller must have validated every entry in `hits`, ensured all referenced
/// `l1_idx` entries are occupied and read-only for the duration of the call,
/// and verified `tile_rects` are in-bounds and pairwise disjoint in `frame`.
#[inline(always)]
pub(crate) unsafe fn blit_hits_worker_with<K: RowDiffKernel>(
    kernel: K,
    l1_slots: &SyncL1Slots,
    hits: &[ValidatedCacheHit],
    tile_rects: &[TileRect],
    frame: FrameRows,
    next_hit: &AtomicUsize,
) {
    let n_hits = hits.len();
    let mut streamed_any = false;
    loop {
        let i = next_hit.fetch_add(1, Ordering::Relaxed);
        if i >= n_hits {
            break;
        }
        let hit = hits[i];
        // SAFETY: Caller guarantees `hit.l1_idx` is occupied and read-only.
        let (src, src_stride_px) = unsafe { l1_slots.hit_src(hit) };
        // SAFETY: `hit` was validated and `tile_rects` are in-bounds and pairwise disjoint.
        streamed_any |= unsafe {
            copy_pixels_to_frame_with(kernel, src, src_stride_px, tile_rects[hit.tile_idx], frame)
        };
    }
    if streamed_any {
        kernel.fence_stream();
    }
}

struct BlitHitsWorker<'a> {
    l1_slots: &'a SyncL1Slots,
    hits: &'a [ValidatedCacheHit],
    tile_rects: &'a [TileRect],
    frame: FrameRows,
    next_hit: &'a AtomicUsize,
}

impl UnsafeWithRowKernel for BlitHitsWorker<'_> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller upholds `blit_hits_worker_with` invariants.
        unsafe {
            blit_hits_worker_with(
                kernel,
                self.l1_slots,
                self.hits,
                self.tile_rects,
                self.frame,
                self.next_hit,
            );
        }
    }
}

/// Shared Step-2 state for mixed parallel warm-L1 blits, L2->L1 promotions,
/// and direct L2 decodes.
pub(crate) struct Step2HitCtx<'a> {
    pub(crate) l1_slots: SyncL1Slots,
    pub(crate) l2_slots: &'a [L2Slot],
    pub(crate) frame_puts: &'a [Option<FramePut>],
    pub(crate) l1_ready_hits: &'a [ValidatedCacheHit],
    pub(crate) l1_promote_jobs: &'a [L1PromoteJob],
    pub(crate) direct_l2_hits: &'a [DirectL2Hit],
}

/// Decodes a single Step-2 `DirectL2Hit` directly into `frame`, avoiding any
/// L1 allocation (`L1 == 0`, L1 pinned full, or intra-frame `PendingPut` hit).
///
/// # Safety
/// `dst_rect` must be validated in-bounds and disjoint in `frame`, and
/// `direct` must have been validated against `payload`.
#[inline(always)]
unsafe fn decode_direct_l2_hit<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    direct: DirectL2Hit,
    payload: &TilePayload,
    dst_rect: TileRect,
    frame: FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    // SAFETY: `dst_rect` is validated in-bounds in `frame`.
    let sub_frame = FrameRows {
        base: unsafe { frame.row_ptr(dst_rect.y as usize, dst_rect.x as usize) },
        stride_px: frame.stride_px,
    };
    if direct.region == CacheHitRegion::Full {
        let local_rect = TileRect {
            x: 0,
            y: 0,
            w: dst_rect.w,
            h: dst_rect.h,
        };
        // SAFETY: `local_rect` within `sub_frame` aliases strictly `dst_rect` in `frame`.
        return unsafe {
            unfilter_tile::<K, HAS_ALPHA>(
                kernel,
                tier,
                local_rect,
                (0, 0),
                true,
                payload,
                sub_frame,
                state,
            )
        };
    }

    // Quadrant hit fast paths when bypassing L1:
    // 1. Solid leaf -> splat directly into `dst_rect`.
    if let TilePayload::Leaf(LeafPayload::Solid(px)) = payload {
        // SAFETY: `dst_rect` is in-bounds and disjoint in `frame`.
        return unsafe {
            unfilter_leaf::<K, HAS_ALPHA>(
                kernel,
                tier,
                dst_rect,
                (0, 0),
                true,
                &LeafPayload::Solid(*px),
                frame,
                state,
            )
        };
    }
    // 2. Normalized `Split` with an exact matching quadrant sub-tile -> decode
    //    only that quadrant directly into `sub_frame`.
    if let TilePayload::Split(subs) = payload {
        let q_rect = TileRect {
            x: direct.src_x as u32,
            y: direct.src_y as u32,
            w: dst_rect.w,
            h: dst_rect.h,
        };
        if let Some(sub) = subs.iter().find(|s| s.rect == q_rect) {
            // SAFETY: Shifting `sub.rect` by `(sub.rect.x, sub.rect.y)` maps
            // strictly to `(0, 0)..(dst_rect.w, dst_rect.h)` in `sub_frame`.
            return unsafe {
                unfilter_leaf::<K, HAS_ALPHA>(
                    kernel,
                    tier,
                    sub.rect,
                    (sub.rect.x as usize, sub.rect.y as usize),
                    true,
                    &sub.payload,
                    sub_frame,
                    state,
                )
            };
        }
    }

    // General quadrant hit fallback: decode full parent into worker scratch
    // (moved out of `state` so `&mut *state` never aliases `scratch_frame`),
    // then stream the requested quadrant into `frame`.
    let slot_rect = TileRect {
        x: 0,
        y: 0,
        w: direct.slot_w,
        h: direct.slot_h,
    };
    let slot_px = direct.slot_w as usize * direct.slot_h as usize;
    let mut scratch = std::mem::take(&mut state.quad_scratch_pixels);
    scratch.clear();
    if scratch.capacity() < slot_px {
        scratch.reserve_exact(slot_px);
    }
    let scratch_frame = FrameRows {
        base: scratch.as_mut_ptr().cast(),
        stride_px: direct.slot_w as usize,
    };
    // SAFETY: `scratch` owns `>= slot_px` writable pixels and is disjoint from `state`.
    let decode_res = unsafe {
        unfilter_tile::<K, HAS_ALPHA>(
            kernel,
            tier,
            slot_rect,
            (0, 0),
            false,
            payload,
            scratch_frame,
            state,
        )
    };
    let out = match decode_res {
        Ok(_) => {
            // SAFETY: `unfilter_tile` succeeded and initialized all `slot_px` pixels.
            unsafe { scratch.set_len(slot_px) };
            let start = direct.src_y * direct.slot_w as usize + direct.src_x;
            // SAFETY: `direct` was validated and `dst_rect` is in-bounds and disjoint.
            let streamed = unsafe {
                copy_pixels_to_frame_with(
                    kernel,
                    &scratch[start..],
                    direct.slot_w as usize,
                    dst_rect,
                    frame,
                )
            };
            scratch.clear();
            Ok(streamed)
        },
        Err(err) => {
            scratch.clear();
            Err(err)
        },
    };
    state.quad_scratch_pixels = scratch;
    out
}

/// Parallel Step-2 worker handling mixed L2->L1 promotions, direct L2 decodes,
/// and warm-L1 blits in a single work-stealing pass with one trailing fence.
///
/// Schedules heavier decode work (`l1_promote_jobs`, then `direct_l2_hits`)
/// ahead of short `l1_ready_hits` blits so direct decodes overlap with L1 blits
/// instead of sitting on the parallel tail.
///
/// # Safety
/// Caller must guarantee `ctx.l1_ready_hits` and `ctx.l1_promote_jobs` target
/// pairwise-disjoint `l1_idx` entries, all hits are validated against
/// `tile_rects` and `ctx.l2_slots`/`ctx.frame_puts`, and `tile_rects` are
/// in-bounds and pairwise disjoint in `frame`.
#[inline(always)]
pub(crate) unsafe fn resolve_hits_worker_with<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    ctx: &Step2HitCtx<'_>,
    tile_rects: &[TileRect],
    frame: FrameRows,
    next_job: &AtomicUsize,
    first_err: &Mutex<Option<anyhow::Error>>,
    state: &mut DecompressorWorkerState,
) {
    let n_promote = ctx.l1_promote_jobs.len();
    let n_direct = ctx.direct_l2_hits.len();
    let n_jobs = n_promote + n_direct + ctx.l1_ready_hits.len();
    let mut streamed_any = false;

    loop {
        let i = next_job.fetch_add(1, Ordering::Relaxed);
        if i >= n_jobs {
            break;
        }
        if i < n_promote {
            let job = ctx.l1_promote_jobs[i];
            let L2Slot::Occupied(entry) = &ctx.l2_slots[job.l2_slot as usize] else {
                unreachable!("validated Occupied L2 slot in L1PromoteJob");
            };
            let slot_rect = TileRect {
                x: 0,
                y: 0,
                w: job.slot_w,
                h: job.slot_h,
            };
            // SAFETY: `job.l1_idx` is exclusively owned by this promote job.
            let l1_frame = unsafe {
                ClientTileCache::prepare_l1_target_uninit(
                    &ctx.l1_slots,
                    state.worker_idx,
                    job.l1_idx,
                    slot_rect,
                )
            };
            // SAFETY: `l1_frame` has capacity `slot_w * slot_h` and is exclusively owned.
            let res = unsafe {
                unfilter_tile::<K, HAS_ALPHA>(
                    kernel,
                    tier,
                    slot_rect,
                    (0, 0),
                    false,
                    &entry.payload,
                    l1_frame,
                    state,
                )
            };
            match res {
                Ok(_) => {
                    // SAFETY: `unfilter_tile` succeeded, initializing all pixels.
                    let pixels = unsafe {
                        ClientTileCache::commit_l1_slot(&ctx.l1_slots, job.l1_idx, slot_rect)
                    };
                    let start = job.src_y * job.slot_w as usize + job.src_x;
                    // SAFETY: `job` was validated and `tile_rects` are disjoint.
                    streamed_any |= unsafe {
                        copy_pixels_to_frame_with(
                            kernel,
                            &pixels[start..],
                            job.slot_w as usize,
                            tile_rects[job.tile_idx],
                            frame,
                        )
                    };
                },
                Err(err) => {
                    // SAFETY: `job.l1_idx` is exclusively owned by this promote job.
                    unsafe { ClientTileCache::invalidate_l1_slot(&ctx.l1_slots, job.l1_idx) };
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    break;
                },
            }
        } else if i < n_promote + n_direct {
            let direct = ctx.direct_l2_hits[i - n_promote];
            let payload = match direct.source {
                L2HitSource::Occupied(slot_id) => match &ctx.l2_slots[slot_id as usize] {
                    L2Slot::Occupied(entry) => &entry.payload,
                    _ => unreachable!("validated Occupied L2 slot in DirectL2Hit"),
                },
                L2HitSource::PendingPut(put_idx) => {
                    &ctx.frame_puts[put_idx]
                        .as_ref()
                        .expect("validated PendingPut in DirectL2Hit")
                        .payload
                },
            };
            // SAFETY: `direct` is validated and `tile_rects[direct.tile_idx]` is disjoint.
            match unsafe {
                decode_direct_l2_hit::<K, HAS_ALPHA>(
                    kernel,
                    tier,
                    direct,
                    payload,
                    tile_rects[direct.tile_idx],
                    frame,
                    state,
                )
            } {
                Ok(used_stream) => streamed_any |= used_stream,
                Err(err) => {
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    break;
                },
            }
        } else {
            let hit = ctx.l1_ready_hits[i - n_promote - n_direct];
            // SAFETY: `hit.l1_idx` is occupied and strictly read-only in Step 2.
            let (src, src_stride_px) = unsafe { ctx.l1_slots.hit_src(hit) };
            // SAFETY: `hit` is validated and `tile_rects` are disjoint.
            streamed_any |= unsafe {
                copy_pixels_to_frame_with(
                    kernel,
                    src,
                    src_stride_px,
                    tile_rects[hit.tile_idx],
                    frame,
                )
            };
        }
    }
    if streamed_any {
        kernel.fence_stream();
    }
}

struct ResolveHitsWorker<'a, const HAS_ALPHA: bool> {
    tier: arch::Tier,
    ctx: &'a Step2HitCtx<'a>,
    tile_rects: &'a [TileRect],
    frame: FrameRows,
    next_job: &'a AtomicUsize,
    first_err: &'a Mutex<Option<anyhow::Error>>,
    state: &'a mut DecompressorWorkerState,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for ResolveHitsWorker<'_, HAS_ALPHA> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller upholds `resolve_hits_worker_with` invariants.
        unsafe {
            resolve_hits_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.tier,
                self.ctx,
                self.tile_rects,
                self.frame,
                self.next_job,
                self.first_err,
                self.state,
            );
        }
    }
}

/// Disjoint per-tile `FramePut` table populated lock-free during Step 1.
pub(crate) struct SyncFramePuts {
    slots: Vec<UnsafeCell<Option<FramePut>>>,
}

// SAFETY: Each `tile_idx` in `0..slots.len()` is claimed at most once via
// `claimed[tile_idx].swap(true, AcqRel)` before any worker writes `slots[tile_idx]`.
unsafe impl Sync for SyncFramePuts {}

impl SyncFramePuts {
    fn new(len: usize) -> Self {
        Self {
            slots: (0..len).map(|_| UnsafeCell::new(None)).collect(),
        }
    }

    /// # Safety
    /// Caller must hold exclusive ownership of `tile_idx < self.slots.len()`.
    #[inline]
    unsafe fn write(&self, tile_idx: usize, fp: FramePut) {
        // SAFETY: Caller upholds exclusive ownership of `tile_idx`.
        unsafe { *self.slots[tile_idx].get() = Some(fp) };
    }

    fn into_vec(self) -> Vec<Option<FramePut>> {
        self.slots.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

/// Shared Step-1 state for lock-free `CachePut` capture and `CacheHit`
/// recording (never touches `ClientTileCache` until Step 1 joins).
pub(crate) struct DecodeCacheCtx {
    slot_id_limit: usize,
    max_frame_puts: usize,
    puts_only: bool,
    put_count: AtomicUsize,
    frame_puts: SyncFramePuts,
    hit_refs: Vec<AtomicU32>,
    hit_count: AtomicUsize,
}

/// # Safety
/// Caller must have validated `tile_rects` in-bounds within `frame` (unless
/// `cache_ctx.puts_only` is `true`) and pairwise disjoint.
#[inline(always)]
unsafe fn decode_one_tile<'a, K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    item: Result<Cow<'a, CompressedTile>>,
    tile_rects: &[TileRect],
    frame: FrameRows,
    claimed: &[AtomicBool],
    cache_ctx: Option<&DecodeCacheCtx>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tile = item?;
    let idx = tile.tile_idx as usize;
    let Some(slot) = claimed.get(idx) else {
        bail!("tile_idx {idx} out of range (n_tiles={})", tile_rects.len());
    };
    if slot.swap(true, Ordering::AcqRel) {
        bail!("duplicate tile_idx {idx}");
    }
    let rect = tile_rects[idx];

    match &tile.payload {
        TilePayload::CacheHit(hit_ref) => {
            if tile.cache_put.is_some() {
                bail!("CacheHit tile {idx} cannot also set cache_put");
            }
            let Some(ctx) = cache_ctx else {
                bail!("received CacheHit tile {idx} without active ClientTileCache");
            };
            if ctx.slot_id_limit == 0 {
                bail!("received CacheHit tile {idx} while tile cache is disabled");
            }
            hit_ref.validate_for_rect(rect).location(loc!())?;
            if hit_ref.slot_id as usize >= ctx.slot_id_limit {
                bail!(
                    "CacheHit slot_id {} out of range (limit {})",
                    hit_ref.slot_id,
                    ctx.slot_id_limit
                );
            }
            // Record hits in both normal and `puts_only` modes so S3-FIFO
            // frequency counters stay in strict lockstep with `wprsd`.
            let raw = hit_ref.to_u24().location(loc!())?;
            ctx.hit_refs[idx].store(raw + 1, Ordering::Relaxed);
            ctx.hit_count.fetch_add(1, Ordering::Relaxed);
            Ok(false)
        },
        TilePayload::Leaf(_) | TilePayload::Split(_) => {
            if let Some(put) = tile.cache_put {
                let Some(ctx) = cache_ctx else {
                    bail!("received cache_put tile {idx} without active ClientTileCache");
                };
                if ctx.slot_id_limit == 0 {
                    bail!("received cache_put tile {idx} while tile cache is disabled");
                }
                if put.slot_id as usize >= ctx.slot_id_limit {
                    bail!(
                        "cache_put slot_id {} out of range (limit {})",
                        put.slot_id,
                        ctx.slot_id_limit
                    );
                }
                let count = ctx.put_count.fetch_add(1, Ordering::Relaxed) + 1;
                if count > ctx.max_frame_puts {
                    bail!(
                        "frame cache_put count {count} exceeds max_frame_puts ({})",
                        ctx.max_frame_puts
                    );
                }

                let streamed = if ctx.puts_only {
                    tile.payload
                        .validate_put(rect, HAS_ALPHA)
                        .location(loc!())?;
                    false
                } else {
                    // Decode cold `CachePut` directly into `wl_shm` with
                    // non-temporal stores (zero L1 raw allocation or re-read).
                    // SAFETY: Caller validated `tile_rects` in-bounds and
                    // pairwise disjoint, and `claimed[idx]` grants exclusive
                    // ownership of `rect`.
                    unsafe {
                        unfilter_tile::<K, HAS_ALPHA>(
                            kernel,
                            tier,
                            rect,
                            (0, 0),
                            true,
                            &tile.payload,
                            frame,
                            state,
                        )
                        .location(loc!())?
                    }
                };

                let mut owned_payload = tile.into_owned().payload;
                owned_payload.normalize_origin(rect.x, rect.y);
                owned_payload.shrink_excess_capacity();
                // SAFETY: `claimed[idx]` grants exclusive ownership of `idx`.
                unsafe {
                    ctx.frame_puts.write(
                        idx,
                        FramePut {
                            put,
                            rect,
                            payload: owned_payload,
                        },
                    );
                }
                return Ok(streamed);
            }

            if cache_ctx.is_some_and(|ctx| ctx.puts_only) {
                return Ok(false);
            }
            // SAFETY: Caller validated `tile_rects` in-bounds and pairwise disjoint, and
            // `claimed[idx]` guarantees exclusive ownership of `rect` for this worker.
            unsafe {
                unfilter_tile::<K, HAS_ALPHA>(
                    kernel,
                    tier,
                    rect,
                    (0, 0),
                    true,
                    &tile.payload,
                    frame,
                    state,
                )
            }
        },
    }
}

/// # Safety
/// Caller must have validated `tile_rects` in-bounds within `frame` (unless
/// `cache_ctx.puts_only` is `true`) and pairwise disjoint.
#[inline(always)]
pub(crate) unsafe fn unfilter_tiles_worker_with<'a, K: RowKernel, const HAS_ALPHA: bool, F>(
    kernel: K,
    tier: arch::Tier,
    tile_rects: &[TileRect],
    frame: FrameRows,
    claimed: &[AtomicBool],
    completed: &AtomicUsize,
    first_err: &Mutex<Option<anyhow::Error>>,
    cache_ctx: Option<&DecodeCacheCtx>,
    next_tile: &F,
    state: &mut DecompressorWorkerState,
) where
    F: Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
{
    let mut streamed_any = false;
    while let Some(item) = next_tile() {
        // SAFETY: Caller validated `tile_rects` in-bounds and pairwise disjoint.
        let res = unsafe {
            decode_one_tile::<K, HAS_ALPHA>(
                kernel, tier, item, tile_rects, frame, claimed, cache_ctx, state,
            )
        };
        match res {
            Ok(used_stream) => {
                streamed_any |= used_stream;
                completed.fetch_add(1, Ordering::Relaxed);
            },
            Err(err) => {
                let mut guard = first_err.lock().unwrap();
                if guard.is_none() {
                    *guard = Some(err);
                }
                break;
            },
        }
    }
    if streamed_any {
        kernel.fence_stream();
    }
}

struct UnfilterTilesWorker<'a, 'b, const HAS_ALPHA: bool, F> {
    tier: arch::Tier,
    tile_rects: &'b [TileRect],
    frame: FrameRows,
    claimed: &'b [AtomicBool],
    completed: &'b AtomicUsize,
    first_err: &'b Mutex<Option<anyhow::Error>>,
    cache_ctx: Option<&'b DecodeCacheCtx>,
    next_tile: &'b F,
    state: &'b mut DecompressorWorkerState,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a, const HAS_ALPHA: bool, F> UnsafeWithRowKernel for UnfilterTilesWorker<'a, '_, HAS_ALPHA, F>
where
    F: Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller upholds `unfilter_tiles_worker_with` invariants.
        unsafe {
            unfilter_tiles_worker_with::<K, HAS_ALPHA, F>(
                kernel,
                self.tier,
                self.tile_rects,
                self.frame,
                self.claimed,
                self.completed,
                self.first_err,
                self.cache_ctx,
                self.next_tile,
                self.state,
            );
        }
    }
}

/// Validates that every rect in `tile_rects` is non-empty, within
/// [`TILE_PIXELS`], strictly inside `[0, width) x [0, height)`, and pairwise
/// disjoint in `O(N log N)` time via a horizontal scanline sweep. Returns the
/// total number of pixels covered.
pub(crate) fn validate_tile_rects(tile_rects: &[TileRect], width: u32, height: u32) -> Result<u64> {
    let mut total_pixels = 0u64;
    for &rect in tile_rects {
        let px = rect.validate_in_bounds(width, height).location(loc!())?;
        total_pixels += px as u64;
    }
    if tile_rects.len() <= 1 {
        return Ok(total_pixels);
    }

    let mut sorted = tile_rects.to_vec();
    sorted.sort_unstable_by_key(|r| (r.y, r.x));

    // Invariant: `active_x` maps `x0 -> x1` for every earlier rect with
    // `y1 > cur.y`. Because all active rects overlap at `y = cur.y` and have
    // already been proven pairwise disjoint, their `[x0, x1)` intervals are
    // strictly disjoint and uniquely keyed by `x0`.
    let mut active_x: BTreeMap<u32, u32> = BTreeMap::new();
    let mut expire: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(sorted.len());

    for rect in sorted {
        let rx0 = rect.x;
        let rx1 = rect.x + rect.w;
        let ry1 = rect.y + rect.h;

        while let Some(&Reverse((y1, x0))) = expire.peek()
            && y1 <= rect.y
        {
            expire.pop();
            active_x.remove(&x0);
        }

        if let Some((&prev_x0, &prev_x1)) = active_x.range(..=rx0).next_back()
            && prev_x1 > rx0
        {
            bail!(
                "overlapping TileRect {rect:?} conflicts with active x-interval [{prev_x0}, {prev_x1})"
            );
        }
        if let Some((&next_x0, &next_x1)) = active_x.range(rx0..rx1).next() {
            bail!(
                "overlapping TileRect {rect:?} conflicts with active x-interval [{next_x0}, {next_x1})"
            );
        }

        active_x.insert(rx0, rx1);
        expire.push(Reverse((ry1, rx0)));
    }

    Ok(total_pixels)
}

/// Returns a 64-byte-aligned row stride (in bytes) for `width_px` 4-byte
/// pixels so odd window widths (e.g., `1366`/`1921`/`3839` px) satisfy
/// non-temporal `vmovntdq` row alignment on `wprsc` `wl_shm` canvases.
///
/// Widths whose packed row width is already a multiple of 64 bytes (such as
/// `1024`, `1920`, `2048`, `2560`, `3072`, `3840`, and `4096` px) return their
/// exact packed stride unchanged.
#[inline]
pub fn padded_stride_bytes(width_px: usize) -> Option<usize> {
    width_px.checked_mul(4)?.checked_next_multiple_of(64)
}

/// Returns the local `wl_shm` row stride (bytes) for a validated
/// [`BufferMetadata`], preferring [`padded_stride_bytes`] whenever
/// `height * padded_stride` fits within the signed 32-bit `wl_shm` buffer limit
/// (`i32::MAX - 63`), and falling back to `metadata.stride` otherwise.
#[inline]
pub fn padded_shm_stride(metadata: BufferMetadata) -> i32 {
    const MAX_SHM_BUFFER_BYTES: usize = (i32::MAX - 63) as usize;
    if metadata.width <= 0 || metadata.height <= 0 {
        return metadata.stride;
    }
    let width = metadata.width as usize;
    let height = metadata.height as usize;
    if let Some(padded) = padded_stride_bytes(width)
        && let Ok(padded_i32) = i32::try_from(padded)
        && let Some(bytes) = height.checked_mul(padded)
        && bytes <= MAX_SHM_BUFFER_BYTES
    {
        padded_i32
    } else {
        metadata.stride
    }
}

/// Executes Step-2 parallel `CacheHit` resolution (fast warm-L1 blit path,
/// mixed L2->L1 promote + direct L2 decode path, and any deferred same-slot
/// hits) with `PendingPut` markers already installed in `cache`.
///
/// # Safety
/// Caller must have validated `tile_rects` in-bounds and pairwise disjoint in
/// `frame`.
#[allow(clippy::too_many_arguments)]
unsafe fn run_step2_hits(
    tier: arch::Tier,
    decompressor: &mut ShardingDecompressor,
    cache: &mut ClientTileCache,
    hit_refs: &[AtomicU32],
    tile_rects: &[TileRect],
    frame_puts: &[Option<FramePut>],
    frame: FrameRows,
    has_alpha: bool,
    hit_count: usize,
) -> Result<()> {
    let _blit_span = debug_span!("tile_cache_hit_blit", hits = hit_count).entered();
    let plan = cache
        .prepare_step2_hits(hit_refs, tile_rects, frame_puts, has_alpha)
        .location(loc!())?;

    if plan.l1_promote_jobs.is_empty() && plan.direct_l2_hits.is_empty() {
        let (sync_l1, _) = cache.step2_views();
        let n_hits = plan.l1_ready_hits.len();
        let next_hit = AtomicUsize::new(0);
        decompressor.pool.execute(n_hits, |_| {
            // SAFETY: Every `l1_ready_hits` entry was validated, is read-only,
            // and targets pairwise-disjoint `tile_rects`.
            unsafe {
                tier.dispatch_unsafe_out_of_line(BlitHitsWorker {
                    l1_slots: &sync_l1,
                    hits: &plan.l1_ready_hits,
                    tile_rects,
                    frame,
                    next_hit: &next_hit,
                });
            }
        });
        return Ok(());
    }

    let step2_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    {
        let (sync_l1, l2_slots) = cache.step2_views();
        let ctx = Step2HitCtx {
            l1_slots: sync_l1,
            l2_slots,
            frame_puts,
            l1_ready_hits: &plan.l1_ready_hits,
            l1_promote_jobs: &plan.l1_promote_jobs,
            direct_l2_hits: &plan.direct_l2_hits,
        };
        let n_jobs =
            plan.l1_ready_hits.len() + plan.l1_promote_jobs.len() + plan.direct_l2_hits.len();
        let next_job = AtomicUsize::new(0);
        decompressor.pool.execute(n_jobs, |state| {
            // SAFETY: `prepare_step2_hits` guaranteed disjoint L1 read/promote
            // sets, validated all hits, and `tile_rects` are pairwise disjoint.
            unsafe {
                if has_alpha {
                    tier.dispatch_unsafe_out_of_line(ResolveHitsWorker::<true> {
                        tier,
                        ctx: &ctx,
                        tile_rects,
                        frame,
                        next_job: &next_job,
                        first_err: &step2_err,
                        state,
                    });
                } else {
                    tier.dispatch_unsafe_out_of_line(ResolveHitsWorker::<false> {
                        tier,
                        ctx: &ctx,
                        tile_rects,
                        frame,
                        next_job: &next_job,
                        first_err: &step2_err,
                        state,
                    });
                }
            }
        });
    }
    cache.finalize_step2_promotions(&plan.l1_promote_jobs);
    if let Some(err) = step2_err.into_inner().unwrap() {
        return Err(err);
    }

    if !plan.deferred_same_slot_hits.is_empty() {
        let (sync_l1, _) = cache.step2_views();
        let n_def = plan.deferred_same_slot_hits.len();
        let next_def = AtomicUsize::new(0);
        decompressor.pool.execute(n_def, |_| {
            // SAFETY: All promoted L1 slots are now finalized and read-only,
            // and `tile_rects` are pairwise disjoint.
            unsafe {
                tier.dispatch_unsafe_out_of_line(BlitHitsWorker {
                    l1_slots: &sync_l1,
                    hits: &plan.deferred_same_slot_hits,
                    tile_rects,
                    frame,
                    next_hit: &next_def,
                });
            }
        });
    }
    Ok(())
}

/// Decodes a validated set of pairwise-disjoint `tile_rects` in parallel using
/// `tier`. When `output_buf` is `None`, runs in puts-only lockstep mode
/// applying cache resets, `CacheHit` frequency bumps, and `CachePut` L2
/// admissions into `tile_cache` without touching any surface buffer.
///
/// # Safety
/// Caller must have validated `metadata` and verified every rect in `tile_rects`
/// via [`validate_tile_rects`].
pub(crate) unsafe fn unfilter_tiles_parallel_with_tier<'a>(
    tier: arch::Tier,
    decompressor: &mut ShardingDecompressor,
    metadata: BufferMetadata,
    output_stride: usize,
    reset_tile_cache: Option<TileCacheConfig>,
    tile_rects: &[TileRect],
    output_buf: Option<&mut [u8]>,
    mut tile_cache: Option<&mut ClientTileCache>,
    next_tile: impl Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
) -> Result<()> {
    let puts_only = output_buf.is_none();
    if puts_only && tile_cache.is_none() {
        bail!("puts-only decode requires ClientTileCache");
    }
    if let Some(cache) = tile_cache.as_deref_mut() {
        cache.apply_header_ops(reset_tile_cache).location(loc!())?;
    } else if reset_tile_cache.is_some() {
        bail!("received tile cache header ops without active ClientTileCache");
    }

    let frame = match output_buf {
        Some(buf) => {
            let min_stride = (metadata.width as usize)
                .checked_mul(4)
                .context(loc!(), "output row width overflow")?;
            if !output_stride.is_multiple_of(4) || output_stride < min_stride {
                bail!(
                    "invalid output_stride {output_stride} for width {}",
                    metadata.width
                );
            }
            let output_byte_len = (metadata.height as usize)
                .checked_mul(output_stride)
                .context(loc!(), "output buffer size overflow")?;
            if buf.len() < output_byte_len {
                bail!("output_buf len {} < {output_byte_len}", buf.len());
            }
            let stride_px = output_stride / 4;
            let aos: &mut [Vec4u8] = bytemuck::cast_slice_mut(&mut buf[..output_byte_len]);
            FrameRows {
                base: aos.as_mut_ptr().cast(),
                stride_px,
            }
        },
        None => FrameRows {
            base: ptr::NonNull::dangling().as_ptr(),
            stride_px: 0,
        },
    };

    let n_tiles = tile_rects.len();
    if n_tiles == 0 {
        return Ok(());
    }

    let has_alpha = metadata.format == BufferFormat::Argb8888;
    // Every `tile_rects` entry was validated in-bounds and pairwise disjoint
    // upfront; an atomic slot per index rejects duplicate or out-of-range
    // `tile_idx` without mutex contention before any worker writes `frame`.
    let claimed: Vec<AtomicBool> = (0..n_tiles).map(|_| AtomicBool::new(false)).collect();
    let completed = AtomicUsize::new(0);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

    // Step 1: decode non-hit tiles directly into `wl_shm` (zero L1 touch) and
    // capture owned `CachePut` payloads + `CacheHit` references lock-free.
    let step1_cache = {
        let cache_ctx = tile_cache.as_deref().map(|cache| {
            let active = cache.active_l2();
            DecodeCacheCtx {
                slot_id_limit: active.slot_id_limit(),
                max_frame_puts: active.max_frame_puts(),
                puts_only,
                put_count: AtomicUsize::new(0),
                frame_puts: if active.is_enabled() {
                    SyncFramePuts::new(n_tiles)
                } else {
                    SyncFramePuts::new(0)
                },
                hit_refs: if active.is_enabled() {
                    (0..n_tiles).map(|_| AtomicU32::new(0)).collect()
                } else {
                    Vec::new()
                },
                hit_count: AtomicUsize::new(0),
            }
        });

        decompressor.pool.execute(n_tiles, |state| {
            // SAFETY: Caller validated `tile_rects` in-bounds and pairwise disjoint.
            unsafe {
                if has_alpha {
                    tier.dispatch_unsafe_out_of_line(UnfilterTilesWorker::<true, _> {
                        tier,
                        tile_rects,
                        frame,
                        claimed: &claimed,
                        completed: &completed,
                        first_err: &first_err,
                        cache_ctx: cache_ctx.as_ref(),
                        next_tile: &next_tile,
                        state,
                        _marker: std::marker::PhantomData,
                    });
                } else {
                    tier.dispatch_unsafe_out_of_line(UnfilterTilesWorker::<false, _> {
                        tier,
                        tile_rects,
                        frame,
                        claimed: &claimed,
                        completed: &completed,
                        first_err: &first_err,
                        cache_ctx: cache_ctx.as_ref(),
                        next_tile: &next_tile,
                        state,
                        _marker: std::marker::PhantomData,
                    });
                }
            }
        });

        cache_ctx.map(|ctx| {
            (
                ctx.hit_refs,
                ctx.hit_count.into_inner(),
                ctx.frame_puts.into_vec(),
                ctx.put_count.into_inner(),
            )
        })
    };

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    let done = completed.load(Ordering::Relaxed);
    if done != n_tiles {
        bail!("received {done} tiles, expected {n_tiles}");
    }

    // Step 2 (parallel `CacheHit` resolution & L2->L1 promotion) + Step 3
    // (deterministic S3-FIFO lockstep commit).
    if let Some((hit_refs, hit_count, frame_puts, put_count)) = step1_cache
        && let Some(cache) = tile_cache
        && cache.active_l2().is_enabled()
        && (hit_count > 0 || put_count > 0)
    {
        if hit_count > 0 {
            let pending_slots = if put_count > 0 {
                cache.install_pending_puts(&frame_puts).location(loc!())?
            } else {
                Vec::new()
            };

            let step2_res = if puts_only {
                cache.validate_puts_only_hits(&hit_refs).location(loc!())
            } else {
                // SAFETY: Caller validated `tile_rects` in-bounds and pairwise disjoint.
                unsafe {
                    run_step2_hits(
                        tier,
                        decompressor,
                        cache,
                        &hit_refs,
                        tile_rects,
                        &frame_puts,
                        frame,
                        has_alpha,
                        hit_count,
                    )
                }
            };

            if !pending_slots.is_empty() {
                cache.clear_pending_puts(&pending_slots);
            }
            step2_res?;
        }

        let commit_hits: &[AtomicU32] = if hit_count > 0 { &hit_refs } else { &[] };
        let commit_puts = if put_count > 0 {
            frame_puts
        } else {
            Vec::new()
        };
        cache
            .commit_frame_s3fifo(commit_hits, commit_puts, has_alpha)
            .location(loc!())?;
    }

    Ok(())
}

/// Decodes a validated set of pairwise-disjoint `tile_rects` in parallel.
///
/// # Safety
/// Caller must have validated `metadata` and verified every rect in `tile_rects`
/// via [`validate_tile_rects`].
unsafe fn unfilter_tiles_parallel<'a>(
    decompressor: &mut ShardingDecompressor,
    metadata: BufferMetadata,
    output_stride: usize,
    reset_tile_cache: Option<TileCacheConfig>,
    tile_rects: &[TileRect],
    output_buf: Option<&mut [u8]>,
    tile_cache: Option<&mut ClientTileCache>,
    next_tile: impl Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
) -> Result<()> {
    // SAFETY: Caller upholds validated-metadata and disjoint-tile invariants.
    unsafe {
        unfilter_tiles_parallel_with_tier(
            arch::Tier::detect(),
            decompressor,
            metadata,
            output_stride,
            reset_tile_cache,
            tile_rects,
            output_buf,
            tile_cache,
            next_tile,
        )
    }
}

pub struct ValidatedTileStream {
    stream: CompressedTileStream,
}

impl ValidatedTileStream {
    pub fn new(stream: CompressedTileStream) -> Result<Self> {
        let header = &stream.header;
        let total_pixels = header.metadata.validate().location(loc!())?;
        total_pixels
            .checked_mul(4)
            .context(loc!(), "pixel count overflow")?;
        let width = header.metadata.width as u32;
        let height = header.metadata.height as u32;
        let max_tiles = (u64::from(width) * u64::from(height)).min(MAX_FRAME_TILES as u64);
        if header.tile_rects.len() as u64 > max_tiles {
            bail!(
                "header tile_rects len {} exceeds maximum {max_tiles} for {width}x{height}",
                header.tile_rects.len(),
            );
        }
        if let Some(cfg) = header.reset_tile_cache {
            cfg.validate().location(loc!())?;
        }
        if !header.copy_rects.is_empty() {
            if !header.incremental {
                bail!("non-incremental frame cannot carry CopyRects");
            }
            validate_copy_rects(&header.copy_rects, width, height).location(loc!())?;
        }
        let covered_pixels =
            validate_tile_rects(&header.tile_rects, width, height).location(loc!())?;
        if !header.incremental && covered_pixels != u64::from(width) * u64::from(height) {
            bail!(
                "non-incremental frame covers {covered_pixels} pixels, expected {width}x{height}",
            );
        }
        Ok(Self { stream })
    }

    pub fn metadata(&self) -> BufferMetadata {
        self.stream.header.metadata
    }

    pub fn copy_rects(&self) -> &[CopyRect] {
        &self.stream.header.copy_rects
    }

    pub fn incremental_tile_rects(&self) -> Option<&[TileRect]> {
        self.stream
            .header
            .incremental
            .then_some(self.stream.header.tile_rects.as_slice())
    }
}

#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_streaming_with_stride(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
    tile_cache: Option<&mut ClientTileCache>,
) -> Result<()> {
    let header = &validated.stream.header;
    let tiles_rx = &validated.stream.tiles;
    // SAFETY: `ValidatedTileStream::new` validated `metadata` and
    // `validate_tile_rects(tile_rects, width, height)`.
    unsafe {
        unfilter_tiles_parallel(
            decompressor,
            header.metadata,
            output_stride,
            header.reset_tile_cache,
            &header.tile_rects,
            Some(output_buf),
            tile_cache,
            || tiles_rx.recv().ok().map(|r| r.map(Cow::Owned)),
        )
    }
}

#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_streaming(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    tile_cache: Option<&mut ClientTileCache>,
) -> Result<()> {
    let output_stride = validated.stream.header.metadata.stride as usize;
    decompress_and_unfilter_streaming_with_stride(
        validated,
        decompressor,
        output_buf,
        output_stride,
        tile_cache,
    )
}

/// Applies header cache resets, validates `CacheHit` references, and commits
/// `CachePut` L2 tiles + S3-FIFO frequency bumps into `tile_cache` without
/// decoding pixels into any surface buffer. Used when a surface triggers
/// `BufferResyncRequested` (e.g. missing prior buffer) so connection-wide tile
/// cache state stays in lockstep for other surfaces and already-pipelined frames.
#[instrument(skip_all, level = "debug")]
pub fn decompress_cache_puts_only(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    tile_cache: &mut ClientTileCache,
) -> Result<()> {
    let header = &validated.stream.header;
    let tiles_rx = &validated.stream.tiles;
    // SAFETY: `ValidatedTileStream::new` validated `metadata` and
    // `validate_tile_rects(tile_rects, width, height)`.
    unsafe {
        unfilter_tiles_parallel(
            decompressor,
            header.metadata,
            header.metadata.stride as usize,
            header.reset_tile_cache,
            &header.tile_rects,
            None,
            Some(tile_cache),
            || tiles_rx.recv().ok().map(|r| r.map(Cow::Owned)),
        )
    }
}

#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter(
    tiles: &CompressedTiles,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
) -> Result<()> {
    let total_pixels = tiles.metadata.validate().location(loc!())?;
    total_pixels
        .checked_mul(4)
        .context(loc!(), "pixel count overflow")?;
    let width = tiles.metadata.width as u32;
    let height = tiles.metadata.height as u32;
    validate_tile_rects(&tiles.tile_rects, width, height).location(loc!())?;
    if tiles.tiles.len() != tiles.tile_rects.len() {
        bail!(
            "tiles len {} != tile_rects len {}",
            tiles.tiles.len(),
            tiles.tile_rects.len(),
        );
    }

    let n_tiles = tiles.tiles.len();
    let next_idx = AtomicUsize::new(0);
    // SAFETY: Validated `tiles.metadata` and `validate_tile_rects(&tiles.tile_rects)` above.
    unsafe {
        unfilter_tiles_parallel(
            decompressor,
            tiles.metadata,
            tiles.metadata.stride as usize,
            None,
            &tiles.tile_rects,
            Some(output_buf),
            None,
            || {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                (i < n_tiles).then(|| Ok(Cow::Borrowed(&tiles.tiles[i])))
            },
        )
    }
}

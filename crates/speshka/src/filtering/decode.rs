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

//! Fused 2D tile decompression and inverse filtering.

use std::borrow::Cow;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::slice;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use zstd::zstd_safe;

use crate::filtering::AosKernel;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::band_dict::ClientBandDictTable;
use crate::filtering::band_dict::ZstdDDict;
use crate::filtering::band_reprow::unfilter_band_reprow_leaf_with_dict;
use crate::filtering::ensure_len;
use crate::filtering::palette::decode_palette_tile_with_tier;
use crate::filtering::palette::parse_palette_header;
use crate::filtering::predictor_at;
use crate::filtering::strip_rans::unfilter_strip_rans_leaf;
use crate::filtering::tile_cache::ClientTileCache;
use crate::filtering::tile_cache::DirectL2Hit;
use crate::filtering::tile_cache::FramePut;
use crate::filtering::tile_cache::L1PromoteJob;
use crate::filtering::tile_cache::L2HitSource;
use crate::filtering::tile_cache::L2Slot;
use crate::filtering::tile_cache::SyncL1Slots;
use crate::filtering::tile_cache::ValidatedCacheHit;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::TileViewMut;
use crate::format::AlphaChannel;
use crate::format::BandDictMeta;
use crate::format::BufferFormat;
use crate::format::CacheHitRegion;
use crate::format::CompressedTile;
use crate::format::CompressedTiles;
use crate::format::EncodedBytes;
use crate::format::JpegQuality;
use crate::format::LeafPayload;
use crate::format::RawBufferHeader;
use crate::format::TILE_PIXELS;
use crate::format::TileOverlayKind;
use crate::format::TileOverlaySpan;
use crate::format::TilePayload;
use crate::format::TileRect;
use crate::format::ValidatedHeader;
use crate::format::ValidatedTileStream;
use crate::format::validate_raw_buffer_header;
use crate::format::validate_split_rects;
use crate::prelude::*;
use crate::sharding_compression::DecompressorWorkerState;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::WorkerZstdDecompressor;
use crate::vec4u8::Vec4u8;

fn get_zstd_decompressor(
    slot: &mut Option<WorkerZstdDecompressor>,
) -> Result<&mut WorkerZstdDecompressor> {
    match slot {
        Some(d) => Ok(d),
        None => Ok(slot.insert(WorkerZstdDecompressor::new().location(loc!())?)),
    }
}

#[inline]
fn decode_encoded_bytes<'a>(
    encoded: &'a EncodedBytes,
    expected_len: usize,
    scratch: &'a mut [u8],
    decompressor: &mut Option<WorkerZstdDecompressor>,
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
            let written = get_zstd_decompressor(decompressor)?
                .decompress_to_buffer(data, out)
                .location(loc!())?;
            if written != expected_len {
                bail!("decompressed payload len {written} != expected {expected_len}");
            }
            Ok(out)
        },
    }
}

#[inline]
pub(super) fn decode_encoded_bytes_range<'a>(
    encoded: &'a EncodedBytes,
    min_len: usize,
    max_len: usize,
    scratch: &'a mut Vec<u8>,
    decompressor: &mut Option<WorkerZstdDecompressor>,
) -> Result<&'a [u8]> {
    match encoded {
        EncodedBytes::Uncompressed(data) => {
            if !(min_len..=max_len).contains(&data.len()) {
                bail!(
                    "uncompressed payload len {} outside {min_len}..={max_len}",
                    data.len()
                );
            }
            Ok(data.as_slice())
        },
        EncodedBytes::Zstd(data) => {
            let Some(frame_size_u64) = zstd_safe::get_frame_content_size(data).ok().flatten()
            else {
                bail!("missing or invalid zstd frame content size");
            };
            let frame_size = usize::try_from(frame_size_u64)
                .context(loc!(), "zstd frame content size exceeds usize::MAX")?;
            if !(min_len..=max_len).contains(&frame_size) {
                bail!("zstd frame content size {frame_size} outside {min_len}..={max_len}");
            }
            ensure_len(scratch, frame_size);
            let out = &mut scratch[..frame_size];
            let written = get_zstd_decompressor(decompressor)?
                .decompress_to_buffer(data, out)
                .location(loc!())?;
            if written != frame_size {
                bail!("decompressed payload len {written} != frame content size {frame_size}");
            }
            Ok(out)
        },
    }
}

#[inline]
pub(super) fn decode_encoded_bytes_range_with_ddict<'a>(
    encoded: &'a EncodedBytes,
    min_len: usize,
    max_len: usize,
    ddict: &ZstdDDict,
    scratch: &'a mut Vec<u8>,
    decompressor: &mut Option<WorkerZstdDecompressor>,
) -> Result<&'a [u8]> {
    match encoded {
        EncodedBytes::Uncompressed(data) => {
            if !(min_len..=max_len).contains(&data.len()) {
                bail!(
                    "uncompressed payload len {} outside {min_len}..={max_len}",
                    data.len()
                );
            }
            Ok(data.as_slice())
        },
        EncodedBytes::Zstd(data) => {
            let Some(frame_size_u64) = zstd_safe::get_frame_content_size(data).ok().flatten()
            else {
                bail!("missing or invalid zstd frame content size");
            };
            let frame_size = usize::try_from(frame_size_u64)
                .context(loc!(), "zstd frame content size exceeds usize::MAX")?;
            if !(min_len..=max_len).contains(&frame_size) {
                bail!("zstd frame content size {frame_size} outside {min_len}..={max_len}");
            }
            ensure_len(scratch, frame_size);
            let out = &mut scratch[..frame_size];
            let written = get_zstd_decompressor(decompressor)?
                .decompress_to_buffer_with_ddict(data, out, ddict)
                .location(loc!())?;
            if written != frame_size {
                bail!("decompressed payload len {written} != frame content size {frame_size}");
            }
            Ok(out)
        },
    }
}

pub(super) fn prepare_alpha_decode<'a, const HAS_ALPHA: bool>(
    alpha: &'a AlphaChannel,
    n_px: usize,
    alpha_filt: &'a mut Vec<u8>,
    decompressor: &mut Option<WorkerZstdDecompressor>,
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
            let written = get_zstd_decompressor(decompressor)?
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
/// When `STREAM` is `true`, every row of `dst` must be aligned to
/// `K::STREAM_ALIGN` and the caller must issue `K::stream_fence()` before any
/// subsequent read of the written rows.
#[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
#[inline(always)]
unsafe fn decode_jpeg_alpha_rows_with<K: AosKernel, const STREAM: bool, const CONST_ALPHA: bool>(
    kernel: K,
    a_filt: &[u8],
    const_alpha: u8,
    jpeg_rows: &[Vec4u8],
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    alpha_row_a: &mut Vec<u8>,
    alpha_row_b: &mut Vec<u8>,
) {
    let tw = dst.width();
    let th = dst.height();
    let n_px = tw * th;
    assert_eq!(jpeg_rows.len(), n_px);
    assert!(CONST_ALPHA || a_filt.len() == n_px);
    if tw == 0 || th == 0 {
        return;
    }
    if !CONST_ALPHA {
        ensure_len(alpha_row_a, tw);
        if th > 1 {
            ensure_len(alpha_row_b, tw);
        }
    }
    let mut use_a = true;
    let mut a_rows = a_filt.chunks_exact(tw);
    for (ry, src_row) in jpeg_rows.chunks_exact(tw).enumerate() {
        let alpha_row: &[u8] = if CONST_ALPHA {
            &[]
        } else {
            let a_in = a_rows.next().unwrap();
            let (a_cur, a_prev): (&mut [u8], &[u8]) = if use_a {
                (
                    &mut alpha_row_a[..tw],
                    &alpha_row_b[..if ry > 0 { tw } else { 0 }],
                )
            } else {
                (&mut alpha_row_b[..tw], &alpha_row_a[..tw])
            };
            if ry == 0 {
                kernel.row_sub1_inverse(a_in, a_cur);
            } else {
                kernel.row_up_inverse(a_in, a_prev, a_cur);
            }
            a_cur
        };
        let dst_row = dst.row_mut(ry);
        // SAFETY: Caller guarantees `dst_row` is aligned to `K::STREAM_ALIGN`
        // when `STREAM` is `true`.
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

#[inline(always)]
fn decode_jpeg_alpha_rows_in_place_with<K: AosKernel, const CONST_ALPHA: bool>(
    kernel: K,
    a_filt: &[u8],
    const_alpha: u8,
    mut dst: TileViewMut<'_, Vec4u8>,
    alpha_row_a: &mut Vec<u8>,
    alpha_row_b: &mut Vec<u8>,
) {
    let tw = dst.width();
    let th = dst.height();
    assert!(CONST_ALPHA || a_filt.len() == tw * th);
    if tw == 0 || th == 0 {
        return;
    }
    if !CONST_ALPHA {
        ensure_len(alpha_row_a, tw);
        if th > 1 {
            ensure_len(alpha_row_b, tw);
        }
    }
    let mut use_a = true;
    let mut a_rows = a_filt.chunks_exact(tw);
    for ry in 0..th {
        let alpha_row: &[u8] = if CONST_ALPHA {
            &[]
        } else {
            let a_in = a_rows.next().unwrap();
            let (a_cur, a_prev): (&mut [u8], &[u8]) = if use_a {
                (
                    &mut alpha_row_a[..tw],
                    &alpha_row_b[..if ry > 0 { tw } else { 0 }],
                )
            } else {
                (&mut alpha_row_b[..tw], &alpha_row_a[..tw])
            };
            if ry == 0 {
                kernel.row_sub1_inverse(a_in, a_cur);
            } else {
                kernel.row_up_inverse(a_in, a_prev, a_cur);
            }
            a_cur
        };
        let dst_row = dst.row_mut(ry);
        kernel.merge_bgrx_alpha_row_in_place::<CONST_ALPHA>(dst_row, alpha_row, const_alpha);
        use_a = !use_a;
    }
}

struct DecodeJpegAlphaRowsInPlace<'a, const CONST_ALPHA: bool> {
    a_filt: &'a [u8],
    const_alpha: u8,
    dst: TileViewMut<'a, Vec4u8>,
    alpha_row_a: &'a mut Vec<u8>,
    alpha_row_b: &'a mut Vec<u8>,
}

impl<const CONST_ALPHA: bool> WithRowKernel for DecodeJpegAlphaRowsInPlace<'_, CONST_ALPHA> {
    type Output = ();

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) {
        decode_jpeg_alpha_rows_in_place_with::<K, CONST_ALPHA>(
            kernel,
            self.a_filt,
            self.const_alpha,
            self.dst,
            self.alpha_row_a,
            self.alpha_row_b,
        );
    }
}

pub(super) fn decode_alpha_rows_in_place(
    tier: arch::Tier,
    const_alpha: Option<u8>,
    alpha_filt: Option<&[u8]>,
    dst: TileViewMut<'_, Vec4u8>,
    alpha_row_a: &mut Vec<u8>,
    alpha_row_b: &mut Vec<u8>,
) {
    if let Some(a) = const_alpha {
        tier.dispatch_out_of_line(DecodeJpegAlphaRowsInPlace::<true> {
            a_filt: &[],
            const_alpha: a,
            dst,
            alpha_row_a,
            alpha_row_b,
        });
    } else if let Some(a_filt) = alpha_filt {
        tier.dispatch_out_of_line(DecodeJpegAlphaRowsInPlace::<false> {
            a_filt,
            const_alpha: 0,
            dst,
            alpha_row_a,
            alpha_row_b,
        });
    }
}

#[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
struct DecodeJpegAlphaRows<'a, const STREAM: bool, const CONST_ALPHA: bool> {
    a_filt: &'a [u8],
    const_alpha: u8,
    jpeg_rows: &'a [Vec4u8],
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
    alpha_row_a: &'a mut Vec<u8>,
    alpha_row_b: &'a mut Vec<u8>,
}

#[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
impl<const STREAM: bool, const CONST_ALPHA: bool> UnsafeWithRowKernel
    for DecodeJpegAlphaRows<'_, STREAM, CONST_ALPHA>
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        if STREAM && K::STREAM_ALIGN == 1 {
            // SAFETY: `STREAM = false` requires no extra alignment.
            unsafe {
                decode_jpeg_alpha_rows_with::<K, false, CONST_ALPHA>(
                    kernel,
                    self.a_filt,
                    self.const_alpha,
                    self.jpeg_rows,
                    self.dst,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        } else {
            // SAFETY: Caller upholds `decode_jpeg_alpha_rows_with` alignment invariants.
            unsafe {
                decode_jpeg_alpha_rows_with::<K, STREAM, CONST_ALPHA>(
                    kernel,
                    self.a_filt,
                    self.const_alpha,
                    self.jpeg_rows,
                    self.dst,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        }
    }
}

#[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
#[inline(never)]
fn unfilter_jpeg_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    allow_stream: bool,
    quality: JpegQuality,
    data: &[u8],
    alpha: &AlphaChannel,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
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
        // Zero-copy strided decode directly into `dst` (owned `ClientTileCache`
        // slot or disjoint rect of shared `wl_shm` output) using `JCS_EXT_BGRA`,
        // which unconditionally sets byte 3 to `0xFF`.
        // SAFETY: `dst` owns exclusive write access to `tw x th` pixels with
        // stride `dst.stride() * 4` bytes; `decompress_jpeg_into_raw` strictly
        // writes `[0..tw * 4]` per row via `*mut u8`.
        unsafe {
            let dst_ptr = dst.as_mut_ptr().cast::<u8>();
            state
                .decompress_jpeg_into_raw(data, quality, tw, th, dst_ptr, dst.stride() * 4)
                .location(loc!())?;
        }
        return Ok(false);
    }

    if !allow_stream {
        // Cached `ClientTileCache` slot target with non-0xFF or varying alpha:
        // decode straight into the exclusively owned slot and merge alpha
        // in-place with SIMD, avoiding `state.jpeg_pixels` allocation/copy and
        // leaving the slot L2-hot for the subsequent `frame` streaming blit.
        // SAFETY: `dst` owns exclusive write access to `tw x th` pixels with
        // stride `dst.stride() * 4` bytes; `decompress_jpeg_into_raw`
        // initializes all `tw * th` pixels before in-place alpha merge reads them.
        unsafe {
            let dst_ptr = dst.as_mut_ptr().cast::<u8>();
            state
                .decompress_jpeg_into_raw(data, quality, tw, th, dst_ptr, dst.stride() * 4)
                .location(loc!())?;
        }
        let (const_alpha, alpha_filt_slice) = prepare_alpha_decode::<HAS_ALPHA>(
            alpha,
            n_px,
            &mut state.alpha_filt,
            &mut state.decompressor,
        )
        .location(loc!())?;
        // SAFETY: `decompress_jpeg_into_raw` initialized all `tw * th` pixels of `dst`.
        let init_dst = unsafe { dst.assume_init() };
        if let Some(a) = const_alpha {
            tier.dispatch_out_of_line(DecodeJpegAlphaRowsInPlace::<true> {
                a_filt: &[],
                const_alpha: a,
                dst: init_dst,
                alpha_row_a: &mut state.alpha_row_a,
                alpha_row_b: &mut state.alpha_row_b,
            });
        } else if HAS_ALPHA {
            let a_filt = alpha_filt_slice.unwrap();
            tier.dispatch_out_of_line(DecodeJpegAlphaRowsInPlace::<false> {
                a_filt,
                const_alpha: 0,
                dst: init_dst,
                alpha_row_a: &mut state.alpha_row_a,
                alpha_row_b: &mut state.alpha_row_b,
            });
        }
        return Ok(false);
    }

    // Uncached direct `wl_shm` target with non-0xFF or varying alpha: decode
    // BGRX into worker scratch and merge alpha in a single SIMD pass using
    // non-temporal streaming stores (`vmovntdq`) when aligned, avoiding RFO
    // read-modify-write traffic against `wl_shm`.
    state
        .decompress_jpeg_to_scratch(data, quality, tw, th)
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
        && (dst.as_mut_ptr() as usize).is_multiple_of(stream_align)
        && (dst.stride() * 4).is_multiple_of(stream_align);

    // SAFETY: `stream_rows` verified row alignment matches `stream_align` and `tw % 16 == 0`.
    unsafe {
        if let Some(a) = const_alpha {
            if stream_rows {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRows::<true, true> {
                    a_filt: &[],
                    const_alpha: a,
                    jpeg_rows,
                    dst,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            } else {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRows::<false, true> {
                    a_filt: &[],
                    const_alpha: a,
                    jpeg_rows,
                    dst,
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
                    dst,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            } else {
                tier.dispatch_unsafe_out_of_line(DecodeJpegAlphaRows::<false, false> {
                    a_filt,
                    const_alpha: 0,
                    jpeg_rows,
                    dst,
                    alpha_row_a: &mut state.alpha_row_a,
                    alpha_row_b: &mut state.alpha_row_b,
                });
            }
        }
    }
    Ok(stream_rows)
}

#[cfg(not(any(feature = "jpeg", feature = "pure-rust-decode")))]
fn unfilter_jpeg_leaf<const HAS_ALPHA: bool>(
    _tier: arch::Tier,
    _allow_stream: bool,
    _quality: JpegQuality,
    _data: &[u8],
    _alpha: &AlphaChannel,
    _dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    _state: &mut DecompressorWorkerState,
) -> Result<bool> {
    bail!("JPEG tile decoding requires the `jpeg` or `pure-rust-decode` feature")
}

/// # Safety
/// When `STREAM` is `true`, every row pointer in `dst` must be aligned to
/// `K::STREAM_ALIGN`, `dst.width().is_multiple_of(16)` must hold, and the
/// caller must call [`RowDiffKernel::fence_stream`] before any subsequent read
/// of `dst` (including on the same thread).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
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
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    dec_row_a: &mut [u8],
    dec_row_b: &mut [u8],
    alpha_row_a: &mut [u8],
    alpha_row_b: &mut [u8],
) {
    let tw = dst.width();
    let th = dst.height();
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

        let dst_row = dst.row_mut(ry);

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

        if p_mode == 2 {
            // SAFETY: Caller verified `dst_row` alignment matches `K::STREAM_ALIGN`
            // when `STREAM` is `true`, and row 0 rejects `p_mode >= 2` so
            // `prev_dec.len() == row_b` whenever `p_mode >= 2`.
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
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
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
            // SAFETY: `STREAM = false` requires no extra alignment.
            unsafe {
                unfilter_aos_zstd_rows_with::<K, false, CONST_ALPHA>(
                    kernel,
                    self.predictors,
                    self.filt_bgr,
                    self.alpha_filt,
                    self.const_alpha,
                    self.dst,
                    self.dec_row_a,
                    self.dec_row_b,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        } else {
            // SAFETY: Caller upholds `unfilter_aos_zstd_rows_with` alignment invariants.
            unsafe {
                unfilter_aos_zstd_rows_with::<K, STREAM, CONST_ALPHA>(
                    kernel,
                    self.predictors,
                    self.filt_bgr,
                    self.alpha_filt,
                    self.const_alpha,
                    self.dst,
                    self.dec_row_a,
                    self.dec_row_b,
                    self.alpha_row_a,
                    self.alpha_row_b,
                );
            }
        }
    }
}

#[inline(never)]
pub(crate) fn unfilter_aos_zstd_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    allow_stream: bool,
    predictors: &[u8],
    color: &EncodedBytes,
    alpha: &AlphaChannel,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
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
        && (dst.as_mut_ptr() as usize).is_multiple_of(stream_align)
        && (dst.stride() * 4).is_multiple_of(stream_align);

    // SAFETY: `stream_rows` verified row alignment matches `stream_align` and `tw % 16 == 0`.
    unsafe {
        if let Some(a) = const_alpha {
            if stream_rows {
                tier.dispatch_unsafe_out_of_line(UnfilterAosZstdRows::<true, true> {
                    predictors,
                    filt_bgr,
                    alpha_filt: &[],
                    const_alpha: a,
                    dst,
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
                    dst,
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
                    dst,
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
                    dst,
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

#[derive(Copy, Clone)]
enum BandDictLookup<'a> {
    None,
    /// Step-1 incoming wire tiles: only active (non-retired) dictionaries are valid.
    ActiveOnly(&'a ClientBandDictTable),
    /// Step-2 L2 `CacheHit` tiles: active or retired-but-L2-pinned dictionaries are valid.
    LiveOrPinned(&'a ClientBandDictTable),
}

impl<'a> BandDictLookup<'a> {
    #[inline]
    fn resolve(self, dict_id: u32) -> Result<Option<(BandDictMeta, &'a ZstdDDict)>> {
        if dict_id == 0 {
            return Ok(None);
        }
        let dict = match self {
            Self::None => {
                bail!("Received BandRepRow dict_id {dict_id} without active ClientTileCache.");
            },
            Self::ActiveOnly(table) => table.get_active(dict_id).ok_or_else(|| {
                anyhow!("BandRepRow wire tile references unknown or retired dict_id {dict_id}.")
            })?,
            Self::LiveOrPinned(table) => table.get_live(dict_id).ok_or_else(|| {
                anyhow!("BandRepRow cached tile references missing dict_id {dict_id}.")
            })?,
        };
        Ok(Some((dict.meta(), dict.ddict())))
    }
}

#[inline(never)]
fn unfilter_non_solid_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    allow_stream: bool,
    payload: &LeafPayload,
    band_dicts: BandDictLookup<'_>,
    dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
    let n_px = tw * th;

    match payload {
        LeafPayload::Solid(_) => unreachable!("Solid handled inline by unfilter_leaf"),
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
            decode_palette_tile_with_tier(
                tier,
                *pal_alpha,
                palette,
                n_colors,
                packed,
                dst,
                allow_stream,
            )
            .location(loc!())
        },
        LeafPayload::AosZstd {
            predictors,
            color,
            alpha,
        } => unfilter_aos_zstd_leaf::<HAS_ALPHA>(
            tier,
            allow_stream,
            predictors,
            color,
            alpha,
            dst,
            state,
        ),
        LeafPayload::Jpeg {
            quality,
            data,
            alpha,
        } => unfilter_jpeg_leaf::<HAS_ALPHA>(tier, allow_stream, *quality, data, alpha, dst, state),
        LeafPayload::BandRepRow {
            dict_id,
            is_rep,
            fallback_bg,
            color,
            alpha,
        } => {
            let dict_ctx = band_dicts.resolve(*dict_id).location(loc!())?;
            unfilter_band_reprow_leaf_with_dict::<HAS_ALPHA>(
                tier,
                allow_stream,
                is_rep,
                *fallback_bg,
                dict_ctx,
                color,
                alpha,
                dst,
                state,
            )
        },
        LeafPayload::StripRans { data, alpha } => {
            unfilter_strip_rans_leaf::<HAS_ALPHA>(tier, allow_stream, data, alpha, dst, state)
        },
    }
}

#[inline(always)]
fn unfilter_leaf<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    allow_stream: bool,
    payload: &LeafPayload,
    band_dicts: BandDictLookup<'_>,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
    let n_px = tw * th;
    assert!(n_px > 0 && n_px <= TILE_PIXELS);

    if let LeafPayload::Solid(px) = payload {
        if !HAS_ALPHA && px[3] != 0xFF {
            bail!("translucent Solid tile on Xrgb8888 buffer");
        }
        let pixel = Vec4u8(px[0], px[1], px[2], px[3]);
        let stream_rows = allow_stream
            && K::STREAM_ALIGN > 1
            && tw.is_multiple_of(16)
            && (dst.as_mut_ptr() as usize).is_multiple_of(K::STREAM_ALIGN)
            && (dst.stride() * 4).is_multiple_of(K::STREAM_ALIGN);
        if stream_rows {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `stream_rows` verified `dst` base and row byte stride
                // are both multiples of `K::STREAM_ALIGN`.
                unsafe { kernel.splat_row::<true>(dst_row, pixel) };
            }
        } else {
            for ry in 0..th {
                let dst_row = dst.row_mut(ry);
                // SAFETY: `STREAM = false` imposes no extra alignment requirement.
                unsafe { kernel.splat_row::<false>(dst_row, pixel) };
            }
        }
        Ok(stream_rows)
    } else {
        unfilter_non_solid_leaf::<HAS_ALPHA>(tier, allow_stream, payload, band_dicts, dst, state)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn unfilter_tile<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    rect: TileRect,
    allow_stream: bool,
    payload: &TilePayload,
    band_dicts: BandDictLookup<'_>,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    match payload {
        TilePayload::Leaf(leaf) => {
            unfilter_leaf::<K, HAS_ALPHA>(kernel, tier, allow_stream, leaf, band_dicts, dst, state)
        },
        TilePayload::Split(sub_tiles) => {
            validate_split_rects(rect, sub_tiles).location(loc!())?;
            let mut streamed = false;
            for sub in sub_tiles {
                let sub_dst = dst.sub_tile_mut(
                    (sub.rect.x - rect.x) as usize,
                    (sub.rect.y - rect.y) as usize,
                    sub.rect.w as usize,
                    sub.rect.h as usize,
                );
                match unfilter_leaf::<K, HAS_ALPHA>(
                    kernel,
                    tier,
                    allow_stream,
                    &sub.payload,
                    band_dicts,
                    sub_dst,
                    state,
                ) {
                    Ok(sub_streamed) => streamed |= sub_streamed,
                    Err(err) => {
                        if streamed {
                            kernel.fence_stream();
                        }
                        return Err(err).location(loc!());
                    },
                }
            }
            Ok(streamed)
        },
        TilePayload::CacheHit(_) => {
            bail!("Unexpected CacheHit inside unfilter_tile.");
        },
    }
}

/// Copies `dst.width() x dst.height()` pixels from `src` (row stride
/// `src_stride_px`) into `dst`, using non-temporal streaming stores on aligned
/// rows (`K::STREAM_ALIGN > 1 && tw % 16 == 0`) and SIMD streaming/temporal
/// byte copies on unaligned or odd-width rows (avoiding per-row `memcpy` calls
/// and bounds checks). Returns `true` if any non-temporal store may have been
/// issued (caller must execute `kernel.fence_stream()`).
#[inline(always)]
fn copy_pixels_to_frame_with<K: RowDiffKernel>(
    kernel: K,
    src: &[Vec4u8],
    src_stride_px: usize,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
) -> bool {
    let tw = dst.width();
    let th = dst.height();
    if th == 0 || tw == 0 {
        return false;
    }
    assert!(
        tw <= src_stride_px
            && (th - 1)
                .checked_mul(src_stride_px)
                .and_then(|v| v.checked_add(tw))
                .is_some_and(|end| end <= src.len()),
        "copy_pixels_to_frame_with src out of bounds."
    );
    let dst_stride_px = dst.stride();
    let mut src_p = src.as_ptr();
    let mut dst_p = dst.as_mut_ptr();
    let row_bytes = tw * 4;
    let all_rows_aligned_stream = K::STREAM_ALIGN > 1
        && tw.is_multiple_of(16)
        && (dst_p as usize).is_multiple_of(K::STREAM_ALIGN)
        && (dst_stride_px * 4).is_multiple_of(K::STREAM_ALIGN);
    if all_rows_aligned_stream {
        for _ in 0..th {
            // SAFETY: Upfront assert verified every `ry in 0..th` has `tw`
            // readable `Vec4u8` at `src_p`, `TileViewMut` guarantees `tw`
            // writable pixels at `dst_p`, and `all_rows_aligned_stream`
            // verified `K::STREAM_ALIGN` and `tw % 16 == 0`.
            unsafe {
                kernel.copy_row_stream(
                    slice::from_raw_parts(src_p, tw),
                    slice::from_raw_parts_mut(dst_p, tw),
                );
                src_p = src_p.wrapping_add(src_stride_px);
                dst_p = dst_p.wrapping_add(dst_stride_px);
            }
        }
        true
    } else {
        for _ in 0..th {
            // SAFETY: Upfront assert verified `src_p` is readable for `row_bytes`
            // and `TileViewMut` guarantees `dst_p` is exclusively writable for
            // `row_bytes` and non-overlapping with `src`.
            unsafe {
                kernel.copy_bytes_stream(src_p.cast::<u8>(), dst_p.cast::<u8>(), row_bytes);
                src_p = src_p.wrapping_add(src_stride_px);
                dst_p = dst_p.wrapping_add(dst_stride_px);
            }
        }
        K::STREAM_ALIGN > 1 && row_bytes >= 128
    }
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
unsafe fn blit_hits_worker_with<K: RowDiffKernel>(
    kernel: K,
    l1_slots: &SyncL1Slots<'_>,
    hits: &[ValidatedCacheHit],
    tile_rects: &[TileRect],
    frame: DisjointImageMut<'_, MaybeUninit<Vec4u8>>,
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
        let rect = tile_rects[hit.tile_idx];
        // SAFETY: `tile_rects` are validated in-bounds and pairwise disjoint in `frame`.
        let dst = unsafe {
            frame.tile_mut(
                rect.x as usize,
                rect.y as usize,
                rect.w as usize,
                rect.h as usize,
            )
        };
        streamed_any |= copy_pixels_to_frame_with(kernel, src, src_stride_px, dst);
    }
    if streamed_any {
        kernel.fence_stream();
    }
}

struct BlitHitsWorker<'a> {
    l1_slots: &'a SyncL1Slots<'a>,
    hits: &'a [ValidatedCacheHit],
    tile_rects: &'a [TileRect],
    frame: DisjointImageMut<'a, MaybeUninit<Vec4u8>>,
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
struct Step2HitCtx<'a> {
    l1_slots: SyncL1Slots<'a>,
    l2_slots: &'a [L2Slot],
    band_dicts: &'a ClientBandDictTable,
    frame_puts: &'a [Option<FramePut>],
    l1_ready_hits: &'a [ValidatedCacheHit],
    l1_promote_jobs: &'a [L1PromoteJob],
    direct_l2_hits: &'a [DirectL2Hit],
}

/// Decodes a single Step-2 `DirectL2Hit` directly into `dst`, avoiding any
/// L1 allocation (`L1 == 0`, L1 pinned full, or intra-frame `PendingPut` hit).
#[inline(always)]
fn decode_direct_l2_hit<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    direct: DirectL2Hit,
    payload: &TilePayload,
    band_dicts: BandDictLookup<'_>,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    if direct.region == CacheHitRegion::Full {
        let local_rect = TileRect {
            x: 0,
            y: 0,
            w: dst.width() as u32,
            h: dst.height() as u32,
        };
        return unfilter_tile::<K, HAS_ALPHA>(
            kernel, tier, local_rect, true, payload, band_dicts, dst, state,
        );
    }

    // Quadrant hit fast paths when bypassing L1:
    // 1. Solid leaf -> splat directly into `dst`.
    if let TilePayload::Leaf(LeafPayload::Solid(px)) = payload {
        return unfilter_leaf::<K, HAS_ALPHA>(
            kernel,
            tier,
            true,
            &LeafPayload::Solid(*px),
            band_dicts,
            dst,
            state,
        );
    }
    // 2. Normalized `Split` with an exact matching quadrant sub-tile -> decode
    //    only that quadrant directly into `dst`.
    if let TilePayload::Split(subs) = payload {
        let q_rect = TileRect {
            x: direct.src_x as u32,
            y: direct.src_y as u32,
            w: dst.width() as u32,
            h: dst.height() as u32,
        };
        if let Some(sub) = subs.iter().find(|s| s.rect == q_rect) {
            return unfilter_leaf::<K, HAS_ALPHA>(
                kernel,
                tier,
                true,
                &sub.payload,
                band_dicts,
                dst,
                state,
            );
        }
        // 3. Quadrant-confined guillotine sub-tiles: when every sub-tile
        //    overlapping `q_rect` lies strictly inside `q_rect`, decode only
        //    those sub-tiles directly into `dst` without touching sibling
        //    quadrants or worker scratch.
        let q_x1 = q_rect.x + q_rect.w;
        let q_y1 = q_rect.y + q_rect.h;
        let mut any_overlap = false;
        let mut all_contained = true;
        for sub in subs {
            let sx1 = sub.rect.x + sub.rect.w;
            let sy1 = sub.rect.y + sub.rect.h;
            if sub.rect.x < q_x1 && sx1 > q_rect.x && sub.rect.y < q_y1 && sy1 > q_rect.y {
                any_overlap = true;
                if sub.rect.x < q_rect.x || sx1 > q_x1 || sub.rect.y < q_rect.y || sy1 > q_y1 {
                    all_contained = false;
                    break;
                }
            }
        }
        if any_overlap && all_contained {
            let mut streamed = false;
            for sub in subs {
                let sx1 = sub.rect.x + sub.rect.w;
                let sy1 = sub.rect.y + sub.rect.h;
                if sub.rect.x < q_x1 && sx1 > q_rect.x && sub.rect.y < q_y1 && sy1 > q_rect.y {
                    let sub_dst = dst.sub_tile_mut(
                        (sub.rect.x - q_rect.x) as usize,
                        (sub.rect.y - q_rect.y) as usize,
                        sub.rect.w as usize,
                        sub.rect.h as usize,
                    );
                    match unfilter_leaf::<K, HAS_ALPHA>(
                        kernel,
                        tier,
                        true,
                        &sub.payload,
                        band_dicts,
                        sub_dst,
                        state,
                    ) {
                        Ok(sub_streamed) => streamed |= sub_streamed,
                        Err(err) => {
                            if streamed {
                                kernel.fence_stream();
                            }
                            return Err(err).location(loc!());
                        },
                    }
                }
            }
            return Ok(streamed);
        }
    }

    // General quadrant hit fallback: decode full parent into worker scratch
    // (moved out of `state` so `&mut *state` never aliases `scratch`),
    // then stream the requested quadrant into `dst`.
    let slot_rect = TileRect {
        x: 0,
        y: 0,
        w: direct.slot_w,
        h: direct.slot_h,
    };
    let slot_w = direct.slot_w as usize;
    let slot_h = direct.slot_h as usize;
    let slot_px = slot_w * slot_h;
    let mut scratch = std::mem::take(&mut state.quad_scratch_pixels);
    scratch.clear();
    if scratch.capacity() < slot_px {
        scratch.reserve_exact(slot_px);
    }
    let decode_res = {
        let scratch_dst = TileViewMut::from_contiguous_slice(
            &mut scratch.spare_capacity_mut()[..slot_px],
            slot_w,
            slot_h,
        );
        unfilter_tile::<K, HAS_ALPHA>(
            kernel,
            tier,
            slot_rect,
            false,
            payload,
            band_dicts,
            scratch_dst,
            state,
        )
    };
    let out = match decode_res {
        Ok(_) => {
            // SAFETY: `unfilter_tile` succeeded and initialized all `slot_px` pixels.
            unsafe { scratch.set_len(slot_px) };
            let start = direct.src_y * slot_w + direct.src_x;
            let streamed = copy_pixels_to_frame_with(kernel, &scratch[start..], slot_w, dst);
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
#[allow(clippy::too_many_arguments)]
unsafe fn resolve_hits_worker_with<K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    ctx: &Step2HitCtx<'_>,
    tile_rects: &[TileRect],
    frame: DisjointImageMut<'_, MaybeUninit<Vec4u8>>,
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
            let mut claimed = unsafe { ctx.l1_slots.claim_l1_slot(state.worker_idx, job) };
            let res = unfilter_tile::<K, HAS_ALPHA>(
                kernel,
                tier,
                slot_rect,
                false,
                &entry.payload,
                BandDictLookup::LiveOrPinned(ctx.band_dicts),
                claimed.pixels_spare_view_mut(),
                state,
            );
            match res {
                Ok(_) => {
                    // SAFETY: `unfilter_tile` succeeded, initializing all `slot_w * slot_h` pixels.
                    let pixels = unsafe { claimed.commit() };
                    let start = job.src_y * job.slot_w as usize + job.src_x;
                    let rect = tile_rects[job.tile_idx];
                    // SAFETY: `tile_rects` are validated in-bounds and pairwise disjoint in `frame`.
                    let dst = unsafe {
                        frame.tile_mut(
                            rect.x as usize,
                            rect.y as usize,
                            rect.w as usize,
                            rect.h as usize,
                        )
                    };
                    streamed_any |= copy_pixels_to_frame_with(
                        kernel,
                        &pixels[start..],
                        job.slot_w as usize,
                        dst,
                    );
                },
                Err(err) => {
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
            let rect = tile_rects[direct.tile_idx];
            // SAFETY: `tile_rects` are validated in-bounds and pairwise disjoint in `frame`.
            let dst = unsafe {
                frame.tile_mut(
                    rect.x as usize,
                    rect.y as usize,
                    rect.w as usize,
                    rect.h as usize,
                )
            };
            match decode_direct_l2_hit::<K, HAS_ALPHA>(
                kernel,
                tier,
                direct,
                payload,
                BandDictLookup::LiveOrPinned(ctx.band_dicts),
                dst,
                state,
            ) {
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
            let rect = tile_rects[hit.tile_idx];
            // SAFETY: `tile_rects` are validated in-bounds and pairwise disjoint in `frame`.
            let dst = unsafe {
                frame.tile_mut(
                    rect.x as usize,
                    rect.y as usize,
                    rect.w as usize,
                    rect.h as usize,
                )
            };
            streamed_any |= copy_pixels_to_frame_with(kernel, src, src_stride_px, dst);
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
    frame: DisjointImageMut<'a, MaybeUninit<Vec4u8>>,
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
struct SyncFramePuts {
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
    /// Caller must hold exclusive ownership of `tile_idx`.
    ///
    /// # Panics
    /// Panics if `tile_idx >= self.slots.len()`.
    #[inline]
    unsafe fn write(&self, tile_idx: usize, fp: FramePut) {
        assert!(
            tile_idx < self.slots.len(),
            "SyncFramePuts index {tile_idx} out of bounds for len {}.",
            self.slots.len()
        );
        // SAFETY: Bounds checked above; caller upholds exclusive ownership of `tile_idx`.
        unsafe { self.slots[tile_idx].get().write(Some(fp)) };
    }

    fn into_vec(self) -> Vec<Option<FramePut>> {
        self.slots.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

/// Shared Step-1 state for lock-free `CachePut` capture and `CacheHit`
/// recording (never touches `ClientTileCache` until Step 1 joins).
struct DecodeCacheCtx {
    slot_id_limit: usize,
    max_frame_puts: usize,
    put_count: AtomicUsize,
    frame_puts: SyncFramePuts,
    hit_refs: Vec<AtomicU32>,
    hit_count: AtomicUsize,
}

type TileSource<'a, 's> = dyn Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync + 's;

fn validate_and_record_puts_only_tile<'a>(
    item: Result<Cow<'a, CompressedTile>>,
    tile_rects: &[TileRect],
    claimed: &[AtomicBool],
    ctx: &DecodeCacheCtx,
    band_dicts: BandDictLookup<'_>,
    has_alpha: bool,
) -> Result<()> {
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
                bail!("CacheHit tile {idx} cannot also set cache_put.");
            }
            if ctx.slot_id_limit == 0 {
                bail!("Received CacheHit tile {idx} while tile cache is disabled.");
            }
            hit_ref.validate_for_rect(rect).location(loc!())?;
            if hit_ref.slot_id as usize >= ctx.slot_id_limit {
                bail!(
                    "CacheHit slot_id {} out of range (limit {}).",
                    hit_ref.slot_id,
                    ctx.slot_id_limit
                );
            }
            let raw = hit_ref.to_u24().location(loc!())?;
            ctx.hit_refs[idx].store(raw + 1, Ordering::Relaxed);
            ctx.hit_count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
        TilePayload::Leaf(_) | TilePayload::Split(_) => {
            let Some(put) = tile.cache_put else {
                return Ok(());
            };
            if ctx.slot_id_limit == 0 {
                bail!("Received cache_put tile {idx} while tile cache is disabled.");
            }
            if put.slot_id as usize >= ctx.slot_id_limit {
                bail!(
                    "cache_put slot_id {} out of range (limit {}).",
                    put.slot_id,
                    ctx.slot_id_limit
                );
            }
            let count = ctx.put_count.fetch_add(1, Ordering::Relaxed) + 1;
            if count > ctx.max_frame_puts {
                bail!(
                    "Frame cache_put count {count} exceeds max_frame_puts ({}).",
                    ctx.max_frame_puts
                );
            }
            tile.payload
                .validate_put(rect, has_alpha)
                .location(loc!())?;
            let (dict_ids, n_dicts) = tile.payload.referenced_dict_ids();
            for &did in &dict_ids[..n_dicts] {
                band_dicts.resolve(did).location(loc!())?;
            }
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
            Ok(())
        },
    }
}

/// # Safety
/// Caller must have validated `tile_rects` in-bounds within `frame` and
/// pairwise disjoint.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_one_tile<'a, K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    item: Result<Cow<'a, CompressedTile>>,
    tile_rects: &[TileRect],
    frame: DisjointImageMut<'_, MaybeUninit<Vec4u8>>,
    claimed: &[AtomicBool],
    cache_ctx: Option<&DecodeCacheCtx>,
    band_dicts: BandDictLookup<'_>,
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
                bail!("CacheHit tile {idx} cannot also set cache_put.");
            }
            let Some(ctx) = cache_ctx else {
                bail!("Received CacheHit tile {idx} without active ClientTileCache.");
            };
            if ctx.slot_id_limit == 0 {
                bail!("Received CacheHit tile {idx} while tile cache is disabled.");
            }
            hit_ref.validate_for_rect(rect).location(loc!())?;
            if hit_ref.slot_id as usize >= ctx.slot_id_limit {
                bail!(
                    "CacheHit slot_id {} out of range (limit {}).",
                    hit_ref.slot_id,
                    ctx.slot_id_limit
                );
            }
            let raw = hit_ref.to_u24().location(loc!())?;
            ctx.hit_refs[idx].store(raw + 1, Ordering::Relaxed);
            ctx.hit_count.fetch_add(1, Ordering::Relaxed);
            Ok(false)
        },
        TilePayload::Leaf(_) | TilePayload::Split(_) => {
            if let Some(put) = tile.cache_put {
                let Some(ctx) = cache_ctx else {
                    bail!("Received cache_put tile {idx} without active ClientTileCache.");
                };
                if ctx.slot_id_limit == 0 {
                    bail!("Received cache_put tile {idx} while tile cache is disabled.");
                }
                if put.slot_id as usize >= ctx.slot_id_limit {
                    bail!(
                        "cache_put slot_id {} out of range (limit {}).",
                        put.slot_id,
                        ctx.slot_id_limit
                    );
                }
                let count = ctx.put_count.fetch_add(1, Ordering::Relaxed) + 1;
                if count > ctx.max_frame_puts {
                    bail!(
                        "Frame cache_put count {count} exceeds max_frame_puts ({}).",
                        ctx.max_frame_puts
                    );
                }
            }

            // Decode directly into `wl_shm` with non-temporal stores (zero L1
            // raw allocation or re-read for cold `CachePut` tiles).
            // SAFETY: Caller validated `tile_rects` in-bounds and pairwise
            // disjoint, and `claimed[idx]` guarantees exclusive ownership of `rect`.
            let dst = unsafe {
                frame.tile_mut(
                    rect.x as usize,
                    rect.y as usize,
                    rect.w as usize,
                    rect.h as usize,
                )
            };
            let streamed = unfilter_tile::<K, HAS_ALPHA>(
                kernel,
                tier,
                rect,
                true,
                &tile.payload,
                band_dicts,
                dst,
                state,
            )
            .location(loc!())?;

            if let Some(put) = tile.cache_put {
                let ctx = cache_ctx.expect("validated cache_ctx for cache_put above");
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
            }
            Ok(streamed)
        },
    }
}

/// # Safety
/// Caller must have validated `tile_rects` in-bounds within `frame` and
/// pairwise disjoint.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unfilter_tiles_worker_with<'a, 's, K: RowKernel, const HAS_ALPHA: bool>(
    kernel: K,
    tier: arch::Tier,
    tile_rects: &[TileRect],
    frame: DisjointImageMut<'_, MaybeUninit<Vec4u8>>,
    claimed: &[AtomicBool],
    completed: &AtomicUsize,
    first_err: &Mutex<Option<anyhow::Error>>,
    cache_ctx: Option<&DecodeCacheCtx>,
    band_dicts: BandDictLookup<'_>,
    next_tile: &'s TileSource<'a, 's>,
    state: &mut DecompressorWorkerState,
) {
    let mut streamed_any = false;
    while let Some(item) = next_tile() {
        // SAFETY: Caller validated `tile_rects` in-bounds and pairwise disjoint.
        let res = unsafe {
            decode_one_tile::<K, HAS_ALPHA>(
                kernel, tier, item, tile_rects, frame, claimed, cache_ctx, band_dicts, state,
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

struct UnfilterTilesWorker<'a, 'b, 'f, const HAS_ALPHA: bool> {
    tier: arch::Tier,
    tile_rects: &'b [TileRect],
    frame: DisjointImageMut<'f, MaybeUninit<Vec4u8>>,
    claimed: &'b [AtomicBool],
    completed: &'b AtomicUsize,
    first_err: &'b Mutex<Option<anyhow::Error>>,
    cache_ctx: Option<&'b DecodeCacheCtx>,
    band_dicts: BandDictLookup<'b>,
    next_tile: &'b TileSource<'a, 'b>,
    state: &'b mut DecompressorWorkerState,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for UnfilterTilesWorker<'_, '_, '_, HAS_ALPHA> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller of `dispatch_unsafe_out_of_line` validated
        // `tile_rects` in-bounds within `frame` and pairwise disjoint.
        unsafe {
            unfilter_tiles_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.tier,
                self.tile_rects,
                self.frame,
                self.claimed,
                self.completed,
                self.first_err,
                self.cache_ctx,
                self.band_dicts,
                self.next_tile,
                self.state,
            );
        }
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
    frame: DisjointImageMut<'_, MaybeUninit<Vec4u8>>,
    has_alpha: bool,
    hit_count: usize,
) -> Result<()> {
    let _blit_span = debug_span!("tile_cache_hit_blit", hits = hit_count).entered();
    let plan = cache
        .prepare_step2_hits(hit_refs, tile_rects, frame_puts, has_alpha)
        .location(loc!())?;

    if plan.l1_promote_jobs.is_empty() && plan.direct_l2_hits.is_empty() {
        let (sync_l1, _, _) = cache.step2_views();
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

    struct FinalizePromotionsGuard<'a> {
        cache: &'a mut ClientTileCache,
        promote_jobs: &'a [L1PromoteJob],
    }

    impl Drop for FinalizePromotionsGuard<'_> {
        fn drop(&mut self) {
            self.cache.finalize_step2_promotions(self.promote_jobs);
        }
    }

    let step2_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    {
        let promote_guard = FinalizePromotionsGuard {
            cache,
            promote_jobs: &plan.l1_promote_jobs,
        };
        let (sync_l1, l2_slots, band_dicts) = promote_guard.cache.step2_views();
        let ctx = Step2HitCtx {
            l1_slots: sync_l1,
            l2_slots,
            band_dicts,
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
    if let Some(err) = step2_err.into_inner().unwrap() {
        return Err(err);
    }

    if !plan.deferred_same_slot_hits.is_empty() {
        let (sync_l1, _, _) = cache.step2_views();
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

/// Execution mode for [`unfilter_tiles_parallel_with_tier`], encoding the
/// required output buffer and [`ClientTileCache`] invariants in the type system.
pub(crate) enum TileDecodeMode<'buf, 'cache> {
    /// Decodes all non-hit tiles into `output_buf`, resolves `CacheHit`s, and
    /// commits S3-FIFO state when `tile_cache` is `Some`.
    Full {
        output_buf: &'buf mut [u8],
        tile_cache: Option<&'cache mut ClientTileCache>,
    },
    /// Applies header cache resets, validates `CacheHit`s, and commits
    /// `CachePut` L2 admissions without touching any pixel buffer.
    PutsOnly {
        tile_cache: &'cache mut ClientTileCache,
    },
    /// Skips decoding non-hit tiles (already decoded externally into
    /// `output_buf`), captures `CachePut`s, resolves `CacheHit`s into
    /// `output_buf`, and commits S3-FIFO state in lockstep.
    CacheHitsAndPutsOnly {
        output_buf: &'buf mut [u8],
        tile_cache: &'cache mut ClientTileCache,
    },
}

/// Decodes a validated set of pairwise-disjoint tiles in parallel using the
/// specified SIMD `tier` and [`TileDecodeMode`].
pub(crate) fn unfilter_tiles_parallel_with_tier<'a>(
    tier: arch::Tier,
    decompressor: &mut ShardingDecompressor,
    validated: ValidatedHeader<'_>,
    output_stride: usize,
    mode: TileDecodeMode<'_, '_>,
    next_tile: impl Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
) -> Result<()> {
    let metadata = validated.metadata();
    let reset_tile_cache = validated.reset_tile_cache();
    let dict_ops = validated.dict_ops();
    let tile_rects = validated.tile_rects();
    let skip_non_hit_decode = !matches!(mode, TileDecodeMode::Full { .. });
    let resolve_hits_into_frame = !matches!(mode, TileDecodeMode::PutsOnly { .. });
    let (output_buf, mut tile_cache) = match mode {
        TileDecodeMode::Full {
            output_buf,
            tile_cache,
        } => (Some(output_buf), tile_cache),
        TileDecodeMode::PutsOnly { tile_cache } => (None, Some(tile_cache)),
        TileDecodeMode::CacheHitsAndPutsOnly {
            output_buf,
            tile_cache,
        } => (Some(output_buf), Some(tile_cache)),
    };

    if let Some(cache) = tile_cache.as_deref_mut() {
        cache
            .apply_header_ops(reset_tile_cache, dict_ops)
            .location(loc!())?;
    } else if reset_tile_cache.is_some() || !dict_ops.is_empty() {
        bail!("Received tile cache or band dict header ops without active ClientTileCache.");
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
            // SAFETY: Every decode path writes initialized `Vec4u8` pixels only.
            Some(unsafe { DisjointImageMut::from_slice(aos, stride_px).as_uninit() })
        },
        None => None,
    };

    let n_tiles = tile_rects.len();
    if n_tiles == 0 {
        if let Some(item) = next_tile() {
            item?;
            bail!("received unexpected tile for 0-tile frame");
        }
        return Ok(());
    }

    let has_alpha = metadata.format == BufferFormat::Argb8888;
    // `ValidatedHeader` proves every `tile_rects` entry is in-bounds and
    // pairwise disjoint; an atomic slot per index rejects duplicate or
    // out-of-range `tile_idx` without mutex contention before any worker writes
    // `frame`.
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

        let band_dicts = tile_cache.as_deref().map_or(BandDictLookup::None, |cache| {
            BandDictLookup::ActiveOnly(cache.band_dicts())
        });
        let next_tile_dyn: &TileSource<'a, '_> = &next_tile;

        if skip_non_hit_decode {
            let ctx = cache_ctx
                .as_ref()
                .expect("PutsOnly and CacheHitsAndPutsOnly always provide ClientTileCache");
            decompressor.pool.execute(n_tiles, |_| {
                while let Some(item) = next_tile_dyn() {
                    match validate_and_record_puts_only_tile(
                        item, tile_rects, &claimed, ctx, band_dicts, has_alpha,
                    ) {
                        Ok(()) => {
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
            });
        } else {
            let frame = frame.expect("Full mode always provides output_buf");
            decompressor.pool.execute(n_tiles, |state| {
                // SAFETY: `ValidatedHeader` proved `tile_rects` are in-bounds
                // within `frame` and pairwise disjoint.
                unsafe {
                    if has_alpha {
                        tier.dispatch_unsafe_out_of_line(UnfilterTilesWorker::<true> {
                            tier,
                            tile_rects,
                            frame,
                            claimed: &claimed,
                            completed: &completed,
                            first_err: &first_err,
                            cache_ctx: cache_ctx.as_ref(),
                            band_dicts,
                            next_tile: next_tile_dyn,
                            state,
                        });
                    } else {
                        tier.dispatch_unsafe_out_of_line(UnfilterTilesWorker::<false> {
                            tier,
                            tile_rects,
                            frame,
                            claimed: &claimed,
                            completed: &completed,
                            first_err: &first_err,
                            cache_ctx: cache_ctx.as_ref(),
                            band_dicts,
                            next_tile: next_tile_dyn,
                            state,
                        });
                    }
                }
            });
        }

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

            struct PendingPutsGuard<'a> {
                cache: &'a mut ClientTileCache,
                pending_slots: &'a [u32],
            }

            impl Drop for PendingPutsGuard<'_> {
                fn drop(&mut self) {
                    if !self.pending_slots.is_empty() {
                        self.cache.clear_pending_puts(self.pending_slots);
                    }
                }
            }

            let step2_res = {
                let pending_guard = PendingPutsGuard {
                    cache,
                    pending_slots: &pending_slots,
                };
                if resolve_hits_into_frame {
                    let frame =
                        frame.expect("Full and CacheHitsAndPutsOnly always provide output_buf");
                    // SAFETY: `ValidatedHeader` proved `tile_rects` are
                    // in-bounds within `frame` and pairwise disjoint.
                    unsafe {
                        run_step2_hits(
                            tier,
                            decompressor,
                            pending_guard.cache,
                            &hit_refs,
                            tile_rects,
                            &frame_puts,
                            frame,
                            has_alpha,
                            hit_count,
                        )
                    }
                } else {
                    pending_guard
                        .cache
                        .validate_puts_only_hits(&hit_refs)
                        .location(loc!())
                }
            };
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

/// Decodes a validated set of pairwise-disjoint tiles in parallel using the
/// detected SIMD tier.
fn unfilter_tiles_parallel<'a>(
    decompressor: &mut ShardingDecompressor,
    validated: ValidatedHeader<'_>,
    output_stride: usize,
    mode: TileDecodeMode<'_, '_>,
    next_tile: impl Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
) -> Result<()> {
    unfilter_tiles_parallel_with_tier(
        arch::Tier::detect(),
        decompressor,
        validated,
        output_stride,
        mode,
        next_tile,
    )
}

fn unfilter_tile_slice(
    decompressor: &mut ShardingDecompressor,
    validated: ValidatedHeader<'_>,
    tiles: &[CompressedTile],
    output_stride: usize,
    mode: TileDecodeMode<'_, '_>,
) -> Result<()> {
    if tiles.len() != validated.tile_rects().len() {
        bail!(
            "tiles len {} != tile_rects len {}",
            tiles.len(),
            validated.tile_rects().len(),
        );
    }
    let n_tiles = tiles.len();
    let next_idx = AtomicUsize::new(0);
    unfilter_tiles_parallel(decompressor, validated, output_stride, mode, || {
        let i = next_idx.fetch_add(1, Ordering::Relaxed);
        (i < n_tiles).then(|| Ok(Cow::Borrowed(&tiles[i])))
    })
}

/// Lock-free owned-tile queue yielding each [`CompressedTile`] at most once via
/// `AtomicUsize::fetch_add(1)` so `CachePut` tiles move directly into
/// [`ClientTileCache`] L2 without cloning.
struct SyncOwnedTiles {
    slots: Vec<UnsafeCell<Option<CompressedTile>>>,
    next: AtomicUsize,
}

// SAFETY: Each index `i < slots.len()` is claimed at most once via
// `next.fetch_add(1, Ordering::Relaxed)`, granting exclusive mutable access to
// `slots[i]` before any thread touches it.
unsafe impl Sync for SyncOwnedTiles {}

impl SyncOwnedTiles {
    fn new(tiles: Vec<CompressedTile>) -> Self {
        Self {
            slots: tiles
                .into_iter()
                .map(|tile| UnsafeCell::new(Some(tile)))
                .collect(),
            next: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn take_next(&self) -> Option<CompressedTile> {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        if i >= self.slots.len() {
            return None;
        }
        // SAFETY: `fetch_add(1)` returns each `i < self.slots.len()` at most
        // once, so no other thread accesses `self.slots[i]`.
        unsafe { (*self.slots[i].get()).take() }
    }
}

fn unfilter_owned_tile_vec(
    decompressor: &mut ShardingDecompressor,
    validated: ValidatedHeader<'_>,
    tiles: Vec<CompressedTile>,
    output_stride: usize,
    mode: TileDecodeMode<'_, '_>,
) -> Result<()> {
    if tiles.len() != validated.tile_rects().len() {
        bail!(
            "tiles len {} != tile_rects len {}",
            tiles.len(),
            validated.tile_rects().len(),
        );
    }
    let owned = SyncOwnedTiles::new(tiles);
    unfilter_tiles_parallel(decompressor, validated, output_stride, mode, || {
        owned.take_next().map(|tile| Ok(Cow::Owned(tile)))
    })
}

struct UnfilterSingleTile<'a, const HAS_ALPHA: bool> {
    tier: arch::Tier,
    rect: TileRect,
    payload: &'a TilePayload,
    band_dicts: BandDictLookup<'a>,
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
    state: &'a mut DecompressorWorkerState,
}

impl<const HAS_ALPHA: bool> WithRowKernel for UnfilterSingleTile<'_, HAS_ALPHA> {
    type Output = Result<()>;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> Result<()> {
        let streamed = unfilter_tile::<K, HAS_ALPHA>(
            kernel,
            self.tier,
            self.rect,
            false,
            self.payload,
            self.band_dicts,
            self.dst,
            self.state,
        )?;
        if streamed {
            kernel.fence_stream();
        }
        Ok(())
    }
}

/// Decodes a single non-`CacheHit` [`TilePayload`] directly into `output_buf`
/// (row stride `output_stride` bytes) at destination origin
/// `(dst_origin_x, dst_origin_y)` without constructing `CompressedTiles` or
/// per-frame validation buffers.
///
/// `Split` sub-tile rects in `payload` must use `rect`'s coordinate origin
/// (`(0, 0)` for worker-normalized payloads or `(rect.x, rect.y)` for frame
/// payloads).
#[instrument(skip_all, level = "debug")]
pub fn unfilter_single_tile_with_stride(
    rect: TileRect,
    dst_origin_x: usize,
    dst_origin_y: usize,
    has_alpha: bool,
    payload: &TilePayload,
    band_dicts: Option<&ClientBandDictTable>,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
) -> Result<()> {
    let _pixels = rect.checked_pixels().location(loc!())?;
    if !output_stride.is_multiple_of(4) {
        bail!("output_stride {output_stride} must be a multiple of 4.");
    }
    let stride_px = output_stride / 4;
    let end_x = dst_origin_x
        .checked_add(rect.w as usize)
        .context(loc!(), "single tile destination x overflow")?;
    let end_y = dst_origin_y
        .checked_add(rect.h as usize)
        .context(loc!(), "single tile destination y overflow")?;
    if end_x > stride_px {
        bail!("single tile end_x {end_x} exceeds stride_px {stride_px}");
    }
    let min_bytes = end_y
        .checked_mul(output_stride)
        .context(loc!(), "single tile output byte length overflow")?;
    if output_buf.len() < min_bytes {
        bail!("output_buf len {} < {min_bytes}", output_buf.len());
    }
    let aos: &mut [Vec4u8] = bytemuck::cast_slice_mut(&mut output_buf[..min_bytes]);
    // SAFETY: `unfilter_tile` writes initialized `Vec4u8` pixels only, and
    // `end_x <= stride_px` and `end_y * output_stride <= min_bytes` guarantee
    // the tile rectangle is strictly in bounds within `aos`.
    let dst = unsafe {
        DisjointImageMut::from_slice(aos, stride_px)
            .as_uninit()
            .tile_mut(dst_origin_x, dst_origin_y, rect.w as usize, rect.h as usize)
    };
    let tier = arch::Tier::detect();
    let dict_lookup = band_dicts.map_or(BandDictLookup::None, BandDictLookup::ActiveOnly);
    let state = decompressor.pool.inline_state_mut();
    if has_alpha {
        tier.dispatch_out_of_line(UnfilterSingleTile::<true> {
            tier,
            rect,
            payload,
            band_dicts: dict_lookup,
            dst,
            state,
        })
    } else {
        tier.dispatch_out_of_line(UnfilterSingleTile::<false> {
            tier,
            rect,
            payload,
            band_dicts: dict_lookup,
            dst,
            state,
        })
    }
}

/// Validated `Palette` tile data (`1/2/4/8` bpp, `BGRA8888` lookup table +
/// LSB-first packed indices) ready for WebGPU `bgra8unorm-storage` WGSL
/// direct-write (`62.3.3` Stage 2).
#[derive(Debug, Clone)]
pub struct PaletteGpuPrep {
    pub bpp: u8,
    pub palette_bgra: Vec<[u8; 4]>,
    pub packed_indices: Vec<u8>,
}

/// Validates and decompresses a [`LeafPayload::Palette`] leaf using
/// `decompressor`'s reusable inline Zstd context, rejecting translucent
/// palettes on opaque buffers, non-zero trailing padding bits, and out-of-range
/// palette indices identically to CPU decode.
#[instrument(skip_all, level = "debug")]
pub fn prepare_palette_gpu_stream(
    rect: TileRect,
    has_alpha: bool,
    pal_has_alpha: bool,
    palette: &[u8],
    data: &crate::format::EncodedBytes,
    decompressor: &mut ShardingDecompressor,
) -> Result<PaletteGpuPrep> {
    if pal_has_alpha && !has_alpha {
        bail!("translucent Palette tile on Xrgb8888 buffer");
    }
    let n_px = rect.checked_pixels().location(loc!())?;
    let (n_colors, expected_len) =
        parse_palette_header(pal_has_alpha, palette, n_px).location(loc!())?;
    let state = decompressor.pool.inline_state_mut();
    let packed = decode_encoded_bytes(
        data,
        expected_len,
        &mut state.filt_bgr,
        &mut state.decompressor,
    )
    .location(loc!())?;
    crate::filtering::palette::validate_palette_packed(arch::ScalarKernel, n_colors, packed, n_px)
        .location(loc!())?;

    let bpp = if n_colors <= 2 {
        1
    } else if n_colors <= 4 {
        2
    } else if n_colors <= 16 {
        4
    } else {
        8
    };
    let mut palette_bgra = Vec::with_capacity(n_colors);
    if pal_has_alpha {
        for &chunk in palette.as_chunks::<4>().0.iter().take(n_colors) {
            palette_bgra.push(chunk);
        }
    } else {
        for &[b, g, r] in palette.as_chunks::<3>().0.iter().take(n_colors) {
            palette_bgra.push([b, g, r, 0xFF]);
        }
    }
    Ok(PaletteGpuPrep {
        bpp,
        palette_bgra,
        packed_indices: packed.to_vec(),
    })
}

/// Decodes an owned `Vec<CompressedTile>` against a pre-validated
/// [`ValidatedHeader`] into `output_buf`, moving `CachePut` payloads directly
/// into `tile_cache` without cloning.
#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_owned_tiles_with_stride(
    validated: ValidatedHeader<'_>,
    tiles: Vec<CompressedTile>,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
    tile_cache: Option<&mut ClientTileCache>,
) -> Result<()> {
    unfilter_owned_tile_vec(
        decompressor,
        validated,
        tiles,
        output_stride,
        TileDecodeMode::Full {
            output_buf,
            tile_cache,
        },
    )
}

/// Applies header cache resets, resolves `CacheHit` tiles into `output_buf`,
/// and commits owned `CachePut` payloads + S3-FIFO state in lockstep without
/// re-validating `header` or cloning `CachePut` buffers.
#[instrument(skip_all, level = "debug")]
pub fn resolve_cache_hits_and_commit_owned_with_stride(
    validated: ValidatedHeader<'_>,
    tiles: Vec<CompressedTile>,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
    tile_cache: &mut ClientTileCache,
) -> Result<()> {
    unfilter_owned_tile_vec(
        decompressor,
        validated,
        tiles,
        output_stride,
        TileDecodeMode::CacheHitsAndPutsOnly {
            output_buf,
            tile_cache,
        },
    )
}

/// Applies header cache resets, validates `CacheHit` references, and commits
/// owned `CachePut` L2 admissions + S3-FIFO state without touching any pixel
/// buffer or cloning `CachePut` payloads.
#[instrument(skip_all, level = "debug")]
pub fn decompress_cache_puts_only_owned_tiles(
    validated: ValidatedHeader<'_>,
    tiles: Vec<CompressedTile>,
    decompressor: &mut ShardingDecompressor,
    tile_cache: &mut ClientTileCache,
) -> Result<()> {
    let output_stride = validated.metadata().stride as usize;
    unfilter_owned_tile_vec(
        decompressor,
        validated,
        tiles,
        output_stride,
        TileDecodeMode::PutsOnly { tile_cache },
    )
}

#[inline]
const fn leaf_overlay_kind(leaf: &LeafPayload) -> TileOverlayKind {
    match leaf {
        LeafPayload::Solid(_) => TileOverlayKind::Solid,
        LeafPayload::Palette { .. } => TileOverlayKind::Palette,
        LeafPayload::AosZstd { .. } => TileOverlayKind::AosZstd,
        LeafPayload::BandRepRow { dict_id: 0, .. } => TileOverlayKind::BandRepRow,
        LeafPayload::BandRepRow { .. } => TileOverlayKind::BandRepRowDict,
        LeafPayload::StripRans { .. } => TileOverlayKind::StripRans,
        LeafPayload::Jpeg { .. } => TileOverlayKind::Jpeg,
    }
}

fn record_tile_overlay_spans(
    tile: &CompressedTile,
    tile_rects: &[TileRect],
    spans: &Mutex<Vec<TileOverlaySpan>>,
) {
    let Some(&rect) = tile_rects.get(tile.tile_idx as usize) else {
        return;
    };
    let mut guard = spans.lock().unwrap();
    match &tile.payload {
        TilePayload::Leaf(leaf) => {
            guard.push(TileOverlaySpan {
                rect,
                kind: leaf_overlay_kind(leaf),
            });
        },
        TilePayload::Split(sub_tiles) => {
            for sub in sub_tiles {
                guard.push(TileOverlaySpan {
                    rect: sub.rect,
                    kind: leaf_overlay_kind(&sub.payload),
                });
            }
        },
        TilePayload::CacheHit(_) => {
            guard.push(TileOverlaySpan {
                rect,
                kind: TileOverlayKind::CacheHit,
            });
        },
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
    let tiles_rx = validated.tiles();
    unfilter_tiles_parallel(
        decompressor,
        validated.validated_header(),
        output_stride,
        TileDecodeMode::Full {
            output_buf,
            tile_cache,
        },
        || tiles_rx.recv().ok().map(|r| r.map(Cow::Owned)),
    )
}

/// Optional per-tile debug overlay spans and/or raw wire tiles captured while
/// decoding a streaming frame.
#[derive(Debug, Default)]
pub struct TileDecodeCapture {
    pub overlay_spans: Vec<TileOverlaySpan>,
    pub recorded_tiles: Vec<CompressedTile>,
}

/// Decodes a validated streaming frame while optionally capturing per-tile
/// debug overlay spans and/or pre-decode [`CompressedTile`] values for `wprsc`'s
/// opt-in wire recorder.
#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_streaming_with_stride_observed(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
    tile_cache: Option<&mut ClientTileCache>,
    capture_overlay: bool,
    capture_tiles: bool,
) -> Result<TileDecodeCapture> {
    let header = validated.validated_header();
    let tiles_rx = validated.tiles();
    let tile_rects = header.tile_rects();
    let spans = Mutex::new(Vec::with_capacity(if capture_overlay {
        tile_rects.len()
    } else {
        0
    }));
    let recorded = Mutex::new(Vec::with_capacity(if capture_tiles {
        tile_rects.len()
    } else {
        0
    }));
    unfilter_tiles_parallel(
        decompressor,
        header,
        output_stride,
        TileDecodeMode::Full {
            output_buf,
            tile_cache,
        },
        || {
            let item = tiles_rx.recv().ok()?;
            if let Ok(tile) = &item {
                if capture_overlay {
                    record_tile_overlay_spans(tile, tile_rects, &spans);
                }
                if capture_tiles {
                    recorded
                        .lock()
                        .expect("recorded tile mutex poisoned")
                        .push(tile.clone());
                }
            }
            Some(item.map(Cow::Owned))
        },
    )?;
    Ok(TileDecodeCapture {
        overlay_spans: spans.into_inner().expect("overlay span mutex poisoned"),
        recorded_tiles: recorded.into_inner().expect("recorded tile mutex poisoned"),
    })
}

/// Decodes a validated streaming frame while recording each tile or split
/// sub-tile's frame-space rectangle and codec classification for `wprsc`'s
/// opt-in debug overlay.
#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_streaming_with_stride_and_overlay(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
    tile_cache: Option<&mut ClientTileCache>,
) -> Result<Vec<TileOverlaySpan>> {
    let capture = decompress_and_unfilter_streaming_with_stride_observed(
        validated,
        decompressor,
        output_buf,
        output_stride,
        tile_cache,
        true,
        false,
    )
    .location(loc!())?;
    Ok(capture.overlay_spans)
}

/// Decodes an in-memory slice of framed [`CompressedTile`]s against `header`
/// and an optional [`ClientTileCache`] into `output_buf` with `output_stride`.
///
/// Callers are responsible for applying any `header.copy_rects` to `output_buf`
/// prior to calling this function on incremental frames.
#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_tiles_with_stride(
    header: &RawBufferHeader,
    tiles: &[CompressedTile],
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
    tile_cache: Option<&mut ClientTileCache>,
) -> Result<()> {
    let validated = validate_raw_buffer_header(header).location(loc!())?;
    unfilter_tile_slice(
        decompressor,
        validated,
        tiles,
        output_stride,
        TileDecodeMode::Full {
            output_buf,
            tile_cache,
        },
    )
}

#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_streaming(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    tile_cache: Option<&mut ClientTileCache>,
) -> Result<()> {
    let output_stride = validated.metadata().stride as usize;
    decompress_and_unfilter_streaming_with_stride(
        validated,
        decompressor,
        output_buf,
        output_stride,
        tile_cache,
    )
}

/// Applies header cache resets, resolves `CacheHit` tiles into `output_buf`,
/// and commits `CachePut` L2 admissions + S3-FIFO frequency bumps into
/// `tile_cache` without re-decoding non-hit tiles that were already decoded
/// externally (for example, by a browser Web Worker pool).
#[instrument(skip_all, level = "debug")]
pub fn resolve_cache_hits_and_commit_with_stride(
    header: &RawBufferHeader,
    tiles: &[CompressedTile],
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
    output_stride: usize,
    tile_cache: &mut ClientTileCache,
) -> Result<()> {
    let validated = validate_raw_buffer_header(header).location(loc!())?;
    unfilter_tile_slice(
        decompressor,
        validated,
        tiles,
        output_stride,
        TileDecodeMode::CacheHitsAndPutsOnly {
            output_buf,
            tile_cache,
        },
    )
}

/// Applies header cache resets, validates `CacheHit` references, and commits
/// `CachePut` L2 admissions + S3-FIFO frequency bumps into `tile_cache` from an
/// in-memory slice of framed [`CompressedTile`]s without touching any surface
/// buffer.
#[instrument(skip_all, level = "debug")]
pub fn decompress_cache_puts_only_tiles(
    header: &RawBufferHeader,
    tiles: &[CompressedTile],
    decompressor: &mut ShardingDecompressor,
    tile_cache: &mut ClientTileCache,
) -> Result<()> {
    let validated = validate_raw_buffer_header(header).location(loc!())?;
    unfilter_tile_slice(
        decompressor,
        validated,
        tiles,
        header.metadata.stride as usize,
        TileDecodeMode::PutsOnly { tile_cache },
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
    let header = validated.validated_header();
    let tiles_rx = validated.tiles();
    unfilter_tiles_parallel(
        decompressor,
        header,
        header.metadata().stride as usize,
        TileDecodeMode::PutsOnly { tile_cache },
        || tiles_rx.recv().ok().map(|r| r.map(Cow::Owned)),
    )
}

#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter(
    tiles: &CompressedTiles,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
) -> Result<()> {
    let validated =
        ValidatedHeader::from_tile_layout(tiles.metadata, &tiles.tile_rects).location(loc!())?;
    unfilter_tile_slice(
        decompressor,
        validated,
        &tiles.tiles,
        tiles.metadata.stride as usize,
        TileDecodeMode::Full {
            output_buf,
            tile_cache: None,
        },
    )
}

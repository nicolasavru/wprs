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
use std::slice;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use zstd::bulk::Decompressor;

use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::ensure_len;
use crate::filtering::palette::decode_palette_row;
use crate::filtering::palette::prepare_palette_lut;
use crate::filtering::predictor_at;
use crate::filtering::validate_tile_rects;
use crate::prelude::*;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::MAX_FRAME_TILES;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::framing::packed_palette_indices_len;
use crate::serialization::framing::validate_split_rects;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::sharding_compression::DecompressorWorkerState;
use crate::sharding_compression::ShardingDecompressor;
use crate::vec4u8::Vec4u8;

/// Raw pointer handle to the destination frame buffer preserving pointer
/// provenance for disjoint per-row mutable borrows across parallel workers.
struct FrameRows {
    base: *mut Vec4u8,
    stride_px: usize,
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
    unsafe fn row_ptr(&self, y: usize, x: usize) -> *mut Vec4u8 {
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
/// `rect` must already be validated in-bounds within `frame` and disjoint from
/// all other tiles being decoded concurrently.
#[inline(never)]
unsafe fn unfilter_jpeg_leaf<K: RowKernel, const HAS_ALPHA: bool>(
    rect: TileRect,
    data: &[u8],
    alpha: &AlphaChannel,
    frame: &FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    if data.is_empty() {
        bail!("empty JPEG payload");
    }
    if !HAS_ALPHA && !matches!(alpha, AlphaChannel::Omitted) {
        bail!("non-omitted AlphaChannel on Xrgb8888 JPEG tile");
    }
    state.decompress_jpeg(data, tw, th).location(loc!())?;
    let (const_alpha, alpha_filt_slice) = prepare_alpha_decode::<HAS_ALPHA>(
        alpha,
        n_px,
        &mut state.alpha_filt,
        &mut state.decompressor,
    )
    .location(loc!())?;

    let jpeg_rows: &[Vec4u8] = bytemuck::cast_slice(&state.jpeg_pixels[..n_px * 4]);
    if const_alpha == Some(0xFF) {
        // `PixelFormat::BGRA` already sets byte 3 to `0xFF`.
        for ry in 0..th {
            let src_row = &jpeg_rows[ry * tw..(ry + 1) * tw];
            // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
            let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
            dst_row.copy_from_slice(src_row);
        }
    } else if let Some(a) = const_alpha {
        for ry in 0..th {
            let src_row = &jpeg_rows[ry * tw..(ry + 1) * tw];
            // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
            let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
            for (dst, &px) in dst_row.iter_mut().zip(src_row) {
                *dst = Vec4u8(px.0, px.1, px.2, a);
            }
        }
    } else {
        let a_filt = alpha_filt_slice.unwrap();
        ensure_len(&mut state.alpha_row_a, tw);
        if th > 1 {
            ensure_len(&mut state.alpha_row_b, tw);
        }
        let mut use_a = true;
        for ry in 0..th {
            let (a_cur, a_prev): (&mut [u8], &[u8]) = if use_a {
                (
                    &mut state.alpha_row_a[..tw],
                    &state.alpha_row_b[..if ry > 0 { tw } else { 0 }],
                )
            } else {
                (&mut state.alpha_row_b[..tw], &state.alpha_row_a[..tw])
            };
            if ry == 0 {
                K::row_sub1_inverse(&a_filt[..tw], a_cur);
            } else {
                K::row_up_inverse(&a_filt[ry * tw..(ry + 1) * tw], a_prev, a_cur);
            }
            let src_row = &jpeg_rows[ry * tw..(ry + 1) * tw];
            // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
            let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
            for ((dst, &px), &a) in dst_row.iter_mut().zip(src_row).zip(a_cur.iter()) {
                *dst = Vec4u8(px.0, px.1, px.2, a);
            }
            use_a = !use_a;
        }
    }
    Ok(false)
}

/// # Safety
/// `rect` must already be validated in-bounds within `frame` and disjoint
/// from all other tiles being decoded concurrently.
unsafe fn unfilter_leaf<K: RowKernel, const HAS_ALPHA: bool>(
    rect: TileRect,
    payload: &LeafPayload,
    frame: &FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    assert!(n_px > 0 && n_px <= TILE_PIXELS);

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
                if K::STREAM_ALIGN > 1
                    && tw.is_multiple_of(16)
                    && (dst_row.as_mut_ptr() as usize).is_multiple_of(K::STREAM_ALIGN)
                {
                    // SAFETY: Verified `dst_row` alignment matches `K::STREAM_ALIGN`.
                    unsafe { K::splat_row::<true>(dst_row, pixel) };
                    streamed = true;
                } else {
                    // SAFETY: `STREAM = false` imposes no extra alignment requirement.
                    unsafe { K::splat_row::<false>(dst_row, pixel) };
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
            let entry_bytes = if *pal_alpha { 4 } else { 3 };
            if !palette.len().is_multiple_of(entry_bytes) {
                bail!(
                    "palette byte len {} is not a multiple of {entry_bytes}",
                    palette.len()
                );
            }
            let n_colors = palette.len() / entry_bytes;
            if !(2..=256).contains(&n_colors) {
                bail!("invalid palette color count {n_colors}");
            }
            let expected_len = packed_palette_indices_len(n_px, n_colors);
            let packed = decode_encoded_bytes(
                data,
                expected_len,
                &mut state.filt_bgr,
                &mut state.decompressor,
            )
            .location(loc!())?;
            let (lut, dec_n) =
                prepare_palette_lut(*pal_alpha, palette, packed, n_px).location(loc!())?;
            let mut idx_pos = 0usize;
            for ry in 0..th {
                // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                decode_palette_row(&lut, dec_n, packed, &mut idx_pos, dst_row).location(loc!())?;
            }
            Ok(false)
        },
        LeafPayload::AosZstd {
            predictors,
            color,
            alpha,
        } => {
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

            let mut streamed = false;
            let mut use_a = true;
            for ry in 0..th {
                let c = ry * row_b;
                let filt_row = &filt_bgr[c..c + row_b];
                let p_mode = predictor_at(predictors, ry);

                let (cur_dec, prev_dec): (&mut [u8], &[u8]) = if use_a {
                    (
                        &mut state.dec_row_a[..row_b],
                        &state.dec_row_b[..if ry > 0 { row_b } else { 0 }],
                    )
                } else {
                    (&mut state.dec_row_b[..row_b], &state.dec_row_a[..row_b])
                };

                let decoded_bgr: &[u8] = match p_mode {
                    0 => {
                        let next_needs_prev = ry + 1 < th && predictor_at(predictors, ry + 1) >= 2;
                        if next_needs_prev {
                            cur_dec.copy_from_slice(filt_row);
                        }
                        filt_row
                    },
                    1 => {
                        K::row_sub3_inverse(filt_row, cur_dec);
                        cur_dec
                    },
                    2 => {
                        K::row_up_inverse(filt_row, prev_dec, cur_dec);
                        cur_dec
                    },
                    _ => {
                        K::row_subup3_inverse(filt_row, prev_dec, cur_dec);
                        cur_dec
                    },
                };

                // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
                let dst_row = unsafe { slice::from_raw_parts_mut(frame.row_ptr(y0 + ry, x0), tw) };
                let use_stream = K::STREAM_ALIGN > 1
                    && tw.is_multiple_of(16)
                    && (dst_row.as_mut_ptr() as usize).is_multiple_of(K::STREAM_ALIGN);

                if let Some(a) = const_alpha {
                    if use_stream {
                        // SAFETY: Verified `dst_row` alignment matches `K::STREAM_ALIGN`.
                        unsafe {
                            K::subgreen_bgr3_to_bgra::<true, true>(decoded_bgr, &[], a, dst_row)
                        };
                        streamed = true;
                    } else {
                        // SAFETY: `STREAM = false` imposes no extra alignment requirement.
                        unsafe {
                            K::subgreen_bgr3_to_bgra::<false, true>(decoded_bgr, &[], a, dst_row);
                        }
                    }
                } else {
                    let a_filt = alpha_filt_slice.unwrap();
                    let (a_cur, a_prev): (&mut [u8], &[u8]) = if use_a {
                        (
                            &mut state.alpha_row_a[..tw],
                            &state.alpha_row_b[..if ry > 0 { tw } else { 0 }],
                        )
                    } else {
                        (&mut state.alpha_row_b[..tw], &state.alpha_row_a[..tw])
                    };
                    if ry == 0 {
                        K::row_sub1_inverse(&a_filt[..tw], a_cur);
                    } else {
                        K::row_up_inverse(&a_filt[ry * tw..(ry + 1) * tw], a_prev, a_cur);
                    }
                    if use_stream {
                        // SAFETY: Verified `dst_row` alignment matches `K::STREAM_ALIGN`.
                        unsafe {
                            K::subgreen_bgr3_to_bgra::<true, false>(decoded_bgr, a_cur, 0, dst_row);
                        }
                        streamed = true;
                    } else {
                        // SAFETY: `STREAM = false` imposes no extra alignment requirement.
                        unsafe {
                            K::subgreen_bgr3_to_bgra::<false, false>(
                                decoded_bgr,
                                a_cur,
                                0,
                                dst_row,
                            );
                        }
                    }
                }
                use_a = !use_a;
            }

            Ok(streamed)
        },
        LeafPayload::Jpeg { data, alpha } => {
            // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
            unsafe { unfilter_jpeg_leaf::<K, HAS_ALPHA>(rect, data, alpha, frame, state) }
        },
    }
}

/// # Safety
/// `rect` must already be validated in-bounds within `frame` and disjoint
/// from all other tiles being decoded concurrently.
unsafe fn unfilter_tile<K: RowKernel, const HAS_ALPHA: bool>(
    rect: TileRect,
    payload: &TilePayload,
    frame: &FrameRows,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    match payload {
        TilePayload::Leaf(leaf) => {
            // SAFETY: Caller guarantees `rect` is in-bounds and disjoint.
            unsafe { unfilter_leaf::<K, HAS_ALPHA>(rect, leaf, frame, state) }
        },
        TilePayload::Split(sub_tiles) => {
            validate_split_rects(rect, sub_tiles).location(loc!())?;
            let mut streamed = false;
            for sub in sub_tiles {
                // SAFETY: `validate_split_rects` verified `sub.rect` is inside
                // `rect` (in-bounds and disjoint from other tiles) and disjoint
                // from sibling sub-tiles (decoded sequentially on this worker).
                let res =
                    unsafe { unfilter_leaf::<K, HAS_ALPHA>(sub.rect, &sub.payload, frame, state) };
                match res {
                    Ok(sub_streamed) => streamed |= sub_streamed,
                    Err(err) => {
                        if streamed {
                            K::fence_stream();
                        }
                        return Err(err).location(loc!());
                    },
                }
            }
            Ok(streamed)
        },
    }
}

/// Decodes a validated set of pairwise-disjoint `tile_rects` in parallel.
///
/// # Safety
/// Caller must have validated `metadata` (`byte_len = total_pixels * 4`) and
/// verified every rect in `tile_rects` via [`validate_tile_rects`].
unsafe fn unfilter_tiles_parallel<'a>(
    decompressor: &mut ShardingDecompressor,
    metadata: BufferMetadata,
    byte_len: usize,
    tile_rects: &[TileRect],
    output_buf: &mut [u8],
    next_tile: impl Fn() -> Option<Result<Cow<'a, CompressedTile>>> + Sync,
) -> Result<()> {
    if output_buf.len() < byte_len {
        bail!("output_buf len {} < {byte_len}", output_buf.len());
    }

    let n_tiles = tile_rects.len();
    if n_tiles == 0 {
        if let Some(item) = next_tile() {
            item?;
            bail!("received unexpected tile for 0-tile frame");
        }
        return Ok(());
    }

    let stride_px = (metadata.stride as usize) / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    let aos: &mut [Vec4u8] = bytemuck::cast_slice_mut(&mut output_buf[..byte_len]);
    let frame = FrameRows {
        base: aos.as_mut_ptr(),
        stride_px,
    };

    // Every `tile_rects` entry was validated in-bounds and pairwise disjoint
    // upfront; an atomic slot per index rejects duplicate or out-of-range
    // `tile_idx` without mutex contention before any worker writes `frame`.
    let claimed: Vec<AtomicBool> = (0..n_tiles).map(|_| AtomicBool::new(false)).collect();
    let completed = AtomicUsize::new(0);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

    decompressor.pool.execute(n_tiles, |state| {
        let mut streamed_any = false;
        while let Some(item) = next_tile() {
            let res = (|| -> Result<bool> {
                let tile = item?;
                let idx = tile.tile_idx as usize;
                let Some(slot) = claimed.get(idx) else {
                    bail!("tile_idx {idx} out of range (n_tiles={n_tiles})");
                };
                if slot.swap(true, Ordering::AcqRel) {
                    bail!("duplicate tile_idx {idx}");
                }
                let rect = tile_rects[idx];
                // SAFETY: Caller validated `tile_rects` in-bounds and pairwise
                // disjoint, and `claimed[idx]` guarantees each rect is written
                // by at most one worker.
                unsafe {
                    if has_alpha {
                        unfilter_tile::<arch::Kernel, true>(rect, &tile.payload, &frame, state)
                    } else {
                        unfilter_tile::<arch::Kernel, false>(rect, &tile.payload, &frame, state)
                    }
                }
            })();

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
            arch::Kernel::fence_stream();
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    let done = completed.load(Ordering::Relaxed);
    if done != n_tiles {
        bail!("received {done} tiles, expected {n_tiles}");
    }
    Ok(())
}

pub struct ValidatedTileStream {
    stream: CompressedTileStream,
    byte_len: usize,
}

impl ValidatedTileStream {
    pub fn new(stream: CompressedTileStream) -> Result<Self> {
        let header = &stream.header;
        let total_pixels = header.metadata.validate().location(loc!())?;
        let byte_len = total_pixels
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
        let covered_pixels =
            validate_tile_rects(&header.tile_rects, width, height).location(loc!())?;
        if !header.incremental && covered_pixels != u64::from(width) * u64::from(height) {
            bail!(
                "non-incremental frame covers {covered_pixels} pixels, expected {width}x{height}",
            );
        }
        Ok(Self { stream, byte_len })
    }

    pub fn metadata(&self) -> BufferMetadata {
        self.stream.header.metadata
    }

    pub fn incremental_tile_rects(&self) -> Option<&[TileRect]> {
        self.stream
            .header
            .incremental
            .then_some(self.stream.header.tile_rects.as_slice())
    }
}

#[instrument(skip_all, level = "debug")]
pub fn decompress_and_unfilter_streaming(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
) -> Result<()> {
    let metadata = validated.stream.header.metadata;
    let tile_rects = &validated.stream.header.tile_rects;
    let tiles_rx = &validated.stream.tiles;
    // SAFETY: `ValidatedTileStream::new` validated `metadata` and `tile_rects`.
    unsafe {
        unfilter_tiles_parallel(
            decompressor,
            metadata,
            validated.byte_len,
            tile_rects,
            output_buf,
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
    let byte_len = total_pixels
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
            byte_len,
            &tiles.tile_rects,
            output_buf,
            || {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                (i < n_tiles).then(|| Ok(Cow::Borrowed(&tiles.tiles[i])))
            },
        )
    }
}

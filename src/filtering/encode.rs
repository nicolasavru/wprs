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

//! Fused 2D tile forward filtering and compression.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::ensure_len;
use crate::filtering::palette::TextSafeClass;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::ShadowRows;
use crate::filtering::phase_a::copy_rect_to_shadow;
use crate::filtering::phase_a::diff_and_update_worker;
use crate::filtering::phase_a::plan_incremental_scan;
use crate::filtering::phase_a::tile_quadrants;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::CompressorWorkerState;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::compress_bytes;
use crate::vec4u8::Vec4u8;

/// Minimum width and height (pixels) for a tile or sub-tile to use TurboJPEG
/// in [`CompressionMode::Hybrid`]; smaller regions stay lossless where JPEG
/// headers would bloat the payload.
const MIN_JPEG_DIM: usize = 16;

/// Selects the minimum-SAD row predictor (`0=None, 1=Sub, 2=Up, 3=SubUp`) for
/// `cur_raw` (using `prev_raw` when `ry > 0`), writes the winning filtered
/// bytes into `filt_row`, and returns the chosen 2-bit predictor tag.
#[inline(always)]
fn select_and_filter_row<K: AosKernel>(
    kernel: K,
    ry: usize,
    cur_raw: &[u8],
    prev_raw: &[u8],
    filt_row: &mut [u8],
    cand_row: &mut [u8],
) -> u8 {
    let row_b = cur_raw.len();
    let mut best_p = 0u8;
    let mut best_cost = kernel.sad_signed_bytes(cur_raw);

    if row_b <= TILE_W * 3 {
        // Common 2D tile path (`row_b <= 768 B`): evaluate candidates in L1d
        // stack buffers and copy only the single winner into `filt_row`.
        if best_cost == 0 {
            filt_row.copy_from_slice(cur_raw);
            return 0;
        }
        let mut cand_sub = [0u8; TILE_W * 3];
        let mut cand_up = [0u8; TILE_W * 3];
        let mut cand_su = [0u8; TILE_W * 3];

        let cost_sub = kernel.row_sub3_forward_sad(cur_raw, &mut cand_sub[..row_b]);
        if cost_sub < best_cost {
            best_cost = cost_sub;
            best_p = 1;
        }
        if ry > 0 && best_cost > 0 {
            let cost_up = kernel.row_up_forward_sad(cur_raw, prev_raw, &mut cand_up[..row_b]);
            if cost_up < best_cost {
                best_cost = cost_up;
                best_p = 2;
            }
            if best_cost > 0 {
                let cost_su =
                    kernel.row_subup3_forward_sad(cur_raw, prev_raw, &mut cand_su[..row_b]);
                if cost_su < best_cost {
                    best_p = 3;
                }
            }
        }
        let chosen = match best_p {
            0 => cur_raw,
            1 => &cand_sub[..row_b],
            2 => &cand_up[..row_b],
            _ => &cand_su[..row_b],
        };
        filt_row.copy_from_slice(chosen);
        return best_p;
    }

    // Wide `< 8`-row 1D strip path (`row_b > 768 B`): reuse worker heap scratch.
    filt_row.copy_from_slice(cur_raw);
    if best_cost == 0 {
        return 0;
    }
    let cost_sub = kernel.row_sub3_forward_sad(cur_raw, &mut cand_row[..row_b]);
    if cost_sub < best_cost {
        best_cost = cost_sub;
        best_p = 1;
        filt_row.copy_from_slice(&cand_row[..row_b]);
    }
    if ry > 0 && best_cost > 0 {
        let cost_up = kernel.row_up_forward_sad(cur_raw, prev_raw, &mut cand_row[..row_b]);
        if cost_up < best_cost {
            best_cost = cost_up;
            best_p = 2;
            filt_row.copy_from_slice(&cand_row[..row_b]);
        }
        if best_cost > 0 {
            let cost_su = kernel.row_subup3_forward_sad(cur_raw, prev_raw, &mut cand_row[..row_b]);
            if cost_su < best_cost {
                best_p = 3;
                filt_row.copy_from_slice(&cand_row[..row_b]);
            }
        }
    }
    best_p
}

fn try_encode_palette_leaf<const HAS_ALPHA: bool>(
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> Option<LeafPayload> {
    let (n_colors, packed_len) = state
        .palette
        .try_encode_2d::<HAS_ALPHA>(aos, stride_px, rect)?;
    if n_colors == 1 {
        return Some(LeafPayload::Solid(state.palette.palette[0].to_le_bytes()));
    }
    let pal_has_alpha = HAS_ALPHA
        && state.palette.palette[..n_colors]
            .iter()
            .any(|&c| (c >> 24) != 0xFF);
    let entry_bytes = if pal_has_alpha { 4 } else { 3 };
    let mut palette_bytes = Vec::with_capacity(n_colors * entry_bytes);
    for &c in &state.palette.palette[..n_colors] {
        let b = c.to_le_bytes();
        palette_bytes.extend_from_slice(if pal_has_alpha { &b[..] } else { &b[..3] });
    }
    let data = compress_bytes(
        &mut state.compressor,
        &mut state.zstd_scratch,
        &state.palette.packed[..packed_len],
    );
    Some(LeafPayload::Palette {
        has_alpha: pal_has_alpha,
        palette: palette_bytes,
        data,
    })
}

#[inline(always)]
fn encode_alpha_plane_with<K: AosKernel>(
    kernel: K,
    state: &mut CompressorWorkerState,
    tw: usize,
    th: usize,
) -> AlphaChannel {
    let n_px = tw * th;
    let raw_alpha = &state.raw_alpha[..n_px];
    match kernel.is_constant_plane(raw_alpha) {
        Some(0xFF) => AlphaChannel::Omitted,
        Some(a) => AlphaChannel::Constant(a),
        None => {
            ensure_len(&mut state.filt_alpha, TILE_PIXELS);
            kernel.row_sub1_forward(&raw_alpha[..tw], &mut state.filt_alpha[..tw]);
            for ry in 1..th {
                kernel.row_up_forward(
                    &raw_alpha[ry * tw..(ry + 1) * tw],
                    &raw_alpha[(ry - 1) * tw..ry * tw],
                    &mut state.filt_alpha[ry * tw..(ry + 1) * tw],
                );
            }
            match compress_bytes(
                &mut state.compressor,
                &mut state.zstd_scratch,
                &state.filt_alpha[..n_px],
            ) {
                EncodedBytes::Uncompressed(v) => AlphaChannel::Uncompressed(v),
                EncodedBytes::Zstd(v) => AlphaChannel::Zstd(v),
            }
        },
    }
}

struct EncodeAlphaPlane<'a> {
    state: &'a mut CompressorWorkerState,
    tw: usize,
    th: usize,
}

impl WithRowKernel for EncodeAlphaPlane<'_> {
    type Output = AlphaChannel;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> AlphaChannel {
        encode_alpha_plane_with(kernel, self.state, self.tw, self.th)
    }
}

#[inline(always)]
fn filter_aos_zstd_leaf_with<K: AosKernel, const HAS_ALPHA: bool>(
    kernel: K,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    assert!(tw * th > 0 && tw * th <= TILE_PIXELS);

    // Direct 3-byte `SubGreen(BGR)` AoS + per-row adaptive `{None, Sub, Up, SubUp}`
    // streamed through two L1d-resident row buffers (`raw_row_a`, `raw_row_b`).
    let row_b = tw * 3;
    let total_b = row_b * th;
    ensure_len(&mut state.raw_row_a, row_b);
    if th > 1 {
        ensure_len(&mut state.raw_row_b, row_b);
    }
    if row_b > TILE_W * 3 {
        ensure_len(&mut state.cand_row, row_b);
    }
    if HAS_ALPHA {
        ensure_len(&mut state.raw_alpha, TILE_PIXELS);
    }

    let mut predictors = vec![0u8; th.div_ceil(4)];
    let mut use_a = true;
    for ry in 0..th {
        let row_start = (y0 + ry) * stride_px + x0;
        let (_, after_start) = aos.split_at(row_start);
        let (row_ptr, _) = after_start.split_at(tw);

        let (cur_raw, prev_raw): (&mut [u8], &[u8]) = if use_a {
            (
                &mut state.raw_row_a[..row_b],
                &state.raw_row_b[..if ry > 0 { row_b } else { 0 }],
            )
        } else {
            (&mut state.raw_row_b[..row_b], &state.raw_row_a[..row_b])
        };

        if HAS_ALPHA {
            kernel.bgra_to_subgreen_bgr3::<true>(
                row_ptr,
                cur_raw,
                &mut state.raw_alpha[ry * tw..(ry + 1) * tw],
            );
        } else {
            kernel.bgra_to_subgreen_bgr3::<false>(row_ptr, cur_raw, &mut []);
        }

        let filt_row = &mut state.filt_bgr[ry * row_b..(ry + 1) * row_b];
        let best_p =
            select_and_filter_row(kernel, ry, cur_raw, prev_raw, filt_row, &mut state.cand_row);
        predictors[ry >> 2] |= best_p << ((ry & 3) * 2);
        use_a = !use_a;
    }

    let color = compress_bytes(
        &mut state.compressor,
        &mut state.zstd_scratch,
        &state.filt_bgr[..total_b],
    );
    let alpha = if HAS_ALPHA {
        encode_alpha_plane_with(kernel, state, tw, th)
    } else {
        AlphaChannel::Omitted
    };

    LeafPayload::AosZstd {
        predictors,
        color,
        alpha,
    }
}

struct FilterAosZstdLeaf<'a, 'b, const HAS_ALPHA: bool> {
    aos: BufferPointer<'b, Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    state: &'a mut CompressorWorkerState,
}

impl<const HAS_ALPHA: bool> WithRowKernel for FilterAosZstdLeaf<'_, '_, HAS_ALPHA> {
    type Output = LeafPayload;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> LeafPayload {
        filter_aos_zstd_leaf_with::<K, HAS_ALPHA>(
            kernel,
            self.aos,
            self.stride_px,
            self.rect,
            self.state,
        )
    }
}

fn filter_aos_zstd_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    tier.dispatch_out_of_line(FilterAosZstdLeaf::<HAS_ALPHA> {
        aos,
        stride_px,
        rect,
        state,
    })
}

fn filter_lossless_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    if let Some(leaf) = try_encode_palette_leaf::<HAS_ALPHA>(aos, stride_px, rect, state) {
        return leaf;
    }
    filter_aos_zstd_leaf::<HAS_ALPHA>(tier, aos, stride_px, rect, state)
}

fn encode_jpeg_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    quality: u8,
    subsamp: JpegSubsamp,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    assert!(n_px > 0 && n_px <= TILE_PIXELS);

    // Copy out of `wl_shm` via `BufferPointer` into owned L2-hot worker memory
    // before passing `&[u8]` to TurboJPEG (preserves SIGBUS / aliasing safety).
    ensure_len(&mut state.jpeg_pixels, n_px * 4);
    if HAS_ALPHA {
        ensure_len(&mut state.raw_alpha, TILE_PIXELS);
    }
    for ry in 0..th {
        let row_start = (y0 + ry) * stride_px + x0;
        let (_, after_start) = aos.split_at(row_start);
        let (row_ptr, _) = after_start.split_at(tw);
        let dst_row: &mut [Vec4u8] =
            bytemuck::cast_slice_mut(&mut state.jpeg_pixels[ry * tw * 4..(ry + 1) * tw * 4]);
        row_ptr.copy_to_nonoverlapping(dst_row);
        if HAS_ALPHA {
            let alpha_row = &mut state.raw_alpha[ry * tw..(ry + 1) * tw];
            for (dst_a, px) in alpha_row.iter_mut().zip(dst_row.iter()) {
                *dst_a = px.3;
            }
        }
    }

    let data = state
        .compress_jpeg(tw, th, quality, subsamp)
        .expect("turbojpeg compression failed for valid tile");
    let alpha = if HAS_ALPHA {
        tier.dispatch(EncodeAlphaPlane { state, tw, th })
    } else {
        AlphaChannel::Omitted
    };
    LeafPayload::Jpeg { data, alpha }
}

fn filter_hybrid_tile<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    quality: u8,
    subsamp: JpegSubsamp,
    state: &mut CompressorWorkerState,
) -> TilePayload {
    let tw = rect.w as usize;
    let th = rect.h as usize;

    // Small/thin tiles (`< 16` px in either dimension, including `< 8`-row 1D
    // strips) always stay lossless where JPEG headers would bloat the payload.
    if tw < MIN_JPEG_DIM || th < MIN_JPEG_DIM {
        return TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
            tier, aos, stride_px, rect, state,
        ));
    }

    // Fast path: if the whole tile fits in `<= 256` unique colors, every
    // quadrant is guaranteed `TextSafe` — emit the encoded `Solid`/`Palette`
    // leaf directly without re-scanning.
    if let Some(leaf) = try_encode_palette_leaf::<HAS_ALPHA>(aos, stride_px, rect, state) {
        return TilePayload::Leaf(leaf);
    }

    // Non-splittable (`<= 128x128`): classify directly (`try_encode_palette_leaf`
    // already ran above, so `TextSafe` goes straight to `AosZstd`).
    if tw <= SUBTILE_W && th <= SUBTILE_H {
        return TilePayload::Leaf(
            if state
                .palette
                .classify_text_safe(aos, stride_px, rect)
                .is_text_safe()
            {
                filter_aos_zstd_leaf::<HAS_ALPHA>(tier, aos, stride_px, rect, state)
            } else {
                encode_jpeg_leaf::<HAS_ALPHA>(tier, aos, stride_px, rect, quality, subsamp, state)
            },
        );
    }

    // Splittable (`> 128` wide or tall): classify each `128x128` quadrant and
    // merge uniform tiles into a single leaf or emit a non-recursive `Split`.
    let (quads, n_quads) = tile_quadrants(rect);
    let mut classes = [TextSafeClass::Photo; 4];
    let mut text_safe_count = 0usize;
    for q in 0..n_quads {
        let cls = state.palette.classify_text_safe(aos, stride_px, quads[q]);
        classes[q] = cls;
        text_safe_count += usize::from(cls.is_text_safe());
    }

    if text_safe_count == n_quads {
        TilePayload::Leaf(filter_aos_zstd_leaf::<HAS_ALPHA>(
            tier, aos, stride_px, rect, state,
        ))
    } else if text_safe_count == 0 {
        TilePayload::Leaf(encode_jpeg_leaf::<HAS_ALPHA>(
            tier, aos, stride_px, rect, quality, subsamp, state,
        ))
    } else {
        let mut sub_tiles = Vec::with_capacity(n_quads);
        for q in 0..n_quads {
            let qrect = quads[q];
            let payload = match classes[q] {
                TextSafeClass::PaletteCandidate => {
                    filter_lossless_leaf::<HAS_ALPHA>(tier, aos, stride_px, qrect, state)
                },
                TextSafeClass::DominantBg => {
                    filter_aos_zstd_leaf::<HAS_ALPHA>(tier, aos, stride_px, qrect, state)
                },
                TextSafeClass::Photo => {
                    if (qrect.w as usize) < MIN_JPEG_DIM || (qrect.h as usize) < MIN_JPEG_DIM {
                        filter_aos_zstd_leaf::<HAS_ALPHA>(tier, aos, stride_px, qrect, state)
                    } else {
                        encode_jpeg_leaf::<HAS_ALPHA>(
                            tier, aos, stride_px, qrect, quality, subsamp, state,
                        )
                    }
                },
            };
            sub_tiles.push(SubTile {
                rect: qrect,
                payload,
            });
        }
        TilePayload::Split(sub_tiles)
    }
}

fn filter_tile<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    mode: CompressionMode,
    state: &mut CompressorWorkerState,
) -> TilePayload {
    match mode {
        CompressionMode::Lossless => TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
            tier, aos, stride_px, rect, state,
        )),
        CompressionMode::Hybrid { quality, subsamp } => {
            filter_hybrid_tile::<HAS_ALPHA>(tier, aos, stride_px, rect, quality, subsamp, state)
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_and_compress_full_streaming_with_tier(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    shadow_out: Option<&mut Vec<u8>>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) {
    assert!(data.len().is_multiple_of(4));
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    mode.validate()
        .expect("server passed invalid CompressionMode");
    let byte_len = total_pixels * 4;
    assert!(data.len() >= byte_len);

    let stride = metadata.stride as usize;
    let stride_px = stride / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    let tile_rects: Vec<TileRect> = plan_incremental_scan(&metadata, None)
        .expect("full-frame tile plan cannot fail")
        .1
        .into_iter()
        .map(BaseScanEntry::rect)
        .collect();
    let n_tiles = tile_rects.len();
    let rects_for_workers = tile_rects.clone();

    let shadow_rows = shadow_out.map(|shadow| {
        if shadow.len() < byte_len {
            shadow.resize(byte_len, 0);
        } else {
            shadow.truncate(byte_len);
            if shadow.capacity() > byte_len.saturating_mul(2) {
                shadow.shrink_to(byte_len);
            }
        }
        ShadowRows {
            base: shadow.as_mut_ptr(),
            stride,
        }
    });

    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata,
        incremental: false,
        tile_rects,
    };
    on_stream_ready(StreamingCompressedTiles {
        header,
        tiles: tiles_rx,
    });

    // SAFETY: Vec4u8 is a repr(C, packed) wrapper around [u8; 4].
    let aos = unsafe { data.cast::<Vec4u8>() };
    let next_tile = AtomicUsize::new(0);
    compressor.pool.execute(n_tiles, |state| {
        let mut disconnected = false;
        loop {
            let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
            if tile_idx >= n_tiles {
                break;
            }
            let rect = rects_for_workers[tile_idx];
            let shadow_ptr;
            let encode_aos = if let Some(shadow) = &shadow_rows {
                // SAFETY: `rects_for_workers` are pairwise disjoint and in-bounds,
                // and each `tile_idx` is claimed once.
                unsafe { copy_rect_to_shadow(data, shadow, stride, rect) };
                if disconnected {
                    continue;
                }
                shadow_ptr = shadow.base.cast_const().cast::<Vec4u8>();
                // SAFETY: `shadow.base` is valid for `total_pixels` `Vec4u8`s and
                // this worker holds exclusive access to `rect`'s pixels after the
                // `&mut [u8]` row writes in `copy_rect_to_shadow` ended.
                unsafe { BufferPointer::new(&shadow_ptr, total_pixels) }
            } else {
                aos
            };
            let payload = if has_alpha {
                filter_tile::<true>(tier, encode_aos, stride_px, rect, mode, state)
            } else {
                filter_tile::<false>(tier, encode_aos, stride_px, rect, mode, state)
            };

            if tiles_tx
                .send(CompressedTile {
                    tile_idx: tile_idx as u32,
                    payload,
                })
                .is_err()
            {
                if shadow_rows.is_some() {
                    disconnected = true;
                } else {
                    break;
                }
            }
        }
    });
}

/// Streams a full (`incremental = false`) frame covering the entire buffer.
/// When `shadow_out` is `Some`, each worker copies its tile from `data` into
/// `shadow_out` and encodes from that L2-hot copy so `shadow_out` always
/// matches the transmitted pixels even if shared memory mutates concurrently.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub fn filter_and_compress_full_streaming(
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    shadow_out: Option<&mut Vec<u8>>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) {
    filter_and_compress_full_streaming_with_tier(
        arch::Tier::detect(),
        data,
        client,
        surface,
        metadata,
        mode,
        shadow_out,
        compressor,
        on_stream_ready,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_and_compress_incremental_streaming_with_tier(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut [u8],
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) -> Vec<TileRect> {
    assert!(data.len().is_multiple_of(4));
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    mode.validate()
        .expect("server passed invalid CompressionMode");
    let byte_len = total_pixels * 4;
    assert!(data.len() >= byte_len);
    assert!(shadow.len() >= byte_len);

    let (sub_bands, base_entries, total_slots) =
        plan_incremental_scan(&metadata, bands).expect("server generated invalid row bands");
    if sub_bands.is_empty() {
        return Vec::new();
    }

    let width = metadata.width as usize;
    let stride = metadata.stride as usize;
    let stride_px = stride / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    let n_qx = width.div_ceil(SUBTILE_W);
    let n_sub = sub_bands.len();
    let dirty_flags: Vec<AtomicBool> = (0..total_slots).map(|_| AtomicBool::new(false)).collect();
    // SAFETY: Vec4u8 is a repr(C, packed) wrapper around [u8; 4].
    let aos = unsafe { data.cast::<Vec4u8>() };

    // Phase A: parallel linear horizontal-band dirty scan + shadow update.
    {
        let shadow_rows = ShadowRows {
            base: shadow.as_mut_ptr(),
            stride,
        };
        let next_sub = AtomicUsize::new(0);
        compressor.pool.execute(n_sub, |_| {
            // SAFETY: `sub_bands` cover disjoint regions in `shadow`.
            unsafe {
                diff_and_update_worker(
                    tier,
                    has_alpha,
                    data,
                    aos,
                    &shadow_rows,
                    width,
                    stride,
                    stride_px,
                    n_qx,
                    &sub_bands,
                    &dirty_flags,
                    &next_sub,
                );
            }
        });
    }

    let mut dirty_tiles = Vec::new();
    for entry in &base_entries {
        match *entry {
            BaseScanEntry::Strip1D { rect, slot_idx } => {
                if dirty_flags[slot_idx].load(Ordering::Relaxed) {
                    dirty_tiles.push(rect);
                }
            },
            BaseScanEntry::Tile2D {
                rect,
                quad_slots,
                n_quads,
            } => {
                let mut mask = 0u8;
                for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                    if dirty_flags[slot].load(Ordering::Relaxed) {
                        mask |= 1u8 << q;
                    }
                }
                if mask == 0 {
                    continue;
                }
                let all_mask = (1u8 << n_quads) - 1;
                if mask == all_mask {
                    dirty_tiles.push(rect);
                } else {
                    let (quads, _) = tile_quadrants(rect);
                    for (q, &quad) in quads[..n_quads].iter().enumerate() {
                        if (mask & (1u8 << q)) != 0 {
                            dirty_tiles.push(quad);
                        }
                    }
                }
            },
        }
    }

    if dirty_tiles.is_empty() {
        return dirty_tiles;
    }

    // Phase B: stream dirty tiles encoded directly from the updated `shadow`
    // buffer so transmitted pixels are guaranteed consistent with `shadow`.
    let n_tiles = dirty_tiles.len();
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata,
        incremental: true,
        tile_rects: dirty_tiles.clone(),
    };
    on_stream_ready(StreamingCompressedTiles {
        header,
        tiles: tiles_rx,
    });

    let shadow_ptr = shadow.as_ptr().cast::<Vec4u8>();
    // SAFETY: `shadow` has length `>= total_pixels * 4`, Phase A workers have
    // joined, and `Vec4u8` is `repr(C, packed)` with alignment 1.
    let shadow_aos = unsafe { BufferPointer::new(&shadow_ptr, total_pixels) };
    let next_tile = AtomicUsize::new(0);
    compressor.pool.execute(n_tiles, |state| {
        loop {
            let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
            if tile_idx >= n_tiles {
                break;
            }
            let rect = dirty_tiles[tile_idx];
            let payload = if has_alpha {
                filter_tile::<true>(tier, shadow_aos, stride_px, rect, mode, state)
            } else {
                filter_tile::<false>(tier, shadow_aos, stride_px, rect, mode, state)
            };

            if tiles_tx
                .send(CompressedTile {
                    tile_idx: tile_idx as u32,
                    payload,
                })
                .is_err()
            {
                break;
            }
        }
    });

    dirty_tiles
}

/// Diffs `data` against `shadow` across `bands` (or the full frame when `bands`
/// is `None`), updates `shadow` for every changed `128x128` quadrant or
/// `< 8`-row 1D strip, and streams only the dirty tiles (`incremental = true`)
/// from `shadow`.
///
/// Returns the transmitted dirty [`TileRect`]s in deterministic raster order.
/// When no pixels changed, returns an empty `Vec` without invoking
/// `on_stream_ready`.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub fn filter_and_compress_incremental_streaming(
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut [u8],
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) -> Vec<TileRect> {
    filter_and_compress_incremental_streaming_with_tier(
        arch::Tier::detect(),
        data,
        client,
        surface,
        metadata,
        mode,
        bands,
        shadow,
        compressor,
        on_stream_ready,
    )
}

#[instrument(skip_all, level = "debug")]
pub fn filter_and_compress(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    compressor: &mut ShardingCompressor,
) -> CompressedTiles {
    let mut streaming_opt = None;
    filter_and_compress_full_streaming(
        data,
        ClientId(0),
        WlSurfaceId(0),
        metadata,
        mode,
        None,
        compressor,
        |streaming| {
            streaming_opt = Some(streaming);
        },
    );
    let streaming = streaming_opt.unwrap();
    let tile_rects = streaming.header.tile_rects;
    let mut tiles: Vec<CompressedTile> = streaming.tiles.into_iter().collect();
    tiles.sort_by_key(|t| t.tile_idx);
    CompressedTiles {
        metadata,
        tile_rects,
        tiles,
    }
}

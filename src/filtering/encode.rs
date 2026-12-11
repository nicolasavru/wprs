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

use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::ensure_len;
use crate::filtering::partition_tiles;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::StreamingCompressedTiles;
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

/// Selects the minimum-SAD row predictor (`0=None, 1=Sub, 2=Up, 3=SubUp`) for
/// `cur_raw` (using `prev_raw` when `ry > 0`), writes the winning filtered
/// bytes into `filt_row`, and returns the chosen 2-bit predictor tag.
#[inline]
fn select_and_filter_row<K: RowKernel>(
    ry: usize,
    cur_raw: &[u8],
    prev_raw: &[u8],
    filt_row: &mut [u8],
    cand_row: &mut [u8],
) -> u8 {
    let row_b = cur_raw.len();
    let mut best_p = 0u8;
    let mut best_cost = K::sad_signed_bytes(cur_raw);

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

        let cost_sub = K::row_sub3_forward_sad(cur_raw, &mut cand_sub[..row_b]);
        if cost_sub < best_cost {
            best_cost = cost_sub;
            best_p = 1;
        }
        if ry > 0 && best_cost > 0 {
            let cost_up = K::row_up_forward_sad(cur_raw, prev_raw, &mut cand_up[..row_b]);
            if cost_up < best_cost {
                best_cost = cost_up;
                best_p = 2;
            }
            if best_cost > 0 {
                let cost_su = K::row_subup3_forward_sad(cur_raw, prev_raw, &mut cand_su[..row_b]);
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
    let cost_sub = K::row_sub3_forward_sad(cur_raw, &mut cand_row[..row_b]);
    if cost_sub < best_cost {
        best_cost = cost_sub;
        best_p = 1;
        filt_row.copy_from_slice(&cand_row[..row_b]);
    }
    if ry > 0 && best_cost > 0 {
        let cost_up = K::row_up_forward_sad(cur_raw, prev_raw, &mut cand_row[..row_b]);
        if cost_up < best_cost {
            best_cost = cost_up;
            best_p = 2;
            filt_row.copy_from_slice(&cand_row[..row_b]);
        }
        if best_cost > 0 {
            let cost_su = K::row_subup3_forward_sad(cur_raw, prev_raw, &mut cand_row[..row_b]);
            if cost_su < best_cost {
                best_p = 3;
                filt_row.copy_from_slice(&cand_row[..row_b]);
            }
        }
    }
    best_p
}

fn filter_tile<K: RowKernel, const HAS_ALPHA: bool>(
    aos: BufferPointer<Vec4u8>,
    stride_px: usize,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> CompressedTile {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    debug_assert!(n_px > 0 && n_px <= TILE_PIXELS);

    if let Some((n_colors, packed_len)) = state
        .palette
        .try_encode_2d::<HAS_ALPHA>(aos, stride_px, rect)
    {
        if n_colors == 1 {
            let px = state.palette.palette[0].to_le_bytes();
            return CompressedTile {
                rect,
                payload: TilePayload::Solid(px),
            };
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
        return CompressedTile {
            rect,
            payload: TilePayload::Palette {
                has_alpha: pal_has_alpha,
                palette: palette_bytes,
                data,
            },
        };
    }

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
            K::bgra_to_subgreen_bgr3::<true>(
                row_ptr,
                cur_raw,
                &mut state.raw_alpha[ry * tw..(ry + 1) * tw],
            );
        } else {
            K::bgra_to_subgreen_bgr3::<false>(row_ptr, cur_raw, &mut []);
        }

        let filt_row = &mut state.filt_bgr[ry * row_b..(ry + 1) * row_b];
        let best_p =
            select_and_filter_row::<K>(ry, cur_raw, prev_raw, filt_row, &mut state.cand_row);
        predictors[ry >> 2] |= best_p << ((ry & 3) * 2);
        use_a = !use_a;
    }

    let color = compress_bytes(
        &mut state.compressor,
        &mut state.zstd_scratch,
        &state.filt_bgr[..total_b],
    );

    let alpha = if !HAS_ALPHA {
        AlphaChannel::Omitted
    } else {
        let raw_alpha = &state.raw_alpha[..n_px];
        match K::is_constant_plane(raw_alpha) {
            Some(0xFF) => AlphaChannel::Omitted,
            Some(a) => AlphaChannel::Constant(a),
            None => {
                ensure_len(&mut state.filt_alpha, TILE_PIXELS);
                K::row_sub1_forward(&raw_alpha[..tw], &mut state.filt_alpha[..tw]);
                for ry in 1..th {
                    K::row_up_forward(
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
    };

    CompressedTile {
        rect,
        payload: TilePayload::AosZstd {
            predictors,
            color,
            alpha,
        },
    }
}

#[instrument(skip_all, level = "debug")]
pub fn filter_and_compress_streaming(
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    bands: Option<Vec<RowBand>>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) {
    assert!(data.len().is_multiple_of(4));
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    assert!(data.len() >= total_pixels * 4);
    // SAFETY: Vec4u8 is a repr(C, packed) wrapper around [u8; 4].
    let aos = unsafe { data.cast::<Vec4u8>() };
    let stride_px = (metadata.stride as usize) / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();

    let tile_rects =
        partition_tiles(&metadata, bands.as_deref()).expect("server generated invalid row bands");
    let n_tiles = tile_rects.len();

    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata,
        n_tiles: n_tiles as u32,
        bands,
    };
    on_stream_ready(StreamingCompressedTiles {
        header,
        tiles: tiles_rx,
    });

    let next_tile = AtomicUsize::new(0);
    compressor.pool.execute(n_tiles, |state| {
        loop {
            let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
            if tile_idx >= n_tiles {
                break;
            }
            let rect = tile_rects[tile_idx];
            let tile = if has_alpha {
                filter_tile::<arch::Kernel, true>(aos, stride_px, rect, state)
            } else {
                filter_tile::<arch::Kernel, false>(aos, stride_px, rect, state)
            };

            if tiles_tx.send(tile).is_err() {
                break;
            }
        }
    });
}

#[instrument(skip_all, level = "debug")]
pub fn filter_and_compress(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    compressor: &mut ShardingCompressor,
) -> CompressedTiles {
    let mut streaming_opt = None;
    filter_and_compress_streaming(
        data,
        ClientId(0),
        WlSurfaceId(0),
        metadata,
        None,
        compressor,
        |streaming| {
            streaming_opt = Some(streaming);
        },
    );
    let mut tiles: Vec<CompressedTile> = streaming_opt.unwrap().tiles.into_iter().collect();
    tiles.sort_by_key(|t| (t.rect.y, t.rect.x));
    CompressedTiles { metadata, tiles }
}

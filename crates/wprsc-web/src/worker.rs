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

//! Stateless/reusable per-tile `speshka` decoding for parallel Web Worker
//! pools (`SharedArrayBuffer`) and binary tile-job packing/unpacking.

use std::io::Cursor;
use std::num::NonZeroUsize;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use speshka::filtering::decompress_and_unfilter;
use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use speshka::format::CompressedTile;
use speshka::format::CompressedTiles;
use speshka::format::LeafPayload;
use speshka::format::SubTile;
use speshka::format::TILE_PIXELS;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::sharding_compression::ShardingDecompressor;

/// Fixed 9-byte binary header for one worker tile job:
/// `[w: u32 LE][h: u32 LE][format: u8]`.
const WORKER_TILE_JOB_HEADER_LEN: usize = 9;

/// Fixed 20-byte header for each packed worker job inside a batch:
/// `[tile_idx: u32 LE][x: u32 LE][y: u32 LE][w: u32 LE][h: u32 LE][payload_len: u32 LE]` -> 24 bytes.
const BATCH_JOB_ENTRY_HEADER_LEN: usize = 24;

/// Fixed 20-byte header for each decoded tile returned by workers to main thread:
/// `[tile_idx: u32 LE][x: u32 LE][y: u32 LE][w: u32 LE][h: u32 LE]` followed by `w * h * 4` BGRA bytes.
const DECODED_TILE_HEADER_LEN: usize = 20;

/// Returns `true` when `tile` is expensive enough to benefit from Web Worker
/// parallelism (`AosZstd`, `Palette`, `Jpeg`, or `Split`, excluding `Solid` and
/// `CacheHit`).
pub fn is_worker_offload_candidate(tile: &CompressedTile) -> bool {
    match &tile.payload {
        TilePayload::CacheHit(_) => false,
        TilePayload::Leaf(LeafPayload::Solid(_)) => false,
        TilePayload::Leaf(
            LeafPayload::Palette { .. } | LeafPayload::AosZstd { .. } | LeafPayload::Jpeg { .. },
        )
        | TilePayload::Split(_) => true,
    }
}

/// Returns a cloned [`TilePayload`] with any `Split` sub-tile rects normalized
/// to origin `(0, 0)` relative to `rect`.
fn normalize_payload_for_worker(payload: &TilePayload, rect: TileRect) -> Result<TilePayload> {
    match payload {
        TilePayload::Leaf(leaf) => Ok(TilePayload::Leaf(leaf.clone())),
        TilePayload::Split(subs) => {
            let mut normalized = Vec::with_capacity(subs.len());
            for sub in subs {
                let rel_x = sub
                    .rect
                    .x
                    .checked_sub(rect.x)
                    .context("SubTile x precedes parent tile origin.")?;
                let rel_y = sub
                    .rect
                    .y
                    .checked_sub(rect.y)
                    .context("SubTile y precedes parent tile origin.")?;
                normalized.push(SubTile {
                    rect: TileRect {
                        x: rel_x,
                        y: rel_y,
                        w: sub.rect.w,
                        h: sub.rect.h,
                    },
                    payload: sub.payload.clone(),
                });
            }
            Ok(TilePayload::Split(normalized))
        },
        TilePayload::CacheHit(_) => bail!("CacheHit tiles cannot be offloaded to a worker."),
    }
}

/// Encodes one non-`CacheHit` [`CompressedTile`] into a self-contained binary
/// worker job payload decodable by [`TileDecodeWorker::decode_tile_job`].
pub fn encode_worker_tile_job(
    tile: &CompressedTile,
    rect: TileRect,
    format: BufferFormat,
) -> Result<Vec<u8>> {
    let _ = rect.checked_pixels().context("Invalid worker tile rect.")?;
    let payload = normalize_payload_for_worker(&tile.payload, rect)?;
    let local_rect = TileRect {
        x: 0,
        y: 0,
        w: rect.w,
        h: rect.h,
    };
    let standalone = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload,
    };
    let mut out = Vec::with_capacity(WORKER_TILE_JOB_HEADER_LEN + 256);
    out.extend_from_slice(&rect.w.to_le_bytes());
    out.extend_from_slice(&rect.h.to_le_bytes());
    out.push(u8::from(format));
    standalone
        .write_framed(local_rect, format.has_alpha(), &mut out)
        .context("Failed to frame worker tile job.")?;
    Ok(out)
}

/// Packs all non-`CacheHit` tiles of a frame into a single contiguous binary
/// buffer for zero-copy transfer to the browser Web Worker pool:
/// `[count: u32 LE]` followed by `count` entries of
/// `[tile_idx: u32 LE][x: u32 LE][y: u32 LE][w: u32 LE][h: u32 LE][job_len: u32 LE][job_bytes]`.
pub fn pack_worker_tile_batch(
    tile_rects: &[TileRect],
    tiles: &[CompressedTile],
    format: BufferFormat,
) -> Result<(usize, Vec<u8>)> {
    let non_hit_count = tiles
        .iter()
        .filter(|t| !matches!(t.payload, TilePayload::CacheHit(_)))
        .count();
    let mut batch = Vec::with_capacity(4 + non_hit_count * 256);
    batch.extend_from_slice(&(non_hit_count as u32).to_le_bytes());
    let mut job_buf = Vec::new();
    for tile in tiles {
        if matches!(tile.payload, TilePayload::CacheHit(_)) {
            continue;
        }
        let &rect = tile_rects
            .get(tile.tile_idx as usize)
            .with_context(|| format!("Tile index {} out of bounds.", tile.tile_idx))?;
        let job = encode_worker_tile_job(tile, rect, format)?;
        job_buf.clear();
        job_buf.extend_from_slice(&job);
        batch.extend_from_slice(&tile.tile_idx.to_le_bytes());
        batch.extend_from_slice(&rect.x.to_le_bytes());
        batch.extend_from_slice(&rect.y.to_le_bytes());
        batch.extend_from_slice(&rect.w.to_le_bytes());
        batch.extend_from_slice(&rect.h.to_le_bytes());
        batch.extend_from_slice(&(job_buf.len() as u32).to_le_bytes());
        batch.extend_from_slice(&job_buf);
    }
    Ok((non_hit_count, batch))
}

/// Unpacks a batch created by [`pack_worker_tile_batch`] into `(tile_idx, rect, job_slice)`
/// items. Used both by tests and by worker-side batch helpers.
pub fn parse_worker_tile_batch(batch: &[u8]) -> Result<Vec<(u32, TileRect, &[u8])>> {
    if batch.len() < 4 {
        bail!("Worker tile batch truncated: missing count.");
    }
    let count = u32::from_le_bytes([batch[0], batch[1], batch[2], batch[3]]) as usize;
    let mut pos = 4usize;
    let mut items = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        if pos + BATCH_JOB_ENTRY_HEADER_LEN > batch.len() {
            bail!("Worker tile batch truncated at entry header.");
        }
        let tile_idx =
            u32::from_le_bytes([batch[pos], batch[pos + 1], batch[pos + 2], batch[pos + 3]]);
        let x = u32::from_le_bytes([
            batch[pos + 4],
            batch[pos + 5],
            batch[pos + 6],
            batch[pos + 7],
        ]);
        let y = u32::from_le_bytes([
            batch[pos + 8],
            batch[pos + 9],
            batch[pos + 10],
            batch[pos + 11],
        ]);
        let w = u32::from_le_bytes([
            batch[pos + 12],
            batch[pos + 13],
            batch[pos + 14],
            batch[pos + 15],
        ]);
        let h = u32::from_le_bytes([
            batch[pos + 16],
            batch[pos + 17],
            batch[pos + 18],
            batch[pos + 19],
        ]);
        let job_len = u32::from_le_bytes([
            batch[pos + 20],
            batch[pos + 21],
            batch[pos + 22],
            batch[pos + 23],
        ]) as usize;
        pos += BATCH_JOB_ENTRY_HEADER_LEN;
        let end = pos
            .checked_add(job_len)
            .context("Worker tile batch entry length overflow.")?;
        if end > batch.len() {
            bail!("Worker tile batch truncated at entry payload.");
        }
        items.push((tile_idx, TileRect { x, y, w, h }, &batch[pos..end]));
        pos = end;
    }
    if pos != batch.len() {
        bail!(
            "Worker tile batch has {} trailing bytes.",
            batch.len() - pos
        );
    }
    Ok(items)
}

/// Blits packed worker-decoded tiles (`[count: u32 LE] ([tile_idx, x, y, w, h][bgra])*`)
/// into `dst` (row stride `dst_stride` bytes), validating bounds against
/// `expected_rects` and returning the number of tiles applied.
pub fn blit_decoded_tile_batch(
    decoded_batch: &[u8],
    expected_rects: &[TileRect],
    dst: &mut [u8],
    dst_width: u32,
    dst_height: u32,
    dst_stride: usize,
) -> Result<usize> {
    if decoded_batch.len() < 4 {
        bail!("Decoded worker tile batch truncated: missing count.");
    }
    let count = u32::from_le_bytes([
        decoded_batch[0],
        decoded_batch[1],
        decoded_batch[2],
        decoded_batch[3],
    ]) as usize;
    let mut pos = 4usize;
    for _ in 0..count {
        if pos + DECODED_TILE_HEADER_LEN > decoded_batch.len() {
            bail!("Decoded worker tile batch truncated at tile header.");
        }
        let tile_idx = u32::from_le_bytes([
            decoded_batch[pos],
            decoded_batch[pos + 1],
            decoded_batch[pos + 2],
            decoded_batch[pos + 3],
        ]) as usize;
        let x = u32::from_le_bytes([
            decoded_batch[pos + 4],
            decoded_batch[pos + 5],
            decoded_batch[pos + 6],
            decoded_batch[pos + 7],
        ]);
        let y = u32::from_le_bytes([
            decoded_batch[pos + 8],
            decoded_batch[pos + 9],
            decoded_batch[pos + 10],
            decoded_batch[pos + 11],
        ]);
        let w = u32::from_le_bytes([
            decoded_batch[pos + 12],
            decoded_batch[pos + 13],
            decoded_batch[pos + 14],
            decoded_batch[pos + 15],
        ]);
        let h = u32::from_le_bytes([
            decoded_batch[pos + 16],
            decoded_batch[pos + 17],
            decoded_batch[pos + 18],
            decoded_batch[pos + 19],
        ]);
        pos += DECODED_TILE_HEADER_LEN;

        let &expected = expected_rects
            .get(tile_idx)
            .with_context(|| format!("Decoded tile_idx {tile_idx} out of bounds."))?;
        let rect = TileRect { x, y, w, h };
        if rect != expected {
            bail!("Decoded tile {tile_idx} rect {rect:?} != expected {expected:?}.");
        }
        let pixels = rect
            .validate_in_bounds(dst_width, dst_height)
            .context("Decoded tile rect out of surface bounds.")?;
        let byte_len = pixels * 4;
        let end = pos
            .checked_add(byte_len)
            .context("Decoded tile payload length overflow.")?;
        if end > decoded_batch.len() {
            bail!("Decoded worker tile batch truncated at pixel payload.");
        }
        let tile_pixels = &decoded_batch[pos..end];
        let row_bytes = (w as usize) * 4;
        let x_bytes = (x as usize) * 4;
        for ry in 0..(h as usize) {
            let src_row = &tile_pixels[ry * row_bytes..(ry + 1) * row_bytes];
            let dst_off = ((y as usize) + ry) * dst_stride + x_bytes;
            dst[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
        }
        pos = end;
    }
    if pos != decoded_batch.len() {
        bail!(
            "Decoded worker tile batch has {} trailing bytes.",
            decoded_batch.len() - pos
        );
    }
    Ok(count)
}

/// Encodes one decoded tile header + pixels onto `out` in the format consumed
/// by [`blit_decoded_tile_batch`].
pub fn append_decoded_tile_entry(out: &mut Vec<u8>, tile_idx: u32, rect: TileRect, pixels: &[u8]) {
    out.extend_from_slice(&tile_idx.to_le_bytes());
    out.extend_from_slice(&rect.x.to_le_bytes());
    out.extend_from_slice(&rect.y.to_le_bytes());
    out.extend_from_slice(&rect.w.to_le_bytes());
    out.extend_from_slice(&rect.h.to_le_bytes());
    out.extend_from_slice(pixels);
}

/// Reusable pure-Rust single-tile `speshka` decoder designed to live inside a
/// browser Web Worker (one WASM instance per worker).
pub struct TileDecodeWorker {
    decompressor: ShardingDecompressor,
    output_pixels: Vec<u8>,
}

impl TileDecodeWorker {
    /// Creates a new reusable pure-Rust worker decoder.
    pub fn new() -> Result<Self> {
        Ok(Self {
            decompressor: ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN)
                .context("Failed to initialize pure-Rust TileDecodeWorker.")?,
            output_pixels: Vec::with_capacity(TILE_PIXELS * 4),
        })
    }

    /// Decodes a binary tile job produced by [`encode_worker_tile_job`] into an
    /// internal tightly packed BGRA8 buffer and returns `(w, h, pixels)`.
    pub fn decode_tile_job(&mut self, job_bytes: &[u8]) -> Result<(u32, u32, &[u8])> {
        if job_bytes.len() < WORKER_TILE_JOB_HEADER_LEN {
            bail!("Worker tile job truncated.");
        }
        let w = u32::from_le_bytes([job_bytes[0], job_bytes[1], job_bytes[2], job_bytes[3]]);
        let h = u32::from_le_bytes([job_bytes[4], job_bytes[5], job_bytes[6], job_bytes[7]]);
        let format = BufferFormat::try_from(job_bytes[8])
            .map_err(|_| anyhow::anyhow!("Invalid BufferFormat tag {}.", job_bytes[8]))?;
        let rect = TileRect { x: 0, y: 0, w, h };
        let pixels = rect
            .checked_pixels()
            .context("Invalid worker tile dimensions.")?;
        let stride = (w as usize)
            .checked_mul(4)
            .context("Worker tile stride overflow.")?;
        let metadata = BufferMetadata {
            width: i32::try_from(w).context("Worker tile width exceeds i32.")?,
            height: i32::try_from(h).context("Worker tile height exceeds i32.")?,
            stride: i32::try_from(stride).context("Worker tile stride exceeds i32.")?,
            format,
        };
        let tile_rects = [rect];
        let mut cursor = Cursor::new(&job_bytes[WORKER_TILE_JOB_HEADER_LEN..]);
        let tile = CompressedTile::read_framed(&tile_rects, format.has_alpha(), &mut cursor)
            .context("Failed to parse worker CompressedTile.")?;
        if (cursor.position() as usize) != job_bytes.len() - WORKER_TILE_JOB_HEADER_LEN {
            bail!("Trailing bytes in worker tile job.");
        }
        if tile.cache_put.is_some() || matches!(tile.payload, TilePayload::CacheHit(_)) {
            bail!("Worker tile job must not carry cache metadata.");
        }

        let byte_len = pixels * 4;
        if self.output_pixels.len() < byte_len {
            self.output_pixels.resize(byte_len, 0);
        }
        let compressed = CompressedTiles {
            metadata,
            tile_rects: vec![rect],
            tiles: vec![tile],
        };
        decompress_and_unfilter(
            &compressed,
            &mut self.decompressor,
            &mut self.output_pixels[..byte_len],
        )
        .context("Failed to decode worker tile pixels.")?;

        Ok((w, h, &self.output_pixels[..byte_len]))
    }

    /// Returns a reference to the last decoded BGRA pixel buffer slice.
    pub fn output_pixels(&self) -> &[u8] {
        &self.output_pixels
    }
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;

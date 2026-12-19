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

//! Stateless binary tile-job encoding/decoding for parallel Web Worker pools.
//!
//! Each Web Worker instantiates its own `wprsc_web.wasm` module and creates a
//! [`TileDecodeWorker`] holding a reusable C `libzstd` / `zune-jpeg`
//! [`ShardingDecompressor`], a replicated [`ClientBandDictTable`], and a
//! single 256 KiB output scratch buffer. The main thread packs offloadable
//! non-`CacheHit`, non-`Solid` tiles directly into a compact binary batch
//! using [`TilePayload::write_worker_framed`] (zero `LeafPayload` clones),
//! dispatches jobs across workers, and blits the returned BGRA pixel strips
//! back into the destination surface before resolving `CacheHit`s and
//! committing S3-FIFO state in lockstep.

use std::num::NonZeroUsize;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use speshka::filtering::ClientBandDictTable;
use speshka::filtering::unfilter_single_tile_with_stride;
use speshka::format::BandDictOp;
use speshka::format::CompressedTile;
use speshka::format::LeafPayload;
use speshka::format::MAX_HEADER_BAND_DICT_OPS;
use speshka::format::TILE_PIXELS;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::sharding_compression::ShardingDecompressor;

/// Header byte length of a single packed worker decode job:
/// `[tile_idx: u32 LE][x: u32 LE][y: u32 LE][w: u32 LE][h: u32 LE][has_alpha: u8][pad: 3][payload_len: u32 LE]`.
pub const WORKER_JOB_HEADER_LEN: usize = 28;

/// Header byte length of a single decoded tile result returned by a worker:
/// `[tile_idx: u32 LE][x: u32 LE][y: u32 LE][w: u32 LE][h: u32 LE][pixel_len: u32 LE]`.
pub const WORKER_RESULT_HEADER_LEN: usize = 24;

#[inline]
fn leaf_is_offload_candidate(leaf: &LeafPayload, allow_band_dicts: bool) -> bool {
    match leaf {
        LeafPayload::Solid(_) => false,
        LeafPayload::BandRepRow { dict_id, .. } => *dict_id == 0 || allow_band_dicts,
        LeafPayload::Palette { .. }
        | LeafPayload::AosZstd { .. }
        | LeafPayload::Jpeg { .. }
        | LeafPayload::StripRans { .. } => true,
    }
}

/// Returns `true` when `payload` contains any non-`Solid`, non-`CacheHit` work
/// worth dispatching to a Web Worker. `Solid` tiles are filled directly on the
/// main thread to avoid copying 256 KiB of constant pixels through worker
/// buffers.
#[inline]
pub fn is_worker_offload_candidate(payload: &TilePayload, allow_band_dicts: bool) -> bool {
    match payload {
        TilePayload::CacheHit(_) => false,
        TilePayload::Leaf(leaf) => leaf_is_offload_candidate(leaf, allow_band_dicts),
        TilePayload::Split(subs) => {
            if !allow_band_dicts
                && subs.iter().any(|sub| {
                    matches!(
                        sub.payload,
                        LeafPayload::BandRepRow { dict_id, .. } if dict_id != 0
                    )
                })
            {
                return false;
            }
            subs.iter()
                .any(|sub| leaf_is_offload_candidate(&sub.payload, allow_band_dicts))
        },
    }
}

/// Returns `true` when any tile payload in `tiles` references a session band
/// dictionary (`dict_id != 0`).
pub fn tiles_reference_band_dict(tiles: &[CompressedTile]) -> bool {
    tiles.iter().any(|tile| match &tile.payload {
        TilePayload::Leaf(LeafPayload::BandRepRow { dict_id, .. }) => *dict_id != 0,
        TilePayload::Split(subs) => subs.iter().any(|sub| {
            matches!(
                sub.payload,
                LeafPayload::BandRepRow { dict_id, .. } if dict_id != 0
            )
        }),
        _ => false,
    })
}

/// Packs offloadable tiles from `tiles` matching `include_tile` into a single
/// contiguous binary batch directly without cloning `LeafPayload` buffers,
/// returning `(job_count, packed_bytes)`.
pub fn pack_worker_tile_batch_filtered(
    tile_rects: &[TileRect],
    tiles: &[CompressedTile],
    has_alpha: bool,
    allow_band_dicts: bool,
    mut include_tile: impl FnMut(usize, &CompressedTile) -> bool,
) -> Result<(u32, Vec<u8>)> {
    let mut batch = Vec::with_capacity(4 + tiles.len() * (WORKER_JOB_HEADER_LEN + 512));
    batch.extend_from_slice(&0u32.to_le_bytes());

    let mut count = 0u32;
    for (idx, tile) in tiles.iter().enumerate() {
        if !include_tile(idx, tile) || !is_worker_offload_candidate(&tile.payload, allow_band_dicts)
        {
            continue;
        }
        let rect = *tile_rects
            .get(tile.tile_idx as usize)
            .context("Tile index out of bounds during worker batch packing.")?;
        batch.extend_from_slice(&tile.tile_idx.to_le_bytes());
        batch.extend_from_slice(&rect.x.to_le_bytes());
        batch.extend_from_slice(&rect.y.to_le_bytes());
        batch.extend_from_slice(&rect.w.to_le_bytes());
        batch.extend_from_slice(&rect.h.to_le_bytes());
        batch.push(u8::from(has_alpha));
        batch.extend_from_slice(&[0u8; 3]);
        let len_pos = batch.len();
        batch.extend_from_slice(&0u32.to_le_bytes());
        let payload_start = batch.len();
        tile.payload
            .write_worker_framed(rect, has_alpha, &mut batch)?;
        let payload_len = u32::try_from(batch.len() - payload_start)
            .context("Worker tile job length exceeds u32.")?;
        batch[len_pos..len_pos + 4].copy_from_slice(&payload_len.to_le_bytes());
        count += 1;
    }

    batch[0..4].copy_from_slice(&count.to_le_bytes());
    Ok((count, batch))
}

/// Packs all offloadable tiles from `tiles` into a single contiguous binary
/// batch directly without cloning `LeafPayload` buffers, returning
/// `(job_count, packed_bytes)`.
///
/// `CacheHit` and `Solid` tiles are skipped (handled directly on the main
/// thread).
///
/// Format: `[job_count: u32 LE]` followed by `job_count` entries of:
/// `[tile_idx: u32 LE][x: u32 LE][y: u32 LE][w: u32 LE][h: u32 LE][has_alpha: u8][0, 0, 0][payload_len: u32 LE][framed TilePayload]`.
pub fn pack_worker_tile_batch(
    tile_rects: &[TileRect],
    tiles: &[CompressedTile],
    has_alpha: bool,
    allow_band_dicts: bool,
) -> Result<(u32, Vec<u8>)> {
    pack_worker_tile_batch_filtered(tile_rects, tiles, has_alpha, allow_band_dicts, |_, _| true)
}

/// Encodes a slice of [`BandDictOp`]s for replication to Web Workers:
/// `[reset: u8][count: u32 LE][BandDictOp...]`
pub fn encode_worker_dict_sync(reset: bool, ops: &[BandDictOp]) -> Result<Vec<u8>> {
    let count = u32::try_from(ops.len()).context("BandDictOp count exceeds u32.")?;
    let mut out = Vec::with_capacity(5 + ops.len() * 64);
    out.push(u8::from(reset));
    out.extend_from_slice(&count.to_le_bytes());
    for op in ops {
        op.write_framed(&mut out)?;
    }
    Ok(out)
}

/// Unpacks a batch created by [`pack_worker_tile_batch`] into individual job
/// slices (each beginning at `WORKER_JOB_HEADER_LEN` so it can be passed
/// directly to [`TileDecodeWorker::decode_tile_job`]).
pub fn parse_worker_tile_batch(batch: &[u8]) -> Result<Vec<(u32, TileRect, &[u8])>> {
    if batch.len() < 4 {
        bail!("Truncated worker tile batch header.");
    }
    let count = u32::from_le_bytes([batch[0], batch[1], batch[2], batch[3]]) as usize;
    let mut pos = 4usize;
    let max_possible = (batch.len() - pos) / WORKER_JOB_HEADER_LEN;
    if count > max_possible {
        bail!(
            "Worker tile batch count {count} exceeds maximum {max_possible} for {} bytes.",
            batch.len()
        );
    }
    let mut jobs = Vec::with_capacity(count);
    for _ in 0..count {
        if batch.len() - pos < WORKER_JOB_HEADER_LEN {
            bail!("Truncated worker tile job header.");
        }
        let hdr = &batch[pos..pos + WORKER_JOB_HEADER_LEN];
        let tile_idx = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let x = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let y = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let w = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let h = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let payload_len = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]) as usize;
        let job_len = WORKER_JOB_HEADER_LEN
            .checked_add(payload_len)
            .context("Worker tile job length overflow.")?;
        if batch.len() - pos < job_len {
            bail!("Truncated worker tile job payload.");
        }
        jobs.push((
            tile_idx,
            TileRect { x, y, w, h },
            &batch[pos..pos + job_len],
        ));
        pos += job_len;
    }
    if pos != batch.len() {
        bail!("Trailing {} bytes in worker tile batch.", batch.len() - pos);
    }
    Ok(jobs)
}

/// Reusable per-Web-Worker decoder holding a single-thread `speshka`
/// [`ShardingDecompressor`], a replicated [`ClientBandDictTable`], and one
/// reusable 256 KiB BGRA tile pixel buffer.
pub struct TileDecodeWorker {
    decompressor: ShardingDecompressor,
    band_dicts: ClientBandDictTable,
    pixel_buf: Vec<u8>,
    last_pixel_len: usize,
}

impl TileDecodeWorker {
    pub fn new() -> Result<Self> {
        Ok(Self {
            decompressor: ShardingDecompressor::new_pure_rust(NonZeroUsize::MIN)?,
            band_dicts: ClientBandDictTable::new(),
            pixel_buf: Vec::with_capacity(TILE_PIXELS * 4),
            last_pixel_len: 0,
        })
    }

    #[inline]
    pub fn last_pixels(&self) -> &[u8] {
        &self.pixel_buf[..self.last_pixel_len]
    }

    /// Resets the worker's replicated session band-dictionary table.
    pub fn reset_dicts(&mut self) {
        self.band_dicts.clear();
    }

    /// Applies an encoded dictionary sync message produced by
    /// [`encode_worker_dict_sync`].
    pub fn apply_dict_sync(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() < 5 {
            bail!("Truncated worker dict sync payload.");
        }
        let reset = bytes[0] != 0;
        let count = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
        if count > MAX_HEADER_BAND_DICT_OPS {
            bail!("Worker dict sync op count {count} exceeds limit {MAX_HEADER_BAND_DICT_OPS}.");
        }
        let mut cur = &bytes[5..];
        let mut ops = Vec::with_capacity(count);
        for _ in 0..count {
            ops.push(BandDictOp::read_framed(&mut cur)?);
        }
        if !cur.is_empty() {
            bail!("Trailing {} bytes in worker dict sync payload.", cur.len());
        }
        if reset {
            self.band_dicts.clear();
        }
        if !ops.is_empty() {
            self.band_dicts.apply_ops(&ops)?;
        }
        Ok(())
    }

    #[inline]
    pub fn active_dict_count(&self) -> usize {
        self.band_dicts.active_count()
    }

    /// Decodes a single worker tile job (header + framed `TilePayload`) into
    /// tight BGRA pixels, returning `(tile_idx, dst_rect, bgra_pixels)`.
    pub fn decode_tile_job(&mut self, job: &[u8]) -> Result<(u32, TileRect, &[u8])> {
        if job.len() < WORKER_JOB_HEADER_LEN {
            bail!("Worker tile job shorter than header.");
        }
        let tile_idx = u32::from_le_bytes([job[0], job[1], job[2], job[3]]);
        let x = u32::from_le_bytes([job[4], job[5], job[6], job[7]]);
        let y = u32::from_le_bytes([job[8], job[9], job[10], job[11]]);
        let w = u32::from_le_bytes([job[12], job[13], job[14], job[15]]);
        let h = u32::from_le_bytes([job[16], job[17], job[18], job[19]]);
        let has_alpha = job[20] != 0;
        let payload_len = u32::from_le_bytes([job[24], job[25], job[26], job[27]]) as usize;
        let expected_len = WORKER_JOB_HEADER_LEN
            .checked_add(payload_len)
            .context("Worker tile job length overflow.")?;
        if job.len() != expected_len {
            bail!(
                "Worker tile job length {} != header + payload_len ({expected_len}).",
                job.len(),
            );
        }

        let local_rect = TileRect { x: 0, y: 0, w, h };
        let pixels = local_rect.checked_pixels()?;
        let byte_len = pixels
            .checked_mul(4)
            .context("Tile pixel byte length overflow.")?;
        let stride = (w as usize)
            .checked_mul(4)
            .context("Tile stride overflow.")?;

        let mut cur = &job[WORKER_JOB_HEADER_LEN..];
        let payload = TilePayload::read_worker_framed(local_rect, has_alpha, &mut cur)?;
        if !cur.is_empty() {
            bail!("Trailing {} bytes in worker tile job payload.", cur.len());
        }

        self.pixel_buf.clear();
        self.pixel_buf.resize(byte_len, 0);
        self.last_pixel_len = 0;
        unfilter_single_tile_with_stride(
            local_rect,
            0,
            0,
            has_alpha,
            &payload,
            Some(&self.band_dicts),
            &mut self.decompressor,
            &mut self.pixel_buf,
            stride,
        )?;
        self.last_pixel_len = byte_len;

        Ok((
            tile_idx,
            TileRect { x, y, w, h },
            &self.pixel_buf[..byte_len],
        ))
    }
}

/// Decodes a packed batch of worker tile jobs inline into `scratch` (reused
/// per tile) and invokes `on_tile(rect, bgra_pixels)` for each tile. Used by
/// VRAM-resident surfaces on worker fallback so `surf.pixels` is never
/// allocated.
pub fn decode_worker_batch_inline_each(
    packed_batch: &[u8],
    band_dicts: Option<&ClientBandDictTable>,
    decompressor: &mut ShardingDecompressor,
    scratch: &mut Vec<u8>,
    mut on_tile: impl FnMut(TileRect, &[u8]) -> Result<()>,
) -> Result<usize> {
    let jobs = parse_worker_tile_batch(packed_batch)?;
    let mut decoded = 0usize;
    for (_tile_idx, rect, job) in jobs {
        let has_alpha = job[20] != 0;
        let local_rect = TileRect {
            x: 0,
            y: 0,
            w: rect.w,
            h: rect.h,
        };
        let n_px = local_rect.checked_pixels()?;
        let byte_len = n_px
            .checked_mul(4)
            .context("Worker fallback tile byte len overflow.")?;
        let stride = (rect.w as usize)
            .checked_mul(4)
            .context("Worker fallback tile stride overflow.")?;
        let mut cur = &job[WORKER_JOB_HEADER_LEN..];
        let payload = TilePayload::read_worker_framed(local_rect, has_alpha, &mut cur)?;
        if !cur.is_empty() {
            bail!(
                "Trailing {} bytes in worker tile job payload during inline fallback.",
                cur.len()
            );
        }
        scratch.clear();
        scratch.resize(byte_len, 0);
        unfilter_single_tile_with_stride(
            local_rect,
            0,
            0,
            has_alpha,
            &payload,
            band_dicts,
            decompressor,
            scratch,
            stride,
        )?;
        on_tile(rect, &scratch[..byte_len])?;
        decoded += 1;
    }
    Ok(decoded)
}

/// Decodes a packed batch of worker tile jobs inline into `dst` (used when
/// falling back from a crashed/timed-out Web Worker chunk without losing
/// lockstep S3-FIFO state).
pub fn decode_worker_batch_inline(
    packed_batch: &[u8],
    band_dicts: Option<&ClientBandDictTable>,
    decompressor: &mut ShardingDecompressor,
    dst: &mut [u8],
    dst_stride: usize,
) -> Result<usize> {
    let jobs = parse_worker_tile_batch(packed_batch)?;
    let mut decoded = 0usize;
    for (_tile_idx, rect, job) in jobs {
        let has_alpha = job[20] != 0;
        let local_rect = TileRect {
            x: 0,
            y: 0,
            w: rect.w,
            h: rect.h,
        };
        let mut cur = &job[WORKER_JOB_HEADER_LEN..];
        let payload = TilePayload::read_worker_framed(local_rect, has_alpha, &mut cur)?;
        if !cur.is_empty() {
            bail!(
                "Trailing {} bytes in worker tile job payload during inline fallback.",
                cur.len()
            );
        }
        unfilter_single_tile_with_stride(
            local_rect,
            rect.x as usize,
            rect.y as usize,
            has_alpha,
            &payload,
            band_dicts,
            decompressor,
            dst,
            dst_stride,
        )?;
        decoded += 1;
    }
    Ok(decoded)
}

/// Validates and iterates over every decoded tile entry inside a worker result
/// batch, invoking `on_tile(rect, bgra_pixels)` in order.
pub fn for_each_worker_decoded_tile(
    decoded_batch: &[u8],
    tile_rects: &[TileRect],
    frame_w: u32,
    frame_h: u32,
    mut on_tile: impl FnMut(TileRect, &[u8]) -> Result<()>,
) -> Result<usize> {
    if decoded_batch.len() < 4 {
        bail!("Truncated worker decoded batch header.");
    }
    let count = u32::from_le_bytes([
        decoded_batch[0],
        decoded_batch[1],
        decoded_batch[2],
        decoded_batch[3],
    ]) as usize;
    let mut pos = 4usize;

    for _ in 0..count {
        if decoded_batch.len() - pos < WORKER_RESULT_HEADER_LEN {
            bail!("Truncated worker decoded tile header.");
        }
        let hdr = &decoded_batch[pos..pos + WORKER_RESULT_HEADER_LEN];
        let tile_idx = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let x = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let y = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let w = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let h = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let pixel_len = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
        pos += WORKER_RESULT_HEADER_LEN;

        let expected_rect = *tile_rects
            .get(tile_idx)
            .context("Worker decoded tile_idx out of bounds.")?;
        if expected_rect != (TileRect { x, y, w, h }) {
            bail!(
                "Worker decoded rect ({x},{y},{w}x{h}) disagrees with header rect {expected_rect:?}."
            );
        }
        let expected_pixels = expected_rect.checked_pixels()?;
        let expected_bytes = expected_pixels
            .checked_mul(4)
            .context("Decoded tile byte len overflow.")?;
        if pixel_len != expected_bytes {
            bail!("Worker decoded pixel_len {pixel_len} != expected {expected_bytes}.");
        }
        if decoded_batch.len() - pos < pixel_len {
            bail!("Truncated worker decoded pixel bytes.");
        }
        if x.saturating_add(w) > frame_w || y.saturating_add(h) > frame_h {
            bail!("Worker decoded rect exceeds surface bounds {frame_w}x{frame_h}.");
        }

        let src = &decoded_batch[pos..pos + pixel_len];
        on_tile(expected_rect, src)?;
        pos += pixel_len;
    }

    if pos != decoded_batch.len() {
        bail!(
            "Trailing {} bytes in worker decoded batch.",
            decoded_batch.len() - pos
        );
    }
    Ok(count)
}

/// Blits a packed worker decoded-tile result batch into `dst` (with row stride
/// `dst_stride` bytes and total frame dimensions `frame_w x frame_h`).
///
/// Format: `[count: u32 LE]` followed by `count` entries of:
/// `[tile_idx: u32 LE][x: u32 LE][y: u32 LE][w: u32 LE][h: u32 LE][pixel_len: u32 LE][BGRA pixels]`.
pub fn apply_worker_decoded_batch(
    decoded_batch: &[u8],
    tile_rects: &[TileRect],
    dst: &mut [u8],
    dst_stride: usize,
    frame_w: u32,
    frame_h: u32,
) -> Result<usize> {
    for_each_worker_decoded_tile(decoded_batch, tile_rects, frame_w, frame_h, |rect, src| {
        let row_bytes = (rect.w as usize) * 4;
        for row in 0..(rect.h as usize) {
            let src_off = row * row_bytes;
            let dst_off = ((rect.y as usize) + row) * dst_stride + (rect.x as usize) * 4;
            dst[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
        }
        Ok(())
    })
}

/// Appends one decoded tile entry in the format expected by
/// [`apply_worker_decoded_batch`].
pub fn append_decoded_tile_entry(out: &mut Vec<u8>, tile_idx: u32, rect: TileRect, pixels: &[u8]) {
    out.extend_from_slice(&tile_idx.to_le_bytes());
    out.extend_from_slice(&rect.x.to_le_bytes());
    out.extend_from_slice(&rect.y.to_le_bytes());
    out.extend_from_slice(&rect.w.to_le_bytes());
    out.extend_from_slice(&rect.h.to_le_bytes());
    out.extend_from_slice(&(pixels.len() as u32).to_le_bytes());
    out.extend_from_slice(pixels);
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;

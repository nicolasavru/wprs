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

//! WebGPU VRAM L1 tile-cache atlas bookkeeping and compact binary GPU command
//! stream encoding (`62.3.3` Stages 1 & 2).
//!
//! When WebGPU is active on the browser host, non-cursor surfaces bypass WASM
//! linear-memory pixel storage (`0 B` `surf.pixels` and `0 MiB` CPU L1) and
//! execute frame updates directly in VRAM:
//! - **Stage 1**: `4 x 256x256x256` `bgra8unorm` texture arrays (`1,024`
//!   slots = `256 MiB` VRAM) managed by [`VramL1Atlas`] with O(1) LRU
//!   eviction. `CachePut` promotes decoded tiles GPU-locally
//!   (`CMD_PROMOTE_TO_L1`) and `CacheHit` blits directly in VRAM
//!   (`CMD_COPY_FROM_L1`, `0 B` CPU-to-GPU upload).
//! - **Stage 2**: When the WebGPU adapter supports `"bgra8unorm-storage"`,
//!   `Solid`, `Palette` (`1/2/4/8` bpp), and opaque non-split `BandRepRow`
//!   tiles emit compact WGSL compute commands (`CMD_WGSL_SOLID`,
//!   `CMD_WGSL_PALETTE`, `CMD_WGSL_BAND_REPROW`) instead of uploading expanded
//!   BGRA pixels.

use std::collections::BTreeMap;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use speshka::filtering::BandRepRowGpuPrep;
use speshka::filtering::PaletteGpuPrep;
use speshka::filtering::prepare_band_reprow_gpu_stream;
use speshka::filtering::prepare_palette_gpu_stream;
use speshka::format::CopyRect;
use speshka::format::LeafPayload;
use speshka::format::TILE_H;
use speshka::format::TILE_W;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::sharding_compression::ShardingDecompressor;

/// Number of `256x256x256` `bgra8unorm` texture arrays in the VRAM L1 atlas.
pub const VRAM_L1_ARRAYS: usize = 4;

/// Number of layers per texture array (within WebGPU's guaranteed
/// `maxTextureArrayLayers = 256`).
pub const VRAM_L1_LAYERS_PER_ARRAY: usize = 256;

/// Total VRAM L1 tile slots (`4 * 256 = 1,024` tiles = `256 MiB` VRAM).
pub const VRAM_L1_SLOTS: usize = VRAM_L1_ARRAYS * VRAM_L1_LAYERS_PER_ARRAY;

/// Little-endian magic header (`"VRAM"`) starting every encoded VRAM command
/// stream.
pub const VRAM_CMD_MAGIC: u32 = 0x4D41_5256;

pub const CMD_COPY_RECT: u8 = 1;
pub const CMD_COPY_FROM_L1: u8 = 2;
pub const CMD_UPLOAD_CPU_TILE: u8 = 3;
pub const CMD_PROMOTE_TO_L1: u8 = 4;
pub const CMD_WGSL_SOLID: u8 = 5;
pub const CMD_WGSL_PALETTE: u8 = 6;
pub const CMD_WGSL_BAND_REPROW: u8 = 7;

const NONE_SLOT: u16 = u16::MAX;

#[derive(Debug, Copy, Clone)]
struct AtlasEntry {
    occupied: bool,
    l2_slot_id: u32,
    width: u16,
    height: u16,
    prev: u16,
    next: u16,
}

impl AtlasEntry {
    const fn empty() -> Self {
        Self {
            occupied: false,
            l2_slot_id: 0,
            width: 0,
            height: 0,
            prev: NONE_SLOT,
            next: NONE_SLOT,
        }
    }
}

/// Client-local LRU slot manager for the browser WebGPU VRAM L1 atlas
/// (`1,024` slots across `4 x 256`-layer `256x256` `bgra8unorm` texture
/// arrays).
#[derive(Debug)]
pub struct VramL1Atlas {
    entries: Vec<AtlasEntry>,
    free_list: Vec<u16>,
    l2_to_atlas: BTreeMap<u32, u16>,
    lru_head: u16,
    lru_tail: u16,
}

impl Default for VramL1Atlas {
    fn default() -> Self {
        Self::new()
    }
}

impl VramL1Atlas {
    pub fn new() -> Self {
        Self::with_capacity(VRAM_L1_SLOTS)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.clamp(1, VRAM_L1_SLOTS);
        let mut free_list = Vec::with_capacity(cap);
        for idx in (0..cap as u16).rev() {
            free_list.push(idx);
        }
        Self {
            entries: vec![AtlasEntry::empty(); cap],
            free_list,
            l2_to_atlas: BTreeMap::new(),
            lru_head: NONE_SLOT,
            lru_tail: NONE_SLOT,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn occupied_count(&self) -> usize {
        self.l2_to_atlas.len()
    }

    /// Invalidates every VRAM L1 slot (for example on `tile_cache_reset` or
    /// WebGPU `device.lost`).
    pub fn clear(&mut self) {
        let cap = self.entries.len();
        self.entries.fill(AtlasEntry::empty());
        self.free_list.clear();
        for idx in (0..cap as u16).rev() {
            self.free_list.push(idx);
        }
        self.l2_to_atlas.clear();
        self.lru_head = NONE_SLOT;
        self.lru_tail = NONE_SLOT;
    }

    fn lru_unlink(&mut self, slot: u16) {
        let idx = slot as usize;
        let prev = self.entries[idx].prev;
        let next = self.entries[idx].next;
        if prev != NONE_SLOT {
            self.entries[prev as usize].next = next;
        } else {
            self.lru_head = next;
        }
        if next != NONE_SLOT {
            self.entries[next as usize].prev = prev;
        } else {
            self.lru_tail = prev;
        }
        self.entries[idx].prev = NONE_SLOT;
        self.entries[idx].next = NONE_SLOT;
    }

    fn lru_push_front(&mut self, slot: u16) {
        let idx = slot as usize;
        let old_head = self.lru_head;
        self.entries[idx].prev = NONE_SLOT;
        self.entries[idx].next = old_head;
        if old_head != NONE_SLOT {
            self.entries[old_head as usize].prev = slot;
        } else {
            self.lru_tail = slot;
        }
        self.lru_head = slot;
    }

    /// Looks up `l2_slot_id` in the VRAM L1 atlas and promotes it to MRU when
    /// its stored tile dimensions match `(expected_w, expected_h)`.
    pub fn get(&mut self, l2_slot_id: u32, expected_w: u16, expected_h: u16) -> Option<u16> {
        let &slot = self.l2_to_atlas.get(&l2_slot_id)?;
        let entry = self.entries[slot as usize];
        if !entry.occupied || entry.width != expected_w || entry.height != expected_h {
            self.invalidate(l2_slot_id);
            return None;
        }
        if self.lru_head != slot {
            self.lru_unlink(slot);
            self.lru_push_front(slot);
        }
        Some(slot)
    }

    /// Removes `l2_slot_id` from the atlas if present.
    pub fn invalidate(&mut self, l2_slot_id: u32) {
        let Some(slot) = self.l2_to_atlas.remove(&l2_slot_id) else {
            return;
        };
        let idx = slot as usize;
        if self.entries[idx].occupied {
            self.lru_unlink(slot);
            self.entries[idx] = AtlasEntry::empty();
            self.free_list.push(slot);
        }
    }

    /// Allocates or updates a VRAM L1 atlas slot for `l2_slot_id` (`w x h`),
    /// evicting the least-recently-used slot when full.
    pub fn put(&mut self, l2_slot_id: u32, width: u16, height: u16) -> u16 {
        if let Some(&existing) = self.l2_to_atlas.get(&l2_slot_id) {
            let idx = existing as usize;
            self.entries[idx].width = width;
            self.entries[idx].height = height;
            if self.lru_head != existing {
                self.lru_unlink(existing);
                self.lru_push_front(existing);
            }
            return existing;
        }

        let slot = if let Some(free) = self.free_list.pop() {
            free
        } else {
            let victim = self.lru_tail;
            assert_ne!(victim, NONE_SLOT);
            let old_l2 = self.entries[victim as usize].l2_slot_id;
            self.lru_unlink(victim);
            self.l2_to_atlas.remove(&old_l2);
            victim
        };

        let idx = slot as usize;
        self.entries[idx] = AtlasEntry {
            occupied: true,
            l2_slot_id,
            width,
            height,
            prev: NONE_SLOT,
            next: NONE_SLOT,
        };
        self.lru_push_front(slot);
        self.l2_to_atlas.insert(l2_slot_id, slot);
        slot
    }
}

#[inline]
fn to_u16_coord(val: u32, label: &str) -> Result<u16> {
    u16::try_from(val).with_context(|| format!("VRAM command {label} ({val}) exceeds u16::MAX."))
}

/// Compact little-endian binary encoder for per-frame WebGPU VRAM updates.
#[derive(Debug)]
pub struct VramCmdEncoder {
    buf: Vec<u8>,
    count: u32,
}

impl Default for VramCmdEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl VramCmdEncoder {
    pub fn new() -> Self {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(&VRAM_CMD_MAGIC.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        Self { buf, count: 0 }
    }

    #[inline]
    pub fn cmd_count(&self) -> u32 {
        self.count
    }

    pub fn push_copy_rect(&mut self, copy: CopyRect) -> Result<()> {
        let sx = to_u16_coord(copy.src_x, "src_x")?;
        let sy = to_u16_coord(copy.src_y, "src_y")?;
        let dx = to_u16_coord(copy.dst_x, "dst_x")?;
        let dy = to_u16_coord(copy.dst_y, "dst_y")?;
        let w = to_u16_coord(copy.w, "w")?;
        let h = to_u16_coord(copy.h, "h")?;
        self.buf.extend_from_slice(&[CMD_COPY_RECT, 0, 0, 0]);
        self.buf.extend_from_slice(&sx.to_le_bytes());
        self.buf.extend_from_slice(&sy.to_le_bytes());
        self.buf.extend_from_slice(&dx.to_le_bytes());
        self.buf.extend_from_slice(&dy.to_le_bytes());
        self.buf.extend_from_slice(&w.to_le_bytes());
        self.buf.extend_from_slice(&h.to_le_bytes());
        self.count += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_copy_from_l1(
        &mut self,
        atlas_slot: u16,
        src_x: u16,
        src_y: u16,
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
    ) {
        self.buf.push(CMD_COPY_FROM_L1);
        self.buf.push(0);
        self.buf.extend_from_slice(&atlas_slot.to_le_bytes());
        self.buf.extend_from_slice(&src_x.to_le_bytes());
        self.buf.extend_from_slice(&src_y.to_le_bytes());
        self.buf.extend_from_slice(&dst_x.to_le_bytes());
        self.buf.extend_from_slice(&dst_y.to_le_bytes());
        self.buf.extend_from_slice(&w.to_le_bytes());
        self.buf.extend_from_slice(&h.to_le_bytes());
        self.count += 1;
    }

    pub fn push_upload_cpu_tile(&mut self, rect: TileRect, bgra: &[u8]) -> Result<()> {
        let dx = to_u16_coord(rect.x, "dst_x")?;
        let dy = to_u16_coord(rect.y, "dst_y")?;
        let w = to_u16_coord(rect.w, "w")?;
        let h = to_u16_coord(rect.h, "h")?;
        let expected = (rect.w as usize)
            .checked_mul(rect.h as usize)
            .and_then(|n| n.checked_mul(4))
            .context("CPU tile upload byte length overflow.")?;
        if bgra.len() != expected {
            bail!(
                "CPU tile upload len {} != expected {expected} ({}x{}).",
                bgra.len(),
                rect.w,
                rect.h
            );
        }
        let len_u32 = u32::try_from(bgra.len()).context("CPU tile upload length exceeds u32.")?;
        self.buf.extend_from_slice(&[CMD_UPLOAD_CPU_TILE, 0, 0, 0]);
        self.buf.extend_from_slice(&dx.to_le_bytes());
        self.buf.extend_from_slice(&dy.to_le_bytes());
        self.buf.extend_from_slice(&w.to_le_bytes());
        self.buf.extend_from_slice(&h.to_le_bytes());
        self.buf.extend_from_slice(&len_u32.to_le_bytes());
        self.buf.extend_from_slice(bgra);
        self.count += 1;
        Ok(())
    }

    pub fn push_promote_to_l1(&mut self, atlas_slot: u16, rect: TileRect) -> Result<()> {
        if rect.w as usize > TILE_W || rect.h as usize > TILE_H {
            bail!(
                "Promote-to-L1 rect {}x{} exceeds max tile {}x{}.",
                rect.w,
                rect.h,
                TILE_W,
                TILE_H
            );
        }
        let sx = to_u16_coord(rect.x, "src_x")?;
        let sy = to_u16_coord(rect.y, "src_y")?;
        let w = to_u16_coord(rect.w, "w")?;
        let h = to_u16_coord(rect.h, "h")?;
        self.buf.push(CMD_PROMOTE_TO_L1);
        self.buf.push(0);
        self.buf.extend_from_slice(&atlas_slot.to_le_bytes());
        self.buf.extend_from_slice(&sx.to_le_bytes());
        self.buf.extend_from_slice(&sy.to_le_bytes());
        self.buf.extend_from_slice(&w.to_le_bytes());
        self.buf.extend_from_slice(&h.to_le_bytes());
        self.count += 1;
        Ok(())
    }

    pub fn push_wgsl_solid(&mut self, rect: TileRect, bgra: [u8; 4]) -> Result<()> {
        let dx = to_u16_coord(rect.x, "dst_x")?;
        let dy = to_u16_coord(rect.y, "dst_y")?;
        let w = to_u16_coord(rect.w, "w")?;
        let h = to_u16_coord(rect.h, "h")?;
        self.buf.extend_from_slice(&[CMD_WGSL_SOLID, 0, 0, 0]);
        self.buf.extend_from_slice(&bgra);
        self.buf.extend_from_slice(&dx.to_le_bytes());
        self.buf.extend_from_slice(&dy.to_le_bytes());
        self.buf.extend_from_slice(&w.to_le_bytes());
        self.buf.extend_from_slice(&h.to_le_bytes());
        self.count += 1;
        Ok(())
    }

    pub fn push_wgsl_palette(&mut self, rect: TileRect, prep: &PaletteGpuPrep) -> Result<()> {
        let dx = to_u16_coord(rect.x, "dst_x")?;
        let dy = to_u16_coord(rect.y, "dst_y")?;
        let w = to_u16_coord(rect.w, "w")?;
        let h = to_u16_coord(rect.h, "h")?;
        let pal_count = u16::try_from(prep.palette_bgra.len())
            .context("Palette color count exceeds u16::MAX.")?;
        let idx_len = u32::try_from(prep.packed_indices.len())
            .context("Palette packed indices length exceeds u32::MAX.")?;
        self.buf
            .extend_from_slice(&[CMD_WGSL_PALETTE, prep.bpp, 0, 0]);
        self.buf.extend_from_slice(&dx.to_le_bytes());
        self.buf.extend_from_slice(&dy.to_le_bytes());
        self.buf.extend_from_slice(&w.to_le_bytes());
        self.buf.extend_from_slice(&h.to_le_bytes());
        self.buf.extend_from_slice(&pal_count.to_le_bytes());
        self.buf.extend_from_slice(&[0, 0]);
        self.buf.extend_from_slice(&idx_len.to_le_bytes());
        for entry in &prep.palette_bgra {
            self.buf.extend_from_slice(entry);
        }
        self.buf.extend_from_slice(&prep.packed_indices);
        self.count += 1;
        Ok(())
    }

    pub fn push_wgsl_band_reprow(
        &mut self,
        rect: TileRect,
        prep: &BandRepRowGpuPrep,
    ) -> Result<()> {
        let dx = to_u16_coord(rect.x, "dst_x")?;
        let dy = to_u16_coord(rect.y, "dst_y")?;
        let w = to_u16_coord(rect.w, "w")?;
        let h = to_u16_coord(rect.h, "h")?;
        if prep.row_desc.len() != rect.h as usize {
            bail!(
                "BandRepRowGpuPrep row_desc len {} != rect.h {}.",
                prep.row_desc.len(),
                rect.h
            );
        }
        let n_bands = u16::try_from(prep.band_headers.len())
            .context("BandRepRow band count exceeds u16::MAX.")?;
        let col_ranks_len = u32::try_from(prep.col_ranks.len())
            .context("BandRepRow col_ranks length exceeds u32::MAX.")?;
        let stream_len = u32::try_from(prep.stream.len())
            .context("BandRepRow stream length exceeds u32::MAX.")?;

        self.buf
            .extend_from_slice(&[CMD_WGSL_BAND_REPROW, u8::from(prep.sub_bg), 0, 0]);
        self.buf.extend_from_slice(&[
            prep.solid_rgb[0],
            prep.solid_rgb[1],
            prep.solid_rgb[2],
            0xFF,
        ]);
        self.buf.extend_from_slice(&dx.to_le_bytes());
        self.buf.extend_from_slice(&dy.to_le_bytes());
        self.buf.extend_from_slice(&w.to_le_bytes());
        self.buf.extend_from_slice(&h.to_le_bytes());
        self.buf.extend_from_slice(&n_bands.to_le_bytes());
        self.buf.extend_from_slice(&[0, 0]);
        self.buf.extend_from_slice(&col_ranks_len.to_le_bytes());
        self.buf.extend_from_slice(&stream_len.to_le_bytes());
        for &rd in &prep.row_desc {
            self.buf.extend_from_slice(&rd.to_le_bytes());
        }
        for hdr in &prep.band_headers {
            for &word in hdr {
                self.buf.extend_from_slice(&word.to_le_bytes());
            }
        }
        for &rank in &prep.col_ranks {
            self.buf.extend_from_slice(&rank.to_le_bytes());
        }
        self.buf.extend_from_slice(&prep.stream);
        self.count += 1;
        Ok(())
    }

    /// Finalizes the command count header and returns the encoded byte buffer.
    pub fn finish(mut self) -> Vec<u8> {
        self.buf[4..8].copy_from_slice(&self.count.to_le_bytes());
        self.buf
    }
}

/// Attempts to encode a single [`LeafPayload`] directly as a Stage-2 WGSL
/// compute command (`Solid`, `Palette`, or opaque non-split `BandRepRow`).
///
/// Returns `Ok(true)` when encoded directly into `cmds`, `Ok(false)` when the
/// leaf requires CPU/worker decoding (`AosZstd`, `Jpeg`, `StripRans`,
/// translucent `BandRepRow`, or split `BigRow`), or `Err` on malformed wire
/// payloads.
pub fn try_encode_leaf_wgsl(
    rect: TileRect,
    has_alpha: bool,
    leaf: &LeafPayload,
    band_dicts: Option<&speshka::filtering::ClientBandDictTable>,
    decompressor: &mut ShardingDecompressor,
    cmds: &mut VramCmdEncoder,
) -> Result<bool> {
    match leaf {
        LeafPayload::Solid(bgra) => {
            if !has_alpha && bgra[3] != 0xFF {
                bail!("translucent Solid tile on Xrgb8888 buffer");
            }
            cmds.push_wgsl_solid(rect, *bgra)?;
            Ok(true)
        },
        LeafPayload::Palette {
            has_alpha: pal_alpha,
            palette,
            data,
        } => {
            let prep = prepare_palette_gpu_stream(
                rect,
                has_alpha,
                *pal_alpha,
                palette,
                data,
                decompressor,
            )?;
            cmds.push_wgsl_palette(rect, &prep)?;
            Ok(true)
        },
        LeafPayload::BandRepRow {
            dict_id,
            is_rep,
            fallback_bg,
            color,
            alpha,
        } => {
            let Some(prep) = prepare_band_reprow_gpu_stream(
                rect,
                has_alpha,
                *dict_id,
                *fallback_bg,
                is_rep,
                color,
                alpha,
                band_dicts,
                decompressor,
            )?
            else {
                return Ok(false);
            };
            cmds.push_wgsl_band_reprow(rect, &prep)?;
            Ok(true)
        },
        LeafPayload::AosZstd { .. } | LeafPayload::Jpeg { .. } | LeafPayload::StripRans { .. } => {
            Ok(false)
        },
    }
}

/// Returns `true` when every leaf inside `payload` is eligible for Stage-2
/// WGSL direct-write (`Solid`, `Palette`, or opaque `BandRepRow`).
///
/// Note that dict-backed `BandRepRow` tiles containing a split `BigRow` are
/// only discovered during Zstd stream inspection inside
/// [`try_encode_leaf_wgsl`]; callers should therefore inspect the `Ok(bool)`
/// return of [`try_encode_tile_wgsl`].
#[inline]
pub fn leaf_is_wgsl_candidate(leaf: &LeafPayload, has_alpha: bool) -> bool {
    match leaf {
        LeafPayload::Solid(_) | LeafPayload::Palette { .. } => true,
        LeafPayload::BandRepRow { alpha, .. } => {
            !has_alpha
                || matches!(
                    alpha,
                    speshka::format::AlphaChannel::Omitted
                        | speshka::format::AlphaChannel::Constant(0xFF)
                )
        },
        LeafPayload::AosZstd { .. } | LeafPayload::Jpeg { .. } | LeafPayload::StripRans { .. } => {
            false
        },
    }
}

/// Attempts to encode an entire [`TilePayload`] (`Leaf` or `Split` where all
/// sub-tiles are WGSL-eligible) directly into `cmds`.
///
/// `src_rect` gives the coordinate space of `payload` (the wire tile's frame
/// [`TileRect`] for live tiles, or `(0, 0, slot_w, slot_h)` for L2-cached
/// payloads); `(dst_origin_x, dst_origin_y)` is the destination origin in the
/// target surface texture.
///
/// Returns `Ok(true)` if all pixels of `src_rect` were emitted as WGSL
/// commands, leaving `cmds` unchanged on `Ok(false)` (rolling back any partial
/// commands if a later sub-tile inside `Split` turned out to be a split
/// `BigRow`).
#[allow(clippy::too_many_arguments)]
pub fn try_encode_tile_wgsl(
    src_rect: TileRect,
    dst_origin_x: u32,
    dst_origin_y: u32,
    has_alpha: bool,
    payload: &TilePayload,
    band_dicts: Option<&speshka::filtering::ClientBandDictTable>,
    decompressor: &mut ShardingDecompressor,
    cmds: &mut VramCmdEncoder,
) -> Result<bool> {
    match payload {
        TilePayload::CacheHit(_) => Ok(false),
        TilePayload::Leaf(leaf) => {
            if !leaf_is_wgsl_candidate(leaf, has_alpha) {
                return Ok(false);
            }
            let rect = TileRect {
                x: dst_origin_x,
                y: dst_origin_y,
                w: src_rect.w,
                h: src_rect.h,
            };
            try_encode_leaf_wgsl(rect, has_alpha, leaf, band_dicts, decompressor, cmds)
        },
        TilePayload::Split(subs) => {
            if subs.is_empty()
                || !subs
                    .iter()
                    .all(|s| leaf_is_wgsl_candidate(&s.payload, has_alpha))
            {
                return Ok(false);
            }
            let saved_len = cmds.buf.len();
            let saved_count = cmds.count;
            let mut total_area = 0u64;
            for sub in subs {
                let rel_x = sub
                    .rect
                    .x
                    .checked_sub(src_rect.x)
                    .context("Split sub-tile x precedes parent tile origin.")?;
                let rel_y = sub
                    .rect
                    .y
                    .checked_sub(src_rect.y)
                    .context("Split sub-tile y precedes parent tile origin.")?;
                if sub.rect.w == 0
                    || sub.rect.h == 0
                    || rel_x.saturating_add(sub.rect.w) > src_rect.w
                    || rel_y.saturating_add(sub.rect.h) > src_rect.h
                {
                    cmds.buf.truncate(saved_len);
                    cmds.count = saved_count;
                    bail!(
                        "Split sub-tile rect {:?} exceeds parent {:?}.",
                        sub.rect,
                        src_rect
                    );
                }
                total_area += u64::from(sub.rect.w) * u64::from(sub.rect.h);
                let sub_rect = TileRect {
                    x: dst_origin_x
                        .checked_add(rel_x)
                        .context("Split sub-tile dst_x overflow.")?,
                    y: dst_origin_y
                        .checked_add(rel_y)
                        .context("Split sub-tile dst_y overflow.")?,
                    w: sub.rect.w,
                    h: sub.rect.h,
                };
                if !try_encode_leaf_wgsl(
                    sub_rect,
                    has_alpha,
                    &sub.payload,
                    band_dicts,
                    decompressor,
                    cmds,
                )? {
                    cmds.buf.truncate(saved_len);
                    cmds.count = saved_count;
                    return Ok(false);
                }
            }
            if total_area != u64::from(src_rect.w) * u64::from(src_rect.h) {
                cmds.buf.truncate(saved_len);
                cmds.count = saved_count;
                bail!(
                    "Split sub-tile area {total_area} != parent area {}.",
                    u64::from(src_rect.w) * u64::from(src_rect.h)
                );
            }
            Ok(true)
        },
    }
}

#[cfg(test)]
#[path = "vram_l1_tests.rs"]
mod tests;

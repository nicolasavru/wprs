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

//! Lockstep S3-FIFO compressed L2 + client-local raw L1 connection-wide tile
//! cache (`wprsd` flat-arena [`ServerTileCache`] and `wprsc` two-tier
//! [`ClientTileCache`]).
//!
//! - **Compressed L2 (lockstep S3-FIFO)**: `wprsc` retains wire-compressed
//!   [`TilePayload`]s inside `Small` (`10%`) and `Main` (`90%`) FIFOs bounded
//!   by the negotiated [`TileCacheConfig`] (`l2_budget_bytes` and `max_slots`),
//!   while `wprsd` mirrors the exact same S3-FIFO metadata plus a bounded
//!   `Ghost` ring (`<= max_slots` entries) without storing pixel payloads,
//!   keeping each 128-bit `TileHash` once inside compact 32-byte arenas
//!   indexed by 4-byte `hashbrown::HashTable<u32>` handles.
//! - **Deterministic zero-eviction-wire lockstep**: Each frame draws `CachePut`
//!   `slot_id`s from per-frame headroom (`slot_id_limit = max_slots +
//!   max_frame_puts`), so live L2 slots are never overwritten during parallel
//!   decode. After Phase B (`wprsd`) and Step 2 (`wprsc`) join, both sides run
//!   the exact same 3-sub-pass S3-FIFO commit (`3a` inter-frame `CacheHit`
//!   frequency bumps -> `3b` `CachePut` evictions/admissions in `tile_idx`
//!   order using deterministic [`TilePayload::l2_cached_bytes`] -> `3c`
//!   intra-frame `CacheHit` frequency bumps). `wprsd` signals `Ghost` hits with
//!   a single header tag bit ([`CachePut::admit_main`]).
//! - **Optional raw L1 (`wprsc`-local)**: Populated lazily **only** on L2
//!   cache hits (`0` disables L1), bounded by `configured_l1_bytes` via an
//!   intrusive O(1) LRU list. Cold `CachePut` tiles and cheap-to-decode
//!   `Palette`/`Solid` hits decode directly into `wl_shm` without touching L1,
//!   reserving L1 capacity and RSS for expensive `AosZstd`/`Jpeg`/`Split`
//!   tiles.
//! - **Lazy growth**: Both L1 and L2 start empty and grow on demand, so small
//!   sessions and cold 4K frames allocate only a few MiB rather than the full
//!   configured budget.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::hash::Hasher;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry as TableEntry;
use tracing::instrument;

use crate::filtering::band_dict::ClientBandDictTable;
use crate::filtering::band_dict::ServerBandDictTable;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::SlotDirty;
use crate::filtering::phase_a::merge_cropped_quad_slots;
use crate::filtering::phase_a::quad_grid_slot;
use crate::filtering::tile_cache_wal::ServerTileCacheWal;
use crate::filtering::tile_cache_wal::WAL_NONE_INDEX;
use crate::filtering::tile_cache_wal::WalFrame;
use crate::filtering::tile_cache_wal::WalFrameKind;
use crate::filtering::tile_cache_wal::WalRecorder;
use crate::filtering::tile_cache_wal::WalUndoOp;
use crate::filtering::tile_cache_wal::slot_digest_term;
use crate::filtering::tile_cache_wal::slot_digest_term_delta;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::tile_hash::TileHash;
use crate::filtering::tile_hash::TileHashKey;
use crate::filtering::tile_hash::TileHashResult;
use crate::filtering::tile_hash::combine_quad_hashes;
use crate::filtering::view::TileViewMut;
use crate::format::BandDictOp;
use crate::format::CacheHitRef;
use crate::format::CacheHitRegion;
use crate::format::CachePut;
use crate::format::CompressionMode;
use crate::format::DEFAULT_TILE_CACHE_L1_BYTES;
use crate::format::JpegQuality;
use crate::format::JpegSubsamp;
use crate::format::LeafPayload;
use crate::format::MAX_TILE_CACHE_L1_BYTES;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::TILE_H;
use crate::format::TILE_PIXELS;
use crate::format::TILE_W;
use crate::format::TileCacheConfig;
use crate::format::TilePayload;
use crate::format::TileRect;
use crate::format::tile_quadrants;
use crate::prelude::*;
use crate::vec4u8::Vec4u8;

/// Promotion bitmask flags applied during post-Phase-B commit in
/// [`CompressionMode::Hybrid`] when a tile or sub-quadrant encoded losslessly
/// (`Solid`, `Palette`, or `AosZstd`) rather than via TurboJPEG.
pub const PROMOTE_PRIMARY: u8 = 1 << 0;
pub const PROMOTE_TOP_LEFT: u8 = 1 << 1;
pub const PROMOTE_TOP_RIGHT: u8 = 1 << 2;
pub const PROMOTE_BOTTOM_LEFT: u8 = 1 << 3;
pub const PROMOTE_BOTTOM_RIGHT: u8 = 1 << 4;
pub const PROMOTE_ALL: u8 = PROMOTE_PRIMARY
    | PROMOTE_TOP_LEFT
    | PROMOTE_TOP_RIGHT
    | PROMOTE_BOTTOM_LEFT
    | PROMOTE_BOTTOM_RIGHT;

/// Degraded-JPEG bitmask flags reported per tile in Phase B when adaptive
/// Hybrid tracks sub-Tier-0 lossy quadrants for selective idle sharp refresh.
pub const LOSSY_MASK_FULL: u8 = 1 << 0;
pub const LOSSY_MASK_TOP_LEFT: u8 = 1 << 1;
pub const LOSSY_MASK_TOP_RIGHT: u8 = 1 << 2;
pub const LOSSY_MASK_BOTTOM_LEFT: u8 = 1 << 3;
pub const LOSSY_MASK_BOTTOM_RIGHT: u8 = 1 << 4;
pub const LOSSY_MASK_SPLIT: u8 = 1 << 5;
const LOSSY_QUAD_BITS: u8 =
    LOSSY_MASK_TOP_LEFT | LOSSY_MASK_TOP_RIGHT | LOSSY_MASK_BOTTOM_LEFT | LOSSY_MASK_BOTTOM_RIGHT;
const _: () = {
    assert!(PROMOTE_TOP_LEFT == LOSSY_MASK_TOP_LEFT);
    assert!(PROMOTE_TOP_RIGHT == LOSSY_MASK_TOP_RIGHT);
    assert!(PROMOTE_BOTTOM_LEFT == LOSSY_MASK_BOTTOM_LEFT);
    assert!(PROMOTE_BOTTOM_RIGHT == LOSSY_MASK_BOTTOM_RIGHT);
};

/// Returns the bitmask of `128x128` quadrants inside `parent` overlapped by
/// `sub` (using the shared `PROMOTE_*` / `LOSSY_MASK_*` quadrant bits).
#[inline]
pub(crate) const fn overlapping_quadrants_mask(parent: TileRect, sub: TileRect) -> u8 {
    let dx0 = sub.x - parent.x;
    let dy0 = sub.y - parent.y;
    let dx1 = dx0 + sub.w;
    let dy1 = dy0 + sub.h;
    let left = dx0 < SUBTILE_W as u32;
    let right = dx1 > SUBTILE_W as u32;
    let top = dy0 < SUBTILE_H as u32;
    let bottom = dy1 > SUBTILE_H as u32;
    let mut mask = 0u8;
    if top && left {
        mask |= PROMOTE_TOP_LEFT;
    }
    if top && right {
        mask |= PROMOTE_TOP_RIGHT;
    }
    if bottom && left {
        mask |= PROMOTE_BOTTOM_LEFT;
    }
    if bottom && right {
        mask |= PROMOTE_BOTTOM_RIGHT;
    }
    mask
}

/// Computes the per-tile lossy JPEG bitmask for a freshly encoded `payload` at
/// a degraded (`tier_idx > 0`) Hybrid tier.
#[inline]
pub(crate) fn payload_lossy_mask(rect: TileRect, payload: &TilePayload) -> u8 {
    match payload {
        TilePayload::Leaf(LeafPayload::Jpeg { .. }) => LOSSY_MASK_FULL,
        TilePayload::Leaf(
            LeafPayload::Solid(_)
            | LeafPayload::Palette { .. }
            | LeafPayload::AosZstd { .. }
            | LeafPayload::BandRepRow { .. }
            | LeafPayload::StripRans { .. },
        )
        | TilePayload::CacheHit(_) => 0,
        TilePayload::Split(subs) => {
            if rect.w <= SUBTILE_W as u32 && rect.h <= SUBTILE_H as u32 {
                if subs
                    .iter()
                    .any(|sub| matches!(sub.payload, LeafPayload::Jpeg { .. }))
                {
                    LOSSY_MASK_FULL
                } else {
                    0
                }
            } else {
                let mut mask = LOSSY_MASK_SPLIT;
                for sub in subs {
                    if matches!(sub.payload, LeafPayload::Jpeg { .. }) {
                        mask |= overlapping_quadrants_mask(rect, sub.rect);
                    }
                }
                mask
            }
        },
    }
}

/// Extracts the lossy bitmask for `region` from a parent tile's `parent_mask`.
#[inline]
pub(crate) const fn extract_region_lossy_mask(parent_mask: u8, region: CacheHitRegion) -> u8 {
    match region {
        CacheHitRegion::Full => parent_mask,
        CacheHitRegion::TopLeft
        | CacheHitRegion::TopRight
        | CacheHitRegion::BottomLeft
        | CacheHitRegion::BottomRight => {
            if (parent_mask & LOSSY_MASK_SPLIT) != 0 {
                if (parent_mask & (1u8 << (region as u8))) != 0 {
                    LOSSY_MASK_FULL
                } else {
                    0
                }
            } else if (parent_mask & LOSSY_MASK_FULL) != 0 {
                LOSSY_MASK_FULL
            } else {
                0
            }
        },
    }
}

const NONE_SLOT: u32 = u32::MAX;
const S3FIFO_MAX_FREQ: u8 = 3;
const PUT_RESULT_BYTES_MASK: u64 = (1u64 << 24) - 1;
const PUT_RESULT_PROMO_SHIFT: u32 = 24;
const PUT_RESULT_DICT_SHIFT: u32 = 32;
const FX_MIX_K: u64 = 0x517C_C1B7_2722_0A95;

const FLAG_OCCUPIED: u8 = 1 << 0;
const FLAG_HAS_ALPHA: u8 = 1 << 1;
const SUBSAMP_SHIFT: u8 = 2;
const SUBSAMP_MASK: u8 = 0b11 << SUBSAMP_SHIFT;
const SUB_MASK_SHIFT: u8 = 4;
const FLAG_IN_MAIN: u8 = 1 << 7;
const _: () = assert!((FLAG_IN_MAIN & PROMOTE_ALL) == 0);

/// Packs `(l2_bytes, promo_mask, dict_id)` into a single `u64` for lock-free
/// Phase-B worker reporting (`l2_bytes < 16 MiB`, `promo_mask: u8`,
/// `dict_id: u32`).
#[inline]
pub const fn pack_put_result_with_dict(l2_bytes: usize, promo_mask: u8, dict_id: u32) -> u64 {
    assert!(l2_bytes <= PUT_RESULT_BYTES_MASK as usize);
    ((dict_id as u64) << PUT_RESULT_DICT_SHIFT)
        | ((promo_mask as u64) << PUT_RESULT_PROMO_SHIFT)
        | (l2_bytes as u64)
}

/// Packs `(l2_bytes, promo_mask)` with `dict_id = 0` into a single `u64`.
#[inline]
pub const fn pack_put_result(l2_bytes: usize, promo_mask: u8) -> u64 {
    pack_put_result_with_dict(l2_bytes, promo_mask, 0)
}

#[inline]
const fn unpack_put_result(packed: u64) -> (usize, u8, u32) {
    (
        (packed & PUT_RESULT_BYTES_MASK) as usize,
        ((packed >> PUT_RESULT_PROMO_SHIFT) & 0xFF) as u8,
        (packed >> PUT_RESULT_DICT_SHIFT) as u32,
    )
}

/// Maps a quadrant `quad` inside its parent `parent` to its [`CacheHitRegion`].
#[inline]
pub fn quadrant_region(parent: TileRect, quad: TileRect) -> CacheHitRegion {
    match (quad.x - parent.x, quad.y - parent.y) {
        (0, 0) => CacheHitRegion::TopLeft,
        (dx, 0) if dx == SUBTILE_W as u32 => CacheHitRegion::TopRight,
        (0, dy) if dy == SUBTILE_H as u32 => CacheHitRegion::BottomLeft,
        (dx, dy) if dx == SUBTILE_W as u32 && dy == SUBTILE_H as u32 => CacheHitRegion::BottomRight,
        _ => unreachable!("quadrant {quad:?} not aligned to 128px grid in parent {parent:?}"),
    }
}

#[inline]
pub fn region_promote_bit(region: CacheHitRegion) -> u8 {
    match region {
        CacheHitRegion::Full => PROMOTE_PRIMARY,
        CacheHitRegion::TopLeft => PROMOTE_TOP_LEFT,
        CacheHitRegion::TopRight => PROMOTE_TOP_RIGHT,
        CacheHitRegion::BottomLeft => PROMOTE_BOTTOM_LEFT,
        CacheHitRegion::BottomRight => PROMOTE_BOTTOM_RIGHT,
    }
}

/// Computes the exact post-Phase-B lossless promotion bitmask for `payload`.
#[inline]
pub fn payload_lossless_promotion_mask(rect: TileRect, payload: &TilePayload) -> u8 {
    match payload {
        TilePayload::Leaf(LeafPayload::Jpeg { .. }) | TilePayload::CacheHit(_) => 0,
        TilePayload::Leaf(
            LeafPayload::Solid(_)
            | LeafPayload::Palette { .. }
            | LeafPayload::AosZstd { .. }
            | LeafPayload::BandRepRow { .. }
            | LeafPayload::StripRans { .. },
        ) => PROMOTE_ALL,
        TilePayload::Split(subs) => {
            if rect.w <= SUBTILE_W as u32 && rect.h <= SUBTILE_H as u32 {
                if subs
                    .iter()
                    .any(|sub| matches!(sub.payload, LeafPayload::Jpeg { .. }))
                {
                    0
                } else {
                    PROMOTE_ALL
                }
            } else {
                let mut covered_quads = 0u8;
                let mut lossy_quads = 0u8;
                for sub in subs {
                    let qmask = overlapping_quadrants_mask(rect, sub.rect);
                    covered_quads |= qmask;
                    if matches!(sub.payload, LeafPayload::Jpeg { .. }) {
                        lossy_quads |= qmask;
                    }
                }
                if lossy_quads == 0 {
                    covered_quads | PROMOTE_PRIMARY
                } else {
                    covered_quads & !lossy_quads
                }
            }
        },
    }
}

/// Shared S3-FIFO queue selection predicate used identically on `wprsd` and
/// `wprsc` so eviction order stays strictly in lockstep under both byte-bound
/// and slot-bound pressure.
#[inline]
const fn should_evict_from_small(
    config: TileCacheConfig,
    small_len: usize,
    small_bytes: usize,
    main_empty: bool,
) -> bool {
    let small_budget = config.small_budget_bytes();
    let small_slot_cap = {
        let cap = config.max_slots as usize / 10;
        if cap == 0 { 1 } else { cap }
    };
    (small_len > 0 && (small_bytes >= small_budget || small_len >= small_slot_cap)) || main_empty
}

/// Ordering rank for chroma fidelity (`Sub444 > Sub422 > Sub420`).
#[inline(always)]
pub(crate) const fn subsamp_rank(subsamp: JpegSubsamp) -> u8 {
    match subsamp {
        JpegSubsamp::Sub420 => 0,
        JpegSubsamp::Sub422 => 1,
        JpegSubsamp::Sub444 => 2,
    }
}
/// Quality class of a cached tile or sub-quadrant.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum TileQuality {
    /// Bit-exact decoded pixels (`Solid`, `Palette`, or `AosZstd`).
    Lossless,
    /// Lossy TurboJPEG decoded pixels at `(quality, subsamp)`.
    Lossy {
        quality: JpegQuality,
        subsamp: JpegSubsamp,
    },
}

impl TileQuality {
    #[inline]
    pub const fn initial_for_mode(mode: CompressionMode) -> Self {
        match mode {
            CompressionMode::Lossless | CompressionMode::Video => Self::Lossless,
            CompressionMode::Hybrid { quality, subsamp } => Self::Lossy { quality, subsamp },
        }
    }

    #[inline(always)]
    pub(crate) const fn satisfies_lossy(
        self,
        min_quality: JpegQuality,
        min_subsamp: JpegSubsamp,
    ) -> bool {
        match self {
            Self::Lossless => true,
            Self::Lossy { quality, subsamp } => {
                quality.get() >= min_quality.get()
                    && subsamp_rank(subsamp) >= subsamp_rank(min_subsamp)
            },
        }
    }

    #[inline(always)]
    pub(crate) const fn satisfies_mode(self, mode: CompressionMode) -> bool {
        match mode {
            CompressionMode::Lossless | CompressionMode::Video => matches!(self, Self::Lossless),
            CompressionMode::Hybrid { quality, subsamp } => self.satisfies_lossy(quality, subsamp),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct CacheKey {
    hash: TileHash,
    w: u32,
    h: u32,
    has_alpha: bool,
    quality: TileQuality,
}

/// Quality-independent content key tracked in `wprsd`'s S3-FIFO `Ghost` ring
/// so evicted `Small` tiles re-enter `Main` even across Hybrid/Lossless shifts.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(super) struct GhostKey {
    hash: TileHash,
    w: u32,
    h: u32,
    has_alpha: bool,
}

#[inline(always)]
const fn encode_subsamp(subsamp: JpegSubsamp) -> u8 {
    match subsamp {
        JpegSubsamp::Sub444 => 0,
        JpegSubsamp::Sub422 => 1,
        JpegSubsamp::Sub420 => 2,
    }
}

#[inline(always)]
const fn decode_subsamp(bits: u8) -> JpegSubsamp {
    match bits {
        0 => JpegSubsamp::Sub444,
        1 => JpegSubsamp::Sub422,
        _ => JpegSubsamp::Sub420,
    }
}

#[inline(always)]
const fn pack_hit_ref(hit: CacheHitRef) -> u32 {
    (hit.slot_id << 3) | (hit.region as u32)
}

#[inline(always)]
const fn unpack_hit_ref(packed: u32) -> CacheHitRef {
    const REGION_LUT: [CacheHitRegion; 8] = [
        CacheHitRegion::Full,
        CacheHitRegion::TopLeft,
        CacheHitRegion::TopRight,
        CacheHitRegion::BottomLeft,
        CacheHitRegion::BottomRight,
        CacheHitRegion::BottomRight,
        CacheHitRegion::BottomRight,
        CacheHitRegion::BottomRight,
    ];
    CacheHitRef {
        slot_id: packed >> 3,
        region: REGION_LUT[(packed & 7) as usize],
    }
}

#[inline(always)]
const fn region_from_sub_index(sub_idx: usize) -> CacheHitRegion {
    match sub_idx {
        0 => CacheHitRegion::TopLeft,
        1 => CacheHitRegion::TopRight,
        2 => CacheHitRegion::BottomLeft,
        _ => CacheHitRegion::BottomRight,
    }
}

/// Maps raster quadrant index `q` (`0..n_quads` from [`tile_quadrants`])
/// within a splittable parent of width `parent_w` to its [`CacheHitRegion`].
#[inline(always)]
const fn quad_index_to_region(parent_w: u32, q: usize) -> CacheHitRegion {
    if parent_w > SUBTILE_W as u32 {
        match q {
            0 => CacheHitRegion::TopLeft,
            1 => CacheHitRegion::TopRight,
            2 => CacheHitRegion::BottomLeft,
            _ => CacheHitRegion::BottomRight,
        }
    } else {
        match q {
            0 => CacheHitRegion::TopLeft,
            _ => CacheHitRegion::BottomLeft,
        }
    }
}

/// Returns the deterministic `(w, h)` dimensions of `region` inside a cached
/// `slot_w x slot_h` tile, matching [`tile_quadrants`].
#[inline(always)]
const fn region_dims(slot_w: u32, slot_h: u32, region: CacheHitRegion) -> (u32, u32) {
    let r = region as u32;
    if r == 0 {
        return (slot_w, slot_h);
    }
    let sw = SUBTILE_W as u32;
    let sh = SUBTILE_H as u32;
    let q = r - 1;
    let left_w = if slot_w < sw { slot_w } else { sw };
    let top_h = if slot_h < sh { slot_h } else { sh };
    let rw = if (q & 1) != 0 { slot_w - sw } else { left_w };
    let rh = if (q & 2) != 0 { slot_h - sh } else { top_h };
    (rw, rh)
}

#[inline(always)]
fn hash_tile_meta(seed: u64, hash: TileHash, meta: u64) -> u64 {
    let lo = u64::from_le_bytes([
        hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7],
    ]);
    let hi = u64::from_le_bytes([
        hash[8], hash[9], hash[10], hash[11], hash[12], hash[13], hash[14], hash[15],
    ]);
    let h = ((lo ^ seed).wrapping_mul(FX_MIX_K) ^ hi ^ meta).wrapping_mul(FX_MIX_K);
    h ^ (h >> 32)
}

#[inline(always)]
fn hash_content_class(
    seed: u64,
    hash: TileHash,
    w: u32,
    h: u32,
    has_alpha: bool,
    is_lossy: bool,
) -> u64 {
    let meta = u64::from(is_lossy)
        | (u64::from(has_alpha) << 11)
        | (u64::from(w.wrapping_sub(1) as u16) << 16)
        | (u64::from(h.wrapping_sub(1) as u16) << 32);
    hash_tile_meta(seed, hash, meta)
}

#[inline(always)]
fn hash_cache_key(seed: u64, key: &CacheKey) -> u64 {
    hash_content_class(
        seed,
        key.hash,
        key.w,
        key.h,
        key.has_alpha,
        !matches!(key.quality, TileQuality::Lossless),
    )
}

#[inline(always)]
fn hash_ghost_key(seed: u64, key: &GhostKey) -> u64 {
    let meta = (u64::from(key.has_alpha) << 11)
        | (u64::from(key.w.wrapping_sub(1) as u16) << 16)
        | (u64::from(key.h.wrapping_sub(1) as u16) << 32);
    hash_tile_meta(seed, key.hash, meta)
}

#[inline(always)]
fn hash_frame_dedup_key(seed: u64, hash: TileHash, w: u32, h: u32) -> u64 {
    let meta = u64::from(w.wrapping_sub(1) as u16) | (u64::from(h.wrapping_sub(1) as u16) << 16);
    hash_tile_meta(seed, hash, meta)
}

/// Compact 32-byte L2 slot descriptor owned by [`ServerTileCache`].
///
/// Stores the primary 128-bit hash once; optional sub-quadrant hashes for
/// splittable `> 128`px tiles live in a separate flat `sub_hashes` arena
/// indexed by `sub_base`. Dimensions are stored as `w - 1` / `h - 1` so every
/// valid tile up to `65536x1` (`TILE_PIXELS`) fits losslessly in `u16`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) struct ServerSlot {
    primary_hash: TileHash,
    bytes: u32,
    sub_base: u32,
    w_minus_1: u16,
    h_minus_1: u16,
    lossy_quality: Option<JpegQuality>,
    freq: u8,
    meta_flags: u8,
    lossless_mask: u8,
}

static_assertions::const_assert_eq!(std::mem::size_of::<ServerSlot>(), 32);

impl ServerSlot {
    const EMPTY: Self = Self {
        primary_hash: [0u8; 16],
        bytes: 0,
        sub_base: NONE_SLOT,
        w_minus_1: 0,
        h_minus_1: 0,
        lossy_quality: None,
        freq: 0,
        meta_flags: 0,
        lossless_mask: 0,
    };

    #[inline]
    fn new(
        primary_hash: TileHash,
        bytes: u32,
        sub_base: u32,
        w: u32,
        h: u32,
        has_alpha: bool,
        initial_quality: TileQuality,
        promo_mask: u8,
        sub_mask: u8,
    ) -> Self {
        assert!(w >= 1 && w <= TILE_PIXELS as u32 && h >= 1 && h <= TILE_PIXELS as u32);
        assert!(sub_mask <= 0b1111);
        let (lossy_quality, subsamp_bits, lossless_mask) = match initial_quality {
            TileQuality::Lossless => (None, 0u8, PROMOTE_ALL),
            TileQuality::Lossy { quality, subsamp } => (
                Some(quality),
                encode_subsamp(subsamp),
                promo_mask & PROMOTE_ALL,
            ),
        };
        let meta_flags = FLAG_OCCUPIED
            | (u8::from(has_alpha) << 1)
            | (subsamp_bits << SUBSAMP_SHIFT)
            | (sub_mask << SUB_MASK_SHIFT);
        Self {
            primary_hash,
            bytes,
            sub_base,
            w_minus_1: (w - 1) as u16,
            h_minus_1: (h - 1) as u16,
            lossy_quality,
            freq: 0,
            meta_flags,
            lossless_mask,
        }
    }

    #[inline(always)]
    const fn is_occupied(self) -> bool {
        (self.meta_flags & FLAG_OCCUPIED) != 0
    }

    #[inline(always)]
    const fn has_alpha(self) -> bool {
        (self.meta_flags & FLAG_HAS_ALPHA) != 0
    }

    #[inline(always)]
    const fn width(self) -> u32 {
        (self.w_minus_1 as u32) + 1
    }

    #[inline(always)]
    const fn height(self) -> u32 {
        (self.h_minus_1 as u32) + 1
    }

    #[inline(always)]
    const fn sub_mask(self) -> u8 {
        self.meta_flags >> SUB_MASK_SHIFT
    }

    #[inline(always)]
    const fn is_in_main(self) -> bool {
        (self.lossless_mask & FLAG_IN_MAIN) != 0
    }

    #[inline(always)]
    fn set_in_main(&mut self, in_main: bool) {
        if in_main {
            self.lossless_mask |= FLAG_IN_MAIN;
        } else {
            self.lossless_mask &= !FLAG_IN_MAIN;
        }
    }

    #[inline(always)]
    const fn lossless_bits(self) -> u8 {
        self.lossless_mask & PROMOTE_ALL
    }

    #[inline(always)]
    const fn region_quality(self, region: CacheHitRegion) -> TileQuality {
        if (self.lossless_mask & (1u8 << (region as u8))) != 0 {
            TileQuality::Lossless
        } else {
            match self.lossy_quality {
                Some(quality) => TileQuality::Lossy {
                    quality,
                    subsamp: decode_subsamp((self.meta_flags & SUBSAMP_MASK) >> SUBSAMP_SHIFT),
                },
                None => TileQuality::Lossless,
            }
        }
    }

    #[inline(always)]
    const fn primary_key(self) -> CacheKey {
        CacheKey {
            hash: self.primary_hash,
            w: self.width(),
            h: self.height(),
            has_alpha: self.has_alpha(),
            quality: self.region_quality(CacheHitRegion::Full),
        }
    }

    #[inline(always)]
    const fn ghost_key(self) -> GhostKey {
        GhostKey {
            hash: self.primary_hash,
            w: self.width(),
            h: self.height(),
            has_alpha: self.has_alpha(),
        }
    }
}

#[inline(always)]
fn packed_matches_key(
    slots: &[ServerSlot],
    sub_hashes: &[[TileHash; 4]],
    packed: u32,
    key: &CacheKey,
) -> bool {
    let slot = &slots[(packed >> 3) as usize];
    let r = packed & 7;
    // Compare the 128-bit hash first (fast-pathing `Full` == 0) and fold
    // `FLAG_OCCUPIED` + `FLAG_HAS_ALPHA` into one mask test so `RawTable::find`
    // inlines with zero panic paths.
    if r == 0 {
        if slot.primary_hash != key.hash {
            return false;
        }
        let want_flags = FLAG_OCCUPIED | (u8::from(key.has_alpha) << 1);
        (slot.meta_flags & (FLAG_OCCUPIED | FLAG_HAS_ALPHA)) == want_flags
            && slot.width() == key.w
            && slot.height() == key.h
            && slot.region_quality(CacheHitRegion::Full) == key.quality
    } else {
        let hit = unpack_hit_ref(packed);
        let q_idx = (hit.region as usize) - 1;
        if sub_hashes[slot.sub_base as usize][q_idx] != key.hash {
            return false;
        }
        let want_flags = FLAG_OCCUPIED | (u8::from(key.has_alpha) << 1);
        if (slot.meta_flags & (FLAG_OCCUPIED | FLAG_HAS_ALPHA)) != want_flags
            || slot.region_quality(hit.region) != key.quality
        {
            return false;
        }
        let (rw, rh) = region_dims(slot.width(), slot.height(), hit.region);
        rw == key.w && rh == key.h
    }
}

#[inline(always)]
fn packed_lossy_match(
    slots: &[ServerSlot],
    sub_hashes: &[[TileHash; 4]],
    packed: u32,
    hash: TileHash,
    w: u32,
    h: u32,
    has_alpha: bool,
    min_quality: JpegQuality,
    min_subsamp: JpegSubsamp,
) -> Option<(CacheHitRef, JpegQuality, u8)> {
    let hit = unpack_hit_ref(packed);
    let slot = &slots[hit.slot_id as usize];
    let entry_hash = match hit.region {
        CacheHitRegion::Full => &slot.primary_hash,
        _ => &sub_hashes[slot.sub_base as usize][(hit.region as usize) - 1],
    };
    if *entry_hash != hash {
        return None;
    }
    let want_flags = FLAG_OCCUPIED | (u8::from(has_alpha) << 1);
    if (slot.meta_flags & (FLAG_OCCUPIED | FLAG_HAS_ALPHA)) != want_flags {
        return None;
    }
    let TileQuality::Lossy { quality, subsamp } = slot.region_quality(hit.region) else {
        return None;
    };
    let rank = subsamp_rank(subsamp);
    if quality < min_quality || rank < subsamp_rank(min_subsamp) {
        return None;
    }
    let (rw, rh) = region_dims(slot.width(), slot.height(), hit.region);
    (rw == w && rh == h).then_some((hit, quality, rank))
}

#[inline]
fn hash_packed_entry(
    seed: u64,
    slots: &[ServerSlot],
    sub_hashes: &[[TileHash; 4]],
    packed: u32,
) -> u64 {
    let hit = unpack_hit_ref(packed);
    let slot = &slots[hit.slot_id as usize];
    assert!(
        slot.is_occupied(),
        "Indexed ServerTileCache slot must be occupied."
    );
    let (w, h) = region_dims(slot.width(), slot.height(), hit.region);
    let hash = match hit.region {
        CacheHitRegion::Full => slot.primary_hash,
        _ => sub_hashes[slot.sub_base as usize][(hit.region as usize) - 1],
    };
    let key = CacheKey {
        hash,
        w,
        h,
        has_alpha: slot.has_alpha(),
        quality: slot.region_quality(hit.region),
    };
    hash_cache_key(seed, &key)
}

#[inline]
fn index_slot_sub_quads(
    index: &mut HashTable<u32>,
    seed: u64,
    slots: &[ServerSlot],
    sub_hashes: &[[TileHash; 4]],
    slot_id: u32,
) -> u8 {
    let slot = slots[slot_id as usize];
    let mut mask = slot.sub_mask();
    if mask == 0 {
        return 0;
    }
    let mut inserted_mask = 0u8;
    let sub_base = slot.sub_base as usize;
    let slot_w = slot.width();
    let slot_h = slot.height();
    let has_alpha = slot.has_alpha();
    while mask != 0 {
        let r_idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let region = region_from_sub_index(r_idx);
        let (qw, qh) = region_dims(slot_w, slot_h, region);
        let qkey = CacheKey {
            hash: sub_hashes[sub_base][r_idx],
            w: qw,
            h: qh,
            has_alpha,
            quality: slot.region_quality(region),
        };
        let qh_val = hash_cache_key(seed, &qkey);
        if let TableEntry::Vacant(vac) = index.entry(
            qh_val,
            |&p| packed_matches_key(slots, sub_hashes, p, &qkey),
            |&p| hash_packed_entry(seed, slots, sub_hashes, p),
        ) {
            vac.insert(pack_hit_ref(CacheHitRef { slot_id, region }));
            inserted_mask |= 1u8 << r_idx;
        }
    }
    inserted_mask
}

/// Compact 32-byte intrusive FIFO slot inside [`GhostDir`], storing each
/// [`GhostKey`] once without duplicating keys across a queue and a map.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct GhostSlot {
    hash: TileHash,
    prev: u32,
    next: u32,
    w_minus_1: u16,
    h_minus_1: u16,
    flags: u8,
}

static_assertions::const_assert_eq!(std::mem::size_of::<GhostSlot>(), 32);

impl GhostSlot {
    const EMPTY: Self = Self {
        hash: [0u8; 16],
        prev: NONE_SLOT,
        next: NONE_SLOT,
        w_minus_1: 0,
        h_minus_1: 0,
        flags: 0,
    };

    #[inline(always)]
    fn new(key: GhostKey) -> Self {
        assert!(
            key.w >= 1 && key.w <= TILE_PIXELS as u32 && key.h >= 1 && key.h <= TILE_PIXELS as u32
        );
        Self {
            hash: key.hash,
            prev: NONE_SLOT,
            next: NONE_SLOT,
            w_minus_1: (key.w - 1) as u16,
            h_minus_1: (key.h - 1) as u16,
            flags: FLAG_OCCUPIED | (u8::from(key.has_alpha) << 1),
        }
    }

    #[inline(always)]
    const fn has_alpha(self) -> bool {
        (self.flags & FLAG_HAS_ALPHA) != 0
    }

    #[inline(always)]
    const fn width(self) -> u32 {
        (self.w_minus_1 as u32) + 1
    }

    #[inline(always)]
    const fn height(self) -> u32 {
        (self.h_minus_1 as u32) + 1
    }

    #[inline(always)]
    const fn key(self) -> GhostKey {
        GhostKey {
            hash: self.hash,
            w: self.width(),
            h: self.height(),
            has_alpha: self.has_alpha(),
        }
    }

    #[inline(always)]
    fn matches(&self, key: &GhostKey) -> bool {
        self.hash == key.hash
            && self.width() == key.w
            && self.height() == key.h
            && self.has_alpha() == key.has_alpha
    }
}

/// Flat bounded FIFO directory for S3-FIFO `Ghost` entries indexed by a
/// compact `HashTable<u32>` of slot indices.
#[derive(Debug)]
struct GhostDir {
    slots: Vec<GhostSlot>,
    free: Vec<u32>,
    table: HashTable<u32>,
    head: u32,
    tail: u32,
}

impl GhostDir {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            table: HashTable::new(),
            head: NONE_SLOT,
            tail: NONE_SLOT,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.table.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    fn memory_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<GhostSlot>()
            + self.free.capacity() * std::mem::size_of::<u32>()
            + self.table.allocation_size()
    }

    fn clear(&mut self, drop_backing: bool) {
        if drop_backing {
            self.slots = Vec::new();
            self.free = Vec::new();
            self.table = HashTable::new();
        } else {
            self.slots.clear();
            self.free.clear();
            self.table.clear();
        }
        self.head = NONE_SLOT;
        self.tail = NONE_SLOT;
    }

    #[inline]
    fn contains(&self, seed: u64, key: &GhostKey) -> bool {
        if self.table.is_empty() {
            return false;
        }
        let h = hash_ghost_key(seed, key);
        self.table
            .find(h, |&idx| self.slots[idx as usize].matches(key))
            .is_some()
    }

    #[inline]
    fn unlink(&mut self, idx: u32) {
        let i = idx as usize;
        let prev = self.slots[i].prev;
        let next = self.slots[i].next;
        if prev != NONE_SLOT {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NONE_SLOT {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[i].prev = NONE_SLOT;
        self.slots[i].next = NONE_SLOT;
    }

    #[inline]
    fn push_back(&mut self, idx: u32) {
        let i = idx as usize;
        let old_tail = self.tail;
        self.slots[i].prev = old_tail;
        self.slots[i].next = NONE_SLOT;
        if old_tail != NONE_SLOT {
            self.slots[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    #[inline]
    fn link_between(&mut self, idx: u32, prev: u32, next: u32) {
        let i = idx as usize;
        self.slots[i].prev = prev;
        self.slots[i].next = next;
        if prev != NONE_SLOT {
            self.slots[prev as usize].next = idx;
        } else {
            self.head = idx;
        }
        if next != NONE_SLOT {
            self.slots[next as usize].prev = idx;
        } else {
            self.tail = idx;
        }
    }

    #[inline]
    fn push_front(&mut self, idx: u32) {
        let old_head = self.head;
        self.link_between(idx, NONE_SLOT, old_head);
    }

    fn insert(&mut self, seed: u64, key: GhostKey, cap: usize, wal: Option<&mut WalRecorder>) {
        if cap == 0 {
            return;
        }
        let h = hash_ghost_key(seed, &key);
        if let Some(&idx) = self
            .table
            .find(h, |&idx| self.slots[idx as usize].matches(&key))
        {
            if self.tail != idx {
                let old_prev = self.slots[idx as usize].prev;
                let old_next = self.slots[idx as usize].next;
                self.unlink(idx);
                self.push_back(idx);
                if let Some(wal) = wal {
                    wal.record_ghost_moved_to_tail(idx, old_prev, old_next);
                }
            }
            return;
        }

        let idx = if self.table.len() >= cap {
            let old_idx = self.head;
            assert_ne!(old_idx, NONE_SLOT);
            self.unlink(old_idx);
            let old_key = self.slots[old_idx as usize].key();
            let old_h = hash_ghost_key(seed, &old_key);
            if let Ok(occ) = self.table.find_entry(old_h, |&i| i == old_idx) {
                occ.remove();
            }
            if let Some(wal) = wal {
                wal.record_ghost_replaced_head(old_idx, old_key);
            }
            old_idx
        } else if let Some(free_idx) = self.free.pop() {
            if let Some(wal) = wal {
                wal.record_ghost_inserted_from_free(free_idx);
            }
            free_idx
        } else {
            let new_idx = self.slots.len() as u32;
            self.slots.push(GhostSlot::EMPTY);
            if let Some(wal) = wal {
                wal.record_ghost_inserted_pushed(new_idx);
            }
            new_idx
        };

        self.slots[idx as usize] = GhostSlot::new(key);
        self.push_back(idx);
        let slots = &self.slots;
        self.table
            .insert_unique(h, idx, |&i| hash_ghost_key(seed, &slots[i as usize].key()));
    }

    fn remove(&mut self, seed: u64, key: &GhostKey, wal: Option<&mut WalRecorder>) {
        if self.table.is_empty() {
            return;
        }
        let h = hash_ghost_key(seed, key);
        if let Ok(occ) = self
            .table
            .find_entry(h, |&idx| self.slots[idx as usize].matches(key))
        {
            let (idx, _) = occ.remove();
            let old_key = self.slots[idx as usize].key();
            let old_prev = self.slots[idx as usize].prev;
            let old_next = self.slots[idx as usize].next;
            self.unlink(idx);
            self.slots[idx as usize] = GhostSlot::EMPTY;
            self.free.push(idx);
            if let Some(wal) = wal {
                wal.record_ghost_removed(idx, old_key, old_prev, old_next);
            }
        }
    }

    fn undo_moved_to_tail(&mut self, idx: u32, old_prev: u32, old_next: u32) {
        assert_eq!(self.tail, idx);
        self.unlink(idx);
        self.link_between(idx, old_prev, old_next);
    }

    fn undo_inserted_from_free(&mut self, seed: u64, idx: u32) {
        let key = self.slots[idx as usize].key();
        let h = hash_ghost_key(seed, &key);
        let occ = self
            .table
            .find_entry(h, |&i| i == idx)
            .expect("GhostDir WAL rollback missing inserted-from-free entry.");
        occ.remove();
        self.unlink(idx);
        self.slots[idx as usize] = GhostSlot::EMPTY;
        self.free.push(idx);
    }

    fn undo_inserted_pushed(&mut self, seed: u64, idx: u32) {
        let key = self.slots[idx as usize].key();
        let h = hash_ghost_key(seed, &key);
        let occ = self
            .table
            .find_entry(h, |&i| i == idx)
            .expect("GhostDir WAL rollback missing pushed entry.");
        occ.remove();
        self.unlink(idx);
        let popped = self.slots.pop();
        assert!(popped.is_some());
        assert_eq!(self.slots.len(), idx as usize);
    }

    fn undo_replaced_head(&mut self, seed: u64, idx: u32, old_key: GhostKey) {
        let cur_key = self.slots[idx as usize].key();
        let cur_h = hash_ghost_key(seed, &cur_key);
        let occ = self
            .table
            .find_entry(cur_h, |&i| i == idx)
            .expect("GhostDir WAL rollback missing replaced-head entry.");
        occ.remove();
        self.unlink(idx);
        self.slots[idx as usize] = GhostSlot::new(old_key);
        self.push_front(idx);
        let old_h = hash_ghost_key(seed, &old_key);
        let slots = &self.slots;
        self.table.insert_unique(old_h, idx, |&i| {
            hash_ghost_key(seed, &slots[i as usize].key())
        });
    }

    fn undo_removed(&mut self, seed: u64, idx: u32, key: GhostKey, old_prev: u32, old_next: u32) {
        let popped = self.free.pop();
        assert_eq!(popped, Some(idx));
        self.slots[idx as usize] = GhostSlot::new(key);
        self.link_between(idx, old_prev, old_next);
        let h = hash_ghost_key(seed, &key);
        let slots = &self.slots;
        self.table
            .insert_unique(h, idx, |&i| hash_ghost_key(seed, &slots[i as usize].key()));
    }

    #[cfg(test)]
    fn ordered_keys_for_test(&self) -> Vec<GhostKey> {
        let mut keys = Vec::with_capacity(self.table.len());
        let mut cur = self.head;
        while cur != NONE_SLOT {
            let slot = &self.slots[cur as usize];
            keys.push(slot.key());
            cur = slot.next;
        }
        assert_eq!(keys.len(), self.table.len());
        keys
    }
}

/// Phase-A pixel metadata carried into Phase-B encoding for a single tile.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct TileEncodeMeta {
    /// Whole-tile pixel uniformity and opacity metadata.
    pub tile: RectScanMeta,
    /// Per-quadrant metadata for splittable `> 128`px tiles (in
    /// `tile_quadrants(rect)` raster order), allowing Hybrid `Split` encoding
    /// to emit solid quadrants directly and skip alpha extraction on opaque
    /// quadrants. Non-splittable tiles leave entries `RectScanMeta::UNKNOWN`.
    pub quads: [RectScanMeta; 4],
}

impl TileEncodeMeta {
    pub const UNKNOWN: Self = Self {
        tile: RectScanMeta::UNKNOWN,
        quads: [RectScanMeta::UNKNOWN; 4],
    };

    #[inline]
    pub const fn from_rect(tile: RectScanMeta) -> Self {
        Self {
            tile,
            quads: [RectScanMeta::UNKNOWN; 4],
        }
    }
}

/// Action chosen by [`ServerTileCache::plan_frame`] for each transmitted tile.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TileCacheAction {
    /// Tile pixels match an already-cached (or intra-frame `Put`) slot.
    Hit(CacheHitRef),
    /// Entire tile is uniform `px`; emitted directly as `LeafPayload::Solid`
    /// without polluting any cache slot or reading `shadow` in Phase B.
    Solid([u8; 4]),
    /// Tile must be encoded and admitted by `wprsc` into `put.slot_id`.
    Put(CachePut),
    /// Tile must be encoded without populating any cache slot (for example,
    /// cropped dirty patch or when the per-frame `max_frame_puts` cap is
    /// reached).
    Uncached,
}

/// Compact per-quadrant hashes and scan metadata for a splittable `> 128`px
/// tile (quadrant rectangles are reconstructed on demand via
/// `tile_quadrants`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ColdSubQuads {
    pub hashes: [TileHash; 4],
    pub metas: [RectScanMeta; 4],
    pub n_quads: u8,
}

/// Per-tile metadata saved across Phase B so [`ServerTileCache::commit_frame`]
/// admits each `CachePut` into S3-FIFO once with its exact compressed byte
/// count and final post-Phase-B quality class.
pub struct PlannedPut {
    pub tile_idx: u32,
    pub put: CachePut,
    pub rect: TileRect,
    pub hash: TileHash,
    pub sub_quads: Option<ColdSubQuads>,
}

/// Output of [`ServerTileCache::plan_frame`].
pub struct FrameCachePlan {
    pub tile_rects: Vec<TileRect>,
    pub actions: Vec<TileCacheAction>,
    pub metas: Vec<TileEncodeMeta>,
    pub reset_tile_cache: Option<TileCacheConfig>,
    pub planned_puts: Vec<PlannedPut>,
    pub(crate) prev_slots_len: usize,
}

impl FrameCachePlan {
    #[inline]
    fn push_hit(&mut self, rect: TileRect, hit_ref: CacheHitRef) {
        self.tile_rects.push(rect);
        self.actions.push(TileCacheAction::Hit(hit_ref));
        self.metas.push(TileEncodeMeta::UNKNOWN);
    }

    #[inline]
    fn push_solid(&mut self, rect: TileRect, px: [u8; 4]) {
        self.tile_rects.push(rect);
        self.actions.push(TileCacheAction::Solid(px));
        self.metas.push(TileEncodeMeta::UNKNOWN);
    }

    #[inline]
    fn push_uncached(&mut self, rect: TileRect, meta: TileEncodeMeta) {
        self.tile_rects.push(rect);
        self.actions.push(TileCacheAction::Uncached);
        self.metas.push(meta);
    }
}

#[inline]
fn build_sub_quad_block(rect: TileRect, sub_quads: Option<ColdSubQuads>) -> ([TileHash; 4], u8) {
    let Some(sq) = sub_quads else {
        return ([[0u8; 16]; 4], 0);
    };
    let mut block = [[0u8; 16]; 4];
    let mut sub_mask = 0u8;
    for (q, &qhash) in sq.hashes[..usize::from(sq.n_quads)].iter().enumerate() {
        if sq.metas[q].solid_px.is_some() {
            continue;
        }
        let region = quad_index_to_region(rect.w, q);
        let r_idx = (region as usize) - 1;
        block[r_idx] = qhash;
        sub_mask |= 1u8 << r_idx;
    }
    (block, sub_mask)
}

#[inline(always)]
fn planned_put_entry_key(pp: &PlannedPut, q_slot: usize) -> (TileHash, u32, u32) {
    if q_slot == 0 {
        (pp.hash, pp.rect.w, pp.rect.h)
    } else {
        let q = q_slot - 1;
        let sq = pp
            .sub_quads
            .as_ref()
            .expect("Sub-quad frame_dedup entry must have sub_quads.");
        let region = quad_index_to_region(pp.rect.w, q);
        let (qw, qh) = region_dims(pp.rect.w, pp.rect.h, region);
        (sq.hashes[q], qw, qh)
    }
}

/// Disjoint per-slot 128-bit digest and scan-metadata table populated lock-free
/// by parallel Phase-A workers and read sequentially during
/// [`ServerTileCache::plan_frame`].
pub(crate) struct SlotScans {
    key: TileHashKey,
    slots: Vec<UnsafeCell<TileHashResult>>,
}

// SAFETY: Phase A assigns strictly disjoint slot indices to each parallel
// worker, and callers read `as_slice(&mut self)` only after workers join.
unsafe impl Sync for SlotScans {}

impl SlotScans {
    pub(crate) fn new(len: usize, key: TileHashKey) -> Self {
        Self {
            key,
            slots: (0..len)
                .map(|_| UnsafeCell::new(TileHashResult::EMPTY))
                .collect(),
        }
    }

    #[inline]
    pub(crate) fn key(&self) -> &TileHashKey {
        &self.key
    }

    /// # Safety
    /// Caller must hold exclusive ownership of `slot_idx`.
    ///
    /// # Panics
    /// Panics if `slot_idx >= self.slots.len()`.
    #[inline]
    pub(crate) unsafe fn write(&self, slot_idx: usize, scan: TileHashResult) {
        assert!(
            slot_idx < self.slots.len(),
            "SlotScans index {slot_idx} out of bounds for len {}.",
            self.slots.len()
        );
        // SAFETY: Bounds checked above; caller guarantees exclusive ownership of `slot_idx`.
        unsafe { self.slots[slot_idx].get().write(scan) };
    }

    /// Returns an immutable slice over a disjoint band of slots already
    /// populated by the calling worker.
    ///
    /// # Safety
    /// No other thread may concurrently write to `slot_base..slot_base + len`.
    ///
    /// # Panics
    /// Panics if `slot_base + len > self.slots.len()`.
    #[inline]
    pub(crate) unsafe fn band(&self, slot_base: usize, len: usize) -> &[TileHashResult] {
        let end = slot_base.checked_add(len).expect("SlotScans band overflow");
        assert!(end <= self.slots.len(), "SlotScans band out of bounds");
        // SAFETY: Bounds validated above, caller guarantees no concurrent
        // writes to `slot_base..end`, and `UnsafeCell<TileHashResult>` is
        // `#[repr(transparent)]` over `TileHashResult`.
        unsafe {
            std::slice::from_raw_parts(
                self.slots[slot_base..end].as_ptr().cast::<TileHashResult>(),
                len,
            )
        }
    }

    /// Reads the scan stored at `slot_idx`.
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of `slot_idx` (no concurrent writer).
    ///
    /// # Panics
    /// Panics if `slot_idx >= self.slots.len()`.
    #[inline]
    pub(crate) unsafe fn read(&self, slot_idx: usize) -> TileHashResult {
        assert!(slot_idx < self.slots.len(), "SlotScans index out of bounds");
        // SAFETY: Bounds checked above; caller upholds exclusive ownership of `slot_idx`.
        unsafe { self.slots[slot_idx].get().read() }
    }

    #[inline]
    pub(crate) fn as_slice(&mut self) -> &[TileHashResult] {
        // SAFETY: `&mut self` guarantees exclusive access after workers join,
        // and `UnsafeCell<TileHashResult>` has identical layout to `TileHashResult`.
        unsafe {
            std::slice::from_raw_parts(
                self.slots.as_ptr().cast::<TileHashResult>(),
                self.slots.len(),
            )
        }
    }
}

/// Per-tile result recorded during parallel cold-fill and committed
/// deterministically in `0..n_tiles` order once workers join.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ColdTileOutcome {
    None,
    Hit(u32),
    Put {
        put: CachePut,
        hash: TileHash,
        sub_quads: Option<ColdSubQuads>,
        l2_bytes: usize,
        promo_mask: u8,
        dict_id: u32,
    },
}

/// Disjoint per-tile [`ColdTileOutcome`] table populated lock-free during
/// direct parallel cold-fill and consumed once workers join.
pub(crate) struct SyncColdOutcomes {
    slots: Vec<UnsafeCell<ColdTileOutcome>>,
}

// SAFETY: Each `tile_idx` in `0..slots.len()` is claimed at most once via
// `next_tile.fetch_add(1)` before any worker writes `slots[tile_idx]`.
unsafe impl Sync for SyncColdOutcomes {}

impl SyncColdOutcomes {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            slots: (0..len)
                .map(|_| UnsafeCell::new(ColdTileOutcome::None))
                .collect(),
        }
    }

    /// # Safety
    /// Caller must hold exclusive ownership of `tile_idx`.
    ///
    /// # Panics
    /// Panics if `tile_idx >= self.slots.len()`.
    #[inline]
    pub(crate) unsafe fn write(&self, tile_idx: usize, outcome: ColdTileOutcome) {
        assert!(
            tile_idx < self.slots.len(),
            "SyncColdOutcomes index {tile_idx} out of bounds for len {}.",
            self.slots.len()
        );
        // SAFETY: Bounds checked above; caller guarantees exclusive ownership of `tile_idx`.
        unsafe { self.slots[tile_idx].get().write(outcome) };
    }

    pub(crate) fn into_vec(self) -> Vec<ColdTileOutcome> {
        self.slots.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

/// Lightweight frame-local dedup state used behind a `Mutex` during direct
/// parallel cold-fill (when [`ServerTileCache`] starts completely empty).
pub struct ColdFillDedup {
    slots: Vec<ServerSlot>,
    sub_hashes: Vec<[TileHash; 4]>,
    index: HashTable<u32>,
    hash_seed: u64,
    next_slot_id: u32,
    max_puts: u32,
}

impl ColdFillDedup {
    fn from_cache_storage(
        mut slots: Vec<ServerSlot>,
        mut sub_hashes: Vec<[TileHash; 4]>,
        mut index: HashTable<u32>,
        hash_seed: u64,
        expected_tiles: usize,
        max_puts: usize,
    ) -> Self {
        slots.clear();
        sub_hashes.clear();
        index.clear();
        let target_slots = expected_tiles.min(max_puts);
        if slots.capacity() < target_slots {
            slots.reserve(target_slots);
        }
        let target_index = target_slots.saturating_mul(5);
        if index.capacity() < target_index {
            index.reserve(target_index, |_| {
                unreachable!("index cleared before reserve")
            });
        }
        Self {
            slots,
            sub_hashes,
            index,
            hash_seed,
            next_slot_id: 0,
            max_puts: max_puts as u32,
        }
    }

    pub fn claim_tile(
        &mut self,
        rect: TileRect,
        hash: TileHash,
        sub_quads: Option<ColdSubQuads>,
        has_alpha: bool,
        initial_quality: TileQuality,
    ) -> TileCacheAction {
        let primary_key = CacheKey {
            hash,
            w: rect.w,
            h: rect.h,
            has_alpha,
            quality: initial_quality,
        };
        let ph = hash_cache_key(self.hash_seed, &primary_key);
        if let Some(&packed) = self.index.find(ph, |&p| {
            packed_matches_key(&self.slots, &self.sub_hashes, p, &primary_key)
        }) {
            return TileCacheAction::Hit(unpack_hit_ref(packed));
        }
        if self.next_slot_id >= self.max_puts {
            return TileCacheAction::Uncached;
        }
        let slot_id = self.next_slot_id;
        self.next_slot_id += 1;

        let (quad_block, sub_mask) = build_sub_quad_block(rect, sub_quads);
        let sub_base = if sub_mask != 0 {
            let block_idx = self.sub_hashes.len() as u32;
            self.sub_hashes.push(quad_block);
            block_idx
        } else {
            NONE_SLOT
        };
        assert_eq!(self.slots.len(), slot_id as usize);
        self.slots.push(ServerSlot::new(
            hash,
            0,
            sub_base,
            rect.w,
            rect.h,
            has_alpha,
            initial_quality,
            0,
            sub_mask,
        ));

        let seed = self.hash_seed;
        let _ = index_slot_sub_quads(
            &mut self.index,
            seed,
            &self.slots,
            &self.sub_hashes,
            slot_id,
        );
        let slots = &self.slots;
        let sub_hashes = &self.sub_hashes;
        self.index.insert_unique(
            ph,
            pack_hit_ref(CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            }),
            |&p| hash_packed_entry(seed, slots, sub_hashes, p),
        );
        TileCacheAction::Put(CachePut::small(slot_id))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn allocated_slots(&self) -> usize {
        self.next_slot_id as usize
    }
}

/// Metadata-only connection-wide S3-FIFO tile cache directory owned by `wprsd`.
///
/// Mirrors `wprsc`'s compressed L2 `Small` (`10%`) and `Main` (`90%`) queues
/// plus a bounded `Ghost` directory (`<= max_slots`), growing lazily on demand
/// and never duplicating pixel payloads in RAM. Each 128-bit digest is stored
/// once inside flat `slots` / `sub_hashes` / `ghost` arenas indexed by compact
/// 4-byte `HashTable<u32>` handles.
#[derive(Debug)]
pub struct ServerTileCache {
    config: TileCacheConfig,
    slots: Vec<ServerSlot>,
    slot_dict_ids: Vec<u32>,
    free_slots: Vec<u32>,
    sub_hashes: Vec<[TileHash; 4]>,
    free_sub_blocks: Vec<u32>,
    index: HashTable<u32>,
    frame_dedup: HashTable<u32>,
    small_queue: VecDeque<u32>,
    main_queue: VecDeque<u32>,
    small_bytes: usize,
    main_bytes: usize,
    ghost: GhostDir,
    hash_seed: u64,
    hash_key: TileHashKey,
    used_bytes: usize,
    occupied_count: usize,
    evictions: u64,
    reset_pending: bool,
    band_dicts: ServerBandDictTable,
    state_digest: u64,
    wal: ServerTileCacheWal,
}

impl Default for ServerTileCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerTileCache {
    pub fn new() -> Self {
        Self::with_config(TileCacheConfig::DEFAULT)
    }

    pub fn with_config(config: TileCacheConfig) -> Self {
        let clamped = config.clamped();
        Self {
            config: clamped,
            slots: Vec::new(),
            slot_dict_ids: Vec::new(),
            free_slots: Vec::new(),
            sub_hashes: Vec::new(),
            free_sub_blocks: Vec::new(),
            index: HashTable::new(),
            frame_dedup: HashTable::new(),
            small_queue: VecDeque::new(),
            main_queue: VecDeque::new(),
            small_bytes: 0,
            main_bytes: 0,
            ghost: GhostDir::new(),
            hash_seed: RandomState::new().hash_one(0u64),
            hash_key: TileHashKey::new_random(),
            used_bytes: 0,
            occupied_count: 0,
            evictions: 0,
            reset_pending: false,
            band_dicts: ServerBandDictTable::new(),
            state_digest: 0,
            wal: ServerTileCacheWal::new(),
        }
    }

    #[inline]
    pub fn config(&self) -> TileCacheConfig {
        self.config
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.config.is_enabled()
    }

    #[inline]
    pub fn is_cold(&self) -> bool {
        self.occupied_count == 0 && self.ghost.is_empty()
    }

    #[inline]
    pub fn hash_key(&self) -> &TileHashKey {
        &self.hash_key
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn band_dicts(&self) -> &ServerBandDictTable {
        &self.band_dicts
    }

    #[inline]
    pub(crate) fn band_dicts_mut(&mut self) -> &mut ServerBandDictTable {
        &mut self.band_dicts
    }

    /// Marks `surface`'s owned `BandRepRow` dictionary (if any) for wire
    /// retirement on the next emitted frame and drops its Ski-Rental state.
    pub fn retire_surface_band_dict(&mut self, client: u64, surface: u64) {
        self.band_dicts.retire_surface(client, surface);
    }

    /// Blocks until any in-flight asynchronous `BandRepRow` dictionary build
    /// finishes so the next frame installs it deterministically (for tests and
    /// reproducible frame-paced benchmarks).
    pub fn wait_for_pending_dict_build(&mut self) {
        self.band_dicts.wait_for_pending_dict_build();
    }

    /// Returns the total heap bytes currently allocated by this directory's
    /// slot arenas, hash tables, FIFO queues, and ghost directory.
    pub fn metadata_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<ServerSlot>()
            + self.slot_dict_ids.capacity() * std::mem::size_of::<u32>()
            + self.free_slots.capacity() * std::mem::size_of::<u32>()
            + self.sub_hashes.capacity() * std::mem::size_of::<[TileHash; 4]>()
            + self.free_sub_blocks.capacity() * std::mem::size_of::<u32>()
            + self.index.allocation_size()
            + self.frame_dedup.allocation_size()
            + self.small_queue.capacity() * std::mem::size_of::<u32>()
            + self.main_queue.capacity() * std::mem::size_of::<u32>()
            + self.ghost.memory_bytes()
    }

    fn clear_backing(&mut self, drop_backing: bool) {
        if drop_backing {
            self.slots = Vec::new();
            self.slot_dict_ids = Vec::new();
            self.free_slots = Vec::new();
            self.sub_hashes = Vec::new();
            self.free_sub_blocks = Vec::new();
            self.index = HashTable::new();
            self.frame_dedup = HashTable::new();
            self.small_queue = VecDeque::new();
            self.main_queue = VecDeque::new();
        } else {
            self.slots.clear();
            self.slot_dict_ids.clear();
            self.free_slots.clear();
            self.sub_hashes.clear();
            self.free_sub_blocks.clear();
            self.index.clear();
            self.frame_dedup.clear();
            self.small_queue.clear();
            self.main_queue.clear();
        }
        self.ghost.clear(drop_backing);
        self.small_bytes = 0;
        self.main_bytes = 0;
        self.used_bytes = 0;
        self.occupied_count = 0;
        self.band_dicts.clear();
        self.state_digest = 0;
        self.wal.clear_all(drop_backing);
        self.evictions = 0;
    }

    /// Clears all directory and ghost entries (call on disconnect, reconfigure,
    /// or resync), dropping oversized table capacities above 2048 slots while
    /// keeping small session tables warm to avoid repeated reallocation.
    pub fn clear(&mut self) {
        const RETAIN_SLOT_CAP: usize = 2048;
        let drop_backing = self.slots.capacity() > RETAIN_SLOT_CAP
            || self.sub_hashes.capacity() > RETAIN_SLOT_CAP
            || self.ghost.capacity() > RETAIN_SLOT_CAP;
        self.clear_backing(drop_backing);
    }

    /// Reconfigures the cache to `config.clamped()`, clearing all state and
    /// arming an in-band tile-cache reset announcement on the next emitted
    /// frame.
    pub fn reconfigure(&mut self, config: TileCacheConfig) {
        let clamped = config.clamped();
        if !clamped.is_enabled() {
            self.clear_backing(true);
        } else {
            self.clear();
        }
        self.config = clamped;
        self.reset_pending = true;
    }

    /// Moves `self.{slots, sub_hashes, index}` into a pre-reserved
    /// [`ColdFillDedup`] for direct parallel cold-fill encoding, avoiding
    /// double hash-table construction.
    pub fn take_cold_fill_dedup(&mut self, expected_tiles: usize) -> ColdFillDedup {
        assert!(self.is_cold());
        self.free_slots.clear();
        self.free_sub_blocks.clear();
        let slots = std::mem::take(&mut self.slots);
        let sub_hashes = std::mem::take(&mut self.sub_hashes);
        let index = std::mem::take(&mut self.index);
        ColdFillDedup::from_cache_storage(
            slots,
            sub_hashes,
            index,
            self.hash_seed,
            expected_tiles,
            self.config.max_frame_puts(),
        )
    }

    pub fn abort_cold_fill(&mut self, mut dedup: ColdFillDedup) {
        dedup.slots.clear();
        dedup.sub_hashes.clear();
        dedup.index.clear();
        self.slots = dedup.slots;
        self.sub_hashes = dedup.sub_hashes;
        self.index = dedup.index;
        self.reset_for_peer();
    }

    /// Returns `true` if an in-band reset has been armed and not yet emitted
    /// on a wire frame header.
    #[inline]
    pub fn is_reset_pending(&self) -> bool {
        self.reset_pending
    }

    /// Marks the next emitted [`crate::format::RawBufferHeader`]
    /// to carry `reset_tile_cache = Some(self.config)` so `wprsc` clears its
    /// cache in band.
    pub fn mark_reset_pending(&mut self) {
        self.reset_pending = true;
    }

    /// Clears the directory while keeping `self.config`, and arms an in-band
    /// reset on the next frame (used on `BufferResyncRequested` and mid-stream
    /// disconnects).
    pub fn reset_for_peer(&mut self) {
        self.clear();
        self.reset_pending = true;
    }

    #[inline]
    pub fn occupied_slots(&self) -> usize {
        self.occupied_count
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn small_slots(&self) -> usize {
        self.small_queue.len()
    }

    #[inline]
    pub fn main_slots(&self) -> usize {
        self.main_queue.len()
    }

    #[inline]
    pub fn ghost_len(&self) -> usize {
        self.ghost.len()
    }

    #[inline]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// O(1) incremental XOR digest over all occupied L2 slots
    /// `(slot_id, l2_bytes, freq, in_main, dict_id)`, `0` when empty.
    #[inline]
    pub fn state_digest(&self) -> u64 {
        self.state_digest
    }

    /// Monotonic cache sequence number of the latest committed frame (`0` when
    /// cold or reset).
    #[inline]
    pub fn committed_seq(&self) -> u64 {
        self.wal.committed_seq()
    }

    /// Returns the recorded post-commit XOR `state_digest` for `seq` when
    /// still known in the bounded digest history (or `state_digest()` when
    /// `seq == committed_seq()`), used for `Event::FrameAck` lockstep checks.
    #[inline]
    pub fn expected_digest_at(&self, seq: u64) -> Option<u64> {
        self.wal.expected_digest_at(seq, self.state_digest)
    }

    /// Returns the expected XOR `state_digest` at `target_seq` if and only if
    /// `target_seq` is either `committed_seq()` or continuously reachable via
    /// the retained WAL undo ring (no gaps or barriers).
    #[inline]
    pub fn expected_resume_digest_at(&self, target_seq: u64) -> Option<u64> {
        self.wal
            .expected_resume_digest_at(target_seq, self.state_digest)
    }

    /// Prunes WAL frames and digest history superseded by a client-confirmed
    /// `acked_seq`, keeping frames needed to roll back to `acked_seq` itself.
    #[inline]
    pub fn prune_wal_through(&mut self, acked_seq: u64) {
        self.wal.prune_through(acked_seq);
    }

    /// Undoes headroom `slot_id` allocations performed by [`Self::plan_frame`]
    /// when Phase B disconnects before committing, preserving the committed
    /// directory and WAL state intact.
    pub fn abort_planned_frame(&mut self, plan: &FrameCachePlan) {
        if plan.reset_tile_cache.is_some() {
            self.reset_pending = true;
        }
        self.slots.truncate(plan.prev_slots_len);
        if self.slot_dict_ids.len() > plan.prev_slots_len {
            self.slot_dict_ids.truncate(plan.prev_slots_len);
        }
        for planned in plan.planned_puts.iter().rev() {
            if (planned.put.slot_id as usize) < plan.prev_slots_len {
                self.free_slots.push(planned.put.slot_id);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn recompute_xor_digest(&self) -> u64 {
        let mut acc = 0u64;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.is_occupied() {
                let dict_id = self.slot_dict_ids.get(idx).copied().unwrap_or(0);
                acc ^= slot_digest_term(
                    idx as u32,
                    slot.bytes as usize,
                    slot.freq,
                    slot.is_in_main(),
                    dict_id,
                );
            }
        }
        acc
    }

    #[cfg(test)]
    pub(crate) fn set_wal_limits(&mut self, max_frames: usize, max_ops: usize, max_bytes: usize) {
        self.wal.set_limits(max_frames, max_ops, max_bytes);
    }

    #[cfg(test)]
    pub(crate) fn wal_frame_count(&self) -> usize {
        self.wal.frame_count()
    }

    #[cfg(test)]
    pub(crate) fn wal_live_bytes(&self) -> usize {
        self.wal.total_live_bytes()
    }

    #[cfg(test)]
    pub(crate) fn wal_allocated_bytes(&self) -> usize {
        self.wal.allocated_bytes()
    }

    #[cfg(test)]
    pub(crate) fn l2_table_len(&self) -> usize {
        self.slots.len()
    }

    #[cfg(test)]
    pub(crate) fn sub_hashes_len(&self) -> usize {
        self.sub_hashes.len()
    }

    #[cfg(test)]
    pub(crate) fn ghost_arena_len(&self) -> usize {
        self.ghost.slots.len()
    }

    #[cfg(test)]
    pub(crate) fn index_len(&self) -> usize {
        self.index.len()
    }

    #[cfg(test)]
    pub(crate) fn l2_slot_states(&self) -> Vec<(u32, u8, usize)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| {
                slot.is_occupied()
                    .then_some((id as u32, slot.freq, slot.bytes as usize))
            })
            .collect()
    }

    #[inline]
    pub fn take_reset_pending(&mut self) -> Option<TileCacheConfig> {
        std::mem::take(&mut self.reset_pending).then_some(self.config)
    }

    #[inline]
    fn alloc_fresh_slot_id(&mut self) -> Option<u32> {
        if let Some(id) = self.free_slots.pop() {
            assert!(!self.slots[id as usize].is_occupied());
            return Some(id);
        }
        let limit = self.config.slot_id_limit();
        if self.slots.len() < limit {
            let id = self.slots.len() as u32;
            self.slots.push(ServerSlot::EMPTY);
            return Some(id);
        }
        None
    }

    #[inline]
    fn alloc_sub_block(
        &mut self,
        block: [TileHash; 4],
    ) -> (u32, bool, Option<(u32, [TileHash; 4])>) {
        if let Some(block_idx) = self.free_sub_blocks.pop() {
            let prev_block = std::mem::replace(&mut self.sub_hashes[block_idx as usize], block);
            (block_idx, false, Some((block_idx, prev_block)))
        } else {
            let block_idx = self.sub_hashes.len() as u32;
            self.sub_hashes.push(block);
            (block_idx, true, None)
        }
    }

    #[inline]
    fn remove_index_if_matches(&mut self, hash: u64, expected_packed: u32) -> bool {
        if let Ok(occ) = self.index.find_entry(hash, |&p| p == expected_packed) {
            occ.remove();
            true
        } else {
            false
        }
    }

    fn evict_slot(
        &mut self,
        slot_id: u32,
        record_ghost: bool,
        from_main: bool,
        mut wal: Option<&mut WalRecorder>,
    ) {
        let idx = slot_id as usize;
        let slot = self.slots[idx];
        assert!(slot.is_occupied());

        let seed = self.hash_seed;
        let primary_key = slot.primary_key();
        let mut removed_index_mask = 0u8;
        if self.remove_index_if_matches(
            hash_cache_key(seed, &primary_key),
            pack_hit_ref(CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            }),
        ) {
            removed_index_mask |= 1;
        }

        let mut mask = slot.sub_mask();
        let mut evicted_sub_block = None;
        if mask != 0 {
            let sub_base = slot.sub_base as usize;
            evicted_sub_block = Some(self.sub_hashes[sub_base]);
            let slot_w = slot.width();
            let slot_h = slot.height();
            let has_alpha = slot.has_alpha();
            while mask != 0 {
                let r_idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let region = region_from_sub_index(r_idx);
                let (qw, qh) = region_dims(slot_w, slot_h, region);
                let qkey = CacheKey {
                    hash: self.sub_hashes[sub_base][r_idx],
                    w: qw,
                    h: qh,
                    has_alpha,
                    quality: slot.region_quality(region),
                };
                if self.remove_index_if_matches(
                    hash_cache_key(seed, &qkey),
                    pack_hit_ref(CacheHitRef { slot_id, region }),
                ) {
                    removed_index_mask |= 1u8 << (r_idx + 1);
                }
            }
            self.free_sub_blocks.push(slot.sub_base);
        }

        if record_ghost {
            self.ghost.insert(
                seed,
                slot.ghost_key(),
                self.config.max_slots as usize,
                wal.as_deref_mut(),
            );
        }
        let prev_dict_id = if let Some(dict_slot) = self.slot_dict_ids.get_mut(idx) {
            let prev = std::mem::replace(dict_slot, 0);
            if prev != 0 {
                self.band_dicts.dec_l2_ref(prev);
            }
            prev
        } else {
            0
        };
        let bytes = slot.bytes as usize;
        self.state_digest ^=
            slot_digest_term(slot_id, bytes, slot.freq, slot.is_in_main(), prev_dict_id);
        self.evictions = self.evictions.saturating_add(1);
        self.used_bytes -= bytes;
        self.occupied_count -= 1;
        self.slots[idx] = ServerSlot::EMPTY;
        self.free_slots.push(slot_id);
        if let Some(wal) = wal {
            wal.record_evict_slot(
                slot_id,
                from_main,
                slot,
                prev_dict_id,
                evicted_sub_block,
                removed_index_mask,
            );
        }
    }

    /// Runs S3-FIFO evictions until there is room for one new entry of
    /// `need_bytes <= self.config.l2_budget_bytes`.
    fn evict_for_insert(&mut self, need_bytes: usize, mut wal: Option<&mut WalRecorder>) {
        let max_slots = self.config.max_slots as usize;
        let budget = self.config.l2_budget_bytes as usize;
        assert!(need_bytes <= budget && max_slots > 0);
        while self.occupied_count >= max_slots || self.used_bytes + need_bytes > budget {
            assert!(self.occupied_count > 0);
            if should_evict_from_small(
                self.config,
                self.small_queue.len(),
                self.small_bytes,
                self.main_queue.is_empty(),
            ) {
                let slot_id = self
                    .small_queue
                    .pop_front()
                    .expect("S3-FIFO small_queue must be non-empty.");
                let idx = slot_id as usize;
                let slot_bytes = self.slots[idx].bytes as usize;
                self.small_bytes -= slot_bytes;
                let old_freq = self.slots[idx].freq;
                if old_freq > 0 {
                    let dict_id = self.slot_dict_ids.get(idx).copied().unwrap_or(0);
                    self.slots[idx].freq = 0;
                    self.slots[idx].set_in_main(true);
                    self.main_queue.push_back(slot_id);
                    self.main_bytes += slot_bytes;
                    self.state_digest ^= slot_digest_term_delta(
                        slot_id, slot_bytes, dict_id, old_freq, false, 0, true,
                    );
                    if let Some(wal) = wal.as_deref_mut() {
                        wal.record_small_to_main(slot_id, old_freq);
                    }
                } else {
                    self.evict_slot(slot_id, true, false, wal.as_deref_mut());
                }
            } else {
                let slot_id = self
                    .main_queue
                    .pop_front()
                    .expect("S3-FIFO main_queue must be non-empty.");
                let idx = slot_id as usize;
                let slot_bytes = self.slots[idx].bytes as usize;
                let old_freq = self.slots[idx].freq;
                if old_freq > 0 {
                    let new_freq = old_freq - 1;
                    let dict_id = self.slot_dict_ids.get(idx).copied().unwrap_or(0);
                    self.slots[idx].freq = new_freq;
                    self.main_queue.push_back(slot_id);
                    self.state_digest ^= slot_digest_term_delta(
                        slot_id, slot_bytes, dict_id, old_freq, true, new_freq, true,
                    );
                    if let Some(wal) = wal.as_deref_mut() {
                        wal.record_main_reinsert(slot_id);
                    }
                } else {
                    self.main_bytes -= slot_bytes;
                    self.evict_slot(slot_id, false, true, wal.as_deref_mut());
                }
            }
        }
    }

    /// Inspects an occupied inter-frame slot referenced by `hit_ref` and
    /// returns its degraded-JPEG bitmask relative to `tier0_mode`, or `None`
    /// when `hit_ref` refers to an uncommitted intra-frame `CachePut`.
    #[inline]
    pub(crate) fn slot_hit_lossy_mask(
        &self,
        hit_ref: CacheHitRef,
        tier0_mode: CompressionMode,
    ) -> Option<u8> {
        let slot = self
            .slots
            .get(hit_ref.slot_id as usize)
            .filter(|s| s.is_occupied())?;
        if slot
            .region_quality(hit_ref.region)
            .satisfies_mode(tier0_mode)
        {
            return Some(0);
        }
        let lossless_bits = slot.lossless_bits();
        if hit_ref.region == CacheHitRegion::Full && lossless_bits != 0 {
            Some(LOSSY_MASK_SPLIT | ((!lossless_bits) & LOSSY_QUAD_BITS))
        } else {
            Some(LOSSY_MASK_FULL)
        }
    }

    #[inline]
    fn lookup_lossless(
        &self,
        hash: TileHash,
        w: u32,
        h: u32,
        has_alpha: bool,
    ) -> Option<CacheHitRef> {
        if self.index.is_empty() {
            return None;
        }
        let key = CacheKey {
            hash,
            w,
            h,
            has_alpha,
            quality: TileQuality::Lossless,
        };
        let h_val = hash_cache_key(self.hash_seed, &key);
        self.index
            .find(h_val, |&p| {
                packed_matches_key(&self.slots, &self.sub_hashes, p, &key)
            })
            .map(|&p| unpack_hit_ref(p))
    }

    /// Looks up the highest-quality cached `Lossy` entry matching
    /// `(hash, w, h, has_alpha)` whose quality and chroma subsampling are both
    /// `>=` `(min_quality, min_subsamp)`.
    #[inline]
    fn lookup_lossy_at_least(
        &self,
        hash: TileHash,
        w: u32,
        h: u32,
        has_alpha: bool,
        min_quality: JpegQuality,
        min_subsamp: JpegSubsamp,
    ) -> Option<CacheHitRef> {
        if self.index.is_empty() {
            return None;
        }
        let h_val = hash_content_class(self.hash_seed, hash, w, h, has_alpha, true);
        let mut best: Option<(CacheHitRef, JpegQuality, u8)> = None;
        let _ = self.index.find(h_val, |&p| {
            if let Some((hit, quality, rank)) = packed_lossy_match(
                &self.slots,
                &self.sub_hashes,
                p,
                hash,
                w,
                h,
                has_alpha,
                min_quality,
                min_subsamp,
            ) && best.is_none_or(|(_, bq, br)| (quality, rank) > (bq, br))
            {
                best = Some((hit, quality, rank));
            }
            false
        });
        best.map(|(hit, _, _)| hit)
    }

    #[inline]
    fn lookup(
        &self,
        hash: TileHash,
        w: u32,
        h: u32,
        has_alpha: bool,
        mode: CompressionMode,
    ) -> Option<CacheHitRef> {
        if let Some(hit_ref) = self.lookup_lossless(hash, w, h, has_alpha) {
            return Some(hit_ref);
        }
        if let CompressionMode::Hybrid { quality, subsamp } = mode {
            return self.lookup_lossy_at_least(hash, w, h, has_alpha, quality, subsamp);
        }
        None
    }

    #[inline]
    fn try_push_all_quads_lossless(
        &self,
        quads: &[TileRect; 4],
        quad_hashes: &[TileHash; 4],
        quad_metas: &[RectScanMeta; 4],
        n_quads: usize,
        has_alpha: bool,
        plan: &mut FrameCachePlan,
    ) -> bool {
        let mut all_quads_lossless = [None; 4];
        let mut any_cached_lossless = false;
        let all_lossless = (0..n_quads).all(|q| {
            if quad_metas[q].solid_px.is_some() {
                return true;
            }
            let qrect = quads[q];
            if let Some(qhit) = self.lookup_lossless(quad_hashes[q], qrect.w, qrect.h, has_alpha) {
                all_quads_lossless[q] = Some(qhit);
                any_cached_lossless = true;
                true
            } else {
                false
            }
        });
        if all_lossless && any_cached_lossless {
            for q in 0..n_quads {
                if let Some(px) = quad_metas[q].solid_px {
                    plan.push_solid(quads[q], px);
                } else {
                    plan.push_hit(quads[q], all_quads_lossless[q].unwrap());
                }
            }
            true
        } else {
            false
        }
    }

    /// Resolves an inter-frame miss via intra-frame dedup (`self.frame_dedup`),
    /// checks `self.ghost` for `admit_main`, and allocates a fresh headroom
    /// `slot_id` without touching any live slot or `self.index`.
    ///
    /// When `allow_admit` is `false` (motion/churn admission bypass), misses
    /// emit uncached tiles directly without touching `self.frame_dedup`,
    /// `self.ghost`, or slot allocation.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn plan_miss(
        &mut self,
        plan: &mut FrameCachePlan,
        rect: TileRect,
        hash: TileHash,
        meta: TileEncodeMeta,
        sub_quads: Option<ColdSubQuads>,
        has_alpha: bool,
        has_ghost: bool,
        max_frame_puts: usize,
        allow_admit: bool,
    ) {
        if !allow_admit {
            plan.push_uncached(rect, meta);
            return;
        }
        let seed = self.hash_seed;
        let fh = hash_frame_dedup_key(seed, hash, rect.w, rect.h);
        if !self.frame_dedup.is_empty()
            && let Some(&packed) = self.frame_dedup.find(fh, |&p| {
                let (ehash, ew, eh) =
                    planned_put_entry_key(&plan.planned_puts[(p >> 3) as usize], (p & 7) as usize);
                ehash == hash && ew == rect.w && eh == rect.h
            })
        {
            let put_idx = (packed >> 3) as usize;
            let q_slot = (packed & 7) as usize;
            let pp = &plan.planned_puts[put_idx];
            let region = if q_slot == 0 {
                CacheHitRegion::Full
            } else {
                quad_index_to_region(pp.rect.w, q_slot - 1)
            };
            plan.push_hit(
                rect,
                CacheHitRef {
                    slot_id: pp.put.slot_id,
                    region,
                },
            );
            return;
        }
        if plan.planned_puts.len() < max_frame_puts
            && let Some(slot_id) = self.alloc_fresh_slot_id()
        {
            let admit_main = has_ghost
                && self.ghost.contains(
                    seed,
                    &GhostKey {
                        hash,
                        w: rect.w,
                        h: rect.h,
                        has_alpha,
                    },
                );
            let put = CachePut {
                slot_id,
                admit_main,
            };
            let tile_idx = plan.tile_rects.len() as u32;
            let put_idx = plan.planned_puts.len() as u32;
            plan.planned_puts.push(PlannedPut {
                tile_idx,
                put,
                rect,
                hash,
                sub_quads,
            });
            let planned_puts = &plan.planned_puts;
            if let Some(sq) = sub_quads {
                for (q, &qhash) in sq.hashes[..usize::from(sq.n_quads)].iter().enumerate() {
                    if sq.metas[q].solid_px.is_some() {
                        continue;
                    }
                    let region = quad_index_to_region(rect.w, q);
                    let (qw, qh) = region_dims(rect.w, rect.h, region);
                    let qfh = hash_frame_dedup_key(seed, qhash, qw, qh);
                    if let TableEntry::Vacant(vac) = self.frame_dedup.entry(
                        qfh,
                        |&p| {
                            let (ehash, ew, eh) = planned_put_entry_key(
                                &planned_puts[(p >> 3) as usize],
                                (p & 7) as usize,
                            );
                            ehash == qhash && ew == qw && eh == qh
                        },
                        |&p| {
                            let (ehash, ew, eh) = planned_put_entry_key(
                                &planned_puts[(p >> 3) as usize],
                                (p & 7) as usize,
                            );
                            hash_frame_dedup_key(seed, ehash, ew, eh)
                        },
                    ) {
                        vac.insert((put_idx << 3) | ((q + 1) as u32));
                    }
                }
            }
            // Primary key was confirmed absent above, and every sub-quadrant
            // has strictly smaller dimensions than a splittable parent.
            self.frame_dedup.insert_unique(fh, put_idx << 3, |&p| {
                let (ehash, ew, eh) =
                    planned_put_entry_key(&planned_puts[(p >> 3) as usize], (p & 7) as usize);
                hash_frame_dedup_key(seed, ehash, ew, eh)
            });

            plan.tile_rects.push(rect);
            plan.actions.push(TileCacheAction::Put(put));
            plan.metas.push(meta);
        } else {
            plan.push_uncached(rect, meta);
        }
    }

    /// Attempts to satisfy a `> 128`px tile from already-cached parent or
    /// all-lossless quadrant entries (preferring lossless hits in Hybrid mode).
    /// Returns `true` and appends `Hit` / `Solid` entries to `plan` when fully
    /// satisfied.
    #[allow(clippy::too_many_arguments)]
    fn try_hit_splittable_parent(
        &self,
        rect: TileRect,
        parent_hash: TileHash,
        quads: &[TileRect; 4],
        quad_hashes: &[TileHash; 4],
        quad_metas: &[RectScanMeta; 4],
        n_quads: usize,
        has_alpha: bool,
        mode: CompressionMode,
        plan: &mut FrameCachePlan,
    ) -> bool {
        if let Some(hit_ref) = self.lookup_lossless(parent_hash, rect.w, rect.h, has_alpha) {
            plan.push_hit(rect, hit_ref);
            return true;
        }
        let CompressionMode::Hybrid { quality, subsamp } = mode else {
            return false;
        };
        if self.try_push_all_quads_lossless(
            quads,
            quad_hashes,
            quad_metas,
            n_quads,
            has_alpha,
            plan,
        ) {
            return true;
        }
        if let Some(hit_ref) =
            self.lookup_lossy_at_least(parent_hash, rect.w, rect.h, has_alpha, quality, subsamp)
        {
            plan.push_hit(rect, hit_ref);
            return true;
        }
        false
    }

    /// Resolves inter-frame lookups, intra-frame miss deduplication, headroom
    /// `slot_id` allocation, and `Ghost` admission planning in a single
    /// deterministic raster-order pass over all dirty entries.
    ///
    /// Does not mutate `self.index`, `self.ghost`, or S3-FIFO queues; caller
    /// must invoke [`Self::commit_frame`] (or [`Self::reset_for_peer`] on
    /// disconnect) once Phase B finishes encoding and reports exact compressed
    /// `l2_bytes`.
    pub fn plan_frame(
        &mut self,
        base_entries: &[BaseScanEntry],
        dirty_slots: Option<&[AtomicU32]>,
        slot_scans: &[TileHashResult],
        has_alpha: bool,
        mode: CompressionMode,
    ) -> FrameCachePlan {
        self.plan_frame_with_admission(base_entries, dirty_slots, slot_scans, has_alpha, mode, true)
    }

    /// Like [`Self::plan_frame`], with explicit control over whether cache
    /// misses admit new `CachePut` slots into L2 (`allow_admit = false` keeps
    /// all inter-frame `CacheHit` lookups and `Solid` fast paths active while
    /// emitting misses uncached to stop sustained full-motion churn).
    #[instrument(skip_all, level = "debug")]
    pub fn plan_frame_with_admission(
        &mut self,
        base_entries: &[BaseScanEntry],
        dirty_slots: Option<&[AtomicU32]>,
        slot_scans: &[TileHashResult],
        has_alpha: bool,
        mode: CompressionMode,
        allow_admit: bool,
    ) -> FrameCachePlan {
        enum QuadGridItem {
            Hit {
                rect: TileRect,
                hit_ref: CacheHitRef,
            },
            Solid {
                rect: TileRect,
                px: [u8; 4],
            },
            Miss {
                rect: TileRect,
                hash: TileHash,
                meta: TileEncodeMeta,
            },
        }

        assert!(self.is_enabled());
        assert!(self.frame_dedup.is_empty());

        let init_cap = if dirty_slots.is_none() {
            base_entries.len()
        } else {
            0
        };
        let mut plan = FrameCachePlan {
            tile_rects: Vec::with_capacity(init_cap),
            actions: Vec::with_capacity(init_cap),
            metas: Vec::with_capacity(init_cap),
            reset_tile_cache: None,
            planned_puts: Vec::new(),
            prev_slots_len: self.slots.len(),
        };
        let max_frame_puts = self.config.max_frame_puts();
        let has_ghost = allow_admit && !self.ghost.is_empty();

        for entry in base_entries {
            match *entry {
                BaseScanEntry::Strip1D { rect, slot_idx } => {
                    let is_dirty = dirty_slots.is_none_or(|slots| {
                        slots[slot_idx].load(Ordering::Relaxed) != SlotDirty::CLEAN_RAW
                    });
                    if !is_dirty {
                        continue;
                    }
                    let scan = slot_scans[slot_idx];
                    if let Some(px) = scan.meta.solid_px {
                        plan.push_solid(rect, px);
                    } else if let Some(hit_ref) =
                        self.lookup(scan.hash, rect.w, rect.h, has_alpha, mode)
                    {
                        plan.push_hit(rect, hit_ref);
                    } else {
                        self.plan_miss(
                            &mut plan,
                            rect,
                            scan.hash,
                            TileEncodeMeta::from_rect(scan.meta),
                            None,
                            has_alpha,
                            has_ghost,
                            max_frame_puts,
                            allow_admit,
                        );
                    }
                },
                BaseScanEntry::Tile2D {
                    rect,
                    quad_slots,
                    n_quads,
                } => {
                    let mut states = [SlotDirty::Clean; 4];
                    let mut full_count = 0usize;
                    let mut dirty_count = 0usize;
                    for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                        let st = match dirty_slots {
                            None => SlotDirty::Full,
                            Some(slots) => SlotDirty::decode(slots[slot].load(Ordering::Relaxed)),
                        };
                        states[q] = st;
                        match st {
                            SlotDirty::Clean => {},
                            SlotDirty::Full => {
                                full_count += 1;
                                dirty_count += 1;
                            },
                            SlotDirty::Cropped { .. } => {
                                dirty_count += 1;
                            },
                        }
                    }
                    if dirty_count == 0 {
                        continue;
                    }
                    if full_count == n_quads {
                        if n_quads == 1 {
                            let scan = slot_scans[quad_slots[0]];
                            if let Some(px) = scan.meta.solid_px {
                                plan.push_solid(rect, px);
                            } else if let Some(hit_ref) =
                                self.lookup(scan.hash, rect.w, rect.h, has_alpha, mode)
                            {
                                plan.push_hit(rect, hit_ref);
                            } else {
                                self.plan_miss(
                                    &mut plan,
                                    rect,
                                    scan.hash,
                                    TileEncodeMeta::from_rect(scan.meta),
                                    None,
                                    has_alpha,
                                    has_ghost,
                                    max_frame_puts,
                                    allow_admit,
                                );
                            }
                            continue;
                        }

                        let (quads, _) = tile_quadrants(rect);
                        let mut quad_hashes = [[0u8; 16]; 4];
                        let mut quad_metas = [RectScanMeta::UNKNOWN; 4];
                        for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                            let scan = slot_scans[slot];
                            quad_hashes[q] = scan.hash;
                            quad_metas[q] = scan.meta;
                        }
                        let parent_meta = RectScanMeta::combine(&quad_metas[..n_quads]);
                        if let Some(px) = parent_meta.solid_px {
                            plan.push_solid(rect, px);
                            continue;
                        }
                        let parent_hash = combine_quad_hashes(
                            &self.hash_key,
                            rect.w,
                            rect.h,
                            &quad_hashes[..n_quads],
                        );
                        if self.try_hit_splittable_parent(
                            rect,
                            parent_hash,
                            &quads,
                            &quad_hashes,
                            &quad_metas,
                            n_quads,
                            has_alpha,
                            mode,
                            &mut plan,
                        ) {
                            continue;
                        }

                        let mut quad_hits = [None; 4];
                        let mut any_quad_hit = false;
                        for q in 0..n_quads {
                            if quad_metas[q].solid_px.is_some() {
                                continue;
                            }
                            let qrect = quads[q];
                            if let Some(qhit) =
                                self.lookup(quad_hashes[q], qrect.w, qrect.h, has_alpha, mode)
                            {
                                quad_hits[q] = Some(qhit);
                                any_quad_hit = true;
                            }
                        }
                        if any_quad_hit {
                            for q in 0..n_quads {
                                if let Some(px) = quad_metas[q].solid_px {
                                    plan.push_solid(quads[q], px);
                                } else if let Some(hit_ref) = quad_hits[q] {
                                    plan.push_hit(quads[q], hit_ref);
                                } else {
                                    self.plan_miss(
                                        &mut plan,
                                        quads[q],
                                        quad_hashes[q],
                                        TileEncodeMeta::from_rect(quad_metas[q]),
                                        None,
                                        has_alpha,
                                        has_ghost,
                                        max_frame_puts,
                                        allow_admit,
                                    );
                                }
                            }
                        } else {
                            self.plan_miss(
                                &mut plan,
                                rect,
                                parent_hash,
                                TileEncodeMeta {
                                    tile: parent_meta,
                                    quads: quad_metas,
                                },
                                Some(ColdSubQuads {
                                    hashes: quad_hashes,
                                    metas: quad_metas,
                                    n_quads: n_quads as u8,
                                }),
                                has_alpha,
                                has_ghost,
                                max_frame_puts,
                                allow_admit,
                            );
                        }
                    } else {
                        let (quads, _) = tile_quadrants(rect);
                        let mut quad_hashes = [[0u8; 16]; 4];
                        let mut quad_metas = [RectScanMeta::UNKNOWN; 4];
                        let mut all_hashed = dirty_count == n_quads && n_quads > 1;
                        for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                            if matches!(
                                states[q],
                                SlotDirty::Full
                                    | SlotDirty::Cropped {
                                        has_quad_hash: true,
                                        ..
                                    }
                            ) {
                                let scan = slot_scans[slot];
                                quad_hashes[q] = scan.hash;
                                quad_metas[q] = scan.meta;
                            } else {
                                all_hashed = false;
                            }
                        }
                        let parent_hash = all_hashed
                            .then(|| RectScanMeta::combine(&quad_metas[..n_quads]))
                            .filter(|pm| pm.solid_px.is_none())
                            .map(|_| {
                                combine_quad_hashes(
                                    &self.hash_key,
                                    rect.w,
                                    rect.h,
                                    &quad_hashes[..n_quads],
                                )
                            });
                        if let Some(ph) = parent_hash
                            && self.try_hit_splittable_parent(
                                rect,
                                ph,
                                &quads,
                                &quad_hashes,
                                &quad_metas,
                                n_quads,
                                has_alpha,
                                mode,
                                &mut plan,
                            )
                        {
                            continue;
                        }

                        let mut resolved_grid: [Option<QuadGridItem>; 4] = [None, None, None, None];
                        let mut crop_miss_grid: [Option<(TileRect, RectScanMeta)>; 4] = [None; 4];
                        for q in 0..n_quads {
                            let qrect = quads[q];
                            let qmeta = quad_metas[q];
                            let grid_slot = quad_grid_slot(rect, qrect);
                            match states[q] {
                                SlotDirty::Clean => {},
                                SlotDirty::Full => {
                                    if let Some(px) = qmeta.solid_px {
                                        resolved_grid[grid_slot] =
                                            Some(QuadGridItem::Solid { rect: qrect, px });
                                    } else {
                                        let hash = quad_hashes[q];
                                        if let Some(hit_ref) =
                                            self.lookup(hash, qrect.w, qrect.h, has_alpha, mode)
                                        {
                                            resolved_grid[grid_slot] = Some(QuadGridItem::Hit {
                                                rect: qrect,
                                                hit_ref,
                                            });
                                        } else {
                                            resolved_grid[grid_slot] = Some(QuadGridItem::Miss {
                                                rect: qrect,
                                                hash,
                                                meta: TileEncodeMeta::from_rect(qmeta),
                                            });
                                        }
                                    }
                                },
                                SlotDirty::Cropped {
                                    min_x,
                                    max_x,
                                    min_y,
                                    max_y,
                                    has_quad_hash,
                                } => {
                                    if has_quad_hash
                                        && qmeta.solid_px.is_none()
                                        && let Some(hit_ref) = self.lookup(
                                            quad_hashes[q],
                                            qrect.w,
                                            qrect.h,
                                            has_alpha,
                                            mode,
                                        )
                                    {
                                        resolved_grid[grid_slot] = Some(QuadGridItem::Hit {
                                            rect: qrect,
                                            hit_ref,
                                        });
                                    } else {
                                        let crect = SlotDirty::cropped_rect(
                                            qrect, min_x, max_x, min_y, max_y,
                                        );
                                        let cmeta = if has_quad_hash {
                                            qmeta
                                        } else {
                                            RectScanMeta::UNKNOWN
                                        };
                                        crop_miss_grid[grid_slot] = Some((crect, cmeta));
                                    }
                                },
                            }
                        }
                        merge_cropped_quad_slots(&mut crop_miss_grid);
                        for s in 0..4 {
                            if let Some(item) = resolved_grid[s].take() {
                                match item {
                                    QuadGridItem::Hit { rect, hit_ref } => {
                                        plan.push_hit(rect, hit_ref);
                                    },
                                    QuadGridItem::Solid { rect, px } => {
                                        plan.push_solid(rect, px);
                                    },
                                    QuadGridItem::Miss { rect, hash, meta } => {
                                        self.plan_miss(
                                            &mut plan,
                                            rect,
                                            hash,
                                            meta,
                                            None,
                                            has_alpha,
                                            has_ghost,
                                            max_frame_puts,
                                            allow_admit,
                                        );
                                    },
                                }
                            } else if let Some((crect, cmeta)) = crop_miss_grid[s] {
                                if let Some(px) = cmeta.solid_px {
                                    plan.push_solid(crect, px);
                                } else {
                                    plan.push_uncached(crect, TileEncodeMeta::from_rect(cmeta));
                                }
                            }
                        }
                    }
                },
            }
        }

        if self.frame_dedup.capacity() > 4096 {
            self.frame_dedup = HashTable::new();
        } else if !self.frame_dedup.is_empty() {
            self.frame_dedup.clear();
        }

        plan.reset_tile_cache = self.take_reset_pending();
        plan
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_one_put(
        &mut self,
        put: CachePut,
        rect: TileRect,
        hash: TileHash,
        sub_quads: Option<ColdSubQuads>,
        l2_bytes: usize,
        promo_mask: u8,
        dict_id: u32,
        has_alpha: bool,
        initial_quality: TileQuality,
        mut wal: Option<&mut WalRecorder>,
    ) {
        let seed = self.hash_seed;
        if put.admit_main {
            self.ghost.remove(
                seed,
                &GhostKey {
                    hash,
                    w: rect.w,
                    h: rect.h,
                    has_alpha,
                },
                wal.as_deref_mut(),
            );
        }
        if l2_bytes == 0 || l2_bytes > self.config.l2_budget_bytes as usize {
            self.free_slots.push(put.slot_id);
            if let Some(wal) = wal {
                wal.record_skipped_put(put.slot_id);
            }
            return;
        }

        self.evict_for_insert(l2_bytes, wal.as_deref_mut());

        let slot_id = put.slot_id;
        let (quad_block, sub_mask) = build_sub_quad_block(rect, sub_quads);
        let (sub_base, sub_pushed, sub_from_free) = if sub_mask != 0 {
            self.alloc_sub_block(quad_block)
        } else {
            (NONE_SLOT, false, None)
        };

        let idx = slot_id as usize;
        assert!(!self.slots[idx].is_occupied());
        let mut slot = ServerSlot::new(
            hash,
            l2_bytes as u32,
            sub_base,
            rect.w,
            rect.h,
            has_alpha,
            initial_quality,
            promo_mask,
            sub_mask,
        );
        slot.set_in_main(put.admit_main);
        let primary_key = slot.primary_key();
        self.slots[idx] = slot;
        if self.slot_dict_ids.len() <= idx {
            self.slot_dict_ids.resize(idx + 1, 0);
        }
        self.slot_dict_ids[idx] = dict_id;
        if dict_id != 0 {
            self.band_dicts.inc_l2_ref(dict_id);
        }
        self.used_bytes += l2_bytes;
        self.occupied_count += 1;
        if put.admit_main {
            self.main_queue.push_back(slot_id);
            self.main_bytes += l2_bytes;
        } else {
            self.small_queue.push_back(slot_id);
            self.small_bytes += l2_bytes;
        }
        self.state_digest ^= slot_digest_term(slot_id, l2_bytes, 0, put.admit_main, dict_id);

        let inserted_sub_index_mask = index_slot_sub_quads(
            &mut self.index,
            seed,
            &self.slots,
            &self.sub_hashes,
            slot_id,
        );

        let ph = hash_cache_key(seed, &primary_key);
        let primary_packed = pack_hit_ref(CacheHitRef {
            slot_id,
            region: CacheHitRegion::Full,
        });
        let slots = &self.slots;
        let sub_hashes = &self.sub_hashes;
        let primary_replaced = match self.index.entry(
            ph,
            |&p| packed_matches_key(slots, sub_hashes, p, &primary_key),
            |&p| hash_packed_entry(seed, slots, sub_hashes, p),
        ) {
            TableEntry::Occupied(mut occ) => Some(std::mem::replace(occ.get_mut(), primary_packed)),
            TableEntry::Vacant(vac) => {
                vac.insert(primary_packed);
                None
            },
        };
        if let Some(wal) = wal {
            wal.record_commit_put(
                slot_id,
                put.admit_main,
                dict_id,
                sub_pushed,
                sub_from_free,
                inserted_sub_index_mask,
                primary_replaced,
            );
        }
    }

    #[inline(always)]
    fn bump_slot_freq(&mut self, slot_id: u32, wal: Option<&mut WalRecorder>) -> bool {
        let idx = slot_id as usize;
        let Some(slot) = self.slots.get_mut(idx) else {
            return false;
        };
        if !slot.is_occupied() {
            return false;
        }
        let old_freq = slot.freq;
        if old_freq < S3FIFO_MAX_FREQ {
            let new_freq = old_freq + 1;
            let bytes = slot.bytes as usize;
            let in_main = slot.is_in_main();
            slot.freq = new_freq;
            let dict_id = self.slot_dict_ids.get(idx).copied().unwrap_or(0);
            self.state_digest ^= slot_digest_term_delta(
                slot_id, bytes, dict_id, old_freq, in_main, new_freq, in_main,
            );
            if let Some(wal) = wal {
                wal.record_freq_bump(slot_id);
            }
        }
        true
    }

    /// Commits a planned frame into S3-FIFO in deterministic lockstep order
    /// (`3a` inter-frame hits -> `3b` puts in `tile_idx` order -> `3c`
    /// intra-frame hits), recording inverse WAL ops at `cache_seq` (or
    /// inserting a WAL barrier when `has_dict_ops` or `plan.reset_tile_cache`
    /// is set).
    #[inline(never)]
    pub fn commit_frame_with_wal(
        &mut self,
        plan: &FrameCachePlan,
        put_results: &[AtomicU64],
        has_alpha: bool,
        mode: CompressionMode,
        cache_seq: u64,
        has_dict_ops: bool,
    ) {
        let effective_seq = if cache_seq != 0 {
            cache_seq
        } else {
            self.wal.committed_seq().saturating_add(1)
        };
        let is_barrier = has_dict_ops || plan.reset_tile_cache.is_some();
        let mut wal_opt = (!is_barrier && self.wal.is_enabled()).then(|| {
            self.wal.begin_delta_frame(
                effective_seq,
                self.state_digest,
                plan.prev_slots_len,
                self.slot_dict_ids.len(),
                self.sub_hashes.len(),
                plan.planned_puts.iter().map(|pp| pp.put.slot_id),
            )
        });

        let initial_quality = TileQuality::initial_for_mode(mode);
        let mut intra_frame_hits = Vec::new();

        // Sub-pass 3a: inter-frame CacheHit frequency bumps.
        for &action in &plan.actions {
            if let TileCacheAction::Hit(hit_ref) = action
                && !self.bump_slot_freq(hit_ref.slot_id, wal_opt.as_mut())
            {
                intra_frame_hits.push(hit_ref.slot_id);
            }
        }

        // Sub-pass 3b: CachePut evictions & admissions in `tile_idx` order.
        for planned in &plan.planned_puts {
            let packed = put_results[planned.tile_idx as usize].load(Ordering::Relaxed);
            let (l2_bytes, promo_mask, dict_id) = unpack_put_result(packed);
            self.commit_one_put(
                planned.put,
                planned.rect,
                planned.hash,
                planned.sub_quads,
                l2_bytes,
                promo_mask,
                dict_id,
                has_alpha,
                initial_quality,
                wal_opt.as_mut(),
            );
        }

        // Sub-pass 3c: intra-frame CacheHit frequency bumps.
        for slot_id in intra_frame_hits {
            let _ = self.bump_slot_freq(slot_id, wal_opt.as_mut());
        }

        if let Some(recorder) = wal_opt {
            self.wal.finish_delta_frame(recorder, self.state_digest);
        } else {
            self.wal
                .record_barrier_frame(effective_seq, self.state_digest);
        }
    }

    /// Commits a planned frame into S3-FIFO in deterministic lockstep order:
    /// `3a` inter-frame `CacheHit` frequency bumps -> `3b` `CachePut`
    /// evictions/admissions in `tile_idx` order -> `3c` intra-frame `CacheHit`
    /// frequency bumps.
    pub fn commit_frame(
        &mut self,
        plan: &FrameCachePlan,
        put_results: &[AtomicU64],
        has_alpha: bool,
        mode: CompressionMode,
    ) {
        self.commit_frame_with_wal(plan, put_results, has_alpha, mode, 0, false);
    }

    /// Commits a direct parallel cold-fill frame into an empty cache in
    /// deterministic `0..n_tiles` order, recording either a reversible
    /// `ColdFill` WAL entry or a WAL barrier when `is_barrier` is `true`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn commit_cold_fill_with_wal(
        &mut self,
        dedup: ColdFillDedup,
        tile_rects: &[TileRect],
        outcomes: &[ColdTileOutcome],
        has_alpha: bool,
        mode: CompressionMode,
        cache_seq: u64,
        is_barrier: bool,
    ) {
        let allocated_slots = dedup.next_slot_id as usize;
        assert_eq!(self.occupied_count, 0);
        assert_eq!(self.used_bytes, 0);
        assert!(self.index.is_empty());
        let initial_quality = TileQuality::initial_for_mode(mode);
        let budget = self.config.l2_budget_bytes as usize;
        let max_slots = self.config.max_slots as usize;

        // Fast path: when Lossless/Video (zero Hybrid promotions) and every Put
        // fits within `(budget, max_slots)` with zero evictions, `dedup`
        // already populated `slots`, `sub_hashes`, and `index`.
        let mut can_reuse_index =
            !matches!(mode, CompressionMode::Hybrid { .. }) && allocated_slots <= max_slots;
        if can_reuse_index {
            let mut sum_bytes = 0usize;
            for &outcome in outcomes {
                if let ColdTileOutcome::Put { l2_bytes, .. } = outcome {
                    if l2_bytes == 0 || l2_bytes > budget {
                        can_reuse_index = false;
                        break;
                    }
                    sum_bytes = sum_bytes.saturating_add(l2_bytes);
                    if sum_bytes > budget {
                        can_reuse_index = false;
                        break;
                    }
                }
            }
        }

        let mut intra_frame_hits = Vec::new();
        if can_reuse_index {
            self.slots = dedup.slots;
            self.slot_dict_ids.clear();
            self.slot_dict_ids.resize(self.slots.len(), 0);
            self.sub_hashes = dedup.sub_hashes;
            self.index = dedup.index;
            for &outcome in outcomes {
                match outcome {
                    ColdTileOutcome::None => {},
                    ColdTileOutcome::Hit(slot_id) => {
                        intra_frame_hits.push(slot_id);
                    },
                    ColdTileOutcome::Put {
                        put,
                        l2_bytes,
                        dict_id,
                        ..
                    } => {
                        let slot_id = put.slot_id;
                        self.slots[slot_id as usize].bytes = l2_bytes as u32;
                        self.slots[slot_id as usize].set_in_main(false);
                        self.slot_dict_ids[slot_id as usize] = dict_id;
                        if dict_id != 0 {
                            self.band_dicts.inc_l2_ref(dict_id);
                        }
                        self.used_bytes += l2_bytes;
                        self.occupied_count += 1;
                        self.small_queue.push_back(slot_id);
                        self.small_bytes += l2_bytes;
                        self.state_digest ^= slot_digest_term(slot_id, l2_bytes, 0, false, dict_id);
                    },
                }
            }
        } else {
            let mut slots = dedup.slots;
            slots.clear();
            slots.resize(allocated_slots, ServerSlot::EMPTY);
            self.slot_dict_ids.clear();
            self.slot_dict_ids.resize(allocated_slots, 0);
            let mut sub_hashes = dedup.sub_hashes;
            sub_hashes.clear();
            let mut index = dedup.index;
            index.clear();
            self.slots = slots;
            self.sub_hashes = sub_hashes;
            self.index = index;

            // Sub-pass 3b: CachePut admissions in exact `tile_idx` order.
            for (tile_idx, &outcome) in outcomes.iter().enumerate() {
                match outcome {
                    ColdTileOutcome::None => {},
                    ColdTileOutcome::Hit(slot_id) => {
                        intra_frame_hits.push(slot_id);
                    },
                    ColdTileOutcome::Put {
                        put,
                        hash,
                        sub_quads,
                        l2_bytes,
                        promo_mask,
                        dict_id,
                    } => {
                        self.commit_one_put(
                            put,
                            tile_rects[tile_idx],
                            hash,
                            sub_quads,
                            l2_bytes,
                            promo_mask,
                            dict_id,
                            has_alpha,
                            initial_quality,
                            None,
                        );
                    },
                }
            }
        }

        // Sub-pass 3c: intra-frame CacheHit frequency bumps in `tile_idx` order.
        for slot_id in intra_frame_hits {
            let _ = self.bump_slot_freq(slot_id, None);
        }

        let effective_seq = if cache_seq != 0 {
            cache_seq
        } else {
            self.wal.committed_seq().saturating_add(1)
        };
        if is_barrier {
            self.wal
                .record_barrier_frame(effective_seq, self.state_digest);
        } else {
            self.wal
                .record_cold_fill_frame(effective_seq, self.state_digest);
        }
    }

    /// Commits a direct parallel cold-fill frame into an empty cache in
    /// deterministic `0..n_tiles` order, reusing `dedup`'s populated arenas and
    /// index directly without re-hashing on the common Lossless no-eviction
    /// path.
    pub fn commit_cold_fill(
        &mut self,
        dedup: ColdFillDedup,
        tile_rects: &[TileRect],
        outcomes: &[ColdTileOutcome],
        has_alpha: bool,
        mode: CompressionMode,
    ) {
        self.commit_cold_fill_with_wal(dedup, tile_rects, outcomes, has_alpha, mode, 0, false);
    }

    fn rollback_one_frame(&mut self, frame: &WalFrame) {
        assert_eq!(self.wal.committed_seq(), frame.post_seq);
        assert_eq!(self.state_digest, frame.post_digest);
        let seed = self.hash_seed;

        if frame.kind == WalFrameKind::ColdFill {
            for &did in &self.slot_dict_ids {
                if did != 0 {
                    self.band_dicts.dec_l2_ref(did);
                }
            }
            self.slots.clear();
            self.slot_dict_ids.clear();
            self.free_slots.clear();
            self.sub_hashes.clear();
            self.free_sub_blocks.clear();
            self.index.clear();
            self.small_queue.clear();
            self.main_queue.clear();
            self.small_bytes = 0;
            self.main_bytes = 0;
            self.used_bytes = 0;
            self.occupied_count = 0;
            self.ghost.clear(false);
            self.state_digest = 0;
            self.wal.set_committed_seq(frame.prev_seq);
            assert_eq!(self.state_digest, frame.pre_digest);
            return;
        }

        for &op in frame.ops.iter().rev() {
            match op {
                WalUndoOp::FreqBump { slot_id } => {
                    let idx = slot_id as usize;
                    let slot = &mut self.slots[idx];
                    assert!(slot.is_occupied() && slot.freq > 0);
                    let old_freq = slot.freq;
                    let new_freq = old_freq - 1;
                    let bytes = slot.bytes as usize;
                    let in_main = slot.is_in_main();
                    slot.freq = new_freq;
                    let dict_id = self.slot_dict_ids.get(idx).copied().unwrap_or(0);
                    self.state_digest ^=
                        slot_digest_term(slot_id, bytes, old_freq, in_main, dict_id)
                            ^ slot_digest_term(slot_id, bytes, new_freq, in_main, dict_id);
                },
                WalUndoOp::SmallToMain { slot_id, old_freq } => {
                    let popped = self.main_queue.pop_back();
                    assert_eq!(popped, Some(slot_id));
                    let idx = slot_id as usize;
                    let bytes = self.slots[idx].bytes as usize;
                    let dict_id = self.slot_dict_ids.get(idx).copied().unwrap_or(0);
                    assert!(self.slots[idx].is_occupied());
                    assert_eq!(self.slots[idx].freq, 0);
                    assert!(self.slots[idx].is_in_main());
                    self.slots[idx].freq = old_freq;
                    self.slots[idx].set_in_main(false);
                    self.main_bytes -= bytes;
                    self.small_bytes += bytes;
                    self.small_queue.push_front(slot_id);
                    self.state_digest ^= slot_digest_term(slot_id, bytes, 0, true, dict_id)
                        ^ slot_digest_term(slot_id, bytes, old_freq, false, dict_id);
                },
                WalUndoOp::MainReinsert { slot_id } => {
                    let popped = self.main_queue.pop_back();
                    assert_eq!(popped, Some(slot_id));
                    let idx = slot_id as usize;
                    let bytes = self.slots[idx].bytes as usize;
                    let dict_id = self.slot_dict_ids.get(idx).copied().unwrap_or(0);
                    assert!(self.slots[idx].is_occupied() && self.slots[idx].is_in_main());
                    let cur_freq = self.slots[idx].freq;
                    let restored_freq = cur_freq + 1;
                    self.slots[idx].freq = restored_freq;
                    self.main_queue.push_front(slot_id);
                    self.state_digest ^= slot_digest_term(slot_id, bytes, cur_freq, true, dict_id)
                        ^ slot_digest_term(slot_id, bytes, restored_freq, true, dict_id);
                },
                WalUndoOp::EvictSlot { evicted_idx } => {
                    let ev = frame.evicted_slots[evicted_idx as usize];
                    let slot_id = ev.slot_id;
                    let idx = slot_id as usize;
                    let popped = self.free_slots.pop();
                    assert_eq!(popped, Some(slot_id));
                    assert!(!self.slots[idx].is_occupied());

                    let slot = ev.slot;
                    if slot.sub_mask() != 0 {
                        let popped_sub = self.free_sub_blocks.pop();
                        assert_eq!(popped_sub, Some(slot.sub_base));
                        let sub_block = frame.sub_blocks[ev.sub_block_idx as usize];
                        self.sub_hashes[slot.sub_base as usize] = sub_block;
                    }

                    self.slots[idx] = slot;
                    if ev.dict_id != 0 {
                        if self.slot_dict_ids.len() <= idx {
                            self.slot_dict_ids.resize(idx + 1, 0);
                        }
                        self.slot_dict_ids[idx] = ev.dict_id;
                        self.band_dicts.restore_l2_ref(ev.dict_id);
                    }
                    let bytes = slot.bytes as usize;
                    self.used_bytes += bytes;
                    self.occupied_count += 1;
                    if ev.from_main {
                        self.main_queue.push_front(slot_id);
                        self.main_bytes += bytes;
                    } else {
                        self.small_queue.push_front(slot_id);
                        self.small_bytes += bytes;
                    }
                    self.state_digest ^=
                        slot_digest_term(slot_id, bytes, slot.freq, slot.is_in_main(), ev.dict_id);

                    let mut mask = ev.removed_index_mask;
                    if (mask & 1) != 0 {
                        let primary_key = slot.primary_key();
                        let ph = hash_cache_key(seed, &primary_key);
                        let packed = pack_hit_ref(CacheHitRef {
                            slot_id,
                            region: CacheHitRegion::Full,
                        });
                        let slots = &self.slots;
                        let sub_hashes = &self.sub_hashes;
                        self.index.insert_unique(ph, packed, |&p| {
                            hash_packed_entry(seed, slots, sub_hashes, p)
                        });
                    }
                    mask >>= 1;
                    if mask != 0 {
                        let sub_base = slot.sub_base as usize;
                        let slot_w = slot.width();
                        let slot_h = slot.height();
                        let has_alpha = slot.has_alpha();
                        while mask != 0 {
                            let r_idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let region = region_from_sub_index(r_idx);
                            let (qw, qh) = region_dims(slot_w, slot_h, region);
                            let qkey = CacheKey {
                                hash: self.sub_hashes[sub_base][r_idx],
                                w: qw,
                                h: qh,
                                has_alpha,
                                quality: slot.region_quality(region),
                            };
                            let qh_val = hash_cache_key(seed, &qkey);
                            let qpacked = pack_hit_ref(CacheHitRef { slot_id, region });
                            let slots = &self.slots;
                            let sub_hashes = &self.sub_hashes;
                            self.index.insert_unique(qh_val, qpacked, |&p| {
                                hash_packed_entry(seed, slots, sub_hashes, p)
                            });
                        }
                    }
                },
                WalUndoOp::GhostMovedToTail {
                    idx,
                    old_prev,
                    old_next,
                } => {
                    self.ghost.undo_moved_to_tail(idx, old_prev, old_next);
                },
                WalUndoOp::GhostInsertedFromFree { idx } => {
                    self.ghost.undo_inserted_from_free(seed, idx);
                },
                WalUndoOp::GhostInsertedPushed { idx } => {
                    self.ghost.undo_inserted_pushed(seed, idx);
                },
                WalUndoOp::GhostReplacedHead { idx, key_idx } => {
                    let undo = frame.ghost_keys[key_idx as usize];
                    self.ghost.undo_replaced_head(seed, idx, undo.key);
                },
                WalUndoOp::GhostRemoved { idx, key_idx } => {
                    let undo = frame.ghost_keys[key_idx as usize];
                    self.ghost
                        .undo_removed(seed, idx, undo.key, undo.old_prev, undo.old_next);
                },
                WalUndoOp::SkippedPut { slot_id } => {
                    let popped = self.free_slots.pop();
                    assert_eq!(popped, Some(slot_id));
                },
                WalUndoOp::CommitPut { put_idx } => {
                    let put = frame.puts[put_idx as usize];
                    let slot_id = put.slot_id;
                    let idx = slot_id as usize;
                    let slot = self.slots[idx];
                    assert!(slot.is_occupied());

                    // Undo index entries while `self.slots[idx]` and
                    // `self.sub_hashes` are still populated.
                    let primary_key = slot.primary_key();
                    let ph = hash_cache_key(seed, &primary_key);
                    let primary_packed = pack_hit_ref(CacheHitRef {
                        slot_id,
                        region: CacheHitRegion::Full,
                    });
                    let occ = self
                        .index
                        .find_entry(ph, |&p| p == primary_packed)
                        .expect("Committed primary index entry must exist during WAL rollback.");
                    if put.primary_replaced != WAL_NONE_INDEX {
                        *occ.into_mut() = put.primary_replaced;
                    } else {
                        occ.remove();
                    }

                    let mut sub_idx_mask = put.inserted_sub_index_mask;
                    if sub_idx_mask != 0 {
                        let sub_base = slot.sub_base as usize;
                        let slot_w = slot.width();
                        let slot_h = slot.height();
                        let has_alpha = slot.has_alpha();
                        while sub_idx_mask != 0 {
                            let r_idx = sub_idx_mask.trailing_zeros() as usize;
                            sub_idx_mask &= sub_idx_mask - 1;
                            let region = region_from_sub_index(r_idx);
                            let (qw, qh) = region_dims(slot_w, slot_h, region);
                            let qkey = CacheKey {
                                hash: self.sub_hashes[sub_base][r_idx],
                                w: qw,
                                h: qh,
                                has_alpha,
                                quality: slot.region_quality(region),
                            };
                            let qh_val = hash_cache_key(seed, &qkey);
                            let qpacked = pack_hit_ref(CacheHitRef { slot_id, region });
                            let qocc = self.index.find_entry(qh_val, |&p| p == qpacked).expect(
                                "Committed sub-quad index entry must exist during WAL rollback.",
                            );
                            qocc.remove();
                        }
                    }

                    let bytes = slot.bytes as usize;
                    if put.admit_main {
                        let popped = self.main_queue.pop_back();
                        assert_eq!(popped, Some(slot_id));
                        self.main_bytes -= bytes;
                    } else {
                        let popped = self.small_queue.pop_back();
                        assert_eq!(popped, Some(slot_id));
                        self.small_bytes -= bytes;
                    }
                    self.used_bytes -= bytes;
                    self.occupied_count -= 1;
                    self.state_digest ^=
                        slot_digest_term(slot_id, bytes, slot.freq, slot.is_in_main(), put.dict_id);
                    if put.dict_id != 0 {
                        self.slot_dict_ids[idx] = 0;
                        self.band_dicts.dec_l2_ref(put.dict_id);
                    }

                    if put.sub_pushed {
                        let popped = self.sub_hashes.pop();
                        assert!(popped.is_some());
                        assert_eq!(self.sub_hashes.len(), slot.sub_base as usize);
                    } else if put.sub_block_idx != WAL_NONE_INDEX {
                        let prev_block = frame.sub_blocks[put.sub_prev_idx as usize];
                        self.sub_hashes[put.sub_block_idx as usize] = prev_block;
                        self.free_sub_blocks.push(put.sub_block_idx);
                    }

                    self.slots[idx] = ServerSlot::EMPTY;
                },
            }
        }

        self.slots.truncate(frame.prev_slots_len);
        self.slot_dict_ids.truncate(frame.prev_slot_dict_ids_len);
        assert_eq!(self.sub_hashes.len(), frame.prev_sub_hashes_len);
        for &slot_id in frame.planned_put_slot_ids.iter().rev() {
            if (slot_id as usize) < frame.prev_slots_len {
                self.free_slots.push(slot_id);
            }
        }
        self.wal.set_committed_seq(frame.prev_seq);
        assert_eq!(
            self.state_digest, frame.pre_digest,
            "ServerTileCache WAL rollback digest mismatch."
        );
    }

    /// Rolls back committed frames in reverse WAL order until `committed_seq()
    /// == target_seq`, restoring bit-exact directory, ghost-ring, arena,
    /// `BandDict` refcount, and `state_digest` state.
    pub fn rollback_to_seq(&mut self, target_seq: u64) -> Result<()> {
        let Some(steps) = self.wal.frames_to_rollback_to(target_seq) else {
            bail!(
                "Cannot roll back ServerTileCache from seq {} to unreachable seq {target_seq}.",
                self.wal.committed_seq(),
            );
        };
        for _ in 0..steps {
            let frame = self
                .wal
                .pop_latest_for_rollback()
                .expect("Validated rollback step must have WAL frame.");
            self.rollback_one_frame(&frame);
            self.wal.return_rolled_back_frame(frame);
        }
        assert_eq!(self.wal.committed_seq(), target_seq);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn snapshot_for_test(&self) -> ServerTileCacheSnapshot {
        let mut index_entries: Vec<u32> = self.index.iter().copied().collect();
        index_entries.sort_unstable();
        ServerTileCacheSnapshot {
            slots: self.slots.clone(),
            slot_dict_ids: self.slot_dict_ids.clone(),
            free_slots: self.free_slots.clone(),
            sub_hashes: self.sub_hashes.clone(),
            free_sub_blocks: self.free_sub_blocks.clone(),
            index_entries,
            small_queue: self.small_queue.clone(),
            main_queue: self.main_queue.clone(),
            small_bytes: self.small_bytes,
            main_bytes: self.main_bytes,
            ghost_slots: self.ghost.slots.clone(),
            ghost_free: self.ghost.free.clone(),
            ghost_head: self.ghost.head,
            ghost_tail: self.ghost.tail,
            ghost_order: self.ghost.ordered_keys_for_test(),
            used_bytes: self.used_bytes,
            occupied_count: self.occupied_count,
            band_dicts: self.band_dicts.snapshot_for_test(),
            state_digest: self.state_digest,
            committed_seq: self.wal.committed_seq(),
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ServerTileCacheSnapshot {
    slots: Vec<ServerSlot>,
    slot_dict_ids: Vec<u32>,
    free_slots: Vec<u32>,
    sub_hashes: Vec<[TileHash; 4]>,
    free_sub_blocks: Vec<u32>,
    index_entries: Vec<u32>,
    small_queue: VecDeque<u32>,
    main_queue: VecDeque<u32>,
    small_bytes: usize,
    main_bytes: usize,
    ghost_slots: Vec<GhostSlot>,
    ghost_free: Vec<u32>,
    ghost_head: u32,
    ghost_tail: u32,
    ghost_order: Vec<GhostKey>,
    used_bytes: usize,
    occupied_count: usize,
    band_dicts: Vec<(u32, bool, u32)>,
    state_digest: u64,
    committed_seq: u64,
}

/// Fast per-instance randomly-seeded hasher for short-lived frame-local slot
/// dedup maps.
#[derive(Debug, Copy, Clone)]
struct TileHashBuildHasher {
    seed: u64,
}

impl TileHashBuildHasher {
    fn new() -> Self {
        Self {
            seed: RandomState::new().hash_one(0u64),
        }
    }
}

struct TileHashHasher {
    state: u64,
}

impl TileHashHasher {
    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(FX_MIX_K);
    }
}

impl Hasher for TileHashHasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.mix(u64::from_ne_bytes(c));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_ne_bytes(tail));
        }
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }
}

impl BuildHasher for TileHashBuildHasher {
    type Hasher = TileHashHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        TileHashHasher { state: self.seed }
    }
}

/// Number of cache-line-aligned per-worker recycle stacks for `256 KiB`
/// (`TILE_PIXELS`) client L1 pixel buffers. Power of two for cheap masking.
const RECYCLE_SHARDS: usize = 32;

#[repr(align(64))]
#[derive(Debug, Default)]
struct RecycleShard(Mutex<Vec<Vec<Vec4u8>>>);

#[derive(Debug)]
pub(crate) struct L2Entry {
    pub(crate) w: u16,
    pub(crate) h: u16,
    pub(crate) has_alpha: bool,
    pub(crate) freq: u8,
    pub(crate) in_main: bool,
    pub(crate) dict_id: u32,
    pub(crate) l2_bytes: usize,
    /// Index into `ClientTileCache::l1_entries`, or `NONE_SLOT` when this
    /// tile is not currently decoded in L1.
    pub(crate) l1_idx: u32,
    /// Wire-compressed tile payload (`Split` sub-tile rects normalized to
    /// `(0, 0)` so the slot can decode at any destination `(x, y)`).
    pub(crate) payload: TilePayload,
}

static_assertions::const_assert!(TILE_W <= u16::MAX as usize && TILE_H <= u16::MAX as usize);

#[derive(Debug)]
pub(crate) enum L2Slot {
    Empty,
    /// Temporary marker installed during Step 2 for a Frame-N `CachePut` stored
    /// in `frame_puts[put_tile_idx]` so intra-frame `CacheHit`s resolve in O(1).
    PendingPut(usize),
    Occupied(L2Entry),
}

#[derive(Debug)]
pub(crate) struct L1Entry {
    pub(crate) occupied: bool,
    pub(crate) l2_slot: u32,
    pub(crate) w: u32,
    pub(crate) h: u32,
    owner_shard: u8,
    lru_prev: u32,
    lru_next: u32,
    pinned_gen: u64,
    pub(crate) pixels: Vec<Vec4u8>,
}

impl L1Entry {
    fn empty() -> Self {
        Self {
            occupied: false,
            l2_slot: NONE_SLOT,
            w: 0,
            h: 0,
            owner_shard: 0,
            lru_prev: NONE_SLOT,
            lru_next: NONE_SLOT,
            pinned_gen: 0,
            pixels: Vec::new(),
        }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        (self.w as usize)
            .checked_mul(self.h as usize)
            .and_then(|n| n.checked_mul(4))
            .expect("L1Entry byte length overflow.")
    }

    #[inline]
    fn capacity_bytes(&self) -> usize {
        self.pixels.capacity() * std::mem::size_of::<Vec4u8>()
    }

    #[inline]
    fn evict_keep_capacity(&mut self, recycled_shard: &mut Vec<Vec<Vec4u8>>) -> bool {
        self.occupied = false;
        self.l2_slot = NONE_SLOT;
        self.w = 0;
        self.h = 0;
        self.pixels.clear();
        if self.pixels.capacity() == TILE_PIXELS {
            recycled_shard.push(std::mem::take(&mut self.pixels));
            true
        } else {
            false
        }
    }

    #[inline]
    fn release_memory(&mut self) {
        self.occupied = false;
        self.l2_slot = NONE_SLOT;
        self.w = 0;
        self.h = 0;
        self.pixels = Vec::new();
    }
}

/// Pre-validated Step-2 warm L1 blit source descriptor.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ValidatedCacheHit {
    pub(crate) tile_idx: usize,
    pub(crate) l1_idx: u32,
    pub(crate) src_x: usize,
    pub(crate) src_y: usize,
}

/// Pre-validated Step-2 L2->L1 promotion + blit job.
#[derive(Debug, Copy, Clone)]
pub(crate) struct L1PromoteJob {
    pub(crate) tile_idx: usize,
    pub(crate) l2_slot: u32,
    pub(crate) l1_idx: u32,
    pub(crate) slot_w: u32,
    pub(crate) slot_h: u32,
    pub(crate) src_x: usize,
    pub(crate) src_y: usize,
}

/// Source payload location for a Step-2 direct L2 decode (when `L1 == 0`, L1
/// is full of pinned hits, or an intra-frame hit targets a Frame-N `CachePut`).
#[derive(Debug, Copy, Clone)]
pub(crate) enum L2HitSource {
    Occupied(u32),
    PendingPut(usize),
}

/// Pre-validated Step-2 direct L2 decode job (no L1 insertion).
#[derive(Debug, Copy, Clone)]
pub(crate) struct DirectL2Hit {
    pub(crate) tile_idx: usize,
    pub(crate) source: L2HitSource,
    pub(crate) slot_w: u32,
    pub(crate) slot_h: u32,
    pub(crate) region: CacheHitRegion,
    pub(crate) src_x: usize,
    pub(crate) src_y: usize,
}

/// Partitioned Step-2 `CacheHit` execution plan produced before parallel work.
pub(crate) struct Step2HitPlan {
    pub(crate) l1_ready_hits: Vec<ValidatedCacheHit>,
    pub(crate) l1_promote_jobs: Vec<L1PromoteJob>,
    pub(crate) direct_l2_hits: Vec<DirectL2Hit>,
    pub(crate) deferred_same_slot_hits: Vec<ValidatedCacheHit>,
}

/// Owned `CachePut` tile captured during Step 1 for Step-2 intra-frame hits
/// and Step-3 S3-FIFO admission.
pub(crate) struct FramePut {
    pub(crate) put: CachePut,
    pub(crate) rect: TileRect,
    pub(crate) payload: TilePayload,
}

/// RAII guard for an exclusively-claimed Step-2 L1 slot undergoing L2->L1
/// decode.
///
/// Created by [`SyncL1Slots::claim_l1_slot`], which clears the entry
/// (`occupied = false`, `w = 0`, `h = 0`, `pixels.clear()`) and ensures at
/// least `slot_w * slot_h` pixels of uninitialized backing capacity. Callers
/// decode directly into [`Self::pixels_spare_view_mut`] and finalize with
/// [`Self::commit`].
///
/// If dropped without calling [`Self::commit`] (for example on an early `?`
/// decode error or panic unwind), [`Drop`] releases the entry's pixel storage
/// so uninitialized pixels or stale metadata are never exposed.
pub(crate) struct ClaimedL1Slot<'a> {
    // Safety invariant: when `Some(entry)`, `entry.pixels.capacity() >= w * h`,
    // `entry.pixels.is_empty()`, and `entry` is exclusively owned by this
    // guard for `'a`.
    entry: Option<&'a mut L1Entry>,
    w: u32,
    h: u32,
}

impl<'a> ClaimedL1Slot<'a> {
    /// Returns an exclusively-owned contiguous (`stride == w`) uninitialized
    /// tile view over the slot's backing storage (`w * h` pixels).
    #[inline(always)]
    pub(crate) fn pixels_spare_view_mut(&mut self) -> TileViewMut<'_, MaybeUninit<Vec4u8>> {
        let entry = self
            .entry
            .as_mut()
            .expect("ClaimedL1Slot accessed after commit.");
        let w = self.w as usize;
        let h = self.h as usize;
        let n_px = w
            .checked_mul(h)
            .expect("ClaimedL1Slot pixel count overflow.");
        TileViewMut::from_contiguous_slice(&mut entry.pixels.spare_capacity_mut()[..n_px], w, h)
    }

    /// Marks the slot valid after every pixel in `0..w * h` has been
    /// initialized, returning an immutable slice of the L2-hot pixels for
    /// immediate non-temporal streaming blit into the frame buffer.
    ///
    /// # Safety
    /// Caller must have initialized all `w * h` pixels via
    /// [`Self::pixels_spare_view_mut`].
    #[inline]
    pub(crate) unsafe fn commit(mut self) -> &'a [Vec4u8] {
        let entry = self
            .entry
            .take()
            .expect("ClaimedL1Slot::commit called on already-consumed guard.");
        let n_px = (self.w as usize)
            .checked_mul(self.h as usize)
            .expect("ClaimedL1Slot pixel count overflow.");
        // SAFETY: `claim_l1_slot` ensured `capacity >= n_px` and cleared
        // `pixels`, and caller guarantees all `n_px` pixels are initialized.
        unsafe { entry.pixels.set_len(n_px) };
        entry.w = self.w;
        entry.h = self.h;
        entry.occupied = true;
        &entry.pixels
    }
}

impl Drop for ClaimedL1Slot<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            entry.release_memory();
        }
    }
}

/// Lifetime-tied handle to `ClientTileCache::l1_entries` and its per-worker
/// `256 KiB` recycle shards enabling parallel Step-2 L1 reads (on warm hits)
/// and L1 writes (on disjoint newly-promoted slots) without creating a
/// spanning `&[L1Entry]` slice.
pub(crate) struct SyncL1Slots<'a> {
    // Safety invariant: `base` points to `len` initialized `L1Entry` elements
    // owned by the borrowed `ClientTileCache` for `'a`, and `l1_entries` is
    // not resized or reallocated while `'a` is active.
    base: *mut L1Entry,
    len: usize,
    recycled_256k: &'a [RecycleShard; RECYCLE_SHARDS],
    recycled_256k_count: &'a AtomicUsize,
    _marker: PhantomData<&'a mut [L1Entry]>,
}

// SAFETY: Step 2 partitions `l1_entries` into strictly disjoint read-only
// (`l1_ready_hits`) and exclusively-owned writable (`l1_promote_jobs`) index
// sets, `recycled_256k` shards are synchronized by `Mutex`,
// `recycled_256k_count` is atomic, and `'a` prevents `ClientTileCache` from
// being mutated or dropped until Step 2's `WorkerPool::execute` joins.
unsafe impl Send for SyncL1Slots<'_> {}
// SAFETY: Same as `Send`.
unsafe impl Sync for SyncL1Slots<'_> {}

impl SyncL1Slots<'_> {
    /// # Safety
    /// Caller must guarantee `l1_idx < self.len`.
    #[inline]
    unsafe fn entry_ptr(&self, l1_idx: u32) -> *mut L1Entry {
        assert!((l1_idx as usize) < self.len, "L1 index out of bounds.");
        // SAFETY: Bounds checked above; `base` points to `self.len` entries.
        unsafe { self.base.add(l1_idx as usize) }
    }

    #[inline(never)]
    fn pop_recycled_256k(&self, shard_idx: usize) -> Option<Vec<Vec4u8>> {
        let pop_from = |idx: usize| -> Option<Vec<Vec4u8>> {
            let mut stack = self.recycled_256k[idx].0.lock().unwrap();
            let buf = stack.pop()?;
            self.recycled_256k_count.fetch_sub(1, Ordering::Relaxed);
            Some(buf)
        };
        if let Some(buf) = pop_from(shard_idx) {
            return Some(buf);
        }
        if self.recycled_256k_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        for off in 1..RECYCLE_SHARDS {
            if let Some(buf) = pop_from((shard_idx + off) & (RECYCLE_SHARDS - 1)) {
                return Some(buf);
            }
        }
        None
    }

    #[inline(never)]
    fn push_recycled_256k(&self, owner_shard: usize, buf: Vec<Vec4u8>) {
        let mut stack = self.recycled_256k[owner_shard].0.lock().unwrap();
        stack.push(buf);
        self.recycled_256k_count.fetch_add(1, Ordering::Release);
    }

    /// Returns the source pixel slice starting at `(hit.src_x, hit.src_y)` and
    /// row stride (`entry.w`) for a pre-validated warm L1 hit.
    ///
    /// # Safety
    /// Caller must guarantee `hit.l1_idx < self.len`, that `entry` is occupied
    /// and not concurrently mutated, and that `(hit.src_x, hit.src_y)` is in
    /// bounds.
    #[inline]
    pub(crate) unsafe fn hit_src(&self, hit: ValidatedCacheHit) -> (&[Vec4u8], usize) {
        // SAFETY: Caller guarantees `hit.l1_idx` is occupied and read-only during Step 2.
        let entry = unsafe { &*self.entry_ptr(hit.l1_idx) };
        let w = entry.w as usize;
        let start = hit.src_y * w + hit.src_x;
        (&entry.pixels[start..], w)
    }

    /// Claims exclusive ownership of `job.l1_idx` for a Step-2 L2->L1
    /// promotion, reserving uninitialized backing storage for
    /// `job.slot_w * job.slot_h` pixels and returning an RAII
    /// [`ClaimedL1Slot`] guard that auto-invalidates on drop unless
    /// [`ClaimedL1Slot::commit`] is called.
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of `job.l1_idx < self.len` across
    /// all concurrent Step-2 workers for the lifetime of the returned guard.
    #[inline]
    pub(crate) unsafe fn claim_l1_slot(
        &self,
        worker_idx: usize,
        job: L1PromoteJob,
    ) -> ClaimedL1Slot<'_> {
        let tw = job.slot_w as usize;
        let th = job.slot_h as usize;
        let n_px = tw
            .checked_mul(th)
            .expect("L1PromoteJob pixel count overflow.");
        let shard_idx = worker_idx & (RECYCLE_SHARDS - 1);

        // SAFETY: Caller holds exclusive ownership of `job.l1_idx`.
        let entry = unsafe { &mut *self.entry_ptr(job.l1_idx) };
        entry.occupied = false;
        entry.w = 0;
        entry.h = 0;
        entry.pixels.clear();

        if n_px == TILE_PIXELS {
            if entry.pixels.capacity() < TILE_PIXELS {
                if self.recycled_256k_count.load(Ordering::Acquire) != 0
                    && let Some(buf) = self.pop_recycled_256k(shard_idx)
                {
                    entry.pixels = buf;
                } else {
                    entry.pixels.reserve_exact(TILE_PIXELS);
                }
            }
        } else {
            if entry.pixels.capacity() == TILE_PIXELS {
                let owner = entry.owner_shard as usize;
                let buf = std::mem::take(&mut entry.pixels);
                self.push_recycled_256k(owner, buf);
            }
            if entry.pixels.capacity() < n_px {
                entry.pixels.reserve_exact(n_px);
            } else if entry.pixels.capacity() > n_px.saturating_mul(2) {
                entry.pixels.shrink_to(n_px);
            }
        }
        entry.owner_shard = shard_idx as u8;
        ClaimedL1Slot {
            entry: Some(entry),
            w: job.slot_w,
            h: job.slot_h,
        }
    }
}

/// Public wrapper resolving `(src_x, src_y, region_w, region_h)` within a
/// `slot_w x slot_h` cached tile for `region`.
#[inline]
pub fn resolve_cache_hit_region(
    slot_w: u32,
    slot_h: u32,
    region: CacheHitRegion,
) -> Result<(usize, usize, u32, u32)> {
    resolve_hit_region(slot_w, slot_h, region)
}

/// Resolves `(src_x, src_y, region_w, region_h)` within a `slot_w x slot_h`
/// cached tile for `region`.
#[inline]
fn resolve_hit_region(
    slot_w: u32,
    slot_h: u32,
    region: CacheHitRegion,
) -> Result<(usize, usize, u32, u32)> {
    let sw = SUBTILE_W as u32;
    let sh = SUBTILE_H as u32;
    match region {
        CacheHitRegion::Full => Ok((0, 0, slot_w, slot_h)),
        CacheHitRegion::TopLeft => {
            if slot_w <= sw && slot_h <= sh {
                bail!("TopLeft region on non-splittable slot {slot_w}x{slot_h}.");
            }
            Ok((0, 0, slot_w.min(sw), slot_h.min(sh)))
        },
        CacheHitRegion::TopRight => {
            if slot_w <= sw {
                bail!("TopRight region on narrow slot {slot_w}x{slot_h}.");
            }
            Ok((SUBTILE_W, 0, slot_w - sw, slot_h.min(sh)))
        },
        CacheHitRegion::BottomLeft => {
            if slot_h <= sh {
                bail!("BottomLeft region on short slot {slot_w}x{slot_h}.");
            }
            Ok((0, SUBTILE_H, slot_w.min(sw), slot_h - sh))
        },
        CacheHitRegion::BottomRight => {
            if slot_w <= sw || slot_h <= sh {
                bail!("BottomRight region on slot {slot_w}x{slot_h}.");
            }
            Ok((SUBTILE_W, SUBTILE_H, slot_w - sw, slot_h - sh))
        },
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu", not(miri)))]
fn release_freed_heap_to_os() {
    // SAFETY: `malloc_trim(0)` is thread-safe in glibc and returns unused
    // non-mmap heap pages to the OS after large cache clears.
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", not(miri))))]
fn release_freed_heap_to_os() {}

/// Returns `true` when `payload` is cheaper to decode directly from L2 into
/// the destination buffer (using streaming writes) than to occupy a raw L1
/// pixel slot.
///
/// Whole-tile `Palette` leaves, `Solid` leaves, and `Split` tiles whose
/// sub-tiles are all `Palette`/`Solid` decode directly without scratch copies;
/// quadrant hits (`region != CacheHitRegion::Full`) on a non-`Split` `Palette`
/// leaf still promote to L1 to avoid decoding the entire parent tile into
/// worker scratch.
#[inline]
fn should_skip_l1(payload: &TilePayload, region: CacheHitRegion) -> bool {
    match payload {
        TilePayload::Leaf(LeafPayload::Solid(_)) => true,
        TilePayload::Leaf(LeafPayload::Palette { .. }) => region == CacheHitRegion::Full,
        TilePayload::Split(subs) => subs.iter().all(|sub| {
            matches!(
                sub.payload,
                LeafPayload::Solid(_) | LeafPayload::Palette { .. }
            )
        }),
        TilePayload::Leaf(
            LeafPayload::AosZstd { .. }
            | LeafPayload::Jpeg { .. }
            | LeafPayload::BandRepRow { .. }
            | LeafPayload::StripRans { .. },
        )
        | TilePayload::CacheHit(_) => false,
    }
}

const L1_TRIM_OS_MIN_BYTES: usize = 16 * 1024 * 1024;
const L1_THRASH_EWMA_INIT_Q8: u16 = 256;
const L1_THRASH_EWMA_MIN_Q8: u16 = 51;
const L1_THRASH_PROBE_RESET_Q8: u16 = 80;
const L1_THRASH_BYPASS_FRAMES: u8 = 8;
const L1_THRASH_MIN_ELIGIBLE_HITS: usize = 16;

/// Two-tier connection-wide tile cache owned by `wprsc`:
/// - **L2**: compressed S3-FIFO (`Small` 10% + `Main` 90%) in lockstep with
///   [`ServerTileCache`], bounded by `active_l2` (`<= configured_l2`).
/// - **L1**: strictly client-local raw decoded LRU pixel cache, populated
///   lazily on non-`Palette` L2 cache hits (`0` disables L1).
#[derive(Debug)]
pub struct ClientTileCache {
    configured_l1_bytes: usize,
    configured_l2: TileCacheConfig,
    active_l2: TileCacheConfig,

    l2_slots: Vec<L2Slot>,
    small_queue: VecDeque<u32>,
    main_queue: VecDeque<u32>,
    small_bytes: usize,
    main_bytes: usize,
    l2_used_bytes: usize,
    l2_occupied_count: usize,

    l1_entries: Vec<L1Entry>,
    l1_free_list: Vec<u32>,
    l1_lru_head: u32,
    l1_lru_tail: u32,
    l1_used_bytes: usize,
    l1_occupied_count: usize,
    l1_gen: u64,
    l1_ewma_hit_q8: u16,
    l1_bypass_remaining: u8,
    recycled_256k: Box<[RecycleShard; RECYCLE_SHARDS]>,
    recycled_256k_count: AtomicUsize,
    band_dicts: ClientBandDictTable,
    state_digest: u64,
    hasher: TileHashBuildHasher,
}

impl Default for ClientTileCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ClientTileCache {
    pub fn new() -> Self {
        Self::with_budgets(DEFAULT_TILE_CACHE_L1_BYTES, TileCacheConfig::DEFAULT)
    }

    pub fn with_budgets(l1_budget_bytes: usize, l2_config: TileCacheConfig) -> Self {
        let clamped_l1 = l1_budget_bytes.min(MAX_TILE_CACHE_L1_BYTES);
        let clamped_l2 = l2_config.clamped();
        Self {
            configured_l1_bytes: clamped_l1,
            configured_l2: clamped_l2,
            active_l2: clamped_l2,
            l2_slots: Vec::new(),
            small_queue: VecDeque::new(),
            main_queue: VecDeque::new(),
            small_bytes: 0,
            main_bytes: 0,
            l2_used_bytes: 0,
            l2_occupied_count: 0,
            l1_entries: Vec::new(),
            l1_free_list: Vec::new(),
            l1_lru_head: NONE_SLOT,
            l1_lru_tail: NONE_SLOT,
            l1_used_bytes: 0,
            l1_occupied_count: 0,
            l1_gen: 0,
            l1_ewma_hit_q8: L1_THRASH_EWMA_INIT_Q8,
            l1_bypass_remaining: 0,
            recycled_256k: Box::new(std::array::from_fn(|_| RecycleShard::default())),
            recycled_256k_count: AtomicUsize::new(0),
            band_dicts: ClientBandDictTable::new(),
            state_digest: 0,
            hasher: TileHashBuildHasher::new(),
        }
    }

    #[inline]
    pub fn configured_l1_bytes(&self) -> usize {
        self.configured_l1_bytes
    }

    #[inline]
    pub fn configured_l2(&self) -> TileCacheConfig {
        self.configured_l2
    }

    #[inline]
    pub fn active_l2(&self) -> TileCacheConfig {
        self.active_l2
    }

    /// Number of occupied compressed L2 slots.
    #[inline]
    pub fn occupied_slots(&self) -> usize {
        self.l2_occupied_count
    }

    /// Compressed L2 byte usage (matching [`ServerTileCache::used_bytes`]).
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.l2_used_bytes
    }

    #[inline]
    pub fn small_slots(&self) -> usize {
        self.small_queue.len()
    }

    #[inline]
    pub fn main_slots(&self) -> usize {
        self.main_queue.len()
    }

    #[inline]
    pub fn l1_occupied_slots(&self) -> usize {
        self.l1_occupied_count
    }

    #[inline]
    pub fn l1_used_bytes(&self) -> usize {
        self.l1_used_bytes
    }

    #[inline]
    pub fn l2_table_len(&self) -> usize {
        self.l2_slots.len()
    }

    #[inline]
    pub fn band_dicts(&self) -> &ClientBandDictTable {
        &self.band_dicts
    }

    /// Returns `(tile_width, tile_height, has_alpha, &TilePayload)` for an
    /// occupied L2 slot so external VRAM L1 caches can decode L2-only misses
    /// directly without retaining a duplicate CPU L1 pixel copy.
    #[inline]
    pub fn l2_slot_payload(&self, slot_id: u32) -> Option<(u16, u16, bool, &TilePayload)> {
        match self.l2_slots.get(slot_id as usize)? {
            L2Slot::Occupied(entry) => Some((entry.w, entry.h, entry.has_alpha, &entry.payload)),
            L2Slot::Empty | L2Slot::PendingPut(_) => None,
        }
    }

    /// O(1) incremental XOR digest over all occupied L2 slots
    /// `(slot_id, l2_bytes, freq, in_main, dict_id)`, `0` when empty.
    #[inline]
    pub fn state_digest(&self) -> u64 {
        self.state_digest
    }

    #[cfg(test)]
    pub(crate) fn recompute_xor_digest(&self) -> u64 {
        let mut acc = 0u64;
        for (idx, slot) in self.l2_slots.iter().enumerate() {
            if let L2Slot::Occupied(entry) = slot {
                acc ^= slot_digest_term(
                    idx as u32,
                    entry.l2_bytes,
                    entry.freq,
                    entry.in_main,
                    entry.dict_id,
                );
            }
        }
        acc
    }

    #[cfg(test)]
    pub(crate) fn l1_capacity_bytes(&self) -> usize {
        let entry_cap = self
            .l1_entries
            .iter()
            .fold(0usize, |acc, e| acc.saturating_add(e.capacity_bytes()));
        let recycled_cap = self.recycled_256k.iter().fold(0usize, |acc, shard| {
            let stack = shard.0.lock().unwrap();
            let bytes = stack.iter().fold(0usize, |b, v| {
                b.saturating_add(v.capacity() * std::mem::size_of::<Vec4u8>())
            });
            acc.saturating_add(bytes)
        });
        entry_cap.saturating_add(recycled_cap)
    }

    #[cfg(test)]
    pub(crate) fn l2_slot_state(&self, slot_id: u32) -> Option<(u8, usize, bool)> {
        match self.l2_slots.get(slot_id as usize)? {
            L2Slot::Occupied(entry) => {
                Some((entry.freq, entry.l2_bytes, entry.l1_idx != NONE_SLOT))
            },
            L2Slot::Empty | L2Slot::PendingPut(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn l2_slot_states(&self) -> Vec<(u32, u8, usize)> {
        self.l2_slots
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| match slot {
                L2Slot::Occupied(entry) => Some((id as u32, entry.freq, entry.l2_bytes)),
                L2Slot::Empty | L2Slot::PendingPut(_) => None,
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn l1_slot_buf_info(&self, l2_slot_id: u32) -> Option<(*const Vec4u8, usize)> {
        let L2Slot::Occupied(entry) = self.l2_slots.get(l2_slot_id as usize)? else {
            return None;
        };
        if entry.l1_idx == NONE_SLOT {
            return None;
        }
        let l1 = &self.l1_entries[entry.l1_idx as usize];
        Some((l1.pixels.as_ptr(), l1.pixels.capacity()))
    }

    /// Unconditionally clears both L2 and L1 and drops all backing allocations.
    pub fn clear(&mut self) {
        self.clear_inner();
    }

    /// Clears both L2 and L1, drops all backing allocations, and asks glibc to
    /// return freed heap pages to the OS when releasing `>= 1 MiB` (call on
    /// peer disconnect).
    pub fn clear_and_trim(&mut self) {
        let released = self.clear_inner();
        if released >= 1024 * 1024 {
            release_freed_heap_to_os();
        }
    }

    fn clear_inner(&mut self) -> usize {
        let recycled_count = *self.recycled_256k_count.get_mut();
        let released = self
            .l2_used_bytes
            .saturating_add(self.l1_used_bytes)
            .saturating_add(recycled_count.saturating_mul(TILE_PIXELS * 4))
            .saturating_add(self.band_dicts.memory_bytes());

        self.l2_slots = Vec::new();
        self.small_queue = VecDeque::new();
        self.main_queue = VecDeque::new();
        self.small_bytes = 0;
        self.main_bytes = 0;
        self.l2_used_bytes = 0;
        self.l2_occupied_count = 0;
        self.band_dicts.clear();
        self.state_digest = 0;

        self.l1_entries = Vec::new();
        self.l1_free_list = Vec::new();
        self.l1_lru_head = NONE_SLOT;
        self.l1_lru_tail = NONE_SLOT;
        self.l1_used_bytes = 0;
        self.l1_occupied_count = 0;
        self.l1_ewma_hit_q8 = L1_THRASH_EWMA_INIT_Q8;
        self.l1_bypass_remaining = 0;
        if recycled_count != 0 {
            for shard in self.recycled_256k.iter_mut() {
                let stack = shard.0.get_mut().unwrap();
                stack.clear();
                stack.shrink_to_fit();
            }
            *self.recycled_256k_count.get_mut() = 0;
        }

        self.active_l2 = self.configured_l2;
        released
    }

    /// Applies an in-band `reset_tile_cache: Some(cfg)` from a frame header,
    /// clearing L2 and L1 and adopting `cfg` when it lies within
    /// `self.configured_l2`. Rejects any server config that exceeds this
    /// client's local L2 cap.
    pub fn reset_in_band(&mut self, cfg: TileCacheConfig) -> Result<()> {
        cfg.validate().location(loc!())?;
        self.l1_ewma_hit_q8 = L1_THRASH_EWMA_INIT_Q8;
        self.l1_bypass_remaining = 0;
        if cfg.is_enabled()
            && (!self.configured_l2.is_enabled()
                || cfg.l2_budget_bytes > self.configured_l2.l2_budget_bytes
                || cfg.max_slots > self.configured_l2.max_slots)
        {
            bail!(
                "In-band reset_tile_cache ({cfg:?}) exceeds client configured L2 cap ({:?}).",
                self.configured_l2
            );
        }

        self.l2_slots.clear();
        if self.l2_slots.capacity() > 4096 {
            self.l2_slots.shrink_to(0);
        }
        self.small_queue.clear();
        self.main_queue.clear();
        self.small_bytes = 0;
        self.main_bytes = 0;
        self.l2_used_bytes = 0;
        self.l2_occupied_count = 0;
        self.band_dicts.clear();
        self.state_digest = 0;

        if !cfg.is_enabled() || self.configured_l1_bytes == 0 {
            let had_l1 = self.l1_used_bytes != 0 || *self.recycled_256k_count.get_mut() != 0;
            self.l1_entries = Vec::new();
            self.l1_free_list = Vec::new();
            self.l1_lru_head = NONE_SLOT;
            self.l1_lru_tail = NONE_SLOT;
            self.l1_used_bytes = 0;
            self.l1_occupied_count = 0;
            for shard in self.recycled_256k.iter_mut() {
                let stack = shard.0.get_mut().unwrap();
                stack.clear();
                stack.shrink_to_fit();
            }
            *self.recycled_256k_count.get_mut() = 0;
            if had_l1 {
                release_freed_heap_to_os();
            }
        } else if self.l1_occupied_count != 0 {
            // Keep `256 KiB` L1 buffers warm in per-worker recycle stacks on
            // active resyncs so immediate re-warming avoids page-fault churn.
            let mut added = 0usize;
            self.l1_free_list.clear();
            for (idx, entry) in self.l1_entries.iter_mut().enumerate() {
                entry.lru_prev = NONE_SLOT;
                entry.lru_next = NONE_SLOT;
                if entry.occupied {
                    let stack = self.recycled_256k[entry.owner_shard as usize]
                        .0
                        .get_mut()
                        .unwrap();
                    if entry.evict_keep_capacity(stack) {
                        added += 1;
                    }
                }
                self.l1_free_list.push(idx as u32);
            }
            *self.recycled_256k_count.get_mut() += added;
            self.l1_lru_head = NONE_SLOT;
            self.l1_lru_tail = NONE_SLOT;
            self.l1_used_bytes = 0;
            self.l1_occupied_count = 0;
            self.trim_l1_capacity();
        }

        self.active_l2 = if cfg.is_enabled() {
            cfg
        } else {
            TileCacheConfig::DISABLED
        };
        Ok(())
    }

    /// Applies header-level cache and dictionary control ops
    /// (`reset_tile_cache`, then ordered `dict_ops`) strictly before Step-1
    /// decoding begins.
    pub fn apply_header_ops(
        &mut self,
        reset_tile_cache: Option<TileCacheConfig>,
        dict_ops: &[BandDictOp],
    ) -> Result<()> {
        if let Some(cfg) = reset_tile_cache {
            self.reset_in_band(cfg).location(loc!())?;
        }
        if !dict_ops.is_empty() {
            self.band_dicts.apply_ops(dict_ops).location(loc!())?;
        }
        Ok(())
    }

    #[inline]
    fn l1_lru_unlink(&mut self, l1_idx: u32) {
        let idx = l1_idx as usize;
        let prev = self.l1_entries[idx].lru_prev;
        let next = self.l1_entries[idx].lru_next;
        if prev != NONE_SLOT {
            self.l1_entries[prev as usize].lru_next = next;
        } else {
            self.l1_lru_head = next;
        }
        if next != NONE_SLOT {
            self.l1_entries[next as usize].lru_prev = prev;
        } else {
            self.l1_lru_tail = prev;
        }
        self.l1_entries[idx].lru_prev = NONE_SLOT;
        self.l1_entries[idx].lru_next = NONE_SLOT;
    }

    #[inline]
    fn l1_lru_push_front(&mut self, l1_idx: u32) {
        let idx = l1_idx as usize;
        let old_head = self.l1_lru_head;
        self.l1_entries[idx].lru_prev = NONE_SLOT;
        self.l1_entries[idx].lru_next = old_head;
        if old_head != NONE_SLOT {
            self.l1_entries[old_head as usize].lru_prev = l1_idx;
        } else {
            self.l1_lru_tail = l1_idx;
        }
        self.l1_lru_head = l1_idx;
    }

    #[inline]
    fn l1_touch_and_pin(&mut self, l1_idx: u32) {
        let idx = l1_idx as usize;
        assert!(self.l1_entries[idx].occupied);
        self.l1_entries[idx].pinned_gen = self.l1_gen;
        if self.l1_lru_head != l1_idx {
            self.l1_lru_unlink(l1_idx);
            self.l1_lru_push_front(l1_idx);
        }
    }

    fn l1_evict_entry(&mut self, l1_idx: u32) {
        let idx = l1_idx as usize;
        assert!(self.l1_entries[idx].occupied);
        let l2_slot = self.l1_entries[idx].l2_slot;
        let bytes = self.l1_entries[idx].byte_len();
        let owner = self.l1_entries[idx].owner_shard as usize;

        self.l1_lru_unlink(l1_idx);
        if l2_slot != NONE_SLOT
            && let Some(L2Slot::Occupied(l2)) = self.l2_slots.get_mut(l2_slot as usize)
            && l2.l1_idx == l1_idx
        {
            l2.l1_idx = NONE_SLOT;
        }

        let stack = self.recycled_256k[owner].0.get_mut().unwrap();
        if self.l1_entries[idx].evict_keep_capacity(stack) {
            *self.recycled_256k_count.get_mut() += 1;
        }
        self.l1_used_bytes -= bytes;
        self.l1_occupied_count -= 1;
        self.l1_free_list.push(l1_idx);
    }

    /// Reserves an unpinned L1 slot for a Step-2 L2->L1 promotion of
    /// `(l2_slot, w, h)`. Returns `None` without evicting when L1 is disabled
    /// or pinned hits fill the L1 budget.
    fn l1_alloc_for_promote(&mut self, l2_slot: u32, w: u32, h: u32) -> Option<u32> {
        let need_bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))?;
        if self.configured_l1_bytes == 0 || need_bytes > self.configured_l1_bytes {
            return None;
        }
        let mut bytes_to_free = self
            .l1_used_bytes
            .saturating_add(need_bytes)
            .saturating_sub(self.configured_l1_bytes);
        if bytes_to_free > 0 {
            let mut freeable = 0usize;
            let mut cur = self.l1_lru_tail;
            while cur != NONE_SLOT && freeable < bytes_to_free {
                let entry = &self.l1_entries[cur as usize];
                if entry.pinned_gen != self.l1_gen {
                    freeable += entry.byte_len();
                }
                cur = entry.lru_prev;
            }
            if freeable < bytes_to_free {
                return None;
            }
            let mut cur = self.l1_lru_tail;
            while cur != NONE_SLOT && bytes_to_free > 0 {
                let prev = self.l1_entries[cur as usize].lru_prev;
                if self.l1_entries[cur as usize].pinned_gen != self.l1_gen {
                    let freed = self.l1_entries[cur as usize].byte_len();
                    self.l1_evict_entry(cur);
                    bytes_to_free = bytes_to_free.saturating_sub(freed);
                }
                cur = prev;
            }
        }

        let l1_idx = if let Some(idx) = self.l1_free_list.pop() {
            idx
        } else {
            let idx = self.l1_entries.len() as u32;
            self.l1_entries.push(L1Entry::empty());
            idx
        };

        let entry = &mut self.l1_entries[l1_idx as usize];
        entry.occupied = false;
        entry.l2_slot = l2_slot;
        entry.w = w;
        entry.h = h;
        entry.pinned_gen = self.l1_gen;
        self.l1_lru_push_front(l1_idx);
        self.l1_used_bytes += need_bytes;
        self.l1_occupied_count += 1;
        Some(l1_idx)
    }

    /// Trims excess backing capacity across recycled stacks and L1 entries so
    /// total retained L1 capacity never exceeds `self.configured_l1_bytes`.
    pub fn trim_l1_capacity(&mut self) {
        let budget = self.configured_l1_bytes;
        let mut capacity_bytes = self
            .l1_entries
            .iter()
            .fold(0usize, |acc, e| acc.saturating_add(e.capacity_bytes()));
        let mut recycled_count = *self.recycled_256k_count.get_mut();
        if recycled_count != 0 {
            recycled_count = 0;
            for shard in self.recycled_256k.iter_mut() {
                let stack = shard.0.get_mut().unwrap();
                recycled_count += stack.len();
                for buf in stack.iter() {
                    capacity_bytes = capacity_bytes
                        .saturating_add(buf.capacity() * std::mem::size_of::<Vec4u8>());
                }
            }
            *self.recycled_256k_count.get_mut() = recycled_count;
        }

        if capacity_bytes <= budget {
            return;
        }
        let initial_capacity = capacity_bytes;
        if recycled_count != 0 {
            for shard in self.recycled_256k.iter_mut() {
                let stack = shard.0.get_mut().unwrap();
                while capacity_bytes > budget {
                    let Some(buf) = stack.pop() else {
                        break;
                    };
                    recycled_count -= 1;
                    capacity_bytes -= buf.capacity() * std::mem::size_of::<Vec4u8>();
                }
                if capacity_bytes <= budget {
                    break;
                }
            }
            *self.recycled_256k_count.get_mut() = recycled_count;
        }
        if capacity_bytes > budget {
            for entry in &mut self.l1_entries {
                if !entry.occupied {
                    let cap = entry.capacity_bytes();
                    if cap != 0 {
                        entry.release_memory();
                        capacity_bytes -= cap;
                        if capacity_bytes <= budget {
                            break;
                        }
                    }
                }
            }
        }
        if capacity_bytes > budget {
            for entry in &mut self.l1_entries {
                if entry.occupied {
                    let old_cap = entry.capacity_bytes();
                    let live = entry.byte_len();
                    if old_cap > live {
                        entry.pixels.shrink_to_fit();
                        let new_cap = entry.capacity_bytes();
                        capacity_bytes -= old_cap.saturating_sub(new_cap);
                        if capacity_bytes <= budget {
                            break;
                        }
                    }
                }
            }
        }
        if initial_capacity.saturating_sub(capacity_bytes) >= L1_TRIM_OS_MIN_BYTES {
            release_freed_heap_to_os();
        }
    }

    /// Installs temporary [`L2Slot::PendingPut`] markers for every `FramePut`.
    /// Returns the list of installed `slot_id`s (to be cleared via
    /// [`Self::clear_pending_puts`] on both normal completion and error paths).
    pub(crate) fn install_pending_puts(
        &mut self,
        frame_puts: &[Option<FramePut>],
    ) -> Result<Vec<u32>> {
        let limit = self.active_l2.slot_id_limit();
        let mut installed = Vec::new();
        for (tile_idx, slot_opt) in frame_puts.iter().enumerate() {
            let Some(fp) = slot_opt.as_ref() else {
                continue;
            };
            let slot_id = fp.put.slot_id;
            let idx = slot_id as usize;
            if idx >= limit {
                self.clear_pending_puts(&installed);
                bail!("CachePut slot_id {slot_id} out of range (limit {limit}).");
            }
            if self.l2_slots.len() <= idx {
                self.l2_slots.resize_with(idx + 1, || L2Slot::Empty);
            }
            match &self.l2_slots[idx] {
                L2Slot::Empty => {},
                L2Slot::PendingPut(_) => {
                    self.clear_pending_puts(&installed);
                    bail!("Duplicate CachePut slot_id {slot_id} in frame.");
                },
                L2Slot::Occupied(_) => {
                    self.clear_pending_puts(&installed);
                    bail!("CachePut slot_id {slot_id} overwrites occupied L2 slot.");
                },
            }
            self.l2_slots[idx] = L2Slot::PendingPut(tile_idx);
            installed.push(slot_id);
        }
        Ok(installed)
    }

    /// Removes all temporary [`L2Slot::PendingPut`] markers installed by
    /// [`Self::install_pending_puts`].
    pub(crate) fn clear_pending_puts(&mut self, pending_slots: &[u32]) {
        for &slot_id in pending_slots {
            if let Some(slot) = self.l2_slots.get_mut(slot_id as usize)
                && matches!(slot, L2Slot::PendingPut(_))
            {
                *slot = L2Slot::Empty;
            }
        }
    }

    /// Validates that every recorded `CacheHit` in `puts_only` mode references
    /// either a live L2 slot or an installed Frame-N [`L2Slot::PendingPut`].
    pub(crate) fn validate_puts_only_hits(&self, hit_refs: &[AtomicU32]) -> Result<()> {
        for cell in hit_refs {
            let raw = cell.load(Ordering::Relaxed);
            if raw == 0 {
                continue;
            }
            let hit_ref = CacheHitRef::from_u24(raw - 1).location(loc!())?;
            if matches!(
                self.l2_slots.get(hit_ref.slot_id as usize),
                None | Some(L2Slot::Empty)
            ) {
                bail!(
                    "CacheHit references empty slot {} in puts-only mode.",
                    hit_ref.slot_id
                );
            }
        }
        Ok(())
    }

    /// Validates all Step-2 `CacheHit`s, pins warm L1 hits upfront so L2->L1
    /// promotions cannot evict them, allocates disjoint L1 target slots for
    /// unique L2 misses, and partitions jobs for parallel Step-2 execution.
    pub(crate) fn prepare_step2_hits(
        &mut self,
        hit_refs: &[AtomicU32],
        tile_rects: &[TileRect],
        frame_puts: &[Option<FramePut>],
        has_alpha: bool,
    ) -> Result<Step2HitPlan> {
        self.l1_gen = self.l1_gen.wrapping_add(1).max(1);

        // Pre-pass: touch and pin every already-warm L1 hit BEFORE any L2->L1
        // promotion can evict from the L1 LRU tail.
        let mut decoded_hits = Vec::new();
        for (tile_idx, cell) in hit_refs.iter().enumerate() {
            let raw = cell.load(Ordering::Relaxed);
            if raw == 0 {
                continue;
            }
            let hit_ref = CacheHitRef::from_u24(raw - 1).location(loc!())?;
            let dst_rect = tile_rects[tile_idx];
            match self.l2_slots.get(hit_ref.slot_id as usize) {
                None | Some(L2Slot::Empty) => {
                    bail!("CacheHit references empty slot {}.", hit_ref.slot_id);
                },
                Some(L2Slot::PendingPut(put_idx)) => {
                    let fp = frame_puts[*put_idx]
                        .as_ref()
                        .expect("PendingPut index must be valid.");
                    let (src_x, src_y, exp_w, exp_h) =
                        resolve_hit_region(fp.rect.w, fp.rect.h, hit_ref.region)
                            .location(loc!())?;
                    if exp_w != dst_rect.w || exp_h != dst_rect.h {
                        bail!(
                            "CacheHit pending slot {} ({:?}) dimensions {exp_w}x{exp_h} != tile rect {}x{}.",
                            hit_ref.slot_id,
                            hit_ref.region,
                            dst_rect.w,
                            dst_rect.h
                        );
                    }
                    decoded_hits.push((
                        tile_idx,
                        hit_ref,
                        L2HitSource::PendingPut(*put_idx),
                        fp.rect.w,
                        fp.rect.h,
                        src_x,
                        src_y,
                    ));
                },
                Some(L2Slot::Occupied(entry)) => {
                    if entry.has_alpha != has_alpha {
                        bail!(
                            "CacheHit slot {} has_alpha={} does not match frame has_alpha={has_alpha}.",
                            hit_ref.slot_id,
                            entry.has_alpha
                        );
                    }
                    let (src_x, src_y, exp_w, exp_h) =
                        resolve_hit_region(u32::from(entry.w), u32::from(entry.h), hit_ref.region)
                            .location(loc!())?;
                    if exp_w != dst_rect.w || exp_h != dst_rect.h {
                        bail!(
                            "CacheHit slot {} ({:?}) dimensions {exp_w}x{exp_h} != tile rect {}x{}.",
                            hit_ref.slot_id,
                            hit_ref.region,
                            dst_rect.w,
                            dst_rect.h
                        );
                    }
                    let (w, h, l1_idx) = (u32::from(entry.w), u32::from(entry.h), entry.l1_idx);
                    if l1_idx != NONE_SLOT {
                        self.l1_touch_and_pin(l1_idx);
                    }
                    decoded_hits.push((
                        tile_idx,
                        hit_ref,
                        L2HitSource::Occupied(hit_ref.slot_id),
                        w,
                        h,
                        src_x,
                        src_y,
                    ));
                },
            }
        }

        let pressure_floor = self
            .configured_l1_bytes
            .saturating_sub(self.configured_l1_bytes / 8);
        let under_pressure = self.configured_l1_bytes > 0 && self.l1_used_bytes >= pressure_floor;
        let bypass_l1 = if under_pressure && self.l1_bypass_remaining > 0 {
            self.l1_bypass_remaining -= 1;
            true
        } else {
            false
        };
        let mut direct_eligible = 0usize;
        let mut l1_ready_hits = Vec::new();
        let mut l1_promote_jobs = Vec::new();
        let mut direct_l2_hits = Vec::new();
        let mut deferred_same_slot_hits = Vec::new();
        let mut promoted_this_frame: HashMap<u32, u32, TileHashBuildHasher> =
            HashMap::with_hasher(self.hasher);

        for (tile_idx, hit_ref, source, slot_w, slot_h, src_x, src_y) in decoded_hits {
            match source {
                L2HitSource::PendingPut(_) => {
                    direct_l2_hits.push(DirectL2Hit {
                        tile_idx,
                        source,
                        slot_w,
                        slot_h,
                        region: hit_ref.region,
                        src_x,
                        src_y,
                    });
                },
                L2HitSource::Occupied(slot_id) => {
                    let (l1_idx, skip_l1) = match &self.l2_slots[slot_id as usize] {
                        L2Slot::Occupied(entry) => {
                            (entry.l1_idx, should_skip_l1(&entry.payload, hit_ref.region))
                        },
                        _ => unreachable!("validated Occupied above"),
                    };
                    if l1_idx != NONE_SLOT {
                        l1_ready_hits.push(ValidatedCacheHit {
                            tile_idx,
                            l1_idx,
                            src_x,
                            src_y,
                        });
                    } else if let Some(&assigned_l1) = promoted_this_frame.get(&slot_id) {
                        deferred_same_slot_hits.push(ValidatedCacheHit {
                            tile_idx,
                            l1_idx: assigned_l1,
                            src_x,
                            src_y,
                        });
                    } else if !skip_l1
                        && !bypass_l1
                        && let Some(new_l1) = self.l1_alloc_for_promote(slot_id, slot_w, slot_h)
                    {
                        promoted_this_frame.insert(slot_id, new_l1);
                        l1_promote_jobs.push(L1PromoteJob {
                            tile_idx,
                            l2_slot: slot_id,
                            l1_idx: new_l1,
                            slot_w,
                            slot_h,
                            src_x,
                            src_y,
                        });
                    } else {
                        if !skip_l1 {
                            direct_eligible += 1;
                        }
                        direct_l2_hits.push(DirectL2Hit {
                            tile_idx,
                            source,
                            slot_w,
                            slot_h,
                            region: hit_ref.region,
                            src_x,
                            src_y,
                        });
                    }
                },
            }
        }

        let eligible_hits = l1_ready_hits.len() + l1_promote_jobs.len() + direct_eligible;
        if !bypass_l1
            && eligible_hits >= L1_THRASH_MIN_ELIGIBLE_HITS
            && self.configured_l1_bytes > 0
            && (under_pressure || self.l1_used_bytes >= pressure_floor)
        {
            let frame_q8 = ((l1_ready_hits.len() as u64) * 256 / (eligible_hits as u64)) as u16;
            self.l1_ewma_hit_q8 = if frame_q8 >= 128 {
                (self.l1_ewma_hit_q8 + frame_q8) / 2
            } else {
                (self.l1_ewma_hit_q8 * 3 + frame_q8) / 4
            };
            if self.l1_ewma_hit_q8 < L1_THRASH_EWMA_MIN_Q8 {
                self.l1_bypass_remaining = L1_THRASH_BYPASS_FRAMES;
                self.l1_ewma_hit_q8 = L1_THRASH_PROBE_RESET_Q8;
            }
        }

        Ok(Step2HitPlan {
            l1_ready_hits,
            l1_promote_jobs,
            direct_l2_hits,
            deferred_same_slot_hits,
        })
    }

    /// Returns disjoint references to
    /// `(SyncL1Slots, &[L2Slot], &ClientBandDictTable)` for parallel Step-2
    /// workers without aliasing `l1_entries`, `l2_slots`, and `band_dicts`.
    #[inline]
    pub(crate) fn step2_views(&mut self) -> (SyncL1Slots<'_>, &[L2Slot], &ClientBandDictTable) {
        let sync_l1 = SyncL1Slots {
            base: self.l1_entries.as_mut_ptr(),
            len: self.l1_entries.len(),
            recycled_256k: &self.recycled_256k,
            recycled_256k_count: &self.recycled_256k_count,
            _marker: PhantomData,
        };
        (sync_l1, &self.l2_slots, &self.band_dicts)
    }

    /// Links every succeeded Step-2 L2->L1 promotion into its [`L2Entry`],
    /// rolls back any failed/unreached promotion cleanly, and trims L1 capacity
    /// to `configured_l1_bytes`.
    pub(crate) fn finalize_step2_promotions(&mut self, promote_jobs: &[L1PromoteJob]) {
        if promote_jobs.is_empty() {
            return;
        }
        for job in promote_jobs {
            let l1_idx = job.l1_idx as usize;
            if self.l1_entries[l1_idx].occupied {
                if let L2Slot::Occupied(entry) = &mut self.l2_slots[job.l2_slot as usize] {
                    entry.l1_idx = job.l1_idx;
                }
            } else {
                // Roll back reserved L1 entry after a Step-2 decode error.
                // `ClaimedL1Slot::drop` zeroes `entry.{w, h}`, so compute the
                // reserved byte count from `job.{slot_w, slot_h}`.
                let bytes = (job.slot_w as usize)
                    .checked_mul(job.slot_h as usize)
                    .and_then(|n| n.checked_mul(4))
                    .expect("L1PromoteJob byte length overflow.");
                self.l1_lru_unlink(job.l1_idx);
                self.l1_entries[l1_idx].release_memory();
                self.l1_used_bytes -= bytes;
                self.l1_occupied_count -= 1;
                self.l1_free_list.push(job.l1_idx);
            }
        }
        self.trim_l1_capacity();
    }

    fn evict_l2_slot(&mut self, slot_id: u32) {
        let prev = std::mem::replace(&mut self.l2_slots[slot_id as usize], L2Slot::Empty);
        let L2Slot::Occupied(entry) = prev else {
            unreachable!("evict_l2_slot called on non-occupied slot {slot_id}");
        };
        let (dict_ids, n_dicts) = entry.payload.referenced_dict_ids();
        for &did in &dict_ids[..n_dicts] {
            self.band_dicts.dec_l2_ref(did);
        }
        if entry.l1_idx != NONE_SLOT {
            self.l1_evict_entry(entry.l1_idx);
        }
        self.state_digest ^= slot_digest_term(
            slot_id,
            entry.l2_bytes,
            entry.freq,
            entry.in_main,
            entry.dict_id,
        );
        self.l2_used_bytes -= entry.l2_bytes;
        self.l2_occupied_count -= 1;
    }

    fn evict_l2_for_insert(&mut self, need_bytes: usize) -> bool {
        let max_slots = self.active_l2.max_slots as usize;
        let budget = self.active_l2.l2_budget_bytes as usize;
        assert!(need_bytes <= budget && max_slots > 0);
        let mut evicted_any_l1 = false;
        while self.l2_occupied_count >= max_slots || self.l2_used_bytes + need_bytes > budget {
            assert!(self.l2_occupied_count > 0);
            if should_evict_from_small(
                self.active_l2,
                self.small_queue.len(),
                self.small_bytes,
                self.main_queue.is_empty(),
            ) {
                let slot_id = self
                    .small_queue
                    .pop_front()
                    .expect("S3-FIFO small_queue must be non-empty.");
                let (slot_bytes, freq, dict_id, has_l1) = match &self.l2_slots[slot_id as usize] {
                    L2Slot::Occupied(e) => (e.l2_bytes, e.freq, e.dict_id, e.l1_idx != NONE_SLOT),
                    _ => unreachable!("small_queue slot not occupied"),
                };
                self.small_bytes -= slot_bytes;
                if freq > 0 {
                    if let L2Slot::Occupied(e) = &mut self.l2_slots[slot_id as usize] {
                        e.freq = 0;
                        e.in_main = true;
                    }
                    self.state_digest ^=
                        slot_digest_term_delta(slot_id, slot_bytes, dict_id, freq, false, 0, true);
                    self.main_queue.push_back(slot_id);
                    self.main_bytes += slot_bytes;
                } else {
                    evicted_any_l1 |= has_l1;
                    self.evict_l2_slot(slot_id);
                }
            } else {
                let slot_id = self
                    .main_queue
                    .pop_front()
                    .expect("S3-FIFO main_queue must be non-empty.");
                let (slot_bytes, freq, dict_id, has_l1) = match &self.l2_slots[slot_id as usize] {
                    L2Slot::Occupied(e) => (e.l2_bytes, e.freq, e.dict_id, e.l1_idx != NONE_SLOT),
                    _ => unreachable!("main_queue slot not occupied"),
                };
                if freq > 0 {
                    let new_freq = freq - 1;
                    if let L2Slot::Occupied(e) = &mut self.l2_slots[slot_id as usize] {
                        e.freq = new_freq;
                    }
                    self.state_digest ^= slot_digest_term_delta(
                        slot_id, slot_bytes, dict_id, freq, true, new_freq, true,
                    );
                    self.main_queue.push_back(slot_id);
                } else {
                    self.main_bytes -= slot_bytes;
                    evicted_any_l1 |= has_l1;
                    self.evict_l2_slot(slot_id);
                }
            }
        }
        evicted_any_l1
    }

    #[inline(always)]
    fn bump_l2_freq(&mut self, slot_id: u32) -> bool {
        let Some(L2Slot::Occupied(entry)) = self.l2_slots.get_mut(slot_id as usize) else {
            return false;
        };
        let old_freq = entry.freq;
        if old_freq < S3FIFO_MAX_FREQ {
            let new_freq = old_freq + 1;
            let bytes = entry.l2_bytes;
            let in_main = entry.in_main;
            let dict_id = entry.dict_id;
            entry.freq = new_freq;
            self.state_digest ^= slot_digest_term_delta(
                slot_id, bytes, dict_id, old_freq, in_main, new_freq, in_main,
            );
        }
        true
    }

    /// Commits Frame N's `CacheHit` frequency bumps and `CachePut` L2
    /// admissions in deterministic lockstep with [`ServerTileCache::commit_frame`]:
    /// `3a` inter-frame hits -> `3b` puts in `tile_idx` order -> `3c`
    /// intra-frame hits.
    ///
    /// Caller must have removed temporary [`L2Slot::PendingPut`] markers via
    /// [`Self::clear_pending_puts`] first.
    pub(crate) fn commit_frame_s3fifo(
        &mut self,
        hit_refs: &[AtomicU32],
        frame_puts: Vec<Option<FramePut>>,
        has_alpha: bool,
    ) -> Result<()> {
        if !self.active_l2.is_enabled() {
            return Ok(());
        }

        let mut intra_frame_hits = Vec::new();

        // Sub-pass 3a: inter-frame CacheHit frequency bumps in `tile_idx` order.
        for cell in hit_refs {
            let raw = cell.load(Ordering::Relaxed);
            if raw == 0 {
                continue;
            }
            let hit_ref = CacheHitRef::from_u24(raw - 1).location(loc!())?;
            if !self.bump_l2_freq(hit_ref.slot_id) {
                intra_frame_hits.push(hit_ref.slot_id);
            }
        }

        // Sub-pass 3b: CachePut evictions & admissions in `tile_idx` order.
        let budget = self.active_l2.l2_budget_bytes as usize;
        let limit = self.active_l2.slot_id_limit();
        let mut evicted_any_l1 = false;
        for fp in frame_puts.into_iter().flatten() {
            let l2_bytes = fp.payload.l2_cached_bytes();
            if l2_bytes == 0 || l2_bytes > budget {
                continue;
            }
            let slot_id = fp.put.slot_id;
            let idx = slot_id as usize;
            if idx >= limit {
                bail!("CachePut slot_id {slot_id} out of range (limit {limit}).");
            }
            if self.l2_slots.len() <= idx {
                self.l2_slots.resize_with(idx + 1, || L2Slot::Empty);
            }
            if !matches!(self.l2_slots[idx], L2Slot::Empty) {
                bail!("CachePut slot_id {slot_id} targets non-empty L2 slot.");
            }
            evicted_any_l1 |= self.evict_l2_for_insert(l2_bytes);

            let (dict_ids, n_dicts) = fp.payload.referenced_dict_ids();
            for &did in &dict_ids[..n_dicts] {
                self.band_dicts.inc_l2_ref(did);
            }
            let dict_id = if n_dicts > 0 { dict_ids[0] } else { 0 };
            self.l2_slots[idx] = L2Slot::Occupied(L2Entry {
                w: fp.rect.w as u16,
                h: fp.rect.h as u16,
                has_alpha,
                freq: 0,
                in_main: fp.put.admit_main,
                dict_id,
                l2_bytes,
                l1_idx: NONE_SLOT,
                payload: fp.payload,
            });
            self.l2_used_bytes += l2_bytes;
            self.l2_occupied_count += 1;
            if fp.put.admit_main {
                self.main_queue.push_back(slot_id);
                self.main_bytes += l2_bytes;
            } else {
                self.small_queue.push_back(slot_id);
                self.small_bytes += l2_bytes;
            }
            self.state_digest ^= slot_digest_term(slot_id, l2_bytes, 0, fp.put.admit_main, dict_id);
        }

        // Sub-pass 3c: intra-frame CacheHit frequency bumps in `tile_idx` order.
        for slot_id in intra_frame_hits {
            let _ = self.bump_l2_freq(slot_id);
        }

        if evicted_any_l1 {
            self.trim_l1_capacity();
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tile_cache_tests.rs"]
mod tests;

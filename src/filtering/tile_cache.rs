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
//! cache (`wprsd` metadata + ghost directory and `wprsc` two-tier cache).
//!
//! - **Compressed L2 (lockstep S3-FIFO)**: `wprsc` retains wire-compressed
//!   [`TilePayload`]s inside `Small` (`10%`) and `Main` (`90%`) FIFOs bounded
//!   by the negotiated [`TileCacheConfig`] (`l2_budget_bytes` and `max_slots`),
//!   while `wprsd` mirrors the exact same S3-FIFO metadata plus a bounded
//!   `Ghost` ring (`<= max_slots` entries) without storing pixel payloads.
//! - **Deterministic zero-eviction-wire lockstep**: Each frame draws `CachePut`
//!   `slot_id`s from per-frame headroom (`slot_id_limit = max_slots +
//!   max_frame_puts`), so live L2 slots are never overwritten during parallel
//!   decode. After Phase B (`wprsd`) and Step 2 (`wprsc`) join, both sides run
//!   the exact same 3-sub-pass S3-FIFO commit (`3a` inter-frame `CacheHit`
//!   frequency bumps -> `3b` `CachePut` evictions/admissions in `tile_idx`
//!   order using deterministic [`TilePayload::l2_cached_bytes`] -> `3c`
//!   intra-frame `CacheHit` frequency bumps). `wprsd` signals `Ghost` hits
//!   with a single header tag bit ([`CachePut::admit_main`]).
//! - **Optional raw L1 (`wprsc`-local)**: Populated lazily **only** on L2
//!   cache hits (`0` disables L1), bounded by `configured_l1_bytes` via an
//!   intrusive O(1) LRU list. Cold `CachePut` tiles decode directly into
//!   `wl_shm` without touching L1.
//! - **Lazy growth**: Both L1 and L2 start empty and grow on demand, so small
//!   sessions and cold 4K frames allocate only a few MiB rather than the full
//!   configured budget.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::hash::Hasher;
use std::slice;
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::filtering::BaseScanEntry;
use crate::filtering::FrameRows;
use crate::filtering::SlotDirty;
use crate::filtering::merge_cropped_quad_slots;
use crate::filtering::quad_grid_slot;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::tile_hash::TileHash;
use crate::filtering::tile_hash::TileHashKey;
use crate::filtering::tile_hash::TileHashResult;
use crate::filtering::tile_hash::combine_quad_hashes;
use crate::filtering::tile_quadrants;
use crate::prelude::*;
use crate::serialization::framing::CacheHitRef;
use crate::serialization::framing::CacheHitRegion;
use crate::serialization::framing::CachePut;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L1_BYTES;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::MAX_TILE_CACHE_L1_BYTES;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::vec4u8::Vec4u8;

/// Promotion bitmask flags applied during post-Phase-B commit in
/// [`CompressionMode::Hybrid`] when a tile or sub-quadrant encoded losslessly
/// (`Solid`, `Palette`, or `AosZstd`) rather than via TurboJPEG.
pub(crate) const PROMOTE_PRIMARY: u8 = 1 << 0;
pub(crate) const PROMOTE_TOP_LEFT: u8 = 1 << 1;
pub(crate) const PROMOTE_TOP_RIGHT: u8 = 1 << 2;
pub(crate) const PROMOTE_BOTTOM_LEFT: u8 = 1 << 3;
pub(crate) const PROMOTE_BOTTOM_RIGHT: u8 = 1 << 4;
pub(crate) const PROMOTE_ALL: u8 = PROMOTE_PRIMARY
    | PROMOTE_TOP_LEFT
    | PROMOTE_TOP_RIGHT
    | PROMOTE_BOTTOM_LEFT
    | PROMOTE_BOTTOM_RIGHT;

const NONE_SLOT: u32 = u32::MAX;
const S3FIFO_MAX_FREQ: u8 = 3;
const PUT_RESULT_BYTES_MASK: u64 = (1u64 << 56) - 1;

/// Packs `(l2_bytes, promo_mask)` into a single `u64` for lock-free Phase-B
/// worker reporting.
#[inline]
pub(crate) const fn pack_put_result(l2_bytes: usize, promo_mask: u8) -> u64 {
    ((promo_mask as u64) << 56) | ((l2_bytes as u64) & PUT_RESULT_BYTES_MASK)
}

#[inline]
const fn unpack_put_result(packed: u64) -> (usize, u8) {
    (
        (packed & PUT_RESULT_BYTES_MASK) as usize,
        (packed >> 56) as u8,
    )
}

#[inline]
pub(crate) fn region_promote_bit(region: CacheHitRegion) -> u8 {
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
pub(crate) fn payload_lossless_promotion_mask(rect: TileRect, payload: &TilePayload) -> u8 {
    match payload {
        TilePayload::Leaf(LeafPayload::Jpeg { .. }) | TilePayload::CacheHit(_) => 0,
        TilePayload::Leaf(
            LeafPayload::Solid(_) | LeafPayload::Palette { .. } | LeafPayload::AosZstd { .. },
        ) => PROMOTE_ALL,
        TilePayload::Split(subs) => {
            let mut mask = 0u8;
            for sub in subs {
                if !matches!(sub.payload, LeafPayload::Jpeg { .. }) {
                    mask |= region_promote_bit(quadrant_region(rect, sub.rect));
                }
            }
            mask
        },
    }
}

/// Maps a quadrant `quad` inside its parent `parent` to its [`CacheHitRegion`].
#[inline]
pub(crate) fn quadrant_region(parent: TileRect, quad: TileRect) -> CacheHitRegion {
    match (quad.x - parent.x, quad.y - parent.y) {
        (0, 0) => CacheHitRegion::TopLeft,
        (dx, 0) if dx == SUBTILE_W as u32 => CacheHitRegion::TopRight,
        (0, dy) if dy == SUBTILE_H as u32 => CacheHitRegion::BottomLeft,
        (dx, dy) if dx == SUBTILE_W as u32 && dy == SUBTILE_H as u32 => CacheHitRegion::BottomRight,
        _ => unreachable!("quadrant {quad:?} not aligned to 128px grid in parent {parent:?}"),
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

const FX_MIX_K: u64 = 0x517C_C1B7_2722_0A95;

/// Fast per-instance randomly-seeded hasher for cache directories keyed on
/// keyed 128-bit [`TileHash`] digests.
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
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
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

/// Disjoint per-slot hash and scan-metadata output table populated in parallel
/// during Phase A, carrying the immutable per-connection [`TileHashKey`].
pub(crate) struct SlotScans {
    slots: Vec<UnsafeCell<TileHashResult>>,
    key: TileHashKey,
}

// SAFETY: Each `slot_idx` in `0..slots.len()` is owned by a single Phase-A
// task (`Strip1D`, `RowBand2D` column, or full-frame tile) and written at most
// once before `pool.execute` joins; `key` is immutable.
unsafe impl Sync for SlotScans {}

impl SlotScans {
    pub(crate) fn new(len: usize, key: TileHashKey) -> Self {
        Self {
            slots: (0..len)
                .map(|_| UnsafeCell::new(TileHashResult::EMPTY))
                .collect(),
            key,
        }
    }

    #[inline]
    pub(crate) fn key(&self) -> &TileHashKey {
        &self.key
    }

    /// # Safety
    /// Caller must guarantee exclusive ownership of `slot_idx < self.slots.len()`.
    #[inline]
    pub(crate) unsafe fn write(&self, slot_idx: usize, scan: TileHashResult) {
        // SAFETY: Caller upholds exclusive ownership of `slot_idx`.
        unsafe { *self.slots[slot_idx].get() = scan };
    }

    /// # Safety
    /// Caller must guarantee exclusive ownership of `slot_idx < self.slots.len()`
    /// and that `slot_idx` was already written.
    #[inline]
    pub(crate) unsafe fn read(&self, slot_idx: usize) -> TileHashResult {
        // SAFETY: Caller upholds exclusive ownership of `slot_idx`.
        unsafe { *self.slots[slot_idx].get() }
    }

    /// Returns an immutable view over all populated scans once Phase-A workers
    /// have joined (`&mut self` guarantees no concurrent writers remain).
    #[inline]
    pub(crate) fn as_slice(&mut self) -> &[TileHashResult] {
        // SAFETY: `&mut self` guarantees exclusive access with no concurrent
        // Phase-A writers, and `UnsafeCell<TileHashResult>` is
        // `#[repr(transparent)]` over `TileHashResult`.
        unsafe {
            slice::from_raw_parts(
                self.slots.as_ptr().cast::<TileHashResult>(),
                self.slots.len(),
            )
        }
    }
}

/// Quality class of a cached tile or sub-quadrant.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub(crate) enum TileQuality {
    /// Bit-exact decoded pixels (`Solid`, `Palette`, or `AosZstd`).
    Lossless,
    /// Lossy TurboJPEG decoded pixels at `(quality, subsamp)`.
    Lossy { quality: u8, subsamp: JpegSubsamp },
}

impl TileQuality {
    #[inline]
    pub(crate) const fn initial_for_mode(mode: CompressionMode) -> Self {
        match mode {
            CompressionMode::Lossless => Self::Lossless,
            CompressionMode::Hybrid { quality, subsamp } => Self::Lossy { quality, subsamp },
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

impl CacheKey {
    const EMPTY: Self = Self {
        hash: [0u8; 16],
        w: 0,
        h: 0,
        has_alpha: false,
        quality: TileQuality::Lossless,
    };
}

/// Quality-independent content key tracked in `wprsd`'s S3-FIFO `Ghost` ring
/// so evicted `Small` tiles re-enter `Main` even across Hybrid/Lossless shifts.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct GhostKey {
    hash: TileHash,
    w: u32,
    h: u32,
    has_alpha: bool,
}

impl From<CacheKey> for GhostKey {
    #[inline]
    fn from(k: CacheKey) -> Self {
        Self {
            hash: k.hash,
            w: k.w,
            h: k.h,
            has_alpha: k.has_alpha,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct SubEntry {
    key: CacheKey,
    region: CacheHitRegion,
}

#[derive(Debug, Copy, Clone)]
struct ServerSlot {
    occupied: bool,
    freq: u8,
    bytes: usize,
    primary_key: CacheKey,
    sub_keys: [Option<SubEntry>; 4],
    n_sub_keys: u8,
}

impl ServerSlot {
    const EMPTY: Self = Self {
        occupied: false,
        freq: 0,
        bytes: 0,
        primary_key: CacheKey::EMPTY,
        sub_keys: [None; 4],
        n_sub_keys: 0,
    };
}

/// Phase-A pixel metadata carried into Phase-B encoding for a single tile.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct TileEncodeMeta {
    /// Whole-tile pixel uniformity and opacity metadata.
    pub(crate) tile: RectScanMeta,
    /// Per-quadrant metadata for splittable `> 128`px tiles (in
    /// `tile_quadrants(rect)` raster order), allowing Hybrid `Split` encoding
    /// to emit solid quadrants directly and skip alpha extraction on opaque
    /// quadrants. Non-splittable tiles leave entries [`RectScanMeta::UNKNOWN`].
    pub(crate) quads: [RectScanMeta; 4],
}

impl TileEncodeMeta {
    pub(crate) const UNKNOWN: Self = Self {
        tile: RectScanMeta::UNKNOWN,
        quads: [RectScanMeta::UNKNOWN; 4],
    };

    #[inline]
    pub(crate) const fn from_rect(tile: RectScanMeta) -> Self {
        Self {
            tile,
            quads: [RectScanMeta::UNKNOWN; 4],
        }
    }
}

/// Action chosen by [`ServerTileCache::plan_frame`] for each transmitted tile.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum TileCacheAction {
    /// Tile pixels match an already-cached (or intra-frame `Put`) slot.
    Hit(CacheHitRef),
    /// Entire tile is uniform `px`; emitted directly as `LeafPayload::Solid`
    /// without polluting any cache slot or reading `shadow` in Phase B.
    Solid([u8; 4]),
    /// Tile must be encoded and admitted by `wprsc` into `put.slot_id`.
    Put(CachePut),
    /// Tile must be encoded without populating any cache slot (e.g. cropped
    /// dirty patch or per-frame `max_frame_puts` cap reached).
    Uncached,
}

/// Per-tile metadata saved across Phase B so [`ServerTileCache::commit_frame`]
/// admits each `CachePut` into S3-FIFO once with its exact compressed byte
/// count and final post-Phase-B quality class.
pub(crate) struct PlannedPut {
    pub(crate) tile_idx: u32,
    pub(crate) put: CachePut,
    pub(crate) rect: TileRect,
    pub(crate) hash: TileHash,
    pub(crate) sub_quads: Option<ColdSubQuads>,
}

/// Output of [`ServerTileCache::plan_frame`].
pub(crate) struct FrameCachePlan {
    pub(crate) tile_rects: Vec<TileRect>,
    pub(crate) actions: Vec<TileCacheAction>,
    pub(crate) metas: Vec<TileEncodeMeta>,
    pub(crate) reset_tile_cache: Option<TileCacheConfig>,
    pub(crate) planned_puts: Vec<PlannedPut>,
}

/// Compact per-quadrant hash and scan metadata for a splittable `> 128`px tile
/// (quadrant rectangles are reconstructed on demand via [`tile_quadrants`]).
#[derive(Copy, Clone)]
pub(crate) struct ColdSubQuads {
    pub(crate) hashes: [TileHash; 4],
    pub(crate) metas: [RectScanMeta; 4],
    pub(crate) n_quads: u8,
}

/// Per-tile result recorded during lock-free parallel cold-fill and committed
/// deterministically in `0..n_tiles` order once workers join.
#[derive(Copy, Clone)]
pub(crate) enum ColdTileOutcome {
    None,
    Hit(u32),
    Put {
        put: CachePut,
        hash: TileHash,
        sub_quads: Option<ColdSubQuads>,
        l2_bytes: usize,
        promo_mask: u8,
    },
}

/// Disjoint per-tile outcome table populated in parallel during cold-fill.
pub(crate) struct SyncColdOutcomes {
    slots: Vec<UnsafeCell<ColdTileOutcome>>,
}

// SAFETY: Each tile index `h` in `0..slots.len()` is claimed at most once via
// `AtomicUsize::fetch_add` before any worker writes `slots[h]`.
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
    /// Caller must guarantee exclusive ownership of `idx < self.slots.len()`.
    #[inline]
    pub(crate) unsafe fn write(&self, idx: usize, outcome: ColdTileOutcome) {
        // SAFETY: Caller upholds exclusive ownership of `idx`.
        unsafe { *self.slots[idx].get() = outcome };
    }

    pub(crate) fn into_vec(self) -> Vec<ColdTileOutcome> {
        self.slots.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

/// Lightweight frame-local dedup state used behind a `Mutex` during direct
/// parallel cold-fill (when `ServerTileCache` starts completely empty).
pub(crate) struct ColdFillDedup {
    dedup: HashMap<CacheKey, CacheHitRef, TileHashBuildHasher>,
    next_slot_id: u32,
    max_puts: u32,
}

impl ColdFillDedup {
    fn from_index(
        mut dedup: HashMap<CacheKey, CacheHitRef, TileHashBuildHasher>,
        expected_tiles: usize,
        max_puts: usize,
    ) -> Self {
        dedup.clear();
        let target = expected_tiles.saturating_mul(5);
        if dedup.capacity() < target {
            dedup.reserve(target);
        }
        Self {
            dedup,
            next_slot_id: 0,
            max_puts: max_puts as u32,
        }
    }

    pub(crate) fn claim_tile(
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
        if let Some(&hit_ref) = self.dedup.get(&primary_key) {
            return TileCacheAction::Hit(hit_ref);
        }
        if self.next_slot_id >= self.max_puts {
            return TileCacheAction::Uncached;
        }
        let slot_id = self.next_slot_id;
        self.next_slot_id += 1;

        if let Some(sq) = sub_quads {
            let (quads, _) = tile_quadrants(rect);
            for (q, &qrect) in quads.iter().enumerate().take(usize::from(sq.n_quads)) {
                if sq.metas[q].solid_px.is_some() {
                    continue;
                }
                let region = quadrant_region(rect, qrect);
                let qkey = CacheKey {
                    hash: sq.hashes[q],
                    w: qrect.w,
                    h: qrect.h,
                    has_alpha,
                    quality: initial_quality,
                };
                self.dedup
                    .entry(qkey)
                    .or_insert(CacheHitRef { slot_id, region });
            }
        }
        self.dedup.insert(
            primary_key,
            CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            },
        );
        TileCacheAction::Put(CachePut::small(slot_id))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn allocated_slots(&self) -> usize {
        self.next_slot_id as usize
    }
}

enum Pass1Item {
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
        sub_quads: Option<ColdSubQuads>,
    },
    Uncached {
        rect: TileRect,
        meta: TileEncodeMeta,
    },
}

/// Metadata-only connection-wide S3-FIFO tile cache directory owned by `wprsd`.
///
/// Mirrors `wprsc`'s compressed L2 `Small` (`10%`) and `Main` (`90%`) queues
/// plus a bounded `Ghost` ring (`<= max_slots`), growing lazily on demand and
/// never duplicating pixel payloads in RAM.
#[derive(Debug)]
pub struct ServerTileCache {
    config: TileCacheConfig,
    slots: Vec<ServerSlot>,
    free_slots: Vec<u32>,
    index: HashMap<CacheKey, CacheHitRef, TileHashBuildHasher>,
    frame_dedup: HashMap<CacheKey, CacheHitRef, TileHashBuildHasher>,
    small_queue: VecDeque<u32>,
    main_queue: VecDeque<u32>,
    small_bytes: usize,
    main_bytes: usize,
    ghost_queue: VecDeque<(GhostKey, u64)>,
    ghost_map: HashMap<GhostKey, u64, TileHashBuildHasher>,
    ghost_gen: u64,
    hash_key: TileHashKey,
    used_bytes: usize,
    occupied_count: usize,
    reset_pending: bool,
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
            free_slots: Vec::new(),
            index: HashMap::with_hasher(TileHashBuildHasher::new()),
            frame_dedup: HashMap::with_hasher(TileHashBuildHasher::new()),
            small_queue: VecDeque::new(),
            main_queue: VecDeque::new(),
            small_bytes: 0,
            main_bytes: 0,
            ghost_queue: VecDeque::new(),
            ghost_map: HashMap::with_hasher(TileHashBuildHasher::new()),
            ghost_gen: 0,
            hash_key: TileHashKey::new_random(),
            used_bytes: 0,
            occupied_count: 0,
            reset_pending: false,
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
    pub(crate) fn is_cold(&self) -> bool {
        self.occupied_count == 0 && self.ghost_map.is_empty()
    }

    #[inline]
    pub(crate) fn hash_key(&self) -> &TileHashKey {
        &self.hash_key
    }

    /// Clears all directory and ghost entries (call on disconnect, reconfigure,
    /// or resync), dropping oversized table capacities above 2048 slots while
    /// keeping small session tables warm to avoid repeated reallocation.
    pub fn clear(&mut self) {
        const RETAIN_SLOT_CAP: usize = 2048;
        if self.slots.capacity() > RETAIN_SLOT_CAP {
            self.slots = Vec::new();
            self.free_slots = Vec::new();
            self.index.clear();
            self.index.shrink_to(0);
            self.frame_dedup.clear();
            self.frame_dedup.shrink_to(0);
            self.small_queue = VecDeque::new();
            self.main_queue = VecDeque::new();
            self.ghost_queue = VecDeque::new();
            self.ghost_map.clear();
            self.ghost_map.shrink_to(0);
        } else {
            self.slots.clear();
            self.free_slots.clear();
            self.index.clear();
            self.frame_dedup.clear();
            self.small_queue.clear();
            self.main_queue.clear();
            self.ghost_queue.clear();
            self.ghost_map.clear();
        }
        self.small_bytes = 0;
        self.main_bytes = 0;
        self.used_bytes = 0;
        self.occupied_count = 0;
    }

    /// Reconfigures the cache to `config.clamped()`, clearing all state and
    /// arming an in-band [`crate::serialization::framing::RawBufferHeader::reset_tile_cache`]
    /// announcement on the next emitted frame.
    pub fn reconfigure(&mut self, config: TileCacheConfig) {
        self.clear();
        let clamped = config.clamped();
        if !clamped.is_enabled() {
            self.slots = Vec::new();
            self.free_slots = Vec::new();
            self.index.shrink_to(0);
            self.frame_dedup.shrink_to(0);
            self.small_queue = VecDeque::new();
            self.main_queue = VecDeque::new();
            self.ghost_queue = VecDeque::new();
            self.ghost_map.shrink_to(0);
        }
        self.config = clamped;
        self.reset_pending = true;
    }

    /// Borrows `self.index` into a pre-reserved [`ColdFillDedup`] for direct
    /// parallel cold-fill encoding, avoiding double HashMap construction.
    pub(crate) fn take_cold_fill_dedup(&mut self, expected_tiles: usize) -> ColdFillDedup {
        debug_assert!(self.is_cold());
        let hasher = *self.index.hasher();
        let index = std::mem::replace(&mut self.index, HashMap::with_hasher(hasher));
        ColdFillDedup::from_index(index, expected_tiles, self.config.max_frame_puts())
    }

    pub(crate) fn abort_cold_fill(&mut self, mut dedup: ColdFillDedup) {
        dedup.dedup.clear();
        self.index = dedup.dedup;
        self.reset_for_peer();
    }

    /// Marks the next emitted [`crate::serialization::framing::RawBufferHeader`]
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
        self.ghost_map.len()
    }

    #[cfg(test)]
    pub(crate) fn l2_table_len(&self) -> usize {
        self.slots.len()
    }

    #[cfg(test)]
    pub(crate) fn l2_slot_states(&self) -> Vec<(u32, u8, usize)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| slot.occupied.then_some((id as u32, slot.freq, slot.bytes)))
            .collect()
    }

    #[inline]
    pub(crate) fn take_reset_pending(&mut self) -> Option<TileCacheConfig> {
        std::mem::take(&mut self.reset_pending).then_some(self.config)
    }

    #[inline]
    fn alloc_fresh_slot_id(&mut self) -> Option<u32> {
        if let Some(id) = self.free_slots.pop() {
            debug_assert!(!self.slots[id as usize].occupied);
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
    fn remove_index_if_matches(&mut self, key: CacheKey, expected: CacheHitRef) {
        if let Entry::Occupied(entry) = self.index.entry(key)
            && *entry.get() == expected
        {
            entry.remove();
        }
    }

    fn ghost_insert(&mut self, key: GhostKey) {
        let cap = self.config.max_slots as usize;
        if cap == 0 {
            return;
        }
        self.ghost_gen = self.ghost_gen.wrapping_add(1);
        let ghost_seq = self.ghost_gen;
        self.ghost_map.insert(key, ghost_seq);
        self.ghost_queue.push_back((key, ghost_seq));
        let max_q = cap.saturating_mul(2);
        while self.ghost_map.len() > cap || self.ghost_queue.len() > max_q {
            let Some((old_k, old_g)) = self.ghost_queue.pop_front() else {
                break;
            };
            if self.ghost_map.get(&old_k) == Some(&old_g) {
                self.ghost_map.remove(&old_k);
            }
        }
    }

    fn evict_slot(&mut self, slot_id: u32, record_ghost: bool) {
        let idx = slot_id as usize;
        let slot = self.slots[idx];
        debug_assert!(slot.occupied);
        self.remove_index_if_matches(
            slot.primary_key,
            CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            },
        );
        for sub in slot.sub_keys[..usize::from(slot.n_sub_keys)]
            .iter()
            .flatten()
        {
            self.remove_index_if_matches(
                sub.key,
                CacheHitRef {
                    slot_id,
                    region: sub.region,
                },
            );
        }
        if record_ghost {
            self.ghost_insert(GhostKey::from(slot.primary_key));
        }
        self.used_bytes -= slot.bytes;
        self.occupied_count -= 1;
        self.slots[idx] = ServerSlot::EMPTY;
        self.free_slots.push(slot_id);
    }

    /// Runs S3-FIFO evictions until there is room for one new entry of
    /// `need_bytes <= self.config.l2_budget_bytes`.
    fn evict_for_insert(&mut self, need_bytes: usize) {
        let max_slots = self.config.max_slots as usize;
        let budget = self.config.l2_budget_bytes as usize;
        debug_assert!(need_bytes <= budget && max_slots > 0);
        while self.occupied_count >= max_slots || self.used_bytes + need_bytes > budget {
            debug_assert!(self.occupied_count > 0);
            if should_evict_from_small(
                self.config,
                self.small_queue.len(),
                self.small_bytes,
                self.main_queue.is_empty(),
            ) {
                let slot_id = self.small_queue.pop_front().expect("small_queue non-empty");
                let slot_bytes = self.slots[slot_id as usize].bytes;
                self.small_bytes -= slot_bytes;
                if self.slots[slot_id as usize].freq > 0 {
                    self.slots[slot_id as usize].freq = 0;
                    self.main_queue.push_back(slot_id);
                    self.main_bytes += slot_bytes;
                } else {
                    self.evict_slot(slot_id, true);
                }
            } else {
                let slot_id = self.main_queue.pop_front().expect("main_queue non-empty");
                let slot_bytes = self.slots[slot_id as usize].bytes;
                if self.slots[slot_id as usize].freq > 0 {
                    self.slots[slot_id as usize].freq -= 1;
                    self.main_queue.push_back(slot_id);
                } else {
                    self.main_bytes -= slot_bytes;
                    self.evict_slot(slot_id, false);
                }
            }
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
        let lossless_key = CacheKey {
            hash,
            w,
            h,
            has_alpha,
            quality: TileQuality::Lossless,
        };
        self.index.get(&lossless_key).copied()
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
            let lossy_key = CacheKey {
                hash,
                w,
                h,
                has_alpha,
                quality: TileQuality::Lossy { quality, subsamp },
            };
            if let Some(&hit_ref) = self.index.get(&lossy_key) {
                return Some(hit_ref);
            }
        }
        None
    }

    /// Attempts to satisfy a `> 128`px tile from already-cached parent or
    /// all-lossless quadrant entries (preferring lossless hits in Hybrid mode).
    /// Returns `true` and appends `Pass1Item::Hit` / `Pass1Item::Solid` entries
    /// when fully satisfied.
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
        pass1: &mut Vec<Pass1Item>,
    ) -> bool {
        if let Some(hit_ref) = self.lookup_lossless(parent_hash, rect.w, rect.h, has_alpha) {
            pass1.push(Pass1Item::Hit { rect, hit_ref });
            return true;
        }
        let mut all_quads_lossless = [None; 4];
        let mut any_cached_lossless = false;
        let all_lossless = matches!(mode, CompressionMode::Hybrid { .. })
            && (0..n_quads).all(|q| {
                if quad_metas[q].solid_px.is_some() {
                    return true;
                }
                let qrect = quads[q];
                if let Some(qhit) =
                    self.lookup_lossless(quad_hashes[q], qrect.w, qrect.h, has_alpha)
                {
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
                    pass1.push(Pass1Item::Solid { rect: quads[q], px });
                } else {
                    let hit_ref = all_quads_lossless[q].unwrap();
                    pass1.push(Pass1Item::Hit {
                        rect: quads[q],
                        hit_ref,
                    });
                }
            }
            return true;
        }
        if let Some(hit_ref) = self.lookup(parent_hash, rect.w, rect.h, has_alpha, mode) {
            pass1.push(Pass1Item::Hit { rect, hit_ref });
            return true;
        }
        false
    }

    /// Runs read-only inter-frame lookup (Pass 1) and intra-frame dedup +
    /// headroom `slot_id` + Ghost admission planning (Pass 2) over all dirty
    /// entries in deterministic raster order.
    ///
    /// Does not mutate `self.index` or S3-FIFO queues; caller MUST invoke
    /// [`Self::commit_frame`] (or [`Self::reset_for_peer`] on disconnect) once
    /// Phase B finishes encoding and reports exact compressed `l2_bytes`.
    #[instrument(skip_all, level = "debug")]
    pub(crate) fn plan_frame(
        &mut self,
        base_entries: &[BaseScanEntry],
        dirty_slots: Option<&[AtomicU32]>,
        slot_scans: &[TileHashResult],
        has_alpha: bool,
        mode: CompressionMode,
    ) -> FrameCachePlan {
        debug_assert!(self.is_enabled());

        // Pass 1: resolve all inter-frame cache hits without mutating `index`
        // or S3-FIFO state. Wholly solid tiles bypass caching completely.
        let mut pass1 = if dirty_slots.is_none() {
            Vec::with_capacity(base_entries.len())
        } else {
            Vec::new()
        };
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
                        pass1.push(Pass1Item::Solid { rect, px });
                    } else if let Some(hit_ref) =
                        self.lookup(scan.hash, rect.w, rect.h, has_alpha, mode)
                    {
                        pass1.push(Pass1Item::Hit { rect, hit_ref });
                    } else {
                        pass1.push(Pass1Item::Miss {
                            rect,
                            hash: scan.hash,
                            meta: TileEncodeMeta::from_rect(scan.meta),
                            sub_quads: None,
                        });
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
                                pass1.push(Pass1Item::Solid { rect, px });
                            } else if let Some(hit_ref) =
                                self.lookup(scan.hash, rect.w, rect.h, has_alpha, mode)
                            {
                                pass1.push(Pass1Item::Hit { rect, hit_ref });
                            } else {
                                pass1.push(Pass1Item::Miss {
                                    rect,
                                    hash: scan.hash,
                                    meta: TileEncodeMeta::from_rect(scan.meta),
                                    sub_quads: None,
                                });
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
                            pass1.push(Pass1Item::Solid { rect, px });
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
                            &mut pass1,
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
                                    pass1.push(Pass1Item::Solid { rect: quads[q], px });
                                } else if let Some(hit_ref) = quad_hits[q] {
                                    pass1.push(Pass1Item::Hit {
                                        rect: quads[q],
                                        hit_ref,
                                    });
                                } else {
                                    pass1.push(Pass1Item::Miss {
                                        rect: quads[q],
                                        hash: quad_hashes[q],
                                        meta: TileEncodeMeta::from_rect(quad_metas[q]),
                                        sub_quads: None,
                                    });
                                }
                            }
                        } else {
                            pass1.push(Pass1Item::Miss {
                                rect,
                                hash: parent_hash,
                                meta: TileEncodeMeta {
                                    tile: parent_meta,
                                    quads: quad_metas,
                                },
                                sub_quads: Some(ColdSubQuads {
                                    hashes: quad_hashes,
                                    metas: quad_metas,
                                    n_quads: n_quads as u8,
                                }),
                            });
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
                                &mut pass1,
                            )
                        {
                            continue;
                        }

                        let mut resolved_grid: [Option<Pass1Item>; 4] = [None, None, None, None];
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
                                            Some(Pass1Item::Solid { rect: qrect, px });
                                    } else {
                                        let hash = quad_hashes[q];
                                        if let Some(hit_ref) =
                                            self.lookup(hash, qrect.w, qrect.h, has_alpha, mode)
                                        {
                                            resolved_grid[grid_slot] = Some(Pass1Item::Hit {
                                                rect: qrect,
                                                hit_ref,
                                            });
                                        } else {
                                            resolved_grid[grid_slot] = Some(Pass1Item::Miss {
                                                rect: qrect,
                                                hash,
                                                meta: TileEncodeMeta::from_rect(qmeta),
                                                sub_quads: None,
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
                                        resolved_grid[grid_slot] = Some(Pass1Item::Hit {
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
                                pass1.push(item);
                            } else if let Some((crect, cmeta)) = crop_miss_grid[s] {
                                if let Some(px) = cmeta.solid_px {
                                    pass1.push(Pass1Item::Solid { rect: crect, px });
                                } else {
                                    pass1.push(Pass1Item::Uncached {
                                        rect: crect,
                                        meta: TileEncodeMeta::from_rect(cmeta),
                                    });
                                }
                            }
                        }
                    }
                },
            }
        }

        // Pass 2: deduplicate identical misses within this frame using
        // `self.frame_dedup`, check `self.ghost_map` for `admit_main`, and
        // allocate unoccupied headroom `slot_id`s without touching live slots.
        self.frame_dedup.clear();
        let initial_quality = TileQuality::initial_for_mode(mode);
        let max_frame_puts = self.config.max_frame_puts();
        let has_ghost = !self.ghost_map.is_empty();
        let mut tile_rects = Vec::with_capacity(pass1.len());
        let mut actions = Vec::with_capacity(pass1.len());
        let mut metas = Vec::with_capacity(pass1.len());
        let mut planned_puts = Vec::new();

        for item in pass1 {
            match item {
                Pass1Item::Hit { rect, hit_ref } => {
                    tile_rects.push(rect);
                    actions.push(TileCacheAction::Hit(hit_ref));
                    metas.push(TileEncodeMeta::UNKNOWN);
                },
                Pass1Item::Solid { rect, px } => {
                    tile_rects.push(rect);
                    actions.push(TileCacheAction::Solid(px));
                    metas.push(TileEncodeMeta::UNKNOWN);
                },
                Pass1Item::Uncached { rect, meta } => {
                    tile_rects.push(rect);
                    actions.push(TileCacheAction::Uncached);
                    metas.push(meta);
                },
                Pass1Item::Miss {
                    rect,
                    hash,
                    meta,
                    sub_quads,
                } => {
                    let primary_key = CacheKey {
                        hash,
                        w: rect.w,
                        h: rect.h,
                        has_alpha,
                        quality: initial_quality,
                    };
                    if let Some(&hit_ref) = self.frame_dedup.get(&primary_key) {
                        tile_rects.push(rect);
                        actions.push(TileCacheAction::Hit(hit_ref));
                        metas.push(TileEncodeMeta::UNKNOWN);
                        continue;
                    }
                    if planned_puts.len() < max_frame_puts
                        && let Some(slot_id) = self.alloc_fresh_slot_id()
                    {
                        let admit_main = has_ghost
                            && self.ghost_map.contains_key(&GhostKey {
                                hash,
                                w: rect.w,
                                h: rect.h,
                                has_alpha,
                            });
                        let put = CachePut {
                            slot_id,
                            admit_main,
                        };
                        if let Some(sq) = sub_quads {
                            let (quads, _) = tile_quadrants(rect);
                            for (q, &qrect) in
                                quads.iter().enumerate().take(usize::from(sq.n_quads))
                            {
                                if sq.metas[q].solid_px.is_some() {
                                    continue;
                                }
                                let region = quadrant_region(rect, qrect);
                                let qkey = CacheKey {
                                    hash: sq.hashes[q],
                                    w: qrect.w,
                                    h: qrect.h,
                                    has_alpha,
                                    quality: initial_quality,
                                };
                                self.frame_dedup
                                    .entry(qkey)
                                    .or_insert(CacheHitRef { slot_id, region });
                            }
                        }
                        self.frame_dedup.insert(
                            primary_key,
                            CacheHitRef {
                                slot_id,
                                region: CacheHitRegion::Full,
                            },
                        );

                        let tile_idx = tile_rects.len() as u32;
                        tile_rects.push(rect);
                        actions.push(TileCacheAction::Put(put));
                        metas.push(meta);
                        planned_puts.push(PlannedPut {
                            tile_idx,
                            put,
                            rect,
                            hash,
                            sub_quads,
                        });
                    } else {
                        tile_rects.push(rect);
                        actions.push(TileCacheAction::Uncached);
                        metas.push(meta);
                    }
                },
            }
        }
        self.frame_dedup.clear();

        let reset_tile_cache = self.take_reset_pending();
        FrameCachePlan {
            tile_rects,
            actions,
            metas,
            reset_tile_cache,
            planned_puts,
        }
    }

    fn commit_one_put(
        &mut self,
        put: CachePut,
        rect: TileRect,
        hash: TileHash,
        sub_quads: Option<ColdSubQuads>,
        l2_bytes: usize,
        promo_mask: u8,
        has_alpha: bool,
        initial_quality: TileQuality,
    ) {
        let gkey = GhostKey {
            hash,
            w: rect.w,
            h: rect.h,
            has_alpha,
        };
        if put.admit_main {
            self.ghost_map.remove(&gkey);
        }
        if l2_bytes == 0 || l2_bytes > self.config.l2_budget_bytes as usize {
            self.free_slots.push(put.slot_id);
            return;
        }

        self.evict_for_insert(l2_bytes);

        let slot_id = put.slot_id;
        let primary_quality = if (promo_mask & PROMOTE_PRIMARY) != 0 {
            TileQuality::Lossless
        } else {
            initial_quality
        };
        let primary_key = CacheKey {
            hash,
            w: rect.w,
            h: rect.h,
            has_alpha,
            quality: primary_quality,
        };

        let mut sub_keys = [None; 4];
        let mut n_sub_keys = 0u8;
        if let Some(sq) = sub_quads {
            let (quads, _) = tile_quadrants(rect);
            for (q, &qrect) in quads.iter().enumerate().take(usize::from(sq.n_quads)) {
                if sq.metas[q].solid_px.is_some() {
                    continue;
                }
                let region = quadrant_region(rect, qrect);
                let q_quality = if (promo_mask & region_promote_bit(region)) != 0 {
                    TileQuality::Lossless
                } else {
                    initial_quality
                };
                let qkey = CacheKey {
                    hash: sq.hashes[q],
                    w: qrect.w,
                    h: qrect.h,
                    has_alpha,
                    quality: q_quality,
                };
                sub_keys[usize::from(n_sub_keys)] = Some(SubEntry { key: qkey, region });
                n_sub_keys += 1;
                self.index
                    .entry(qkey)
                    .or_insert(CacheHitRef { slot_id, region });
            }
        }

        let idx = slot_id as usize;
        debug_assert!(!self.slots[idx].occupied);
        self.slots[idx] = ServerSlot {
            occupied: true,
            freq: 0,
            bytes: l2_bytes,
            primary_key,
            sub_keys,
            n_sub_keys,
        };
        self.used_bytes += l2_bytes;
        self.occupied_count += 1;
        if put.admit_main {
            self.main_queue.push_back(slot_id);
            self.main_bytes += l2_bytes;
        } else {
            self.small_queue.push_back(slot_id);
            self.small_bytes += l2_bytes;
        }
        self.index.insert(
            primary_key,
            CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            },
        );
    }

    /// Commits a planned frame into S3-FIFO in deterministic lockstep with
    /// [`ClientTileCache::commit_frame_s3fifo`]:
    /// `3a` inter-frame `CacheHit` frequency bumps -> `3b` `CachePut`
    /// evictions/admissions in `tile_idx` order -> `3c` intra-frame `CacheHit`
    /// frequency bumps.
    pub(crate) fn commit_frame(
        &mut self,
        plan: &FrameCachePlan,
        put_results: &[AtomicU64],
        has_alpha: bool,
        mode: CompressionMode,
    ) {
        let initial_quality = TileQuality::initial_for_mode(mode);
        let mut intra_frame_hits = Vec::new();

        // Sub-pass 3a: inter-frame CacheHit frequency bumps.
        for &action in &plan.actions {
            if let TileCacheAction::Hit(hit_ref) = action {
                let idx = hit_ref.slot_id as usize;
                if let Some(slot) = self.slots.get_mut(idx)
                    && slot.occupied
                {
                    slot.freq = (slot.freq + 1).min(S3FIFO_MAX_FREQ);
                } else {
                    intra_frame_hits.push(hit_ref.slot_id);
                }
            }
        }

        // Sub-pass 3b: CachePut evictions & admissions in `tile_idx` order.
        for planned in &plan.planned_puts {
            let packed = put_results[planned.tile_idx as usize].load(Ordering::Relaxed);
            let (l2_bytes, promo_mask) = unpack_put_result(packed);
            self.commit_one_put(
                planned.put,
                planned.rect,
                planned.hash,
                planned.sub_quads,
                l2_bytes,
                promo_mask,
                has_alpha,
                initial_quality,
            );
        }

        // Sub-pass 3c: intra-frame CacheHit frequency bumps.
        for slot_id in intra_frame_hits {
            if let Some(slot) = self.slots.get_mut(slot_id as usize)
                && slot.occupied
            {
                slot.freq = (slot.freq + 1).min(S3FIFO_MAX_FREQ);
            }
        }
    }

    /// Commits a direct parallel cold-fill frame into an empty cache in
    /// deterministic `0..n_tiles` order matching `wprsc`, reusing `dedup`'s
    /// index map directly without re-hashing on the common Lossless
    /// no-eviction path.
    pub(crate) fn commit_cold_fill(
        &mut self,
        dedup: ColdFillDedup,
        tile_rects: &[TileRect],
        outcomes: &[ColdTileOutcome],
        has_alpha: bool,
        mode: CompressionMode,
    ) {
        let allocated_slots = dedup.next_slot_id as usize;
        let mut dedup_index = dedup.dedup;
        debug_assert_eq!(self.occupied_count, 0);
        debug_assert_eq!(self.used_bytes, 0);
        debug_assert!(self.index.is_empty());
        if self.slots.len() < allocated_slots {
            self.slots.resize(allocated_slots, ServerSlot::EMPTY);
        }
        let initial_quality = TileQuality::initial_for_mode(mode);
        let budget = self.config.l2_budget_bytes as usize;
        let max_slots = self.config.max_slots as usize;

        // Fast path: when Lossless (zero Hybrid promotions) and every Put fits
        // within `(budget, max_slots)` with zero evictions, `dedup_index`
        // already contains the exact primary + sub-quadrant lookup map.
        let mut can_reuse_index = mode == CompressionMode::Lossless && allocated_slots <= max_slots;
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
            self.index = dedup_index;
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
                        ..
                    } => {
                        let rect = tile_rects[tile_idx];
                        let primary_key = CacheKey {
                            hash,
                            w: rect.w,
                            h: rect.h,
                            has_alpha,
                            quality: initial_quality,
                        };
                        let mut sub_keys = [None; 4];
                        let mut n_sub_keys = 0u8;
                        if let Some(sq) = sub_quads {
                            let (quads, _) = tile_quadrants(rect);
                            for (q, &qrect) in
                                quads.iter().enumerate().take(usize::from(sq.n_quads))
                            {
                                if sq.metas[q].solid_px.is_some() {
                                    continue;
                                }
                                let region = quadrant_region(rect, qrect);
                                let qkey = CacheKey {
                                    hash: sq.hashes[q],
                                    w: qrect.w,
                                    h: qrect.h,
                                    has_alpha,
                                    quality: initial_quality,
                                };
                                sub_keys[usize::from(n_sub_keys)] =
                                    Some(SubEntry { key: qkey, region });
                                n_sub_keys += 1;
                            }
                        }
                        let slot_id = put.slot_id;
                        self.slots[slot_id as usize] = ServerSlot {
                            occupied: true,
                            freq: 0,
                            bytes: l2_bytes,
                            primary_key,
                            sub_keys,
                            n_sub_keys,
                        };
                        self.used_bytes += l2_bytes;
                        self.occupied_count += 1;
                        self.small_queue.push_back(slot_id);
                        self.small_bytes += l2_bytes;
                    },
                }
            }
        } else {
            dedup_index.clear();
            self.index = dedup_index;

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
                    } => {
                        self.commit_one_put(
                            put,
                            tile_rects[tile_idx],
                            hash,
                            sub_quads,
                            l2_bytes,
                            promo_mask,
                            has_alpha,
                            initial_quality,
                        );
                    },
                }
            }
        }

        // Sub-pass 3c: intra-frame CacheHit frequency bumps in `tile_idx` order.
        for slot_id in intra_frame_hits {
            if let Some(slot) = self.slots.get_mut(slot_id as usize)
                && slot.occupied
            {
                slot.freq = (slot.freq + 1).min(S3FIFO_MAX_FREQ);
            }
        }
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
    pub(crate) w: u32,
    pub(crate) h: u32,
    pub(crate) has_alpha: bool,
    pub(crate) freq: u8,
    pub(crate) l2_bytes: usize,
    /// Index into [`ClientTileCache::l1_entries`], or [`NONE_SLOT`] when this
    /// tile is not currently decoded in L1.
    pub(crate) l1_idx: u32,
    /// Wire-compressed tile payload (`Split` sub-tile rects normalized to
    /// `(0, 0)` so the slot can decode at any destination `(x, y)`).
    pub(crate) payload: TilePayload,
}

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
        self.w as usize * self.h as usize * 4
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

/// Raw pointer handle to [`ClientTileCache::l1_entries`] and its per-worker
/// `256 KiB` recycle shards enabling parallel Step-2 L1 reads (on warm hits)
/// and L1 writes (on disjoint newly-promoted slots) without creating a
/// spanning `&[L1Entry]` slice.
pub(crate) struct SyncL1Slots {
    base: *mut L1Entry,
    len: usize,
    recycled_256k: *const [RecycleShard; RECYCLE_SHARDS],
    recycled_256k_count: *const AtomicUsize,
}

// SAFETY: Step 2 partitions `l1_entries` into strictly disjoint read-only
// (`l1_ready_hits`) and exclusively-owned writable (`l1_promote_jobs`) index
// sets, `recycled_256k` shards are synchronized by `Mutex`,
// `recycled_256k_count` is atomic, and `ClientTileCache::l1_entries` is not
// resized until Step 2's `WorkerPool::execute` joins.
unsafe impl Send for SyncL1Slots {}
unsafe impl Sync for SyncL1Slots {}

impl SyncL1Slots {
    /// # Safety
    /// Caller must guarantee `l1_idx < self.len`.
    #[inline]
    pub(crate) unsafe fn entry_ptr(&self, l1_idx: u32) -> *mut L1Entry {
        debug_assert!((l1_idx as usize) < self.len);
        // SAFETY: Caller guarantees `l1_idx < self.len`.
        unsafe { self.base.add(l1_idx as usize) }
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

    #[inline]
    unsafe fn recycled_shards(&self) -> &[RecycleShard; RECYCLE_SHARDS] {
        // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
        unsafe { &*self.recycled_256k }
    }

    #[inline]
    unsafe fn recycled_count(&self) -> &AtomicUsize {
        // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
        unsafe { &*self.recycled_256k_count }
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
                bail!("TopLeft region on non-splittable slot {slot_w}x{slot_h}");
            }
            Ok((0, 0, slot_w.min(sw), slot_h.min(sh)))
        },
        CacheHitRegion::TopRight => {
            if slot_w <= sw {
                bail!("TopRight region on narrow slot {slot_w}x{slot_h}");
            }
            Ok((SUBTILE_W, 0, slot_w - sw, slot_h.min(sh)))
        },
        CacheHitRegion::BottomLeft => {
            if slot_h <= sh {
                bail!("BottomLeft region on short slot {slot_w}x{slot_h}");
            }
            Ok((0, SUBTILE_H, slot_w.min(sw), slot_h - sh))
        },
        CacheHitRegion::BottomRight => {
            if slot_w <= sw || slot_h <= sh {
                bail!("BottomRight region on slot {slot_w}x{slot_h}");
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
        nix::libc::malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", not(miri))))]
fn release_freed_heap_to_os() {}

/// Two-tier connection-wide tile cache owned by `wprsc`:
/// - **L2**: compressed S3-FIFO (`Small` 10% + `Main` 90%) in lockstep with
///   [`ServerTileCache`], bounded by `active_l2` (`<= configured_l2`).
/// - **L1**: strictly client-local raw decoded LRU pixel cache, populated
///   lazily on L2 cache hits (`0` disables L1).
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
    recycled_256k: Box<[RecycleShard; RECYCLE_SHARDS]>,
    recycled_256k_count: AtomicUsize,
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
            recycled_256k: Box::new(std::array::from_fn(|_| RecycleShard::default())),
            recycled_256k_count: AtomicUsize::new(0),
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

    /// Compressed L2 byte usage (matching `ServerTileCache::used_bytes`).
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
            .saturating_add(recycled_count.saturating_mul(TILE_PIXELS * 4));

        self.l2_slots = Vec::new();
        self.small_queue = VecDeque::new();
        self.main_queue = VecDeque::new();
        self.small_bytes = 0;
        self.main_bytes = 0;
        self.l2_used_bytes = 0;
        self.l2_occupied_count = 0;

        self.l1_entries = Vec::new();
        self.l1_free_list = Vec::new();
        self.l1_lru_head = NONE_SLOT;
        self.l1_lru_tail = NONE_SLOT;
        self.l1_used_bytes = 0;
        self.l1_occupied_count = 0;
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
        if cfg.is_enabled()
            && (!self.configured_l2.is_enabled()
                || cfg.l2_budget_bytes > self.configured_l2.l2_budget_bytes
                || cfg.max_slots > self.configured_l2.max_slots)
        {
            bail!(
                "in-band reset_tile_cache ({cfg:?}) exceeds client configured L2 cap ({:?})",
                self.configured_l2
            );
        }

        // Clear L2 entries.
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

        if !cfg.is_enabled() || self.configured_l1_bytes == 0 {
            // Release all L1 pixel buffers when cache is disabled.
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

    /// Applies header-level cache control (`reset_tile_cache`) before Step-1
    /// decoding begins.
    pub(crate) fn apply_header_ops(
        &mut self,
        reset_tile_cache: Option<TileCacheConfig>,
    ) -> Result<()> {
        if let Some(cfg) = reset_tile_cache {
            self.reset_in_band(cfg).location(loc!())?;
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
        debug_assert!(self.l1_entries[idx].occupied);
        self.l1_entries[idx].pinned_gen = self.l1_gen;
        if self.l1_lru_head != l1_idx {
            self.l1_lru_unlink(l1_idx);
            self.l1_lru_push_front(l1_idx);
        }
    }

    fn l1_evict_entry(&mut self, l1_idx: u32) {
        let idx = l1_idx as usize;
        debug_assert!(self.l1_entries[idx].occupied);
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
        let need_bytes = w as usize * h as usize * 4;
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
    pub(crate) fn trim_l1_capacity(&mut self) {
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
    }

    #[inline(never)]
    unsafe fn pop_recycled_256k(slots: &SyncL1Slots, shard_idx: usize) -> Option<Vec<Vec4u8>> {
        // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
        let count = unsafe { slots.recycled_count() };
        // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
        let shards = unsafe { slots.recycled_shards() };
        let pop_from = |idx: usize| -> Option<Vec<Vec4u8>> {
            let mut stack = shards[idx].0.lock().unwrap();
            let buf = stack.pop()?;
            count.fetch_sub(1, Ordering::Relaxed);
            Some(buf)
        };
        if let Some(buf) = pop_from(shard_idx) {
            return Some(buf);
        }
        if count.load(Ordering::Acquire) == 0 {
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
    unsafe fn push_recycled_256k(slots: &SyncL1Slots, owner_shard: usize, buf: Vec<Vec4u8>) {
        // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
        let shards = unsafe { slots.recycled_shards() };
        // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
        let count = unsafe { slots.recycled_count() };
        let mut stack = shards[owner_shard].0.lock().unwrap();
        stack.push(buf);
        count.fetch_add(1, Ordering::Release);
    }

    /// Reserves uninitialized backing storage for `rect.w * rect.h` pixels in
    /// `l1_entries[l1_idx]` for a Step-2 L2->L1 promotion and returns a tightly
    /// packed [`FrameRows`] (`stride_px = rect.w`).
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of `l1_idx < slots.len` and drop
    /// the returned [`FrameRows`] before calling [`Self::commit_l1_slot`] or
    /// [`Self::invalidate_l1_slot`].
    #[inline]
    pub(crate) unsafe fn prepare_l1_target_uninit(
        slots: &SyncL1Slots,
        worker_idx: usize,
        l1_idx: u32,
        rect: TileRect,
    ) -> FrameRows {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let n_px = tw * th;
        let shard_idx = worker_idx & (RECYCLE_SHARDS - 1);

        // SAFETY: Caller holds exclusive ownership of `l1_idx`.
        let entry = unsafe { &mut *slots.entry_ptr(l1_idx) };
        entry.occupied = false;
        entry.pixels.clear();

        if n_px == TILE_PIXELS {
            if entry.pixels.capacity() < TILE_PIXELS {
                // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
                if unsafe { slots.recycled_count() }.load(Ordering::Acquire) != 0
                    && let Some(buf) = unsafe { Self::pop_recycled_256k(slots, shard_idx) }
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
                // SAFETY: `ClientTileCache` outlives `SyncL1Slots` during Step 2.
                unsafe { Self::push_recycled_256k(slots, owner, buf) };
            }
            if entry.pixels.capacity() < n_px {
                entry.pixels.reserve_exact(n_px);
            } else if entry.pixels.capacity() > n_px.saturating_mul(2) {
                entry.pixels.shrink_to(n_px);
            }
        }
        entry.owner_shard = shard_idx as u8;
        FrameRows {
            base: entry.pixels.as_mut_ptr().cast(),
            stride_px: tw,
        }
    }

    /// Finalizes `l1_entries[l1_idx]` after every pixel in `0..rect.w * rect.h`
    /// has been initialized, returning an immutable slice of the L2-hot pixels
    /// for immediate non-temporal streaming blit into `wl_shm`.
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of `l1_idx < slots.len` and have
    /// initialized all `rect.w * rect.h` pixels in `entry.pixels`.
    #[inline]
    pub(crate) unsafe fn commit_l1_slot(
        slots: &SyncL1Slots,
        l1_idx: u32,
        rect: TileRect,
    ) -> &[Vec4u8] {
        let n_px = rect.w as usize * rect.h as usize;
        // SAFETY: Caller holds exclusive ownership of `l1_idx` and initialized
        // all `n_px` pixels.
        let entry = unsafe { &mut *slots.entry_ptr(l1_idx) };
        unsafe { entry.pixels.set_len(n_px) };
        entry.w = rect.w;
        entry.h = rect.h;
        entry.occupied = true;
        &entry.pixels
    }

    /// Releases `l1_entries[l1_idx]` after a failed L2->L1 decode so no stale
    /// pixels survive.
    ///
    /// # Safety
    /// Caller must hold exclusive ownership of `l1_idx < slots.len`.
    #[inline]
    pub(crate) unsafe fn invalidate_l1_slot(slots: &SyncL1Slots, l1_idx: u32) {
        // SAFETY: Caller holds exclusive ownership of `l1_idx`.
        let entry = unsafe { &mut *slots.entry_ptr(l1_idx) };
        entry.release_memory();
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
                bail!("cache_put slot_id {slot_id} out of range (limit {limit})");
            }
            if self.l2_slots.len() <= idx {
                self.l2_slots.resize_with(idx + 1, || L2Slot::Empty);
            }
            match &self.l2_slots[idx] {
                L2Slot::Empty => {},
                L2Slot::PendingPut(_) => {
                    self.clear_pending_puts(&installed);
                    bail!("duplicate cache_put slot_id {slot_id} in frame");
                },
                L2Slot::Occupied(_) => {
                    self.clear_pending_puts(&installed);
                    bail!("cache_put slot_id {slot_id} overwrites occupied L2 slot");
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
                    "CacheHit references empty slot {} in puts-only mode",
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

        // Pre-pass: touch & pin every already-warm L1 hit BEFORE any L2->L1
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
                    bail!("CacheHit references empty slot {}", hit_ref.slot_id);
                },
                Some(L2Slot::PendingPut(put_idx)) => {
                    let fp = frame_puts[*put_idx]
                        .as_ref()
                        .expect("PendingPut index valid");
                    let (src_x, src_y, exp_w, exp_h) =
                        resolve_hit_region(fp.rect.w, fp.rect.h, hit_ref.region)
                            .location(loc!())?;
                    if exp_w != dst_rect.w || exp_h != dst_rect.h {
                        bail!(
                            "CacheHit pending slot {} ({:?}) dimensions {exp_w}x{exp_h} != tile rect {}x{}",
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
                            "CacheHit slot {} has_alpha={} does not match frame has_alpha={has_alpha}",
                            hit_ref.slot_id,
                            entry.has_alpha
                        );
                    }
                    let (src_x, src_y, exp_w, exp_h) =
                        resolve_hit_region(entry.w, entry.h, hit_ref.region).location(loc!())?;
                    if exp_w != dst_rect.w || exp_h != dst_rect.h {
                        bail!(
                            "CacheHit slot {} ({:?}) dimensions {exp_w}x{exp_h} != tile rect {}x{}",
                            hit_ref.slot_id,
                            hit_ref.region,
                            dst_rect.w,
                            dst_rect.h
                        );
                    }
                    let (w, h, l1_idx) = (entry.w, entry.h, entry.l1_idx);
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

        let mut l1_ready_hits = Vec::new();
        let mut l1_promote_jobs = Vec::new();
        let mut direct_l2_hits = Vec::new();
        let mut deferred_same_slot_hits = Vec::new();
        let mut promoted_this_frame: HashMap<u32, u32, TileHashBuildHasher> =
            HashMap::with_hasher(TileHashBuildHasher::new());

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
                    let l1_idx = match &self.l2_slots[slot_id as usize] {
                        L2Slot::Occupied(entry) => entry.l1_idx,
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
                    } else if let Some(new_l1) = self.l1_alloc_for_promote(slot_id, slot_w, slot_h)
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

        Ok(Step2HitPlan {
            l1_ready_hits,
            l1_promote_jobs,
            direct_l2_hits,
            deferred_same_slot_hits,
        })
    }

    /// Returns disjoint references to `(SyncL1Slots, &[L2Slot])` for parallel
    /// Step-2 workers without aliasing `l1_entries` and `l2_slots`.
    #[inline]
    pub(crate) fn step2_views(&mut self) -> (SyncL1Slots, &[L2Slot]) {
        let sync_l1 = SyncL1Slots {
            base: self.l1_entries.as_mut_ptr(),
            len: self.l1_entries.len(),
            recycled_256k: &raw const *self.recycled_256k,
            recycled_256k_count: &raw const self.recycled_256k_count,
        };
        (sync_l1, &self.l2_slots)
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
                // `invalidate_l1_slot` zeroes `entry.{w, h}`, so compute the
                // reserved byte count from `job.{slot_w, slot_h}`.
                let bytes = job.slot_w as usize * job.slot_h as usize * 4;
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
        if entry.l1_idx != NONE_SLOT {
            self.l1_evict_entry(entry.l1_idx);
        }
        self.l2_used_bytes -= entry.l2_bytes;
        self.l2_occupied_count -= 1;
    }

    fn evict_l2_for_insert(&mut self, need_bytes: usize) -> bool {
        let max_slots = self.active_l2.max_slots as usize;
        let budget = self.active_l2.l2_budget_bytes as usize;
        debug_assert!(need_bytes <= budget && max_slots > 0);
        let mut evicted_any_l1 = false;
        while self.l2_occupied_count >= max_slots || self.l2_used_bytes + need_bytes > budget {
            debug_assert!(self.l2_occupied_count > 0);
            if should_evict_from_small(
                self.active_l2,
                self.small_queue.len(),
                self.small_bytes,
                self.main_queue.is_empty(),
            ) {
                let slot_id = self.small_queue.pop_front().expect("small_queue non-empty");
                let (slot_bytes, freq, has_l1) = match &self.l2_slots[slot_id as usize] {
                    L2Slot::Occupied(e) => (e.l2_bytes, e.freq, e.l1_idx != NONE_SLOT),
                    _ => unreachable!("small_queue slot not occupied"),
                };
                self.small_bytes -= slot_bytes;
                if freq > 0 {
                    if let L2Slot::Occupied(e) = &mut self.l2_slots[slot_id as usize] {
                        e.freq = 0;
                    }
                    self.main_queue.push_back(slot_id);
                    self.main_bytes += slot_bytes;
                } else {
                    evicted_any_l1 |= has_l1;
                    self.evict_l2_slot(slot_id);
                }
            } else {
                let slot_id = self.main_queue.pop_front().expect("main_queue non-empty");
                let (slot_bytes, freq, has_l1) = match &self.l2_slots[slot_id as usize] {
                    L2Slot::Occupied(e) => (e.l2_bytes, e.freq, e.l1_idx != NONE_SLOT),
                    _ => unreachable!("main_queue slot not occupied"),
                };
                if freq > 0 {
                    if let L2Slot::Occupied(e) = &mut self.l2_slots[slot_id as usize] {
                        e.freq -= 1;
                    }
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

    /// Commits Frame N's `CacheHit` frequency bumps and `CachePut` L2
    /// admissions in deterministic lockstep with [`ServerTileCache::commit_frame`]:
    /// `3a` inter-frame hits -> `3b` puts in `tile_idx` order -> `3c`
    /// intra-frame hits.
    ///
    /// Caller MUST have removed temporary [`L2Slot::PendingPut`] markers via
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
            if let Some(L2Slot::Occupied(entry)) = self.l2_slots.get_mut(hit_ref.slot_id as usize) {
                entry.freq = (entry.freq + 1).min(S3FIFO_MAX_FREQ);
            } else {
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
                bail!("cache_put slot_id {slot_id} out of range (limit {limit})");
            }
            if self.l2_slots.len() <= idx {
                self.l2_slots.resize_with(idx + 1, || L2Slot::Empty);
            }
            if !matches!(self.l2_slots[idx], L2Slot::Empty) {
                bail!("cache_put slot_id {slot_id} targets non-empty L2 slot");
            }
            evicted_any_l1 |= self.evict_l2_for_insert(l2_bytes);

            self.l2_slots[idx] = L2Slot::Occupied(L2Entry {
                w: fp.rect.w,
                h: fp.rect.h,
                has_alpha,
                freq: 0,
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
        }

        // Sub-pass 3c: intra-frame CacheHit frequency bumps in `tile_idx` order.
        for slot_id in intra_frame_hits {
            if let Some(L2Slot::Occupied(entry)) = self.l2_slots.get_mut(slot_id as usize) {
                entry.freq = (entry.freq + 1).min(S3FIFO_MAX_FREQ);
            }
        }

        if evicted_any_l1 {
            self.trim_l1_capacity();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filtering::tile_hash::TileHashResult;
    use crate::serialization::framing::AlphaChannel;
    use crate::serialization::framing::LeafPayload;
    use crate::serialization::framing::TilePayload;

    fn make_hash(id: u64) -> TileHash {
        let mut h = [0u8; 16];
        h[..8].copy_from_slice(&id.to_le_bytes());
        h[8..16].copy_from_slice(&id.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
        h
    }

    fn make_synthetic_payload(id: u64, raw_len: usize) -> TilePayload {
        let mut data = vec![0u8; raw_len];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (id as u8).wrapping_add(i as u8);
        }
        TilePayload::Leaf(LeafPayload::Jpeg {
            data,
            alpha: AlphaChannel::Omitted,
        })
    }

    /// Drives one synthetic frame through `ServerTileCache::plan_frame` ->
    /// `ServerTileCache::commit_frame` and lockstep `ClientTileCache::commit_frame_s3fifo`,
    /// asserting exact S3-FIFO state parity on every single frame.
    fn drive_synthetic_frame(
        srv: &mut ServerTileCache,
        cli: &mut ClientTileCache,
        tile_ids: &[u64],
        raw_payload_bytes: usize,
        has_alpha: bool,
    ) -> (usize, usize, Vec<CachePut>) {
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        };
        let entries: Vec<BaseScanEntry> = (0..tile_ids.len())
            .map(|i| BaseScanEntry::Strip1D { rect, slot_idx: i })
            .collect();
        let scans: Vec<TileHashResult> = tile_ids
            .iter()
            .map(|&id| TileHashResult {
                hash: make_hash(id),
                meta: RectScanMeta::UNKNOWN,
            })
            .collect();

        let plan = srv.plan_frame(&entries, None, &scans, has_alpha, CompressionMode::Lossless);
        if let Some(reset) = plan.reset_tile_cache {
            cli.apply_header_ops(Some(reset)).unwrap();
        }

        let n = plan.tile_rects.len();
        let put_results: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let hit_refs: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        let mut frame_puts: Vec<Option<FramePut>> = (0..n).map(|_| None).collect();
        let mut hits = 0usize;
        let mut puts = Vec::new();

        for (tile_idx, action) in plan.actions.iter().enumerate() {
            match *action {
                TileCacheAction::Hit(hit_ref) => {
                    hits += 1;
                    hit_refs[tile_idx].store(hit_ref.to_u24().unwrap() + 1, Ordering::Relaxed);
                },
                TileCacheAction::Put(put) => {
                    let payload = make_synthetic_payload(tile_ids[tile_idx], raw_payload_bytes);
                    let l2_bytes = payload.l2_cached_bytes();
                    put_results[tile_idx].store(pack_put_result(l2_bytes, 0), Ordering::Relaxed);
                    frame_puts[tile_idx] = Some(FramePut {
                        put,
                        rect: plan.tile_rects[tile_idx],
                        payload,
                    });
                    puts.push(put);
                },
                TileCacheAction::Uncached | TileCacheAction::Solid(_) => {},
            }
        }

        let put_count = puts.len();
        srv.commit_frame(&plan, &put_results, has_alpha, CompressionMode::Lossless);
        cli.commit_frame_s3fifo(&hit_refs, frame_puts, has_alpha)
            .unwrap();

        assert_eq!(srv.occupied_slots(), cli.occupied_slots());
        assert_eq!(srv.used_bytes(), cli.used_bytes());
        assert_eq!(srv.small_slots(), cli.small_slots());
        assert_eq!(srv.main_slots(), cli.main_slots());
        assert_eq!(srv.l2_slot_states(), cli.l2_slot_states());
        assert!(srv.used_bytes() <= srv.config().l2_budget_bytes as usize);
        (hits, put_count, puts)
    }

    #[test]
    fn test_s3fifo_scan_resistance_ghost_promotion_and_lru_comparison() {
        // Each synthetic tile costs `128 (L2_SLOT_OVERHEAD_BYTES) + 128 = 256` bytes.
        // Budget = `256 * 20 = 5120` B -> Small = 10% = 512 B (2 tiles), Main = 18 tiles.
        let raw_len = 128usize;
        let tile_cost = raw_len + crate::serialization::framing::L2_SLOT_OVERHEAD_BYTES;
        assert_eq!(tile_cost, 256);
        let capacity_tiles = 20usize;
        let cfg = TileCacheConfig::new((tile_cost * capacity_tiles) as u32, 64).unwrap();
        let mut srv = ServerTileCache::with_config(cfg);
        let mut cli = ClientTileCache::with_budgets(0, cfg);

        // 1. Ghost promotion: fill the 20-tile budget (`1..=20`) into Small, then
        //    insert 2 more tiles (`21, 22`) so `1` and `2` evict from Small into
        //    Ghost with `freq == 0`. Re-requesting `1` and `2` must hit Ghost and
        //    emit `CachePut { admit_main: true }`.
        let init_ids: Vec<u64> = (1..=20).collect();
        let (h0, p0, puts0) = drive_synthetic_frame(&mut srv, &mut cli, &init_ids, raw_len, false);
        assert_eq!(h0, 0);
        assert_eq!(p0, 20);
        assert!(puts0.iter().all(|p| !p.admit_main));
        assert_eq!(srv.small_slots(), 20);
        assert_eq!(srv.main_slots(), 0);
        assert_eq!(srv.ghost_len(), 0);

        let (h_ev, p_ev, _) = drive_synthetic_frame(&mut srv, &mut cli, &[21, 22], raw_len, false);
        assert_eq!(h_ev, 0);
        assert_eq!(p_ev, 2);
        assert_eq!(srv.ghost_len(), 2);

        let (h1, p1, puts1) = drive_synthetic_frame(&mut srv, &mut cli, &[1, 2], raw_len, false);
        assert_eq!(h1, 0);
        assert_eq!(p1, 2);
        assert!(
            puts1.iter().all(|p| p.admit_main),
            "ghost hits must admit directly into Main: {puts1:?}"
        );
        assert_eq!(srv.main_slots(), 2);

        // 2. Scan-resistance vs equivalent-capacity LRU:
        //    Warm a working set `A` of 8 tiles into `Main` (insert + hit once).
        let working_set: Vec<u64> = (100..108).collect();
        drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
        // Tiles evicted from Small during the 8-tile burst land in Ghost and
        // promote to Main on the next frame; surviving Small tiles get `freq = 1`
        // and promote to Main on Small eviction.
        drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
        let (warm_hits, _, _) =
            drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
        assert_eq!(warm_hits, working_set.len());

        // Stream 40 one-hit scan tiles (2x total cache capacity) in 5 frames of 8.
        // An equivalent 20-slot LRU evicts 100% of `working_set`.
        let mut lru: VecDeque<u64> = working_set.iter().copied().collect();
        let lru_access = |lru: &mut VecDeque<u64>, id: u64| -> bool {
            if let Some(pos) = lru.iter().position(|&x| x == id) {
                lru.remove(pos);
                lru.push_back(id);
                true
            } else {
                if lru.len() >= capacity_tiles {
                    lru.pop_front();
                }
                lru.push_back(id);
                false
            }
        };
        for chunk in 0..5u64 {
            let scan_ids: Vec<u64> = (0..8).map(|i| 1000 + chunk * 8 + i).collect();
            let (sh, _, _) = drive_synthetic_frame(&mut srv, &mut cli, &scan_ids, raw_len, false);
            assert_eq!(sh, 0);
            for &id in &scan_ids {
                assert!(!lru_access(&mut lru, id));
            }
        }
        assert!(
            srv.main_slots() >= working_set.len(),
            "hit working-set tiles must promote into Main during scan eviction"
        );

        // Return to `working_set`: S3-FIFO keeps 8/8 (100%) in Main while LRU hits 0/8!
        let (s3_ret_hits, s3_ret_puts, _) =
            drive_synthetic_frame(&mut srv, &mut cli, &working_set, raw_len, false);
        let lru_ret_hits = working_set
            .iter()
            .filter(|&&id| lru_access(&mut lru, id))
            .count();
        assert_eq!(
            s3_ret_hits,
            working_set.len(),
            "S3-FIFO must keep working set across 2x scan"
        );
        assert_eq!(s3_ret_puts, 0);
        assert_eq!(
            lru_ret_hits, 0,
            "equivalent-budget LRU must evict working set under 2x scan"
        );
    }

    #[test]
    fn test_s3fifo_widened_slot_id_over_1024_and_lazy_growth() {
        // 1. Lazy growth: default `256 MiB` L1 + `256 MiB` L2 (`max_slots = 262,144`)
        //    must not eagerly allocate full slot tables or L1 buffers.
        let mut srv_def = ServerTileCache::new();
        let mut cli_def = ClientTileCache::new();
        assert_eq!(srv_def.l2_table_len(), 0);
        assert_eq!(cli_def.l2_table_len(), 0);
        assert_eq!(cli_def.l1_capacity_bytes(), 0);

        let raw_len = 128usize;
        drive_synthetic_frame(&mut srv_def, &mut cli_def, &[1, 2, 3], raw_len, false);
        assert!(srv_def.l2_table_len() <= 8);
        assert!(cli_def.l2_table_len() <= 8);
        assert_eq!(cli_def.l1_occupied_slots(), 0);
        assert_eq!(cli_def.l1_used_bytes(), 0);
        assert_eq!(cli_def.l1_capacity_bytes(), 0);
        assert_eq!(cli_def.used_bytes(), 3 * 256);

        // 2. Widened `slot_id > 1024`: populate 1,600 live compressed slots
        //    and verify 21-bit `CacheHitRef` roundtrip and exact lockstep.
        let cfg = TileCacheConfig::new(2 * 1024 * 1024, 4096).unwrap();
        let mut srv = ServerTileCache::with_config(cfg);
        let mut cli = ClientTileCache::with_budgets(0, cfg);
        let mut max_slot_id = 0u32;
        for batch in 0..16u64 {
            let ids: Vec<u64> = (0..100).map(|i| batch * 100 + i + 1).collect();
            let (hits, puts, put_meta) =
                drive_synthetic_frame(&mut srv, &mut cli, &ids, raw_len, false);
            assert_eq!(hits, 0);
            assert_eq!(puts, 100);
            for p in put_meta {
                max_slot_id = max_slot_id.max(p.slot_id);
            }
        }
        assert!(
            max_slot_id >= 1599,
            "expected slot_id >= 1599 (> 10-bit 1023 ceiling), got {max_slot_id}"
        );
        assert_eq!(srv.occupied_slots(), 1600);
        assert_eq!(cli.occupied_slots(), 1600);

        // Hit the high-numbered slots (`1501..=1600`, all `slot_id > 1024`).
        let high_ids: Vec<u64> = (1501..=1600).collect();
        let (high_hits, high_puts, _) =
            drive_synthetic_frame(&mut srv, &mut cli, &high_ids, raw_len, false);
        assert_eq!(high_hits, 100);
        assert_eq!(high_puts, 0);
    }

    #[test]
    fn test_s3fifo_untrusted_wire_rejections() {
        let cfg = TileCacheConfig::new(64 * 1024, 256).unwrap();
        let mut cli = ClientTileCache::with_budgets(64 * 1024, cfg);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        };

        // 1. Server announcing a budget or slot limit above client's configured L2 is rejected.
        let oversized_budget = TileCacheConfig::new(128 * 1024, 256).unwrap();
        assert!(cli.apply_header_ops(Some(oversized_budget)).is_err());
        let oversized_slots = TileCacheConfig::new(64 * 1024, 512).unwrap();
        assert!(cli.apply_header_ops(Some(oversized_slots)).is_err());

        // Populate valid slot 0 (16x16, XRGB / has_alpha = false).
        let put0 = FramePut {
            put: CachePut::small(0),
            rect,
            payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
        };
        cli.commit_frame_s3fifo(&[], vec![Some(put0)], false)
            .unwrap();

        let hit_full = |slot_id: u32| {
            CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            }
            .to_u24()
            .unwrap()
                + 1
        };

        // 2. Hit on empty/evicted slot returns Err.
        let empty_hit = [AtomicU32::new(hit_full(1))];
        assert!(
            cli.prepare_step2_hits(&empty_hit, &[rect], &[], false)
                .is_err()
        );

        // 3. Hit with out-of-range slot_id returns Err.
        let oob_hit = [AtomicU32::new(hit_full(cfg.slot_id_limit() as u32 + 5))];
        assert!(
            cli.prepare_step2_hits(&oob_hit, &[rect], &[], false)
                .is_err()
        );

        // 4. Format (`has_alpha`) mismatch returns Err.
        let alpha_mismatch = [AtomicU32::new(hit_full(0))];
        assert!(
            cli.prepare_step2_hits(&alpha_mismatch, &[rect], &[], true)
                .is_err()
        );

        // 5. Dimension mismatch returns Err.
        let bad_rect = TileRect {
            x: 0,
            y: 0,
            w: 32,
            h: 16,
        };
        assert!(
            cli.prepare_step2_hits(&alpha_mismatch, &[bad_rect], &[], false)
                .is_err()
        );

        // 6. Duplicate `CachePut` slot_id in same frame returns Err and cleans pending state.
        let dup_puts = vec![
            Some(FramePut {
                put: CachePut::small(2),
                rect,
                payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
            }),
            Some(FramePut {
                put: CachePut::small(2),
                rect,
                payload: TilePayload::Leaf(LeafPayload::Solid([7, 8, 9, 0xFF])),
            }),
        ];
        assert!(cli.install_pending_puts(&dup_puts).is_err());
        assert_eq!(cli.l2_slot_state(2), None);

        // 7. `CachePut` overwriting an occupied slot returns Err.
        let overwrite_puts = vec![Some(FramePut {
            put: CachePut::small(0),
            rect,
            payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
        })];
        assert!(cli.install_pending_puts(&overwrite_puts).is_err());

        // 8. `CachePut` with out-of-range slot_id returns Err.
        let oob_puts = vec![Some(FramePut {
            put: CachePut::small(cfg.slot_id_limit() as u32),
            rect,
            payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 0xFF])),
        })];
        assert!(cli.install_pending_puts(&oob_puts).is_err());

        // 9. `commit_frame_s3fifo` targeting an occupied slot returns Err.
        let bad_commit = vec![Some(FramePut {
            put: CachePut::small(0),
            rect,
            payload: TilePayload::Leaf(LeafPayload::Solid([9, 9, 9, 0xFF])),
        })];
        assert!(cli.commit_frame_s3fifo(&[], bad_commit, false).is_err());
    }
}

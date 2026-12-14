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

//! Lockstep S3-FIFO connection-wide inter-frame tile cache metadata directory
//! (`wprsd` flat-arena [`ServerTileCache`] indexed by `hashbrown::HashTable`).
//!
//! - **Compressed L2 (lockstep S3-FIFO)**: `wprsd` mirrors `wprsc`'s `Small`
//!   (`10%`) and `Main` (`90%`) FIFOs plus a bounded `Ghost` ring
//!   (`<= max_slots` entries) without storing pixel payloads, keeping each
//!   128-bit `TileHash` once inside compact 32-byte arenas indexed by 4-byte
//!   `hashbrown::HashTable<u32>` handles.
//! - **Deterministic zero-eviction-wire lockstep**: Each frame draws `CachePut`
//!   `slot_id`s from per-frame headroom (`slot_id_limit = max_slots +
//!   max_frame_puts`), so live L2 slots are never overwritten during parallel
//!   decode. Once Phase B joins, `wprsd` and `wprsc` execute the exact same
//!   3-sub-pass S3-FIFO commit (`3a` inter-frame `CacheHit` frequency bumps ->
//!   `3b` `CachePut` evictions/admissions in `tile_idx` order using
//!   deterministic [`TilePayload::l2_cached_bytes`] -> `3c` intra-frame
//!   `CacheHit` frequency bumps). `wprsd` signals `Ghost` hits with a single
//!   header tag bit ([`CachePut::admit_main`]).

use std::collections::VecDeque;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry as TableEntry;
use tracing::instrument;

use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::tile_quadrants;
use crate::filtering::tile_hash::TileHash;
use crate::filtering::tile_hash::TileHashKey;
use crate::filtering::tile_hash::combine_quad_hashes;
use crate::serialization::framing::CacheHitRef;
use crate::serialization::framing::CacheHitRegion;
use crate::serialization::framing::CachePut;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TileCacheConfig;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;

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

const NONE_SLOT: u32 = u32::MAX;
const S3FIFO_MAX_FREQ: u8 = 3;
const PUT_RESULT_BYTES_MASK: u64 = (1u64 << 56) - 1;
const FX_MIX_K: u64 = 0x517C_C1B7_2722_0A95;

const FLAG_OCCUPIED: u8 = 1 << 0;
const FLAG_HAS_ALPHA: u8 = 1 << 1;
const SUBSAMP_SHIFT: u8 = 2;
const SUBSAMP_MASK: u8 = 0b11 << SUBSAMP_SHIFT;
const SUB_MASK_SHIFT: u8 = 4;

/// Packs `(l2_bytes, promo_mask)` into a single `u64` for lock-free Phase-B
/// worker reporting.
#[inline]
pub const fn pack_put_result(l2_bytes: usize, promo_mask: u8) -> u64 {
    ((promo_mask as u64) << 56) | ((l2_bytes as u64) & PUT_RESULT_BYTES_MASK)
}

#[inline]
const fn unpack_put_result(packed: u64) -> (usize, u8) {
    (
        (packed & PUT_RESULT_BYTES_MASK) as usize,
        (packed >> 56) as u8,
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
        TilePayload::Leaf(LeafPayload::Jpeg { .. }) => 0,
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

/// Quality class of a cached tile or sub-quadrant.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum TileQuality {
    /// Bit-exact decoded pixels (`Solid`, `Palette`, or `AosZstd`).
    Lossless,
    /// Lossy TurboJPEG decoded pixels at `(quality, subsamp)`.
    Lossy { quality: u8, subsamp: JpegSubsamp },
}

impl TileQuality {
    #[inline]
    pub const fn initial_for_mode(mode: CompressionMode) -> Self {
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

/// Quality-independent content key tracked in `wprsd`'s S3-FIFO `Ghost` ring
/// so evicted `Small` tiles re-enter `Main` even across Hybrid/Lossless shifts.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct GhostKey {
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
const fn pack_quality_bits(quality: TileQuality) -> u16 {
    match quality {
        TileQuality::Lossless => 0,
        TileQuality::Lossy { quality, subsamp } => {
            1 | ((encode_subsamp(subsamp) as u16) << 1) | ((quality as u16) << 3)
        },
    }
}

#[inline(always)]
const fn pack_hit_ref(hit: CacheHitRef) -> u32 {
    (hit.slot_id << 3) | (hit.region as u32)
}

#[inline(always)]
const fn unpack_hit_ref(packed: u32) -> CacheHitRef {
    let region = match packed & 7 {
        0 => CacheHitRegion::Full,
        1 => CacheHitRegion::TopLeft,
        2 => CacheHitRegion::TopRight,
        3 => CacheHitRegion::BottomLeft,
        _ => CacheHitRegion::BottomRight,
    };
    CacheHitRef {
        slot_id: packed >> 3,
        region,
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
    let sw = SUBTILE_W as u32;
    let sh = SUBTILE_H as u32;
    match region {
        CacheHitRegion::Full => (slot_w, slot_h),
        CacheHitRegion::TopLeft => (
            if slot_w < sw { slot_w } else { sw },
            if slot_h < sh { slot_h } else { sh },
        ),
        CacheHitRegion::TopRight => (slot_w - sw, if slot_h < sh { slot_h } else { sh }),
        CacheHitRegion::BottomLeft => (if slot_w < sw { slot_w } else { sw }, slot_h - sh),
        CacheHitRegion::BottomRight => (slot_w - sw, slot_h - sh),
    }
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
fn hash_cache_key(seed: u64, key: &CacheKey) -> u64 {
    let meta = u64::from(pack_quality_bits(key.quality))
        | (u64::from(key.has_alpha) << 11)
        | (u64::from(key.w.wrapping_sub(1) as u16) << 16)
        | (u64::from(key.h.wrapping_sub(1) as u16) << 32);
    hash_tile_meta(seed, key.hash, meta)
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
#[derive(Debug, Copy, Clone)]
struct ServerSlot {
    primary_hash: TileHash,
    bytes: u32,
    sub_base: u32,
    w_minus_1: u16,
    h_minus_1: u16,
    lossy_quality: u8,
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
        lossy_quality: 0,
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
            TileQuality::Lossless => (0u8, 0u8, PROMOTE_ALL),
            TileQuality::Lossy { quality, subsamp } => {
                (quality, encode_subsamp(subsamp), promo_mask & PROMOTE_ALL)
            },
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
    const fn region_quality(self, region: CacheHitRegion) -> TileQuality {
        if (self.lossless_mask & (1u8 << (region as u8))) != 0 {
            TileQuality::Lossless
        } else {
            TileQuality::Lossy {
                quality: self.lossy_quality,
                subsamp: decode_subsamp((self.meta_flags & SUBSAMP_MASK) >> SUBSAMP_SHIFT),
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
    let hit = unpack_hit_ref(packed);
    let slot = &slots[hit.slot_id as usize];
    if slot.has_alpha() != key.has_alpha || slot.region_quality(hit.region) != key.quality {
        return false;
    }
    let (rw, rh) = region_dims(slot.width(), slot.height(), hit.region);
    if rw != key.w || rh != key.h {
        return false;
    }
    let entry_hash = match hit.region {
        CacheHitRegion::Full => &slot.primary_hash,
        _ => &sub_hashes[slot.sub_base as usize][(hit.region as usize) - 1],
    };
    *entry_hash == key.hash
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
) {
    let slot = slots[slot_id as usize];
    let mut mask = slot.sub_mask();
    if mask == 0 {
        return;
    }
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
        }
    }
}

/// Compact 32-byte intrusive FIFO slot inside [`GhostDir`], storing each
/// [`GhostKey`] once without duplicating keys across a queue and a map.
#[derive(Debug, Copy, Clone)]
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

    fn insert(&mut self, seed: u64, key: GhostKey, cap: usize) {
        if cap == 0 {
            return;
        }
        let h = hash_ghost_key(seed, &key);
        if let Some(&idx) = self
            .table
            .find(h, |&idx| self.slots[idx as usize].matches(&key))
        {
            if self.tail != idx {
                self.unlink(idx);
                self.push_back(idx);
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
            old_idx
        } else if let Some(free_idx) = self.free.pop() {
            free_idx
        } else {
            let new_idx = self.slots.len() as u32;
            self.slots.push(GhostSlot::EMPTY);
            new_idx
        };

        self.slots[idx as usize] = GhostSlot::new(key);
        self.push_back(idx);
        let slots = &self.slots;
        self.table
            .insert_unique(h, idx, |&i| hash_ghost_key(seed, &slots[i as usize].key()));
    }

    fn remove(&mut self, seed: u64, key: &GhostKey) {
        if self.table.is_empty() {
            return;
        }
        let h = hash_ghost_key(seed, key);
        if let Ok(occ) = self
            .table
            .find_entry(h, |&idx| self.slots[idx as usize].matches(key))
        {
            let (idx, _) = occ.remove();
            self.unlink(idx);
            self.slots[idx as usize] = GhostSlot::EMPTY;
            self.free.push(idx);
        }
    }
}

/// Action chosen by [`ServerTileCache::plan_frame`] for each transmitted tile.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum TileCacheAction {
    /// Tile pixels match an already-cached (or intra-frame `Put`) slot.
    Hit(CacheHitRef),
    /// Tile must be encoded and admitted by `wprsc` into `put.slot_id`.
    Put(CachePut),
    /// Tile must be encoded without populating any cache slot (for example,
    /// when the per-frame `max_frame_puts` cap is reached).
    Uncached,
}

/// Compact per-quadrant hashes for a splittable `> 128`px tile (quadrant
/// rectangles are reconstructed on demand via `tile_quadrants`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ColdSubQuads {
    pub hashes: [TileHash; 4],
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
    pub reset_tile_cache: Option<TileCacheConfig>,
    pub planned_puts: Vec<PlannedPut>,
}

impl FrameCachePlan {
    #[inline]
    fn push_hit(&mut self, rect: TileRect, hit_ref: CacheHitRef) {
        self.tile_rects.push(rect);
        self.actions.push(TileCacheAction::Hit(hit_ref));
    }

    #[inline]
    fn push_uncached(&mut self, rect: TileRect) {
        self.tile_rects.push(rect);
        self.actions.push(TileCacheAction::Uncached);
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
    },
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
        index_slot_sub_quads(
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
    pub fn is_cold(&self) -> bool {
        self.occupied_count == 0 && self.ghost.is_empty()
    }

    #[inline]
    pub fn hash_key(&self) -> &TileHashKey {
        &self.hash_key
    }

    /// Returns the total heap bytes currently allocated by this directory's
    /// slot arenas, hash tables, FIFO queues, and ghost directory.
    pub fn metadata_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<ServerSlot>()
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
            self.free_slots = Vec::new();
            self.sub_hashes = Vec::new();
            self.free_sub_blocks = Vec::new();
            self.index = HashTable::new();
            self.frame_dedup = HashTable::new();
            self.small_queue = VecDeque::new();
            self.main_queue = VecDeque::new();
        } else {
            self.slots.clear();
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

    /// Marks the next emitted frame header to carry an in-band tile cache
    /// reset so `wprsc` clears its cache in band.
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
    fn alloc_sub_block(&mut self, block: [TileHash; 4]) -> u32 {
        if let Some(block_idx) = self.free_sub_blocks.pop() {
            self.sub_hashes[block_idx as usize] = block;
            block_idx
        } else {
            let block_idx = self.sub_hashes.len() as u32;
            self.sub_hashes.push(block);
            block_idx
        }
    }

    #[inline]
    fn remove_index_if_matches(&mut self, hash: u64, expected_packed: u32) {
        if let Ok(occ) = self.index.find_entry(hash, |&p| p == expected_packed) {
            occ.remove();
        }
    }

    fn evict_slot(&mut self, slot_id: u32, record_ghost: bool) {
        let idx = slot_id as usize;
        let slot = self.slots[idx];
        assert!(slot.is_occupied());

        let seed = self.hash_seed;
        let primary_key = slot.primary_key();
        self.remove_index_if_matches(
            hash_cache_key(seed, &primary_key),
            pack_hit_ref(CacheHitRef {
                slot_id,
                region: CacheHitRegion::Full,
            }),
        );

        let mut mask = slot.sub_mask();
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
                self.remove_index_if_matches(
                    hash_cache_key(seed, &qkey),
                    pack_hit_ref(CacheHitRef { slot_id, region }),
                );
            }
            self.free_sub_blocks.push(slot.sub_base);
        }

        if record_ghost {
            self.ghost
                .insert(seed, slot.ghost_key(), self.config.max_slots as usize);
        }
        self.used_bytes -= slot.bytes as usize;
        self.occupied_count -= 1;
        self.slots[idx] = ServerSlot::EMPTY;
        self.free_slots.push(slot_id);
    }

    /// Runs S3-FIFO evictions until there is room for one new entry of
    /// `need_bytes <= self.config.l2_budget_bytes`.
    fn evict_for_insert(&mut self, need_bytes: usize) {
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
                let slot_bytes = self.slots[slot_id as usize].bytes as usize;
                self.small_bytes -= slot_bytes;
                if self.slots[slot_id as usize].freq > 0 {
                    self.slots[slot_id as usize].freq = 0;
                    self.main_queue.push_back(slot_id);
                    self.main_bytes += slot_bytes;
                } else {
                    self.evict_slot(slot_id, true);
                }
            } else {
                let slot_id = self
                    .main_queue
                    .pop_front()
                    .expect("S3-FIFO main_queue must be non-empty.");
                let slot_bytes = self.slots[slot_id as usize].bytes as usize;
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
    fn lookup_with_quality(
        &self,
        hash: TileHash,
        w: u32,
        h: u32,
        has_alpha: bool,
        quality: TileQuality,
    ) -> Option<CacheHitRef> {
        if self.index.is_empty() {
            return None;
        }
        let key = CacheKey {
            hash,
            w,
            h,
            has_alpha,
            quality,
        };
        let h_val = hash_cache_key(self.hash_seed, &key);
        self.index
            .find(h_val, |&p| {
                packed_matches_key(&self.slots, &self.sub_hashes, p, &key)
            })
            .map(|&p| unpack_hit_ref(p))
    }

    #[inline]
    fn lookup_lossless(
        &self,
        hash: TileHash,
        w: u32,
        h: u32,
        has_alpha: bool,
    ) -> Option<CacheHitRef> {
        self.lookup_with_quality(hash, w, h, has_alpha, TileQuality::Lossless)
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
            return self.lookup_with_quality(
                hash,
                w,
                h,
                has_alpha,
                TileQuality::Lossy { quality, subsamp },
            );
        }
        None
    }

    #[inline]
    fn try_push_all_quads_lossless(
        &self,
        quads: &[TileRect; 4],
        quad_hashes: &[TileHash; 4],
        n_quads: usize,
        has_alpha: bool,
        plan: &mut FrameCachePlan,
    ) -> bool {
        let mut all_quads_lossless = [None; 4];
        let all_lossless = (0..n_quads).all(|q| {
            let qrect = quads[q];
            if let Some(qhit) = self.lookup_lossless(quad_hashes[q], qrect.w, qrect.h, has_alpha) {
                all_quads_lossless[q] = Some(qhit);
                true
            } else {
                false
            }
        });
        if all_lossless {
            for q in 0..n_quads {
                plan.push_hit(quads[q], all_quads_lossless[q].unwrap());
            }
            true
        } else {
            false
        }
    }

    /// Resolves an inter-frame miss via intra-frame dedup (`self.frame_dedup`),
    /// checks `self.ghost` for `admit_main`, and allocates a fresh headroom
    /// `slot_id` without touching any live slot or `self.index`.
    #[inline]
    fn plan_miss(
        &mut self,
        plan: &mut FrameCachePlan,
        rect: TileRect,
        hash: TileHash,
        sub_quads: Option<ColdSubQuads>,
        has_alpha: bool,
        has_ghost: bool,
        max_frame_puts: usize,
    ) {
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
        } else {
            plan.push_uncached(rect);
        }
    }

    /// Resolves inter-frame lookups, intra-frame miss deduplication, headroom
    /// `slot_id` allocation, and `Ghost` admission planning in a single
    /// deterministic raster-order pass over all dirty entries.
    ///
    /// Does not mutate `self.index`, `self.ghost`, or S3-FIFO queues; caller
    /// must invoke [`Self::commit_frame`] (or [`Self::reset_for_peer`] on
    /// disconnect) once Phase B finishes encoding and reports exact compressed
    /// `l2_bytes`.
    #[instrument(skip_all, level = "debug")]
    pub fn plan_frame(
        &mut self,
        base_entries: &[BaseScanEntry],
        dirty_slots: Option<&[AtomicBool]>,
        slot_hashes: &[TileHash],
        has_alpha: bool,
        mode: CompressionMode,
    ) -> FrameCachePlan {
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
            reset_tile_cache: None,
            planned_puts: Vec::new(),
        };
        let max_frame_puts = self.config.max_frame_puts();
        let has_ghost = !self.ghost.is_empty();

        for entry in base_entries {
            match *entry {
                BaseScanEntry::Strip1D { rect, slot_idx } => {
                    let is_dirty =
                        dirty_slots.is_none_or(|slots| slots[slot_idx].load(Ordering::Relaxed));
                    if !is_dirty {
                        continue;
                    }
                    let hash = slot_hashes[slot_idx];
                    if let Some(hit_ref) = self.lookup(hash, rect.w, rect.h, has_alpha, mode) {
                        plan.push_hit(rect, hit_ref);
                    } else {
                        self.plan_miss(
                            &mut plan,
                            rect,
                            hash,
                            None,
                            has_alpha,
                            has_ghost,
                            max_frame_puts,
                        );
                    }
                },
                BaseScanEntry::Tile2D {
                    rect,
                    quad_slots,
                    n_quads,
                } => {
                    let mut dirty = [false; 4];
                    let mut dirty_count = 0usize;
                    for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                        let is_dirty =
                            dirty_slots.is_none_or(|slots| slots[slot].load(Ordering::Relaxed));
                        dirty[q] = is_dirty;
                        if is_dirty {
                            dirty_count += 1;
                        }
                    }
                    if dirty_count == 0 {
                        continue;
                    }
                    if dirty_count == n_quads {
                        if n_quads == 1 {
                            let hash = slot_hashes[quad_slots[0]];
                            if let Some(hit_ref) =
                                self.lookup(hash, rect.w, rect.h, has_alpha, mode)
                            {
                                plan.push_hit(rect, hit_ref);
                            } else {
                                self.plan_miss(
                                    &mut plan,
                                    rect,
                                    hash,
                                    None,
                                    has_alpha,
                                    has_ghost,
                                    max_frame_puts,
                                );
                            }
                            continue;
                        }

                        let (quads, _) = tile_quadrants(rect);
                        let mut quad_hashes = [[0u8; 16]; 4];
                        for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                            quad_hashes[q] = slot_hashes[slot];
                        }
                        let parent_hash = combine_quad_hashes(
                            &self.hash_key,
                            rect.w,
                            rect.h,
                            &quad_hashes[..n_quads],
                        );
                        if let Some(hit_ref) =
                            self.lookup_lossless(parent_hash, rect.w, rect.h, has_alpha)
                        {
                            plan.push_hit(rect, hit_ref);
                            continue;
                        }
                        if let CompressionMode::Hybrid { quality, subsamp } = mode
                            && let Some(lossy_hit) = self.lookup_with_quality(
                                parent_hash,
                                rect.w,
                                rect.h,
                                has_alpha,
                                TileQuality::Lossy { quality, subsamp },
                            )
                        {
                            if !self.try_push_all_quads_lossless(
                                &quads,
                                &quad_hashes,
                                n_quads,
                                has_alpha,
                                &mut plan,
                            ) {
                                plan.push_hit(rect, lossy_hit);
                            }
                            continue;
                        }

                        let mut quad_hits = [None; 4];
                        let mut any_quad_hit = false;
                        for q in 0..n_quads {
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
                                if let Some(hit_ref) = quad_hits[q] {
                                    plan.push_hit(quads[q], hit_ref);
                                } else {
                                    self.plan_miss(
                                        &mut plan,
                                        quads[q],
                                        quad_hashes[q],
                                        None,
                                        has_alpha,
                                        has_ghost,
                                        max_frame_puts,
                                    );
                                }
                            }
                        } else {
                            self.plan_miss(
                                &mut plan,
                                rect,
                                parent_hash,
                                Some(ColdSubQuads {
                                    hashes: quad_hashes,
                                    n_quads: n_quads as u8,
                                }),
                                has_alpha,
                                has_ghost,
                                max_frame_puts,
                            );
                        }
                    } else {
                        let (quads, _) = tile_quadrants(rect);
                        for q in 0..n_quads {
                            if !dirty[q] {
                                continue;
                            }
                            let qrect = quads[q];
                            let qhash = slot_hashes[quad_slots[q]];
                            if let Some(hit_ref) =
                                self.lookup(qhash, qrect.w, qrect.h, has_alpha, mode)
                            {
                                plan.push_hit(qrect, hit_ref);
                            } else {
                                self.plan_miss(
                                    &mut plan,
                                    qrect,
                                    qhash,
                                    None,
                                    has_alpha,
                                    has_ghost,
                                    max_frame_puts,
                                );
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
            );
        }
        if l2_bytes == 0 || l2_bytes > self.config.l2_budget_bytes as usize {
            self.free_slots.push(put.slot_id);
            return;
        }

        self.evict_for_insert(l2_bytes);

        let slot_id = put.slot_id;
        let (quad_block, sub_mask) = build_sub_quad_block(rect, sub_quads);
        let sub_base = if sub_mask != 0 {
            self.alloc_sub_block(quad_block)
        } else {
            NONE_SLOT
        };

        let idx = slot_id as usize;
        assert!(!self.slots[idx].is_occupied());
        let slot = ServerSlot::new(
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
        let primary_key = slot.primary_key();
        self.slots[idx] = slot;
        self.used_bytes += l2_bytes;
        self.occupied_count += 1;
        if put.admit_main {
            self.main_queue.push_back(slot_id);
            self.main_bytes += l2_bytes;
        } else {
            self.small_queue.push_back(slot_id);
            self.small_bytes += l2_bytes;
        }

        index_slot_sub_quads(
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
        match self.index.entry(
            ph,
            |&p| packed_matches_key(slots, sub_hashes, p, &primary_key),
            |&p| hash_packed_entry(seed, slots, sub_hashes, p),
        ) {
            TableEntry::Occupied(mut occ) => {
                *occ.get_mut() = primary_packed;
            },
            TableEntry::Vacant(vac) => {
                vac.insert(primary_packed);
            },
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
        let initial_quality = TileQuality::initial_for_mode(mode);
        let mut intra_frame_hits = Vec::new();

        // Sub-pass 3a: inter-frame CacheHit frequency bumps.
        for &action in &plan.actions {
            if let TileCacheAction::Hit(hit_ref) = action {
                let idx = hit_ref.slot_id as usize;
                if let Some(slot) = self.slots.get_mut(idx)
                    && slot.is_occupied()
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
                && slot.is_occupied()
            {
                slot.freq = (slot.freq + 1).min(S3FIFO_MAX_FREQ);
            }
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
        let allocated_slots = dedup.next_slot_id as usize;
        assert_eq!(self.occupied_count, 0);
        assert_eq!(self.used_bytes, 0);
        assert!(self.index.is_empty());
        let initial_quality = TileQuality::initial_for_mode(mode);
        let budget = self.config.l2_budget_bytes as usize;
        let max_slots = self.config.max_slots as usize;

        // Fast path: when Lossless (zero Hybrid promotions) and every Put fits
        // within `(budget, max_slots)` with zero evictions, `dedup` already
        // populated `slots`, `sub_hashes`, and `index`.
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
            self.slots = dedup.slots;
            self.sub_hashes = dedup.sub_hashes;
            self.index = dedup.index;
            for &outcome in outcomes {
                match outcome {
                    ColdTileOutcome::None => {},
                    ColdTileOutcome::Hit(slot_id) => {
                        intra_frame_hits.push(slot_id);
                    },
                    ColdTileOutcome::Put { put, l2_bytes, .. } => {
                        let slot_id = put.slot_id;
                        self.slots[slot_id as usize].bytes = l2_bytes as u32;
                        self.used_bytes += l2_bytes;
                        self.occupied_count += 1;
                        self.small_queue.push_back(slot_id);
                        self.small_bytes += l2_bytes;
                    },
                }
            }
        } else {
            let mut slots = dedup.slots;
            slots.clear();
            slots.resize(allocated_slots, ServerSlot::EMPTY);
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
                && slot.is_occupied()
            {
                slot.freq = (slot.freq + 1).min(S3FIFO_MAX_FREQ);
            }
        }
    }
}

#[cfg(test)]
#[path = "tile_cache_tests.rs"]
mod tests;

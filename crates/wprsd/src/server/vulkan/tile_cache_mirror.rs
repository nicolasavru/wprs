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

//! Compact `320 KiB` open-addressed VRAM `ServerTileCache` mirror and bounded
//! host-side quad pixel hydrate cache (`68.6.A`).
//!
//! Mirrors occupied `128x128` (and edge-clipped) quadrants inside a fixed
//! `16,384`-slot (`320 KiB`) linear-probing hash table uploaded to Vulkan
//! device-local memory via `<= 1 KiB` delta updates per frame. Backward-shift
//! deletion prevents tombstone accumulation so `diff_and_scan.comp` terminates
//! probes in at most 8 slots (`1-2` GPU L2 cache lines).

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::mem;

use bytemuck::Pod;
use bytemuck::Zeroable;
use static_assertions::const_assert_eq;

use crate::server::vulkan::abi::QUAD_H;
use crate::server::vulkan::abi::QUAD_W;
use crate::server::vulkan::gpu_hash::GpuTileHash;
use crate::server::vulkan::gpu_hash::GpuTileHashKey;

/// Number of open-addressed slots in the VRAM tile-cache mirror (`16,384 * 20 B = 320 KiB`).
pub const VRAM_CACHE_SLOTS: usize = 16_384;
/// Bitmask for fast power-of-two bucket indexing (`VRAM_CACHE_SLOTS - 1`).
pub const VRAM_CACHE_SLOT_MASK: u32 = (VRAM_CACHE_SLOTS as u32) - 1;
/// Maximum linear-probe distance matching `diff_and_scan.comp`.
pub const VRAM_CACHE_MAX_PROBE: usize = 8;
/// Byte size of one [`VramCacheSlot`].
pub const VRAM_CACHE_SLOT_BYTES: usize = 20;
/// Total VRAM buffer size (`327,680` bytes = `320 KiB`).
pub const VRAM_CACHE_BUFFER_BYTES: usize = VRAM_CACHE_SLOTS * VRAM_CACHE_SLOT_BYTES;
/// Maximum slot deltas uploaded per Vulkan submission (`40 * 20 B = 800 B <= 1 KiB`).
pub const MAX_VRAM_CACHE_DELTAS_PER_FRAME: usize = 40;
/// Load-factor cap (`75%` of `16,384`) keeping linear-probe chains short.
pub const VRAM_CACHE_MAX_OCCUPIED: usize = 12_288;

/// Quality rank for lossy-encoded cached quadrants (cannot satisfy lossless frames).
pub const CACHE_QUALITY_LOSSY: u8 = 0;
/// Quality rank for lossless-encoded cached quadrants (satisfies both lossy and lossless).
pub const CACHE_QUALITY_LOSSLESS: u8 = 1;

const SLOT_OCCUPIED_BIT: u32 = 1u32 << 0;
const SLOT_ALPHA_BIT: u32 = 1u32 << 1;
const SLOT_QUALITY_SHIFT: u32 = 2;
const SLOT_QUALITY_MASK: u32 = 0x3;
const SLOT_QW_SHIFT: u32 = 4;
const SLOT_QH_SHIFT: u32 = 13;
const SLOT_DIM_MASK: u32 = 0x1FF;

/// Single 20-byte slot in the GPU open-addressed `vram_cache_slots[]` SSBO.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct VramCacheSlot {
    pub hash0: u32,
    pub hash1: u32,
    pub hash2: u32,
    pub hash3: u32,
    pub meta: u32,
}

const_assert_eq!(mem::size_of::<VramCacheSlot>(), VRAM_CACHE_SLOT_BYTES);

impl VramCacheSlot {
    /// Packs slot metadata into the bit layout read by `diff_and_scan.comp`.
    #[inline]
    pub const fn pack_meta(has_alpha: bool, quality_rank: u8, quad_w: u32, quad_h: u32) -> u32 {
        let alpha = if has_alpha { SLOT_ALPHA_BIT } else { 0 };
        let quality = ((quality_rank as u32) & SLOT_QUALITY_MASK) << SLOT_QUALITY_SHIFT;
        let qw = (quad_w & SLOT_DIM_MASK) << SLOT_QW_SHIFT;
        let qh = (quad_h & SLOT_DIM_MASK) << SLOT_QH_SHIFT;
        SLOT_OCCUPIED_BIT | alpha | quality | qw | qh
    }

    /// Constructs an occupied slot for `(hash, has_alpha, quality_rank, quad_w, quad_h)`.
    #[inline]
    pub const fn new(
        hash: GpuTileHash,
        has_alpha: bool,
        quality_rank: u8,
        quad_w: u32,
        quad_h: u32,
    ) -> Self {
        let w = hash.words();
        Self {
            hash0: w[0],
            hash1: w[1],
            hash2: w[2],
            hash3: w[3],
            meta: Self::pack_meta(has_alpha, quality_rank, quad_w, quad_h),
        }
    }

    /// Returns whether this slot holds a live entry (`meta & 1 != 0`).
    #[inline]
    pub const fn is_occupied(self) -> bool {
        (self.meta & SLOT_OCCUPIED_BIT) != 0
    }

    /// Returns the stored 128-bit GPU hash.
    #[inline]
    pub const fn hash(self) -> GpuTileHash {
        GpuTileHash([self.hash0, self.hash1, self.hash2, self.hash3])
    }

    /// Returns whether this entry was hashed with alpha (`Argb8888`).
    #[inline]
    pub const fn has_alpha(self) -> bool {
        (self.meta & SLOT_ALPHA_BIT) != 0
    }

    /// Returns the cached quality rank (`0 = Lossy`, `1 = Lossless`).
    #[inline]
    pub const fn quality_rank(self) -> u8 {
        ((self.meta >> SLOT_QUALITY_SHIFT) & SLOT_QUALITY_MASK) as u8
    }

    /// Returns the quadrant width (`1..=128`).
    #[inline]
    pub const fn quad_w(self) -> u32 {
        (self.meta >> SLOT_QW_SHIFT) & SLOT_DIM_MASK
    }

    /// Returns the quadrant height (`1..=128`).
    #[inline]
    pub const fn quad_h(self) -> u32 {
        (self.meta >> SLOT_QH_SHIFT) & SLOT_DIM_MASK
    }

    /// Returns whether `(hash, has_alpha, quad_w, quad_h)` matches this slot.
    #[inline]
    pub const fn matches_key(
        self,
        hash: GpuTileHash,
        has_alpha: bool,
        quad_w: u32,
        quad_h: u32,
    ) -> bool {
        let w = hash.words();
        self.is_occupied()
            && self.hash0 == w[0]
            && self.hash1 == w[1]
            && self.hash2 == w[2]
            && self.hash3 == w[3]
            && self.has_alpha() == has_alpha
            && self.quad_w() == quad_w
            && self.quad_h() == quad_h
    }
}

/// Single slot update transmitted to the Vulkan worker (`vkCmdUpdateBuffer`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct VramCacheDelta {
    pub slot_idx: u32,
    pub slot: VramCacheSlot,
}

/// Canonical lookup key for a mirrored `128x128` (or edge-clipped) quadrant.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct MirrorQuadKey {
    pub hash: GpuTileHash,
    pub has_alpha: bool,
    pub quad_w: u16,
    pub quad_h: u16,
}

impl MirrorQuadKey {
    #[inline]
    pub fn new(hash: GpuTileHash, has_alpha: bool, quad_w: u32, quad_h: u32) -> Self {
        assert!(
            (1..=QUAD_W).contains(&quad_w) && (1..=QUAD_H).contains(&quad_h),
            "mirror quadrant dimensions {quad_w}x{quad_h} must be within 1..=128"
        );
        Self {
            hash,
            has_alpha,
            quad_w: quad_w as u16,
            quad_h: quad_h as u16,
        }
    }
}

/// Host-side shadow of the `320 KiB` open-addressed GPU tile-cache mirror.
///
/// Tracks slot occupancy, LRU recency, backward-shift deletion, and deduplicated
/// `<= 1 KiB` delta upload batches.
#[derive(Debug)]
pub struct VramTileCacheMirror {
    key: GpuTileHashKey,
    enabled: bool,
    slots: Box<[VramCacheSlot; VRAM_CACHE_SLOTS]>,
    last_used: Box<[u64; VRAM_CACHE_SLOTS]>,
    clock: u64,
    occupied: usize,
    max_occupied: usize,
    dirty_order: VecDeque<u32>,
    dirty_set: HashSet<u32>,
}

impl VramTileCacheMirror {
    /// Creates an empty VRAM mirror with a fresh OS CSPRNG key.
    pub fn new(enabled: bool) -> Self {
        Self::with_key_and_capacity(GpuTileHashKey::random(), enabled, VRAM_CACHE_MAX_OCCUPIED)
    }

    /// Creates an empty VRAM mirror with an explicit key and max occupancy
    /// (for deterministic unit/Miri tests).
    pub fn with_key_and_capacity(key: GpuTileHashKey, enabled: bool, max_occupied: usize) -> Self {
        assert!(
            max_occupied > 0 && max_occupied <= VRAM_CACHE_MAX_OCCUPIED,
            "max_occupied {max_occupied} must be in 1..={VRAM_CACHE_MAX_OCCUPIED}"
        );
        Self {
            key,
            enabled,
            slots: vec![VramCacheSlot::zeroed(); VRAM_CACHE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("exact VRAM_CACHE_SLOTS length"),
            last_used: vec![0u64; VRAM_CACHE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("exact VRAM_CACHE_SLOTS length"),
            clock: 0,
            occupied: 0,
            max_occupied,
            dirty_order: VecDeque::new(),
            dirty_set: HashSet::new(),
        }
    }

    #[inline]
    pub const fn key(&self) -> GpuTileHashKey {
        self.key
    }

    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub const fn occupied(&self) -> usize {
        self.occupied
    }

    #[inline]
    pub fn pending_delta_count(&self) -> usize {
        self.dirty_order.len()
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self
            .clock
            .checked_add(1)
            .expect("VramTileCacheMirror LRU clock overflowed u64");
        self.clock
    }

    fn mark_dirty(&mut self, slot_idx: usize) {
        let idx_u32 = slot_idx as u32;
        if self.dirty_set.insert(idx_u32) {
            self.dirty_order.push_back(idx_u32);
        }
    }

    /// Probes the mirror using the exact same 8-slot linear-probe algorithm as
    /// `diff_and_scan.comp`.
    pub fn probe(
        &self,
        hash: GpuTileHash,
        has_alpha: bool,
        required_quality: u8,
        quad_w: u32,
        quad_h: u32,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        let bucket = (hash.words()[0] & VRAM_CACHE_SLOT_MASK) as usize;
        for probe in 0..VRAM_CACHE_MAX_PROBE {
            let idx = (bucket + probe) & (VRAM_CACHE_SLOTS - 1);
            let slot = self.slots[idx];
            if !slot.is_occupied() {
                break;
            }
            if slot.matches_key(hash, has_alpha, quad_w, quad_h)
                && slot.quality_rank() >= required_quality
            {
                return true;
            }
        }
        false
    }

    /// Inserts or upgrades `(key, quality_rank)` in the open-addressed table.
    ///
    /// Returns any evicted entry's [`MirrorQuadKey`] if capacity or probe-window
    /// saturation forced an eviction.
    pub fn insert(&mut self, key: MirrorQuadKey, quality_rank: u8) -> Option<MirrorQuadKey> {
        if !self.enabled {
            return None;
        }
        let qw = u32::from(key.quad_w);
        let qh = u32::from(key.quad_h);
        let tick = self.next_tick();
        let bucket = (key.hash.words()[0] & VRAM_CACHE_SLOT_MASK) as usize;

        let mut free_idx: Option<usize> = None;
        let mut window_lru_idx = bucket;
        let mut window_lru_tick = u64::MAX;

        for probe in 0..VRAM_CACHE_MAX_PROBE {
            let idx = (bucket + probe) & (VRAM_CACHE_SLOTS - 1);
            let slot = self.slots[idx];
            if !slot.is_occupied() {
                free_idx = Some(idx);
                break;
            }
            if slot.matches_key(key.hash, key.has_alpha, qw, qh) {
                self.last_used[idx] = tick;
                let upgraded = slot.quality_rank().max(quality_rank);
                if upgraded != slot.quality_rank() {
                    self.slots[idx] = VramCacheSlot::new(key.hash, key.has_alpha, upgraded, qw, qh);
                    self.mark_dirty(idx);
                }
                return None;
            }
            if self.last_used[idx] < window_lru_tick {
                window_lru_tick = self.last_used[idx];
                window_lru_idx = idx;
            }
        }

        let mut evicted_key: Option<MirrorQuadKey> = None;
        let target_idx = if let Some(idx) = free_idx {
            if self.occupied >= self.max_occupied {
                if let Some(lru_idx) = self.find_global_lru_slot() {
                    evicted_key = self.delete_at_slot(lru_idx);
                }
                // Re-probe because backward-shift deletion may have opened an
                // earlier slot in our probe window.
                self.find_first_free_in_window(bucket).unwrap_or(idx)
            } else {
                idx
            }
        } else {
            // All 8 probe slots are occupied: backward-shift delete the oldest
            // slot in this probe window so the linear-probe invariant stays intact.
            evicted_key = self.delete_at_slot(window_lru_idx);
            self.find_first_free_in_window(bucket)
                .expect("deleting within the 8-slot probe window guarantees a free slot")
        };

        self.slots[target_idx] = VramCacheSlot::new(key.hash, key.has_alpha, quality_rank, qw, qh);
        self.last_used[target_idx] = tick;
        self.occupied += 1;
        self.mark_dirty(target_idx);
        evicted_key
    }

    /// Removes `key` from the table using cyclic backward-shift deletion so no
    /// probe chain is ever broken and no tombstones accumulate.
    pub fn remove(&mut self, key: MirrorQuadKey) -> bool {
        let qw = u32::from(key.quad_w);
        let qh = u32::from(key.quad_h);
        let bucket = (key.hash.words()[0] & VRAM_CACHE_SLOT_MASK) as usize;
        for probe in 0..VRAM_CACHE_MAX_PROBE {
            let idx = (bucket + probe) & (VRAM_CACHE_SLOTS - 1);
            let slot = self.slots[idx];
            if !slot.is_occupied() {
                return false;
            }
            if slot.matches_key(key.hash, key.has_alpha, qw, qh) {
                let _ = self.delete_at_slot(idx);
                return true;
            }
        }
        false
    }

    /// Clears all slots, rotates the CSPRNG hash key (guaranteed distinct), and
    /// sets the enabled state.
    pub fn reset_and_rotate_key(&mut self, enabled: bool) -> GpuTileHashKey {
        let new_key = GpuTileHashKey::random_distinct(self.key);
        self.reset_with_key(new_key, enabled);
        new_key
    }

    /// Clears all slots and installs an explicit `new_key` (used by tests and
    /// [`Self::reset_and_rotate_key`]).
    pub fn reset_with_key(&mut self, new_key: GpuTileHashKey, enabled: bool) {
        self.key = new_key;
        self.enabled = enabled;
        self.slots.fill(VramCacheSlot::zeroed());
        self.last_used.fill(0);
        self.occupied = 0;
        self.dirty_order.clear();
        self.dirty_set.clear();
    }

    /// Drains up to `max_deltas` deduplicated slot updates (`<= 1 KiB` when
    /// `max_deltas <= MAX_VRAM_CACHE_DELTAS_PER_FRAME`) for `vkCmdUpdateBuffer`.
    pub fn drain_pending_deltas(&mut self, max_deltas: usize) -> Vec<VramCacheDelta> {
        let count = self.dirty_order.len().min(max_deltas);
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let Some(slot_idx) = self.dirty_order.pop_front() else {
                break;
            };
            self.dirty_set.remove(&slot_idx);
            out.push(VramCacheDelta {
                slot_idx,
                slot: self.slots[slot_idx as usize],
            });
        }
        out
    }

    fn find_first_free_in_window(&self, bucket: usize) -> Option<usize> {
        for probe in 0..VRAM_CACHE_MAX_PROBE {
            let idx = (bucket + probe) & (VRAM_CACHE_SLOTS - 1);
            if !self.slots[idx].is_occupied() {
                return Some(idx);
            }
        }
        None
    }

    fn find_global_lru_slot(&self) -> Option<usize> {
        let mut best_idx = None;
        let mut best_tick = u64::MAX;
        for idx in 0..VRAM_CACHE_SLOTS {
            if self.slots[idx].is_occupied() && self.last_used[idx] < best_tick {
                best_tick = self.last_used[idx];
                best_idx = Some(idx);
            }
        }
        best_idx
    }

    /// Backward-shift deletion at `delete_idx`, preserving linear-probe lookup
    /// invariants across wraparound at `VRAM_CACHE_SLOTS`.
    fn delete_at_slot(&mut self, delete_idx: usize) -> Option<MirrorQuadKey> {
        let removed_slot = self.slots[delete_idx];
        if !removed_slot.is_occupied() {
            return None;
        }
        let removed_key = MirrorQuadKey::new(
            removed_slot.hash(),
            removed_slot.has_alpha(),
            removed_slot.quad_w(),
            removed_slot.quad_h(),
        );
        self.occupied = self.occupied.saturating_sub(1);

        let mask = VRAM_CACHE_SLOTS - 1;
        let mut hole = delete_idx;
        let mut cursor = (hole + 1) & mask;
        while self.slots[cursor].is_occupied() {
            let ideal = (self.slots[cursor].hash0 & VRAM_CACHE_SLOT_MASK) as usize;
            // Shift `cursor` back into `hole` iff `hole` lies in the cyclic
            // interval `[ideal, cursor)`, i.e., moving it strictly reduces its
            // probe distance from `ideal`.
            let dist_cursor = cursor.wrapping_sub(ideal) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            if dist_hole < dist_cursor {
                self.slots[hole] = self.slots[cursor];
                self.last_used[hole] = self.last_used[cursor];
                self.mark_dirty(hole);
                hole = cursor;
            }
            cursor = (cursor + 1) & mask;
            if cursor == delete_idx {
                break;
            }
        }

        self.slots[hole] = VramCacheSlot::zeroed();
        self.last_used[hole] = 0;
        self.mark_dirty(hole);
        Some(removed_key)
    }
}

/// Bounded host-side LRU pixel mirror enabling `0 B` PCIe hydration of
/// `META_FLAG_CACHE_HIT` quadrants directly into `SyncedSurfaceBuffer.shadow`.
#[derive(Debug)]
pub struct HostQuadMirror {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: HashMap<MirrorQuadKey, (u64, Vec<u8>)>,
}

impl HostQuadMirror {
    /// Hard cap on host-side quad mirror RAM (`64 MiB` = ~2 full 4K desktops).
    pub const MAX_MIRROR_BYTES: usize = 64 * 1024 * 1024;

    /// Creates a host quad mirror capped at `max_bytes.min(Self::MAX_MIRROR_BYTES)`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.min(Self::MAX_MIRROR_BYTES),
            used_bytes: 0,
            clock: 0,
            entries: HashMap::new(),
        }
    }

    #[inline]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self
            .clock
            .checked_add(1)
            .expect("HostQuadMirror LRU clock overflowed u64");
        self.clock
    }

    /// Returns whether `key` is currently cached without updating recency.
    #[inline]
    pub fn contains(&self, key: &MirrorQuadKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Looks up `key`, refreshing recency and returning its tightly packed
    /// `quad_w * quad_h * 4` BGRA pixel bytes.
    pub fn get(&mut self, key: &MirrorQuadKey) -> Option<&[u8]> {
        let tick = self.next_tick();
        let (last_used, pixels) = self.entries.get_mut(key)?;
        *last_used = tick;
        Some(pixels.as_slice())
    }

    /// Inserts `pixels` for `key`, evicting LRU entries as needed to stay within
    /// `max_bytes` and returning all evicted keys so the caller can keep
    /// [`VramTileCacheMirror`] synchronized.
    pub fn insert(&mut self, key: MirrorQuadKey, pixels: Vec<u8>) -> Vec<MirrorQuadKey> {
        let expected_len = usize::from(key.quad_w) * usize::from(key.quad_h) * 4;
        assert_eq!(
            pixels.len(),
            expected_len,
            "HostQuadMirror pixel buffer length must match quad_w * quad_h * 4"
        );
        if self.max_bytes < expected_len {
            return Vec::new();
        }
        let tick = self.next_tick();
        if let Some((last_used, existing)) = self.entries.get_mut(&key) {
            *last_used = tick;
            *existing = pixels;
            return Vec::new();
        }

        let mut evicted = Vec::new();
        while self.used_bytes + expected_len > self.max_bytes {
            let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (used, _))| *used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some((_, old_pixels)) = self.entries.remove(&lru_key) {
                self.used_bytes = self.used_bytes.saturating_sub(old_pixels.len());
                evicted.push(lru_key);
            }
        }
        self.used_bytes += expected_len;
        self.entries.insert(key, (tick, pixels));
        evicted
    }

    /// Explicitly removes `key` (e.g., when evicted by [`VramTileCacheMirror`]).
    pub fn remove(&mut self, key: &MirrorQuadKey) {
        if let Some((_, old_pixels)) = self.entries.remove(key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_pixels.len());
        }
    }

    /// Clears all cached quad pixels.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Reconfigures the byte budget and clears all entries.
    pub fn reconfigure(&mut self, max_bytes: usize) {
        self.clear();
        self.max_bytes = max_bytes.min(Self::MAX_MIRROR_BYTES);
    }
}

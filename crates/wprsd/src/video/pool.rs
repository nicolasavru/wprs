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

//! Bounded concurrent AV1 encoder slot manager with both an instance-count cap
//! and an estimated RSS memory budget, LRU eviction of idle slots, and
//! anti-thrashing cooldown hysteresis.

use std::collections::HashMap;
use std::time::Duration;
use std::time::Instant;

use wprs_protocol::args::VideoModeConfig;
use wprs_protocol::serialization::wayland::WlSurfaceId;

/// Default cooldown protecting recently active AV1 encoder slots from eviction
/// when more opaque surfaces are animating than the concurrent encoder cap.
pub const DEFAULT_AV1_EVICTION_COOLDOWN: Duration = Duration::from_millis(500);

/// Fixed per-encoder context overhead (thread pools, transform tables, and
/// low-delay lookahead state: `12 MiB`).
const ENCODER_BASE_OVERHEAD_BYTES: u64 = 12 * 1024 * 1024;

/// Estimated per-pixel memory footprint for SVT-AV1 low-delay RTC internal
/// reference/reconstructed YUV420 buffers and superblock state (`16 B/px`:
/// ~17 MiB at 640x480, ~26 MiB at 720p, ~44 MiB at 1080p, ~139 MiB at 4K).
const ENCODER_BYTES_PER_PIXEL: u64 = 16;

/// Deterministic RSS estimate in bytes for one SVT-AV1 encoder instance at
/// encoded dimensions `(encoded_width, encoded_height)`.
#[inline]
pub const fn estimated_encoder_rss_bytes(encoded_width: u32, encoded_height: u32) -> u64 {
    (encoded_width as u64)
        .saturating_mul(encoded_height as u64)
        .saturating_mul(ENCODER_BYTES_PER_PIXEL)
        .saturating_add(ENCODER_BASE_OVERHEAD_BYTES)
}

/// Resource bounds and eviction hysteresis governing [`Av1EncoderPool`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Av1PoolLimits {
    pub max_encoders: usize,
    pub max_memory_bytes: u64,
    pub eviction_cooldown: Duration,
}

impl Av1PoolLimits {
    #[inline]
    pub const fn from_video_mode_config(config: &VideoModeConfig) -> Self {
        Self {
            max_encoders: config.max_concurrent_encoders,
            max_memory_bytes: config.max_encoder_memory_bytes(),
            eviction_cooldown: DEFAULT_AV1_EVICTION_COOLDOWN,
        }
    }
}

impl Default for Av1PoolLimits {
    fn default() -> Self {
        Self::from_video_mode_config(&VideoModeConfig::default())
    }
}

/// Result of attempting to acquire or reuse a bounded AV1 encoder slot for a
/// surface frame dispatch.
#[derive(Debug)]
pub enum AcquireOutcome<E> {
    /// Slot admitted (or reused) and marked in-flight. Caller dispatches the
    /// encode job with `encoder` (`Some` to reuse, `None` to construct fresh)
    /// and immediately drops/exits any `evicted` surfaces.
    Acquired {
        encoder: Option<E>,
        evicted: Vec<(WlSurfaceId, Option<E>)>,
    },
    /// Pool is at capacity (instance cap or memory budget) with no eligible
    /// idle slot past `eviction_cooldown` to evict; pool state was left
    /// unmodified and caller falls back cleanly to `speshka`.
    FallbackToSpeshka,
}

struct PoolSlot<E> {
    encoder: Option<E>,
    estimated_bytes: u64,
    last_active: Instant,
    in_flight: bool,
}

/// Bounded per-session pool of per-surface AV1 encoder instances.
///
/// Tracks both resident and currently in-flight (checked out to `wprsd-encode`)
/// slots against `max_encoders` and `max_memory_bytes` so multi-window rootless
/// sessions cannot OOM `wprsd`, while evicting only idle slots older than
/// `eviction_cooldown` in deterministic LRU order.
pub struct Av1EncoderPool<E> {
    limits: Av1PoolLimits,
    slots: HashMap<WlSurfaceId, PoolSlot<E>>,
    total_estimated_bytes: u64,
}

impl<E> Av1EncoderPool<E> {
    pub fn new(limits: Av1PoolLimits) -> Self {
        Self {
            limits,
            slots: HashMap::new(),
            total_estimated_bytes: 0,
        }
    }

    #[inline]
    pub const fn limits(&self) -> Av1PoolLimits {
        self.limits
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub const fn max_encoders(&self) -> usize {
        self.limits.max_encoders
    }

    #[inline]
    pub const fn estimated_memory_bytes(&self) -> u64 {
        self.total_estimated_bytes
    }

    #[inline]
    pub const fn max_memory_bytes(&self) -> u64 {
        self.limits.max_memory_bytes
    }

    #[inline]
    pub fn contains(&self, surface_id: WlSurfaceId) -> bool {
        self.slots.contains_key(&surface_id)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn plan_evictions(
        &self,
        surface_id: WlSurfaceId,
        needed_bytes: u64,
        now: Instant,
    ) -> Option<Vec<WlSurfaceId>> {
        if self.limits.max_encoders == 0 || needed_bytes > self.limits.max_memory_bytes {
            return None;
        }
        let (mut rem_count, mut rem_bytes) = match self.slots.get(&surface_id) {
            Some(existing) => {
                if existing.in_flight {
                    return None;
                }
                (
                    self.slots.len() - 1,
                    self.total_estimated_bytes - existing.estimated_bytes,
                )
            },
            None => (self.slots.len(), self.total_estimated_bytes),
        };

        if rem_count < self.limits.max_encoders
            && rem_bytes.saturating_add(needed_bytes) <= self.limits.max_memory_bytes
        {
            return Some(Vec::new());
        }

        let mut candidates: Vec<(Instant, WlSurfaceId, u64)> = self
            .slots
            .iter()
            .filter_map(|(&id, slot)| {
                if id == surface_id
                    || slot.in_flight
                    || now.saturating_duration_since(slot.last_active)
                        < self.limits.eviction_cooldown
                {
                    return None;
                }
                Some((slot.last_active, id, slot.estimated_bytes))
            })
            .collect();
        candidates.sort_unstable_by_key(|&(last_active, id, _)| (last_active, id.0));

        let mut to_evict = Vec::new();
        for (_, id, bytes) in candidates {
            rem_count -= 1;
            rem_bytes -= bytes;
            to_evict.push(id);
            if rem_count < self.limits.max_encoders
                && rem_bytes.saturating_add(needed_bytes) <= self.limits.max_memory_bytes
            {
                return Some(to_evict);
            }
        }

        None
    }

    /// Read-only admission probe used before snapshotting to keep overflow
    /// surfaces on incremental `speshka` when the pool has neither free space
    /// nor evictable idle slots past `eviction_cooldown`.
    pub fn can_admit(
        &self,
        surface_id: WlSurfaceId,
        estimated_bytes_hint: Option<u64>,
        now: Instant,
    ) -> bool {
        let needed = estimated_bytes_hint.unwrap_or(ENCODER_BASE_OVERHEAD_BYTES);
        self.plan_evictions(surface_id, needed, now).is_some()
    }

    /// Atomically reserves or reuses an AV1 encoder slot for `surface_id` at
    /// encoded dimensions `(encoded_width, encoded_height)`, evicting the
    /// minimum LRU prefix of eligible idle slots if needed.
    pub fn acquire_for_dispatch(
        &mut self,
        surface_id: WlSurfaceId,
        encoded_width: u32,
        encoded_height: u32,
        now: Instant,
    ) -> AcquireOutcome<E> {
        let needed_bytes = estimated_encoder_rss_bytes(encoded_width, encoded_height);
        let Some(to_evict) = self.plan_evictions(surface_id, needed_bytes, now) else {
            return AcquireOutcome::FallbackToSpeshka;
        };

        let mut evicted = Vec::with_capacity(to_evict.len());
        for evicted_id in to_evict {
            let slot = self
                .slots
                .remove(&evicted_id)
                .expect("planned eviction id must exist in pool");
            self.total_estimated_bytes -= slot.estimated_bytes;
            evicted.push((evicted_id, slot.encoder));
        }

        let encoder = if let Some(slot) = self.slots.get_mut(&surface_id) {
            assert!(
                !slot.in_flight,
                "cannot acquire already in-flight AV1 encoder slot"
            );
            self.total_estimated_bytes =
                self.total_estimated_bytes - slot.estimated_bytes + needed_bytes;
            slot.estimated_bytes = needed_bytes;
            slot.last_active = now;
            slot.in_flight = true;
            slot.encoder.take()
        } else {
            self.slots.insert(
                surface_id,
                PoolSlot {
                    encoder: None,
                    estimated_bytes: needed_bytes,
                    last_active: now,
                    in_flight: true,
                },
            );
            self.total_estimated_bytes += needed_bytes;
            None
        };

        assert!(self.slots.len() <= self.limits.max_encoders);
        assert!(self.total_estimated_bytes <= self.limits.max_memory_bytes);
        AcquireOutcome::Acquired { encoder, evicted }
    }

    /// Completes an in-flight dispatch for `surface_id`. Returns `Some(enc)` if
    /// the encoder should be dropped immediately by the caller (e.g., because
    /// `!keep_slot` or the surface slot was removed while in-flight).
    pub fn complete_dispatch(
        &mut self,
        surface_id: WlSurfaceId,
        encoder: Option<E>,
        now: Instant,
        keep_slot: bool,
    ) -> Option<E> {
        if !keep_slot {
            let _ = self.release(surface_id);
            return encoder;
        }
        let Some(slot) = self.slots.get_mut(&surface_id) else {
            return encoder;
        };
        slot.in_flight = false;
        slot.last_active = now;
        slot.encoder = encoder;
        None
    }

    /// Immediately removes `surface_id`'s slot (if present) and returns any
    /// resident encoder so the caller can drop it and reclaim heap memory.
    pub fn release(&mut self, surface_id: WlSurfaceId) -> Option<E> {
        let slot = self.slots.remove(&surface_id)?;
        self.total_estimated_bytes -= slot.estimated_bytes;
        slot.encoder
    }

    /// Removes all slots and returns every resident encoder for immediate drop.
    pub fn clear(&mut self) -> Vec<E> {
        self.total_estimated_bytes = 0;
        self.slots
            .drain()
            .filter_map(|(_, slot)| slot.encoder)
            .collect()
    }

    /// Updates pool limits and immediately evicts the oldest non-in-flight
    /// slots if current occupancy exceeds the new limits.
    pub fn reconfigure(&mut self, limits: Av1PoolLimits) -> Vec<(WlSurfaceId, Option<E>)> {
        self.limits = limits;
        if self.slots.len() <= limits.max_encoders
            && self.total_estimated_bytes <= limits.max_memory_bytes
        {
            return Vec::new();
        }
        let mut candidates: Vec<(Instant, WlSurfaceId)> = self
            .slots
            .iter()
            .filter_map(|(&id, slot)| (!slot.in_flight).then_some((slot.last_active, id)))
            .collect();
        candidates.sort_unstable_by_key(|&(last_active, id)| (last_active, id.0));

        let mut evicted = Vec::new();
        for (_, id) in candidates {
            if self.slots.len() <= limits.max_encoders
                && self.total_estimated_bytes <= limits.max_memory_bytes
            {
                break;
            }
            if let Some(slot) = self.slots.remove(&id) {
                self.total_estimated_bytes -= slot.estimated_bytes;
                evicted.push((id, slot.encoder));
            }
        }
        evicted
    }
}

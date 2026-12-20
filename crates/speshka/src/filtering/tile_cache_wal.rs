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

//! Bounded write-ahead undo log (WAL) and O(1) incremental XOR state digest for
//! [`super::tile_cache::ServerTileCache`] reconnect warm-resume.
//!
//! Each committed frame appends compact inverse operations to a pre-allocated
//! ring buffer sized above the dynamic in-flight frame window
//! (`DEFAULT_WAL_MAX_FRAMES = 16 >= MAX_BDP_IN_FLIGHT_FRAMES + 2`). Frames are
//! pruned eagerly as `Event::FrameAck` confirms client progress. On reconnect,
//! if the peer's verified `TileCacheResumeToken` (`last_applied_seq`,
//! `state_digest`) lies within the retained WAL window, `ServerTileCache`
//! replays inverse operations in reverse to restore exact bit-for-bit S3-FIFO,
//! ghost-ring, slot-arena, and `BandDict` refcount state without cold-resetting.

use std::collections::VecDeque;
use std::mem::size_of;

use crate::filtering::tile_cache::GhostKey;
use crate::filtering::tile_cache::ServerSlot;
use crate::filtering::tile_hash::TileHash;

pub(super) const WAL_NONE_INDEX: u32 = u32::MAX;
pub(super) const DEFAULT_WAL_MAX_FRAMES: usize = 16;
pub(super) const DEFAULT_WAL_MAX_OPS: usize = 65_536;
pub(super) const DEFAULT_WAL_MAX_BYTES: usize = 4 * 1024 * 1024;
const DIGEST_HISTORY_CAP: usize = 32;
const RETAIN_WAL_VEC_CAP_BYTES: usize = 64 * 1024;

#[inline(always)]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Pure per-slot SplitMix64 digest term XOR-accumulated into `state_digest`
/// identically on [`super::tile_cache::ServerTileCache`] and
/// [`super::tile_cache::ClientTileCache`].
#[inline(always)]
pub(super) const fn slot_digest_term(
    slot_id: u32,
    l2_bytes: usize,
    freq: u8,
    in_main: bool,
    dict_id: u32,
) -> u64 {
    let w0 = (slot_id as u64) | ((dict_id as u64) << 32);
    let w1 = (l2_bytes as u64) ^ ((freq as u64) << 48) ^ ((in_main as u64) << 56);
    let x = splitmix64(w0 ^ 0x9E37_79B9_7F4A_7C15);
    splitmix64(x ^ w1 ^ 0xBF58_476D_1CE4_E5B9)
}

/// Exact XOR difference `slot_digest_term(old) ^ slot_digest_term(new)` when
/// only `(freq, in_main)` transitions on an occupied slot, sharing the first
/// SplitMix64 stage over `(slot_id, dict_id)`.
#[inline(always)]
pub(super) const fn slot_digest_term_delta(
    slot_id: u32,
    l2_bytes: usize,
    dict_id: u32,
    old_freq: u8,
    old_in_main: bool,
    new_freq: u8,
    new_in_main: bool,
) -> u64 {
    let w0 = (slot_id as u64) | ((dict_id as u64) << 32);
    let base = splitmix64(w0 ^ 0x9E37_79B9_7F4A_7C15) ^ (l2_bytes as u64) ^ 0xBF58_476D_1CE4_E5B9;
    let old_t = splitmix64(base ^ ((old_freq as u64) << 48) ^ ((old_in_main as u64) << 56));
    let new_t = splitmix64(base ^ ((new_freq as u64) << 48) ^ ((new_in_main as u64) << 56));
    old_t ^ new_t
}

#[inline]
fn clear_or_drop_vec<T>(vec: &mut Vec<T>, drop_backing: bool) {
    if drop_backing || vec.capacity().saturating_mul(size_of::<T>()) > RETAIN_WAL_VEC_CAP_BYTES {
        drop(std::mem::take(vec));
    } else {
        vec.clear();
    }
}

/// Compact 16-byte inverse operation recorded during a single
/// [`super::tile_cache::ServerTileCache`] frame commit.
#[derive(Debug, Copy, Clone)]
pub(super) enum WalUndoOp {
    /// Undoes a `+1` frequency bump on `slot_id` (Sub-pass 3a or 3c).
    FreqBump { slot_id: u32 },
    /// Undoes a `Small -> Main` promotion of `slot_id` (`freq: old_freq -> 0`).
    SmallToMain { slot_id: u32, old_freq: u8 },
    /// Undoes a `Main` second-chance reinsertion (`freq -= 1`).
    MainReinsert { slot_id: u32 },
    /// Undoes an L2 slot eviction described by `WalFrame::evicted_slots[evicted_idx]`.
    EvictSlot { evicted_idx: u32 },
    /// Undoes moving an existing `GhostDir` entry `idx` from `(old_prev, old_next)` to tail.
    GhostMovedToTail {
        idx: u32,
        old_prev: u32,
        old_next: u32,
    },
    /// Undoes inserting a new `GhostDir` entry into recycled slot `idx`.
    GhostInsertedFromFree { idx: u32 },
    /// Undoes inserting a new `GhostDir` entry pushed at arena end `idx`.
    GhostInsertedPushed { idx: u32 },
    /// Undoes evicting the oldest `GhostDir` head at `idx` and reusing it for a new key.
    GhostReplacedHead { idx: u32, key_idx: u32 },
    /// Undoes removing `GhostDir` entry `idx` (restoring `WalFrame::ghost_keys[key_idx]`).
    GhostRemoved { idx: u32, key_idx: u32 },
    /// Undoes returning an oversized/zero-byte `CachePut` `slot_id` to `free_slots`.
    SkippedPut { slot_id: u32 },
    /// Undoes admitting a `CachePut` described by `WalFrame::puts[put_idx]`.
    CommitPut { put_idx: u32 },
}

static_assertions::const_assert_eq!(size_of::<WalUndoOp>(), 16);

#[derive(Debug, Copy, Clone)]
pub(super) struct CommitPutUndo {
    pub(super) slot_id: u32,
    pub(super) dict_id: u32,
    pub(super) primary_replaced: u32,
    pub(super) sub_block_idx: u32,
    pub(super) sub_prev_idx: u32,
    pub(super) sub_pushed: bool,
    pub(super) admit_main: bool,
    pub(super) inserted_sub_index_mask: u8,
}

#[derive(Debug, Copy, Clone)]
pub(super) struct EvictedSlotUndo {
    pub(super) slot_id: u32,
    pub(super) dict_id: u32,
    pub(super) sub_block_idx: u32,
    pub(super) from_main: bool,
    pub(super) removed_index_mask: u8,
    pub(super) slot: ServerSlot,
}

#[derive(Debug, Copy, Clone)]
pub(super) struct GhostKeyUndo {
    pub(super) key: GhostKey,
    pub(super) old_prev: u32,
    pub(super) old_next: u32,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum WalFrameKind {
    Delta,
    ColdFill,
}

#[derive(Debug)]
pub(super) struct WalFrame {
    pub(super) kind: WalFrameKind,
    pub(super) prev_seq: u64,
    pub(super) post_seq: u64,
    pub(super) pre_digest: u64,
    pub(super) post_digest: u64,
    pub(super) prev_slots_len: usize,
    pub(super) prev_slot_dict_ids_len: usize,
    pub(super) prev_sub_hashes_len: usize,
    pub(super) live_bytes: usize,
    pub(super) ops: Vec<WalUndoOp>,
    pub(super) puts: Vec<CommitPutUndo>,
    pub(super) evicted_slots: Vec<EvictedSlotUndo>,
    pub(super) sub_blocks: Vec<[TileHash; 4]>,
    pub(super) ghost_keys: Vec<GhostKeyUndo>,
    pub(super) planned_put_slot_ids: Vec<u32>,
}

impl WalFrame {
    fn new() -> Self {
        Self {
            kind: WalFrameKind::Delta,
            prev_seq: 0,
            post_seq: 0,
            pre_digest: 0,
            post_digest: 0,
            prev_slots_len: 0,
            prev_slot_dict_ids_len: 0,
            prev_sub_hashes_len: 0,
            live_bytes: 0,
            ops: Vec::new(),
            puts: Vec::new(),
            evicted_slots: Vec::new(),
            sub_blocks: Vec::new(),
            ghost_keys: Vec::new(),
            planned_put_slot_ids: Vec::new(),
        }
    }

    fn reset(&mut self, drop_backing: bool) {
        self.kind = WalFrameKind::Delta;
        self.prev_seq = 0;
        self.post_seq = 0;
        self.pre_digest = 0;
        self.post_digest = 0;
        self.prev_slots_len = 0;
        self.prev_slot_dict_ids_len = 0;
        self.prev_sub_hashes_len = 0;
        self.live_bytes = 0;
        clear_or_drop_vec(&mut self.ops, drop_backing);
        clear_or_drop_vec(&mut self.puts, drop_backing);
        clear_or_drop_vec(&mut self.evicted_slots, drop_backing);
        clear_or_drop_vec(&mut self.sub_blocks, drop_backing);
        clear_or_drop_vec(&mut self.ghost_keys, drop_backing);
        clear_or_drop_vec(&mut self.planned_put_slot_ids, drop_backing);
    }

    #[cfg(test)]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.ops.capacity() * size_of::<WalUndoOp>()
            + self.puts.capacity() * size_of::<CommitPutUndo>()
            + self.evicted_slots.capacity() * size_of::<EvictedSlotUndo>()
            + self.sub_blocks.capacity() * size_of::<[TileHash; 4]>()
            + self.ghost_keys.capacity() * size_of::<GhostKeyUndo>()
            + self.planned_put_slot_ids.capacity() * size_of::<u32>()
    }
}

/// Active per-frame WAL recorder borrowed during `commit_frame` so inverse ops
/// record with zero borrow conflicts against `ServerTileCache` arenas and stop
/// immediately if a pathological burst exceeds the configured cap.
pub(super) struct WalRecorder {
    frame: WalFrame,
    max_ops: usize,
    max_bytes: usize,
    overflowed: bool,
}

impl WalRecorder {
    #[inline(always)]
    fn try_reserve(&mut self, add_ops: usize, add_bytes: usize) -> bool {
        if self.overflowed {
            return false;
        }
        let next_ops = self.frame.ops.len().saturating_add(add_ops);
        let next_bytes = self.frame.live_bytes.saturating_add(add_bytes);
        if next_ops > self.max_ops || next_bytes > self.max_bytes {
            self.overflowed = true;
            return false;
        }
        self.frame.live_bytes = next_bytes;
        true
    }

    #[inline(never)]
    pub(super) fn record_freq_bump(&mut self, slot_id: u32) {
        if self.try_reserve(1, size_of::<WalUndoOp>()) {
            self.frame.ops.push(WalUndoOp::FreqBump { slot_id });
        }
    }

    #[inline(never)]
    pub(super) fn record_small_to_main(&mut self, slot_id: u32, old_freq: u8) {
        if self.try_reserve(1, size_of::<WalUndoOp>()) {
            self.frame
                .ops
                .push(WalUndoOp::SmallToMain { slot_id, old_freq });
        }
    }

    #[inline(never)]
    pub(super) fn record_main_reinsert(&mut self, slot_id: u32) {
        if self.try_reserve(1, size_of::<WalUndoOp>()) {
            self.frame.ops.push(WalUndoOp::MainReinsert { slot_id });
        }
    }

    #[inline(never)]
    pub(super) fn record_skipped_put(&mut self, slot_id: u32) {
        if self.try_reserve(1, size_of::<WalUndoOp>()) {
            self.frame.ops.push(WalUndoOp::SkippedPut { slot_id });
        }
    }

    #[inline(never)]
    pub(super) fn record_evict_slot(
        &mut self,
        slot_id: u32,
        from_main: bool,
        slot: ServerSlot,
        dict_id: u32,
        sub_block: Option<[TileHash; 4]>,
        removed_index_mask: u8,
    ) {
        let extra = size_of::<WalUndoOp>()
            + size_of::<EvictedSlotUndo>()
            + if sub_block.is_some() {
                size_of::<[TileHash; 4]>()
            } else {
                0
            };
        if !self.try_reserve(1, extra) {
            return;
        }
        let sub_block_idx = if let Some(block) = sub_block {
            let idx = self.frame.sub_blocks.len() as u32;
            self.frame.sub_blocks.push(block);
            idx
        } else {
            WAL_NONE_INDEX
        };
        let evicted_idx = self.frame.evicted_slots.len() as u32;
        self.frame.evicted_slots.push(EvictedSlotUndo {
            slot_id,
            dict_id,
            sub_block_idx,
            from_main,
            removed_index_mask,
            slot,
        });
        self.frame.ops.push(WalUndoOp::EvictSlot { evicted_idx });
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_commit_put(
        &mut self,
        slot_id: u32,
        admit_main: bool,
        dict_id: u32,
        sub_pushed: bool,
        sub_from_free: Option<(u32, [TileHash; 4])>,
        inserted_sub_index_mask: u8,
        primary_replaced: Option<u32>,
    ) {
        let extra = size_of::<WalUndoOp>()
            + size_of::<CommitPutUndo>()
            + if sub_from_free.is_some() {
                size_of::<[TileHash; 4]>()
            } else {
                0
            };
        if !self.try_reserve(1, extra) {
            return;
        }
        let (sub_block_idx, sub_prev_idx) = if let Some((block_idx, prev_block)) = sub_from_free {
            let idx = self.frame.sub_blocks.len() as u32;
            self.frame.sub_blocks.push(prev_block);
            (block_idx, idx)
        } else {
            (WAL_NONE_INDEX, WAL_NONE_INDEX)
        };
        let put_idx = self.frame.puts.len() as u32;
        self.frame.puts.push(CommitPutUndo {
            slot_id,
            dict_id,
            primary_replaced: primary_replaced.unwrap_or(WAL_NONE_INDEX),
            sub_block_idx,
            sub_prev_idx,
            sub_pushed,
            admit_main,
            inserted_sub_index_mask,
        });
        self.frame.ops.push(WalUndoOp::CommitPut { put_idx });
    }

    #[inline(never)]
    pub(super) fn record_ghost_moved_to_tail(&mut self, idx: u32, old_prev: u32, old_next: u32) {
        if self.try_reserve(1, size_of::<WalUndoOp>()) {
            self.frame.ops.push(WalUndoOp::GhostMovedToTail {
                idx,
                old_prev,
                old_next,
            });
        }
    }

    #[inline(never)]
    pub(super) fn record_ghost_inserted_from_free(&mut self, idx: u32) {
        if self.try_reserve(1, size_of::<WalUndoOp>()) {
            self.frame
                .ops
                .push(WalUndoOp::GhostInsertedFromFree { idx });
        }
    }

    #[inline(never)]
    pub(super) fn record_ghost_inserted_pushed(&mut self, idx: u32) {
        if self.try_reserve(1, size_of::<WalUndoOp>()) {
            self.frame.ops.push(WalUndoOp::GhostInsertedPushed { idx });
        }
    }

    #[inline(never)]
    pub(super) fn record_ghost_replaced_head(&mut self, idx: u32, old_key: GhostKey) {
        if self.try_reserve(1, size_of::<WalUndoOp>() + size_of::<GhostKeyUndo>()) {
            let key_idx = self.frame.ghost_keys.len() as u32;
            self.frame.ghost_keys.push(GhostKeyUndo {
                key: old_key,
                old_prev: WAL_NONE_INDEX,
                old_next: WAL_NONE_INDEX,
            });
            self.frame
                .ops
                .push(WalUndoOp::GhostReplacedHead { idx, key_idx });
        }
    }

    #[inline(never)]
    pub(super) fn record_ghost_removed(
        &mut self,
        idx: u32,
        key: GhostKey,
        old_prev: u32,
        old_next: u32,
    ) {
        if self.try_reserve(1, size_of::<WalUndoOp>() + size_of::<GhostKeyUndo>()) {
            let key_idx = self.frame.ghost_keys.len() as u32;
            self.frame.ghost_keys.push(GhostKeyUndo {
                key,
                old_prev,
                old_next,
            });
            self.frame
                .ops
                .push(WalUndoOp::GhostRemoved { idx, key_idx });
        }
    }

    #[cfg(kani)]
    pub(super) fn into_frame_for_kani(mut self, post_digest: u64) -> WalFrame {
        assert!(!self.overflowed);
        self.frame.post_digest = post_digest;
        self.frame
    }
}

/// Bounded ring of per-frame undo logs plus a compact `(cache_seq, digest)`
/// history for `Event::FrameAck` lockstep verification.
#[derive(Debug)]
pub(super) struct ServerTileCacheWal {
    max_frames: usize,
    max_ops: usize,
    max_bytes: usize,
    committed_seq: u64,
    total_ops: usize,
    total_bytes: usize,
    frames: VecDeque<WalFrame>,
    recycled: Vec<WalFrame>,
    digest_history: VecDeque<(u64, u64)>,
}

impl ServerTileCacheWal {
    pub(super) fn new() -> Self {
        Self {
            max_frames: DEFAULT_WAL_MAX_FRAMES,
            max_ops: DEFAULT_WAL_MAX_OPS,
            max_bytes: DEFAULT_WAL_MAX_BYTES,
            committed_seq: 0,
            total_ops: 0,
            total_bytes: 0,
            frames: VecDeque::new(),
            recycled: Vec::new(),
            digest_history: VecDeque::new(),
        }
    }

    #[inline]
    pub(super) fn committed_seq(&self) -> u64 {
        self.committed_seq
    }

    #[inline]
    pub(super) fn set_committed_seq(&mut self, seq: u64) {
        self.committed_seq = seq;
    }

    #[inline]
    pub(super) fn is_enabled(&self) -> bool {
        self.max_frames > 0 && self.max_ops > 0 && self.max_bytes > 0
    }

    #[cfg(any(test, kani))]
    pub(super) fn set_limits(&mut self, max_frames: usize, max_ops: usize, max_bytes: usize) {
        self.max_frames = max_frames;
        self.max_ops = max_ops;
        self.max_bytes = max_bytes;
        self.enforce_limits();
    }

    #[cfg(any(test, kani))]
    pub(super) fn frame_count(&self) -> usize {
        self.frames.len()
    }

    #[cfg(kani)]
    pub(super) fn with_kani_capacity(max_frames: usize) -> Self {
        let make_frame = || WalFrame {
            kind: WalFrameKind::Delta,
            prev_seq: 0,
            post_seq: 0,
            pre_digest: 0,
            post_digest: 0,
            prev_slots_len: 0,
            prev_slot_dict_ids_len: 0,
            prev_sub_hashes_len: 0,
            live_bytes: 0,
            ops: Vec::with_capacity(8),
            puts: Vec::with_capacity(2),
            evicted_slots: Vec::with_capacity(4),
            sub_blocks: Vec::new(),
            ghost_keys: Vec::new(),
            planned_put_slot_ids: Vec::with_capacity(2),
        };
        let mut recycled = Vec::with_capacity(4);
        recycled.push(make_frame());
        recycled.push(make_frame());
        Self {
            max_frames,
            max_ops: DEFAULT_WAL_MAX_OPS,
            max_bytes: DEFAULT_WAL_MAX_BYTES,
            committed_seq: 0,
            total_ops: 0,
            total_bytes: 0,
            frames: VecDeque::with_capacity(4),
            recycled,
            digest_history: VecDeque::with_capacity(8),
        }
    }

    #[cfg(test)]
    pub(super) fn total_live_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    pub(super) fn allocated_bytes(&self) -> usize {
        let frames_b: usize = self.frames.iter().map(WalFrame::allocated_bytes).sum();
        let rec_b: usize = self.recycled.iter().map(WalFrame::allocated_bytes).sum();
        frames_b
            + rec_b
            + self.frames.capacity() * size_of::<WalFrame>()
            + self.recycled.capacity() * size_of::<WalFrame>()
            + self.digest_history.capacity() * size_of::<(u64, u64)>()
    }

    fn recycle_frame(&mut self, mut frame: WalFrame, drop_backing: bool) {
        if drop_backing || self.recycled.len() >= self.max_frames.saturating_add(1) {
            return;
        }
        frame.reset(false);
        self.recycled.push(frame);
    }

    pub(super) fn clear_undo_frames(&mut self, drop_backing: bool) {
        while let Some(frame) = self.frames.pop_front() {
            self.recycle_frame(frame, drop_backing);
        }
        self.total_ops = 0;
        self.total_bytes = 0;
        if drop_backing {
            self.frames = VecDeque::new();
            self.recycled = Vec::new();
        }
    }

    pub(super) fn clear_all(&mut self, drop_backing: bool) {
        self.clear_undo_frames(drop_backing);
        if drop_backing {
            self.digest_history = VecDeque::new();
        } else {
            self.digest_history.clear();
        }
        self.committed_seq = 0;
    }

    fn push_digest_history(&mut self, seq: u64, digest: u64) {
        if self.digest_history.len() >= DIGEST_HISTORY_CAP {
            self.digest_history.pop_front();
        }
        self.digest_history.push_back((seq, digest));
    }

    fn enforce_limits(&mut self) {
        while !self.frames.is_empty()
            && (self.frames.len() > self.max_frames
                || self.total_ops > self.max_ops
                || self.total_bytes > self.max_bytes)
        {
            if let Some(oldest) = self.frames.pop_front() {
                self.total_ops = self.total_ops.saturating_sub(oldest.ops.len());
                self.total_bytes = self.total_bytes.saturating_sub(oldest.live_bytes);
                self.recycle_frame(oldest, false);
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin_delta_frame(
        &mut self,
        post_seq: u64,
        pre_digest: u64,
        prev_slots_len: usize,
        prev_slot_dict_ids_len: usize,
        prev_sub_hashes_len: usize,
        planned_put_slot_ids: impl ExactSizeIterator<Item = u32>,
    ) -> WalRecorder {
        let mut frame = self.recycled.pop().unwrap_or_else(WalFrame::new);
        frame.kind = WalFrameKind::Delta;
        frame.prev_seq = self.committed_seq;
        frame.post_seq = post_seq;
        frame.pre_digest = pre_digest;
        frame.prev_slots_len = prev_slots_len;
        frame.prev_slot_dict_ids_len = prev_slot_dict_ids_len;
        frame.prev_sub_hashes_len = prev_sub_hashes_len;
        frame.live_bytes = 0;
        let put_id_bytes = planned_put_slot_ids.len().saturating_mul(size_of::<u32>());
        let overflowed = !self.is_enabled() || put_id_bytes > self.max_bytes;
        if !overflowed {
            frame.planned_put_slot_ids.extend(planned_put_slot_ids);
            frame.live_bytes = put_id_bytes;
        }
        WalRecorder {
            frame,
            max_ops: self.max_ops,
            max_bytes: self.max_bytes,
            overflowed,
        }
    }

    #[cfg(kani)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin_kani_delta_frame(
        &self,
        post_seq: u64,
        pre_digest: u64,
        prev_slots_len: usize,
        prev_slot_dict_ids_len: usize,
        prev_sub_hashes_len: usize,
        planned_put_slot_ids: impl ExactSizeIterator<Item = u32>,
    ) -> WalRecorder {
        let mut frame = WalFrame {
            kind: WalFrameKind::Delta,
            prev_seq: self.committed_seq,
            post_seq,
            pre_digest,
            post_digest: 0,
            prev_slots_len,
            prev_slot_dict_ids_len,
            prev_sub_hashes_len,
            live_bytes: 0,
            ops: Vec::with_capacity(2),
            puts: Vec::with_capacity(1),
            evicted_slots: Vec::with_capacity(1),
            sub_blocks: Vec::new(),
            ghost_keys: Vec::new(),
            planned_put_slot_ids: Vec::with_capacity(1),
        };
        let put_id_bytes = planned_put_slot_ids.len().saturating_mul(size_of::<u32>());
        let overflowed = !self.is_enabled() || put_id_bytes > self.max_bytes;
        if !overflowed {
            frame.planned_put_slot_ids.extend(planned_put_slot_ids);
            frame.live_bytes = put_id_bytes;
        }
        WalRecorder {
            frame,
            max_ops: self.max_ops,
            max_bytes: self.max_bytes,
            overflowed,
        }
    }

    #[inline(never)]
    pub(super) fn finish_delta_frame(&mut self, mut recorder: WalRecorder, post_digest: u64) {
        let post_seq = recorder.frame.post_seq;
        self.committed_seq = post_seq;
        self.push_digest_history(post_seq, post_digest);
        if recorder.overflowed {
            self.recycle_frame(recorder.frame, false);
            self.clear_undo_frames(false);
            return;
        }
        recorder.frame.post_digest = post_digest;
        self.total_ops = self.total_ops.saturating_add(recorder.frame.ops.len());
        self.total_bytes = self.total_bytes.saturating_add(recorder.frame.live_bytes);
        self.frames.push_back(recorder.frame);
        self.enforce_limits();
    }

    #[inline(never)]
    pub(super) fn record_cold_fill_frame(&mut self, post_seq: u64, post_digest: u64) {
        let prev_seq = self.committed_seq;
        self.committed_seq = post_seq;
        self.push_digest_history(post_seq, post_digest);
        if !self.is_enabled() {
            self.clear_undo_frames(false);
            return;
        }
        let mut frame = self.recycled.pop().unwrap_or_else(WalFrame::new);
        frame.kind = WalFrameKind::ColdFill;
        frame.prev_seq = prev_seq;
        frame.post_seq = post_seq;
        frame.pre_digest = 0;
        frame.post_digest = post_digest;
        frame.live_bytes = 0;
        self.frames.push_back(frame);
        self.enforce_limits();
    }

    /// Records a non-reversible WAL barrier (for example, a frame carrying
    /// `BandDictOp` mutations or an in-band `reset_tile_cache`) while still
    /// keeping `digest_history` intact for in-flight `Event::FrameAck` checks.
    #[inline(never)]
    pub(super) fn record_barrier_frame(&mut self, post_seq: u64, post_digest: u64) {
        self.clear_undo_frames(false);
        self.committed_seq = post_seq;
        self.push_digest_history(post_seq, post_digest);
    }

    /// Returns the expected post-commit XOR `state_digest` for `seq` when
    /// still known in `digest_history` (or `current_digest` when
    /// `seq == committed_seq`).
    #[inline]
    pub(super) fn expected_digest_at(&self, seq: u64, current_digest: u64) -> Option<u64> {
        if seq == 0 || self.committed_seq == 0 || seq > self.committed_seq {
            return None;
        }
        if seq == self.committed_seq {
            return Some(current_digest);
        }
        self.digest_history
            .iter()
            .rev()
            .find_map(|&(s, d)| (s == seq).then_some(d))
    }

    /// Returns the expected XOR `state_digest` at `target_seq` if and only if
    /// `target_seq` is either `committed_seq` or continuously reachable by
    /// rolling back retained WAL frames (no gaps or barriers in between).
    pub(super) fn expected_resume_digest_at(
        &self,
        target_seq: u64,
        current_digest: u64,
    ) -> Option<u64> {
        if target_seq == 0 || self.committed_seq == 0 || target_seq > self.committed_seq {
            return None;
        }
        if target_seq == self.committed_seq {
            return Some(current_digest);
        }
        let mut cur_seq = self.committed_seq;
        for frame in self.frames.iter().rev() {
            if frame.post_seq != cur_seq {
                return None;
            }
            if frame.prev_seq == target_seq {
                return Some(frame.pre_digest);
            }
            cur_seq = frame.prev_seq;
        }
        None
    }

    /// Counts how many trailing WAL frames must be popped to roll back from
    /// `committed_seq` to `target_seq` (supporting `target_seq == 0` when a
    /// `ColdFill` entry spans back to `0`).
    pub(super) fn frames_to_rollback_to(&self, target_seq: u64) -> Option<usize> {
        if target_seq > self.committed_seq {
            return None;
        }
        if target_seq == self.committed_seq {
            return Some(0);
        }
        let mut cur_seq = self.committed_seq;
        for (idx, frame) in self.frames.iter().rev().enumerate() {
            if frame.post_seq != cur_seq {
                return None;
            }
            if frame.prev_seq == target_seq {
                return Some(idx + 1);
            }
            cur_seq = frame.prev_seq;
        }
        None
    }

    pub(super) fn pop_latest_for_rollback(&mut self) -> Option<WalFrame> {
        let frame = self.frames.pop_back()?;
        self.total_ops = self.total_ops.saturating_sub(frame.ops.len());
        self.total_bytes = self.total_bytes.saturating_sub(frame.live_bytes);
        while self
            .digest_history
            .back()
            .is_some_and(|&(s, _)| s > frame.prev_seq)
        {
            self.digest_history.pop_back();
        }
        Some(frame)
    }

    pub(super) fn return_rolled_back_frame(&mut self, frame: WalFrame) {
        self.recycle_frame(frame, false);
    }

    /// Prunes retained WAL frames and digest entries strictly superseded by a
    /// client-confirmed `acked_seq` (keeping any frame whose `prev_seq >=
    /// acked_seq` so rollback back to `acked_seq` remains possible).
    pub(super) fn prune_through(&mut self, acked_seq: u64) {
        while self
            .frames
            .front()
            .is_some_and(|frame| frame.post_seq <= acked_seq)
        {
            if let Some(oldest) = self.frames.pop_front() {
                self.total_ops = self.total_ops.saturating_sub(oldest.ops.len());
                self.total_bytes = self.total_bytes.saturating_sub(oldest.live_bytes);
                self.recycle_frame(oldest, false);
            }
        }
        while self
            .digest_history
            .front()
            .is_some_and(|&(s, _)| s <= acked_seq)
        {
            self.digest_history.pop_front();
        }
    }
}

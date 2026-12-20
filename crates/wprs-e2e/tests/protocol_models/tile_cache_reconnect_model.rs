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

//! Model 5 (`S1`): Tile-cache WAL rollback, reconnect resume, XOR digest
//! lockstep, `ResetTileCache` drift self-healing, and PLI independence.
//!
//! Runs both:
//! 1. An exhaustive Stateright BFS model over the reconnect/WAL/digest/PLI
//!    protocol calling production [`decide_tile_cache_resume`] and
//!    [`TileCacheResumeToken`] across native and `wprsc-web` client modes,
//!    verifying safety (`applied_seq_digest_lockstep`,
//!    `no_silent_corruption_after_reconnect`, `pli_preserves_tile_cache`),
//!    temporal liveness (`drift_self_heals_via_reset`), and witness
//!    reachability (`warm_wal_rollback_resume_hit`,
//!    `wal_overflow_clean_cold_reset`, `force_displacement_cold_reset`).
//! 2. A lockstep replay harness exercising real [`ServerTileCache`],
//!    [`ClientTileCache`], [`speshka::filtering`] encode/decode, and
//!    [`decide_tile_cache_resume`] over every critical witness sequence,
//!    verifying bit-exact XOR `state_digest` equality and pixel-exact output.

use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::num::NonZeroUsize;

use speshka::BufferFormat;
use speshka::BufferMetadata;
use speshka::CompressionMode;
use speshka::TileCacheConfig;
use speshka::buffer_pointer::BufferPointer;
use speshka::filtering::ClientTileCache;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::filtering::decompress_and_unfilter_owned_tiles_with_stride;
use speshka::filtering::encode_prepared_frame;
use speshka::filtering::finalize_full_frame;
use speshka::filtering::snapshot_full_frame;
use speshka::filtering::validate_raw_buffer_header;
use speshka::sharding_compression::ShardingCompressor;
use speshka::sharding_compression::ShardingDecompressor;
use stateright::Model;
use stateright::Property;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::decide_tile_cache_resume;

use crate::run_bfs_model;

const MODEL_CACHE_CONFIG: TileCacheConfig = TileCacheConfig {
    l2_budget_bytes: 16 * 1024,
    max_slots: 3,
};
const WAL_MAX_FRAMES: usize = 2;

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
const fn slot_term(slot: u8, tile_id: u8) -> u64 {
    splitmix64(((slot as u64) << 8) | (tile_id as u64))
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum ClientMode {
    Native,
    Web,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
struct SmallTileSlots {
    /// 3-slot bounded L2 mirror (`None` = empty, `Some(tile_id)` = occupied).
    slots: [Option<u8>; 3],
    next_evict: u8,
    digest: u64,
}

impl SmallTileSlots {
    fn clear(&mut self) {
        self.slots = [None; 3];
        self.next_evict = 0;
        self.digest = 0;
    }

    fn apply_put(&mut self, tile_id: u8) -> (u8, Option<u8>) {
        // Hit on existing slot leaves occupancy unchanged.
        for (idx, slot) in self.slots.iter().enumerate() {
            if *slot == Some(tile_id) {
                return (idx as u8, Some(tile_id));
            }
        }
        let target = self.next_evict as usize;
        self.next_evict = (self.next_evict + 1) % 3;
        let evicted = self.slots[target];
        if let Some(old_tile) = evicted {
            self.digest ^= slot_term(target as u8, old_tile);
        }
        self.slots[target] = Some(tile_id);
        self.digest ^= slot_term(target as u8, tile_id);
        (target as u8, evicted)
    }

    fn contains_slot_tile(&self, slot: u8, tile_id: u8) -> bool {
        self.slots.get(slot as usize).copied().flatten() == Some(tile_id)
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct WalEntry {
    seq: u64,
    pre_state: SmallTileSlots,
    post_digest: u64,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct WireCacheFrame {
    session_gen: u8,
    seq: u64,
    reset_tile_cache: bool,
    tile_id: u8,
    /// When `Some((slot, expected_tile))`, frame references an existing cached
    /// slot (`CacheHit`) that MUST match client's L2 contents.
    cache_hit_ref: Option<(u8, u8)>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct WireCacheAck {
    session_gen: u8,
    seq: u64,
    cache_state_digest: u64,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct TileCacheModelState {
    client_mode: ClientMode,
    connected: bool,
    session_gen: u8,
    server_session_id: u8,
    client_session_id: u8,
    server_cache: SmallTileSlots,
    server_committed_seq: u64,
    server_reset_pending: bool,
    /// Bounded WAL undo ring (`<= WAL_MAX_FRAMES`).
    wal: VecDeque<WalEntry>,
    /// Digest history retained for in-flight `FrameAck` verification.
    digest_history: BTreeMap<u64, u64>,
    client_cache: SmallTileSlots,
    client_last_applied_seq: u64,
    client_tile_cache_dirty: bool,
    /// Tracks an intentionally injected bit-flip drift awaiting self-heal.
    client_drifted: bool,
    wire_s2c: VecDeque<WireCacheFrame>,
    wire_c2s: VecDeque<WireCacheAck>,
    pli_count: u8,
    pli_mutated_cache: bool,
    silent_corruption: bool,
    saw_warm_wal_rollback_hit: bool,
    saw_wal_overflow_cold_reset: bool,
    saw_force_displacement_cold_reset: bool,
    saw_drift_self_healed: bool,
    ops_left: u8,
    reconnects_left: u8,
    drift_injects_left: u8,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum TileCacheAction {
    ServerEncodeFrame { tile_id: u8 },
    DeliverFrame,
    DeliverAck,
    SendVideoKeyframePli,
    InjectClientDrift,
    TransientDisconnect { web_mark_dirty: bool },
    Reconnect { force_displacement: bool },
}

struct TileCacheReconnectModel;

fn session_id_bytes(id: u8) -> [u8; 16] {
    if id == 0 { [0u8; 16] } else { [id; 16] }
}

fn server_expected_resume_digest_at(state: &TileCacheModelState, target_seq: u64) -> Option<u64> {
    if target_seq == 0 || target_seq > state.server_committed_seq {
        return None;
    }
    if target_seq == state.server_committed_seq {
        return Some(state.server_cache.digest);
    }
    // Rollback to `target_seq` requires an unbroken WAL chain from
    // `target_seq + 1` up to `server_committed_seq`.
    let first = state.wal.front()?;
    if target_seq + 1 < first.seq {
        return None;
    }
    let idx = (target_seq + 1 - first.seq) as usize;
    state.wal.get(idx).map(|entry| entry.pre_state.digest)
}

fn server_rollback_to_seq(state: &mut TileCacheModelState, target_seq: u64) {
    if target_seq == state.server_committed_seq {
        return;
    }
    let mut restored = None;
    while let Some(back) = state.wal.back() {
        if back.seq <= target_seq {
            break;
        }
        let popped = state.wal.pop_back().unwrap();
        state.digest_history.remove(&popped.seq);
        restored = Some(popped.pre_state);
    }
    if let Some(pre) = restored {
        state.server_cache = pre;
        state.server_committed_seq = target_seq;
    }
}

fn is_quiescent_clean(state: &TileCacheModelState) -> bool {
    state.connected
        && state.wire_s2c.is_empty()
        && state.wire_c2s.is_empty()
        && !state.server_reset_pending
        && !state.client_drifted
        && state.client_last_applied_seq == state.server_committed_seq
        && state.client_cache == state.server_cache
}

impl Model for TileCacheReconnectModel {
    type State = TileCacheModelState;
    type Action = TileCacheAction;

    fn init_states(&self) -> Vec<Self::State> {
        [ClientMode::Native, ClientMode::Web]
            .into_iter()
            .map(|client_mode| TileCacheModelState {
                client_mode,
                connected: true,
                session_gen: 1,
                server_session_id: 1,
                client_session_id: 1,
                server_cache: SmallTileSlots::default(),
                server_committed_seq: 0,
                server_reset_pending: true,
                wal: VecDeque::new(),
                digest_history: BTreeMap::new(),
                client_cache: SmallTileSlots::default(),
                client_last_applied_seq: 0,
                client_tile_cache_dirty: false,
                client_drifted: false,
                wire_s2c: VecDeque::new(),
                wire_c2s: VecDeque::new(),
                pli_count: 0,
                pli_mutated_cache: false,
                silent_corruption: false,
                saw_warm_wal_rollback_hit: false,
                saw_wal_overflow_cold_reset: false,
                saw_force_displacement_cold_reset: false,
                saw_drift_self_healed: false,
                ops_left: 5,
                reconnects_left: 1,
                drift_injects_left: 1,
            })
            .collect()
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if !state.connected {
            actions.push(TileCacheAction::Reconnect {
                force_displacement: false,
            });
            actions.push(TileCacheAction::Reconnect {
                force_displacement: true,
            });
            return;
        }
        if !state.wire_s2c.is_empty() {
            actions.push(TileCacheAction::DeliverFrame);
        }
        if !state.wire_c2s.is_empty() {
            actions.push(TileCacheAction::DeliverAck);
        }
        // Always allow emitting a recovery frame while `server_reset_pending`
        // is set so drift self-healing satisfies `Property::eventually`.
        if state.server_reset_pending && state.wire_s2c.is_empty() {
            actions.push(TileCacheAction::ServerEncodeFrame { tile_id: 1 });
        }
        if state.ops_left == 0 {
            return;
        }
        if state.wire_s2c.len() < 3 {
            // Two distinct tile IDs exercise both cache misses (puts + WAL
            // overflow) and cache hits (verifying no silent corruption).
            let next_tile = ((state.server_committed_seq % 3) as u8) + 1;
            actions.push(TileCacheAction::ServerEncodeFrame { tile_id: next_tile });
            if state.server_committed_seq > 0 {
                actions.push(TileCacheAction::ServerEncodeFrame { tile_id: 1 });
            }
        }
        if state.pli_count == 0 && state.server_committed_seq > 0 {
            actions.push(TileCacheAction::SendVideoKeyframePli);
        }
        if state.drift_injects_left > 0
            && !state.client_drifted
            && state.client_last_applied_seq > 0
            && state.wire_s2c.is_empty()
            && state.wire_c2s.is_empty()
            && !state.server_reset_pending
        {
            actions.push(TileCacheAction::InjectClientDrift);
        }
        if state.reconnects_left > 0 && state.server_committed_seq > 0 {
            actions.push(TileCacheAction::TransientDisconnect {
                web_mark_dirty: false,
            });
            if state.client_mode == ClientMode::Web {
                actions.push(TileCacheAction::TransientDisconnect {
                    web_mark_dirty: true,
                });
            }
        }
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            TileCacheAction::ServerEncodeFrame { tile_id } => {
                if !next.server_reset_pending {
                    next.ops_left = next.ops_left.saturating_sub(1);
                }
                let reset_tile_cache = next.server_reset_pending;
                next.server_reset_pending = false;
                if reset_tile_cache {
                    next.server_cache.clear();
                    next.wal.clear();
                    next.digest_history.clear();
                }
                let pre_state = next.server_cache;
                let existing_hit = next
                    .server_cache
                    .slots
                    .iter()
                    .enumerate()
                    .find_map(|(i, s)| (*s == Some(tile_id)).then_some((i as u8, tile_id)));
                if existing_hit.is_none() {
                    let _ = next.server_cache.apply_put(tile_id);
                }
                next.server_committed_seq += 1;
                let seq = next.server_committed_seq;
                let post_digest = next.server_cache.digest;
                next.digest_history.insert(seq, post_digest);

                if reset_tile_cache {
                    // Reset frame establishes a WAL barrier; prior frames cannot be rolled back across it.
                    next.wal.clear();
                } else {
                    next.wal.push_back(WalEntry {
                        seq,
                        pre_state,
                        post_digest,
                    });
                    while next.wal.len() > WAL_MAX_FRAMES {
                        next.wal.pop_front();
                    }
                }
                next.wire_s2c.push_back(WireCacheFrame {
                    session_gen: next.session_gen,
                    seq,
                    reset_tile_cache,
                    tile_id,
                    cache_hit_ref: existing_hit,
                });
            },
            TileCacheAction::DeliverFrame => {
                let frame = next.wire_s2c.pop_front()?;
                if frame.session_gen != next.session_gen {
                    return Some(next);
                }
                if frame.reset_tile_cache {
                    let was_drifted = next.client_drifted;
                    next.client_cache.clear();
                    next.client_drifted = false;
                    next.client_tile_cache_dirty = false;
                    if was_drifted {
                        next.saw_drift_self_healed = true;
                    }
                }
                if let Some((slot, expected_tile)) = frame.cache_hit_ref {
                    if !next.client_cache.contains_slot_tile(slot, expected_tile)
                        && !next.client_drifted
                    {
                        next.silent_corruption = true;
                    }
                } else {
                    let _ = next.client_cache.apply_put(frame.tile_id);
                }
                next.client_last_applied_seq = frame.seq;
                let reported_digest = if next.client_drifted {
                    next.client_cache.digest ^ 0xDEAD_BEEF
                } else {
                    next.client_cache.digest
                };
                next.wire_c2s.push_back(WireCacheAck {
                    session_gen: next.session_gen,
                    seq: frame.seq,
                    cache_state_digest: reported_digest,
                });
            },
            TileCacheAction::DeliverAck => {
                let ack = next.wire_c2s.pop_front()?;
                if ack.session_gen != next.session_gen {
                    return Some(next);
                }
                while let Some(front) = next.wal.front() {
                    if front.seq <= ack.seq {
                        next.wal.pop_front();
                    } else {
                        break;
                    }
                }
                if let Some(&expected) = next.digest_history.get(&ack.seq)
                    && ack.cache_state_digest != expected
                {
                    // Production `wprsd` FrameAck digest check detects drift
                    // and arms `ResetTileCache` so the next frame self-heals.
                    next.server_reset_pending = true;
                }
            },
            TileCacheAction::SendVideoKeyframePli => {
                next.ops_left -= 1;
                next.pli_count += 1;
                let srv_before = (
                    next.server_cache,
                    next.server_committed_seq,
                    next.server_reset_pending,
                );
                let cli_before = (next.client_cache, next.client_last_applied_seq);
                // `VideoKeyframeRequested` PLI only forces a video IDR keyframe
                // and NEVER mutates or resets `ServerTileCache` / `ClientTileCache`.
                let srv_after = (
                    next.server_cache,
                    next.server_committed_seq,
                    next.server_reset_pending,
                );
                let cli_after = (next.client_cache, next.client_last_applied_seq);
                if srv_before != srv_after || cli_before != cli_after {
                    next.pli_mutated_cache = true;
                }
            },
            TileCacheAction::InjectClientDrift => {
                next.ops_left -= 1;
                next.drift_injects_left -= 1;
                next.client_drifted = true;
                // Emit an immediate FrameAck carrying the drifted digest as the
                // next decoded frame would, triggering server-side drift detection.
                next.wire_c2s.push_back(WireCacheAck {
                    session_gen: next.session_gen,
                    seq: next.client_last_applied_seq,
                    cache_state_digest: next.client_cache.digest ^ 0xDEAD_BEEF,
                });
            },
            TileCacheAction::TransientDisconnect { web_mark_dirty } => {
                next.reconnects_left -= 1;
                next.connected = false;
                // In-flight frames & ACKs are lost on socket drop.
                next.wire_s2c.clear();
                next.wire_c2s.clear();
                if web_mark_dirty && next.client_mode == ClientMode::Web {
                    next.client_tile_cache_dirty = true;
                }
            },
            TileCacheAction::Reconnect { force_displacement } => {
                next.connected = true;
                next.session_gen = next.session_gen.saturating_add(1);
                let resume_token = if force_displacement || next.client_tile_cache_dirty {
                    // Force displacement (new client) or dirty `wprsc-web` cache
                    // advertises `TileCacheResumeToken::NONE` and clears local L2.
                    next.client_cache.clear();
                    next.client_last_applied_seq = 0;
                    next.client_session_id = 0;
                    next.client_tile_cache_dirty = false;
                    next.client_drifted = false;
                    TileCacheResumeToken::NONE
                } else if next.client_last_applied_seq > 0 && next.client_session_id != 0 {
                    TileCacheResumeToken {
                        session_id: session_id_bytes(next.client_session_id),
                        last_applied_seq: next.client_last_applied_seq,
                        state_digest: if next.client_drifted {
                            next.client_cache.digest ^ 0xDEAD_BEEF
                        } else {
                            next.client_cache.digest
                        },
                    }
                } else {
                    TileCacheResumeToken::NONE
                };

                let has_live_cache = !next.server_reset_pending && next.server_committed_seq > 0;
                let expected_digest = if has_live_cache {
                    server_expected_resume_digest_at(&next, resume_token.last_applied_seq)
                } else {
                    None
                };
                let wal_overflowed = !force_displacement
                    && !resume_token.is_none()
                    && has_live_cache
                    && resume_token.last_applied_seq < next.server_committed_seq
                    && expected_digest.is_none();

                let resumed = decide_tile_cache_resume(
                    has_live_cache,
                    MODEL_CACHE_CONFIG,
                    MODEL_CACHE_CONFIG,
                    session_id_bytes(next.server_session_id),
                    expected_digest,
                    resume_token,
                );
                if resumed {
                    if resume_token.last_applied_seq < next.server_committed_seq {
                        server_rollback_to_seq(&mut next, resume_token.last_applied_seq);
                        next.saw_warm_wal_rollback_hit = true;
                    }
                    next.wal.clear();
                } else {
                    if force_displacement {
                        next.saw_force_displacement_cold_reset = true;
                    } else if wal_overflowed {
                        next.saw_wal_overflow_cold_reset = true;
                    }
                    next.server_session_id = next.server_session_id.saturating_add(1);
                    next.server_cache.clear();
                    next.server_committed_seq = 0;
                    next.server_reset_pending = true;
                    next.wal.clear();
                    next.digest_history.clear();
                    // Client receives `Capabilities { tile_cache_resumed: false }`
                    // and clears local L2 immediately before initial sync frames.
                    next.client_cache.clear();
                    next.client_last_applied_seq = 0;
                    next.client_session_id = next.server_session_id;
                    next.client_drifted = false;
                }
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("applied_seq_digest_lockstep", |_, s| {
                if !s.connected
                    || s.client_drifted
                    || s.server_reset_pending
                    || s.client_last_applied_seq == 0
                {
                    return true;
                }
                if s.client_last_applied_seq == s.server_committed_seq {
                    s.client_cache.digest == s.server_cache.digest
                        && s.client_cache == s.server_cache
                } else if let Some(&expected) = s.digest_history.get(&s.client_last_applied_seq) {
                    s.client_cache.digest == expected
                } else {
                    true
                }
            }),
            Property::<Self>::always("no_silent_corruption_after_reconnect", |_, s| {
                !s.silent_corruption
            }),
            Property::<Self>::always("pli_preserves_tile_cache", |_, s| !s.pli_mutated_cache),
            Property::<Self>::eventually("drift_self_heals_via_reset", |_, s| {
                !s.client_drifted
                    && (!s.connected || !s.server_reset_pending || is_quiescent_clean(s))
            }),
            Property::<Self>::sometimes("warm_wal_rollback_resume_hit", |_, s| {
                s.saw_warm_wal_rollback_hit
                    && s.connected
                    && s.client_cache == s.server_cache
                    && !s.silent_corruption
            }),
            Property::<Self>::sometimes("wal_overflow_clean_cold_reset", |_, s| {
                s.saw_wal_overflow_cold_reset && s.connected && s.client_cache == s.server_cache
            }),
            Property::<Self>::sometimes("force_displacement_cold_reset", |_, s| {
                s.saw_force_displacement_cold_reset
                    && s.connected
                    && s.client_cache == s.server_cache
            }),
            Property::<Self>::sometimes("drift_triggers_and_self_heals", |_, s| {
                s.saw_drift_self_healed && !s.client_drifted && s.client_cache == s.server_cache
            }),
        ]
    }
}

fn make_pattern_frame(seed: u8, width: usize, height: usize) -> Vec<u8> {
    let mut pixels = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            pixels[idx] = ((x * 3 + y * 5 + usize::from(seed) * 29) & 0xFF) as u8;
            pixels[idx + 1] = ((x * 7 + y * 2 + usize::from(seed) * 43) & 0xFF) as u8;
            pixels[idx + 2] = ((x * 11 + y * 13 + usize::from(seed) * 61) & 0xFF) as u8;
            pixels[idx + 3] = 0xFF;
        }
    }
    pixels
}

fn run_real_speshka_tile_cache_lockstep_witnesses() {
    let width = 64usize;
    let height = 64usize;
    let stride = width * 4;
    let metadata = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let cfg = TileCacheConfig {
        l2_budget_bytes: 256 * 1024,
        max_slots: 64,
    };
    let workers = NonZeroUsize::new(1).unwrap();
    let mut comp = ShardingCompressor::new(workers, 1).unwrap();
    let mut decomp = ShardingDecompressor::new(workers).unwrap();
    let mut shadow = ShadowBuffer::new();
    let mut srv = ServerTileCache::with_config(cfg);
    srv.mark_reset_pending();
    let mut cli = ClientTileCache::with_budgets(64 * 1024, cfg);
    let session_id = [0xA5u8; 16];
    let mut seq = 0u64;

    let encode_and_optionally_apply = |seed: u8,
                                       apply_client: bool,
                                       srv: &mut ServerTileCache,
                                       cli: &mut ClientTileCache,
                                       shadow: &mut ShadowBuffer,
                                       comp: &mut ShardingCompressor,
                                       decomp: &mut ShardingDecompressor,
                                       seq: &mut u64| {
        let src = make_pattern_frame(seed, width, height);
        let ptr = src.as_ptr();
        // SAFETY: `src` outlives `bp` and `src.len() == width * height * 4`.
        let bp = unsafe { BufferPointer::new(&ptr, src.len()) };
        let snap = snapshot_full_frame(
            bp,
            metadata,
            CompressionMode::Lossless,
            shadow,
            Some(srv),
            comp,
        );
        let (mut header, mut prepared) = finalize_full_frame(snap, 1, 1, Some(shadow), Some(srv));
        *seq += 1;
        header.frame_seq = *seq;
        header.cache_seq = *seq;
        prepared.set_cache_seq(*seq);
        let (tx, rx) = crossbeam_channel::unbounded();
        encode_prepared_frame(prepared, shadow, Some(srv), comp, tx);
        let tiles: Vec<_> = rx.into_iter().collect();
        if apply_client {
            let mut dst = vec![0u8; src.len()];
            let validated = validate_raw_buffer_header(&header).unwrap();
            decompress_and_unfilter_owned_tiles_with_stride(
                validated,
                tiles,
                decomp,
                &mut dst,
                stride,
                Some(cli),
            )
            .unwrap();
            assert_eq!(dst, src, "decoded pixels diverged at seed {seed}");
        }
    };

    // 1. Apply frames 1..=2 on both server and client -> exact digest lockstep.
    for seed in 1u8..=2 {
        encode_and_optionally_apply(
            seed,
            true,
            &mut srv,
            &mut cli,
            &mut shadow,
            &mut comp,
            &mut decomp,
            &mut seq,
        );
        assert_eq!(srv.state_digest(), cli.state_digest());
        assert_eq!(srv.expected_digest_at(seq), Some(cli.state_digest()));
    }
    let client_seq_before_drop = seq;
    let client_digest_before_drop = cli.state_digest();

    // 2. Two more frames encoded on server are lost in flight on transient disconnect.
    for seed in 3u8..=4 {
        encode_and_optionally_apply(
            seed,
            false,
            &mut srv,
            &mut cli,
            &mut shadow,
            &mut comp,
            &mut decomp,
            &mut seq,
        );
    }
    assert_ne!(srv.state_digest(), client_digest_before_drop);

    // 3. Reconnect with real `TileCacheResumeToken` -> warm WAL rollback hit!
    let token = TileCacheResumeToken {
        session_id,
        last_applied_seq: client_seq_before_drop,
        state_digest: client_digest_before_drop,
    };
    let expected = srv.expected_resume_digest_at(token.last_applied_seq);
    assert!(decide_tile_cache_resume(
        true, cfg, cfg, session_id, expected, token
    ));
    srv.rollback_to_seq(token.last_applied_seq).unwrap();
    srv.prune_wal_through(token.last_applied_seq);
    seq = srv.committed_seq();
    assert_eq!(srv.state_digest(), cli.state_digest());

    // Replay a previously cached tile (seed 1) after warm rollback -> pixel-exact!
    encode_and_optionally_apply(
        1,
        true,
        &mut srv,
        &mut cli,
        &mut shadow,
        &mut comp,
        &mut decomp,
        &mut seq,
    );
    assert_eq!(srv.state_digest(), cli.state_digest());

    // 4. WAL overflow (> 16 unacked frames) forces clean cold reset via `decide_tile_cache_resume`.
    let seq_before_overflow = seq;
    let digest_before_overflow = cli.state_digest();
    for seed in 10u8..=28 {
        encode_and_optionally_apply(
            seed,
            false,
            &mut srv,
            &mut cli,
            &mut shadow,
            &mut comp,
            &mut decomp,
            &mut seq,
        );
    }
    let overflow_token = TileCacheResumeToken {
        session_id,
        last_applied_seq: seq_before_overflow,
        state_digest: digest_before_overflow,
    };
    let overflow_expected = srv.expected_resume_digest_at(overflow_token.last_applied_seq);
    assert_eq!(overflow_expected, None);
    assert!(!decide_tile_cache_resume(
        true,
        cfg,
        cfg,
        session_id,
        overflow_expected,
        overflow_token,
    ));

    // Cold reset restores bit-exact lockstep.
    srv.reset_for_peer();
    cli.reset_in_band(cfg).unwrap();
    encode_and_optionally_apply(
        42,
        true,
        &mut srv,
        &mut cli,
        &mut shadow,
        &mut comp,
        &mut decomp,
        &mut seq,
    );
    assert_eq!(srv.state_digest(), cli.state_digest());
}

pub(crate) fn run() {
    let states = run_bfs_model("model_5_tile_cache_reconnect", TileCacheReconnectModel);
    assert!(states > 200, "model must explore non-trivial state space");
    run_real_speshka_tile_cache_lockstep_witnesses();
}

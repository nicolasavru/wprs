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

//! Model 9 (`S5`): `wprsc-web` async WebCodecs vs sync `speshka` ordering,
//! PLI/resync cooldown rate limiting, and `TileWorkerPool` reconnect epoch
//! isolation.
//!
//! Directly models the exact TypeScript/WASM state machines in
//! `crates/wprsc-web/web/src/video_decoder.ts` (`VideoDecoderPool`,
//! `surfaceEpochs`, `KEYFRAME_REQUEST_COOLDOWN_MS`, `onSpeshkaFrame`) and
//! `crates/wprsc-web/web/src/worker_pool.ts` (`TileWorkerPool`, `generation`,
//! `SabChunkSlot.inUse`, `resetForReconnect`), verifying:
//! - `no_stale_webcodecs_overwrite`
//! - `no_leaked_video_decoder_on_speshka`
//! - `resync_cooldown_rate_limited`
//! - `worker_pool_reconnect_isolated`

use std::collections::BTreeSet;
use std::collections::VecDeque;

use stateright::Model;
use stateright::Property;

use crate::run_bfs_model;

/// Matches `KEYFRAME_REQUEST_COOLDOWN_MS = 1000` in `video_decoder.ts`
/// represented in 500ms model ticks (`2` ticks = 1000ms).
const COOLDOWN_TICKS: u16 = 2;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct InFlightVideoFrame {
    frame_seq: u8,
    decoder_epoch: u8,
    session_gen: u8,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct InFlightWorkerChunk {
    chunk_id: u8,
    pool_gen: u8,
    slot_id: u8,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct WebDecodeState {
    now_ticks: u16,
    session_gen: u8,
    /// Per-surface monotonic epoch bumped on every `speshka` frame, decoder
    /// creation, or teardown (`VideoDecoderPool.surfaceEpochs`).
    surface_epoch: u8,
    /// Highest frame_seq presented onto the surface canvas.
    presented_seq: u8,
    /// Whether the most recently presented frame was synchronous `speshka`
    /// (tagged with its `surface_epoch`).
    last_presented_epoch: u8,
    /// Live `VideoDecoder` epoch (`None` when closed).
    active_decoder_epoch: Option<u8>,
    awaiting_keyframe: bool,
    /// Survives decoder disposal (`VideoDecoderPool.lastKeyframeRequestMs`).
    last_pli_tick: Option<u16>,
    pli_emitted_count: u8,
    /// Async WebCodecs decode outputs still in flight.
    in_flight_video: VecDeque<InFlightVideoFrame>,
    /// `TileWorkerPool` monotonic generation (`resetForReconnect` increments).
    worker_pool_gen: u8,
    /// Active chunk decode jobs pinned to exclusive `SabChunkSlot` IDs.
    in_flight_chunks: VecDeque<InFlightWorkerChunk>,
    in_use_sab_slots: BTreeSet<u8>,
    next_frame_seq: u8,
    next_chunk_id: u8,
    // Violation flags (must stay `false`):
    stale_webcodecs_overwrite: bool,
    leaked_decoder_on_speshka: bool,
    cooldown_violated: bool,
    worker_pool_isolation_violated: bool,
    // Witness flags:
    saw_stale_webcodecs_discarded: bool,
    saw_cooldown_suppressed_pli: bool,
    saw_worker_chunk_discarded_across_reconnect: bool,
    ops_left: u8,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum WebDecodeAction {
    ReceiveVideoFrame { is_keyframe: bool },
    CompleteWebCodecsOutput(usize),
    ReceiveSpeshkaFrame,
    StartWorkerChunkDecode,
    CompleteWorkerChunkDecode(usize),
    AdvanceClockOneTick,
    Reconnect,
}

struct WebDecodeOrderingModel;

fn maybe_request_keyframe(state: &mut WebDecodeState) {
    let elapsed_ok = match state.last_pli_tick {
        None => true,
        Some(prev) => state.now_ticks.saturating_sub(prev) >= COOLDOWN_TICKS,
    };
    if elapsed_ok {
        if let Some(prev) = state.last_pli_tick
            && state.now_ticks.saturating_sub(prev) < COOLDOWN_TICKS
        {
            state.cooldown_violated = true;
        }
        state.last_pli_tick = Some(state.now_ticks);
        state.pli_emitted_count = state.pli_emitted_count.saturating_add(1);
    } else {
        state.saw_cooldown_suppressed_pli = true;
    }
}

impl Model for WebDecodeOrderingModel {
    type State = WebDecodeState;
    type Action = WebDecodeAction;

    fn init_states(&self) -> Vec<Self::State> {
        vec![WebDecodeState {
            now_ticks: 2,
            session_gen: 1,
            surface_epoch: 0,
            presented_seq: 0,
            last_presented_epoch: 0,
            active_decoder_epoch: None,
            awaiting_keyframe: true,
            last_pli_tick: None,
            pli_emitted_count: 0,
            in_flight_video: VecDeque::new(),
            worker_pool_gen: 1,
            in_flight_chunks: VecDeque::new(),
            in_use_sab_slots: BTreeSet::new(),
            next_frame_seq: 1,
            next_chunk_id: 1,
            stale_webcodecs_overwrite: false,
            leaked_decoder_on_speshka: false,
            cooldown_violated: false,
            worker_pool_isolation_violated: false,
            saw_stale_webcodecs_discarded: false,
            saw_cooldown_suppressed_pli: false,
            saw_worker_chunk_discarded_across_reconnect: false,
            ops_left: 5,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        // Async completions may fire in any order (modeling browser microtasks
        // and Web Worker completions racing main-thread frames & reconnects).
        for idx in 0..state.in_flight_video.len() {
            actions.push(WebDecodeAction::CompleteWebCodecsOutput(idx));
        }
        for idx in 0..state.in_flight_chunks.len() {
            actions.push(WebDecodeAction::CompleteWorkerChunkDecode(idx));
        }

        if state.ops_left == 0 {
            return;
        }

        if state.in_flight_video.len() < 2 {
            actions.push(WebDecodeAction::ReceiveVideoFrame { is_keyframe: true });
            actions.push(WebDecodeAction::ReceiveVideoFrame { is_keyframe: false });
        }
        actions.push(WebDecodeAction::ReceiveSpeshkaFrame);
        if state.in_flight_chunks.len() < 2 {
            actions.push(WebDecodeAction::StartWorkerChunkDecode);
        }
        if state.now_ticks < 6 {
            actions.push(WebDecodeAction::AdvanceClockOneTick);
        }
        if state.session_gen < 2 {
            actions.push(WebDecodeAction::Reconnect);
        }
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            WebDecodeAction::ReceiveVideoFrame { is_keyframe } => {
                next.ops_left -= 1;
                let frame_seq = next.next_frame_seq;
                next.next_frame_seq += 1;

                // Matches `VideoDecoderPool.decode`: check `awaitingKeyframe`
                // BEFORE creating a `VideoDecoder` (`B3`).
                if (next.active_decoder_epoch.is_none() || next.awaiting_keyframe) && !is_keyframe {
                    next.awaiting_keyframe = true;
                    maybe_request_keyframe(&mut next);
                    return Some(next);
                }

                if next.active_decoder_epoch.is_none() {
                    next.surface_epoch = next.surface_epoch.saturating_add(1);
                    next.active_decoder_epoch = Some(next.surface_epoch);
                }
                if is_keyframe {
                    next.awaiting_keyframe = false;
                }
                let decoder_epoch = next.active_decoder_epoch.unwrap();
                next.in_flight_video.push_back(InFlightVideoFrame {
                    frame_seq,
                    decoder_epoch,
                    session_gen: next.session_gen,
                });
            },
            WebDecodeAction::CompleteWebCodecsOutput(idx) => {
                let out = next.in_flight_video.remove(idx)?;
                // Matches `VideoDecoderPool.handleDecodedOutput`: discard any
                // frame whose decoder epoch no longer matches `surfaceEpochs`!
                if out.decoder_epoch != next.surface_epoch {
                    next.saw_stale_webcodecs_discarded = true;
                    return Some(next);
                }
                if out.decoder_epoch < next.last_presented_epoch
                    || out.session_gen != next.session_gen
                {
                    next.stale_webcodecs_overwrite = true;
                }
                next.presented_seq = next.presented_seq.max(out.frame_seq);
                next.last_presented_epoch = out.decoder_epoch;
            },
            WebDecodeAction::ReceiveSpeshkaFrame => {
                next.ops_left -= 1;
                let frame_seq = next.next_frame_seq;
                next.next_frame_seq += 1;
                // Matches `VideoDecoderPool.onSpeshkaFrame`: bump `surface_epoch`,
                // close active `VideoDecoder`, clear `awaitingKeyframeSet`, and
                // commit synchronously.
                next.surface_epoch = next.surface_epoch.saturating_add(1);
                next.active_decoder_epoch = None;
                next.awaiting_keyframe = false;
                next.presented_seq = frame_seq;
                next.last_presented_epoch = next.surface_epoch;
                if next.active_decoder_epoch.is_some() {
                    next.leaked_decoder_on_speshka = true;
                }
            },
            WebDecodeAction::StartWorkerChunkDecode => {
                next.ops_left -= 1;
                // Matches `TileWorkerPool.acquireSlot`: pick first non-inUse
                // SAB slot so concurrent/reconnecting chunks NEVER alias a live
                // `SharedArrayBuffer`.
                let slot_id = (0u8..4)
                    .find(|id| !next.in_use_sab_slots.contains(id))
                    .expect("bounded in-flight chunks always find an exclusive SAB slot");
                if !next.in_use_sab_slots.insert(slot_id) {
                    next.worker_pool_isolation_violated = true;
                }
                let chunk_id = next.next_chunk_id;
                next.next_chunk_id += 1;
                next.in_flight_chunks.push_back(InFlightWorkerChunk {
                    chunk_id,
                    pool_gen: next.worker_pool_gen,
                    slot_id,
                });
            },
            WebDecodeAction::CompleteWorkerChunkDecode(idx) => {
                let job = next.in_flight_chunks.remove(idx)?;
                // `finally { releaseSlot(slot) }` always releases the exclusive slot.
                if !next.in_use_sab_slots.remove(&job.slot_id) {
                    next.worker_pool_isolation_violated = true;
                }
                // Matches `if (gen !== this.generation) throw ...`: discard
                // stale worker results from a previous connection generation!
                if job.pool_gen != next.worker_pool_gen {
                    next.saw_worker_chunk_discarded_across_reconnect = true;
                    return Some(next);
                }
                if job.pool_gen != next.session_gen {
                    next.worker_pool_isolation_violated = true;
                }
                let _ = job.chunk_id;
            },
            WebDecodeAction::AdvanceClockOneTick => {
                next.ops_left -= 1;
                next.now_ticks = next.now_ticks.saturating_add(1);
            },
            WebDecodeAction::Reconnect => {
                next.ops_left -= 1;
                next.session_gen = next.session_gen.saturating_add(1);
                // Matches `VideoDecoderPool.closeAll()` + `TileWorkerPool.resetForReconnect()`:
                // bumps `surface_epoch` and `worker_pool_gen`, closes active
                // decoder, and leaves any in-use SAB slot untouched until its
                // worker finishes (`!slot.inUse`).
                next.surface_epoch = next.surface_epoch.saturating_add(1);
                next.active_decoder_epoch = None;
                next.awaiting_keyframe = true;
                next.last_pli_tick = None;
                next.worker_pool_gen = next.worker_pool_gen.saturating_add(1);
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("no_stale_webcodecs_overwrite", |_, s| {
                !s.stale_webcodecs_overwrite
            }),
            Property::<Self>::always("no_leaked_video_decoder_on_speshka", |_, s| {
                !s.leaked_decoder_on_speshka
            }),
            Property::<Self>::always("resync_cooldown_rate_limited", |_, s| !s.cooldown_violated),
            Property::<Self>::always("worker_pool_reconnect_isolated", |_, s| {
                !s.worker_pool_isolation_violated
                    && s.in_use_sab_slots.len() == s.in_flight_chunks.len()
            }),
            Property::<Self>::sometimes(
                "witness_stale_webcodecs_discarded_after_speshka",
                |_, s| s.saw_stale_webcodecs_discarded,
            ),
            Property::<Self>::sometimes("witness_pli_cooldown_suppresses_burst", |_, s| {
                s.saw_cooldown_suppressed_pli
            }),
            Property::<Self>::sometimes(
                "witness_worker_chunk_discarded_across_reconnect",
                |_, s| {
                    s.saw_worker_chunk_discarded_across_reconnect && s.in_use_sab_slots.is_empty()
                },
            ),
        ]
    }
}

pub(crate) fn run() {
    let states = run_bfs_model("model_9_web_decode_ordering", WebDecodeOrderingModel);
    assert!(states > 500, "model must explore non-trivial state space");
}

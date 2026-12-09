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

//! Model 4: Frame-credit backpressure & `wp_presentation_time` pacing.
//!
//! Executes real production [`FrameBackpressure`], [`PresentationPacer`], and
//! [`SurfacePresentationSlot`] across commit, supersede, async Phase-B encode
//! completion/failure, out-of-order `FrameAck`, scheduled timer fire, surface
//! pause/occlusion, screen lock/unlock, unmap, destroy, and disconnect.
//!
//! Bounds commit budget so every behavior terminates in a quiescent terminal
//! state, enabling Stateright to exhaustively verify BOTH safety invariants
//! (`Property::always`) and temporal liveness (`Property::eventually`).

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::OnceLock;
use std::time::Duration;
use std::time::Instant;

use stateright::Model;
use stateright::Property;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprsd::server::AckOutcome;
use wprsd::server::DeferredPriority;
use wprsd::server::FrameBackpressure;
use wprsd::server::presentation::PresentationPacer;
use wprsd::server::presentation::SurfacePresentationSlot;
use wprsd::server::presentation::monotonic_ms;
use wprsd::server::presentation::refresh_ns_from_mhz;

use crate::run_bfs_model;

const S1: WlSurfaceId = WlSurfaceId(1);
const S2: WlSurfaceId = WlSurfaceId(2);
const MAX_IN_FLIGHT: usize = 2;
const OUTPUTS: [(u32, Option<i32>); 2] = [(1, Some(60_000)), (2, Some(120_000))];

fn epoch_instant() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn instant_for_tick(tick: u8) -> Instant {
    epoch_instant() + Duration::from_millis(u64::from(tick) * 8)
}

fn ns_for_tick(tick: u8) -> u64 {
    // Starts at 1s so timestamps are strictly positive.
    1_000_000_000 + u64::from(tick) * 8_000_000
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum FeedbackOutcome {
    Pending,
    Presented,
    Discarded,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct InFlightEncode {
    surface_id: WlSurfaceId,
    frame_seq: u64,
    timer_token: u64,
    commit_id: Option<u8>,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct SurfaceTrack {
    alive: bool,
    paused: bool,
    mapped: bool,
    held_frame_callbacks: Vec<u8>,
    presentation: SurfacePresentationSlot<u8>,
}

impl Default for SurfaceTrack {
    fn default() -> Self {
        Self {
            alive: true,
            paused: false,
            mapped: true,
            held_frame_callbacks: Vec::new(),
            presentation: SurfacePresentationSlot::default(),
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct BackpressureModelState {
    connected: bool,
    session_locked: bool,
    tick: u8,
    next_commit_id: u8,
    next_timer_token: u64,
    remaining_commits: u8,
    /// Real production `FrameBackpressure`.
    backpressure: FrameBackpressure,
    /// Real production `PresentationPacer`.
    pacer: PresentationPacer,
    surfaces: BTreeMap<WlSurfaceId, SurfaceTrack>,
    encode_in_flight: Option<InFlightEncode>,
    /// `frame_seq`s already transmitted (or queued to transmit) whose `FrameAck`
    /// has not yet arrived at `wprsd`.
    pending_acks: BTreeSet<u64>,
    /// Armed presentation timers `(surface_id, timer_token)`.
    pending_timers: BTreeSet<(WlSurfaceId, u64)>,
    /// Ground-truth resolution tracking for every committed `wl_surface.frame`
    /// and `wp_presentation_feedback` object.
    frame_cb_resolved: BTreeMap<u8, bool>,
    feedback_outcomes: BTreeMap<u8, FeedbackOutcome>,
    last_presented_ns: u64,
    last_frame_cb_ns: u64,
    timestamp_violation: bool,
    double_resolution: bool,
    saw_fast_ack_before_encode_done: bool,
    saw_timer_before_encode_done: bool,
    saw_encode_cancel: bool,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum BpAction {
    Commit(WlSurfaceId),
    EncodeDone { ok: bool },
    FrameAck(u64),
    TimerFire(WlSurfaceId, u64),
    SetPaused(WlSurfaceId, bool),
    SetLocked(bool),
    Unmap(WlSurfaceId),
    Destroy(WlSurfaceId),
    Disconnect,
}

struct BackpressurePresentationModel;

fn mark_feedback(state: &mut BackpressureModelState, cid: u8, outcome: FeedbackOutcome) {
    match state.feedback_outcomes.get_mut(&cid) {
        Some(slot) if *slot == FeedbackOutcome::Pending => *slot = outcome,
        _ => state.double_resolution = true,
    }
}

fn fire_frame_callbacks(state: &mut BackpressureModelState, cids: Vec<u8>) {
    if cids.is_empty() {
        return;
    }
    let now_ns = ns_for_tick(state.tick);
    let _ms = monotonic_ms(now_ns);
    state.pacer.record_frame_callback(now_ns);
    state.last_frame_cb_ns = state.last_frame_cb_ns.max(now_ns);
    for cid in cids {
        state.frame_cb_resolved.insert(cid, true);
    }
}

fn deliver_presentation(state: &mut BackpressureModelState, sid: WlSurfaceId, cid: u8) {
    let now_ns = ns_for_tick(state.tick);
    let surface_outputs: &[u32] = if sid == S1 { &[1, 2] } else { &[2] };
    let delivery = state.pacer.present(sid, surface_outputs, &OUTPUTS, now_ns);
    let expected_refresh = refresh_ns_from_mhz(Some(120_000));
    if delivery.refresh_ns == 0 || (sid == S2 && delivery.refresh_ns != expected_refresh) {
        state.timestamp_violation = true;
    }
    if delivery.timestamp_ns < state.last_presented_ns
        || delivery.timestamp_ns < state.last_frame_cb_ns
    {
        state.timestamp_violation = true;
    }
    state.last_presented_ns = delivery.timestamp_ns;
    mark_feedback(state, cid, FeedbackOutcome::Presented);
}

fn dispatch_surface_encode(state: &mut BackpressureModelState, sid: WlSurfaceId, commit_id: u8) {
    let now = instant_for_tick(state.tick);
    let seq = state.backpressure.allocate_seq(sid, now);
    let token = state.next_timer_token;
    state.next_timer_token += 1;

    // Reserve timer slot with `None` while off-thread Phase-B encode runs.
    if let Some(track) = state.surfaces.get_mut(&sid) {
        track.presentation.reserve_scheduled(token, None);
    }
    state.pending_timers.insert((sid, token));
    state.pending_acks.insert(seq);
    state.encode_in_flight = Some(InFlightEncode {
        surface_id: sid,
        frame_seq: seq,
        timer_token: token,
        commit_id: Some(commit_id),
    });
    // Fire the frame callback for this transmitted commit (plus any held ones).
    let mut cids = state
        .surfaces
        .get_mut(&sid)
        .map(|t| std::mem::take(&mut t.held_frame_callbacks))
        .unwrap_or_default();
    cids.push(commit_id);
    fire_frame_callbacks(state, cids);
}

fn flush_deferred_if_ready(state: &mut BackpressureModelState) {
    if !state.connected || state.session_locked || state.encode_in_flight.is_some() {
        return;
    }
    if !state.backpressure.has_credit(None) {
        return;
    }
    // Skip paused surfaces temporarily; pop the highest-priority eligible deferred surface.
    let mut skipped_paused = Vec::new();
    while let Some(sid) = state
        .backpressure
        .pop_deferred_prioritized(|id| DeferredPriority {
            is_focused_tree: id == S1,
            damage_area_px: if id == S1 { 64 } else { 128 },
        })
    {
        let eligible = state
            .surfaces
            .get(&sid)
            .is_some_and(|t| t.alive && t.mapped && !t.paused);
        if !eligible {
            if state
                .surfaces
                .get(&sid)
                .is_some_and(|t| t.alive && t.mapped && t.paused)
            {
                skipped_paused.push(sid);
            }
            continue;
        }
        let deferred_fb = state
            .surfaces
            .get_mut(&sid)
            .and_then(|t| t.presentation.take_deferred());
        if let Some(def) = deferred_fb {
            dispatch_surface_encode(state, sid, def.feedback);
            break;
        } else {
            let held = state
                .surfaces
                .get_mut(&sid)
                .map(|t| std::mem::take(&mut t.held_frame_callbacks))
                .unwrap_or_default();
            fire_frame_callbacks(state, held);
        }
    }
    for sid in skipped_paused {
        state.backpressure.defer(sid);
    }
}

fn is_quiescent_terminal(state: &BackpressureModelState) -> bool {
    let any_paused_or_locked = state.connected
        && (state.session_locked || state.surfaces.values().any(|t| t.alive && t.paused));
    (!state.connected || state.remaining_commits == 0)
        && state.encode_in_flight.is_none()
        && state.pending_acks.is_empty()
        && state.pending_timers.is_empty()
        && !any_paused_or_locked
        && state.backpressure.deferred_len() == 0
}

impl Model for BackpressurePresentationModel {
    type State = BackpressureModelState;
    type Action = BpAction;

    fn init_states(&self) -> Vec<Self::State> {
        let mut surfaces = BTreeMap::new();
        surfaces.insert(S1, SurfaceTrack::default());
        surfaces.insert(S2, SurfaceTrack::default());
        vec![BackpressureModelState {
            connected: true,
            session_locked: false,
            tick: 0,
            next_commit_id: 1,
            next_timer_token: 1,
            remaining_commits: 3,
            backpressure: FrameBackpressure::new(MAX_IN_FLIGHT),
            pacer: PresentationPacer::default(),
            surfaces,
            encode_in_flight: None,
            pending_acks: BTreeSet::new(),
            pending_timers: BTreeSet::new(),
            frame_cb_resolved: BTreeMap::new(),
            feedback_outcomes: BTreeMap::new(),
            last_presented_ns: 0,
            last_frame_cb_ns: 0,
            timestamp_violation: false,
            double_resolution: false,
            saw_fast_ack_before_encode_done: false,
            saw_timer_before_encode_done: false,
            saw_encode_cancel: false,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        // Always drain in-flight encodes, ACKs, and timers.
        if state.encode_in_flight.is_some() {
            actions.push(BpAction::EncodeDone { ok: true });
            actions.push(BpAction::EncodeDone { ok: false });
        }
        for &seq in &state.pending_acks {
            actions.push(BpAction::FrameAck(seq));
        }
        for &(sid, tok) in &state.pending_timers {
            actions.push(BpAction::TimerFire(sid, tok));
        }

        if !state.connected {
            return;
        }

        // Unpause / unlock are always enabled when paused/locked so every DAG path
        // reaches a clean quiescent state (checking temporal liveness).
        if state.session_locked {
            actions.push(BpAction::SetLocked(false));
        }
        for (&sid, track) in &state.surfaces {
            if track.alive && track.paused {
                actions.push(BpAction::SetPaused(sid, false));
            }
        }

        // New commits & disruptive transitions gated by `remaining_commits > 0`.
        if state.remaining_commits > 0 {
            for (&sid, track) in &state.surfaces {
                if track.alive {
                    actions.push(BpAction::Commit(sid));
                    if !track.paused {
                        actions.push(BpAction::SetPaused(sid, true));
                    }
                    if track.mapped {
                        actions.push(BpAction::Unmap(sid));
                    }
                    actions.push(BpAction::Destroy(sid));
                }
            }
            if !state.session_locked {
                actions.push(BpAction::SetLocked(true));
            }
            actions.push(BpAction::Disconnect);
        }
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            BpAction::Commit(sid) => {
                next.remaining_commits -= 1;
                next.tick = next.tick.saturating_add(1);
                let cid = next.next_commit_id;
                next.next_commit_id += 1;
                next.frame_cb_resolved.insert(cid, false);
                next.feedback_outcomes.insert(cid, FeedbackOutcome::Pending);

                let track = next.surfaces.get_mut(&sid)?;
                track.mapped = true;
                let paused_or_locked = track.paused || next.session_locked;
                let now = instant_for_tick(next.tick);

                if !next.connected {
                    // Disconnected: frame callbacks fire immediately, feedback discarded.
                    fire_frame_callbacks(&mut next, vec![cid]);
                    mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                } else if paused_or_locked
                    || next.encode_in_flight.is_some()
                    || !next.backpressure.has_credit(None)
                {
                    // Deferred: supersede any prior deferred presentation feedback cleanly.
                    let superseded = next
                        .surfaces
                        .get_mut(&sid)
                        .unwrap()
                        .presentation
                        .replace_deferred(Some(cid), now);
                    if let Some(old_cid) = superseded {
                        mark_feedback(&mut next, old_cid, FeedbackOutcome::Discarded);
                    }
                    next.surfaces
                        .get_mut(&sid)
                        .unwrap()
                        .held_frame_callbacks
                        .push(cid);
                    if !paused_or_locked {
                        next.backpressure.defer(sid);
                    }
                } else {
                    dispatch_surface_encode(&mut next, sid, cid);
                }
            },
            BpAction::EncodeDone { ok } => {
                let job = next.encode_in_flight.take()?;
                let now = instant_for_tick(next.tick);
                if ok {
                    let sample = next
                        .backpressure
                        .record_wire_bytes(job.frame_seq, 4096, now);
                    if sample.is_some() {
                        next.saw_fast_ack_before_encode_done = true;
                    }
                    if let Some(cid) = job.commit_id {
                        let attach_res = match next.surfaces.get_mut(&job.surface_id) {
                            Some(track) if track.alive && track.mapped && next.connected => {
                                track.presentation.attach_to_scheduled(job.timer_token, cid)
                            },
                            _ => {
                                mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                                Ok(())
                            },
                        };
                        if let Err(cid) = attach_res {
                            // Timer already fired while Phase-B encode ran -> present immediately!
                            next.saw_timer_before_encode_done = true;
                            deliver_presentation(&mut next, job.surface_id, cid);
                        }
                    }
                } else {
                    // Off-thread encode failed before socket write: cancel credit & discard feedback!
                    next.saw_encode_cancel = true;
                    next.backpressure.cancel_seq(job.frame_seq);
                    next.pending_acks.remove(&job.frame_seq);
                    next.pending_timers
                        .remove(&(job.surface_id, job.timer_token));
                    if let Some(track) = next.surfaces.get_mut(&job.surface_id) {
                        let _ = track.presentation.take_scheduled(job.timer_token);
                    }
                    if let Some(cid) = job.commit_id {
                        mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                    }
                }
                flush_deferred_if_ready(&mut next);
            },
            BpAction::FrameAck(seq) => {
                next.pending_acks.remove(&seq);
                let now = instant_for_tick(next.tick);
                let _outcome: AckOutcome = next.backpressure.ack(seq, now);
                flush_deferred_if_ready(&mut next);
            },
            BpAction::TimerFire(sid, token) => {
                next.pending_timers.remove(&(sid, token));
                if let Some(Some(cid)) = next
                    .surfaces
                    .get_mut(&sid)
                    .and_then(|track| track.presentation.take_scheduled(token))
                {
                    deliver_presentation(&mut next, sid, cid);
                }
            },
            BpAction::SetPaused(sid, paused) => {
                let track = next.surfaces.get_mut(&sid)?;
                track.paused = paused;
                if !paused {
                    let has_deferred_fb = track.presentation.take_deferred();
                    if let Some(def) = has_deferred_fb {
                        // Put back and defer into backpressure so `flush_deferred_if_ready` dispatches it.
                        next.surfaces
                            .get_mut(&sid)
                            .unwrap()
                            .presentation
                            .replace_deferred(Some(def.feedback), def.ready_at);
                        next.backpressure.defer(sid);
                    } else {
                        let held = std::mem::take(
                            &mut next.surfaces.get_mut(&sid).unwrap().held_frame_callbacks,
                        );
                        fire_frame_callbacks(&mut next, held);
                    }
                    flush_deferred_if_ready(&mut next);
                }
            },
            BpAction::SetLocked(locked) => {
                next.session_locked = locked;
                if !locked {
                    for sid in [S1, S2] {
                        let resume_fb = next
                            .surfaces
                            .get_mut(&sid)
                            .filter(|t| t.alive && t.mapped && !t.paused)
                            .and_then(|t| t.presentation.take_deferred());
                        if let Some(def) = resume_fb {
                            next.surfaces
                                .get_mut(&sid)
                                .unwrap()
                                .presentation
                                .replace_deferred(Some(def.feedback), def.ready_at);
                            next.backpressure.defer(sid);
                        } else if next
                            .surfaces
                            .get(&sid)
                            .is_some_and(|t| t.alive && !t.paused)
                        {
                            let held = std::mem::take(
                                &mut next.surfaces.get_mut(&sid).unwrap().held_frame_callbacks,
                            );
                            fire_frame_callbacks(&mut next, held);
                        }
                    }
                    flush_deferred_if_ready(&mut next);
                }
            },
            BpAction::Unmap(sid) => {
                next.backpressure.remove_deferred(sid);
                // Matches production `discard_in_flight_shadow_for` discarding
                // in-flight presentation feedback on unmap.
                if let Some(job) = next.encode_in_flight.as_mut()
                    && job.surface_id == sid
                    && let Some(cid) = job.commit_id.take()
                {
                    mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                }
                let (discarded, held) = {
                    let track = next.surfaces.get_mut(&sid)?;
                    track.mapped = false;
                    (
                        track.presentation.drain_all(),
                        std::mem::take(&mut track.held_frame_callbacks),
                    )
                };
                for cid in discarded {
                    mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                }
                next.pending_timers.retain(|&(s, _)| s != sid);
                fire_frame_callbacks(&mut next, held);
            },
            BpAction::Destroy(sid) => {
                next.backpressure.remove_deferred(sid);
                next.pacer.on_surface_destroyed(sid);
                if let Some(job) = next.encode_in_flight.as_mut()
                    && job.surface_id == sid
                    && let Some(cid) = job.commit_id.take()
                {
                    mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                }
                let (discarded, held) = {
                    let track = next.surfaces.get_mut(&sid)?;
                    track.alive = false;
                    track.mapped = false;
                    track.paused = false;
                    (
                        track.presentation.drain_all(),
                        std::mem::take(&mut track.held_frame_callbacks),
                    )
                };
                for cid in discarded {
                    mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                }
                next.pending_timers.retain(|&(s, _)| s != sid);
                fire_frame_callbacks(&mut next, held);
            },
            BpAction::Disconnect => {
                next.connected = false;
                next.session_locked = false;
                next.backpressure = FrameBackpressure::new(MAX_IN_FLIGHT);
                next.pending_acks.clear();
                next.pending_timers.clear();
                if let Some(job) = next.encode_in_flight.as_mut()
                    && let Some(cid) = job.commit_id.take()
                {
                    mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                }
                let mut all_discarded = Vec::new();
                let mut all_held = Vec::new();
                for track in next.surfaces.values_mut() {
                    track.paused = false;
                    all_discarded.extend(track.presentation.drain_all());
                    all_held.extend(std::mem::take(&mut track.held_frame_callbacks));
                }
                for cid in all_discarded {
                    mark_feedback(&mut next, cid, FeedbackOutcome::Discarded);
                }
                fire_frame_callbacks(&mut next, all_held);
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("in_flight_within_credit_cap", |_, s| {
                s.backpressure.in_flight_count() <= s.backpressure.max_in_flight()
            }),
            Property::<Self>::always("no_credit_leak_when_wire_and_encode_idle", |_, s| {
                !(s.encode_in_flight.is_none() && s.pending_acks.is_empty())
                    || s.backpressure.in_flight_count() == 0
            }),
            Property::<Self>::always("monotonic_presentation_ge_frame_callback", |_, s| {
                !s.timestamp_violation
            }),
            Property::<Self>::always("no_double_feedback_resolution", |_, s| !s.double_resolution),
            Property::<Self>::always("quiescent_terminal_has_zero_withheld_callbacks", |_, s| {
                if !is_quiescent_terminal(s) {
                    return true;
                }
                s.backpressure.in_flight_count() == 0
                    && s.frame_cb_resolved.values().all(|&done| done)
                    && s.feedback_outcomes
                        .values()
                        .all(|&o| o != FeedbackOutcome::Pending)
            }),
            Property::<Self>::eventually("all_callbacks_eventually_resolve", |_, s| {
                is_quiescent_terminal(s)
                    && s.backpressure.in_flight_count() == 0
                    && s.frame_cb_resolved.values().all(|&done| done)
                    && s.feedback_outcomes
                        .values()
                        .all(|&o| o != FeedbackOutcome::Pending)
            }),
            Property::<Self>::sometimes("reaches_fast_ack_before_encode_done", |_, s| {
                s.saw_fast_ack_before_encode_done
            }),
            Property::<Self>::sometimes("reaches_timer_before_encode_done", |_, s| {
                s.saw_timer_before_encode_done
            }),
            Property::<Self>::sometimes("reaches_encode_cancel_without_credit_leak", |_, s| {
                s.saw_encode_cancel && s.backpressure.in_flight_count() == 0
            }),
        ]
    }
}

pub(crate) fn run() {
    let states = run_bfs_model(
        "model_4_backpressure_and_presentation",
        BackpressurePresentationModel,
    );
    assert!(states > 500, "model must explore non-trivial state space");
}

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

//! Model 3: Two-endpoint [`SelectionCoordinator`] convergence & anti-echo +
//! 1:1 drag-and-drop grab lifecycle ([`ServerDndGrabState`] +
//! [`HostDndDragSlot`]).
//!
//! Runs two exhaustive BFS checks so selection and DnD state spaces stay
//! orthogonal and fast in debug builds while verifying every async channel
//! reordering, compositor echo, lock/unlock, surface-destroy, and disconnect
//! interleaving.

use std::collections::BTreeSet;
use std::hash::Hash;

use stateright::Model;
use stateright::Property;
use wprs_proto::selection::ApplyPeerOutcome;
use wprs_proto::selection::ClearOutcome;
use wprs_proto::selection::SelectionCoordinator;
use wprs_proto::selection::SelectionOwner;
use wprs_proto::selection::SetLocalOutcome;
use wprs_proto::selection::is_echo_offer;
use wprs_proto::selection::strip_echo_marker;
use wprs_proto::selection::with_echo_marker;
use wprs_proto::serialization::wayland::SelectionId;
use wprs_proto::serialization::wayland::SelectionKind;
use wprs_proto::serialization::wayland::SelectionMessage;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprsc::client::xdg_toplevel_drag::HostDndDragSlot;
use wprsd::server::dnd_lifecycle::DndEnterDecision;
use wprsd::server::dnd_lifecycle::ServerDndGrabState;
use wprsd::server::dnd_lifecycle::StartDragDecision;

use crate::run_bfs_model;

// ============================================================================
// Model 3A: Two-endpoint SelectionCoordinator over async reordering channels
// ============================================================================

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct WireOffer {
    selection_id: SelectionId,
    /// `None` encodes a clear (`mime_types = []`); `Some(v)` encodes `["text/plain", tag]`.
    payload: Option<u8>,
}

impl WireOffer {
    fn from_message(msg: SelectionMessage) -> Self {
        let SelectionMessage::Offer {
            selection_id,
            mime_types,
            ..
        } = msg
        else {
            unreachable!("expected SelectionMessage::Offer");
        };
        let payload = mime_types.first().and_then(|s| s.parse::<u8>().ok());
        Self {
            selection_id,
            payload,
        }
    }

    fn mime_types(&self) -> Vec<String> {
        match self.payload {
            Some(v) => vec![v.to_string()],
            None => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
enum SelectionC2S {
    Offer(WireOffer),
    SessionLocked(bool),
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct SelectionModelState {
    connected: bool,
    client_locked: bool,
    server_locked: bool,
    /// Real production `SelectionCoordinator` on `wprsd`.
    server: SelectionCoordinator<u8, u8>,
    /// Real production `SelectionCoordinator` on `wprsc`.
    client: SelectionCoordinator<u8, u8>,
    /// Async channels (`server -> client` and `client -> server`), with
    /// `SessionLocked` carried on the same ordered `c2s` stream as offers while
    /// adjacent offers may still reorder to test stale-generation rejection.
    s2c: Vec<WireOffer>,
    c2s: Vec<SelectionC2S>,
    /// Simulated host compositor echo when `wprsc` publishes a peer source
    /// marked with `with_echo_marker`.
    pending_host_echo: Option<Vec<String>>,
    /// Highest applied peer generation on each endpoint to verify no stale
    /// generation ever overwrites a newer one.
    max_peer_id_on_server: u64,
    max_peer_id_on_client: u64,
    echo_loop_detected: bool,
    stale_overwrite_detected: bool,
    writes_left: u8,
    lock_toggles_left: u8,
    disconnects_left: u8,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum SelectionAction {
    ServerLocalSet(u8),
    ServerLocalClear,
    ClientLocalSet(u8),
    ClientLocalClear,
    DeliverS2C(usize),
    DeliverC2S(usize),
    DeliverHostEcho,
    ClientSetLocked(bool),
    Disconnect,
    Reconnect,
}

struct SelectionModel {
    /// When `false`, each direction (`s2c`, `c2s`) delivers strictly FIFO while
    /// both directions race asynchronously (matching `wprs`'s ordered stream
    /// transports). When `true`, contiguous `Offer`s may also deliver out of
    /// order to exhaustively test `IgnoredStale` generation guards.
    allow_offer_reordering: bool,
}

fn slot_payload(owner: &SelectionOwner<u8, u8>) -> Option<u8> {
    match owner {
        SelectionOwner::Empty => None,
        SelectionOwner::Local { handle, .. } | SelectionOwner::Peer { handle, .. } => Some(*handle),
    }
}

impl Model for SelectionModel {
    type State = SelectionModelState;
    type Action = SelectionAction;

    fn init_states(&self) -> Vec<Self::State> {
        vec![SelectionModelState {
            connected: true,
            client_locked: false,
            server_locked: false,
            server: SelectionCoordinator::new(),
            client: SelectionCoordinator::new(),
            s2c: Vec::new(),
            c2s: Vec::new(),
            pending_host_echo: None,
            max_peer_id_on_server: 0,
            max_peer_id_on_client: 0,
            echo_loop_detected: false,
            stale_overwrite_detected: false,
            writes_left: 3,
            lock_toggles_left: 1,
            disconnects_left: 1,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if !state.connected {
            actions.push(SelectionAction::Reconnect);
            return;
        }
        // Deliver `s2c`: FIFO in stream mode, or any offer in reordering mode.
        if !state.s2c.is_empty() {
            let limit = if self.allow_offer_reordering {
                state.s2c.len()
            } else {
                1
            };
            for i in 0..limit {
                actions.push(SelectionAction::DeliverS2C(i));
            }
        }
        // Deliver `c2s`: `SessionLocked` acts as an ordered barrier; contiguous
        // `Offer`s ahead of any barrier deliver FIFO (or out-of-order in
        // reordering mode).
        for (i, msg) in state.c2s.iter().enumerate() {
            match msg {
                SelectionC2S::Offer(_) => {
                    actions.push(SelectionAction::DeliverC2S(i));
                    if !self.allow_offer_reordering {
                        break;
                    }
                },
                SelectionC2S::SessionLocked(_) => {
                    if i == 0 {
                        actions.push(SelectionAction::DeliverC2S(0));
                    }
                    break;
                },
            }
        }
        if state.pending_host_echo.is_some() {
            actions.push(SelectionAction::DeliverHostEcho);
        }

        if state.writes_left > 0 && state.s2c.len() < 2 && state.c2s.len() < 2 {
            actions.push(SelectionAction::ServerLocalSet(1));
            actions.push(SelectionAction::ClientLocalSet(2));
            if matches!(
                state.server.slot(SelectionKind::Clipboard),
                SelectionOwner::Local { .. }
            ) {
                actions.push(SelectionAction::ServerLocalClear);
            }
            if matches!(
                state.client.slot(SelectionKind::Clipboard),
                SelectionOwner::Local { .. }
            ) {
                actions.push(SelectionAction::ClientLocalClear);
            }
        }

        let has_pending_lock = state
            .c2s
            .iter()
            .any(|m| matches!(m, SelectionC2S::SessionLocked(_)));
        if state.client_locked && !has_pending_lock {
            actions.push(SelectionAction::ClientSetLocked(false));
        } else if !state.client_locked && state.lock_toggles_left > 0 && !has_pending_lock {
            actions.push(SelectionAction::ClientSetLocked(true));
        }

        if state.disconnects_left > 0 {
            actions.push(SelectionAction::Disconnect);
        }
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            SelectionAction::ServerLocalSet(val) => {
                next.writes_left -= 1;
                let suppressed = !next.connected || next.server_locked;
                if let SetLocalOutcome::Updated { outbound_offer, .. } = next.server.set_local(
                    SelectionKind::Clipboard,
                    vec![val.to_string()],
                    None,
                    val,
                    suppressed,
                ) && let Some(msg) = outbound_offer
                {
                    next.s2c.push(WireOffer::from_message(msg));
                }
            },
            SelectionAction::ServerLocalClear => {
                next.writes_left -= 1;
                let suppressed = !next.connected || next.server_locked;
                if let ClearOutcome::Cleared { outbound_offer, .. } =
                    next.server
                        .clear_local_if(SelectionKind::Clipboard, suppressed, |_| true)
                    && let Some(msg) = outbound_offer
                {
                    next.s2c.push(WireOffer::from_message(msg));
                }
            },
            SelectionAction::ClientLocalSet(val) => {
                next.writes_left -= 1;
                let suppressed = !next.connected || next.client_locked;
                if let SetLocalOutcome::Updated { outbound_offer, .. } = next.client.set_local(
                    SelectionKind::Clipboard,
                    vec![val.to_string()],
                    None,
                    val,
                    suppressed,
                ) && let Some(msg) = outbound_offer
                {
                    next.c2s
                        .push(SelectionC2S::Offer(WireOffer::from_message(msg)));
                }
            },
            SelectionAction::ClientLocalClear => {
                next.writes_left -= 1;
                let suppressed = !next.connected || next.client_locked;
                if let ClearOutcome::Cleared { outbound_offer, .. } =
                    next.client
                        .clear_local_if(SelectionKind::Clipboard, suppressed, |_| true)
                    && let Some(msg) = outbound_offer
                {
                    next.c2s
                        .push(SelectionC2S::Offer(WireOffer::from_message(msg)));
                }
            },
            SelectionAction::DeliverS2C(idx) => {
                let offer = next.s2c.remove(idx);
                let prev_max = next.max_peer_id_on_client;
                let mimes = offer.mime_types();
                let outcome = next.client.apply_peer_offer(
                    SelectionKind::Clipboard,
                    offer.selection_id,
                    mimes.clone(),
                    next.client_locked,
                    |_| Some(offer.payload.unwrap_or(0)),
                );
                match outcome {
                    ApplyPeerOutcome::Applied { outbound_clear, .. } => {
                        if offer.selection_id.0 < prev_max {
                            next.stale_overwrite_detected = true;
                        }
                        next.max_peer_id_on_client = prev_max.max(offer.selection_id.0);
                        if let Some(clear_msg) = outbound_clear {
                            next.c2s
                                .push(SelectionC2S::Offer(WireOffer::from_message(clear_msg)));
                        }
                        // Host compositor immediately sees `with_echo_marker` on the
                        // published peer source and may echo it back to `wprsc`.
                        next.pending_host_echo = Some(with_echo_marker(&mimes));
                    },
                    ApplyPeerOutcome::ClearedPeer { .. } => {
                        if offer.selection_id.0 < prev_max {
                            next.stale_overwrite_detected = true;
                        }
                        next.max_peer_id_on_client = prev_max.max(offer.selection_id.0);
                    },
                    ApplyPeerOutcome::IgnoredStale
                    | ApplyPeerOutcome::IgnoredLocked
                    | ApplyPeerOutcome::NoChange
                    | ApplyPeerOutcome::BackendUnavailable => {},
                }
            },
            SelectionAction::DeliverC2S(idx) => match next.c2s.remove(idx) {
                SelectionC2S::Offer(offer) => {
                    let prev_max = next.max_peer_id_on_server;
                    let mimes = offer.mime_types();
                    let outcome = next.server.apply_peer_offer(
                        SelectionKind::Clipboard,
                        offer.selection_id,
                        mimes,
                        next.server_locked,
                        |_| Some(offer.payload.unwrap_or(0)),
                    );
                    match outcome {
                        ApplyPeerOutcome::Applied { outbound_clear, .. } => {
                            if offer.selection_id.0 < prev_max {
                                next.stale_overwrite_detected = true;
                            }
                            next.max_peer_id_on_server = prev_max.max(offer.selection_id.0);
                            if let Some(clear_msg) = outbound_clear {
                                next.s2c.push(WireOffer::from_message(clear_msg));
                            }
                        },
                        ApplyPeerOutcome::ClearedPeer { .. } => {
                            if offer.selection_id.0 < prev_max {
                                next.stale_overwrite_detected = true;
                            }
                            next.max_peer_id_on_server = prev_max.max(offer.selection_id.0);
                        },
                        ApplyPeerOutcome::IgnoredStale
                        | ApplyPeerOutcome::IgnoredLocked
                        | ApplyPeerOutcome::NoChange
                        | ApplyPeerOutcome::BackendUnavailable => {},
                    }
                },
                SelectionC2S::SessionLocked(locked) => {
                    next.server_locked = locked;
                    if locked {
                        let _ = next.server.clear_all_peer();
                    } else {
                        for msg in next.server.resync_local_offers() {
                            next.s2c.push(WireOffer::from_message(msg));
                        }
                    }
                },
            },
            SelectionAction::DeliverHostEcho => {
                let echoed_mimes = next.pending_host_echo.take()?;
                // Feed the echoed offer through real `SelectionCoordinator::set_local`
                // and verify it suppresses the echo cleanly without mutating ownership.
                let outcome = next.client.set_local(
                    SelectionKind::Clipboard,
                    echoed_mimes.clone(),
                    None,
                    99,
                    next.client_locked,
                );
                if matches!(outcome, SetLocalOutcome::IgnoredEcho) && is_echo_offer(&echoed_mimes) {
                    let stripped = strip_echo_marker(echoed_mimes);
                    assert!(!is_echo_offer(&stripped));
                } else {
                    next.echo_loop_detected = true;
                }
            },
            SelectionAction::ClientSetLocked(locked) => {
                if locked {
                    next.lock_toggles_left -= 1;
                }
                next.client_locked = locked;
                next.c2s.push(SelectionC2S::SessionLocked(locked));
                if locked {
                    let _ = next.client.clear_all_peer();
                    next.pending_host_echo = None;
                } else {
                    for msg in next.client.resync_local_offers() {
                        next.c2s
                            .push(SelectionC2S::Offer(WireOffer::from_message(msg)));
                    }
                }
            },
            SelectionAction::Disconnect => {
                next.disconnects_left -= 1;
                next.connected = false;
                next.s2c.clear();
                next.c2s.clear();
                next.pending_host_echo = None;
                let _ = next.client.clear_all_peer();
                let _ = next.server.clear_all_peer();
                next.client.reset_peer_generations();
                next.server.reset_peer_generations();
                next.max_peer_id_on_client = 0;
                next.max_peer_id_on_server = 0;
            },
            SelectionAction::Reconnect => {
                next.connected = true;
                next.server_locked = next.client_locked;
                if !next.client_locked {
                    for msg in next.client.resync_local_offers() {
                        next.c2s
                            .push(SelectionC2S::Offer(WireOffer::from_message(msg)));
                    }
                    for msg in next.server.resync_local_offers() {
                        next.s2c.push(WireOffer::from_message(msg));
                    }
                }
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        let mut props = vec![
            Property::<Self>::always("no_echo_ping_pong_loop", |_, s| !s.echo_loop_detected),
            Property::<Self>::always("no_stale_generation_overwrite", |_, s| {
                !s.stale_overwrite_detected
            }),
            Property::<Self>::always("zero_leaked_peer_selection_when_disconnected", |_, s| {
                if s.connected {
                    return true;
                }
                !matches!(
                    s.server.slot(SelectionKind::Clipboard),
                    SelectionOwner::Peer { .. }
                ) && !matches!(
                    s.client.slot(SelectionKind::Clipboard),
                    SelectionOwner::Peer { .. }
                )
            }),
            Property::<Self>::always(
                "zero_leaked_peer_selection_when_quiescent_locked",
                |_, s| {
                    if !(s.client_locked && s.server_locked && s.s2c.is_empty() && s.c2s.is_empty())
                    {
                        return true;
                    }
                    !matches!(
                        s.server.slot(SelectionKind::Clipboard),
                        SelectionOwner::Peer { .. }
                    ) && !matches!(
                        s.client.slot(SelectionKind::Clipboard),
                        SelectionOwner::Peer { .. }
                    )
                },
            ),
            Property::<Self>::always(
                "deterministic_ownership_convergence_on_quiescence",
                |model, s| {
                    if !s.connected
                        || s.client_locked
                        || s.server_locked
                        || !s.s2c.is_empty()
                        || !s.c2s.is_empty()
                    {
                        return true;
                    }
                    let srv = s.server.slot(SelectionKind::Clipboard);
                    let cli = s.client.slot(SelectionKind::Clipboard);
                    match (srv, cli) {
                        (SelectionOwner::Empty, SelectionOwner::Empty) => true,
                        (
                            SelectionOwner::Local {
                                selection_id: lid, ..
                            },
                            SelectionOwner::Peer {
                                selection_id: pid, ..
                            },
                        )
                        | (
                            SelectionOwner::Peer {
                                selection_id: pid, ..
                            },
                            SelectionOwner::Local {
                                selection_id: lid, ..
                            },
                        ) => lid == pid && slot_payload(srv) == slot_payload(cli),
                        // Under artificial out-of-order delivery, a clear jumping ahead of its
                        // own preceding offer can drop the offer as stale leaving `(Local, Empty)`
                        // — still zero dead `Peer` pointers! Under ordered streams
                        // (`!allow_offer_reordering`), even `(Local, Empty)` is impossible.
                        (SelectionOwner::Local { .. }, SelectionOwner::Empty)
                        | (SelectionOwner::Empty, SelectionOwner::Local { .. })
                            if model.allow_offer_reordering =>
                        {
                            true
                        },
                        _ => false,
                    }
                },
            ),
            Property::<Self>::sometimes("reaches_cross_endpoint_peer_ownership", |_, s| {
                matches!(
                    s.client.slot(SelectionKind::Clipboard),
                    SelectionOwner::Peer { .. }
                ) || matches!(
                    s.server.slot(SelectionKind::Clipboard),
                    SelectionOwner::Peer { .. }
                )
            }),
            Property::<Self>::sometimes("reaches_post_unlock_resync", |_, s| {
                s.lock_toggles_left == 0 && !s.client_locked && !s.server_locked
            }),
        ];
        if self.allow_offer_reordering {
            props.push(Property::<Self>::sometimes(
                "reaches_stale_reordered_offer_rejection",
                |_, s| {
                    s.s2c
                        .iter()
                        .any(|o| o.selection_id.0 < s.max_peer_id_on_client)
                        || s.c2s.iter().any(|m| {
                            matches!(m, SelectionC2S::Offer(o) if o.selection_id.0 < s.max_peer_id_on_server)
                        })
                },
            ));
        }
        props
    }
}

// ============================================================================
// Model 3B: 1:1 DnD Grab Lifecycle (ServerDndGrabState + HostDndDragSlot)
// ============================================================================

const DND_S1: WlSurfaceId = WlSurfaceId(1);
const DND_S2: WlSurfaceId = WlSurfaceId(2);

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum DndS2C {
    StartDrag {
        source_id: u64,
        with_toplevel_drag: bool,
    },
    CancelDrag {
        source_id: u64,
    },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum DndC2S {
    DnDEnter { offer_id: u64, surface: WlSurfaceId },
    DnDMotion { offer_id: u64 },
    DnDLeave { offer_id: u64 },
    DnDDrop { offer_id: u64 },
    DnDDropPerformed { source_id: u64 },
    DnDFinished { source_id: u64 },
    DnDCancelled { source_id: u64 },
    SessionLocked(bool),
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct DndModelState {
    connected: bool,
    client_locked: bool,
    server_locked: bool,
    live_surfaces: BTreeSet<WlSurfaceId>,
    /// Real production `ServerDndGrabState` on `wprsd`.
    server_dnd: ServerDndGrabState<WlSurfaceId>,
    /// Real production `HostDndDragSlot` on `wprsc` (`active_meta` hashed canonically).
    client_slot: HostDndDragSlot<u64, u64>,
    client_active_offer: Option<(u64, WlSurfaceId)>,
    next_source_id: u64,
    next_offer_id: u64,
    s2c: Vec<DndS2C>,
    c2s: Vec<DndC2S>,
    ops_left: u8,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum DndAction {
    RemoteStartDrag { with_toplevel_drag: bool },
    RemoteDestroySource,
    HostDragEnter(WlSurfaceId),
    HostDragMotion,
    HostDragLeave,
    HostDragDrop,
    HostSourceDropPerformed,
    HostSourceFinishOrCancel { finished: bool },
    DestroyTargetSurface(WlSurfaceId),
    DeliverS2C(usize),
    DeliverC2S(usize),
    ClientSetLocked(bool),
    Disconnect,
}

struct DndGrabModel;

impl Model for DndGrabModel {
    type State = DndModelState;
    type Action = DndAction;

    fn init_states(&self) -> Vec<Self::State> {
        vec![DndModelState {
            connected: true,
            client_locked: false,
            server_locked: false,
            live_surfaces: BTreeSet::from([DND_S1, DND_S2]),
            server_dnd: ServerDndGrabState::new(),
            client_slot: HostDndDragSlot::new(),
            client_active_offer: None,
            next_source_id: 1,
            next_offer_id: 1,
            s2c: Vec::new(),
            c2s: Vec::new(),
            ops_left: 5,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if !state.connected {
            return;
        }
        for i in 0..state.s2c.len() {
            actions.push(DndAction::DeliverS2C(i));
        }
        for i in 0..state.c2s.len() {
            actions.push(DndAction::DeliverC2S(i));
        }
        if state.ops_left == 0 {
            actions.push(DndAction::Disconnect);
            return;
        }

        if state.s2c.len() < 2 {
            if !state.server_locked && state.next_source_id <= 2 {
                actions.push(DndAction::RemoteStartDrag {
                    with_toplevel_drag: true,
                });
            }
            if state.server_dnd.active_source().is_some() {
                actions.push(DndAction::RemoteDestroySource);
            }
        }

        if state.c2s.len() < 2 {
            if !state.client_locked {
                if state.next_offer_id <= 2 {
                    for &sid in &state.live_surfaces {
                        if state.client_active_offer.map(|(_, s)| s) != Some(sid) {
                            actions.push(DndAction::HostDragEnter(sid));
                        }
                    }
                }
                if state.client_active_offer.is_some() {
                    actions.push(DndAction::HostDragMotion);
                    actions.push(DndAction::HostDragLeave);
                    actions.push(DndAction::HostDragDrop);
                }
                if let Some(meta) = state.client_slot.active_meta() {
                    if !meta.dropped {
                        actions.push(DndAction::HostSourceDropPerformed);
                    }
                    actions.push(DndAction::HostSourceFinishOrCancel { finished: true });
                    actions.push(DndAction::HostSourceFinishOrCancel { finished: false });
                }
            }
            actions.push(DndAction::ClientSetLocked(!state.client_locked));
        }

        for &sid in &state.live_surfaces {
            actions.push(DndAction::DestroyTargetSurface(sid));
        }
        actions.push(DndAction::Disconnect);
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            DndAction::RemoteStartDrag { with_toplevel_drag } => {
                next.ops_left -= 1;
                let source_id = next.next_source_id;
                next.next_source_id += 1;
                match next.server_dnd.on_start_drag(source_id, next.server_locked) {
                    StartDragDecision::DeniedLocked => {},
                    StartDragDecision::Started {
                        replaced_source_id, ..
                    } => {
                        if let Some(old_id) = replaced_source_id {
                            next.s2c.push(DndS2C::CancelDrag { source_id: old_id });
                        }
                        next.s2c.push(DndS2C::StartDrag {
                            source_id,
                            with_toplevel_drag,
                        });
                    },
                }
            },
            DndAction::RemoteDestroySource => {
                next.ops_left -= 1;
                let source_id = next.server_dnd.active_source()?.source_id;
                let _ = next.server_dnd.on_source_destroyed(source_id);
                next.s2c.push(DndS2C::CancelDrag { source_id });
            },
            DndAction::HostDragEnter(surface) => {
                next.ops_left -= 1;
                if let Some((old_offer, _)) = next.client_active_offer.take() {
                    next.c2s.push(DndC2S::DnDLeave {
                        offer_id: old_offer,
                    });
                }
                let offer_id = next.next_offer_id;
                next.next_offer_id += 1;
                next.client_active_offer = Some((offer_id, surface));
                next.c2s.push(DndC2S::DnDEnter { offer_id, surface });
            },
            DndAction::HostDragMotion => {
                next.ops_left -= 1;
                let (offer_id, _) = next.client_active_offer?;
                next.c2s.push(DndC2S::DnDMotion { offer_id });
            },
            DndAction::HostDragLeave => {
                next.ops_left -= 1;
                let (offer_id, _) = next.client_active_offer.take()?;
                next.c2s.push(DndC2S::DnDLeave { offer_id });
            },
            DndAction::HostDragDrop => {
                next.ops_left -= 1;
                let (offer_id, _) = next.client_active_offer.take()?;
                next.c2s.push(DndC2S::DnDDrop { offer_id });
            },
            DndAction::HostSourceDropPerformed => {
                next.ops_left -= 1;
                let meta = next.client_slot.active_meta()?;
                if let Some(source_id) = next.client_slot.mark_dropped(|&sid| sid == meta.source_id)
                {
                    next.c2s.push(DndC2S::DnDDropPerformed { source_id });
                }
            },
            DndAction::HostSourceFinishOrCancel { finished } => {
                next.ops_left -= 1;
                let meta = next.client_slot.active_meta()?;
                if let Some(source_id) = next
                    .client_slot
                    .finish_matching(|&sid| sid == meta.source_id)
                {
                    if finished {
                        next.c2s.push(DndC2S::DnDFinished { source_id });
                    } else {
                        next.c2s.push(DndC2S::DnDCancelled { source_id });
                    }
                }
            },
            DndAction::DestroyTargetSurface(surface) => {
                next.ops_left -= 1;
                next.live_surfaces.remove(&surface);
                // Real Bug #3 fix: destroying the active incoming DnD surface releases ProxyDndGrab!
                let _ = next.server_dnd.on_incoming_surface_destroyed(surface);
                if next.client_active_offer.is_some_and(|(_, s)| s == surface) {
                    let (offer_id, _) = next.client_active_offer.take().unwrap();
                    next.c2s.push(DndC2S::DnDLeave { offer_id });
                }
            },
            DndAction::DeliverS2C(idx) => {
                let msg = next.s2c.remove(idx);
                match msg {
                    DndS2C::StartDrag {
                        source_id,
                        with_toplevel_drag,
                    } => {
                        if next.client_locked {
                            next.c2s.push(DndC2S::DnDCancelled { source_id });
                        } else {
                            next.client_slot.set(
                                source_id,
                                source_id,
                                with_toplevel_drag.then_some(source_id),
                                None,
                                false,
                            );
                        }
                    },
                    DndS2C::CancelDrag { source_id } => {
                        let _ = next.client_slot.cancel_by_id(source_id);
                    },
                }
            },
            DndAction::DeliverC2S(idx) => {
                let msg = next.c2s.remove(idx);
                match msg {
                    DndC2S::DnDEnter { offer_id, surface } => {
                        if next.live_surfaces.contains(&surface) {
                            // Real Bug #4 fix: `on_dnd_enter` rejects when `server_locked`!
                            match next.server_dnd.on_dnd_enter(
                                offer_id,
                                surface,
                                next.server_locked,
                            ) {
                                DndEnterDecision::IgnoredLocked
                                | DndEnterDecision::Entered { .. } => {},
                            }
                        }
                    },
                    DndC2S::DnDMotion { offer_id } => {
                        let _ = next.server_dnd.on_dnd_motion(offer_id);
                    },
                    DndC2S::DnDLeave { offer_id } => {
                        let _ = next.server_dnd.on_dnd_leave(offer_id);
                    },
                    DndC2S::DnDDrop { offer_id } => {
                        let _ = next.server_dnd.on_dnd_drop(offer_id);
                    },
                    DndC2S::DnDDropPerformed { source_id } => {
                        let _ = next.server_dnd.on_source_drop_performed(source_id);
                    },
                    DndC2S::DnDFinished { source_id } | DndC2S::DnDCancelled { source_id } => {
                        let _ = next.server_dnd.on_source_finished_or_cancelled(source_id);
                    },
                    DndC2S::SessionLocked(locked) => {
                        next.server_locked = locked;
                        if locked {
                            // Real Bug #4 fix: clears both undropped source AND incoming DnD + grab!
                            let _ = next.server_dnd.on_session_locked();
                        }
                    },
                }
            },
            DndAction::ClientSetLocked(locked) => {
                next.ops_left -= 1;
                next.client_locked = locked;
                next.c2s.push(DndC2S::SessionLocked(locked));
                if locked {
                    if let Some(source_id) = next.client_slot.take_undropped() {
                        next.c2s.push(DndC2S::DnDCancelled { source_id });
                    }
                    if let Some((offer_id, _)) = next.client_active_offer.take() {
                        next.c2s.push(DndC2S::DnDLeave { offer_id });
                    }
                }
            },
            DndAction::Disconnect => {
                next.connected = false;
                next.s2c.clear();
                next.c2s.clear();
                let _ = next.server_dnd.on_disconnect();
                next.client_slot.clear();
                next.client_active_offer = None;
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("proxy_grab_invariant_always_holds", |_, s| {
                s.server_dnd.check_invariant()
            }),
            Property::<Self>::always("zero_stuck_dnd_grab_on_quiescent_lock", |_, s| {
                if !(s.client_locked && s.server_locked && s.s2c.is_empty() && s.c2s.is_empty()) {
                    return true;
                }
                !s.server_dnd.is_proxy_grab_active()
                    && s.server_dnd.active_incoming().is_none()
                    && !s.server_dnd.has_undropped_source()
                    && s.client_active_offer.is_none()
                    && !s
                        .client_slot
                        .active_meta()
                        .is_some_and(|meta| !meta.dropped)
            }),
            Property::<Self>::always("zero_stuck_dnd_grab_on_disconnect", |_, s| {
                if s.connected {
                    return true;
                }
                s.server_dnd.is_idle()
                    && !s.client_slot.is_active()
                    && s.client_active_offer.is_none()
            }),
            Property::<Self>::always("no_incoming_dnd_on_destroyed_surface", |_, s| {
                s.server_dnd
                    .active_incoming()
                    .is_none_or(|inc| s.live_surfaces.contains(&inc.surface))
            }),
            Property::<Self>::sometimes("reaches_self_drag_drop_lifecycle", |_, s| {
                s.server_dnd.active_source().is_some_and(|src| src.dropped)
                    && !s.server_dnd.is_proxy_grab_active()
            }),
            Property::<Self>::sometimes("reaches_surface_destroy_during_incoming_drag", |_, s| {
                s.live_surfaces.len() < 2 && !s.server_dnd.is_proxy_grab_active()
            }),
        ]
    }
}

pub(crate) fn run_selection() {
    let fifo_states = run_bfs_model(
        "model_3a_selection_fifo_convergence",
        SelectionModel {
            allow_offer_reordering: false,
        },
    );
    assert!(
        fifo_states > 500,
        "FIFO selection model must explore non-trivial state space"
    );
    let reordered_states = run_bfs_model(
        "model_3a_selection_reordered_stale_guard",
        SelectionModel {
            allow_offer_reordering: true,
        },
    );
    assert!(
        reordered_states > 500,
        "reordered selection model must explore non-trivial state space"
    );
}

pub(crate) fn run_dnd() {
    let states = run_bfs_model("model_3b_dnd_grab_lifecycle", DndGrabModel);
    assert!(states > 500, "model must explore non-trivial state space");
}

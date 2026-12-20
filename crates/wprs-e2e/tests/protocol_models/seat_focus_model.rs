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

//! Model 2: Seat focus, grabs, and input-capture teardown.
//!
//! Executes real production cores (`SeatFocusState`, `LocalGrabOverrideTracker`,
//! `ClientKeyboardShortcutsInhibitState`, `KeyboardShortcutsInhibitRegistry`,
//! `ClientPointerConstraintState`, `PointerConstraintRegistry`,
//! `HostTextInputTracker`, `TextInputRegistry`, `TouchTracker`,
//! `ServerTouchTracker`) over asynchronous reordering channels against
//! [`WaylandHostOracle`], including session-lock key/button release, popup
//! destroy focus transfer without dropping held keys, and intra-frame
//! `Leave`+`Enter` pointer button preservation.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::hash::Hash;
use std::hash::Hasher;

use stateright::Model;
use stateright::Property;
use wprs_e2e::wayland_oracle::WaylandHostOracle;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitEvent;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::PointerConstraintRequest;
use wprs_protocol::serialization::wayland::TextInputCommitAction;
use wprs_protocol::serialization::wayland::TextInputEvent;
use wprs_protocol::serialization::wayland::TextInputId;
use wprs_protocol::serialization::wayland::TextInputRequest;
use wprs_protocol::serialization::wayland::TextInputStateUpdate;
use wprs_protocol::serialization::wayland::TouchEvent;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprsc::client::keyboard_shortcuts_inhibit::ClientKeyboardShortcutsInhibitState;
use wprsc::client::keyboard_shortcuts_inhibit::SetInhibitedOutcome;
use wprsc::client::pointer_constraints::ClientPointerConstraintState;
use wprsc::client::pointer_constraints::HostInactiveOutcome;
use wprsc::client::pointer_constraints::UpsertCreateOutcome;
use wprsc::client::text_input::HostTextInputTracker;
use wprsc::client::touch::TouchTracker;
use wprsc::client::ungrab_chord::LocalGrabOverride;
use wprsc::client::ungrab_chord::LocalGrabOverrideTracker;
use wprsd::server::seat_focus::SeatFocusState;
use wprsd::server::smithay_handlers::keyboard_shortcuts_inhibit::KeyboardShortcutsInhibitRegistry;
use wprsd::server::smithay_handlers::keyboard_shortcuts_inhibit::KeyboardShortcutsInhibitorHandle;
use wprsd::server::smithay_handlers::pointer_constraints::PointerConstraintRegistry;
use wprsd::server::smithay_handlers::text_input::TextInputRegistry;
use wprsd::server::touch::ServerTouchTracker;

use crate::run_bfs_model;

const C1: ClientId = ClientId(1);
const C2: ClientId = ClientId(2);
const S1_ID: WlSurfaceId = WlSurfaceId(1);
const S2_ID: WlSurfaceId = WlSurfaceId(2);
const CS1: ClientSurface = ClientSurface {
    client: C1,
    surface: S1_ID,
};
const CS2: ClientSurface = ClientSurface {
    client: C2,
    surface: S2_ID,
};
const HOST_SEAT: u8 = 1;
const HOST_POINTER: u8 = 1;
const HOST_TOUCH: u8 = 1;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum ClientToServerMsg {
    KeyboardEnter(WlSurfaceId),
    KeyboardLeave,
    PointerEnter(WlSurfaceId),
    PointerLeave {
        surface: WlSurfaceId,
        preserve_buttons: bool,
    },
    TouchDown(WlSurfaceId),
    TouchUp,
    TouchCancel,
    ConstraintEvent {
        id: PointerConstraintId,
        active: bool,
    },
    ShortcutsEvent {
        surface: ClientSurface,
        active: bool,
    },
    TextInputEnter(ClientSurface),
    TextInputLeave(ClientSurface),
    SessionLocked(bool),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum ServerToClientMsg {
    ConstraintCreate {
        id: PointerConstraintId,
        surface: ClientSurface,
        lifetime: PointerConstraintLifetime,
    },
    ConstraintDestroy(PointerConstraintId),
    ShortcutsSet {
        surface: ClientSurface,
        inhibit: bool,
    },
    TextInputCommit {
        id: TextInputId,
        surface: ClientSurface,
        serial: u32,
        enable: bool,
    },
    TextInputDeactivate(TextInputId),
}

#[derive(Debug, Clone, PartialEq)]
struct SeatFocusModelState {
    connected: bool,
    client_locked: bool,
    server_locked: bool,
    live_surfaces: BTreeSet<WlSurfaceId>,
    // Server (`wprsd`) real production cores:
    seat_focus: SeatFocusState,
    server_constraints: PointerConstraintRegistry<u8>,
    server_shortcuts: KeyboardShortcutsInhibitRegistry<u8, u8>,
    server_inhibitor_handles: BTreeMap<WlSurfaceId, KeyboardShortcutsInhibitorHandle>,
    server_text_input: TextInputRegistry<u8>,
    server_text_input_ids: BTreeMap<u64, TextInputId>,
    server_touch: ServerTouchTracker<ClientId, WlSurfaceId, u8>,
    // Client (`wprsc`) real production cores:
    local_overrides: LocalGrabOverrideTracker,
    client_constraints: ClientPointerConstraintState<u8>,
    client_materialized_constraints: BTreeSet<PointerConstraintId>,
    client_shortcuts: ClientKeyboardShortcutsInhibitState<u8, u8>,
    client_text_input: HostTextInputTracker<u32>,
    client_touch: TouchTracker<u8>,
    // Async reordering wire queues:
    c2s: Vec<ClientToServerMsg>,
    s2c: Vec<ServerToClientMsg>,
    // Host-side seat balance oracle:
    oracle: WaylandHostOracle,
    // Small canonical budgets keeping BFS fast in debug builds:
    ops_left: u8,
    creates_left: u8,
}

impl Eq for SeatFocusModelState {}

impl Hash for SeatFocusModelState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.connected.hash(state);
        self.client_locked.hash(state);
        self.server_locked.hash(state);
        self.live_surfaces.hash(state);
        self.seat_focus.hash(state);
        self.server_constraints.live_entries_sorted().hash(state);
        self.server_shortcuts.inhibited_surface_count().hash(state);
        self.server_shortcuts
            .active_inhibitor_surfaces_sorted()
            .hash(state);
        self.server_inhibitor_handles.hash(state);
        self.server_text_input.focused_surface().hash(state);
        self.server_text_input.active_text_input().hash(state);
        self.server_text_input.entry_states_sorted().hash(state);
        self.server_touch.active_slots_sorted().hash(state);
        self.local_overrides.entries_sorted().hash(state);
        self.client_constraints.live_ids_sorted().hash(state);
        for id in self.client_constraints.live_ids_sorted() {
            if let Some(entry) = self.client_constraints.get(id) {
                entry.surface.hash(state);
                entry.lifetime.hash(state);
                entry.active_pointer.hash(state);
            }
        }
        self.client_materialized_constraints.hash(state);
        for s in self.client_shortcuts.desired_surfaces_sorted() {
            s.hash(state);
            self.client_shortcuts.is_remote_desired(s).hash(state);
            self.client_shortcuts.has_proxy(s, &HOST_SEAT).hash(state);
            self.client_shortcuts.is_active(s).hash(state);
        }
        self.client_text_input.host_entered_surface().hash(state);
        self.client_text_input.forwarded_surface().hash(state);
        self.client_text_input.active_remote_id().hash(state);
        self.client_text_input.is_host_enabled().hash(state);
        self.client_touch.active_remote_ids_sorted().hash(state);
        self.c2s.hash(state);
        self.s2c.hash(state);
        self.oracle.hash(state);
        self.ops_left.hash(state);
        self.creates_left.hash(state);
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum SeatAction {
    HostKeyboardFocus(Option<WlSurfaceId>),
    HostPointerFocus(Option<WlSurfaceId>),
    HostPointerSameFrameTransfer(WlSurfaceId),
    HostTouchToggle(WlSurfaceId),
    RemoteCreateConstraint {
        cs: ClientSurface,
        lifetime: PointerConstraintLifetime,
    },
    RemoteCreateShortcutsInhibitor(ClientSurface),
    HostActivateConstraint(PointerConstraintId),
    HostDeactivateConstraint(PointerConstraintId),
    HostActivateShortcuts(ClientSurface),
    HostDeactivateShortcuts(ClientSurface),
    HostToggleEscapeChord(ClientSurface),
    HostTextInputFocus(Option<ClientSurface>),
    RemoteTextInputToggleEnable(ClientSurface),
    DeliverC2S(usize),
    DeliverS2C(usize),
    ToggleSessionLock(bool),
    DestroySurface {
        cs: ClientSurface,
        transfer_focus_to: Option<WlSurfaceId>,
    },
    Disconnect,
}

struct SeatFocusModel;

fn cs_for(id: WlSurfaceId) -> ClientSurface {
    if id == S1_ID { CS1 } else { CS2 }
}

fn oracle_apply_seat_keyboard_focus(oracle: &mut WaylandHostOracle, target: Option<WlSurfaceId>) {
    if let Some(prev) = oracle.keyboard_focus()
        && target.map(|s| s.0 as u32) != Some(prev)
    {
        let _ = oracle.seat_keyboard_leave(prev);
    }
    if let Some(next_id) = target
        && oracle.keyboard_focus() != Some(next_id.0 as u32)
        && oracle.has_surface(next_id.0 as u32)
    {
        let _ = oracle.seat_keyboard_enter(next_id.0 as u32);
    }
}

fn oracle_apply_seat_pointer_focus(oracle: &mut WaylandHostOracle, target: Option<WlSurfaceId>) {
    if let Some(prev) = oracle.pointer_focus()
        && target.map(|s| s.0 as u32) != Some(prev)
    {
        let _ = oracle.seat_pointer_leave(prev);
    }
    if let Some(next_id) = target
        && oracle.pointer_focus() != Some(next_id.0 as u32)
        && oracle.has_surface(next_id.0 as u32)
    {
        let _ = oracle.seat_pointer_enter(next_id.0 as u32);
    }
}

fn materialize_client_capture(state: &mut SeatFocusModelState) {
    if !state.connected || state.client_locked {
        return;
    }
    for id in state.client_constraints.live_ids_sorted() {
        if let Some(entry) = state.client_constraints.get(id)
            && state.live_surfaces.contains(&entry.surface.surface)
            && !state.local_overrides.is_escaped(entry.surface)
        {
            state.client_materialized_constraints.insert(id);
        }
    }
    for surface in state.client_shortcuts.desired_surfaces_sorted() {
        if state.live_surfaces.contains(&surface.surface)
            && !state.local_overrides.is_escaped(surface)
            && !state.client_shortcuts.has_proxy(surface, &HOST_SEAT)
        {
            state.client_shortcuts.insert_proxy(surface, HOST_SEAT, 1);
        }
    }
}

impl Model for SeatFocusModel {
    type State = SeatFocusModelState;
    type Action = SeatAction;

    fn init_states(&self) -> Vec<Self::State> {
        let mut oracle = WaylandHostOracle::new();
        oracle.create_surface(S1_ID.0 as u32);
        oracle.create_surface(S2_ID.0 as u32);

        let mut server_text_input = TextInputRegistry::new();
        let (ti1, _) = server_text_input.create(C1, 1, false);
        let (ti2, _) = server_text_input.create(C2, 2, false);
        let mut server_text_input_ids = BTreeMap::new();
        server_text_input_ids.insert(C1.0, ti1);
        server_text_input_ids.insert(C2.0, ti2);

        vec![SeatFocusModelState {
            connected: true,
            client_locked: false,
            server_locked: false,
            live_surfaces: BTreeSet::from([S1_ID, S2_ID]),
            seat_focus: SeatFocusState::new(),
            server_constraints: PointerConstraintRegistry::new(),
            server_shortcuts: KeyboardShortcutsInhibitRegistry::new(),
            server_inhibitor_handles: BTreeMap::new(),
            server_text_input,
            server_text_input_ids,
            server_touch: ServerTouchTracker::default(),
            local_overrides: LocalGrabOverrideTracker::new(),
            client_constraints: ClientPointerConstraintState::new(),
            client_materialized_constraints: BTreeSet::new(),
            client_shortcuts: ClientKeyboardShortcutsInhibitState::new(),
            client_text_input: HostTextInputTracker::new(),
            client_touch: TouchTracker::default(),
            c2s: Vec::new(),
            s2c: Vec::new(),
            oracle,
            ops_left: 4,
            creates_left: 2,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if !state.connected {
            return;
        }
        for idx in 0..state.c2s.len() {
            actions.push(SeatAction::DeliverC2S(idx));
        }
        for idx in 0..state.s2c.len() {
            actions.push(SeatAction::DeliverS2C(idx));
        }
        if state.ops_left == 0 {
            if state.client_locked && state.c2s.is_empty() && state.s2c.is_empty() {
                actions.push(SeatAction::ToggleSessionLock(false));
            }
            actions.push(SeatAction::Disconnect);
            return;
        }

        if state.c2s.len() < 2 {
            for &sid in &state.live_surfaces {
                if state.seat_focus.keyboard_focus() != Some(sid) {
                    actions.push(SeatAction::HostKeyboardFocus(Some(sid)));
                }
                if state.seat_focus.pointer_focus() != Some(sid) {
                    actions.push(SeatAction::HostPointerFocus(Some(sid)));
                    if state.seat_focus.pointer_focus().is_some() {
                        actions.push(SeatAction::HostPointerSameFrameTransfer(sid));
                    }
                }
                actions.push(SeatAction::HostTouchToggle(sid));
                let cs = cs_for(sid);
                if state.client_text_input.host_entered_surface() != Some(cs) {
                    actions.push(SeatAction::HostTextInputFocus(Some(cs)));
                }
                actions.push(SeatAction::HostToggleEscapeChord(cs));
            }
            if state.seat_focus.keyboard_focus().is_some() {
                actions.push(SeatAction::HostKeyboardFocus(None));
            }
            if state.seat_focus.pointer_focus().is_some() {
                actions.push(SeatAction::HostPointerFocus(None));
            }
            if state.client_text_input.host_entered_surface().is_some() {
                actions.push(SeatAction::HostTextInputFocus(None));
            }

            if !state.client_locked {
                for &cid in &state.client_materialized_constraints {
                    if let Some(entry) = state.client_constraints.get(cid) {
                        if entry.active_pointer.is_none() {
                            actions.push(SeatAction::HostActivateConstraint(cid));
                        } else {
                            actions.push(SeatAction::HostDeactivateConstraint(cid));
                        }
                    }
                }
                for cs in state.client_shortcuts.desired_surfaces_sorted() {
                    if state.client_shortcuts.has_proxy(cs, &HOST_SEAT) {
                        if !state.client_shortcuts.is_active(cs) {
                            actions.push(SeatAction::HostActivateShortcuts(cs));
                        } else {
                            actions.push(SeatAction::HostDeactivateShortcuts(cs));
                        }
                    }
                }
            }

            actions.push(SeatAction::ToggleSessionLock(!state.client_locked));
        }

        if state.s2c.len() < 2 && state.creates_left > 0 {
            for &sid in &state.live_surfaces {
                let cs = cs_for(sid);
                if !state.server_constraints.is_surface_constrained(sid) {
                    actions.push(SeatAction::RemoteCreateConstraint {
                        cs,
                        lifetime: PointerConstraintLifetime::Oneshot,
                    });
                    actions.push(SeatAction::RemoteCreateConstraint {
                        cs,
                        lifetime: PointerConstraintLifetime::Persistent,
                    });
                }
                if !state.server_shortcuts.has_shortcut_inhibitor(sid) {
                    actions.push(SeatAction::RemoteCreateShortcutsInhibitor(cs));
                }
                if state.server_text_input.focused_surface() == Some(cs) {
                    actions.push(SeatAction::RemoteTextInputToggleEnable(cs));
                }
            }
        }

        for &sid in &state.live_surfaces {
            actions.push(SeatAction::DestroySurface {
                cs: cs_for(sid),
                transfer_focus_to: None,
            });
            if sid == S2_ID
                && state.live_surfaces.contains(&S1_ID)
                && state.seat_focus.keyboard_focus() == Some(S2_ID)
            {
                actions.push(SeatAction::DestroySurface {
                    cs: cs_for(sid),
                    transfer_focus_to: Some(S1_ID),
                });
            }
        }
        actions.push(SeatAction::Disconnect);
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            SeatAction::HostKeyboardFocus(target) => {
                next.ops_left -= 1;
                if let Some(sid) = target {
                    next.c2s.push(ClientToServerMsg::KeyboardEnter(sid));
                } else {
                    next.c2s.push(ClientToServerMsg::KeyboardLeave);
                }
            },
            SeatAction::HostPointerFocus(target) => {
                next.ops_left -= 1;
                if let Some(sid) = target {
                    next.c2s.push(ClientToServerMsg::PointerEnter(sid));
                } else {
                    let prev = next.seat_focus.pointer_focus()?;
                    next.c2s.push(ClientToServerMsg::PointerLeave {
                        surface: prev,
                        preserve_buttons: false,
                    });
                }
            },
            SeatAction::HostPointerSameFrameTransfer(target) => {
                next.ops_left -= 1;
                let prev = next.seat_focus.pointer_focus()?;
                // Same-frame `Leave`+`Enter`: leave preserves held buttons across
                // the sibling surface transfer.
                let _ = next.server_constraints.deactivate_for_surface(prev);
                let _ = next.seat_focus.on_pointer_leave(prev, true);
                let _ = next.seat_focus.on_pointer_enter(target);
                oracle_apply_seat_pointer_focus(&mut next.oracle, Some(target));
            },
            SeatAction::HostTouchToggle(sid) => {
                next.ops_left -= 1;
                if next.client_touch.has_active_slots() {
                    if let Some(ev) =
                        next.client_touch
                            .on_up(&HOST_TOUCH, 1, 1, 0, next.client_locked)
                    {
                        match ev {
                            TouchEvent::Up { .. } => next.c2s.push(ClientToServerMsg::TouchUp),
                            TouchEvent::Cancel => next.c2s.push(ClientToServerMsg::TouchCancel),
                            _ => {},
                        }
                    }
                    let _ = next.client_touch.on_frame(&HOST_TOUCH, next.client_locked);
                } else {
                    let cs = cs_for(sid);
                    let events = next.client_touch.on_down(
                        HOST_TOUCH,
                        Some((cs.client, cs.surface)),
                        1,
                        1,
                        0,
                        Point { x: 10.0, y: 10.0 },
                        next.client_locked,
                    );
                    for ev in events {
                        match ev {
                            TouchEvent::Down { surface_id, .. } => {
                                next.c2s.push(ClientToServerMsg::TouchDown(surface_id));
                            },
                            TouchEvent::Cancel => next.c2s.push(ClientToServerMsg::TouchCancel),
                            _ => {},
                        }
                    }
                    let _ = next.client_touch.on_frame(&HOST_TOUCH, next.client_locked);
                }
            },
            SeatAction::RemoteCreateConstraint { cs, lifetime } => {
                next.ops_left -= 1;
                next.creates_left -= 1;
                let id = next
                    .server_constraints
                    .create(cs, PointerConstraintKind::Locked, lifetime, None, 1)
                    .ok()?;
                next.s2c.push(ServerToClientMsg::ConstraintCreate {
                    id,
                    surface: cs,
                    lifetime,
                });
            },
            SeatAction::RemoteCreateShortcutsInhibitor(cs) => {
                next.ops_left -= 1;
                next.creates_left -= 1;
                let (handle, outcome) = next
                    .server_shortcuts
                    .create_inhibitor(cs, 1, next.server_locked)
                    .ok()?;
                next.server_inhibitor_handles.insert(cs.surface, handle);
                if outcome.send_inhibit {
                    next.s2c.push(ServerToClientMsg::ShortcutsSet {
                        surface: cs,
                        inhibit: true,
                    });
                }
            },
            SeatAction::HostActivateConstraint(id) => {
                next.ops_left -= 1;
                if next
                    .client_constraints
                    .on_host_active(id, HOST_POINTER, next.client_locked)
                {
                    next.c2s
                        .push(ClientToServerMsg::ConstraintEvent { id, active: true });
                }
            },
            SeatAction::HostDeactivateConstraint(id) => {
                next.ops_left -= 1;
                match next.client_constraints.on_host_inactive(id, &HOST_POINTER) {
                    HostInactiveOutcome::Ignored => return None,
                    HostInactiveOutcome::Deactivated => {
                        next.c2s
                            .push(ClientToServerMsg::ConstraintEvent { id, active: false });
                    },
                    HostInactiveOutcome::DeactivatedAndDefunct => {
                        next.client_materialized_constraints.remove(&id);
                        next.c2s
                            .push(ClientToServerMsg::ConstraintEvent { id, active: false });
                    },
                }
            },
            SeatAction::HostActivateShortcuts(surface) => {
                next.ops_left -= 1;
                if next.client_shortcuts.on_host_active(
                    surface,
                    &HOST_SEAT,
                    next.client_locked,
                    |_| true,
                ) {
                    next.c2s.push(ClientToServerMsg::ShortcutsEvent {
                        surface,
                        active: true,
                    });
                }
            },
            SeatAction::HostDeactivateShortcuts(surface) => {
                next.ops_left -= 1;
                if next
                    .client_shortcuts
                    .on_host_inactive(surface, &HOST_SEAT, |_| true)
                {
                    next.c2s.push(ClientToServerMsg::ShortcutsEvent {
                        surface,
                        active: false,
                    });
                }
            },
            SeatAction::HostToggleEscapeChord(surface) => {
                next.ops_left -= 1;
                let has_active_grab = next
                    .client_shortcuts
                    .any_materialized_matching(|s| s == surface)
                    || next
                        .client_constraints
                        .id_for_surface(surface)
                        .is_some_and(|cid| next.client_materialized_constraints.contains(&cid));
                let remote_desires_grab = next
                    .client_shortcuts
                    .any_remote_desired_matching(|s| s == surface)
                    || next.client_constraints.id_for_surface(surface).is_some();
                match next
                    .local_overrides
                    .toggle(surface, has_active_grab, remote_desires_grab)
                {
                    LocalGrabOverride::Escaped => {
                        let deactivated_shortcuts =
                            next.client_shortcuts.escape_surfaces(|s| s == surface);
                        for s in deactivated_shortcuts {
                            next.c2s.push(ClientToServerMsg::ShortcutsEvent {
                                surface: s,
                                active: false,
                            });
                        }
                        let (all_matching, deactivated_ids) = next
                            .client_constraints
                            .deactivate_matching(|s| s == surface);
                        for cid in all_matching {
                            next.client_materialized_constraints.remove(&cid);
                        }
                        for cid in deactivated_ids {
                            next.c2s.push(ClientToServerMsg::ConstraintEvent {
                                id: cid,
                                active: false,
                            });
                        }
                    },
                    LocalGrabOverride::ForcedGrabbed => {
                        next.client_shortcuts.set_local_override(surface, true);
                        materialize_client_capture(&mut next);
                    },
                    LocalGrabOverride::None => {
                        next.client_shortcuts.set_local_override(surface, false);
                        materialize_client_capture(&mut next);
                    },
                }
            },
            SeatAction::HostTextInputFocus(target) => {
                next.ops_left -= 1;
                let events = match target {
                    Some(cs) => next
                        .client_text_input
                        .on_host_enter(Some((cs, cs.surface.0 as u32)), next.client_locked),
                    None => next
                        .client_text_input
                        .on_host_enter(None, next.client_locked),
                };
                for ev in events {
                    match ev {
                        TextInputEvent::Enter { surface } => {
                            next.c2s.push(ClientToServerMsg::TextInputEnter(surface));
                        },
                        TextInputEvent::Leave { surface } => {
                            next.c2s.push(ClientToServerMsg::TextInputLeave(surface));
                        },
                        TextInputEvent::Done(_) => {},
                    }
                }
            },
            SeatAction::RemoteTextInputToggleEnable(cs) => {
                next.ops_left -= 1;
                let id = *next.server_text_input_ids.get(&cs.client.0)?;
                let currently_active = next.server_text_input.active_text_input() == Some(id);
                if currently_active {
                    next.server_text_input.disable(id);
                } else {
                    next.server_text_input.enable(id);
                }
                if let Some(TextInputRequest::Commit {
                    id,
                    surface,
                    commit_serial,
                    action,
                }) = next
                    .server_text_input
                    .commit(id, next.connected && !next.server_locked)
                {
                    let enable = matches!(action, TextInputCommitAction::Enable(_));
                    next.s2c.push(ServerToClientMsg::TextInputCommit {
                        id,
                        surface,
                        serial: commit_serial,
                        enable,
                    });
                }
            },
            SeatAction::DeliverC2S(idx) => {
                let msg = next.c2s.remove(idx);
                match msg {
                    ClientToServerMsg::KeyboardEnter(sid) => {
                        if !next.server_locked && next.live_surfaces.contains(&sid) {
                            let _ = next.seat_focus.on_keyboard_enter(sid, &[30], |_| false);
                            let _ = next.seat_focus.on_key(31, KeyState::Pressed);
                            oracle_apply_seat_keyboard_focus(&mut next.oracle, Some(sid));
                        }
                    },
                    ClientToServerMsg::KeyboardLeave => {
                        let _ = next.seat_focus.on_keyboard_leave();
                        oracle_apply_seat_keyboard_focus(&mut next.oracle, None);
                    },
                    ClientToServerMsg::PointerEnter(sid) => {
                        if !next.server_locked && next.live_surfaces.contains(&sid) {
                            let _ = next.server_constraints.deactivate_other_than(sid);
                            let _ = next.seat_focus.on_pointer_enter(sid);
                            let _ = next.seat_focus.on_pointer_button(0x110, true);
                            oracle_apply_seat_pointer_focus(&mut next.oracle, Some(sid));
                        }
                    },
                    ClientToServerMsg::PointerLeave {
                        surface: sid,
                        preserve_buttons,
                    } => {
                        let _ = next.server_constraints.deactivate_for_surface(sid);
                        let plan = next.seat_focus.on_pointer_leave(sid, preserve_buttons);
                        if plan.left_surface.is_some() || next.seat_focus.pointer_focus().is_none()
                        {
                            oracle_apply_seat_pointer_focus(&mut next.oracle, None);
                        }
                    },
                    ClientToServerMsg::TouchDown(sid) => {
                        if !next.server_locked && next.live_surfaces.contains(&sid) {
                            let cs = cs_for(sid);
                            next.server_touch
                                .record_down(0, cs.client, sid, sid, 1, (10.0, 10.0));
                        }
                    },
                    ClientToServerMsg::TouchUp => {
                        let _ = next.server_touch.take_up(0);
                    },
                    ClientToServerMsg::TouchCancel => {
                        let _ = next.server_touch.clear_all_for_cancel();
                    },
                    ClientToServerMsg::ConstraintEvent { id, active } => {
                        let ev = if active {
                            PointerConstraintEvent::Active { id }
                        } else {
                            PointerConstraintEvent::Inactive { id }
                        };
                        let _ = next
                            .server_constraints
                            .on_host_event(ev, next.server_locked);
                    },
                    ClientToServerMsg::ShortcutsEvent { surface, active } => {
                        let _ = next.server_shortcuts.on_host_event(
                            KeyboardShortcutsInhibitEvent { surface, active },
                            next.server_locked,
                        );
                    },
                    ClientToServerMsg::TextInputEnter(surface) => {
                        if next.live_surfaces.contains(&surface.surface) {
                            let _ = next
                                .server_text_input
                                .on_host_enter(surface, next.server_locked);
                        }
                    },
                    ClientToServerMsg::TextInputLeave(surface) => {
                        let _ = next.server_text_input.on_host_leave(surface);
                    },
                    ClientToServerMsg::SessionLocked(locked) => {
                        next.server_locked = locked;
                        if locked {
                            let _ = next.seat_focus.on_session_locked();
                            oracle_apply_seat_keyboard_focus(&mut next.oracle, None);
                            oracle_apply_seat_pointer_focus(&mut next.oracle, None);
                            let _ = next.server_touch.clear_all_for_cancel();
                            let _ = next.server_constraints.deactivate_all();
                            let _ = next.server_shortcuts.deactivate_all();
                            let _ = next.server_text_input.clear_focus();
                        } else {
                            let reqs = next.server_constraints.resync_requests(|entry| {
                                next.live_surfaces.contains(&entry.surface.surface)
                            });
                            for req in reqs {
                                if let PointerConstraintRequest::Create {
                                    id,
                                    surface,
                                    lifetime,
                                    ..
                                } = req
                                    && next.s2c.len() < 4
                                {
                                    next.s2c.push(ServerToClientMsg::ConstraintCreate {
                                        id,
                                        surface,
                                        lifetime,
                                    });
                                }
                            }
                        }
                    },
                }
            },
            SeatAction::DeliverS2C(idx) => {
                let msg = next.s2c.remove(idx);
                match msg {
                    ServerToClientMsg::ConstraintCreate {
                        id,
                        surface,
                        lifetime,
                    } => {
                        if next.live_surfaces.contains(&surface.surface) {
                            let outcome = next.client_constraints.upsert_create(
                                id,
                                surface,
                                PointerConstraintKind::Locked,
                                lifetime,
                                None,
                            );
                            if let UpsertCreateOutcome::Inserted {
                                replaced: Some((old_id, _)),
                            } = outcome
                            {
                                next.client_materialized_constraints.remove(&old_id);
                            }
                            materialize_client_capture(&mut next);
                        }
                    },
                    ServerToClientMsg::ConstraintDestroy(id) => {
                        next.client_constraints.destroy(id);
                        next.client_materialized_constraints.remove(&id);
                    },
                    ServerToClientMsg::ShortcutsSet { surface, inhibit } => {
                        if next.live_surfaces.contains(&surface.surface) {
                            if let SetInhibitedOutcome::Desired {
                                already_active: true,
                            } = next.client_shortcuts.set_inhibited(surface, inhibit)
                            {
                                next.c2s.push(ClientToServerMsg::ShortcutsEvent {
                                    surface,
                                    active: true,
                                });
                            }
                            materialize_client_capture(&mut next);
                        }
                    },
                    ServerToClientMsg::TextInputCommit {
                        id,
                        surface,
                        serial,
                        enable,
                    } => {
                        let action = if enable {
                            TextInputCommitAction::Enable(TextInputStateUpdate::default())
                        } else {
                            TextInputCommitAction::Disable
                        };
                        let _ = next.client_text_input.on_remote_commit(
                            id,
                            surface,
                            serial,
                            action,
                            next.client_locked,
                        );
                    },
                    ServerToClientMsg::TextInputDeactivate(id) => {
                        let _ = next.client_text_input.on_remote_deactivate(id);
                    },
                }
            },
            SeatAction::ToggleSessionLock(locked) => {
                next.ops_left = next.ops_left.saturating_sub(1);
                next.client_locked = locked;
                next.c2s.push(ClientToServerMsg::SessionLocked(locked));
                if locked {
                    if let Some(TouchEvent::Cancel) = next.client_touch.cancel_all() {
                        next.c2s.push(ClientToServerMsg::TouchCancel);
                    }
                    let deactivated = next
                        .client_constraints
                        .deactivate_all_for_lock_or_global_removal();
                    next.client_materialized_constraints.clear();
                    for id in deactivated {
                        next.c2s
                            .push(ClientToServerMsg::ConstraintEvent { id, active: false });
                    }
                    let _ = next.client_text_input.on_session_locked();
                    let deactivated_shortcuts = next.client_shortcuts.clear_all_proxies();
                    for surface in deactivated_shortcuts {
                        next.c2s.push(ClientToServerMsg::ShortcutsEvent {
                            surface,
                            active: false,
                        });
                    }
                } else {
                    materialize_client_capture(&mut next);
                    let live = next.live_surfaces.clone();
                    if let Some(TextInputEvent::Enter { surface }) = next
                        .client_text_input
                        .on_session_unlocked(|cs| live.contains(&cs.surface))
                    {
                        next.c2s.push(ClientToServerMsg::TextInputEnter(surface));
                    }
                }
            },
            SeatAction::DestroySurface {
                cs,
                transfer_focus_to,
            } => {
                next.ops_left -= 1;
                next.live_surfaces.remove(&cs.surface);
                if let Some(ancestor) = transfer_focus_to
                    && next.live_surfaces.contains(&ancestor)
                    && next.seat_focus.keyboard_focus() == Some(cs.surface)
                {
                    // Popup/subsurface destroy transferring focus to a live
                    // ancestor preserves pressed keys and keeps enter/leave
                    // strictly balanced.
                    next.seat_focus.transfer_keyboard_focus(ancestor);
                    oracle_apply_seat_keyboard_focus(&mut next.oracle, Some(ancestor));
                }
                let focus_plan = next.seat_focus.on_surface_destroyed(cs.surface, false);
                if focus_plan.left_pointer {
                    oracle_apply_seat_pointer_focus(&mut next.oracle, None);
                }
                if focus_plan.left_keyboard {
                    oracle_apply_seat_keyboard_focus(&mut next.oracle, None);
                }
                let _ = next.server_touch.remove_surface_slots(cs.surface);
                if let Some(entry) = next.server_constraints.on_surface_destroyed(cs.surface) {
                    next.s2c
                        .push(ServerToClientMsg::ConstraintDestroy(entry.id));
                }
                next.server_inhibitor_handles.remove(&cs.surface);
                if let Some(surf) = next.server_shortcuts.on_surface_destroyed(cs.surface) {
                    next.s2c.push(ServerToClientMsg::ShortcutsSet {
                        surface: surf,
                        inhibit: false,
                    });
                }
                let ti_destroyed = next.server_text_input.on_surface_destroyed(cs.surface);
                if let Some(id) = ti_destroyed.deactivated_id {
                    next.s2c.push(ServerToClientMsg::TextInputDeactivate(id));
                }
                next.client_touch
                    .on_surface_destroyed(cs.client, cs.surface);
                if let Some((cid, _)) = next.client_constraints.remove_for_surface(cs) {
                    next.client_materialized_constraints.remove(&cid);
                }
                let _ = next.client_shortcuts.remove_surface(cs);
                let _ = next.local_overrides.remove_surface(cs);
                let _ = next.client_text_input.on_surface_destroyed(cs);
                let _ = next.oracle.destroy_surface(cs.surface.0 as u32);
            },
            SeatAction::Disconnect => {
                next.connected = false;
                next.c2s.clear();
                next.s2c.clear();
                let _ = next.seat_focus.on_disconnect();
                oracle_apply_seat_keyboard_focus(&mut next.oracle, None);
                oracle_apply_seat_pointer_focus(&mut next.oracle, None);
                let _ = next.server_touch.clear_all_for_cancel();
                let _ = next.server_constraints.deactivate_all();
                let _ = next.server_shortcuts.deactivate_all();
                let _ = next.server_text_input.clear_focus();
                let _ = next.client_touch.cancel_all();
                next.client_constraints.clear();
                next.client_materialized_constraints.clear();
                next.client_shortcuts.clear();
                next.local_overrides.clear();
                let _ = next.client_text_input.reset_for_disconnect();
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("strictly_balanced_seat_enter_leave", |_, s| {
                s.oracle.first_error().is_none()
            }),
            Property::<Self>::always("escape_chord_suppresses_host_capture", |_, s| {
                for (cs, ov) in s.local_overrides.entries_sorted() {
                    if ov == LocalGrabOverride::Escaped {
                        if s.client_shortcuts.has_proxy(cs, &HOST_SEAT) {
                            return false;
                        }
                        if let Some(cid) = s.client_constraints.id_for_surface(cs)
                            && s.client_materialized_constraints.contains(&cid)
                        {
                            return false;
                        }
                    }
                }
                true
            }),
            Property::<Self>::always("zero_leaked_capture_or_keys_on_quiescent_lock", |_, s| {
                if !(s.client_locked && s.server_locked && s.c2s.is_empty() && s.s2c.is_empty()) {
                    return true;
                }
                s.seat_focus.is_clean()
                    && s.oracle.keyboard_focus().is_none()
                    && s.oracle.pointer_focus().is_none()
                    && s.client_materialized_constraints.is_empty()
                    && s.client_shortcuts.materialized_count() == 0
                    && !s.client_text_input.is_host_enabled()
                    && s.client_text_input.forwarded_surface().is_none()
                    && s.client_touch.is_empty()
                    && s.server_constraints.active_ids_sorted().is_empty()
                    && s.server_shortcuts
                        .active_inhibitor_surfaces_sorted()
                        .is_empty()
                    && s.server_text_input.focused_surface().is_none()
                    && s.server_text_input.active_text_input().is_none()
                    && s.server_touch.is_empty()
            }),
            Property::<Self>::always("zero_leaked_focus_or_capture_on_disconnect", |_, s| {
                if s.connected {
                    return true;
                }
                s.seat_focus.is_clean()
                    && s.oracle.keyboard_focus().is_none()
                    && s.oracle.pointer_focus().is_none()
                    && s.server_constraints.active_ids_sorted().is_empty()
                    && s.server_shortcuts
                        .active_inhibitor_surfaces_sorted()
                        .is_empty()
                    && s.server_text_input.focused_surface().is_none()
                    && s.server_text_input.active_text_input().is_none()
                    && s.server_touch.is_empty()
                    && s.client_constraints.is_empty()
                    && s.client_materialized_constraints.is_empty()
                    && s.client_shortcuts.is_empty()
                    && s.local_overrides.is_empty()
                    && !s.client_text_input.is_host_enabled()
                    && s.client_text_input.forwarded_surface().is_none()
                    && s.client_touch.is_empty()
            }),
            Property::<Self>::sometimes(
                "reaches_active_pointer_constraint_and_lock_teardown",
                |_, s| !s.server_constraints.active_ids_sorted().is_empty(),
            ),
            Property::<Self>::sometimes("reaches_escape_chord_override", |_, s| {
                s.local_overrides.escaped_count() > 0
            }),
            Property::<Self>::sometimes("reaches_active_text_input", |_, s| {
                s.client_text_input.is_host_enabled()
                    && s.server_text_input.active_text_input().is_some()
            }),
            Property::<Self>::sometimes(
                "reaches_popup_destroy_focus_transfer_with_held_keys",
                |_, s| {
                    !s.live_surfaces.contains(&S2_ID)
                        && s.seat_focus.keyboard_focus() == Some(S1_ID)
                        && !s.seat_focus.pressed_keys().is_empty()
                },
            ),
        ]
    }
}

pub(crate) fn run() {
    let states = run_bfs_model("model_2_seat_focus_and_capture", SeatFocusModel);
    assert!(states > 500, "model must explore non-trivial state space");
}

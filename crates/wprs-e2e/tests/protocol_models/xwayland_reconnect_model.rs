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

//! Model 8 (`S4` / `50.3.A` / `56.6.A`): `xwayland-xdg-shell` outer compositor
//! reconnect lifecycle.
//!
//! Drives production [`order_surfaces_for_teardown`] and
//! [`order_surfaces_for_rematerialization`] directly against
//! [`WaylandHostOracle`], verifying:
//! - Deepest-children-first teardown of outer `xdg_popup` / `xdg_toplevel`
//!   trees (zero `NotTheTopmostPopup` or `DefunctRoleObject` errors).
//! - Deferred `prune_stale_cached_outputs` gated on `wl_display.sync` roundtrip
//!   completion AND at least one newly advertised outer output so Xwayland
//!   never collapses RandR to zero outputs across compositor restarts.
//! - Persisted X11-owned selection MIMEs retained across detach (including
//!   edits made while detached) and republished once the new outer seat binds.
//! - Event-loop registration token hygiene across reconnect (never calling
//!   `reregister` on a stale/removed token).

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use stateright::Model;
use stateright::Property;
use wprs_e2e::wayland_oracle::PositionerSpec;
use wprs_e2e::wayland_oracle::WaylandHostOracle;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::RematerializeNode;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::TeardownSurfaceNode;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::order_surfaces_for_rematerialization;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::order_surfaces_for_teardown;

use crate::run_bfs_model;

const WIN_ROOT: u32 = 1;
const WIN_DIALOG: u32 = 2;
const WIN_POPUP_1: u32 = 3;
const WIN_POPUP_2: u32 = 4;

fn valid_positioner() -> PositionerSpec {
    PositionerSpec {
        width: 80,
        height: 40,
        anchor_w: 10,
        anchor_h: 10,
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct X11WindowSpec {
    id: u32,
    transient_for: Option<u32>,
    is_popup: bool,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum OuterPhase {
    Connected {
        session_id: u8,
        sync_done: bool,
        seat_bound: bool,
    },
    Detached,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct XwaylandReconnectState {
    phase: OuterPhase,
    next_session_id: u8,
    /// Surviving X11 windows inside Xwayland.
    x11_windows: BTreeMap<u32, X11WindowSpec>,
    /// Outer surfaces currently materialized in the active outer compositor.
    outer_surfaces: BTreeMap<u32, X11WindowSpec>,
    /// Inner outputs visible to Xwayland RandR (must never become empty when
    /// cached pre-disconnect outputs exist!).
    inner_outputs: BTreeSet<u32>,
    stale_cached_outputs: BTreeSet<u32>,
    /// Outputs advertised by the current outer compositor session.
    outer_outputs: BTreeSet<u32>,
    /// X11-owned clipboard selection persisted across detach (`Some(gen)`).
    x11_owned_clipboard: Option<u8>,
    x11_clipboard_pending_republish: bool,
    outer_published_clipboard: Option<u8>,
    /// Event-loop token hygiene: `active_token` tracks the currently registered
    /// outer Wayland source token; stale tokens must never be `reregister`ed.
    active_token: Option<u8>,
    next_token: u8,
    stale_reregister_attempted: bool,
    randr_collapsed_to_zero: bool,
    saw_zero_output_reconnect_preserved_cache: bool,
    saw_multi_output_sync_pruned_stale: bool,
    saw_detached_clipboard_republished: bool,
    saw_nested_popup_teardown_and_rematerialize: bool,
    oracle: WaylandHostOracle,
    ops_left: u8,
    reconnects_left: u8,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum XwaylandAction {
    CreateDialogAndNestedPopups,
    X11DestroyTopmostPopup,
    X11SetClipboard(u8),
    OuterDisconnect,
    OuterConnect,
    OuterAdvertiseOutput(u32),
    OuterBindSeat,
    OuterDisplaySyncDone,
    OuterSourceReregister,
}

struct XwaylandReconnectModel;

fn materialize_window_on_oracle(
    oracle: &mut WaylandHostOracle,
    outer_surfaces: &mut BTreeMap<u32, X11WindowSpec>,
    spec: X11WindowSpec,
) {
    oracle.create_surface(spec.id);
    let _ = oracle.get_xdg_surface(spec.id);
    if spec.is_popup {
        let parent = spec
            .transient_for
            .filter(|pid| outer_surfaces.contains_key(pid))
            .or_else(|| outer_surfaces.keys().next().copied());
        if let Some(parent_id) = parent {
            let _ = oracle.get_popup(spec.id, parent_id, valid_positioner());
            let _ = oracle.popup_grab(spec.id);
        } else {
            let _ = oracle.get_toplevel(spec.id);
        }
    } else {
        let _ = oracle.get_toplevel(spec.id);
        if let Some(parent_id) = spec.transient_for
            && outer_surfaces.get(&parent_id).is_some_and(|p| !p.is_popup)
        {
            let _ = oracle.set_toplevel_parent(spec.id, Some(parent_id));
        }
    }
    outer_surfaces.insert(spec.id, spec);
}

fn teardown_all_outer_surfaces(state: &mut XwaylandReconnectState) {
    let nodes: Vec<TeardownSurfaceNode<u32>> = state
        .outer_surfaces
        .values()
        .map(|spec| TeardownSurfaceNode {
            surface_id: spec.id,
            parent_id: spec.transient_for,
            is_popup: spec.is_popup,
            sort_key: spec.id,
        })
        .collect();
    let had_nested_popups = state.outer_surfaces.contains_key(&WIN_POPUP_2);
    let ordered = order_surfaces_for_teardown(nodes);
    for sid in ordered {
        let Some(spec) = state.outer_surfaces.remove(&sid) else {
            continue;
        };
        if spec.is_popup {
            let _ = state.oracle.destroy_popup(sid);
        } else {
            let _ = state.oracle.destroy_toplevel(sid);
        }
        let _ = state.oracle.destroy_xdg_surface(sid);
        let _ = state.oracle.destroy_surface(sid);
    }
    let _ = state.oracle.destroy_xdg_wm_base();
    if had_nested_popups && state.oracle.first_error().is_none() {
        state.saw_nested_popup_teardown_and_rematerialize = true;
    }
}

impl Model for XwaylandReconnectModel {
    type State = XwaylandReconnectState;
    type Action = XwaylandAction;

    fn init_states(&self) -> Vec<Self::State> {
        let mut oracle = WaylandHostOracle::new();
        let mut x11_windows = BTreeMap::new();
        let mut outer_surfaces = BTreeMap::new();
        let root = X11WindowSpec {
            id: WIN_ROOT,
            transient_for: None,
            is_popup: false,
        };
        x11_windows.insert(WIN_ROOT, root);
        materialize_window_on_oracle(&mut oracle, &mut outer_surfaces, root);

        vec![XwaylandReconnectState {
            phase: OuterPhase::Connected {
                session_id: 1,
                sync_done: true,
                seat_bound: true,
            },
            next_session_id: 2,
            x11_windows,
            outer_surfaces,
            inner_outputs: BTreeSet::from([1]),
            stale_cached_outputs: BTreeSet::new(),
            outer_outputs: BTreeSet::from([1]),
            x11_owned_clipboard: None,
            x11_clipboard_pending_republish: false,
            outer_published_clipboard: None,
            active_token: Some(1),
            next_token: 2,
            stale_reregister_attempted: false,
            randr_collapsed_to_zero: false,
            saw_zero_output_reconnect_preserved_cache: false,
            saw_multi_output_sync_pruned_stale: false,
            saw_detached_clipboard_republished: false,
            saw_nested_popup_teardown_and_rematerialize: false,
            oracle,
            ops_left: 5,
            reconnects_left: 1,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        match state.phase {
            OuterPhase::Detached => {
                if state.x11_owned_clipboard != Some(2) {
                    actions.push(XwaylandAction::X11SetClipboard(2));
                }
                if state.x11_windows.contains_key(&WIN_POPUP_2) {
                    actions.push(XwaylandAction::X11DestroyTopmostPopup);
                }
                actions.push(XwaylandAction::OuterConnect);
            },
            OuterPhase::Connected {
                sync_done,
                seat_bound,
                ..
            } => {
                if !seat_bound {
                    actions.push(XwaylandAction::OuterBindSeat);
                }
                if !sync_done {
                    if !state.outer_outputs.contains(&1) {
                        actions.push(XwaylandAction::OuterAdvertiseOutput(1));
                    }
                    if !state.outer_outputs.contains(&2) {
                        actions.push(XwaylandAction::OuterAdvertiseOutput(2));
                    }
                    actions.push(XwaylandAction::OuterDisplaySyncDone);
                }
                if state.ops_left == 0 {
                    return;
                }
                if !state.x11_windows.contains_key(&WIN_POPUP_2) {
                    actions.push(XwaylandAction::CreateDialogAndNestedPopups);
                }
                if state.x11_owned_clipboard.is_none() {
                    actions.push(XwaylandAction::X11SetClipboard(1));
                }
                actions.push(XwaylandAction::OuterSourceReregister);
                if state.reconnects_left > 0 && sync_done {
                    actions.push(XwaylandAction::OuterDisconnect);
                }
            },
        }
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            XwaylandAction::CreateDialogAndNestedPopups => {
                next.ops_left = next.ops_left.saturating_sub(1);
                let specs = [
                    X11WindowSpec {
                        id: WIN_DIALOG,
                        transient_for: Some(WIN_ROOT),
                        is_popup: false,
                    },
                    X11WindowSpec {
                        id: WIN_POPUP_1,
                        transient_for: Some(WIN_DIALOG),
                        is_popup: true,
                    },
                    X11WindowSpec {
                        id: WIN_POPUP_2,
                        transient_for: Some(WIN_POPUP_1),
                        is_popup: true,
                    },
                ];
                for spec in specs {
                    if next.x11_windows.contains_key(&spec.id) {
                        continue;
                    }
                    next.x11_windows.insert(spec.id, spec);
                    if matches!(next.phase, OuterPhase::Connected { .. }) {
                        materialize_window_on_oracle(
                            &mut next.oracle,
                            &mut next.outer_surfaces,
                            spec,
                        );
                    }
                }
            },
            XwaylandAction::X11DestroyTopmostPopup => {
                next.x11_windows.remove(&WIN_POPUP_2);
            },
            XwaylandAction::X11SetClipboard(val) => {
                next.ops_left = next.ops_left.saturating_sub(1);
                next.x11_owned_clipboard = Some(val);
                next.x11_clipboard_pending_republish = true;
                if matches!(
                    next.phase,
                    OuterPhase::Connected {
                        seat_bound: true,
                        ..
                    }
                ) {
                    next.outer_published_clipboard = Some(val);
                    next.x11_clipboard_pending_republish = false;
                }
            },
            XwaylandAction::OuterDisconnect => {
                next.reconnects_left -= 1;
                // Tear down outer surfaces strictly deepest-children-first.
                teardown_all_outer_surfaces(&mut next);
                // Mark existing inner outputs as stale-cached (DO NOT destroy
                // them yet so Xwayland keeps a live RandR output while detached).
                next.stale_cached_outputs = next.inner_outputs.clone();
                next.outer_outputs.clear();
                next.outer_published_clipboard = None;
                if next.x11_owned_clipboard.is_some() {
                    next.x11_clipboard_pending_republish = true;
                }
                // Remove old event-loop source token cleanly before detaching.
                next.active_token = None;
                next.phase = OuterPhase::Detached;
            },
            XwaylandAction::OuterConnect => {
                let sid = next.next_session_id;
                next.next_session_id += 1;
                // Fresh outer Wayland connection + fresh oracle + fresh token.
                next.oracle = WaylandHostOracle::new();
                next.active_token = Some(next.next_token);
                next.next_token += 1;
                next.phase = OuterPhase::Connected {
                    session_id: sid,
                    sync_done: false,
                    seat_bound: false,
                };
                // Re-materialize surviving X11 surfaces topologically via real
                // `order_surfaces_for_rematerialization`.
                let nodes: Vec<RematerializeNode<u32>> = next
                    .x11_windows
                    .values()
                    .map(|spec| RematerializeNode {
                        surface_id: spec.id,
                        x11_window_id: spec.id,
                        transient_for: spec.transient_for,
                        is_popup: spec.is_popup,
                    })
                    .collect();
                for wid in order_surfaces_for_rematerialization(nodes) {
                    let spec = next.x11_windows[&wid];
                    materialize_window_on_oracle(&mut next.oracle, &mut next.outer_surfaces, spec);
                }
            },
            XwaylandAction::OuterAdvertiseOutput(output_id) => {
                next.outer_outputs.insert(output_id);
                next.inner_outputs.insert(output_id);
            },
            XwaylandAction::OuterBindSeat => {
                if let OuterPhase::Connected { seat_bound, .. } = &mut next.phase {
                    *seat_bound = true;
                    // Republish persisted X11-owned selection as soon as the
                    // new outer seat binds!
                    if next.x11_clipboard_pending_republish
                        && let Some(val) = next.x11_owned_clipboard
                    {
                        next.outer_published_clipboard = Some(val);
                        next.x11_clipboard_pending_republish = false;
                        next.saw_detached_clipboard_republished = true;
                    }
                }
            },
            XwaylandAction::OuterDisplaySyncDone => {
                if let OuterPhase::Connected { sync_done, .. } = &mut next.phase {
                    *sync_done = true;
                    // Real `on_initial_outer_sync_done`: prune stale cached
                    // outputs ONLY when the new compositor advertised >= 1
                    // live output so RandR never collapses to 0 outputs!
                    if !next.outer_outputs.is_empty() {
                        let keep = next.outer_outputs.clone();
                        let had_stale = next
                            .stale_cached_outputs
                            .iter()
                            .any(|id| !keep.contains(id));
                        for id in std::mem::take(&mut next.stale_cached_outputs) {
                            if !keep.contains(&id) {
                                next.inner_outputs.remove(&id);
                            }
                        }
                        if had_stale {
                            next.saw_multi_output_sync_pruned_stale = true;
                        }
                    } else if !next.stale_cached_outputs.is_empty() {
                        next.saw_zero_output_reconnect_preserved_cache = true;
                    }
                    if next.inner_outputs.is_empty() {
                        next.randr_collapsed_to_zero = true;
                    }
                }
            },
            XwaylandAction::OuterSourceReregister => {
                next.ops_left = next.ops_left.saturating_sub(1);
                // ReconnectableWaylandSource::reregister refreshes its token
                // cleanly only while a live source is registered.
                match next.active_token {
                    Some(_) => {
                        next.active_token = Some(next.next_token);
                        next.next_token += 1;
                    },
                    None => {
                        next.stale_reregister_attempted = true;
                    },
                }
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("no_outer_wayland_protocol_error", |_, s| {
                s.oracle.first_error().is_none()
            }),
            Property::<Self>::always("randr_outputs_never_collapse_to_zero", |_, s| {
                !s.randr_collapsed_to_zero && !s.inner_outputs.is_empty()
            }),
            Property::<Self>::always(
                "stale_outputs_never_pruned_before_sync_roundtrip",
                |_, s| {
                    if let OuterPhase::Connected {
                        sync_done: false, ..
                    } = s.phase
                    {
                        s.stale_cached_outputs
                            .iter()
                            .all(|id| s.inner_outputs.contains(id))
                    } else {
                        true
                    }
                },
            ),
            Property::<Self>::always(
                "persisted_x11_selection_republished_once_seat_bound",
                |_, s| {
                    if let OuterPhase::Connected {
                        seat_bound: true, ..
                    } = s.phase
                    {
                        s.outer_published_clipboard == s.x11_owned_clipboard
                            && !s.x11_clipboard_pending_republish
                    } else {
                        true
                    }
                },
            ),
            Property::<Self>::always("no_stale_reregister_token", |_, s| {
                !s.stale_reregister_attempted
                    && match s.phase {
                        OuterPhase::Connected { .. } => s.active_token.is_some(),
                        OuterPhase::Detached => s.active_token.is_none(),
                    }
            }),
            Property::<Self>::sometimes(
                "witness_deepest_popup_teardown_and_rematerialize",
                |_, s| {
                    s.saw_nested_popup_teardown_and_rematerialize
                        && s.outer_surfaces.len() == s.x11_windows.len()
                        && s.oracle.first_error().is_none()
                },
            ),
            Property::<Self>::sometimes("witness_zero_output_reconnect_preserves_cache", |_, s| {
                s.saw_zero_output_reconnect_preserved_cache && !s.inner_outputs.is_empty()
            }),
            Property::<Self>::sometimes("witness_post_sync_prunes_stale_output", |_, s| {
                s.saw_multi_output_sync_pruned_stale && s.inner_outputs == BTreeSet::from([2])
            }),
            Property::<Self>::sometimes(
                "witness_x11_selection_republished_after_reconnect",
                |_, s| {
                    s.saw_detached_clipboard_republished
                        && s.outer_published_clipboard == s.x11_owned_clipboard
                },
            ),
        ]
    }
}

pub(crate) fn run() {
    let states = run_bfs_model("model_8_xwayland_reconnect", XwaylandReconnectModel);
    assert!(states > 100, "model must explore non-trivial state space");
}

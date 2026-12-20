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

//! Kani bounded model-checking proofs for `ServerDndGrabState` inductive
//! `ProxyDndGrab` invariant preservation across all transition methods
//! (including internal `start_drag(None)` drags) and full `u64` ID domains.

use super::ActiveDndSourceState;
use super::ActiveIncomingDndState;
use super::DndEnterDecision;
use super::ServerDndGrabState;
use super::StartDragDecision;
use super::StartInternalDragDecision;

fn any_valid_state() -> ServerDndGrabState<u64> {
    let active_source = if kani::any() {
        Some(ActiveDndSourceState {
            source_id: kani::any(),
            dropped: kani::any(),
        })
    } else {
        None
    };
    let active_incoming = if kani::any() {
        Some(ActiveIncomingDndState {
            offer_id: kani::any(),
            surface: kani::any(),
        })
    } else {
        None
    };
    let state = ServerDndGrabState {
        active_source,
        active_incoming,
        internal_drag_active: kani::any(),
        proxy_grab_active: kani::any(),
    };
    kani::assume(state.check_invariant());
    state
}

#[kani::proof]
fn verify_server_dnd_grab_state_inductive_invariant() {
    let mut state = any_valid_state();
    let was_grab = state.is_proxy_grab_active();
    let was_source = state.active_source();
    let was_incoming = state.active_incoming();
    let was_internal = state.is_internal_drag_active();

    let id: u64 = kani::any();
    let surface: u64 = kani::any();
    let locked: bool = kani::any();

    match kani::any::<u8>() % 13 {
        0 => {
            let dec = state.on_start_drag(id, locked);
            match dec {
                StartDragDecision::DeniedLocked => {
                    assert!(locked);
                    assert_eq!(state.active_source(), was_source);
                    assert_eq!(state.is_proxy_grab_active(), was_grab);
                },
                StartDragDecision::Started {
                    replaced_source_id,
                    install_grab,
                } => {
                    assert!(!locked);
                    assert_eq!(replaced_source_id, was_source.map(|s| s.source_id));
                    assert_eq!(install_grab, !was_grab);
                    assert!(state.is_proxy_grab_active());
                    assert_eq!(
                        state.active_source(),
                        Some(ActiveDndSourceState {
                            source_id: id,
                            dropped: false,
                        })
                    );
                },
            }
        },
        1 => {
            let dec = state.on_start_internal_drag(locked);
            match dec {
                StartInternalDragDecision::DeniedLocked => {
                    assert!(locked);
                    assert_eq!(state.is_internal_drag_active(), was_internal);
                    assert_eq!(state.active_incoming(), was_incoming);
                    assert_eq!(state.is_proxy_grab_active(), was_grab);
                },
                StartInternalDragDecision::Started {
                    left_previous,
                    install_grab,
                } => {
                    assert!(!locked);
                    assert_eq!(left_previous, was_incoming);
                    assert_eq!(install_grab, !was_grab);
                    assert!(state.is_internal_drag_active());
                    assert!(state.active_incoming().is_none());
                    assert!(state.is_proxy_grab_active());
                },
            }
        },
        2 => {
            let dec = state.on_finish_internal_drag();
            assert_eq!(dec.was_active, was_internal);
            assert!(!state.is_internal_drag_active());
            assert_eq!(dec.release_grab, was_grab && !state.is_proxy_grab_active());
        },
        3 => {
            let dec = state.on_dnd_enter(id, surface, locked);
            match dec {
                DndEnterDecision::IgnoredLocked => {
                    assert!(locked);
                    assert_eq!(state.active_incoming(), was_incoming);
                    assert_eq!(state.is_proxy_grab_active(), was_grab);
                },
                DndEnterDecision::Entered {
                    left_previous,
                    install_grab,
                } => {
                    assert!(!locked);
                    assert_eq!(left_previous, was_incoming);
                    assert_eq!(install_grab, !was_grab);
                    assert!(state.is_proxy_grab_active());
                    assert_eq!(
                        state.active_incoming(),
                        Some(ActiveIncomingDndState {
                            offer_id: id,
                            surface,
                        })
                    );
                },
            }
        },
        4 => {
            let target = state.on_dnd_motion(id);
            assert_eq!(
                target,
                was_incoming
                    .filter(|inc| inc.offer_id == id)
                    .map(|inc| inc.surface)
            );
        },
        5 => {
            let dec = state.on_dnd_leave(id);
            assert_eq!(dec.release_grab, was_grab && !state.is_proxy_grab_active());
        },
        6 => {
            let dec = state.on_dnd_drop(id);
            assert_eq!(dec.release_grab, was_grab && !state.is_proxy_grab_active());
            if dec.dropped.is_some() {
                assert!(!state.has_undropped_source());
                assert!(state.active_incoming().is_none());
                assert_eq!(state.is_proxy_grab_active(), was_internal);
            }
        },
        7 => {
            let dec = state.on_source_drop_performed(id);
            assert_eq!(dec.release_grab, was_grab && !state.is_proxy_grab_active());
        },
        8 => {
            let dec = state.on_source_finished_or_cancelled(id);
            assert_eq!(dec.release_grab, was_grab && !state.is_proxy_grab_active());
        },
        9 => {
            let dec = state.on_source_destroyed(id);
            assert_eq!(dec.release_grab, was_grab && !state.is_proxy_grab_active());
        },
        10 => {
            let dec = state.on_incoming_surface_destroyed(surface);
            assert_eq!(dec.release_grab, was_grab && !state.is_proxy_grab_active());
        },
        11 => {
            let dec = state.on_session_locked();
            assert!(!state.is_proxy_grab_active());
            assert!(!state.has_undropped_source());
            assert!(!state.is_internal_drag_active());
            assert!(state.active_incoming().is_none());
            assert_eq!(dec.cancelled_internal_drag, was_internal);
            assert_eq!(dec.release_grab, was_grab);
        },
        _ => {
            let dec = state.on_disconnect();
            assert!(state.is_idle());
            assert_eq!(dec.cancelled_internal_drag, was_internal);
            assert_eq!(dec.release_grab, was_grab);
        },
    }

    assert!(state.check_invariant());
}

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

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::ActiveIncomingDndState;
use super::DndEnterDecision;
use super::ServerDndGrabState;
use super::StartDragDecision;
use super::StartInternalDragDecision;

fn sid(id: u64) -> WlSurfaceId {
    WlSurfaceId(id)
}

#[test]
fn test_incoming_surface_destroy_releases_proxy_grab_when_no_undropped_source() {
    let mut dnd = ServerDndGrabState::new();
    assert!(dnd.is_idle());
    assert!(dnd.check_invariant());

    assert_eq!(
        dnd.on_dnd_enter(10, sid(1), false),
        DndEnterDecision::Entered {
            left_previous: None,
            install_grab: true,
        },
    );
    assert!(dnd.is_proxy_grab_active());
    assert!(dnd.check_invariant());

    // Target surface destroyed before DnDLeave must release ProxyDndGrab.
    let destroyed = dnd.on_incoming_surface_destroyed(sid(1));
    assert_eq!(destroyed.cleared_offer_id, Some(10));
    assert!(destroyed.release_grab);
    assert!(!dnd.is_proxy_grab_active());
    assert!(dnd.is_idle());
    assert!(dnd.check_invariant());

    // Late DnDLeave after surface destroy is a clean no-op.
    let late_leave = dnd.on_dnd_leave(10);
    assert_eq!(late_leave.left, None);
    assert!(!late_leave.release_grab);
    assert!(dnd.check_invariant());
}

#[test]
fn test_session_lock_tears_down_incoming_and_blocks_new_enters() {
    let mut dnd = ServerDndGrabState::new();

    // Host-to-remote incoming drag active when screen locks.
    assert_eq!(
        dnd.on_dnd_enter(20, sid(2), false),
        DndEnterDecision::Entered {
            left_previous: None,
            install_grab: true,
        },
    );
    let locked = dnd.on_session_locked();
    assert_eq!(locked.cancelled_undropped_source_id, None);
    assert!(!locked.cancelled_internal_drag);
    assert_eq!(
        locked.left_incoming,
        Some(ActiveIncomingDndState {
            offer_id: 20,
            surface: sid(2),
        }),
    );
    assert!(locked.release_grab);
    assert!(!dnd.is_proxy_grab_active());
    assert!(dnd.check_invariant());

    // DnDEnter, StartDrag, and StartInternalDrag while locked are rejected cleanly.
    assert_eq!(
        dnd.on_dnd_enter(21, sid(2), true),
        DndEnterDecision::IgnoredLocked,
    );
    assert_eq!(dnd.on_start_drag(1, true), StartDragDecision::DeniedLocked);
    assert_eq!(
        dnd.on_start_internal_drag(true),
        StartInternalDragDecision::DeniedLocked,
    );
    assert!(dnd.is_idle());
    assert!(dnd.check_invariant());
}

#[test]
fn test_self_drag_keeps_grab_across_leave_and_releases_on_drop_or_cancel() {
    let mut dnd = ServerDndGrabState::new();

    assert_eq!(
        dnd.on_start_drag(1, false),
        StartDragDecision::Started {
            replaced_source_id: None,
            install_grab: true,
        },
    );
    assert!(dnd.check_invariant());

    // Entering destination reuses the already-active ProxyDndGrab.
    assert_eq!(
        dnd.on_dnd_enter(50, sid(2), false),
        DndEnterDecision::Entered {
            left_previous: None,
            install_grab: false,
        },
    );
    assert_eq!(dnd.on_dnd_motion(50), Some(sid(2)));
    assert_eq!(dnd.on_dnd_motion(999), None);

    // Leaving destination while remote source is undropped retains the grab.
    let leave = dnd.on_dnd_leave(50);
    assert!(leave.left.is_some());
    assert!(!leave.release_grab);
    assert!(dnd.is_proxy_grab_active());
    assert!(dnd.check_invariant());

    // Re-entering and dropping releases the grab and marks source dropped.
    assert_eq!(
        dnd.on_dnd_enter(51, sid(3), false),
        DndEnterDecision::Entered {
            left_previous: None,
            install_grab: false,
        },
    );
    let drop_res = dnd.on_dnd_drop(51);
    assert!(drop_res.dropped.is_some());
    assert!(drop_res.release_grab);
    assert!(!dnd.is_proxy_grab_active());
    assert!(!dnd.has_undropped_source());
    assert!(dnd.check_invariant());

    // Finishing the dropped source clears active_source without double-releasing grab.
    let fin = dnd.on_source_finished_or_cancelled(1);
    assert!(fin.matched);
    assert!(!fin.release_grab);
    assert!(dnd.is_idle());
    assert!(dnd.check_invariant());
}

#[test]
fn test_internal_drag_holds_and_releases_proxy_grab() {
    let mut dnd = ServerDndGrabState::<WlSurfaceId>::new();
    assert_eq!(
        dnd.on_start_internal_drag(false),
        StartInternalDragDecision::Started {
            left_previous: None,
            install_grab: true,
        },
    );
    assert!(dnd.is_internal_drag_active());
    assert!(dnd.is_proxy_grab_active());
    assert!(dnd.check_invariant());

    let finished = dnd.on_finish_internal_drag();
    assert!(finished.was_active);
    assert!(finished.release_grab);
    assert!(dnd.is_idle());
    assert!(dnd.check_invariant());
}

#[test]
fn test_disconnect_clears_dropped_source_and_incoming_drag() {
    let mut dnd = ServerDndGrabState::new();
    dnd.on_start_drag(7, false);
    dnd.on_dnd_enter(70, sid(1), false);
    let disc = dnd.on_disconnect();
    assert_eq!(disc.cancelled_source_id, Some(7));
    assert!(!disc.cancelled_internal_drag);
    assert_eq!(
        disc.left_incoming,
        Some(ActiveIncomingDndState {
            offer_id: 70,
            surface: sid(1),
        }),
    );
    assert!(disc.release_grab);
    assert!(dnd.is_idle());
    assert!(dnd.check_invariant());
}

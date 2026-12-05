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

//! Server wire tests for `zwp_pointer_constraints_v1`.

use std::sync::Arc;
use std::sync::Mutex;

use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::Lifetime;

use super::WaylandTestHarness;
use super::WirePointerConstraintEvent;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::PointerConstraintEvent;
use crate::serialization::wayland::PointerConstraintKind;
use crate::serialization::wayland::PointerConstraintLifetime;
use crate::serialization::wayland::PointerConstraintRequest;
use crate::serialization::wayland::RectangleKind;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_constraints_already_constrained_protocol_error_wire() {
    #[derive(Copy, Clone)]
    enum DuplicatePair {
        LockThenLock,
        LockThenConfine,
        ConfineThenLock,
        ConfineThenConfine,
    }

    for pair in [
        DuplicatePair::LockThenLock,
        DuplicatePair::LockThenConfine,
        DuplicatePair::ConfineThenLock,
        DuplicatePair::ConfineThenConfine,
    ] {
        let mut h = WaylandTestHarness::new(true);
        assert_eq!(
            h.client_data
                .pointer_constraints_global
                .map(|(_, version)| version),
            Some(1),
            "wprsd must advertise zwp_pointer_constraints_v1 at version 1."
        );
        let pc = h
            .client_data
            .pointer_constraints
            .clone()
            .expect("wprsd must advertise zwp_pointer_constraints_v1.");
        let compositor = h.client_data.compositor.clone().unwrap();
        let pointer = h.client_data.pointer.clone().unwrap();

        let surface = compositor.create_surface(&h.qh, ());
        surface.commit();
        h.roundtrip();
        h.drain_requests();

        let events_1 = Arc::new(Mutex::new(Vec::new()));
        let events_2 = Arc::new(Mutex::new(Vec::new()));

        let _first_lock;
        let _first_confine;
        match pair {
            DuplicatePair::LockThenLock | DuplicatePair::LockThenConfine => {
                _first_lock = Some(pc.lock_pointer(
                    &surface,
                    &pointer,
                    None,
                    Lifetime::Persistent,
                    &h.qh,
                    Arc::clone(&events_1),
                ));
                _first_confine = None;
            },
            DuplicatePair::ConfineThenLock | DuplicatePair::ConfineThenConfine => {
                _first_lock = None;
                _first_confine = Some(pc.confine_pointer(
                    &surface,
                    &pointer,
                    None,
                    Lifetime::Oneshot,
                    &h.qh,
                    Arc::clone(&events_1),
                ));
            },
        }
        h.roundtrip();
        assert_eq!(h.state.live_pointer_constraint_count(), 1);
        let created = h.drain_requests();
        assert_eq!(created.len(), 1);

        let _dup_lock;
        let _dup_confine;
        match pair {
            DuplicatePair::LockThenLock | DuplicatePair::ConfineThenLock => {
                _dup_lock = Some(pc.lock_pointer(
                    &surface,
                    &pointer,
                    None,
                    Lifetime::Persistent,
                    &h.qh,
                    Arc::clone(&events_2),
                ));
                _dup_confine = None;
            },
            DuplicatePair::LockThenConfine | DuplicatePair::ConfineThenConfine => {
                _dup_lock = None;
                _dup_confine = Some(pc.confine_pointer(
                    &surface,
                    &pointer,
                    None,
                    Lifetime::Oneshot,
                    &h.qh,
                    Arc::clone(&events_2),
                ));
            },
        }
        let err = h.try_roundtrip().expect(
            "Duplicate pointer constraint on the same surface must trigger AlreadyConstrained.",
        );
        assert_eq!(
            err.code,
            zwp_pointer_constraints_v1::Error::AlreadyConstrained as u32
        );
        // Posting the protocol error disconnects this client on `wayland-server`
        // (tearing down its original constraint once), so the rejected duplicate
        // must never emit a second `Create` or double-`Destroy`.
        let post_err_reqs = h.drain_requests();
        assert!(
            !post_err_reqs.iter().any(|req| matches!(
                req,
                Request::PointerConstraint(PointerConstraintRequest::Create { .. })
            )),
            "Rejected duplicate must not emit Create: {post_err_reqs:?}"
        );
        let destroy_count = post_err_reqs
            .iter()
            .filter(|req| {
                matches!(
                    req,
                    Request::PointerConstraint(PointerConstraintRequest::Destroy { .. })
                )
            })
            .count();
        assert!(
            destroy_count <= 1,
            "Rejected duplicate must not double-destroy the live constraint: {post_err_reqs:?}"
        );
        assert_eq!(h.state.live_pointer_constraint_count(), 0);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_constraints_lock_confine_double_buffered_oneshot_lock_and_reconnect_wire() {
    let mut h = WaylandTestHarness::new(true);
    let pc = h
        .client_data
        .pointer_constraints
        .clone()
        .expect("wprsd must advertise zwp_pointer_constraints_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let pointer = h.client_data.pointer.clone().unwrap();

    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let _tl_a = xdg_a.get_toplevel(&h.qh, ());
    surface_a.commit();

    let surface_b = compositor.create_surface(&h.qh, ());
    let xdg_b = xdg_wm_base.get_xdg_surface(&surface_b, &h.qh, ());
    let _tl_b = xdg_b.get_toplevel(&h.qh, ());
    surface_b.commit();
    h.roundtrip();

    let sid_a = h.server_surface_id(&surface_a);
    let sid_b = h.server_surface_id(&surface_b);
    let conn_id = h.conn_id.unwrap();
    h.drain_requests();

    // 1. `lock_pointer` with an initial `wl_region` forwards `Create`
    //    immediately with the exact region snapshot.
    let init_region = compositor.create_region(&h.qh, ());
    init_region.add(10, 20, 100, 80);
    let events_a = Arc::new(Mutex::new(Vec::new()));
    let lock_a = pc.lock_pointer(
        &surface_a,
        &pointer,
        Some(&init_region),
        Lifetime::Persistent,
        &h.qh,
        Arc::clone(&events_a),
    );
    init_region.destroy();
    h.roundtrip();

    let expected_init_region = Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle {
            loc: (10, 20).into(),
            size: (100, 80).into(),
        },
    )]);
    let (id_a, cs_a) = match h.drain_requests().as_slice() {
        [
            Request::PointerConstraint(PointerConstraintRequest::Create {
                id,
                surface,
                kind,
                lifetime,
                region,
            }),
        ] => {
            assert_eq!(surface.surface, sid_a);
            assert_eq!(*kind, PointerConstraintKind::Locked);
            assert_eq!(*lifetime, PointerConstraintLifetime::Persistent);
            assert_eq!(*region, Some(expected_init_region));
            (*id, *surface)
        },
        other => panic!("Expected single PointerConstraintRequest::Create, got {other:?}"),
    };
    assert_eq!(h.state.live_pointer_constraint_count(), 1);

    // 2. Double-buffered `set_region` and `set_cursor_position_hint` must NOT
    //    forward before `wl_surface.commit()`, and MUST forward after
    //    `SurfaceRequestPayload::Commit` once committed.
    let updated_region = compositor.create_region(&h.qh, ());
    updated_region.add(5, 6, 40, 50);
    updated_region.subtract(10, 10, 8, 8);
    lock_a.set_region(Some(&updated_region));
    updated_region.destroy();
    lock_a.set_cursor_position_hint(24.5, 36.25);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Double-buffered set_region and set_cursor_position_hint must wait for wl_surface.commit."
    );

    surface_a.commit();
    h.roundtrip();
    let expected_updated_region = Region::from_rects(vec![
        (
            RectangleKind::Add,
            Rectangle {
                loc: (5, 6).into(),
                size: (40, 50).into(),
            },
        ),
        (
            RectangleKind::Subtract,
            Rectangle {
                loc: (10, 10).into(),
                size: (8, 8).into(),
            },
        ),
    ]);
    let committed_reqs = h.drain_requests();
    assert_eq!(
        committed_reqs,
        vec![
            Request::PointerConstraint(PointerConstraintRequest::SetRegion {
                id: id_a,
                region: Some(expected_updated_region.clone()),
            }),
            Request::PointerConstraint(PointerConstraintRequest::SetCursorPositionHint {
                id: id_a,
                x: 24.5,
                y: 36.25,
            }),
        ]
    );

    // 3. `Persistent` activation/deactivation deduplicates duplicate events
    //    and allows reactivation.
    for ev in [
        PointerConstraintEvent::Active { id: id_a },
        PointerConstraintEvent::Active { id: id_a },
        PointerConstraintEvent::Inactive { id: id_a },
        PointerConstraintEvent::Inactive { id: id_a },
        PointerConstraintEvent::Active { id: id_a },
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::PointerConstraint(ev)));
    }
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![
            WirePointerConstraintEvent::Locked,
            WirePointerConstraintEvent::Unlocked,
            WirePointerConstraintEvent::Locked,
        ]
    );

    // 4. `Oneshot` `confine_pointer` transitions to defunct after
    //    `Active -> Inactive`, ignores subsequent `Active`, and frees the
    //    surface slot immediately without triggering `AlreadyConstrained`.
    let events_b1 = Arc::new(Mutex::new(Vec::new()));
    let confine_b1 = pc.confine_pointer(
        &surface_b,
        &pointer,
        None,
        Lifetime::Oneshot,
        &h.qh,
        Arc::clone(&events_b1),
    );
    h.roundtrip();
    let id_b1 = match h.drain_requests().as_slice() {
        [
            Request::PointerConstraint(PointerConstraintRequest::Create {
                id,
                surface,
                kind,
                lifetime,
                region,
            }),
        ] => {
            assert_eq!(surface.surface, sid_b);
            assert_eq!(*kind, PointerConstraintKind::Confined);
            assert_eq!(*lifetime, PointerConstraintLifetime::Oneshot);
            assert_eq!(*region, None);
            *id
        },
        other => panic!("Expected Create for confine_b1, got {other:?}"),
    };
    assert_eq!(h.state.live_pointer_constraint_count(), 2);

    for ev in [
        PointerConstraintEvent::Active { id: id_b1 },
        PointerConstraintEvent::Inactive { id: id_b1 },
        PointerConstraintEvent::Active { id: id_b1 },
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::PointerConstraint(ev)));
    }
    h.roundtrip();
    assert_eq!(
        *events_b1.lock().unwrap(),
        vec![
            WirePointerConstraintEvent::Confined,
            WirePointerConstraintEvent::Unconfined,
        ]
    );
    assert_eq!(h.state.live_pointer_constraint_count(), 1);
    confine_b1.destroy();
    h.roundtrip();

    // 5. `SessionLocked(true)` deactivates active constraints, suppresses wire
    //    forwarding while locked, and `SessionLocked(false)` resyncs live
    //    non-defunct constraints with their latest committed state.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![
            WirePointerConstraintEvent::Locked,
            WirePointerConstraintEvent::Unlocked,
            WirePointerConstraintEvent::Locked,
            WirePointerConstraintEvent::Unlocked,
        ]
    );

    // Create a never-activated `Oneshot` constraint on surface B while locked
    // (must NOT forward while locked, MUST be included on unlock resync) and
    // update `lock_a`'s cursor hint while locked.
    let events_b2 = Arc::new(Mutex::new(Vec::new()));
    let confine_b2 = pc.confine_pointer(
        &surface_b,
        &pointer,
        None,
        Lifetime::Oneshot,
        &h.qh,
        Arc::clone(&events_b2),
    );
    lock_a.set_cursor_position_hint(77.5, 88.75);
    surface_a.commit();
    h.roundtrip();
    let locked_pc_reqs: Vec<_> = h
        .drain_requests()
        .into_iter()
        .filter(|req| matches!(req, Request::PointerConstraint(_)))
        .collect();
    assert!(
        locked_pc_reqs.is_empty(),
        "No PointerConstraint requests may be forwarded while session-locked: {locked_pc_reqs:?}"
    );
    assert_eq!(h.state.live_pointer_constraint_count(), 2);

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.roundtrip();
    let unlock_pc_reqs: Vec<_> = h
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::PointerConstraint(pc_req) => Some(pc_req),
            _ => None,
        })
        .collect();
    assert!(
        unlock_pc_reqs.contains(&PointerConstraintRequest::Create {
            id: id_a,
            surface: cs_a,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: Some(expected_updated_region.clone()),
        }),
        "Unlock resync must replay Persistent lock_a with updated region: {unlock_pc_reqs:?}"
    );
    assert!(
        unlock_pc_reqs.contains(&PointerConstraintRequest::SetCursorPositionHint {
            id: id_a,
            x: 77.5,
            y: 88.75,
        }),
        "Unlock resync must replay latest committed cursor position hint: {unlock_pc_reqs:?}"
    );
    let id_b2 = unlock_pc_reqs
        .iter()
        .find_map(|req| match req {
            PointerConstraintRequest::Create {
                id,
                surface,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Oneshot,
                region: None,
            } if surface.surface == sid_b => Some(*id),
            _ => None,
        })
        .expect("Unlock resync must include never-activated Oneshot confine_b2.");
    assert_ne!(id_b2, id_b1);
    assert!(
        !unlock_pc_reqs.iter().any(|req| match req {
            PointerConstraintRequest::Create { id, .. } => *id == id_b1,
            _ => false,
        }),
        "Defunct Oneshot constraint must never be replayed on unlock."
    );

    // 6. Re-activate `lock_a`, then disconnect `wprsc` -> `lock_a` receives
    //    `Unlocked`; reconnect resyncs both live non-defunct constraints.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerConstraint(PointerConstraintEvent::Active {
            id: id_a,
        })),
    );
    h.roundtrip();
    assert_eq!(
        events_a.lock().unwrap().last().copied(),
        Some(WirePointerConstraintEvent::Locked)
    );

    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(
        events_a.lock().unwrap().last().copied(),
        Some(WirePointerConstraintEvent::Unlocked)
    );

    h.connect_wprsc();
    let reconnect_pc_reqs: Vec<_> = h
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::PointerConstraint(pc_req) => Some(pc_req),
            _ => None,
        })
        .collect();
    assert!(
        reconnect_pc_reqs.contains(&PointerConstraintRequest::Create {
            id: id_a,
            surface: cs_a,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: Some(expected_updated_region),
        })
    );
    assert!(
        reconnect_pc_reqs.contains(&PointerConstraintRequest::SetCursorPositionHint {
            id: id_a,
            x: 77.5,
            y: 88.75,
        })
    );
    assert!(reconnect_pc_reqs.iter().any(|req| {
        matches!(
            req,
            PointerConstraintRequest::Create {
                id,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Oneshot,
                ..
            } if *id == id_b2
        )
    }));

    // 7. Destroying `surface_a` while `lock_a` is active deactivates `lock_a`
    //    and emits `PointerConstraintRequest::Destroy` strictly BEFORE
    //    `SurfaceRequestPayload::Destroyed`.
    let conn_id2 = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::PointerConstraint(PointerConstraintEvent::Active {
            id: id_a,
        })),
    );
    h.roundtrip();
    let unlocked_before = events_a
        .lock()
        .unwrap()
        .iter()
        .filter(|&&ev| ev == WirePointerConstraintEvent::Unlocked)
        .count();

    surface_a.destroy();
    h.roundtrip();
    let unlocked_after = events_a
        .lock()
        .unwrap()
        .iter()
        .filter(|&&ev| ev == WirePointerConstraintEvent::Unlocked)
        .count();
    assert_eq!(unlocked_after, unlocked_before + 1);
    let destroy_reqs = h.drain_requests();
    let pc_destroy_idx = destroy_reqs
        .iter()
        .position(|req| {
            *req == Request::PointerConstraint(PointerConstraintRequest::Destroy { id: id_a })
        })
        .expect("Surface destruction must emit PointerConstraintRequest::Destroy.");
    let surf_destroy_idx = destroy_reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Destroyed,
                    ..
                }) if *surface == sid_a
            )
        })
        .expect("Surface destruction must emit SurfaceRequestPayload::Destroyed.");
    assert!(
        pc_destroy_idx < surf_destroy_idx,
        "PointerConstraintRequest::Destroy must precede SurfaceRequestPayload::Destroyed: {destroy_reqs:?}"
    );
    assert_eq!(h.state.live_pointer_constraint_count(), 1);

    lock_a.destroy();
    confine_b2.destroy();
    surface_b.destroy();
    h.roundtrip();
    assert_eq!(h.state.live_pointer_constraint_count(), 0);
}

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

//! Server wire tests for `zwp_keyboard_shortcuts_inhibit_v1` and
//! `zwp_xwayland_keyboard_grab_v1`.

use std::sync::Arc;
use std::sync::Mutex;

use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1;

use super::WaylandTestHarness;
use super::WireKeyboardShortcutsInhibitEvent;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::wayland::KeyboardShortcutsInhibitEvent;
use crate::serialization::wayland::KeyboardShortcutsInhibitRequest;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;

#[test]
#[cfg_attr(miri, ignore)]
fn test_keyboard_shortcuts_inhibit_v1_active_inactive_dedup_lock_and_surface_destroy_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert_eq!(
        h.client_data
            .keyboard_shortcuts_inhibit_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_keyboard_shortcuts_inhibit_manager_v1 at version 1."
    );
    assert_eq!(
        h.client_data
            .xwayland_keyboard_grab_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_xwayland_keyboard_grab_manager_v1 at version 1."
    );

    let mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .expect("wprsd must advertise zwp_keyboard_shortcuts_inhibit_manager_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();
    let conn_id = h.conn_id.unwrap();

    // Committed surface `a` and uncommitted surface `b`.
    let surface_a = compositor.create_surface(&h.qh, ());
    surface_a.commit();
    let surface_b = compositor.create_surface(&h.qh, ());
    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    h.drain_requests();

    // 1. Inhibitor takes effect immediately without commit (0 -> 1).
    let events_a = Arc::new(Mutex::new(Vec::new()));
    let inh_a = mgr.inhibit_shortcuts(&surface_a, &seat, &h.qh, Arc::clone(&events_a));
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 1);
    let cs_a = match &reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_a);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true), got {other:?}"),
    };
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);
    assert!(events_a.lock().unwrap().is_empty());

    // 2. Inhibitor starts inactive: `active: false` before `active: true` emits nothing.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            },
        )),
    );
    h.roundtrip();
    assert!(
        events_a.lock().unwrap().is_empty(),
        "Inactive inhibitor must not emit spurious inactive event."
    );

    // 3. `active: true` delivers once; duplicate `active: true` is deduplicated.
    for _ in 0..2 {
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::KeyboardShortcutsInhibit(
                KeyboardShortcutsInhibitEvent {
                    surface: cs_a,
                    active: true,
                },
            )),
        );
    }
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );

    // 4. `active: false` delivers once; duplicate `active: false` is deduplicated.
    for _ in 0..2 {
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::KeyboardShortcutsInhibit(
                KeyboardShortcutsInhibitEvent {
                    surface: cs_a,
                    active: false,
                },
            )),
        );
    }
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![
            WireKeyboardShortcutsInhibitEvent::Active,
            WireKeyboardShortcutsInhibitEvent::Inactive,
        ]
    );

    // 5. `SessionLocked(true)` deactivates an active inhibitor and suppresses
    //    `active: true` while locked; unlocking allows re-activation.
    events_a.lock().unwrap().clear();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            },
        )),
    );
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            },
        )),
    );
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![
            WireKeyboardShortcutsInhibitEvent::Active,
            WireKeyboardShortcutsInhibitEvent::Inactive,
        ]
    );

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            },
        )),
    );
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![
            WireKeyboardShortcutsInhibitEvent::Active,
            WireKeyboardShortcutsInhibitEvent::Inactive,
            WireKeyboardShortcutsInhibitEvent::Active,
        ]
    );

    // 6. Explicit destroy emits `inhibit: false` and allows immediate re-creation.
    inh_a.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: false,
            }
        )]
    );
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 0);

    let events_a2 = Arc::new(Mutex::new(Vec::new()));
    let inh_a2 = mgr.inhibit_shortcuts(&surface_a, &seat, &h.qh, Arc::clone(&events_a2));
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            }
        )]
    );

    // 7. Destroying uncommitted `surface_b` while its inhibitor is active emits
    //    `KeyboardShortcutsInhibit(false)` strictly BEFORE `Surface(Destroyed)`
    //    and does NOT emit `Inactive` (per spec).
    let events_b = Arc::new(Mutex::new(Vec::new()));
    let inh_b = mgr.inhibit_shortcuts(&surface_b, &seat, &h.qh, Arc::clone(&events_b));
    h.roundtrip();
    let sid_b = h.server_surface_id(&surface_b);
    let reqs_b = h.drain_requests();
    assert_eq!(reqs_b.len(), 1);
    let cs_b = match &reqs_b[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => {
            assert_eq!(surface.surface, sid_b);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true) for surface_b, got {other:?}"),
    };
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_b,
                active: true,
            },
        )),
    );
    h.roundtrip();
    assert_eq!(
        *events_b.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );

    surface_b.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
                surface: cs_b,
                inhibit: false,
            }),
            Request::Surface(SurfaceRequest {
                client: cs_b.client,
                surface: sid_b,
                payload: SurfaceRequestPayload::Destroyed,
            }),
        ]
    );
    assert_eq!(
        *events_b.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active],
        "Destroying wl_surface must not emit inactive event on the inhibitor."
    );
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);

    // Late destroy of `inh_b` after surface destruction is a clean no-op.
    inh_b.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    inh_a2.destroy();
    h.roundtrip();
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_keyboard_shortcuts_inhibit_already_inhibited_protocol_error_and_duplicate_seat_bind() {
    // 1. Duplicate `inhibit_shortcuts` on the same `(surface, seat)` raises
    //    `already_inhibited` protocol error (code 0).
    let mut h = WaylandTestHarness::new(true);
    let mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let _inh1 = mgr.inhibit_shortcuts(&surface, &seat, &h.qh, Arc::new(Mutex::new(Vec::new())));
    h.roundtrip();
    h.drain_requests();

    let _inh2 = mgr.inhibit_shortcuts(&surface, &seat, &h.qh, Arc::new(Mutex::new(Vec::new())));
    let err = h
        .try_roundtrip()
        .expect("Duplicate inhibit_shortcuts on same (surface, seat) must raise protocol error.");
    assert_eq!(
        err.code,
        zwp_keyboard_shortcuts_inhibit_manager_v1::Error::AlreadyInhibited as u32
    );

    // 2. Binding `wl_seat` a SECOND time on the same client must STILL trigger
    //    `already_inhibited` rather than bypassing the check via distinct WlSeat ObjectIds.
    let mut h2 = WaylandTestHarness::new(true);
    let mgr2 = h2
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let compositor2 = h2.client_data.compositor.clone().unwrap();
    let seat_a = h2.client_data.seat.clone().unwrap();
    let (seat_name, seat_ver) = h2.client_data.seat_global.unwrap();
    let seat_b = h2
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<WlSeat, _, _>(seat_name, seat_ver.min(7), &h2.qh, ());

    let surface2 = compositor2.create_surface(&h2.qh, ());
    let _inh_a =
        mgr2.inhibit_shortcuts(&surface2, &seat_a, &h2.qh, Arc::new(Mutex::new(Vec::new())));
    h2.roundtrip();
    h2.drain_requests();

    let _inh_b =
        mgr2.inhibit_shortcuts(&surface2, &seat_b, &h2.qh, Arc::new(Mutex::new(Vec::new())));
    let err2 = h2.try_roundtrip().expect(
        "Duplicate inhibit_shortcuts via second wl_seat bind must raise already_inhibited.",
    );
    assert_eq!(
        err2.code,
        zwp_keyboard_shortcuts_inhibit_manager_v1::Error::AlreadyInhibited as u32
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_keyboard_shortcuts_inhibit_disconnect_and_wprsc_reconnect_resync_wire() {
    let mut h = WaylandTestHarness::new(true);
    let mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();
    let conn_id = h.conn_id.unwrap();

    let surface_1 = compositor.create_surface(&h.qh, ());
    let xdg_1 = xdg_wm_base.get_xdg_surface(&surface_1, &h.qh, ());
    let _tl_1 = xdg_1.get_toplevel(&h.qh, ());
    surface_1.commit();

    let surface_2 = compositor.create_surface(&h.qh, ());
    let xdg_2 = xdg_wm_base.get_xdg_surface(&surface_2, &h.qh, ());
    let _tl_2 = xdg_2.get_toplevel(&h.qh, ());
    surface_2.commit();
    h.roundtrip();
    let sid_1 = h.server_surface_id(&surface_1);
    let sid_2 = h.server_surface_id(&surface_2);
    h.drain_requests();

    let events_1 = Arc::new(Mutex::new(Vec::new()));
    let events_2 = Arc::new(Mutex::new(Vec::new()));
    let _inh_1 = mgr.inhibit_shortcuts(&surface_1, &seat, &h.qh, Arc::clone(&events_1));
    let inh_2 = mgr.inhibit_shortcuts(&surface_2, &seat, &h.qh, Arc::clone(&events_2));
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let cs_1 = match &reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => {
            assert_eq!(surface.surface, sid_1);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true) for surface_1, got {other:?}"),
    };
    assert!(matches!(
        reqs[1],
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest { surface, inhibit: true })
            if surface.surface == sid_2
    ));

    // Activate ONLY `surface_1` (leave `surface_2` inactive).
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_1,
                active: true,
            },
        )),
    );
    h.roundtrip();
    assert_eq!(
        *events_1.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );
    assert!(events_2.lock().unwrap().is_empty());

    // Extra client creates an inhibitor and disconnects abruptly.
    let mut extra = h.add_extra_client();
    let extra_compositor = extra.client_data.compositor.clone().unwrap();
    let extra_seat = extra.client_data.seat.clone().unwrap();
    let extra_mgr = extra
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let extra_surface = extra_compositor.create_surface(&extra.qh, ());
    let _extra_inh = extra_mgr.inhibit_shortcuts(
        &extra_surface,
        &extra_seat,
        &extra.qh,
        Arc::new(Mutex::new(Vec::new())),
    );
    h.roundtrip_extra(&mut extra);
    let extra_reqs = h.drain_requests();
    assert_eq!(extra_reqs.len(), 1);
    let cs_extra = match &extra_reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => *surface,
        other => panic!("Expected KeyboardShortcutsInhibit(true) for extra client, got {other:?}"),
    };
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 3);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 3);

    drop(extra);
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    let disconnect_reqs = h.drain_requests();
    let uninhibit_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
                surface: cs_extra,
                inhibit: false,
            })
        })
        .expect("Abrupt client disconnect must emit KeyboardShortcutsInhibit(false).");
    let surf_destroy_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::Surface(SurfaceRequest {
                client: cs_extra.client,
                surface: cs_extra.surface,
                payload: SurfaceRequestPayload::Destroyed,
            })
        })
        .expect("Abrupt client disconnect must emit Surface(Destroyed).");
    assert!(
        uninhibit_idx < surf_destroy_idx,
        "KeyboardShortcutsInhibit(false) must precede Surface(Destroyed): {disconnect_reqs:?}"
    );
    assert!(disconnect_reqs.contains(&Request::ClientDisconnected(cs_extra.client)));
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 2);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 2);

    // Disconnect `wprsc`: active `surface_1` receives `Inactive`; inactive
    // `surface_2` receives NO spurious `Inactive`. Destroy `inh_2` while detached,
    // then reconnect `wprsc` and verify resync replays ONLY `surface_1` after Commit.
    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(
        *events_1.lock().unwrap(),
        vec![
            WireKeyboardShortcutsInhibitEvent::Active,
            WireKeyboardShortcutsInhibitEvent::Inactive,
        ]
    );
    assert!(
        events_2.lock().unwrap().is_empty(),
        "Inactive inhibitor must not receive spurious inactive on wprsc disconnect."
    );

    inh_2.destroy();
    h.roundtrip();
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    let commit_1_idx = resync_reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                }) if *surface == sid_1
            )
        })
        .expect("Reconnect resync must emit Surface(Commit) for surface_1.");
    let ksi_resyncs: Vec<(usize, KeyboardShortcutsInhibitRequest)> = resync_reqs
        .iter()
        .enumerate()
        .filter_map(|(idx, req)| match *req {
            Request::KeyboardShortcutsInhibit(r) => Some((idx, r)),
            _ => None,
        })
        .collect();
    assert_eq!(
        ksi_resyncs.len(),
        1,
        "Reconnect resync must replay only live inhibited surface_1: {resync_reqs:?}"
    );
    assert_eq!(
        ksi_resyncs[0].1,
        KeyboardShortcutsInhibitRequest {
            surface: cs_1,
            inhibit: true,
        }
    );
    assert!(
        commit_1_idx < ksi_resyncs[0].0,
        "Surface(Commit) must precede KeyboardShortcutsInhibit resync: {resync_reqs:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xwayland_keyboard_grab_v1_refcounting_disconnect_and_coexistence_wire() {
    let mut h = WaylandTestHarness::new(true);
    let ksi_mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let grab_mgr = h
        .client_data
        .xwayland_keyboard_grab_manager
        .clone()
        .unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();
    let conn_id = h.conn_id.unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    h.drain_requests();

    // 1. Multi-grab refcounting (0 -> 1 -> 2 -> 1 -> 0).
    let g1 = grab_mgr.grab_keyboard(&surface, &seat, &h.qh, ());
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 1);
    let cs = match &reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => {
            assert_eq!(surface.surface, sid);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true), got {other:?}"),
    };
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 1);

    let g2 = grab_mgr.grab_keyboard(&surface, &seat, &h.qh, ());
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 2);

    // Host activates inhibition while grabs hold the surface.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs,
                active: true,
            },
        )),
    );
    h.roundtrip();

    // 2. Coexistence: creating a `zwp_keyboard_shortcuts_inhibitor_v1` on the
    //    same surface while XWayland grabs exist MUST NOT raise `already_inhibited`,
    //    emits NO duplicate wire `inhibit: true`, and immediately receives `Active`
    //    since host inhibition is already active!
    let inh_events = Arc::new(Mutex::new(Vec::new()));
    let inh = ksi_mgr.inhibit_shortcuts(&surface, &seat, &h.qh, Arc::clone(&inh_events));
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        *inh_events.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 2);

    // Destroying both grabs keeps inhibition active while `inh` is alive.
    g1.destroy();
    g2.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 0);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);

    // Adding a grab back, then destroying `inh`, STILL keeps inhibition active!
    let g3 = grab_mgr.grab_keyboard(&surface, &seat, &h.qh, ());
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    inh.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 0);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 1);

    // Destroying final grab `g3` (1 -> 0) emits `inhibit: false`.
    g3.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs,
                inhibit: false,
            }
        )]
    );
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 0);

    // 3. Abrupt extra-client disconnect with active XWayland grab cleans up and
    //    emits `inhibit: false` strictly BEFORE `Surface(Destroyed)`.
    let mut extra = h.add_extra_client();
    let extra_compositor = extra.client_data.compositor.clone().unwrap();
    let extra_seat = extra.client_data.seat.clone().unwrap();
    let extra_grab_mgr = extra
        .client_data
        .xwayland_keyboard_grab_manager
        .clone()
        .unwrap();
    let extra_surface = extra_compositor.create_surface(&extra.qh, ());
    let _extra_grab = extra_grab_mgr.grab_keyboard(&extra_surface, &extra_seat, &extra.qh, ());
    h.roundtrip_extra(&mut extra);
    let extra_reqs = h.drain_requests();
    assert_eq!(extra_reqs.len(), 1);
    let cs_extra = match &extra_reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => *surface,
        other => panic!("Expected KeyboardShortcutsInhibit(true) for extra grab, got {other:?}"),
    };
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 1);

    drop(extra);
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    let disconnect_reqs = h.drain_requests();
    let uninhibit_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
                surface: cs_extra,
                inhibit: false,
            })
        })
        .expect("Abrupt grab client disconnect must emit KeyboardShortcutsInhibit(false).");
    let surf_destroy_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::Surface(SurfaceRequest {
                client: cs_extra.client,
                surface: cs_extra.surface,
                payload: SurfaceRequestPayload::Destroyed,
            })
        })
        .expect("Abrupt grab client disconnect must emit Surface(Destroyed).");
    assert!(uninhibit_idx < surf_destroy_idx);
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 0);
}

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

//! Server wire tests for `wl_touch` capability advertisement, multi-touch
//! forwarding, v5 version gating, `SerialMap` integration, and cancellation.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_seat as client_seat;

use super::WaylandTestHarness;
use super::WireTouchEvent;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::geometry::Point;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::TouchEvent;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::Move;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;

fn last_committed_surface_id(reqs: &[Request]) -> WlSurfaceId {
    reqs.iter()
        .rev()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
                ..
            }) => Some(*surface),
            _ => None,
        })
        .expect("Expected SurfaceRequestPayload::Commit.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wl_touch_multitouch_v5_gating_serial_map_cancel_and_lifecycle_wire() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();

    // Initially `wprsd` does not advertise `Capability::Touch`.
    assert!(!h.state.has_touch_capability());
    assert!(h.client_data.touch.is_none());
    assert_eq!(
        h.client_data.seat_global.map(|(_, version)| version),
        Some(9)
    );

    // Enable touch capability dynamically; Client 1 (wl_seat v7) receives
    // `Capability::Touch` and binds `wl_touch`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(true))),
    );
    h.roundtrip();
    assert!(h.state.has_touch_capability());
    assert!(h.client_data.touch.is_some());
    assert_eq!(h.client_data.touch.as_ref().unwrap().version(), 7);

    // Duplicate `Capability(true)` must be a no-op (not flap or invalidate `wl_touch`).
    let caps_before = h.client_data.seat_capabilities.len();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(true))),
    );
    h.roundtrip();
    assert_eq!(h.client_data.seat_capabilities.len(), caps_before);

    // Add Client 2 bound at `wl_seat` v5 to verify v6 `shape`/`orientation`
    // version gating and multi-client frame/cancel isolation.
    let mut c2 = h.add_extra_client_with_seat_version(5);
    assert_eq!(c2.client_data.touch.as_ref().unwrap().version(), 5);

    // Create two committed toplevel surfaces on Client 1 (A and B) and one on
    // Client 2 (C).
    let c1_comp = h.client_data.compositor.clone().unwrap();
    let c1_xdg = h.client_data.xdg_wm_base.clone().unwrap();
    let surf_a = c1_comp.create_surface(&h.qh, ());
    let xdg_a = c1_xdg.get_xdg_surface(&surf_a, &h.qh, ());
    let tl_a = xdg_a.get_toplevel(&h.qh, ());
    surf_a.commit();
    h.roundtrip();
    let sid_a = last_committed_surface_id(&h.drain_requests());

    let surf_b = c1_comp.create_surface(&h.qh, ());
    let xdg_b = c1_xdg.get_xdg_surface(&surf_b, &h.qh, ());
    let _tl_b = xdg_b.get_toplevel(&h.qh, ());
    surf_b.commit();
    h.roundtrip();
    let sid_b = last_committed_surface_id(&h.drain_requests());

    let c2_comp = c2.client_data.compositor.clone().unwrap();
    let c2_xdg = c2.client_data.xdg_wm_base.clone().unwrap();
    let surf_c = c2_comp.create_surface(&c2.qh, ());
    let xdg_c = c2_xdg.get_xdg_surface(&surf_c, &c2.qh, ());
    let _tl_c = xdg_c.get_toplevel(&c2.qh, ());
    surf_c.commit();
    h.roundtrip_extra(&mut c2);
    let sid_c = last_committed_surface_id(&h.drain_requests());

    // 1. Multi-touch across two Client 1 surfaces (A, B) AND Client 2 surface C
    //    (v5) in a single frame:
    //    - Secondary finger on B keeps B's surface (not forced onto A).
    //    - v7 Client 1 receives shape + orientation + one frame.
    //    - v5 Client 2 receives down + one frame, and ZERO shape/orientation.
    for ev in [
        TouchEvent::Down {
            serial: 4242,
            time: 100,
            surface_id: sid_a,
            id: 0,
            position: Point { x: 10.5, y: 20.25 },
        },
        TouchEvent::Down {
            serial: 4243,
            time: 100,
            surface_id: sid_b,
            id: 1,
            position: Point { x: 30.0, y: 40.5 },
        },
        TouchEvent::Down {
            serial: 4244,
            time: 100,
            surface_id: sid_c,
            id: 2,
            position: Point { x: 5.25, y: 6.75 },
        },
        TouchEvent::Shape {
            id: 0,
            major: 16.5,
            minor: 9.0,
        },
        TouchEvent::Orientation {
            id: 0,
            orientation: -45.0,
        },
        TouchEvent::Shape {
            id: 2,
            major: 12.0,
            minor: 8.0,
        },
        TouchEvent::Orientation {
            id: 2,
            orientation: 90.0,
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::Touch(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);

    assert_eq!(h.state.active_touch_slot_count(), 3);
    assert_eq!(h.client_data.touch_events.len(), 5);
    let down_a_serial = match &h.client_data.touch_events[0] {
        WireTouchEvent::Down {
            serial,
            time,
            surface_id,
            id,
            x,
            y,
        } => {
            assert_eq!(*time, 100);
            assert_eq!(*surface_id, surf_a.id());
            assert_eq!(*id, 0);
            assert_eq!((*x, *y), (10.5, 20.25));
            *serial
        },
        other => panic!("Expected Down on surface A, got {other:?}"),
    };
    let down_b_serial = match &h.client_data.touch_events[1] {
        WireTouchEvent::Down {
            serial,
            time,
            surface_id,
            id,
            x,
            y,
        } => {
            assert_eq!(*time, 100);
            assert_eq!(*surface_id, surf_b.id());
            assert_eq!(*id, 1);
            assert_eq!((*x, *y), (30.0, 40.5));
            *serial
        },
        other => panic!("Expected Down on surface B, got {other:?}"),
    };
    assert_eq!(
        h.client_data.touch_events[2],
        WireTouchEvent::Shape {
            id: 0,
            major: 16.5,
            minor: 9.0,
        }
    );
    assert_eq!(
        h.client_data.touch_events[3],
        WireTouchEvent::Orientation {
            id: 0,
            orientation: -45.0,
        }
    );
    assert_eq!(h.client_data.touch_events[4], WireTouchEvent::Frame);

    // Client 2 (v5) must receive only Down + Frame, no shape/orientation.
    assert_eq!(c2.client_data.touch_events.len(), 2);
    assert!(matches!(
        &c2.client_data.touch_events[0],
        WireTouchEvent::Down {
            time: 100,
            surface_id,
            id: 2,
            x,
            y,
            ..
        } if *surface_id == surf_c.id() && (*x, *y) == (5.25, 6.75)
    ));
    assert_eq!(c2.client_data.touch_events[1], WireTouchEvent::Frame);
    h.client_data.touch_events.clear();
    c2.client_data.touch_events.clear();

    // 2. Shape-only frame for v5 Client 2 must emit NEITHER shape NOR an empty
    //    frame, and motion for Client 1 must NOT send a frame to Client 2.
    for ev in [
        TouchEvent::Shape {
            id: 2,
            major: 14.0,
            minor: 7.0,
        },
        TouchEvent::Orientation {
            id: 2,
            orientation: 30.0,
        },
        TouchEvent::Motion {
            time: 110,
            id: 0,
            position: Point { x: 15.0, y: 25.0 },
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::Touch(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);
    assert_eq!(
        h.client_data.touch_events,
        vec![
            WireTouchEvent::Motion {
                time: 110,
                id: 0,
                x: 15.0,
                y: 25.0,
            },
            WireTouchEvent::Frame,
        ]
    );
    assert!(
        c2.client_data.touch_events.is_empty(),
        "v5 client must not receive shape/orientation or empty frames: {:?}",
        c2.client_data.touch_events
    );
    h.client_data.touch_events.clear();

    // 3. `SerialMap` integration: `xdg_toplevel.move` with `down_a_serial`
    //    maps back to host serial 4242, and `xdg_popup.grab` with
    //    `down_b_serial` maps back to host serial 4243.
    let seat = h.client_data.seat.clone().unwrap();
    tl_a._move(&seat, down_a_serial);
    let popup_surf = c1_comp.create_surface(&h.qh, ());
    let popup_xdg = c1_xdg.get_xdg_surface(&popup_surf, &h.qh, ());
    let positioner = c1_xdg.create_positioner(&h.qh, ());
    positioner.set_size(100, 80);
    positioner.set_anchor_rect(0, 0, 10, 10);
    let popup = popup_xdg.get_popup(Some(&xdg_b), &positioner, &h.qh, ());
    popup.grab(&seat, down_b_serial);
    popup_surf.commit();
    h.roundtrip();

    let reqs = h.drain_requests();
    assert!(
        reqs.iter().any(|req| matches!(
            req,
            Request::Toplevel(ToplevelRequest {
                payload: ToplevelRequestPayload::Move(Move { serial: 4242 }),
                ..
            })
        )),
        "Expected touch-initiated xdg_toplevel.move with host serial 4242, got {reqs:?}"
    );
    assert!(
        reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if matches!(&state.role, Some(Role::XdgPopup(p)) if p.grab_serial == Some(4243))
        )),
        "Expected touch-initiated xdg_popup.grab with host serial 4243, got {reqs:?}"
    );
    popup.destroy();
    popup_xdg.destroy();
    popup_surf.destroy();
    positioner.destroy();
    h.roundtrip();
    h.drain_requests();

    // 4. `Up` on slot 0 registers host serial 6161 in `SerialMap`, and `Cancel`
    //    AFTER `Frame` (between frames!) cleanly cancels both Client 1 (slot 1)
    //    and Client 2 (slot 2) exactly once each.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Up {
            serial: 6161,
            time: 120,
            id: 0,
        })),
    );
    h.state
        .handle_event(conn_id, RecvType::Object(Event::Touch(TouchEvent::Frame)));
    h.roundtrip();
    assert_eq!(h.client_data.touch_events.len(), 2);
    let up_serial = match &h.client_data.touch_events[0] {
        WireTouchEvent::Up {
            serial,
            time: 120,
            id: 0,
        } => *serial,
        other => panic!("Expected Up on slot 0, got {other:?}"),
    };
    assert_eq!(h.client_data.touch_events[1], WireTouchEvent::Frame);
    assert_eq!(
        h.state
            .session
            .as_ref()
            .unwrap()
            .serial_map
            .get(up_serial.into()),
        Some(6161)
    );
    h.client_data.touch_events.clear();

    // Post-frame Cancel (pending_frame is empty) MUST deliver Cancel to both
    // remaining active clients, and a duplicate Cancel must be a no-op.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::Touch(TouchEvent::Cancel)));
    h.state
        .handle_event(conn_id, RecvType::Object(Event::Touch(TouchEvent::Cancel)));
    h.roundtrip();
    h.roundtrip_extra(&mut c2);
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert_eq!(h.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    assert_eq!(c2.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    h.client_data.touch_events.clear();
    c2.client_data.touch_events.clear();

    // 5. Unknown surface & non-finite floats are ignored cleanly without
    //    emitting events or leaking active slots.
    for bad in [
        TouchEvent::Down {
            serial: 7001,
            time: 130,
            surface_id: WlSurfaceId(999_999),
            id: 5,
            position: Point { x: 1.0, y: 2.0 },
        },
        TouchEvent::Down {
            serial: 7002,
            time: 130,
            surface_id: sid_a,
            id: 6,
            position: Point {
                x: f64::NAN,
                y: 2.0,
            },
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::Touch(bad)));
    }
    h.roundtrip();
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert!(h.client_data.touch_events.is_empty());

    // 6. Destroying surface A while finger 0 is on A and finger 1 is on B sends
    //    synthetic `up(0)` + `frame` without cancelling finger 1 (and without
    //    inserting the synthetic serial into `SerialMap`).
    for ev in [
        TouchEvent::Down {
            serial: 8001,
            time: 140,
            surface_id: sid_a,
            id: 0,
            position: Point { x: 1.0, y: 1.0 },
        },
        TouchEvent::Down {
            serial: 8002,
            time: 140,
            surface_id: sid_b,
            id: 1,
            position: Point { x: 2.0, y: 2.0 },
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::Touch(ev)));
    }
    h.roundtrip();
    h.client_data.touch_events.clear();

    tl_a.destroy();
    xdg_a.destroy();
    surf_a.destroy();
    h.roundtrip();
    assert_eq!(h.state.active_touch_slot_count(), 1);
    assert_eq!(h.client_data.touch_events.len(), 2);
    let synth_up_serial = match &h.client_data.touch_events[0] {
        WireTouchEvent::Up { serial, id: 0, .. } => *serial,
        other => panic!("Expected synthetic Up(0) on surface A destroy, got {other:?}"),
    };
    assert_eq!(h.client_data.touch_events[1], WireTouchEvent::Frame);
    assert!(
        h.state
            .session
            .as_ref()
            .unwrap()
            .serial_map
            .get(synth_up_serial.into())
            .is_none(),
        "Synthetic surface-destroy up serial must not be recorded in SerialMap."
    );
    h.client_data.touch_events.clear();

    // 7. `SessionLocked(true)` cancels remaining active finger 1 and suppresses
    //    new touches while locked; unlock restores touch forwarding.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Down {
            serial: 8003,
            time: 150,
            surface_id: sid_b,
            id: 3,
            position: Point { x: 3.0, y: 3.0 },
        })),
    );
    h.state
        .handle_event(conn_id, RecvType::Object(Event::Touch(TouchEvent::Frame)));
    h.roundtrip();
    h.roundtrip_extra(&mut c2);
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert_eq!(h.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    assert!(
        c2.client_data.touch_events.is_empty(),
        "Idle Client 2 must not receive spurious Cancel on lock."
    );
    h.client_data.touch_events.clear();

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Down {
            serial: 8004,
            time: 160,
            surface_id: sid_b,
            id: 4,
            position: Point { x: 7.0, y: 8.0 },
        })),
    );
    h.state
        .handle_event(conn_id, RecvType::Object(Event::Touch(TouchEvent::Frame)));
    h.roundtrip();
    assert_eq!(h.state.active_touch_slot_count(), 1);
    h.client_data.touch_events.clear();

    // 8. `Capability(false)` cancels active touches first and removes
    //    `Capability::Touch` from `wl_seat`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(false))),
    );
    h.roundtrip();
    assert!(!h.state.has_touch_capability());
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert_eq!(h.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    assert!(h.client_data.touch.is_none());
    assert!(
        !h.client_data
            .seat_capabilities
            .last()
            .unwrap()
            .contains(client_seat::Capability::Touch)
    );
    h.client_data.touch_events.clear();

    // 9. Re-enable touch, start a touch point, then disconnect `wprsc`:
    //    `end_session` must emit `Cancel` AND remove `Capability::Touch`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(true))),
    );
    h.roundtrip();
    assert!(h.client_data.touch.is_some());
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Down {
            serial: 9001,
            time: 170,
            surface_id: sid_b,
            id: 9,
            position: Point { x: 1.0, y: 2.0 },
        })),
    );
    h.state
        .handle_event(conn_id, RecvType::Object(Event::Touch(TouchEvent::Frame)));
    h.roundtrip();
    h.client_data.touch_events.clear();

    h.disconnect_wprsc();
    h.roundtrip();
    assert!(!h.state.has_touch_capability());
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert_eq!(h.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    assert!(h.client_data.touch.is_none());
}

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

//! Server wire tests for `wp_pointer_warp_v1`.

use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_pointer::WlPointer as ServerWlPointer;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay::utils::Point as SmithayPoint;
use smithay::utils::Serial;
use smithay::wayland::pointer_warp::PointerWarpHandler;
use wayland_client::Proxy;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::PointerEvent;
use wprs_proto::serialization::wayland::PointerEventKind;
use wprs_proto::serialization::wayland::PointerWarpRequest;
use wprs_proto::serialization::wayland::WlSurfaceId;

use super::WaylandTestHarness;

fn send_pointer_enter(h: &mut WaylandTestHarness, surface_id: WlSurfaceId, host_serial: u32) {
    let conn_id = h.conn_id.expect("wprsc must be connected.");
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id,
            position: Point { x: 10.0, y: 20.0 },
            kind: PointerEventKind::Enter {
                serial: host_serial,
            },
        }])),
    );
}

fn send_pointer_leave(h: &mut WaylandTestHarness, surface_id: WlSurfaceId, host_serial: u32) {
    let conn_id = h.conn_id.expect("wprsc must be connected.");
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id,
            position: Point { x: 10.0, y: 20.0 },
            kind: PointerEventKind::Leave {
                serial: host_serial,
            },
        }])),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_warp_v1_forwarding_validation_isolation_and_suppression_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert_eq!(
        h.client_data
            .pointer_warp_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise wp_pointer_warp_v1 at version 1."
    );
    let warp_mgr = h
        .client_data
        .pointer_warp
        .clone()
        .expect("wprsd must advertise wp_pointer_warp_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let pointer_a = h.client_data.pointer.clone().unwrap();

    // Committed toplevel surface A1, second committed surface A2 (same client),
    // unindexed bare surface U1, and uncommitted toplevel surface U2.
    let surface_a1 = compositor.create_surface(&h.qh, ());
    let xdg_a1 = xdg_wm_base.get_xdg_surface(&surface_a1, &h.qh, ());
    let _tl_a1 = xdg_a1.get_toplevel(&h.qh, ());
    surface_a1.commit();

    let surface_a2 = compositor.create_surface(&h.qh, ());
    let xdg_a2 = xdg_wm_base.get_xdg_surface(&surface_a2, &h.qh, ());
    let tl_a2 = xdg_a2.get_toplevel(&h.qh, ());
    surface_a2.commit();

    let surface_u1 = compositor.create_surface(&h.qh, ());

    let surface_u2 = compositor.create_surface(&h.qh, ());
    let xdg_u2 = xdg_wm_base.get_xdg_surface(&surface_u2, &h.qh, ());
    let _tl_u2 = xdg_u2.get_toplevel(&h.qh, ());

    h.roundtrip();
    let sid_a1 = h.server_surface_id(&surface_a1);
    let sid_a2 = h.server_surface_id(&surface_a2);
    let object_map_len_before = h.state.object_map.len();
    let conn_id = h.conn_id.unwrap();
    h.drain_requests();

    // 1. Before any pointer enter (`current_focus() == None`), warps are ignored.
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 12.5, 24.25, 1);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer without pointer focus must be ignored."
    );

    // 2. Deliver host pointer enter (host serial 4242) -> client receives
    //    server enter serial mapped in `SerialMap`.
    send_pointer_enter(&mut h, sid_a1, 4242);
    h.roundtrip();
    let server_enter_serial = h
        .client_data
        .last_pointer_enter_serial
        .expect("Client must receive wl_pointer.enter serial.");
    h.drain_requests();

    // Valid focused warp forwards exact coordinates and translated host serial,
    // and repeated warps keep working because `SerialMap::get` is non-destructive.
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 42.5, 19.25, server_enter_serial);
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 80.0, 12.75, server_enter_serial);
    // Same-client second committed surface also forwards with the enter serial
    // per `pointer-warp-v1.xml`.
    warp_mgr.warp_pointer(&surface_a2, &pointer_a, 5.5, 6.5, server_enter_serial);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 3);
    let cs_a1 = match &reqs[0] {
        Request::PointerWarp(PointerWarpRequest {
            surface,
            position,
            serial,
        }) => {
            assert_eq!(surface.surface, sid_a1);
            assert_eq!(*position, Point { x: 42.5, y: 19.25 });
            assert_eq!(*serial, 4242);
            *surface
        },
        other => panic!("Expected Request::PointerWarp, got {other:?}"),
    };
    let cs_a2 = ClientSurface {
        client: cs_a1.client,
        surface: sid_a2,
    };
    assert_eq!(
        reqs[1],
        Request::PointerWarp(PointerWarpRequest {
            surface: cs_a1,
            position: Point { x: 80.0, y: 12.75 },
            serial: 4242,
        })
    );
    assert_eq!(
        reqs[2],
        Request::PointerWarp(PointerWarpRequest {
            surface: cs_a2,
            position: Point { x: 5.5, y: 6.5 },
            serial: 4242,
        })
    );
    assert_eq!(
        h.state
            .active_session()
            .unwrap()
            .serial_map
            .get(server_enter_serial.into()),
        Some(4242),
        "warp_pointer must use non-destructive SerialMap::get."
    );

    // 3. Unknown serial is ignored.
    warp_mgr.warp_pointer(
        &surface_a1,
        &pointer_a,
        10.0,
        10.0,
        server_enter_serial.wrapping_add(999),
    );
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer with unknown serial must be ignored."
    );

    // 4. Unindexed and uncommitted surfaces are ignored without polluting
    //    `object_map`; once committed, warping succeeds.
    warp_mgr.warp_pointer(&surface_u1, &pointer_a, 1.0, 2.0, server_enter_serial);
    warp_mgr.warp_pointer(&surface_u2, &pointer_a, 3.0, 4.0, server_enter_serial);
    h.roundtrip();
    assert_eq!(
        h.state.object_map.len(),
        object_map_len_before,
        "warp_pointer on unindexed surface must not insert into object_map."
    );
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer on unindexed/uncommitted surfaces must be ignored."
    );

    surface_u2.commit();
    h.roundtrip();
    let sid_u2 = h.server_surface_id(&surface_u2);
    h.drain_requests();
    warp_mgr.warp_pointer(&surface_u2, &pointer_a, 3.5, 4.5, server_enter_serial);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::PointerWarp(PointerWarpRequest {
            surface: ClientSurface {
                client: cs_a1.client,
                surface: sid_u2,
            },
            position: Point { x: 3.5, y: 4.5 },
            serial: 4242,
        })]
    );

    // Resolve live server-side `WlSurface` and `WlPointer` handles for Client A
    // so we can directly test non-finite coords, dead resources, and client
    // mismatch guards.
    let oid_a1 = h.state.object_map.get(&sid_a1).unwrap().clone();
    let server_client_a = h.state.dh.get_client(oid_a1.clone()).unwrap();
    let server_surface_a1: ServerWlSurface = server_client_a
        .object_from_protocol_id(&h.state.dh, oid_a1.protocol_id())
        .unwrap();
    let server_pointer_a: ServerWlPointer = server_client_a
        .object_from_protocol_id(&h.state.dh, pointer_a.id().protocol_id())
        .unwrap();
    let oid_a2 = h.state.object_map.get(&sid_a2).unwrap().clone();
    let server_surface_a2: ServerWlSurface = server_client_a
        .object_from_protocol_id(&h.state.dh, oid_a2.protocol_id())
        .unwrap();

    // 5. Non-finite coordinates are ignored.
    for (x, y) in [
        (f64::NAN, 10.0),
        (10.0, f64::NAN),
        (f64::INFINITY, 10.0),
        (10.0, f64::NEG_INFINITY),
    ] {
        PointerWarpHandler::warp_pointer(
            &mut h.state,
            server_surface_a1.clone(),
            server_pointer_a.clone(),
            SmithayPoint::from((x, y)),
            Serial::from(server_enter_serial),
        );
    }
    assert!(
        h.drain_requests().is_empty(),
        "Non-finite coordinates must be ignored."
    );

    // 6. Dead surface (`!is_alive()`) is ignored.
    tl_a2.destroy();
    xdg_a2.destroy();
    surface_a2.destroy();
    h.roundtrip();
    h.drain_requests();
    assert!(!server_surface_a2.is_alive());
    PointerWarpHandler::warp_pointer(
        &mut h.state,
        server_surface_a2,
        server_pointer_a,
        SmithayPoint::from((12.0, 14.0)),
        Serial::from(server_enter_serial),
    );
    assert!(
        h.drain_requests().is_empty(),
        "Dead wl_surface must be ignored."
    );

    // 7. Cross-client isolation: while Client A holds focus, Client B cannot
    //    warp onto Client B's surface (even guessing Client A's serial), and
    //    mismatched surface/pointer clients are ignored.
    let mut client_b = h.add_extra_client();
    let comp_b = client_b.client_data.compositor.clone().unwrap();
    let wm_b = client_b.client_data.xdg_wm_base.clone().unwrap();
    let pointer_b = client_b.client_data.pointer.clone().unwrap();
    let warp_mgr_b = client_b
        .client_data
        .pointer_warp
        .clone()
        .expect("Second client must bind wp_pointer_warp_v1.");
    let surface_b = comp_b.create_surface(&client_b.qh, ());
    let xdg_b = wm_b.get_xdg_surface(&surface_b, &client_b.qh, ());
    let _tl_b = xdg_b.get_toplevel(&client_b.qh, ());
    surface_b.commit();
    h.roundtrip_extra(&mut client_b);
    let oid_b = h
        .state
        .object_map
        .values()
        .find(|oid| {
            oid.protocol_id() == surface_b.id().protocol_id()
                && h.state.dh.get_client((*oid).clone()).ok().as_ref() != Some(&server_client_a)
        })
        .expect("Client B surface must be registered in object_map.")
        .clone();
    let server_client_b = h.state.dh.get_client(oid_b).unwrap();
    assert_ne!(server_client_a, server_client_b);
    let server_pointer_b: ServerWlPointer = server_client_b
        .object_from_protocol_id(&h.state.dh, pointer_b.id().protocol_id())
        .unwrap();
    h.drain_requests();

    warp_mgr_b.warp_pointer(&surface_b, &pointer_b, 20.0, 30.0, server_enter_serial);
    h.roundtrip_extra(&mut client_b);
    assert!(
        h.drain_requests().is_empty(),
        "Unfocused Client B must not be allowed to warp while Client A has focus."
    );

    // Mismatched surface (Client A) and pointer (Client B) is ignored.
    PointerWarpHandler::warp_pointer(
        &mut h.state,
        server_surface_a1.clone(),
        server_pointer_b,
        SmithayPoint::from((20.0, 30.0)),
        Serial::from(server_enter_serial),
    );
    assert!(
        h.drain_requests().is_empty(),
        "Mismatched surface/pointer client ownership must be ignored."
    );

    // Dead pointer (`!is_alive()`) is ignored.
    let second_pointer_a = h.client_data.seat.as_ref().unwrap().get_pointer(&h.qh, ());
    h.roundtrip();
    let server_second_pointer_a: ServerWlPointer = server_client_a
        .object_from_protocol_id(&h.state.dh, second_pointer_a.id().protocol_id())
        .unwrap();
    second_pointer_a.release();
    h.roundtrip();
    assert!(!server_second_pointer_a.is_alive());
    PointerWarpHandler::warp_pointer(
        &mut h.state,
        server_surface_a1,
        server_second_pointer_a,
        SmithayPoint::from((12.0, 14.0)),
        Serial::from(server_enter_serial),
    );
    assert!(
        h.drain_requests().is_empty(),
        "Dead wl_pointer must be ignored."
    );

    // 8. After `wl_pointer.leave`, Client A no longer holds focus so warps are
    //    ignored until focus returns.
    send_pointer_leave(&mut h, sid_a1, 4243);
    h.roundtrip();
    h.drain_requests();
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 15.0, 16.0, server_enter_serial);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer after wl_pointer.leave must be ignored."
    );

    send_pointer_enter(&mut h, sid_a1, 4343);
    h.roundtrip();
    let enter_serial_2 = h
        .client_data
        .last_pointer_enter_serial
        .expect("Client must receive second wl_pointer.enter serial.");
    h.drain_requests();

    // 9. `SessionLocked(true)` suppresses warps; `SessionLocked(false)` resumes
    //    without replay.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 25.0, 35.0, enter_serial_2);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer must be suppressed while SessionLocked(true)."
    );

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unlocking must not replay suppressed pointer warps."
    );
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 25.0, 35.0, enter_serial_2);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::PointerWarp(PointerWarpRequest {
            surface: cs_a1,
            position: Point { x: 25.0, y: 35.0 },
            serial: 4343,
        })]
    );

    // 10. Detached (`wprsc` disconnected) suppresses warps; reconnect does not
    //     replay them and clears `SerialMap` so stale serials are rejected,
    //     while a fresh post-reconnect enter enables warping again.
    h.disconnect_wprsc();
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 50.0, 60.0, enter_serial_2);
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert!(
        !resync_reqs
            .iter()
            .any(|req| matches!(req, Request::PointerWarp(_))),
        "Reconnect resync must not replay detached pointer warps: {resync_reqs:?}"
    );
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 50.0, 60.0, enter_serial_2);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Stale pre-reconnect serial must be rejected after reconnect."
    );

    send_pointer_enter(&mut h, sid_a1, 5555);
    h.roundtrip();
    let enter_serial_3 = h
        .client_data
        .last_pointer_enter_serial
        .expect("Client must receive post-reconnect wl_pointer.enter serial.");
    h.drain_requests();
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 70.5, 81.25, enter_serial_3);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::PointerWarp(PointerWarpRequest {
            surface: cs_a1,
            position: Point { x: 70.5, y: 81.25 },
            serial: 5555,
        })]
    );

    // 11. Explicit destructor `warp_mgr.destroy()` succeeds cleanly with no error.
    warp_mgr.destroy();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying wp_pointer_warp_v1 must not trigger a protocol error."
    );
}

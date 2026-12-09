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

//! Server wire tests for `xdg_system_bell_v1`.

use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay::wayland::xdg_system_bell::XdgSystemBellHandler;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::wayland::SystemBellRequest;

use super::WaylandTestHarness;

#[test]
#[cfg_attr(miri, ignore)]
fn test_system_bell_v1_ring_surface_resolution_and_suppression_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert_eq!(
        h.client_data.system_bell_global.map(|(_, version)| version),
        Some(1),
        "wprsd must advertise xdg_system_bell_v1 at version 1."
    );
    let bell = h
        .client_data
        .system_bell
        .clone()
        .expect("wprsd must advertise xdg_system_bell_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    // Committed toplevel surface A, uncommitted bare surface B, and
    // uncommitted xdg_toplevel surface C.
    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let _tl_a = xdg_a.get_toplevel(&h.qh, ());
    surface_a.commit();

    let surface_b = compositor.create_surface(&h.qh, ());

    let surface_c = compositor.create_surface(&h.qh, ());
    let xdg_c = xdg_wm_base.get_xdg_surface(&surface_c, &h.qh, ());
    let tl_c = xdg_c.get_toplevel(&h.qh, ());

    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    let object_map_len_before = h.state.object_map.len();
    let conn_id = h.conn_id.unwrap();
    h.drain_requests();

    // 1. `ring(Some(committed_surface))` and `ring(None)` forward cleanly.
    bell.ring(Some(&surface_a));
    bell.ring(None);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let cs_a = match &reqs[0] {
        Request::SystemBell(SystemBellRequest { surface: Some(cs) }) => {
            assert_eq!(cs.surface, sid_a);
            *cs
        },
        other => panic!("Expected SystemBell(Some(cs_a)), got {other:?}"),
    };
    assert_eq!(
        reqs[1],
        Request::SystemBell(SystemBellRequest { surface: None })
    );

    // 2. Unindexed bare surface B degrades cleanly to `surface: None` without
    //    inserting into `object_map`, and uncommitted toplevel surface C
    //    degrades to `surface: None` until committed.
    bell.ring(Some(&surface_b));
    bell.ring(Some(&surface_c));
    h.roundtrip();
    assert_eq!(
        h.state.object_map.len(),
        object_map_len_before,
        "ring() on an unindexed surface must not insert into object_map."
    );
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::SystemBell(SystemBellRequest { surface: None }),
            Request::SystemBell(SystemBellRequest { surface: None }),
        ]
    );

    // Once C commits, `ring(Some(&surface_c))` forwards `Some(cs_c)`.
    surface_c.commit();
    h.roundtrip();
    let sid_c = h.server_surface_id(&surface_c);
    h.drain_requests();
    bell.ring(Some(&surface_c));
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::SystemBell(SystemBellRequest {
            surface: Some(wprs_proto::serialization::wayland::ClientSurface {
                client: cs_a.client,
                surface: sid_c,
            }),
        })]
    );

    // 3. Dead `WlSurface` (`!is_alive()`) is ignored cleanly.
    let oid_c = h.state.object_map.get(&sid_c).unwrap().clone();
    let server_client = h.state.dh.get_client(oid_c.clone()).unwrap();
    let server_surface_c: ServerWlSurface = server_client
        .object_from_protocol_id(&h.state.dh, oid_c.protocol_id())
        .unwrap();
    assert!(server_surface_c.is_alive());
    tl_c.destroy();
    xdg_c.destroy();
    surface_c.destroy();
    h.roundtrip();
    h.drain_requests();
    assert!(!server_surface_c.is_alive());
    XdgSystemBellHandler::ring(&mut h.state, Some(server_surface_c));
    assert!(
        h.drain_requests().is_empty(),
        "ring() for a dead WlSurface must be ignored."
    );

    // 4. `SessionLocked(true)` suppresses both associated and unassociated
    //    rings; `SessionLocked(false)` restores forwarding without replay.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    bell.ring(Some(&surface_a));
    bell.ring(None);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "ring() must be suppressed while SessionLocked(true)."
    );

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unlocking must not replay suppressed system bells."
    );
    bell.ring(Some(&surface_a));
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })]
    );

    // 5. Detached (`wprsc` disconnected) suppresses rings, and reconnect does
    //    not replay them (fire-and-forget), while subsequent rings forward.
    h.disconnect_wprsc();
    bell.ring(Some(&surface_a));
    bell.ring(None);
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert!(
        !resync_reqs
            .iter()
            .any(|req| matches!(req, Request::SystemBell(_))),
        "Reconnect resync must not replay detached system bells: {resync_reqs:?}"
    );

    bell.ring(Some(&surface_a));
    bell.ring(None);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::SystemBell(SystemBellRequest {
                surface: Some(cs_a),
            }),
            Request::SystemBell(SystemBellRequest { surface: None }),
        ]
    );

    // 6. Explicit destructor `bell.destroy()` succeeds cleanly with no error.
    bell.destroy();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying xdg_system_bell_v1 must not trigger a protocol error."
    );
}

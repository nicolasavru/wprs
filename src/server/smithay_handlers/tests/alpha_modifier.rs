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

use std::os::unix::net::UnixStream;
use std::sync::Arc;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1;

use super::WaylandTestHarness;
use super::WireClientData;
use crate::serialization::Request;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::smithay_handlers::ClientState;

fn last_committed_alpha(reqs: &[Request], target: WlSurfaceId) -> Option<Option<u32>> {
    reqs.iter().rev().find_map(|req| match req {
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(state),
            ..
        }) if *surface == target => Some(state.alpha_multiplier),
        _ => None,
    })
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_alpha_modifier_v1_double_buffering_destroy_recreate_subsurface_and_reconnect_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert_eq!(
        h.client_data.alpha_modifier_global.map(|(_, v)| v),
        Some(1),
        "wprsd must advertise wp_alpha_modifier_v1 at version 1."
    );

    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let alpha_mgr = h.client_data.alpha_modifier.clone().unwrap();

    // 1. Initial commit with no alpha modifier carries `alpha_multiplier: None`.
    let parent = compositor.create_surface(&h.qh, ());
    let xdg_surface = wm_base.get_xdg_surface(&parent, &h.qh, ());
    let _toplevel = xdg_surface.get_toplevel(&h.qh, ());
    parent.commit();
    h.roundtrip();
    let parent_id = h.server_surface_id(&parent);
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(None)
    );

    // 2. `set_multiplier` is strictly double-buffered: nothing emitted before `commit()`.
    let alpha_1 = alpha_mgr.get_surface(&parent, &h.qh, ());
    alpha_1.set_multiplier(0x8000_0001);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Uncommitted set_multiplier must not emit Surface(Commit)."
    );

    // Committing emits exact raw `u32` (preserving odd LSBs lost by `f32`).
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(0x8000_0001))
    );

    // Unchanged bufferless commit is deduplicated cleanly.
    parent.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unchanged bufferless commit must be deduplicated."
    );

    // 3. `0` (transparent), `u32::MAX` (normalized to `None`), and `u32::MAX - 1`.
    alpha_1.set_multiplier(0);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(0))
    );

    alpha_1.set_multiplier(u32::MAX);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(None)
    );

    alpha_1.set_multiplier(u32::MAX - 1);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(u32::MAX - 1))
    );

    // 4. `destroy()` resets multiplier on the NEXT commit (double-buffered) and
    //    immediately permits creating a new `wp_alpha_modifier_surface_v1`.
    alpha_1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Destroying wp_alpha_modifier_surface_v1 must not emit before wl_surface.commit."
    );

    let alpha_2 = alpha_mgr.get_surface(&parent, &h.qh, ());
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(None),
        "Commit after destroy() + re-get_surface without set_multiplier must apply reset."
    );

    alpha_2.set_multiplier(0x1234_5678);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(0x1234_5678))
    );

    // 5. Synchronized subsurface alpha commits are deferred until parent commits.
    let child = compositor.create_surface(&h.qh, ());
    let _subsurface = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    let child_alpha = alpha_mgr.get_surface(&child, &h.qh, ());
    child_alpha.set_multiplier(0x4000_0003);
    child.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Synchronized subsurface alpha commit must wait for parent commit."
    );

    parent.commit();
    h.roundtrip();
    let child_id = h.server_surface_id(&child);
    let sync_commit_reqs = h.drain_requests();
    assert_eq!(
        last_committed_alpha(&sync_commit_reqs, child_id),
        Some(Some(0x4000_0003))
    );
    assert_eq!(
        last_committed_alpha(&sync_commit_reqs, parent_id),
        Some(Some(0x1234_5678))
    );

    // 6. Detached update + reconnect initial sync carries committed alpha for
    //    both parent and synchronized subsurface.
    h.disconnect_wprsc();
    alpha_2.set_multiplier(0x5555_AAAA);
    parent.commit();
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert_eq!(
        last_committed_alpha(&resync_reqs, parent_id),
        Some(Some(0x5555_AAAA))
    );
    assert_eq!(
        last_committed_alpha(&resync_reqs, child_id),
        Some(Some(0x4000_0003))
    );

    child_alpha.destroy();
    alpha_2.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_alpha_modifier_v1_protocol_errors_and_abrupt_disconnect_wire() {
    // 1. Duplicate `get_surface` on a surface with a live `wp_alpha_modifier_surface_v1`
    //    raises `wp_alpha_modifier_v1::Error::AlreadyConstructed` (code 0).
    let mut h1 = WaylandTestHarness::new(true);
    let comp1 = h1.client_data.compositor.clone().unwrap();
    let mgr1 = h1.client_data.alpha_modifier.clone().unwrap();
    let s1 = comp1.create_surface(&h1.qh, ());
    let _a1 = mgr1.get_surface(&s1, &h1.qh, ());
    h1.roundtrip();
    let _a2 = mgr1.get_surface(&s1, &h1.qh, ());
    let err1 = h1
        .try_roundtrip()
        .expect("Duplicate get_surface must raise already_constructed protocol error.");
    assert_eq!(
        err1.code,
        wp_alpha_modifier_v1::Error::AlreadyConstructed as u32
    );

    // 2. `set_multiplier` after `wl_surface.destroy()` raises `NoSurface` (code 0).
    let mut h2 = WaylandTestHarness::new(true);
    let comp2 = h2.client_data.compositor.clone().unwrap();
    let mgr2 = h2.client_data.alpha_modifier.clone().unwrap();
    let s2 = comp2.create_surface(&h2.qh, ());
    let a2 = mgr2.get_surface(&s2, &h2.qh, ());
    s2.destroy();
    a2.set_multiplier(0x8000_0000);
    let err2 = h2
        .try_roundtrip()
        .expect("set_multiplier after wl_surface.destroy must raise no_surface protocol error.");
    assert_eq!(
        err2.code,
        wp_alpha_modifier_surface_v1::Error::NoSurface as u32
    );

    // 3. `destroy()` after `wl_surface.destroy()` also raises `NoSurface` (code 0).
    let mut h3 = WaylandTestHarness::new(true);
    let comp3 = h3.client_data.compositor.clone().unwrap();
    let mgr3 = h3.client_data.alpha_modifier.clone().unwrap();
    let s3 = comp3.create_surface(&h3.qh, ());
    let a3 = mgr3.get_surface(&s3, &h3.qh, ());
    s3.destroy();
    a3.destroy();
    let err3 = h3
        .try_roundtrip()
        .expect("destroy after wl_surface.destroy must raise no_surface protocol error.");
    assert_eq!(
        err3.code,
        wp_alpha_modifier_surface_v1::Error::NoSurface as u32
    );

    // 4. Abrupt client disconnect with a live `wp_alpha_modifier_surface_v1`
    //    cleans up without panicking or posting spurious protocol errors.
    let mut h4 = WaylandTestHarness::new(true);
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    h4.display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(h4.state.serializer.writer())),
        )
        .unwrap();
    let conn_b = Connection::from_socket(client_sock).unwrap();
    let mut eq_b = conn_b.new_event_queue::<WireClientData>();
    let qh_b = eq_b.handle();
    let mut data_b = WireClientData::default();
    let reg_b = conn_b.display().get_registry(&qh_b, ());
    data_b.registry = Some(reg_b);
    let _ = conn_b.flush();
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    eq_b.blocking_dispatch(&mut data_b).unwrap();

    let comp_b = data_b.compositor.clone().unwrap();
    let mgr_b = data_b.alpha_modifier.clone().unwrap();
    let surf_b = comp_b.create_surface(&qh_b, ());
    let alpha_b = mgr_b.get_surface(&surf_b, &qh_b, ());
    alpha_b.set_multiplier(0x7777_0000);
    surf_b.commit();
    let _ = conn_b.flush();
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    h4.drain_requests();

    // Drop the client connection abruptly without destroying `alpha_b` or `surf_b`.
    drop((alpha_b, surf_b, mgr_b, comp_b, eq_b, data_b, conn_b));
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    assert!(
        h4.drain_requests()
            .iter()
            .any(|req| matches!(req, Request::ClientDisconnected(_))),
        "Abrupt client disconnect must cleanly emit ClientDisconnected."
    );
}

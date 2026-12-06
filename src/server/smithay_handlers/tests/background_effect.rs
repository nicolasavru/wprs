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
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1;

use super::WaylandTestHarness;
use super::WireClientData;
use crate::serialization::Request;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::RectangleKind;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::smithay_handlers::ClientState;

fn last_committed_blur_region(reqs: &[Request], target: WlSurfaceId) -> Option<Option<Region>> {
    reqs.iter().rev().find_map(|req| match req {
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(state),
            ..
        }) if *surface == target => Some(state.blur_region.clone()),
        _ => None,
    })
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ext_background_effect_v1_snapshot_double_buffering_destroy_subsurface_and_reconnect_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert_eq!(
        h.client_data.background_effect_global.map(|(_, v)| v),
        Some(1),
        "wprsd must advertise ext_background_effect_manager_v1 at version 1."
    );
    assert_eq!(
        h.client_data.background_effect_capabilities,
        vec![ext_background_effect_manager_v1::Capability::Blur.bits()],
        "wprsd must advertise Capability::Blur upon bind."
    );

    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let mgr = h.client_data.background_effect_manager.clone().unwrap();

    // 1. Initial commit with no background effect carries `blur_region: None`.
    let parent = compositor.create_surface(&h.qh, ());
    let xdg_surface = wm_base.get_xdg_surface(&parent, &h.qh, ());
    let _toplevel = xdg_surface.get_toplevel(&h.qh, ());
    parent.commit();
    h.roundtrip();
    let parent_id = h.server_surface_id(&parent);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None)
    );

    // 2. `set_blur_region` is double-buffered AND copies `wl_region` contents
    //    at request time: mutating and destroying the `wl_region` before
    //    `wl_surface.commit()` must not affect the committed blur region.
    let be_1 = mgr.get_background_effect(&parent, &h.qh, ());
    let region_1 = compositor.create_region(&h.qh, ());
    region_1.add(0, 0, 200, 150);
    region_1.subtract(20, 20, 40, 30);
    be_1.set_blur_region(Some(&region_1));
    // Mutate and destroy `region_1` BEFORE commit to verify copy semantics.
    region_1.add(500, 500, 99, 99);
    region_1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Uncommitted set_blur_region must not emit Surface(Commit)."
    );

    let expected_1 = Region::from_rects(vec![
        (RectangleKind::Add, Rectangle::new(0, 0, 200, 150)),
        (RectangleKind::Subtract, Rectangle::new(20, 20, 40, 30)),
    ]);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_1))
    );

    // Unchanged bufferless commit is deduplicated cleanly.
    parent.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unchanged bufferless commit must be deduplicated."
    );

    // 3. Passing an empty `wl_region` normalizes to `None`.
    let empty_region = compositor.create_region(&h.qh, ());
    be_1.set_blur_region(Some(&empty_region));
    empty_region.destroy();
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None)
    );

    // Re-set a region, then clear via `set_blur_region(None)`.
    let region_2 = compositor.create_region(&h.qh, ());
    region_2.add(10, 12, 80, 60);
    be_1.set_blur_region(Some(&region_2));
    region_2.destroy();
    parent.commit();
    h.roundtrip();
    let expected_2 = Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(10, 12, 80, 60))]);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_2))
    );

    be_1.set_blur_region(None);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None)
    );

    // 4. `ext_background_effect_manager_v1.destroy()` does not affect existing
    //    `ext_background_effect_surface_v1` objects.
    let (mgr_name, _) = h.client_data.background_effect_global.unwrap();
    mgr.destroy();
    let region_after_mgr_destroy = compositor.create_region(&h.qh, ());
    region_after_mgr_destroy.add(5, 6, 70, 50);
    be_1.set_blur_region(Some(&region_after_mgr_destroy));
    region_after_mgr_destroy.destroy();
    parent.commit();
    h.roundtrip();
    let expected_after_mgr_destroy =
        Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(5, 6, 70, 50))]);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_after_mgr_destroy))
    );

    // Rebind manager for subsequent creation tests.
    let mgr_2: ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind(mgr_name, 1, &h.qh, ());

    // 5. `ext_background_effect_surface_v1.destroy()` resets blur on the NEXT
    //    commit (double-buffered) and immediately permits creating a new object.
    be_1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Destroying ext_background_effect_surface_v1 must not emit before wl_surface.commit."
    );

    let be_2 = mgr_2.get_background_effect(&parent, &h.qh, ());
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None),
        "Commit after destroy() + re-create without set_blur_region must apply reset."
    );

    let region_3 = compositor.create_region(&h.qh, ());
    region_3.add(1, 2, 120, 90);
    be_2.set_blur_region(Some(&region_3));
    region_3.destroy();
    parent.commit();
    h.roundtrip();
    let expected_3 = Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(1, 2, 120, 90))]);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_3.clone()))
    );

    // 6. Synchronized subsurface blur commits wait for parent commit.
    let child = compositor.create_surface(&h.qh, ());
    let _subsurface = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    let child_be = mgr_2.get_background_effect(&child, &h.qh, ());
    let child_region = compositor.create_region(&h.qh, ());
    child_region.add(4, 4, 32, 24);
    child_be.set_blur_region(Some(&child_region));
    child_region.destroy();
    child.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Synchronized subsurface blur commit must wait for parent commit."
    );

    parent.commit();
    h.roundtrip();
    let child_id = h.server_surface_id(&child);
    let expected_child =
        Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(4, 4, 32, 24))]);
    let sync_commit_reqs = h.drain_requests();
    assert_eq!(
        last_committed_blur_region(&sync_commit_reqs, child_id),
        Some(Some(expected_child.clone()))
    );
    assert_eq!(
        last_committed_blur_region(&sync_commit_reqs, parent_id),
        Some(Some(expected_3))
    );

    // 7. Detached update + reconnect initial sync carries committed blur
    //    regions for both parent and synchronized subsurface.
    h.disconnect_wprsc();
    let region_detached = compositor.create_region(&h.qh, ());
    region_detached.add(8, 16, 160, 120);
    be_2.set_blur_region(Some(&region_detached));
    region_detached.destroy();
    parent.commit();
    h.roundtrip();

    let expected_detached =
        Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(8, 16, 160, 120))]);
    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert_eq!(
        last_committed_blur_region(&resync_reqs, parent_id),
        Some(Some(expected_detached))
    );
    assert_eq!(
        last_committed_blur_region(&resync_reqs, child_id),
        Some(Some(expected_child))
    );

    child_be.destroy();
    be_2.destroy();
    mgr_2.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ext_background_effect_v1_protocol_errors_inert_destroy_and_abrupt_disconnect_wire() {
    // 1. Duplicate `get_background_effect` on a surface with a live object
    //    raises `Error::BackgroundEffectExists` (code 0).
    let mut h1 = WaylandTestHarness::new(true);
    let comp1 = h1.client_data.compositor.clone().unwrap();
    let mgr1 = h1.client_data.background_effect_manager.clone().unwrap();
    let s1 = comp1.create_surface(&h1.qh, ());
    let _be1 = mgr1.get_background_effect(&s1, &h1.qh, ());
    h1.roundtrip();
    let _be2 = mgr1.get_background_effect(&s1, &h1.qh, ());
    let err1 = h1
        .try_roundtrip()
        .expect("Duplicate get_background_effect must raise background_effect_exists.");
    assert_eq!(
        err1.code,
        ext_background_effect_manager_v1::Error::BackgroundEffectExists as u32
    );

    // 2. `set_blur_region` after `wl_surface.destroy()` raises
    //    `Error::SurfaceDestroyed` (code 0).
    let mut h2 = WaylandTestHarness::new(true);
    let comp2 = h2.client_data.compositor.clone().unwrap();
    let mgr2 = h2.client_data.background_effect_manager.clone().unwrap();
    let s2 = comp2.create_surface(&h2.qh, ());
    let be2 = mgr2.get_background_effect(&s2, &h2.qh, ());
    s2.destroy();
    be2.set_blur_region(None);
    let err2 = h2
        .try_roundtrip()
        .expect("set_blur_region after wl_surface.destroy must raise surface_destroyed.");
    assert_eq!(
        err2.code,
        ext_background_effect_surface_v1::Error::SurfaceDestroyed as u32
    );

    // 3. `ext_background_effect_surface_v1.destroy()` after `wl_surface.destroy()`
    //    is valid on an inert object and must NOT raise a protocol error.
    let mut h3 = WaylandTestHarness::new(true);
    let comp3 = h3.client_data.compositor.clone().unwrap();
    let mgr3 = h3.client_data.background_effect_manager.clone().unwrap();
    let s3 = comp3.create_surface(&h3.qh, ());
    let be3 = mgr3.get_background_effect(&s3, &h3.qh, ());
    s3.destroy();
    be3.destroy();
    assert!(
        h3.try_roundtrip().is_none(),
        "Destroying an inert ext_background_effect_surface_v1 after wl_surface.destroy must succeed."
    );

    // 4. Abrupt client disconnect with a live `ext_background_effect_surface_v1`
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
    let mgr_b = data_b.background_effect_manager.clone().unwrap();
    let surf_b = comp_b.create_surface(&qh_b, ());
    let be_b = mgr_b.get_background_effect(&surf_b, &qh_b, ());
    let reg_region = comp_b.create_region(&qh_b, ());
    reg_region.add(0, 0, 50, 50);
    be_b.set_blur_region(Some(&reg_region));
    reg_region.destroy();
    surf_b.commit();
    let _ = conn_b.flush();
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    h4.drain_requests();

    // Drop the client connection abruptly without destroying `be_b` or `surf_b`.
    drop((be_b, surf_b, mgr_b, comp_b, eq_b, data_b, conn_b));
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    assert!(
        h4.drain_requests()
            .iter()
            .any(|req| matches!(req, Request::ClientDisconnected(_))),
        "Abrupt client disconnect must cleanly emit ClientDisconnected."
    );
}

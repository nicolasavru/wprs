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

//! Server wire tests for `xdg_toplevel_tag_v1`.

use smithay::reexports::wayland_server::Resource;
use smithay::wayland::xdg_toplevel_tag::XdgToplevelTagHandler;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;

use super::WaylandTestHarness;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_tag_v1_pre_commit_live_dedup_clear_destroy_and_reconnect_wire() {
    let mut h = WaylandTestHarness::new(true);
    let (global_name, global_version) = h
        .client_data
        .toplevel_tag_global
        .expect("wprsd must advertise xdg_toplevel_tag_manager_v1.");
    assert_eq!(
        global_version, 1,
        "wprsd must advertise xdg_toplevel_tag_manager_v1 at version 1."
    );
    let tag_mgr = h
        .client_data
        .toplevel_tag_manager
        .clone()
        .expect("wprsd must bind xdg_toplevel_tag_manager_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let conn_id = h.conn_id.unwrap();

    // 1. Pre-commit `set_toplevel_tag` and `set_toplevel_description` are
    //    stored on `TrackedSurfaceState` without emitting live wire requests or
    //    extra `object_map` entries, and arrive on the initial commit.
    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let tl_a = xdg_a.get_toplevel(&h.qh, ());
    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    let object_map_len_before = h.state.object_map.len();
    h.drain_requests();

    tag_mgr.set_toplevel_tag(&tl_a, "settings".to_string());
    tag_mgr.set_toplevel_description(&tl_a, "Application Settings".to_string());
    // Repeated identical values pre-commit are deduplicated.
    tag_mgr.set_toplevel_tag(&tl_a, "settings".to_string());
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Pre-commit tag/description updates must not emit wire traffic before initial commit."
    );
    assert_eq!(h.state.object_map.len(), object_map_len_before);

    // Pre-commit set + clear before initial commit delivers `None`.
    let surface_b = compositor.create_surface(&h.qh, ());
    let xdg_b = xdg_wm_base.get_xdg_surface(&surface_b, &h.qh, ());
    let tl_b = xdg_b.get_toplevel(&h.qh, ());
    tag_mgr.set_toplevel_tag(&tl_b, "ephemeral".to_string());
    tag_mgr.set_toplevel_tag(&tl_b, String::new());
    tag_mgr.set_toplevel_description(&tl_b, String::new());
    surface_a.commit();
    surface_b.commit();
    h.roundtrip();
    let sid_b = h.server_surface_id(&surface_b);

    let init_reqs = h.drain_requests();
    let client_id = init_reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                client,
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if *surface == sid_a => {
                let Some(Role::XdgToplevel(tl)) = &st.role else {
                    panic!("Expected XdgToplevel role on surface_a, got {:?}", st.role);
                };
                assert_eq!(tl.tag.as_deref(), Some("settings"));
                assert_eq!(tl.description.as_deref(), Some("Application Settings"));
                Some(*client)
            },
            _ => None,
        })
        .expect("Initial commit for surface_a must include pre-commit tag and description.");
    assert!(
        init_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if *surface == sid_b
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.tag.is_none() && tl.description.is_none()
                )
        )),
        "Pre-commit set-then-clear on surface_b must deliver tag=None, description=None: {init_reqs:?}"
    );

    // 2. Post-commit updates are immediate (no `wl_surface.commit()` needed),
    //    deduplicated, and empty strings clear to `None`.
    tag_mgr.set_toplevel_tag(&tl_a, "settings".to_string());
    tag_mgr.set_toplevel_description(&tl_a, "Application Settings".to_string());
    tag_mgr.set_toplevel_tag(&tl_b, String::new());
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Identical values and clearing an already-unset tag must be deduplicated."
    );

    tag_mgr.set_toplevel_tag(&tl_a, "e-mail composer".to_string());
    tag_mgr.set_toplevel_description(&tl_a, "Compose E-Mail".to_string());
    tag_mgr.set_toplevel_tag(&tl_a, "e-mail composer".to_string());
    tag_mgr.set_toplevel_tag(&tl_a, String::new());
    tag_mgr.set_toplevel_tag(&tl_a, String::new());
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_a,
                payload: ToplevelRequestPayload::SetTag(Some("e-mail composer".to_string())),
            }),
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_a,
                payload: ToplevelRequestPayload::SetDescription(Some("Compose E-Mail".to_string())),
            }),
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_a,
                payload: ToplevelRequestPayload::SetTag(None),
            }),
        ]
    );

    // Subsequent unchanged bufferless commit after live updates emits nothing.
    surface_a.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "No-op bufferless commit after live tag updates must not re-send Surface commit."
    );

    // 3. `SessionLocked(true)` keeps benign toplevel metadata updates flowing
    //    and persisted on `TrackedSurfaceState`.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    tag_mgr.set_toplevel_tag(&tl_a, "locked-tag".to_string());
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            client: client_id,
            surface: sid_a,
            payload: ToplevelRequestPayload::SetTag(Some("locked-tag".to_string())),
        })]
    );
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.roundtrip();
    h.drain_requests();

    // 4. Manager `destroy()` has no other effects: previously set tag and
    //    description remain stored and resync on reconnect.
    tag_mgr.destroy();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying xdg_toplevel_tag_manager_v1 must not trigger a protocol error."
    );

    // Re-bind a fresh manager and update while detached; reconnect syncs the
    // latest stored values automatically.
    let tag_mgr_2 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<XdgToplevelTagManagerV1, _, _>(global_name, 1, &h.qh, ());
    h.disconnect_wprsc();
    tag_mgr_2.set_toplevel_tag(&tl_a, "detached-tag".to_string());
    tag_mgr_2.set_toplevel_description(&tl_a, String::new());
    tag_mgr_2.set_toplevel_description(&tl_b, "Detached B".to_string());
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert!(
        resync_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if *surface == sid_a
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl))
                        if tl.tag.as_deref() == Some("detached-tag") && tl.description.is_none()
                )
        )),
        "Reconnect resync must reflect detached tag update and description clear on surface_a: {resync_reqs:?}"
    );
    assert!(
        resync_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if *surface == sid_b
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl))
                        if tl.tag.is_none() && tl.description.as_deref() == Some("Detached B")
                )
        )),
        "Reconnect resync must reflect detached description update on surface_b: {resync_reqs:?}"
    );

    // 5. Dead `xdg_toplevel` (`!is_alive()`) is ignored cleanly, and recreating
    //    a fresh `xdg_toplevel` on the same `wl_surface` does not inherit stale
    //    tags from the destroyed toplevel.
    let server_tl_b = h
        .state
        .xdg_shell_state
        .toplevel_surfaces()
        .iter()
        .find(|ts| ts.wl_surface().id() == h.state.object_map[&sid_b])
        .expect("surface_b must be in known_toplevels")
        .xdg_toplevel()
        .clone();
    assert!(server_tl_b.is_alive());

    tl_b.destroy();
    h.roundtrip();
    h.drain_requests();
    assert!(!server_tl_b.is_alive());
    XdgToplevelTagHandler::set_tag(&mut h.state, server_tl_b.clone(), "dead-tag".to_string());
    XdgToplevelTagHandler::set_description(&mut h.state, server_tl_b, "dead-desc".to_string());
    assert!(
        h.drain_requests().is_empty(),
        "Tag/description calls for a dead xdg_toplevel must be ignored."
    );

    let tl_b2 = xdg_b.get_toplevel(&h.qh, ());
    surface_b.commit();
    h.roundtrip();
    let recreate_reqs = h.drain_requests();
    assert!(
        recreate_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if *surface == sid_b
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.tag.is_none() && tl.description.is_none()
                )
        )),
        "Recreated xdg_toplevel on the same wl_surface must start with clean tag/description: {recreate_reqs:?}"
    );

    tl_b2.destroy();
    xdg_b.destroy();
    surface_b.destroy();
    tl_a.destroy();
    xdg_a.destroy();
    surface_a.destroy();
    tag_mgr_2.destroy();
    assert!(h.try_roundtrip().is_none());
}

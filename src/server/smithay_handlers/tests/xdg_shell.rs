// Copyright 2024 Google LLC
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

use std::os::fd::AsFd;

use smithay::wayland::compositor;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;

use super::ClientConfigureEvent;
use super::WaylandTestHarness;
use super::WireClientData;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::FullscreenState;
use crate::serialization::xdg_shell::ToplevelConfigure;
use crate::serialization::xdg_shell::ToplevelEvent;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;

#[test]
#[cfg_attr(miri, ignore)]
fn test_pre_commit_toplevel_requests_and_reuse_commits_wire() {
    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let dec_mgr = h.client_data.xdg_decoration_manager.clone().unwrap();

    // 1. Electron startup sequence: `get_toplevel` + `get_toplevel_decoration`
    // + `set_mode(ServerSide)` + `unset_maximized()` BEFORE initial commit.
    // No `Request::Toplevel` may be sent before the initial commit.
    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    let dec = dec_mgr.get_toplevel_decoration(&toplevel, &h.qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    toplevel.unset_maximized();
    h.roundtrip();

    let pre_commit_reqs = h.drain_requests();
    assert!(
        pre_commit_reqs.is_empty(),
        "expected no requests before initial commit, got {pre_commit_reqs:?}"
    );

    // Initial bufferless commit carries the buffered `maximized` and
    // `decoration_mode` state.
    surface.commit();
    h.roundtrip();
    let surface_id = h.server_surface_id(&surface);
    let init_reqs = h.drain_requests();
    assert!(init_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
            ..
        }) if *surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl))
                    if tl.maximized == Some(false)
                        && tl.decoration_mode == Some(DecorationMode::Server)
            )
    )));

    // 2. Post-commit `set_maximized` forwards `ToplevelRequest` and
    // post-commit `set_mode(ClientSide)` forwards an immediate bufferless
    // `Commit` without waiting for `wl_surface.commit()`.
    toplevel.set_maximized();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
    h.roundtrip();
    let post_reqs = h.drain_requests();
    assert!(post_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetMaximized,
            ..
        }) if *surface == surface_id
    )));
    assert!(post_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
            ..
        }) if *surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl))
                    if tl.decoration_mode == Some(DecorationMode::Client)
            )
    )));

    // 3. `attach(buffer)` -> `attach(NULL)` unmap -> bufferless remap commit
    // must NOT be deduplicated away.
    // Deliver and ack the initial configure before attaching a buffer per xdg-shell.
    h.configure_toplevel(surface_id);
    let shm_path = std::env::temp_dir().join(format!(
        "wprs_shm_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.set_len(4).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 4, &h.qh, ());
    let buffer = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Argb8888, &h.qh, ());

    surface.attach(Some(&buffer), 0, 0);
    surface.commit();
    h.roundtrip();
    h.drain_requests();

    surface.attach(None, 0, 0);
    surface.commit();
    h.roundtrip();
    let unmap_reqs = h.drain_requests();
    assert!(unmap_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
            ..
        }) if *surface == surface_id && st.buffer == Some(BufferAssignment::Removed)
    )));

    // Remap commit (bufferless, identical metadata) must still be sent.
    surface.commit();
    h.roundtrip();
    let remap_reqs = h.drain_requests();
    assert!(
        remap_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if *surface == surface_id && st.buffer.is_none()
        )),
        "expected bufferless remap Commit after attach(NULL), got {remap_reqs:?}"
    );

    // 4. Electron `Hide()` -> `Show()` reusing the same `wl_surface`:
    // destroying `xdg_toplevel` sends `Destroyed`, recreating it suppresses
    // pre-commit `unset_maximized()`, and the bufferless initial commit is
    // forwarded instead of deduplicated against the mutated `SurfaceState`.
    dec.destroy();
    toplevel.destroy();
    xdg_surf.destroy();
    h.roundtrip();
    let hide_reqs = h.drain_requests();
    assert!(hide_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::Destroyed,
            ..
        }) if *surface == surface_id
    )));

    let xdg_surf2 = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel2 = xdg_surf2.get_toplevel(&h.qh, ());
    toplevel2.unset_maximized();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "recreated toplevel must not send pre-commit requests"
    );

    surface.commit();
    h.roundtrip();
    let show_reqs = h.drain_requests();
    assert!(
        show_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if *surface == surface_id
                && matches!(&st.role, Some(Role::XdgToplevel(tl)) if tl.maximized == Some(false))
        )),
        "reused wl_surface initial bufferless commit was dropped: {show_reqs:?}"
    );

    // 5. Uncommitted toplevel is skipped by reconnect `sync_surface_tree`
    // and does not emit `ToplevelRequestPayload::Destroyed` if destroyed
    // before committing.
    let uncommitted_surf = compositor.create_surface(&h.qh, ());
    let uncommitted_xdg = xdg_wm_base.get_xdg_surface(&uncommitted_surf, &h.qh, ());
    let uncommitted_tl = uncommitted_xdg.get_toplevel(&h.qh, ());
    h.roundtrip();
    let uncommitted_id = h.server_surface_id(&uncommitted_surf);

    h.connect_wprsc();
    let sync_reqs = h.drain_requests();
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(_),
            ..
        }) if *surface == surface_id
    )));
    assert!(!sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest { surface, .. }) if *surface == uncommitted_id
    )));

    uncommitted_tl.destroy();
    uncommitted_xdg.destroy();
    h.roundtrip();
    let destroy_uncommitted_reqs = h.drain_requests();
    assert!(
        !destroy_uncommitted_reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest { surface, .. }) if *surface == uncommitted_id
        )),
        "destroying uncommitted toplevel sent premature Destroyed: {destroy_uncommitted_reqs:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connected_toplevel_defers_configure_until_host_configure_wire() {
    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let dec_mgr = h.client_data.xdg_decoration_manager.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    let dec = dec_mgr.get_toplevel_decoration(&toplevel, &h.qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    toplevel.unset_maximized();
    h.roundtrip();

    // No configure before initial commit.
    assert!(
        h.client_data.configures.is_empty(),
        "received premature configure before initial commit: {:?}",
        h.client_data.configures
    );

    // Initial commit forwards to `wprsc` and waits for the host configure.
    surface.commit();
    h.roundtrip();
    assert!(
        h.client_data.configures.is_empty(),
        "connected server must wait for host configure: {:?}",
        h.client_data.configures
    );

    // Simulated host `WindowHandler::configure` from `wprsc` delivers
    // `zxdg_toplevel_decoration_v1.configure` + `xdg_toplevel.configure` +
    // `xdg_surface.configure` atomically.
    let surface_id = h.server_surface_id(&surface);
    let conn_id = h.conn_id.unwrap();
    let mut host_configure = smithay_client_toolkit::shell::xdg::window::WindowConfigure::default();
    host_configure.new_size = (
        std::num::NonZeroU32::new(800),
        std::num::NonZeroU32::new(600),
    );
    host_configure.decoration_mode =
        smithay_client_toolkit::shell::xdg::window::DecorationMode::Server;
    host_configure.state = smithay_client_toolkit::reexports::csd_frame::WindowState::ACTIVATED;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure::from_smithay(&surface_id, host_configure),
        ))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ServerSide),
            ClientConfigureEvent::Toplevel {
                width: 800,
                height: 600,
                maximized: false,
                activated: true,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );

    // Post-commit no-op `set_mode(ServerSide)` still receives a configure.
    h.client_data.configures.clear();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    h.roundtrip();
    assert_eq!(
        h.client_data.configures.last(),
        Some(&ClientConfigureEvent::SurfaceConfigure)
    );

    // Late `get_toplevel_decoration` created AFTER initial configure still
    // receives its mandatory initial `zxdg_toplevel_decoration_v1.configure`.
    let surf2 = compositor.create_surface(&h.qh, ());
    let xdg2 = xdg_wm_base.get_xdg_surface(&surf2, &h.qh, ());
    let tl2 = xdg2.get_toplevel(&h.qh, ());
    surf2.commit();
    h.roundtrip();
    let surf2_id = h.server_surface_id(&surf2);
    let mut host_configure2 =
        smithay_client_toolkit::shell::xdg::window::WindowConfigure::default();
    host_configure2.decoration_mode =
        smithay_client_toolkit::shell::xdg::window::DecorationMode::Client;
    host_configure2.state = smithay_client_toolkit::reexports::csd_frame::WindowState::ACTIVATED;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure::from_smithay(&surf2_id, host_configure2),
        ))),
    );
    h.roundtrip();
    h.client_data.configures.clear();

    let _dec2 = dec_mgr.get_toplevel_decoration(&tl2, &h.qh, ());
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ClientSide),
            ClientConfigureEvent::Toplevel {
                width: 0,
                height: 0,
                maximized: false,
                activated: true,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_detached_toplevel_initial_and_post_commit_configures_wire() {
    let mut h = WaylandTestHarness::new(false);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let dec_mgr = h.client_data.xdg_decoration_manager.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    let dec = dec_mgr.get_toplevel_decoration(&toplevel, &h.qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    toplevel.set_maximized();
    h.roundtrip();

    // Still no configure before initial commit while detached.
    assert!(h.client_data.configures.is_empty());

    // Initial commit emits decoration + toplevel (Activated + Maximized) +
    // surface configure atomically.
    surface.commit();
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ServerSide),
            ClientConfigureEvent::Toplevel {
                width: 0,
                height: 0,
                maximized: true,
                activated: true,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );

    // Post-commit `set_mode(ClientSide)` while detached emits a new
    // decoration configure + surface configure without waiting for commit.
    h.client_data.configures.clear();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ClientSide),
            ClientConfigureEvent::Toplevel {
                width: 0,
                height: 0,
                maximized: true,
                activated: true,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );

    // Post-commit `unset_maximized` while detached emits updated configure.
    h.client_data.configures.clear();
    toplevel.unset_maximized();
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Toplevel {
                width: 0,
                height: 0,
                maximized: false,
                activated: true,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );

    // Map -> `attach(NULL)` unmap (no configure on unmap) -> bufferless
    // remap commit emits a fresh initial decoration + surface configure.
    let shm_path = std::env::temp_dir().join(format!(
        "wprs_detached_shm_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.set_len(4).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 4, &h.qh, ());
    let buffer = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Argb8888, &h.qh, ());

    h.client_data.configures.clear();
    surface.attach(Some(&buffer), 0, 0);
    surface.commit();
    h.roundtrip();
    assert!(h.client_data.configures.is_empty());

    surface.attach(None, 0, 0);
    surface.commit();
    h.roundtrip();
    assert!(
        h.client_data.configures.is_empty(),
        "unmap commit must not emit a premature configure"
    );

    surface.commit();
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ClientSide),
            ClientConfigureEvent::Toplevel {
                width: 0,
                height: 0,
                maximized: false,
                activated: true,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connected_popup_defers_configure_and_forwards_reposition_and_done_wire() {
    use crate::serialization::xdg_shell::PopupConfigure;
    use crate::serialization::xdg_shell::PopupConfigureKind;
    use crate::serialization::xdg_shell::PopupEvent;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let parent_surface = compositor.create_surface(&h.qh, ());
    let parent_xdg = wm_base.get_xdg_surface(&parent_surface, &h.qh, ());
    let _parent_toplevel = parent_xdg.get_toplevel(&h.qh, ());
    parent_surface.commit();
    h.roundtrip();
    h.drain_requests();
    h.client_data.configures.clear();

    // Create a non-reactive popup with slide/flip constraints.
    let popup_surface = compositor.create_surface(&h.qh, ());
    let popup_xdg = wm_base.get_xdg_surface(&popup_surface, &h.qh, ());
    let pos = wm_base.create_positioner(&h.qh, ());
    pos.set_size(200, 150);
    pos.set_anchor_rect(100, 100, 1, 1);
    pos.set_anchor(xdg_positioner::Anchor::TopLeft);
    pos.set_gravity(xdg_positioner::Gravity::BottomRight);
    let constraints = xdg_positioner::ConstraintAdjustment::SlideX
        | xdg_positioner::ConstraintAdjustment::SlideY
        | xdg_positioner::ConstraintAdjustment::FlipX
        | xdg_positioner::ConstraintAdjustment::FlipY;
    pos.set_constraint_adjustment(constraints);
    let popup = popup_xdg.get_popup(Some(&parent_xdg), &pos, &h.qh, ());
    h.roundtrip();

    // No premature configure before initial commit or host response.
    assert!(h.client_data.configures.is_empty());

    popup_surface.commit();
    h.roundtrip();
    assert!(
        h.client_data.configures.is_empty(),
        "connected popup must wait for host compositor configure"
    );
    let popup_sid = h.server_surface_id(&popup_surface);
    let reqs = h.drain_requests();
    let popup_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if *surface == popup_sid => state.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup commit must be forwarded to wprsc");
    assert_eq!(
        popup_state.positioner.constraint_adjustment,
        constraints.bits()
    );
    assert_eq!(popup_state.reposition_token, None);

    // Host compositor replies with slid/flipped coordinates. Because no
    // premature configure was sent, this succeeds even though the popup is
    // not reactive.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: popup_sid,
            position: (40, 20).into(),
            width: 200,
            height: 150,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Popup {
                x: 40,
                y: 20,
                width: 200,
                height: 150,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
    h.client_data.configures.clear();

    // Reposition request forwards the token and waits for host reply.
    let pos2 = wm_base.create_positioner(&h.qh, ());
    pos2.set_size(220, 160);
    pos2.set_anchor_rect(120, 80, 1, 1);
    pos2.set_anchor(xdg_positioner::Anchor::TopLeft);
    pos2.set_gravity(xdg_positioner::Gravity::BottomRight);
    popup.reposition(&pos2, 42);
    h.roundtrip();
    assert!(
        h.client_data.configures.is_empty(),
        "connected reposition must wait for host constrained configure"
    );
    let reqs = h.drain_requests();
    let repositioned_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if *surface == popup_sid => state.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("reposition must forward updated XdgPopupState");
    assert_eq!(repositioned_state.reposition_token, Some(42));
    assert_eq!(repositioned_state.positioner.width, 220);
    assert_eq!(repositioned_state.positioner.height, 160);

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: popup_sid,
            position: (10, 15).into(),
            width: 220,
            height: 160,
            kind: PopupConfigureKind::Reposition { token: 42 },
        }))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::PopupRepositioned(42),
            ClientConfigureEvent::Popup {
                x: 10,
                y: 15,
                width: 220,
                height: 160,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
    h.client_data.configures.clear();

    // Host dismissal forwards `xdg_popup.popup_done`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Done(popup_sid))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![ClientConfigureEvent::PopupDone]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_detached_popup_initial_and_reposition_configures_wire() {
    let mut h = WaylandTestHarness::new(false);
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let parent_surface = compositor.create_surface(&h.qh, ());
    let parent_xdg = wm_base.get_xdg_surface(&parent_surface, &h.qh, ());
    let _parent_toplevel = parent_xdg.get_toplevel(&h.qh, ());
    parent_surface.commit();
    h.roundtrip();
    h.client_data.configures.clear();

    let popup_surface = compositor.create_surface(&h.qh, ());
    let popup_xdg = wm_base.get_xdg_surface(&popup_surface, &h.qh, ());
    let pos = wm_base.create_positioner(&h.qh, ());
    pos.set_size(180, 90);
    pos.set_anchor_rect(50, 60, 1, 1);
    pos.set_anchor(xdg_positioner::Anchor::TopLeft);
    pos.set_gravity(xdg_positioner::Gravity::BottomRight);
    let popup = popup_xdg.get_popup(Some(&parent_xdg), &pos, &h.qh, ());
    h.roundtrip();
    assert!(h.client_data.configures.is_empty());

    popup_surface.commit();
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Popup {
                x: 50,
                y: 60,
                width: 180,
                height: 90,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
    h.client_data.configures.clear();

    // Detached reposition immediately answers with the UPDATED geometry.
    let pos2 = wm_base.create_positioner(&h.qh, ());
    pos2.set_size(240, 120);
    pos2.set_anchor_rect(75, 85, 1, 1);
    pos2.set_anchor(xdg_positioner::Anchor::TopLeft);
    pos2.set_gravity(xdg_positioner::Gravity::BottomRight);
    popup.reposition(&pos2, 7);
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::PopupRepositioned(7),
            ClientConfigureEvent::Popup {
                x: 75,
                y: 85,
                width: 240,
                height: 120,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_popup_grab_forwards_mapped_serial_and_skips_unmapped_or_stale_wire() {
    use crate::serialization::wayland::PointerEvent;
    use crate::serialization::wayland::PointerEventKind;
    use crate::serialization::xdg_shell::PopupEvent;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let parent_surface = compositor.create_surface(&h.qh, ());
    let parent_xdg = wm_base.get_xdg_surface(&parent_surface, &h.qh, ());
    let _parent_toplevel = parent_xdg.get_toplevel(&h.qh, ());
    parent_surface.commit();
    h.roundtrip();
    let parent_sid = h.server_surface_id(&parent_surface);
    h.drain_requests();

    // Deliver a pointer button press carrying host serial 4242 so `wprsd`
    // records a `server_serial -> 4242` mapping in `serial_map`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: parent_sid,
                position: (20.0, 20.0).into(),
                kind: PointerEventKind::Enter { serial: 4241 },
            },
            PointerEvent {
                surface_id: parent_sid,
                position: (20.0, 20.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x110,
                    serial: 4242,
                },
            },
        ])),
    );
    h.roundtrip();
    let server_button_serial = h
        .client_data
        .last_button_serial
        .expect("client must receive wl_pointer.button serial");

    let make_positioner = |wm_base: &XdgWmBase, qh: &QueueHandle<WireClientData>| {
        let pos = wm_base.create_positioner(qh, ());
        pos.set_size(120, 80);
        pos.set_anchor_rect(10, 10, 1, 1);
        pos.set_anchor(xdg_positioner::Anchor::TopLeft);
        pos.set_gravity(xdg_positioner::Gravity::BottomRight);
        pos
    };

    // 1. Grabbing popup before initial commit forwards mapped host serial 4242.
    let popup1_surface = compositor.create_surface(&h.qh, ());
    let popup1_xdg = wm_base.get_xdg_surface(&popup1_surface, &h.qh, ());
    let pos1 = make_positioner(&wm_base, &h.qh);
    let popup1 = popup1_xdg.get_popup(Some(&parent_xdg), &pos1, &h.qh, ());
    popup1.grab(&seat, server_button_serial);
    popup1_surface.commit();
    h.roundtrip();

    let popup1_sid = h.server_surface_id(&popup1_surface);
    let reqs = h.drain_requests();
    let popup1_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if *surface == popup1_sid => state.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup1 commit must be forwarded");
    assert_eq!(popup1_state.grab_serial, Some(4242));

    // 2. Nested grabbing popup reusing the SAME serial still resolves to
    //    4242 (non-destructive `SerialMap::get`).
    let popup2_surface = compositor.create_surface(&h.qh, ());
    let popup2_xdg = wm_base.get_xdg_surface(&popup2_surface, &h.qh, ());
    let pos2 = make_positioner(&wm_base, &h.qh);
    let popup2 = popup2_xdg.get_popup(Some(&popup1_xdg), &pos2, &h.qh, ());
    popup2.grab(&seat, server_button_serial);
    popup2_surface.commit();
    h.roundtrip();

    let popup2_sid = h.server_surface_id(&popup2_surface);
    let reqs = h.drain_requests();
    let popup2_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if *surface == popup2_sid => state.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup2 commit must be forwarded");
    assert_eq!(popup2_state.grab_serial, Some(4242));

    // 3. Popup with an unmapped serial skips the grab (`grab_serial: None`).
    let popup3_surface = compositor.create_surface(&h.qh, ());
    let popup3_xdg = wm_base.get_xdg_surface(&popup3_surface, &h.qh, ());
    let pos3 = make_positioner(&wm_base, &h.qh);
    let popup3 = popup3_xdg.get_popup(Some(&parent_xdg), &pos3, &h.qh, ());
    popup3.grab(&seat, 999_999);
    popup3_surface.commit();
    h.roundtrip();

    let popup3_sid = h.server_surface_id(&popup3_surface);
    let reqs = h.drain_requests();
    let popup3_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if *surface == popup3_sid => state.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup3 commit must be forwarded");
    assert_eq!(popup3_state.grab_serial, None);

    // 4. Reconnect clears `serial_map` and never replays stale `grab_serial`
    //    on synced popups OR new popups using a pre-reconnect serial.
    h.connect_wprsc();
    let sync_reqs = h.drain_requests();
    for sid in [popup1_sid, popup2_sid] {
        let synced = sync_reqs
            .iter()
            .find_map(|req| match req {
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(state),
                    ..
                }) if *surface == sid => state.xdg_popup().ok().copied(),
                _ => None,
            })
            .expect("existing popup must be synced on reconnect");
        assert_eq!(synced.grab_serial, None);
    }

    let popup4_surface = compositor.create_surface(&h.qh, ());
    let popup4_xdg = wm_base.get_xdg_surface(&popup4_surface, &h.qh, ());
    let pos4 = make_positioner(&wm_base, &h.qh);
    let popup4 = popup4_xdg.get_popup(Some(&parent_xdg), &pos4, &h.qh, ());
    popup4.grab(&seat, server_button_serial);
    popup4_surface.commit();
    h.roundtrip();

    let popup4_sid = h.server_surface_id(&popup4_surface);
    let reqs = h.drain_requests();
    let popup4_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if *surface == popup4_sid => state.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup4 commit must be forwarded");
    assert_eq!(popup4_state.grab_serial, None);

    // 5. Host grab dismissal delivers `xdg_popup.popup_done`.
    h.client_data.configures.clear();
    let conn_id2 = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::Popup(PopupEvent::Done(popup1_sid))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![ClientConfigureEvent::PopupDone]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_show_window_menu_forwards_mapped_serial_and_skips_unmapped_wire() {
    use crate::serialization::wayland::PointerEvent;
    use crate::serialization::wayland::PointerEventKind;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    h.roundtrip();
    let sid = h.server_surface_id(&surface);

    // Deliver a pointer button press with host serial 777 so `serial_map`
    // maps the client's server serial back to 777.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (120.0, 45.0).into(),
                kind: PointerEventKind::Enter { serial: 776 },
            },
            PointerEvent {
                surface_id: sid,
                position: (120.0, 45.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x111,
                    serial: 777,
                },
            },
        ])),
    );
    h.roundtrip();
    let server_button_serial = h
        .client_data
        .last_button_serial
        .expect("client must receive wl_pointer.button serial");

    // 1. Pre-commit `show_window_menu` is suppressed by `committed_surfaces`.
    toplevel.show_window_menu(&seat, server_button_serial, 120, 45);
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    // 2. Post-commit `show_window_menu` forwards mapped serial 777 + coords.
    surface.commit();
    h.roundtrip();
    h.drain_requests();

    toplevel.show_window_menu(&seat, server_button_serial, 120, 45);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(
        reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest {
                surface,
                payload: ToplevelRequestPayload::ShowWindowMenu {
                    serial: 777,
                    location,
                },
                ..
            }) if *surface == sid && *location == (120, 45).into()
        )),
        "expected ShowWindowMenu with serial 777 and location (120, 45), got {reqs:?}"
    );

    // 3. Unmapped serial is ignored.
    toplevel.show_window_menu(&seat, 888_888, 10, 20);
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    // 4. Stale serial from prior session is ignored after reconnect.
    h.connect_wprsc();
    h.drain_requests();
    toplevel.show_window_menu(&seat, server_button_serial, 30, 40);
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_fullscreen_output_forwarding_and_configure_state_wire() {
    use crate::serialization::wayland::Mode as SerMode;
    use crate::serialization::wayland::OutputEvent;
    use crate::serialization::wayland::OutputInfo;
    use crate::serialization::wayland::Subpixel as SerSubpixel;
    use crate::serialization::wayland::Transform as SerTransform;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();

    let make_output = |id: u32, name: &str, x: i32| OutputInfo {
        id,
        model: format!("Model-{id}"),
        make: "Vendor".to_string(),
        location: (x, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::HorizontalRgb,
        transform: SerTransform::Normal,
        scale_factor: 1,
        mode: SerMode {
            dimensions: (1920, 1080).into(),
            refresh_rate: 60000,
            current: true,
            preferred: true,
        },
        logical_position: Some((x, 0).into()),
        logical_size: Some((1920, 1080).into()),
        name: Some(name.to_string()),
        description: None,
    };

    for output in [make_output(10, "DP-1", 0), make_output(20, "DP-2", 1920)] {
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(OutputEvent::New(output))),
        );
    }
    h.roundtrip();
    h.roundtrip();

    let find_client_output = |h: &WaylandTestHarness, suffix: &str| {
        let global_name = *h
            .client_data
            .output_snapshots
            .iter()
            .find_map(|(name, snap)| {
                snap.wl_name
                    .as_deref()
                    .is_some_and(|n| n.ends_with(suffix))
                    .then_some(name)
            })
            .expect("client must bind output global");
        h.client_data.wl_outputs[&global_name].clone()
    };
    let out_10 = find_client_output(&h, "_DP-1");
    let out_20 = find_client_output(&h, "_DP-2");

    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());

    // 1. Pre-commit `set_fullscreen(Some(out_20))` records `FullscreenState::Set(Some(20))`.
    toplevel.set_fullscreen(Some(&out_20));
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
            ..
        }) if *surface == sid
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl)) if tl.fullscreen == Some(FullscreenState::Set(Some(20)))
            )
    )));

    // 2. Post-commit `set_fullscreen(Some(out_10))` sends `SetFullscreen(Some(10))`.
    toplevel.set_fullscreen(Some(&out_10));
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetFullscreen(Some(10)),
            ..
        }) if *surface == sid
    )));

    // 3. Host fullscreen configure populates `state.fullscreen_output` on Smithay's
    //    pending toplevel state, and non-fullscreen configure clears it.
    let mut fs_configure = smithay_client_toolkit::shell::xdg::window::WindowConfigure::default();
    fs_configure.state = smithay_client_toolkit::reexports::csd_frame::WindowState::FULLSCREEN
        | smithay_client_toolkit::reexports::csd_frame::WindowState::ACTIVATED;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure::from_smithay(&sid, fs_configure),
        ))),
    );
    let server_tl = h
        .state
        .xdg_shell_state
        .toplevel_surfaces()
        .iter()
        .find(|tl| WlSurfaceId::new(tl.wl_surface()) == sid)
        .unwrap()
        .clone();
    let configured_fs_out = compositor::with_states(server_tl.wl_surface(), |data| {
        data.data_map
            .get::<XdgToplevelSurfaceData>()
            .unwrap()
            .lock()
            .unwrap()
            .current_server_state()
            .fullscreen_output
    });
    assert_eq!(
        configured_fs_out
            .as_ref()
            .and_then(|o| h.state.output_id_for_wl_output(o)),
        Some(10)
    );

    let mut normal_configure =
        smithay_client_toolkit::shell::xdg::window::WindowConfigure::default();
    normal_configure.state = smithay_client_toolkit::reexports::csd_frame::WindowState::ACTIVATED;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure::from_smithay(&sid, normal_configure),
        ))),
    );
    let cleared_fs_out = compositor::with_states(server_tl.wl_surface(), |data| {
        data.data_map
            .get::<XdgToplevelSurfaceData>()
            .unwrap()
            .lock()
            .unwrap()
            .current_server_state()
            .fullscreen_output
    });
    assert!(cleared_fs_out.is_none());

    // 4. Reconnect clears stale `output_id` in `FullscreenState::Set` so the
    //    new session does not bind to an unrelated output ID.
    h.connect_wprsc();
    let sync_reqs = h.drain_requests();
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
            ..
        }) if *surface == sid
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl)) if tl.fullscreen == Some(FullscreenState::Set(None))
            )
    )));

    // 5. `set_fullscreen(None)` and `unset_fullscreen()` forward cleanly.
    toplevel.set_fullscreen(None);
    toplevel.unset_fullscreen();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetFullscreen(None),
            ..
        }) if *surface == sid
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::UnsetFullscreen,
            ..
        }) if *surface == sid
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_decoration_v2_destroy_commits_switch_to_csd_wire() {
    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let dec_mgr = h.client_data.xdg_decoration_manager.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    let dec = dec_mgr.get_toplevel_decoration(&toplevel, &h.qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    surface.commit();
    h.roundtrip();
    let surface_id = h.server_surface_id(&surface);
    h.configure_toplevel(surface_id);
    h.drain_requests();

    // Destroying `zxdg_toplevel_decoration_v1` is double-buffered in v2 and
    // must not emit a premature commit before `wl_surface.commit()`.
    dec.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "destroying xdg_toplevel_decoration must wait for wl_surface.commit()"
    );

    // Committing applies the destruction and forwards a single atomic `Commit`
    // switching the host window back to CSD (`DecorationMode::Client`).
    surface.commit();
    h.roundtrip();
    let commit_reqs: Vec<_> = h
        .drain_requests()
        .into_iter()
        .filter(|r| {
            matches!(
                r,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                }) if *surface == surface_id
            )
        })
        .collect();
    assert_eq!(
        commit_reqs.len(),
        1,
        "expected exactly one atomic commit on decoration destroy, got {commit_reqs:?}"
    );
    assert!(matches!(
        &commit_reqs[0],
        Request::Surface(SurfaceRequest {
            payload: SurfaceRequestPayload::Commit(st),
            ..
        }) if matches!(
            &st.role,
            Some(Role::XdgToplevel(tl)) if tl.decoration_mode == Some(DecorationMode::Client)
        )
    ));

    // Recreating a decoration object after committed destroy works cleanly and
    // emits its initial `zxdg_toplevel_decoration_v1.configure`.
    h.client_data.configures.clear();
    let _dec2 = dec_mgr.get_toplevel_decoration(&toplevel, &h.qh, ());
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ClientSide),
            ClientConfigureEvent::Toplevel {
                width: 0,
                height: 0,
                maximized: false,
                activated: false,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
}

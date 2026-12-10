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

use std::io::Write;
use std::os::fd::AsFd;

use smithay::reexports::wayland_server::Resource;
use smithay::wayland::compositor;
use smithay::wayland::shell::xdg::XdgPopupSurfaceData;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use wayland_client::QueueHandle;
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_shm;
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
use wayland_protocols::xdg::shell::client::xdg_positioner;
use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
use wayland_protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::DEFAULT_TOPLEVEL_ICON_SIZES;
use wprs_proto::serialization::wayland::Role;
use wprs_proto::serialization::wayland::SinglePixelBuffer;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::ToplevelIcon;
use wprs_proto::serialization::wayland::ToplevelIconBuffer;
use wprs_proto::serialization::wayland::ToplevelIconUpdate;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::DecorationMode;
use wprs_proto::serialization::xdg_shell::FullscreenState;
use wprs_proto::serialization::xdg_shell::PopupConfigure;
use wprs_proto::serialization::xdg_shell::PopupConfigureKind;
use wprs_proto::serialization::xdg_shell::PopupEvent;
use wprs_proto::serialization::xdg_shell::PopupRequest;
use wprs_proto::serialization::xdg_shell::PopupRequestPayload;
use wprs_proto::serialization::xdg_shell::ToplevelConfigure;
use wprs_proto::serialization::xdg_shell::ToplevelEvent;
use wprs_proto::serialization::xdg_shell::ToplevelRequest;
use wprs_proto::serialization::xdg_shell::ToplevelRequestPayload;

use super::ClientConfigureEvent;
use super::WaylandTestHarness;
use super::WireClientData;
use super::WireRegistryEvent;
use crate::proto_conv::WlSurfaceIdExt;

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
        }) if surface.surface == surface_id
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
        }) if surface.surface == surface_id
    )));
    assert!(post_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id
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
        }) if surface.surface == surface_id && st.buffer == Some(BufferAssignment::Removed)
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
            }) if surface.surface == surface_id && st.buffer.is_none()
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
        }) if surface.surface == surface_id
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
            }) if surface.surface == surface_id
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
        }) if surface.surface == surface_id
    )));
    assert!(!sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest { surface, .. }) if surface.surface == uncommitted_id
    )));

    uncommitted_tl.destroy();
    uncommitted_xdg.destroy();
    h.roundtrip();
    let destroy_uncommitted_reqs = h.drain_requests();
    assert!(
        !destroy_uncommitted_reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest { surface, .. }) if surface.surface == uncommitted_id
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
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id,
                new_size: wprs_proto::serialization::geometry::Size {
                    w: std::num::NonZeroU32::new(800),
                    h: std::num::NonZeroU32::new(600),
                },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Server,
                state: wprs_proto::serialization::xdg_shell::WindowState::ACTIVATED,
                session_restored: false,
            },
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
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: surf2_id,
                new_size: wprs_proto::serialization::geometry::Size { w: None, h: None },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: wprs_proto::serialization::xdg_shell::WindowState::ACTIVATED,
                session_restored: false,
            },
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
            }) if surface.surface == popup_sid => state.xdg_popup().ok().copied(),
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
            }) if surface.surface == popup_sid => state.xdg_popup().ok().copied(),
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
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;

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
            }) if surface.surface == popup1_sid => state.xdg_popup().ok().copied(),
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
            }) if surface.surface == popup2_sid => state.xdg_popup().ok().copied(),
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
            }) if surface.surface == popup3_sid => state.xdg_popup().ok().copied(),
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
                }) if surface.surface == sid => state.xdg_popup().ok().copied(),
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
            }) if surface.surface == popup4_sid => state.xdg_popup().ok().copied(),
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
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;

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
            }) if surface.surface == sid && *location == (120, 45).into()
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
fn test_toplevel_move_and_resize_preserve_serial_map_wire() {
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;
    use wprs_proto::serialization::xdg_shell::Move;
    use wprs_proto::serialization::xdg_shell::Resize;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    h.drain_requests();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (40.0, 20.0).into(),
                kind: PointerEventKind::Enter { serial: 5149 },
            },
            PointerEvent {
                surface_id: sid,
                position: (40.0, 20.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x110,
                    serial: 5150,
                },
            },
        ])),
    );
    h.roundtrip();
    let server_button_serial = h
        .client_data
        .last_button_serial
        .expect("client must receive wl_pointer.button serial");

    // 1. `move` resolves to host serial 5150 and preserves the mapping.
    toplevel._move(&seat, server_button_serial);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(
        reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest {
                surface,
                payload: ToplevelRequestPayload::Move(Move { serial: 5150 }),
            }) if surface.surface == sid
        )),
        "expected Move with serial 5150, got {reqs:?}"
    );
    assert_eq!(
        h.state
            .active_session()
            .expect("active session")
            .serial_map
            .get(server_button_serial.into()),
        Some(5150)
    );

    // 2. `resize` reusing the SAME serial still resolves to 5150 and preserves
    //    the mapping.
    let edge = xdg_toplevel::ResizeEdge::BottomRight;
    toplevel.resize(&seat, server_button_serial, edge);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(
        reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest {
                surface,
                payload: ToplevelRequestPayload::Resize(Resize {
                    serial: 5150,
                    edge: got_edge,
                }),
            }) if surface.surface == sid && *got_edge == edge as u32
        )),
        "expected Resize with serial 5150 and edge BottomRight, got {reqs:?}"
    );
    assert_eq!(
        h.state
            .active_session()
            .expect("active session")
            .serial_map
            .get(server_button_serial.into()),
        Some(5150)
    );

    // 3. A follow-up `move` after `resize` still resolves with the same serial.
    toplevel._move(&seat, server_button_serial);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(
        reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest {
                surface,
                payload: ToplevelRequestPayload::Move(Move { serial: 5150 }),
            }) if surface.surface == sid
        )),
        "expected second Move with serial 5150, got {reqs:?}"
    );

    // 4. Unmapped serials are ignored for both `move` and `resize`.
    toplevel._move(&seat, 999_999);
    toplevel.resize(&seat, 999_999, edge);
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    // 5. Stale serial from prior session is ignored after reconnect.
    h.connect_wprsc();
    h.drain_requests();
    toplevel._move(&seat, server_button_serial);
    toplevel.resize(&seat, server_button_serial, edge);
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_fullscreen_output_forwarding_and_configure_state_wire() {
    use wprs_proto::serialization::wayland::Mode as SerMode;
    use wprs_proto::serialization::wayland::OutputEvent;
    use wprs_proto::serialization::wayland::OutputInfo;
    use wprs_proto::serialization::wayland::Subpixel as SerSubpixel;
    use wprs_proto::serialization::wayland::Transform as SerTransform;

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
        }) if surface.surface == sid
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
        }) if surface.surface == sid
    )));

    // 3. Host fullscreen configure populates `state.fullscreen_output` on Smithay's
    //    pending toplevel state, and non-fullscreen configure clears it.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: sid,
                new_size: wprs_proto::serialization::geometry::Size { w: None, h: None },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: wprs_proto::serialization::xdg_shell::WindowState::FULLSCREEN
                    | wprs_proto::serialization::xdg_shell::WindowState::ACTIVATED,
                session_restored: false,
            },
        ))),
    );
    let server_tl = h
        .state
        .xdg_shell_state
        .toplevel_surfaces()
        .iter()
        .find(|tl| WlSurfaceId::from_surface(tl.wl_surface()) == sid)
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

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: sid,
                new_size: wprs_proto::serialization::geometry::Size { w: None, h: None },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: wprs_proto::serialization::xdg_shell::WindowState::ACTIVATED,
                session_restored: false,
            },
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
        }) if surface.surface == sid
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
        }) if surface.surface == sid
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::UnsetFullscreen,
        }) if surface.surface == sid
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_output_reconciliation_atomic_switch_zero_churn_and_fullscreen_restore() {
    use wprs_proto::serialization::wayland::Mode as SerMode;
    use wprs_proto::serialization::wayland::OutputEvent;
    use wprs_proto::serialization::wayland::OutputInfo;
    use wprs_proto::serialization::wayland::Subpixel as SerSubpixel;
    use wprs_proto::serialization::wayland::Transform as SerTransform;

    let mut h = WaylandTestHarness::new(true);
    let conn1 = h.conn_id.unwrap();

    let make_output =
        |id: u32, name: &str, make: &str, model: &str, x: i32, refresh_mhz: i32| OutputInfo {
            id,
            model: model.to_string(),
            make: make.to_string(),
            location: (x, 0).into(),
            physical_size: (600, 340).into(),
            subpixel: SerSubpixel::HorizontalRgb,
            transform: SerTransform::Normal,
            scale_factor: 1,
            mode: SerMode {
                dimensions: (1920, 1080).into(),
                refresh_rate: refresh_mhz,
                current: true,
                preferred: true,
            },
            logical_position: Some((x, 0).into()),
            logical_size: Some((1920, 1080).into()),
            name: Some(name.to_string()),
            description: None,
        };

    // 1. Initial 2-monitor workstation attach (`1_DP-1` + `2_DP-2`).
    for out in [
        make_output(1, "DP-1", "Dell", "U2720Q", 0, 60_000),
        make_output(2, "DP-2", "Dell", "U2720Q", 1920, 60_000),
    ] {
        h.state.handle_event(
            conn1,
            RecvType::Object(Event::Output(OutputEvent::New(out))),
        );
    }
    h.state.handle_event(
        conn1,
        RecvType::Object(Event::Output(OutputEvent::SyncComplete)),
    );
    h.roundtrip();
    h.roundtrip();

    let find_output_global = |h: &WaylandTestHarness, expected_wl_name: &str| {
        *h.client_data
            .output_snapshots
            .iter()
            .find_map(|(global_name, snap)| {
                (snap.wl_name.as_deref() == Some(expected_wl_name)).then_some(global_name)
            })
            .expect("client must observe expected wl_output global")
    };
    let g_dp1 = find_output_global(&h, "1_DP-1");
    let g_dp2 = find_output_global(&h, "2_DP-2");
    let out_dp1 = h.client_data.wl_outputs[&g_dp1].clone();
    let out_dp2 = h.client_data.wl_outputs[&g_dp2].clone();

    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let s1 = compositor.create_surface(&h.qh, ());
    let x1 = wm_base.get_xdg_surface(&s1, &h.qh, ());
    let t1 = x1.get_toplevel(&h.qh, ());
    t1.set_fullscreen(Some(&out_dp1));
    s1.commit();

    let s2 = compositor.create_surface(&h.qh, ());
    let x2 = wm_base.get_xdg_surface(&s2, &h.qh, ());
    let t2 = x2.get_toplevel(&h.qh, ());
    t2.set_fullscreen(Some(&out_dp2));
    s2.commit();
    h.roundtrip();
    let sid1 = h.server_surface_id(&s1);
    let sid2 = h.server_surface_id(&s2);
    let _ = h.drain_requests();

    // 2. Same-workstation reconnect: identical output identities update in
    //    place with ZERO `wl_output` global_remove / re-creation churn, and
    //    exact fullscreen output pinning is restored automatically once
    //    `OutputEvent::New` confirms each monitor.
    h.client_data.registry_events.clear();
    h.connect_wprsc();
    let conn2 = h.conn_id.unwrap();
    let _ = h.drain_requests();

    for out in [
        make_output(1, "DP-1", "Dell", "U2720Q", 0, 120_000),
        make_output(2, "DP-2", "Dell", "U2720Q", 1920, 144_000),
    ] {
        h.state.handle_event(
            conn2,
            RecvType::Object(Event::Output(OutputEvent::New(out))),
        );
    }
    h.state.handle_event(
        conn2,
        RecvType::Object(Event::Output(OutputEvent::SyncComplete)),
    );
    h.roundtrip();
    h.roundtrip();

    assert!(
        !h.client_data.registry_events.iter().any(|ev| matches!(
            ev,
            WireRegistryEvent::Global { interface, .. } if interface == "wl_output"
        )),
        "same-identity reconnect must not recreate wl_output globals: {:?}",
        h.client_data.registry_events
    );
    assert!(
        !h.client_data.registry_events.iter().any(|ev| matches!(
            ev,
            WireRegistryEvent::GlobalRemove { name } if *name == g_dp1 || *name == g_dp2
        )),
        "same-identity reconnect must not remove wl_output globals: {:?}",
        h.client_data.registry_events
    );
    assert_eq!(
        h.client_data.output_snapshots[&g_dp1].wl_mode,
        Some((1920, 1080, 120_000, true))
    );
    assert_eq!(
        h.client_data.output_snapshots[&g_dp2].wl_mode,
        Some((1920, 1080, 144_000, true))
    );

    let restored_reqs = h.drain_requests();
    assert!(restored_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetFullscreen(Some(1)),
        }) if surface.surface == sid1
    )));
    assert!(restored_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetFullscreen(Some(2)),
        }) if surface.surface == sid2
    )));

    // 3. Switch from 2-monitor workstation (`1_DP-1`, `2_DP-2`) to 1-monitor
    //    laptop (`1_eDP-1`, same numeric ID 1 but different physical monitor):
    //    `1_eDP-1` MUST be advertised BEFORE `1_DP-1` is removed, and `2_DP-2`
    //    MUST stay live until `OutputEvent::SyncComplete` so the nested
    //    compositor never hits a transient 0-output drop.
    h.client_data.registry_events.clear();
    h.connect_wprsc();
    let conn3 = h.conn_id.unwrap();
    let _ = h.drain_requests();

    h.state.handle_event(
        conn3,
        RecvType::Object(Event::Output(OutputEvent::New(make_output(
            1, "eDP-1", "BOE", "Panel", 0, 60_000,
        )))),
    );
    h.roundtrip();
    h.roundtrip();

    let edp_add_idx = h
        .client_data
        .registry_events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                WireRegistryEvent::Global { interface, .. } if interface == "wl_output"
            )
        })
        .expect("replacement 1_eDP-1 global must be advertised");
    let dp1_remove_idx = h
        .client_data
        .registry_events
        .iter()
        .position(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_dp1))
        .expect("replaced 1_DP-1 global must be removed");
    assert!(
        edp_add_idx < dp1_remove_idx,
        "new 1_eDP-1 must be advertised strictly before old 1_DP-1 is removed"
    );
    assert!(
        !h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_dp2)),
        "stale 2_DP-2 must remain until OutputEvent::SyncComplete"
    );
    let g_edp1 = find_output_global(&h, "1_eDP-1");
    assert_ne!(g_edp1, g_dp1);

    h.state.handle_event(
        conn3,
        RecvType::Object(Event::Output(OutputEvent::SyncComplete)),
    );
    h.roundtrip();
    assert!(
        h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_dp2)),
        "OutputEvent::SyncComplete must prune remaining stale 2_DP-2"
    );
    assert_eq!(h.state.outputs.len(), 1);
    assert!(h.state.outputs.contains_key(&1));

    // 4. Switch from 1-monitor laptop (`1_eDP-1`) to 2-monitor workstation with
    //    disjoint IDs (`10_DP-1`, `20_DP-2`): both new globals appear before
    //    `1_eDP-1` is removed on `SyncComplete`.
    h.client_data.registry_events.clear();
    h.connect_wprsc();
    let conn4 = h.conn_id.unwrap();
    let _ = h.drain_requests();

    for out in [
        make_output(10, "DP-1", "Dell", "U2720Q", 0, 60_000),
        make_output(20, "DP-2", "Dell", "U2720Q", 1920, 60_000),
    ] {
        h.state.handle_event(
            conn4,
            RecvType::Object(Event::Output(OutputEvent::New(out))),
        );
    }
    h.roundtrip();
    h.roundtrip();
    assert!(
        !h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_edp1)),
        "1_eDP-1 must stay live while new disjoint outputs are advertised"
    );
    h.state.handle_event(
        conn4,
        RecvType::Object(Event::Output(OutputEvent::SyncComplete)),
    );
    h.roundtrip();
    assert!(
        h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_edp1)),
        "OutputEvent::SyncComplete must remove old 1_eDP-1"
    );
    assert_eq!(h.state.outputs.len(), 2);

    drop((t1, x1, s1, t2, x2, s2));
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
                }) if surface.surface == surface_id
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

fn create_test_shm_buffer_with_bytes(
    shm: &wl_shm::WlShm,
    qh: &QueueHandle<WireClientData>,
    width: i32,
    height: i32,
    stride: i32,
    format: wl_shm::Format,
    bytes: &[u8],
) -> (WlShmPool, WlBuffer) {
    static NEXT_SHM_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_SHM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let shm_path = std::env::temp_dir().join(format!(
        "wprs_icon_shm_test_{}_{seq}.bin",
        std::process::id(),
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    let _ = std::fs::remove_file(&shm_path);
    shm_file.write_all(bytes).unwrap();
    let pool = shm.create_pool(shm_file.as_fd(), bytes.len() as i32, qh, ());
    let buffer = pool.create_buffer(0, width, height, stride, format, qh, ());
    (pool, buffer)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_icon_sizes_and_double_buffered_forwarding_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert!(h.client_data.toplevel_icon_done);
    assert_eq!(
        h.client_data.toplevel_icon_sizes,
        DEFAULT_TOPLEVEL_ICON_SIZES
            .into_iter()
            .map(|s| s as i32)
            .collect::<Vec<_>>(),
    );

    // Host reports custom preferred sizes; subsequent binds receive them.
    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::ToplevelIconSizes(vec![24, 48, 24, 0])),
    );
    h.rebind_toplevel_icon_manager();
    assert!(h.client_data.toplevel_icon_done);
    assert_eq!(h.client_data.toplevel_icon_sizes, vec![24, 48]);

    // Host reports empty preferred sizes; subsequent binds receive only `done`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::ToplevelIconSizes(Vec::new())),
    );
    h.rebind_toplevel_icon_manager();
    assert!(h.client_data.toplevel_icon_done);
    assert!(h.client_data.toplevel_icon_sizes.is_empty());

    // Disconnect clears host sizes and falls back to defaults.
    h.disconnect_wprsc();
    h.rebind_toplevel_icon_manager();
    assert!(h.client_data.toplevel_icon_done);
    assert_eq!(
        h.client_data.toplevel_icon_sizes,
        DEFAULT_TOPLEVEL_ICON_SIZES
            .into_iter()
            .map(|s| s as i32)
            .collect::<Vec<_>>(),
    );
    h.connect_wprsc();
    h.drain_requests();

    // Create a committed, configured toplevel.
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    surface.commit();
    h.roundtrip();
    let surface_id = h.server_surface_id(&surface);
    h.configure_toplevel(surface_id);
    h.drain_requests();

    // 4x4 ARGB8888 with padded stride (24 bytes/row instead of 16).
    let mut padded_4x4 = Vec::with_capacity(4 * 24);
    let mut expected_4x4 = Vec::with_capacity(4 * 16);
    for row in 0..4u8 {
        for col in 0..4u8 {
            let px = [row * 16 + col, col * 32, row * 48, 0xCC];
            padded_4x4.extend_from_slice(&px);
            expected_4x4.extend_from_slice(&px);
        }
        padded_4x4.extend_from_slice(&[0xEE; 8]);
    }
    let (_pool_a, buf_a) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        4,
        4,
        24,
        wl_shm::Format::Argb8888,
        &padded_4x4,
    );

    // 8x8 @ scale 2 XRGB8888: add stale buffer first, then override it and
    // destroy the superseded buffer before destroying the icon.
    let stale_8x8 = vec![0x11u8; 8 * 8 * 4];
    let (_pool_b1, buf_b1) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        8,
        8,
        32,
        wl_shm::Format::Xrgb8888,
        &stale_8x8,
    );
    let final_8x8: Vec<u8> = (0..(8 * 8 * 4)).map(|i| (i * 7 + 3) as u8).collect();
    let (_pool_b2, buf_b2) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        8,
        8,
        32,
        wl_shm::Format::Xrgb8888,
        &final_8x8,
    );

    let icon = icon_mgr.create_icon(&h.qh, ());
    icon.set_name("org.example.app".to_string());
    icon.add_buffer(&buf_a, 1);
    icon.add_buffer(&buf_b1, 2);
    icon.add_buffer(&buf_b2, 2);
    // Superseded buffer can be destroyed while the icon is still alive.
    buf_b1.destroy();
    icon_mgr.set_icon(&toplevel, Some(&icon));
    // Client may destroy the icon and its remaining buffers immediately after
    // `set_icon`, even before `wl_surface.commit()`.
    icon.destroy();
    buf_a.destroy();
    buf_b2.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "set_icon must remain double-buffered until wl_surface.commit()"
    );

    let expected_icon = ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: vec![
            ToplevelIconBuffer {
                size: 4,
                scale: 1,
                format: BufferFormat::Argb8888,
                data: expected_4x4,
            },
            ToplevelIconBuffer {
                size: 8,
                scale: 2,
                format: BufferFormat::Xrgb8888,
                data: final_8x8,
            },
        ],
    };

    surface.commit();
    h.roundtrip();
    let commit_reqs = h.drain_requests();
    assert!(
        commit_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Set(expected_icon.clone())
                )
        )),
        "expected Set(icon) commit after wl_surface.commit(), got {commit_reqs:?}"
    );

    // Subsequent ordinary frame commit carries `Unchanged`, not icon bytes.
    let frame_bytes = vec![0x42u8; 4 * 4 * 4];
    let (_pool_frame, buf_frame) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        4,
        4,
        16,
        wl_shm::Format::Argb8888,
        &frame_bytes,
    );
    surface.attach(Some(&buf_frame), 0, 0);
    surface.commit();
    h.roundtrip();
    let frame_reqs = h.drain_requests();
    assert!(
        frame_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Unchanged
                )
        )),
        "ordinary frame commits must emit ToplevelIconUpdate::Unchanged, got {frame_reqs:?}"
    );

    // Reconnect replays the stored icon via `sync_surface_data`.
    h.connect_wprsc();
    let sync_reqs = h.drain_requests();
    assert!(
        sync_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Set(expected_icon.clone())
                )
        )),
        "reconnect sync must replay the toplevel icon, got {sync_reqs:?}"
    );

    // Empty icon resets to default (`Clear`).
    let empty_icon = icon_mgr.create_icon(&h.qh, ());
    icon_mgr.set_icon(&toplevel, Some(&empty_icon));
    empty_icon.destroy();
    surface.commit();
    h.roundtrip();
    let empty_clear_reqs = h.drain_requests();
    assert!(
        empty_clear_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Clear
                )
        )),
        "empty icon must emit ToplevelIconUpdate::Clear, got {empty_clear_reqs:?}"
    );

    // Name-only icon followed by explicit `set_icon(None)` clear.
    let named_icon = icon_mgr.create_icon(&h.qh, ());
    named_icon.set_name("org.example.named".to_string());
    icon_mgr.set_icon(&toplevel, Some(&named_icon));
    named_icon.destroy();
    surface.commit();
    h.roundtrip();
    let named_reqs = h.drain_requests();
    assert!(named_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl))
                    if tl.icon == ToplevelIconUpdate::Set(ToplevelIcon {
                        name: Some("org.example.named".to_string()),
                        buffers: Vec::new(),
                    })
            )
    )));

    icon_mgr.set_icon(&toplevel, None);
    surface.commit();
    h.roundtrip();
    let clear_reqs = h.drain_requests();
    assert!(clear_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Clear
            )
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_icon_protocol_errors_wire() {
    let assert_icon_error =
        |expected: xdg_toplevel_icon_v1::Error, trigger: &dyn Fn(&mut WaylandTestHarness)| {
            let mut h = WaylandTestHarness::new(false);
            trigger(&mut h);
            let err = h
                .try_roundtrip()
                .expect("expected xdg_toplevel_icon_v1 protocol error");
            assert_eq!(err.object_interface, "xdg_toplevel_icon_v1");
            assert_eq!(err.code, expected as u32, "unexpected error: {err:?}");
        };

    // 1. `set_name` after `set_icon` -> `Immutable`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::Immutable, &|h| {
        let compositor = h.client_data.compositor.clone().unwrap();
        let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
        let toplevel = xdg_surf.get_toplevel(&h.qh, ());
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.set_name("first".to_string());
        icon_mgr.set_icon(&toplevel, Some(&icon));
        icon.set_name("second".to_string());
    });

    // 2. `add_buffer` after `set_icon` -> `Immutable`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::Immutable, &|h| {
        let compositor = h.client_data.compositor.clone().unwrap();
        let shm = h.client_data.shm.clone().unwrap();
        let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
        let toplevel = xdg_surf.get_toplevel(&h.qh, ());
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            4,
            4,
            16,
            wl_shm::Format::Argb8888,
            &[0u8; 64],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon_mgr.set_icon(&toplevel, Some(&icon));
        icon.add_buffer(&buf, 1);
    });

    // 3. Non-shm buffer (`wp_single_pixel_buffer_v1`) -> `InvalidBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
        let spb_mgr = h.client_data.single_pixel_buffer_manager.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let spb_buf = spb_mgr.create_u32_rgba_buffer(0, 0, 0, u32::MAX, &h.qh, ());
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&spb_buf, 1);
    });

    // 4. Non-square shm buffer -> `InvalidBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
        let shm = h.client_data.shm.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            8,
            4,
            32,
            wl_shm::Format::Argb8888,
            &[0u8; 8 * 4 * 4],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&buf, 1);
    });

    // 5. Non-positive scale (`0` and `-1`) -> `InvalidBuffer`.
    for bad_scale in [0, -1] {
        assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
            let shm = h.client_data.shm.clone().unwrap();
            let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
            let (_pool, buf) = create_test_shm_buffer_with_bytes(
                &shm,
                &h.qh,
                4,
                4,
                16,
                wl_shm::Format::Argb8888,
                &[0u8; 64],
            );
            let icon = icon_mgr.create_icon(&h.qh, ());
            icon.add_buffer(&buf, bad_scale);
        });
    }

    // 6. Dimension not divisible by scale -> `InvalidBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
        let shm = h.client_data.shm.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            6,
            6,
            24,
            wl_shm::Format::Argb8888,
            &[0u8; 6 * 6 * 4],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&buf, 4);
    });

    // 7. Destroying a live `wl_buffer` while still attached to a live icon -> `NoBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::NoBuffer, &|h| {
        let shm = h.client_data.shm.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            4,
            4,
            16,
            wl_shm::Format::Argb8888,
            &[0u8; 64],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&buf, 1);
        buf.destroy();
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_indexed_toplevel_and_popup_lookups_across_lifecycle() {
    use wprs_proto::serialization::geometry::Size;
    use wprs_proto::serialization::xdg_shell::DecorationMode;
    use wprs_proto::serialization::xdg_shell::ToplevelConfigure;
    use wprs_proto::serialization::xdg_shell::ToplevelEvent;
    use wprs_proto::serialization::xdg_shell::WindowState;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    // Seat keyboard and pointer are initialized directly in `WprsServerState::new`.
    assert!(h.state.seat.get_keyboard().is_some());
    assert!(h.state.seat.get_pointer().is_some());

    // Unknown IDs short-circuit cleanly.
    let missing_id = WlSurfaceId(u64::MAX);
    assert!(h.state.find_toplevel_surface(missing_id).is_none());
    assert!(h.state.find_popup_surface(missing_id).is_none());

    // Plain committed surface has neither toplevel nor popup role.
    let plain_surface = compositor.create_surface(&h.qh, ());
    plain_surface.commit();
    h.roundtrip();
    let plain_sid = h.server_surface_id(&plain_surface);
    assert!(h.state.find_toplevel_surface(plain_sid).is_none());
    assert!(h.state.find_popup_surface(plain_sid).is_none());

    // Uncommitted toplevel is indexed immediately on `new_toplevel` so configure
    // events never miss before initial commit.
    let tl_surface = compositor.create_surface(&h.qh, ());
    let tl_xdg = wm_base.get_xdg_surface(&tl_surface, &h.qh, ());
    let tl = tl_xdg.get_toplevel(&h.qh, ());
    h.roundtrip();
    let tl_sid = h.server_surface_id(&tl_surface);
    let found_tl = h
        .state
        .find_toplevel_surface(tl_sid)
        .expect("uncommitted toplevel must be indexed immediately");
    assert!(
        h.state
            .find_toplevel_surface_for_wl(found_tl.wl_surface())
            .is_some()
    );
    assert!(h.state.find_popup_surface(tl_sid).is_none());

    h.client_data.configures.clear();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: tl_sid,
                new_size: Size { w: None, h: None },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::EMPTY,
                session_restored: false,
            },
        ))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Toplevel {
                width: 0,
                height: 0,
                maximized: false,
                activated: false,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );

    // Commit the toplevel so it can serve as a popup parent.
    tl_surface.commit();
    h.roundtrip();

    // Uncommitted popup is indexed immediately on `new_popup`.
    let popup_surface = compositor.create_surface(&h.qh, ());
    let popup_xdg = wm_base.get_xdg_surface(&popup_surface, &h.qh, ());
    let pos = wm_base.create_positioner(&h.qh, ());
    pos.set_size(120, 80);
    pos.set_anchor_rect(10, 10, 1, 1);
    let popup = popup_xdg.get_popup(Some(&tl_xdg), &pos, &h.qh, ());
    h.roundtrip();
    let popup_sid = h.server_surface_id(&popup_surface);
    let found_popup = h
        .state
        .find_popup_surface(popup_sid)
        .expect("uncommitted popup must be indexed immediately");
    assert!(
        h.state
            .find_popup_surface_for_wl(found_popup.wl_surface())
            .is_some()
    );
    assert!(h.state.find_toplevel_surface(popup_sid).is_none());

    h.client_data.configures.clear();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: popup_sid,
            position: (10, 10).into(),
            width: 120,
            height: 80,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Popup {
                x: 10,
                y: 10,
                width: 120,
                height: 80,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );

    // Destroying the popup clears `popup_surfaces` while keeping `wl_surface` alive.
    popup.destroy();
    popup_xdg.destroy();
    h.roundtrip();
    assert!(h.state.find_popup_surface(popup_sid).is_none());
    assert!(
        h.state
            .find_popup_surface_for_wl(found_popup.wl_surface())
            .is_none()
    );
    assert!(h.state.popup_surfaces.is_empty());

    // Destroying the toplevel clears `toplevel_surfaces`; re-assigning a fresh
    // `xdg_toplevel` on the same `wl_surface` re-indexes it cleanly.
    tl.destroy();
    tl_xdg.destroy();
    h.roundtrip();
    assert!(h.state.find_toplevel_surface(tl_sid).is_none());
    assert!(
        h.state
            .find_toplevel_surface_for_wl(found_tl.wl_surface())
            .is_none()
    );
    assert!(h.state.toplevel_surfaces.is_empty());

    let tl_xdg2 = wm_base.get_xdg_surface(&tl_surface, &h.qh, ());
    let tl2 = tl_xdg2.get_toplevel(&h.qh, ());
    h.roundtrip();
    let found_tl2 = h
        .state
        .find_toplevel_surface(tl_sid)
        .expect("re-created toplevel on reused wl_surface must be indexed");
    assert_ne!(found_tl2.xdg_toplevel(), found_tl.xdg_toplevel());

    // Destroying the `wl_surface` itself clears `object_map` and role indices.
    tl2.destroy();
    tl_xdg2.destroy();
    tl_surface.destroy();
    popup_surface.destroy();
    plain_surface.destroy();
    h.roundtrip();
    assert!(h.state.find_toplevel_surface(tl_sid).is_none());
    assert!(h.state.toplevel_surfaces.is_empty());
    assert!(h.state.popup_surfaces.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_skip_zombie_roleless_commit_and_preserve_reuse_and_buffered_roleless_wire() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let viewporter = h.client_data.viewporter.clone().unwrap();
    let spb_mgr = h.client_data.single_pixel_buffer_manager.clone().unwrap();

    let (_pool, shm_buf) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        2,
        2,
        8,
        wl_shm::Format::Argb8888,
        &[0x42; 16],
    );

    // 1. Initial empty roleless commit (even with `wp_viewport` attached) does
    //    not emit a wire `Commit` or mark the surface committed.
    let empty_surface = compositor.create_surface(&h.qh, ());
    let empty_vp = viewporter.get_viewport(&empty_surface, &h.qh, ());
    empty_vp.set_destination(120, 90);
    empty_surface.commit();
    h.roundtrip();
    let empty_sid = h.server_surface_id(&empty_surface);
    assert!(
        h.drain_requests().is_empty(),
        "Initial empty roleless commit must not emit SurfaceRequestPayload::Commit.",
    );
    assert!(!h.state.session_ref().is_surface_committed(empty_sid));

    // 2. Toplevel destroy followed by trailing `attach(NULL)` + `commit()` with
    //    `wp_viewport` still attached emits NO trailing `Commit`, while reusing
    //    the `wl_surface` with a fresh `xdg_toplevel` forwards its full
    //    double-buffered state (including updated `viewport_state`).
    let tl_surface = compositor.create_surface(&h.qh, ());
    let tl_xdg = wm_base.get_xdg_surface(&tl_surface, &h.qh, ());
    let tl = tl_xdg.get_toplevel(&h.qh, ());
    let tl_vp = viewporter.get_viewport(&tl_surface, &h.qh, ());
    tl_vp.set_destination(640, 480);
    tl_surface.commit();
    h.roundtrip();
    let tl_sid = h.server_surface_id(&tl_surface);
    h.configure_toplevel(tl_sid);
    tl_surface.attach(Some(&shm_buf), 0, 0);
    tl_surface.commit();
    h.roundtrip();
    h.drain_requests();

    tl.destroy();
    tl_xdg.destroy();
    h.roundtrip();
    let tl_destroy_reqs = h.drain_requests();
    assert!(tl_destroy_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::Destroyed,
        }) if surface.surface == tl_sid
    )));

    tl_vp.set_destination(320, 240);
    tl_surface.attach(None, 0, 0);
    tl_surface.commit();
    h.roundtrip();
    let trailing_tl_reqs = h.drain_requests();
    assert!(
        trailing_tl_reqs.is_empty(),
        "Trailing roleless attach(NULL)+commit after toplevel destroy must not send Commit: {trailing_tl_reqs:?}",
    );
    assert!(!h.state.session_ref().is_surface_committed(tl_sid));

    let tl_xdg2 = wm_base.get_xdg_surface(&tl_surface, &h.qh, ());
    let _tl2 = tl_xdg2.get_toplevel(&h.qh, ());
    tl_surface.commit();
    h.roundtrip();
    let reuse_reqs = h.drain_requests();
    let reused_state = reuse_reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == tl_sid => Some(st),
            _ => None,
        })
        .expect("Reusing wl_surface with a new xdg_toplevel must forward Commit.");
    assert!(matches!(reused_state.role, Some(Role::XdgToplevel(_))));
    assert_eq!(
        reused_state.viewport_state.and_then(|vp| vp.dst),
        Some((320, 240).into()),
    );
    h.configure_toplevel(tl_sid);

    // 3. Popup destroy followed by trailing `attach(NULL)` + `commit()` with
    //    `wp_viewport` still attached emits NO trailing `Commit`.
    let popup_surface = compositor.create_surface(&h.qh, ());
    let popup_xdg = wm_base.get_xdg_surface(&popup_surface, &h.qh, ());
    let pos = wm_base.create_positioner(&h.qh, ());
    pos.set_size(200, 100);
    pos.set_anchor_rect(10, 10, 1, 1);
    let popup = popup_xdg.get_popup(Some(&tl_xdg2), &pos, &h.qh, ());
    let popup_vp = viewporter.get_viewport(&popup_surface, &h.qh, ());
    popup_vp.set_destination(200, 100);
    popup_surface.commit();
    h.roundtrip();
    let popup_sid = h.server_surface_id(&popup_surface);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: popup_sid,
            position: (10, 10).into(),
            width: 200,
            height: 100,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    h.roundtrip();
    popup_surface.attach(Some(&shm_buf), 0, 0);
    popup_surface.commit();
    h.roundtrip();
    h.drain_requests();

    popup.destroy();
    popup_xdg.destroy();
    h.roundtrip();
    let popup_destroy_reqs = h.drain_requests();
    assert!(popup_destroy_reqs.iter().any(|r| matches!(
        r,
        Request::Popup(PopupRequest {
            surface,
            payload: PopupRequestPayload::Destroyed,
        }) if surface.surface == popup_sid
    )));

    popup_surface.attach(None, 0, 0);
    popup_surface.commit();
    h.roundtrip();
    let trailing_popup_reqs = h.drain_requests();
    assert!(
        trailing_popup_reqs.is_empty(),
        "Trailing roleless attach(NULL)+commit after popup destroy must not send Commit: {trailing_popup_reqs:?}",
    );
    assert!(!h.state.session_ref().is_surface_committed(popup_sid));

    popup_vp.destroy();
    popup_surface.destroy();
    h.roundtrip();
    assert!(h.drain_requests().iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Destroyed,
        }) if surface.surface == popup_sid
    )));

    // 4. Roleless surfaces attaching a real `wl_shm` buffer (`New`), a
    //    `SinglePixel` buffer, or owning a child `wl_subsurface` MUST still
    //    forward normally.
    let roleless_shm = compositor.create_surface(&h.qh, ());
    roleless_shm.attach(Some(&shm_buf), 0, 0);
    roleless_shm.commit();
    h.roundtrip();
    let roleless_shm_sid = h.server_surface_id(&roleless_shm);
    assert!(h.drain_requests().iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == roleless_shm_sid
            && st.role.is_none()
            && matches!(st.buffer, Some(BufferAssignment::New(_)))
    )));

    let spb_color = SinglePixelBuffer {
        r: 0,
        g: u32::MAX,
        b: 0,
        a: u32::MAX,
    };
    let spb_buf = spb_mgr.create_u32_rgba_buffer(
        spb_color.r,
        spb_color.g,
        spb_color.b,
        spb_color.a,
        &h.qh,
        (),
    );
    let roleless_spb = compositor.create_surface(&h.qh, ());
    roleless_spb.attach(Some(&spb_buf), 0, 0);
    roleless_spb.commit();
    h.roundtrip();
    let roleless_spb_sid = h.server_surface_id(&roleless_spb);
    assert!(h.drain_requests().iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == roleless_spb_sid
            && st.role.is_none()
            && st.buffer == Some(BufferAssignment::SinglePixel(spb_color))
    )));

    let roleless_parent = compositor.create_surface(&h.qh, ());
    let sub_child = compositor.create_surface(&h.qh, ());
    let _sub = subcompositor.get_subsurface(&sub_child, &roleless_parent, &h.qh, ());
    sub_child.commit();
    roleless_parent.commit();
    h.roundtrip();
    let roleless_parent_sid = h.server_surface_id(&roleless_parent);
    let sub_child_sid = h.server_surface_id(&sub_child);
    assert!(h.drain_requests().iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == roleless_parent_sid
            && st.role.is_none()
            && st.z_ordered_children.iter().any(|c| c.id == sub_child_sid)
    )));

    empty_vp.destroy();
    tl_vp.destroy();
    spb_buf.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_popup_configure_ignores_nonreactive_and_v2_while_forwarding_v3_reactive_wire() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let (_pool, shm_buf) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        2,
        2,
        8,
        wl_shm::Format::Argb8888,
        &[0x33; 16],
    );

    let popup_server_geometry = |h: &WaylandTestHarness, sid: WlSurfaceId| {
        let popup = h.state.find_popup_surface(sid).unwrap();
        compositor::with_states(popup.wl_surface(), |states| {
            let attrs = states
                .data_map
                .get::<XdgPopupSurfaceData>()
                .unwrap()
                .lock()
                .unwrap();
            (attrs.current_server_state().geometry, attrs.server_pending)
        })
    };

    let parent_surface = compositor.create_surface(&h.qh, ());
    let parent_xdg = wm_base.get_xdg_surface(&parent_surface, &h.qh, ());
    let _parent_tl = parent_xdg.get_toplevel(&h.qh, ());
    parent_surface.commit();
    h.roundtrip();
    let parent_sid = h.server_surface_id(&parent_surface);
    h.configure_toplevel(parent_sid);
    h.client_data.configures.clear();

    // 1. v3+ non-reactive popup: initial configure forwards; subsequent
    //    `Reactive` and reconnect `Initial` configures are cleanly ignored
    //    without mutating pending geometry or emitting extra wire configures.
    let nonreactive_surface = compositor.create_surface(&h.qh, ());
    let nonreactive_xdg = wm_base.get_xdg_surface(&nonreactive_surface, &h.qh, ());
    let nonreactive_pos = wm_base.create_positioner(&h.qh, ());
    nonreactive_pos.set_size(200, 150);
    nonreactive_pos.set_anchor_rect(10, 10, 1, 1);
    let _nonreactive_popup =
        nonreactive_xdg.get_popup(Some(&parent_xdg), &nonreactive_pos, &h.qh, ());
    nonreactive_surface.commit();
    h.roundtrip();
    let nonreactive_sid = h.server_surface_id(&nonreactive_surface);

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: nonreactive_sid,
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
    nonreactive_surface.attach(Some(&shm_buf), 0, 0);
    nonreactive_surface.commit();
    h.roundtrip();
    h.client_data.configures.clear();

    for extra_kind in [PopupConfigureKind::Reactive, PopupConfigureKind::Initial] {
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
                surface_id: nonreactive_sid,
                position: (99, 88).into(),
                width: 300,
                height: 250,
                kind: extra_kind,
            }))),
        );
        h.roundtrip();
        assert!(
            h.client_data.configures.is_empty(),
            "Non-reactive popup must ignore follow-up {extra_kind:?} configure: {:?}",
            h.client_data.configures,
        );
        let (cur_geo, pending) = popup_server_geometry(&h, nonreactive_sid);
        assert_eq!(
            cur_geo,
            smithay::utils::Rectangle::new((40, 20).into(), (200, 150).into())
        );
        assert!(
            pending.is_none(),
            "Ignored configure must not mutate server_pending: {pending:?}",
        );
    }

    // 2. v2 (`< EVT_REPOSITIONED_SINCE`) popup ignores subsequent configures cleanly.
    let wm_base_global_name = h
        .client_data
        .registry_events
        .iter()
        .find_map(|ev| match ev {
            WireRegistryEvent::Global {
                name, interface, ..
            } if interface == "xdg_wm_base" => Some(*name),
            _ => None,
        })
        .expect("xdg_wm_base global must be advertised");
    let wm_base_v2 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<XdgWmBase, _, _>(wm_base_global_name, 2, &h.qh, ());
    let v2_parent_surface = compositor.create_surface(&h.qh, ());
    let v2_parent_xdg = wm_base_v2.get_xdg_surface(&v2_parent_surface, &h.qh, ());
    let _v2_parent_tl = v2_parent_xdg.get_toplevel(&h.qh, ());
    v2_parent_surface.commit();
    h.roundtrip();
    let v2_parent_sid = h.server_surface_id(&v2_parent_surface);
    h.configure_toplevel(v2_parent_sid);
    h.client_data.configures.clear();

    let v2_popup_surface = compositor.create_surface(&h.qh, ());
    let v2_popup_xdg = wm_base_v2.get_xdg_surface(&v2_popup_surface, &h.qh, ());
    let v2_pos = wm_base_v2.create_positioner(&h.qh, ());
    v2_pos.set_size(160, 100);
    v2_pos.set_anchor_rect(15, 25, 1, 1);
    let _v2_popup = v2_popup_xdg.get_popup(Some(&v2_parent_xdg), &v2_pos, &h.qh, ());
    v2_popup_surface.commit();
    h.roundtrip();
    let v2_popup_sid = h.server_surface_id(&v2_popup_surface);
    assert_eq!(
        h.state
            .find_popup_surface(v2_popup_sid)
            .unwrap()
            .xdg_popup()
            .version(),
        2,
    );

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: v2_popup_sid,
            position: (15, 25).into(),
            width: 160,
            height: 100,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Popup {
                x: 15,
                y: 25,
                width: 160,
                height: 100,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
    v2_popup_surface.attach(Some(&shm_buf), 0, 0);
    v2_popup_surface.commit();
    h.roundtrip();
    h.client_data.configures.clear();

    for extra_kind in [PopupConfigureKind::Reactive, PopupConfigureKind::Initial] {
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
                surface_id: v2_popup_sid,
                position: (50, 60).into(),
                width: 180,
                height: 120,
                kind: extra_kind,
            }))),
        );
        h.roundtrip();
        assert!(h.client_data.configures.is_empty());
        let (cur_geo, pending) = popup_server_geometry(&h, v2_popup_sid);
        assert_eq!(
            cur_geo,
            smithay::utils::Rectangle::new((15, 25).into(), (160, 100).into())
        );
        assert!(pending.is_none());
    }

    // 3. v3+ reactive popup: ignores a premature `Reactive` configure before
    //    the popup has mapped, then forwards `Reactive` configures with updated
    //    geometry once mapped.
    let reactive_surface = compositor.create_surface(&h.qh, ());
    let reactive_xdg = wm_base.get_xdg_surface(&reactive_surface, &h.qh, ());
    let reactive_pos = wm_base.create_positioner(&h.qh, ());
    reactive_pos.set_size(180, 90);
    reactive_pos.set_anchor_rect(10, 12, 1, 1);
    reactive_pos.set_reactive();
    let _reactive_popup = reactive_xdg.get_popup(Some(&parent_xdg), &reactive_pos, &h.qh, ());
    reactive_surface.commit();
    h.roundtrip();
    let reactive_sid = h.server_surface_id(&reactive_surface);

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: reactive_sid,
            position: (10, 12).into(),
            width: 180,
            height: 90,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Popup {
                x: 10,
                y: 12,
                width: 180,
                height: 90,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
    h.client_data.configures.clear();

    // Premature reactive configure before client commits its first buffer.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: reactive_sid,
            position: (20, 22).into(),
            width: 190,
            height: 95,
            kind: PopupConfigureKind::Reactive,
        }))),
    );
    h.roundtrip();
    assert!(h.client_data.configures.is_empty());
    let (cur_geo, pending) = popup_server_geometry(&h, reactive_sid);
    assert_eq!(
        cur_geo,
        smithay::utils::Rectangle::new((10, 12).into(), (180, 90).into())
    );
    assert!(pending.is_none());

    // Map the reactive popup; subsequent `Reactive` configure MUST forward.
    reactive_surface.attach(Some(&shm_buf), 0, 0);
    reactive_surface.commit();
    h.roundtrip();
    h.client_data.configures.clear();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: reactive_sid,
            position: (30, 45).into(),
            width: 210,
            height: 110,
            kind: PopupConfigureKind::Reactive,
        }))),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.configures,
        vec![
            ClientConfigureEvent::Popup {
                x: 30,
                y: 45,
                width: 210,
                height: 110,
            },
            ClientConfigureEvent::SurfaceConfigure,
        ]
    );
    let (cur_geo, pending) = popup_server_geometry(&h, reactive_sid);
    assert_eq!(
        cur_geo,
        smithay::utils::Rectangle::new((30, 45).into(), (210, 110).into())
    );
    assert!(pending.is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_configure_forwards_suggested_bounds_wire() {
    use wprs_proto::serialization::geometry::Size;
    use wprs_proto::serialization::xdg_shell::WindowState;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &h.qh, ());
    let _toplevel = xdg_surf.get_toplevel(&h.qh, ());
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    h.client_data.configures.clear();
    h.client_data.toplevel_configure_bounds.clear();

    let send_bounds = |h: &mut WaylandTestHarness, suggested_bounds: Option<Size<u32>>| {
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id: sid,
                    new_size: Size { w: None, h: None },
                    suggested_bounds,
                    decoration_mode: DecorationMode::Client,
                    state: WindowState::ACTIVATED,
                    session_restored: false,
                },
            ))),
        );
        h.roundtrip();
    };

    // 1. Initial configure with `suggested_bounds: Some((1920, 1040))`.
    send_bounds(&mut h, Some(Size { w: 1920, h: 1040 }));
    assert_eq!(h.client_data.toplevel_configure_bounds, vec![(1920, 1040)]);
    assert_eq!(
        h.client_data.configures.last(),
        Some(&ClientConfigureEvent::SurfaceConfigure)
    );
    h.client_data.configures.clear();
    h.client_data.toplevel_configure_bounds.clear();

    // 2. Identical bounds do not re-emit `configure_bounds`.
    send_bounds(&mut h, Some(Size { w: 1920, h: 1040 }));
    assert!(h.client_data.toplevel_configure_bounds.is_empty());
    assert_eq!(
        h.client_data.configures.last(),
        Some(&ClientConfigureEvent::SurfaceConfigure)
    );
    h.client_data.configures.clear();

    // 3. Updated bounds emit `configure_bounds(1280, 720)`.
    send_bounds(&mut h, Some(Size { w: 1280, h: 720 }));
    assert_eq!(h.client_data.toplevel_configure_bounds, vec![(1280, 720)]);
    h.client_data.configures.clear();
    h.client_data.toplevel_configure_bounds.clear();

    // 4. Clearing bounds (`None`) emits `configure_bounds(0, 0)` per xdg-shell v4.
    send_bounds(&mut h, None);
    assert_eq!(h.client_data.toplevel_configure_bounds, vec![(0, 0)]);
    h.client_data.configures.clear();
    h.client_data.toplevel_configure_bounds.clear();

    // 5. Out-of-range `u32` bounds clamp to `i32::MAX` instead of wrapping negative.
    send_bounds(
        &mut h,
        Some(Size {
            w: u32::MAX,
            h: 900,
        }),
    );
    assert_eq!(
        h.client_data.toplevel_configure_bounds,
        vec![(i32::MAX, 900)]
    );
}

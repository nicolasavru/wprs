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

//! Mock-host Wayland wire tests verifying commit-time diff-skipping in `wprsc`.

use smithay::reexports::wayland_server::protocol::wl_output as server_output;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;

use super::ClientDndHarness;
use super::HostCommitStateReq;
use super::make_client_surface_state;
use crate::serialization::ClientId;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::RectangleKind;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::SinglePixelBuffer;
use crate::serialization::wayland::SubSurfaceState;
use crate::serialization::wayland::SubsurfacePosition;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::Transform;
use crate::serialization::wayland::ViewportState;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell;
use crate::serialization::xdg_shell::PopupRequest;
use crate::serialization::xdg_shell::PopupRequestPayload;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;

fn commit_and_sync(h: &mut ClientDndHarness, state: SurfaceState) {
    let surface = state.client_surface();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(state),
        })));
    h.sync();
}

fn proto_id_of(h: &mut ClientDndHarness, client_id: ClientId, sid: WlSurfaceId) -> u32 {
    h.client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id()
}

fn rect_region(x: i32, y: i32, w: i32, h: i32) -> Region {
    Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle {
            loc: (x, y).into(),
            size: (w, h).into(),
        },
    )])
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_commit_diff_skips_unchanged_surface_transform_viewport_and_regions() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let sid = WlSurfaceId(500);

    let _host_surf = h.create_remote_surface(client_id.0, sid.0);
    // 1. Initial commit with default Wayland state emits zero redundant
    //    scale/transform/viewport/region requests.
    let base = make_client_surface_state(client_id, sid, None);
    commit_and_sync(&mut h, base.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);
    let proto = proto_id_of(&mut h, client_id, sid);

    // Explicit protocol defaults (`Transform::Normal`, empty `ViewportState`,
    // empty opaque `Region`) also emit zero requests.
    let mut explicit_defaults = base.clone();
    explicit_defaults.buffer_scale = 1;
    explicit_defaults.buffer_transform = Some(Transform::Normal);
    explicit_defaults.viewport_state = Some(ViewportState {
        src: None,
        dst: None,
    });
    explicit_defaults.opaque_region = Some(Region::new());
    explicit_defaults.input_region = None;
    commit_and_sync(&mut h, explicit_defaults);
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 2. Buffer scale & transform: emit only changed components and reset back
    //    to defaults cleanly (both via `Some(Normal)` and `None`).
    let mut state = base;
    state.buffer_scale = 2;
    state.buffer_transform = Some(Transform::_90);
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![
            HostCommitStateReq::SetBufferScale {
                surface_id: proto,
                scale: 2,
            },
            HostCommitStateReq::SetBufferTransform {
                surface_id: proto,
                transform: server_output::Transform::_90,
            },
        ]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    state.buffer_scale = 3;
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetBufferScale {
            surface_id: proto,
            scale: 3,
        }]
    );

    h.host.commit_state_reqs.clear();
    state.buffer_scale = 1;
    state.buffer_transform = None;
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![
            HostCommitStateReq::SetBufferScale {
                surface_id: proto,
                scale: 1,
            },
            HostCommitStateReq::SetBufferTransform {
                surface_id: proto,
                transform: server_output::Transform::Normal,
            },
        ]
    );

    h.host.commit_state_reqs.clear();
    state.buffer_transform = Some(Transform::Normal);
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    state.buffer_transform = Some(Transform::_180);
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetBufferTransform {
            surface_id: proto,
            transform: server_output::Transform::_180,
        }]
    );

    h.host.commit_state_reqs.clear();
    state.buffer_transform = Some(Transform::Normal);
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetBufferTransform {
            surface_id: proto,
            transform: server_output::Transform::Normal,
        }]
    );

    // 3. Viewport: `src` and `dst` diff independently; initial `dst`-only
    //    update does not send a redundant `set_source(-1, ...)`.
    h.host.commit_state_reqs.clear();
    let src_a = Rectangle {
        loc: (1.0, 2.0).into(),
        size: (100.0, 50.0).into(),
    };
    state.viewport_state = Some(ViewportState {
        src: None,
        dst: Some((800, 600).into()),
    });
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![
            HostCommitStateReq::GetViewport { surface_id: proto },
            HostCommitStateReq::ViewportSetDestination {
                surface_id: proto,
                width: 800,
                height: 600,
            },
        ]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    state.viewport_state = Some(ViewportState {
        src: Some(src_a),
        dst: Some((800, 600).into()),
    });
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::ViewportSetSource {
            surface_id: proto,
            x: 1.0,
            y: 2.0,
            width: 100.0,
            height: 50.0,
        }]
    );

    h.host.commit_state_reqs.clear();
    state.viewport_state = Some(ViewportState {
        src: Some(src_a),
        dst: Some((1024, 768).into()),
    });
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::ViewportSetDestination {
            surface_id: proto,
            width: 1024,
            height: 768,
        }]
    );

    h.host.commit_state_reqs.clear();
    state.viewport_state = Some(ViewportState {
        src: None,
        dst: Some((1024, 768).into()),
    });
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::ViewportSetSource {
            surface_id: proto,
            x: -1.0,
            y: -1.0,
            width: -1.0,
            height: -1.0,
        }]
    );

    h.host.commit_state_reqs.clear();
    state.viewport_state = None;
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::ViewportSetDestination {
            surface_id: proto,
            width: -1,
            height: -1,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // Setting both `src` and `dst` then resetting via `None` emits both
    // `-1` sentinels.
    state.viewport_state = Some(ViewportState {
        src: Some(src_a),
        dst: Some((320, 240).into()),
    });
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![
            HostCommitStateReq::ViewportSetSource {
                surface_id: proto,
                x: 1.0,
                y: 2.0,
                width: 100.0,
                height: 50.0,
            },
            HostCommitStateReq::ViewportSetDestination {
                surface_id: proto,
                width: 320,
                height: 240,
            },
        ]
    );
    h.host.commit_state_reqs.clear();
    state.viewport_state = None;
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![
            HostCommitStateReq::ViewportSetSource {
                surface_id: proto,
                x: -1.0,
                y: -1.0,
                width: -1.0,
                height: -1.0,
            },
            HostCommitStateReq::ViewportSetDestination {
                surface_id: proto,
                width: -1,
                height: -1,
            },
        ]
    );

    // 4. Opaque region: empty `Region` and `None` both represent the empty
    //    opaque region; non-empty -> `None` and non-empty -> empty both clear.
    let r1 = rect_region(0, 0, 100, 100);
    let r2 = rect_region(10, 10, 50, 50);

    h.host.commit_state_reqs.clear();
    state.opaque_region = Some(r1.clone());
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetOpaqueRegion {
            surface_id: proto,
            region: Some(r1.clone()),
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    state.opaque_region = Some(r2.clone());
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetOpaqueRegion {
            surface_id: proto,
            region: Some(r2),
        }]
    );

    h.host.commit_state_reqs.clear();
    state.opaque_region = None;
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetOpaqueRegion {
            surface_id: proto,
            region: None,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    state.opaque_region = Some(r1.clone());
    commit_and_sync(&mut h, state.clone());
    h.host.commit_state_reqs.clear();
    state.opaque_region = Some(Region::new());
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetOpaqueRegion {
            surface_id: proto,
            region: None,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    state.opaque_region = None;
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 5. Input region: `None` (infinite) and `Some(Region::new())` (empty,
    //    click-through) are distinct and must never be collapsed.
    state.input_region = Some(Region::new());
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetInputRegion {
            surface_id: proto,
            region: Some(Region::new()),
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    state.input_region = Some(r1.clone());
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetInputRegion {
            surface_id: proto,
            region: Some(r1),
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    state.input_region = None;
    commit_and_sync(&mut h, state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SetInputRegion {
            surface_id: proto,
            region: None,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, state);
    assert_eq!(h.host.commit_state_reqs, vec![]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_commit_diff_skips_unchanged_subsurface_position_and_z_order_and_resets_on_reattach() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let p = WlSurfaceId(600);
    let c = WlSurfaceId(601);
    let sp = |id, x, y| SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    // 1. New child placed above parent at default `(0, 0)` emits neither
    //    `set_position` nor `place_above`/`place_below`.
    let mut p_state = make_client_surface_state(
        client_id,
        p,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    p_state.z_ordered_children = vec![sp(p, 0, 0), sp(c, 0, 0)];
    commit_and_sync(&mut h, p_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);
    let p_proto = proto_id_of(&mut h, client_id, p);
    let c_proto = proto_id_of(&mut h, client_id, c);

    // Child commit at `(0, 0)` also emits zero requests.
    let mut c_state = make_client_surface_state(
        client_id,
        c,
        Some(wayland::Role::SubSurface(SubSurfaceState {
            parent: p,
            location: (0, 0).into(),
            sync: true,
        })),
    );
    commit_and_sync(&mut h, c_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 2. Updating position via parent `z_ordered_children` sends `set_position`
    //    once; subsequent child and parent commits with the same position emit
    //    nothing.
    p_state.z_ordered_children = vec![sp(p, 0, 0), sp(c, 10, 20)];
    commit_and_sync(&mut h, p_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SubsurfaceSetPosition {
            surface_id: c_proto,
            x: 10,
            y: 20,
        }]
    );

    h.host.commit_state_reqs.clear();
    c_state.role = Some(wayland::Role::SubSurface(SubSurfaceState {
        parent: p,
        location: (10, 20).into(),
        sync: true,
    }));
    commit_and_sync(&mut h, c_state.clone());
    commit_and_sync(&mut h, p_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 3. Updating position via `RemoteSubSurface::update` sends `set_position`
    //    once; matching parent commit emits nothing.
    c_state.role = Some(wayland::Role::SubSurface(SubSurfaceState {
        parent: p,
        location: (30, 40).into(),
        sync: true,
    }));
    commit_and_sync(&mut h, c_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SubsurfaceSetPosition {
            surface_id: c_proto,
            x: 30,
            y: 40,
        }]
    );

    h.host.commit_state_reqs.clear();
    p_state.z_ordered_children = vec![sp(p, 0, 0), sp(c, 30, 40)];
    commit_and_sync(&mut h, p_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 4. Changing z-order only emits `place_below` without re-sending position;
    //    repeating the same z-order emits nothing.
    p_state.z_ordered_children = vec![sp(c, 30, 40), sp(p, 0, 0)];
    commit_and_sync(&mut h, p_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SubsurfacePlaceBelow {
            surface_id: c_proto,
            sibling_id: p_proto,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, p_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 5. Resetting position back to `(0, 0)` emits `set_position(0, 0)`.
    p_state.z_ordered_children = vec![sp(c, 0, 0), sp(p, 0, 0)];
    commit_and_sync(&mut h, p_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SubsurfaceSetPosition {
            surface_id: c_proto,
            x: 0,
            y: 0,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, p_state);
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 6. Detaching and re-attaching recreates `wl_subsurface` at `(0, 0)`, so
    //    re-applying a non-zero position emits `set_position` on the new proxy.
    c_state.role = Some(wayland::Role::SubSurface(SubSurfaceState {
        parent: p,
        location: (15, 25).into(),
        sync: true,
    }));
    commit_and_sync(&mut h, c_state.clone());
    h.host.commit_state_reqs.clear();

    let mut detach_c = make_client_surface_state(client_id, c, None);
    detach_c.z_ordered_children = vec![sp(c, 0, 0)];
    commit_and_sync(&mut h, detach_c);
    assert_eq!(h.host.commit_state_reqs, vec![]);

    commit_and_sync(&mut h, c_state);
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::SubsurfaceSetPosition {
            surface_id: c_proto,
            x: 15,
            y: 25,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_commit_diff_skips_unchanged_xdg_toplevel_and_popup_state() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(700);
    let popup_id = WlSurfaceId(701);

    let g1 = Rectangle {
        loc: (4, 8).into(),
        size: (320, 240).into(),
    };
    let g2 = Rectangle {
        loc: (0, 0).into(),
        size: (640, 480).into(),
    };

    // 1. Initial pre-configure toplevel commit emits initial geometry, sizes,
    //    title, and app_id.
    let mut tl_state = make_client_surface_state(
        client_id,
        tl_id,
        Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
            title: Some("Main".to_string()),
            app_id: Some("org.example.app".to_string()),
            ..Default::default()
        })),
    );
    tl_state.xdg_surface_state = Some(xdg_shell::XdgSurfaceState {
        window_geometry: Some(g1),
        min_size: (100, 80).into(),
        max_size: (800, 600).into(),
    });
    commit_and_sync(&mut h, tl_state.clone());
    let tl_proto = proto_id_of(&mut h, client_id, tl_id);
    assert_eq!(
        h.host.commit_state_reqs,
        vec![
            HostCommitStateReq::XdgSetWindowGeometry {
                surface_id: tl_proto,
                x: 4,
                y: 8,
                width: 320,
                height: 240,
            },
            HostCommitStateReq::ToplevelSetMaxSize {
                surface_id: tl_proto,
                width: 800,
                height: 600,
            },
            HostCommitStateReq::ToplevelSetMinSize {
                surface_id: tl_proto,
                width: 100,
                height: 80,
            },
            HostCommitStateReq::ToplevelSetTitle {
                surface_id: tl_proto,
                title: "Main".to_string(),
            },
            HostCommitStateReq::ToplevelSetAppId {
                surface_id: tl_proto,
                app_id: "org.example.app".to_string(),
            },
        ]
    );

    // Host configures the toplevel -> `configured = true`.
    h.host.xdg_toplevels[&tl_proto].configure(320, 240, Vec::new());
    h.host.xdg_surfaces[&tl_proto].configure(1);
    h.sync();
    h.host.commit_state_reqs.clear();

    // First configured commit applies `window_geometry` once (so compositors
    // that ignored pre-configure geometry still receive it), while unchanged
    // title/app_id/min/max are skipped.
    commit_and_sync(&mut h, tl_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: tl_proto,
            x: 4,
            y: 8,
            width: 320,
            height: 240,
        }]
    );

    // Subsequent identical configured commits emit zero xdg state requests.
    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, tl_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // Genuine geometry resize emits `set_window_geometry` once.
    tl_state.xdg_surface_state = Some(xdg_shell::XdgSurfaceState {
        window_geometry: Some(g2),
        min_size: (100, 80).into(),
        max_size: (800, 600).into(),
    });
    commit_and_sync(&mut h, tl_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: tl_proto,
            x: 0,
            y: 0,
            width: 640,
            height: 480,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, tl_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // Unmap (`BufferAssignment::Removed`) clears cached `window_geometry` so
    // remap re-emits it cleanly after reconfigure.
    let mut unmap_tl = tl_state.clone();
    unmap_tl.buffer = Some(BufferAssignment::Removed);
    commit_and_sync(&mut h, unmap_tl);
    assert_eq!(h.host.commit_state_reqs, vec![]);

    commit_and_sync(&mut h, tl_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: tl_proto,
            x: 0,
            y: 0,
            width: 640,
            height: 480,
        }]
    );
    h.host.xdg_toplevels[&tl_proto].configure(640, 480, Vec::new());
    h.host.xdg_surfaces[&tl_proto].configure(2);
    h.sync();
    h.host.commit_state_reqs.clear();

    commit_and_sync(&mut h, tl_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: tl_proto,
            x: 0,
            y: 0,
            width: 640,
            height: 480,
        }]
    );
    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, tl_state);
    assert_eq!(h.host.commit_state_reqs, vec![]);

    // 2. Popup `window_geometry`: pre-configure -> configured dedup -> resize
    //    -> unmap/remap reset.
    let pg1 = Rectangle {
        loc: (0, 0).into(),
        size: (120, 80).into(),
    };
    let pg2 = Rectangle {
        loc: (2, 2).into(),
        size: (140, 90).into(),
    };
    let mut popup_state = make_client_surface_state(
        client_id,
        popup_id,
        Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
            parent_surface_id: tl_id,
            positioner: xdg_shell::XdgPositioner {
                width: 120,
                height: 80,
                anchor_rect: Rectangle {
                    loc: (10, 10).into(),
                    size: (20, 20).into(),
                },
                anchor_edges: 0,
                gravity: 0,
                constraint_adjustment: 0,
                offset: (0, 0).into(),
                reactive: false,
                parent_size: None,
                parent_configure: None,
            },
            grab_serial: None,
            reposition_token: None,
        })),
    );
    popup_state.xdg_surface_state = Some(xdg_shell::XdgSurfaceState {
        window_geometry: Some(pg1),
        min_size: (0, 0).into(),
        max_size: (0, 0).into(),
    });
    commit_and_sync(&mut h, popup_state.clone());
    let popup_proto = proto_id_of(&mut h, client_id, popup_id);
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: popup_proto,
            x: 0,
            y: 0,
            width: 120,
            height: 80,
        }]
    );

    h.host.xdg_popups[&popup_proto].configure(10, 10, 120, 80);
    h.host.xdg_surfaces[&popup_proto].configure(3);
    h.sync();
    h.host.commit_state_reqs.clear();

    commit_and_sync(&mut h, popup_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: popup_proto,
            x: 0,
            y: 0,
            width: 120,
            height: 80,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, popup_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    popup_state.xdg_surface_state = Some(xdg_shell::XdgSurfaceState {
        window_geometry: Some(pg2),
        min_size: (0, 0).into(),
        max_size: (0, 0).into(),
    });
    commit_and_sync(&mut h, popup_state.clone());
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: popup_proto,
            x: 2,
            y: 2,
            width: 140,
            height: 90,
        }]
    );

    h.host.commit_state_reqs.clear();
    commit_and_sync(&mut h, popup_state.clone());
    assert_eq!(h.host.commit_state_reqs, vec![]);

    let mut unmap_popup = popup_state.clone();
    unmap_popup.buffer = Some(BufferAssignment::Removed);
    commit_and_sync(&mut h, unmap_popup);
    assert_eq!(h.host.commit_state_reqs, vec![]);

    commit_and_sync(&mut h, popup_state);
    assert_eq!(
        h.host.commit_state_reqs,
        vec![HostCommitStateReq::XdgSetWindowGeometry {
            surface_id: popup_proto,
            x: 2,
            y: 2,
            width: 140,
            height: 90,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_skips_zombie_roleless_commit_after_xdg_destroy_wire() {
    let mut h = ClientDndHarness::new_with_single_pixel(true);
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(900);
    let popup_id = WlSurfaceId(901);
    let spb_id = WlSurfaceId(902);

    let mut tl_state = make_client_surface_state(
        client_id,
        tl_id,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    tl_state.viewport_state = Some(ViewportState {
        src: None,
        dst: Some((400, 300).into()),
    });
    commit_and_sync(&mut h, tl_state);

    let mut popup_state = make_client_surface_state(
        client_id,
        popup_id,
        Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
            parent_surface_id: tl_id,
            positioner: xdg_shell::XdgPositioner {
                width: 120,
                height: 80,
                anchor_rect: Rectangle {
                    loc: (10, 10).into(),
                    size: (1, 1).into(),
                },
                anchor_edges: 0,
                gravity: 0,
                constraint_adjustment: 0,
                offset: (0, 0).into(),
                reactive: false,
                parent_size: None,
                parent_configure: None,
            },
            grab_serial: None,
            reposition_token: None,
        })),
    );
    popup_state.viewport_state = Some(ViewportState {
        src: None,
        dst: Some((120, 80).into()),
    });
    commit_and_sync(&mut h, popup_state);
    assert!(
        h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .contains_key(&popup_id)
    );

    // 1. Destroying the popup followed by a trailing roleless unmap commit with
    //    `viewport_state` must not create a zombie host `wl_surface` or `wp_viewport`.
    h.client
        .handle_request(RecvType::Object(Request::Popup(PopupRequest {
            surface: ClientSurface {
                client: client_id,
                surface: popup_id,
            },
            payload: PopupRequestPayload::Destroyed,
        })));
    h.sync();

    let surfaces_before_popup_trailing = h.host.surfaces.len();
    h.host.commit_state_reqs.clear();
    h.host.xdg_reqs.clear();
    let mut popup_trailing = make_client_surface_state(client_id, popup_id, None);
    popup_trailing.buffer = Some(BufferAssignment::Removed);
    popup_trailing.viewport_state = Some(ViewportState {
        src: None,
        dst: Some((120, 80).into()),
    });
    commit_and_sync(&mut h, popup_trailing);

    assert_eq!(
        h.host.surfaces.len(),
        surfaces_before_popup_trailing,
        "Trailing roleless unmap commit after popup destroy must not create a host wl_surface.",
    );
    assert!(
        h.host.commit_state_reqs.is_empty(),
        "Trailing roleless unmap commit after popup destroy must not create a host wp_viewport: {:?}",
        h.host.commit_state_reqs,
    );
    assert!(
        h.host.xdg_reqs.is_empty(),
        "Trailing roleless unmap commit after popup destroy must not emit attach/commit: {:?}",
        h.host.xdg_reqs,
    );
    assert!(
        !h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .contains_key(&popup_id)
    );

    // 2. Destroying the toplevel followed by a trailing roleless unmap commit
    //    with `viewport_state` likewise creates zero zombie host objects.
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: ToplevelRequestPayload::Destroyed,
        })));
    h.sync();

    let surfaces_before_tl_trailing = h.host.surfaces.len();
    h.host.commit_state_reqs.clear();
    h.host.xdg_reqs.clear();
    let mut tl_trailing = make_client_surface_state(client_id, tl_id, None);
    tl_trailing.buffer = Some(BufferAssignment::Removed);
    tl_trailing.viewport_state = Some(ViewportState {
        src: None,
        dst: Some((400, 300).into()),
    });
    commit_and_sync(&mut h, tl_trailing);

    assert_eq!(
        h.host.surfaces.len(),
        surfaces_before_tl_trailing,
        "Trailing roleless unmap commit after toplevel destroy must not create a host wl_surface.",
    );
    assert!(
        h.host.commit_state_reqs.is_empty(),
        "Trailing roleless unmap commit after toplevel destroy must not create a host wp_viewport: {:?}",
        h.host.commit_state_reqs,
    );
    assert!(
        h.host.xdg_reqs.is_empty(),
        "Trailing roleless unmap commit after toplevel destroy must not emit attach/commit: {:?}",
        h.host.xdg_reqs,
    );
    assert!(
        !h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .contains_key(&tl_id)
    );

    // 3. A roleless surface attaching a `SinglePixel` buffer must NOT be dropped.
    let mut spb_state = make_client_surface_state(client_id, spb_id, None);
    spb_state.buffer = Some(BufferAssignment::SinglePixel(SinglePixelBuffer {
        r: u32::MAX,
        g: 0,
        b: 0,
        a: u32::MAX,
    }));
    commit_and_sync(&mut h, spb_state);
    assert_eq!(h.host.surfaces.len(), surfaces_before_tl_trailing + 1);
    assert!(
        h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .contains_key(&spb_id)
    );
}

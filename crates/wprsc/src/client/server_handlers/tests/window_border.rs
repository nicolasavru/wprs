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

//! Mock-host Wayland wire tests for remote `xdg_toplevel` border overlays.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use wayland_protocols::xdg::shell::server::xdg_toplevel as server_xdg_toplevel;
use wayland_server::protocol::wl_shm;
use wprs_proto::serialization::Capabilities;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::DisconnectReason;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::geometry::Size;
use wprs_proto::serialization::wayland;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::Region;
use wprs_proto::serialization::wayland::SinglePixelBuffer;
use wprs_proto::serialization::wayland::SubSurfaceState;
use wprs_proto::serialization::wayland::SubsurfacePosition;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::Transform;
use wprs_proto::serialization::wayland::ViewportState;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell;
use wprs_proto::serialization::xdg_shell::ToplevelRequest;
use wprs_proto::serialization::xdg_shell::ToplevelRequestPayload;

use super::ClientDndHarness;
use super::HostBorderLifecycleEvent;
use super::HostCommitStateReq;
use super::HostXdgReq;
use super::make_client_surface_state;
use crate::client::ClientOptions;
use crate::client::host_color::BorderWidth;
use crate::client::host_color::HostColor;
use crate::client::host_color::Rgba8;
use crate::client::host_color::derive_host_color;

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

fn encode_xdg_states(states: &[server_xdg_toplevel::State]) -> Vec<u8> {
    let mut out = Vec::with_capacity(states.len() * 4);
    for &st in states {
        out.extend_from_slice(&u32::from(st).to_ne_bytes());
    }
    out
}

fn send_toplevel_configure(
    h: &mut ClientDndHarness,
    tl_proto: u32,
    serial: u32,
    w: i32,
    h_px: i32,
    states: &[server_xdg_toplevel::State],
) {
    h.host.xdg_toplevels[&tl_proto].configure(w, h_px, encode_xdg_states(states));
    h.host.xdg_surfaces[&tl_proto].configure(serial);
    h.sync();
}

fn make_toplevel_state(
    client_id: ClientId,
    sid: WlSurfaceId,
    geom: Option<Rectangle<i32>>,
    viewport_dst: Option<Size<i32>>,
    buffer: Option<BufferAssignment>,
) -> SurfaceState {
    let mut state = make_client_surface_state(
        client_id,
        sid,
        Some(wayland::Role::XdgToplevel(
            xdg_shell::XdgToplevelState::default(),
        )),
    );
    state.buffer = buffer;
    state.viewport_state = viewport_dst.map(|dst| ViewportState {
        src: None,
        dst: Some(dst),
    });
    if let Some(geom) = geom {
        state.xdg_surface_state = Some(xdg_shell::XdgSurfaceState {
            window_geometry: Some(geom),
            min_size: (0, 0).into(),
            max_size: (0, 0).into(),
        });
    }
    state
}

fn app_solid_buffer() -> BufferAssignment {
    BufferAssignment::SinglePixel(SinglePixelBuffer {
        r: 0,
        g: 0,
        b: 0,
        a: u32::MAX,
    })
}

fn prepare_shm_buffer(
    h: &mut ClientDndHarness,
    client_id: ClientId,
    sid: WlSurfaceId,
    width: i32,
    height: i32,
) -> BufferMetadata {
    let meta = BufferMetadata {
        width,
        height,
        stride: width * 4,
        format: BufferFormat::Argb8888,
    };
    let remote_buf = h
        .client
        .with_pool_for_test(move |pool| crate::client::RemoteBuffer::new(meta, pool).unwrap());
    h.client
        .remote_display
        .client(&client_id)
        .surfaces
        .get_mut(&sid)
        .unwrap()
        .buffer = Some(remote_buf);
    meta
}

fn border_strip_ids_for(h: &ClientDndHarness, parent_proto: u32) -> Vec<u32> {
    h.host
        .border_lifecycle
        .iter()
        .filter_map(|ev| match *ev {
            HostBorderLifecycleEvent::SubsurfaceCreate {
                surface_id,
                parent_id,
            } if parent_id == parent_proto => Some(surface_id),
            _ => None,
        })
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_window_border_disabled_by_default_creates_zero_objects() {
    let mut h = ClientDndHarness::new_with_border_options(true, true, ClientOptions::default());
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(10);

    commit_and_sync(
        &mut h,
        make_toplevel_state(client_id, tl_id, None, None, None),
    );
    let tl_proto = proto_id_of(&mut h, client_id, tl_id);
    send_toplevel_configure(&mut h, tl_proto, 1, 320, 240, &[]);

    commit_and_sync(
        &mut h,
        make_toplevel_state(
            client_id,
            tl_id,
            Some(Rectangle::new(0, 0, 320, 240)),
            Some(Size::from((320, 240))),
            Some(app_solid_buffer()),
        ),
    );
    h.fire_frame_callbacks();

    assert!(
        border_strip_ids_for(&h, tl_proto).is_empty(),
        "disabled border must create zero wl_subsurfaces"
    );
    assert_eq!(h.host.subsurface_stacks[&tl_proto], vec![tl_proto]);
    // Only the app's own single-pixel buffer should exist.
    assert_eq!(h.host.single_pixel_buffers_created.len(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_window_border_single_pixel_fast_path_csd_z_order_fullscreen_and_teardown() {
    let host_id = [0x42u8; 16];
    let expected_color = derive_host_color(host_id, [0u8; 16], "");
    let [er, eg, eb, ea] = expected_color.to_single_pixel_rgba32();
    let expected_spb = SinglePixelBuffer {
        r: er,
        g: eg,
        b: eb,
        a: ea,
    };

    let options = ClientOptions {
        border_color: HostColor::Auto,
        border_width: BorderWidth::new(3).unwrap(),
        ..ClientOptions::default()
    };
    let mut h = ClientDndHarness::new_with_border_options(true, true, options);
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            remote_host_id: host_id,
            ..Capabilities::default()
        })));
    h.sync();

    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(100);
    let popup_id = WlSurfaceId(101);
    let child_sub_id = WlSurfaceId(102);

    // 1. Unconfigured initial commit must not create border strips yet.
    commit_and_sync(
        &mut h,
        make_toplevel_state(
            client_id,
            tl_id,
            Some(Rectangle::new(16, 24, 320, 200)),
            None,
            None,
        ),
    );
    let tl_proto = proto_id_of(&mut h, client_id, tl_id);
    assert!(border_strip_ids_for(&h, tl_proto).is_empty());

    send_toplevel_configure(&mut h, tl_proto, 1, 320, 200, &[]);

    // 2. First mapped commit creates 4 sync click-through border strips aligned
    //    to CSD `window_geometry = (16, 24, 320, 200)` using 1 single-pixel
    //    `wl_buffer` + 4 `wp_viewport`s and 0 extra `wl_shm` pools.
    let shm_pools_before = h.host.shm_pools_created;
    let shm_bufs_before = h.host.shm_buffers_created;
    h.host.regions_created = 0;
    h.host.regions_destroyed = 0;
    h.host.commit_state_reqs.clear();
    h.host.committed_buffers.clear();
    h.host.single_pixel_buffers_created.clear();

    let mapped_state = make_toplevel_state(
        client_id,
        tl_id,
        Some(Rectangle::new(16, 24, 320, 200)),
        Some(Size::from((352, 248))),
        Some(app_solid_buffer()),
    );
    commit_and_sync(&mut h, mapped_state.clone());
    h.fire_frame_callbacks();

    assert_eq!(h.host.shm_pools_created, shm_pools_before);
    assert_eq!(h.host.shm_buffers_created, shm_bufs_before);
    assert_eq!(h.host.regions_created, 1);
    assert_eq!(h.host.regions_destroyed, 1);

    let strips = border_strip_ids_for(&h, tl_proto);
    assert_eq!(strips.len(), 4);
    for &sid in &strips {
        assert!(
            h.host
                .border_lifecycle
                .contains(&HostBorderLifecycleEvent::SubsurfaceSetSync(sid)),
            "border strip {sid} must be synchronized"
        );
        assert!(
            h.host
                .commit_state_reqs
                .contains(&HostCommitStateReq::SetInputRegion {
                    surface_id: sid,
                    region: Some(Region::new()),
                }),
            "border strip {sid} must set an empty click-through input region"
        );
    }

    let expected_rects = [
        (16, 24, 320, 3),
        (16, 221, 320, 3),
        (16, 27, 3, 194),
        (333, 27, 3, 194),
    ];
    for (&sid, &(x, y, w, h_px)) in strips.iter().zip(&expected_rects) {
        assert_eq!(h.host.subsurface_positions.get(&sid), Some(&(x, y)));
        assert!(
            h.host
                .commit_state_reqs
                .contains(&HostCommitStateReq::ViewportSetDestination {
                    surface_id: sid,
                    width: w,
                    height: h_px,
                }),
            "border strip {sid} missing viewport dst ({w}x{h_px})"
        );
        assert!(
            h.host
                .committed_buffers
                .contains(&(sid, Some(expected_spb))),
            "border strip {sid} missing derived host single-pixel color"
        );
    }
    // 1 app single-pixel buffer + 1 shared border single-pixel buffer.
    assert_eq!(h.host.single_pixel_buffers_created.len(), 2);
    assert_eq!(
        h.host.subsurface_stacks[&tl_proto],
        vec![tl_proto, strips[0], strips[1], strips[2], strips[3]]
    );

    // 3. Steady-state unchanged commit must emit ZERO border requests.
    h.host.commit_state_reqs.clear();
    h.host.xdg_reqs.clear();
    h.host.committed_buffers.clear();
    commit_and_sync(&mut h, mapped_state.clone());
    h.fire_frame_callbacks();
    for &sid in &strips {
        assert!(
            !h.host.xdg_reqs.iter().any(|req| matches!(
                req,
                HostXdgReq::SurfaceAttach { surface_id, .. }
                    | HostXdgReq::SurfaceCommit { surface_id }
                    | HostXdgReq::SubsurfacePlaceAbove { surface_id, .. }
                    | HostXdgReq::SubsurfacePlaceBelow { surface_id, .. }
                    if *surface_id == sid
            )),
            "steady-state commit must emit zero requests for border strip {sid}: {:?}",
            h.host.xdg_reqs
        );
        assert!(
            !h.host.commit_state_reqs.iter().any(|req| matches!(
                req,
                HostCommitStateReq::ViewportSetDestination { surface_id, .. }
                    | HostCommitStateReq::SubsurfaceSetPosition { surface_id, .. }
                    if *surface_id == sid
            )),
            "steady-state commit must emit zero viewport/pos requests for strip {sid}"
        );
    }

    // 4. Popups must NEVER receive border strips.
    let popup_role = wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
        parent_surface_id: tl_id,
        positioner: xdg_shell::XdgPositioner {
            width: 120,
            height: 80,
            anchor_rect: Rectangle::new(0, 0, 10, 10),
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
    });
    let mut popup_state = make_client_surface_state(client_id, popup_id, Some(popup_role));
    commit_and_sync(&mut h, popup_state.clone());
    let popup_proto = proto_id_of(&mut h, client_id, popup_id);
    h.host.xdg_popups[&popup_proto].configure(10, 10, 120, 80);
    h.host.xdg_surfaces[&popup_proto].configure(2);
    h.sync();
    popup_state.buffer = Some(app_solid_buffer());
    commit_and_sync(&mut h, popup_state);
    assert!(border_strip_ids_for(&h, popup_proto).is_empty());

    // 5. Adding and reordering a remote child subsurface above the toplevel
    //    must keep all 4 border strips stacked strictly ABOVE the remote child.
    let mut child_sub_state = make_client_surface_state(
        client_id,
        child_sub_id,
        Some(wayland::Role::SubSurface(SubSurfaceState {
            parent: tl_id,
            location: (20, 30).into(),
            sync: false,
        })),
    );
    child_sub_state.buffer = Some(app_solid_buffer());
    commit_and_sync(&mut h, child_sub_state);
    let child_proto = proto_id_of(&mut h, client_id, child_sub_id);
    assert_eq!(
        h.host.subsurface_stacks[&tl_proto],
        vec![
            tl_proto,
            child_proto,
            strips[0],
            strips[1],
            strips[2],
            strips[3],
        ],
        "child-initiated subsurface attach must keep border strips on top"
    );

    // Parent commit reordering remote children also preserves border on top.
    let mut parent_with_child = mapped_state;
    parent_with_child.z_ordered_children = vec![
        SubsurfacePosition {
            id: tl_id,
            position: (0, 0).into(),
        },
        SubsurfacePosition {
            id: child_sub_id,
            position: (20, 30).into(),
        },
    ];
    commit_and_sync(&mut h, parent_with_child.clone());
    h.fire_frame_callbacks();
    assert_eq!(
        h.host.subsurface_stacks[&tl_proto],
        vec![
            tl_proto,
            child_proto,
            strips[0],
            strips[1],
            strips[2],
            strips[3],
        ]
    );

    // 6. Maximized keeps borders visible; host FULLSCREEN hides them; normal restores them.
    h.host.xdg_reqs.clear();
    send_toplevel_configure(
        &mut h,
        tl_proto,
        3,
        1920,
        1080,
        &[server_xdg_toplevel::State::Maximized],
    );
    assert!(
        !h.host.xdg_reqs.iter().any(|req| matches!(
            req,
            HostXdgReq::SurfaceAttach {
                surface_id,
                has_buffer: false,
                ..
            } if strips.contains(surface_id)
        )),
        "maximized toplevel must keep border visible"
    );

    h.host.xdg_reqs.clear();
    send_toplevel_configure(
        &mut h,
        tl_proto,
        4,
        1920,
        1080,
        &[server_xdg_toplevel::State::Fullscreen],
    );
    for &sid in &strips {
        assert!(
            h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
                surface_id: sid,
                has_buffer: false,
                x: 0,
                y: 0,
            }),
            "fullscreen must detach buffer on border strip {sid}"
        );
    }

    h.host.xdg_reqs.clear();
    send_toplevel_configure(&mut h, tl_proto, 5, 320, 200, &[]);
    for &sid in &strips {
        assert!(
            h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
                surface_id: sid,
                has_buffer: true,
                x: 0,
                y: 0,
            }),
            "exiting fullscreen must re-attach buffer on border strip {sid}"
        );
    }

    // Client-requested SetFullscreen / UnsetFullscreen also hides & restores.
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: ToplevelRequestPayload::SetFullscreen(None),
        })));
    h.sync();
    for &sid in &strips {
        assert!(
            h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
                surface_id: sid,
                has_buffer: false,
                x: 0,
                y: 0,
            }),
            "SetFullscreen request must hide border strip {sid}"
        );
    }
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: ToplevelRequestPayload::UnsetFullscreen,
        })));
    h.sync();
    for &sid in &strips {
        assert!(
            h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
                surface_id: sid,
                has_buffer: true,
                x: 0,
                y: 0,
            }),
            "UnsetFullscreen request must restore border strip {sid}"
        );
    }

    // 7. Unmap (`BufferAssignment::Removed`) hides all 4 border strips; remap shows them.
    h.host.xdg_reqs.clear();
    let mut unmap = parent_with_child.clone();
    unmap.buffer = Some(BufferAssignment::Removed);
    commit_and_sync(&mut h, unmap);
    for &sid in &strips {
        assert!(
            h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
                surface_id: sid,
                has_buffer: false,
                x: 0,
                y: 0,
            }),
            "unmap must hide border strip {sid}"
        );
    }
    send_toplevel_configure(&mut h, tl_proto, 6, 320, 200, &[]);
    h.host.xdg_reqs.clear();
    commit_and_sync(&mut h, parent_with_child);
    h.fire_frame_callbacks();
    for &sid in &strips {
        assert!(
            h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
                surface_id: sid,
                has_buffer: true,
                x: 0,
                y: 0,
            }),
            "remap must restore border strip {sid}"
        );
    }

    // 8. Destruction ordering: every border viewport, subsurface, and surface
    //    destroys strictly before the border wl_buffer and strictly before
    //    parent xdg_toplevel / wl_surface.
    h.host.border_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();

    let pos_of = |target: HostBorderLifecycleEvent| {
        h.host
            .border_lifecycle
            .iter()
            .position(|ev| *ev == target)
            .unwrap_or_else(|| {
                panic!(
                    "missing lifecycle event {target:?} in {:?}",
                    h.host.border_lifecycle
                )
            })
    };
    let popup_surf_destroy = pos_of(HostBorderLifecycleEvent::SurfaceDestroy(popup_proto));
    let parent_tl_destroy = pos_of(HostBorderLifecycleEvent::ToplevelDestroy(tl_proto));
    let parent_surf_destroy = pos_of(HostBorderLifecycleEvent::SurfaceDestroy(tl_proto));
    // Child popup destroys LIFO before the parent toplevel (and emits its own
    // `SinglePixelBufferDestroy`); the parent border's `SinglePixelBufferDestroy`
    // is the last one, strictly after all four border strip surfaces destroy.
    assert!(popup_surf_destroy < parent_tl_destroy);
    let spb_destroy = h
        .host
        .border_lifecycle
        .iter()
        .rposition(|ev| *ev == HostBorderLifecycleEvent::SinglePixelBufferDestroy)
        .expect("missing border SinglePixelBufferDestroy");
    for &sid in &strips {
        let vp_d = pos_of(HostBorderLifecycleEvent::ViewportDestroy(sid));
        let sub_d = pos_of(HostBorderLifecycleEvent::SubsurfaceDestroy(sid));
        let surf_d = pos_of(HostBorderLifecycleEvent::SurfaceDestroy(sid));
        assert!(vp_d < sub_d && sub_d < surf_d);
        assert!(surf_d < spb_destroy);
        assert!(surf_d < parent_tl_destroy);
        assert!(surf_d < parent_surf_destroy);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_window_border_shm_viewporter_and_pure_shm_fallbacks() {
    // A. Host has `wp_viewporter` but lacks `wp_single_pixel_buffer_manager_v1`:
    //    uses a single 1x1 `Argb8888` SHM buffer (premultiplied BGRA8) + viewporter.
    let translucent = Rgba8::new(0x80, 0x40, 0xff, 0x80);
    let mut h_vp = ClientDndHarness::new_with_border_options(
        false,
        true,
        ClientOptions {
            border_color: HostColor::Fixed(translucent),
            border_width: BorderWidth::new(2).unwrap(),
            ..ClientOptions::default()
        },
    );
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(200);
    commit_and_sync(
        &mut h_vp,
        make_toplevel_state(client_id, tl_id, None, None, None),
    );
    let tl_proto = proto_id_of(&mut h_vp, client_id, tl_id);
    send_toplevel_configure(&mut h_vp, tl_proto, 1, 200, 100, &[]);

    let meta = prepare_shm_buffer(&mut h_vp, client_id, tl_id, 400, 200);
    h_vp.host.committed_shm_buffers.clear();
    let mut state = make_toplevel_state(
        client_id,
        tl_id,
        None,
        None,
        Some(BufferAssignment::New(meta)),
    );
    // Fallback to logical size with buffer_scale=2 and _90 transform -> 100x200!
    state.buffer_scale = 2;
    state.buffer_transform = Some(Transform::_90);
    commit_and_sync(&mut h_vp, state);
    h_vp.fire_frame_callbacks();

    let strips_vp = border_strip_ids_for(&h_vp, tl_proto);
    assert_eq!(strips_vp.len(), 4);
    let expected_bgra = translucent.to_premultiplied_bgra8();
    let expected_vp_rects = [
        (0, 0, 100, 2),
        (0, 198, 100, 2),
        (0, 2, 2, 196),
        (98, 2, 2, 196),
    ];
    for (&sid, &(x, y, w, h_px)) in strips_vp.iter().zip(&expected_vp_rects) {
        assert_eq!(h_vp.host.subsurface_positions.get(&sid), Some(&(x, y)));
        assert!(h_vp.host.commit_state_reqs.contains(
            &HostCommitStateReq::ViewportSetDestination {
                surface_id: sid,
                width: w,
                height: h_px,
            }
        ));
        let shm_commit = h_vp
            .host
            .committed_shm_buffers
            .iter()
            .find(|b| b.surface_id == sid)
            .expect("strip must commit 1x1 SHM buffer");
        assert_eq!(shm_commit.width, 1);
        assert_eq!(shm_commit.height, 1);
        assert_eq!(shm_commit.format, wl_shm::Format::Argb8888);
        assert_eq!(shm_commit.first_pixel_bgra, expected_bgra);
    }

    // B. Host lacks BOTH `wp_single_pixel_buffer_manager_v1` AND `wp_viewporter`:
    //    uses strip-sized `Argb8888` SHM buffers and resizes them on geometry change.
    let solid = Rgba8::rgb(0x20, 0x90, 0xe0);
    let mut h_shm = ClientDndHarness::new_with_border_options(
        false,
        false,
        ClientOptions {
            border_color: HostColor::Fixed(solid),
            border_width: BorderWidth::new(2).unwrap(),
            ..ClientOptions::default()
        },
    );
    commit_and_sync(
        &mut h_shm,
        make_toplevel_state(client_id, tl_id, None, None, None),
    );
    let tl_proto_shm = proto_id_of(&mut h_shm, client_id, tl_id);
    send_toplevel_configure(&mut h_shm, tl_proto_shm, 1, 200, 100, &[]);

    let meta200 = prepare_shm_buffer(&mut h_shm, client_id, tl_id, 200, 100);
    h_shm.host.committed_shm_buffers.clear();
    commit_and_sync(
        &mut h_shm,
        make_toplevel_state(
            client_id,
            tl_id,
            None,
            None,
            Some(BufferAssignment::New(meta200)),
        ),
    );
    h_shm.fire_frame_callbacks();

    let strips_shm = border_strip_ids_for(&h_shm, tl_proto_shm);
    assert_eq!(strips_shm.len(), 4);
    assert!(
        !h_shm
            .host
            .border_lifecycle
            .iter()
            .any(|ev| matches!(ev, HostBorderLifecycleEvent::ViewportCreate(_))),
        "pure-SHM fallback must create zero wp_viewports"
    );
    let expected_dims_1 = [(200, 2), (200, 2), (2, 96), (2, 96)];
    for (&sid, &(w, h_px)) in strips_shm.iter().zip(&expected_dims_1) {
        let shm_commit = h_shm
            .host
            .committed_shm_buffers
            .iter()
            .rev()
            .find(|b| b.surface_id == sid)
            .expect("strip must commit pure-SHM buffer");
        assert_eq!((shm_commit.width, shm_commit.height), (w, h_px));
        assert_eq!(shm_commit.format, wl_shm::Format::Argb8888);
        assert_eq!(shm_commit.first_pixel_bgra, solid.to_premultiplied_bgra8());
    }

    // Resize to 300x150 -> strips grow cleanly to match.
    let meta300 = prepare_shm_buffer(&mut h_shm, client_id, tl_id, 300, 150);
    h_shm.host.committed_shm_buffers.clear();
    commit_and_sync(
        &mut h_shm,
        make_toplevel_state(
            client_id,
            tl_id,
            None,
            None,
            Some(BufferAssignment::New(meta300)),
        ),
    );
    h_shm.fire_frame_callbacks();

    let expected_dims_2 = [(300, 2), (300, 2), (2, 146), (2, 146)];
    for (&sid, &(w, h_px)) in strips_shm.iter().zip(&expected_dims_2) {
        let shm_commit = h_shm
            .host
            .committed_shm_buffers
            .iter()
            .rev()
            .find(|b| b.surface_id == sid)
            .expect("resized strip must commit new pure-SHM buffer");
        assert_eq!((shm_commit.width, shm_commit.height), (w, h_px));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_window_border_capabilities_refresh_and_reconnect_preserve() {
    let prefix = "[initial-host] ";
    let initial_color = derive_host_color([0u8; 16], [0u8; 16], prefix);
    // Pick a remote_host_id guaranteed to hash to a different palette entry.
    let mut remote_host_id = [0u8; 16];
    let mut updated_color = initial_color;
    for byte in 1u8..=255 {
        let candidate = [byte; 16];
        let c = derive_host_color(candidate, [0u8; 16], prefix);
        if c != initial_color {
            remote_host_id = candidate;
            updated_color = c;
            break;
        }
    }
    assert_ne!(updated_color, initial_color);

    let mut h = ClientDndHarness::new_with_border_options(
        true,
        true,
        ClientOptions {
            title_prefix: prefix.to_owned(),
            border_color: HostColor::Auto,
            border_width: BorderWidth::new(2).unwrap(),
            ..ClientOptions::default()
        },
    );
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(300);

    // Map before Capabilities arrives -> uses fallback color derived from title_prefix.
    commit_and_sync(
        &mut h,
        make_toplevel_state(
            client_id,
            tl_id,
            Some(Rectangle::new(0, 0, 240, 160)),
            None,
            None,
        ),
    );
    let tl_proto = proto_id_of(&mut h, client_id, tl_id);
    send_toplevel_configure(&mut h, tl_proto, 1, 240, 160, &[]);
    commit_and_sync(
        &mut h,
        make_toplevel_state(
            client_id,
            tl_id,
            Some(Rectangle::new(0, 0, 240, 160)),
            Some(Size::from((240, 160))),
            Some(app_solid_buffer()),
        ),
    );
    h.fire_frame_callbacks();

    let strips = border_strip_ids_for(&h, tl_proto);
    assert_eq!(strips.len(), 4);
    let [ir, ig, ib, ia] = initial_color.to_single_pixel_rgba32();
    let initial_spb = SinglePixelBuffer {
        r: ir,
        g: ig,
        b: ib,
        a: ia,
    };
    assert!(
        h.host
            .committed_buffers
            .contains(&(strips[0], Some(initial_spb)))
    );

    // Capabilities arrives with remote_host_id -> refreshes mapped border and
    // commits parent surface so sync strips update immediately.
    h.host.committed_buffers.clear();
    h.host.xdg_reqs.clear();
    let server_instance_id = [0x99u8; 16];
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            server_instance_id,
            remote_host_id,
            ..Capabilities::default()
        })));
    h.sync();

    let [ur, ug, ub, ua] = updated_color.to_single_pixel_rgba32();
    let updated_spb = SinglePixelBuffer {
        r: ur,
        g: ug,
        b: ub,
        a: ua,
    };
    for &sid in &strips {
        assert!(
            h.host.committed_buffers.contains(&(sid, Some(updated_spb))),
            "Capabilities update must refresh border strip {sid} to host color"
        );
    }
    assert!(
        h.host.xdg_reqs.contains(&HostXdgReq::SurfaceCommit {
            surface_id: tl_proto
        }),
        "Capabilities color refresh must commit parent toplevel"
    );

    // In-place reconnect preservation keeps border strips intact and tracks new geometry.
    let _ = h
        .client
        .reset_for_disconnect_with_auto_reconnect(DisconnectReason::PeerClosed, true);
    h.sync();
    assert_eq!(h.client.preserved_surface_count(), 1);
    assert_eq!(
        h.host.subsurface_stacks[&tl_proto],
        vec![tl_proto, strips[0], strips[1], strips[2], strips[3]]
    );

    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            server_instance_id,
            remote_host_id,
            ..Capabilities::default()
        })));
    commit_and_sync(
        &mut h,
        make_toplevel_state(
            client_id,
            tl_id,
            Some(Rectangle::new(8, 12, 400, 300)),
            Some(Size::from((416, 324))),
            Some(app_solid_buffer()),
        ),
    );
    h.client
        .handle_request(RecvType::Object(Request::InitialSyncComplete));
    h.sync();

    // Same 4 strip objects, now aligned to (8, 12, 400, 300).
    assert_eq!(border_strip_ids_for(&h, tl_proto), strips);
    assert_eq!(h.host.subsurface_positions.get(&strips[0]), Some(&(8, 12)));
    assert_eq!(h.host.subsurface_positions.get(&strips[1]), Some(&(8, 310)));
    assert_eq!(h.host.subsurface_positions.get(&strips[2]), Some(&(8, 14)));
    assert_eq!(
        h.host.subsurface_positions.get(&strips[3]),
        Some(&(406, 14))
    );
}

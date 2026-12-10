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

//! XDG shell, subsurface z-order, buffer delta, and cursor protocol tests.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use speshka::filtering;
use wayland_server::Resource;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::CompressionMode;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::framing::CompressedTileStream;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::CursorImage;
use wprs_proto::serialization::wayland::CursorImageStatus;
use wprs_proto::serialization::wayland::CursorShape;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell;
use wprs_proto::serialization::xdg_shell::ToplevelRequest;
use wprs_proto::serialization::xdg_shell::ToplevelRequestPayload;

use super::ClientDndHarness;
use super::HostXdgReq;
use super::make_client_surface_state;
use crate::client::HostBackgroundEffectManager;
use crate::client::WprsClientState;

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_popup_grab_ordering_skip_without_serial_and_done_wire() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let parent_id = WlSurfaceId(100);
    let popup_grab_id = WlSurfaceId(101);
    let popup_nograb_id = WlSurfaceId(102);

    // Create parent toplevel first.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: parent_id,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                parent_id,
                Some(wayland::Role::XdgToplevel(Default::default())),
            )),
        })));
    h.sync();
    h.host.xdg_reqs.clear();
    h.drain_events();

    let positioner = xdg_shell::XdgPositioner {
        width: 120,
        height: 80,
        anchor_rect: wprs_proto::serialization::geometry::Rectangle::new(10, 10, 1, 1),
        anchor_edges: 5, // TopLeft
        gravity: 8,      // BottomRight
        constraint_adjustment: 0,
        offset: (0, 0).into(),
        reactive: false,
        parent_size: None,
        parent_configure: None,
    };

    // 1. Popup with `grab_serial: Some(4242)` must issue `xdg_popup.grab`
    //    BEFORE its initial `wl_surface.commit()`.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: popup_grab_id,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                popup_grab_id,
                Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
                    parent_surface_id: parent_id,
                    positioner,
                    grab_serial: Some(4242),
                    reposition_token: None,
                })),
            )),
        })));
    h.sync();

    let grab_proto_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&popup_grab_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![
            HostXdgReq::PopupGrab {
                surface_id: grab_proto_id,
                serial: 4242,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: grab_proto_id,
            },
        ]
    );

    // Host rejects or dismisses the grab -> `wprsc` emits `PopupEvent::Done`.
    h.host.xdg_popups[&grab_proto_id].popup_done();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Popup(xdg_shell::PopupEvent::Done(popup_grab_id))]
    );

    // 2. Popup with `grab_serial: None` commits without calling `grab`.
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: popup_nograb_id,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                popup_nograb_id,
                Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
                    parent_surface_id: parent_id,
                    positioner,
                    grab_serial: None,
                    reposition_token: None,
                })),
            )),
        })));
    h.sync();

    let nograb_proto_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&popup_nograb_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![HostXdgReq::SurfaceCommit {
            surface_id: nograb_proto_id,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_subsurface_z_order_above_below_parent_and_nested_wire() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let p = WlSurfaceId(200);
    let c1 = WlSurfaceId(201);
    let c2 = WlSurfaceId(202);
    let c3 = WlSurfaceId(203);
    let gc = WlSurfaceId(204);
    let sp = |id, x, y| wayland::SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    let proto_id_of = |h: &mut ClientDndHarness, sid: WlSurfaceId| {
        h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .get(&sid)
            .unwrap()
            .wl_surface()
            .id()
            .protocol_id()
    };

    // 1. Initial commit places `c2` and `c1` below `p` and `c3` above `p`:
    //    bottom-to-top `[c2, c1, p, c3]`.
    let mut p_state = make_client_surface_state(
        client_id,
        p,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    p_state.z_ordered_children = vec![sp(c2, 30, 40), sp(c1, 10, 20), sp(p, 0, 0), sp(c3, 50, 60)];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: p,
            },
            payload: SurfaceRequestPayload::Commit(p_state),
        })));
    h.sync();

    let p_proto = proto_id_of(&mut h, p);
    let c1_proto = proto_id_of(&mut h, c1);
    let c2_proto = proto_id_of(&mut h, c2);
    let c3_proto = proto_id_of(&mut h, c3);
    assert_eq!(
        h.host.subsurface_stacks[&p_proto],
        vec![c2_proto, c1_proto, p_proto, c3_proto]
    );
    assert!(h.host.xdg_reqs.contains(&HostXdgReq::SubsurfacePlaceBelow {
        surface_id: c1_proto,
        sibling_id: p_proto,
    }));
    assert!(h.host.xdg_reqs.contains(&HostXdgReq::SubsurfacePlaceBelow {
        surface_id: c2_proto,
        sibling_id: c1_proto,
    }));
    assert_eq!(h.host.subsurface_positions[&c1_proto], (10, 20));
    assert_eq!(h.host.subsurface_positions[&c2_proto], (30, 40));
    assert_eq!(h.host.subsurface_positions[&c3_proto], (50, 60));

    // 2. Nested grandchild `gc` below `c1` updates `c1`'s stack without
    //    altering `p`'s direct stack.
    h.host.xdg_reqs.clear();
    let mut c1_state = make_client_surface_state(
        client_id,
        c1,
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: p,
            location: (10, 20).into(),
            sync: true,
        })),
    );
    c1_state.z_ordered_children = vec![sp(gc, 7, 8), sp(c1, 0, 0)];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: c1,
            },
            payload: SurfaceRequestPayload::Commit(c1_state),
        })));
    h.sync();

    let gc_proto = proto_id_of(&mut h, gc);
    assert_eq!(
        h.host.subsurface_stacks[&c1_proto],
        vec![gc_proto, c1_proto]
    );
    assert_eq!(
        h.host.subsurface_stacks[&p_proto],
        vec![c2_proto, c1_proto, p_proto, c3_proto]
    );

    // 3. Reorder `p`'s children across `p` to `[c3, p, c2, c1]`.
    h.host.xdg_reqs.clear();
    let mut p_state2 = make_client_surface_state(
        client_id,
        p,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    p_state2.z_ordered_children = vec![sp(c3, 50, 60), sp(p, 0, 0), sp(c2, 30, 40), sp(c1, 10, 20)];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: p,
            },
            payload: SurfaceRequestPayload::Commit(p_state2.clone()),
        })));
    h.sync();
    assert_eq!(
        h.host.subsurface_stacks[&p_proto],
        vec![c3_proto, p_proto, c2_proto, c1_proto]
    );

    // 4. Re-committing unchanged order sends zero place_above/place_below requests.
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: p,
            },
            payload: SurfaceRequestPayload::Commit(p_state2),
        })));
    h.sync();
    assert!(!h.host.xdg_reqs.iter().any(|r| matches!(
        r,
        HostXdgReq::SubsurfacePlaceAbove { .. } | HostXdgReq::SubsurfacePlaceBelow { .. }
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_show_window_menu_wire() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(300);

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                tl_id,
                Some(wayland::Role::XdgToplevel(Default::default())),
            )),
        })));
    h.sync();
    h.host.xdg_reqs.clear();

    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: ToplevelRequestPayload::ShowWindowMenu {
                serial: 777,
                location: (120, 45).into(),
            },
        })));
    h.sync();

    let tl_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&tl_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![HostXdgReq::ToplevelShowWindowMenu {
            surface_id: tl_proto,
            serial: 777,
            x: 120,
            y: 45,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_buffer_delta_v5_offset_and_v4_attach_wire() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::sharding_compression::ShardingCompressor;
    use wprs_proto::serialization::geometry::Point;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;

    let send_full_buffer = |h: &mut ClientDndHarness,
                            client_id: ClientId,
                            surface_id: WlSurfaceId,
                            fill: u8,
                            delta: Option<Point<i32>>| {
        let meta = BufferMetadata {
            width: 4,
            height: 4,
            stride: 16,
            format: BufferFormat::Argb8888,
        };
        let pixels = [fill; 64];
        let ptr = pixels.as_ptr();
        // SAFETY: `pixels` stays alive for the duration of `filter_and_compress_full_streaming`.
        let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
        let mut compressor = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
        let mut streams = Vec::new();
        filtering::filter_and_compress_full_streaming(
            bp,
            client_id.0,
            surface_id.0,
            meta,
            CompressionMode::Lossless,
            None,
            None,
            &mut compressor,
            |stream| streams.push(stream),
        );
        for stream in streams {
            let (tx, rx) = crossbeam_channel::unbounded();
            for tile in stream.tiles {
                tx.send(Ok(tile)).unwrap();
            }
            drop(tx);
            h.client
                .handle_request(RecvType::RawBuffer(CompressedTileStream {
                    header: stream.header,
                    tiles: rx,
                }));
            h.client.drain_pending_decode();
        }
        let mut st = make_client_surface_state(client_id, surface_id, None);
        st.buffer = Some(BufferAssignment::New(meta));
        st.buffer_delta = delta;
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: surface_id,
                },
                payload: SurfaceRequestPayload::Commit(st),
            })));
        h.sync();
    };

    // 1. Host with `wl_compositor` v5 uses `attach(buf, 0, 0)` + `wl_surface.offset(dx, dy)`
    //    and does not replay the delta on subsequent delta-less commits.
    let (mut h5, _) = ClientDndHarness::new_with_compositor_version(5);
    let client_id = ClientId(1);
    let sid = WlSurfaceId(400);
    send_full_buffer(&mut h5, client_id, sid, 0x11, Some((-12, 7).into()));
    let proto_v5 = h5
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v5,
                has_buffer: true,
                x: 0,
                y: 0,
            },
            HostXdgReq::SurfaceOffset {
                surface_id: proto_v5,
                x: -12,
                y: 7,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );

    // Delta-less next commit emits no `SurfaceOffset`.
    h5.fire_frame_callbacks();
    h5.host.xdg_reqs.clear();
    send_full_buffer(&mut h5, client_id, sid, 0x22, None);
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v5,
                has_buffer: true,
                x: 0,
                y: 0,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );

    // Commits arriving while throttled accumulate relative deltas and apply
    // them once on the next frame callback commit.
    h5.host.xdg_reqs.clear();
    for delta in [(-3, 2), (-5, 4)] {
        let mut throttled = make_client_surface_state(client_id, sid, None);
        throttled.buffer_delta = Some(delta.into());
        h5.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(throttled),
            })));
    }
    h5.sync();
    assert!(h5.host.xdg_reqs.is_empty());

    h5.fire_frame_callbacks();
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceOffset {
                surface_id: proto_v5,
                x: -8,
                y: 6,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );

    // Bufferless offset-only commit on v5 still emits `wl_surface.offset`.
    h5.host.xdg_reqs.clear();
    let mut offset_only = make_client_surface_state(client_id, sid, None);
    offset_only.buffer_delta = Some((5, -2).into());
    h5.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(offset_only),
        })));
    h5.sync();
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceOffset {
                surface_id: proto_v5,
                x: 5,
                y: -2,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );

    // 2. Host with `wl_compositor` v4 passes `(dx, dy)` via `wl_surface.attach`
    //    and never sends `wl_surface.offset`.
    let (mut h4, _) = ClientDndHarness::new_with_compositor_version(4);
    send_full_buffer(&mut h4, client_id, sid, 0x33, Some((-8, 3).into()));
    let proto_v4 = h4
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h4.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v4,
                has_buffer: true,
                x: -8,
                y: 3,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v4,
            },
        ]
    );

    h4.fire_frame_callbacks();
    h4.host.xdg_reqs.clear();
    send_full_buffer(&mut h4, client_id, sid, 0x44, None);
    assert_eq!(
        h4.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v4,
                has_buffer: true,
                x: 0,
                y: 0,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v4,
            },
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_set_fullscreen_output_and_unset_wire() {
    let (mut h, outputs_by_name) = ClientDndHarness::new_with_compositor_version(5);
    let out1_id = outputs_by_name["OUT-1"];
    let out2_id = outputs_by_name["OUT-2"];
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(500);

    // 1. Pre-commit fullscreen on OUT-2 resolves to host output tag 2 in `set_role`.
    let init_tl = xdg_shell::XdgToplevelState {
        fullscreen: Some(xdg_shell::FullscreenState::Set(Some(out2_id))),
        ..Default::default()
    };
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                tl_id,
                Some(wayland::Role::XdgToplevel(init_tl)),
            )),
        })));
    h.sync();

    let tl_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&tl_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: Some(2),
            },
            HostXdgReq::SurfaceCommit {
                surface_id: tl_proto,
            },
        ]
    );

    // 2. Post-commit `SetFullscreen(Some(out1_id))`, `SetFullscreen(None)`,
    //    unknown output fallback, and `UnsetFullscreen`.
    h.host.xdg_reqs.clear();
    for payload in [
        ToplevelRequestPayload::SetFullscreen(Some(out1_id)),
        ToplevelRequestPayload::SetFullscreen(None),
        ToplevelRequestPayload::SetFullscreen(Some(999_999)),
        ToplevelRequestPayload::UnsetFullscreen,
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: tl_id,
                },
                payload,
            })));
    }
    h.sync();
    assert_eq!(
        h.host.xdg_reqs,
        vec![
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: Some(1),
            },
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: None,
            },
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: None,
            },
            HostXdgReq::ToplevelUnsetFullscreen {
                surface_id: tl_proto,
            },
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_stale_cursor_surface_cannot_revert_preempting_named_cursor() {
    let mut h = ClientDndHarness::new();
    let _surf = h.create_remote_surface(1, 10);

    let named_cursor = CursorImage {
        serial: None,
        seq: 2,
        status: CursorImageStatus::Named(CursorShape::Default),
    };
    let stale_surface_cursor = CursorImage {
        serial: None,
        seq: 1,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(10),
            },
            hotspot: (3, 4).into(),
        },
    };
    let newer_surface_cursor = CursorImage {
        serial: None,
        seq: 3,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(10),
            },
            hotspot: (5, 6).into(),
        },
    };

    // Preempting High-priority Named cursor (seq 2) arrives before an
    // older Normal-lane Surface cursor (seq 1).
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(named_cursor)));
    assert_eq!(h.client.input.current_cursor_image, Some(named_cursor));

    h.client
        .handle_request(RecvType::Object(Request::CursorImage(stale_surface_cursor)));
    assert_eq!(
        h.client.input.current_cursor_image,
        Some(named_cursor),
        "stale Normal-lane CursorImage(Surface) must not revert newer High-priority cursor"
    );

    // Newer Surface cursor (seq 3) applies normally.
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(newer_surface_cursor)));
    assert_eq!(
        h.client.input.current_cursor_image,
        Some(newer_surface_cursor)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_cursor_shape_v1_and_v2_set_shape_reenter_and_destroy() {
    use wayland_server::protocol::wl_seat as server_seat;

    for host_version in [1u32, 2u32] {
        let mut h = ClientDndHarness::new_with_cursor_shape(Some(host_version));
        assert_eq!(h.host.cursor_shape_device_created, 1);
        assert_eq!(h.host.cursor_shape_device_destroyed, 0);

        // Create a remote surface and enter the host pointer on it.
        let _surf = h.create_remote_surface(1, 50);
        h.sync();
        let host_surf = h.host.surfaces.last().unwrap().clone();
        let host_ptr = h.host.pointer.clone().unwrap();

        // Cursor arriving before any pointer enter is cached without sending a
        // bogus serial = 0 request, then applied automatically on Enter.
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: None,
                seq: 1,
                status: CursorImageStatus::Named(CursorShape::Text),
            })));
        h.sync();
        assert!(h.host.cursor_shape_set_shapes.is_empty());

        host_ptr.enter(101, &host_surf, 5.0, 5.0);
        host_ptr.frame();
        h.sync();
        assert_eq!(
            h.host.cursor_shape_set_shapes,
            vec![(101, CursorShape::Text)]
        );
        assert!(h.host.cursor_set_has_surface.is_empty());

        // Multiple shapes within the same Enter reuse serial 101 without
        // `.take()`, and v2-only shapes map to v1 fallbacks on a v1 host.
        for (seq, shape) in [
            (2, CursorShape::Pointer),
            (3, CursorShape::DndAsk),
            (4, CursorShape::AllResize),
        ] {
            h.client
                .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                    serial: Some(101),
                    seq,
                    status: CursorImageStatus::Named(shape),
                })));
        }
        h.sync();
        let expected_dnd_ask = if host_version >= 2 {
            CursorShape::DndAsk
        } else {
            CursorShape::Copy
        };
        let expected_all_resize = if host_version >= 2 {
            CursorShape::AllResize
        } else {
            CursorShape::Move
        };
        assert_eq!(
            h.host.cursor_shape_set_shapes,
            vec![
                (101, CursorShape::Text),
                (101, CursorShape::Pointer),
                (101, expected_dnd_ask),
                (101, expected_all_resize),
            ]
        );

        // Transitions to custom Surface, Hidden, and back to Named(Wait).
        let _cursor_surf = h.create_remote_surface(1, 51);
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: Some(101),
                seq: 5,
                status: CursorImageStatus::Surface {
                    client_surface: ClientSurface {
                        client: ClientId(1),
                        surface: WlSurfaceId(51),
                    },
                    hotspot: (3, 4).into(),
                },
            })));
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: Some(101),
                seq: 6,
                status: CursorImageStatus::Hidden,
            })));
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: Some(101),
                seq: 7,
                status: CursorImageStatus::Named(CursorShape::Wait),
            })));
        h.sync();
        assert_eq!(h.host.cursor_set_has_surface, vec![true, false]);
        assert_eq!(
            h.host.cursor_shape_set_shapes.last(),
            Some(&(101, CursorShape::Wait))
        );

        // Re-entering with a new enter serial re-applies cached Named(Wait)
        // using the new enter serial (202), not stale 101.
        host_ptr.leave(102, &host_surf);
        host_ptr.frame();
        host_ptr.enter(202, &host_surf, 6.0, 6.0);
        host_ptr.frame();
        h.sync();
        assert_eq!(
            h.host.cursor_shape_set_shapes.last(),
            Some(&(202, CursorShape::Wait))
        );

        // Removing pointer capability destroys wp_cursor_shape_device_v1 and
        // releases wl_pointer cleanly.
        h.host
            .seat
            .as_ref()
            .unwrap()
            .capabilities(server_seat::Capability::Keyboard);
        h.sync();
        assert_eq!(h.host.cursor_shape_device_destroyed, 1);
        assert_eq!(h.host.pointer_released, 1);
        assert_eq!(h.client.input.last_enter_serial, None);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_single_pixel_native_reuse_ordering_and_destroy_no_leaks() {
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::LeafPayload;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::framing::TileRect;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;
    use wprs_proto::serialization::wayland::SinglePixelBuffer;

    let mut h = ClientDndHarness::new_with_single_pixel(true);
    h.host.hold_committed_buffers = true;
    let client_id = ClientId(1);
    let sid = WlSurfaceId(600);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);
    let proto_id = host_surf.id().protocol_id();

    let meta = BufferMetadata {
        width: 4,
        height: 4,
        stride: 16,
        format: BufferFormat::Argb8888,
    };
    let color1 = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x4000_0000,
        b: 0x2000_0000,
        a: 0x8000_0000,
    };
    let color2 = SinglePixelBuffer {
        r: 0,
        g: u32::MAX,
        b: 0,
        a: u32::MAX,
    };

    // 1. Strict `DecodePipeline` ordering: while a `RawBuffer` decode is in
    //    flight, both `Commit(New)` AND `Commit(SinglePixel(color1))` stay
    //    queued in `pending_ordered_requests` so SPB never overtakes `wl_shm`.
    let (tx, rx) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 4,
                    h: 4,
                }],
            },
            tiles: rx,
        }));
    let mut shm_commit = make_client_surface_state(client_id, sid, None);
    shm_commit.buffer = Some(BufferAssignment::New(meta));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(shm_commit),
        })));
    let mut spb1_commit = make_client_surface_state(client_id, sid, None);
    spb1_commit.buffer = Some(BufferAssignment::SinglePixel(color1));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(spb1_commit.clone()),
        })));

    assert!(h.client.decode_pipeline.is_in_flight());
    assert_eq!(h.client.decode_pipeline.pending_ordered_len(), 2);
    h.sync();
    assert!(h.host.committed_buffers.is_empty());
    assert!(h.host.single_pixel_buffers_created.is_empty());

    // Finish `RawBuffer` decode -> `Commit(New)` commits first, then firing
    // the host frame callback commits the queued `SinglePixel(color1)`.
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0x11, 0x22, 0x33, 0xFF])),
    }))
    .unwrap();
    drop(tx);
    h.client.drain_pending_decode();
    h.sync();
    assert_eq!(h.host.committed_buffers, vec![(proto_id, None)]);
    assert_eq!(h.host.single_pixel_buffers_created, vec![color1]);

    h.fire_frame_callbacks();
    assert_eq!(
        h.host.committed_buffers,
        vec![(proto_id, None), (proto_id, Some(color1))]
    );
    assert_eq!(h.host.damage_buffers.last(), Some(&(proto_id, 0, 0, 1, 1)));
    assert_eq!(h.host.single_pixel_buffers_destroyed, 0);

    // 2. Re-committing the SAME `(r, g, b, a)` reuses the cached host `WlBuffer`
    //    without calling `create_u32_rgba_buffer` again.
    h.fire_frame_callbacks();
    h.host.damage_buffers.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(spb1_commit),
        })));
    h.sync();
    assert_eq!(
        h.host.single_pixel_buffers_created,
        vec![color1],
        "Identical SinglePixel color must reuse cached host WlBuffer"
    );
    assert_eq!(
        h.host.committed_buffers.last(),
        Some(&(proto_id, Some(color1)))
    );
    assert_eq!(h.host.damage_buffers, vec![(proto_id, 0, 0, 1, 1)]);
    assert_eq!(h.host.single_pixel_buffers_destroyed, 0);

    // 3. Replacing with `color2` allocates a new host `WlBuffer`; the host
    //    releases `color1` on swap and `wprsc` destroys `color1` cleanly.
    h.fire_frame_callbacks();
    let mut spb2_commit = make_client_surface_state(client_id, sid, None);
    spb2_commit.buffer = Some(BufferAssignment::SinglePixel(color2));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(spb2_commit),
        })));
    h.sync();
    assert_eq!(h.host.single_pixel_buffers_created, vec![color1, color2]);
    assert_eq!(
        h.host.committed_buffers.last(),
        Some(&(proto_id, Some(color2)))
    );
    assert_eq!(
        h.host.single_pixel_buffers_destroyed, 1,
        "Released previous single-pixel WlBuffer must be destroyed"
    );

    // 4. Destroying the surface while `color2` is still held by the host
    //    destroys `color2` cleanly after `wl_surface.destroy` (zero leaks).
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.single_pixel_buffers_destroyed, 2,
        "RemoteSurface::drop must destroy active native single-pixel WlBuffer"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_single_pixel_shm_fallback_when_host_lacks_global() {
    use wprs_proto::serialization::wayland::SinglePixelBuffer;

    let mut h = ClientDndHarness::new_with_single_pixel(false);
    let client_id = ClientId(1);
    let sid = WlSurfaceId(601);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);
    let proto_id = host_surf.id().protocol_id();

    let translucent = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x7FFF_FFFF,
        b: 0x4000_0000,
        a: 0x8000_0000,
    };
    let opaque = SinglePixelBuffer {
        r: u32::MAX,
        g: 0,
        b: 0,
        a: u32::MAX,
    };

    for color in [translucent, translucent, opaque] {
        let mut st = make_client_surface_state(client_id, sid, None);
        st.buffer = Some(BufferAssignment::SinglePixel(color));
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(st),
            })));
        h.sync();
        h.fire_frame_callbacks();
    }

    assert!(h.host.single_pixel_buffers_created.is_empty());
    assert_eq!(
        h.host.committed_buffers,
        vec![(proto_id, None), (proto_id, None), (proto_id, None)]
    );
    assert_eq!(
        h.host.damage_buffers,
        vec![
            (proto_id, 0, 0, 1, 1),
            (proto_id, 0, 0, 1, 1),
            (proto_id, 0, 0, 1, 1),
        ]
    );

    // `BufferAssignment::Removed` detaches the fallback buffer cleanly.
    h.host.xdg_reqs.clear();
    let mut removed = make_client_surface_state(client_id, sid, None);
    removed.buffer = Some(BufferAssignment::Removed);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(removed),
        })));
    h.sync();
    assert!(h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
        surface_id: proto_id,
        has_buffer: false,
        x: 0,
        y: 0,
    }));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_icon_sizes_apply_diff_skip_replace_clear_and_noop() {
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::ToplevelIcon;
    use wprs_proto::serialization::wayland::ToplevelIconBuffer;
    use wprs_proto::serialization::wayland::ToplevelIconUpdate;

    let (mut h, initial_sizes) =
        ClientDndHarness::new_with_toplevel_icon(Some(vec![24, 48, 24, 0]));
    assert_eq!(initial_sizes, Some(vec![24, 48]));

    let client_id = ClientId(1);
    let sid = WlSurfaceId(700);
    let icon1 = ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: vec![
            ToplevelIconBuffer {
                size: 4,
                scale: 1,
                format: BufferFormat::Argb8888,
                data: (0..64u8).collect(),
            },
            ToplevelIconBuffer {
                size: 8,
                scale: 2,
                format: BufferFormat::Xrgb8888,
                data: (0..=255u8).rev().collect(),
            },
        ],
    };

    // 1. Initial toplevel commit sets icon1 with exact name + pixel bytes.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(icon1.clone()),
                    ..Default::default()
                })),
            )),
        })));
    h.sync();

    let proto_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(h.host.toplevel_icon_created, 1);
    assert_eq!(h.host.toplevel_icon_destroyed, 0);
    assert_eq!(
        h.host.toplevel_icon_sets,
        vec![(proto_id, Some(icon1.clone()))]
    );

    // 2. Re-sending identical icon is diff-skipped.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(icon1),
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    assert_eq!(h.host.toplevel_icon_created, 1);
    assert_eq!(h.host.toplevel_icon_sets.len(), 1);

    // 3. Replacing with a name-only icon destroys icon1 before its wl_buffers.
    let icon2 = ToplevelIcon {
        name: Some("org.example.second".to_string()),
        buffers: Vec::new(),
    };
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(icon2.clone()),
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    assert_eq!(h.host.toplevel_icon_created, 2);
    assert_eq!(h.host.toplevel_icon_destroyed, 1);
    assert_eq!(h.host.toplevel_icon_buffer_destroyed_before_icon, 0);
    assert_eq!(
        h.host.toplevel_icon_sets.last(),
        Some(&(proto_id, Some(icon2)))
    );

    // 4. Clearing destroys icon2 and sends `set_icon(None)`.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Clear,
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    assert_eq!(h.host.toplevel_icon_destroyed, 2);
    assert_eq!(h.host.toplevel_icon_sets.last(), Some(&(proto_id, None)));

    // 5. Dropping `WprsClientState` destroys the icon manager cleanly.
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.toplevel_icon_manager_destroyed, 1);
    assert_eq!(host.toplevel_icon_buffer_destroyed_before_icon, 0);

    // 6. Host omitting `xdg_toplevel_icon_manager_v1` is a clean no-op.
    let (mut h_noop, noop_sizes) = ClientDndHarness::new_with_toplevel_icon(None);
    assert_eq!(noop_sizes, None);
    h_noop
        .client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: WlSurfaceId(701),
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                WlSurfaceId(701),
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(ToplevelIcon {
                        name: Some("org.example.noop".to_string()),
                        buffers: Vec::new(),
                    }),
                    ..Default::default()
                })),
            )),
        })));
    h_noop.sync();
    assert_eq!(h_noop.host.toplevel_icon_created, 0);
    assert!(h_noop.host.toplevel_icon_sets.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_activation_create_activate_lock_drop_and_missing_global_wire() {
    use wprs_proto::serialization::wayland::ActivationRequest;
    use wprs_proto::serialization::wayland::MAX_ACTIVATION_TOKEN_LEN;

    use super::MockActivationTokenCommit;

    let mut h = ClientDndHarness::new_with_xdg_activation(true);
    let client_id = ClientId(1);
    let sid_a = WlSurfaceId(800);
    let sid_b = WlSurfaceId(801);
    let host_a = h.create_remote_surface(client_id.0, sid_a.0);
    let host_b = h.create_remote_surface(client_id.0, sid_b.0);
    let proto_a = host_a.id().protocol_id();
    let proto_b = host_b.id().protocol_id();
    let cs_a = ClientSurface {
        client: client_id,
        surface: sid_a,
    };
    let cs_b = ClientSurface {
        client: client_id,
        surface: sid_b,
    };

    // 1. `CreateToken` forwards serial/surface/app_id -> host `done` ->
    //    destroys host token proxy and emits `Event::ActivationTokenDone`.
    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 1,
                serial: Some(4242),
                surface: Some(cs_a),
                app_id: Some("org.example.target".to_string()),
            },
        )));
    h.sync();

    assert_eq!(h.host.activation_tokens_created, 1);
    assert_eq!(h.host.activation_tokens_destroyed, 1);
    assert_eq!(
        h.host.activation_token_commits,
        vec![MockActivationTokenCommit {
            token: "host-tok-1".to_string(),
            serial: Some(4242),
            surface_id: Some(proto_a),
            app_id: Some("org.example.target".to_string()),
        }]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::ActivationTokenDone {
            request_id: 1,
            token: Some("host-tok-1".to_string()),
        }]
    );

    // 2. `Activate` forwards valid token to host surface and ignores invalid tokens.
    for req in [
        ActivationRequest::Activate {
            token: String::new(),
            surface: cs_b,
        },
        ActivationRequest::Activate {
            token: "x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1),
            surface: cs_b,
        },
        ActivationRequest::Activate {
            token: "bad\0tok".to_string(),
            surface: cs_b,
        },
        ActivationRequest::Activate {
            token: "host-tok-1".to_string(),
            surface: ClientSurface {
                client: client_id,
                surface: WlSurfaceId(9999),
            },
        },
        ActivationRequest::Activate {
            token: "host-tok-1".to_string(),
            surface: cs_b,
        },
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Activation(req)));
    }
    h.sync();
    assert_eq!(
        h.host.activation_activates,
        vec![("host-tok-1".to_string(), proto_b)]
    );

    // 3. Locking cancels pending host tokens (destroying their proxy + replying
    //    `token: None`), suppresses new `CreateToken` (immediate `token: None`),
    //    and suppresses `Activate`.
    h.host.hold_activation_tokens = true;
    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 2,
                serial: None,
                surface: Some(cs_a),
                app_id: None,
            },
        )));
    h.sync();
    assert_eq!(h.host.activation_tokens_created, 2);
    assert_eq!(h.host.activation_tokens_destroyed, 1);
    assert!(h.drain_events().is_empty());

    h.client.set_session_locked(true);
    h.sync();
    assert_eq!(h.host.activation_tokens_destroyed, 2);
    assert_eq!(
        h.drain_events(),
        vec![
            Event::SessionLocked(true),
            Event::ActivationTokenDone {
                request_id: 2,
                token: None,
            },
        ]
    );

    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 3,
                serial: Some(4242),
                surface: Some(cs_a),
                app_id: Some("org.example.locked".to_string()),
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::Activate {
                token: "host-tok-1".to_string(),
                surface: cs_b,
            },
        )));
    h.sync();
    assert_eq!(h.host.activation_tokens_created, 2);
    assert_eq!(h.host.activation_activates.len(), 1);
    assert_eq!(
        h.drain_events(),
        vec![Event::ActivationTokenDone {
            request_id: 3,
            token: None,
        }]
    );

    // 4. Dropping `WprsClientState` destroys both uncompleted host tokens and
    //    the bound `xdg_activation_v1` global cleanly.
    h.client.set_session_locked(false);
    h.sync();
    h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 4,
                serial: None,
                surface: None,
                app_id: None,
            },
        )));
    h.sync();
    assert_eq!(h.host.activation_tokens_created, 3);
    assert_eq!(h.host.activation_tokens_destroyed, 2);

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.activation_tokens_destroyed, 3);
    assert_eq!(host.activation_manager_destroyed, 1);

    // 5. Missing host `xdg_activation_v1` global replies immediately with
    //    `token: None` and no-ops `Activate` cleanly.
    let mut h_missing = ClientDndHarness::new_with_xdg_activation(false);
    let _host_s = h_missing.create_remote_surface(client_id.0, sid_a.0);
    h_missing
        .client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 10,
                serial: Some(77),
                surface: Some(cs_a),
                app_id: Some("org.example.missing".to_string()),
            },
        )));
    h_missing
        .client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::Activate {
                token: "any-token".to_string(),
                surface: cs_a,
            },
        )));
    h_missing.sync();
    assert_eq!(
        h_missing.drain_events(),
        vec![Event::ActivationTokenDone {
            request_id: 10,
            token: None,
        }]
    );
    assert_eq!(h_missing.host.activation_tokens_created, 0);
    assert!(h_missing.host.activation_activates.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_gestures_version_gating_dynamic_global_and_raii_order() {
    use wprs_proto::serialization::wayland::PointerGestureEvent;
    use wprs_proto::serialization::wayland::PointerGestureEventKind;

    use super::HostPointerLifecycleReq;

    // 1. Version gating across v1, v2, and v3:
    //    - v1: swipe + pinch, no hold, no manager `release()` on drop.
    //    - v2: swipe + pinch, no hold, manager `release()` on drop.
    //    - v3: swipe + pinch + hold, manager `release()` on drop.
    for version in [1u32, 2u32, 3u32] {
        let mut h = ClientDndHarness::new_with_pointer_gestures(Some(version));
        let expected_create = if version >= 3 {
            vec![
                HostPointerLifecycleReq::SwipeCreate,
                HostPointerLifecycleReq::PinchCreate,
                HostPointerLifecycleReq::HoldCreate,
            ]
        } else {
            vec![
                HostPointerLifecycleReq::SwipeCreate,
                HostPointerLifecycleReq::PinchCreate,
            ]
        };
        assert_eq!(h.host.pg_lifecycle, expected_create);
        h.host.pg_lifecycle.clear();

        let ClientDndHarness {
            mut display,
            mut host,
            conn,
            client,
            ..
        } = h;
        drop(client);
        let _ = conn.flush();
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();

        let has_release = host
            .pg_lifecycle
            .contains(&HostPointerLifecycleReq::ManagerRelease);
        assert_eq!(has_release, version >= 2);
        let pointer_release_idx = host
            .pg_lifecycle
            .iter()
            .position(|r| *r == HostPointerLifecycleReq::PointerRelease)
            .expect("wl_pointer.release must be sent on drop");
        for destroy_req in [
            HostPointerLifecycleReq::SwipeDestroy,
            HostPointerLifecycleReq::PinchDestroy,
        ] {
            let idx = host
                .pg_lifecycle
                .iter()
                .position(|r| *r == destroy_req)
                .expect("gesture proxy must be destroyed on drop");
            assert!(
                idx < pointer_release_idx,
                "v{version}: {destroy_req:?} must precede wl_pointer.release: {:?}",
                host.pg_lifecycle,
            );
        }
        if version >= 3 {
            let hold_idx = host
                .pg_lifecycle
                .iter()
                .position(|r| *r == HostPointerLifecycleReq::HoldDestroy)
                .expect("v3 hold gesture proxy must be destroyed on drop");
            assert!(hold_idx < pointer_release_idx);
        } else {
            assert!(
                !host
                    .pg_lifecycle
                    .contains(&HostPointerLifecycleReq::HoldDestroy)
            );
        }
    }

    // 2. Pointer-before-global ordering: host omits global initially (no-op),
    //    then publishes v3 dynamically after `wl_pointer` already exists.
    let mut h = ClientDndHarness::new_with_pointer_gestures(None);
    assert!(h.host.pg_lifecycle.is_empty());
    let host_surf = h.create_remote_surface(1, 900);

    h.publish_pointer_gestures_global(3);
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeCreate,
            HostPointerLifecycleReq::PinchCreate,
            HostPointerLifecycleReq::HoldCreate,
        ]
    );

    let hold = h.host.pg_holds.last().unwrap().clone();
    hold.begin(11, 500, &host_surf, 3);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: WlSurfaceId(900),
            time: 500,
            kind: PointerGestureEventKind::HoldBegin {
                serial: 11,
                fingers: 3,
            },
        })]
    );

    // Removing the global mid-gesture synthesizes a cancelled `end`, destroys
    // gesture proxies, and releases the v3 manager.
    h.host.pg_lifecycle.clear();
    h.remove_pointer_gestures_global();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: WlSurfaceId(900),
            time: 500,
            kind: PointerGestureEventKind::HoldEnd {
                serial: None,
                cancelled: true,
            },
        })]
    );
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeDestroy,
            HostPointerLifecycleReq::PinchDestroy,
            HostPointerLifecycleReq::HoldDestroy,
            HostPointerLifecycleReq::ManagerRelease,
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_gestures_lifecycle_lock_stall_destroy_and_pointer_churn() {
    use std::time::Duration;

    use wayland_server::protocol::wl_seat as server_seat;
    use wprs_proto::constants;
    use wprs_proto::serialization::wayland::PointerGestureEvent;
    use wprs_proto::serialization::wayland::PointerGestureEventKind;

    use super::HostPointerLifecycleReq;
    use crate::client::HeartbeatTickAction;

    let mut h = ClientDndHarness::new_with_pointer_gestures(Some(3));
    let client_id = ClientId(1);
    let sid = WlSurfaceId(910);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);

    // Create a local non-remote surface (e.g. cursor surface) not in `object_bimap`.
    let _non_remote = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unknown_host_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(unknown_host_surf.id(), host_surf.id());

    let swipe = h.host.pg_swipes[0].clone();
    let pinch = h.host.pg_pinches[0].clone();
    let hold = h.host.pg_holds[0].clone();

    // 1. Unknown surface gesture and its follow-up update/end are ignored.
    swipe.begin(1, 10, &unknown_host_surf, 3);
    swipe.update(11, 2.0, -3.0);
    swipe.end(2, 12, 0);
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Full swipe, pinch, and hold forwarding on remote surface.
    swipe.begin(10, 100, &host_surf, 3);
    swipe.update(105, 12.5, -4.25);
    swipe.end(11, 110, 0);
    pinch.begin(12, 200, &host_surf, 2);
    pinch.update(205, 1.5, -2.5, 1.375, 15.0);
    pinch.end(13, 210, 1);
    hold.begin(14, 300, &host_surf, 2);
    hold.end(15, 350, 0);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 100,
                kind: PointerGestureEventKind::SwipeBegin {
                    serial: 10,
                    fingers: 3,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 105,
                kind: PointerGestureEventKind::SwipeUpdate {
                    dx: 12.5,
                    dy: -4.25,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 110,
                kind: PointerGestureEventKind::SwipeEnd {
                    serial: Some(11),
                    cancelled: false,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 200,
                kind: PointerGestureEventKind::PinchBegin {
                    serial: 12,
                    fingers: 2,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 205,
                kind: PointerGestureEventKind::PinchUpdate {
                    dx: 1.5,
                    dy: -2.5,
                    scale: 1.375,
                    rotation: 15.0,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 210,
                kind: PointerGestureEventKind::PinchEnd {
                    serial: Some(13),
                    cancelled: true,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 300,
                kind: PointerGestureEventKind::HoldBegin {
                    serial: 14,
                    fingers: 2,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 350,
                kind: PointerGestureEventKind::HoldEnd {
                    serial: Some(15),
                    cancelled: false,
                },
            }),
        ]
    );

    // 3. Pointer capability churn mid-gesture: destroys gesture objects BEFORE
    //    `wl_pointer.release`, synthesizes cancelled `end`, ignores stale old
    //    proxy events, and attaches fresh gesture objects when pointer returns.
    swipe.begin(20, 400, &host_surf, 4);
    h.sync();
    let _ = h.drain_events();
    h.host.pg_lifecycle.clear();

    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Keyboard);
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeDestroy,
            HostPointerLifecycleReq::PinchDestroy,
            HostPointerLifecycleReq::HoldDestroy,
            HostPointerLifecycleReq::PointerRelease,
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: sid,
            time: 400,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: None,
                cancelled: true,
            },
        })]
    );

    // Re-add pointer capability -> fresh gesture proxies work cleanly.
    h.host.pg_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer | server_seat::Capability::Keyboard);
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeCreate,
            HostPointerLifecycleReq::PinchCreate,
            HostPointerLifecycleReq::HoldCreate,
        ]
    );
    let swipe2 = h.host.pg_swipes.last().unwrap().clone();
    let pinch2 = h.host.pg_pinches.last().unwrap().clone();

    // 4. `set_session_locked(true)` mid-gesture cancels active gesture and
    //    suppresses new gestures while locked.
    swipe2.begin(30, 500, &host_surf, 3);
    h.sync();
    let _ = h.drain_events();

    h.client.set_session_locked(true);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::SessionLocked(true),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 500,
                kind: PointerGestureEventKind::SwipeEnd {
                    serial: None,
                    cancelled: true,
                },
            }),
        ]
    );
    pinch2.begin(31, 510, &host_surf, 2);
    pinch2.update(515, 1.0, 1.0, 1.1, 0.0);
    pinch2.end(32, 520, 0);
    h.sync();
    assert!(h.drain_events().is_empty());

    h.client.set_session_locked(false);
    h.sync();
    let _ = h.drain_events();

    // 5. Heartbeat stale-input suppression cancels an in-progress gesture and
    //    drops new begins until server activity resumes.
    pinch2.begin(40, 600, &host_surf, 2);
    h.sync();
    let _ = h.drain_events();

    let stalled_sent_at = wprs_proto::time::BootTime::now()
        - constants::STALE_INPUT_THRESHOLD
        - Duration::from_secs(1);
    assert_eq!(
        h.client.handle_heartbeat_tick(stalled_sent_at),
        HeartbeatTickAction::Continue
    );
    let _ = h.drain_events();
    assert_eq!(
        h.client
            .handle_heartbeat_tick(wprs_proto::time::BootTime::now()),
        HeartbeatTickAction::Continue
    );
    let stall_events = h.drain_events();
    assert!(
        stall_events.contains(&Event::PointerGesture(PointerGestureEvent {
            surface_id: sid,
            time: 600,
            kind: PointerGestureEventKind::PinchEnd {
                serial: None,
                cancelled: true,
            },
        })),
        "expected cancelled PinchEnd on heartbeat stall: {stall_events:?}",
    );
    swipe2.begin(41, 610, &host_surf, 3);
    h.sync();
    assert!(h.drain_events().is_empty());

    // Recover from stall via server activity.
    h.client.record_server_activity();

    // 6. Remote surface destruction mid-gesture cancels the active gesture and
    //    subsequent host updates/end are ignored.
    swipe2.begin(50, 700, &host_surf, 3);
    h.sync();
    let _ = h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    swipe2.update(710, 5.0, 5.0);
    swipe2.end(51, 720, 0);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: sid,
            time: 700,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: None,
                cancelled: true,
            },
        })]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_relative_pointer_dynamic_global_and_raii_order() {
    use wprs_proto::serialization::wayland::PointerRelativeMotionEvent;

    use super::HostPointerLifecycleReq;

    // 1. Strict `zwp_relative_pointer_v1.destroy` before `wl_pointer.release`
    //    across BOTH `wp_cursor_shape_v1` (Shape) and `ThemedPointer` (Themed) paths.
    for cursor_shape_version in [Some(2u32), None] {
        let mut h = ClientDndHarness::new_with_relative_pointer(cursor_shape_version, true);
        assert_eq!(
            h.host.pg_lifecycle,
            vec![HostPointerLifecycleReq::RelativePointerCreate]
        );
        h.host.pg_lifecycle.clear();

        let ClientDndHarness {
            mut display,
            mut host,
            conn,
            client,
            ..
        } = h;
        drop(client);
        let _ = conn.flush();
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();

        let destroy_idx = host
            .pg_lifecycle
            .iter()
            .position(|r| *r == HostPointerLifecycleReq::RelativePointerDestroy)
            .expect("zwp_relative_pointer_v1.destroy must be sent on drop");
        let release_idx = host
            .pg_lifecycle
            .iter()
            .position(|r| *r == HostPointerLifecycleReq::PointerRelease)
            .expect("wl_pointer.release must be sent on drop");
        assert!(
            destroy_idx < release_idx,
            "cursor_shape={cursor_shape_version:?}: RelativePointerDestroy must precede PointerRelease: {:?}",
            host.pg_lifecycle,
        );
        assert!(
            host.pg_lifecycle
                .contains(&HostPointerLifecycleReq::RelativePointerManagerDestroy),
            "zwp_relative_pointer_manager_v1.destroy must be sent on drop: {:?}",
            host.pg_lifecycle,
        );
    }

    // 2. Pointer-before-global ordering: host omits global initially (clean
    //    no-op), enters a remote surface, then dynamically publishes
    //    `zwp_relative_pointer_manager_v1` and later removes it.
    let mut h = ClientDndHarness::new_with_relative_pointer(Some(2), false);
    assert!(h.host.pg_lifecycle.is_empty());
    let host_surf = h.create_remote_surface(1, 950);
    let host_ptr = h.host.pointer.clone().unwrap();
    host_ptr.enter(10, &host_surf, 5.0, 5.0);
    host_ptr.frame();
    h.sync();
    let _ = h.drain_events();

    h.publish_relative_pointer_global();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![HostPointerLifecycleReq::RelativePointerCreate]
    );

    // Standalone `relative_motion` (no `wl_pointer.frame`) with 64-bit `utime`
    // above `u32::MAX` forwards immediately because the pointer is already
    // entered on the remote surface.
    let rp = h.host.rp_pointers.last().unwrap().clone();
    rp.relative_motion(0x0000_0003, 0x1234_5678, 7.25, -3.5, 9.0, -4.25);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(
                0x0000_0003,
                0x1234_5678,
                7.25,
                -3.5,
                9.0,
                -4.25,
            )
        )]
    );

    // Removing the global destroys the relative pointer proxy and then the
    // manager; stale events from the removed proxy are ignored.
    h.host.pg_lifecycle.clear();
    h.remove_relative_pointer_global();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::RelativePointerDestroy,
            HostPointerLifecycleReq::RelativePointerManagerDestroy,
        ]
    );
    rp.relative_motion(0x0000_0003, 0x1234_6000, 1.0, 1.0, 1.0, 1.0);
    h.sync();
    assert!(h.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_relative_pointer_frame_ordering_standalone_churn_lock_stall_and_filters() {
    use std::time::Duration;

    use wayland_server::protocol::wl_pointer as server_pointer;
    use wayland_server::protocol::wl_seat as server_seat;
    use wprs_proto::constants;
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;
    use wprs_proto::serialization::wayland::PointerRelativeMotionEvent;

    use super::HostPointerLifecycleReq;
    use crate::client::HeartbeatTickAction;

    let mut h = ClientDndHarness::new_with_relative_pointer(Some(2), true);
    let client_id = ClientId(1);
    let sid = WlSurfaceId(960);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);

    // Local non-remote surface (not in `object_bimap`).
    let _non_remote = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unknown_host_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(unknown_host_surf.id(), host_surf.id());

    let host_ptr = h.host.pointer.clone().unwrap();
    let rp = h.host.rp_pointers[0].clone();

    // 1. Unfocused and non-remote surface relative motion are ignored.
    rp.relative_motion(0, 100, 1.0, 2.0, 1.0, 2.0);
    h.sync();
    assert!(h.drain_events().is_empty());

    host_ptr.enter(1, &unknown_host_surf, 1.0, 1.0);
    rp.relative_motion(0, 110, 1.0, 2.0, 1.0, 2.0);
    host_ptr.frame();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Same-frame `wl_pointer.enter` + `zwp_relative_pointer_v1.relative_motion`
    //    + `wl_pointer.frame` MUST emit `PointerFrame([Enter])` strictly BEFORE
    //    `PointerRelativeMotion` so `wprsd` already has pointer focus.
    host_ptr.leave(2, &unknown_host_surf);
    host_ptr.enter(3, &host_surf, 12.0, 18.0);
    rp.relative_motion(0x0000_0005, 0x0000_0200, 4.5, -2.25, 5.0, -3.0);
    host_ptr.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerFrame(vec![PointerEvent {
                surface_id: sid,
                position: (12.0, 18.0).into(),
                kind: PointerEventKind::Enter { serial: 3 },
            }]),
            Event::PointerRelativeMotion(PointerRelativeMotionEvent::from_parts(
                0x0000_0005,
                0x0000_0200,
                4.5,
                -2.25,
                5.0,
                -3.0,
            )),
        ]
    );

    // 3. Standalone `relative_motion` WITHOUT `wl_pointer.frame` forwards
    //    immediately with full 64-bit `utime`.
    rp.relative_motion(0x0000_0005, 0x0000_0400, -1.25, 6.5, -2.0, 7.75);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(
                0x0000_0005,
                0x0000_0400,
                -1.25,
                6.5,
                -2.0,
                7.75,
            )
        )]
    );

    // 4. Same-frame `wl_pointer.button` + `relative_motion` + `wl_pointer.frame`
    //    emits `PointerFrame([Press])` strictly BEFORE `PointerRelativeMotion`.
    host_ptr.button(4, 100, 0x110, server_pointer::ButtonState::Pressed);
    rp.relative_motion(0x0000_0005, 0x0000_0600, 2.0, 3.0, 2.5, 3.5);
    host_ptr.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerFrame(vec![PointerEvent {
                surface_id: sid,
                position: (12.0, 18.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x110,
                    serial: 4,
                },
            }]),
            Event::PointerRelativeMotion(PointerRelativeMotionEvent::from_parts(
                0x0000_0005,
                0x0000_0600,
                2.0,
                3.0,
                2.5,
                3.5,
            )),
        ]
    );

    // 5. Pointer capability churn: destroys `zwp_relative_pointer_v1` BEFORE
    //    `wl_pointer.release`, ignores stale proxy events, and attaches a
    //    fresh `zwp_relative_pointer_v1` when pointer capability returns.
    h.host.pg_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Keyboard);
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::RelativePointerDestroy,
            HostPointerLifecycleReq::PointerRelease,
        ]
    );
    rp.relative_motion(0x0000_0005, 0x0000_0700, 1.0, 1.0, 1.0, 1.0);
    h.sync();
    assert!(h.drain_events().is_empty());

    h.host.pg_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer | server_seat::Capability::Keyboard);
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![HostPointerLifecycleReq::RelativePointerCreate]
    );
    let host_ptr2 = h.host.pointer.clone().unwrap();
    let rp2 = h.host.rp_pointers.last().unwrap().clone();
    host_ptr2.enter(10, &host_surf, 5.0, 5.0);
    host_ptr2.frame();
    h.sync();
    let _ = h.drain_events();

    // 6. Session lock suppresses relative motion and unlock resumes it.
    h.client.set_session_locked(true);
    let _ = h.drain_events();
    rp2.relative_motion(0, 1_000, 3.0, 4.0, 3.0, 4.0);
    h.sync();
    assert!(h.drain_events().is_empty());

    h.client.set_session_locked(false);
    let _ = h.drain_events();
    rp2.relative_motion(0, 1_100, 3.0, 4.0, 3.0, 4.0);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(0, 1_100, 3.0, 4.0, 3.0, 4.0)
        )]
    );

    // 7. Heartbeat stale-input suppression drops relative motion until server
    //    activity recovers.
    let stalled_sent_at = wprs_proto::time::BootTime::now()
        - constants::STALE_INPUT_THRESHOLD
        - Duration::from_secs(1);
    assert_eq!(
        h.client.handle_heartbeat_tick(stalled_sent_at),
        HeartbeatTickAction::Continue
    );
    assert_eq!(
        h.client
            .handle_heartbeat_tick(wprs_proto::time::BootTime::now()),
        HeartbeatTickAction::Continue
    );
    let _ = h.drain_events();
    rp2.relative_motion(0, 1_200, 5.0, 6.0, 5.0, 6.0);
    h.sync();
    assert!(h.drain_events().is_empty());

    h.client.record_server_activity();
    rp2.relative_motion(0, 1_300, 5.0, 6.0, 5.0, 6.0);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(0, 1_300, 5.0, 6.0, 5.0, 6.0)
        )]
    );

    // 8. Remote surface destruction clears pointer focus so subsequent host
    //    `relative_motion` before host `leave` is ignored.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    rp2.relative_motion(0, 1_400, 9.0, 9.0, 9.0, 9.0);
    h.sync();
    assert!(h.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_constraints_raii_drop_surface_destroy_and_client_disconnect() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::PointerConstraintEvent;
    use wprs_proto::serialization::wayland::PointerConstraintId;
    use wprs_proto::serialization::wayland::PointerConstraintKind;
    use wprs_proto::serialization::wayland::PointerConstraintLifetime;
    use wprs_proto::serialization::wayland::PointerConstraintRequest;

    use super::HostPointerConstraintLifecycleReq;

    // 1. Strict `zwp_*_pointer_v1.destroy` before `wl_pointer.release`,
    //    `wl_surface.destroy`, and `zwp_pointer_constraints_v1.destroy` on
    //    `WprsClientState::drop` across BOTH Shape (`Some(2)`) and Themed (`None`).
    for cursor_shape_version in [Some(2u32), None] {
        let mut h = ClientDndHarness::new_with_pointer_constraints(cursor_shape_version, true);
        let surf_a = h.create_remote_surface(1, 970);
        let surf_b = h.create_remote_surface(1, 971);
        let proto_a = surf_a.id().protocol_id();
        let proto_b = surf_b.id().protocol_id();
        h.host.pc_lifecycle.clear();

        h.client
            .handle_request(RecvType::Object(Request::PointerConstraint(
                PointerConstraintRequest::Create {
                    id: PointerConstraintId(1),
                    surface: ClientSurface {
                        client: ClientId(1),
                        surface: WlSurfaceId(970),
                    },
                    kind: PointerConstraintKind::Locked,
                    lifetime: PointerConstraintLifetime::Persistent,
                    region: None,
                },
            )));
        h.client
            .handle_request(RecvType::Object(Request::PointerConstraint(
                PointerConstraintRequest::Create {
                    id: PointerConstraintId(2),
                    surface: ClientSurface {
                        client: ClientId(1),
                        surface: WlSurfaceId(971),
                    },
                    kind: PointerConstraintKind::Confined,
                    lifetime: PointerConstraintLifetime::Oneshot,
                    region: None,
                },
            )));
        h.sync();
        assert_eq!(h.host.pc_locked.len(), 1);
        assert_eq!(h.host.pc_confined.len(), 1);
        h.host.pc_lifecycle.clear();

        let ClientDndHarness {
            mut display,
            mut host,
            conn,
            client,
            ..
        } = h;
        drop(client);
        let _ = conn.flush();
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();

        let lock_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::LockedDestroy(proto_a))
            .expect("zwp_locked_pointer_v1.destroy must be sent on drop");
        let confine_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::ConfinedDestroy(proto_b))
            .expect("zwp_confined_pointer_v1.destroy must be sent on drop");
        let ptr_release = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::PointerRelease)
            .expect("wl_pointer.release must be sent on drop");
        let surf_a_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_a))
            .expect("wl_surface.destroy for surface A must be sent on drop");
        let surf_b_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_b))
            .expect("wl_surface.destroy for surface B must be sent on drop");
        let mgr_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::ManagerDestroy)
            .expect("zwp_pointer_constraints_v1.destroy must be sent on drop");

        assert!(lock_destroy < ptr_release, "{:?}", host.pc_lifecycle);
        assert!(confine_destroy < ptr_release, "{:?}", host.pc_lifecycle);
        assert!(lock_destroy < surf_a_destroy, "{:?}", host.pc_lifecycle);
        assert!(confine_destroy < surf_b_destroy, "{:?}", host.pc_lifecycle);
        assert!(lock_destroy < mgr_destroy, "{:?}", host.pc_lifecycle);
        assert!(confine_destroy < mgr_destroy, "{:?}", host.pc_lifecycle);
    }

    // 2. Remote surface destruction and client disconnect MUST destroy host
    //    constraint proxies strictly BEFORE `wl_surface.destroy`, emit
    //    `Inactive` if active, and reject stale host proxy events.
    let mut h = ClientDndHarness::new_with_pointer_constraints(Some(2), true);
    let surf_a = h.create_remote_surface(1, 972);
    let surf_b = h.create_remote_surface(2, 973);
    let proto_a = surf_a.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();

    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(10),
                surface: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(972),
                },
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(11),
                surface: ClientSurface {
                    client: ClientId(2),
                    surface: WlSurfaceId(973),
                },
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.sync();

    let locked_proxy = h.host.pc_locked[0].clone();
    let confined_proxy = h.host.pc_confined[0].clone();
    locked_proxy.locked();
    confined_proxy.confined();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(10),
            }),
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(11),
            }),
        ]
    );

    h.host.pc_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(972),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::LockedDestroy(proto_a),
            HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_a),
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(10),
        })]
    );
    locked_proxy.locked();
    locked_proxy.unlocked();
    h.sync();
    assert!(h.drain_events().is_empty());

    h.host.pc_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(2))));
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::ConfinedDestroy(proto_b),
            HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_b),
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(11),
        })]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_constraints_region_hint_commit_frame_order_lock_churn_and_global() {
    use wayland_server::protocol::wl_seat as server_seat;
    use wprs_proto::serialization::geometry::Rectangle;
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::PointerConstraintEvent;
    use wprs_proto::serialization::wayland::PointerConstraintId;
    use wprs_proto::serialization::wayland::PointerConstraintKind;
    use wprs_proto::serialization::wayland::PointerConstraintLifetime;
    use wprs_proto::serialization::wayland::PointerConstraintRequest;
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;
    use wprs_proto::serialization::wayland::RectangleKind;
    use wprs_proto::serialization::wayland::Region;

    use super::HostPointerConstraintLifecycleReq;
    use super::HostXdgReq;
    use super::MockPcCreate;
    use super::MockPcCursorHint;
    use super::MockPcSetRegion;

    // 1. Missing global: Create/SetRegion/SetCursorPositionHint/Destroy are
    //    clean no-ops; a live Create before the global appears materializes
    //    automatically when `zwp_pointer_constraints_v1` is published, and
    //    removing the global destroys proxies before manager and emits Inactive.
    let mut h_dyn = ClientDndHarness::new_with_pointer_constraints(Some(2), false);
    let dyn_surf = h_dyn.create_remote_surface(1, 980);
    let dyn_proto = dyn_surf.id().protocol_id();
    let dyn_cs = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(980),
    };
    let region_a = Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle {
            loc: (1, 2).into(),
            size: (30, 40).into(),
        },
    )]);
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(1),
                surface: dyn_cs,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(region_a.clone()),
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetRegion {
                id: PointerConstraintId(1),
                region: None,
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(1),
                x: 9.5,
                y: 10.25,
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Destroy {
                id: PointerConstraintId(1),
            },
        )));
    h_dyn.sync();
    assert!(h_dyn.host.pc_creates.is_empty());

    // Create a second constraint while global is absent, then publish global.
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(2),
                surface: dyn_cs,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(region_a.clone()),
            },
        )));
    h_dyn.sync();
    assert!(h_dyn.host.pc_creates.is_empty());

    h_dyn.publish_pointer_constraints_global();
    assert_eq!(
        h_dyn.host.pc_creates,
        vec![MockPcCreate {
            surface_id: dyn_proto,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: Some(region_a.clone()),
        }]
    );
    assert_eq!(h_dyn.host.regions_created, h_dyn.host.regions_destroyed);
    let dyn_locked = h_dyn.host.pc_locked[0].clone();
    dyn_locked.locked();
    h_dyn.sync();
    assert_eq!(
        h_dyn.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Active {
            id: PointerConstraintId(2),
        })]
    );

    h_dyn.host.pc_lifecycle.clear();
    h_dyn.remove_pointer_constraints_global();
    assert_eq!(
        h_dyn.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::LockedDestroy(dyn_proto),
            HostPointerConstraintLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(
        h_dyn.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(2),
        })]
    );
    dyn_locked.locked();
    h_dyn.sync();
    assert!(h_dyn.drain_events().is_empty());

    // 2. Full request forwarding, temporary `wl_region` cleanup, conditional
    //    `wl_surface.commit()` gating, same-frame `enter + locked + frame`
    //    ordering, Oneshot defunct immediate proxy destruction, seat pointer
    //    churn, and `SessionLocked` teardown + idempotent resync.
    let mut h = ClientDndHarness::new_with_pointer_constraints(Some(2), true);
    let surf_a = h.create_remote_surface(1, 981);
    let surf_b = h.create_remote_surface(1, 982);
    let proto_a = surf_a.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(981),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(982),
    };

    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(20),
                surface: cs_a,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(region_a),
            },
        )));
    h.sync();
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(h.host.pc_creates.len(), 1);

    // `SetRegion` + finite `SetCursorPositionHint` issue `wl_surface.commit()`
    // when no buffer update is pending; non-finite cursor hint is dropped.
    h.host.xdg_reqs.clear();
    let region_b = Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle {
            loc: (4, 5).into(),
            size: (50, 60).into(),
        },
    )]);
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetRegion {
                id: PointerConstraintId(20),
                region: Some(region_b.clone()),
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(20),
                x: f64::NAN,
                y: 12.0,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(20),
                x: 15.25,
                y: 25.5,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.pc_set_regions,
        vec![MockPcSetRegion {
            surface_id: proto_a,
            region: Some(region_b),
        }]
    );
    assert_eq!(
        h.host.pc_cursor_hints,
        vec![MockPcCursorHint {
            surface_id: proto_a,
            x: 15.25,
            y: 25.5,
        }]
    );
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert!(
        h.host.xdg_reqs.contains(&HostXdgReq::SurfaceCommit {
            surface_id: proto_a
        }),
        "SetRegion/SetCursorPositionHint must commit host surface when clean: {:?}",
        h.host.xdg_reqs
    );

    // When a surface has pending buffer state (`pending_buffer_delta`),
    // `SetRegion` must NOT prematurely issue `wl_surface.commit()`.
    h.host.xdg_reqs.clear();
    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(981))
        .unwrap()
        .add_buffer_delta(Some((1, 0).into()));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetRegion {
                id: PointerConstraintId(20),
                region: None,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.pc_set_regions.last(),
        Some(&MockPcSetRegion {
            surface_id: proto_a,
            region: None,
        })
    );
    assert!(
        !h.host.xdg_reqs.contains(&HostXdgReq::SurfaceCommit {
            surface_id: proto_a
        }),
        "SetRegion must not commit prematurely while buffer delta is pending: {:?}",
        h.host.xdg_reqs
    );
    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(981))
        .unwrap()
        .drop_buffer();

    // Same-frame `wl_pointer.enter` + `zwp_locked_pointer_v1.locked` +
    // `wl_pointer.frame` MUST emit `PointerFrame([Enter])` strictly BEFORE
    // `PointerConstraintEvent::Active`.
    let host_ptr = h.host.pointer.clone().unwrap();
    let locked_proxy = h.host.pc_locked[0].clone();
    host_ptr.enter(7, &surf_a, 14.0, 22.0);
    locked_proxy.locked();
    host_ptr.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerFrame(vec![PointerEvent {
                surface_id: WlSurfaceId(981),
                position: (14.0, 22.0).into(),
                kind: PointerEventKind::Enter { serial: 7 },
            }]),
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(20),
            }),
        ]
    );

    // `Oneshot` `Confined` on surface B: `confined` -> `unconfined` emits
    // Active + Inactive, IMMEDIATELY destroys the defunct host proxy, and
    // ignores any stale subsequent `confined`.
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(21),
                surface: cs_b,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Oneshot,
                region: None,
            },
        )));
    h.sync();
    let confined_proxy = h.host.pc_confined[0].clone();
    h.host.pc_lifecycle.clear();
    confined_proxy.confined();
    confined_proxy.unconfined();
    confined_proxy.confined();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(21),
            }),
            Event::PointerConstraint(PointerConstraintEvent::Inactive {
                id: PointerConstraintId(21),
            }),
        ]
    );
    assert_eq!(
        h.host.pc_lifecycle,
        vec![HostPointerConstraintLifecycleReq::ConfinedDestroy(proto_b)]
    );

    // Seat pointer capability churn: destroys host constraint proxy strictly
    // BEFORE `wl_pointer.release`, emits `Inactive`, and re-materializes ONLY
    // the live `Persistent` lock when pointer capability returns.
    h.host.pc_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Keyboard);
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::LockedDestroy(proto_a),
            HostPointerConstraintLifecycleReq::PointerRelease,
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(20),
        })]
    );

    h.host.pc_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer | server_seat::Capability::Keyboard);
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![HostPointerConstraintLifecycleReq::LockedCreate(proto_a)]
    );

    // `SessionLocked(true)` destroys host proxy and emits `Inactive`;
    // `SessionLocked(false)` restores it, and an idempotent resync `Create`
    // with the same ID does NOT double-create on the host.
    let locked_proxy2 = h.host.pc_locked.last().unwrap().clone();
    locked_proxy2.locked();
    h.sync();
    let _ = h.drain_events();

    h.host.pc_lifecycle.clear();
    h.client.set_session_locked(true);
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![HostPointerConstraintLifecycleReq::LockedDestroy(proto_a)]
    );
    assert_eq!(
        h.drain_events(),
        vec![
            Event::SessionLocked(true),
            Event::PointerConstraint(PointerConstraintEvent::Inactive {
                id: PointerConstraintId(20),
            }),
        ]
    );

    h.host.pc_lifecycle.clear();
    h.client.set_session_locked(false);
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![HostPointerConstraintLifecycleReq::LockedCreate(proto_a)]
    );

    // Idempotent `wprsd` resync `Create` with the same ID must not create a
    // second host proxy.
    h.host.pc_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(20),
                surface: cs_a,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.sync();
    assert!(
        h.host.pc_lifecycle.is_empty(),
        "Idempotent resync Create must not recreate live host constraint: {:?}",
        h.host.pc_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_text_input_raii_drop_remove_seat_and_dynamic_global_lifecycle() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::TextInputCommitAction;
    use wprs_proto::serialization::wayland::TextInputEvent;
    use wprs_proto::serialization::wayland::TextInputId;
    use wprs_proto::serialization::wayland::TextInputRequest;
    use wprs_proto::serialization::wayland::TextInputStateUpdate;

    use super::HostTextInputLifecycleReq;

    // 1. `WprsClientState::drop`: `zwp_text_input_v3.destroy` MUST be sent
    //    strictly BEFORE `wl_seat.release` AND strictly BEFORE
    //    `zwp_text_input_manager_v3.destroy`.
    let mut h = ClientDndHarness::new_with_text_input(true);
    assert_eq!(h.host.ti_lifecycle, vec![HostTextInputLifecycleReq::Create]);
    h.host.ti_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let ti_destroy_idx = host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::Destroy)
        .expect("zwp_text_input_v3.destroy must be sent on drop");
    let seat_release_idx = host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::SeatRelease)
        .expect("wl_seat.release must be sent on drop");
    let mgr_destroy_idx = host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::ManagerDestroy)
        .expect("zwp_text_input_manager_v3.destroy must be sent on drop");
    assert!(
        ti_destroy_idx < seat_release_idx,
        "zwp_text_input_v3.destroy must precede wl_seat.release: {:?}",
        host.ti_lifecycle
    );
    assert!(
        ti_destroy_idx < mgr_destroy_idx,
        "zwp_text_input_v3.destroy must precede zwp_text_input_manager_v3.destroy: {:?}",
        host.ti_lifecycle
    );

    // 2. Runtime `remove_seat`: destroys `zwp_text_input_v3` strictly BEFORE
    //    `wl_seat.release` and emits `Leave` if a remote surface was focused.
    let mut h_seat = ClientDndHarness::new_with_text_input(true);
    let surf_s = h_seat.create_remote_surface(1, 990);
    let cs_s = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(990),
    };
    let ti_s = h_seat.host.ti_proxies[0].clone();
    ti_s.enter(&surf_s);
    h_seat.sync();
    assert_eq!(
        h_seat.drain_events(),
        vec![Event::TextInput(TextInputEvent::Enter { surface: cs_s })]
    );
    h_seat.host.ti_lifecycle.clear();
    h_seat.remove_seat_global();
    assert_eq!(
        h_seat.drain_events(),
        vec![Event::TextInput(TextInputEvent::Leave { surface: cs_s })]
    );
    let ti_destroy_idx = h_seat
        .host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::Destroy)
        .expect("zwp_text_input_v3.destroy must be sent on remove_seat");
    let seat_release_idx = h_seat
        .host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::SeatRelease)
        .expect("wl_seat.release must be sent on remove_seat");
    assert!(
        ti_destroy_idx < seat_release_idx,
        "remove_seat must destroy zwp_text_input_v3 before wl_seat.release: {:?}",
        h_seat.host.ti_lifecycle
    );

    // 3. Missing global is a clean no-op; publishing the global dynamically
    //    attaches `zwp_text_input_v3` to the existing seat; removing it emits
    //    `Leave`, destroys proxy before manager, and ignores stale proxy events.
    let mut h_dyn = ClientDndHarness::new_with_text_input(false);
    assert!(h_dyn.host.ti_lifecycle.is_empty());
    let surf_d = h_dyn.create_remote_surface(1, 991);
    let cs_d = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(991),
    };
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::TextInput(
            TextInputRequest::Commit {
                id: TextInputId(1),
                surface: cs_d,
                commit_serial: 1,
                action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::TextInput(
            TextInputRequest::Deactivate { id: TextInputId(1) },
        )));
    h_dyn.sync();
    assert!(h_dyn.host.ti_reqs.is_empty());

    h_dyn.publish_text_input_global();
    assert_eq!(
        h_dyn.host.ti_lifecycle,
        vec![HostTextInputLifecycleReq::Create]
    );
    let ti_dyn = h_dyn.host.ti_proxies[0].clone();
    ti_dyn.enter(&surf_d);
    h_dyn.sync();
    assert_eq!(
        h_dyn.drain_events(),
        vec![Event::TextInput(TextInputEvent::Enter { surface: cs_d })]
    );

    h_dyn.host.ti_lifecycle.clear();
    h_dyn.remove_text_input_global();
    assert_eq!(
        h_dyn.host.ti_lifecycle,
        vec![
            HostTextInputLifecycleReq::Destroy,
            HostTextInputLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(
        h_dyn.drain_events(),
        vec![Event::TextInput(TextInputEvent::Leave { surface: cs_d })]
    );

    // Stale events on the removed proxy must be ignored.
    ti_dyn.enter(&surf_d);
    ti_dyn.commit_string(Some("stale".to_string()));
    ti_dyn.done(0);
    h_dyn.sync();
    assert!(h_dyn.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_text_input_serial_translation_double_buffering_lock_and_teardown() {
    use wprs_proto::serialization::geometry::Rectangle;
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::TextInputChangeCause;
    use wprs_proto::serialization::wayland::TextInputCommitAction;
    use wprs_proto::serialization::wayland::TextInputCommitString;
    use wprs_proto::serialization::wayland::TextInputContentPurpose;
    use wprs_proto::serialization::wayland::TextInputContentType;
    use wprs_proto::serialization::wayland::TextInputDeleteSurrounding;
    use wprs_proto::serialization::wayland::TextInputDone;
    use wprs_proto::serialization::wayland::TextInputEvent;
    use wprs_proto::serialization::wayland::TextInputId;
    use wprs_proto::serialization::wayland::TextInputPreedit;
    use wprs_proto::serialization::wayland::TextInputRequest;
    use wprs_proto::serialization::wayland::TextInputStateUpdate;
    use wprs_proto::serialization::wayland::TextInputSurroundingText;

    use super::HostTextInputReq;

    let mut h = ClientDndHarness::new_with_text_input(true);
    let surf1 = h.create_remote_surface(1, 995);
    let surf2 = h.create_remote_surface(2, 996);
    let cs1 = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(995),
    };
    let cs2 = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(996),
    };

    // Local non-remote surface (not in `object_bimap`).
    let _non_remote = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unknown_host_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(unknown_host_surf.id(), surf1.id());
    assert_ne!(unknown_host_surf.id(), surf2.id());

    let ti = h.host.ti_proxies[0].clone();

    // 1. Entering a non-remote host surface is ignored cleanly.
    ti.enter(&unknown_host_surf);
    ti.commit_string(Some("ignored".to_string()));
    ti.done(0);
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Enter App 1 (`cs1`), commit `Enable` (`remote_serial = 7` ->
    //    `host_serial = 1`), then incremental `Update` (`remote_serial = 8` ->
    //    `host_serial = 2`, NO second `Enable`).
    ti.enter(&surf1);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Enter { surface: cs1 })]
    );

    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(1),
            surface: cs1,
            commit_serial: 7,
            action: TextInputCommitAction::Enable(TextInputStateUpdate {
                surrounding_text: Some(TextInputSurroundingText {
                    text: "hello".to_string(),
                    cursor: 5,
                    anchor: 5,
                }),
                text_change_cause: Some(TextInputChangeCause::InputMethod),
                content_type: Some(TextInputContentType {
                    hint: 0x5,
                    purpose: TextInputContentPurpose::Normal,
                }),
                cursor_rectangle: Some(Rectangle {
                    loc: (10, 20).into(),
                    size: (2, 16).into(),
                }),
            }),
        },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![
            HostTextInputReq::Enable,
            HostTextInputReq::SetSurroundingText {
                text: "hello".to_string(),
                cursor: 5,
                anchor: 5,
            },
            HostTextInputReq::SetTextChangeCause(0),
            HostTextInputReq::SetContentType {
                hint: 0x5,
                purpose: 0,
            },
            HostTextInputReq::SetCursorRectangle {
                x: 10,
                y: 20,
                width: 2,
                height: 16,
            },
            HostTextInputReq::Commit,
        ]
    );

    h.host.ti_reqs.clear();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(1),
            surface: cs1,
            commit_serial: 8,
            action: TextInputCommitAction::Update(TextInputStateUpdate {
                surrounding_text: None,
                text_change_cause: None,
                content_type: None,
                cursor_rectangle: Some(Rectangle {
                    loc: (14, 20).into(),
                    size: (2, 16).into(),
                }),
            }),
        },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![
            HostTextInputReq::SetCursorRectangle {
                x: 14,
                y: 20,
                width: 2,
                height: 16,
            },
            HostTextInputReq::Commit,
        ]
    );

    // 3. Double-buffered host `preedit_string` + `commit_string` +
    //    `delete_surrounding_text` + `done(2)` bundles into ONE wire `Done`
    //    translated to `(id=1, serial=8)`; repeated unsolicited `done(2)` also
    //    translates; unknown `done(99)` is dropped.
    ti.preedit_string(Some("あ".to_string()), 0, 3);
    ti.commit_string(Some("漢".to_string()));
    ti.delete_surrounding_text(1, 2);
    h.sync();
    assert!(
        h.drain_events().is_empty(),
        "Double-buffered host events must wait for done(serial)."
    );

    ti.done(2);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: TextInputId(1),
            serial: 8,
            preedit: Some(TextInputPreedit {
                text: Some("あ".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            }),
            commit_string: Some(TextInputCommitString(Some("漢".to_string()))),
            delete_surrounding: Some(TextInputDeleteSurrounding {
                before_length: 1,
                after_length: 2,
            }),
        }))]
    );

    // Second unsolicited `done(2)` reuses the same mapping cleanly, and
    // previous staged fields were reset after the first `done`.
    ti.preedit_string(Some("い".to_string()), 0, 3);
    ti.done(2);
    ti.commit_string(Some("stale".to_string()));
    ti.done(99);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: TextInputId(1),
            serial: 8,
            preedit: Some(TextInputPreedit {
                text: Some("い".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            }),
            commit_string: None,
            delete_surrounding: None,
        }))]
    );

    // 4. Switch focus to App 2 (`cs2`): `host_serial = 3` maps to
    //    `(id=2, remote_serial=1)`, and stale `done(2)` from App 1 is dropped!
    ti.leave(&surf1);
    ti.enter(&surf2);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::TextInput(TextInputEvent::Leave { surface: cs1 }),
            Event::TextInput(TextInputEvent::Enter { surface: cs2 }),
        ]
    );

    h.host.ti_reqs.clear();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(2),
            surface: cs2,
            commit_serial: 1,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Enable, HostTextInputReq::Commit]
    );

    ti.commit_string(Some("stale-app1".to_string()));
    ti.done(2);
    ti.commit_string(Some("app2-ok".to_string()));
    ti.done(3);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: TextInputId(2),
            serial: 1,
            preedit: None,
            commit_string: Some(TextInputCommitString(Some("app2-ok".to_string()))),
            delete_surrounding: None,
        }))]
    );

    // 5. `Deactivate` sends `Disable + Commit` (host serial = 4).
    h.host.ti_reqs.clear();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Deactivate { id: TextInputId(2) },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );

    // 6. Re-enable App 2 (host serial = 5), lock session -> sends
    //    `Disable + Commit` (host serial = 6), suppresses host `done` and
    //    remote `Commit` while locked, and unlock re-emits `Enter(cs2)`.
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(2),
            surface: cs2,
            commit_serial: 2,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    h.sync();

    h.host.ti_reqs.clear();
    h.client.set_session_locked(true);
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );
    assert_eq!(h.drain_events(), vec![Event::SessionLocked(true)]);

    h.host.ti_reqs.clear();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(2),
            surface: cs2,
            commit_serial: 3,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    ti.commit_string(Some("locked-drop".to_string()));
    ti.done(6);
    h.sync();
    assert!(h.host.ti_reqs.is_empty());
    assert!(h.drain_events().is_empty());

    h.client.set_session_locked(false);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::SessionLocked(false),
            Event::TextInput(TextInputEvent::Enter { surface: cs2 }),
        ]
    );

    // 7. Focused surface destruction sends `Disable + Commit` on host;
    //    client disconnect on focused surface likewise sends `Disable + Commit`.
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(2),
            surface: cs2,
            commit_serial: 4,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    h.sync();
    h.host.ti_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(996),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );

    ti.enter(&surf1);
    h.sync();
    let _ = h.drain_events();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(1),
            surface: cs1,
            commit_serial: 9,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    h.sync();
    h.host.ti_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(1))));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_idle_inhibit_raii_ordering_dedup_pre_commit_and_session_lock() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::IdleInhibitRequest;

    use super::HostIdleInhibitLifecycleReq;
    use super::HostXdgReq;

    let mut h = ClientDndHarness::new_with_idle_inhibit(true);
    let surf_a = h.create_remote_surface(1, 1001);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1001),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1002),
    };
    let surf_c = h.create_remote_surface(2, 1003);
    let proto_c = surf_c.id().protocol_id();
    let cs_c = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(1003),
    };
    let surf_d = h.create_remote_surface(3, 1004);
    let proto_d = surf_d.id().protocol_id();
    let cs_d = ClientSurface {
        client: ClientId(3),
        surface: WlSurfaceId(1004),
    };
    h.host.ii_lifecycle.clear();
    h.host.xdg_reqs.clear();

    // 1. Immediate create (no `wl_surface.commit()`), routed through
    //    `dispatch_ordered_request` (not immediate), duplicate `inhibit = true`
    //    does NOT create a second proxy, and `inhibit = false` is idempotent.
    assert!(
        !WprsClientState::is_immediate_request(&RecvType::Object(Request::IdleInhibit(
            IdleInhibitRequest {
                surface: cs_a,
                inhibit: true,
            }
        ))),
        "Request::IdleInhibit must stay ordered with surface create/destroy."
    );
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_a)]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Creating a host idle inhibitor must not issue an unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Destroy(proto_a)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    // 2. `inhibit = true` arriving BEFORE `Surface(Commit)` materializes as
    //    soon as `Commit` creates the host `wl_surface`.
    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_b,
            inhibit: true,
        })));
    h.sync();
    assert!(h.host.ii_lifecycle.is_empty());
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    let commit_b = make_client_surface_state(
        cs_b.client,
        cs_b.surface,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_b,
            payload: SurfaceRequestPayload::Commit(commit_b),
        })));
    h.sync();
    let proto_b = h
        .client
        .remote_display
        .clients
        .get(&cs_b.client)
        .unwrap()
        .surfaces
        .get(&cs_b.surface)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_b)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    // 3. `SessionLocked(true)` destroys all active host inhibitors; requests
    //    while locked update desired state without touching host proxies;
    //    `SessionLocked(false)` restores only surfaces still desired.
    h.host.ii_lifecycle.clear();
    h.client.set_session_locked(true);
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Destroy(proto_b)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_b,
            inhibit: false,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_c,
            inhibit: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_d,
            inhibit: true,
        })));
    h.sync();
    assert!(
        h.host.ii_lifecycle.is_empty(),
        "Host inhibitors must not be created while SessionLocked(true): {:?}",
        h.host.ii_lifecycle
    );

    h.client.set_session_locked(false);
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![
            HostIdleInhibitLifecycleReq::Create(proto_a),
            HostIdleInhibitLifecycleReq::Create(proto_c),
            HostIdleInhibitLifecycleReq::Create(proto_d),
        ]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 3);

    // 4. `Surface(Destroyed)` (even without preceding `inhibit = false`)
    //    destroys host `zwp_idle_inhibitor_v1` strictly BEFORE `wl_surface.destroy`.
    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![
            HostIdleInhibitLifecycleReq::Destroy(proto_a),
            HostIdleInhibitLifecycleReq::SurfaceDestroy(proto_a),
        ]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 2);

    // 5. `ClientDisconnected` destroys host `zwp_idle_inhibitor_v1` strictly
    //    BEFORE `wl_surface.destroy`.
    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(cs_c.client)));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![
            HostIdleInhibitLifecycleReq::Destroy(proto_c),
            HostIdleInhibitLifecycleReq::SurfaceDestroy(proto_c),
        ]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    // 6. `WprsClientState::drop` destroys remaining host `zwp_idle_inhibitor_v1`
    //    strictly BEFORE BOTH `zwp_idle_inhibit_manager_v1.destroy` AND
    //    `wl_surface.destroy`.
    h.host.ii_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let inh_destroy_idx = host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::Destroy(proto_d))
        .expect("zwp_idle_inhibitor_v1.destroy must be sent on drop");
    let mgr_destroy_idx = host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::ManagerDestroy)
        .expect("zwp_idle_inhibit_manager_v1.destroy must be sent on drop");
    let surf_destroy_idx = host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::SurfaceDestroy(proto_d))
        .expect("wl_surface.destroy must be sent on drop");
    assert!(
        inh_destroy_idx < mgr_destroy_idx,
        "zwp_idle_inhibitor_v1.destroy must precede manager destroy: {:?}",
        host.ii_lifecycle
    );
    assert!(
        inh_destroy_idx < surf_destroy_idx,
        "zwp_idle_inhibitor_v1.destroy must precede wl_surface.destroy: {:?}",
        host.ii_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_idle_inhibit_missing_global_and_dynamic_global_lifecycle() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::IdleInhibitRequest;

    use super::HostIdleInhibitLifecycleReq;

    // 1. Missing global at startup is a clean no-op while remembering desired state.
    let mut h = ClientDndHarness::new_with_idle_inhibit(false);
    let surf_a = h.create_remote_surface(1, 1010);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1010),
    };
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.sync();
    assert!(h.host.ii_lifecycle.is_empty());
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    // 2. Dynamic global advertisement binds v1 and immediately materializes
    //    inhibitors for already-inhibited surfaces.
    h.publish_idle_inhibit_global();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_a)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    // 3. Dynamic global removal destroys host inhibitors strictly BEFORE
    //    destroying the manager global while preserving desired state.
    h.host.ii_lifecycle.clear();
    h.remove_idle_inhibit_global();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![
            HostIdleInhibitLifecycleReq::Destroy(proto_a),
            HostIdleInhibitLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    // 4. Re-advertising while SessionLocked(true) binds the manager without
    //    materializing inhibitors until unlock.
    h.host.ii_lifecycle.clear();
    h.client.set_session_locked(true);
    h.publish_idle_inhibit_global();
    assert!(
        h.host.ii_lifecycle.is_empty(),
        "Dynamic global add while locked must not create host inhibitors: {:?}",
        h.host.ii_lifecycle
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    h.client.set_session_locked(false);
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_a)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_system_bell_ring_lock_destroyed_surface_and_drop() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::SystemBellRequest;

    use super::HostSystemBellReq;
    use super::HostXdgReq;

    let mut h = ClientDndHarness::new_with_system_bell(true);
    let surf_a = h.create_remote_surface(1, 1020);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1020),
    };
    let cs_unknown = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1021),
    };
    h.host.sb_reqs.clear();
    h.host.xdg_reqs.clear();

    // 1. `Request::SystemBell` stays ordered through `dispatch_ordered_request`
    //    so rings never race ahead of surface creation, and forwards both
    //    `Some(surface)` and `None` without issuing `wl_surface.commit()`.
    assert!(
        !WprsClientState::is_immediate_request(&RecvType::Object(Request::SystemBell(
            SystemBellRequest {
                surface: Some(cs_a),
            }
        ))),
        "Request::SystemBell must stay ordered with surface create/destroy."
    );
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: None,
        })));
    h.sync();
    assert_eq!(
        h.host.sb_reqs,
        vec![
            HostSystemBellReq::Ring(Some(proto_a)),
            HostSystemBellReq::Ring(None),
        ]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Ringing the system bell must not issue an unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );

    // 2. `SessionLocked(true)` suppresses both associated and unassociated
    //    bells; `SessionLocked(false)` resumes forwarding without replay.
    h.host.sb_reqs.clear();
    h.client.set_session_locked(true);
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: None,
        })));
    h.sync();
    assert!(
        h.host.sb_reqs.is_empty(),
        "Host system bell must not ring while SessionLocked(true): {:?}",
        h.host.sb_reqs
    );

    h.client.set_session_locked(false);
    h.sync();
    assert!(
        h.host.sb_reqs.is_empty(),
        "Unlocking must not replay suppressed system bells: {:?}",
        h.host.sb_reqs
    );
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.sync();
    assert_eq!(h.host.sb_reqs, vec![HostSystemBellReq::Ring(Some(proto_a))]);

    // 3. Unknown or already-destroyed surface falls back cleanly to
    //    `ring(None)` without passing a dead proxy.
    h.host.sb_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_unknown),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.sync();
    assert_eq!(
        h.host.sb_reqs,
        vec![HostSystemBellReq::Ring(None), HostSystemBellReq::Ring(None)]
    );

    // 4. `WprsClientState::drop` sends `xdg_system_bell_v1.destroy` via RAII.
    h.host.sb_reqs.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.sb_reqs, vec![HostSystemBellReq::Destroy]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_system_bell_missing_global_and_dynamic_global_lifecycle() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::SystemBellRequest;

    use super::HostSystemBellReq;

    // 1. Missing global at startup is a clean no-op.
    let mut h = ClientDndHarness::new_with_system_bell(false);
    let surf_a = h.create_remote_surface(1, 1025);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1025),
    };
    assert!(h.client.globals.system_bell.is_none());
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: None,
        })));
    h.sync();
    assert!(h.host.sb_reqs.is_empty());

    // 2. Dynamic global advertisement binds v1 and enables forwarding.
    h.publish_system_bell_global();
    assert!(h.client.globals.system_bell.is_some());
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: None,
        })));
    h.sync();
    assert_eq!(
        h.host.sb_reqs,
        vec![
            HostSystemBellReq::Ring(Some(proto_a)),
            HostSystemBellReq::Ring(None),
        ]
    );

    // 3. Dynamic global removal destroys the proxy via RAII and returns to no-op.
    h.host.sb_reqs.clear();
    h.remove_system_bell_global();
    assert!(h.client.globals.system_bell.is_none());
    assert_eq!(h.host.sb_reqs, vec![HostSystemBellReq::Destroy]);

    h.host.sb_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.sync();
    assert!(h.host.sb_reqs.is_empty());

    // 4. Re-advertising binds cleanly again and resumes forwarding.
    h.publish_system_bell_global();
    assert!(h.client.globals.system_bell.is_some());
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.sync();
    assert_eq!(h.host.sb_reqs, vec![HostSystemBellReq::Ring(Some(proto_a))]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_touch_dynamic_capability_forwarding_filtering_lock_and_surface_destroy() {
    use wprs_proto::serialization::geometry::Point;
    use wprs_proto::serialization::wayland::TouchEvent;

    use super::HostTouchLifecycleReq;
    use super::server_seat;

    // 1. No initial `Capability::Touch` -> no `wl_touch` binding or wire event.
    let (mut h, initial_caps) = ClientDndHarness::new_with_touch(7, false);
    assert!(initial_caps.is_empty());
    assert!(h.host.touch_lifecycle.is_empty());

    // 2. Dynamic `Capability::Touch` binds `wl_touch` and emits `Capability(true)`.
    h.host.seat.as_ref().unwrap().capabilities(
        server_seat::Capability::Pointer
            | server_seat::Capability::Keyboard
            | server_seat::Capability::Touch,
    );
    h.sync();
    assert_eq!(h.host.touch_lifecycle, vec![HostTouchLifecycleReq::Create]);
    assert_eq!(
        h.drain_events(),
        vec![Event::Touch(TouchEvent::Capability(true))]
    );

    // Create one remote surface and one non-remote host surface (not in `object_bimap`).
    let remote_surf = h.create_remote_surface(1, 1050);
    let _local_surface_proxy = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let non_remote_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(remote_surf.id(), non_remote_surf.id());
    let touch = h.host.touch_proxies[0].clone();

    // 3. Touches on non-remote surfaces are filtered completely (including empty frames).
    touch.down(101, 10, &non_remote_surf, 0, 5.0, 6.0);
    touch.motion(11, 0, 7.0, 8.0);
    touch.shape(0, 12.0, 8.0);
    touch.orientation(0, 30.0);
    touch.up(102, 12, 0);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());
    assert_eq!(h.client.input.last_implicit_grab_serial, None);

    // 4. Multi-touch mixing non-remote slot 0 and remote slot 1 forwards only
    //    slot 1, records `last_implicit_grab_serial`, and drops non-finite floats.
    touch.down(201, 20, &non_remote_surf, 0, 1.0, 1.0);
    touch.down(555, 20, &remote_surf, 1, 12.5, 24.25);
    touch.shape(1, 18.0, 10.5);
    touch.orientation(1, -22.5);
    touch.frame();
    h.sync();
    assert_eq!(h.client.input.last_implicit_grab_serial, Some(555));
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Touch(TouchEvent::Down {
                serial: 555,
                time: 20,
                surface_id: WlSurfaceId(1050),
                id: 1,
                position: Point { x: 12.5, y: 24.25 },
            }),
            Event::Touch(TouchEvent::Shape {
                id: 1,
                major: 18.0,
                minor: 10.5,
            }),
            Event::Touch(TouchEvent::Orientation {
                id: 1,
                orientation: -22.5,
            }),
            Event::Touch(TouchEvent::Frame),
        ]
    );

    // Motion/shape on ignored non-remote slot 0 or unknown slot 99 produces no
    // forwarded event and no empty frame.
    touch.motion(25, 0, 10.0, 11.0);
    touch.shape(0, 8.0, 6.0);
    touch.motion(25, 99, 1.0, 2.0);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());

    // Finite motion + up on slot 1 (plus ignored non-remote up on slot 0).
    touch.motion(30, 1, 20.0, 30.0);
    touch.up(556, 31, 1);
    touch.up(202, 31, 0);
    touch.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Touch(TouchEvent::Motion {
                time: 30,
                id: 1,
                position: Point { x: 20.0, y: 30.0 },
            }),
            Event::Touch(TouchEvent::Up {
                serial: 556,
                time: 31,
                id: 1,
            }),
            Event::Touch(TouchEvent::Frame),
        ]
    );

    // 5. Host `cancel` forwards once when remote slots are active, and is a no-op when idle.
    touch.down(560, 40, &remote_surf, 2, 1.0, 2.0);
    touch.frame();
    h.sync();
    let _ = h.drain_events();
    touch.cancel();
    touch.cancel();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::Touch(TouchEvent::Cancel)]);

    // 6. `SessionLocked(true)` emits `Cancel`, suppresses further touches while
    //    locked, and restores forwarding on unlock.
    touch.down(570, 50, &remote_surf, 3, 2.0, 3.0);
    touch.frame();
    h.sync();
    let _ = h.drain_events();

    h.client.set_session_locked(true);
    touch.down(571, 51, &remote_surf, 4, 4.0, 5.0);
    touch.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::SessionLocked(true), Event::Touch(TouchEvent::Cancel),]
    );

    h.client.set_session_locked(false);
    let _ = h.drain_events();
    touch.down(572, 52, &remote_surf, 4, 6.0, 7.0);
    touch.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Touch(TouchEvent::Down {
                serial: 572,
                time: 52,
                surface_id: WlSurfaceId(1050),
                id: 4,
                position: Point { x: 6.0, y: 7.0 },
            }),
            Event::Touch(TouchEvent::Frame),
        ]
    );

    // 7. Destroying the remote surface locally prunes tracked slot 4 cleanly.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(1050),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    touch.motion(55, 4, 9.0, 10.0);
    touch.up(573, 56, 4);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 8. Removing `Capability::Touch` while slot 5 is active emits `Cancel`
    //    strictly before `Capability(false)`, sends `wl_touch.release`, and
    //    ignores stale events on the released proxy.
    let remote_surf2 = h.create_remote_surface(1, 1051);
    touch.down(580, 60, &remote_surf2, 5, 3.0, 4.0);
    touch.frame();
    h.sync();
    assert_eq!(h.drain_events().len(), 2);
    h.host.touch_lifecycle.clear();

    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer | server_seat::Capability::Keyboard);
    h.sync();
    assert_eq!(h.host.touch_lifecycle, vec![HostTouchLifecycleReq::Release]);
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Touch(TouchEvent::Cancel),
            Event::Touch(TouchEvent::Capability(false)),
        ]
    );

    // Stale events on the old `wl_touch` proxy must be ignored.
    touch.down(581, 61, &remote_surf2, 6, 1.0, 1.0);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_touch_raii_drop_ordering_remove_seat_and_v2_release_skip() {
    use wprs_proto::serialization::wayland::TouchEvent;

    use super::HostTouchLifecycleReq;
    use super::server_seat;

    // 1. `WprsClientState::drop` sends `wl_touch.release` strictly BEFORE
    //    `wl_seat.release` on v3+ seats.
    let (mut h, initial_caps) = ClientDndHarness::new_with_touch(7, true);
    assert_eq!(initial_caps, vec![true]);
    assert_eq!(h.host.touch_lifecycle, vec![HostTouchLifecycleReq::Create]);
    h.host.touch_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(
        host.touch_lifecycle,
        vec![
            HostTouchLifecycleReq::Release,
            HostTouchLifecycleReq::SeatRelease,
        ]
    );

    // 2. Runtime `remove_seat` emits `Cancel` + `Capability(false)` and sends
    //    `wl_touch.release` strictly BEFORE `wl_seat.release`.
    let (mut h_seat, _) = ClientDndHarness::new_with_touch(7, true);
    let surf = h_seat.create_remote_surface(1, 1060);
    let touch = h_seat.host.touch_proxies[0].clone();
    touch.down(601, 10, &surf, 0, 5.0, 5.0);
    touch.frame();
    h_seat.sync();
    let _ = h_seat.drain_events();
    h_seat.host.touch_lifecycle.clear();

    h_seat.remove_seat_global();
    assert_eq!(
        h_seat.drain_events(),
        vec![
            Event::Touch(TouchEvent::Cancel),
            Event::Touch(TouchEvent::Capability(false)),
        ]
    );
    assert_eq!(
        h_seat.host.touch_lifecycle,
        vec![
            HostTouchLifecycleReq::Release,
            HostTouchLifecycleReq::SeatRelease,
        ]
    );

    // 3. On `wl_seat` v2 (`wl_touch` v2 < `REQ_RELEASE_SINCE` = 3), `HostTouch`
    //    MUST NOT send `wl_touch.release` on capability removal or drop.
    let (mut h_v2, initial_caps_v2) = ClientDndHarness::new_with_touch(2, true);
    assert_eq!(initial_caps_v2, vec![true]);
    assert_eq!(
        h_v2.host.touch_lifecycle,
        vec![HostTouchLifecycleReq::Create]
    );
    h_v2.host.touch_lifecycle.clear();

    h_v2.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer | server_seat::Capability::Keyboard);
    h_v2.sync();
    assert!(
        h_v2.host.touch_lifecycle.is_empty(),
        "wl_touch v2 must not send wl_touch.release: {:?}",
        h_v2.host.touch_lifecycle
    );
    assert_eq!(
        h_v2.drain_events(),
        vec![Event::Touch(TouchEvent::Capability(false))]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_keyboard_shortcuts_inhibit_active_relay_precommit_lock_and_drop_order() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::KeyboardShortcutsInhibitEvent;
    use wprs_proto::serialization::wayland::KeyboardShortcutsInhibitRequest;

    use super::HostKeyboardShortcutsInhibitLifecycleReq;
    use super::HostXdgReq;

    let mut h = ClientDndHarness::new_with_keyboard_shortcuts_inhibit(true);
    let surf_a = h.create_remote_surface(1, 1100);
    let surf_c = h.create_remote_surface(2, 1102);
    let surf_d = h.create_remote_surface(3, 1103);
    let proto_a = surf_a.id().protocol_id();
    let proto_c = surf_c.id().protocol_id();
    let proto_d = surf_d.id().protocol_id();
    let seat_id = h.host.seat.as_ref().unwrap().id().protocol_id();

    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1100),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1101),
    };
    let cs_sub = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1104),
    };
    let cs_c = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(1102),
    };
    let cs_d = ClientSurface {
        client: ClientId(3),
        surface: WlSurfaceId(1103),
    };

    assert!(
        !WprsClientState::is_immediate_request(&RecvType::Object(
            Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            })
        )),
        "Request::KeyboardShortcutsInhibit must stay ordered with surface create/destroy."
    );

    // 1. Immediate inhibition without unsolicited commit; duplicate `inhibit: true`
    //    is deduplicated (never triggers host `already_inhibited`).
    h.host.ksi_lifecycle.clear();
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id,
        }]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Keyboard shortcuts inhibition must not emit unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);

    // Host `active` -> `inactive` -> `active` events relay cleanly to `wprsd`.
    let proxy_a = h.host.ksi_proxies[0].2.clone();
    proxy_a.active();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            }
        )]
    );
    proxy_a.inactive();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            }
        )]
    );

    // Destroying via `inhibit: false` destroys host proxy; any stale event on
    // the destroyed proxy is ignored cleanly.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: false,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
            surface_id: proto_a,
            seat_id,
        }]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);
    proxy_a.active();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Pre-commit materialization for both a parent surface (`cs_b`) and a
    //    child subsurface (`cs_sub`) created during parent commit.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_b,
                inhibit: true,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_sub,
                inhibit: true,
            },
        )));
    h.sync();
    assert!(h.host.ksi_lifecycle.is_empty());
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    let mut commit_b = make_client_surface_state(cs_b.client, cs_b.surface, None);
    commit_b.z_ordered_children = vec![
        wayland::SubsurfacePosition {
            id: cs_b.surface,
            position: (0, 0).into(),
        },
        wayland::SubsurfacePosition {
            id: cs_sub.surface,
            position: (5, 5).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_b,
            payload: SurfaceRequestPayload::Commit(commit_b),
        })));
    h.sync();
    let proto_b = h
        .client
        .remote_display
        .clients
        .get(&cs_b.client)
        .unwrap()
        .surfaces
        .get(&cs_b.surface)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let proto_sub = h
        .client
        .remote_display
        .clients
        .get(&cs_sub.client)
        .unwrap()
        .surfaces
        .get(&cs_sub.surface)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Create {
                surface_id: proto_b,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::Create {
                surface_id: proto_sub,
                seat_id,
            },
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 2);

    // Activate ONLY `proto_b` (leave `proto_sub` inactive).
    let proxy_b = h
        .host
        .ksi_proxies
        .iter()
        .find(|(s, _, _)| *s == proto_b)
        .unwrap()
        .2
        .clone();
    proxy_b.active();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_b,
                active: true,
            }
        )]
    );

    // 3. `SessionLocked(true)` destroys all active host inhibitors, emits
    //    `active: false` ONLY for previously-active `cs_b`, suppresses creation
    //    while locked, and `SessionLocked(false)` restores only still-desired surfaces.
    h.host.ksi_lifecycle.clear();
    h.client.set_session_locked(true);
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_b,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_sub,
                seat_id,
            },
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![
            Event::SessionLocked(true),
            Event::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitEvent {
                surface: cs_b,
                active: false,
            }),
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    h.host.ksi_lifecycle.clear();
    for (surface, inhibit) in [
        (cs_a, true),
        (cs_b, false),
        (cs_sub, false),
        (cs_c, true),
        (cs_d, true),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
                KeyboardShortcutsInhibitRequest { surface, inhibit },
            )));
    }
    h.sync();
    assert!(
        h.host.ksi_lifecycle.is_empty(),
        "Host inhibitors must not be created while SessionLocked(true): {:?}",
        h.host.ksi_lifecycle
    );

    h.client.set_session_locked(false);
    h.sync();
    let _ = h.drain_events();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Create {
                surface_id: proto_a,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::Create {
                surface_id: proto_c,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::Create {
                surface_id: proto_d,
                seat_id,
            },
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 3);

    // 4. `Surface(Destroyed)` destroys host inhibitor strictly BEFORE `wl_surface.destroy`.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_a,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(proto_a),
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 2);

    // 5. `ClientDisconnected` destroys host inhibitor strictly BEFORE `wl_surface.destroy`.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(cs_c.client)));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_c,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(proto_c),
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);

    // 6. `WprsClientState::drop` destroys remaining host inhibitor strictly
    //    BEFORE manager destroy, `wl_seat.release`, and `wl_surface.destroy`.
    h.host.ksi_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let inh_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| {
            *r == HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_d,
                seat_id,
            }
        })
        .expect("zwp_keyboard_shortcuts_inhibitor_v1.destroy must be sent on drop");
    let mgr_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| *r == HostKeyboardShortcutsInhibitLifecycleReq::ManagerDestroy)
        .expect("zwp_keyboard_shortcuts_inhibit_manager_v1.destroy must be sent on drop");
    let seat_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| *r == HostKeyboardShortcutsInhibitLifecycleReq::SeatRelease(seat_id))
        .expect("wl_seat.release must be sent on drop");
    let surf_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| *r == HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(proto_d))
        .expect("wl_surface.destroy must be sent on drop");
    assert!(
        inh_idx < mgr_idx,
        "inhibitor destroy must precede manager destroy: {:?}",
        host.ksi_lifecycle
    );
    assert!(
        inh_idx < seat_idx,
        "inhibitor destroy must precede wl_seat.release: {:?}",
        host.ksi_lifecycle
    );
    assert!(
        inh_idx < surf_idx,
        "inhibitor destroy must precede wl_surface.destroy: {:?}",
        host.ksi_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_keyboard_shortcuts_inhibit_missing_global_dynamic_global_and_seat_churn() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::KeyboardShortcutsInhibitEvent;
    use wprs_proto::serialization::wayland::KeyboardShortcutsInhibitRequest;

    use super::HostKeyboardShortcutsInhibitLifecycleReq;

    // 1. Missing global at startup is a clean no-op while remembering desired state.
    let mut h = ClientDndHarness::new_with_keyboard_shortcuts_inhibit(false);
    let surf_a = h.create_remote_surface(1, 1110);
    let proto_a = surf_a.id().protocol_id();
    let seat_id_1 = h.host.seat.as_ref().unwrap().id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1110),
    };
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            },
        )));
    h.sync();
    assert!(h.host.ksi_lifecycle.is_empty());
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    // 2. Dynamic global advertisement binds v1 and immediately materializes
    //    inhibitors for already-inhibited surfaces.
    h.publish_keyboard_shortcuts_inhibit_global();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id: seat_id_1,
        }]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);
    h.host.ksi_proxies[0].2.active();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            }
        )]
    );

    // 3. Dynamic global removal emits `active: false` and destroys host
    //    inhibitors strictly BEFORE manager destroy while keeping desired state.
    h.host.ksi_lifecycle.clear();
    h.remove_keyboard_shortcuts_inhibit_global();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_a,
                seat_id: seat_id_1,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            }
        )]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    // 4. Re-advertising while SessionLocked(true) defers until unlock.
    h.host.ksi_lifecycle.clear();
    h.client.set_session_locked(true);
    let _ = h.drain_events();
    h.publish_keyboard_shortcuts_inhibit_global();
    assert!(h.host.ksi_lifecycle.is_empty());

    h.client.set_session_locked(false);
    h.sync();
    let _ = h.drain_events();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id: seat_id_1,
        }]
    );
    h.host.ksi_proxies[0].2.active();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            }
        )]
    );

    // 5. Dynamic `wl_seat` removal emits `active: false` and destroys host
    //    inhibitor strictly BEFORE `wl_seat.release`; re-adding a seat
    //    re-materializes cleanly on the new seat.
    h.host.ksi_lifecycle.clear();
    h.remove_seat_global();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_a,
                seat_id: seat_id_1,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::SeatRelease(seat_id_1),
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            }
        )]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    h.host.ksi_lifecycle.clear();
    h.publish_seat_global(7);
    let seat_id_2 = h.host.seat.as_ref().unwrap().id().protocol_id();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id: seat_id_2,
        }]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_alpha_modifier_commit_dedup_reset_and_raii_destroy_ordering() {
    use super::HostAlphaModifierLifecycleReq;

    let mut h = ClientDndHarness::new_with_alpha_modifier(true);
    let surf_1 = h.create_remote_surface(1, 2001);
    let surf_2 = h.create_remote_surface(1, 2002);
    let surf_3 = h.create_remote_surface(2, 2003);
    let proto_1 = surf_1.id().protocol_id();
    let proto_2 = surf_2.id().protocol_id();
    let proto_3 = surf_3.id().protocol_id();
    assert!(h.client.globals.alpha_modifier_manager.is_some());

    let commit_alpha =
        |h: &mut ClientDndHarness, client: u64, sid: u64, alpha_multiplier: Option<u32>| {
            let mut state = make_client_surface_state(ClientId(client), WlSurfaceId(sid), None);
            state.alpha_multiplier = alpha_multiplier;
            h.client
                .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                    surface: ClientSurface {
                        client: ClientId(client),
                        surface: WlSurfaceId(sid),
                    },
                    payload: SurfaceRequestPayload::Commit(state),
                })));
            h.sync();
        };

    // 1. Default `None` and `Some(u32::MAX)` must NOT create a host
    //    `wp_alpha_modifier_surface_v1`.
    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, None);
    commit_alpha(&mut h, 1, 2001, Some(u32::MAX));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 2. Non-default multiplier lazily creates proxy + sets exact `u32` + commits;
    //    unchanged commit skips redundant `set_multiplier`; changed value reuses proxy.
    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0x8000_0001));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::GetSurface(proto_1),
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_1,
                factor: 0x8000_0001,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0x8000_0001));
    assert_eq!(
        h.host.am_lifecycle,
        vec![HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0x4000_0003));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_1,
                factor: 0x4000_0003,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 3. Resetting to `None` destroys host proxy strictly BEFORE `wl_surface.commit()`;
    //    re-applying `0` creates a fresh proxy; resetting via `Some(u32::MAX)` also
    //    destroys host proxy strictly BEFORE `wl_surface.commit()`.
    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, None);
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, None);
    assert_eq!(
        h.host.am_lifecycle,
        vec![HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0));
    commit_alpha(&mut h, 1, 2001, Some(u32::MAX));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::GetSurface(proto_1),
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_1,
                factor: 0,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 4. RAII destroy ordering on `Surface(Destroyed)`, `ClientDisconnected`,
    //    and `WprsClientState::drop`: `wp_alpha_modifier_surface_v1.destroy`
    //    must strictly precede `wl_surface.destroy` AND `wp_alpha_modifier_v1.destroy`.
    commit_alpha(&mut h, 1, 2001, Some(0x1111_2222));
    commit_alpha(&mut h, 1, 2002, Some(0x3333_4444));
    commit_alpha(&mut h, 2, 2003, Some(0x5555_6666));

    h.host.am_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2001),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceDestroy(proto_1),
        ]
    );

    h.host.am_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(2))));
    h.sync();
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_3),
            HostAlphaModifierLifecycleReq::WlSurfaceDestroy(proto_3),
        ]
    );

    h.host.am_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(
        host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_2),
            HostAlphaModifierLifecycleReq::ManagerDestroy,
            HostAlphaModifierLifecycleReq::WlSurfaceDestroy(proto_2),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_alpha_modifier_missing_global_and_dynamic_global_lifecycle() {
    use super::HostAlphaModifierLifecycleReq;

    // 1. Missing host global at startup is a clean no-op while remembering
    //    each surface's desired multiplier.
    let mut h = ClientDndHarness::new_with_alpha_modifier(false);
    assert!(h.client.globals.alpha_modifier_manager.is_none());

    let parent = h.create_remote_surface(1, 2100);
    let child = h.create_remote_surface(1, 2101);
    let other = h.create_remote_surface(1, 2102);
    let surf_b = h.create_remote_surface(2, 2103);
    let proto_parent = parent.id().protocol_id();
    let proto_child = child.id().protocol_id();
    let proto_other = other.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();

    // Commit `child` as a synchronized subsurface of `parent` with non-default
    // alpha, `other` with default alpha, and `surf_b` with non-default alpha.
    let mut child_state = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2101),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2100),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_state.alpha_multiplier = Some(0x4000_0003);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2101),
            },
            payload: SurfaceRequestPayload::Commit(child_state),
        })));

    let mut parent_state = make_client_surface_state(ClientId(1), WlSurfaceId(2100), None);
    parent_state.z_ordered_children = vec![
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2100),
            position: (0, 0).into(),
        },
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2101),
            position: (0, 0).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2100),
            },
            payload: SurfaceRequestPayload::Commit(parent_state),
        })));

    let other_state = make_client_surface_state(ClientId(1), WlSurfaceId(2102), None);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2102),
            },
            payload: SurfaceRequestPayload::Commit(other_state),
        })));

    let mut b_state = make_client_surface_state(ClientId(2), WlSurfaceId(2103), None);
    b_state.alpha_multiplier = Some(0x8000_0001);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2103),
            },
            payload: SurfaceRequestPayload::Commit(b_state),
        })));
    h.sync();
    assert!(
        !h.host.am_lifecycle.iter().any(|req| matches!(
            req,
            HostAlphaModifierLifecycleReq::GetSurface(_)
                | HostAlphaModifierLifecycleReq::SetMultiplier { .. }
        )),
        "Missing host global must emit zero alpha modifier requests: {:?}",
        h.host.am_lifecycle
    );

    // 2. Dynamic global advertisement binds manager, materializes ONLY surfaces
    //    with non-default alpha, commits sync `child` strictly before `parent`,
    //    and never touches default-alpha `other`.
    h.host.am_lifecycle.clear();
    h.publish_alpha_modifier_global();
    assert!(h.client.globals.alpha_modifier_manager.is_some());
    assert!(
        h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::GetSurface(proto_child))
            && h.host
                .am_lifecycle
                .contains(&HostAlphaModifierLifecycleReq::SetMultiplier {
                    surface_id: proto_child,
                    factor: 0x4000_0003,
                })
            && h.host
                .am_lifecycle
                .contains(&HostAlphaModifierLifecycleReq::GetSurface(proto_b))
            && h.host
                .am_lifecycle
                .contains(&HostAlphaModifierLifecycleReq::SetMultiplier {
                    surface_id: proto_b,
                    factor: 0x8000_0001,
                }),
        "Dynamic global add must materialize both non-default surfaces: {:?}",
        h.host.am_lifecycle
    );
    assert!(
        !h.host.am_lifecycle.iter().any(|req| matches!(
            req,
            HostAlphaModifierLifecycleReq::GetSurface(s)
                | HostAlphaModifierLifecycleReq::SetMultiplier { surface_id: s, .. }
                | HostAlphaModifierLifecycleReq::WlSurfaceCommit(s)
                if *s == proto_other
        )),
        "Unchanged default-alpha surface must not get alpha requests or unsolicited commit: {:?}",
        h.host.am_lifecycle
    );
    assert!(
        !h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::GetSurface(proto_parent)),
        "Default-alpha parent must not get a wp_alpha_modifier_surface_v1: {:?}",
        h.host.am_lifecycle
    );
    let child_commit_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_child))
        .expect("Sync child must commit on dynamic global add.");
    let parent_commit_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_parent))
        .expect("Desync parent must commit after sync child on dynamic global add.");
    assert!(
        child_commit_idx < parent_commit_idx,
        "Sync child commit must precede desync parent commit: {:?}",
        h.host.am_lifecycle
    );

    // 3. Dynamic global removal destroys all per-surface proxies strictly BEFORE
    //    `wp_alpha_modifier_v1.destroy`, with zero unsolicited `wl_surface.commit()`.
    h.host.am_lifecycle.clear();
    h.remove_alpha_modifier_global();
    assert!(h.client.globals.alpha_modifier_manager.is_none());
    let mgr_destroy_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::ManagerDestroy)
        .expect("Dynamic global removal must destroy wp_alpha_modifier_v1 manager.");
    let child_destroy_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_child))
        .expect("Dynamic global removal must destroy child alpha proxy.");
    let b_destroy_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_b))
        .expect("Dynamic global removal must destroy surf_b alpha proxy.");
    assert!(child_destroy_idx < mgr_destroy_idx && b_destroy_idx < mgr_destroy_idx);
    assert!(
        !h.host
            .am_lifecycle
            .iter()
            .any(|req| matches!(req, HostAlphaModifierLifecycleReq::WlSurfaceCommit(_))),
        "Dynamic global removal must not emit unsolicited wl_surface.commit: {:?}",
        h.host.am_lifecycle
    );

    // Updates while global is absent update desired state without host requests.
    h.host.am_lifecycle.clear();
    let mut child_reset = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2101),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2100),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_reset.alpha_multiplier = None;
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2101),
            },
            payload: SurfaceRequestPayload::Commit(child_reset),
        })));
    let mut b_updated = make_client_surface_state(ClientId(2), WlSurfaceId(2103), None);
    b_updated.alpha_multiplier = Some(0x9999_AAAA);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2103),
            },
            payload: SurfaceRequestPayload::Commit(b_updated),
        })));
    h.sync();
    assert!(
        !h.host.am_lifecycle.iter().any(|req| matches!(
            req,
            HostAlphaModifierLifecycleReq::GetSurface(_)
                | HostAlphaModifierLifecycleReq::SetMultiplier { .. }
                | HostAlphaModifierLifecycleReq::SurfaceDestroy(_)
        )),
        "Updates while global is removed must be clean no-ops: {:?}",
        h.host.am_lifecycle
    );

    // 4. Re-advertising binds cleanly and materializes ONLY `surf_b` with its
    //    updated multiplier (`child` was reset to `None`, so neither `child`
    //    nor `parent` nor `other` receives any request or commit).
    h.host.am_lifecycle.clear();
    h.publish_alpha_modifier_global();
    assert!(h.client.globals.alpha_modifier_manager.is_some());
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::GetSurface(proto_b),
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_b,
                factor: 0x9999_AAAA,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_b),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_tag_v1_create_live_clear_dedup_title_prefix_and_drop_wire() {
    use super::HostToplevelTagReq;

    let mut h = ClientDndHarness::new_with_toplevel_tag(true);
    h.client.title_prefix = "[remote] ".to_string();
    assert!(h.client.globals.toplevel_tag_manager.is_some());
    let client_id = ClientId(1);
    let sid_a = WlSurfaceId(2200);
    let sid_b = WlSurfaceId(2201);

    // 1. Initial toplevel A carries pre-commit tag/description and title:
    //    `set_toplevel_tag` and `set_toplevel_description` must arrive strictly
    //    before the initial `wl_surface.commit()`, untouched by `title_prefix`.
    h.host.toplevel_tag_reqs.clear();
    h.host.toplevel_titles.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_a,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    title: Some("Preferences".to_string()),
                    tag: Some("settings".to_string()),
                    description: Some("Application Settings".to_string()),
                    ..Default::default()
                })),
            )),
        })));
    h.sync();

    let proto_a = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_a)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.toplevel_titles,
        vec![(proto_a, "[remote] Preferences".to_string())]
    );
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "settings".to_string(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: "Application Settings".to_string(),
            },
            HostToplevelTagReq::WlSurfaceCommit(proto_a),
        ]
    );

    // 2. Initial toplevel B has no tag/description: emits zero tag requests on
    //    creation, and clearing an never-set tag/description emits zero requests
    //    and zero `wl_surface.commit()`.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_b,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_b,
                Some(wayland::Role::XdgToplevel(Default::default())),
            )),
        })));
    h.sync();
    let proto_b = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_b)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::WlSurfaceCommit(proto_b)]
    );

    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_b,
            },
            payload: ToplevelRequestPayload::SetTag(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_b,
            },
            payload: ToplevelRequestPayload::SetDescription(Some(String::new())),
        })));
    h.sync();
    assert!(
        h.host.toplevel_tag_reqs.is_empty(),
        "Clearing never-set tag/description must emit zero Wayland requests or commits: {:?}",
        h.host.toplevel_tag_reqs
    );

    // 3. Live `SetTag`/`SetDescription` updates apply immediately with zero
    //    unsolicited `wl_surface.commit()`, deduplicate repeats (including a
    //    subsequent `SurfaceRequestPayload::Commit` carrying the same values),
    //    and clear via `""` only when previously applied.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetTag(Some("settings".to_string())),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetDescription(Some(
                "Application Settings".to_string(),
            )),
        })));
    h.sync();
    assert!(
        h.host.toplevel_tag_reqs.is_empty(),
        "Identical live tag/description updates must be deduplicated."
    );

    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetTag(Some("e-mail composer".to_string())),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetDescription(Some("Compose E-Mail".to_string())),
        })));
    h.sync();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "e-mail composer".to_string(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: "Compose E-Mail".to_string(),
            },
        ]
    );

    // Subsequent `SurfaceRequestPayload::Commit` with matching tag/description
    // skips redundant tag requests.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_a,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    title: Some("Preferences".to_string()),
                    tag: Some("e-mail composer".to_string()),
                    description: Some("Compose E-Mail".to_string()),
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::WlSurfaceCommit(proto_a)]
    );

    // Clear emits `""` once without unsolicited commit; repeating `None` is a
    // no-op.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetTag(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetTag(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetDescription(None),
        })));
    h.sync();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: String::new(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: String::new(),
            },
        ]
    );

    // 4. Dropping `WprsClientState` destroys `HostToplevelTagManager` cleanly.
    h.host.toplevel_tag_reqs.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(
        host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::ManagerDestroy]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_tag_v1_missing_global_and_dynamic_remove_readd_wire() {
    use super::HostToplevelTagReq;

    let mut h = ClientDndHarness::new_with_toplevel_tag(false);
    assert!(h.client.globals.toplevel_tag_manager.is_none());
    let client_a = ClientId(1);
    let client_b = ClientId(2);
    let sid_a = WlSurfaceId(2300);
    let sid_b = WlSurfaceId(2301);

    // 1. Missing global: creating toplevels with tags and sending live updates
    //    is a clean no-op while preserving desired state.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_a,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_a,
                sid_a,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    tag: Some("settings".to_string()),
                    description: Some("Settings".to_string()),
                    ..Default::default()
                })),
            )),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_b,
                surface: sid_b,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_b,
                sid_b,
                Some(wayland::Role::XdgToplevel(Default::default())),
            )),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetTag(Some("main window".to_string())),
        })));
    h.sync();
    let proto_a = h
        .client
        .remote_display
        .client(&client_a)
        .surfaces
        .get(&sid_a)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let proto_b = h
        .client
        .remote_display
        .client(&client_b)
        .surfaces
        .get(&sid_b)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::WlSurfaceCommit(proto_a),
            HostToplevelTagReq::WlSurfaceCommit(proto_b),
        ]
    );

    // 2. Dynamic global advertisement binds the manager and pushes stored
    //    non-empty tag/description for A (and nothing for unset B), with ZERO
    //    unsolicited `wl_surface.commit()`.
    h.host.toplevel_tag_reqs.clear();
    h.publish_toplevel_tag_global();
    assert!(h.client.globals.toplevel_tag_manager.is_some());
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "main window".to_string(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: "Settings".to_string(),
            },
        ]
    );

    // 3. Dynamic global removal destroys the manager cleanly while preserving
    //    desired state and resetting applied state. Live updates while absent
    //    emit zero host tag requests.
    h.host.toplevel_tag_reqs.clear();
    h.remove_toplevel_tag_global();
    assert!(h.client.globals.toplevel_tag_manager.is_none());
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::ManagerDestroy]
    );

    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetTag(Some("composer".to_string())),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_a,
            },
            payload: ToplevelRequestPayload::SetDescription(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_b,
                surface: sid_b,
            },
            payload: ToplevelRequestPayload::SetDescription(Some("Secondary".to_string())),
        })));
    h.sync();
    assert!(
        h.host.toplevel_tag_reqs.is_empty(),
        "Updates while global is removed must be clean no-ops: {:?}",
        h.host.toplevel_tag_reqs
    );

    // 4. Dynamic re-advertisement pushes ONLY non-empty desired properties
    //    (A's updated tag `"composer"` and B's `"Secondary"` description; NOT
    //    A's cleared description or B's unset tag), with ZERO commits.
    h.host.toplevel_tag_reqs.clear();
    h.publish_toplevel_tag_global();
    assert!(h.client.globals.toplevel_tag_manager.is_some());
    assert!(
        !h.host
            .toplevel_tag_reqs
            .iter()
            .any(|req| matches!(req, HostToplevelTagReq::WlSurfaceCommit(_))),
        "Re-advertisement must not emit unsolicited wl_surface.commit(): {:?}",
        h.host.toplevel_tag_reqs
    );
    assert_eq!(h.host.toplevel_tag_reqs.len(), 2);
    assert!(
        h.host
            .toplevel_tag_reqs
            .contains(&HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "composer".to_string(),
            })
    );
    assert!(
        h.host
            .toplevel_tag_reqs
            .contains(&HostToplevelTagReq::SetDescription {
                surface_id: proto_b,
                description: "Secondary".to_string(),
            })
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_ext_idle_notify_v2_v1_fallback_lock_passthrough_stale_and_drop_order() {
    use wprs_proto::serialization::wayland::IdleNotifyKey;

    use super::HostIdleNotifyLifecycleReq;

    // 1. Host advertises v2: `ignore_inhibitors = false` calls
    //    `get_idle_notification`, `ignore_inhibitors = true` calls
    //    `get_input_idle_notification`, and `Request::IdleNotify` stays ordered.
    let mut h = ClientDndHarness::new_with_idle_notify(Some(2));
    assert_eq!(
        h.client
            .globals
            .idle_notifier
            .as_ref()
            .map(crate::client::HostIdleNotifier::version),
        Some(2)
    );
    let seat_id = h.host.seat.as_ref().unwrap().id().protocol_id();

    let key_std = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: false,
    };
    let key_input = IdleNotifyKey {
        timeout_ms: 5_000,
        ignore_inhibitors: true,
    };

    assert!(
        !WprsClientState::is_immediate_request(&RecvType::Object(Request::IdleNotify(
            key_std.request(true)
        ))),
        "Request::IdleNotify must remain ordered."
    );

    // Duplicate `active: true` is idempotent (creates only one host proxy per seat).
    h.host.in_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(key_std.request(true))));
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(key_std.request(true))));
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_input.request(true),
        )));
    h.sync();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::GetIdleNotification {
                timeout_ms: 0,
                seat_id,
            },
            HostIdleNotifyLifecycleReq::GetInputIdleNotification {
                timeout_ms: 5_000,
                seat_id,
            },
        ]
    );
    assert_eq!(h.client.active_idle_notification_count(), 2);

    let proxy_std = h
        .host
        .in_proxies
        .iter()
        .find(|(t, ign, _, _)| *t == 0 && !*ign)
        .unwrap()
        .3
        .clone();
    let proxy_input = h
        .host
        .in_proxies
        .iter()
        .find(|(t, ign, _, _)| *t == 5_000 && *ign)
        .unwrap()
        .3
        .clone();

    // 2. `SessionLocked(true)` must NOT destroy host idle notification proxies,
    //    must still relay `idled`/`resumed`, and must still materialize new
    //    subscriptions created while locked.
    h.host.in_lifecycle.clear();
    h.client.set_session_locked(true);
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::SessionLocked(true)]);
    assert!(
        h.host.in_lifecycle.is_empty(),
        "SessionLocked(true) must NOT tear down ext_idle_notification_v1 proxies: {:?}",
        h.host.in_lifecycle
    );
    assert_eq!(h.client.active_idle_notification_count(), 2);

    proxy_std.idled();
    proxy_input.idled();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::IdleNotify(key_std.event(true)),
            Event::IdleNotify(key_input.event(true)),
        ]
    );

    proxy_std.resumed();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::IdleNotify(key_std.event(false))]
    );

    let key_while_locked = IdleNotifyKey {
        timeout_ms: 10_000,
        ignore_inhibitors: false,
    };
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_while_locked.request(true),
        )));
    h.sync();
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetIdleNotification {
            timeout_ms: 10_000,
            seat_id,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 3);

    h.client.set_session_locked(false);
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::SessionLocked(false)]);

    // 3. Unsubscribing destroys host proxy immediately; stale events on the
    //    destroyed proxy are ignored cleanly.
    h.host.in_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_std.request(false),
        )));
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_while_locked.request(false),
        )));
    h.sync();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 0,
                ignore_inhibitors: false,
                seat_id,
            },
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 10_000,
                ignore_inhibitors: false,
                seat_id,
            },
        ]
    );
    assert_eq!(h.client.active_idle_notification_count(), 1);
    proxy_std.idled();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 4. `WprsClientState::drop` destroys remaining `ext_idle_notification_v1`
    //    strictly BEFORE `ext_idle_notifier_v1.destroy` and `wl_seat.release`.
    h.host.in_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let notif_idx = host
        .in_lifecycle
        .iter()
        .position(|r| {
            *r == HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 5_000,
                ignore_inhibitors: true,
                seat_id,
            }
        })
        .expect("ext_idle_notification_v1.destroy must be sent on drop");
    let mgr_idx = host
        .in_lifecycle
        .iter()
        .position(|r| *r == HostIdleNotifyLifecycleReq::ManagerDestroy)
        .expect("ext_idle_notifier_v1.destroy must be sent on drop");
    let seat_idx = host
        .in_lifecycle
        .iter()
        .position(|r| *r == HostIdleNotifyLifecycleReq::SeatRelease(seat_id))
        .expect("wl_seat.release must be sent on drop");
    assert!(
        notif_idx < mgr_idx,
        "notification destroy must precede notifier destroy: {:?}",
        host.in_lifecycle
    );
    assert!(
        notif_idx < seat_idx,
        "notification destroy must precede wl_seat.release: {:?}",
        host.in_lifecycle
    );

    // 5. Host advertises v1 only: `ignore_inhibitors = true` gracefully falls
    //    back to `get_idle_notification` while still tagging events with the
    //    original `ignore_inhibitors = true` key.
    let mut h_v1 = ClientDndHarness::new_with_idle_notify(Some(1));
    assert_eq!(
        h_v1.client
            .globals
            .idle_notifier
            .as_ref()
            .map(crate::client::HostIdleNotifier::version),
        Some(1)
    );
    let seat_v1 = h_v1.host.seat.as_ref().unwrap().id().protocol_id();
    h_v1.host.in_lifecycle.clear();
    h_v1.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_input.request(true),
        )));
    h_v1.sync();
    assert_eq!(
        h_v1.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetIdleNotification {
            timeout_ms: 5_000,
            seat_id: seat_v1,
        }]
    );
    h_v1.host.in_proxies[0].3.idled();
    h_v1.host.in_proxies[0].3.resumed();
    h_v1.sync();
    assert_eq!(
        h_v1.drain_events(),
        vec![
            Event::IdleNotify(key_input.event(true)),
            Event::IdleNotify(key_input.event(false)),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_ext_idle_notify_missing_global_dynamic_churn_and_multi_seat_aggregation() {
    use wprs_proto::serialization::wayland::IdleNotifyKey;

    use super::HostIdleNotifyLifecycleReq;

    // 1. Missing global at startup is a clean no-op while retaining desired keys.
    let mut h = ClientDndHarness::new_with_idle_notify(None);
    let seat_1 = h.host.seat.as_ref().unwrap().id().protocol_id();
    let key = IdleNotifyKey {
        timeout_ms: 60_000,
        ignore_inhibitors: true,
    };

    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(key.request(true))));
    h.sync();
    assert!(h.host.in_lifecycle.is_empty());
    assert_eq!(h.client.active_idle_notification_count(), 0);

    // 2. Dynamic v2 global advertisement binds v2 and materializes immediately.
    h.publish_idle_notify_global(2);
    assert_eq!(
        h.client
            .globals
            .idle_notifier
            .as_ref()
            .map(crate::client::HostIdleNotifier::version),
        Some(2)
    );
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetInputIdleNotification {
            timeout_ms: 60_000,
            seat_id: seat_1,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 1);

    // Mark seat 1 idle -> single seat idles aggregate.
    h.host.in_proxies[0].3.idled();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);

    // 3. Adding a second (initially active) host seat while idle materializes
    //    seat 2 and transitions aggregate `idled -> resumed`!
    h.host.in_lifecycle.clear();
    let (seat_2_global, seat_2) = h.publish_extra_seat_global(7);
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetInputIdleNotification {
            timeout_ms: 60_000,
            seat_id: seat_2,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 2);
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);

    // 4. Seat 2 idles -> both seats now idle -> aggregate transitions `resumed -> idled`.
    let proxy_seat_1 = h
        .host
        .in_proxies
        .iter()
        .find(|(_, _, s, _)| *s == seat_1)
        .unwrap()
        .3
        .clone();
    let proxy_seat_2 = h
        .host
        .in_proxies
        .iter()
        .find(|(_, _, s, _)| *s == seat_2)
        .unwrap()
        .3
        .clone();
    proxy_seat_2.idled();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);

    // 5. Seat 2 resumes -> aggregate transitions `idled -> resumed`, leaving
    //    seat 1 idle and seat 2 active.
    proxy_seat_2.resumed();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);

    // 6. Removing active seat 2 destroys seat 2's notification strictly BEFORE
    //    `wl_seat.release`, leaving only idle seat 1 -> aggregate transitions
    //    `resumed -> idled`!
    h.host.in_lifecycle.clear();
    h.remove_extra_seat_global(seat_2_global);
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 60_000,
                ignore_inhibitors: true,
                seat_id: seat_2,
            },
            HostIdleNotifyLifecycleReq::SeatRelease(seat_2),
        ]
    );
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);
    assert_eq!(h.client.active_idle_notification_count(), 1);
    let _ = proxy_seat_1;

    // 7. Dynamic global removal destroys seat 1's notification strictly BEFORE
    //    notifier `destroy()`, emits `resumed`, and preserves desired key.
    h.host.in_lifecycle.clear();
    h.remove_idle_notify_global();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 60_000,
                ignore_inhibitors: true,
                seat_id: seat_1,
            },
            HostIdleNotifyLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);
    assert_eq!(h.client.active_idle_notification_count(), 0);

    // 8. Re-advertising the global at v1 gracefully falls back to
    //    `get_idle_notification` for the preserved `ignore_inhibitors = true` key.
    h.host.in_lifecycle.clear();
    h.publish_idle_notify_global(1);
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetIdleNotification {
            timeout_ms: 60_000,
            seat_id: seat_1,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 1);

    // 9. Removing the final seat while idle destroys its notification strictly
    //    BEFORE `wl_seat.release` and emits `resumed`.
    h.host.in_proxies[0].3.idled();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);

    h.host.in_lifecycle.clear();
    h.remove_seat_global();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 60_000,
                ignore_inhibitors: false,
                seat_id: seat_1,
            },
            HostIdleNotifyLifecycleReq::SeatRelease(seat_1),
        ]
    );
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);
    assert_eq!(h.client.active_idle_notification_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_zwp_tablet_v2_descriptor_buffering_filtering_lock_cursor_and_feedback_wire() {
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as server_ring;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as server_strip;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as server_pad;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as server_tool;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as server_tablet;
    use wayland_server::Resource;
    use wprs_proto::serialization::geometry::Point;
    use wprs_proto::serialization::tablet::TabletBusType;
    use wprs_proto::serialization::tablet::TabletButtonState;
    use wprs_proto::serialization::tablet::TabletCursorSurface;
    use wprs_proto::serialization::tablet::TabletDescriptor;
    use wprs_proto::serialization::tablet::TabletEvent;
    use wprs_proto::serialization::tablet::TabletFeedbackTarget;
    use wprs_proto::serialization::tablet::TabletPadDescriptor;
    use wprs_proto::serialization::tablet::TabletPadGroupDescriptor;
    use wprs_proto::serialization::tablet::TabletPadSource;
    use wprs_proto::serialization::tablet::TabletRequest;
    use wprs_proto::serialization::tablet::TabletToolCapability;
    use wprs_proto::serialization::tablet::TabletToolDescriptor;
    use wprs_proto::serialization::tablet::TabletToolType;
    use wprs_proto::serialization::wayland::ClientSurface;

    use super::HostTabletLifecycleReq;

    let mut h = ClientDndHarness::new_with_tablet(Some(2));
    assert_eq!(
        h.client
            .globals
            .tablet_manager
            .as_ref()
            .map(crate::client::tablet::HostTabletManager::version),
        Some(2)
    );
    assert_eq!(h.client.tablet.active_seat_count(), 1);
    assert_eq!(h.host.tablet_seats.len(), 1);

    // 1. Descriptor buffering until `done()`: nothing emitted before `done()`.
    let tablet = h.create_host_tablet(0);
    tablet.name("Intuos Pro".to_string());
    tablet.id(0x056a, 0x0357);
    tablet.path("/dev/input/event10".to_string());
    tablet.bustype(server_tablet::Bustype::Usb);
    h.sync();
    assert!(h.drain_events().is_empty());
    tablet.done();
    h.sync();
    let evs = h.drain_events();
    let tablet_id = match &evs[..] {
        [Event::Tablet(TabletEvent::TabletAdded { id, descriptor })] => {
            assert_eq!(
                descriptor,
                &TabletDescriptor {
                    name: Some("Intuos Pro".to_string()),
                    vid_pid: Some((0x056a, 0x0357)),
                    paths: vec!["/dev/input/event10".to_string()],
                    bustype: Some(TabletBusType::Usb),
                }
            );
            *id
        },
        other => panic!("Expected single TabletAdded event, got {other:?}"),
    };

    let tool = h.create_host_tablet_tool(0);
    tool._type(server_tool::Type::Pen);
    tool.hardware_serial(0x1111, 0x2222);
    tool.hardware_id_wacom(0, 0x802);
    tool.capability(server_tool::Capability::Pressure);
    tool.capability(server_tool::Capability::Tilt);
    h.sync();
    assert!(h.drain_events().is_empty());
    tool.done();
    h.sync();
    let evs = h.drain_events();
    let tool_id = match &evs[..] {
        [Event::Tablet(TabletEvent::ToolAdded { id, descriptor })] => {
            assert_eq!(
                descriptor,
                &TabletToolDescriptor {
                    tool_type: Some(TabletToolType::Pen),
                    hardware_serial: Some((0x1111u64 << 32) | 0x2222),
                    hardware_id_wacom: Some(0x802),
                    capabilities: vec![TabletToolCapability::Pressure, TabletToolCapability::Tilt,],
                }
            );
            *id
        },
        other => panic!("Expected single ToolAdded event, got {other:?}"),
    };

    // Pad: send `pad.done()` BEFORE `group.done()` to verify both-done gating!
    let (pad, group, ring, strip, dial) = h.create_host_tablet_pad(0, true);
    let dial = dial.expect("v2 tablet seat must create dial");
    let mut btn_bytes = Vec::new();
    btn_bytes.extend_from_slice(&0u32.to_ne_bytes());
    btn_bytes.extend_from_slice(&1u32.to_ne_bytes());
    group.buttons(btn_bytes);
    group.modes(2);
    pad.path("/dev/input/event11".to_string());
    pad.buttons(4);
    pad.done();
    h.sync();
    assert!(h.drain_events().is_empty());
    group.done();
    h.sync();
    let evs = h.drain_events();
    let pad_id = match &evs[..] {
        [Event::Tablet(TabletEvent::PadAdded { id, descriptor })] => {
            assert_eq!(
                descriptor,
                &TabletPadDescriptor {
                    paths: vec!["/dev/input/event11".to_string()],
                    buttons: Some(4),
                    groups: vec![TabletPadGroupDescriptor {
                        buttons: vec![0, 1],
                        rings: 1,
                        strips: 1,
                        dials: 1,
                        modes: Some(2),
                    }],
                }
            );
            *id
        },
        other => panic!("Expected single PadAdded event, got {other:?}"),
    };

    // 2. Non-remote surface filtering: create a host wl_surface NOT in
    //    `object_bimap` (like an internal cursor/host surface) and send full
    //    stylus + pad sequences -> ZERO wire events (no empty frames!).
    let _unmapped_local = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unmapped_host = h.host.surfaces.last().unwrap().clone();
    tool.proximity_in(10, &tablet, &unmapped_host);
    tool.motion(50.0, 60.0);
    tool.down(11);
    tool.pressure(30000);
    tool.frame(100);
    tool.up();
    tool.proximity_out();
    tool.frame(101);
    pad.enter(12, &tablet, &unmapped_host);
    ring.source(server_ring::Source::Finger);
    ring.angle(45.0);
    ring.frame(102);
    pad.leave(13, &unmapped_host);
    h.sync();
    assert!(h.drain_events().is_empty());

    // 3. Remote surface forwarding + last_implicit_grab_serial on down/button.
    let remote_surf = h.create_remote_surface(1, 500);
    tool.proximity_in(20, &tablet, &remote_surf);
    tool.motion(12.5, 34.25);
    tool.down(21);
    tool.pressure(40000);
    tool.button(22, 0x14b, server_tool::ButtonState::Pressed);
    tool.frame(200);
    pad.enter(30, &tablet, &remote_surf);
    group.mode_switch(201, 31, 1);
    pad.button(202, 0, server_pad::ButtonState::Pressed);
    ring.source(server_ring::Source::Finger);
    ring.angle(90.0);
    ring.frame(203);
    strip.source(server_strip::Source::Finger);
    strip.position(12345);
    strip.frame(204);
    dial.delta(120);
    dial.frame(205);
    h.sync();
    assert_eq!(h.client.input.last_implicit_grab_serial, Some(22));
    let evs = h.drain_events();
    assert_eq!(
        evs,
        vec![
            Event::Tablet(TabletEvent::ToolProximityIn {
                tool: tool_id,
                tablet: tablet_id,
                surface_id: WlSurfaceId(500),
                serial: 20,
            }),
            Event::Tablet(TabletEvent::ToolMotion {
                tool: tool_id,
                position: Point { x: 12.5, y: 34.25 },
            }),
            Event::Tablet(TabletEvent::ToolDown {
                tool: tool_id,
                serial: 21,
            }),
            Event::Tablet(TabletEvent::ToolPressure {
                tool: tool_id,
                pressure: 40000,
            }),
            Event::Tablet(TabletEvent::ToolButton {
                tool: tool_id,
                serial: Some(22),
                button: 0x14b,
                state: TabletButtonState::Pressed,
            }),
            Event::Tablet(TabletEvent::ToolFrame {
                tool: tool_id,
                time: 200,
            }),
            Event::Tablet(TabletEvent::PadEnter {
                pad: pad_id,
                tablet: tablet_id,
                surface_id: WlSurfaceId(500),
                serial: 30,
            }),
            Event::Tablet(TabletEvent::PadGroupModeSwitch {
                pad: pad_id,
                group: 0,
                time: 201,
                serial: 31,
                mode: 1,
            }),
            Event::Tablet(TabletEvent::PadButton {
                pad: pad_id,
                time: 202,
                button: 0,
                state: TabletButtonState::Pressed,
            }),
            Event::Tablet(TabletEvent::PadRingSource {
                pad: pad_id,
                group: 0,
                ring: 0,
                source: TabletPadSource::Finger,
            }),
            Event::Tablet(TabletEvent::PadRingAngle {
                pad: pad_id,
                group: 0,
                ring: 0,
                degrees: 90.0,
            }),
            Event::Tablet(TabletEvent::PadRingFrame {
                pad: pad_id,
                group: 0,
                ring: 0,
                time: 203,
            }),
            Event::Tablet(TabletEvent::PadStripSource {
                pad: pad_id,
                group: 0,
                strip: 0,
                source: TabletPadSource::Finger,
            }),
            Event::Tablet(TabletEvent::PadStripPosition {
                pad: pad_id,
                group: 0,
                strip: 0,
                position: 12345,
            }),
            Event::Tablet(TabletEvent::PadStripFrame {
                pad: pad_id,
                group: 0,
                strip: 0,
                time: 204,
            }),
            Event::Tablet(TabletEvent::PadDialDelta {
                pad: pad_id,
                group: 0,
                dial: 0,
                value120: 120,
            }),
            Event::Tablet(TabletEvent::PadDialFrame {
                pad: pad_id,
                group: 0,
                dial: 0,
                time: 205,
            }),
        ]
    );

    // 4. Forward SetCursor (surface + hide) and SetFeedback (button/ring/strip/dial)
    //    and reject interior NUL bytes without panicking.
    let cursor_host = h.create_remote_surface(1, 501);
    h.host.tablet_lifecycle.clear();
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetCursor {
            tool: tool_id,
            serial: 20,
            cursor: Some(TabletCursorSurface {
                surface: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(501),
                },
                hotspot: Point { x: 4, y: 7 },
            }),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetCursor {
            tool: tool_id,
            serial: 20,
            cursor: None,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "Undo".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "bad\0nul".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Ring { group: 0, ring: 0 },
            description: "Zoom".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Strip { group: 0, strip: 0 },
            description: "Opacity".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Dial { group: 0, dial: 0 },
            description: "Rotate".to_string(),
            serial: 31,
        },
    )));
    h.sync();
    assert_eq!(
        h.host.tablet_lifecycle,
        vec![
            HostTabletLifecycleReq::ToolSetCursor {
                serial: 20,
                surface_id: Some(cursor_host.id().protocol_id()),
                hotspot_x: 4,
                hotspot_y: 7,
            },
            HostTabletLifecycleReq::ToolSetCursor {
                serial: 20,
                surface_id: None,
                hotspot_x: 0,
                hotspot_y: 0,
            },
            HostTabletLifecycleReq::PadSetFeedback {
                button: 0,
                description: "Undo".to_string(),
                serial: 31,
            },
            HostTabletLifecycleReq::RingSetFeedback {
                description: "Zoom".to_string(),
                serial: 31,
            },
            HostTabletLifecycleReq::StripSetFeedback {
                description: "Opacity".to_string(),
                serial: 31,
            },
            HostTabletLifecycleReq::DialSetFeedback {
                description: "Rotate".to_string(),
                serial: 31,
            },
        ]
    );

    // 5. SessionLocked(true) cleanly tears down active stylus + pad focus while
    //    keeping devices alive, and suppresses live input until unlock.
    h.client.set_session_locked(true);
    let lock_evs = h.drain_events();
    assert_eq!(lock_evs[0], Event::SessionLocked(true));
    assert!(lock_evs.contains(&Event::Tablet(TabletEvent::ToolUp { tool: tool_id })));
    assert!(
        lock_evs.contains(&Event::Tablet(TabletEvent::ToolProximityOut {
            tool: tool_id,
        }))
    );
    assert!(lock_evs.contains(&Event::Tablet(TabletEvent::PadRingStop {
        pad: pad_id,
        group: 0,
        ring: 0,
    })));
    assert!(lock_evs.contains(&Event::Tablet(TabletEvent::PadStripStop {
        pad: pad_id,
        group: 0,
        strip: 0,
    })));
    assert!(lock_evs.contains(&Event::Tablet(TabletEvent::PadLeave {
        pad: pad_id,
        serial: None,
    })));
    // Suppressed input while locked emits nothing.
    tool.proximity_in(40, &tablet, &remote_surf);
    tool.frame(300);
    h.sync();
    assert!(h.drain_events().is_empty());

    h.client.set_session_locked(false);
    let _ = h.drain_events();

    // 6. Host `pad.removed()` destroys ring/strip/dial -> group -> pad strictly
    //    in child-before-parent order and emits `PadRemoved`.
    h.host.tablet_lifecycle.clear();
    pad.removed();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Tablet(TabletEvent::PadRemoved(pad_id))]
    );
    let ring_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::RingDestroy)
        .expect("ring.destroy expected");
    let strip_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::StripDestroy)
        .expect("strip.destroy expected");
    let dial_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::DialDestroy)
        .expect("dial.destroy expected");
    let group_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::GroupDestroy)
        .expect("group.destroy expected");
    let pad_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::PadDestroy)
        .expect("pad.destroy expected");
    assert!(ring_d < group_d && strip_d < group_d && dial_d < group_d);
    assert!(group_d < pad_d);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_zwp_tablet_v2_missing_global_dynamic_churn_and_raii_drop_ordering_wire() {
    use wprs_proto::serialization::tablet::TabletEvent;
    use wprs_proto::serialization::tablet::TabletFeedbackTarget;
    use wprs_proto::serialization::tablet::TabletPadId;
    use wprs_proto::serialization::tablet::TabletRequest;
    use wprs_proto::serialization::tablet::TabletToolId;

    use super::HostTabletLifecycleReq;

    // 1. Missing host global is a graceful no-op.
    let mut h = ClientDndHarness::new_with_tablet(None);
    assert!(h.client.globals.tablet_manager.is_none());
    assert_eq!(h.client.tablet.active_seat_count(), 0);
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetCursor {
            tool: TabletToolId(1),
            serial: 1,
            cursor: None,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: TabletPadId(1),
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "noop".to_string(),
            serial: 1,
        },
    )));
    h.sync();
    assert!(h.host.tablet_lifecycle.is_empty());

    // 2. Dynamic global publish attaches a tablet seat to existing host seat.
    h.publish_tablet_global(2);
    assert_eq!(h.client.tablet.active_seat_count(), 1);
    assert_eq!(h.host.tablet_seats.len(), 1);

    let t1 = h.create_host_tablet(0);
    t1.done();
    let tool1 = h.create_host_tablet_tool(0);
    tool1.done();
    let (pad1, group1, _ring1, _strip1, _dial1) = h.create_host_tablet_pad(0, true);
    group1.done();
    pad1.done();
    h.sync();
    let _ = h.drain_events();

    // 3. Dynamic global removal emits PadRemoved -> ToolRemoved -> TabletRemoved
    //    and destroys ring/strip/dial -> group -> pad, tool, tablet -> tablet_seat
    //    strictly BEFORE zwp_tablet_manager_v2.destroy().
    h.host.tablet_lifecycle.clear();
    h.remove_tablet_global();
    assert_eq!(h.client.tablet.active_seat_count(), 0);
    let evs = h.drain_events();
    assert_eq!(evs.len(), 3);
    assert!(matches!(evs[0], Event::Tablet(TabletEvent::PadRemoved(_))));
    assert!(matches!(evs[1], Event::Tablet(TabletEvent::ToolRemoved(_))));
    assert!(matches!(
        evs[2],
        Event::Tablet(TabletEvent::TabletRemoved(_))
    ));
    let pos = |req: &HostTabletLifecycleReq| {
        h.host
            .tablet_lifecycle
            .iter()
            .position(|r| r == req)
            .unwrap_or_else(|| panic!("Missing {req:?} in {:?}", h.host.tablet_lifecycle))
    };
    let ring_d = pos(&HostTabletLifecycleReq::RingDestroy);
    let strip_d = pos(&HostTabletLifecycleReq::StripDestroy);
    let dial_d = pos(&HostTabletLifecycleReq::DialDestroy);
    let group_d = pos(&HostTabletLifecycleReq::GroupDestroy);
    let pad_d = pos(&HostTabletLifecycleReq::PadDestroy);
    let tool_d = pos(&HostTabletLifecycleReq::ToolDestroy);
    let tablet_d = pos(&HostTabletLifecycleReq::TabletDestroy);
    let tseat_d = pos(&HostTabletLifecycleReq::TabletSeatDestroy);
    let mgr_d = pos(&HostTabletLifecycleReq::ManagerDestroy);
    assert!(ring_d < group_d && strip_d < group_d && dial_d < group_d);
    assert!(group_d < pad_d);
    assert!(pad_d < tseat_d && tool_d < tseat_d && tablet_d < tseat_d);
    assert!(tseat_d < mgr_d);

    // 4. Re-publish global + add extra seat; removing the extra seat destroys
    //    its tablet children -> tablet_seat strictly BEFORE wl_seat.release().
    h.host.tablet_seats.clear();
    h.publish_tablet_global(2);
    let (extra_seat_global, extra_seat_id) = h.publish_extra_seat_global(7);
    assert_eq!(h.client.tablet.active_seat_count(), 2);
    let extra_idx = h
        .host
        .tablet_seats
        .iter()
        .position(|(sid, _)| *sid == extra_seat_id)
        .expect("extra seat must get a tablet_seat");
    let t2 = h.create_host_tablet(extra_idx);
    t2.done();
    let (pad2, group2, _r2, _s2, _d2) = h.create_host_tablet_pad(extra_idx, true);
    group2.done();
    pad2.done();
    h.sync();
    let _ = h.drain_events();

    h.host.tablet_lifecycle.clear();
    h.remove_extra_seat_global(extra_seat_global);
    assert_eq!(h.client.tablet.active_seat_count(), 1);
    let evs = h.drain_events();
    assert_eq!(evs.len(), 2);
    assert!(matches!(evs[0], Event::Tablet(TabletEvent::PadRemoved(_))));
    assert!(matches!(
        evs[1],
        Event::Tablet(TabletEvent::TabletRemoved(_))
    ));
    let pad_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::PadDestroy)
        .unwrap();
    let tablet_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::TabletDestroy)
        .unwrap();
    let tseat_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::TabletSeatDestroy)
        .unwrap();
    let seat_rel = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::SeatRelease(extra_seat_id))
        .unwrap();
    assert!(pad_d < tseat_d && tablet_d < tseat_d && tseat_d < seat_rel);

    // 5. `WprsClientState::drop` destroys all remaining tablet children ->
    //    tablet_seat strictly BEFORE `wl_seat.release()` AND BEFORE
    //    `zwp_tablet_manager_v2.destroy()`.
    let seat0_idx = h
        .host
        .tablet_seats
        .iter()
        .position(|(sid, _)| *sid != extra_seat_id)
        .unwrap();
    let seat0_id = h.host.tablet_seats[seat0_idx].0;
    let t3 = h.create_host_tablet(seat0_idx);
    t3.done();
    let tool3 = h.create_host_tablet_tool(seat0_idx);
    tool3.done();
    let (pad3, group3, _r3, _s3, _d3) = h.create_host_tablet_pad(seat0_idx, true);
    group3.done();
    pad3.done();
    h.sync();
    h.host.tablet_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let pos_drop = |req: &HostTabletLifecycleReq| {
        host.tablet_lifecycle
            .iter()
            .position(|r| r == req)
            .unwrap_or_else(|| panic!("Missing {req:?} on drop in {:?}", host.tablet_lifecycle))
    };
    let ring_d = pos_drop(&HostTabletLifecycleReq::RingDestroy);
    let group_d = pos_drop(&HostTabletLifecycleReq::GroupDestroy);
    let pad_d = pos_drop(&HostTabletLifecycleReq::PadDestroy);
    let tool_d = pos_drop(&HostTabletLifecycleReq::ToolDestroy);
    let tablet_d = pos_drop(&HostTabletLifecycleReq::TabletDestroy);
    let tseat_d = pos_drop(&HostTabletLifecycleReq::TabletSeatDestroy);
    let seat_rel = pos_drop(&HostTabletLifecycleReq::SeatRelease(seat0_id));
    let mgr_d = pos_drop(&HostTabletLifecycleReq::ManagerDestroy);
    assert!(ring_d < group_d && group_d < pad_d);
    assert!(pad_d < tseat_d && tool_d < tseat_d && tablet_d < tseat_d);
    assert!(tseat_d < seat_rel);
    assert!(tseat_d < mgr_d);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_warp_forwarding_focus_preference_lock_guards_and_drop() {
    use wayland_server::protocol::wl_seat as server_seat;
    use wprs_proto::serialization::geometry::Point;
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::PointerWarpRequest;

    use super::HostPointerWarpReq;
    use super::HostXdgReq;

    let mut h = ClientDndHarness::new_with_pointer_warp(true);
    let surf_a = h.create_remote_surface(1, 1040);
    let surf_b = h.create_remote_surface(1, 1041);
    let proto_a = surf_a.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1040),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1041),
    };
    let cs_unknown = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1042),
    };
    let ptr0 = h.host.pointer.clone().expect("seat0 must bind wl_pointer");
    let seat0 = h.host.seat.clone().expect("seat0 must bind wl_seat");
    let ptr0_id = ptr0.id().protocol_id();
    h.host.pw_reqs.clear();
    h.host.xdg_reqs.clear();

    // 1. `Request::PointerWarp` stays ordered through `dispatch_ordered_request`
    //    so warps never race ahead of surface creation/destruction, and forwards
    //    without issuing an unsolicited `wl_surface.commit()`.
    let warp_req = PointerWarpRequest {
        surface: cs_a,
        position: Point { x: 42.5, y: 19.25 },
        serial: 700,
    };
    assert!(
        !WprsClientState::is_immediate_request(&RecvType::Object(Request::PointerWarp(warp_req))),
        "Request::PointerWarp must stay ordered with surface create/destroy."
    );
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(warp_req)));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![HostPointerWarpReq::Warp {
            surface_id: proto_a,
            pointer_id: ptr0_id,
            x: 42.5,
            y: 19.25,
            serial: 700,
        }]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Pointer warp must not issue an unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );

    // 2. Multi-seat preference: when a second host seat's pointer has entered
    //    `surf_a`, warps targeting `surf_a` (or same-client `surf_b`) prefer
    //    that seat's `wl_pointer` over seat 0's pointer.
    let (_seat1_global, _seat1_id) = h.publish_extra_seat_global(7);
    let seat1 = h.host.seat.clone().expect("seat1 must bind wl_seat");
    let ptr1 = h.host.pointer.clone().expect("seat1 must bind wl_pointer");
    let ptr1_id = ptr1.id().protocol_id();
    assert_ne!(ptr0_id, ptr1_id);
    let host_surf_a = h
        .host
        .surfaces
        .iter()
        .find(|s| s.id().protocol_id() == proto_a)
        .expect("host wl_surface for surf_a must exist")
        .clone();
    ptr1.enter(808, &host_surf_a, 10.0, 20.0);
    ptr1.frame();
    h.sync();
    h.host.pw_reqs.clear();

    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 11.5, y: 22.5 },
            serial: 808,
        })));
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_b,
            position: Point { x: 33.0, y: 44.0 },
            serial: 808,
        })));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![
            HostPointerWarpReq::Warp {
                surface_id: proto_a,
                pointer_id: ptr1_id,
                x: 11.5,
                y: 22.5,
                serial: 808,
            },
            HostPointerWarpReq::Warp {
                surface_id: proto_b,
                pointer_id: ptr1_id,
                x: 33.0,
                y: 44.0,
                serial: 808,
            },
        ]
    );

    // 3. `SessionLocked(true)` suppresses warps; `SessionLocked(false)` resumes
    //    without replay.
    h.host.pw_reqs.clear();
    h.client.set_session_locked(true);
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 5.0, y: 6.0 },
            serial: 808,
        })));
    h.sync();
    assert!(
        h.host.pw_reqs.is_empty(),
        "Host pointer warp must be suppressed while SessionLocked(true): {:?}",
        h.host.pw_reqs
    );

    h.client.set_session_locked(false);
    h.sync();
    assert!(
        h.host.pw_reqs.is_empty(),
        "Unlocking must not replay suppressed pointer warps: {:?}",
        h.host.pw_reqs
    );
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 7.5, y: 8.5 },
            serial: 808,
        })));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![HostPointerWarpReq::Warp {
            surface_id: proto_a,
            pointer_id: ptr1_id,
            x: 7.5,
            y: 8.5,
            serial: 808,
        }]
    );

    // 4. Non-finite coordinates, unknown surface, and destroyed surface are
    //    clean no-ops without passing a dead proxy.
    h.host.pw_reqs.clear();
    for (x, y) in [
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (f64::NEG_INFINITY, 0.0),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
                surface: cs_a,
                position: Point { x, y },
                serial: 808,
            })));
    }
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_unknown,
            position: Point { x: 1.0, y: 2.0 },
            serial: 808,
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 1.0, y: 2.0 },
            serial: 808,
        })));
    h.sync();
    assert!(
        h.host.pw_reqs.is_empty(),
        "Non-finite/unknown/destroyed surface warps must be ignored: {:?}",
        h.host.pw_reqs
    );

    // 5. Removing pointer capability from every host seat degrades cleanly to a
    //    no-op when no live host `wl_pointer` exists.
    seat0.capabilities(server_seat::Capability::Keyboard);
    seat1.capabilities(server_seat::Capability::Keyboard);
    h.sync();
    h.host.pw_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_b,
            position: Point { x: 9.0, y: 10.0 },
            serial: 808,
        })));
    h.sync();
    assert!(
        h.host.pw_reqs.is_empty(),
        "Warp with zero live host wl_pointer must be a clean no-op: {:?}",
        h.host.pw_reqs
    );

    // 6. `WprsClientState::drop` sends `wp_pointer_warp_v1.destroy` via RAII.
    h.host.pw_reqs.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.pw_reqs, vec![HostPointerWarpReq::Destroy]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_warp_missing_global_and_dynamic_global_lifecycle() {
    use wprs_proto::serialization::geometry::Point;
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::PointerWarpRequest;

    use super::HostPointerWarpReq;

    // 1. Missing global at startup is a clean no-op.
    let mut h = ClientDndHarness::new_with_pointer_warp(false);
    let surf_a = h.create_remote_surface(1, 1045);
    let proto_a = surf_a.id().protocol_id();
    let ptr0_id = h
        .host
        .pointer
        .as_ref()
        .expect("seat0 must bind wl_pointer")
        .id()
        .protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1045),
    };
    assert!(h.client.globals.pointer_warp_manager.is_none());
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 10.0, y: 20.0 },
            serial: 900,
        })));
    h.sync();
    assert!(h.host.pw_reqs.is_empty());

    // 2. Dynamic global advertisement binds v1 and enables forwarding.
    h.publish_pointer_warp_global();
    assert!(h.client.globals.pointer_warp_manager.is_some());
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 10.0, y: 20.0 },
            serial: 900,
        })));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![HostPointerWarpReq::Warp {
            surface_id: proto_a,
            pointer_id: ptr0_id,
            x: 10.0,
            y: 20.0,
            serial: 900,
        }]
    );

    // 3. Dynamic global removal destroys the proxy via RAII and returns to no-op.
    h.host.pw_reqs.clear();
    h.remove_pointer_warp_global();
    assert!(h.client.globals.pointer_warp_manager.is_none());
    assert_eq!(h.host.pw_reqs, vec![HostPointerWarpReq::Destroy]);

    h.host.pw_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 15.0, y: 25.0 },
            serial: 901,
        })));
    h.sync();
    assert!(h.host.pw_reqs.is_empty());

    // 4. Re-advertising binds cleanly again and resumes forwarding.
    h.publish_pointer_warp_global();
    assert!(h.client.globals.pointer_warp_manager.is_some());
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 30.25, y: 40.75 },
            serial: 902,
        })));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![HostPointerWarpReq::Warp {
            surface_id: proto_a,
            pointer_id: ptr0_id,
            x: 30.25,
            y: 40.75,
            serial: 902,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_wl_fixes_destroy_registry_order_and_silence_on_drop() {
    use super::HostFixesLifecycleReq;

    let mut h = ClientDndHarness::new_with_fixes(true, true);
    assert_eq!(
        h.host.fixes_lifecycle,
        vec![HostFixesLifecycleReq::Bind(1)],
        "wprsc must bind wl_fixes at version 1 exactly once."
    );
    let registry = h.client.globals.registry_state.registry().clone();
    assert_eq!(
        registry.id(),
        h.global_list_registry_id,
        "RegistryState::registry() and GlobalList::registry() must share the exact same ObjectId."
    );
    let registry_proto_id = registry.id().protocol_id();
    let seat0_id = h
        .host
        .seat
        .as_ref()
        .expect("seat0 must bind wl_seat")
        .id()
        .protocol_id();
    let surf = h.create_remote_surface(1, 1050);
    let surf_proto_id = surf.id().protocol_id();
    assert_eq!(h.server_object_count("wl_registry"), 1);
    assert_eq!(h.server_object_count("wl_fixes"), 1);

    h.host.fixes_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;

    // Dropping `WprsClientState` destroys child proxies, releases seats,
    // destroys manager globals and surfaces, then destroys `wl_registry` via
    // `wl_fixes.destroy_registry` strictly before `wl_fixes.destroy` and
    // flushes `conn` automatically.
    drop(client);
    assert!(
        !registry.is_alive(),
        "Host wl_registry client proxy must be dead immediately after WprsClientState::drop."
    );

    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let pos = |ev: HostFixesLifecycleReq| {
        host.fixes_lifecycle
            .iter()
            .position(|e| *e == ev)
            .unwrap_or_else(|| panic!("Missing {ev:?} in {:?}", host.fixes_lifecycle))
    };
    let seat_rel = pos(HostFixesLifecycleReq::SeatRelease(seat0_id));
    let pw_d = pos(HostFixesLifecycleReq::PointerWarpDestroy);
    let surf_d = pos(HostFixesLifecycleReq::WlSurfaceDestroy(surf_proto_id));
    let reg_d = pos(HostFixesLifecycleReq::DestroyRegistry(registry_proto_id));
    let fixes_d = pos(HostFixesLifecycleReq::Destroy);

    assert!(
        seat_rel < reg_d && pw_d < reg_d && surf_d < reg_d,
        "Seat release, manager destroy, and surface destroy must strictly precede wl_fixes.destroy_registry: {:?}",
        host.fixes_lifecycle
    );
    assert!(
        reg_d < fixes_d,
        "wl_fixes.destroy_registry must strictly precede wl_fixes.destroy: {:?}",
        host.fixes_lifecycle
    );

    // Server-side `wl_registry` and `wl_fixes` are both destroyed while the
    // Wayland connection remains open with zero protocol errors.
    let server_client = host.client.as_ref().unwrap();
    let mut reg_count = 0;
    let mut fixes_count = 0;
    display
        .handle()
        .backend_handle()
        .with_all_objects_for(server_client.id(), |obj| match obj.interface().name {
            "wl_registry" => reg_count += 1,
            "wl_fixes" => fixes_count += 1,
            _ => {},
        })
        .unwrap();
    assert_eq!(reg_count, 0);
    assert_eq!(fixes_count, 0);

    // Publishing and removing a global while `conn` is still open produces
    // zero protocol errors.
    let extra = display
        .handle()
        .create_global::<super::MockHostState, wayland_server::protocol::wl_output::WlOutput, u32>(
            4, 99,
        );
    display.flush_clients().unwrap();
    display
        .handle()
        .remove_global::<super::MockHostState>(extra);
    display.flush_clients().unwrap();
    if let Some(guard) = conn.prepare_read() {
        let _ = guard.read();
    }
    assert!(
        conn.protocol_error().is_none(),
        "Host connection must have zero protocol errors after WprsClientState::drop."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_wl_fixes_missing_global_and_dynamic_lifecycle() {
    use super::HostFixesLifecycleReq;

    // 1. Missing `wl_fixes` global degrades cleanly to a no-op on drop.
    let h_missing = ClientDndHarness::new_with_fixes(false, false);
    assert!(h_missing.host.fixes_lifecycle.is_empty());
    assert_eq!(h_missing.server_object_count("wl_registry"), 1);
    assert_eq!(h_missing.server_object_count("wl_fixes"), 0);
    let missing_registry = h_missing.client.globals.registry_state.registry().clone();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_missing;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert!(
        !host.fixes_lifecycle.iter().any(|ev| matches!(
            ev,
            HostFixesLifecycleReq::Bind(_)
                | HostFixesLifecycleReq::DestroyRegistry(_)
                | HostFixesLifecycleReq::Destroy
        )),
        "Missing wl_fixes must emit zero wl_fixes requests: {:?}",
        host.fixes_lifecycle
    );
    assert!(missing_registry.is_alive());
    assert!(conn.protocol_error().is_none());

    // 2. Dynamic `wl_fixes` advertisement after startup binds v1 and destroys
    //    `wl_registry` cleanly on drop.
    let mut h_late = ClientDndHarness::new_with_fixes(false, false);
    assert_eq!(h_late.server_object_count("wl_fixes"), 0);
    h_late.publish_fixes_global();
    assert_eq!(
        h_late.host.fixes_lifecycle,
        vec![HostFixesLifecycleReq::Bind(1)]
    );
    assert_eq!(h_late.server_object_count("wl_fixes"), 1);
    let late_reg = h_late.client.globals.registry_state.registry().clone();
    let late_reg_id = late_reg.id().protocol_id();
    h_late.host.fixes_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_late;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let reg_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::DestroyRegistry(late_reg_id))
        .expect("Dynamic wl_fixes must send destroy_registry on drop.");
    let fixes_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::Destroy)
        .expect("Dynamic wl_fixes must send wl_fixes.destroy on drop.");
    assert!(reg_d < fixes_d);
    assert!(!late_reg.is_alive());
    assert!(conn.protocol_error().is_none());

    // 3. Dynamic global removal after bind still destroys `wl_registry` cleanly
    //    via the already-bound live `wl_fixes` object on drop.
    let mut h_removed = ClientDndHarness::new_with_fixes(true, false);
    h_removed.remove_fixes_global();
    let removed_reg = h_removed.client.globals.registry_state.registry().clone();
    let removed_reg_id = removed_reg.id().protocol_id();
    h_removed.host.fixes_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_removed;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let reg_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::DestroyRegistry(removed_reg_id))
        .expect("Bound wl_fixes must still send destroy_registry after global_remove.");
    let fixes_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::Destroy)
        .expect("Bound wl_fixes must still send wl_fixes.destroy after global_remove.");
    assert!(reg_d < fixes_d);
    assert!(!removed_reg.is_alive());
    assert!(conn.protocol_error().is_none());

    // 4. Dynamic remove followed by re-add still tears down `wl_registry`
    //    cleanly on drop with zero protocol errors.
    let mut h_readd = ClientDndHarness::new_with_fixes(true, false);
    h_readd.remove_fixes_global();
    h_readd.publish_fixes_global();
    let readd_reg = h_readd.client.globals.registry_state.registry().clone();
    let readd_reg_id = readd_reg.id().protocol_id();
    h_readd.host.fixes_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_readd;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let reg_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::DestroyRegistry(readd_reg_id))
        .expect("Re-added wl_fixes lifecycle must send destroy_registry on drop.");
    let fixes_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::Destroy)
        .expect("Re-added wl_fixes lifecycle must send wl_fixes.destroy on drop.");
    assert!(reg_d < fixes_d);
    assert!(!readd_reg.is_alive());
    assert!(conn.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_dialog_v1_create_live_toggle_destroy_order_and_drop_wire() {
    use wprs_proto::serialization::xdg_shell::DialogHint;

    use super::HostXdgDialogLifecycleReq;

    let mut h = ClientDndHarness::new_with_xdg_dialog(true, true);
    assert!(h.client.globals.xdg_dialog_manager.is_some());
    assert_eq!(
        h.host.xdg_dialog_bind_count, 1,
        "HostXdgWmDialog::bind must reuse XdgShell's bound proxy without a duplicate bind."
    );

    let client_id = ClientId(1);
    let sid_parent = WlSurfaceId(2400);
    let sid_modal = WlSurfaceId(2401);
    let sid_modeless = WlSurfaceId(2402);

    // 1. Create parent toplevel (non-dialog): lazy allocation emits zero
    //    `get_xdg_dialog` requests.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_parent,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_parent,
                Some(wayland::Role::XdgToplevel(Default::default())),
            )),
        })));
    h.sync();
    let proto_parent = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_parent)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_parent)]
    );

    // 2. Create child modal dialog: `set_parent` -> `get_xdg_dialog` ->
    //    `set_modal` must arrive strictly before the initial `wl_surface.commit()`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modal,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_modal,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(wayland::ClientSurface {
                        client: client_id,
                        surface: sid_parent,
                    }),
                    dialog_hint: DialogHint::Modal,
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    let proto_modal = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_modal)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_modal,
                parent_surface_id: Some(proto_parent),
            },
            HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal),
            HostXdgDialogLifecycleReq::SetModal(proto_modal),
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_modal),
        ]
    );

    // 3. Create modeless dialog without parent: `get_xdg_dialog` still arrives
    //    before initial commit without calling `set_modal`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modeless,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_modeless,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    dialog_hint: DialogHint::Dialog,
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    let proto_modeless = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_modeless)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::GetXdgDialog(proto_modeless),
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_modeless),
        ]
    );

    // 4. Live `SetDialogHint` transitions apply immediately with zero
    //    unsolicited `wl_surface.commit()` and deduplicate repeats (including
    //    subsequent commits with the same hint).
    h.host.xdg_dialog_lifecycle.clear();
    for payload in [
        ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        ToplevelRequestPayload::SetDialogHint(DialogHint::None),
        ToplevelRequestPayload::SetDialogHint(DialogHint::None),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid_modal,
                },
                payload,
            })));
    }
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::UnsetModal(proto_modal),
            HostXdgDialogLifecycleReq::SetModal(proto_modal),
            HostXdgDialogLifecycleReq::DialogDestroy(proto_modal),
            HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal),
            HostXdgDialogLifecycleReq::SetModal(proto_modal),
        ]
    );

    // Subsequent commit carrying matching `DialogHint::Modal` sends no extra
    // dialog requests.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modal,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_modal,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(wayland::ClientSurface {
                        client: client_id,
                        surface: sid_parent,
                    }),
                    dialog_hint: DialogHint::Modal,
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    assert!(
        !h.host.xdg_dialog_lifecycle.iter().any(|req| matches!(
            req,
            HostXdgDialogLifecycleReq::GetXdgDialog(_)
                | HostXdgDialogLifecycleReq::SetModal(_)
                | HostXdgDialogLifecycleReq::UnsetModal(_)
                | HostXdgDialogLifecycleReq::DialogDestroy(_)
        )),
        "Subsequent commit with unchanged dialog_hint must emit no dialog requests: {:?}",
        h.host.xdg_dialog_lifecycle
    );

    // 5. Destroying a single toplevel destroys `xdg_dialog_v1` strictly BEFORE
    //    `xdg_toplevel.destroy` and `wl_surface.destroy`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modeless,
            },
            payload: ToplevelRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::DialogDestroy(proto_modeless),
            HostXdgDialogLifecycleReq::ToplevelDestroy(proto_modeless),
            HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_modeless),
        ]
    );

    // 6. Dropping `WprsClientState` destroys every live `xdg_dialog_v1`
    //    strictly BEFORE `xdg_wm_dialog_v1.destroy`, `xdg_toplevel.destroy`,
    //    `wl_surface.destroy`, and `wl_fixes.destroy_registry`.
    h.host.xdg_dialog_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let pos = |needle: HostXdgDialogLifecycleReq| {
        host.xdg_dialog_lifecycle
            .iter()
            .position(|req| *req == needle)
            .unwrap_or_else(|| panic!("Missing {needle:?} in {:?}", host.xdg_dialog_lifecycle))
    };
    let dlg_d = pos(HostXdgDialogLifecycleReq::DialogDestroy(proto_modal));
    let mgr_d = pos(HostXdgDialogLifecycleReq::ManagerDestroy);
    let tl_d = pos(HostXdgDialogLifecycleReq::ToplevelDestroy(proto_modal));
    let surf_d = pos(HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_modal));
    let fixes_d = pos(HostXdgDialogLifecycleReq::FixesDestroyRegistry);
    assert!(
        dlg_d < mgr_d && dlg_d < tl_d && tl_d < surf_d && mgr_d < fixes_d && surf_d < fixes_d,
        "Strict teardown ordering violated: {:?}",
        host.xdg_dialog_lifecycle
    );
    assert!(conn.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_dialog_v1_missing_global_and_dynamic_remove_readd_wire() {
    use wprs_proto::serialization::xdg_shell::DialogHint;

    use super::HostXdgDialogLifecycleReq;

    let mut h = ClientDndHarness::new_with_xdg_dialog(false, false);
    assert!(h.client.globals.xdg_dialog_manager.is_none());
    assert_eq!(h.host.xdg_dialog_bind_count, 0);

    let client_id = ClientId(1);
    let sid_plain = WlSurfaceId(2500);
    let sid_modal = WlSurfaceId(2501);
    let sid_modeless = WlSurfaceId(2502);

    // 1. Missing global at startup is a clean no-op while preserving desired
    //    hints for future dynamic advertisement.
    h.host.xdg_dialog_lifecycle.clear();
    for (sid, hint) in [
        (sid_plain, DialogHint::None),
        (sid_modal, DialogHint::Modal),
        (sid_modeless, DialogHint::Dialog),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                    client_id,
                    sid,
                    Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                        dialog_hint: hint,
                        ..Default::default()
                    })),
                )),
            })));
    }
    h.sync();
    let proto_of = |h: &ClientDndHarness, sid: WlSurfaceId| {
        h.client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&sid)
            .unwrap()
            .wl_surface()
            .id()
            .protocol_id()
    };
    let proto_plain = proto_of(&h, sid_plain);
    let proto_modal = proto_of(&h, sid_modal);
    let proto_modeless = proto_of(&h, sid_modeless);
    assert!(
        !h.host.xdg_dialog_lifecycle.iter().any(|req| matches!(
            req,
            HostXdgDialogLifecycleReq::GetXdgDialog(_)
                | HostXdgDialogLifecycleReq::SetModal(_)
                | HostXdgDialogLifecycleReq::UnsetModal(_)
                | HostXdgDialogLifecycleReq::DialogDestroy(_)
        )),
        "Missing host xdg_wm_dialog_v1 must emit zero dialog requests: {:?}",
        h.host.xdg_dialog_lifecycle
    );

    // 2. Dynamic global advertisement binds once and materializes ONLY modal
    //    and modeless toplevels with zero unsolicited `wl_surface.commit()`.
    h.host.xdg_dialog_lifecycle.clear();
    h.publish_xdg_dialog_global();
    assert!(h.client.globals.xdg_dialog_manager.is_some());
    assert_eq!(h.host.xdg_dialog_bind_count, 1);
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .iter()
            .any(|req| matches!(req, HostXdgDialogLifecycleReq::WlSurfaceCommit(_))),
        "Dynamic xdg_wm_dialog_v1 add must not emit unsolicited wl_surface.commit: {:?}",
        h.host.xdg_dialog_lifecycle
    );
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_plain))
    );
    let get_modal = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal))
        .expect("Dynamic add must create xdg_dialog_v1 for modal toplevel.");
    let set_modal = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::SetModal(proto_modal))
        .expect("Dynamic add must call set_modal for modal toplevel.");
    assert!(get_modal < set_modal);
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_modeless))
    );
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::SetModal(proto_modeless))
    );

    // 3. Dynamic global removal destroys every live `xdg_dialog_v1` strictly
    //    BEFORE `xdg_wm_dialog_v1.destroy`, with zero unsolicited commits.
    h.host.xdg_dialog_lifecycle.clear();
    h.remove_xdg_dialog_global();
    assert!(h.client.globals.xdg_dialog_manager.is_none());
    let mgr_d = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::ManagerDestroy)
        .expect("Dynamic remove must destroy xdg_wm_dialog_v1.");
    let modal_d = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::DialogDestroy(proto_modal))
        .expect("Dynamic remove must destroy modal xdg_dialog_v1.");
    let modeless_d = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::DialogDestroy(proto_modeless))
        .expect("Dynamic remove must destroy modeless xdg_dialog_v1.");
    assert!(modal_d < mgr_d && modeless_d < mgr_d);
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .iter()
            .any(|req| matches!(req, HostXdgDialogLifecycleReq::WlSurfaceCommit(_)))
    );

    // 4. Updates while global is absent mutate only desired state; dynamic
    //    re-advertisement re-materializes the latest desired hints cleanly.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modal,
            },
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_plain,
            },
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        })));
    h.sync();
    assert!(h.host.xdg_dialog_lifecycle.is_empty());

    h.publish_xdg_dialog_global();
    assert!(h.client.globals.xdg_dialog_manager.is_some());
    assert_eq!(h.host.xdg_dialog_bind_count, 2);
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal))
    );
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_plain))
    );
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::SetModal(proto_plain))
    );
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_modeless))
    );
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .iter()
            .any(|req| matches!(req, HostXdgDialogLifecycleReq::WlSurfaceCommit(_)))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_background_effect_v1_commit_dedup_reset_and_raii_destroy_ordering() {
    use super::HostBackgroundEffectLifecycleReq;

    const BLUR_CAP: u32 = 1;
    let mut h = ClientDndHarness::new_with_background_effect(Some(BLUR_CAP), true);
    let surf_1 = h.create_remote_surface(1, 2601);
    let surf_2 = h.create_remote_surface(1, 2602);
    let surf_3 = h.create_remote_surface(2, 2603);
    let proto_1 = surf_1.id().protocol_id();
    let proto_2 = surf_2.id().protocol_id();
    let proto_3 = surf_3.id().protocol_id();
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(HostBackgroundEffectManager::supports_blur)
    );

    let commit_blur =
        |h: &mut ClientDndHarness, client: u64, sid: u64, blur_region: Option<wayland::Region>| {
            let mut state = make_client_surface_state(ClientId(client), WlSurfaceId(sid), None);
            state.blur_region = blur_region;
            h.client
                .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                    surface: ClientSurface {
                        client: ClientId(client),
                        surface: WlSurfaceId(sid),
                    },
                    payload: SurfaceRequestPayload::Commit(state),
                })));
            h.sync();
        };

    // 1. Default `None` and empty `Region` must NOT create a host
    //    `ext_background_effect_surface_v1` or `wl_region`.
    h.host.be_lifecycle.clear();
    let regions_before = h.host.regions_created;
    commit_blur(&mut h, 1, 2601, None);
    commit_blur(&mut h, 1, 2601, Some(wayland::Region::new()));
    assert_eq!(h.host.regions_created, regions_before);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 2. Non-empty multi-rect blur region lazily creates proxy, applies region,
    //    destroys temporary `wl_region` strictly BEFORE `wl_surface.commit()`,
    //    and skips unchanged commits.
    let region_1 = wayland::Region::from_rects(vec![
        (wayland::RectangleKind::Add, Rectangle::new(0, 0, 200, 150)),
        (
            wayland::RectangleKind::Subtract,
            Rectangle::new(20, 20, 40, 30),
        ),
    ]);
    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, Some(region_1.clone()));
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_1),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_1,
                region: Some(region_1.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // Unchanged blur region emits zero background-effect or `wl_region` ops.
    h.host.be_lifecycle.clear();
    let regions_before = h.host.regions_created;
    commit_blur(&mut h, 1, 2601, Some(region_1));
    assert_eq!(h.host.regions_created, regions_before);
    assert_eq!(
        h.host.be_lifecycle,
        vec![HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    // Changing to another non-empty region reuses existing surface proxy.
    let region_2 = wayland::Region::from_rects(vec![(
        wayland::RectangleKind::Add,
        Rectangle::new(4, 8, 80, 60),
    )]);
    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, Some(region_2.clone()));
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_1,
                region: Some(region_2.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 3. Resetting to `None` destroys host proxy strictly BEFORE
    //    `wl_surface.commit()`; re-applying creates a fresh proxy; resetting
    //    via empty `Region` also destroys host proxy strictly BEFORE commit.
    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, None);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, None);
    assert_eq!(
        h.host.be_lifecycle,
        vec![HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, Some(region_2.clone()));
    commit_blur(&mut h, 1, 2601, Some(wayland::Region::new()));
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_1),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_1,
                region: Some(region_2.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 4. RAII destroy ordering on `Surface(Destroyed)`, `ClientDisconnected`,
    //    and `WprsClientState::drop` through `wl_fixes.destroy_registry`.
    commit_blur(&mut h, 1, 2601, Some(region_2.clone()));
    commit_blur(&mut h, 1, 2602, Some(region_2.clone()));
    commit_blur(&mut h, 2, 2603, Some(region_2));

    h.host.be_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2601),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(proto_1),
        ]
    );

    h.host.be_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(2))));
    h.sync();
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_3),
            HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(proto_3),
        ]
    );

    h.host.be_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let pos = |needle: HostBackgroundEffectLifecycleReq| {
        host.be_lifecycle
            .iter()
            .position(|req| *req == needle)
            .unwrap_or_else(|| panic!("Missing {needle:?} in {:?}", host.be_lifecycle))
    };
    let surf_be_d = pos(HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_2));
    let mgr_d = pos(HostBackgroundEffectLifecycleReq::ManagerDestroy);
    let wl_surf_d = pos(HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(proto_2));
    let fixes_d = pos(HostBackgroundEffectLifecycleReq::FixesDestroyRegistry);
    assert!(
        surf_be_d < mgr_d && surf_be_d < wl_surf_d && mgr_d < fixes_d && wl_surf_d < fixes_d,
        "Strict teardown ordering violated: {:?}",
        host.be_lifecycle
    );
    assert!(conn.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_background_effect_v1_missing_global_capabilities_and_dynamic_global_lifecycle() {
    use super::HostBackgroundEffectLifecycleReq;

    const BLUR_CAP: u32 = 1;
    // 1. Missing host global at startup is a clean no-op while preserving each
    //    surface's desired blur region.
    let mut h = ClientDndHarness::new_with_background_effect(None, false);
    assert!(h.client.globals.background_effect_manager.is_none());

    let parent = h.create_remote_surface(1, 2700);
    let child = h.create_remote_surface(1, 2701);
    let other = h.create_remote_surface(1, 2702);
    let surf_b = h.create_remote_surface(2, 2703);
    let proto_parent = parent.id().protocol_id();
    let proto_child = child.id().protocol_id();
    let proto_other = other.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();

    let child_blur = wayland::Region::from_rects(vec![(
        wayland::RectangleKind::Add,
        Rectangle::new(2, 2, 30, 20),
    )]);
    let b_blur = wayland::Region::from_rects(vec![
        (wayland::RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (
            wayland::RectangleKind::Subtract,
            Rectangle::new(10, 10, 15, 15),
        ),
    ]);

    let mut child_state = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2701),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2700),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_state.blur_region = Some(child_blur.clone());
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2701),
            },
            payload: SurfaceRequestPayload::Commit(child_state),
        })));

    let mut parent_state = make_client_surface_state(ClientId(1), WlSurfaceId(2700), None);
    parent_state.z_ordered_children = vec![
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2700),
            position: (0, 0).into(),
        },
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2701),
            position: (0, 0).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2700),
            },
            payload: SurfaceRequestPayload::Commit(parent_state),
        })));

    let other_state = make_client_surface_state(ClientId(1), WlSurfaceId(2702), None);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2702),
            },
            payload: SurfaceRequestPayload::Commit(other_state),
        })));

    let mut b_state = make_client_surface_state(ClientId(2), WlSurfaceId(2703), None);
    b_state.blur_region = Some(b_blur.clone());
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2703),
            },
            payload: SurfaceRequestPayload::Commit(b_state),
        })));
    h.sync();
    assert!(
        !h.host.be_lifecycle.iter().any(|req| matches!(
            req,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(_)
                | HostBackgroundEffectLifecycleReq::SetBlurRegion { .. }
        )),
        "Missing host global must emit zero background effect requests: {:?}",
        h.host.be_lifecycle
    );

    // 2. Dynamic global advertisement with initial `capabilities(0)` binds the
    //    manager but emits zero `get_background_effect` calls or commits.
    h.host.be_lifecycle.clear();
    h.publish_background_effect_global(0);
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(|mgr| !mgr.supports_blur())
    );
    assert_eq!(
        h.host.be_lifecycle,
        vec![HostBackgroundEffectLifecycleReq::ManagerBind]
    );

    // 3. Dynamic `capabilities(Blur | unknown_bit)` materializes ONLY non-empty
    //    blur surfaces, commits sync `child` strictly before `parent`, and
    //    leaves default `other` untouched.
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(BLUR_CAP | (1 << 4));
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(HostBackgroundEffectManager::supports_blur)
    );
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert!(
        h.host
            .be_lifecycle
            .contains(&HostBackgroundEffectLifecycleReq::GetBackgroundEffect(
                proto_child
            ))
            && h.host
                .be_lifecycle
                .contains(&HostBackgroundEffectLifecycleReq::SetBlurRegion {
                    surface_id: proto_child,
                    region: Some(child_blur),
                })
            && h.host.be_lifecycle.contains(
                &HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_b)
            )
            && h.host
                .be_lifecycle
                .contains(&HostBackgroundEffectLifecycleReq::SetBlurRegion {
                    surface_id: proto_b,
                    region: Some(b_blur),
                }),
        "Enabling Capability::Blur must materialize both non-empty surfaces: {:?}",
        h.host.be_lifecycle
    );
    assert!(
        !h.host.be_lifecycle.iter().any(|req| matches!(
            req,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(s)
                | HostBackgroundEffectLifecycleReq::SetBlurRegion { surface_id: s, .. }
                | HostBackgroundEffectLifecycleReq::WlSurfaceCommit(s)
                if *s == proto_other
        )),
        "Unchanged default surface must not get blur requests or unsolicited commit: {:?}",
        h.host.be_lifecycle
    );
    assert!(
        !h.host
            .be_lifecycle
            .contains(&HostBackgroundEffectLifecycleReq::GetBackgroundEffect(
                proto_parent
            )),
        "Default-blur parent must not get an ext_background_effect_surface_v1: {:?}",
        h.host.be_lifecycle
    );
    let child_commit_idx = h
        .host
        .be_lifecycle
        .iter()
        .position(|req| *req == HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_child))
        .expect("Sync child must commit on Blur capability activation.");
    let parent_commit_idx = h
        .host
        .be_lifecycle
        .iter()
        .position(|req| *req == HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_parent))
        .expect("Desync parent must commit after sync child on Blur capability activation.");
    assert!(child_commit_idx < parent_commit_idx);

    // Duplicate `capabilities(Blur)` is a clean no-op.
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(BLUR_CAP);
    assert!(h.host.be_lifecycle.is_empty());

    // 4. Dynamic `capabilities(0)` destroys active surface proxies with zero
    //    unsolicited commits while preserving desired blur regions.
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(0);
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(|mgr| !mgr.supports_blur())
    );
    assert!(
        h.host
            .be_lifecycle
            .contains(&HostBackgroundEffectLifecycleReq::SurfaceDestroy(
                proto_child
            ))
            && h.host
                .be_lifecycle
                .contains(&HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_b))
    );
    assert!(
        !h.host
            .be_lifecycle
            .iter()
            .any(|req| matches!(req, HostBackgroundEffectLifecycleReq::WlSurfaceCommit(_))),
        "Dropping Capability::Blur must not emit unsolicited wl_surface.commit: {:?}",
        h.host.be_lifecycle
    );

    // Updates while Blur capability is 0 mutate only desired state.
    let b_blur_2 = wayland::Region::from_rects(vec![(
        wayland::RectangleKind::Add,
        Rectangle::new(12, 16, 64, 48),
    )]);
    h.host.be_lifecycle.clear();
    let mut child_reset = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2701),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2700),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_reset.blur_region = None;
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2701),
            },
            payload: SurfaceRequestPayload::Commit(child_reset),
        })));
    let mut b_updated = make_client_surface_state(ClientId(2), WlSurfaceId(2703), None);
    b_updated.blur_region = Some(b_blur_2.clone());
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2703),
            },
            payload: SurfaceRequestPayload::Commit(b_updated),
        })));
    h.sync();
    assert!(
        !h.host.be_lifecycle.iter().any(|req| matches!(
            req,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(_)
                | HostBackgroundEffectLifecycleReq::SetBlurRegion { .. }
                | HostBackgroundEffectLifecycleReq::SurfaceDestroy(_)
        )),
        "Updates while Blur capability is 0 must emit zero background effect requests: {:?}",
        h.host.be_lifecycle
    );

    // 5. Re-enabling `capabilities(Blur)` materializes ONLY `surf_b` with its
    //    updated region (`child` was cleared to `None`).
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(BLUR_CAP);
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_b),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_b,
                region: Some(b_blur_2.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_b),
        ]
    );

    // 6. Dynamic global removal destroys per-surface proxies strictly BEFORE
    //    `ext_background_effect_manager_v1.destroy`, with zero unsolicited
    //    commits; re-adding with `capabilities(Blur)` cleanly re-materializes.
    h.host.be_lifecycle.clear();
    h.remove_background_effect_global();
    assert!(h.client.globals.background_effect_manager.is_none());
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_b),
            HostBackgroundEffectLifecycleReq::ManagerDestroy,
        ]
    );

    h.host.be_lifecycle.clear();
    h.publish_background_effect_global(BLUR_CAP);
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(HostBackgroundEffectManager::supports_blur)
    );
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::ManagerBind,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_b),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_b,
                region: Some(b_blur_2),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_b),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_cross_client_toplevel_parent_initial_live_deferred_cycle_and_teardown() {
    use super::HostXdgDialogLifecycleReq;

    let mut h = ClientDndHarness::new();
    let client_a = ClientId(101);
    let client_b = ClientId(202);
    let sid_p1 = WlSurfaceId(3100);
    let sid_p2 = WlSurfaceId(3101);
    let sid_c1 = WlSurfaceId(3200);
    let sid_c2 = WlSurfaceId(3201);
    let cs_p1 = ClientSurface {
        client: client_a,
        surface: sid_p1,
    };
    let cs_p2 = ClientSurface {
        client: client_a,
        surface: sid_p2,
    };

    // 1. Create parent P1 in client A.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_p1,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_a,
                sid_p1,
                Some(wayland::Role::XdgToplevel(
                    xdg_shell::XdgToplevelState::default(),
                )),
            )),
        })));
    h.sync();
    let proto_p1 = h
        .client
        .remote_display
        .client(&client_a)
        .surfaces
        .get(&sid_p1)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();

    // 2. Create child C1 in client B with cross-client initial parent P1
    //    (in client A): host observes `set_parent(Some(proto_p1))` before
    //    C1's initial `wl_surface.commit()`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_b,
                surface: sid_c1,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_b,
                sid_c1,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(cs_p1),
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    let proto_c1 = h
        .client
        .remote_display
        .client(&client_b)
        .surfaces
        .get(&sid_c1)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: Some(proto_p1),
            },
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_c1),
        ]
    );

    // 3. Live `ToplevelRequestPayload::SetParent`: duplicate is deduplicated,
    //    clearing emits `set_parent(None)`, re-setting emits `set_parent(Some)`.
    h.host.xdg_dialog_lifecycle.clear();
    for parent in [Some(cs_p1), None, None, Some(cs_p1)] {
        h.client
            .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
                surface: ClientSurface {
                    client: client_b,
                    surface: sid_c1,
                },
                payload: ToplevelRequestPayload::SetParent(parent),
            })));
    }
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: None,
            },
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: Some(proto_p1),
            },
        ]
    );

    // 4. Out-of-order arrival: child C2 in client B arrives referencing P2
    //    in client A BEFORE P2 exists; once P2 arrives, C2 automatically
    //    materializes `set_parent(Some(proto_p2))` on the host.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_b,
                surface: sid_c2,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_b,
                sid_c2,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(cs_p2),
                    ..Default::default()
                })),
            )),
        })));
    h.sync();
    let proto_c2 = h
        .client
        .remote_display
        .client(&client_b)
        .surfaces
        .get(&sid_c2)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_c2)]
    );

    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_p2,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_a,
                sid_p2,
                Some(wayland::Role::XdgToplevel(
                    xdg_shell::XdgToplevelState::default(),
                )),
            )),
        })));
    h.sync();
    let proto_p2 = h
        .client
        .remote_display
        .client(&client_a)
        .surfaces
        .get(&sid_p2)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_p2),
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c2,
                parent_surface_id: Some(proto_p2),
            },
        ]
    );

    // 5. Crafted cyclic `SetParent` (`P2 -> C2`) is rejected without sending
    //    a cyclic `set_parent` to the host compositor.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_p2,
            },
            payload: ToplevelRequestPayload::SetParent(Some(ClientSurface {
                client: client_b,
                surface: sid_c2,
            })),
        })));
    h.sync();
    assert!(
        h.host.xdg_dialog_lifecycle.is_empty(),
        "Cyclic SetParent must not be forwarded to the host: {:?}",
        h.host.xdg_dialog_lifecycle
    );

    // 6. Destroying parent surface P1 clears C1's parent strictly before P1's
    //    `xdg_toplevel` is destroyed on the host; disconnecting client A clears
    //    C2's parent before P2 is dropped.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_a,
                surface: sid_p1,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: None,
            },
            HostXdgDialogLifecycleReq::ToplevelDestroy(proto_p1),
            HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_p1),
        ]
    );

    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(client_a)));
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c2,
                parent_surface_id: None,
            },
            HostXdgDialogLifecycleReq::ToplevelDestroy(proto_p2),
            HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_p2),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_toplevel_drag_v1_pre_commit_live_pre_start_and_teardown_order_wire() {
    use wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
    use wayland_server::protocol::wl_pointer as server_pointer;
    use wprs_proto::serialization::geometry::Point;
    use wprs_proto::serialization::wayland::DataRequest;
    use wprs_proto::serialization::wayland::DataSourceRequest;
    use wprs_proto::serialization::wayland::SourceMetadata;
    use wprs_proto::serialization::wayland::StartDrag;
    use wprs_proto::serialization::wayland::ToplevelDragAttach;
    use wprs_proto::serialization::wayland::ToplevelDragStart;

    use super::HostXdgToplevelDragLifecycleReq;

    let mut h = ClientDndHarness::new_with_xdg_toplevel_drag(true, true);
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 1);

    let client_id = ClientId(1);
    let sid_origin = WlSurfaceId(10);
    let sid_tear = WlSurfaceId(11);
    let sid_existing = WlSurfaceId(12);

    // Commit origin and existing toplevels so they exist on the host.
    for sid in [sid_origin, sid_existing] {
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                    client_id,
                    sid,
                    Some(wayland::Role::XdgToplevel(Default::default())),
                )),
            })));
    }
    h.sync();
    let origin_host = h
        .host
        .surfaces
        .iter()
        .find(|s| {
            s.id().protocol_id()
                == h.client
                    .remote_display
                    .client(&client_id)
                    .surfaces
                    .get(&sid_origin)
                    .unwrap()
                    .wl_surface()
                    .id()
                    .protocol_id()
        })
        .unwrap()
        .clone();
    let proto_existing = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_existing)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let ptr = h.host.pointer.clone().unwrap();

    // Press pointer button on origin so `wprsc` accepts `StartDrag`.
    ptr.enter(10, &origin_host, 5.0, 5.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 1. Tab-tear flow: StartDrag(initial_attach: None) -> pre-commit
    //    ToplevelDragAttach -> Commit(sid_tear) -> live ToplevelDragAttach ->
    //    dnd_drop_performed -> dnd_finished.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 1,
                source: SourceMetadata {
                    mime_types: vec!["application/x-tab".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 11,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src1 = h.host.last_source.clone().unwrap();
    let src1_id = src1.id().protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::GetXdgToplevelDrag { source_id: src1_id },
            HostXdgToplevelDragLifecycleReq::StartDrag {
                source_id: src1_id,
                serial: 11,
            },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // Pre-commit ToplevelDragAttach before sid_tear has been committed.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: 1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: sid_tear,
                    },
                    offset: Point { x: -50, y: -14 },
                },
            },
        ))));
    h.sync();
    assert!(h.host.xdg_toplevel_drag_lifecycle.is_empty());

    // Initial commit of sid_tear must emit Attach STRICTLY BEFORE WlSurfaceCommit!
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_tear,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid_tear,
                Some(wayland::Role::XdgToplevel(Default::default())),
            )),
        })));
    h.sync();
    let proto_tear = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_tear)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::Attach {
                source_id: src1_id,
                surface_id: proto_tear,
                x_offset: -50,
                y_offset: -14,
            },
            HostXdgToplevelDragLifecycleReq::WlSurfaceCommit(proto_tear),
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // Live mapped-window attach issues Attach immediately with zero unsolicited commits.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: 1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: sid_existing,
                    },
                    offset: Point { x: 20, y: 30 },
                },
            },
        ))));
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::Attach {
            source_id: src1_id,
            surface_id: proto_existing,
            x_offset: 20,
            y_offset: 30,
        }]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // Host `dnd_drop_performed` immediately destroys `xdg_toplevel_drag_v1`
    // while keeping `wl_data_source` alive until `dnd_finished`.
    h.end_host_drag_for_source(&src1, true);
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src1_id }]
    );
    src1.dnd_finished();
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src1_id },
            HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src1_id },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 2. Existing-window pre-start attach: GetXdgToplevelDrag -> Attach -> StartDrag,
    //    then normal host `cancelled` drops DragDestroy BEFORE DataSourceDestroy.
    ptr.button(21, 2, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 2,
                source: SourceMetadata {
                    mime_types: vec!["application/x-window".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 21,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: Some(ToplevelDragAttach {
                        toplevel: ClientSurface {
                            client: client_id,
                            surface: sid_existing,
                        },
                        offset: Point { x: -12, y: -8 },
                    }),
                }),
            }),
        ))));
    h.sync();
    let src2 = h.host.last_source.clone().unwrap();
    let src2_id = src2.id().protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::GetXdgToplevelDrag { source_id: src2_id },
            HostXdgToplevelDragLifecycleReq::Attach {
                source_id: src2_id,
                surface_id: proto_existing,
                x_offset: -12,
                y_offset: -8,
            },
            HostXdgToplevelDragLifecycleReq::StartDrag {
                source_id: src2_id,
                serial: 21,
            },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();
    h.end_host_drag_for_source(&src2, false);
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src2_id },
            HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src2_id },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 3. Forced CancelDrag mid-drag destroys wl_data_source BEFORE xdg_toplevel_drag_v1
    //    so host never raises `ongoing_drag`.
    ptr.button(31, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 3,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 31,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src3_id = h.host.last_source.as_ref().unwrap().id().protocol_id();
    h.host.xdg_toplevel_drag_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(3),
        ))));
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src3_id },
            HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src3_id },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 4. RAII Drop mid-drag: DataSourceDestroy -> DragDestroy -> ManagerDestroy ->
    //    ToplevelDestroy -> WlSurfaceDestroy -> FixesDestroyRegistry.
    ptr.button(41, 4, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 4,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 41,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src4_id = h.host.last_source.as_ref().unwrap().id().protocol_id();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert!(conn.protocol_error().is_none());

    assert!(
        host.xdg_toplevel_drag_errors.is_empty(),
        "Host must observe zero xdg_toplevel_drag_v1 errors: {:?}",
        host.xdg_toplevel_drag_errors
    );
    let pos_src = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| {
            *r == HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src4_id }
        })
        .expect("Missing DataSourceDestroy on Drop");
    let pos_drag = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| *r == HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src4_id })
        .expect("Missing DragDestroy on Drop");
    let pos_mgr = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| *r == HostXdgToplevelDragLifecycleReq::ManagerDestroy)
        .expect("Missing ManagerDestroy on Drop");
    let pos_tl = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| matches!(r, HostXdgToplevelDragLifecycleReq::ToplevelDestroy(_)))
        .expect("Missing ToplevelDestroy on Drop");
    let pos_fixes = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| *r == HostXdgToplevelDragLifecycleReq::FixesDestroyRegistry)
        .expect("Missing FixesDestroyRegistry on Drop");
    assert!(
        pos_src < pos_drag && pos_drag < pos_mgr && pos_mgr < pos_tl && pos_tl < pos_fixes,
        "Unexpected RAII drop order: {:?}",
        host.xdg_toplevel_drag_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_toplevel_drag_v1_missing_global_and_dynamic_registry_lifecycle_wire() {
    use wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
    use wayland_server::protocol::wl_pointer as server_pointer;
    use wprs_proto::serialization::geometry::Point;
    use wprs_proto::serialization::wayland::DataRequest;
    use wprs_proto::serialization::wayland::DataSourceRequest;
    use wprs_proto::serialization::wayland::SourceMetadata;
    use wprs_proto::serialization::wayland::StartDrag;
    use wprs_proto::serialization::wayland::ToplevelDragAttach;
    use wprs_proto::serialization::wayland::ToplevelDragStart;

    use super::HostXdgToplevelDragLifecycleReq;

    let mut h = ClientDndHarness::new_with_xdg_toplevel_drag(false, false);
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 0);

    let client_id = ClientId(1);
    let sid_origin = WlSurfaceId(20);
    let sid_target = WlSurfaceId(21);
    for sid in [sid_origin, sid_target] {
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                    client_id,
                    sid,
                    Some(wayland::Role::XdgToplevel(Default::default())),
                )),
            })));
    }
    h.sync();
    let origin_host = h
        .host
        .surfaces
        .iter()
        .find(|s| {
            s.id().protocol_id()
                == h.client
                    .remote_display
                    .client(&client_id)
                    .surfaces
                    .get(&sid_origin)
                    .unwrap()
                    .wl_surface()
                    .id()
                    .protocol_id()
        })
        .unwrap()
        .clone();
    let proto_target = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_target)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let ptr = h.host.pointer.clone().unwrap();

    // 1. Missing host global: StartDrag + ToplevelDragAttach degrade to normal
    //    DnD without sending any xdg_toplevel_drag_v1 requests.
    ptr.enter(10, &origin_host, 1.0, 1.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 1,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 11,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: Some(ToplevelDragAttach {
                        toplevel: ClientSurface {
                            client: client_id,
                            surface: sid_target,
                        },
                        offset: Point { x: 4, y: 5 },
                    }),
                }),
            }),
        ))));
    h.sync();
    let src1 = h.host.last_source.clone().unwrap();
    let src1_id = src1.id().protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::StartDrag {
            source_id: src1_id,
            serial: 11,
        }]
    );
    h.end_host_drag_for_source(&src1, false);
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 2. Dynamic global advertisement binds manager; active drag survives
    //    mid-drag global removal without `ongoing_drag` and still accepts
    //    `ToplevelDragAttach` before cleanly ending on `cancelled`.
    h.publish_xdg_toplevel_drag_global();
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 1);
    h.host.xdg_toplevel_drag_lifecycle.clear();

    ptr.button(21, 2, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 2,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 21,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src2 = h.host.last_source.clone().unwrap();
    let src2_id = src2.id().protocol_id();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    h.remove_xdg_toplevel_drag_global();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::ManagerDestroy]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // In-flight `xdg_toplevel_drag_v1` remains valid after manager destroy.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: 2,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: sid_target,
                    },
                    offset: Point { x: 8, y: 9 },
                },
            },
        ))));
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::Attach {
            source_id: src2_id,
            surface_id: proto_target,
            x_offset: 8,
            y_offset: 9,
        }]
    );
    h.end_host_drag_for_source(&src2, false);
    assert!(h.host.xdg_toplevel_drag_errors.is_empty());

    // 3. Re-publishing binds again and serves subsequent drags.
    h.publish_xdg_toplevel_drag_global();
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_info_ctl_caps_and_pending_server_info_lifecycle() {
    use std::time::Duration;

    use calloop::channel as calloop_channel;
    use wprs_proto::control_server::BuildInfo;
    use wprs_proto::control_server::FrameCountersSummary;
    use wprs_proto::control_server::LinkEstimatorSummary;
    use wprs_proto::control_server::LocalDmabufServerStats;
    use wprs_proto::control_server::LocalShmServerStats;
    use wprs_proto::control_server::MAX_SERVER_INFO_JSON_BYTES;
    use wprs_proto::control_server::ServerTileCacheSummary;
    use wprs_proto::control_server::ShadowBufferSummary;
    use wprs_proto::control_server::WprscInfo;
    use wprs_proto::control_server::WprsdInfo;
    use wprs_proto::control_server::control_reply_channel;
    use wprs_proto::serialization::Capabilities;
    use wprs_proto::serialization::JpegQuality;
    use wprs_proto::serialization::JpegSubsamp;

    use crate::client::ClientControlCommand;
    use crate::client::MAX_PENDING_SERVER_INFO_REQUESTS;
    use crate::client::handle_wprsc_control_line;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let sid = WlSurfaceId(901);

    // 1. Create a live toplevel surface and latch capabilities.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            xwayland_display: Some(102),
            ..Capabilities::default()
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(
                    xdg_shell::XdgToplevelState::default(),
                )),
            )),
        })));
    h.sync();
    h.drain_events();

    let host_obj_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();

    // 2. Typed JSON `{"cmd":"caps"}` answers directly without blocking calloop,
    //    and legacy bare `"caps"` is rejected.
    let (cmd_tx, _cmd_rx) = calloop_channel::channel::<ClientControlCommand>();
    let caps_json = handle_wprsc_control_line(
        r#"{"cmd":"caps"}"#,
        &h.client.capabilities,
        &cmd_tx,
        Duration::from_secs(1),
    )
    .unwrap();
    let parsed_caps: Option<Capabilities> = serde_json::from_str(&caps_json).unwrap();
    assert_eq!(
        parsed_caps.as_ref().and_then(|c| c.xwayland_display),
        Some(102)
    );
    assert!(
        handle_wprsc_control_line(
            "caps",
            &h.client.capabilities,
            &cmd_tx,
            Duration::from_millis(50),
        )
        .is_err()
    );

    // 3. `collect_info()` and `ClientControlCommand::Info { include_server: false }`.
    let (tx_local, rx_local) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: false,
        reply_tx: tx_local,
    });
    let local_info: WprscInfo = rx_local.try_recv().unwrap().unwrap();
    assert!(local_info.connected);
    assert!(!local_info.transport_closed);
    assert_eq!(local_info.compression_mode, CompressionMode::Lossless);
    assert_eq!(local_info.surfaces.len(), 1);
    assert_eq!(local_info.surfaces[0].client_id, client_id.0);
    assert_eq!(local_info.surfaces[0].remote_surface_id, sid.0);
    assert_eq!(local_info.surfaces[0].host_object_id, host_obj_id);
    assert_eq!(local_info.surfaces[0].role, "toplevel");
    assert_eq!(local_info.surfaces[0].buffer_kind, "none");
    assert!(local_info.server_info.is_none());
    assert!(local_info.server_info_error.is_none());

    // 4. `SetCompressionMode` updates state and sends `Event::SetCompressionMode`
    //    (plus `Event::SetAdaptiveHybrid` when specified).
    let hybrid = CompressionMode::Hybrid {
        quality: JpegQuality::new(78).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let (tx_mode, rx_mode) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(false),
            reply_tx: tx_mode,
        });
    assert_eq!(rx_mode.try_recv().unwrap().unwrap(), hybrid);
    assert_eq!(h.client.compression_mode, hybrid);
    assert_eq!(h.client.adaptive_hybrid_override, Some(false));
    assert_eq!(
        h.client.collect_info().adaptive_hybrid_override,
        Some(false)
    );
    let mode_events = h.drain_events();
    assert!(mode_events.contains(&Event::SetCompressionMode(hybrid)));
    assert!(mode_events.contains(&Event::SetAdaptiveHybrid(false)));

    let (tx_adapt, rx_adapt) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(true),
            reply_tx: tx_adapt,
        });
    assert_eq!(rx_adapt.try_recv().unwrap().unwrap(), hybrid);
    assert_eq!(h.client.adaptive_hybrid_override, Some(true));
    assert!(h.drain_events().contains(&Event::SetAdaptiveHybrid(true)));

    // 5. `Request::ServerInfo` is immediate, routes by `request_id`, and rejects
    //    oversized payloads cleanly.
    let sample_server_info = WprsdInfo {
        build: BuildInfo::current(),
        pid: 4242,
        wayland_display: Some("wprs-0".to_string()),
        xwayland_backend: "xwayland-xdg-shell".to_string(),
        xwayland_display: Some(100),
        dmabuf_mode: "off".to_string(),
        dmabuf_backend: "disabled".to_string(),
        dmabuf_explicit_sync: false,
        hw_video_encode_codecs: Vec::new(),
        connected: true,
        compression_mode: hybrid,
        effective_compression_mode: hybrid,
        adaptive_hybrid_enabled: true,
        adaptive_tier: Some(0),
        video_mode_enabled: false,
        peer_supports_av1: false,
        av1_encoders_active: 0,
        av1_encoders_max: 0,
        client_video_only: false,
        session_locked: false,
        file_dnd_enabled: false,
        in_flight_frames: 0,
        max_in_flight_frames: 3,
        deferred_surfaces: 0,
        deferred_surface_ids: Vec::new(),
        surface_count: 1,
        shadow_buffers: ShadowBufferSummary::default(),
        tile_cache: ServerTileCacheSummary::default(),
        link_estimator: LinkEstimatorSummary::default(),
        frame_counters: FrameCountersSummary::default(),
        local_shm: LocalShmServerStats::default(),
        local_dmabuf: LocalDmabufServerStats::default(),
        log_levels: None,
        quic_endpoint_id: None,
        quic_listen_addrs: Vec::new(),
    };
    let sample_json = serde_json::to_string(&sample_server_info).unwrap();
    assert!(WprsClientState::is_immediate_request(&RecvType::Object(
        Request::ServerInfo {
            request_id: 1,
            payload_json: sample_json.clone(),
        }
    )));

    let (tx_srv, rx_srv) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: true,
        reply_tx: tx_srv,
    });
    let sent_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::QueryServerInfo { request_id } => Some(request_id),
            _ => None,
        })
        .expect("Info { include_server: true } must emit Event::QueryServerInfo");
    assert!(rx_srv.try_recv().is_none());

    h.client
        .handle_request(RecvType::Object(Request::ServerInfo {
            request_id: sent_id,
            payload_json: sample_json,
        }));
    let full_info = rx_srv.try_recv().unwrap().unwrap();
    assert_eq!(full_info.server_info.as_ref(), Some(&sample_server_info));
    assert!(full_info.server_info_error.is_none());

    // Oversized `Request::ServerInfo` payload produces `server_info_error` without panic.
    let (tx_big, rx_big) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: true,
        reply_tx: tx_big,
    });
    let big_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::QueryServerInfo { request_id } => Some(request_id),
            _ => None,
        })
        .unwrap();
    h.client
        .handle_request(RecvType::Object(Request::ServerInfo {
            request_id: big_id,
            payload_json: "x".repeat(MAX_SERVER_INFO_JSON_BYTES + 1),
        }));
    let big_info = rx_big.try_recv().unwrap().unwrap();
    assert!(big_info.server_info.is_none());
    assert!(
        big_info
            .server_info_error
            .as_deref()
            .is_some_and(|e| e.contains("exceeded maximum size"))
    );

    // 6. Cap pending `QueryServerInfo` requests at `MAX_PENDING_SERVER_INFO_REQUESTS`
    //    and fail fast on transport close.
    let mut pending_receivers = Vec::new();
    for _ in 0..MAX_PENDING_SERVER_INFO_REQUESTS {
        let (tx, rx) = control_reply_channel();
        h.client.handle_control_command(ClientControlCommand::Info {
            include_server: true,
            reply_tx: tx,
        });
        pending_receivers.push(rx);
    }
    let (tx_over, rx_over) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: true,
        reply_tx: tx_over,
    });
    let over_info = rx_over.try_recv().unwrap().unwrap();
    assert!(
        over_info
            .server_info_error
            .as_deref()
            .is_some_and(|e| e.contains("Too many server info requests"))
    );

    h.client.on_transport_closed();
    for rx in pending_receivers {
        let info = rx
            .try_recv()
            .expect("transport close must wake pending info waiters immediately")
            .unwrap();
        assert!(info.server_info.is_none());
        assert!(
            info.server_info_error
                .as_deref()
                .is_some_and(|e| e.contains("Disconnected"))
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_set_log_level_scopes_atomicity_cap_and_disconnect() {
    use std::io;

    use tracing::Level;
    use wprs_proto::control_server::LogLevels;
    use wprs_proto::control_server::LogScope;
    use wprs_proto::control_server::SetLogLevelResponse;
    use wprs_proto::control_server::control_reply_channel;
    use wprs_proto::serialization::LogTarget;
    use wprs_proto::utils::LogReloader;
    use wprs_proto::utils::build_reloadable_tracing_subscriber;
    use wprs_proto::utils::lock_tracing_dispatch;

    use crate::client::ClientControlCommand;
    use crate::client::MAX_PENDING_LOG_LEVEL_REQUESTS;

    let _tracing_guard = lock_tracing_dispatch();
    let mut h = ClientDndHarness::new();
    let (_subscriber, _, controller) = build_reloadable_tracing_subscriber(
        io::sink,
        Level::INFO,
        Some((Vec::<u8>::new(), Level::WARN)),
    );
    h.client
        .set_log_reloader(LogReloader::from_controller(controller));
    assert_eq!(
        h.client.collect_info().log_levels,
        Some(LogLevels {
            stderr: "info".to_string(),
            file: Some("warn".to_string()),
        })
    );

    // 1. Invalid filter fails upfront without mutating client or emitting any wire event.
    let (tx_bad, rx_bad) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::All,
            filter: "deubg".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_bad,
        });
    assert!(rx_bad.try_recv().unwrap().is_err());
    assert!(h.drain_events().is_empty());
    assert_eq!(h.client.current_log_levels().unwrap().stderr, "info");

    // 2. `LogScope::Client` reloads locally with no wire traffic.
    let (tx_cli, rx_cli) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "debug".to_string(),
            scope: LogScope::Client,
            reply_tx: tx_cli,
        });
    assert_eq!(
        rx_cli.try_recv().unwrap().unwrap(),
        SetLogLevelResponse {
            client: Some(LogLevels {
                stderr: "debug".to_string(),
                file: Some("warn".to_string()),
            }),
            server: None,
        }
    );
    assert!(h.drain_events().is_empty());

    // 3. `Request::SetLogLevelResult` is routed as an immediate request.
    assert!(WprsClientState::is_immediate_request(&RecvType::Object(
        Request::SetLogLevelResult {
            request_id: 1,
            ok: true,
            stderr: "debug".to_string(),
            file: None,
            error: String::new(),
        }
    )));

    // 4. `LogScope::Server` forwards `Event::SetLogLevel` and returns server levels only.
    let (tx_srv, rx_srv) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::All,
            filter: "trace".to_string(),
            scope: LogScope::Server,
            reply_tx: tx_srv,
        });
    let srv_req_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::SetLogLevel {
                request_id,
                target,
                filter,
            } => {
                assert_eq!(target, LogTarget::All);
                assert_eq!(filter, "trace");
                Some(request_id)
            },
            _ => None,
        })
        .expect("LogScope::Server must emit Event::SetLogLevel");
    h.client
        .handle_request(RecvType::Object(Request::SetLogLevelResult {
            request_id: srv_req_id,
            ok: true,
            stderr: "trace".to_string(),
            file: None,
            error: String::new(),
        }));
    assert_eq!(
        rx_srv.try_recv().unwrap().unwrap(),
        SetLogLevelResponse {
            client: None,
            server: Some(LogLevels {
                stderr: "trace".to_string(),
                file: None,
            }),
        }
    );
    assert_eq!(h.client.current_log_levels().unwrap().stderr, "debug");

    // 5. `LogScope::Both` is atomic: if `wprsd` rejects, `wprsc` stays unchanged;
    //    if `wprsd` accepts, `wprsc` updates and replies with both.
    let (tx_both_rej, rx_both_rej) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::File,
            filter: "trace".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_both_rej,
        });
    let rej_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::SetLogLevel { request_id, .. } => Some(request_id),
            _ => None,
        })
        .expect("LogScope::Both must emit Event::SetLogLevel");
    h.client
        .handle_request(RecvType::Object(Request::SetLogLevelResult {
            request_id: rej_id,
            ok: false,
            stderr: String::new(),
            file: None,
            error: "No --log-file is configured for this process.".to_string(),
        }));
    let rej_err = rx_both_rej.try_recv().unwrap().unwrap_err();
    assert!(rej_err.to_string().contains("--log-file"), "got: {rej_err}");
    assert_eq!(
        h.client.current_log_levels().unwrap().file.as_deref(),
        Some("warn")
    );

    let (tx_both_ok, rx_both_ok) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::All,
            filter: "info,wprs::server=debug".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_both_ok,
        });
    let ok_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::SetLogLevel { request_id, .. } => Some(request_id),
            _ => None,
        })
        .unwrap();
    h.client
        .handle_request(RecvType::Object(Request::SetLogLevelResult {
            request_id: ok_id,
            ok: true,
            stderr: "info,wprs::server=debug".to_string(),
            file: None,
            error: String::new(),
        }));
    assert_eq!(
        rx_both_ok.try_recv().unwrap().unwrap(),
        SetLogLevelResponse {
            client: Some(LogLevels {
                stderr: "info,wprs::server=debug".to_string(),
                file: Some("info,wprs::server=debug".to_string()),
            }),
            server: Some(LogLevels {
                stderr: "info,wprs::server=debug".to_string(),
                file: None,
            }),
        }
    );

    // 6. Cap pending requests at `MAX_PENDING_LOG_LEVEL_REQUESTS` and fail fast
    //    on transport close without mutating `wprsc`.
    let mut pending_rxs = Vec::new();
    for _ in 0..MAX_PENDING_LOG_LEVEL_REQUESTS {
        let (tx, rx) = control_reply_channel();
        h.client
            .handle_control_command(ClientControlCommand::SetLogLevel {
                target: LogTarget::Stderr,
                filter: "trace".to_string(),
                scope: LogScope::Both,
                reply_tx: tx,
            });
        pending_rxs.push(rx);
    }
    let (tx_cap, rx_cap) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "trace".to_string(),
            scope: LogScope::Server,
            reply_tx: tx_cap,
        });
    assert!(
        rx_cap
            .try_recv()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("Too many log-level requests")
    );

    h.client.on_transport_closed();
    for rx in pending_rxs {
        let err = rx
            .try_recv()
            .expect("transport close must wake pending log-level waiters immediately")
            .unwrap_err();
        assert!(err.to_string().contains("Disconnected"), "got: {err}");
    }
    assert_eq!(
        h.client.current_log_levels().unwrap().stderr,
        "info,wprs::server=debug"
    );

    // While disconnected, `Both` and `Server` fail loudly while `Client` still works.
    let (tx_disc_both, rx_disc_both) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "error".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_disc_both,
        });
    assert!(
        rx_disc_both
            .try_recv()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("Not connected")
    );
    assert_eq!(
        h.client.current_log_levels().unwrap().stderr,
        "info,wprs::server=debug"
    );

    let (tx_disc_cli, rx_disc_cli) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "error".to_string(),
            scope: LogScope::Client,
            reply_tx: tx_disc_cli,
        });
    assert_eq!(
        rx_disc_cli
            .try_recv()
            .unwrap()
            .unwrap()
            .client
            .unwrap()
            .stderr,
        "error"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_set_debug_overlay_control_actions_and_info() {
    use std::thread;
    use std::time::Duration;

    use calloop::channel as calloop_channel;
    use wprs_proto::control_server::DebugOverlayAction;
    use wprs_proto::control_server::SetDebugOverlayResponse;
    use wprs_proto::control_server::WprscControlRequest;
    use wprs_proto::control_server::control_reply_channel;

    use crate::client::ClientControlCommand;
    use crate::client::handle_wprsc_control_line;

    let mut h = ClientDndHarness::new();
    assert!(!h.client.debug_overlay_enabled());
    assert!(!h.client.collect_info().debug_overlay);

    // Direct `ClientControlCommand::SetDebugOverlay` covers On / Off / Toggle.
    for (action, expected) in [
        (DebugOverlayAction::On, true),
        (DebugOverlayAction::On, true),
        (DebugOverlayAction::Toggle, false),
        (DebugOverlayAction::Toggle, true),
        (DebugOverlayAction::Off, false),
        (DebugOverlayAction::Off, false),
    ] {
        let (tx, rx) = control_reply_channel();
        h.client
            .handle_control_command(ClientControlCommand::SetDebugOverlay {
                action,
                reply_tx: tx,
            });
        assert_eq!(
            rx.try_recv().unwrap().unwrap(),
            SetDebugOverlayResponse { enabled: expected }
        );
        assert_eq!(h.client.debug_overlay_enabled(), expected);
        assert_eq!(h.client.collect_info().debug_overlay, expected);
    }

    // `handle_wprsc_control_line` dispatches `set_debug_overlay` cleanly.
    let (cmd_tx, cmd_rx) = calloop_channel::channel::<ClientControlCommand>();
    let caps = h.client.capabilities.clone();
    let line = serde_json::to_string(&WprscControlRequest::SetDebugOverlay {
        action: DebugOverlayAction::Toggle,
    })
    .unwrap();
    let handle = thread::spawn(move || {
        handle_wprsc_control_line(&line, &caps, &cmd_tx, Duration::from_secs(2))
    });
    let cmd = loop {
        if let Ok(cmd) = cmd_rx.try_recv() {
            break cmd;
        }
        thread::yield_now();
    };
    h.client.handle_control_command(cmd);
    let reply_json = handle.join().unwrap().unwrap();
    assert_eq!(
        serde_json::from_str::<SetDebugOverlayResponse>(&reply_json).unwrap(),
        SetDebugOverlayResponse { enabled: true }
    );
    assert!(h.client.collect_info().debug_overlay);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_wire_record_control_commands_and_info() {
    use std::fs;
    use std::thread;
    use std::time::Duration;

    use calloop::channel as calloop_channel;
    use wprs_proto::control_server::WireRecordStatus;
    use wprs_proto::control_server::WprscControlRequest;
    use wprs_proto::control_server::control_reply_channel;

    use crate::client::ClientControlCommand;
    use crate::client::handle_wprsc_control_line;

    let mut h = ClientDndHarness::new();
    assert_eq!(h.client.collect_info().wire_record, None);

    // Stopping when inactive returns a clean error.
    let (tx_stop_idle, rx_stop_idle) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StopWireRecord {
            reply_tx: tx_stop_idle,
        });
    assert!(rx_stop_idle.try_recv().unwrap().is_err());

    // Empty and NUL paths are rejected.
    for bad in ["", "   ", "/tmp/bad\0.wprst"] {
        let (tx, rx) = control_reply_channel();
        h.client
            .handle_control_command(ClientControlCommand::StartWireRecord {
                path: bad.to_string(),
                reply_tx: tx,
            });
        assert!(rx.try_recv().unwrap().is_err());
    }

    let trace_path = std::env::temp_dir().join(format!(
        "wprs_ctrl_wire_record_test_{}.wprst",
        std::process::id()
    ));
    let _ = fs::remove_file(&trace_path);

    // Start via `handle_wprsc_control_line`.
    let (cmd_tx, cmd_rx) = calloop_channel::channel::<ClientControlCommand>();
    let caps = h.client.capabilities.clone();
    let start_line = serde_json::to_string(&WprscControlRequest::StartWireRecord {
        path: trace_path.to_string_lossy().into_owned(),
    })
    .unwrap();
    let cmd_tx_start = cmd_tx.clone();
    let caps_start = caps.clone();
    let handle = thread::spawn(move || {
        handle_wprsc_control_line(
            &start_line,
            &caps_start,
            &cmd_tx_start,
            Duration::from_secs(2),
        )
    });
    let cmd = loop {
        if let Ok(cmd) = cmd_rx.try_recv() {
            break cmd;
        }
        thread::yield_now();
    };
    h.client.handle_control_command(cmd);
    let reply_json = handle.join().unwrap().unwrap();
    let started: WireRecordStatus = serde_json::from_str(&reply_json).unwrap();
    assert!(started.active);
    assert_eq!(
        started.path.as_deref(),
        Some(trace_path.to_string_lossy().as_ref())
    );
    assert!(!started.awaiting_sync);
    assert_eq!(started.last_error, None);
    assert!(h.client.collect_info().wire_record.unwrap().active);

    // Duplicate start while already active is rejected cleanly.
    let (tx_dup, rx_dup) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StartWireRecord {
            path: trace_path.to_string_lossy().into_owned(),
            reply_tx: tx_dup,
        });
    assert!(rx_dup.try_recv().unwrap().is_err());

    // Stop via `handle_wprsc_control_line`.
    let stop_line = serde_json::to_string(&WprscControlRequest::StopWireRecord).unwrap();
    let handle_stop = thread::spawn(move || {
        handle_wprsc_control_line(&stop_line, &caps, &cmd_tx, Duration::from_secs(2))
    });
    let stop_cmd = loop {
        if let Ok(cmd) = cmd_rx.try_recv() {
            break cmd;
        }
        thread::yield_now();
    };
    h.client.handle_control_command(stop_cmd);
    let stop_reply_json = handle_stop.join().unwrap().unwrap();
    let stopped: WireRecordStatus = serde_json::from_str(&stop_reply_json).unwrap();
    assert!(!stopped.active);
    assert!(stopped.bytes_written > 0);
    assert!(!h.client.collect_info().wire_record.unwrap().active);

    let _ = fs::remove_file(&trace_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_plain_pointer_cursor_degrades_gracefully_and_releases_on_drop() {
    use wprs_proto::serialization::wayland::CursorShape;

    use super::HostPointerLifecycleReq;
    use crate::client::HostPointer;

    let mut h = ClientDndHarness::new_with_relative_pointer(None, false);
    let seat = h.client.input.seat_objects[0].seat.clone();
    let plain_wl_ptr = h
        .client
        .globals
        .seat_state
        .get_pointer(&h.client.qh, &seat)
        .unwrap();
    let plain_pointer = HostPointer::with_plain(plain_wl_ptr, None, None);

    // `set_shape` degrades cleanly to a non-panicking `Ok(())` no-op.
    plain_pointer
        .set_shape(&h.conn, 1, CursorShape::Pointer)
        .unwrap();
    // `hide` forwards `wl_pointer.set_cursor(serial, None, 0, 0)` cleanly.
    plain_pointer.hide(1);
    h.conn.flush().unwrap();
    h.display.dispatch_clients(&mut h.host).unwrap();
    h.display.flush_clients().unwrap();

    h.host.pg_lifecycle.clear();
    drop(plain_pointer);
    h.conn.flush().unwrap();
    h.display.dispatch_clients(&mut h.host).unwrap();
    h.display.flush_clients().unwrap();
    assert!(
        h.host
            .pg_lifecycle
            .contains(&HostPointerLifecycleReq::PointerRelease),
        "HostPointer::with_plain must release wl_pointer on drop: {:?}",
        h.host.pg_lifecycle,
    );
}

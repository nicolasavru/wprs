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

//! Server wire tests for `xdg_toplevel_drag_v1`.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1;

use super::WaylandTestHarness;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::geometry::Point;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::ToplevelDragAttach;
use crate::serialization::wayland::ToplevelDragStart;
use crate::serialization::wayland::WlSurfaceId;

fn establish_pointer_press(
    h: &mut WaylandTestHarness,
    conn_id: u64,
    surface_id: WlSurfaceId,
    enter_serial: u32,
    press_serial: u32,
) -> u32 {
    h.client_data.last_button_serial = None;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Enter {
                    serial: enter_serial,
                },
            },
            PointerEvent {
                surface_id,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x110,
                    serial: press_serial,
                },
            },
        ])),
    );
    h.roundtrip();
    h.client_data
        .last_button_serial
        .expect("client must receive wl_pointer.button press serial")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_drag_v1_tab_tear_pre_commit_live_unmap_reattach_and_existing_window_wire() {
    let mut h = WaylandTestHarness::new(true);
    let (global_name, global_version) = h
        .client_data
        .xdg_toplevel_drag_global
        .expect("wprsd must advertise xdg_toplevel_drag_manager_v1.");
    assert_eq!(global_version, 1);
    let drag_mgr = h
        .client_data
        .xdg_toplevel_drag_manager
        .clone()
        .expect("wprsd must bind xdg_toplevel_drag_manager_v1.");
    let ddm = h.client_data.data_device_manager.clone().unwrap();
    let dd = h.client_data.data_device.clone().unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let spb = h.client_data.single_pixel_buffer_manager.clone().unwrap();
    let conn_id = h.conn_id.unwrap();

    // Create and commit origin toplevel.
    let origin_surf = compositor.create_surface(&h.qh, ());
    let origin_xdg = xdg_wm_base.get_xdg_surface(&origin_surf, &h.qh, ());
    let origin_tl = origin_xdg.get_toplevel(&h.qh, ());
    origin_surf.commit();
    h.roundtrip();
    let origin_sid = h.server_surface_id(&origin_surf);
    h.configure_toplevel(origin_sid);
    let buf = spb.create_u32_rgba_buffer(0, 0, 0, u32::MAX, &h.qh, ());
    origin_surf.attach(Some(&buf), 0, 0);
    origin_surf.commit();
    h.roundtrip();
    let client_id = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest { client, .. }) => Some(client),
            _ => None,
        })
        .unwrap();

    // 1. Tab-tearing workflow: get_xdg_toplevel_drag BEFORE start_drag, then
    //    create an uncommitted toplevel and call attach() BEFORE initial commit.
    let press_serial = establish_pointer_press(&mut h, conn_id, origin_sid, 100, 101);
    let source1 = ddm.create_data_source(&h.qh, ());
    source1.offer("application/x-tab".to_string());
    source1.set_actions(DndAction::Move);
    let drag1 = drag_mgr.get_xdg_toplevel_drag(&source1, &h.qh, ());
    dd.start_drag(Some(&source1), &origin_surf, None, press_serial);
    h.roundtrip();

    let start_drag1 = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => Some(sd),
            _ => None,
        })
        .expect("wprsd must emit StartDrag");
    assert_eq!(
        start_drag1.toplevel_drag,
        Some(ToplevelDragStart {
            initial_attach: None,
        })
    );
    let source_id_1 = start_drag1.source_id;

    // Create a brand new uncommitted toplevel and attach it before initial commit.
    let tear_surf = compositor.create_surface(&h.qh, ());
    let tear_xdg = xdg_wm_base.get_xdg_surface(&tear_surf, &h.qh, ());
    let tear_tl = tear_xdg.get_toplevel(&h.qh, ());
    drag1.attach(&tear_tl, -64, -18);
    h.roundtrip();
    let tear_sid = h.server_surface_id(&tear_surf);
    assert!(
        h.drain_requests().is_empty(),
        "Pre-commit attach must stay buffered until initial commit so destroying the uncommitted toplevel leaks nothing."
    );

    // Initial commit must emit ToplevelDragAttach STRICTLY BEFORE Surface::Commit.
    tear_surf.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let attach_idx = reqs
        .iter()
        .position(|r| {
            *r == Request::Data(DataRequest::SourceRequest(
                DataSourceRequest::ToplevelDragAttach {
                    source_id: source_id_1,
                    attach: ToplevelDragAttach {
                        toplevel: ClientSurface {
                            client: client_id,
                            surface: tear_sid,
                        },
                        offset: Point { x: -64, y: -18 },
                    },
                },
            ))
        })
        .expect("Initial commit must emit ToplevelDragAttach");
    let commit_idx = reqs
        .iter()
        .position(|r| {
            matches!(
                r,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                }) if *surface == tear_sid
            )
        })
        .expect("Initial commit must emit Surface::Commit");
    assert!(
        attach_idx < commit_idx,
        "ToplevelDragAttach must precede Surface::Commit on the wire: {reqs:?}"
    );

    // Map `tear_surf`, then unmap it (`attach(None)` + `commit()`), verifying
    // it auto-detaches so a subsequent `attach` on the same drag succeeds!
    h.configure_toplevel(tear_sid);
    tear_surf.attach(Some(&buf), 0, 0);
    tear_surf.commit();
    h.roundtrip();
    h.drain_requests();

    tear_surf.attach(None, 0, 0);
    tear_surf.commit();
    h.roundtrip();
    h.drain_requests();

    // Re-attach the already-committed toplevel immediately with a new offset.
    drag1.attach(&tear_tl, 12, 24);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: source_id_1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: tear_sid,
                    },
                    offset: Point { x: 12, y: 24 },
                },
            }
        ))]
    );

    // Destroying `tear_tl` also detaches it, letting another toplevel attach
    // during the same drag; also verify destroying `xdg_toplevel_drag_manager_v1`
    // leaves `drag1` alive and operational!
    drag_mgr.destroy();
    tear_tl.destroy();
    tear_xdg.destroy();
    tear_surf.destroy();
    h.roundtrip();
    h.drain_requests();

    drag1.attach(&origin_tl, 7, 9);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: source_id_1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: origin_sid,
                    },
                    offset: Point { x: 7, y: 9 },
                },
            }
        ))]
    );

    // Host `DnDDropPerformed` ends the drag so `drag1.destroy()` succeeds cleanly
    // BEFORE `DnDFinished` / `source1.destroy()`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDDropPerformed {
                source_id: source_id_1,
            },
        ))),
    );
    h.roundtrip();
    assert_eq!(h.client_data.data_source_drop_performed, 1);

    drag1.destroy();
    assert!(h.try_roundtrip().is_none());
    assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDFinished {
                source_id: source_id_1,
            },
        ))),
    );
    h.roundtrip();
    source1.destroy();
    h.roundtrip();

    // 2. Re-bind manager, then test existing-window workflow: attach existing
    //    mapped toplevel BEFORE `start_drag`, verify inline `initial_attach`.
    let registry = h.client_data.registry.clone().unwrap();
    let drag_mgr_2 = registry.bind::<XdgToplevelDragManagerV1, _, _>(global_name, 1, &h.qh, ());
    let press_serial_2 = establish_pointer_press(&mut h, conn_id, origin_sid, 200, 201);
    let source2 = ddm.create_data_source(&h.qh, ());
    source2.offer("application/x-window".to_string());
    source2.set_actions(DndAction::Move);
    let drag2 = drag_mgr_2.get_xdg_toplevel_drag(&source2, &h.qh, ());
    drag2.attach(&origin_tl, -15, -25);
    dd.start_drag(Some(&source2), &origin_surf, None, press_serial_2);
    h.roundtrip();

    let start_drag2 = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => Some(sd),
            _ => None,
        })
        .expect("wprsd must emit StartDrag with initial_attach");
    assert_eq!(
        start_drag2.toplevel_drag,
        Some(ToplevelDragStart {
            initial_attach: Some(ToplevelDragAttach {
                toplevel: ClientSurface {
                    client: client_id,
                    surface: origin_sid,
                },
                offset: Point { x: -15, y: -25 },
            }),
        })
    );

    // 3. `SessionLocked(true)` cancels active drag so `drag2.destroy()` succeeds
    //    cleanly and new drags while locked are immediately cancelled.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    h.roundtrip();
    assert_eq!(h.client_data.data_source_cancelled, 1);
    drag2.destroy();
    assert!(h.try_roundtrip().is_none());
    assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    source2.destroy();

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.roundtrip();

    // 4. Destroying an unused `NotStarted` drag succeeds cleanly, and `wprsc`
    //    disconnect ends an active drag so `destroy()` succeeds.
    let source3 = ddm.create_data_source(&h.qh, ());
    let drag3 = drag_mgr_2.get_xdg_toplevel_drag(&source3, &h.qh, ());
    drag3.destroy();
    assert!(h.try_roundtrip().is_none());
    source3.destroy();

    let press_serial_4 = establish_pointer_press(&mut h, conn_id, origin_sid, 300, 301);
    let source4 = ddm.create_data_source(&h.qh, ());
    let drag4 = drag_mgr_2.get_xdg_toplevel_drag(&source4, &h.qh, ());
    dd.start_drag(Some(&source4), &origin_surf, None, press_serial_4);
    h.roundtrip();
    h.state.handle_event(conn_id, RecvType::Disconnected);
    h.roundtrip();
    assert_eq!(h.client_data.data_source_cancelled, 2);
    drag4.destroy();
    assert!(h.try_roundtrip().is_none());
    assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);

    source4.destroy();
    drag_mgr_2.destroy();
    buf.destroy();
    origin_tl.destroy();
    origin_xdg.destroy();
    origin_surf.destroy();
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_drag_v1_protocol_errors_and_abrupt_disconnect_wire() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();

    // Helper: create a committed toplevel on an extra client and press pointer on it.
    let setup_extra_with_toplevel = |h: &mut WaylandTestHarness| {
        let mut c = h.add_extra_client();
        let comp = c.client_data.compositor.clone().unwrap();
        let wm = c.client_data.xdg_wm_base.clone().unwrap();
        let surf = comp.create_surface(&c.qh, ());
        let xdg = wm.get_xdg_surface(&surf, &c.qh, ());
        let tl = xdg.get_toplevel(&c.qh, ());
        surf.commit();
        h.roundtrip_extra(&mut c);
        let sid = h.server_surface_id(&surf);
        (c, surf, xdg, tl, sid)
    };

    // 1. `invalid_source`: duplicate `get_xdg_toplevel_drag` on the same source.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let _d1 = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let _d2 = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("duplicate get_xdg_toplevel_drag must post invalid_source");
        assert_eq!(
            err.code,
            xdg_toplevel_drag_manager_v1::Error::InvalidSource as u32
        );
        assert_eq!(
            err.object_interface,
            XdgToplevelDragManagerV1::interface().name
        );
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 2. `invalid_source`: `get_xdg_toplevel_drag` on a selection-used source.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        dd.set_selection(Some(&source), 1);
        let _d = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("selection source must post invalid_source");
        assert_eq!(
            err.code,
            xdg_toplevel_drag_manager_v1::Error::InvalidSource as u32
        );
        drop((tl, xdg, surf, c));
        h.roundtrip();
    }

    // 3. `invalid_source`: `wl_data_device.set_selection` on a toplevel-drag source.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let _d = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        dd.set_selection(Some(&source), 1);
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("set_selection on toplevel drag source must post invalid_source");
        assert_eq!(
            err.code,
            xdg_toplevel_drag_manager_v1::Error::InvalidSource as u32
        );
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 4. `invalid_source`: `get_xdg_toplevel_drag` AFTER `wl_data_device.start_drag`.
    {
        let (mut c, surf, xdg, tl, sid) = setup_extra_with_toplevel(&mut h);
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::PointerFrame(vec![
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Enter { serial: 400 },
                },
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Press {
                        button: 0x110,
                        serial: 401,
                    },
                },
            ])),
        );
        h.roundtrip_extra(&mut c);
        let serial = c.client_data.last_button_serial.unwrap();
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        dd.start_drag(Some(&source), &surf, None, serial);
        let _d = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("get_xdg_toplevel_drag after start_drag must post invalid_source");
        assert_eq!(
            err.code,
            xdg_toplevel_drag_manager_v1::Error::InvalidSource as u32
        );
        drop((tl, xdg, surf, c));
        h.roundtrip();
    }

    // 5. `toplevel_attached`: second `attach` while a toplevel is already attached.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let comp = c.client_data.compositor.clone().unwrap();
        let wm = c.client_data.xdg_wm_base.clone().unwrap();
        let surf2 = comp.create_surface(&c.qh, ());
        let xdg2 = wm.get_xdg_surface(&surf2, &c.qh, ());
        let tl2 = xdg2.get_toplevel(&c.qh, ());
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let drag = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        drag.attach(&tl, 1, 2);
        drag.attach(&tl2, 3, 4);
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("second attach while attached must post toplevel_attached");
        assert_eq!(
            err.code,
            xdg_toplevel_drag_v1::Error::ToplevelAttached as u32
        );
        drop((tl2, xdg2, surf2, tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 6. `ongoing_drag`: destroying `xdg_toplevel_drag_v1` while drag is Active.
    {
        let (mut c, surf, xdg, tl, sid) = setup_extra_with_toplevel(&mut h);
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::PointerFrame(vec![
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Enter { serial: 500 },
                },
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Press {
                        button: 0x110,
                        serial: 501,
                    },
                },
            ])),
        );
        h.roundtrip_extra(&mut c);
        let serial = c.client_data.last_button_serial.unwrap();
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let drag = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        dd.start_drag(Some(&source), &surf, None, serial);
        drag.destroy();
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("destroy during ongoing drag must post ongoing_drag");
        assert_eq!(err.code, xdg_toplevel_drag_v1::Error::OngoingDrag as u32);
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 7. Abrupt client disconnect during an active drag cleans up cleanly.
    {
        let (mut c, surf, xdg, tl, sid) = setup_extra_with_toplevel(&mut h);
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::PointerFrame(vec![
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Enter { serial: 600 },
                },
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Press {
                        button: 0x110,
                        serial: 601,
                    },
                },
            ])),
        );
        h.roundtrip_extra(&mut c);
        let serial = c.client_data.last_button_serial.unwrap();
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let _drag = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        dd.start_drag(Some(&source), &surf, None, serial);
        h.roundtrip_extra(&mut c);
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 1);
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }
}

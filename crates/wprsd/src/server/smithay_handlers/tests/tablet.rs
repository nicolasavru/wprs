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

//! Server wire tests for `zwp_tablet_v2` (v1 & v2) late-binding, stylus & pad
//! input dispatch, `SerialMap` integration, per-client isolation, surface
//! destruction, `SessionLocked`, abrupt disconnect, and `wprsc` disconnect
//! cleanup.

use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::tablet::TabletBusType;
use wprs_proto::serialization::tablet::TabletButtonState;
use wprs_proto::serialization::tablet::TabletCursorSurface;
use wprs_proto::serialization::tablet::TabletDescriptor;
use wprs_proto::serialization::tablet::TabletEvent;
use wprs_proto::serialization::tablet::TabletFeedbackTarget;
use wprs_proto::serialization::tablet::TabletId;
use wprs_proto::serialization::tablet::TabletPadDescriptor;
use wprs_proto::serialization::tablet::TabletPadGroupDescriptor;
use wprs_proto::serialization::tablet::TabletPadId;
use wprs_proto::serialization::tablet::TabletPadSource;
use wprs_proto::serialization::tablet::TabletRequest;
use wprs_proto::serialization::tablet::TabletToolCapability;
use wprs_proto::serialization::tablet::TabletToolDescriptor;
use wprs_proto::serialization::tablet::TabletToolId;
use wprs_proto::serialization::tablet::TabletToolType;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::Move;
use wprs_proto::serialization::xdg_shell::ToplevelRequest;
use wprs_proto::serialization::xdg_shell::ToplevelRequestPayload;

use super::WaylandTestHarness;
use super::WireTabletEvent;

fn last_committed_surface_id(reqs: &[Request]) -> WlSurfaceId {
    reqs.iter()
        .rev()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some(surface.surface),
            _ => None,
        })
        .expect("Expected SurfaceRequestPayload::Commit.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_zwp_tablet_v2_late_bind_v1_v2_stylus_pad_serial_map_and_isolation_wire() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    assert_eq!(h.client_data.tablet_manager_global.map(|(_, v)| v), Some(2));

    // Add tablet, tool, and pad BEFORE any remote client calls get_tablet_seat.
    let tablet_id = TabletId(1);
    let tool_id = TabletToolId(2);
    let pad_id = TabletPadId(3);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::TabletAdded {
            id: tablet_id,
            descriptor: TabletDescriptor {
                name: Some("Wacom Intuos Pro".to_string()),
                vid_pid: Some((0x056a, 0x0357)),
                paths: vec![
                    "/dev/input/event10".to_string(),
                    "/dev/input/event11".to_string(),
                ],
                bustype: Some(TabletBusType::Usb),
            },
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolAdded {
            id: tool_id,
            descriptor: TabletToolDescriptor {
                tool_type: Some(TabletToolType::Finger),
                hardware_serial: Some(0x1122_3344_5566_7788),
                hardware_id_wacom: Some(0x802),
                capabilities: vec![
                    TabletToolCapability::Tilt,
                    TabletToolCapability::Pressure,
                    TabletToolCapability::Distance,
                    TabletToolCapability::Rotation,
                    TabletToolCapability::Slider,
                    TabletToolCapability::Wheel,
                ],
            },
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::PadAdded {
            id: pad_id,
            descriptor: TabletPadDescriptor {
                paths: vec!["/dev/input/event12".to_string()],
                buttons: Some(4),
                groups: vec![TabletPadGroupDescriptor {
                    buttons: vec![0, 1],
                    rings: 1,
                    strips: 1,
                    dials: 1,
                    modes: Some(3),
                }],
            },
        })),
    );
    assert_eq!(h.state.tablet_manager_state.tablet_count(), 1);
    assert_eq!(h.state.tablet_manager_state.tool_count(), 1);
    assert_eq!(h.state.tablet_manager_state.pad_count(), 1);

    // Client 1 binds at v2 and calls get_tablet_seat -> receives full replay
    // including v2 bustype and dial.
    let c1_mgr = h.client_data.tablet_manager.clone().unwrap();
    let c1_seat = h.client_data.seat.clone().unwrap();
    let c1_tablet_seat = c1_mgr.get_tablet_seat(&c1_seat, &h.qh, ());
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 1);
    assert_eq!(h.client_data.tablet_proxies.len(), 1);
    assert_eq!(h.client_data.tool_proxies.len(), 1);
    assert_eq!(h.client_data.pad_proxies.len(), 1);
    assert_eq!(h.client_data.pad_group_proxies.len(), 1);
    assert_eq!(h.client_data.pad_ring_proxies.len(), 1);
    assert_eq!(h.client_data.pad_strip_proxies.len(), 1);
    assert_eq!(h.client_data.pad_dial_proxies.len(), 1);
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletName("Wacom Intuos Pro".to_string()))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletId(0x056a, 0x0357))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletPath(
                "/dev/input/event11".to_string()
            ))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::TabletBustype(3))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolType(0x145))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolHardwareSerial(
                0x1122_3344,
                0x5566_7788
            ))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadGroupModes(3))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadDone)
    );
    h.client_data.tablet_events.clear();

    // Destroying zwp_tablet_seat_v2 leaves existing child resources active.
    c1_tablet_seat.destroy();
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 0);

    // Client 2 binds zwp_tablet_manager_v2 at v1: must NOT receive bustype or dial!
    let mut c2 = h.add_extra_client();
    let (mgr_name, _) = c2.client_data.tablet_manager_global.unwrap();
    let c2_mgr_v1 = c2
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<ZwpTabletManagerV2, _, _>(mgr_name, 1, &c2.qh, ());
    let c2_seat = c2.client_data.seat.clone().unwrap();
    let _c2_tablet_seat = c2_mgr_v1.get_tablet_seat(&c2_seat, &c2.qh, ());
    h.roundtrip_extra(&mut c2);
    assert_eq!(c2.client_data.tablet_proxies.len(), 1);
    assert_eq!(c2.client_data.tool_proxies.len(), 1);
    assert_eq!(c2.client_data.pad_proxies.len(), 1);
    assert!(c2.client_data.pad_dial_proxies.is_empty());
    assert!(
        !c2.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::TabletBustype(_)))
    );
    c2.client_data.tablet_events.clear();

    // Create a committed toplevel on Client 1.
    let c1_comp = h.client_data.compositor.clone().unwrap();
    let c1_xdg = h.client_data.xdg_wm_base.clone().unwrap();
    let surf_a = c1_comp.create_surface(&h.qh, ());
    let xdg_a = c1_xdg.get_xdg_surface(&surf_a, &h.qh, ());
    let tl_a = xdg_a.get_toplevel(&h.qh, ());
    surf_a.commit();
    h.roundtrip();
    let sid_a = last_committed_surface_id(&h.drain_requests());

    // Deliver full stylus frame to Client 1's surface A.
    for ev in [
        TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid_a,
            serial: 500,
        },
        TabletEvent::ToolMotion {
            tool: tool_id,
            position: Point { x: 120.5, y: 80.25 },
        },
        TabletEvent::ToolDown {
            tool: tool_id,
            serial: 501,
        },
        TabletEvent::ToolPressure {
            tool: tool_id,
            pressure: 40000,
        },
        TabletEvent::ToolDistance {
            tool: tool_id,
            distance: 512,
        },
        TabletEvent::ToolTilt {
            tool: tool_id,
            tilt_x: -12.5,
            tilt_y: 18.0,
        },
        TabletEvent::ToolRotation {
            tool: tool_id,
            degrees: 33.5,
        },
        TabletEvent::ToolSlider {
            tool: tool_id,
            position: -1024,
        },
        TabletEvent::ToolWheel {
            tool: tool_id,
            degrees: 15.0,
            clicks: 1,
        },
        TabletEvent::ToolButton {
            tool: tool_id,
            serial: Some(502),
            button: 0x14b,
            state: TabletButtonState::Pressed,
        },
        TabletEvent::ToolFrame {
            tool: tool_id,
            time: 7000,
        },
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::Tablet(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);

    // Client 2 must remain completely isolated.
    assert!(c2.client_data.tablet_events.is_empty());

    let prox_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::ToolProximityIn { serial, .. } => Some(serial),
            _ => None,
        })
        .expect("Client 1 must receive ToolProximityIn");
    let down_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::ToolDown(s) => Some(s),
            _ => None,
        })
        .expect("Client 1 must receive ToolDown");
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolPressure(40000))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolDistance(512))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolSlider(-1024))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolFrame(7000))
    );

    // Client 1 calls set_cursor twice with the SAME proximity_in serial: first
    // custom cursor surface, then hidden (None). Both must map to host serial 500!
    let cursor_surf = c1_comp.create_surface(&h.qh, ());
    let c1_tool = h.client_data.tool_proxies[0].clone();
    c1_tool.set_cursor(prox_serial, Some(&cursor_surf), 6, 9);
    c1_tool.set_cursor(prox_serial, None, 0, 0);
    h.roundtrip();
    let reqs = h.drain_requests();
    let set_cursors: Vec<&TabletRequest> = reqs
        .iter()
        .filter_map(|r| match r {
            Request::Tablet(tr @ TabletRequest::SetCursor { .. }) => Some(tr),
            _ => None,
        })
        .collect();
    assert_eq!(set_cursors.len(), 2);
    assert!(matches!(
        set_cursors[0],
        TabletRequest::SetCursor {
            tool,
            serial: 500,
            cursor: Some(TabletCursorSurface {
                hotspot: Point { x: 6, y: 9 },
                ..
            }),
        } if *tool == tool_id
    ));
    assert_eq!(
        set_cursors[1],
        &TabletRequest::SetCursor {
            tool: tool_id,
            serial: 500,
            cursor: None,
        }
    );

    // Stylus down serial resolves xdg_toplevel.move via SerialMap to host serial 501!
    tl_a._move(&c1_seat, down_serial);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            payload: ToplevelRequestPayload::Move(Move { serial: 501 }),
            ..
        })
    )));

    // Pad enter + mode_switch + button + ring + strip + dial + set_feedback!
    for ev in [
        TabletEvent::PadEnter {
            pad: pad_id,
            tablet: tablet_id,
            surface_id: sid_a,
            serial: 600,
        },
        TabletEvent::PadGroupModeSwitch {
            pad: pad_id,
            group: 0,
            time: 7001,
            serial: 601,
            mode: 2,
        },
        TabletEvent::PadButton {
            pad: pad_id,
            time: 7002,
            button: 0,
            state: TabletButtonState::Pressed,
        },
        TabletEvent::PadRingSource {
            pad: pad_id,
            group: 0,
            ring: 0,
            source: TabletPadSource::Finger,
        },
        TabletEvent::PadRingAngle {
            pad: pad_id,
            group: 0,
            ring: 0,
            degrees: 135.0,
        },
        TabletEvent::PadRingFrame {
            pad: pad_id,
            group: 0,
            ring: 0,
            time: 7003,
        },
        TabletEvent::PadStripSource {
            pad: pad_id,
            group: 0,
            strip: 0,
            source: TabletPadSource::Finger,
        },
        TabletEvent::PadStripPosition {
            pad: pad_id,
            group: 0,
            strip: 0,
            position: 32000,
        },
        TabletEvent::PadStripFrame {
            pad: pad_id,
            group: 0,
            strip: 0,
            time: 7004,
        },
        TabletEvent::PadDialDelta {
            pad: pad_id,
            group: 0,
            dial: 0,
            value120: -120,
        },
        TabletEvent::PadDialFrame {
            pad: pad_id,
            group: 0,
            dial: 0,
            time: 7005,
        },
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::Tablet(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);
    assert!(c2.client_data.tablet_events.is_empty());

    let mode_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::PadGroupModeSwitch {
                serial, mode: 2, ..
            } => Some(serial),
            _ => None,
        })
        .expect("Client 1 must receive PadGroupModeSwitch");
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadRingAngle(135.0))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadStripPosition(32000))
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadDialDelta(-120))
    );

    // Client 1 calls set_feedback on button, ring, strip, and dial reusing the
    // SAME mode_switch serial (and Client 2 unfocused attempt is ignored).
    let c1_pad = h.client_data.pad_proxies[0].clone();
    let c1_ring = h.client_data.pad_ring_proxies[0].clone();
    let c1_strip = h.client_data.pad_strip_proxies[0].clone();
    let c1_dial = h.client_data.pad_dial_proxies[0].clone();
    c1_pad.set_feedback(0, "Undo".to_string(), mode_serial);
    c1_pad.set_feedback(3, "Reserved".to_string(), mode_serial); // reserved -> ignored
    c1_ring.set_feedback("Zoom".to_string(), mode_serial);
    c1_strip.set_feedback("Opacity".to_string(), mode_serial);
    c1_dial.set_feedback("Rotate".to_string(), mode_serial);
    c2.client_data.pad_proxies[0].set_feedback(0, "Spoof".to_string(), mode_serial);
    h.roundtrip();
    h.roundtrip_extra(&mut c2);

    let reqs = h.drain_requests();
    let feedbacks: Vec<(&TabletFeedbackTarget, &str, u32)> = reqs
        .iter()
        .filter_map(|r| match r {
            Request::Tablet(TabletRequest::SetFeedback {
                pad,
                target,
                description,
                serial,
            }) if *pad == pad_id => Some((target, description.as_str(), *serial)),
            _ => None,
        })
        .collect();
    assert_eq!(
        feedbacks,
        vec![
            (&TabletFeedbackTarget::Button { button: 0 }, "Undo", 601),
            (
                &TabletFeedbackTarget::Ring { group: 0, ring: 0 },
                "Zoom",
                601,
            ),
            (
                &TabletFeedbackTarget::Strip { group: 0, strip: 0 },
                "Opacity",
                601,
            ),
            (
                &TabletFeedbackTarget::Dial { group: 0, dial: 0 },
                "Rotate",
                601,
            ),
        ]
    );

    // Abrupt Client 2 disconnect cleans up its seat cleanly without affecting Client 1.
    drop(c2);
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 0);

    // Foreign wl_seat on get_tablet_seat initializes inert without panicking
    // or registering a seat or emitting devices.
    let _foreign_seat_handle = h.state.seat_state.new_wl_seat(&h.state.dh, "foreign");
    h.roundtrip();
    let foreign_seat = h
        .client_data
        .extra_seats
        .last()
        .cloned()
        .expect("Client must bind foreign wl_seat global.");
    h.client_data.tablet_events.clear();
    let inert_tseat = c1_mgr.get_tablet_seat(&foreign_seat, &h.qh, ());
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.seat_count(), 0);
    assert!(h.client_data.tablet_events.is_empty());
    inert_tseat.destroy();
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_zwp_tablet_v2_surface_destroy_lock_disconnect_and_role_error_wire() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();

    let c1_mgr = h.client_data.tablet_manager.clone().unwrap();
    let c1_seat = h.client_data.seat.clone().unwrap();
    let _c1_tseat = c1_mgr.get_tablet_seat(&c1_seat, &h.qh, ());
    h.roundtrip();

    let tablet_id = TabletId(1);
    let tool_id = TabletToolId(2);
    let pad_id = TabletPadId(3);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::TabletAdded {
            id: tablet_id,
            descriptor: TabletDescriptor::default(),
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolAdded {
            id: tool_id,
            descriptor: TabletToolDescriptor {
                tool_type: Some(TabletToolType::Pen),
                ..TabletToolDescriptor::default()
            },
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::PadAdded {
            id: pad_id,
            descriptor: TabletPadDescriptor {
                groups: vec![TabletPadGroupDescriptor {
                    buttons: vec![0],
                    rings: 1,
                    strips: 1,
                    dials: 0,
                    modes: Some(2),
                }],
                ..TabletPadDescriptor::default()
            },
        })),
    );
    h.roundtrip();

    let c1_comp = h.client_data.compositor.clone().unwrap();
    let c1_xdg = h.client_data.xdg_wm_base.clone().unwrap();
    let surf = c1_comp.create_surface(&h.qh, ());
    let xdg = c1_xdg.get_xdg_surface(&surf, &h.qh, ());
    let tl = xdg.get_toplevel(&h.qh, ());
    surf.commit();
    h.roundtrip();
    let sid = last_committed_surface_id(&h.drain_requests());
    h.client_data.tablet_events.clear();

    // Active stroke + pad ring/strip interaction on `surf`.
    for ev in [
        TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid,
            serial: 700,
        },
        TabletEvent::ToolDown {
            tool: tool_id,
            serial: 701,
        },
        TabletEvent::ToolButton {
            tool: tool_id,
            serial: Some(702),
            button: 0x14c,
            state: TabletButtonState::Pressed,
        },
        TabletEvent::ToolFrame {
            tool: tool_id,
            time: 8000,
        },
        TabletEvent::PadEnter {
            pad: pad_id,
            tablet: tablet_id,
            surface_id: sid,
            serial: 703,
        },
        TabletEvent::PadRingSource {
            pad: pad_id,
            group: 0,
            ring: 0,
            source: TabletPadSource::Finger,
        },
        TabletEvent::PadRingFrame {
            pad: pad_id,
            group: 0,
            ring: 0,
            time: 8001,
        },
    ] {
        h.state
            .handle_event(conn_id, RecvType::Object(Event::Tablet(ev)));
    }
    h.roundtrip();
    h.client_data.tablet_events.clear();

    // Destroying the focused surface synthesizes ToolUp + button release +
    // ToolProximityOut + ToolFrame AND PadRingStop + PadRingFrame + PadLeave.
    tl.destroy();
    xdg.destroy();
    surf.destroy();
    h.roundtrip();
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolUp)
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolProximityOut)
    );
    assert!(h.client_data.tablet_events.iter().any(|e| matches!(
        e,
        WireTabletEvent::ToolButton {
            button: 0x14c,
            pressed: false,
            ..
        }
    )));
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::PadRingStop)
    );
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::PadLeave { .. }))
    );

    // Create a second surface, focus it, then trigger SessionLocked(true):
    // strokes end cleanly while devices remain alive, and live input is suppressed
    // until SessionLocked(false).
    let surf2 = c1_comp.create_surface(&h.qh, ());
    let xdg2 = c1_xdg.get_xdg_surface(&surf2, &h.qh, ());
    let _tl2 = xdg2.get_toplevel(&h.qh, ());
    surf2.commit();
    h.roundtrip();
    let sid2 = last_committed_surface_id(&h.drain_requests());
    h.client_data.tablet_events.clear();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid2,
            serial: 800,
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolDown {
            tool: tool_id,
            serial: 801,
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolFrame {
            tool: tool_id,
            time: 8100,
        })),
    );
    h.roundtrip();
    h.client_data.tablet_events.clear();

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    h.roundtrip();
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolUp)
    );
    assert!(
        h.client_data
            .tablet_events
            .contains(&WireTabletEvent::ToolProximityOut)
    );
    assert_eq!(h.state.tablet_manager_state.tablet_count(), 1);
    h.client_data.tablet_events.clear();

    // Live proximity_in while locked is suppressed.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Tablet(TabletEvent::ToolProximityIn {
            tool: tool_id,
            tablet: tablet_id,
            surface_id: sid2,
            serial: 802,
        })),
    );
    h.roundtrip();
    assert!(h.client_data.tablet_events.is_empty());

    // Unlock and verify wprsc disconnect emits removed on pad, tool, and tablet
    // and clears all device tables.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(h.state.tablet_manager_state.tablet_count(), 0);
    assert_eq!(h.state.tablet_manager_state.tool_count(), 0);
    assert_eq!(h.state.tablet_manager_state.pad_count(), 0);
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::PadRemoved(_)))
    );
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::ToolRemoved(_)))
    );
    assert!(
        h.client_data
            .tablet_events
            .iter()
            .any(|e| matches!(e, WireTabletEvent::TabletRemoved(_)))
    );

    // Passing a surface that already has xdg_toplevel role to set_cursor raises
    // zwp_tablet_tool_v2::Error::Role.
    h.connect_wprsc();
    let conn_id2 = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::Tablet(TabletEvent::TabletAdded {
            id: TabletId(10),
            descriptor: TabletDescriptor::default(),
        })),
    );
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::Tablet(TabletEvent::ToolAdded {
            id: TabletToolId(20),
            descriptor: TabletToolDescriptor::default(),
        })),
    );
    h.roundtrip();
    h.client_data.tablet_events.clear();
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::Tablet(TabletEvent::ToolProximityIn {
            tool: TabletToolId(20),
            tablet: TabletId(10),
            surface_id: sid2,
            serial: 900,
        })),
    );
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::Tablet(TabletEvent::ToolFrame {
            tool: TabletToolId(20),
            time: 9000,
        })),
    );
    h.roundtrip();
    let prox_serial = h
        .client_data
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            WireTabletEvent::ToolProximityIn { serial, .. } => Some(serial),
            _ => None,
        })
        .unwrap();
    let new_tool = h.client_data.tool_proxies.last().unwrap().clone();
    new_tool.set_cursor(prox_serial, Some(&surf2), 0, 0);
    let err = h
        .try_roundtrip()
        .expect("Expected zwp_tablet_tool_v2::Error::Role protocol error");
    assert_eq!(err.code, 0);
}

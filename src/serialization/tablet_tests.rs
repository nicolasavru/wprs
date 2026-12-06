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

use super::*;
use crate::serialization::ClientId;
use crate::serialization::CoalesceOutcome;
use crate::serialization::Event;
use crate::serialization::OutboundPriority;
use crate::serialization::Request;
use crate::serialization::Serializable;

#[test]
fn test_tablet_validation_priority_and_non_coalescing() {
    let valid_motion = TabletEvent::ToolMotion {
        tool: TabletToolId(1),
        position: Point { x: 12.5, y: 34.25 },
    };
    assert!(valid_motion.is_valid());
    assert!(
        !TabletEvent::ToolMotion {
            tool: TabletToolId(1),
            position: Point {
                x: f64::NAN,
                y: 1.0,
            },
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::ToolMotion {
            tool: TabletToolId(1),
            position: Point {
                x: 1.0,
                y: f64::INFINITY,
            },
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::ToolTilt {
            tool: TabletToolId(1),
            tilt_x: f64::NEG_INFINITY,
            tilt_y: 0.0,
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::ToolRotation {
            tool: TabletToolId(1),
            degrees: f64::NAN,
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::ToolWheel {
            tool: TabletToolId(1),
            degrees: f64::INFINITY,
            clicks: 1,
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::PadRingAngle {
            pad: TabletPadId(1),
            group: 0,
            ring: 0,
            degrees: f64::NAN,
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::PadDialDelta {
            pad: TabletPadId(1),
            group: 0,
            dial: 0,
            value120: 0,
        }
        .is_valid()
    );
    assert!(
        TabletEvent::PadDialDelta {
            pad: TabletPadId(1),
            group: 0,
            dial: 0,
            value120: -120,
        }
        .is_valid()
    );

    // Reject interior NUL bytes in strings and oversized pad descriptors.
    assert!(
        !TabletEvent::TabletAdded {
            id: TabletId(1),
            descriptor: TabletDescriptor {
                name: Some("Wacom\0Intuos".to_string()),
                ..TabletDescriptor::default()
            },
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::TabletAdded {
            id: TabletId(1),
            descriptor: TabletDescriptor {
                paths: vec!["/dev/input/event\0".to_string()],
                ..TabletDescriptor::default()
            },
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::PadAdded {
            id: TabletPadId(1),
            descriptor: TabletPadDescriptor {
                paths: vec!["/dev/input/event\0".to_string()],
                ..TabletPadDescriptor::default()
            },
        }
        .is_valid()
    );
    assert!(
        !TabletEvent::PadAdded {
            id: TabletPadId(1),
            descriptor: TabletPadDescriptor {
                groups: vec![TabletPadGroupDescriptor {
                    rings: MAX_TABLET_PAD_CONTROLS_PER_GROUP + 1,
                    ..TabletPadGroupDescriptor::default()
                }],
                ..TabletPadDescriptor::default()
            },
        }
        .is_valid()
    );
    assert!(
        !TabletRequest::SetFeedback {
            pad: TabletPadId(1),
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "bad\0label".to_string(),
            serial: 1,
        }
        .is_valid()
    );
    assert!(
        TabletRequest::SetFeedback {
            pad: TabletPadId(1),
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "Undo".to_string(),
            serial: 1,
        }
        .is_valid()
    );

    // Priority and non-coalescing for Event::Tablet and Request::Tablet.
    let mut older_ev = Event::Tablet(valid_motion);
    let newer_ev = Event::Tablet(TabletEvent::ToolMotion {
        tool: TabletToolId(1),
        position: Point { x: 20.0, y: 40.0 },
    });
    assert_eq!(older_ev.priority(), OutboundPriority::Normal);
    assert_eq!(
        older_ev.try_coalesce(newer_ev.clone()),
        CoalesceOutcome::KeepSeparate(newer_ev)
    );

    let mut older_req = Request::Tablet(TabletRequest::SetCursor {
        tool: TabletToolId(1),
        serial: 7,
        cursor: None,
    });
    let newer_req = Request::Tablet(TabletRequest::SetCursor {
        tool: TabletToolId(1),
        serial: 7,
        cursor: Some(TabletCursorSurface {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2),
            },
            hotspot: Point { x: 3, y: 4 },
        }),
    });
    assert_eq!(older_req.priority(), OutboundPriority::Normal);
    assert_eq!(
        older_req.try_coalesce(newer_req.clone()),
        CoalesceOutcome::KeepSeparate(newer_req)
    );
}

#[test]
fn test_tablet_enum_conversions_roundtrip() {
    for (wire, client, server) in [
        (
            TabletBusType::Usb,
            client_tablet::Bustype::Usb,
            server_tablet::Bustype::Usb,
        ),
        (
            TabletBusType::Bluetooth,
            client_tablet::Bustype::Bluetooth,
            server_tablet::Bustype::Bluetooth,
        ),
        (
            TabletBusType::Virtual,
            client_tablet::Bustype::Virtual,
            server_tablet::Bustype::Virtual,
        ),
        (
            TabletBusType::Serial,
            client_tablet::Bustype::Serial,
            server_tablet::Bustype::Serial,
        ),
        (
            TabletBusType::I2c,
            client_tablet::Bustype::I2c,
            server_tablet::Bustype::I2c,
        ),
    ] {
        assert_eq!(TabletBusType::from_client(client), Some(wire));
        assert_eq!(wire.to_server(), server);
    }

    for (wire, client, server) in [
        (
            TabletToolType::Pen,
            client_tool::Type::Pen,
            server_tool::Type::Pen,
        ),
        (
            TabletToolType::Eraser,
            client_tool::Type::Eraser,
            server_tool::Type::Eraser,
        ),
        (
            TabletToolType::Brush,
            client_tool::Type::Brush,
            server_tool::Type::Brush,
        ),
        (
            TabletToolType::Pencil,
            client_tool::Type::Pencil,
            server_tool::Type::Pencil,
        ),
        (
            TabletToolType::Airbrush,
            client_tool::Type::Airbrush,
            server_tool::Type::Airbrush,
        ),
        (
            TabletToolType::Finger,
            client_tool::Type::Finger,
            server_tool::Type::Finger,
        ),
        (
            TabletToolType::Mouse,
            client_tool::Type::Mouse,
            server_tool::Type::Mouse,
        ),
        (
            TabletToolType::Lens,
            client_tool::Type::Lens,
            server_tool::Type::Lens,
        ),
    ] {
        assert_eq!(TabletToolType::from_client(client), Some(wire));
        assert_eq!(wire.to_server(), server);
    }

    for (wire, client, server) in [
        (
            TabletToolCapability::Tilt,
            client_tool::Capability::Tilt,
            server_tool::Capability::Tilt,
        ),
        (
            TabletToolCapability::Pressure,
            client_tool::Capability::Pressure,
            server_tool::Capability::Pressure,
        ),
        (
            TabletToolCapability::Distance,
            client_tool::Capability::Distance,
            server_tool::Capability::Distance,
        ),
        (
            TabletToolCapability::Rotation,
            client_tool::Capability::Rotation,
            server_tool::Capability::Rotation,
        ),
        (
            TabletToolCapability::Slider,
            client_tool::Capability::Slider,
            server_tool::Capability::Slider,
        ),
        (
            TabletToolCapability::Wheel,
            client_tool::Capability::Wheel,
            server_tool::Capability::Wheel,
        ),
    ] {
        assert_eq!(TabletToolCapability::from_client(client), Some(wire));
        assert_eq!(wire.to_server(), server);
    }

    assert_eq!(
        TabletButtonState::from_client_tool(client_tool::ButtonState::Pressed),
        Some(TabletButtonState::Pressed)
    );
    assert_eq!(
        TabletButtonState::Released.to_server_tool(),
        server_tool::ButtonState::Released
    );
    assert_eq!(
        TabletButtonState::from_client_pad(client_pad::ButtonState::Pressed),
        Some(TabletButtonState::Pressed)
    );
    assert_eq!(
        TabletButtonState::Released.to_server_pad(),
        server_pad::ButtonState::Released
    );
    assert_eq!(
        TabletPadSource::from_client_ring(client_pad_ring::Source::Finger),
        Some(TabletPadSource::Finger)
    );
    assert_eq!(
        TabletPadSource::Finger.to_server_ring(),
        server_pad_ring::Source::Finger
    );
    assert_eq!(
        TabletPadSource::from_client_strip(client_pad_strip::Source::Finger),
        Some(TabletPadSource::Finger)
    );
    assert_eq!(
        TabletPadSource::Finger.to_server_strip(),
        server_pad_strip::Source::Finger
    );
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_tablet_wire_rkyv_roundtrip() {
    let events = vec![
        Event::Tablet(TabletEvent::TabletAdded {
            id: TabletId(1),
            descriptor: TabletDescriptor {
                name: Some("Wacom Intuos Pro".to_string()),
                vid_pid: Some((0x056a, 0x0357)),
                paths: vec![
                    "/dev/input/event10".to_string(),
                    "/dev/input/event11".to_string(),
                ],
                bustype: Some(TabletBusType::Usb),
            },
        }),
        Event::Tablet(TabletEvent::ToolAdded {
            id: TabletToolId(2),
            descriptor: TabletToolDescriptor {
                tool_type: Some(TabletToolType::Pen),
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
        }),
        Event::Tablet(TabletEvent::PadAdded {
            id: TabletPadId(3),
            descriptor: TabletPadDescriptor {
                paths: vec!["/dev/input/event12".to_string()],
                buttons: Some(8),
                groups: vec![TabletPadGroupDescriptor {
                    buttons: vec![0, 1, 2, 3],
                    rings: 1,
                    strips: 2,
                    dials: 1,
                    modes: Some(3),
                }],
            },
        }),
        Event::Tablet(TabletEvent::ToolProximityIn {
            tool: TabletToolId(2),
            tablet: TabletId(1),
            surface_id: WlSurfaceId(9),
            serial: 100,
        }),
        Event::Tablet(TabletEvent::ToolDown {
            tool: TabletToolId(2),
            serial: 101,
        }),
        Event::Tablet(TabletEvent::ToolMotion {
            tool: TabletToolId(2),
            position: Point {
                x: 123.5,
                y: 456.25,
            },
        }),
        Event::Tablet(TabletEvent::ToolPressure {
            tool: TabletToolId(2),
            pressure: 32768,
        }),
        Event::Tablet(TabletEvent::ToolDistance {
            tool: TabletToolId(2),
            distance: 1024,
        }),
        Event::Tablet(TabletEvent::ToolTilt {
            tool: TabletToolId(2),
            tilt_x: -15.5,
            tilt_y: 22.25,
        }),
        Event::Tablet(TabletEvent::ToolRotation {
            tool: TabletToolId(2),
            degrees: 45.0,
        }),
        Event::Tablet(TabletEvent::ToolSlider {
            tool: TabletToolId(2),
            position: -12345,
        }),
        Event::Tablet(TabletEvent::ToolWheel {
            tool: TabletToolId(2),
            degrees: -15.0,
            clicks: -1,
        }),
        Event::Tablet(TabletEvent::ToolButton {
            tool: TabletToolId(2),
            serial: Some(102),
            button: 0x14b,
            state: TabletButtonState::Pressed,
        }),
        Event::Tablet(TabletEvent::ToolUp {
            tool: TabletToolId(2),
        }),
        Event::Tablet(TabletEvent::ToolProximityOut {
            tool: TabletToolId(2),
        }),
        Event::Tablet(TabletEvent::ToolFrame {
            tool: TabletToolId(2),
            time: 5000,
        }),
        Event::Tablet(TabletEvent::PadEnter {
            pad: TabletPadId(3),
            tablet: TabletId(1),
            surface_id: WlSurfaceId(9),
            serial: 200,
        }),
        Event::Tablet(TabletEvent::PadGroupModeSwitch {
            pad: TabletPadId(3),
            group: 0,
            time: 5001,
            serial: 201,
            mode: 1,
        }),
        Event::Tablet(TabletEvent::PadGroupButtons {
            pad: TabletPadId(3),
            group: 0,
            buttons: vec![0, 2],
        }),
        Event::Tablet(TabletEvent::PadButton {
            pad: TabletPadId(3),
            time: 5002,
            button: 0,
            state: TabletButtonState::Pressed,
        }),
        Event::Tablet(TabletEvent::PadRingSource {
            pad: TabletPadId(3),
            group: 0,
            ring: 0,
            source: TabletPadSource::Finger,
        }),
        Event::Tablet(TabletEvent::PadRingAngle {
            pad: TabletPadId(3),
            group: 0,
            ring: 0,
            degrees: 90.5,
        }),
        Event::Tablet(TabletEvent::PadRingStop {
            pad: TabletPadId(3),
            group: 0,
            ring: 0,
        }),
        Event::Tablet(TabletEvent::PadRingFrame {
            pad: TabletPadId(3),
            group: 0,
            ring: 0,
            time: 5003,
        }),
        Event::Tablet(TabletEvent::PadStripSource {
            pad: TabletPadId(3),
            group: 0,
            strip: 1,
            source: TabletPadSource::Finger,
        }),
        Event::Tablet(TabletEvent::PadStripPosition {
            pad: TabletPadId(3),
            group: 0,
            strip: 1,
            position: 40000,
        }),
        Event::Tablet(TabletEvent::PadStripStop {
            pad: TabletPadId(3),
            group: 0,
            strip: 1,
        }),
        Event::Tablet(TabletEvent::PadStripFrame {
            pad: TabletPadId(3),
            group: 0,
            strip: 1,
            time: 5004,
        }),
        Event::Tablet(TabletEvent::PadDialDelta {
            pad: TabletPadId(3),
            group: 0,
            dial: 0,
            value120: 120,
        }),
        Event::Tablet(TabletEvent::PadDialFrame {
            pad: TabletPadId(3),
            group: 0,
            dial: 0,
            time: 5005,
        }),
        Event::Tablet(TabletEvent::PadLeave {
            pad: TabletPadId(3),
            serial: Some(202),
        }),
        Event::Tablet(TabletEvent::PadRemoved(TabletPadId(3))),
        Event::Tablet(TabletEvent::ToolRemoved(TabletToolId(2))),
        Event::Tablet(TabletEvent::TabletRemoved(TabletId(1))),
    ];

    for event in &events {
        if let Event::Tablet(te) = event {
            assert!(te.is_valid(), "Expected valid TabletEvent: {te:?}");
        }
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(event).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(&decoded, event);
    }

    let requests = vec![
        Request::Tablet(TabletRequest::SetCursor {
            tool: TabletToolId(2),
            serial: 100,
            cursor: None,
        }),
        Request::Tablet(TabletRequest::SetCursor {
            tool: TabletToolId(2),
            serial: 100,
            cursor: Some(TabletCursorSurface {
                surface: ClientSurface {
                    client: ClientId(4),
                    surface: WlSurfaceId(9),
                },
                hotspot: Point { x: 8, y: 12 },
            }),
        }),
        Request::Tablet(TabletRequest::SetFeedback {
            pad: TabletPadId(3),
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "Brush size".to_string(),
            serial: 201,
        }),
        Request::Tablet(TabletRequest::SetFeedback {
            pad: TabletPadId(3),
            target: TabletFeedbackTarget::Ring { group: 0, ring: 0 },
            description: "Zoom".to_string(),
            serial: 201,
        }),
        Request::Tablet(TabletRequest::SetFeedback {
            pad: TabletPadId(3),
            target: TabletFeedbackTarget::Strip { group: 0, strip: 1 },
            description: "Opacity".to_string(),
            serial: 201,
        }),
        Request::Tablet(TabletRequest::SetFeedback {
            pad: TabletPadId(3),
            target: TabletFeedbackTarget::Dial { group: 0, dial: 0 },
            description: "Rotate canvas".to_string(),
            serial: 201,
        }),
    ];

    for req in &requests {
        if let Request::Tablet(tr) = req {
            assert!(tr.is_valid(), "Expected valid TabletRequest: {tr:?}");
        }
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(&decoded, req);
    }
}

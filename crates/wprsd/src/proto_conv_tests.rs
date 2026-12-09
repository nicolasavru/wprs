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

use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
use wprs_proto::file_dnd::clamp_file_dnd_actions;

use super::*;

#[test]
fn test_window_state_to_smithay_toplevel_state_set() {
    let suspended_only: ToplevelStateSet = WindowState::SUSPENDED.into_smithay();
    assert!(suspended_only.contains(XdgToplevelState::Suspended));
    assert!(!suspended_only.contains(XdgToplevelState::Activated));

    let combined: ToplevelStateSet = (WindowState::ACTIVATED
        | WindowState::MAXIMIZED
        | WindowState::TILED_LEFT
        | WindowState::SUSPENDED)
        .into_smithay();
    assert!(combined.contains(XdgToplevelState::Activated));
    assert!(combined.contains(XdgToplevelState::Maximized));
    assert!(combined.contains(XdgToplevelState::TiledLeft));
    assert!(combined.contains(XdgToplevelState::Suspended));
    assert!(!combined.contains(XdgToplevelState::Fullscreen));
    assert!(!combined.contains(XdgToplevelState::Resizing));
}

#[test]
fn test_content_type_and_single_pixel_buffer_smithay_conversions() {
    for (wire, smithay) in [
        (ContentType::None, SmithayContentType::None),
        (ContentType::Photo, SmithayContentType::Photo),
        (ContentType::Video, SmithayContentType::Video),
        (ContentType::Game, SmithayContentType::Game),
    ] {
        assert_eq!(ContentType::from_smithay(smithay), wire);
        assert_eq!(wire.into_smithay(), smithay);
    }

    let spb = SmithaySinglePixelBuffer {
        r: 1,
        g: 2,
        b: 3,
        a: u32::MAX,
    };
    assert_eq!(
        SinglePixelBuffer::from_smithay(&spb),
        SinglePixelBuffer {
            r: 1,
            g: 2,
            b: 3,
            a: u32::MAX,
        }
    );
}

#[test]
fn test_cursor_shape_smithay_roundtrip() {
    let cases = [
        (
            CursorShape::Default,
            SmithayCursorIcon::Default,
            SmithayCursorShape::Default,
            1u32,
        ),
        (
            CursorShape::ContextMenu,
            SmithayCursorIcon::ContextMenu,
            SmithayCursorShape::ContextMenu,
            2,
        ),
        (
            CursorShape::Help,
            SmithayCursorIcon::Help,
            SmithayCursorShape::Help,
            3,
        ),
        (
            CursorShape::Pointer,
            SmithayCursorIcon::Pointer,
            SmithayCursorShape::Pointer,
            4,
        ),
        (
            CursorShape::Progress,
            SmithayCursorIcon::Progress,
            SmithayCursorShape::Progress,
            5,
        ),
        (
            CursorShape::Wait,
            SmithayCursorIcon::Wait,
            SmithayCursorShape::Wait,
            6,
        ),
        (
            CursorShape::Cell,
            SmithayCursorIcon::Cell,
            SmithayCursorShape::Cell,
            7,
        ),
        (
            CursorShape::Crosshair,
            SmithayCursorIcon::Crosshair,
            SmithayCursorShape::Crosshair,
            8,
        ),
        (
            CursorShape::Text,
            SmithayCursorIcon::Text,
            SmithayCursorShape::Text,
            9,
        ),
        (
            CursorShape::VerticalText,
            SmithayCursorIcon::VerticalText,
            SmithayCursorShape::VerticalText,
            10,
        ),
        (
            CursorShape::Alias,
            SmithayCursorIcon::Alias,
            SmithayCursorShape::Alias,
            11,
        ),
        (
            CursorShape::Copy,
            SmithayCursorIcon::Copy,
            SmithayCursorShape::Copy,
            12,
        ),
        (
            CursorShape::Move,
            SmithayCursorIcon::Move,
            SmithayCursorShape::Move,
            13,
        ),
        (
            CursorShape::NoDrop,
            SmithayCursorIcon::NoDrop,
            SmithayCursorShape::NoDrop,
            14,
        ),
        (
            CursorShape::NotAllowed,
            SmithayCursorIcon::NotAllowed,
            SmithayCursorShape::NotAllowed,
            15,
        ),
        (
            CursorShape::Grab,
            SmithayCursorIcon::Grab,
            SmithayCursorShape::Grab,
            16,
        ),
        (
            CursorShape::Grabbing,
            SmithayCursorIcon::Grabbing,
            SmithayCursorShape::Grabbing,
            17,
        ),
        (
            CursorShape::EResize,
            SmithayCursorIcon::EResize,
            SmithayCursorShape::EResize,
            18,
        ),
        (
            CursorShape::NResize,
            SmithayCursorIcon::NResize,
            SmithayCursorShape::NResize,
            19,
        ),
        (
            CursorShape::NeResize,
            SmithayCursorIcon::NeResize,
            SmithayCursorShape::NeResize,
            20,
        ),
        (
            CursorShape::NwResize,
            SmithayCursorIcon::NwResize,
            SmithayCursorShape::NwResize,
            21,
        ),
        (
            CursorShape::SResize,
            SmithayCursorIcon::SResize,
            SmithayCursorShape::SResize,
            22,
        ),
        (
            CursorShape::SeResize,
            SmithayCursorIcon::SeResize,
            SmithayCursorShape::SeResize,
            23,
        ),
        (
            CursorShape::SwResize,
            SmithayCursorIcon::SwResize,
            SmithayCursorShape::SwResize,
            24,
        ),
        (
            CursorShape::WResize,
            SmithayCursorIcon::WResize,
            SmithayCursorShape::WResize,
            25,
        ),
        (
            CursorShape::EwResize,
            SmithayCursorIcon::EwResize,
            SmithayCursorShape::EwResize,
            26,
        ),
        (
            CursorShape::NsResize,
            SmithayCursorIcon::NsResize,
            SmithayCursorShape::NsResize,
            27,
        ),
        (
            CursorShape::NeswResize,
            SmithayCursorIcon::NeswResize,
            SmithayCursorShape::NeswResize,
            28,
        ),
        (
            CursorShape::NwseResize,
            SmithayCursorIcon::NwseResize,
            SmithayCursorShape::NwseResize,
            29,
        ),
        (
            CursorShape::ColResize,
            SmithayCursorIcon::ColResize,
            SmithayCursorShape::ColResize,
            30,
        ),
        (
            CursorShape::RowResize,
            SmithayCursorIcon::RowResize,
            SmithayCursorShape::RowResize,
            31,
        ),
        (
            CursorShape::AllScroll,
            SmithayCursorIcon::AllScroll,
            SmithayCursorShape::AllScroll,
            32,
        ),
        (
            CursorShape::ZoomIn,
            SmithayCursorIcon::ZoomIn,
            SmithayCursorShape::ZoomIn,
            33,
        ),
        (
            CursorShape::ZoomOut,
            SmithayCursorIcon::ZoomOut,
            SmithayCursorShape::ZoomOut,
            34,
        ),
        (
            CursorShape::DndAsk,
            SmithayCursorIcon::DndAsk,
            SmithayCursorShape::DndAsk,
            35,
        ),
        (
            CursorShape::AllResize,
            SmithayCursorIcon::AllResize,
            SmithayCursorShape::AllResize,
            36,
        ),
    ];
    for (wire, icon, server_shape, proto_val) in cases {
        assert_eq!(u32::from(server_shape), proto_val);
        assert_eq!(CursorShape::from_smithay(icon), wire);
        let roundtrip_icon: SmithayCursorIcon = wire.into_smithay();
        assert_eq!(roundtrip_icon, icon);
        assert_eq!(CursorShape::from_smithay(server_shape), wire);
        let roundtrip_shape: SmithayCursorShape = wire.into_smithay();
        assert_eq!(roundtrip_shape, server_shape);
    }
}

#[test]
fn test_tablet_and_dnd_server_conversions() {
    for (wire, server) in [
        (TabletBusType::Usb, server_tablet::Bustype::Usb),
        (TabletBusType::Bluetooth, server_tablet::Bustype::Bluetooth),
        (TabletBusType::Virtual, server_tablet::Bustype::Virtual),
        (TabletBusType::Serial, server_tablet::Bustype::Serial),
        (TabletBusType::I2c, server_tablet::Bustype::I2c),
    ] {
        let got: server_tablet::Bustype = wire.into_smithay();
        assert_eq!(got, server);
    }

    for (wire, server) in [
        (TabletToolType::Pen, server_tool::Type::Pen),
        (TabletToolType::Eraser, server_tool::Type::Eraser),
        (TabletToolType::Brush, server_tool::Type::Brush),
        (TabletToolType::Pencil, server_tool::Type::Pencil),
        (TabletToolType::Airbrush, server_tool::Type::Airbrush),
        (TabletToolType::Finger, server_tool::Type::Finger),
        (TabletToolType::Mouse, server_tool::Type::Mouse),
        (TabletToolType::Lens, server_tool::Type::Lens),
    ] {
        let got: server_tool::Type = wire.into_smithay();
        assert_eq!(got, server);
    }

    for (wire, server) in [
        (TabletToolCapability::Tilt, server_tool::Capability::Tilt),
        (
            TabletToolCapability::Pressure,
            server_tool::Capability::Pressure,
        ),
        (
            TabletToolCapability::Distance,
            server_tool::Capability::Distance,
        ),
        (
            TabletToolCapability::Rotation,
            server_tool::Capability::Rotation,
        ),
        (
            TabletToolCapability::Slider,
            server_tool::Capability::Slider,
        ),
        (TabletToolCapability::Wheel, server_tool::Capability::Wheel),
    ] {
        let got: server_tool::Capability = wire.into_smithay();
        assert_eq!(got, server);
    }

    let got_tool: server_tool::ButtonState = TabletButtonState::Released.into_smithay();
    assert_eq!(got_tool, server_tool::ButtonState::Released);
    let got_pad: server_pad::ButtonState = TabletButtonState::Pressed.into_smithay();
    assert_eq!(got_pad, server_pad::ButtonState::Pressed);
    let got_ring: server_pad_ring::Source = TabletPadSource::Finger.into_smithay();
    assert_eq!(got_ring, server_pad_ring::Source::Finger);
    let got_strip: server_pad_strip::Source = TabletPadSource::Finger.into_smithay();
    assert_eq!(got_strip, server_pad_strip::Source::Finger);

    // Verify ServerDndAction bit parity with `wprs_proto::file_dnd::clamp_file_dnd_actions`.
    let copy = u32::from(ServerDndAction::Copy);
    let mv = u32::from(ServerDndAction::Move);
    let ask = u32::from(ServerDndAction::Ask);
    let none = u32::from(ServerDndAction::None);
    assert_eq!((none, copy, mv, ask), (0, 1, 2, 4));
    assert_eq!(clamp_file_dnd_actions(copy | mv | ask), copy);
    assert_eq!(clamp_file_dnd_actions(mv | ask), none);
}

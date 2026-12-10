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

use smithay::input::pointer::CursorIcon as SmithayCursorIcon;
use smithay::reexports::wayland_protocols::wp::content_type::v1::server::wp_content_type_v1::Type as SmithayContentType;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1::Shape as SmithayCursorShape;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::State as XdgToplevelState;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::Mode as KdeDecorationMode;
use smithay::reexports::wayland_server::protocol::wl_output::Transform as SmithayWlTransform;
use smithay::reexports::wayland_server::protocol::wl_shm::Format as SmithayBufferFormat;
use smithay::utils::Logical;
use smithay::utils::Point as SmithayPoint;
use smithay::utils::Rectangle as SmithayRectangle;
use smithay::utils::Size as SmithaySize;
use smithay::utils::Transform as SmithayTransform;
use smithay::wayland::shell::xdg::ToplevelStateSet;
use smithay::wayland::shm::BufferData as SmithayBufferData;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferUserData as SmithaySinglePixelBuffer;

use super::*;

#[test]
fn test_geometry_smithay_roundtrip() {
    let p: SmithayPoint<i32, Logical> = (12, -34).into();
    let wire_p = Point::from_smithay(p);
    assert_eq!(wire_p, Point { x: 12, y: -34 });
    let back_p: SmithayPoint<i32, Logical> = wire_p.into_smithay();
    assert_eq!(back_p, p);

    let s: SmithaySize<i32, Logical> = (640, 480).into();
    let wire_s = Size::from_smithay(s);
    assert_eq!(wire_s, Size { w: 640, h: 480 });
    let back_s: SmithaySize<i32, Logical> = wire_s.into_smithay();
    assert_eq!(back_s, s);

    let r: SmithayRectangle<i32, Logical> = SmithayRectangle::new(p, s);
    let wire_r = Rectangle::from_smithay(r);
    assert_eq!(wire_r, Rectangle::new(12, -34, 640, 480));
}

#[test]
fn test_buffer_format_and_metadata_from_smithay() {
    assert_eq!(
        BufferFormat::try_from_smithay(SmithayBufferFormat::Argb8888).unwrap(),
        BufferFormat::Argb8888
    );
    assert_eq!(
        BufferFormat::try_from_smithay(SmithayBufferFormat::Xrgb8888).unwrap(),
        BufferFormat::Xrgb8888
    );
    assert!(BufferFormat::try_from_smithay(SmithayBufferFormat::Rgb888).is_err());

    let valid = SmithayBufferData {
        offset: 0,
        width: 16,
        height: 8,
        stride: 64,
        format: SmithayBufferFormat::Argb8888,
    };
    let meta = BufferMetadata::try_from_smithay(&valid).unwrap();
    assert_eq!(
        meta,
        BufferMetadata {
            width: 16,
            height: 8,
            stride: 64,
            format: BufferFormat::Argb8888,
        }
    );

    let invalid_stride = SmithayBufferData {
        stride: 12,
        ..valid
    };
    assert!(BufferMetadata::try_from_smithay(&invalid_stride).is_err());

    let smithay_spb = SmithaySinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x7FFF_FFFF,
        b: 0x4000_0000,
        a: u32::MAX,
    };
    assert_eq!(
        SinglePixelBuffer::from_smithay(&smithay_spb),
        SinglePixelBuffer {
            r: 0x8000_0000,
            g: 0x7FFF_FFFF,
            b: 0x4000_0000,
            a: u32::MAX,
        }
    );
}

#[test]
fn test_window_state_into_smithay_toplevel_states() {
    let ws = WindowState::ACTIVATED
        | WindowState::MAXIMIZED
        | WindowState::TILED_LEFT
        | WindowState::SUSPENDED;
    let states: ToplevelStateSet = ws.into_smithay();
    assert!(states.contains(XdgToplevelState::Activated));
    assert!(states.contains(XdgToplevelState::Maximized));
    assert!(states.contains(XdgToplevelState::TiledLeft));
    assert!(states.contains(XdgToplevelState::Suspended));
    assert!(!states.contains(XdgToplevelState::Fullscreen));
    assert!(!states.contains(XdgToplevelState::Resizing));
    assert!(!states.contains(XdgToplevelState::TiledRight));
    assert!(!states.contains(XdgToplevelState::TiledTop));
    assert!(!states.contains(XdgToplevelState::TiledBottom));
}

#[test]
fn test_decoration_transform_and_source_metadata_conversions() {
    assert_eq!(
        DecorationMode::try_from_smithay(XdgDecorationMode::ClientSide).unwrap(),
        DecorationMode::Client
    );
    assert_eq!(
        DecorationMode::try_from_smithay(XdgDecorationMode::ServerSide).unwrap(),
        DecorationMode::Server
    );
    assert_eq!(
        DecorationMode::Client.into_smithay(),
        XdgDecorationMode::ClientSide
    );
    assert_eq!(
        DecorationMode::Server.into_smithay(),
        XdgDecorationMode::ServerSide
    );
    assert_eq!(
        DecorationMode::try_from_smithay(KdeDecorationMode::Client).unwrap(),
        DecorationMode::Client
    );
    assert_eq!(
        DecorationMode::try_from_smithay(KdeDecorationMode::Server).unwrap(),
        DecorationMode::Server
    );

    for (smithay_t, wl_t, wire_t) in [
        (
            SmithayTransform::Normal,
            SmithayWlTransform::Normal,
            Transform::Normal,
        ),
        (
            SmithayTransform::_90,
            SmithayWlTransform::_90,
            Transform::_90,
        ),
        (
            SmithayTransform::_180,
            SmithayWlTransform::_180,
            Transform::_180,
        ),
        (
            SmithayTransform::_270,
            SmithayWlTransform::_270,
            Transform::_270,
        ),
        (
            SmithayTransform::Flipped,
            SmithayWlTransform::Flipped,
            Transform::Flipped,
        ),
        (
            SmithayTransform::Flipped90,
            SmithayWlTransform::Flipped90,
            Transform::Flipped90,
        ),
        (
            SmithayTransform::Flipped180,
            SmithayWlTransform::Flipped180,
            Transform::Flipped180,
        ),
        (
            SmithayTransform::Flipped270,
            SmithayWlTransform::Flipped270,
            Transform::Flipped270,
        ),
    ] {
        assert_eq!(Transform::from_smithay(smithay_t), wire_t);
        assert_eq!(Transform::from_smithay(wl_t), wire_t);
        assert_eq!(wire_t.into_smithay(), smithay_t);
    }
}

#[test]
fn test_content_type_smithay_conversions() {
    for (wire, smithay) in [
        (ContentType::None, SmithayContentType::None),
        (ContentType::Photo, SmithayContentType::Photo),
        (ContentType::Video, SmithayContentType::Video),
        (ContentType::Game, SmithayContentType::Game),
    ] {
        assert_eq!(ContentType::from_smithay(smithay), wire);
        assert_eq!(wire.into_smithay(), smithay);
    }
}

#[test]
fn test_cursor_shape_smithay_exhaustive_conversions() {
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

    assert_eq!(cases.len(), 36);
    for (wire, icon, server_shape, proto_val) in cases {
        assert_eq!(u32::from(server_shape), proto_val);
        assert_eq!(CursorShape::from_smithay(icon), wire);
        assert_eq!(IntoSmithay::<SmithayCursorIcon>::into_smithay(wire), icon);
        assert_eq!(CursorShape::from_smithay(server_shape), wire);
        assert_eq!(
            IntoSmithay::<SmithayCursorShape>::into_smithay(wire),
            server_shape
        );
    }
}

#[test]
fn test_pointer_constraint_lifetime_from_smithay() {
    assert_eq!(
        PointerConstraintLifetime::try_from_smithay(SmithayPointerConstraintLifetime::Oneshot)
            .unwrap(),
        PointerConstraintLifetime::Oneshot
    );
    assert_eq!(
        PointerConstraintLifetime::try_from_smithay(SmithayPointerConstraintLifetime::Persistent)
            .unwrap(),
        PointerConstraintLifetime::Persistent
    );
}

#[test]
fn test_text_input_enums_from_smithay() {
    assert_eq!(
        TextInputChangeCause::from_smithay(SmithayTextInputChangeCause::InputMethod),
        TextInputChangeCause::InputMethod
    );
    assert_eq!(
        TextInputChangeCause::from_smithay(SmithayTextInputChangeCause::Other),
        TextInputChangeCause::Other
    );
    assert_eq!(
        TextInputContentPurpose::from_smithay(SmithayTextInputContentPurpose::Password),
        TextInputContentPurpose::Password
    );
    assert_eq!(
        TextInputContentPurpose::from_smithay(SmithayTextInputContentPurpose::Terminal),
        TextInputContentPurpose::Terminal
    );
}

#[test]
fn test_tablet_server_conversions() {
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
    let got_tool_pressed: server_tool::ButtonState = TabletButtonState::Pressed.into_smithay();
    assert_eq!(got_tool_pressed, server_tool::ButtonState::Pressed);
    let got_pad: server_pad::ButtonState = TabletButtonState::Pressed.into_smithay();
    assert_eq!(got_pad, server_pad::ButtonState::Pressed);
    let got_pad_rel: server_pad::ButtonState = TabletButtonState::Released.into_smithay();
    assert_eq!(got_pad_rel, server_pad::ButtonState::Released);
    let got_ring: server_pad_ring::Source = TabletPadSource::Finger.into_smithay();
    assert_eq!(got_ring, server_pad_ring::Source::Finger);
    let got_strip: server_pad_strip::Source = TabletPadSource::Finger.into_smithay();
    assert_eq!(got_strip, server_pad_strip::Source::Finger);
}

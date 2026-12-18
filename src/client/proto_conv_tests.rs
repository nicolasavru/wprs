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

use std::num::NonZeroU32;

use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisRelativeDirection as SctkAxisRelativeDirection;
use smithay_client_toolkit::reexports::client::protocol::wl_shm::Format as SctkBufferFormat;
use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::Type as SctkContentType;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as SctkCursorShape;
use smithay_client_toolkit::seat::keyboard::RawModifiers as SctkRawModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo as SctkRepeatInfo;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;
use smithay_client_toolkit::seat::pointer::CursorIcon as SctkCursorIcon;
use smithay_client_toolkit::shell::xdg::popup::ConfigureKind;
use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;

use super::*;

#[test]
fn test_buffer_format_sctk_roundtrip() {
    assert_eq!(
        BufferFormat::try_from_sctk(SctkBufferFormat::Argb8888).unwrap(),
        BufferFormat::Argb8888
    );
    assert_eq!(
        BufferFormat::try_from_sctk(SctkBufferFormat::Xrgb8888).unwrap(),
        BufferFormat::Xrgb8888
    );
    assert!(BufferFormat::try_from_sctk(SctkBufferFormat::Rgb888).is_err());
    assert_eq!(
        BufferFormat::Argb8888.into_sctk(),
        SctkBufferFormat::Argb8888
    );
    assert_eq!(
        BufferFormat::Xrgb8888.into_sctk(),
        SctkBufferFormat::Xrgb8888
    );
}

#[test]
fn test_window_state_and_configure_from_sctk() {
    let csd = CsdWindowState::ACTIVATED
        | CsdWindowState::RESIZING
        | CsdWindowState::TILED_BOTTOM
        | CsdWindowState::SUSPENDED;
    let wire = WindowState::from_sctk(csd);
    assert!(wire.contains(WindowState::ACTIVATED));
    assert!(wire.contains(WindowState::RESIZING));
    assert!(wire.contains(WindowState::TILED_BOTTOM));
    assert!(wire.is_suspended());
    assert!(!wire.contains(WindowState::MAXIMIZED));

    let active_only = WindowState::from_sctk(CsdWindowState::ACTIVATED);
    assert!(!active_only.is_suspended());

    assert_eq!(
        PopupConfigureKind::from_sctk(ConfigureKind::Initial),
        PopupConfigureKind::Initial
    );
    assert_eq!(
        PopupConfigureKind::from_sctk(ConfigureKind::Reactive),
        PopupConfigureKind::Reactive
    );
    assert_eq!(
        PopupConfigureKind::from_sctk(ConfigureKind::Reposition { token: 99 }),
        PopupConfigureKind::Reposition { token: 99 }
    );
}

#[test]
fn test_input_transform_and_decoration_from_sctk() {
    let rate = NonZeroU32::new(25).unwrap();
    assert_eq!(
        RepeatInfo::from_sctk(SctkRepeatInfo::Repeat { rate, delay: 400 }),
        RepeatInfo::Repeat { rate, delay: 400 }
    );
    assert_eq!(
        RepeatInfo::from_sctk(SctkRepeatInfo::Disable),
        RepeatInfo::Disable
    );

    let mods = RawModifiers::from_sctk(SctkRawModifiers {
        depressed: 0x05,
        latched: 0x02,
        locked: 0x12,
    });
    assert_eq!(
        mods,
        RawModifiers {
            depressed: 0x05,
            latched: 0x02,
            locked: 0x12,
        }
    );

    assert_eq!(
        DecorationMode::from_sctk(SctkDecorationMode::Client),
        DecorationMode::Client
    );
    assert_eq!(
        DecorationMode::Server.into_sctk(),
        SctkDecorationMode::Server
    );

    for (sctk_t, wire_t) in [
        (SctkTransform::Normal, Transform::Normal),
        (SctkTransform::_90, Transform::_90),
        (SctkTransform::_180, Transform::_180),
        (SctkTransform::_270, Transform::_270),
        (SctkTransform::Flipped, Transform::Flipped),
        (SctkTransform::Flipped90, Transform::Flipped90),
        (SctkTransform::Flipped180, Transform::Flipped180),
        (SctkTransform::Flipped270, Transform::Flipped270),
    ] {
        assert_eq!(Transform::from_sctk(sctk_t), wire_t);
        assert_eq!(wire_t.into_sctk(), sctk_t);
    }
}

#[test]
fn test_axis_scroll_from_sctk() {
    // `wl_pointer` v8+: `value120` populated, deprecated `discrete == 0`.
    for (value120, absolute, rel_dir, expected_dir) in [
        (
            120,
            15.0,
            Some(SctkAxisRelativeDirection::Identical),
            AxisRelativeDirection::Identical,
        ),
        (
            -120,
            -15.0,
            Some(SctkAxisRelativeDirection::Inverted),
            AxisRelativeDirection::Inverted,
        ),
        (60, 7.5, None, AxisRelativeDirection::Identical),
    ] {
        let converted = AxisScroll::from_sctk(SctkAxisScroll {
            absolute,
            discrete: 0,
            value120,
            relative_direction: rel_dir,
            stop: false,
        });
        assert_eq!(
            converted,
            AxisScroll {
                absolute,
                v120: value120,
                relative_direction: expected_dir,
                stop: false,
            }
        );
    }

    // `wl_pointer` v5-v7: `discrete` populated, `value120 == 0`.
    for (discrete, expected_v120) in [
        (1, 120),
        (-2, -240),
        (i32::MAX, i32::MAX),
        (i32::MIN, i32::MIN),
    ] {
        let converted = AxisScroll::from_sctk(SctkAxisScroll {
            absolute: 15.0,
            discrete,
            value120: 0,
            relative_direction: None,
            stop: false,
        });
        assert_eq!(
            converted,
            AxisScroll {
                absolute: 15.0,
                v120: expected_v120,
                relative_direction: AxisRelativeDirection::Identical,
                stop: false,
            }
        );
    }

    // Continuous touchpad scroll: `absolute != 0.0`, `discrete == 0`, `value120 == 0`.
    let continuous = AxisScroll::from_sctk(SctkAxisScroll {
        absolute: 12.25,
        discrete: 0,
        value120: 0,
        relative_direction: Some(SctkAxisRelativeDirection::Inverted),
        stop: true,
    });
    assert_eq!(
        continuous,
        AxisScroll {
            absolute: 12.25,
            v120: 0,
            relative_direction: AxisRelativeDirection::Inverted,
            stop: true,
        }
    );

    // If both `value120` and `discrete` are non-zero, `value120` takes precedence.
    let both = AxisScroll::from_sctk(SctkAxisScroll {
        absolute: 7.5,
        discrete: 1,
        value120: 60,
        relative_direction: None,
        stop: false,
    });
    assert_eq!(both.v120, 60);
}

#[test]
fn test_content_type_sctk_conversions() {
    for (wire, sctk) in [
        (ContentType::None, SctkContentType::None),
        (ContentType::Photo, SctkContentType::Photo),
        (ContentType::Video, SctkContentType::Video),
        (ContentType::Game, SctkContentType::Game),
    ] {
        assert_eq!(ContentType::from_sctk(sctk), wire);
        assert_eq!(wire.into_sctk(), sctk);
    }
}

#[test]
fn test_cursor_shape_sctk_exhaustive_conversions_and_v1_fallback() {
    let cases = [
        (
            CursorShape::Default,
            SctkCursorIcon::Default,
            SctkCursorShape::Default,
            1u32,
        ),
        (
            CursorShape::ContextMenu,
            SctkCursorIcon::ContextMenu,
            SctkCursorShape::ContextMenu,
            2,
        ),
        (
            CursorShape::Help,
            SctkCursorIcon::Help,
            SctkCursorShape::Help,
            3,
        ),
        (
            CursorShape::Pointer,
            SctkCursorIcon::Pointer,
            SctkCursorShape::Pointer,
            4,
        ),
        (
            CursorShape::Progress,
            SctkCursorIcon::Progress,
            SctkCursorShape::Progress,
            5,
        ),
        (
            CursorShape::Wait,
            SctkCursorIcon::Wait,
            SctkCursorShape::Wait,
            6,
        ),
        (
            CursorShape::Cell,
            SctkCursorIcon::Cell,
            SctkCursorShape::Cell,
            7,
        ),
        (
            CursorShape::Crosshair,
            SctkCursorIcon::Crosshair,
            SctkCursorShape::Crosshair,
            8,
        ),
        (
            CursorShape::Text,
            SctkCursorIcon::Text,
            SctkCursorShape::Text,
            9,
        ),
        (
            CursorShape::VerticalText,
            SctkCursorIcon::VerticalText,
            SctkCursorShape::VerticalText,
            10,
        ),
        (
            CursorShape::Alias,
            SctkCursorIcon::Alias,
            SctkCursorShape::Alias,
            11,
        ),
        (
            CursorShape::Copy,
            SctkCursorIcon::Copy,
            SctkCursorShape::Copy,
            12,
        ),
        (
            CursorShape::Move,
            SctkCursorIcon::Move,
            SctkCursorShape::Move,
            13,
        ),
        (
            CursorShape::NoDrop,
            SctkCursorIcon::NoDrop,
            SctkCursorShape::NoDrop,
            14,
        ),
        (
            CursorShape::NotAllowed,
            SctkCursorIcon::NotAllowed,
            SctkCursorShape::NotAllowed,
            15,
        ),
        (
            CursorShape::Grab,
            SctkCursorIcon::Grab,
            SctkCursorShape::Grab,
            16,
        ),
        (
            CursorShape::Grabbing,
            SctkCursorIcon::Grabbing,
            SctkCursorShape::Grabbing,
            17,
        ),
        (
            CursorShape::EResize,
            SctkCursorIcon::EResize,
            SctkCursorShape::EResize,
            18,
        ),
        (
            CursorShape::NResize,
            SctkCursorIcon::NResize,
            SctkCursorShape::NResize,
            19,
        ),
        (
            CursorShape::NeResize,
            SctkCursorIcon::NeResize,
            SctkCursorShape::NeResize,
            20,
        ),
        (
            CursorShape::NwResize,
            SctkCursorIcon::NwResize,
            SctkCursorShape::NwResize,
            21,
        ),
        (
            CursorShape::SResize,
            SctkCursorIcon::SResize,
            SctkCursorShape::SResize,
            22,
        ),
        (
            CursorShape::SeResize,
            SctkCursorIcon::SeResize,
            SctkCursorShape::SeResize,
            23,
        ),
        (
            CursorShape::SwResize,
            SctkCursorIcon::SwResize,
            SctkCursorShape::SwResize,
            24,
        ),
        (
            CursorShape::WResize,
            SctkCursorIcon::WResize,
            SctkCursorShape::WResize,
            25,
        ),
        (
            CursorShape::EwResize,
            SctkCursorIcon::EwResize,
            SctkCursorShape::EwResize,
            26,
        ),
        (
            CursorShape::NsResize,
            SctkCursorIcon::NsResize,
            SctkCursorShape::NsResize,
            27,
        ),
        (
            CursorShape::NeswResize,
            SctkCursorIcon::NeswResize,
            SctkCursorShape::NeswResize,
            28,
        ),
        (
            CursorShape::NwseResize,
            SctkCursorIcon::NwseResize,
            SctkCursorShape::NwseResize,
            29,
        ),
        (
            CursorShape::ColResize,
            SctkCursorIcon::ColResize,
            SctkCursorShape::ColResize,
            30,
        ),
        (
            CursorShape::RowResize,
            SctkCursorIcon::RowResize,
            SctkCursorShape::RowResize,
            31,
        ),
        (
            CursorShape::AllScroll,
            SctkCursorIcon::AllScroll,
            SctkCursorShape::AllScroll,
            32,
        ),
        (
            CursorShape::ZoomIn,
            SctkCursorIcon::ZoomIn,
            SctkCursorShape::ZoomIn,
            33,
        ),
        (
            CursorShape::ZoomOut,
            SctkCursorIcon::ZoomOut,
            SctkCursorShape::ZoomOut,
            34,
        ),
        (
            CursorShape::DndAsk,
            SctkCursorIcon::DndAsk,
            SctkCursorShape::DndAsk,
            35,
        ),
        (
            CursorShape::AllResize,
            SctkCursorIcon::AllResize,
            SctkCursorShape::AllResize,
            36,
        ),
    ];

    assert_eq!(cases.len(), 36);
    for (wire, icon, client_shape, proto_val) in cases {
        assert_eq!(u32::from(client_shape), proto_val);
        assert_eq!(CursorShape::from_sctk(client_shape), wire);
        assert_eq!(IntoSctk::<SctkCursorShape>::into_sctk(wire), client_shape);
        assert_eq!(IntoSctk::<SctkCursorIcon>::into_sctk(wire), icon);
        assert_eq!(wire.to_wp_shape(2), client_shape);
        let v1_shape = wire.to_wp_shape(1);
        assert!(u32::from(v1_shape) <= 34);
    }
    assert_eq!(CursorShape::DndAsk.to_wp_shape(1), SctkCursorShape::Copy);
    assert_eq!(CursorShape::AllResize.to_wp_shape(1), SctkCursorShape::Move);
}

#[test]
fn test_pointer_constraint_lifetime_into_sctk() {
    assert_eq!(
        PointerConstraintLifetime::Oneshot.into_sctk(),
        SctkPointerConstraintLifetime::Oneshot
    );
    assert_eq!(
        PointerConstraintLifetime::Persistent.into_sctk(),
        SctkPointerConstraintLifetime::Persistent
    );
}

#[test]
fn test_text_input_into_sctk_and_hint_mask() {
    assert_eq!(
        TextInputChangeCause::InputMethod.into_sctk(),
        SctkTextInputChangeCause::InputMethod
    );
    assert_eq!(
        TextInputChangeCause::Other.into_sctk(),
        SctkTextInputChangeCause::Other
    );
    assert_eq!(
        TextInputContentPurpose::Password.into_sctk(),
        SctkTextInputContentPurpose::Password
    );
    assert_eq!(
        TextInputContentPurpose::Terminal.into_sctk(),
        SctkTextInputContentPurpose::Terminal
    );
    let ct = TextInputContentType {
        hint: 0xffff_ffff,
        purpose: TextInputContentPurpose::Password,
    };
    assert_eq!(ct.sctk_hint().bits(), TEXT_INPUT_CONTENT_HINT_V1_MASK);
}

#[test]
fn test_tablet_client_conversions() {
    for (client, wire) in [
        (client_tablet::Bustype::Usb, TabletBusType::Usb),
        (client_tablet::Bustype::Bluetooth, TabletBusType::Bluetooth),
        (client_tablet::Bustype::Virtual, TabletBusType::Virtual),
        (client_tablet::Bustype::Serial, TabletBusType::Serial),
        (client_tablet::Bustype::I2c, TabletBusType::I2c),
    ] {
        assert_eq!(tablet_bus_type_from_client(client), Some(wire));
    }

    for (client, wire) in [
        (client_tool::Type::Pen, TabletToolType::Pen),
        (client_tool::Type::Eraser, TabletToolType::Eraser),
        (client_tool::Type::Brush, TabletToolType::Brush),
        (client_tool::Type::Pencil, TabletToolType::Pencil),
        (client_tool::Type::Airbrush, TabletToolType::Airbrush),
        (client_tool::Type::Finger, TabletToolType::Finger),
        (client_tool::Type::Mouse, TabletToolType::Mouse),
        (client_tool::Type::Lens, TabletToolType::Lens),
    ] {
        assert_eq!(tablet_tool_type_from_client(client), Some(wire));
    }

    for (client, wire) in [
        (client_tool::Capability::Tilt, TabletToolCapability::Tilt),
        (
            client_tool::Capability::Pressure,
            TabletToolCapability::Pressure,
        ),
        (
            client_tool::Capability::Distance,
            TabletToolCapability::Distance,
        ),
        (
            client_tool::Capability::Rotation,
            TabletToolCapability::Rotation,
        ),
        (
            client_tool::Capability::Slider,
            TabletToolCapability::Slider,
        ),
        (client_tool::Capability::Wheel, TabletToolCapability::Wheel),
    ] {
        assert_eq!(tablet_tool_capability_from_client(client), Some(wire));
    }

    assert_eq!(
        tablet_button_state_from_client_tool(client_tool::ButtonState::Released),
        Some(TabletButtonState::Released)
    );
    assert_eq!(
        tablet_button_state_from_client_tool(client_tool::ButtonState::Pressed),
        Some(TabletButtonState::Pressed)
    );
    assert_eq!(
        tablet_button_state_from_client_pad(client_pad::ButtonState::Released),
        Some(TabletButtonState::Released)
    );
    assert_eq!(
        tablet_button_state_from_client_pad(client_pad::ButtonState::Pressed),
        Some(TabletButtonState::Pressed)
    );
    assert_eq!(
        tablet_pad_source_from_client_ring(client_pad_ring::Source::Finger),
        Some(TabletPadSource::Finger)
    );
    assert_eq!(
        tablet_pad_source_from_client_strip(client_pad_strip::Source::Finger),
        Some(TabletPadSource::Finger)
    );
}

#[test]
fn test_output_info_mode_fallback_and_window_state_truncation() {
    assert!(select_output_mode(&[]).is_none());

    let first_only = SctkMode {
        dimensions: (800, 600),
        refresh_rate: 60_000,
        current: false,
        preferred: false,
    };
    let preferred = SctkMode {
        dimensions: (1920, 1080),
        refresh_rate: 60_000,
        current: false,
        preferred: true,
    };
    let current = SctkMode {
        dimensions: (1280, 720),
        refresh_rate: 120_000,
        current: true,
        preferred: false,
    };
    assert_eq!(
        select_output_mode(&[first_only.clone(), preferred.clone()])
            .unwrap()
            .dimensions,
        (1920, 1080)
    );
    assert_eq!(
        select_output_mode(std::slice::from_ref(&first_only))
            .unwrap()
            .dimensions,
        (800, 600)
    );
    assert_eq!(
        select_output_mode(&[first_only, preferred, current])
            .unwrap()
            .dimensions,
        (1280, 720)
    );

    let unknown = CsdWindowState::from_bits_retain(CsdWindowState::ACTIVATED.bits() | 0x8000);
    assert_eq!(WindowState::from_sctk(unknown), WindowState::ACTIVATED);

    let mut cfg = WindowConfigure::default();
    cfg.capabilities = WindowManagerCapabilities::MAXIMIZE | WindowManagerCapabilities::WINDOW_MENU;
    let wire = ToplevelConfigure::from_sctk_configure(&WlSurfaceId(9), cfg, 321);
    assert_eq!(wire.serial, 321);
    assert_eq!(
        wire.capabilities,
        WmCapabilities::MAXIMIZE | WmCapabilities::WINDOW_MENU
    );
}

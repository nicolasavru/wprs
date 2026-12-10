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
use smithay_client_toolkit::seat::keyboard::Modifiers as SctkModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo as SctkRepeatInfo;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;
use smithay_client_toolkit::shell::xdg::popup::ConfigureKind;
use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;

use super::*;
use crate::serialization::geometry::Size;

#[test]
fn test_buffer_format_into_sctk() {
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
    let csd = CsdWindowState::ACTIVATED | CsdWindowState::RESIZING | CsdWindowState::TILED_BOTTOM;
    let wire = WindowState::from_sctk(csd);
    assert!(wire.contains(WindowState::ACTIVATED));
    assert!(wire.contains(WindowState::RESIZING));
    assert!(wire.contains(WindowState::TILED_BOTTOM));
    assert!(!wire.contains(WindowState::MAXIMIZED));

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
fn test_window_state_all_flags_and_from_bits_bounds() {
    assert_eq!(
        WindowState::from_sctk(CsdWindowState::empty()),
        WindowState::EMPTY
    );

    let all_flags = [
        (CsdWindowState::MAXIMIZED, WindowState::MAXIMIZED),
        (CsdWindowState::FULLSCREEN, WindowState::FULLSCREEN),
        (CsdWindowState::RESIZING, WindowState::RESIZING),
        (CsdWindowState::ACTIVATED, WindowState::ACTIVATED),
        (CsdWindowState::TILED_LEFT, WindowState::TILED_LEFT),
        (CsdWindowState::TILED_RIGHT, WindowState::TILED_RIGHT),
        (CsdWindowState::TILED_TOP, WindowState::TILED_TOP),
        (CsdWindowState::TILED_BOTTOM, WindowState::TILED_BOTTOM),
        (CsdWindowState::SUSPENDED, WindowState::SUSPENDED),
    ];

    let mut combined_csd = CsdWindowState::empty();
    let mut combined_wire = WindowState::EMPTY;
    for (csd, wire) in all_flags {
        let converted = WindowState::from_sctk(csd);
        assert_eq!(converted, wire);
        assert_eq!(converted.bits(), csd.bits());
        combined_csd |= csd;
        combined_wire = combined_wire | wire;
    }

    assert_eq!(combined_csd, CsdWindowState::all());
    assert_eq!(WindowState::from_sctk(CsdWindowState::all()), combined_wire);
    assert_eq!(WindowState::from_bits(1 << 9), None);
    assert_eq!(WindowState::from_bits(u16::MAX), None);
    assert_eq!(
        WindowState::from_bits_truncate(u16::MAX).bits(),
        CsdWindowState::all().bits()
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

    let mods = ModifierState::from_sctk(SctkModifiers {
        ctrl: true,
        alt: false,
        shift: true,
        caps_lock: false,
        logo: true,
        num_lock: false,
    });
    assert_eq!(
        mods,
        ModifierState {
            ctrl: true,
            alt: false,
            shift: true,
            caps_lock: false,
            logo: true,
            num_lock: false,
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
fn test_toplevel_configure_suggested_bounds_from_sctk() {
    let surface_id = WlSurfaceId(7);
    let max_valid = i32::MAX as u32;
    let min_wrapped_neg = i32::MIN as u32;
    let neg_one = -1i32 as u32;

    for (raw_bounds, expected) in [
        (None, None),
        (Some((1920, 1040)), Some(Size { w: 1920, h: 1040 })),
        (
            Some((max_valid, max_valid)),
            Some(Size {
                w: max_valid,
                h: max_valid,
            }),
        ),
        (Some((1280, 0)), Some(Size { w: 1280, h: 0 })),
        (Some((0, 720)), Some(Size { w: 0, h: 720 })),
        (Some((min_wrapped_neg, 900)), None),
        (Some((900, min_wrapped_neg)), None),
        (Some((neg_one, 900)), None),
        (Some((900, neg_one)), None),
        (Some((neg_one, neg_one)), None),
        (Some((0, neg_one)), None),
        (Some((neg_one, 0)), None),
    ] {
        let mut cfg = WindowConfigure::default();
        cfg.suggested_bounds = raw_bounds;
        let wire = ToplevelConfigure::from_sctk_configure(&surface_id, cfg);
        assert_eq!(
            wire.suggested_bounds, expected,
            "Unexpected suggested_bounds conversion for raw_bounds={raw_bounds:?}.",
        );
    }
}

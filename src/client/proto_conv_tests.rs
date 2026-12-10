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
use smithay_client_toolkit::reexports::client::protocol::wl_shm::Format as SctkBufferFormat;
use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
use smithay_client_toolkit::seat::keyboard::Modifiers as SctkModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo as SctkRepeatInfo;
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

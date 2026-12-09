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

use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisRelativeDirection as SctkAxisRelativeDirection;
use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as SctkCursorShape;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;
use wprs_proto::file_dnd;
use wprs_proto::serialization::wayland::AxisRelativeDirection;
use wprs_proto::serialization::wayland::AxisScroll;
use wprs_proto::serialization::wayland::CursorShape;
use wprs_proto::serialization::xdg_shell::WindowState;

use super::*;

#[test]
fn test_window_state_bit_parity_with_csd_window_state() {
    assert_eq!(WindowState::EMPTY.bits(), CsdWindowState::empty().bits());
    assert_eq!(
        WindowState::MAXIMIZED.bits(),
        CsdWindowState::MAXIMIZED.bits()
    );
    assert_eq!(
        WindowState::FULLSCREEN.bits(),
        CsdWindowState::FULLSCREEN.bits()
    );
    assert_eq!(
        WindowState::RESIZING.bits(),
        CsdWindowState::RESIZING.bits()
    );
    assert_eq!(
        WindowState::ACTIVATED.bits(),
        CsdWindowState::ACTIVATED.bits()
    );
    assert_eq!(
        WindowState::TILED_LEFT.bits(),
        CsdWindowState::TILED_LEFT.bits()
    );
    assert_eq!(
        WindowState::TILED_RIGHT.bits(),
        CsdWindowState::TILED_RIGHT.bits()
    );
    assert_eq!(
        WindowState::TILED_TOP.bits(),
        CsdWindowState::TILED_TOP.bits()
    );
    assert_eq!(
        WindowState::TILED_BOTTOM.bits(),
        CsdWindowState::TILED_BOTTOM.bits()
    );
    assert_eq!(
        WindowState::SUSPENDED.bits(),
        CsdWindowState::SUSPENDED.bits()
    );

    let wire = WindowState::from_sctk(CsdWindowState::FULLSCREEN | CsdWindowState::SUSPENDED);
    assert!(wire.is_fullscreen());
    assert!(wire.is_suspended());
}

#[test]
fn test_file_dnd_client_action_clamp_parity() {
    let all = (ClientDndAction::Copy | ClientDndAction::Move | ClientDndAction::Ask).into();
    assert_eq!(
        file_dnd::clamp_file_dnd_actions(all),
        u32::from(ClientDndAction::Copy)
    );
    assert_eq!(
        file_dnd::clamp_file_dnd_actions(u32::from(ClientDndAction::Move)),
        u32::from(ClientDndAction::None)
    );
    assert_eq!(
        file_dnd::clamp_file_dnd_actions(u32::from(ClientDndAction::None)),
        u32::from(ClientDndAction::None)
    );
}

#[test]
fn test_axis_scroll_sctk_discrete_and_v120_conversion() {
    let v120 = AxisScroll::from_sctk(SctkAxisScroll {
        absolute: 15.0,
        discrete: 0,
        value120: 120,
        relative_direction: Some(SctkAxisRelativeDirection::Inverted),
        stop: false,
    });
    assert_eq!(v120.absolute, 15.0);
    assert_eq!(v120.v120, 120);
    assert_eq!(v120.relative_direction, AxisRelativeDirection::Inverted);

    let legacy = AxisScroll::from_sctk(SctkAxisScroll {
        absolute: -30.0,
        discrete: -2,
        value120: 0,
        relative_direction: None,
        stop: true,
    });
    assert_eq!(legacy.v120, -240);
    assert_eq!(legacy.relative_direction, AxisRelativeDirection::Identical);
    assert!(legacy.stop);
}

#[test]
fn test_cursor_shape_sctk_roundtrip_and_version_fallback() {
    assert_eq!(CursorShape::AllResize.to_wp_shape(1), SctkCursorShape::Move);
    assert_eq!(
        CursorShape::AllResize.to_wp_shape(2),
        SctkCursorShape::AllResize
    );
    assert_eq!(
        CursorShape::from_sctk(CursorShape::Pointer.into_sctk()),
        CursorShape::Pointer
    );
}

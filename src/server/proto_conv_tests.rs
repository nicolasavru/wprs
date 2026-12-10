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

use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::dnd::SourceMetadata as SmithaySourceMetadata;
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
fn test_window_state_into_smithay_each_flag_individually() {
    let all_flags = [
        (WindowState::MAXIMIZED, XdgToplevelState::Maximized),
        (WindowState::FULLSCREEN, XdgToplevelState::Fullscreen),
        (WindowState::RESIZING, XdgToplevelState::Resizing),
        (WindowState::ACTIVATED, XdgToplevelState::Activated),
        (WindowState::TILED_LEFT, XdgToplevelState::TiledLeft),
        (WindowState::TILED_RIGHT, XdgToplevelState::TiledRight),
        (WindowState::TILED_TOP, XdgToplevelState::TiledTop),
        (WindowState::TILED_BOTTOM, XdgToplevelState::TiledBottom),
        (WindowState::SUSPENDED, XdgToplevelState::Suspended),
    ];

    for (wire, expected) in all_flags {
        let states: ToplevelStateSet = wire.into_smithay();
        for (_, candidate) in all_flags {
            assert_eq!(
                states.contains(candidate),
                candidate == expected,
                "wire={wire:?} candidate={candidate:?}"
            );
        }
    }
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
        assert_eq!(Transform::from_smithay(wl_t), wire_t);
        assert_eq!(wire_t.into_smithay(), smithay_t);
    }

    let meta = SourceMetadata::from_smithay(SmithaySourceMetadata {
        mime_types: vec!["text/plain".to_owned()],
        dnd_actions: vec![SmithayDndAction::Copy, SmithayDndAction::Ask].into(),
    });
    assert_eq!(meta.mime_types, vec!["text/plain"]);
    assert_eq!(meta.dnd_actions, 1 | 4);
}

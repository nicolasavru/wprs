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

use smithay::backend::input::AxisRelativeDirection as SmithayAxisRelativeDirection;
use smithay::backend::input::AxisSource as SmithayAxisSource;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisRelativeDirection as SctkAxisRelativeDirection;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;

use super::*;
use crate::client::proto_conv::FromSctk;
use crate::serialization::geometry;
use crate::serialization::wayland::AxisRelativeDirection;

fn viewport(src: Option<geometry::Rectangle<f64>>, dst: Option<(i32, i32)>) -> ViewportState {
    ViewportState {
        src,
        dst: dst.map(|(w, h)| geometry::Size { w, h }),
    }
}

fn damage(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Logical> {
    Rectangle::new(Point::from((x, y)), Size::from((w, h)))
}

fn buffer_rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, BufferCoords> {
    Rectangle::new(Point::from((x, y)), Size::from((w, h)))
}

/// A surface with no viewport and a buffer matching its size needs no
/// conversion at all.
#[test]
fn identity() {
    assert_eq!(
        surface_damage_to_buffer(
            damage(10, 20, 30, 40),
            1,
            Transform::Normal,
            None,
            Some((100, 100))
        ),
        buffer_rect(10, 20, 30, 40),
    );
}

/// Without a buffer there is nothing to scale against, so buffer_scale is
/// all we can apply.
#[test]
fn no_buffer_uses_buffer_scale_only() {
    assert_eq!(
        surface_damage_to_buffer(damage(10, 20, 30, 40), 2, Transform::Normal, None, None),
        buffer_rect(20, 40, 60, 80),
    );
}

#[test]
fn buffer_scale_without_viewport() {
    assert_eq!(
        surface_damage_to_buffer(
            damage(10, 20, 30, 40),
            2,
            Transform::Normal,
            None,
            Some((200, 200))
        ),
        buffer_rect(20, 40, 60, 80),
    );
}

/// Regression test for damage covering only the top-left corner of the
/// buffer. Chromium leaves buffer_scale at 1 and scales through the
/// viewport instead, so the destination ratio is the only thing that
/// relates surface coordinates to the 2x buffer.
#[test]
fn viewport_destination_scales_damage() {
    let vp = viewport(None, Some((1733, 729)));
    let buffer = Some((3466, 1458));

    // Full-surface damage has to reach the whole buffer.
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 1733, 729),
            1,
            Transform::Normal,
            Some(&vp),
            buffer
        ),
        buffer_rect(0, 0, 3466, 1458),
    );

    // And a partial rect keeps its position relative to the buffer.
    assert_eq!(
        surface_damage_to_buffer(
            damage(16, 153, 1701, 403),
            1,
            Transform::Normal,
            Some(&vp),
            buffer
        ),
        buffer_rect(32, 306, 3402, 806),
    );

    // Rotating transform transposes the buffer size before dividing by `dst`.
    let rotated_vp = viewport(None, Some((729, 1733)));
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 729, 1733),
            1,
            Transform::_90,
            Some(&rotated_vp),
            buffer,
        ),
        buffer_rect(0, 0, 3466, 1458),
    );
}

/// The viewport source rectangle is defined in surface-local coordinates,
/// so it both sets the pre-destination size and offsets the result.
#[test]
fn viewport_source_crops_and_offsets() {
    let viewport = viewport(
        Some(geometry::Rectangle::new(10.0, 10.0, 100.0, 50.0)),
        Some((200, 100)),
    );
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 200, 100),
            1,
            Transform::Normal,
            Some(&viewport),
            Some((400, 200))
        ),
        buffer_rect(10, 10, 100, 50),
    );

    // `wp_viewport` `src` is in surface-local coordinates, so `buffer_scale = 2`
    // scales both `src.loc` and `src.size` into buffer pixels.
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 200, 100),
            2,
            Transform::Normal,
            Some(&viewport),
            Some((400, 200)),
        ),
        buffer_rect(20, 20, 200, 100),
    );
}

/// A rotating transform mirrors the rect within the whole buffer, not
/// within the viewport source rectangle.
#[test]
fn viewport_source_with_transform() {
    let viewport = viewport(
        Some(geometry::Rectangle::new(10.0, 10.0, 100.0, 50.0)),
        Some((200, 100)),
    );
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 200, 100),
            1,
            Transform::_180,
            Some(&viewport),
            Some((400, 200))
        ),
        buffer_rect(290, 140, 100, 50),
    );
}

#[test]
fn viewport_source_without_buffer() {
    let vp = viewport(
        Some(geometry::Rectangle::new(10.0, 20.0, 100.0, 50.0)),
        None,
    );
    assert_eq!(
        surface_damage_to_buffer(damage(0, 0, 100, 50), 2, Transform::Normal, Some(&vp), None),
        buffer_rect(20, 40, 200, 100),
    );
    assert_eq!(
        surface_damage_to_buffer(damage(0, 0, 100, 50), 2, Transform::_180, Some(&vp), None),
        buffer_rect(0, 0, 200, 100),
    );

    let large_vp = viewport(Some(geometry::Rectangle::new(1e8, 0.0, 1e8, 10.0)), None);
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, i32::MAX, 10),
            20,
            Transform::Normal,
            Some(&large_vp),
            None,
        ),
        buffer_rect(2_000_000_000, 0, 147_483_647, 200),
    );

    // Overflowing damage stays within `src`, and off-surface damage clamps
    // to empty.
    assert_eq!(
        surface_damage_to_buffer(
            damage(-10, -10, i32::MAX, i32::MAX),
            2,
            Transform::Normal,
            Some(&vp),
            None,
        ),
        buffer_rect(20, 40, 200, 100),
    );
    for off_surface in [
        damage(-10, 0, 10, 50),
        damage(100, 0, 10, 50),
        damage(0, -10, 100, 10),
        damage(0, 50, 100, 10),
    ] {
        assert_eq!(
            surface_damage_to_buffer(off_surface, 2, Transform::Normal, Some(&vp), None),
            Rectangle::default(),
            "(Some(src), None) {off_surface:?}"
        );
    }
}

/// Damage must never come out too small: a rect that lands on fractional
/// coordinates has to grow to cover them.
#[test]
fn rounds_outward() {
    let viewport_1x = viewport(None, Some((100, 100)));
    // 3/2 scaling: x 1 -> 1.5 floors to 1, right edge 2 -> 3.0 stays 3.
    assert_eq!(
        surface_damage_to_buffer(
            damage(1, 1, 1, 1),
            1,
            Transform::Normal,
            Some(&viewport_1x),
            Some((150, 150)),
        ),
        buffer_rect(1, 1, 2, 2),
    );

    // Fractional `wp_viewport` + `buffer_scale = 2` rounds at buffer-pixel
    // resolution (`[1.5, 3.0)` -> `[1, 3)`), not coarse logical resolution (`[0, 4)`).
    let viewport_2x = viewport(None, Some((200, 200)));
    assert_eq!(
        surface_damage_to_buffer(
            damage(1, 1, 1, 1),
            2,
            Transform::Normal,
            Some(&viewport_2x),
            Some((300, 300)),
        ),
        buffer_rect(1, 1, 2, 2),
    );

    // Odd-dimension rotated/mirrored HiDPI buffers must map exact edge rows/cols
    // without logical `area.ceil()` shifting by `buffer_scale` or overshooting.
    for (transform, buffer, expected) in [
        (Transform::_180, (100, 101), buffer_rect(80, 81, 20, 20)),
        (
            Transform::Flipped180,
            (100, 101),
            buffer_rect(0, 81, 20, 20),
        ),
        (Transform::_90, (100, 101), buffer_rect(0, 81, 20, 20)),
        (Transform::Flipped, (101, 100), buffer_rect(81, 0, 20, 20)),
        (Transform::_270, (101, 100), buffer_rect(81, 0, 20, 20)),
    ] {
        assert_eq!(
            surface_damage_to_buffer(damage(0, 0, 10, 10), 2, transform, None, Some(buffer)),
            expected,
            "{transform:?} {buffer:?}"
        );
    }

    // Non-power-of-two scale (`7`) stays within exact buffer bounds without
    // 1-ULP `(w / scale) * scale` overshoot (`29`).
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 5, 5),
            7,
            Transform::Normal,
            None,
            Some((29, 29)),
        ),
        buffer_rect(0, 0, 29, 29),
    );

    // Non-power-of-two `dst` scaling (`7.0 * (29.0 / 7.0) = 29.000000000000004`)
    // clamps to `src` instead of `.ceil()`ing to `30`.
    let non_pow2_dst = viewport(
        Some(geometry::Rectangle::new(0.0, 0.0, 29.0, 29.0)),
        Some((7, 7)),
    );
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 7, 7),
            1,
            Transform::Normal,
            Some(&non_pow2_dst),
            Some((100, 100)),
        ),
        buffer_rect(0, 0, 29, 29),
    );

    // Fractional `wp_viewport.src` edges still round outward (`floor`/`ceil`)
    // while staying bounded by the source crop.
    let fractional_src = viewport(
        Some(geometry::Rectangle::new(10.25, 20.5, 50.5, 30.25)),
        Some((50, 30)),
    );
    assert_eq!(
        surface_damage_to_buffer(
            damage(-10, -10, i32::MAX, i32::MAX),
            1,
            Transform::Normal,
            Some(&fractional_src),
            Some((200, 200)),
        ),
        buffer_rect(10, 20, 51, 31),
    );
}

/// Every transform, against the region the compositor actually samples.
///
/// Confirmed against mutter: with any of these wrong the window stops
/// repainting entirely.
#[test]
fn every_transform_maps_to_the_displayed_region() {
    // A 1200x800 buffer shown through a viewport that crops to 560x360 and
    // scales it down to a 600x400 surface.
    let viewport = viewport(
        Some(geometry::Rectangle::new(20.0, 20.0, 560.0, 360.0)),
        Some((600, 400)),
    );
    let buffer = Some((1200, 800));

    let cases = [
        (Transform::Normal, buffer_rect(20, 20, 560, 360)),
        (Transform::_90, buffer_rect(20, 220, 360, 560)),
        (Transform::_180, buffer_rect(620, 420, 560, 360)),
        (Transform::_270, buffer_rect(820, 20, 360, 560)),
        (Transform::Flipped, buffer_rect(620, 20, 560, 360)),
        (Transform::Flipped90, buffer_rect(20, 20, 360, 560)),
        (Transform::Flipped180, buffer_rect(20, 420, 560, 360)),
        (Transform::Flipped270, buffer_rect(820, 220, 360, 560)),
    ];

    for (transform, expected) in cases {
        for full_rect in [
            damage(0, 0, 600, 400),
            damage(0, 0, i32::MAX, i32::MAX),
            damage(-50, -50, i32::MAX, i32::MAX),
        ] {
            let damage = surface_damage_to_buffer(full_rect, 1, transform, Some(&viewport), buffer);
            assert_eq!(damage, expected, "{transform:?} {full_rect:?}");

            // Whatever the transform, the damage has to land inside the buffer.
            assert!(
                damage.loc.x >= 0 && damage.loc.y >= 0,
                "{transform:?} damage starts outside the buffer: {damage:?}"
            );
            assert!(
                damage.loc.x + damage.size.w <= 1200 && damage.loc.y + damage.size.h <= 800,
                "{transform:?} damage runs past the buffer: {damage:?}"
            );
        }

        // Off-surface damage outside `[0, 600) x [0, 400)` clamps to empty
        // rather than leaking into undisplayed buffer margins around `src`.
        for off_surface in [
            damage(-20, 10, 20, 20),
            damage(600, 10, 20, 20),
            damage(10, -20, 20, 20),
            damage(10, 400, 20, 20),
        ] {
            assert_eq!(
                surface_damage_to_buffer(off_surface, 1, transform, Some(&viewport), buffer),
                Rectangle::default(),
                "{transform:?} off-surface {off_surface:?}"
            );
        }
    }
}

#[test]
fn viewport_source_extending_past_buffer_intersects_without_panicking() {
    let partial_past = viewport(Some(geometry::Rectangle::new(80.0, 90.0, 50.0, 50.0)), None);
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, i32::MAX, i32::MAX),
            1,
            Transform::Normal,
            Some(&partial_past),
            Some((100, 100)),
        ),
        buffer_rect(80, 90, 20, 10),
    );

    let entirely_past = viewport(
        Some(geometry::Rectangle::new(120.0, 120.0, 50.0, 50.0)),
        None,
    );
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, i32::MAX, i32::MAX),
            1,
            Transform::Normal,
            Some(&entirely_past),
            Some((100, 100)),
        ),
        Rectangle::default(),
    );
}

#[test]
fn full_surface_max_and_negative_damage_clamps_under_transforms() {
    let transforms = [
        Transform::Normal,
        Transform::_90,
        Transform::_180,
        Transform::_270,
        Transform::Flipped,
        Transform::Flipped90,
        Transform::Flipped180,
        Transform::Flipped270,
    ];
    for transform in transforms {
        let full = surface_damage_to_buffer(
            damage(0, 0, i32::MAX, i32::MAX),
            2,
            transform,
            None,
            Some((3840, 2160)),
        );
        assert_eq!(full, buffer_rect(0, 0, 3840, 2160), "{transform:?}");

        let neg = surface_damage_to_buffer(
            damage(i32::MIN / 2, -50, i32::MAX, i32::MAX),
            2,
            transform,
            None,
            Some((3840, 2160)),
        );
        assert_eq!(neg, buffer_rect(0, 0, 3840, 2160), "{transform:?}");

        // `(None, None)` fallback without a known buffer size clamps
        // negative origins (`[-20, i32::MAX - 20) x [-10, 90)` ->
        // `[0, i32::MAX - 20) x [0, 90)`) and saturates `upscale(2)` at `i32::MAX`.
        let fallback =
            surface_damage_to_buffer(damage(-20, -10, i32::MAX, 100), 2, transform, None, None);
        let expected_fallback = Rectangle::new(
            Point::from((0, 0)),
            transform.transform_size(Size::from((i32::MAX, 180))),
        );
        assert_eq!(fallback, expected_fallback, "{transform:?}");

        // Completely off-screen, edge-touching, and zero-size rects (which
        // can arise when `client_scale > 2.0` rounds small positive
        // `wl_surface.damage` sizes to `0`) clamp to empty
        // `Rectangle::default()` on both paths.
        let logical = transform.transform_size(Size::<i32, Logical>::from((1920, 1080)));
        for empty_rect in [
            damage(-20, 10, 20, 20),
            damage(logical.w, 10, 20, 20),
            damage(10, -20, 20, 20),
            damage(10, logical.h, 20, 20),
            damage(10, 10, 0, 20),
            damage(10, 10, 20, 0),
        ] {
            assert_eq!(
                surface_damage_to_buffer(empty_rect, 2, transform, None, Some((3840, 2160))),
                Rectangle::default(),
                "{transform:?} {empty_rect:?}"
            );
        }
        for empty_rect in [
            damage(-20, 10, 20, 20),
            damage(10, -20, 20, 20),
            damage(10, 10, 0, 20),
            damage(10, 10, 20, 0),
        ] {
            assert_eq!(
                surface_damage_to_buffer(empty_rect, 2, transform, None, None),
                Rectangle::default(),
                "{transform:?} (None, None) {empty_rect:?}"
            );
        }
    }

    // Positive-origin overflowing `(None, None)` fallback exercises both
    // the `i64` upper clamp (`10 + i32::MAX`) and `area = (x1, y1)` under
    // rotating and flipping transforms.
    for (transform, expected) in [
        (Transform::Normal, buffer_rect(20, 40, i32::MAX, 200)),
        (Transform::_90, buffer_rect(40, 0, 200, i32::MAX)),
        (Transform::_180, buffer_rect(0, 0, i32::MAX, 200)),
        (Transform::_270, buffer_rect(0, 20, 200, i32::MAX)),
        (Transform::Flipped, buffer_rect(0, 40, i32::MAX, 200)),
        (Transform::Flipped90, buffer_rect(40, 20, 200, i32::MAX)),
        (Transform::Flipped180, buffer_rect(20, 0, i32::MAX, 200)),
        (Transform::Flipped270, buffer_rect(0, 0, 200, i32::MAX)),
    ] {
        assert_eq!(
            surface_damage_to_buffer(damage(10, 20, i32::MAX, 100), 2, transform, None, None),
            expected,
            "{transform:?} positive-origin (None, None)"
        );
    }
}

#[test]
fn test_build_axis_frame() {
    // `wl_pointer` v8+ vertical wheel scroll (`value120 = 120`, `discrete = 0`).
    let wheel_frame = build_axis_frame(
        InputTime::from_millis(42),
        AxisScroll::default(),
        AxisScroll::from_sctk(SctkAxisScroll {
            absolute: 15.0,
            discrete: 0,
            value120: 120,
            relative_direction: Some(SctkAxisRelativeDirection::Inverted),
            stop: false,
        }),
        Some(AxisSource::Wheel),
    );
    assert_eq!(wheel_frame.time, InputTime::from_millis(42));
    assert_eq!(wheel_frame.source, Some(SmithayAxisSource::Wheel));
    assert_eq!(wheel_frame.axis, (0.0, 15.0));
    assert_eq!(wheel_frame.v120, Some((0, 120)));
    assert_eq!(
        wheel_frame.relative_direction,
        (
            SmithayAxisRelativeDirection::Identical,
            SmithayAxisRelativeDirection::Inverted,
        )
    );
    assert_eq!(wheel_frame.stop, (false, false));

    // High-resolution two-axis scroll combined with legacy v5-v7 `discrete`.
    let mixed_frame = build_axis_frame(
        InputTime::from_millis(99),
        AxisScroll::from_sctk(SctkAxisScroll {
            absolute: -7.5,
            discrete: 0,
            value120: -60,
            relative_direction: None,
            stop: false,
        }),
        AxisScroll::from_sctk(SctkAxisScroll {
            absolute: -30.0,
            discrete: -2,
            value120: 0,
            relative_direction: None,
            stop: false,
        }),
        Some(AxisSource::WheelTilt),
    );
    assert_eq!(mixed_frame.source, Some(SmithayAxisSource::WheelTilt));
    assert_eq!(mixed_frame.axis, (-7.5, -30.0));
    assert_eq!(mixed_frame.v120, Some((-60, -240)));

    // Continuous touchpad scroll leaves `v120 == None`.
    let touchpad_frame = build_axis_frame(
        InputTime::from_millis(123),
        AxisScroll {
            absolute: 3.5,
            v120: 0,
            relative_direction: AxisRelativeDirection::Inverted,
            stop: false,
        },
        AxisScroll {
            absolute: -4.25,
            v120: 0,
            relative_direction: AxisRelativeDirection::Inverted,
            stop: false,
        },
        Some(AxisSource::Finger),
    );
    assert_eq!(touchpad_frame.source, Some(SmithayAxisSource::Finger));
    assert_eq!(touchpad_frame.axis, (3.5, -4.25));
    assert_eq!(touchpad_frame.v120, None);
    assert_eq!(
        touchpad_frame.relative_direction,
        (
            SmithayAxisRelativeDirection::Inverted,
            SmithayAxisRelativeDirection::Inverted,
        )
    );
    assert_eq!(touchpad_frame.stop, (false, false));

    // Extreme `v120` values clamp to Smithay's v5-v7 accumulator-safe bound
    // (`+/-(i32::MAX - 119)`), while exact boundary values pass through.
    const MAX_V120: i32 = i32::MAX - 119;
    for (input_h, input_v, expected) in [
        (i32::MIN, i32::MAX, (-MAX_V120, MAX_V120)),
        (-(MAX_V120 + 1), MAX_V120 + 1, (-MAX_V120, MAX_V120)),
        (-MAX_V120, MAX_V120, (-MAX_V120, MAX_V120)),
    ] {
        let clamped_frame = build_axis_frame(
            InputTime::from_millis(200),
            AxisScroll {
                v120: input_h,
                ..AxisScroll::default()
            },
            AxisScroll {
                v120: input_v,
                ..AxisScroll::default()
            },
            Some(AxisSource::Wheel),
        );
        assert_eq!(clamped_frame.v120, Some(expected));
    }

    // `source: None` with asymmetric `stop` flags and zero deltas.
    let stop_h = build_axis_frame(
        InputTime::from_millis(456),
        AxisScroll {
            stop: true,
            ..AxisScroll::default()
        },
        AxisScroll::default(),
        None,
    );
    assert_eq!(stop_h.time, InputTime::from_millis(456));
    assert_eq!(stop_h.source, None);
    assert_eq!(stop_h.axis, (0.0, 0.0));
    assert_eq!(stop_h.v120, None);
    assert_eq!(stop_h.stop, (true, false));

    let stop_v = build_axis_frame(
        InputTime::from_millis(789),
        AxisScroll::default(),
        AxisScroll {
            stop: true,
            ..AxisScroll::default()
        },
        Some(AxisSource::Continuous),
    );
    assert_eq!(stop_v.time, InputTime::from_millis(789));
    assert_eq!(stop_v.source, Some(SmithayAxisSource::Continuous));
    assert_eq!(stop_v.axis, (0.0, 0.0));
    assert_eq!(stop_v.v120, None);
    assert_eq!(stop_v.stop, (false, true));
}

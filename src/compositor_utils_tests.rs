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
        let damage = surface_damage_to_buffer(
            damage(0, 0, 600, 400),
            1,
            transform,
            Some(&viewport),
            buffer,
        );
        assert_eq!(damage, expected, "{transform:?}");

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
        let expected_fallback = match transform {
            Transform::Normal | Transform::_180 | Transform::Flipped | Transform::Flipped180 => {
                buffer_rect(0, 0, i32::MAX, 180)
            },
            Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270 => {
                buffer_rect(0, 0, 180, i32::MAX)
            },
        };
        assert_eq!(fallback, expected_fallback, "{transform:?}");

        // Completely off-screen, edge-touching, and non-positive rects
        // clamp to empty `Rectangle::default()` on both paths (`Size::new`
        // `debug_assert`s non-negative dimensions, while release builds
        // accept negative `wl_surface.damage` sizes into `pub w`/`pub h`).
        let (logical_w, logical_h) = match transform {
            Transform::Normal | Transform::_180 | Transform::Flipped | Transform::Flipped180 => {
                (1920, 1080)
            },
            Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270 => {
                (1080, 1920)
            },
        };
        let mut neg_w = damage(10, 10, 0, 20);
        neg_w.size.w = -5;
        let mut neg_h = damage(10, 10, 20, 0);
        neg_h.size.h = -5;
        for empty_rect in [
            damage(-20, 10, 20, 20),
            damage(logical_w, 10, 20, 20),
            damage(10, -20, 20, 20),
            damage(10, logical_h, 20, 20),
            damage(10, 10, 0, 20),
            damage(10, 10, 20, 0),
            neg_w,
            neg_h,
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
            neg_w,
            neg_h,
        ] {
            assert_eq!(
                surface_damage_to_buffer(empty_rect, 2, transform, None, None),
                Rectangle::default(),
                "{transform:?} (None, None) {empty_rect:?}"
            );
        }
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

#[test]
fn test_update_output_logical_position_and_fractional_scale() {
    use smithay::output::PhysicalProperties;
    use smithay::output::Subpixel;

    use crate::serialization::wayland::Mode as SerMode;
    use crate::serialization::wayland::Subpixel as SerSubpixel;
    use crate::serialization::wayland::Transform as SerTransform;

    let make_info = |dimensions: (i32, i32),
                     scale_factor: i32,
                     transform: SerTransform,
                     location: (i32, i32),
                     logical_position: Option<(i32, i32)>,
                     logical_size: Option<(i32, i32)>,
                     preferred: bool| OutputInfo {
        id: 1,
        model: "TestModel".to_string(),
        make: "TestMake".to_string(),
        location: location.into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::None,
        transform,
        scale_factor,
        mode: SerMode {
            dimensions: dimensions.into(),
            refresh_rate: 60000,
            current: true,
            preferred,
        },
        logical_position: logical_position.map(Into::into),
        logical_size: logical_size.map(Into::into),
        name: Some("DP-1".to_string()),
        description: None,
    };

    let mut output = Output::new(
        "1_DP-1".to_string(),
        PhysicalProperties {
            size: (600, 340).into(),
            subpixel: Subpixel::None,
            make: "TestMake".to_string(),
            model: "TestModel".to_string(),
            serial_number: String::new(),
        },
    );

    // Sway reports `wl_output.location = (0, 0)` while placing the monitor
    // via `zxdg_output_v1.logical_position` and fractional `logical_size`.
    update_output(
        &mut output,
        make_info(
            (3840, 2160),
            2,
            SerTransform::Normal,
            (0, 0),
            Some((1920, 0)),
            Some((2560, 1440)),
            true,
        ),
    );
    assert_eq!(output.current_location(), Point::from((1920, 0)));
    assert_eq!(output.current_scale().integer_scale(), 2);
    assert_eq!(
        output
            .current_mode()
            .unwrap()
            .size
            .to_f64()
            .to_logical(output.current_scale().fractional_scale())
            .to_i32_round(),
        Size::from((2560, 1440))
    );
    assert_eq!(output.preferred_mode(), output.current_mode());

    // Non-dyadic fractional scaling and 90-degree rotation must both
    // reproduce exact host `logical_size` under Smithay's rounding formula.
    for (mode_size, scale_factor, transform, logical_size) in [
        ((1920, 1080), 2, SerTransform::Normal, (1097, 617)),
        ((1366, 768), 2, SerTransform::Normal, (1093, 614)),
        ((3440, 1440), 2, SerTransform::Normal, (2752, 1152)),
        ((1920, 1080), 2, SerTransform::_90, (720, 1280)),
        ((3840, 2160), 2, SerTransform::_270, (1080, 1920)),
    ] {
        update_output(
            &mut output,
            make_info(
                mode_size,
                scale_factor,
                transform,
                (0, 0),
                Some((100, 200)),
                Some(logical_size),
                true,
            ),
        );
        let smithay_transform: Transform = transform.into_smithay();
        let advertised_logical = smithay_transform.transform_size(
            output
                .current_mode()
                .unwrap()
                .size
                .to_f64()
                .to_logical(output.current_scale().fractional_scale())
                .to_i32_round(),
        );
        assert_eq!(
            advertised_logical,
            Size::from(logical_size),
            "{mode_size:?} {transform:?} -> {logical_size:?}"
        );
        assert_eq!(output.current_scale().integer_scale(), scale_factor);
    }

    // Without `zxdg_output_v1` metadata, fall back to `wl_output` location
    // and integer scale.
    update_output(
        &mut output,
        make_info(
            (1920, 1080),
            1,
            SerTransform::Normal,
            (1920, 1080),
            None,
            None,
            true,
        ),
    );
    assert_eq!(output.current_location(), Point::from((1920, 1080)));
    assert_eq!(output.current_scale().integer_scale(), 1);
    assert!((output.current_scale().fractional_scale() - 1.0).abs() < f64::EPSILON);
    assert_eq!(output.modes().len(), 1);
}

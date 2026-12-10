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
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;

fn valid_positioner() -> XdgPositioner {
    XdgPositioner {
        width: 100,
        height: 80,
        anchor_rect: Rectangle {
            loc: Point { x: 10, y: 20 },
            size: Size { w: 40, h: 30 },
        },
        anchor_edges: xdg_positioner::Anchor::TopLeft as u32,
        gravity: xdg_positioner::Gravity::BottomRight as u32,
        constraint_adjustment: (xdg_positioner::ConstraintAdjustment::SlideX
            | xdg_positioner::ConstraintAdjustment::FlipY)
            .bits(),
        offset: Point { x: 0, y: 0 },
        reactive: false,
        parent_size: None,
        parent_configure: None,
    }
}

#[test]
fn test_validate_positioner_accepts_valid_inputs() {
    let validated = validate_positioner(&valid_positioner()).unwrap();
    assert_eq!(
        validated,
        ValidatedPositioner {
            anchor: xdg_positioner::Anchor::TopLeft,
            gravity: xdg_positioner::Gravity::BottomRight,
            constraint_adjustment: xdg_positioner::ConstraintAdjustment::SlideX
                | xdg_positioner::ConstraintAdjustment::FlipY,
        },
    );
}

#[test]
fn test_validate_positioner_rejects_non_positive_sizes() {
    for (width, height, anchor_w, anchor_h) in [
        (0, 80, 40, 30),
        (-1, 80, 40, 30),
        (100, 0, 40, 30),
        (100, -5, 40, 30),
        (100, 80, 0, 30),
        (100, 80, -2, 30),
        (100, 80, 40, 0),
        (100, 80, 40, -3),
    ] {
        let mut pos = valid_positioner();
        pos.width = width;
        pos.height = height;
        pos.anchor_rect.size = Size {
            w: anchor_w,
            h: anchor_h,
        };
        assert!(
            validate_positioner(&pos).is_err(),
            "Expected error for size={width}x{height} anchor_rect={anchor_w}x{anchor_h}."
        );
    }
}

#[test]
fn test_validate_positioner_rejects_invalid_anchor_and_gravity_with_distinct_messages() {
    let mut bad_anchor = valid_positioner();
    bad_anchor.anchor_edges = u32::MAX;
    let anchor_err = validate_positioner(&bad_anchor).unwrap_err();
    let anchor_msg = format!("{anchor_err:#}");
    assert!(
        anchor_msg.contains("Invalid anchor."),
        "Expected anchor error message, got: {anchor_msg}"
    );

    let mut bad_gravity = valid_positioner();
    bad_gravity.gravity = u32::MAX;
    let gravity_err = validate_positioner(&bad_gravity).unwrap_err();
    let gravity_msg = format!("{gravity_err:#}");
    assert!(
        gravity_msg.contains("Invalid gravity."),
        "Expected gravity error message, got: {gravity_msg}"
    );
    assert!(
        !gravity_msg.contains("Invalid anchor."),
        "Gravity error must not report anchor message: {gravity_msg}"
    );
}

#[test]
fn test_validate_positioner_truncates_unknown_constraint_adjustment_bits() {
    let known =
        xdg_positioner::ConstraintAdjustment::SlideX | xdg_positioner::ConstraintAdjustment::FlipY;
    let mut pos = valid_positioner();
    pos.constraint_adjustment = known.bits() | 0xffff_0000;
    let validated = validate_positioner(&pos).unwrap();
    assert_eq!(validated.constraint_adjustment, known);

    pos.constraint_adjustment = u32::MAX;
    let all_validated = validate_positioner(&pos).unwrap();
    assert_eq!(
        all_validated.constraint_adjustment,
        xdg_positioner::ConstraintAdjustment::all(),
    );
}

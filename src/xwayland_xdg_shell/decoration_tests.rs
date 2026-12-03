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

use super::*;

fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Logical> {
    Rectangle::new((x, y).into(), (w, h).into())
}

/// Simulates what `FallbackFrame` border-local pointer coordinates the
/// Wayland compositor delivers for a cursor displaced by `(dx, dy)` in
/// screen space once the window is at `cur_geo`.
fn simulated_border_pointer(
    start_geo: Rectangle<i32, Logical>,
    cur_geo: Rectangle<i32, Logical>,
    edge: ResizeEdge,
    start_pointer: (f64, f64),
    screen_delta: (f64, f64),
) -> (f64, f64) {
    let origin_shift_x = match edge {
        ResizeEdge::Right => {
            (cur_geo.loc.x + cur_geo.size.w) - (start_geo.loc.x + start_geo.size.w)
        },
        _ => cur_geo.loc.x - start_geo.loc.x,
    };
    let origin_shift_y = match edge {
        ResizeEdge::Bottom | ResizeEdge::BottomLeft | ResizeEdge::BottomRight => {
            (cur_geo.loc.y + cur_geo.size.h) - (start_geo.loc.y + start_geo.size.h)
        },
        _ => cur_geo.loc.y - start_geo.loc.y,
    };
    (
        start_pointer.0 + screen_delta.0 - f64::from(origin_shift_x),
        start_pointer.1 + screen_delta.1 - f64::from(origin_shift_y),
    )
}

#[test]
fn test_resize_edge_cursor_all_edges() {
    assert_eq!(resize_edge_cursor(ResizeEdge::Top), CursorIcon::NResize);
    assert_eq!(
        resize_edge_cursor(ResizeEdge::TopRight),
        CursorIcon::NeResize
    );
    assert_eq!(resize_edge_cursor(ResizeEdge::Right), CursorIcon::EResize);
    assert_eq!(
        resize_edge_cursor(ResizeEdge::BottomRight),
        CursorIcon::SeResize
    );
    assert_eq!(resize_edge_cursor(ResizeEdge::Bottom), CursorIcon::SResize);
    assert_eq!(
        resize_edge_cursor(ResizeEdge::BottomLeft),
        CursorIcon::SwResize
    );
    assert_eq!(resize_edge_cursor(ResizeEdge::Left), CursorIcon::WResize);
    assert_eq!(
        resize_edge_cursor(ResizeEdge::TopLeft),
        CursorIcon::NwResize
    );
    assert_eq!(resize_edge_cursor(ResizeEdge::None), CursorIcon::Default);
}

#[test]
fn test_subsurface_resize_geometry_all_edges_and_multi_step_drag() {
    let start = rect(100, 200, 300, 240);
    let min = Some((120, 100));
    let max = Some((450, 360));

    // Simulate a 4-step drag for every edge, including stationary hold and
    // reversal past clamping limits. `TopRight` and `BottomRight` are
    // critical because `TOP_BORDER`/`BOTTOM_BORDER` keep `pos.x = -BORDER`
    // while `width` changes.
    let cases: &[(
        ResizeEdge,
        (f64, f64),
        &[(f64, f64)],
        Rectangle<i32, Logical>,
    )] = &[
        (
            ResizeEdge::Right,
            (2.0, 50.0),
            &[(20.0, 10.0), (20.0, 10.0), (200.0, 0.0), (50.0, 0.0)],
            rect(100, 200, 350, 240),
        ),
        (
            ResizeEdge::Left,
            (2.0, 50.0),
            &[(-25.0, 15.0), (-25.0, 15.0), (250.0, 0.0), (40.0, 0.0)],
            rect(140, 200, 260, 240),
        ),
        (
            ResizeEdge::Bottom,
            (150.0, 2.0),
            &[(10.0, 30.0), (10.0, 30.0), (0.0, 200.0), (0.0, -40.0)],
            rect(100, 200, 300, 200),
        ),
        (
            ResizeEdge::Top,
            (150.0, 2.0),
            &[(10.0, -30.0), (10.0, -30.0), (0.0, 200.0), (0.0, 50.0)],
            rect(100, 250, 300, 190),
        ),
        (
            ResizeEdge::TopLeft,
            (2.0, 2.0),
            &[(-20.0, -15.0), (-20.0, -15.0), (250.0, 250.0), (30.0, 20.0)],
            rect(130, 220, 270, 220),
        ),
        (
            ResizeEdge::TopRight,
            (306.0, 2.0),
            &[(10.0, -5.0), (10.0, -5.0), (30.0, -5.0), (30.0, -5.0)],
            rect(100, 195, 330, 245),
        ),
        (
            ResizeEdge::BottomLeft,
            (2.0, 2.0),
            &[(-15.0, 25.0), (-15.0, 25.0), (50.0, -30.0), (50.0, -30.0)],
            rect(150, 200, 250, 210),
        ),
        (
            ResizeEdge::BottomRight,
            (306.0, 2.0),
            &[(15.0, 20.0), (15.0, 20.0), (40.0, 35.0), (40.0, 35.0)],
            rect(100, 200, 340, 275),
        ),
        (ResizeEdge::None, (10.0, 10.0), &[(50.0, 50.0)], start),
    ];

    for &(edge, start_ptr, steps, expected_final) in cases {
        let mut cur = start;
        for &screen_delta in steps {
            let ptr = simulated_border_pointer(start, cur, edge, start_ptr, screen_delta);
            let next =
                compute_subsurface_resize_geometry(start, cur, edge, start_ptr, ptr, min, max);
            // Re-running with unchanged cursor after applying `next` must be idempotent.
            let ptr_after = simulated_border_pointer(start, next, edge, start_ptr, screen_delta);
            let steady = compute_subsurface_resize_geometry(
                start, next, edge, start_ptr, ptr_after, min, max,
            );
            assert_eq!(
                steady, next,
                "drift detected for edge {edge:?} at {screen_delta:?}"
            );
            cur = next;
        }
        assert_eq!(cur, expected_final, "final rect mismatch for edge {edge:?}");
    }

    // Clamping at `min_size` anchors the opposite edge (`start_x + start_w`
    // for Left/TopLeft, `start_y + start_h` for Top/TopLeft).
    let clamped_tl = compute_subsurface_resize_geometry(
        start,
        start,
        ResizeEdge::TopLeft,
        (2.0, 2.0),
        (500.0, 500.0),
        min,
        max,
    );
    assert_eq!(clamped_tl, rect(280, 340, 120, 100));
    assert_eq!(
        clamped_tl.loc.x + clamped_tl.size.w,
        start.loc.x + start.size.w
    );
    assert_eq!(
        clamped_tl.loc.y + clamped_tl.size.h,
        start.loc.y + start.size.h
    );

    // Invalid `max < min` and negative/zero bounds must not panic.
    let bad_hints = compute_subsurface_resize_geometry(
        start,
        start,
        ResizeEdge::BottomRight,
        (306.0, 2.0),
        (506.0, 102.0),
        Some((200, -5)),
        Some((100, 0)),
    );
    assert_eq!(bad_hints, rect(100, 200, 500, 340));
}

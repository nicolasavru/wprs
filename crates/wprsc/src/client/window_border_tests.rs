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

use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::ViewportState;

use super::*;

fn rects_overlap(a: Rectangle<i32>, b: Rectangle<i32>) -> bool {
    let ax1 = i64::from(a.loc.x) + i64::from(a.size.w);
    let ay1 = i64::from(a.loc.y) + i64::from(a.size.h);
    let bx1 = i64::from(b.loc.x) + i64::from(b.size.w);
    let by1 = i64::from(b.loc.y) + i64::from(b.size.h);
    i64::from(a.loc.x) < bx1
        && i64::from(b.loc.x) < ax1
        && i64::from(a.loc.y) < by1
        && i64::from(b.loc.y) < ay1
}

fn rect_contains_point(r: Rectangle<i32>, x: i32, y: i32) -> bool {
    x >= r.loc.x && x < r.loc.x + r.size.w && y >= r.loc.y && y < r.loc.y + r.size.h
}

fn assert_exact_inset_perimeter(rect: Rectangle<i32>, width: u32) {
    let strips = plan_border_strips(rect, width);
    let active: Vec<Rectangle<i32>> = strips.into_iter().flatten().collect();

    // Every strip must have strictly positive dimensions and stay inset inside `rect`.
    for &s in &active {
        assert!(s.size.w > 0 && s.size.h > 0, "non-positive strip {s:?}");
        assert!(s.loc.x >= rect.loc.x);
        assert!(s.loc.y >= rect.loc.y);
        assert!(
            i64::from(s.loc.x) + i64::from(s.size.w)
                <= i64::from(rect.loc.x) + i64::from(rect.size.w)
        );
        assert!(
            i64::from(s.loc.y) + i64::from(s.size.h)
                <= i64::from(rect.loc.y) + i64::from(rect.size.h)
        );
    }

    // No two strips may ever overlap (prevents double-blended translucent corners).
    for (i, &a) in active.iter().enumerate() {
        for &b in &active[i + 1..] {
            assert!(
                !rects_overlap(a, b),
                "strips {a:?} and {b:?} overlap for rect={rect:?}, width={width}"
            );
        }
    }

    // Check every pixel in small rects matches the exact inset perimeter predicate.
    if rect.size.w <= 32 && rect.size.h <= 32 {
        let w = width as i32;
        for y in rect.loc.y..rect.loc.y + rect.size.h {
            for x in rect.loc.x..rect.loc.x + rect.size.w {
                let on_border = (x - rect.loc.x) < w
                    || (rect.loc.x + rect.size.w - 1 - x) < w
                    || (y - rect.loc.y) < w
                    || (rect.loc.y + rect.size.h - 1 - y) < w;
                let hits = active
                    .iter()
                    .filter(|&&s| rect_contains_point(s, x, y))
                    .count();
                let expected_hits = usize::from(on_border);
                assert_eq!(
                    hits, expected_hits,
                    "pixel ({x}, {y}) in rect={rect:?} width={width}: expected {expected_hits} strip hits, got {hits}"
                );
            }
        }
    }
}

#[test]
fn test_plan_border_strips_standard_and_csd_offset() {
    // Normal origin-aligned window.
    let strips = plan_border_strips(Rectangle::new(0, 0, 400, 300), 2);
    assert_eq!(
        strips,
        [
            Some(Rectangle::new(0, 0, 400, 2)),
            Some(Rectangle::new(0, 298, 400, 2)),
            Some(Rectangle::new(0, 2, 2, 296)),
            Some(Rectangle::new(398, 2, 2, 296)),
        ]
    );

    // CSD window geometry inset inside drop shadows (non-zero gx, gy).
    let csd = Rectangle::new(24, 30, 640, 480);
    let csd_strips = plan_border_strips(csd, 4);
    assert_eq!(
        csd_strips,
        [
            Some(Rectangle::new(24, 30, 640, 4)),
            Some(Rectangle::new(24, 506, 640, 4)),
            Some(Rectangle::new(24, 34, 4, 472)),
            Some(Rectangle::new(660, 34, 4, 472)),
        ]
    );

    // Negative window geometry origin is preserved faithfully.
    assert_exact_inset_perimeter(Rectangle::new(-12, -8, 20, 16), 3);
}

#[test]
fn test_plan_border_strips_tiny_degenerate_and_overflow_safe() {
    // Degenerate dimensions and zero width.
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, 0, 100), 2),
        [None; 4]
    );
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, 100, 0), 2),
        [None; 4]
    );
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, -10, 100), 2),
        [None; 4]
    );
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, 100, -10), 2),
        [None; 4]
    );
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, 100, 100), 0),
        [None; 4]
    );

    // Exhaustive small-window pixel-exact coverage sweep (1x1..=12x12, width 1..=8).
    let max_dim = if cfg!(miri) { 6 } else { 12 };
    let max_w = if cfg!(miri) { 5 } else { 8 };
    for gh in 1..=max_dim {
        for gw in 1..=max_dim {
            for bw in 1..=max_w {
                assert_exact_inset_perimeter(Rectangle::new(5, 7, gw, gh), bw);
            }
        }
    }

    // Specific degenerate clamping checks.
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, 1, 1), 2),
        [Some(Rectangle::new(0, 0, 1, 1)), None, None, None]
    );
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, 3, 3), 2),
        [
            Some(Rectangle::new(0, 0, 3, 2)),
            Some(Rectangle::new(0, 2, 3, 1)),
            None,
            None,
        ]
    );
    assert_eq!(
        plan_border_strips(Rectangle::new(0, 0, 3, 10), 2),
        [
            Some(Rectangle::new(0, 0, 3, 2)),
            Some(Rectangle::new(0, 8, 3, 2)),
            Some(Rectangle::new(0, 2, 2, 6)),
            Some(Rectangle::new(2, 2, 1, 6)),
        ]
    );

    // Overflow-safe boundary coordinates.
    assert_eq!(
        plan_border_strips(Rectangle::new(i32::MAX - 5, 0, 10, 10), 2),
        [None; 4]
    );
    assert_eq!(
        plan_border_strips(Rectangle::new(0, i32::MAX - 5, 10, 10), 2),
        [None; 4]
    );
    let max_origin = plan_border_strips(Rectangle::new(0, 0, i32::MAX, i32::MAX), 4);
    assert_eq!(max_origin[0], Some(Rectangle::new(0, 0, i32::MAX, 4)));
    assert_eq!(
        max_origin[1],
        Some(Rectangle::new(0, i32::MAX - 4, i32::MAX, 4))
    );
    assert_eq!(max_origin[2], Some(Rectangle::new(0, 4, 4, i32::MAX - 8)));
    assert_eq!(
        max_origin[3],
        Some(Rectangle::new(i32::MAX - 4, 4, 4, i32::MAX - 8))
    );

    // Extreme width saturates to cover the full rect without overlapping.
    assert_eq!(
        plan_border_strips(Rectangle::new(10, 20, 50, 40), u32::MAX),
        [Some(Rectangle::new(10, 20, 50, 40)), None, None, None]
    );
}

#[test]
fn test_effective_toplevel_border_rect_and_logical_size() {
    // Unmapped surface always produces None even if geometry/buffer was cached.
    assert_eq!(
        effective_toplevel_border_rect(
            false,
            Some(Rectangle::new(10, 10, 400, 300)),
            Some(Size::from((420, 320))),
            ViewportState::default(),
            1,
            Transform::Normal,
        ),
        None
    );

    // Explicit window_geometry takes precedence over buffer/viewport size.
    assert_eq!(
        effective_toplevel_border_rect(
            true,
            Some(Rectangle::new(16, 20, 300, 200)),
            Some(Size::from((664, 480))),
            ViewportState::default(),
            2,
            Transform::Normal,
        ),
        Some(Rectangle::new(16, 20, 300, 200))
    );

    // Degenerate explicit window_geometry yields None.
    assert_eq!(
        effective_toplevel_border_rect(
            true,
            Some(Rectangle::new(0, 0, 0, 200)),
            Some(Size::from((400, 200))),
            ViewportState::default(),
            1,
            Transform::Normal,
        ),
        None
    );

    // Fallback to buffer size divided by buffer_scale and rotated by buffer_transform.
    assert_eq!(
        effective_toplevel_border_rect(
            true,
            None,
            Some(Size::from((800, 600))),
            ViewportState::default(),
            2,
            Transform::Normal,
        ),
        Some(Rectangle::new(0, 0, 400, 300))
    );
    assert_eq!(
        effective_toplevel_border_rect(
            true,
            None,
            Some(Size::from((800, 600))),
            ViewportState::default(),
            2,
            Transform::_90,
        ),
        Some(Rectangle::new(0, 0, 300, 400))
    );
    assert_eq!(
        effective_toplevel_border_rect(
            true,
            None,
            Some(Size::from((800, 600))),
            ViewportState::default(),
            2,
            Transform::Flipped270,
        ),
        Some(Rectangle::new(0, 0, 300, 400))
    );

    // `wp_viewport.dst` overrides buffer dimensions, scale, and transform.
    assert_eq!(
        effective_toplevel_border_rect(
            true,
            None,
            Some(Size::from((1, 1))),
            ViewportState {
                src: None,
                dst: Some(Size::from((512, 384))),
            },
            2,
            Transform::_90,
        ),
        Some(Rectangle::new(0, 0, 512, 384))
    );

    // `wp_viewport.src` without `dst` supplies logical dimensions.
    assert_eq!(
        effective_toplevel_border_rect(
            true,
            None,
            Some(Size::from((800, 600))),
            ViewportState {
                src: Some(Rectangle::new(10.0, 20.0, 250.0, 150.0)),
                dst: None,
            },
            1,
            Transform::Normal,
        ),
        Some(Rectangle::new(0, 0, 250, 150))
    );
}

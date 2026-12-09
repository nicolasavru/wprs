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

//! Kani bounded model-checking proofs for `plan_border_strips`,
//! `compute_surface_logical_size`, and `effective_toplevel_border_rect` across
//! full `i32`/`u32` coordinate domains and all 8 Wayland transforms.

use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::geometry::Size;
use wprs_proto::serialization::wayland::ViewportState;

use super::compute_surface_logical_size;
use super::effective_toplevel_border_rect;
use super::plan_border_strips;

fn any_transform() -> Transform {
    match kani::any::<u8>() & 7 {
        0 => Transform::Normal,
        1 => Transform::_90,
        2 => Transform::_180,
        3 => Transform::_270,
        4 => Transform::Flipped,
        5 => Transform::Flipped90,
        6 => Transform::Flipped180,
        _ => Transform::Flipped270,
    }
}

fn rects_overlap_i64(a: Rectangle<i32>, b: Rectangle<i32>) -> bool {
    let ax0 = i64::from(a.loc.x);
    let ay0 = i64::from(a.loc.y);
    let ax1 = ax0 + i64::from(a.size.w);
    let ay1 = ay0 + i64::from(a.size.h);
    let bx0 = i64::from(b.loc.x);
    let by0 = i64::from(b.loc.y);
    let bx1 = bx0 + i64::from(b.size.w);
    let by1 = by0 + i64::from(b.size.h);
    ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1
}

#[kani::proof]
fn verify_plan_border_strips_disjoint_and_strictly_inset() {
    let rect = Rectangle::new(kani::any(), kani::any(), kani::any(), kani::any());
    let width: u32 = kani::any();
    let strips = plan_border_strips(rect, width);

    let degenerate = rect.size.w <= 0
        || rect.size.h <= 0
        || width == 0
        || rect.loc.x.checked_add(rect.size.w).is_none()
        || rect.loc.y.checked_add(rect.size.h).is_none();

    if degenerate {
        assert!(strips[0].is_none());
        assert!(strips[1].is_none());
        assert!(strips[2].is_none());
        assert!(strips[3].is_none());
        return;
    }

    let rx0 = i64::from(rect.loc.x);
    let ry0 = i64::from(rect.loc.y);
    let rx1 = rx0 + i64::from(rect.size.w);
    let ry1 = ry0 + i64::from(rect.size.h);

    assert!(strips[0].is_some());
    let check_strip = |strip_opt: Option<Rectangle<i32>>| {
        if let Some(s) = strip_opt {
            assert!(s.size.w > 0 && s.size.h > 0);
            let sx0 = i64::from(s.loc.x);
            let sy0 = i64::from(s.loc.y);
            let sx1 = sx0 + i64::from(s.size.w);
            let sy1 = sy0 + i64::from(s.size.h);
            assert!(sx0 >= rx0 && sy0 >= ry0 && sx1 <= rx1 && sy1 <= ry1);
        }
    };
    check_strip(strips[0]);
    check_strip(strips[1]);
    check_strip(strips[2]);
    check_strip(strips[3]);

    let check_disjoint = |a: Option<Rectangle<i32>>, b: Option<Rectangle<i32>>| {
        if let (Some(sa), Some(sb)) = (a, b) {
            assert!(!rects_overlap_i64(sa, sb));
        }
    };
    check_disjoint(strips[0], strips[1]);
    check_disjoint(strips[0], strips[2]);
    check_disjoint(strips[0], strips[3]);
    check_disjoint(strips[1], strips[2]);
    check_disjoint(strips[1], strips[3]);
    check_disjoint(strips[2], strips[3]);

    // Exact pointwise partition of the `width`-thick interior border band
    // across the full `i32` coordinate domain (zero multiplications, zero
    // loops): any pixel `(px, py)` inside `rect` is covered by at most one
    // strip, and is covered by exactly one strip iff it lies within `width`
    // of an edge.
    let px: i64 = kani::any();
    let py: i64 = kani::any();
    kani::assume(px >= rx0 && px < rx1 && py >= ry0 && py < ry1);
    let hit = |strip_opt: Option<Rectangle<i32>>| -> u8 {
        let Some(s) = strip_opt else {
            return 0;
        };
        let sx0 = i64::from(s.loc.x);
        let sy0 = i64::from(s.loc.y);
        let sx1 = sx0 + i64::from(s.size.w);
        let sy1 = sy0 + i64::from(s.size.h);
        u8::from(px >= sx0 && px < sx1 && py >= sy0 && py < sy1)
    };
    let hits = hit(strips[0]) + hit(strips[1]) + hit(strips[2]) + hit(strips[3]);
    let w64 = i64::from(width);
    let on_border = px - rx0 < w64 || rx1 - 1 - px < w64 || py - ry0 < w64 || ry1 - 1 - py < w64;
    assert_eq!(hits, u8::from(on_border));
}

#[kani::proof]
fn verify_surface_logical_size_and_effective_border_rect_full_i32() {
    let has_buf: bool = kani::any();
    let buf_size = if kani::any() {
        Some(Size {
            w: kani::any(),
            h: kani::any(),
        })
    } else {
        None
    };
    let dst = if kani::any() {
        Some(Size {
            w: kani::any(),
            h: kani::any(),
        })
    } else {
        None
    };
    let viewport = ViewportState { src: None, dst };
    let scale: i32 = kani::any();
    let transform = any_transform();

    if let Some(size) = compute_surface_logical_size(buf_size, viewport, scale, transform) {
        assert!(size.w > 0 && size.h > 0);
        if let Some(d) = dst
            && d.w > 0
            && d.h > 0
        {
            assert_eq!(size, d);
        }
    }

    let win_geom = if kani::any() {
        Some(Rectangle::new(
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
        ))
    } else {
        None
    };
    let border =
        effective_toplevel_border_rect(has_buf, win_geom, buf_size, viewport, scale, transform);
    if !has_buf {
        assert_eq!(border, None);
    } else if let Some(r) = border {
        assert!(r.size.w > 0 && r.size.h > 0);
    }
}

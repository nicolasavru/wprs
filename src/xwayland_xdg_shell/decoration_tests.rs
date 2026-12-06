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

#[test]
fn test_motif_decoration_policy_flags_all_exclusion_and_capabilities() {
    // Default (no _MOTIF_WM_HINTS): full decorations and functions.
    let default_policy = MotifDecorationPolicy::from_hints(&MwmHints::default());
    assert_eq!(
        default_policy,
        MotifDecorationPolicy {
            wants_wm_decorations: true,
            resizable: true,
            movable: true,
            allow_minimize: true,
            allow_maximize: true,
            allow_menu: true,
            allow_close: true,
        }
    );
    assert_eq!(
        default_policy.filter_wm_capabilities(WindowManagerCapabilities::all()),
        WindowManagerCapabilities::all()
    );

    // Explicit `decorations = 0` (Chrome/Electron/Steam/GTK CSD): borderless.
    let borderless = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::empty()),
        ..MwmHints::default()
    });
    assert!(!borderless.wants_wm_decorations);
    assert!(!borderless.resizable);
    assert!(borderless.movable);
    assert!(borderless.allow_close);

    // `MWM_DECOR_ALL` alone means ALL decorations enabled.
    let decor_all = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::ALL),
        functions: Some(MwmFunctionsHint::ALL),
        ..MwmHints::default()
    });
    assert_eq!(decor_all, default_policy);

    // `MWM_DECOR_ALL` combined with every part excludes every part -> borderless.
    let all_excluded = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::ALL | ALL_MWM_DECOR_PARTS),
        ..MwmHints::default()
    });
    assert!(!all_excluded.wants_wm_decorations);
    assert!(!all_excluded.resizable);
    assert!(!all_excluded.allow_minimize);
    assert!(!all_excluded.allow_maximize);
    assert!(!all_excluded.allow_menu);

    // `MWM_DECOR_ALL | TITLE` hides titlebar (titleless), while `BORDER | RESIZEH`
    // without `TITLE` also suppresses WM titlebar decorations.
    for hints in [
        MwmHints {
            decorations: Some(MwmDecorationsHint::ALL | MwmDecorationsHint::TITLE),
            ..MwmHints::default()
        },
        MwmHints {
            decorations: Some(MwmDecorationsHint::BORDER | MwmDecorationsHint::RESIZEH),
            ..MwmHints::default()
        },
    ] {
        let policy = MotifDecorationPolicy::from_hints(&hints);
        assert!(!policy.wants_wm_decorations);
        assert!(policy.resizable);
    }

    // `MWM_DECOR_ALL | RESIZEH | MAXIMIZE`: decorated dialog that disables
    // resizing and maximizing while keeping minimize, menu, move, and close.
    let fixed_dialog = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(
            MwmDecorationsHint::ALL | MwmDecorationsHint::RESIZEH | MwmDecorationsHint::MAXIMIZE,
        ),
        ..MwmHints::default()
    });
    assert!(fixed_dialog.wants_wm_decorations);
    assert!(!fixed_dialog.resizable);
    assert!(fixed_dialog.movable);
    assert!(fixed_dialog.allow_minimize);
    assert!(!fixed_dialog.allow_maximize);
    assert!(fixed_dialog.allow_menu);
    assert!(fixed_dialog.allow_close);
    let filtered = fixed_dialog.filter_wm_capabilities(WindowManagerCapabilities::all());
    assert!(filtered.contains(WindowManagerCapabilities::MINIMIZE));
    assert!(!filtered.contains(WindowManagerCapabilities::MAXIMIZE));
    assert!(filtered.contains(WindowManagerCapabilities::WINDOW_MENU));
    assert!(filtered.contains(WindowManagerCapabilities::FULLSCREEN));
    assert!(!fixed_dialog.allows_frame_action(&FrameAction::Resize(ResizeEdge::Right)));
    assert!(!fixed_dialog.allows_frame_action(&FrameAction::Maximize));
    assert!(!fixed_dialog.allows_frame_action(&FrameAction::UnMaximize));
    assert!(fixed_dialog.allows_frame_action(&FrameAction::Minimize));
    assert!(fixed_dialog.allows_frame_action(&FrameAction::Move));
    assert!(fixed_dialog.allows_frame_action(&FrameAction::Close));

    // `MWM_FUNC_*` restrictions override decoration bits (e.g. non-movable,
    // non-closable, non-minimizable tool window).
    let locked_funcs = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::TITLE | MwmDecorationsHint::MINIMIZE),
        functions: Some(MwmFunctionsHint::ALL | MwmFunctionsHint::MOVE | MwmFunctionsHint::CLOSE),
        ..MwmHints::default()
    });
    assert!(locked_funcs.wants_wm_decorations);
    assert!(!locked_funcs.movable);
    assert!(!locked_funcs.allow_close);
    assert!(!locked_funcs.resizable);
    assert!(locked_funcs.allow_minimize);
    assert!(!locked_funcs.allow_menu);
    assert!(!locked_funcs.allows_frame_action(&FrameAction::Move));
    assert!(!locked_funcs.allows_frame_action(&FrameAction::Close));
    assert!(!locked_funcs.allows_frame_action(&FrameAction::ShowMenu(0, 0)));
    assert!(locked_funcs.allows_frame_action(&FrameAction::Minimize));
}

#[test]
fn test_should_decorate_toplevel_and_subsurface_matrix() {
    let decorated = MotifDecorationPolicy::from_hints(&MwmHints::default());
    let borderless = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::empty()),
        ..MwmHints::default()
    });

    // Toplevel matrix: Auto respects both host SSD and MotifHints; explicit
    // overrides win regardless of host mode or MotifHints.
    assert!(!should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Server,
        decorated,
    ));
    assert!(!should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Server,
        borderless,
    ));
    assert!(should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Client,
        decorated,
    ));
    assert!(!should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Client,
        borderless,
    ));
    for mode in [DecorationMode::Server, DecorationMode::Client] {
        for policy in [decorated, borderless] {
            assert!(should_decorate_toplevel(
                DecorationBehavior::AlwaysEnabled,
                mode,
                policy,
            ));
            assert!(!should_decorate_toplevel(
                DecorationBehavior::AlwaysDisabled,
                mode,
                policy,
            ));
        }
    }

    // Subsurface matrix: override-redirect is never decorated; non-OR respects
    // DecorationBehavior and MotifHints.
    for behavior in [
        DecorationBehavior::Auto,
        DecorationBehavior::AlwaysEnabled,
        DecorationBehavior::AlwaysDisabled,
    ] {
        for policy in [decorated, borderless] {
            assert!(!should_decorate_subsurface(behavior, true, policy));
        }
    }
    assert!(should_decorate_subsurface(
        DecorationBehavior::Auto,
        false,
        decorated,
    ));
    assert!(!should_decorate_subsurface(
        DecorationBehavior::Auto,
        false,
        borderless,
    ));
    assert!(should_decorate_subsurface(
        DecorationBehavior::AlwaysEnabled,
        false,
        borderless,
    ));
    assert!(!should_decorate_subsurface(
        DecorationBehavior::AlwaysDisabled,
        false,
        decorated,
    ));
}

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

/// Simulates what `AdwaitaFrame` border-local pointer coordinates the
/// Wayland compositor delivers for a cursor displaced by `(dx, dy)` in
/// screen space once the window is at `cur_geo`.
fn simulated_border_pointer(
    start_geo: Rectangle<i32, Logical>,
    cur_geo: Rectangle<i32, Logical>,
    anchor: SubSurfaceResizeAnchor,
    start_pointer: (f64, f64),
    screen_delta: (f64, f64),
) -> (f64, f64) {
    let origin_shift_x = match anchor {
        SubSurfaceResizeAnchor::TopRight => {
            (cur_geo.loc.x + cur_geo.size.w) - (start_geo.loc.x + start_geo.size.w)
        },
        SubSurfaceResizeAnchor::TopLeft | SubSurfaceResizeAnchor::BottomLeft => {
            cur_geo.loc.x - start_geo.loc.x
        },
    };
    let origin_shift_y = match anchor {
        SubSurfaceResizeAnchor::BottomLeft => {
            (cur_geo.loc.y + cur_geo.size.h) - (start_geo.loc.y + start_geo.size.h)
        },
        SubSurfaceResizeAnchor::TopLeft | SubSurfaceResizeAnchor::TopRight => {
            cur_geo.loc.y - start_geo.loc.y
        },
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

    // Simulate a 4-step drag for every `(edge, anchor)` pair produced by
    // `AdwaitaFrame`'s 4 border subsurfaces (`Top`, `Bottom`, `Left`, `Right`),
    // including stationary holds and reversals past clamping limits. Corner
    // drags initiated from `Right` (`TopRight`/`BottomRight`, `TopRight`
    // anchor) and `Left` (`BottomLeft`, `TopLeft` anchor) have distinct origin
    // shifts from the same corners initiated on `Top` or `Bottom`.
    let cases: &[(
        ResizeEdge,
        SubSurfaceResizeAnchor,
        (f64, f64),
        &[(f64, f64)],
        Rectangle<i32, Logical>,
    )] = &[
        (
            ResizeEdge::Right,
            SubSurfaceResizeAnchor::TopRight,
            (2.0, 50.0),
            &[(20.0, 10.0), (20.0, 10.0), (200.0, 0.0), (50.0, 0.0)],
            rect(100, 200, 350, 240),
        ),
        (
            ResizeEdge::Left,
            SubSurfaceResizeAnchor::TopLeft,
            (2.0, 50.0),
            &[(-25.0, 15.0), (-25.0, 15.0), (250.0, 0.0), (40.0, 0.0)],
            rect(140, 200, 260, 240),
        ),
        (
            ResizeEdge::Bottom,
            SubSurfaceResizeAnchor::BottomLeft,
            (150.0, 2.0),
            &[(10.0, 30.0), (10.0, 30.0), (0.0, 200.0), (0.0, -40.0)],
            rect(100, 200, 300, 200),
        ),
        (
            ResizeEdge::Top,
            SubSurfaceResizeAnchor::TopLeft,
            (150.0, 2.0),
            &[(10.0, -30.0), (10.0, -30.0), (0.0, 200.0), (0.0, 50.0)],
            rect(100, 250, 300, 190),
        ),
        (
            ResizeEdge::TopLeft,
            SubSurfaceResizeAnchor::TopLeft,
            (2.0, 2.0),
            &[(-20.0, -15.0), (-20.0, -15.0), (250.0, 250.0), (30.0, 20.0)],
            rect(130, 220, 270, 220),
        ),
        // `TopRight` initiated from `PartId::Top` (`TopLeft` anchor).
        (
            ResizeEdge::TopRight,
            SubSurfaceResizeAnchor::TopLeft,
            (306.0, 2.0),
            &[(10.0, -5.0), (10.0, -5.0), (30.0, -5.0), (30.0, -5.0)],
            rect(100, 195, 330, 245),
        ),
        // `TopRight` initiated from `PartId::Right` (`TopRight` anchor).
        (
            ResizeEdge::TopRight,
            SubSurfaceResizeAnchor::TopRight,
            (4.0, 4.0),
            &[(10.0, -5.0), (10.0, -5.0), (30.0, -5.0), (30.0, -5.0)],
            rect(100, 195, 330, 245),
        ),
        // `BottomLeft` initiated from `PartId::Bottom` (`BottomLeft` anchor).
        (
            ResizeEdge::BottomLeft,
            SubSurfaceResizeAnchor::BottomLeft,
            (2.0, 2.0),
            &[(-15.0, 25.0), (-15.0, 25.0), (50.0, -30.0), (50.0, -30.0)],
            rect(150, 200, 250, 210),
        ),
        // `BottomLeft` initiated from `PartId::Left` (`TopLeft` anchor).
        (
            ResizeEdge::BottomLeft,
            SubSurfaceResizeAnchor::TopLeft,
            (40.0, 260.0),
            &[(-15.0, 25.0), (-15.0, 25.0), (50.0, -30.0), (50.0, -30.0)],
            rect(150, 200, 250, 210),
        ),
        // `BottomRight` initiated from `PartId::Bottom` (`BottomLeft` anchor).
        (
            ResizeEdge::BottomRight,
            SubSurfaceResizeAnchor::BottomLeft,
            (306.0, 2.0),
            &[(15.0, 20.0), (15.0, 20.0), (40.0, 35.0), (40.0, 35.0)],
            rect(100, 200, 340, 275),
        ),
        // `BottomRight` initiated from `PartId::Right` (`TopRight` anchor).
        (
            ResizeEdge::BottomRight,
            SubSurfaceResizeAnchor::TopRight,
            (4.0, 260.0),
            &[(15.0, 20.0), (15.0, 20.0), (40.0, 35.0), (40.0, 35.0)],
            rect(100, 200, 340, 275),
        ),
        (
            ResizeEdge::None,
            SubSurfaceResizeAnchor::TopLeft,
            (10.0, 10.0),
            &[(50.0, 50.0)],
            start,
        ),
    ];

    for &(edge, anchor, start_ptr, steps, expected_final) in cases {
        let mut cur = start;
        for &screen_delta in steps {
            let ptr = simulated_border_pointer(start, cur, anchor, start_ptr, screen_delta);
            let next = compute_subsurface_resize_geometry(
                start, cur, edge, anchor, start_ptr, ptr, min, max,
            );
            // Re-running with unchanged cursor after applying `next` must be idempotent.
            let ptr_after = simulated_border_pointer(start, next, anchor, start_ptr, screen_delta);
            let steady = compute_subsurface_resize_geometry(
                start, next, edge, anchor, start_ptr, ptr_after, min, max,
            );
            assert_eq!(
                steady, next,
                "drift detected for edge {edge:?} ({anchor:?}) at {screen_delta:?}"
            );
            cur = next;
        }
        assert_eq!(
            cur, expected_final,
            "final rect mismatch for edge {edge:?} ({anchor:?})"
        );
    }

    // Clamping at `min_size` anchors the opposite edge (`start_x + start_w`
    // for Left/TopLeft, `start_y + start_h` for Top/TopLeft).
    let clamped_tl = compute_subsurface_resize_geometry(
        start,
        start,
        ResizeEdge::TopLeft,
        SubSurfaceResizeAnchor::TopLeft,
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
        SubSurfaceResizeAnchor::BottomLeft,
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

#[cfg(not(miri))]
mod wire {
    use std::collections::HashMap;
    use std::collections::HashSet;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::process::Stdio;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use calloop::EventLoop;
    use calloop::Interest;
    use calloop::Mode;
    use calloop::PostAction;
    use calloop::generic::Generic;
    use sctk_adwaita::FrameConfig;
    use sctk_adwaita::theme::ColorTheme;
    use smithay::backend::input::ButtonState;
    use smithay::backend::input::InputTime;
    use smithay::backend::renderer::utils::on_commit_buffer_handler;
    use smithay::input::Seat as ServerSeat;
    use smithay::input::SeatHandler as ServerSeatHandler;
    use smithay::input::SeatState as ServerSeatState;
    use smithay::input::pointer::ButtonEvent;
    use smithay::input::pointer::MotionEvent;
    use smithay::output::Mode as OutputMode;
    use smithay::output::Output as ServerOutput;
    use smithay::output::PhysicalProperties;
    use smithay::output::Scale as OutputScale;
    use smithay::output::Subpixel;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as ServerDecoMode;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::State as ServerToplevelState;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::Resource;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::backend::ObjectId as ServerObjectId;
    use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
    use smithay::reexports::wayland_server::protocol::wl_output::WlOutput as ServerWlOutput;
    use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as ServerWlSeat;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::utils::SERIAL_COUNTER;
    use smithay::utils::Serial as ServerSerial;
    use smithay::utils::Transform as ServerTransform;
    use smithay::wayland::buffer::BufferHandler as ServerBufferHandler;
    use smithay::wayland::compositor as server_compositor;
    use smithay::wayland::compositor::BufferAssignment;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler as ServerCompositorHandler;
    use smithay::wayland::compositor::CompositorState as ServerCompositorState;
    use smithay::wayland::compositor::SubsurfaceCachedState;
    use smithay::wayland::compositor::SurfaceAttributes;
    use smithay::wayland::compositor::TraversalAction;
    use smithay::wayland::output::OutputHandler as ServerOutputHandler;
    use smithay::wayland::output::OutputManagerState;
    use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
    use smithay::wayland::selection::SelectionHandler as ServerSelectionHandler;
    use smithay::wayland::selection::SelectionSource;
    use smithay::wayland::selection::SelectionTarget;
    use smithay::wayland::selection::data_device::DataDeviceHandler as ServerDataDeviceHandler;
    use smithay::wayland::selection::data_device::DataDeviceState as ServerDataDeviceState;
    use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
    use smithay::wayland::selection::primary_selection::PrimarySelectionHandler as ServerPrimarySelectionHandler;
    use smithay::wayland::selection::primary_selection::PrimarySelectionState as ServerPrimarySelectionState;
    use smithay::wayland::shell::xdg::PopupSurface;
    use smithay::wayland::shell::xdg::PositionerState;
    use smithay::wayland::shell::xdg::SurfaceCachedState as XdgSurfaceCachedState;
    use smithay::wayland::shell::xdg::ToplevelSurface;
    use smithay::wayland::shell::xdg::XdgShellHandler;
    use smithay::wayland::shell::xdg::XdgShellState;
    use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
    use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
    use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
    use smithay::wayland::shm::ShmHandler as ServerShmHandler;
    use smithay::wayland::shm::ShmState as ServerShmState;
    use smithay::wayland::shm::with_buffer_contents;
    use smithay::xwayland::X11Wm;
    use smithay::xwayland::XWayland;
    use smithay::xwayland::XWaylandEvent;
    use smithay_client_toolkit::compositor::CompositorHandler;
    use smithay_client_toolkit::compositor::CompositorState;
    use smithay_client_toolkit::output::OutputHandler;
    use smithay_client_toolkit::output::OutputState;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as ClientTransform;
    use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
    use smithay_client_toolkit::reexports::csd_frame::WindowState;
    use smithay_client_toolkit::registry::ProvidesRegistryState;
    use smithay_client_toolkit::registry::RegistryState;
    use smithay_client_toolkit::registry_handlers;
    use smithay_client_toolkit::seat::Capability;
    use smithay_client_toolkit::seat::SeatHandler;
    use smithay_client_toolkit::seat::SeatState;
    use smithay_client_toolkit::seat::pointer::PointerHandler;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
    use smithay_client_toolkit::shell::WaylandSurface;
    use smithay_client_toolkit::shell::xdg::XdgShell;
    use smithay_client_toolkit::shell::xdg::window::Window;
    use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
    use smithay_client_toolkit::shell::xdg::window::WindowDecorations;
    use smithay_client_toolkit::shell::xdg::window::WindowHandler;
    use smithay_client_toolkit::shm::Shm;
    use smithay_client_toolkit::shm::ShmHandler;
    use smithay_client_toolkit::subcompositor::SubcompositorState;
    use x11rb::connection::Connection as X11Connection;
    use x11rb::protocol::xproto::AtomEnum;
    use x11rb::protocol::xproto::ClientMessageEvent;
    use x11rb::protocol::xproto::ConnectionExt;
    use x11rb::protocol::xproto::CreateWindowAux;
    use x11rb::protocol::xproto::EventMask;
    use x11rb::protocol::xproto::PropMode;
    use x11rb::protocol::xproto::WindowClass;
    use x11rb::rust_connection::RustConnection;
    use x11rb::wrapper::ConnectionExt as _;

    use super::*;

    #[derive(Default)]
    struct TestClientData {
        compositor_state: CompositorClientState,
    }

    impl ClientData for TestClientData {
        fn initialized(&self, _client_id: ClientId) {}
        fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
    }

    #[derive(Debug, Clone)]
    struct SurfaceSnapshot {
        surface: ServerWlSurface,
        parent: Option<ServerObjectId>,
        location: (i32, i32),
        buffer_scale: i32,
        width: i32,
        height: i32,
        pool_len: usize,
        pixels: Vec<u8>,
        buffer_commits: usize,
    }

    struct TestOuterHost {
        compositor_state: ServerCompositorState,
        shm_state: ServerShmState,
        xdg_shell_state: XdgShellState,
        _xdg_decoration_state: XdgDecorationState,
        seat_state: ServerSeatState<Self>,
        data_device_state: ServerDataDeviceState,
        primary_selection_state: ServerPrimarySelectionState,
        _output_manager_state: OutputManagerState,
        _output: Option<ServerOutput>,
        next_decoration_mode: ServerDecoMode,
        configure_activated: bool,
        toplevels: Vec<ToplevelSurface>,
        surfaces: HashMap<ServerObjectId, SurfaceSnapshot>,
        live_buffers: HashMap<ServerObjectId, ServerObjectId>,
        peak_live_buffers: usize,
        destroyed_buffers: usize,
        move_requests: Vec<u32>,
        maximize_requests: usize,
        unmaximize_requests: usize,
        fullscreen_requests: usize,
        unfullscreen_requests: usize,
        toplevel_geometries: HashMap<ServerObjectId, Rectangle<i32, Logical>>,
    }

    impl TestOuterHost {
        fn new(dh: &smithay::reexports::wayland_server::DisplayHandle) -> (Self, ServerSeat<Self>) {
            let mut seat_state = ServerSeatState::new();
            let mut seat = seat_state.new_wl_seat(dh, "seat0");
            let _ = seat.add_keyboard(Default::default(), 200, 25).unwrap();
            let _ = seat.add_pointer();

            let output = ServerOutput::new(
                "TEST-1".to_owned(),
                PhysicalProperties {
                    size: (300, 200).into(),
                    subpixel: Subpixel::Unknown,
                    make: "test".to_owned(),
                    model: "test".to_owned(),
                    serial_number: String::new(),
                },
            );
            let mode = OutputMode {
                size: (1920, 1080).into(),
                refresh: 60_000,
            };
            output.change_current_state(
                Some(mode),
                Some(ServerTransform::Normal),
                Some(OutputScale::Integer(1)),
                Some((0, 0).into()),
            );
            output.set_preferred(mode);
            output.create_global::<Self>(dh);

            let host = Self {
                compositor_state: ServerCompositorState::new_v6::<Self>(dh),
                shm_state: ServerShmState::new::<Self>(dh, Vec::new()),
                xdg_shell_state: XdgShellState::new::<Self>(dh),
                _xdg_decoration_state: XdgDecorationState::new::<Self>(dh),
                seat_state,
                data_device_state: ServerDataDeviceState::new::<Self>(dh),
                primary_selection_state: ServerPrimarySelectionState::new::<Self>(dh),
                _output_manager_state: OutputManagerState::new_with_xdg_output::<Self>(dh),
                _output: Some(output),
                next_decoration_mode: ServerDecoMode::ClientSide,
                configure_activated: true,
                toplevels: Vec::new(),
                surfaces: HashMap::new(),
                live_buffers: HashMap::new(),
                peak_live_buffers: 0,
                destroyed_buffers: 0,
                move_requests: Vec::new(),
                maximize_requests: 0,
                unmaximize_requests: 0,
                fullscreen_requests: 0,
                unfullscreen_requests: 0,
                toplevel_geometries: HashMap::new(),
            };
            (host, seat)
        }

        fn child_snapshots(&self, parent_id: &ServerObjectId) -> Vec<&SurfaceSnapshot> {
            self.surfaces
                .values()
                .filter(|snap| snap.parent.as_ref() == Some(parent_id))
                .collect()
        }

        fn header_snapshot(&self, parent_id: &ServerObjectId) -> Option<&SurfaceSnapshot> {
            self.child_snapshots(parent_id)
                .into_iter()
                .find(|snap| snap.location.1 == -35 && (-1..=0).contains(&snap.location.0))
        }

        fn live_buffers_for_children(&self, parent_id: &ServerObjectId) -> usize {
            let child_ids: HashSet<&ServerObjectId> = self
                .surfaces
                .iter()
                .filter_map(|(id, snap)| (snap.parent.as_ref() == Some(parent_id)).then_some(id))
                .collect();
            self.live_buffers
                .values()
                .filter(|surf_id| child_ids.contains(surf_id))
                .count()
        }

        fn record_committed_tree(&mut self, root: &ServerWlSurface) {
            if server_compositor::is_sync_subsurface(root) {
                return;
            }
            let root_parent = server_compositor::get_parent(root).map(|p| p.id());
            server_compositor::with_surface_tree_upward(
                root,
                root_parent,
                |surf, _, _| TraversalAction::DoChildren(Some(surf.id())),
                |surf, states, parent| {
                    let parent = parent.clone();
                    let location = if parent.is_some() {
                        let mut guard = states.cached_state.get::<SubsurfaceCachedState>();
                        let loc = guard.current().location;
                        (loc.x, loc.y)
                    } else {
                        (0, 0)
                    };
                    let mut attrs_guard = states.cached_state.get::<SurfaceAttributes>();
                    let attrs = attrs_guard.current();
                    let buffer_scale = attrs.buffer_scale;
                    if let Some(BufferAssignment::NewBuffer(buf)) = &attrs.buffer {
                        let sid = surf.id();
                        self.live_buffers.insert(buf.id(), sid.clone());
                        let (width, height, pool_len, pixels) =
                            with_buffer_contents(buf, |ptr, pool_len, spec| {
                                let byte_len =
                                    (spec.height.max(0) as usize) * (spec.stride.max(0) as usize);
                                let start = spec.offset.max(0) as usize;
                                // SAFETY: Smithay guarantees `ptr` points to a valid
                                // `pool_len`-byte SHM mapping for the duration of this
                                // closure; `start + byte_len` is clamped to `pool_len`.
                                let all = unsafe { std::slice::from_raw_parts(ptr, pool_len) };
                                let end = start.saturating_add(byte_len).min(pool_len);
                                (spec.width, spec.height, pool_len, all[start..end].to_vec())
                            })
                            .unwrap_or((0, 0, 0, Vec::new()));
                        let entry = self.surfaces.entry(sid).or_insert_with(|| SurfaceSnapshot {
                            surface: surf.clone(),
                            parent: parent.clone(),
                            location,
                            buffer_scale,
                            width,
                            height,
                            pool_len,
                            pixels: Vec::new(),
                            buffer_commits: 0,
                        });
                        entry.parent = parent;
                        entry.location = location;
                        entry.buffer_scale = buffer_scale;
                        entry.width = width;
                        entry.height = height;
                        entry.pool_len = pool_len;
                        entry.pixels = pixels;
                        entry.buffer_commits += 1;
                    } else if let Some(entry) = self.surfaces.get_mut(&surf.id()) {
                        entry.parent = parent;
                        entry.location = location;
                        entry.buffer_scale = buffer_scale;
                    }
                    drop(attrs_guard);
                    if let Some(geom) = states
                        .cached_state
                        .get::<XdgSurfaceCachedState>()
                        .current()
                        .geometry
                    {
                        self.toplevel_geometries.insert(surf.id(), geom);
                    }
                },
                |_, _, _| true,
            );
            self.peak_live_buffers = self.peak_live_buffers.max(self.live_buffers.len());
        }
    }

    impl ServerCompositorHandler for TestOuterHost {
        fn compositor_state(&mut self) -> &mut ServerCompositorState {
            &mut self.compositor_state
        }

        fn client_compositor_state<'a>(
            &self,
            client: &'a ServerClient,
        ) -> &'a CompositorClientState {
            &client
                .get_data::<TestClientData>()
                .unwrap()
                .compositor_state
        }

        fn commit(&mut self, surface: &ServerWlSurface) {
            self.record_committed_tree(surface);
            on_commit_buffer_handler::<Self>(surface);
            if let Some(toplevel) = self
                .toplevels
                .iter()
                .find(|tl| tl.wl_surface() == surface)
                .cloned()
                && !toplevel.is_initial_configure_sent()
            {
                let mode = self.next_decoration_mode;
                let activated = self.configure_activated;
                toplevel.with_pending_state(|state| {
                    state.decoration_mode = Some(mode);
                    if activated {
                        state.states.set(ServerToplevelState::Activated);
                    }
                });
                toplevel.send_configure();
            }
        }
    }

    impl ServerBufferHandler for TestOuterHost {
        fn buffer_destroyed(&mut self, buffer: &ServerWlBuffer) {
            self.live_buffers.remove(&buffer.id());
            self.destroyed_buffers += 1;
        }
    }

    impl ServerShmHandler for TestOuterHost {
        fn shm_state(&self) -> &ServerShmState {
            &self.shm_state
        }
    }

    impl XdgShellHandler for TestOuterHost {
        fn xdg_shell_state(&mut self) -> &mut XdgShellState {
            &mut self.xdg_shell_state
        }

        fn new_toplevel(&mut self, surface: ToplevelSurface) {
            self.toplevels.push(surface);
        }

        fn new_popup(&mut self, _surface: PopupSurface, _positioner: PositionerState) {}

        fn grab(&mut self, _surface: PopupSurface, _seat: ServerWlSeat, _serial: ServerSerial) {}

        fn reposition_request(
            &mut self,
            _surface: PopupSurface,
            _positioner: PositionerState,
            _token: u32,
        ) {
        }

        fn move_request(
            &mut self,
            _surface: ToplevelSurface,
            _seat: ServerWlSeat,
            serial: ServerSerial,
        ) {
            self.move_requests.push(u32::from(serial));
        }

        fn maximize_request(&mut self, surface: ToplevelSurface) {
            self.maximize_requests += 1;
            surface.with_pending_state(|state| {
                state.states.set(ServerToplevelState::Maximized);
            });
            if surface.is_initial_configure_sent() {
                surface.send_configure();
            }
        }

        fn unmaximize_request(&mut self, surface: ToplevelSurface) {
            self.unmaximize_requests += 1;
            surface.with_pending_state(|state| {
                state.states.unset(ServerToplevelState::Maximized);
            });
            if surface.is_initial_configure_sent() {
                surface.send_configure();
            }
        }

        fn fullscreen_request(
            &mut self,
            surface: ToplevelSurface,
            _output: Option<ServerWlOutput>,
        ) {
            self.fullscreen_requests += 1;
            surface.with_pending_state(|state| {
                state.states.set(ServerToplevelState::Fullscreen);
            });
            if surface.is_initial_configure_sent() {
                surface.send_configure();
            }
        }

        fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
            self.unfullscreen_requests += 1;
            surface.with_pending_state(|state| {
                state.states.unset(ServerToplevelState::Fullscreen);
            });
            if surface.is_initial_configure_sent() {
                surface.send_configure();
            }
        }
    }

    impl XdgDecorationHandler for TestOuterHost {
        fn new_decoration(&mut self, _toplevel: ToplevelSurface) {}

        fn request_mode(&mut self, toplevel: ToplevelSurface, _mode: ServerDecoMode) {
            let mode = self.next_decoration_mode;
            let activated = self.configure_activated;
            toplevel.with_pending_state(|state| {
                state.decoration_mode = Some(mode);
                if activated {
                    state.states.set(ServerToplevelState::Activated);
                }
            });
            if toplevel.is_initial_configure_sent() {
                toplevel.send_configure();
            }
        }

        fn unset_mode(&mut self, _toplevel: ToplevelSurface) {}

        fn decoration_destroyed(&mut self, _toplevel: ToplevelSurface) {}
    }

    impl ServerSeatHandler for TestOuterHost {
        type KeyboardFocus = ServerWlSurface;
        type PointerFocus = ServerWlSurface;
        type TouchFocus = ServerWlSurface;

        fn seat_state(&mut self) -> &mut ServerSeatState<Self> {
            &mut self.seat_state
        }
    }

    impl PointerConstraintsHandler for TestOuterHost {}

    impl ServerSelectionHandler for TestOuterHost {
        type SelectionUserData = ();
        fn new_selection(
            &mut self,
            _ty: SelectionTarget,
            _source: Option<SelectionSource>,
            _seat: ServerSeat<Self>,
        ) {
        }
        fn send_selection(
            &mut self,
            _ty: SelectionTarget,
            _mime_type: String,
            _fd: OwnedFd,
            _seat: ServerSeat<Self>,
            _user_data: &Self::SelectionUserData,
        ) {
        }
    }

    impl ServerDataDeviceHandler for TestOuterHost {
        fn data_device_state(&mut self) -> &mut ServerDataDeviceState {
            &mut self.data_device_state
        }
    }

    impl WaylandDndGrabHandler for TestOuterHost {}

    impl ServerPrimarySelectionHandler for TestOuterHost {
        fn primary_selection_state(&mut self) -> &mut ServerPrimarySelectionState {
            &mut self.primary_selection_state
        }
    }

    impl ServerOutputHandler for TestOuterHost {}

    smithay::delegate_dispatch2!(TestOuterHost);

    struct DirectFrameClient {
        registry_state: RegistryState,
        output_state: OutputState,
        seat_state: SeatState,
        shm: Shm,
        pointer: Option<WlPointer>,
        last_entered_surface: Option<WlSurface>,
    }

    impl OutputHandler for DirectFrameClient {
        fn output_state(&mut self) -> &mut OutputState {
            &mut self.output_state
        }
        fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
        fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
        fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
    }

    impl CompositorHandler for DirectFrameClient {
        fn scale_factor_changed(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlSurface,
            _: i32,
        ) {
        }
        fn transform_changed(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlSurface,
            _: ClientTransform,
        ) {
        }
        fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlSurface, _: u32) {}
        fn surface_enter(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlSurface,
            _: &WlOutput,
        ) {
        }
        fn surface_leave(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlSurface,
            _: &WlOutput,
        ) {
        }
    }

    impl ShmHandler for DirectFrameClient {
        fn shm_state(&mut self) -> &mut Shm {
            &mut self.shm
        }
    }

    impl SeatHandler for DirectFrameClient {
        fn seat_state(&mut self) -> &mut SeatState {
            &mut self.seat_state
        }
        fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat) {}
        fn new_capability(
            &mut self,
            _: &Connection,
            qh: &QueueHandle<Self>,
            seat: WlSeat,
            capability: Capability,
        ) {
            if capability == Capability::Pointer && self.pointer.is_none() {
                self.pointer = Some(self.seat_state.get_pointer(qh, &seat).unwrap());
            }
        }
        fn remove_capability(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: WlSeat,
            _: Capability,
        ) {
        }
        fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat) {}
    }

    impl PointerHandler for DirectFrameClient {
        fn pointer_frame(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlPointer,
            events: &[PointerEvent],
        ) {
            for event in events {
                if matches!(event.kind, PointerEventKind::Enter { .. }) {
                    self.last_entered_surface = Some(event.surface.clone());
                }
            }
        }
    }

    impl WindowHandler for DirectFrameClient {
        fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Window) {}
        fn configure(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &Window,
            _: WindowConfigure,
            _: u32,
        ) {
        }
    }

    impl ProvidesRegistryState for DirectFrameClient {
        fn registry(&mut self) -> &mut RegistryState {
            &mut self.registry_state
        }
        registry_handlers![OutputState, SeatState];
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for DirectFrameClient {
        fn event(
            _: &mut Self,
            _: &wl_callback::WlCallback,
            event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                done.store(true, Ordering::Release);
            }
        }
    }

    smithay_client_toolkit::delegate_dispatch2!(DirectFrameClient);
    smithay_client_toolkit::delegate_registry!(DirectFrameClient);

    fn direct_roundtrip(
        display: &mut Display<TestOuterHost>,
        server: &mut TestOuterHost,
        conn: &Connection,
        queue: &mut EventQueue<DirectFrameClient>,
        client: &mut DirectFrameClient,
    ) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(client).unwrap();
        }
        // Flush any client `wl_buffer.destroy` replies triggered by `wl_buffer.release`.
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
    }

    #[test]
    fn test_adwaita_frame_hover_leak_timestamps_title_scale_and_anchors_wire() {
        let mut display: Display<TestOuterHost> = Display::new().unwrap();
        let mut dh = display.handle();
        let (mut server, server_seat) = TestOuterHost::new(&dh);
        let server_pointer = server_seat.get_pointer().unwrap();

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        dh.insert_client(server_sock, Arc::new(TestClientData::default()))
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let (globals, mut queue): (_, EventQueue<DirectFrameClient>) = std::thread::scope(|s| {
            let h = s.spawn(|| registry_queue_init::<DirectFrameClient>(&conn).unwrap());
            loop {
                display.dispatch_clients(&mut server).unwrap();
                display.flush_clients().unwrap();
                if h.is_finished() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            h.join().unwrap()
        });
        let qh = queue.handle();

        let compositor = Arc::new(CompositorState::bind(&globals, &qh).unwrap());
        let subcompositor = Arc::new(
            SubcompositorState::bind(compositor.wl_compositor().clone(), &globals, &qh).unwrap(),
        );
        let xdg_shell = XdgShell::bind(&globals, &qh).unwrap();
        let shm = Shm::bind(&globals, &qh).unwrap();
        let mut client = DirectFrameClient {
            registry_state: RegistryState::new(&globals),
            output_state: OutputState::new(&globals, &qh),
            seat_state: SeatState::new(&globals, &qh),
            shm,
            pointer: None,
            last_entered_surface: None,
        };
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        assert!(client.pointer.is_some(), "client must bind wl_pointer");

        let base_surface = compositor.create_surface(&qh);
        let window = xdg_shell.create_window(base_surface, WindowDecorations::RequestClient, &qh);
        window.commit();
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

        let mut frame = AdwaitaFrame::new(
            &window,
            &client.shm,
            Arc::clone(&compositor),
            Arc::clone(&subcompositor),
            qh,
            FrameConfig::new(ColorTheme::light()),
        )
        .unwrap();
        frame.update_state(WindowState::ACTIVATED);
        frame.update_wm_capabilities(WindowManagerCapabilities::all());
        frame.resize(NonZeroU32::new(320).unwrap(), NonZeroU32::new(200).unwrap());

        assert_eq!(frame.location(), (0, -35));
        assert_eq!(frame.add_borders(320, 200), (320, 235));
        assert_eq!(
            frame.subtract_borders(NonZeroU32::new(320).unwrap(), NonZeroU32::new(235).unwrap()),
            (NonZeroU32::new(320), NonZeroU32::new(200))
        );

        assert!(frame.draw(), "initial resize draw must request sync commit");
        window.wl_surface().commit();
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

        let root_id = server.toplevels[0].wl_surface().id();
        let child_surfaces: Vec<(ServerWlSurface, (i32, i32))> = server
            .child_snapshots(&root_id)
            .into_iter()
            .map(|snap| (snap.surface.clone(), snap.location))
            .collect();
        assert_eq!(
            child_surfaces.len(),
            5,
            "AdwaitaFrame must attach 5 subsurfaces"
        );
        assert_eq!(server.live_buffers_for_children(&root_id), 5);

        // Identify each client-side `ObjectId` by entering its server `WlSurface`.
        let mut part_ids: HashMap<&'static str, ObjectId> = HashMap::new();
        for (surf, loc) in child_surfaces {
            let role = if loc.1 == -35 && (-1..=0).contains(&loc.0) {
                "header"
            } else if loc.1 < -35 {
                "top"
            } else if loc.1 == 200 {
                "bottom"
            } else if loc.0 == 320 {
                "right"
            } else {
                "left"
            };
            client.last_entered_surface = None;
            server_pointer.motion(
                &mut server,
                Some((surf, (0.0, 0.0).into())),
                &MotionEvent {
                    location: (1.0, 1.0).into(),
                    serial: SERIAL_COUNTER.next_serial(),
                    time: InputTime::from_millis(10),
                },
            );
            server_pointer.frame(&mut server);
            direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
            let entered = client
                .last_entered_surface
                .take()
                .expect("wl_pointer.enter must report client subsurface");
            part_ids.insert(role, entered.id());
        }
        server_pointer.motion(
            &mut server,
            None,
            &MotionEvent {
                location: (0.0, 0.0).into(),
                serial: SERIAL_COUNTER.next_serial(),
                time: InputTime::from_millis(20),
            },
        );
        server_pointer.frame(&mut server);
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        assert_eq!(part_ids.len(), 5, "all 5 AdwaitaFrame roles must be mapped");

        // 1. Verify `detect_resize_anchor` on all 4 real border subsurfaces at
        //    normal (320x200) and degenerate (1x1) sizes without dirtying frame.
        for &(w, h) in &[(320u32, 200u32), (1u32, 1u32), (320u32, 200u32)] {
            frame.resize(NonZeroU32::new(w).unwrap(), NonZeroU32::new(h).unwrap());
            frame.draw();
            window.wl_surface().commit();
            direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
            assert!(!frame.is_dirty());

            for &(role, expected_anchor) in &[
                ("top", SubSurfaceResizeAnchor::TopLeft),
                ("left", SubSurfaceResizeAnchor::TopLeft),
                ("right", SubSurfaceResizeAnchor::TopRight),
                ("bottom", SubSurfaceResizeAnchor::BottomLeft),
            ] {
                let id = &part_ids[role];
                let _ = frame.click_point_moved(Duration::ZERO, id, 2.0, 2.0);
                assert_eq!(
                    detect_resize_anchor(&mut frame, id, (2.0, 2.0)),
                    expected_anchor,
                    "wrong resize anchor for {role} at {w}x{h}"
                );
                assert!(
                    !frame.is_dirty(),
                    "detect_resize_anchor must not dirty the frame ({role})"
                );
            }
            frame.click_point_left();
        }

        // 2. Locate a real header button regardless of host `button-layout`,
        //    verify hover highlight + hover-leave cleanup, 0 redraws on
        //    non-button leave, and zero buffer/pool leaks over 120 cycles.
        let header_id = part_ids["header"].clone();
        let button_x = [303.0_f64, 18.0_f64]
            .into_iter()
            .find(|&candidate_x| {
                let _ = frame.click_point_moved(Duration::ZERO, &header_id, candidate_x, 17.0);
                let hit = frame.is_dirty();
                let _ = frame.click_point_moved(Duration::ZERO, &header_id, -1.0, -1.0);
                frame.click_point_left();
                if frame.is_dirty() {
                    frame.draw();
                    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
                }
                hit
            })
            .expect("headerbar must contain at least the close button on left or right");

        let idle_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
        let commits_before_cycles = server.header_snapshot(&root_id).unwrap().buffer_commits;
        let mut pool_len_after_warmup = None;
        let mut peak_frame_live_buffers = 0usize;

        for cycle in 0..120usize {
            // Hover onto button -> must dirty & redraw desynced with changed pixels.
            let _ = frame.click_point_moved(
                Duration::from_millis((cycle * 20) as u64),
                &header_id,
                button_x,
                17.0,
            );
            assert!(frame.is_dirty(), "hovering button must mark frame dirty");
            assert!(!frame.draw(), "button hover redraw must be desynced");
            direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
            peak_frame_live_buffers =
                peak_frame_live_buffers.max(server.live_buffers_for_children(&root_id));
            if cycle == 0 {
                let hovered_pixels = &server.header_snapshot(&root_id).unwrap().pixels;
                assert_ne!(
                    hovered_pixels, &idle_pixels,
                    "button hover must paint hover highlight pixels"
                );
            }

            // Leave directly off hovered button using our workaround -> must dirty & restore idle.
            let _ = frame.click_point_moved(Duration::ZERO, &header_id, -1.0, -1.0);
            frame.click_point_left();
            assert!(
                frame.is_dirty(),
                "leaving hovered button must mark frame dirty to clear highlight"
            );
            assert!(!frame.draw(), "button hover-leave redraw must be desynced");
            direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
            peak_frame_live_buffers =
                peak_frame_live_buffers.max(server.live_buffers_for_children(&root_id));
            if cycle == 0 {
                let cleared_pixels = &server.header_snapshot(&root_id).unwrap().pixels;
                assert_eq!(
                    cleared_pixels, &idle_pixels,
                    "leaving hovered button must restore idle header pixels"
                );
            }

            // Enter non-button headerbar and leave -> must NOT dirty or redraw.
            let _ = frame.click_point_moved(Duration::ZERO, &header_id, 160.0, 17.0);
            assert!(!frame.is_dirty(), "non-button header hover must not dirty");
            let _ = frame.click_point_moved(Duration::ZERO, &header_id, -1.0, -1.0);
            frame.click_point_left();
            assert!(!frame.is_dirty(), "non-button header leave must not dirty");

            if cycle == 2 {
                pool_len_after_warmup = Some(server.header_snapshot(&root_id).unwrap().pool_len);
            }
        }

        let header_after = server.header_snapshot(&root_id).unwrap();
        assert_eq!(
            header_after.buffer_commits - commits_before_cycles,
            240,
            "120 button hover+leave cycles must emit exactly 240 redraws (0 on non-button leave)"
        );
        assert_eq!(
            server.live_buffers_for_children(&root_id),
            5,
            "live frame wl_buffer count must return to 5 after 120 hover cycles"
        );
        assert!(
            peak_frame_live_buffers <= 10,
            "live frame wl_buffer count leaked during hover cycles: peak={peak_frame_live_buffers}"
        );
        assert_eq!(
            Some(header_after.pool_len),
            pool_len_after_warmup,
            "SlotPool grew across 120 hover cycles (buffer leak)"
        );

        // 3. Real click timestamps: >= 400ms apart -> Move; < 400ms -> Maximize / UnMaximize.
        let _ = frame.click_point_moved(Duration::from_millis(900), &header_id, 160.0, 17.0);
        assert!(matches!(
            frame.on_click(Duration::from_millis(1000), FrameClick::Normal, true),
            Some(FrameAction::Move)
        ));
        assert!(matches!(
            frame.on_click(Duration::from_millis(1500), FrameClick::Normal, true),
            Some(FrameAction::Move)
        ));
        assert!(matches!(
            frame.on_click(Duration::from_millis(1700), FrameClick::Normal, true),
            Some(FrameAction::Maximize)
        ));
        frame.update_state(WindowState::ACTIVATED | WindowState::MAXIMIZED);
        assert!(matches!(
            frame.on_click(Duration::from_millis(1900), FrameClick::Normal, true),
            Some(FrameAction::UnMaximize)
        ));
        assert!(matches!(
            frame.on_click(Duration::from_millis(2500), FrameClick::Normal, true),
            Some(FrameAction::Move)
        ));
        frame.update_state(WindowState::ACTIVATED);
        frame.resize(NonZeroU32::new(320).unwrap(), NonZeroU32::new(200).unwrap());
        frame.draw();
        window.wl_surface().commit();
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

        // 4. Title updates render distinct glyph pixels into the header buffer.
        let untitled_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
        frame.set_title("Hello Adwaita");
        assert!(frame.is_dirty());
        frame.draw();
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        let title1_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
        assert_ne!(
            title1_pixels, untitled_pixels,
            "set_title must render text into header buffer pixels"
        );
        frame.set_title("Updated Adwaita Title");
        frame.draw();
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        let title2_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
        assert_ne!(
            title2_pixels, title1_pixels,
            "dynamic set_title must update header buffer pixels"
        );

        // 5. Scale factor update switches all 5 frame subsurfaces to scale 2 and 2x pixel size.
        frame.set_scaling_factor(2.0);
        assert!(frame.draw(), "scale change must request sync commit");
        window.wl_surface().commit();
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        let scaled_children = server.child_snapshots(&root_id);
        assert_eq!(scaled_children.len(), 5);
        for snap in &scaled_children {
            assert_eq!(snap.buffer_scale, 2);
        }
        assert_eq!(server.header_snapshot(&root_id).unwrap().height, 70);
        assert_eq!(server.live_buffers_for_children(&root_id), 5);
    }

    struct LiveHarness {
        outer_display: Display<TestOuterHost>,
        outer_host: TestOuterHost,
        outer_seat: ServerSeat<TestOuterHost>,
        outer_conn: Connection,
        outer_queue: EventQueue<WprsState>,
        event_loop: EventLoop<'static, WprsState>,
        state: WprsState,
    }

    impl LiveHarness {
        fn spawn(initial_decoration_mode: ServerDecoMode) -> Option<(Self, u32)> {
            let mut inner_display: Display<WprsState> = Display::new().unwrap();
            let (xwayland, xw_client) = match XWayland::spawn(
                &inner_display.handle(),
                None,
                std::iter::empty::<(&str, &str)>(),
                [] as [&str; 0],
                false,
                Stdio::null(),
                Stdio::null(),
                |_| {},
            ) {
                Ok(pair) => pair,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
                Err(err) => panic!("Failed to spawn Xwayland: {err}"),
            };

            let mut outer_display: Display<TestOuterHost> = Display::new().unwrap();
            let mut odh = outer_display.handle();
            let (mut outer_host, outer_seat) = TestOuterHost::new(&odh);
            outer_host.next_decoration_mode = initial_decoration_mode;

            let (outer_srv_sock, outer_cli_sock) = UnixStream::pair().unwrap();
            odh.insert_client(outer_srv_sock, Arc::new(TestClientData::default()))
                .unwrap();
            let outer_conn = Connection::from_socket(outer_cli_sock).unwrap();

            let (globals, outer_queue) = std::thread::scope(|s| {
                let h = s.spawn(|| registry_queue_init::<WprsState>(&outer_conn).unwrap());
                loop {
                    outer_display.dispatch_clients(&mut outer_host).unwrap();
                    outer_display.flush_clients().unwrap();
                    if h.is_finished() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                h.join().unwrap()
            });

            let event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
            let mut state = WprsState::new_for_test(
                inner_display.handle(),
                globals,
                outer_queue.handle(),
                outer_conn.clone(),
                event_loop.handle(),
                DecorationBehavior::Auto,
            )
            .unwrap();

            let ready_display: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));
            let ready_cb = Arc::clone(&ready_display);
            let xw_token = event_loop
                .handle()
                .insert_source(xwayland, move |event, _, data| match event {
                    XWaylandEvent::Ready {
                        x11_socket,
                        display_number,
                    } => {
                        let wm = X11Wm::start_wm(
                            data.event_loop_handle.clone(),
                            &data.compositor_state.dh,
                            x11_socket,
                            xw_client.clone(),
                        )
                        .expect("Failed to attach X11Wm.");
                        data.compositor_state.xwm = Some(wm);
                        data.on_xwayland_ready(display_number);
                        *ready_cb.lock().unwrap() = Some(display_number);
                    },
                    XWaylandEvent::Error => {
                        data.on_xwayland_error();
                    },
                })
                .unwrap();
            state.registration_tokens.push(xw_token);

            let inner_token = event_loop
                .handle()
                .insert_source(
                    Generic::new(
                        inner_display
                            .backend()
                            .poll_fd()
                            .try_clone_to_owned()
                            .unwrap(),
                        Interest::READ,
                        Mode::Level,
                    ),
                    move |_, _, data| {
                        inner_display.dispatch_clients(data).unwrap();
                        inner_display.flush_clients().unwrap();
                        Ok(PostAction::Continue)
                    },
                )
                .unwrap();
            state.registration_tokens.push(inner_token);

            let mut harness = Self {
                outer_display,
                outer_host,
                outer_seat,
                outer_conn,
                outer_queue,
                event_loop,
                state,
            };

            assert!(
                harness.wait_until(Duration::from_secs(8), |h| {
                    ready_display.lock().unwrap().is_some()
                        && !h.state.compositor_state.outputs.is_empty()
                        && h.state
                            .client_state()
                            .is_some_and(|cs| !cs.seat_objects.is_empty())
                }),
                "Xwayland and outer seat/output did not become ready"
            );
            let display_num = ready_display.lock().unwrap().unwrap();
            Some((harness, display_num))
        }

        fn pump_once(&mut self) {
            self.outer_conn.flush().unwrap();
            self.outer_display
                .dispatch_clients(&mut self.outer_host)
                .unwrap();
            self.outer_display.flush_clients().unwrap();
            if let Some(guard) = self.outer_conn.prepare_read() {
                let _ = guard.read();
            }
            self.outer_queue.dispatch_pending(&mut self.state).unwrap();
            self.event_loop
                .dispatch(Some(Duration::from_millis(2)), &mut self.state)
                .unwrap();
            self.outer_conn.flush().unwrap();
            self.outer_display
                .dispatch_clients(&mut self.outer_host)
                .unwrap();
            self.outer_display.flush_clients().unwrap();
            if let Some(guard) = self.outer_conn.prepare_read() {
                let _ = guard.read();
            }
            self.outer_queue.dispatch_pending(&mut self.state).unwrap();
            self.outer_conn.flush().unwrap();
            self.outer_display
                .dispatch_clients(&mut self.outer_host)
                .unwrap();
            self.outer_display.flush_clients().unwrap();
        }

        fn wait_until(
            &mut self,
            timeout: Duration,
            mut predicate: impl FnMut(&mut Self) -> bool,
        ) -> bool {
            let deadline = Instant::now() + timeout;
            while Instant::now() < deadline {
                self.pump_once();
                if predicate(self) {
                    return true;
                }
            }
            false
        }
    }

    fn intern_atom(xconn: &RustConnection, name: &[u8]) -> u32 {
        xconn
            .intern_atom(false, name)
            .unwrap()
            .reply()
            .unwrap()
            .atom
    }

    fn set_x11_title(
        xconn: &RustConnection,
        win: u32,
        net_wm_name: u32,
        utf8_string: u32,
        title: &str,
    ) {
        xconn
            .change_property(
                PropMode::REPLACE,
                win,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                8,
                title.len() as u32,
                title.as_bytes(),
            )
            .unwrap();
        xconn
            .change_property(
                PropMode::REPLACE,
                win,
                net_wm_name,
                utf8_string,
                8,
                title.len() as u32,
                title.as_bytes(),
            )
            .unwrap();
        xconn.flush().unwrap();
    }

    fn paint_x11_window(xconn: &RustConnection, win: u32, w: u16, h: u16) {
        let gc = xconn.generate_id().unwrap();
        xconn
            .create_gc(
                gc,
                win,
                &x11rb::protocol::xproto::CreateGCAux::new().foreground(0x00_33_66_99),
            )
            .unwrap();
        xconn
            .poly_fill_rectangle(
                win,
                gc,
                &[x11rb::protocol::xproto::Rectangle {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                }],
            )
            .unwrap();
        xconn.free_gc(gc).unwrap();
        xconn.flush().unwrap();
    }

    fn send_net_wm_state_client_message(
        xconn: &RustConnection,
        root: u32,
        win: u32,
        net_wm_state: u32,
        action: u32,
        atom1: u32,
        atom2: u32,
    ) {
        let event = ClientMessageEvent::new(32, win, net_wm_state, [action, atom1, atom2, 1, 0]);
        xconn
            .send_event(
                false,
                root,
                EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
                event,
            )
            .unwrap();
        xconn.flush().unwrap();
    }

    fn net_wm_state_atoms(xconn: &RustConnection, win: u32, net_wm_state: u32) -> Vec<u32> {
        xconn
            .get_property(false, win, net_wm_state, AtomEnum::ATOM, 0, 32)
            .unwrap()
            .reply()
            .unwrap()
            .value32()
            .map(Iterator::collect)
            .unwrap_or_default()
    }

    #[test]
    fn test_xwayland_adwaita_decorations_live_xwayland_wire() {
        let Some((mut h, display_num)) = LiveHarness::spawn(ServerDecoMode::ServerSide) else {
            return;
        };
        let (xconn, screen_num) =
            RustConnection::connect(Some(&format!(":{display_num}"))).unwrap();
        let root = xconn.setup().roots[screen_num].root;
        let net_wm_name = intern_atom(&xconn, b"_NET_WM_NAME");
        let utf8_string = intern_atom(&xconn, b"UTF8_STRING");

        // 1. SSD window must lazily skip `AdwaitaFrame` creation (0 frame subsurfaces).
        let win_ssd = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_ssd,
                root,
                50,
                50,
                200,
                140,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new(),
            )
            .unwrap();
        xconn.map_window(win_ssd).unwrap();
        xconn.flush().unwrap();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.toplevels.len() == 1
                    && h.state
                        .surfaces
                        .values()
                        .any(|s| matches!(&s.role, Some(Role::XdgToplevel(tl)) if tl.configured))
            }),
            "SSD toplevel was not configured"
        );
        let ssd_id = h.outer_host.toplevels[0].wl_surface().id();
        assert!(
            h.outer_host.child_snapshots(&ssd_id).is_empty(),
            "SSD window must create 0 CSD frame subsurfaces"
        );
        assert!(
            h.state.surfaces.values().all(|s| match &s.role {
                Some(Role::XdgToplevel(tl)) => tl.window_frame.is_none(),
                _ => true,
            }),
            "SSD toplevel must keep window_frame = None"
        );

        // 2. CSD window: map with initial title and real X11 buffer commit.
        h.outer_host.next_decoration_mode = ServerDecoMode::ClientSide;
        let win_csd = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_csd,
                root,
                100,
                100,
                320,
                200,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new().background_pixel(0x00_33_66_99),
            )
            .unwrap();
        set_x11_title(
            &xconn,
            win_csd,
            net_wm_name,
            utf8_string,
            "Initial X11 Title",
        );
        xconn.map_window(win_csd).unwrap();
        paint_x11_window(&xconn, win_csd, 320, 200);

        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                if h.outer_host.toplevels.len() < 2 {
                    return false;
                }
                let csd_id = h.outer_host.toplevels[1].wl_surface().id();
                h.outer_host.surfaces.contains_key(&csd_id)
                    && h.outer_host.child_snapshots(&csd_id).len() == 5
                    && h.outer_host.header_snapshot(&csd_id).is_some()
            }),
            "CSD toplevel did not commit main buffer + 5 AdwaitaFrame subsurfaces"
        );
        let csd_toplevel = h.outer_host.toplevels[1].clone();
        let csd_surface = csd_toplevel.wl_surface().clone();
        let csd_id = csd_surface.id();
        let main_w = h.outer_host.surfaces[&csd_id].width;
        let main_h = h.outer_host.surfaces[&csd_id].height;
        assert_eq!(
            h.outer_host.toplevel_geometries.get(&csd_id).copied(),
            Some(Rectangle::new(
                (0, -35).into(),
                (main_w, main_h + 35).into()
            ))
        );
        let toplevel_title = server_compositor::with_states(&csd_surface, |d| {
            d.data_map
                .get::<XdgToplevelSurfaceData>()
                .unwrap()
                .lock()
                .unwrap()
                .title
                .clone()
        });
        assert_eq!(toplevel_title.as_deref(), Some("Initial X11 Title"));

        // 3. Dynamic title change renders into AdwaitaFrame header pixels.
        let initial_header_pixels = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .pixels
            .clone();
        let commits_before_title = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .buffer_commits;
        set_x11_title(
            &xconn,
            win_csd,
            net_wm_name,
            utf8_string,
            "Renamed X11 Title",
        );
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host
                    .header_snapshot(&csd_id)
                    .is_some_and(|s| s.buffer_commits > commits_before_title)
            }),
            "dynamic WM_NAME update did not redraw AdwaitaFrame header"
        );
        let renamed_header_pixels = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .pixels
            .clone();
        assert_ne!(
            renamed_header_pixels, initial_header_pixels,
            "dynamic title change must update rendered header pixels"
        );
        let updated_title = server_compositor::with_states(&csd_surface, |d| {
            d.data_map
                .get::<XdgToplevelSurfaceData>()
                .unwrap()
                .lock()
                .unwrap()
                .title
                .clone()
        });
        assert_eq!(updated_title.as_deref(), Some("Renamed X11 Title"));

        // 4. `ACTIVATED`-only configure on an already-configured toplevel must
        //    update header colors immediately without any X11 repaint or leaked buffers.
        let header_commits_before_deact = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .buffer_commits;
        let main_commits_before_deact = h.outer_host.surfaces[&csd_id].buffer_commits;
        csd_toplevel.with_pending_state(|s| {
            s.states.unset(ServerToplevelState::Activated);
        });
        csd_toplevel.send_configure();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host
                    .header_snapshot(&csd_id)
                    .is_some_and(|s| s.buffer_commits > header_commits_before_deact)
            }),
            "ACTIVATED-off configure did not redraw AdwaitaFrame immediately"
        );
        let inactive_header_pixels = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .pixels
            .clone();
        assert_ne!(
            inactive_header_pixels, renamed_header_pixels,
            "inactive configure must repaint headerbar with inactive colors"
        );
        assert_eq!(
            h.outer_host.surfaces[&csd_id].buffer_commits, main_commits_before_deact,
            "focus-only configure must apply without waiting on an X11 buffer repaint"
        );
        assert_eq!(
            h.outer_host.live_buffers_for_children(&csd_id),
            5,
            "focus-only configure must release old frame wl_buffers"
        );

        let header_commits_before_act = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .buffer_commits;
        csd_toplevel.with_pending_state(|s| {
            s.states.set(ServerToplevelState::Activated);
        });
        csd_toplevel.send_configure();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host
                    .header_snapshot(&csd_id)
                    .is_some_and(|s| s.buffer_commits > header_commits_before_act)
            }),
            "ACTIVATED-on configure did not redraw AdwaitaFrame immediately"
        );
        assert_eq!(
            h.outer_host.header_snapshot(&csd_id).unwrap().pixels,
            renamed_header_pixels,
            "reactivating window must restore active headerbar pixels"
        );

        // 5. Real click timestamps through `PointerHandler::pointer_frame`:
        //    500ms apart -> two `move_request`s; 200ms apart -> `maximize_request`.
        let header_surface = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .surface
            .clone();
        let header_w = f64::from(h.outer_host.header_snapshot(&csd_id).unwrap().width);
        let center_x = header_w / 2.0;
        let ptr = h.outer_seat.get_pointer().unwrap();
        ptr.motion(
            &mut h.outer_host,
            Some((header_surface, (0.0, 0.0).into())),
            &MotionEvent {
                location: (center_x, 17.0).into(),
                serial: SERIAL_COUNTER.next_serial(),
                time: InputTime::from_millis(900),
            },
        );
        ptr.frame(&mut h.outer_host);
        h.pump_once();

        let click_at = |h: &mut LiveHarness, press_ms: u32| {
            let ptr = h.outer_seat.get_pointer().unwrap();
            ptr.button(
                &mut h.outer_host,
                &ButtonEvent {
                    serial: SERIAL_COUNTER.next_serial(),
                    time: InputTime::from_millis(press_ms),
                    button: BTN_LEFT,
                    state: ButtonState::Pressed,
                },
            );
            ptr.frame(&mut h.outer_host);
            h.pump_once();
            ptr.button(
                &mut h.outer_host,
                &ButtonEvent {
                    serial: SERIAL_COUNTER.next_serial(),
                    time: InputTime::from_millis(press_ms + 20),
                    button: BTN_LEFT,
                    state: ButtonState::Released,
                },
            );
            ptr.frame(&mut h.outer_host);
            h.pump_once();
        };

        click_at(&mut h, 1000);
        assert_eq!(h.outer_host.move_requests.len(), 1);
        assert_eq!(h.outer_host.maximize_requests, 0);

        click_at(&mut h, 1500);
        assert_eq!(
            h.outer_host.move_requests.len(),
            2,
            "clicks 500ms apart must both emit Move, not Maximize"
        );
        assert_eq!(h.outer_host.maximize_requests, 0);

        click_at(&mut h, 1700);
        assert_eq!(
            h.outer_host.maximize_requests, 1,
            "clicks 200ms apart must emit Maximize"
        );
        // Double-click again while maximized -> UnMaximize back to normal 5-part frame.
        click_at(&mut h, 1900);
        assert_eq!(h.outer_host.unmaximize_requests, 1);
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.live_buffers_for_children(&csd_id) == 5
            }),
            "unmaximizing must restore all 5 frame subsurfaces"
        );

        // Leave non-button headerbar -> 0 redraws.
        let commits_before_non_btn_leave = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .buffer_commits;
        ptr.motion(
            &mut h.outer_host,
            None,
            &MotionEvent {
                location: (0.0, 0.0).into(),
                serial: SERIAL_COUNTER.next_serial(),
                time: InputTime::from_millis(2100),
            },
        );
        ptr.frame(&mut h.outer_host);
        h.pump_once();
        assert_eq!(
            h.outer_host
                .header_snapshot(&csd_id)
                .unwrap()
                .buffer_commits,
            commits_before_non_btn_leave,
            "leaving non-button headerbar must emit 0 redraws"
        );

        // 6. Button hover-leave cleanup & 100 hover cycles through `WprsState::pointer_frame`
        //    with zero buffer or SlotPool leaks.
        let header_surface = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .surface
            .clone();
        let idle_header = h
            .outer_host
            .header_snapshot(&csd_id)
            .unwrap()
            .pixels
            .clone();
        let button_x = [header_w - 19.0, 18.0]
            .into_iter()
            .find(|&candidate_x| {
                let before = h
                    .outer_host
                    .header_snapshot(&csd_id)
                    .unwrap()
                    .buffer_commits;
                ptr.motion(
                    &mut h.outer_host,
                    Some((header_surface.clone(), (0.0, 0.0).into())),
                    &MotionEvent {
                        location: (candidate_x, 17.0).into(),
                        serial: SERIAL_COUNTER.next_serial(),
                        time: InputTime::from_millis(2200),
                    },
                );
                ptr.frame(&mut h.outer_host);
                h.pump_once();
                let hit = h
                    .outer_host
                    .header_snapshot(&csd_id)
                    .unwrap()
                    .buffer_commits
                    > before;
                ptr.motion(
                    &mut h.outer_host,
                    None,
                    &MotionEvent {
                        location: (0.0, 0.0).into(),
                        serial: SERIAL_COUNTER.next_serial(),
                        time: InputTime::from_millis(2210),
                    },
                );
                ptr.frame(&mut h.outer_host);
                h.pump_once();
                hit
            })
            .expect("headerbar must have a hoverable button");

        assert_eq!(
            h.outer_host.header_snapshot(&csd_id).unwrap().pixels,
            idle_header,
            "leaving hovered button via WprsState must clear hover highlight"
        );

        let mut pool_after_warmup = None;
        let mut peak_live_frame_buffers = 0usize;
        for cycle in 0..100u32 {
            let t = 3000 + cycle * 20;
            ptr.motion(
                &mut h.outer_host,
                Some((header_surface.clone(), (0.0, 0.0).into())),
                &MotionEvent {
                    location: (button_x, 17.0).into(),
                    serial: SERIAL_COUNTER.next_serial(),
                    time: InputTime::from_millis(t),
                },
            );
            ptr.frame(&mut h.outer_host);
            h.pump_once();
            peak_live_frame_buffers =
                peak_live_frame_buffers.max(h.outer_host.live_buffers_for_children(&csd_id));

            ptr.motion(
                &mut h.outer_host,
                None,
                &MotionEvent {
                    location: (0.0, 0.0).into(),
                    serial: SERIAL_COUNTER.next_serial(),
                    time: InputTime::from_millis(t + 10),
                },
            );
            ptr.frame(&mut h.outer_host);
            h.pump_once();
            peak_live_frame_buffers =
                peak_live_frame_buffers.max(h.outer_host.live_buffers_for_children(&csd_id));

            if cycle == 2 {
                pool_after_warmup = Some(h.outer_host.header_snapshot(&csd_id).unwrap().pool_len);
            }
        }
        assert_eq!(
            h.outer_host.live_buffers_for_children(&csd_id),
            5,
            "live frame wl_buffers must stay at 5 after 100 WprsState hover cycles"
        );
        assert!(
            peak_live_frame_buffers <= 10,
            "live frame wl_buffers leaked in WprsState hover loop: peak={peak_live_frame_buffers}"
        );
        assert_eq!(
            Some(h.outer_host.header_snapshot(&csd_id).unwrap().pool_len),
            pool_after_warmup,
            "AdwaitaFrame SlotPool grew across 100 WprsState hover cycles"
        );

        // 7. `scale_factor_changed` via `wl_surface.preferred_buffer_scale(2)`
        //    updates all 5 frame subsurfaces to scale 2 and 2x height immediately.
        csd_surface.preferred_buffer_scale(2);
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host
                    .header_snapshot(&csd_id)
                    .is_some_and(|s| s.buffer_scale == 2 && s.height == 70)
            }),
            "preferred_buffer_scale(2) did not redraw AdwaitaFrame at scale 2"
        );
        for snap in h.outer_host.child_snapshots(&csd_id) {
            assert_eq!(snap.buffer_scale, 2);
        }
        assert_eq!(h.outer_host.live_buffers_for_children(&csd_id), 5);

        // 8. Transient dialog (`Role::SubSurface`) creates decorated `AdwaitaFrame`,
        //    renders dynamic title updates, and responds to `preferred_buffer_scale(2)`.
        let win_dialog = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_dialog,
                root,
                140,
                140,
                220,
                120,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new().background_pixel(0x00_44_88_cc),
            )
            .unwrap();
        xconn
            .change_property32(
                PropMode::REPLACE,
                win_dialog,
                AtomEnum::WM_TRANSIENT_FOR,
                AtomEnum::WINDOW,
                &[win_csd],
            )
            .unwrap();
        set_x11_title(&xconn, win_dialog, net_wm_name, utf8_string, "Dialog One");
        xconn.map_window(win_dialog).unwrap();
        xconn.flush().unwrap();

        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.state.surfaces.values().any(|s| {
                    s.x11_surface
                        .as_ref()
                        .is_some_and(|x| x.window_id() == win_dialog)
                        && matches!(s.role, Some(Role::SubSurface(_)))
                })
            }),
            "transient X11 dialog did not get Role::SubSurface"
        );
        paint_x11_window(&xconn, win_dialog, 220, 120);

        let mut dialog_surface: Option<ServerWlSurface> = None;
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                let candidate = h
                    .outer_host
                    .child_snapshots(&csd_id)
                    .into_iter()
                    .find(|snap| h.outer_host.child_snapshots(&snap.surface.id()).len() == 5)
                    .map(|snap| snap.surface.clone());
                if let Some(surf) = candidate {
                    dialog_surface = Some(surf);
                    true
                } else {
                    false
                }
            }),
            "transient X11 dialog did not materialize as decorated SubSurface with 5 frame parts"
        );
        let dialog_surface = dialog_surface.unwrap();
        let dialog_id = dialog_surface.id();
        let dialog_header_1 = h
            .outer_host
            .header_snapshot(&dialog_id)
            .unwrap()
            .pixels
            .clone();
        let dialog_commits_before = h
            .outer_host
            .header_snapshot(&dialog_id)
            .unwrap()
            .buffer_commits;

        set_x11_title(&xconn, win_dialog, net_wm_name, utf8_string, "Dialog Two");
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host
                    .header_snapshot(&dialog_id)
                    .is_some_and(|s| s.buffer_commits > dialog_commits_before)
            }),
            "dynamic title change on transient SubSurface did not redraw header"
        );
        let dialog_header_2 = h
            .outer_host
            .header_snapshot(&dialog_id)
            .unwrap()
            .pixels
            .clone();
        assert_ne!(
            dialog_header_2, dialog_header_1,
            "dynamic title change on SubSurface must change header pixels"
        );

        dialog_surface.preferred_buffer_scale(2);
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host
                    .header_snapshot(&dialog_id)
                    .is_some_and(|s| s.buffer_scale == 2 && s.height == 70)
            }),
            "preferred_buffer_scale(2) on SubSurface did not update frame scale"
        );
        for snap in h.outer_host.child_snapshots(&dialog_id) {
            assert_eq!(snap.buffer_scale, 2);
        }
    }

    #[test]
    fn test_xwayland_initial_geometry_before_buffer_and_premap_state_wire() {
        let Some((mut h, display_num)) = LiveHarness::spawn(ServerDecoMode::ServerSide) else {
            return;
        };
        let (xconn, screen_num) =
            RustConnection::connect(Some(&format!(":{display_num}"))).unwrap();
        let root = xconn.setup().roots[screen_num].root;
        let net_wm_state = intern_atom(&xconn, b"_NET_WM_STATE");
        let net_wm_state_max_horz = intern_atom(&xconn, b"_NET_WM_STATE_MAXIMIZED_HORZ");
        let net_wm_state_max_vert = intern_atom(&xconn, b"_NET_WM_STATE_MAXIMIZED_VERT");
        let net_wm_state_fullscreen = intern_atom(&xconn, b"_NET_WM_STATE_FULLSCREEN");

        fn find_surface_for_win(
            state: &WprsState,
            win: u32,
        ) -> Option<&crate::xwayland_xdg_shell::XWaylandSurface> {
            state
                .surfaces
                .values()
                .find(|s| s.x11_surface.as_ref().is_some_and(|x| x.window_id() == win))
        }

        // 1a. SSD mode: initial host `configure(0, 0)` arriving before first
        //     buffer commit must preserve `520x288` X11 geometry (not `512x256`).
        let win_ssd = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_ssd,
                root,
                40,
                40,
                520,
                288,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new(),
            )
            .unwrap();
        xconn.map_window(win_ssd).unwrap();
        xconn.flush().unwrap();

        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.toplevels.len() == 1
                    && find_surface_for_win(&h.state, win_ssd).is_some_and(
                        |s| matches!(&s.role, Some(Role::XdgToplevel(tl)) if tl.configured),
                    )
            }),
            "SSD toplevel was not configured"
        );
        {
            let surf = find_surface_for_win(&h.state, win_ssd).unwrap();
            assert!(
                surf.buffer.is_none(),
                "expected initial SSD configure(0, 0) to run before first buffer commit"
            );
            assert_eq!(
                surf.x11_surface.as_ref().unwrap().geometry().size,
                (520, 288).into()
            );
        }
        paint_x11_window(&xconn, win_ssd, 520, 288);
        let ssd_id = h.outer_host.toplevels[0].wl_surface().id();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.surfaces.contains_key(&ssd_id)
            }),
            "SSD toplevel did not commit first buffer"
        );
        assert_eq!(
            (
                h.outer_host.surfaces[&ssd_id].width,
                h.outer_host.surfaces[&ssd_id].height,
            ),
            (520, 288)
        );
        assert_eq!(
            h.outer_host.toplevel_geometries.get(&ssd_id).copied(),
            Some(Rectangle::new((0, 0).into(), (520, 288).into()))
        );

        // 1b. CSD mode: initial host `configure(0, 0)` arriving before first
        //     buffer commit must size both `AdwaitaFrame` and `window_geometry`
        //     for `520x288` (outer `520x323`), not `512x256` (`512x291`).
        h.outer_host.next_decoration_mode = ServerDecoMode::ClientSide;
        let win_csd = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_csd,
                root,
                80,
                80,
                520,
                288,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new(),
            )
            .unwrap();
        xconn.map_window(win_csd).unwrap();
        xconn.flush().unwrap();

        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.toplevels.len() == 2
                    && find_surface_for_win(&h.state, win_csd).is_some_and(
                        |s| matches!(&s.role, Some(Role::XdgToplevel(tl)) if tl.configured),
                    )
            }),
            "CSD toplevel was not configured"
        );
        {
            let surf = find_surface_for_win(&h.state, win_csd).unwrap();
            assert!(
                surf.buffer.is_none(),
                "expected initial CSD configure(0, 0) to run before first buffer commit"
            );
            assert_eq!(
                surf.x11_surface.as_ref().unwrap().geometry().size,
                (520, 288).into()
            );
            let Some(Role::XdgToplevel(tl)) = &surf.role else {
                panic!("expected Role::XdgToplevel");
            };
            assert_eq!(
                tl.frame_size,
                Some((NonZeroU32::new(520).unwrap(), NonZeroU32::new(288).unwrap()))
            );
        }
        paint_x11_window(&xconn, win_csd, 520, 288);
        let csd_id = h.outer_host.toplevels[1].wl_surface().id();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.surfaces.contains_key(&csd_id)
                    && h.outer_host.child_snapshots(&csd_id).len() == 5
                    && h.outer_host.header_snapshot(&csd_id).is_some()
            }),
            "CSD toplevel did not commit main buffer + 5 frame subsurfaces"
        );
        assert_eq!(
            (
                h.outer_host.surfaces[&csd_id].width,
                h.outer_host.surfaces[&csd_id].height,
            ),
            (520, 288)
        );
        assert_eq!(
            h.outer_host.toplevel_geometries.get(&csd_id).copied(),
            Some(Rectangle::new((0, -35).into(), (520, 288 + 35).into()))
        );
        let header = h.outer_host.header_snapshot(&csd_id).unwrap();
        assert_eq!(
            header.width + 2 * header.location.0,
            520,
            "AdwaitaFrame headerbar inner span must match 520px X11 geometry"
        );

        // 2a. Pre-association `_NET_WM_STATE` maximize ClientMessage before map
        //     must be recorded on the `X11Surface` and forwarded via
        //     `xdg_toplevel.set_maximized` on initial commit.
        h.outer_host.next_decoration_mode = ServerDecoMode::ServerSide;
        let win_max = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_max,
                root,
                60,
                60,
                400,
                300,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new(),
            )
            .unwrap();
        send_net_wm_state_client_message(
            &xconn,
            root,
            win_max,
            net_wm_state,
            1, // _NET_WM_STATE_ADD
            net_wm_state_max_vert,
            net_wm_state_max_horz,
        );
        assert!(
            h.wait_until(Duration::from_secs(5), |_| {
                let atoms = net_wm_state_atoms(&xconn, win_max, net_wm_state);
                atoms.contains(&net_wm_state_max_vert) && atoms.contains(&net_wm_state_max_horz)
            }),
            "pre-association maximize ClientMessage was not recorded in _NET_WM_STATE"
        );
        assert!(
            find_surface_for_win(&h.state, win_max).is_none(),
            "unmapped window must not be associated with a wl_surface yet"
        );
        xconn.map_window(win_max).unwrap();
        xconn.flush().unwrap();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.toplevels.len() == 3
                    && find_surface_for_win(&h.state, win_max).is_some_and(
                        |s| matches!(&s.role, Some(Role::XdgToplevel(tl)) if tl.configured),
                    )
            }),
            "pre-maximized toplevel was not configured"
        );
        assert_eq!(
            h.outer_host.maximize_requests, 1,
            "pre-association maximize must emit xdg_toplevel.set_maximized on initial commit"
        );
        assert!(
            find_surface_for_win(&h.state, win_max)
                .unwrap()
                .x11_surface
                .as_ref()
                .unwrap()
                .is_maximized()
        );

        // 2b. Pre-association maximize followed by unmaximize before map must
        //     clear the pending state so `set_maximized` is NOT sent.
        let win_unmax = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_unmax,
                root,
                60,
                60,
                400,
                300,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new(),
            )
            .unwrap();
        send_net_wm_state_client_message(
            &xconn,
            root,
            win_unmax,
            net_wm_state,
            1, // _NET_WM_STATE_ADD
            net_wm_state_max_vert,
            net_wm_state_max_horz,
        );
        assert!(
            h.wait_until(Duration::from_secs(5), |_| {
                let atoms = net_wm_state_atoms(&xconn, win_unmax, net_wm_state);
                atoms.contains(&net_wm_state_max_vert) && atoms.contains(&net_wm_state_max_horz)
            }),
            "pre-association maximize was not recorded before unmaximize"
        );
        send_net_wm_state_client_message(
            &xconn,
            root,
            win_unmax,
            net_wm_state,
            0, // _NET_WM_STATE_REMOVE
            net_wm_state_max_vert,
            net_wm_state_max_horz,
        );
        assert!(
            h.wait_until(Duration::from_secs(5), |_| {
                let atoms = net_wm_state_atoms(&xconn, win_unmax, net_wm_state);
                !atoms.contains(&net_wm_state_max_vert) && !atoms.contains(&net_wm_state_max_horz)
            }),
            "pre-association unmaximize did not clear _NET_WM_STATE"
        );
        xconn.map_window(win_unmax).unwrap();
        xconn.flush().unwrap();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.toplevels.len() == 4
                    && find_surface_for_win(&h.state, win_unmax).is_some_and(
                        |s| matches!(&s.role, Some(Role::XdgToplevel(tl)) if tl.configured),
                    )
            }),
            "unmaximized toplevel was not configured"
        );
        assert_eq!(
            h.outer_host.maximize_requests, 1,
            "pre-association unmaximize must suppress xdg_toplevel.set_maximized"
        );
        assert!(
            !find_surface_for_win(&h.state, win_unmax)
                .unwrap()
                .x11_surface
                .as_ref()
                .unwrap()
                .is_maximized()
        );

        // 2c. Pre-association `_NET_WM_STATE_FULLSCREEN` ClientMessage before
        //     map must emit `xdg_toplevel.set_fullscreen` on initial commit.
        let win_fs = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_fs,
                root,
                60,
                60,
                400,
                300,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new(),
            )
            .unwrap();
        send_net_wm_state_client_message(
            &xconn,
            root,
            win_fs,
            net_wm_state,
            1, // _NET_WM_STATE_ADD
            net_wm_state_fullscreen,
            0,
        );
        assert!(
            h.wait_until(Duration::from_secs(5), |_| {
                net_wm_state_atoms(&xconn, win_fs, net_wm_state).contains(&net_wm_state_fullscreen)
            }),
            "pre-association fullscreen ClientMessage was not recorded in _NET_WM_STATE"
        );
        xconn.map_window(win_fs).unwrap();
        xconn.flush().unwrap();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.toplevels.len() == 5
                    && find_surface_for_win(&h.state, win_fs).is_some_and(
                        |s| matches!(&s.role, Some(Role::XdgToplevel(tl)) if tl.configured),
                    )
            }),
            "pre-fullscreen toplevel was not configured"
        );
        assert_eq!(
            h.outer_host.fullscreen_requests, 1,
            "pre-association fullscreen must emit xdg_toplevel.set_fullscreen on initial commit"
        );
        assert!(
            find_surface_for_win(&h.state, win_fs)
                .unwrap()
                .x11_surface
                .as_ref()
                .unwrap()
                .is_fullscreen()
        );

        // 2d. Pre-association fullscreen followed by unfullscreen before map
        //     must clear the pending state so `set_fullscreen` is NOT sent.
        let win_unfs = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win_unfs,
                root,
                60,
                60,
                400,
                300,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new(),
            )
            .unwrap();
        send_net_wm_state_client_message(
            &xconn,
            root,
            win_unfs,
            net_wm_state,
            1, // _NET_WM_STATE_ADD
            net_wm_state_fullscreen,
            0,
        );
        assert!(
            h.wait_until(Duration::from_secs(5), |_| {
                net_wm_state_atoms(&xconn, win_unfs, net_wm_state)
                    .contains(&net_wm_state_fullscreen)
            }),
            "pre-association fullscreen was not recorded before unfullscreen"
        );
        send_net_wm_state_client_message(
            &xconn,
            root,
            win_unfs,
            net_wm_state,
            0, // _NET_WM_STATE_REMOVE
            net_wm_state_fullscreen,
            0,
        );
        assert!(
            h.wait_until(Duration::from_secs(5), |_| {
                !net_wm_state_atoms(&xconn, win_unfs, net_wm_state)
                    .contains(&net_wm_state_fullscreen)
            }),
            "pre-association unfullscreen did not clear _NET_WM_STATE"
        );
        xconn.map_window(win_unfs).unwrap();
        xconn.flush().unwrap();
        assert!(
            h.wait_until(Duration::from_secs(5), |h| {
                h.outer_host.toplevels.len() == 6
                    && find_surface_for_win(&h.state, win_unfs).is_some_and(
                        |s| matches!(&s.role, Some(Role::XdgToplevel(tl)) if tl.configured),
                    )
            }),
            "unfullscreened toplevel was not configured"
        );
        assert_eq!(
            h.outer_host.fullscreen_requests, 1,
            "pre-association unfullscreen must suppress xdg_toplevel.set_fullscreen"
        );
        assert!(
            !find_surface_for_win(&h.state, win_unfs)
                .unwrap()
                .x11_surface
                .as_ref()
                .unwrap()
                .is_fullscreen()
        );
    }
}

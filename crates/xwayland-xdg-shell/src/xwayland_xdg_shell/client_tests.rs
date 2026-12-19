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

fn apply_frame(
    active: &mut usize,
    back: &mut Option<(usize, Option<Vec<RowBand>>)>,
    slots: &mut Vec<Vec<u8>>,
    released: &[bool],
    frame: &[u8],
    cur_bands: Option<Vec<RowBand>>,
    height: i32,
    stride: usize,
) -> Option<Option<Vec<RowBand>>> {
    let data = BufferPointer::from_slice(frame);
    let mut written = None;
    write_xwayland_swapchain(
        slots,
        active,
        back,
        cur_bands.as_deref(),
        height,
        |_, &slot_idx| released[slot_idx],
        |slots, &slot_idx, bands| {
            assert!(released[slot_idx], "wrote held slot {slot_idx}");
            written = Some(bands.map(ToOwned::to_owned));
            copy_row_bands_or_full(data, bands, stride, &mut slots[slot_idx]);
        },
        |slots, _| {
            let idx = slots.len();
            let mut buf = vec![0u8; frame.len()];
            data.copy_to_nonoverlapping(&mut buf);
            slots.push(buf);
            Ok(idx)
        },
    )
    .unwrap();
    written
}

#[test]
fn test_two_slot_swapchain_ping_pong_accumulation_and_fallback() {
    let width = 8;
    let height = 20;
    let stride = width * 4 + 8; // padded stride (40 bytes/row)
    let byte_len = height as usize * stride;
    let b = |y0, y1| RowBand { y0, y1 };

    let make_frame = |seed: u8| -> Vec<u8> {
        (0..byte_len)
            .map(|i| seed.wrapping_mul(31).wrapping_add(i as u8))
            .collect()
    };

    // Initial full frame in slot 0.
    let mut frame = make_frame(1);
    let mut slots = vec![frame.clone()];
    let mut active = 0usize;
    let mut back: Option<(usize, Option<Vec<RowBand>>)> = None;

    // 1. Compositor holds slot 0 (`released[0] == false`): partial update on
    // rows 2..5 allocates slot 1 via fallback (`back` was `None`) and copies full.
    let f2 = make_frame(2);
    frame[2 * stride..5 * stride].copy_from_slice(&f2[2 * stride..5 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[false],
        &frame,
        Some(vec![b(2, 5)]),
        height,
        stride,
    );
    assert_eq!(written, None);
    assert_eq!(active, 1);
    assert_eq!(slots.len(), 2);
    assert_eq!(slots[active], frame);
    assert_eq!(back, Some((0, Some(vec![b(2, 5)]))));

    // 2. Ping-pong: compositor now holds slot 1 and releases slot 0.
    // Updating rows 10..13 must copy `2..5 ∪ 10..13` into slot 0 so slot 0
    // matches `frame` without missing frame 2's rows!
    let f3 = make_frame(3);
    frame[10 * stride..13 * stride].copy_from_slice(&f3[10 * stride..13 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[true, false],
        &frame,
        Some(vec![b(10, 13)]),
        height,
        stride,
    );
    assert_eq!(written, Some(Some(vec![b(2, 5), b(10, 13)])));
    assert_eq!(active, 0);
    assert_eq!(slots.len(), 2);
    assert_eq!(slots[active], frame);
    assert_eq!(back, Some((1, Some(vec![b(10, 13)]))));

    // 3. In-place reuse of `active` (slot 0 released across two frames) must
    // accumulate both frames' bands into `back_bands` for slot 1.
    let f4 = make_frame(4);
    frame[0..2 * stride].copy_from_slice(&f4[0..2 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[true, false],
        &frame,
        Some(vec![b(0, 2)]),
        height,
        stride,
    );
    assert_eq!(written, Some(Some(vec![b(0, 2)])));
    assert_eq!(active, 0);
    assert_eq!(slots[active], frame);

    let f5 = make_frame(5);
    frame[stride..4 * stride].copy_from_slice(&f5[stride..4 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[true, false],
        &frame,
        Some(vec![b(1, 4)]),
        height,
        stride,
    );
    assert_eq!(written, Some(Some(vec![b(1, 4)])));
    assert_eq!(active, 0);
    assert_eq!(slots[active], frame);
    assert_eq!(back, Some((1, Some(vec![b(0, 4), b(10, 13)]))));

    // Now hold slot 0 and release slot 1: slot 1 catches up `0..4 ∪ 10..13 ∪ 18..20`.
    let f6 = make_frame(6);
    frame[18 * stride..20 * stride].copy_from_slice(&f6[18 * stride..20 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[false, true],
        &frame,
        Some(vec![b(18, 20)]),
        height,
        stride,
    );
    assert_eq!(written, Some(Some(vec![b(0, 4), b(10, 13), b(18, 20)])));
    assert_eq!(active, 1);
    assert_eq!(slots[active], frame);

    // 4. `>= 75%` height promotion (`0..13 ∪ 18..20` covers `15 / 20 == 75%`)
    // promotes `back_bands` to `None`.
    let f7 = make_frame(7);
    frame[0..13 * stride].copy_from_slice(&f7[0..13 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[false, true],
        &frame,
        Some(vec![b(0, 13)]),
        height,
        stride,
    );
    assert_eq!(written, Some(Some(vec![b(0, 13)])));
    assert_eq!(active, 1);
    assert_eq!(back, Some((0, None)));
    assert_eq!(slots[active], frame);

    // 4b. Releasing slot 0 whose history is `None` must full-copy it.
    let f9 = make_frame(9);
    frame[8 * stride..10 * stride].copy_from_slice(&f9[8 * stride..10 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[true, false],
        &frame,
        Some(vec![b(8, 10)]),
        height,
        stride,
    );
    assert_eq!(written, Some(None));
    assert_eq!(active, 0);
    assert_eq!(slots[active], frame);
    assert_eq!(back, Some((1, Some(vec![b(8, 10)]))));

    // 4c. Full-frame (`cur_bands == None`) in-place write resets back history to `None`.
    frame = make_frame(10);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[true, false],
        &frame,
        None,
        height,
        stride,
    );
    assert_eq!(written, Some(None));
    assert_eq!(active, 0);
    assert_eq!(slots[active], frame);
    assert_eq!(back, Some((1, None)));

    // 4d. Swapping to slot 1 after the full-frame write must full-copy it.
    let f11 = make_frame(11);
    frame[3 * stride..4 * stride].copy_from_slice(&f11[3 * stride..4 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[false, true],
        &frame,
        Some(vec![b(3, 4)]),
        height,
        stride,
    );
    assert_eq!(written, Some(None));
    assert_eq!(active, 1);
    assert_eq!(slots[active], frame);

    // 5. Both `active` (1) and `back` (0) held -> allocates 3rd slot (2).
    let f8 = make_frame(8);
    frame[5 * stride..7 * stride].copy_from_slice(&f8[5 * stride..7 * stride]);
    let written = apply_frame(
        &mut active,
        &mut back,
        &mut slots,
        &[false, false],
        &frame,
        Some(vec![b(5, 7)]),
        height,
        stride,
    );
    assert_eq!(written, None);
    assert_eq!(active, 2);
    assert_eq!(slots.len(), 3);
    assert_eq!(slots[active], frame);
    assert_eq!(back, Some((1, Some(vec![b(5, 7)]))));
}

#[test]
fn test_popup_coordinate_roundtrip_and_constraints() {
    // Must allow sliding at screen edges without flipping (which desyncs
    // override-redirect X11 coordinates) or resizing.
    assert!(POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::SlideX));
    assert!(POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::SlideY));
    assert!(!POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::FlipX));
    assert!(!POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::FlipY));
    assert!(!POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::ResizeX));
    assert!(!POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::ResizeY));

    // Asymmetric `frame_offset` catches `.x` vs `.y` axis mix-ups.
    for (popup_loc, parent_loc, frame_offset) in [
        ((660, 340), (560, 240), (0, 0)),
        ((660, 340), (560, 240), (4, 30)),
        ((2100, 120), (1920, 0), (8, 36)),
        ((10, 5), (0, 0), (6, 28)),
    ] {
        let anchor = popup_anchor_point(popup_loc.into(), parent_loc.into(), frame_offset.into());
        assert_eq!(
            anchor,
            (
                popup_loc.0 - parent_loc.0 + frame_offset.0,
                popup_loc.1 - parent_loc.1 + frame_offset.1,
            )
                .into()
        );
        assert_eq!(
            popup_configure_to_x11_loc(
                (anchor.x, anchor.y),
                parent_loc.into(),
                frame_offset.into(),
            ),
            popup_loc.into()
        );

        // A host slide/flip offset must shift X11 root coordinates by the
        // exact same delta.
        let slid = (anchor.x - 45, anchor.y - 120);
        assert_eq!(
            popup_configure_to_x11_loc(slid, parent_loc.into(), frame_offset.into()),
            (popup_loc.0 - 45, popup_loc.1 - 120).into()
        );
    }
}

#[test]
fn test_pointer_global_location_preserves_click_grab_coordinates() {
    let parent_loc = SmithayPoint::<i32, Logical>::from((560, 240));
    let menu_loc = SmithayPoint::<i32, Logical>::from((660, 340));

    // Right-click on parent at local (100, 100) starts ClickGrab at global (660, 340).
    let press_global = pointer_global_location(parent_loc, (100.0, 100.0));
    assert_eq!(press_global, (660.0, 340.0).into());

    // Drag onto override-redirect menu at menu-local (20, 35) while ClickGrab
    // keeps focus on parent: `global - parent_loc` lands at parent-local (120, 135),
    // which Xwayland maps to X11 root (680, 375) == menu-local (20, 35).
    let menu_global = pointer_global_location(menu_loc, (20.0, 35.0));
    assert_eq!(menu_global, (680.0, 375.0).into());
    let delivered_to_parent = menu_global - parent_loc.to_f64();
    assert_eq!(delivered_to_parent, (120.0, 135.0).into());
    assert_eq!(
        delivered_to_parent + parent_loc.to_f64() - menu_loc.to_f64(),
        (20.0, 35.0).into()
    );
}

#[test]
fn test_should_raise_window_on_enter() {
    assert!(!should_raise_window_on_enter(true, false));
    assert!(!should_raise_window_on_enter(true, true));
    assert!(!should_raise_window_on_enter(false, true));
    assert!(should_raise_window_on_enter(false, false));
}

#[test]
fn test_desired_decoration_mode_and_size_hints() {
    use smithay::xwayland::xwm::MwmDecorationsHint;
    use smithay::xwayland::xwm::MwmHints;

    let decorated = MotifDecorationPolicy::from_hints(&MwmHints::default());
    let borderless = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::empty()),
        ..MwmHints::default()
    });
    let border_only = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::BORDER | MwmDecorationsHint::RESIZEH),
        ..MwmHints::default()
    });
    let all_except_title = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::ALL | MwmDecorationsHint::TITLE),
        ..MwmHints::default()
    });

    // Auto: borderless/titleless X11 windows request Client (avoid adding a
    // titlebar on SSD compositors); decorated X11 windows request Server
    // (falling back to AdwaitaFrame if host configures Client).
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::Auto, borderless),
        DecorationMode::Client
    );
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::Auto, border_only),
        DecorationMode::Client
    );
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::Auto, all_except_title),
        DecorationMode::Client
    );
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::Auto, decorated),
        DecorationMode::Server
    );
    // Explicit AlwaysEnabled / AlwaysDisabled both request Client so host
    // SSD never stacks on top of AdwaitaFrame or overrides AlwaysDisabled.
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::AlwaysEnabled, decorated),
        DecorationMode::Client
    );
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::AlwaysEnabled, borderless),
        DecorationMode::Client
    );
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::AlwaysDisabled, decorated),
        DecorationMode::Client
    );
    assert_eq!(
        desired_decoration_mode(DecorationBehavior::AlwaysDisabled, borderless),
        DecorationMode::Client
    );
    assert_eq!(
        window_decorations_for_mode(DecorationMode::Client),
        WindowDecorations::RequestClient
    );
    assert_eq!(
        window_decorations_for_mode(DecorationMode::Server),
        WindowDecorations::RequestServer
    );

    // Size-hint sanitization: negative -> 0, non-zero max < min -> min,
    // zero max stays unbounded (0).
    assert_eq!(sanitize_xdg_size_hints(None, None), (None, None));
    assert_eq!(
        sanitize_xdg_size_hints(Some((320, 240)), Some((1920, 1080))),
        (Some((320, 240)), Some((1920, 1080)))
    );
    assert_eq!(
        sanitize_xdg_size_hints(Some((-10, 200)), Some((150, 100))),
        (Some((0, 200)), Some((150, 200)))
    );
    assert_eq!(
        sanitize_xdg_size_hints(Some((400, 300)), Some((0, 200))),
        (Some((400, 300)), Some((0, 300)))
    );
}

#[test]
fn test_active_selection_source_guard() {
    let mut active: Option<u32> = None;
    assert!(!is_active_source(active.as_ref(), &1, |v| v));
    assert!(!clear_if_active_source(&mut active, &1, |v| v));

    active = Some(1);
    assert!(is_active_source(active.as_ref(), &1, |v| v));
    assert!(!is_active_source(active.as_ref(), &2, |v| v));

    // Superseded source 1 arriving late must not clobber active source 2.
    active = Some(2);
    assert!(!is_active_source(active.as_ref(), &1, |v| v));
    assert!(!clear_if_active_source(&mut active, &1, |v| v));
    assert_eq!(active, Some(2));

    // Cancelling the active source clears it.
    assert!(clear_if_active_source(&mut active, &2, |v| v));
    assert_eq!(active, None);
}

#[test]
fn test_gtk_frame_extents_size_hint_deltas_and_selection_echo_helpers() {
    // Valid _GTK_FRAME_EXTENTS pass through; negative/overflowing collapse to 0.
    assert_eq!(
        validated_gtk_frame_extents(20, 20, 16, 24, 800, 600),
        (20, 20, 16, 24)
    );
    assert_eq!(
        validated_gtk_frame_extents(-5, 10, 0, 4, 100, 100),
        (0, 10, 0, 4)
    );
    assert_eq!(
        validated_gtk_frame_extents(400, 400, 0, 0, 800, 600),
        (0, 0, 0, 0)
    );
    assert_eq!(
        validated_gtk_frame_extents(i32::MAX, 1, 0, 0, 800, 600),
        (0, 0, 0, 0)
    );

    // Zero axes stay unconstrained (0); positive axes shift and clamp to >= 1.
    assert_eq!(
        adjust_xdg_size_hints_delta(Some((400, 0)), Some((400, 300)), 16, 38),
        (Some((416, 0)), Some((416, 338)))
    );
    assert_eq!(
        adjust_xdg_size_hints_delta(Some((10, 20)), Some((10, 20)), -50, -5),
        (Some((1, 15)), Some((1, 15)))
    );

    // Own-source echo detection requires an active uncancelled source with
    // matching MIME set (no fake marker MIME needed).
    let own = normalize_mime_set(&["text/plain;charset=utf-8".to_string()]);
    assert!(is_own_selection_echo(
        true,
        Some(&own),
        &["text/plain;charset=utf-8".to_string()]
    ));
    assert!(!is_own_selection_echo(
        false,
        Some(&own),
        &["text/plain;charset=utf-8".to_string()]
    ));
    assert!(!is_own_selection_echo(
        true,
        Some(&own),
        &["text/html".to_string()]
    ));

    // Legacy STRING is appended when host offers UTF-8/plain text.
    assert_eq!(
        outer_offer_mimes_for_x11(&["text/plain;charset=utf-8".to_string()]),
        vec!["text/plain;charset=utf-8".to_string(), "STRING".to_string()]
    );
    assert_eq!(
        outer_offer_mimes_for_x11(&["image/png".to_string()]),
        vec!["image/png".to_string()]
    );

    assert!(should_grab_popup(Some(WmWindowType::PopupMenu)));
    assert!(should_grab_popup(None));
    assert!(!should_grab_popup(Some(WmWindowType::Tooltip)));
    assert!(!should_grab_popup(Some(WmWindowType::Dnd)));
    assert!(!should_grab_popup(Some(WmWindowType::Notification)));
}

#[test]
fn test_resolve_toplevel_inner_size() {
    let nz = |v: u32| NonZeroU32::new(v).unwrap();
    let identity = |w: NonZeroU32, h: NonZeroU32| (Some(w), Some(h));
    let adwaita_borders =
        |w: NonZeroU32, h: NonZeroU32| (Some(w), NonZeroU32::new(h.get().saturating_sub(35)));
    let symmetric_borders = |w: NonZeroU32, h: NonZeroU32| {
        (
            NonZeroU32::new(w.get().saturating_sub(16)),
            NonZeroU32::new(h.get().saturating_sub(35)),
        )
    };

    // 1. Full `(Some, Some)` configure takes priority over buffer and X11 geometry.
    assert_eq!(
        resolve_toplevel_inner_size(
            (Some(nz(640)), Some(nz(480))),
            Some((320, 200)),
            (520, 288),
            identity,
        ),
        (nz(640), nz(480))
    );
    assert_eq!(
        resolve_toplevel_inner_size(
            (Some(nz(640)), Some(nz(480))),
            Some((320, 200)),
            (520, 288),
            adwaita_borders,
        ),
        (nz(640), nz(445))
    );

    // Border subtraction yielding `<= 0` clamps each axis to `1`.
    assert_eq!(
        resolve_toplevel_inner_size(
            (Some(nz(300)), Some(nz(35))),
            Some((320, 200)),
            (520, 288),
            adwaita_borders,
        ),
        (nz(300), nz(1))
    );
    assert_eq!(
        resolve_toplevel_inner_size(
            (Some(nz(10)), Some(nz(20))),
            Some((320, 200)),
            (520, 288),
            symmetric_borders,
        ),
        (nz(1), nz(1))
    );

    // 2. Partial single-axis configures subtract borders only from the
    //    configured axis and take the unconfigured axis from fallback inner size.
    assert_eq!(
        resolve_toplevel_inner_size(
            (Some(nz(800)), None),
            Some((320, 200)),
            (520, 288),
            symmetric_borders,
        ),
        (nz(784), nz(200))
    );
    assert_eq!(
        resolve_toplevel_inner_size((None, Some(nz(400))), None, (520, 288), adwaita_borders),
        (nz(520), nz(365))
    );
    assert_eq!(
        resolve_toplevel_inner_size((Some(nz(800)), None), None, (0, 0), identity),
        (nz(800), DEFAULT_WINDOW_SIZE.1)
    );
    assert_eq!(
        resolve_toplevel_inner_size((None, Some(nz(20))), None, (520, 288), adwaita_borders),
        (nz(520), nz(1))
    );

    // 3. `(None, None)` uses positive `buffer_metadata` ahead of X11 geometry
    //    without subtracting frame borders.
    assert_eq!(
        resolve_toplevel_inner_size((None, None), Some((320, 200)), (520, 288), |_, _| {
            panic!("subtract_borders must not be called for (None, None) configure")
        }),
        (nz(320), nz(200))
    );

    // 4. `(None, None)` with missing or non-positive `buffer_metadata` falls
    //    back to positive `x11_surface.geometry().size`.
    for invalid_buffer in [
        None,
        Some((0, 200)),
        Some((320, 0)),
        Some((-10, 200)),
        Some((320, -1)),
    ] {
        assert_eq!(
            resolve_toplevel_inner_size((None, None), invalid_buffer, (520, 288), adwaita_borders),
            (nz(520), nz(288))
        );
    }

    // 5. `(None, None)` with no valid buffer and non-positive X11 geometry
    //    falls all the way through to `DEFAULT_WINDOW_SIZE` (`512x256`).
    for invalid_x11 in [(0, 0), (0, 288), (520, 0), (-5, 288), (520, -1)] {
        assert_eq!(
            resolve_toplevel_inner_size((None, None), None, invalid_x11, adwaita_borders),
            DEFAULT_WINDOW_SIZE
        );
        assert_eq!(
            resolve_toplevel_inner_size((None, None), None, invalid_x11, identity),
            DEFAULT_WINDOW_SIZE
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_decoration_move_resize_and_selection_wire() {
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use smithay::input::Seat as ServerSeat;
    use smithay::input::SeatHandler as ServerSeatHandler;
    use smithay::input::SeatState as ServerSeatState;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as ServerDecoMode;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::ResizeEdge as ServerResizeEdge;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as ServerWlSeat;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::utils::Serial as ServerSerial;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler as ServerCompositorHandler;
    use smithay::wayland::compositor::CompositorState as ServerCompositorState;
    use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
    use smithay::wayland::selection::SelectionHandler as ServerSelectionHandler;
    use smithay::wayland::selection::SelectionSource;
    use smithay::wayland::selection::data_device;
    use smithay::wayland::selection::data_device::DataDeviceHandler as ServerDataDeviceHandler;
    use smithay::wayland::selection::data_device::DataDeviceState as ServerDataDeviceState;
    use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
    use smithay::wayland::selection::primary_selection;
    use smithay::wayland::selection::primary_selection::PrimarySelectionHandler as ServerPrimarySelectionHandler;
    use smithay::wayland::selection::primary_selection::PrimarySelectionState as ServerPrimarySelectionState;
    use smithay::wayland::shell::xdg::PopupSurface;
    use smithay::wayland::shell::xdg::PositionerState;
    use smithay::wayland::shell::xdg::ToplevelSurface;
    use smithay::wayland::shell::xdg::XdgShellHandler;
    use smithay::wayland::shell::xdg::XdgShellState;
    use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
    use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
    use smithay::xwayland::xwm::ResizeEdge as X11ResizeEdge;
    use smithay_client_toolkit::data_device_manager::data_device::DataDevice;
    use smithay_client_toolkit::primary_selection::device::PrimarySelectionDevice;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;

    use crate::xwayland_xdg_shell::xwayland::x11_resize_edge_to_xdg;

    #[derive(Default)]
    struct TestClientData {
        compositor_state: CompositorClientState,
    }

    impl ClientData for TestClientData {
        fn initialized(&self, _client_id: ClientId) {}
        fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
    }

    struct TestHostServer {
        compositor_state: ServerCompositorState,
        xdg_shell_state: XdgShellState,
        _xdg_decoration_state: XdgDecorationState,
        seat_state: ServerSeatState<Self>,
        data_device_state: ServerDataDeviceState,
        primary_selection_state: ServerPrimarySelectionState,
        deco_requests: Vec<Option<ServerDecoMode>>,
        move_requests: Vec<u32>,
        resize_requests: Vec<(u32, ServerResizeEdge)>,
        minimize_count: usize,
        selection_events: Vec<(SelectionTarget, bool)>,
        first_toplevel_surface: Option<ServerWlSurface>,
    }

    impl ServerCompositorHandler for TestHostServer {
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
        fn commit(&mut self, _surface: &ServerWlSurface) {}
    }

    impl XdgShellHandler for TestHostServer {
        fn xdg_shell_state(&mut self) -> &mut XdgShellState {
            &mut self.xdg_shell_state
        }
        fn new_toplevel(&mut self, surface: ToplevelSurface) {
            if self.first_toplevel_surface.is_none() {
                self.first_toplevel_surface = Some(surface.wl_surface().clone());
            }
            surface.send_configure();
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
        fn resize_request(
            &mut self,
            _surface: ToplevelSurface,
            _seat: ServerWlSeat,
            serial: ServerSerial,
            edges: ServerResizeEdge,
        ) {
            self.resize_requests.push((u32::from(serial), edges));
        }
        fn minimize_request(&mut self, _surface: ToplevelSurface) {
            self.minimize_count += 1;
        }
    }

    impl XdgDecorationHandler for TestHostServer {
        fn new_decoration(&mut self, _toplevel: ToplevelSurface) {}
        fn request_mode(&mut self, toplevel: ToplevelSurface, mode: ServerDecoMode) {
            self.deco_requests.push(Some(mode));
            toplevel.with_pending_state(|state| {
                state.decoration_mode = Some(mode);
            });
            toplevel.send_configure();
        }
        fn unset_mode(&mut self, _toplevel: ToplevelSurface) {
            self.deco_requests.push(None);
        }
        fn decoration_destroyed(&mut self, _toplevel: ToplevelSurface) {}
    }

    impl ServerSeatHandler for TestHostServer {
        type KeyboardFocus = ServerWlSurface;
        type PointerFocus = ServerWlSurface;
        type TouchFocus = ServerWlSurface;
        fn seat_state(&mut self) -> &mut ServerSeatState<Self> {
            &mut self.seat_state
        }
    }

    impl PointerConstraintsHandler for TestHostServer {}

    impl ServerSelectionHandler for TestHostServer {
        type SelectionUserData = ();
        fn new_selection(
            &mut self,
            ty: SelectionTarget,
            source: Option<SelectionSource>,
            _seat: ServerSeat<Self>,
        ) {
            self.selection_events.push((ty, source.is_some()));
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

    impl ServerDataDeviceHandler for TestHostServer {
        fn data_device_state(&mut self) -> &mut ServerDataDeviceState {
            &mut self.data_device_state
        }
    }
    impl WaylandDndGrabHandler for TestHostServer {}

    impl ServerPrimarySelectionHandler for TestHostServer {
        fn primary_selection_state(&mut self) -> &mut ServerPrimarySelectionState {
            &mut self.primary_selection_state
        }
    }

    smithay::delegate_dispatch2!(TestHostServer);

    struct TestClient {
        registry_state: RegistryState,
        output_state: OutputState,
        seat_state: SeatState,
        data_device_manager: DataDeviceManagerState,
        primary_selection_manager: PrimarySelectionManagerState,
        seat: Option<WlSeat>,
        data_device: Option<DataDevice>,
        primary_device: Option<PrimarySelectionDevice>,
        active_clipboard: Option<CopyPasteSource>,
        active_primary: Option<PrimarySelectionSource>,
        cancelled_clipboard: usize,
        cancelled_primary: usize,
        configured_modes: Vec<DecorationMode>,
    }

    impl OutputHandler for TestClient {
        fn output_state(&mut self) -> &mut OutputState {
            &mut self.output_state
        }
        fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
        fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
        fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
    }

    impl CompositorHandler for TestClient {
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
            _: Transform,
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

    impl WindowHandler for TestClient {
        fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Window) {}
        fn configure(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &Window,
            configure: WindowConfigure,
            _: u32,
        ) {
            self.configured_modes.push(configure.decoration_mode);
        }
    }

    impl SeatHandler for TestClient {
        fn seat_state(&mut self) -> &mut SeatState {
            &mut self.seat_state
        }
        fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat) {}
        fn new_capability(
            &mut self,
            _: &Connection,
            qh: &QueueHandle<Self>,
            seat: WlSeat,
            _: Capability,
        ) {
            if self.seat.is_none() {
                self.data_device = Some(self.data_device_manager.get_data_device(qh, &seat));
                self.primary_device = Some(
                    self.primary_selection_manager
                        .get_selection_device(qh, &seat),
                );
                self.seat = Some(seat);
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

    impl DataDeviceHandler for TestClient {
        fn enter(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlDataDevice,
            _: f64,
            _: f64,
            _: &WlSurface,
        ) {
        }
        fn leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {}
        fn motion(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlDataDevice,
            _: f64,
            _: f64,
        ) {
        }
        fn selection(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {}
        fn drop_performed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {}
    }

    impl DataOfferHandler for TestClient {
        fn source_actions(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &mut DragOffer,
            _: DndAction,
        ) {
        }
        fn selected_action(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &mut DragOffer,
            _: DndAction,
        ) {
        }
    }

    impl DataSourceHandler for TestClient {
        fn accept_mime(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlDataSource,
            _: Option<String>,
        ) {
        }
        fn send_request(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlDataSource,
            _: String,
            _: WritePipe,
        ) {
        }
        fn cancelled(&mut self, _: &Connection, _: &QueueHandle<Self>, source: &WlDataSource) {
            self.cancelled_clipboard += 1;
            clear_if_active_source(&mut self.active_clipboard, source, CopyPasteSource::inner);
        }
        fn dnd_dropped(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}
        fn dnd_finished(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}
        fn action(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &WlDataSource,
            _: DndAction,
        ) {
        }
    }

    impl PrimarySelectionDeviceHandler for TestClient {
        fn selection(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &ZwpPrimarySelectionDeviceV1,
        ) {
        }
    }

    impl PrimarySelectionSourceHandler for TestClient {
        fn send_request(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            _: &ZwpPrimarySelectionSourceV1,
            _: String,
            _: WritePipe,
        ) {
        }
        fn cancelled(
            &mut self,
            _: &Connection,
            _: &QueueHandle<Self>,
            source: &ZwpPrimarySelectionSourceV1,
        ) {
            self.cancelled_primary += 1;
            clear_if_active_source(
                &mut self.active_primary,
                source,
                PrimarySelectionSource::inner,
            );
        }
    }

    impl ProvidesRegistryState for TestClient {
        fn registry(&mut self) -> &mut RegistryState {
            &mut self.registry_state
        }
        registry_handlers![OutputState, SeatState];
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for TestClient {
        fn event(
            _state: &mut Self,
            _proxy: &wl_callback::WlCallback,
            event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                done.store(true, Ordering::Release);
            }
        }
    }

    smithay_client_toolkit::delegate_dispatch2!(TestClient);
    smithay_client_toolkit::delegate_registry!(TestClient);

    let mut display: Display<TestHostServer> = Display::new().unwrap();
    let mut dh = display.handle();
    let mut seat_state = ServerSeatState::new();
    let mut server_seat = seat_state.new_wl_seat(&dh, "seat0");
    let server_kb = server_seat
        .add_keyboard(Default::default(), 200, 25)
        .unwrap();
    let _ptr = server_seat.add_pointer();

    let mut server = TestHostServer {
        compositor_state: ServerCompositorState::new::<TestHostServer>(&dh),
        xdg_shell_state: XdgShellState::new::<TestHostServer>(&dh),
        _xdg_decoration_state: XdgDecorationState::new::<TestHostServer>(&dh),
        seat_state,
        data_device_state: ServerDataDeviceState::new::<TestHostServer>(&dh),
        primary_selection_state: ServerPrimarySelectionState::new::<TestHostServer>(&dh),
        deco_requests: Vec::new(),
        move_requests: Vec::new(),
        resize_requests: Vec::new(),
        minimize_count: 0,
        selection_events: Vec::new(),
        first_toplevel_surface: None,
    };

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    let server_client = dh
        .insert_client(server_sock, Arc::new(TestClientData::default()))
        .unwrap();
    // Give the client data-device & primary-selection focus so set_selection succeeds.
    data_device::set_data_device_focus(&dh, &server_seat, Some(server_client.clone()));
    primary_selection::set_primary_focus(&dh, &server_seat, Some(server_client));

    let conn = Connection::from_socket(client_sock).unwrap();
    // Dispatch server in a scoped thread just for `registry_queue_init`,
    // then drive both sides synchronously on the test thread.
    let (globals, mut queue): (_, EventQueue<TestClient>) = std::thread::scope(|s| {
        let h = s.spawn(|| registry_queue_init::<TestClient>(&conn).unwrap());
        loop {
            display.dispatch_clients(&mut server).unwrap();
            display.flush_clients().unwrap();
            if h.is_finished() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        h.join().unwrap()
    });
    let qh = queue.handle();

    let compositor = CompositorState::bind(&globals, &qh).unwrap();
    let xdg_shell = XdgShell::bind(&globals, &qh).unwrap();
    let mut client = TestClient {
        registry_state: RegistryState::new(&globals),
        output_state: OutputState::new(&globals, &qh),
        seat_state: SeatState::new(&globals, &qh),
        data_device_manager: DataDeviceManagerState::bind(&globals, &qh).unwrap(),
        primary_selection_manager: PrimarySelectionManagerState::bind(&globals, &qh).unwrap(),
        seat: None,
        data_device: None,
        primary_device: None,
        active_clipboard: None,
        active_primary: None,
        cancelled_clipboard: 0,
        cancelled_primary: 0,
        configured_modes: Vec::new(),
    };

    let roundtrip = |display: &mut Display<TestHostServer>,
                     server: &mut TestHostServer,
                     conn: &Connection,
                     queue: &mut EventQueue<TestClient>,
                     client: &mut TestClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(client).unwrap();
        }
    };

    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let seat = client.seat.clone().expect("seat advertised");

    // 1. Decoration mode requests: Auto+borderless -> ClientSide, Auto+decorated -> ServerSide,
    //    dynamic toggle ServerSide -> ClientSide.
    let borderless_policy = MotifDecorationPolicy::from_hints(&smithay::xwayland::xwm::MwmHints {
        decorations: Some(smithay::xwayland::xwm::MwmDecorationsHint::empty()),
        ..Default::default()
    });
    let decorated_policy =
        MotifDecorationPolicy::from_hints(&smithay::xwayland::xwm::MwmHints::default());
    let csd_surf = compositor.create_surface(&qh);
    let csd_win = xdg_shell.create_window(
        csd_surf,
        window_decorations_for_mode(desired_decoration_mode(
            DecorationBehavior::Auto,
            borderless_policy,
        )),
        &qh,
    );
    csd_win.commit();

    let ssd_surf = compositor.create_surface(&qh);
    let ssd_win = xdg_shell.create_window(
        ssd_surf,
        window_decorations_for_mode(desired_decoration_mode(
            DecorationBehavior::Auto,
            decorated_policy,
        )),
        &qh,
    );
    ssd_win.commit();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    assert_eq!(
        server.deco_requests,
        vec![
            Some(ServerDecoMode::ClientSide),
            Some(ServerDecoMode::ServerSide),
        ]
    );

    ssd_win.request_decoration_mode(Some(DecorationMode::Client));
    ssd_win.commit();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(
        server.deco_requests,
        vec![
            Some(ServerDecoMode::ClientSide),
            Some(ServerDecoMode::ServerSide),
            Some(ServerDecoMode::ClientSide),
        ]
    );

    // 2. Interactive move, minimize, and resize for all 8 X11ResizeEdge variants.
    csd_win.move_(&seat, 101);
    csd_win.set_minimized();
    let all_edges = [
        (X11ResizeEdge::Top, ServerResizeEdge::Top),
        (X11ResizeEdge::Bottom, ServerResizeEdge::Bottom),
        (X11ResizeEdge::Left, ServerResizeEdge::Left),
        (X11ResizeEdge::Right, ServerResizeEdge::Right),
        (X11ResizeEdge::TopLeft, ServerResizeEdge::TopLeft),
        (X11ResizeEdge::TopRight, ServerResizeEdge::TopRight),
        (X11ResizeEdge::BottomLeft, ServerResizeEdge::BottomLeft),
        (X11ResizeEdge::BottomRight, ServerResizeEdge::BottomRight),
    ];
    for (idx, &(x11_edge, _)) in all_edges.iter().enumerate() {
        csd_win.resize(&seat, 200 + idx as u32, x11_resize_edge_to_xdg(x11_edge));
    }
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    assert_eq!(server.move_requests, vec![101]);
    assert_eq!(server.minimize_count, 1);
    let expected_resizes: Vec<(u32, ServerResizeEdge)> = all_edges
        .iter()
        .enumerate()
        .map(|(idx, &(_, srv_edge))| (200 + idx as u32, srv_edge))
        .collect();
    assert_eq!(server.resize_requests, expected_resizes);

    // 3. Clipboard & Primary selection: superseding source does NOT clear
    //    the newer active source on stale `cancelled`, and `unset_selection`
    //    clears the compositor selection.
    let focus_surf = server
        .first_toplevel_surface
        .clone()
        .expect("toplevel surface created");
    server_kb.set_focus(&mut server, Some(focus_surf), SERIAL_COUNTER.next_serial());
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    let clip_s1 = client
        .data_device_manager
        .create_copy_paste_source(&qh, ["text/plain"]);
    clip_s1.set_selection(client.data_device.as_ref().unwrap(), 301);
    client.active_clipboard = Some(clip_s1);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    let clip_s2 = client
        .data_device_manager
        .create_copy_paste_source(&qh, ["text/plain;charset=utf-8"]);
    clip_s2.set_selection(client.data_device.as_ref().unwrap(), 302);
    // Keep `old_clip_s1` alive long enough to receive its `cancelled` event on wire.
    let old_clip_s1 = client.active_clipboard.replace(clip_s2);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(client.cancelled_clipboard, 1);
    assert!(
        client.active_clipboard.is_some(),
        "stale cancelled event must not clear active clipboard source"
    );
    drop(old_clip_s1);

    // Now clear selection (matching `XwmHandler::cleared_selection`).
    if let Some(source) = client.active_clipboard.take() {
        client.data_device.as_ref().unwrap().unset_selection(303);
        drop(source);
    }
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    // Same wire check for Primary selection.
    let prim_s1 = client
        .primary_selection_manager
        .create_selection_source(&qh, ["text/plain"]);
    prim_s1.set_selection(client.primary_device.as_ref().unwrap(), 401);
    client.active_primary = Some(prim_s1);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    let prim_s2 = client
        .primary_selection_manager
        .create_selection_source(&qh, ["text/plain;charset=utf-8"]);
    prim_s2.set_selection(client.primary_device.as_ref().unwrap(), 402);
    let old_prim_s1 = client.active_primary.replace(prim_s2);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(client.cancelled_primary, 1);
    assert!(
        client.active_primary.is_some(),
        "stale cancelled event must not clear active primary source"
    );
    drop(old_prim_s1);

    if let Some(source) = client.active_primary.take() {
        client.primary_device.as_ref().unwrap().unset_selection(403);
        drop(source);
    }
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    assert_eq!(
        server.selection_events,
        vec![
            (SelectionTarget::Clipboard, true),
            (SelectionTarget::Clipboard, true),
            (SelectionTarget::Clipboard, false),
            (SelectionTarget::Primary, true),
            (SelectionTarget::Primary, true),
            (SelectionTarget::Primary, false),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_selection_focus_ordering_missed_leave_and_clear_wire() {
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use smithay::input::SeatHandler as ServerSeatHandler;
    use smithay::input::SeatState as ServerSeatState;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1 as ClientPrimaryManager;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1 as client_primary_device;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1 as ClientPrimaryDevice;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1 as client_primary_offer;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1 as ClientPrimaryOffer;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler as ServerCompositorHandler;
    use smithay::wayland::compositor::CompositorState as ServerCompositorState;
    use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
    use smithay::wayland::selection::SelectionHandler as ServerSelectionHandler;
    use smithay::wayland::selection::data_device;
    use smithay::wayland::selection::data_device::DataDeviceHandler as ServerDataDeviceHandler;
    use smithay::wayland::selection::data_device::DataDeviceState as ServerDataDeviceState;
    use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
    use smithay::wayland::selection::primary_selection;
    use smithay::wayland::selection::primary_selection::PrimarySelectionHandler as ServerPrimarySelectionHandler;
    use smithay::wayland::selection::primary_selection::PrimarySelectionState as ServerPrimarySelectionState;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
    use smithay_client_toolkit::reexports::client::event_created_child;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor as ClientCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device as client_data_device;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice as ClientDataDevice;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::WlDataDeviceManager as ClientDataDeviceManager;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_offer as client_data_offer;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_offer::WlDataOffer as ClientDataOffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_keyboard as client_keyboard;
    use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard as ClientKeyboard;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientSeat;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientSurface;

    #[derive(Default)]
    struct TestClientData {
        compositor_state: CompositorClientState,
    }

    impl ClientData for TestClientData {
        fn initialized(&self, _client_id: ClientId) {}
        fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
    }

    struct WireServer {
        compositor_state: ServerCompositorState,
        seat_state: ServerSeatState<Self>,
        data_device_state: ServerDataDeviceState,
        primary_selection_state: ServerPrimarySelectionState,
        surfaces: Vec<ServerWlSurface>,
    }

    impl ServerCompositorHandler for WireServer {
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
        fn new_surface(&mut self, surface: &ServerWlSurface) {
            self.surfaces.push(surface.clone());
        }
        fn commit(&mut self, _surface: &ServerWlSurface) {}
    }

    impl ServerSeatHandler for WireServer {
        type KeyboardFocus = ServerWlSurface;
        type PointerFocus = ServerWlSurface;
        type TouchFocus = ServerWlSurface;
        fn seat_state(&mut self) -> &mut ServerSeatState<Self> {
            &mut self.seat_state
        }
    }

    impl PointerConstraintsHandler for WireServer {}
    impl ServerSelectionHandler for WireServer {
        type SelectionUserData = ();
    }
    impl ServerDataDeviceHandler for WireServer {
        fn data_device_state(&mut self) -> &mut ServerDataDeviceState {
            &mut self.data_device_state
        }
    }
    impl WaylandDndGrabHandler for WireServer {}
    impl ServerPrimarySelectionHandler for WireServer {
        fn primary_selection_state(&mut self) -> &mut ServerPrimarySelectionState {
            &mut self.primary_selection_state
        }
    }

    smithay::delegate_dispatch2!(WireServer);

    #[derive(Debug, Eq, PartialEq)]
    enum WireEvent {
        DataOfferMime(String),
        DataDeviceSelection(bool),
        PrimaryOfferMime(String),
        PrimarySelection(bool),
        KeyboardEnter(ClientObjectId),
        KeyboardLeave(ClientObjectId),
    }

    #[derive(Default)]
    struct WireClient {
        compositor: Option<ClientCompositor>,
        seat: Option<ClientSeat>,
        data_device_manager: Option<ClientDataDeviceManager>,
        primary_manager: Option<ClientPrimaryManager>,
        events: Vec<WireEvent>,
    }

    impl Dispatch<WlRegistry, ()> for WireClient {
        fn event(
            state: &mut Self,
            registry: &WlRegistry,
            event: wl_registry::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(registry.bind(name, version.min(5), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind(name, version.min(8), qh, ()));
                    },
                    "wl_data_device_manager" => {
                        state.data_device_manager =
                            Some(registry.bind(name, version.min(3), qh, ()));
                    },
                    "zwp_primary_selection_device_manager_v1" => {
                        state.primary_manager = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &wl_callback::WlCallback,
            _event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            done.store(true, Ordering::Release);
        }
    }

    impl Dispatch<ClientCompositor, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientCompositor,
            _event: <ClientCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientSurface, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientSurface,
            _event: <ClientSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientSeat, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientSeat,
            _event: <ClientSeat as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientDataDeviceManager, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientDataDeviceManager,
            _event: <ClientDataDeviceManager as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientPrimaryManager, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientPrimaryManager,
            _event: <ClientPrimaryManager as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientKeyboard, ()> for WireClient {
        fn event(
            state: &mut Self,
            _proxy: &ClientKeyboard,
            event: client_keyboard::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                client_keyboard::Event::Enter { surface, .. } => {
                    state.events.push(WireEvent::KeyboardEnter(surface.id()));
                },
                client_keyboard::Event::Leave { surface, .. } => {
                    state.events.push(WireEvent::KeyboardLeave(surface.id()));
                },
                _ => {},
            }
        }
    }

    impl Dispatch<ClientDataOffer, ()> for WireClient {
        fn event(
            state: &mut Self,
            _proxy: &ClientDataOffer,
            event: client_data_offer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_data_offer::Event::Offer { mime_type } = event {
                state.events.push(WireEvent::DataOfferMime(mime_type));
            }
        }
    }

    impl Dispatch<ClientDataDevice, ()> for WireClient {
        event_created_child!(WireClient, ClientDataDevice, [
            client_data_device::EVT_DATA_OFFER_OPCODE => (ClientDataOffer, ()),
        ]);

        fn event(
            state: &mut Self,
            _proxy: &ClientDataDevice,
            event: client_data_device::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_data_device::Event::Selection { id } = event {
                state
                    .events
                    .push(WireEvent::DataDeviceSelection(id.is_some()));
            }
        }
    }

    impl Dispatch<ClientPrimaryOffer, ()> for WireClient {
        fn event(
            state: &mut Self,
            _proxy: &ClientPrimaryOffer,
            event: client_primary_offer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_primary_offer::Event::Offer { mime_type } = event {
                state.events.push(WireEvent::PrimaryOfferMime(mime_type));
            }
        }
    }

    impl Dispatch<ClientPrimaryDevice, ()> for WireClient {
        event_created_child!(WireClient, ClientPrimaryDevice, [
            client_primary_device::EVT_DATA_OFFER_OPCODE => (ClientPrimaryOffer, ()),
        ]);

        fn event(
            state: &mut Self,
            _proxy: &ClientPrimaryDevice,
            event: client_primary_device::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_primary_device::Event::Selection { id } = event {
                state.events.push(WireEvent::PrimarySelection(id.is_some()));
            }
        }
    }

    let mut display: Display<WireServer> = Display::new().unwrap();
    let mut dh = display.handle();
    let mut seat_state = ServerSeatState::new();
    let mut server_seat = seat_state.new_wl_seat(&dh, "seat0");
    let server_kb = server_seat
        .add_keyboard(Default::default(), 200, 25)
        .unwrap();
    let mut server = WireServer {
        compositor_state: ServerCompositorState::new::<WireServer>(&dh),
        seat_state,
        data_device_state: ServerDataDeviceState::new::<WireServer>(&dh),
        primary_selection_state: ServerPrimarySelectionState::new::<WireServer>(&dh),
        surfaces: Vec::new(),
    };

    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    let server_client = dh
        .insert_client(srv_sock, Arc::new(TestClientData::default()))
        .unwrap();
    let conn = Connection::from_socket(cli_sock).unwrap();
    let mut queue: EventQueue<WireClient> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut client = WireClient::default();

    let roundtrip = |display: &mut Display<WireServer>,
                     server: &mut WireServer,
                     conn: &Connection,
                     queue: &mut EventQueue<WireClient>,
                     client: &mut WireClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(client).unwrap();
        }
    };

    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let seat = client.seat.clone().unwrap();
    let _kbd = seat.get_keyboard(&qh, ());
    let _dd = client
        .data_device_manager
        .as_ref()
        .unwrap()
        .get_data_device(&seat, &qh, ());
    let _pd = client
        .primary_manager
        .as_ref()
        .unwrap()
        .get_device(&seat, &qh, ());
    let s1 = client.compositor.as_ref().unwrap().create_surface(&qh, ());
    let s2 = client.compositor.as_ref().unwrap().create_surface(&qh, ());
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(server.surfaces.len(), 2);
    let srv_s1 = server.surfaces[0].clone();
    let srv_s2 = server.surfaces[1].clone();

    // 1. Seed clipboard + primary selections while unfocused: client receives
    //    nothing yet, then receives BOTH selections strictly before enter.
    client.events.clear();
    data_device::set_data_device_selection(
        &dh,
        &server_seat,
        vec!["text/plain;charset=utf-8".to_string()],
        (),
    );
    primary_selection::set_primary_selection(
        &dh,
        &server_seat,
        vec!["text/x-primary".to_string()],
        (),
    );
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert!(
        client.events.is_empty(),
        "Unfocused client must not receive selections before enter: {:?}",
        client.events,
    );

    focus_seat_with_selection(
        &dh,
        &server_seat,
        &mut server,
        &server_kb,
        srv_s1.clone(),
        server_client.clone(),
        |_| Ok(()),
    )
    .unwrap();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let clip1 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataDeviceSelection(true))
        .expect("wl_data_device.selection missing on enter.");
    let prim1 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimarySelection(true))
        .expect("zwp_primary_selection_device_v1.selection missing on enter.");
    let enter1 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::KeyboardEnter(s1.id()))
        .expect("wl_keyboard.enter missing for surface 1.");
    assert!(
        clip1 < enter1 && prim1 < enter1,
        "Selections must arrive strictly before wl_keyboard.enter: {:?}",
        client.events,
    );

    // 2. Missed `Leave` -> enter on second surface of the SAME client: fresh
    //    clipboard + primary selections arrive strictly before enter.
    client.events.clear();
    focus_seat_with_selection(
        &dh,
        &server_seat,
        &mut server,
        &server_kb,
        srv_s2,
        server_client.clone(),
        |_| Ok(()),
    )
    .unwrap();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let clip2 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataDeviceSelection(true))
        .expect("Missed-leave enter must re-send wl_data_device.selection.");
    let prim2 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimarySelection(true))
        .expect("Missed-leave enter must re-send primary selection.");
    let enter2 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::KeyboardEnter(s2.id()))
        .expect("wl_keyboard.enter missing for surface 2.");
    assert!(
        clip2 < enter2 && prim2 < enter2,
        "Missed-leave selections must arrive strictly before wl_keyboard.enter: {:?}",
        client.events,
    );

    // 3. `unmapped_window` clears focus via `clear_seat_focus_and_selection`:
    //    selection updates while unfocused are NOT pushed, and re-entering
    //    delivers the updated offers strictly before `wl_keyboard.enter`.
    clear_seat_focus_and_selection(&dh, &server_seat, &mut server);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    client.events.clear();

    data_device::set_data_device_selection(&dh, &server_seat, vec!["text/html".to_string()], ());
    primary_selection::set_primary_selection(
        &dh,
        &server_seat,
        vec!["text/x-primary-v2".to_string()],
        (),
    );
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert!(
        client.events.is_empty(),
        "Cleared focus must suppress selection pushes while unfocused: {:?}",
        client.events,
    );

    focus_seat_with_selection(
        &dh,
        &server_seat,
        &mut server,
        &server_kb,
        srv_s1,
        server_client,
        |_| Ok(()),
    )
    .unwrap();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let clip_mime3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataOfferMime("text/html".to_string()))
        .expect("Updated clipboard MIME missing on re-enter.");
    let clip3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataDeviceSelection(true))
        .expect("Updated wl_data_device.selection missing on re-enter.");
    let prim_mime3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimaryOfferMime("text/x-primary-v2".to_string()))
        .expect("Updated primary MIME missing on re-enter.");
    let prim3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimarySelection(true))
        .expect("Updated primary selection missing on re-enter.");
    let enter3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::KeyboardEnter(s1.id()))
        .expect("wl_keyboard.enter missing on re-enter.");
    assert!(
        clip_mime3 < clip3 && clip3 < enter3 && prim_mime3 < prim3 && prim3 < enter3,
        "Updated selections must arrive strictly before wl_keyboard.enter after unmap clear: {:?}",
        client.events,
    );
}

#[test]
#[cfg(not(miri))]
fn test_xwayland_enter_missed_leave_unmap_and_missing_primary_selection_live_wire() {
    use std::os::unix::net::UnixStream;
    use std::process::Stdio;
    use std::sync::Mutex;
    use std::time::Duration;
    use std::time::Instant;

    use calloop::EventLoop;
    use calloop::Interest;
    use calloop::Mode;
    use calloop::PostAction;
    use calloop::generic::Generic;
    use smithay::input::Seat as ServerSeat;
    use smithay::input::SeatHandler as ServerSeatHandler;
    use smithay::input::SeatState as ServerSeatState;
    use smithay::output::Mode as OutputMode;
    use smithay::output::Output;
    use smithay::output::PhysicalProperties;
    use smithay::output::Scale as OutputScale;
    use smithay::output::Subpixel;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::Resource;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as ServerWlSeat;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::utils::Serial as ServerSerial;
    use smithay::utils::Transform as ServerTransform;
    use smithay::wayland::buffer::BufferHandler as ServerBufferHandler;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler as ServerCompositorHandler;
    use smithay::wayland::compositor::CompositorState as ServerCompositorState;
    use smithay::wayland::output::OutputHandler as ServerOutputHandler;
    use smithay::wayland::output::OutputManagerState;
    use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
    use smithay::wayland::selection::SelectionHandler as ServerSelectionHandler;
    use smithay::wayland::selection::data_device::DataDeviceHandler as ServerDataDeviceHandler;
    use smithay::wayland::selection::data_device::DataDeviceState as ServerDataDeviceState;
    use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
    use smithay::wayland::shell::xdg::PopupSurface;
    use smithay::wayland::shell::xdg::PositionerState;
    use smithay::wayland::shell::xdg::ToplevelSurface;
    use smithay::wayland::shell::xdg::XdgShellHandler;
    use smithay::wayland::shell::xdg::XdgShellState;
    use smithay::wayland::shm::ShmHandler as ServerShmHandler;
    use smithay::wayland::shm::ShmState as ServerShmState;
    use smithay::xwayland::X11Wm;
    use smithay::xwayland::XWayland;
    use smithay::xwayland::XWaylandEvent;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use x11rb::connection::Connection as X11Connection;
    use x11rb::protocol::xproto::ConnectionExt as XprotoExt;
    use x11rb::protocol::xproto::CreateWindowAux;
    use x11rb::protocol::xproto::WindowClass;

    #[derive(Default)]
    struct TestClientData {
        compositor_state: CompositorClientState,
    }

    impl ClientData for TestClientData {
        fn initialized(&self, _client_id: ClientId) {}
        fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
    }

    /// Minimal outer host WITHOUT `zwp_primary_selection_device_manager_v1`.
    struct OuterHostNoPrimary {
        compositor_state: ServerCompositorState,
        shm_state: ServerShmState,
        xdg_shell_state: XdgShellState,
        seat_state: ServerSeatState<Self>,
        data_device_state: ServerDataDeviceState,
        _output_manager_state: OutputManagerState,
        _output: Output,
        toplevel_surfaces: Vec<ServerWlSurface>,
    }

    impl ServerCompositorHandler for OuterHostNoPrimary {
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
        fn commit(&mut self, _surface: &ServerWlSurface) {}
    }
    impl ServerBufferHandler for OuterHostNoPrimary {
        fn buffer_destroyed(
            &mut self,
            _buffer: &smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer,
        ) {
        }
    }
    impl ServerShmHandler for OuterHostNoPrimary {
        fn shm_state(&self) -> &ServerShmState {
            &self.shm_state
        }
    }
    impl ServerOutputHandler for OuterHostNoPrimary {}
    impl XdgShellHandler for OuterHostNoPrimary {
        fn xdg_shell_state(&mut self) -> &mut XdgShellState {
            &mut self.xdg_shell_state
        }
        fn new_toplevel(&mut self, surface: ToplevelSurface) {
            self.toplevel_surfaces.push(surface.wl_surface().clone());
            surface.send_configure();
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
    }
    impl ServerSeatHandler for OuterHostNoPrimary {
        type KeyboardFocus = ServerWlSurface;
        type PointerFocus = ServerWlSurface;
        type TouchFocus = ServerWlSurface;
        fn seat_state(&mut self) -> &mut ServerSeatState<Self> {
            &mut self.seat_state
        }
    }
    impl PointerConstraintsHandler for OuterHostNoPrimary {}
    impl ServerSelectionHandler for OuterHostNoPrimary {
        type SelectionUserData = ();
    }
    impl ServerDataDeviceHandler for OuterHostNoPrimary {
        fn data_device_state(&mut self) -> &mut ServerDataDeviceState {
            &mut self.data_device_state
        }
    }
    impl WaylandDndGrabHandler for OuterHostNoPrimary {}

    smithay::delegate_dispatch2!(OuterHostNoPrimary);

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
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
        Err(err) => panic!("Failed to spawn Xwayland: {err}"),
    };

    let mut outer_display: Display<OuterHostNoPrimary> = Display::new().unwrap();
    let mut odh = outer_display.handle();
    let mut seat_state = ServerSeatState::new();
    let mut outer_seat: ServerSeat<OuterHostNoPrimary> = seat_state.new_wl_seat(&odh, "outer0");
    let outer_kb = outer_seat
        .add_keyboard(Default::default(), 200, 25)
        .unwrap();
    let _outer_ptr = outer_seat.add_pointer();
    let output_manager_state = OutputManagerState::new_with_xdg_output::<OuterHostNoPrimary>(&odh);
    let output = Output::new(
        "OUTER-1".to_string(),
        PhysicalProperties {
            size: (600, 340).into(),
            subpixel: Subpixel::HorizontalRgb,
            make: "Test".to_string(),
            model: "Outer".to_string(),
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
    let _output_global = output.create_global::<OuterHostNoPrimary>(&odh);

    let mut outer_host = OuterHostNoPrimary {
        compositor_state: ServerCompositorState::new::<OuterHostNoPrimary>(&odh),
        shm_state: ServerShmState::new::<OuterHostNoPrimary>(&odh, Vec::new()),
        xdg_shell_state: XdgShellState::new::<OuterHostNoPrimary>(&odh),
        seat_state,
        data_device_state: ServerDataDeviceState::new::<OuterHostNoPrimary>(&odh),
        _output_manager_state: output_manager_state,
        _output: output,
        toplevel_surfaces: Vec::new(),
    };

    let (outer_srv_sock, outer_cli_sock) = UnixStream::pair().unwrap();
    let outer_client = odh
        .insert_client(outer_srv_sock, Arc::new(TestClientData::default()))
        .unwrap();
    let outer_conn = Connection::from_socket(outer_cli_sock).unwrap();

    let (globals, mut outer_queue): (_, EventQueue<WprsState>) = std::thread::scope(|s| {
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

    let mut event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
    let mut state = WprsState::new_for_test(
        inner_display.handle(),
        globals,
        outer_queue.handle(),
        outer_conn.clone(),
        event_loop.handle(),
        DecorationBehavior::Auto,
    )
    .unwrap();

    // Outer host omitted `zwp_primary_selection_device_manager_v1`: client
    // initialization must succeed cleanly with `None`.
    assert!(
        state
            .client_state()
            .unwrap()
            .primary_selection_manager_state
            .is_none(),
        "primary_selection_manager_state must be None when outer host lacks the global.",
    );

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
            XWaylandEvent::Error => data.on_xwayland_error(),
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

    fn pump_until(
        event_loop: &mut EventLoop<'static, WprsState>,
        outer_display: &mut Display<OuterHostNoPrimary>,
        outer_host: &mut OuterHostNoPrimary,
        outer_conn: &Connection,
        outer_queue: &mut EventQueue<WprsState>,
        state: &mut WprsState,
        timeout: Duration,
        mut pred: impl FnMut(&OuterHostNoPrimary, &WprsState) -> bool,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            let _ = outer_conn.flush();
            outer_display.dispatch_clients(outer_host).unwrap();
            outer_display.flush_clients().unwrap();
            if let Some(guard) = outer_queue.prepare_read() {
                let _ = guard.read();
            }
            outer_queue.dispatch_pending(state).unwrap();
            let _ = outer_conn.flush();
            event_loop
                .dispatch(Some(Duration::from_millis(5)), state)
                .unwrap();
            if pred(outer_host, state) {
                return true;
            }
        }
        false
    }

    assert!(pump_until(
        &mut event_loop,
        &mut outer_display,
        &mut outer_host,
        &outer_conn,
        &mut outer_queue,
        &mut state,
        Duration::from_secs(8),
        |_, s| {
            ready_display.lock().unwrap().is_some()
                && !s.compositor_state.outputs.is_empty()
                && s.client_state()
                    .is_some_and(|cs| cs.seat_objects.iter().any(|seat| seat.keyboard.is_some()))
        },
    ));
    let display_num = ready_display.lock().unwrap().unwrap();
    let display_name = format!(":{display_num}");
    let (x11_conn, screen_num) = x11rb::connect(Some(&display_name)).unwrap();
    let root = x11_conn.setup().roots[screen_num].root;

    let create_and_map = |x: i16| -> u32 {
        let win = x11_conn.generate_id().unwrap();
        x11_conn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win,
                root,
                x,
                40,
                200,
                150,
                0,
                WindowClass::INPUT_OUTPUT,
                x11rb::COPY_FROM_PARENT,
                &CreateWindowAux::new(),
            )
            .unwrap();
        x11_conn.map_window(win).unwrap();
        x11_conn.flush().unwrap();
        win
    };

    let win1 = create_and_map(20);
    let win2 = create_and_map(260);
    let win3 = create_and_map(500);
    assert!(pump_until(
        &mut event_loop,
        &mut outer_display,
        &mut outer_host,
        &outer_conn,
        &mut outer_queue,
        &mut state,
        Duration::from_secs(8),
        |host, s| {
            host.toplevel_surfaces.len() >= 3
                && [win1, win2, win3].iter().all(|&win| {
                    s.surfaces.values().any(|surf| {
                        surf.x11_surface
                            .as_ref()
                            .is_some_and(|x| x.window_id() == win && x.wl_surface().is_some())
                            && surf.role.is_some()
                    })
                })
        },
    ));

    let outer_surface_for_win = |host: &OuterHostNoPrimary, s: &WprsState, win: u32| {
        let inner_id = s
            .surfaces
            .iter()
            .find_map(|(id, surf)| {
                surf.x11_surface
                    .as_ref()
                    .is_some_and(|x| x.window_id() == win)
                    .then(|| id.clone())
            })
            .expect("X11 window surface missing.");
        let outer_id = s
            .surface_bimap
            .get_by_left(&inner_id)
            .expect("Outer surface ID missing.")
            .protocol_id();
        host.toplevel_surfaces
            .iter()
            .find(|surf| surf.id().protocol_id() == outer_id)
            .cloned()
            .expect("Outer host WlSurface missing.")
    };

    let outer_s1 = outer_surface_for_win(&outer_host, &state, win1);
    let outer_s2 = outer_surface_for_win(&outer_host, &state, win2);
    let outer_s3 = outer_surface_for_win(&outer_host, &state, win3);

    // 1. Enter `win1` via `KeyboardHandler::enter`.
    outer_kb.set_focus(
        &mut outer_host,
        Some(outer_s1),
        SERIAL_COUNTER.next_serial(),
    );
    assert!(pump_until(
        &mut event_loop,
        &mut outer_display,
        &mut outer_host,
        &outer_conn,
        &mut outer_queue,
        &mut state,
        Duration::from_secs(5),
        |_, s| {
            s.compositor_state
                .seat
                .get_keyboard()
                .and_then(|kbd| kbd.current_focus())
                .is_some_and(|f| f.window_id() == win1)
        },
    ));

    // 2. Missed `Leave` -> send raw `wl_keyboard.enter` on `win2` directly
    //    without a preceding `wl_keyboard.leave`: focus transitions cleanly to `win2`.
    let enter_serial = u32::from(SERIAL_COUNTER.next_serial());
    for kbd in outer_kb.client_keyboards(&outer_client) {
        kbd.enter(enter_serial, &outer_s2, Vec::new());
    }
    assert!(pump_until(
        &mut event_loop,
        &mut outer_display,
        &mut outer_host,
        &outer_conn,
        &mut outer_queue,
        &mut state,
        Duration::from_secs(5),
        |_, s| {
            s.compositor_state
                .seat
                .get_keyboard()
                .and_then(|kbd| kbd.current_focus())
                .is_some_and(|f| f.window_id() == win2)
        },
    ));

    // 3. Unmapping an unrelated unfocused window (`win1`) must NOT clear
    //    `win2`'s keyboard focus.
    x11_conn.unmap_window(win1).unwrap();
    x11_conn.flush().unwrap();
    assert!(pump_until(
        &mut event_loop,
        &mut outer_display,
        &mut outer_host,
        &outer_conn,
        &mut outer_queue,
        &mut state,
        Duration::from_secs(5),
        |_, s| {
            !s.surfaces.values().any(|surf| {
                surf.x11_surface
                    .as_ref()
                    .is_some_and(|x| x.window_id() == win1)
            })
        },
    ));
    assert_eq!(
        state
            .compositor_state
            .seat
            .get_keyboard()
            .and_then(|kbd| kbd.current_focus())
            .map(|f| f.window_id()),
        Some(win2),
        "Unmapping an unrelated window must preserve focused window.",
    );

    // 4. Unmapping the focused window (`win2`) triggers `XwmHandler::unmapped_window`,
    //    clearing keyboard + selection focus, and a subsequent enter on `win3`
    //    cleanly restores focus.
    x11_conn.unmap_window(win2).unwrap();
    x11_conn.flush().unwrap();
    assert!(pump_until(
        &mut event_loop,
        &mut outer_display,
        &mut outer_host,
        &outer_conn,
        &mut outer_queue,
        &mut state,
        Duration::from_secs(5),
        |_, s| {
            s.compositor_state
                .seat
                .get_keyboard()
                .and_then(|kbd| kbd.current_focus())
                .is_none()
        },
    ));

    outer_kb.set_focus(
        &mut outer_host,
        Some(outer_s3),
        SERIAL_COUNTER.next_serial(),
    );
    assert!(pump_until(
        &mut event_loop,
        &mut outer_display,
        &mut outer_host,
        &outer_conn,
        &mut outer_queue,
        &mut state,
        Duration::from_secs(5),
        |_, s| {
            s.compositor_state
                .seat
                .get_keyboard()
                .and_then(|kbd| kbd.current_focus())
                .is_some_and(|f| f.window_id() == win3)
        },
    ));
}

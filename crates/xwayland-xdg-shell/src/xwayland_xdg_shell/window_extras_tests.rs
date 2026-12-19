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

#[test]
fn activation_serial_gating_requires_active_focus_and_matching_pid() {
    assert!(should_attach_activation_serial(Some(100), Some(100), true));
    assert!(!should_attach_activation_serial(Some(101), Some(100), true));
    assert!(!should_attach_activation_serial(
        Some(100),
        Some(100),
        false
    ));
    assert!(!should_attach_activation_serial(None, Some(100), true));
    assert!(!should_attach_activation_serial(Some(100), None, true));
    assert!(!should_attach_activation_serial(None, None, true));
}

#[test]
fn activation_token_validation_rejects_empty_controls_and_oversized() {
    assert_eq!(validate_activation_token("tok-123"), Some("tok-123"));
    assert_eq!(validate_activation_token(""), None);
    assert_eq!(validate_activation_token("abc\0def"), None);
    assert_eq!(validate_activation_token("abc\ndef"), None);
    let max_ok = "a".repeat(MAX_WAYLAND_METADATA_BYTES);
    assert_eq!(validate_activation_token(&max_ok), Some(max_ok.as_str()));
    let too_long = "a".repeat(MAX_WAYLAND_METADATA_BYTES + 1);
    assert_eq!(validate_activation_token(&too_long), None);
}

#[test]
fn argb_premul_and_net_wm_icon_parser_handle_edge_cases() {
    assert_eq!(argb_unpremul_to_premul(0x00FF_8040), 0);
    assert_eq!(argb_unpremul_to_premul(0xFF11_2233), 0xFF11_2233);
    assert_eq!(argb_unpremul_to_premul(0x80FF_0000), 0x8080_0000);

    // Overflow / truncation / zero dimensions return None without panicking.
    assert_eq!(parse_best_net_wm_icon(&[], None), None);
    assert_eq!(parse_best_net_wm_icon(&[0, 16, 0], None), None);
    assert_eq!(parse_best_net_wm_icon(&[u32::MAX, u32::MAX, 0], None), None);
    assert_eq!(parse_best_net_wm_icon(&[4, 4, 0xFFFF_FFFF], None), None);

    // Non-square and oversized frames are skipped; picks smallest >= target.
    let mut words = Vec::new();
    // 2x1 non-square (skipped)
    words.extend_from_slice(&[2, 1, 1, 2]);
    // 2x2 square (too small relative to target 4)
    words.extend_from_slice(&[2, 2, 0xFF01_0101, 0xFF01_0101, 0xFF01_0101, 0xFF01_0101]);
    // 4x4 square (exact match for target 4)
    words.extend_from_slice(&[4, 4]);
    words.resize(words.len() + 16, 0x80FF_0000);
    // 8x8 square (larger than target 4)
    words.extend_from_slice(&[8, 8]);
    words.resize(words.len() + 64, 0xFF00_FF00);

    let parsed = parse_best_net_wm_icon(&words, Some(&[4])).unwrap();
    assert_eq!(parsed.size, 4);
    assert_eq!(parsed.argb8888.len(), 64);
    assert_eq!(
        u32::from_ne_bytes(parsed.argb8888[0..4].try_into().unwrap()),
        0x8080_0000
    );

    // Without preferred sizes (default 128), picks largest available (8x8).
    let parsed_default = parse_best_net_wm_icon(&words, None).unwrap();
    assert_eq!(parsed_default.size, 8);
    assert_ne!(parsed.digest, parsed_default.digest);

    // Respects 64-frame cap: a 65th larger frame is ignored.
    let mut many = Vec::new();
    for _ in 0..MAX_NET_WM_ICON_FRAMES {
        many.extend_from_slice(&[1, 1, 0xFFFF_FFFF]);
    }
    many.extend_from_slice(&[2, 2, 0, 0, 0, 0]);
    assert_eq!(parse_best_net_wm_icon(&many, None).unwrap().size, 1);
}

#[test]
fn alpha_modifier_planner_normalizes_full_opacity() {
    assert_eq!(
        plan_alpha_modifier_update(None, None),
        AlphaModifierAction::Noop
    );
    assert_eq!(
        plan_alpha_modifier_update(None, Some(u32::MAX)),
        AlphaModifierAction::Noop
    );
    assert_eq!(
        plan_alpha_modifier_update(None, Some(0x8000_0000)),
        AlphaModifierAction::SetMultiplier(0x8000_0000)
    );
    assert_eq!(
        plan_alpha_modifier_update(Some(0x8000_0000), Some(0x8000_0000)),
        AlphaModifierAction::Noop
    );
    assert_eq!(
        plan_alpha_modifier_update(Some(0x8000_0000), Some(u32::MAX)),
        AlphaModifierAction::DestroySurface
    );
    assert_eq!(
        plan_alpha_modifier_update(Some(0x8000_0000), None),
        AlphaModifierAction::DestroySurface
    );
}

#[test]
fn cursor_name_mapping_prioritizes_primary_names_and_downgrades_v2() {
    assert_eq!(xcursor_name_to_wp_shape("", 2), None);
    assert_eq!(xcursor_name_to_wp_shape("custom_cursor_42", 2), None);
    assert_eq!(
        xcursor_name_to_wp_shape("left_ptr", 2),
        Some(WpCursorShape::Default)
    );
    assert_eq!(
        xcursor_name_to_wp_shape("xterm", 2),
        Some(WpCursorShape::Text)
    );
    assert_eq!(
        xcursor_name_to_wp_shape("hand2", 2),
        Some(WpCursorShape::Pointer)
    );
    assert_eq!(
        xcursor_name_to_wp_shape("copy", 2),
        Some(WpCursorShape::Copy)
    );
    assert_eq!(
        xcursor_name_to_wp_shape("move", 2),
        Some(WpCursorShape::Move)
    );
    assert_eq!(
        xcursor_name_to_wp_shape("dnd-ask", 2),
        Some(WpCursorShape::DndAsk)
    );
    assert_eq!(
        xcursor_name_to_wp_shape("dnd-ask", 1),
        Some(WpCursorShape::Copy)
    );
    assert_eq!(
        cursor_icon_to_wp_shape(CursorIcon::AllResize, 1),
        WpCursorShape::Move
    );
}

#[cfg(not(miri))]
mod wire_tests {
    use smithay::input::SeatHandler;
    use smithay::input::pointer::CursorImageStatus;
    use smithay::input::pointer::CursorImageSurfaceData;
    use smithay::wayland::compositor;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
    use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as WpCursorShape;
    use smithay_client_toolkit::seat::pointer::CursorIcon;

    use crate::xwayland_xdg_shell::proxy_test_harness::BridgeHarness;
    use crate::xwayland_xdg_shell::proxy_test_harness::HostEvent;
    use crate::xwayland_xdg_shell::proxy_test_harness::TestHostConfig;
    use crate::xwayland_xdg_shell::window_extras::sync_surface_alpha_modifier;

    #[derive(Default)]
    struct MiniInner {
        compositor: Option<WlCompositor>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for MiniInner {
        fn event(
            state: &mut Self,
            reg: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
                && interface == "wl_compositor"
            {
                state.compositor = Some(reg.bind(name, version.min(6), qh, ()));
            }
        }
    }

    impl Dispatch<WlCompositor, ()> for MiniInner {
        fn event(
            _: &mut Self,
            _: &WlCompositor,
            _: <WlCompositor as Proxy>::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlSurface, ()> for MiniInner {
        fn event(
            _: &mut Self,
            _: &WlSurface,
            _: <WlSurface as Proxy>::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    fn connect(
        h: &mut BridgeHarness,
    ) -> (
        Connection,
        smithay_client_toolkit::reexports::client::EventQueue<MiniInner>,
        MiniInner,
        wl_registry::WlRegistry,
    ) {
        let sock = h.connect_inner_socket(true);
        let conn = Connection::from_socket(sock).unwrap();
        let mut queue = conn.new_event_queue::<MiniInner>();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());
        let mut data = MiniInner::default();
        h.pump(&conn, &mut queue, &mut data);
        (conn, queue, data, reg)
    }

    #[test]
    fn wire_xdg_activation_urgency_and_disconnect_cleanup() {
        let mut h = BridgeHarness::new(TestHostConfig::all_commit1());
        let (conn, mut queue, mut data, _r) = connect(&mut h);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let (_s, comp_id, outer_pid) =
            h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);

        // Serial-less urgency request (no set_serial/set_surface sent).
        h.state
            .request_surface_activation(&comp_id, Some(42), Some("app.demo".to_string()), false);
        h.sync_outer();
        assert_eq!(h.outer_host.activation_tokens.len(), 1);
        assert!(
            !h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::ActivationTokenSetSerial { .. }))
        );
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::ActivationTokenSetAppId { app_id, .. } if app_id == "app.demo"
        )));

        h.outer_host.activation_tokens[0].done("urgent-tok".to_string());
        h.sync_outer();
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::ActivationActivate { token, surface }
                if token == "urgent-tok" && *surface == outer_pid
        )));

        // Pending token is destroyed before outer surface on disconnect.
        h.state
            .request_surface_activation(&comp_id, Some(42), None, false);
        h.sync_outer();
        h.outer_host.events.clear();
        h.disconnect_outer();
        let tok_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::ActivationTokenDestroy(_)))
            .unwrap();
        let surf_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceDestroy(pid) if *pid == outer_pid))
            .unwrap();
        assert!(tok_d < surf_d);
    }

    #[test]
    fn wire_toplevel_icon_and_alpha_modifier_drop_order() {
        let mut h = BridgeHarness::new(TestHostConfig::all_commit1());
        let (conn, mut queue, mut data, _r) = connect(&mut h);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let (_s, comp_id, _) = h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        let outer_pid = h.attach_outer_surface_to(&comp_id, true);
        h.sync_outer();

        // Set 2x2 icon, verify dedup, then clear, then re-set for teardown check.
        let words = [2, 2, 0xFFFF_0000, 0xFF00_FF00, 0xFF00_00FF, 0x80FF_FFFF];
        h.state
            .sync_toplevel_icon_from_words(&comp_id, Some(&words));
        h.state
            .sync_toplevel_icon_from_words(&comp_id, Some(&words));
        h.sync_outer();
        assert_eq!(
            h.outer_host
                .events
                .iter()
                .filter(|e| matches!(e, HostEvent::IconCreate(_)))
                .count(),
            1
        );
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::IconSet { icon: Some(_), .. }))
        );

        h.state.sync_toplevel_icon_from_words(&comp_id, None);
        h.sync_outer();
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::IconSet { icon: None, .. }))
        );

        h.state
            .sync_toplevel_icon_from_words(&comp_id, Some(&words));
        // Attach alpha modifier multiplier.
        {
            let cs = &h.state.outer.as_ref().unwrap().client_state;
            let xws = h.state.surfaces.get_mut(&comp_id).unwrap();
            let surf = smithay_client_toolkit::shell::WaylandSurface::wl_surface(xws).clone();
            assert!(sync_surface_alpha_modifier(
                &mut xws.alpha_modifier,
                &mut xws.applied_alpha_multiplier,
                Some(0x4000_0000),
                &surf,
                cs.alpha_modifier_manager.as_ref(),
                &cs.qh,
            ));
        }
        h.sync_outer();
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::AlphaSetMultiplier {
                factor: 0x4000_0000,
                ..
            }
        )));

        // On disconnect: alpha_modifier, icon, buffer, toplevel all destroy before wl_surface.
        h.outer_host.events.clear();
        h.disconnect_outer();
        let alpha_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::AlphaSurfaceDestroy(_)))
            .unwrap();
        let icon_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::IconDestroy(_)))
            .unwrap();
        let buf_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::BufferDestroy(_)))
            .unwrap();
        let top_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::ToplevelDestroy(_)))
            .unwrap();
        let surf_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceDestroy(pid) if *pid == outer_pid))
            .unwrap();
        assert!(alpha_d < surf_d);
        assert!(icon_d < buf_d && buf_d < top_d && top_d < surf_d);
    }

    #[test]
    fn wire_cursor_shape_and_bitmap_fallback() {
        let mut h = BridgeHarness::new(TestHostConfig::all_commit1());
        let (conn, mut queue, mut data, _r) = connect(&mut h);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let (_s, comp_id, _) = h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        let inner_srv = h.state.compositor_surface_from_id(&comp_id).unwrap();
        compositor::with_states(&inner_srv, |sd| {
            sd.data_map
                .insert_if_missing_threadsafe(CursorImageSurfaceData::default);
        });
        h.state.expect_client_state_mut().last_enter_serial = 123;
        let seat = h.state.compositor_state.seat.clone();

        // Known XFixes name -> wp_cursor_shape_device_v1.set_shape (no wl_pointer.set_cursor).
        h.state.compositor_state.test_cursor_name_override = Some("xterm".to_string());
        h.state
            .cursor_image(&seat, CursorImageStatus::Surface(inner_srv.clone()));
        h.sync_outer();
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::CursorShapeSet {
                serial: 123,
                shape,
            } if *shape == WpCursorShape::Text as u32
        )));
        assert!(
            !h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::PointerSetCursor { .. }))
        );

        // Unknown XFixes name -> bitmap wl_pointer.set_cursor fallback.
        h.outer_host.events.clear();
        h.state.compositor_state.test_cursor_name_override = Some("totally_custom".to_string());
        h.state
            .cursor_image(&seat, CursorImageStatus::Surface(inner_srv));
        h.sync_outer();
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::PointerSetCursor {
                serial: 123,
                surface: Some(_),
                ..
            }
        )));

        // Named cursor uses wp_cursor_shape_device_v1.
        h.outer_host.events.clear();
        h.state
            .cursor_image(&seat, CursorImageStatus::Named(CursorIcon::Pointer));
        h.sync_outer();
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::CursorShapeSet {
                serial: 123,
                shape,
            } if *shape == WpCursorShape::Pointer as u32
        )));
    }
}

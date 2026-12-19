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
use crate::xwayland_xdg_shell::shape::x11_shape_input_region;
use crate::xwayland_xdg_shell::xsettings::PortalFontSettings;
use crate::xwayland_xdg_shell::xsettings::XftSettings;

#[test]
fn viewport_request_and_commit_validation() {
    assert_eq!(validate_set_source(-1.0, -1.0, -1.0, -1.0), Ok(None));
    assert_eq!(
        validate_set_source(0.0, 1.5, 10.0, 20.0),
        Ok(Some((0.0, 1.5, 10.0, 20.0)))
    );
    assert_eq!(
        validate_set_source(-1.0, 0.0, 10.0, 10.0),
        Err(ViewportBadValue)
    );
    assert_eq!(
        validate_set_source(0.0, 0.0, 0.0, 10.0),
        Err(ViewportBadValue)
    );
    assert_eq!(
        validate_set_source(0.0, 0.0, f64::NAN, 10.0),
        Err(ViewportBadValue)
    );

    assert_eq!(validate_set_destination(-1, -1), Ok(None));
    assert_eq!(validate_set_destination(100, 50), Ok(Some((100, 50))));
    assert_eq!(validate_set_destination(-1, 50), Err(ViewportBadValue));
    assert_eq!(validate_set_destination(0, 50), Err(ViewportBadValue));

    let vp_ok = InnerViewportState {
        src: Some((0.0, 0.0, 50.0, 40.0)),
        dst: None,
    };
    assert_eq!(
        validate_committed_viewport(&vp_ok, 100, 80, 2, SctkTransform::Normal),
        Ok(())
    );
    // Out of bounds after buffer_scale=2 (max 50x40).
    let vp_oob = InnerViewportState {
        src: Some((1.0, 0.0, 50.0, 40.0)),
        dst: None,
    };
    assert_eq!(
        validate_committed_viewport(&vp_oob, 100, 80, 2, SctkTransform::Normal),
        Err(ViewportCommitError::OutOfBuffer)
    );
    // Non-integer src width/height without dst triggers BadSize.
    let vp_bad_size = InnerViewportState {
        src: Some((0.0, 0.0, 10.5, 10.0)),
        dst: None,
    };
    assert_eq!(
        validate_committed_viewport(&vp_bad_size, 100, 100, 1, SctkTransform::Normal),
        Err(ViewportCommitError::BadSize)
    );
    // Non-integer src is valid when dst is set.
    let vp_with_dst = InnerViewportState {
        src: Some((0.0, 0.0, 10.5, 10.0)),
        dst: Some((20, 20)),
    };
    assert_eq!(
        validate_committed_viewport(&vp_with_dst, 100, 100, 1, SctkTransform::Normal),
        Ok(())
    );
    // 90-degree rotation swaps buffer dimensions.
    let vp_rot = InnerViewportState {
        src: Some((0.0, 0.0, 40.0, 100.0)),
        dst: None,
    };
    assert_eq!(
        validate_committed_viewport(&vp_rot, 100, 40, 1, SctkTransform::_90),
        Ok(())
    );
}

#[test]
fn effective_outer_viewport_and_fractional_scales() {
    let empty = InnerViewportState::default();
    // At 1.0x with empty inner viewport, no outer viewport is allocated.
    assert_eq!(
        compute_effective_outer_viewport(
            &empty,
            Some((300, 200)),
            1,
            SctkTransform::Normal,
            1.0,
            true
        ),
        (None, Some((300, 200)))
    );
    // Odd-pixel buffer at 2.0x uses viewport destination without requiring divisibility.
    assert_eq!(
        compute_effective_outer_viewport(
            &empty,
            Some((300, 201)),
            1,
            SctkTransform::Normal,
            2.0,
            true
        ),
        (
            Some(EffectiveOuterViewport {
                src: None,
                dst: Some((150, 101)),
            }),
            Some((150, 101))
        )
    );
    // 1.25x and 1.5x downscaling.
    assert_eq!(
        compute_effective_outer_viewport(
            &empty,
            Some((250, 125)),
            1,
            SctkTransform::Normal,
            1.25,
            true
        )
        .1,
        Some((200, 100))
    );
    assert_eq!(
        compute_effective_outer_viewport(
            &empty,
            Some((300, 150)),
            1,
            SctkTransform::Normal,
            1.5,
            true
        )
        .1,
        Some((200, 100))
    );
    // Inner viewport src is multiplied by buffer_scale when outer switches to buffer_scale=1.
    let inner = InnerViewportState {
        src: Some((10.0, 20.0, 100.0, 80.0)),
        dst: Some((150, 120)),
    };
    assert_eq!(
        compute_effective_outer_viewport(
            &inner,
            Some((400, 400)),
            2,
            SctkTransform::Normal,
            1.5,
            true
        ),
        (
            Some(EffectiveOuterViewport {
                src: Some((20.0, 40.0, 200.0, 160.0)),
                dst: Some((100, 80)),
            }),
            Some((100, 80))
        )
    );
    // Without outer viewporter, no outer viewport is returned even if client_scale > 1.
    assert_eq!(
        compute_effective_outer_viewport(
            &empty,
            Some((300, 200)),
            1,
            SctkTransform::Normal,
            2.0,
            false
        ),
        (None, Some((300, 200)))
    );
}

#[test]
fn global_client_scale_avoids_flapping_and_requires_viewporter() {
    let mut frac = HashMap::new();
    frac.insert(1, 1.25);
    frac.insert(2, 1.5);
    // Without viewporter -> always 1.0.
    assert_eq!(
        select_global_client_scale([(1, 2.0), (2, 2.0)], &frac, [2.0], false),
        1.0
    );
    // With mixed-DPI outputs (1.25 and 1.5), chooses consistent max (1.5), ignoring straddling surface.
    assert_eq!(
        select_global_client_scale([(1, 2.0), (2, 2.0)], &frac, [1.25], true),
        1.5
    );
    // Falls back to unattached surface fractional scales only when no outputs exist.
    assert_eq!(
        select_global_client_scale(std::iter::empty(), &HashMap::new(), [1.25, 1.5], true),
        1.5
    );
}

#[test]
fn xsettings_and_shape_input_region_avoid_double_scaling() {
    let s1 = XftSettings::resolve(&PortalFontSettings::default(), 1.0);
    assert_eq!(
        (s1.gdk_scale, s1.dpi_1024, s1.gdk_unscaled_dpi_1024),
        (1, 98_304, 98_304)
    );

    let s125 = XftSettings::resolve(&PortalFontSettings::default(), 1.25);
    assert_eq!(
        (s125.gdk_scale, s125.dpi_1024, s125.gdk_unscaled_dpi_1024),
        (1, 122_880, 122_880)
    );

    let s15 = XftSettings::resolve(&PortalFontSettings::default(), 1.5);
    assert_eq!(
        (s15.gdk_scale, s15.dpi_1024, s15.gdk_unscaled_dpi_1024),
        (1, 147_456, 147_456)
    );

    // At 2.0x: Gdk/WindowScalingFactor=2 and Gdk/UnscaledDPI=96*1024 (NOT 192*1024!).
    let s2 = XftSettings::resolve(&PortalFontSettings::default(), 2.0);
    assert_eq!(
        (s2.gdk_scale, s2.dpi_1024, s2.gdk_unscaled_dpi_1024),
        (2, 196_608, 98_304)
    );

    // At 2.5x: Gdk/WindowScalingFactor=2 and Gdk/UnscaledDPI=96*1.25*1024=122_880.
    let s25 = XftSettings::resolve(&PortalFontSettings::default(), 2.5);
    assert_eq!(
        (s25.gdk_scale, s25.dpi_1024, s25.gdk_unscaled_dpi_1024),
        (2, 245_760, 122_880)
    );

    // Fractional 1.5x shape input region rounds outward (floor start, ceil end).
    let rect = x11rb::protocol::xproto::Rectangle {
        x: 3,
        y: 4,
        width: 15,
        height: 10,
    };
    let region = x11_shape_input_region(Some(&[rect]), None, 1.5).unwrap();
    assert_eq!(region.rects().len(), 1);
    let r = region.rects()[0].rect;
    assert_eq!((r.loc.x, r.loc.y, r.size.w, r.size.h), (2, 2, 10, 8));
}

#[cfg(not(miri))]
mod wire_tests {
    use std::collections::HashMap;
    use std::fs::File;
    use std::io::Write;
    use std::os::fd::AsFd;

    use smithay::reexports::wayland_server::Resource as SrvResource;
    use smithay::wayland::compositor::CompositorHandler as _;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool::WlShmPool;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
    use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
    use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;

    use crate::xwayland_xdg_shell::client::Role;
    use crate::xwayland_xdg_shell::proxy_test_harness::BridgeHarness;
    use crate::xwayland_xdg_shell::proxy_test_harness::HostEvent;
    use crate::xwayland_xdg_shell::proxy_test_harness::TestHostConfig;

    #[derive(Default)]
    struct InnerVpState {
        globals: HashMap<u32, String>,
        compositor: Option<WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        viewporter: Option<WpViewporter>,
    }

    impl InnerVpState {
        fn has_global(&self, name: &str) -> bool {
            self.globals.values().any(|g| g == name)
        }
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for InnerVpState {
        fn event(
            state: &mut Self,
            reg: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                } => {
                    state.globals.insert(name, interface.clone());
                    match interface.as_str() {
                        "wl_compositor" if state.compositor.is_none() => {
                            state.compositor = Some(reg.bind(name, version.min(6), qh, ()));
                        },
                        "wl_shm" if state.shm.is_none() => {
                            state.shm = Some(reg.bind(name, 1, qh, ()));
                        },
                        "wp_viewporter" => {
                            state.viewporter = Some(reg.bind(name, 1, qh, ()));
                        },
                        _ => {},
                    }
                },
                wl_registry::Event::GlobalRemove { name } => {
                    let _ = state.globals.remove(&name);
                },
                _ => {},
            }
        }
    }

    macro_rules! noop {
        ($t:ty) => {
            impl Dispatch<$t, ()> for InnerVpState {
                fn event(
                    _: &mut Self,
                    _: &$t,
                    _: <$t as Proxy>::Event,
                    _: &(),
                    _: &Connection,
                    _: &QueueHandle<Self>,
                ) {
                }
            }
        };
    }
    noop!(WlCompositor);
    noop!(WlSurface);
    noop!(wl_shm::WlShm);
    noop!(WlShmPool);
    noop!(WlBuffer);
    noop!(WpViewporter);
    noop!(WpViewport);

    fn connect(
        h: &mut BridgeHarness,
    ) -> (
        Connection,
        smithay_client_toolkit::reexports::client::EventQueue<InnerVpState>,
        InnerVpState,
        wl_registry::WlRegistry,
    ) {
        let sock = h.connect_inner_socket(true);
        let conn = Connection::from_socket(sock).unwrap();
        let mut queue = conn.new_event_queue::<InnerVpState>();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());
        let mut data = InnerVpState::default();
        h.pump(&conn, &mut queue, &mut data);
        (conn, queue, data, reg)
    }

    fn make_shm_buffer(
        shm: &wl_shm::WlShm,
        w: i32,
        h: i32,
        qh: &QueueHandle<InnerVpState>,
    ) -> (File, WlShmPool, WlBuffer) {
        let len = (w * h * 4) as usize;
        let path = std::env::temp_dir().join(format!(
            "wprs-vp-test-{}-{w}x{h}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let _ = std::fs::remove_file(&path);
        file.write_all(&vec![0xFFu8; len]).unwrap();
        let pool = shm.create_pool(file.as_fd(), len as i32, qh, ());
        let buf = pool.create_buffer(0, w, h, w * 4, wl_shm::Format::Argb8888, qh, ());
        (file, pool, buf)
    }

    #[test]
    fn wire_viewporter_gating_fractional_scale_and_reconnect() {
        // Without outer wp_viewporter, inner wp_viewporter is absent and client_scale stays 1.0 even on 2x output.
        let mut cfg_no_vp = TestHostConfig::minimal();
        cfg_no_vp.output_scales = vec![2];
        let mut h = BridgeHarness::new(cfg_no_vp);
        let (conn, mut queue, mut data, reg) = connect(&mut h);
        assert!(!data.has_global("wp_viewporter"));
        assert!((h.state.compositor_state.xwayland_client_scale() - 1.0).abs() < 1e-6);

        // Reconnect with wp_viewporter and 0 outputs: cached scale-2 output is
        // intentionally retained across a zero-output reconnect, so client_scale
        // advances to 2.0 and wp_viewporter is advertised.
        let mut cfg_vp = TestHostConfig::minimal();
        cfg_vp.viewporter = true;
        cfg_vp.fractional_scale = true;
        h.reconnect_outer(cfg_vp.clone());
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.has_global("wp_viewporter"));
        assert!((h.state.compositor_state.xwayland_client_scale() - 2.0).abs() < 1e-6);

        // Fresh host with wp_viewporter + wp_fractional_scale_manager_v1 and no
        // outputs starts at 1.0x.
        drop((reg, data, queue, conn, h));
        let mut h = BridgeHarness::new(cfg_vp.clone());
        let (conn, mut queue, mut data, _r) = connect(&mut h);
        assert!(data.has_global("wp_viewporter"));
        assert!((h.state.compositor_state.xwayland_client_scale() - 1.0).abs() < 1e-6);

        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let shm = data.shm.clone().unwrap();
        let vp_mgr = data.viewporter.clone().unwrap();
        let (surf, comp_id, outer_pid) =
            h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        // Mark as Cursor so `ready()` is true without a real X11Surface.
        h.state.surfaces.get_mut(&comp_id).unwrap().role = Some(Role::Cursor);
        let srv_surf = h.state.compositor_surface_from_id(&comp_id).unwrap();
        let xw_client = srv_surf.client().unwrap();
        h.state
            .compositor_state
            .set_xwayland_client_for_test(xw_client.clone());
        h.state.attach_outer_fractional_scale_for_surface(&comp_id);
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(h.outer_host.fractional_scales.len(), 1);

        // Attach a 300x150 buffer at 1.0x with no inner viewport -> no outer viewport created.
        let (_f, _pool, buf) = make_shm_buffer(&shm, 300, 150, &qh);
        h.outer_host.events.clear();
        surf.attach(Some(&buf), 0, 0);
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        assert!(
            !h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::ViewportGet { .. }))
        );

        // Outer sends fractional scale 1.25x (150/120), then 1.5x (180/120).
        let frac_proxy = h.outer_host.fractional_scales[0].1.clone();
        frac_proxy.preferred_scale(150);
        h.pump(&conn, &mut queue, &mut data);
        assert!((h.state.compositor_state.xwayland_client_scale() - 1.25).abs() < 1e-6);
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::ViewportSetDestination { w: 240, h: 120, .. }))
        );
        h.outer_host.events.clear();
        frac_proxy.preferred_scale(180);
        h.pump(&conn, &mut queue, &mut data);
        assert!((h.state.compositor_state.xwayland_client_scale() - 1.5).abs() < 1e-6);
        assert!((h.state.client_compositor_state(&xw_client).client_scale() - 1.5).abs() < 1e-6);
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::ViewportSetDestination { w: 200, h: 100, .. }))
        );

        // Inner wp_viewport crop+scale composes with client_scale 1.5x: dst=(150, 75) -> outer dst=(100, 50).
        let inner_vp = vp_mgr.get_viewport(&surf, &qh, ());
        inner_vp.set_source(10.0, 20.0, 60.0, 30.0);
        inner_vp.set_destination(150, 75);
        h.outer_host.events.clear();
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::ViewportSetSource { x, y, w, h, .. }
                if (*x - 10.0).abs() < 0.05 && (*y - 20.0).abs() < 0.05
                    && (*w - 60.0).abs() < 0.05 && (*h - 30.0).abs() < 0.05
        )));
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::ViewportSetDestination { w: 100, h: 50, .. }))
        );

        // Disconnect destroys outer viewport & fractional scale strictly before wl_surface and preserves client_scale.
        h.outer_host.events.clear();
        h.disconnect_outer();
        h.pump(&conn, &mut queue, &mut data);
        assert!(!data.has_global("wp_viewporter"));
        assert!((h.state.compositor_state.xwayland_client_scale() - 1.5).abs() < 1e-6);
        let vp_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::ViewportDestroy(_)))
            .unwrap();
        let fs_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::FractionalScaleDestroy(_)))
            .unwrap();
        let surf_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceDestroy(pid) if *pid == outer_pid))
            .unwrap();
        assert!(vp_d < surf_d && fs_d < surf_d);

        // Reconnect with 2x integer output -> client_scale updates to 2.0 and re-advertises wp_viewporter.
        let mut cfg_2x = cfg_vp;
        cfg_2x.output_scales = vec![2];
        h.reconnect_outer(cfg_2x);
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.has_global("wp_viewporter"));
        assert!((h.state.compositor_state.xwayland_client_scale() - 2.0).abs() < 1e-6);
        inner_vp.destroy();
    }

    #[test]
    fn wire_viewporter_protocol_errors_do_not_kill_outer() {
        let mut cfg = TestHostConfig::minimal();
        cfg.viewporter = true;
        let mut h = BridgeHarness::new(cfg);

        // 1. ViewportExists.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h);
            let qh = queue.handle();
            let surf = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let mgr = data.viewporter.as_ref().unwrap();
            let _v1 = mgr.get_viewport(&surf, &qh, ());
            let _v2 = mgr.get_viewport(&surf, &qh, ());
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 2. BadValue on negative destination.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h);
            let qh = queue.handle();
            let surf = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let vp = data
                .viewporter
                .as_ref()
                .unwrap()
                .get_viewport(&surf, &qh, ());
            vp.set_destination(-2, 10);
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 3. NoSurface after destroying wl_surface.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h);
            let qh = queue.handle();
            let surf = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let vp = data
                .viewporter
                .as_ref()
                .unwrap()
                .get_viewport(&surf, &qh, ());
            surf.destroy();
            vp.set_destination(10, 10);
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 4. OutOfBuffer on commit.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h);
            let qh = queue.handle();
            let comp = data.compositor.clone().unwrap();
            let shm = data.shm.clone().unwrap();
            let (surf, comp_id, _) =
                h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
            h.state.surfaces.get_mut(&comp_id).unwrap().role = Some(Role::Cursor);
            let (_f, _pool, buf) = make_shm_buffer(&shm, 16, 16, &qh);
            let vp = data
                .viewporter
                .as_ref()
                .unwrap()
                .get_viewport(&surf, &qh, ());
            vp.set_source(0.0, 0.0, 32.0, 16.0);
            surf.attach(Some(&buf), 0, 0);
            surf.commit();
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        assert!(h.outer_conn.protocol_error().is_none());
    }
}

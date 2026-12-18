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
fn bounded_serial_map_ignores_zero_deduplicates_and_evicts_oldest() {
    let mut map: BoundedSerialMap<u32> = BoundedSerialMap::default();
    map.record(0, 10, 1);
    map.record(10, 0, 1);
    assert_eq!(map.lookup(0), None);
    assert_eq!(map.lookup(10), None);

    for i in 1..=(MAX_SERIAL_MAP_ENTRIES as u32 + 4) {
        map.record(i, i * 100, i % 3);
    }
    assert_eq!(map.lookup(1), None);
    assert_eq!(map.lookup(4), None);
    assert_eq!(map.lookup(5), Some((500, 2)));
    assert_eq!(map.lookup(36), Some((3600, 0)));

    map.record(5, 9999, 7);
    assert_eq!(map.lookup(5), Some((9999, 7)));
    map.record(100, 10000, 1);
    assert_eq!(map.lookup(6), None);
    assert_eq!(map.lookup(5), Some((9999, 7)));

    map.clear();
    assert_eq!(map.lookup(5), None);
}

#[test]
fn relative_motion_scales_accel_only_and_guards_invalid_scale() {
    assert_eq!(
        scale_relative_motion_delta(4.0, -6.0, 2.0, -3.0, 1.5),
        (6.0, -9.0, 2.0, -3.0)
    );
    assert_eq!(
        scale_relative_motion_delta(4.0, -6.0, 2.0, -3.0, 0.0),
        (4.0, -6.0, 2.0, -3.0)
    );
    assert_eq!(
        scale_relative_motion_delta(4.0, -6.0, 2.0, -3.0, f64::NAN),
        (4.0, -6.0, 2.0, -3.0)
    );
    assert_eq!(client_coord_to_logical(30.0, 1.5), 20.0);
    assert_eq!(client_coord_to_logical(30.0, -2.0), 30.0);
    assert_eq!(logical_coord_to_client(20.0, 1.5), 30.0);
    assert_eq!(logical_coord_to_client(20.0, f64::INFINITY), 20.0);
}

#[test]
fn touch_slot_mapper_remaps_multiseat_collisions_and_cancels_on_duplicate() {
    let mut mapper: TouchSlotMapper<&'static str, u32> = TouchSlotMapper::default();
    assert!(!mapper.has_active());
    assert!(!mapper.take_frame_dirty());

    assert_eq!(mapper.on_down("seat0", 0, 10), (false, 0));
    assert_eq!(mapper.on_down("seat1", 0, 20), (false, 1));
    assert_eq!(mapper.get(&"seat0", 0), Some((0, 10)));
    assert_eq!(mapper.get(&"seat1", 0), Some((1, 20)));
    assert!(mapper.take_frame_dirty());
    assert!(!mapper.take_frame_dirty());

    // Duplicate down on same proxy/id triggers cancel before allocating.
    assert_eq!(mapper.on_down("seat0", 0, 30), (true, 0));
    assert_eq!(mapper.get(&"seat1", 0), None);
    assert_eq!(mapper.get(&"seat0", 0), Some((0, 30)));

    assert_eq!(mapper.on_up(&"seat0", 0), Some(0));
    assert_eq!(mapper.on_up(&"seat0", 0), None);
    assert!(mapper.has_active()); // frame_dirty still true
    assert!(mapper.take_frame_dirty());
    assert!(!mapper.has_active());

    assert_eq!(mapper.on_down("seat0", 2, 11), (false, 2));
    assert!(!mapper.remove_proxy(&"seat1"));
    assert!(mapper.remove_proxy(&"seat0"));
    assert!(!mapper.has_active());
}

#[cfg(not(miri))]
mod wire_tests {
    use std::collections::HashMap;

    use smithay::reexports::wayland_server::Resource as SrvResource;
    use smithay::reexports::wayland_server::protocol::wl_seat::Capability as SrvSeatCap;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
    use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
    use smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch;
    use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1;
    use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1;
    use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1;
    use smithay_client_toolkit::reexports::protocols::wp::pointer_warp::v1::client::wp_pointer_warp_v1;
    use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1;
    use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1;

    use crate::xwayland_xdg_shell::proxy_test_harness::BridgeHarness;
    use crate::xwayland_xdg_shell::proxy_test_harness::HostEvent;
    use crate::xwayland_xdg_shell::proxy_test_harness::TestHostConfig;

    #[derive(Debug, Default)]
    struct InnerState {
        bind_globals: bool,
        globals: HashMap<u32, (String, u32)>,
        compositor: Option<WlCompositor>,
        seat: Option<wl_seat::WlSeat>,
        seat_caps: u32,
        pointer: Option<WlPointer>,
        touch: Option<WlTouch>,
        constraints: Option<zwp_pointer_constraints_v1::ZwpPointerConstraintsV1>,
        rel_mgr: Option<zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1>,
        warp: Option<wp_pointer_warp_v1::WpPointerWarpV1>,
        locked_events: Vec<&'static str>,
        confined_events: Vec<&'static str>,
        rel_motions: Vec<(u32, u32, f64, f64, f64, f64)>,
    }

    impl InnerState {
        fn has_global(&self, iface: &str) -> bool {
            self.globals.values().any(|(name, _)| name == iface)
        }
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for InnerState {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                } => {
                    state.globals.insert(name, (interface.clone(), version));
                    if !state.bind_globals {
                        return;
                    }
                    match interface.as_str() {
                        "wl_compositor" if state.compositor.is_none() => {
                            state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                        },
                        "wl_seat" if state.seat.is_none() => {
                            state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                        },
                        "zwp_pointer_constraints_v1" => {
                            state.constraints = Some(registry.bind(name, 1, qh, ()));
                        },
                        "zwp_relative_pointer_manager_v1" => {
                            state.rel_mgr = Some(registry.bind(name, 1, qh, ()));
                        },
                        "wp_pointer_warp_v1" => {
                            state.warp = Some(registry.bind(name, 1, qh, ()));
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

    impl Dispatch<wl_seat::WlSeat, ()> for InnerState {
        fn event(
            state: &mut Self,
            seat: &wl_seat::WlSeat,
            event: wl_seat::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_seat::Event::Capabilities { capabilities } = event {
                let bits = match capabilities {
                    smithay_client_toolkit::reexports::client::WEnum::Value(c) => c.bits(),
                    smithay_client_toolkit::reexports::client::WEnum::Unknown(b) => b,
                };
                state.seat_caps = bits;
                if bits & wl_seat::Capability::Pointer.bits() != 0 && state.pointer.is_none() {
                    state.pointer = Some(seat.get_pointer(qh, ()));
                }
                if bits & wl_seat::Capability::Touch.bits() != 0 && state.touch.is_none() {
                    state.touch = Some(seat.get_touch(qh, ()));
                }
            }
        }
    }

    impl Dispatch<zwp_locked_pointer_v1::ZwpLockedPointerV1, ()> for InnerState {
        fn event(
            state: &mut Self,
            _proxy: &zwp_locked_pointer_v1::ZwpLockedPointerV1,
            event: zwp_locked_pointer_v1::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                zwp_locked_pointer_v1::Event::Locked => state.locked_events.push("locked"),
                zwp_locked_pointer_v1::Event::Unlocked => state.locked_events.push("unlocked"),
                _ => {},
            }
        }
    }

    impl Dispatch<zwp_confined_pointer_v1::ZwpConfinedPointerV1, ()> for InnerState {
        fn event(
            state: &mut Self,
            _proxy: &zwp_confined_pointer_v1::ZwpConfinedPointerV1,
            event: zwp_confined_pointer_v1::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                zwp_confined_pointer_v1::Event::Confined => state.confined_events.push("confined"),
                zwp_confined_pointer_v1::Event::Unconfined => {
                    state.confined_events.push("unconfined");
                },
                _ => {},
            }
        }
    }

    impl Dispatch<zwp_relative_pointer_v1::ZwpRelativePointerV1, ()> for InnerState {
        fn event(
            state: &mut Self,
            _proxy: &zwp_relative_pointer_v1::ZwpRelativePointerV1,
            event: zwp_relative_pointer_v1::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let zwp_relative_pointer_v1::Event::RelativeMotion {
                utime_hi,
                utime_lo,
                dx,
                dy,
                dx_unaccel,
                dy_unaccel,
            } = event
            {
                state
                    .rel_motions
                    .push((utime_hi, utime_lo, dx, dy, dx_unaccel, dy_unaccel));
            }
        }
    }

    macro_rules! noop_inner {
        ($t:ty) => {
            impl Dispatch<$t, ()> for InnerState {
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
    noop_inner!(WlCompositor);
    noop_inner!(WlSurface);
    noop_inner!(WlRegion);
    noop_inner!(WlPointer);
    noop_inner!(WlTouch);
    noop_inner!(zwp_pointer_constraints_v1::ZwpPointerConstraintsV1);
    noop_inner!(zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1);
    noop_inner!(wp_pointer_warp_v1::WpPointerWarpV1);

    fn connect_inner(
        harness: &mut BridgeHarness,
        is_xwayland: bool,
    ) -> (
        Connection,
        smithay_client_toolkit::reexports::client::EventQueue<InnerState>,
        InnerState,
        wl_registry::WlRegistry,
    ) {
        let sock = harness.connect_inner_socket(is_xwayland);
        let conn = Connection::from_socket(sock).unwrap();
        let mut queue = conn.new_event_queue::<InnerState>();
        let qh = queue.handle();
        let registry = conn.display().get_registry(&qh, ());
        let mut data = InnerState {
            bind_globals: is_xwayland,
            ..InnerState::default()
        };
        harness.pump(&conn, &mut queue, &mut data);
        (conn, queue, data, registry)
    }

    #[test]
    fn wire_missing_outer_globals_and_non_xwayland_filtering() {
        let mut h = BridgeHarness::new(TestHostConfig::minimal());
        let (_c, _q, data, _r) = connect_inner(&mut h, true);
        assert!(!data.has_global("zwp_pointer_constraints_v1"));
        assert!(!data.has_global("zwp_relative_pointer_manager_v1"));
        assert!(!data.has_global("wp_pointer_warp_v1"));

        // Non-Xwayland client cannot see the globals even when outer advertises them.
        h.reconnect_outer(TestHostConfig::all_commit1());
        let (_c2, _q2, outsider, _r2) = connect_inner(&mut h, false);
        assert!(!outsider.has_global("zwp_pointer_constraints_v1"));
        assert!(!outsider.has_global("zwp_relative_pointer_manager_v1"));
        assert!(!outsider.has_global("wp_pointer_warp_v1"));
    }

    #[test]
    fn wire_pointer_constraints_lock_confine_region_hint_and_error() {
        let mut h = BridgeHarness::new(TestHostConfig::all_commit1());
        let (conn, mut queue, mut data, _r) = connect_inner(&mut h, true);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let ptr = data.pointer.clone().unwrap();
        let mgr = data.constraints.clone().unwrap();

        let (surf, comp_id, outer_pid) =
            h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        let reg = comp.create_region(&qh, ());
        reg.add(1, 2, 30, 40);

        let locked = mgr.lock_pointer(
            &surf,
            &ptr,
            Some(&reg),
            zwp_pointer_constraints_v1::Lifetime::Persistent,
            &qh,
            (),
        );
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(h.outer_host.locked_pointers.len(), 1);
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::LockPointer {
                surface,
                has_region: true,
                ..
            } if *surface == outer_pid
        )));

        // Outer sends locked -> inner receives locked.
        let outer_locked = h.outer_host.locked_pointers[0].clone();
        outer_locked.locked();
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.locked_events, vec!["locked"]);

        // Set cursor position hint and region; mark surface ready + pending_frame_commit
        // so destroying the locked pointer flushes a commit before destroy.
        locked.set_cursor_position_hint(12.5, 24.0);
        locked.set_region(None);
        h.pump(&conn, &mut queue, &mut data);
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::LockedSetCursorHint { x, y, .. } if (*x - 12.5).abs() < 0.05 && (*y - 24.0).abs() < 0.05
        )));
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::LockedSetRegion {
                has_region: false,
                ..
            }
        )));

        h.outer_host.events.clear();
        if let Some(xws) = h.state.surfaces.get_mut(&comp_id) {
            xws.role = Some(crate::xwayland_xdg_shell::client::Role::Cursor);
            xws.pending_frame_commit = true;
        }
        locked.destroy();
        h.pump(&conn, &mut queue, &mut data);
        let commit_pos = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceCommit(pid) if *pid == outer_pid))
            .expect("Destroying locked pointer with pending hint must commit outer surface first.");
        let destroy_pos = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::LockedDestroy(_)))
            .expect("Destroying inner locked pointer must destroy outer locked pointer.");
        assert!(commit_pos < destroy_pos);

        // Confine pointer round-trip with oneshot lifetime.
        let confined = mgr.confine_pointer(
            &surf,
            &ptr,
            None,
            zwp_pointer_constraints_v1::Lifetime::Oneshot,
            &qh,
            (),
        );
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(h.outer_host.confined_pointers.len(), 1);
        let outer_confined = h.outer_host.confined_pointers[0].clone();
        outer_confined.confined();
        outer_confined.unconfined();
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.confined_events, vec!["confined", "unconfined"]);
        confined.destroy();
        h.pump(&conn, &mut queue, &mut data);

        // Duplicate constraint on same surface triggers AlreadyConstrained protocol error on inner.
        let _c1 = mgr.lock_pointer(
            &surf,
            &ptr,
            None,
            zwp_pointer_constraints_v1::Lifetime::Persistent,
            &qh,
            (),
        );
        let _c2 = mgr.confine_pointer(
            &surf,
            &ptr,
            None,
            zwp_pointer_constraints_v1::Lifetime::Persistent,
            &qh,
            (),
        );
        h.pump(&conn, &mut queue, &mut data);
        assert!(conn.protocol_error().is_some());
    }

    #[test]
    fn wire_relative_pointer_and_pointer_warp() {
        let mut h = BridgeHarness::new(TestHostConfig::all_commit1());
        let (conn, mut queue, mut data, _r) = connect_inner(&mut h, true);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let ptr = data.pointer.clone().unwrap();
        let rel_mgr = data.rel_mgr.clone().unwrap();
        let warp = data.warp.clone().unwrap();

        let _inner_rel = rel_mgr.get_relative_pointer(&ptr, &qh, ());
        let (surf, _comp_id, outer_pid) =
            h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);

        let outer_rel = h.outer_host.relative_pointers[0].clone();
        // Suppressed while not entered on an Xwayland surface.
        outer_rel.relative_motion(0, 1, 5.0, -3.0, 2.0, -1.0);
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.rel_motions.is_empty());

        // Suppressed on non-Xwayland surface (e.g., SSD decoration subsurface).
        let outer_ptr_id = h.state.expect_client_state().seat_objects[0]
            .pointer
            .as_ref()
            .unwrap()
            .pointer()
            .id();
        h.state.expect_client_state_mut().entered_outer_pointer =
            Some((outer_ptr_id.clone(), false));
        outer_rel.relative_motion(0, 2, 5.0, -3.0, 2.0, -1.0);
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.rel_motions.is_empty());

        // Forwarded when entered on Xwayland surface.
        h.state.expect_client_state_mut().entered_outer_pointer =
            Some((outer_ptr_id.clone(), true));
        outer_rel.relative_motion(0, 3, 5.0, -3.0, 2.0, -1.0);
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.rel_motions.len(), 1);
        assert_eq!(data.rel_motions[0].1, 3);

        // Pointer warp rejects unknown serial and maps known serial.
        warp.warp_pointer(&surf, &ptr, 10.0, 20.0, 999);
        warp.warp_pointer(&surf, &ptr, 10.0, 20.0, 0);
        h.pump(&conn, &mut queue, &mut data);
        assert!(
            !h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::WarpPointer { .. }))
        );

        h.state
            .expect_client_state_mut()
            .pointer_enter_serials
            .record(42, 777, outer_ptr_id);
        warp.warp_pointer(&surf, &ptr, 15.5, 25.25, 42);
        h.pump(&conn, &mut queue, &mut data);
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::WarpPointer {
                surface,
                serial: 777,
                x,
                y,
                ..
            } if *surface == outer_pid && (*x - 15.5).abs() < 0.05 && (*y - 25.25).abs() < 0.05
        )));
    }

    #[test]
    fn wire_touch_capability_sync_and_reconnect() {
        let mut h = BridgeHarness::new(TestHostConfig::all_commit1());
        let (conn, mut queue, mut data, _r) = connect_inner(&mut h, true);
        let qh = queue.handle();
        assert_ne!(data.seat_caps & wl_seat::Capability::Touch.bits(), 0);
        assert_eq!(h.outer_host.touches.len(), 1);

        // Create a persistent and a spent oneshot constraint across reconnect.
        let comp = data.compositor.clone().unwrap();
        let ptr = data.pointer.clone().unwrap();
        let mgr = data.constraints.clone().unwrap();
        let (s1, id1, _) = h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        let (s2, id2, _) = h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        let _l_persist = mgr.lock_pointer(
            &s1,
            &ptr,
            None,
            zwp_pointer_constraints_v1::Lifetime::Persistent,
            &qh,
            (),
        );
        let _l_once = mgr.lock_pointer(
            &s2,
            &ptr,
            None,
            zwp_pointer_constraints_v1::Lifetime::Oneshot,
            &qh,
            (),
        );
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(h.outer_host.locked_pointers.len(), 2);
        // Activate and deactivate both (spending oneshot).
        for lp in h.outer_host.locked_pointers.clone() {
            lp.locked();
            if lp.id().protocol_id()
                == h.outer_host
                    .events
                    .iter()
                    .find_map(|e| match e {
                        HostEvent::LockPointer { id, lifetime, .. } if *lifetime == 1 => Some(*id),
                        _ => None,
                    })
                    .unwrap()
            {
                lp.unlocked();
            }
        }
        h.pump(&conn, &mut queue, &mut data);

        // Disconnect removes globals and touch capability, and unlocks persistent.
        h.disconnect_outer();
        h.pump(&conn, &mut queue, &mut data);
        assert!(!data.has_global("zwp_pointer_constraints_v1"));
        assert!(!data.has_global("zwp_relative_pointer_manager_v1"));
        assert!(!data.has_global("wp_pointer_warp_v1"));
        assert_eq!(data.seat_caps & wl_seat::Capability::Touch.bits(), 0);
        assert_eq!(
            data.locked_events
                .iter()
                .filter(|&&e| e == "unlocked")
                .count(),
            2
        );

        // Reconnect with globals re-advertises and rematerializes only persistent.
        h.reconnect_outer(TestHostConfig::all_commit1());
        let _ = h.attach_outer_surface_to(&id1, false);
        let _ = h.attach_outer_surface_to(&id2, false);
        h.state.materialize_all_outer_pointer_constraints();
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.has_global("zwp_pointer_constraints_v1"));
        assert!(data.has_global("zwp_relative_pointer_manager_v1"));
        assert!(data.has_global("wp_pointer_warp_v1"));
        assert_eq!(h.outer_host.locked_pointers.len(), 1);
        assert!(
            h.state
                .pointer_constraints_bridge
                .is_surface_constrained(&id1)
        );

        // Dropping touch capability on outer removes it on inner.
        h.outer_host.seats[0].capabilities(SrvSeatCap::Pointer | SrvSeatCap::Keyboard);
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.seat_caps & wl_seat::Capability::Touch.bits(), 0);
    }
}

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

#[cfg(not(miri))]
mod wire_tests {
    use std::collections::HashMap;

    use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2 as srv_dial;
    use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2 as srv_group;
    use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as srv_ring;
    use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as srv_strip;
    use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as srv_pad;
    use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as srv_tool;
    use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as srv_tablet;
    use smithay::reexports::wayland_server::Resource as SrvResource;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::event_created_child;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2 as cli_dial;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2 as cli_group;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2 as cli_ring;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2 as cli_strip;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2 as cli_pad;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2 as cli_seat;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2 as cli_tool;
    use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2 as cli_tablet;

    use crate::xwayland_xdg_shell::proxy_test_harness::BridgeHarness;
    use crate::xwayland_xdg_shell::proxy_test_harness::HostEvent;
    use crate::xwayland_xdg_shell::proxy_test_harness::TestHostConfig;
    use crate::xwayland_xdg_shell::proxy_test_harness::TestHostServer;

    #[derive(Debug, Default)]
    struct InnerTabletState {
        globals: HashMap<u32, (String, u32)>,
        compositor: Option<WlCompositor>,
        seat: Option<WlSeat>,
        tablet_mgr: Option<ZwpTabletManagerV2>,
        tablet_names: Vec<String>,
        tablet_bustypes: Vec<u32>,
        tablets_removed: usize,
        tools: Vec<cli_tool::ZwpTabletToolV2>,
        tool_events: Vec<String>,
        pads: Vec<cli_pad::ZwpTabletPadV2>,
        pad_events: Vec<String>,
        groups: Vec<cli_group::ZwpTabletPadGroupV2>,
        rings: Vec<cli_ring::ZwpTabletPadRingV2>,
        strips: Vec<cli_strip::ZwpTabletPadStripV2>,
        dials: Vec<cli_dial::ZwpTabletPadDialV2>,
        aux_events: Vec<String>,
        last_prox_serial: u32,
        last_pad_enter_serial: u32,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for InnerTabletState {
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
                    match interface.as_str() {
                        "wl_compositor" if state.compositor.is_none() => {
                            state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                        },
                        "wl_seat" if state.seat.is_none() => {
                            state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                        },
                        "zwp_tablet_manager_v2" => {
                            state.tablet_mgr = Some(registry.bind(name, version, qh, ()));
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

    impl Dispatch<cli_seat::ZwpTabletSeatV2, ()> for InnerTabletState {
        event_created_child!(InnerTabletState, cli_seat::ZwpTabletSeatV2, [
            cli_seat::EVT_TABLET_ADDED_OPCODE => (cli_tablet::ZwpTabletV2, ()),
            cli_seat::EVT_TOOL_ADDED_OPCODE => (cli_tool::ZwpTabletToolV2, ()),
            cli_seat::EVT_PAD_ADDED_OPCODE => (cli_pad::ZwpTabletPadV2, ()),
        ]);

        fn event(
            state: &mut Self,
            _proxy: &cli_seat::ZwpTabletSeatV2,
            event: cli_seat::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                cli_seat::Event::ToolAdded { id } => state.tools.push(id),
                cli_seat::Event::PadAdded { id } => state.pads.push(id),
                _ => {},
            }
        }
    }

    impl Dispatch<cli_tablet::ZwpTabletV2, ()> for InnerTabletState {
        fn event(
            state: &mut Self,
            _proxy: &cli_tablet::ZwpTabletV2,
            event: cli_tablet::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                cli_tablet::Event::Name { name } => state.tablet_names.push(name),
                cli_tablet::Event::Bustype { bustype } => {
                    state.tablet_bustypes.push(bustype.into())
                },
                cli_tablet::Event::Removed => state.tablets_removed += 1,
                _ => {},
            }
        }
    }

    impl Dispatch<cli_tool::ZwpTabletToolV2, ()> for InnerTabletState {
        fn event(
            state: &mut Self,
            _proxy: &cli_tool::ZwpTabletToolV2,
            event: cli_tool::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                cli_tool::Event::ProximityIn { serial, .. } => {
                    state.last_prox_serial = serial;
                    state.tool_events.push("prox_in".to_string());
                },
                cli_tool::Event::Motion { x, y } => {
                    state.tool_events.push(format!("motion:{x:.0},{y:.0}"));
                },
                cli_tool::Event::Pressure { pressure } => {
                    state.tool_events.push(format!("pressure:{pressure}"));
                },
                cli_tool::Event::Down { .. } => state.tool_events.push("down".to_string()),
                cli_tool::Event::Up => state.tool_events.push("up".to_string()),
                cli_tool::Event::ProximityOut => state.tool_events.push("prox_out".to_string()),
                cli_tool::Event::Removed => state.tool_events.push("removed".to_string()),
                _ => {},
            }
        }
    }

    impl Dispatch<cli_pad::ZwpTabletPadV2, ()> for InnerTabletState {
        event_created_child!(InnerTabletState, cli_pad::ZwpTabletPadV2, [
            cli_pad::EVT_GROUP_OPCODE => (cli_group::ZwpTabletPadGroupV2, ()),
        ]);

        fn event(
            state: &mut Self,
            _proxy: &cli_pad::ZwpTabletPadV2,
            event: cli_pad::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                cli_pad::Event::Group { pad_group } => state.groups.push(pad_group),
                cli_pad::Event::Enter { serial, .. } => {
                    state.last_pad_enter_serial = serial;
                    state.pad_events.push("enter".to_string());
                },
                cli_pad::Event::Leave { .. } => state.pad_events.push("leave".to_string()),
                cli_pad::Event::Button { button, .. } => {
                    state.pad_events.push(format!("btn:{button}"));
                },
                cli_pad::Event::Removed => state.pad_events.push("removed".to_string()),
                _ => {},
            }
        }
    }

    impl Dispatch<cli_group::ZwpTabletPadGroupV2, ()> for InnerTabletState {
        event_created_child!(InnerTabletState, cli_group::ZwpTabletPadGroupV2, [
            cli_group::EVT_RING_OPCODE => (cli_ring::ZwpTabletPadRingV2, ()),
            cli_group::EVT_STRIP_OPCODE => (cli_strip::ZwpTabletPadStripV2, ()),
            cli_group::EVT_DIAL_OPCODE => (cli_dial::ZwpTabletPadDialV2, ()),
        ]);

        fn event(
            state: &mut Self,
            _proxy: &cli_group::ZwpTabletPadGroupV2,
            event: cli_group::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                cli_group::Event::Ring { ring } => state.rings.push(ring),
                cli_group::Event::Strip { strip } => state.strips.push(strip),
                cli_group::Event::Dial { dial } => state.dials.push(dial),
                cli_group::Event::ModeSwitch { mode, .. } => {
                    state.aux_events.push(format!("mode:{mode}"));
                },
                _ => {},
            }
        }
    }

    impl Dispatch<cli_ring::ZwpTabletPadRingV2, ()> for InnerTabletState {
        fn event(
            state: &mut Self,
            _: &cli_ring::ZwpTabletPadRingV2,
            event: cli_ring::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let cli_ring::Event::Angle { degrees } = event {
                state.aux_events.push(format!("ring:{degrees:.0}"));
            }
        }
    }

    impl Dispatch<cli_strip::ZwpTabletPadStripV2, ()> for InnerTabletState {
        fn event(
            state: &mut Self,
            _: &cli_strip::ZwpTabletPadStripV2,
            event: cli_strip::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let cli_strip::Event::Position { position } = event {
                state.aux_events.push(format!("strip:{position}"));
            }
        }
    }

    impl Dispatch<cli_dial::ZwpTabletPadDialV2, ()> for InnerTabletState {
        fn event(
            state: &mut Self,
            _: &cli_dial::ZwpTabletPadDialV2,
            event: cli_dial::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let cli_dial::Event::Delta { value120 } = event {
                state.aux_events.push(format!("dial:{value120}"));
            }
        }
    }

    macro_rules! noop_inner {
        ($t:ty) => {
            impl Dispatch<$t, ()> for InnerTabletState {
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
    noop_inner!(WlSeat);
    noop_inner!(WlSurface);
    noop_inner!(ZwpTabletManagerV2);

    fn connect(
        h: &mut BridgeHarness,
    ) -> (
        Connection,
        smithay_client_toolkit::reexports::client::EventQueue<InnerTabletState>,
        InnerTabletState,
        wl_registry::WlRegistry,
    ) {
        let sock = h.connect_inner_socket(true);
        let conn = Connection::from_socket(sock).unwrap();
        let mut queue = conn.new_event_queue::<InnerTabletState>();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());
        let mut data = InnerTabletState::default();
        h.pump(&conn, &mut queue, &mut data);
        (conn, queue, data, reg)
    }

    #[test]
    fn wire_tablet_v2_roundtrip_late_replay_and_reconnect() {
        let mut h = BridgeHarness::new(TestHostConfig::all_commit1());
        let (conn, mut queue, mut data, _r) = connect(&mut h);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let seat = data.seat.clone().unwrap();
        let mgr = data.tablet_mgr.clone().unwrap();
        let _ts1 = mgr.get_tablet_seat(&seat, &qh, ());
        let (_inner_surf, _comp_id, outer_pid) =
            h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        assert_eq!(h.outer_host.tablet_seats.len(), 1);

        let outer_ts = h.outer_host.tablet_seats[0].clone();
        let odh = h.outer_display.handle();
        let client = outer_ts.client().unwrap();
        let ver = outer_ts.version();
        let outer_tablet = client
            .create_resource::<srv_tablet::ZwpTabletV2, (), TestHostServer>(&odh, ver, ())
            .unwrap();
        outer_ts.tablet_added(&outer_tablet);
        outer_tablet.name("Intuos".to_string());
        outer_tablet.bustype(srv_tablet::Bustype::Usb);
        outer_tablet.done();

        let outer_tool = client
            .create_resource::<srv_tool::ZwpTabletToolV2, (), TestHostServer>(&odh, ver, ())
            .unwrap();
        outer_ts.tool_added(&outer_tool);
        outer_tool._type(srv_tool::Type::Pen);
        outer_tool.capability(srv_tool::Capability::Pressure);
        outer_tool.done();

        let outer_pad = client
            .create_resource::<srv_pad::ZwpTabletPadV2, (), TestHostServer>(&odh, ver, ())
            .unwrap();
        outer_ts.pad_added(&outer_pad);
        let outer_group = client
            .create_resource::<srv_group::ZwpTabletPadGroupV2, (), TestHostServer>(&odh, ver, ())
            .unwrap();
        outer_pad.group(&outer_group);
        let outer_ring = client
            .create_resource::<srv_ring::ZwpTabletPadRingV2, (), TestHostServer>(&odh, ver, ())
            .unwrap();
        let outer_strip = client
            .create_resource::<srv_strip::ZwpTabletPadStripV2, (), TestHostServer>(&odh, ver, ())
            .unwrap();
        let outer_dial = client
            .create_resource::<srv_dial::ZwpTabletPadDialV2, (), TestHostServer>(&odh, ver, ())
            .unwrap();
        outer_group.ring(&outer_ring);
        outer_group.strip(&outer_strip);
        outer_group.dial(&outer_dial);
        outer_group.modes(2);
        outer_group.done();
        outer_pad.buttons(4);
        outer_pad.done();
        h.pump(&conn, &mut queue, &mut data);

        assert_eq!(data.tablet_names, vec!["Intuos"]);
        assert_eq!(data.tablet_bustypes.len(), 1);
        assert_eq!(data.tools.len(), 1);
        assert_eq!(data.pads.len(), 1);
        assert_eq!(data.rings.len(), 1);
        assert_eq!(data.strips.len(), 1);
        assert_eq!(data.dials.len(), 1);

        // Late-binding second tablet seat receives replayed descriptors.
        let _ts2 = mgr.get_tablet_seat(&seat, &qh, ());
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.tablet_names, vec!["Intuos", "Intuos"]);
        assert_eq!(data.dials.len(), 2);

        // Tool + pad events and serial-mapped set_cursor / set_feedback.
        let outer_surf = h.outer_host.find_surface(outer_pid).unwrap();
        outer_tool.proximity_in(501, &outer_tablet, &outer_surf);
        outer_tool.motion(10.0, 20.0);
        outer_tool.pressure(32000);
        outer_tool.down(502);
        outer_tool.up();
        outer_tool.frame(100);
        outer_pad.enter(601, &outer_tablet, &outer_surf);
        outer_pad.button(101, 1, srv_pad::ButtonState::Pressed);
        outer_group.mode_switch(102, 602, 1);
        outer_ring.angle(90.0);
        outer_strip.position(500);
        outer_dial.delta(120);
        h.pump(&conn, &mut queue, &mut data);

        assert!(data.tool_events.iter().any(|e| e == "prox_in"));
        assert!(data.tool_events.iter().any(|e| e == "motion:10,20"));
        assert!(data.tool_events.iter().any(|e| e == "pressure:32000"));
        assert!(data.pad_events.iter().any(|e| e == "enter"));
        assert!(data.pad_events.iter().any(|e| e == "btn:1"));
        assert!(data.aux_events.iter().any(|e| e == "mode:1"));
        assert!(data.aux_events.iter().any(|e| e == "ring:90"));
        assert!(data.aux_events.iter().any(|e| e == "strip:500"));
        assert!(data.aux_events.iter().any(|e| e == "dial:120"));

        data.tools[0].set_cursor(data.last_prox_serial, None, 2, 3);
        data.pads[0].set_feedback(1, "Undo".to_string(), data.last_pad_enter_serial);
        data.dials[0].set_feedback("Zoom".to_string(), data.last_pad_enter_serial);
        h.pump(&conn, &mut queue, &mut data);
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::TabletToolSetCursor {
                serial: 501,
                surface: None,
                hx: 2,
                hy: 3
            }
        )));
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::TabletPadSetFeedback {
                button: 1,
                serial: 601,
                ..
            }
        )));
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::TabletPadDialSetFeedback { serial: 601, .. }))
        );

        // Disconnect removes devices, emits proximity_out + pad.leave, destroys leaf-to-root.
        h.outer_host.events.clear();
        h.disconnect_outer();
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.tool_events.iter().any(|e| e == "prox_out"));
        assert!(data.tool_events.iter().any(|e| e == "removed"));
        assert!(data.pad_events.iter().any(|e| e == "leave"));
        assert!(data.pad_events.iter().any(|e| e == "removed"));
        assert_eq!(data.tablets_removed, 2);
        let ring_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::TabletPadRingDestroy(_)))
            .unwrap();
        let group_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::TabletPadGroupDestroy(_)))
            .unwrap();
        let pad_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::TabletPadDestroy(_)))
            .unwrap();
        let ts_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::TabletSeatDestroy(_)))
            .unwrap();
        assert!(ring_d < group_d && group_d < pad_d && pad_d < ts_d);

        // Reconnect re-binds outer tablet seat for surviving inner seats.
        h.reconnect_outer(TestHostConfig::all_commit1());
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(h.outer_host.tablet_seats.len(), 1);
    }

    #[test]
    fn wire_tablet_v1_and_absent_gating() {
        let mut h = BridgeHarness::new(TestHostConfig::minimal());
        let (_c, _q, data, _r) = connect(&mut h);
        assert!(data.tablet_mgr.is_none());

        let mut cfg = TestHostConfig::minimal();
        cfg.tablet_version = Some(1);
        h.reconnect_outer(cfg);
        let (conn, mut queue, mut data, _r2) = connect(&mut h);
        let qh = queue.handle();
        let mgr = data.tablet_mgr.clone().unwrap();
        assert_eq!(mgr.version(), 1);
        let _ts = mgr.get_tablet_seat(data.seat.as_ref().unwrap(), &qh, ());
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(h.outer_host.tablet_seats.len(), 1);
    }
}

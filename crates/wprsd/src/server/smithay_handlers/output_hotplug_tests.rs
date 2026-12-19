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

//! Server wire tests for atomic `wl_output` reconciliation across client
//! reconnects and multi-monitor hotplug switches.

use std::collections::HashMap;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::backend::ObjectId as ServerObjectId;
use wayland_client::Connection;
use wayland_client::Dispatch;
use wayland_client::EventQueue;
use wayland_client::Proxy;
use wayland_client::QueueHandle;
use wayland_client::WEnum;
use wayland_client::delegate_noop;
use wayland_client::protocol::wl_callback;
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_output;
use wayland_client::protocol::wl_output::WlOutput;
use wayland_client::protocol::wl_registry;
use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
use wayland_protocols::xdg::shell::client::xdg_surface;
use wayland_protocols::xdg::shell::client::xdg_toplevel;
use wayland_protocols::xdg::shell::client::xdg_wm_base;
use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
use wprs_protocol::serialization::ClientAttachInfo;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::PriorityReceiver;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::FullscreenState;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Debug, Clone, Eq, PartialEq)]
enum WireRegistryEvent {
    Global {
        name: u32,
        interface: String,
        version: u32,
    },
    GlobalRemove {
        name: u32,
    },
}

#[derive(Default)]
struct OutputSnapshot {
    wl_name: Option<String>,
    wl_mode: Option<(i32, i32, i32, bool)>,
}

#[derive(Default)]
struct WireClientData {
    _registry: Option<wl_registry::WlRegistry>,
    compositor: Option<WlCompositor>,
    xdg_wm_base: Option<XdgWmBase>,
    wl_outputs: HashMap<u32, WlOutput>,
    output_snapshots: HashMap<u32, OutputSnapshot>,
    registry_events: Vec<WireRegistryEvent>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for WireClientData {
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
                state.registry_events.push(WireRegistryEvent::Global {
                    name,
                    interface: interface.clone(),
                    version,
                });
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor =
                            Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    "wl_output" => {
                        let out = registry.bind::<WlOutput, _, _>(name, version.min(4), qh, name);
                        state.wl_outputs.insert(name, out);
                    },
                    _ => {},
                }
            },
            wl_registry::Event::GlobalRemove { name } => {
                state
                    .registry_events
                    .push(WireRegistryEvent::GlobalRemove { name });
                if let Some(out) = state.wl_outputs.remove(&name) {
                    out.release();
                }
                state.output_snapshots.remove(&name);
            },
            _ => {},
        }
    }
}

impl Dispatch<WlOutput, u32> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &WlOutput,
        event: wl_output::Event,
        global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let snap = state.output_snapshots.entry(*global_name).or_default();
        match event {
            wl_output::Event::Name { name } => {
                snap.wl_name = Some(name);
            },
            wl_output::Event::Mode {
                flags,
                width,
                height,
                refresh,
            } => {
                let current = match flags {
                    WEnum::Value(f) => f.contains(wl_output::Mode::Current),
                    WEnum::Unknown(raw) => (raw & wl_output::Mode::Current.bits()) != 0,
                };
                snap.wl_mode = Some((width, height, refresh, current));
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for WireClientData {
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

impl Dispatch<XdgWmBase, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        wm_base: &XdgWmBase,
        event: xdg_wm_base::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        xdg_surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg_surface.ack_configure(serial);
        }
    }
}

delegate_noop!(WireClientData: ignore WlCompositor);
delegate_noop!(WireClientData: ignore ClientWlSurface);
delegate_noop!(WireClientData: ignore xdg_toplevel::XdgToplevel);

struct WaylandTestHarness {
    display: Display<WprsServerState>,
    event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    conn: Connection,
    event_queue: EventQueue<WireClientData>,
    qh: QueueHandle<WireClientData>,
    client_data: WireClientData,
    rx: Option<PriorityReceiver<SendType<Request>>>,
    conn_id: Option<u64>,
}

impl WaylandTestHarness {
    fn new(connected: bool) -> Self {
        let serializer: Serializer<Request, Event> = Serializer::new_test_server();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let registry = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            event_loop,
            state,
            conn,
            event_queue,
            qh,
            client_data: WireClientData {
                _registry: Some(registry),
                ..WireClientData::default()
            },
            rx: None,
            conn_id: None,
        };
        harness.roundtrip();
        harness.roundtrip();
        if connected {
            harness.connect_wprsc();
            let _ = harness.drain_requests();
        }
        harness
    }

    fn connect_wprsc(&mut self) {
        if let Some(conn_id) = self.conn_id.take() {
            self.state.serializer.disconnect_test_client(conn_id);
            self.state.handle_event(conn_id, RecvType::Disconnected);
        }
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = Some(conn_id);
        self.rx = Some(rx);
        self.state
            .handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
        self.state.drain_pending_encode(&mut self.event_loop);
        self.display.flush_clients().unwrap();
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut reqs = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                if let SendType::Object(req) = msg {
                    reqs.push(req);
                }
            }
        }
        reqs
    }

    fn roundtrip(&mut self) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        self.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            self.event_queue
                .blocking_dispatch(&mut self.client_data)
                .unwrap();
        }
        self.state.drain_pending_encode(&mut self.event_loop);
        self.display.flush_clients().unwrap();
    }

    fn server_surface_id(&self, surface: &ClientWlSurface) -> WlSurfaceId {
        let proto_id = surface.id().protocol_id();
        *self
            .state
            .object_map
            .iter()
            .find_map(|(sid, oid): (&WlSurfaceId, &ServerObjectId)| {
                (oid.protocol_id() == proto_id).then_some(sid)
            })
            .expect("surface must be tracked in object_map")
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_output_reconciliation_atomic_switch_zero_churn_and_fullscreen_restore() {
    use wprs_protocol::serialization::wayland::Mode as SerMode;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::OutputInfo;
    use wprs_protocol::serialization::wayland::Subpixel as SerSubpixel;
    use wprs_protocol::serialization::wayland::Transform as SerTransform;

    let mut h = WaylandTestHarness::new(true);
    let conn1 = h.conn_id.unwrap();

    let make_output =
        |id: u32, name: &str, make: &str, model: &str, x: i32, refresh_mhz: i32| OutputInfo {
            id,
            model: model.to_string(),
            make: make.to_string(),
            location: (x, 0).into(),
            physical_size: (600, 340).into(),
            subpixel: SerSubpixel::HorizontalRgb,
            transform: SerTransform::Normal,
            scale_factor: 1,
            mode: SerMode {
                dimensions: (1920, 1080).into(),
                refresh_rate: refresh_mhz,
                current: true,
                preferred: true,
            },
            logical_position: Some((x, 0).into()),
            logical_size: Some((1920, 1080).into()),
            name: Some(name.to_string()),
            description: None,
        };

    // 1. Initial 2-monitor workstation attach (`1_DP-1` + `2_DP-2`).
    for out in [
        make_output(1, "DP-1", "Dell", "U2720Q", 0, 60_000),
        make_output(2, "DP-2", "Dell", "U2720Q", 1920, 60_000),
    ] {
        h.state.handle_event(
            conn1,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(out)))),
        );
    }
    h.state.handle_event(
        conn1,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    h.roundtrip();
    h.roundtrip();

    let find_output_global = |h: &WaylandTestHarness, expected_wl_name: &str| {
        *h.client_data
            .output_snapshots
            .iter()
            .find_map(|(global_name, snap)| {
                (snap.wl_name.as_deref() == Some(expected_wl_name)).then_some(global_name)
            })
            .expect("client must observe expected wl_output global")
    };
    let g_dp1 = find_output_global(&h, "1_DP-1");
    let g_dp2 = find_output_global(&h, "2_DP-2");
    let out_dp1 = h.client_data.wl_outputs[&g_dp1].clone();
    let out_dp2 = h.client_data.wl_outputs[&g_dp2].clone();

    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let s1 = compositor.create_surface(&h.qh, ());
    let x1 = wm_base.get_xdg_surface(&s1, &h.qh, ());
    let t1 = x1.get_toplevel(&h.qh, ());
    t1.set_fullscreen(Some(&out_dp1));
    s1.commit();

    let s2 = compositor.create_surface(&h.qh, ());
    let x2 = wm_base.get_xdg_surface(&s2, &h.qh, ());
    let t2 = x2.get_toplevel(&h.qh, ());
    t2.set_fullscreen(Some(&out_dp2));
    s2.commit();
    h.roundtrip();
    let sid1 = h.server_surface_id(&s1);
    let sid2 = h.server_surface_id(&s2);
    let _ = h.drain_requests();

    // 2. Same-workstation reconnect: identical output identities update in
    //    place with ZERO `wl_output` global_remove / re-creation churn, and
    //    exact fullscreen output pinning is restored automatically once
    //    `OutputEvent::New` confirms each monitor.
    h.client_data.registry_events.clear();
    h.connect_wprsc();
    let conn2 = h.conn_id.unwrap();
    let _ = h.drain_requests();

    for out in [
        make_output(1, "DP-1", "Dell", "U2720Q", 0, 120_000),
        make_output(2, "DP-2", "Dell", "U2720Q", 1920, 144_000),
    ] {
        h.state.handle_event(
            conn2,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(out)))),
        );
    }
    h.state.handle_event(
        conn2,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    h.roundtrip();
    h.roundtrip();

    assert!(
        !h.client_data.registry_events.iter().any(|ev| matches!(
            ev,
            WireRegistryEvent::Global { interface, .. } if interface == "wl_output"
        )),
        "same-identity reconnect must not recreate wl_output globals: {:?}",
        h.client_data.registry_events
    );
    assert!(
        !h.client_data.registry_events.iter().any(|ev| matches!(
            ev,
            WireRegistryEvent::GlobalRemove { name } if *name == g_dp1 || *name == g_dp2
        )),
        "same-identity reconnect must not remove wl_output globals: {:?}",
        h.client_data.registry_events
    );
    assert_eq!(
        h.client_data.output_snapshots[&g_dp1].wl_mode,
        Some((1920, 1080, 120_000, true))
    );
    assert_eq!(
        h.client_data.output_snapshots[&g_dp2].wl_mode,
        Some((1920, 1080, 144_000, true))
    );

    let restored_reqs = h.drain_requests();
    let has_restored_fullscreen = |sid: WlSurfaceId, expected_output: u32| {
        restored_reqs.iter().any(|r| match r {
            Request::Toplevel(ToplevelRequest {
                surface,
                payload: ToplevelRequestPayload::SetFullscreen(Some(id)),
            }) => surface.surface == sid && *id == expected_output,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
            }) => {
                surface.surface == sid
                    && matches!(
                        &state.role,
                        Some(Role::XdgToplevel(tl))
                            if tl.fullscreen == Some(FullscreenState::Set(Some(expected_output)))
                    )
            },
            _ => false,
        })
    };
    assert!(
        has_restored_fullscreen(sid1, 1),
        "expected restored fullscreen on output 1 for sid1 in {restored_reqs:?}"
    );
    assert!(
        has_restored_fullscreen(sid2, 2),
        "expected restored fullscreen on output 2 for sid2 in {restored_reqs:?}"
    );

    // 3. Switch from 2-monitor workstation (`1_DP-1`, `2_DP-2`) to 1-monitor
    //    laptop (`1_eDP-1`, same numeric ID 1 but different physical monitor):
    //    `1_eDP-1` MUST be advertised BEFORE `1_DP-1` is removed, and `2_DP-2`
    //    MUST stay live until `OutputEvent::SyncComplete` so the nested
    //    compositor never hits a transient 0-output drop.
    h.client_data.registry_events.clear();
    h.connect_wprsc();
    let conn3 = h.conn_id.unwrap();
    let _ = h.drain_requests();

    h.state.handle_event(
        conn3,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(make_output(
            1, "eDP-1", "BOE", "Panel", 0, 60_000,
        ))))),
    );
    h.roundtrip();
    h.roundtrip();

    let edp_add_idx = h
        .client_data
        .registry_events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                WireRegistryEvent::Global { interface, .. } if interface == "wl_output"
            )
        })
        .expect("replacement 1_eDP-1 global must be advertised");
    let dp1_remove_idx = h
        .client_data
        .registry_events
        .iter()
        .position(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_dp1))
        .expect("replaced 1_DP-1 global must be removed");
    assert!(
        edp_add_idx < dp1_remove_idx,
        "new 1_eDP-1 must be advertised strictly before old 1_DP-1 is removed"
    );
    assert!(
        !h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_dp2)),
        "stale 2_DP-2 must remain until OutputEvent::SyncComplete"
    );
    let g_edp1 = find_output_global(&h, "1_eDP-1");
    assert_ne!(g_edp1, g_dp1);

    h.state.handle_event(
        conn3,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    h.roundtrip();
    assert!(
        h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_dp2)),
        "OutputEvent::SyncComplete must prune remaining stale 2_DP-2"
    );
    assert_eq!(h.state.outputs.len(), 1);
    assert!(h.state.outputs.contains_key(&1));

    // 4. Switch from 1-monitor laptop (`1_eDP-1`) to 2-monitor workstation with
    //    disjoint IDs (`10_DP-1`, `20_DP-2`): both new globals appear before
    //    `1_eDP-1` is removed on `SyncComplete`.
    h.client_data.registry_events.clear();
    h.connect_wprsc();
    let conn4 = h.conn_id.unwrap();
    let _ = h.drain_requests();

    for out in [
        make_output(10, "DP-1", "Dell", "U2720Q", 0, 60_000),
        make_output(20, "DP-2", "Dell", "U2720Q", 1920, 60_000),
    ] {
        h.state.handle_event(
            conn4,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(out)))),
        );
    }
    h.roundtrip();
    h.roundtrip();
    assert!(
        !h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_edp1)),
        "1_eDP-1 must stay live while new disjoint outputs are advertised"
    );
    h.state.handle_event(
        conn4,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    h.roundtrip();
    assert!(
        h.client_data
            .registry_events
            .iter()
            .any(|ev| matches!(ev, WireRegistryEvent::GlobalRemove { name } if *name == g_edp1)),
        "OutputEvent::SyncComplete must remove old 1_eDP-1"
    );
    assert_eq!(h.state.outputs.len(), 2);
    assert!(h.state.outputs.contains_key(&10));
    assert!(h.state.outputs.contains_key(&20));
}

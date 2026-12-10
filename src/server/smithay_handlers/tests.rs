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

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay::wayland::compositor;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;

use super::*;
use crate::serialization::ClientId as WireClientId;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::Move;
use crate::serialization::xdg_shell::Resize;
use crate::serialization::xdg_shell::ToplevelRequestPayload;
use crate::server::proto_conv::ClientIdExt;
use crate::server::proto_conv::ClientSurfaceExt;
use crate::server::proto_conv::WlSurfaceIdExt;

struct MiniServer {
    compositor_state: CompositorState,
    committed: Vec<(WireClientId, WlSurfaceId, u32)>,
}

impl CompositorHandler for MiniServer {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().compositor_state
    }

    fn commit(&mut self, surface: &ServerWlSurface) {
        let cs = ClientSurface::from_surface(surface).unwrap();
        let data_id = compositor::with_states(surface, WlSurfaceId::from_surface_data);
        assert_eq!(data_id, cs.surface);
        self.committed
            .push((cs.client, cs.surface, surface.id().protocol_id()));
    }
}

smithay::delegate_dispatch2!(MiniServer);

#[derive(Default)]
struct MiniClient {
    compositor: Option<wl_compositor::WlCompositor>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for MiniClient {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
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
            state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for MiniClient {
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

delegate_noop!(MiniClient: ignore wl_compositor::WlCompositor);
delegate_noop!(MiniClient: ignore wl_surface::WlSurface);

fn roundtrip(
    display: &mut Display<MiniServer>,
    server: &mut MiniServer,
    conn: &Connection,
    queue: &mut EventQueue<MiniClient>,
    client: &mut MiniClient,
) {
    let done = Arc::new(AtomicBool::new(false));
    let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
    conn.flush().unwrap();
    display.dispatch_clients(server).unwrap();
    display.flush_clients().unwrap();
    while !done.load(Ordering::Acquire) {
        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        queue.dispatch_pending(client).unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_monotonic_client_and_surface_ids_across_clients_and_protocol_reuse() {
    let mut display: Display<MiniServer> = Display::new().unwrap();
    let mut dh = display.handle();
    let mut server = MiniServer {
        compositor_state: CompositorState::new::<MiniServer>(&dh),
        committed: Vec::new(),
    };

    let (tx, rx) = crossbeam_channel::unbounded();
    let writer = DiscardingSender {
        sender: tx,
        actually_send: Arc::new(AtomicBool::new(true)),
    };

    let (srv_a, cli_a) = UnixStream::pair().unwrap();
    let (srv_b, cli_b) = UnixStream::pair().unwrap();
    dh.insert_client(srv_a, Arc::new(ClientState::new(writer.clone())))
        .unwrap();
    dh.insert_client(srv_b, Arc::new(ClientState::new(writer)))
        .unwrap();

    let conn_a = Connection::from_socket(cli_a).unwrap();
    let mut queue_a: EventQueue<MiniClient> = conn_a.new_event_queue();
    let qh_a = queue_a.handle();
    let mut data_a = MiniClient::default();
    let _reg_a = conn_a.display().get_registry(&qh_a, ());
    roundtrip(
        &mut display,
        &mut server,
        &conn_a,
        &mut queue_a,
        &mut data_a,
    );

    let conn_b = Connection::from_socket(cli_b).unwrap();
    let mut queue_b: EventQueue<MiniClient> = conn_b.new_event_queue();
    let qh_b = queue_b.handle();
    let mut data_b = MiniClient::default();
    let reg_b = conn_b.display().get_registry(&qh_b, ());
    roundtrip(
        &mut display,
        &mut server,
        &conn_b,
        &mut queue_b,
        &mut data_b,
    );

    let comp_a = data_a.compositor.clone().unwrap();
    let comp_b = data_b.compositor.clone().unwrap();

    let surf_a1 = comp_a.create_surface(&qh_a, ());
    surf_a1.commit();
    roundtrip(
        &mut display,
        &mut server,
        &conn_a,
        &mut queue_a,
        &mut data_a,
    );

    let surf_b1 = comp_b.create_surface(&qh_b, ());
    surf_b1.commit();
    roundtrip(
        &mut display,
        &mut server,
        &conn_b,
        &mut queue_b,
        &mut data_b,
    );

    let (client_a_id, surf_a1_id, proto_a1) = server.committed[0];
    let (client_b_id, surf_b1_id, proto_b1) = server.committed[1];
    assert!(client_a_id.0 > 0 && client_b_id.0 > client_a_id.0);
    assert!(surf_a1_id.0 > 0 && surf_b1_id.0 > surf_a1_id.0);
    assert_eq!(proto_a1, proto_b1);

    // Re-committing surf_a1 keeps the exact same monotonic WlSurfaceId.
    surf_a1.commit();
    roundtrip(
        &mut display,
        &mut server,
        &conn_a,
        &mut queue_a,
        &mut data_a,
    );
    assert_eq!(server.committed[2], (client_a_id, surf_a1_id, proto_a1));

    // Destroying surf_a1 and creating a new surface reuses protocol ID but allocates a fresh WlSurfaceId.
    surf_a1.destroy();
    roundtrip(
        &mut display,
        &mut server,
        &conn_a,
        &mut queue_a,
        &mut data_a,
    );
    let surf_a2 = comp_a.create_surface(&qh_a, ());
    assert_eq!(surf_a2.id().protocol_id(), proto_a1);
    surf_a2.commit();
    roundtrip(
        &mut display,
        &mut server,
        &conn_a,
        &mut queue_a,
        &mut data_a,
    );
    let (client_a2_id, surf_a2_id, proto_a2) = server.committed[3];
    assert_eq!(client_a2_id, client_a_id);
    assert_eq!(proto_a2, proto_a1);
    assert!(surf_a2_id.0 > surf_b1_id.0);

    // Disconnecting client B emits ClientDisconnected with client B's monotonic ClientId.
    drop(surf_b1);
    drop(comp_b);
    drop(reg_b);
    drop(qh_b);
    drop(queue_b);
    drop(data_b);
    drop(conn_b);
    display.dispatch_clients(&mut server).unwrap();
    display.flush_clients().unwrap();

    let disconnected: Vec<WireClientId> = rx
        .try_iter()
        .filter_map(|msg| match msg {
            SendType::Object(Request::ClientDisconnected(id)) => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(disconnected, vec![client_b_id]);
}

#[test]
#[cfg_attr(miri, ignore)]
#[should_panic(expected = "Wayland client missing ClientState")]
fn test_client_id_new_panics_without_client_state() {
    struct NoClientState;
    impl ClientData for NoClientState {
        fn initialized(&self, _client_id: BackendClientId) {}
        fn disconnected(&self, _client_id: BackendClientId, _reason: DisconnectReason) {}
    }

    let display: Display<()> = Display::new().unwrap();
    let (server_sock, _client_sock) = UnixStream::pair().unwrap();
    let client = display
        .handle()
        .insert_client(server_sock, Arc::new(NoClientState))
        .unwrap();
    let _ = WireClientId::from_client(&client);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_indexed_xdg_shell_lookups_track_create_destroy_and_reuse() {
    use smithay::reexports::calloop::EventLoop;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_popup;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

    use crate::serialization::Serializer;

    #[derive(Default)]
    struct XdgClient {
        compositor: Option<wl_compositor::WlCompositor>,
        wm_base: Option<xdg_wm_base::XdgWmBase>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for XdgClient {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
            {
                if interface == "wl_compositor" {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                } else if interface == "xdg_wm_base" {
                    state.wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for XdgClient {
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

    delegate_noop!(XdgClient: ignore wl_compositor::WlCompositor);
    delegate_noop!(XdgClient: ignore wl_surface::WlSurface);
    delegate_noop!(XdgClient: ignore xdg_wm_base::XdgWmBase);
    delegate_noop!(XdgClient: ignore xdg_positioner::XdgPositioner);
    delegate_noop!(XdgClient: ignore xdg_surface::XdgSurface);
    delegate_noop!(XdgClient: ignore xdg_toplevel::XdgToplevel);
    delegate_noop!(XdgClient: ignore xdg_popup::XdgPopup);

    let rt = |display: &mut Display<WprsServerState>,
              state: &mut WprsServerState,
              conn: &Connection,
              queue: &mut EventQueue<XdgClient>,
              client: &mut XdgClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            queue.dispatch_pending(client).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let (serializer, _rx) = Serializer::new_test();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        false,
        Duration::from_millis(16),
        false,
    )
    .unwrap();
    assert!(state.seat.get_keyboard().is_some());
    assert!(state.seat.get_pointer().is_some());

    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    let writer = state.serializer.writer().into_inner();
    display
        .handle()
        .insert_client(srv_sock, Arc::new(ClientState::new(writer)))
        .unwrap();

    let conn = Connection::from_socket(cli_sock).unwrap();
    let mut queue: EventQueue<XdgClient> = conn.new_event_queue();
    let qh = queue.handle();
    let mut client = XdgClient::default();
    let _reg = conn.display().get_registry(&qh, ());
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);

    let comp = client.compositor.clone().unwrap();
    let wm = client.wm_base.clone().unwrap();

    // Unknown surface IDs return None in O(1).
    assert!(state.find_toplevel_surface(WlSurfaceId(999_999)).is_none());
    assert!(state.find_popup_surface(WlSurfaceId(999_999)).is_none());

    // Creating an xdg_toplevel indexes it immediately (before commit).
    let tl_surf = comp.create_surface(&qh, ());
    let tl_xdg = wm.get_xdg_surface(&tl_surf, &qh, ());
    let tl = tl_xdg.get_toplevel(&qh, ());
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);
    assert_eq!(state.toplevel_surfaces.len(), 1);
    let tl_id = *state.object_map.keys().next().unwrap();
    assert!(state.find_toplevel_surface(tl_id).is_some());
    assert!(state.find_popup_surface(tl_id).is_none());

    // Creating a popup indexes it cleanly too.
    let pos = wm.create_positioner(&qh, ());
    pos.set_size(100, 50);
    pos.set_anchor_rect(0, 0, 10, 10);
    let pop_surf = comp.create_surface(&qh, ());
    let pop_xdg = wm.get_xdg_surface(&pop_surf, &qh, ());
    let pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &qh, ());
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);
    assert_eq!(state.popup_surfaces.len(), 1);
    let pop_id = *state.object_map.keys().find(|&&id| id != tl_id).unwrap();
    assert!(state.find_popup_surface(pop_id).is_some());

    // Destroying popup & toplevel removes them from the index.
    pop.destroy();
    pop_xdg.destroy();
    pop_surf.destroy();
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);
    assert!(state.popup_surfaces.is_empty());
    assert!(state.find_popup_surface(pop_id).is_none());

    tl.destroy();
    tl_xdg.destroy();
    tl_surf.destroy();
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);
    assert!(state.toplevel_surfaces.is_empty());
    assert!(state.find_toplevel_surface(tl_id).is_none());

    // Reusing a fresh toplevel allocates a new WlSurfaceId and resolves cleanly.
    let tl2_surf = comp.create_surface(&qh, ());
    let tl2_xdg = wm.get_xdg_surface(&tl2_surf, &qh, ());
    let _tl2 = tl2_xdg.get_toplevel(&qh, ());
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);
    assert_eq!(state.toplevel_surfaces.len(), 1);
    let tl2_id = *state.object_map.keys().next().unwrap();
    assert_ne!(tl2_id, tl_id);
    assert!(state.find_toplevel_surface(tl2_id).is_some());
    assert!(state.find_toplevel_surface(tl_id).is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_move_and_resize_serial_lookup_is_nondestructive() {
    use smithay::reexports::calloop::EventLoop;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat as cli_wl_seat;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

    use crate::serialization::RecvType;
    use crate::serialization::Serializer;

    #[derive(Default)]
    struct SerialClient {
        compositor: Option<wl_compositor::WlCompositor>,
        wm_base: Option<xdg_wm_base::XdgWmBase>,
        seat: Option<cli_wl_seat::WlSeat>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for SerialClient {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for SerialClient {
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

    delegate_noop!(SerialClient: ignore wl_compositor::WlCompositor);
    delegate_noop!(SerialClient: ignore wl_surface::WlSurface);
    delegate_noop!(SerialClient: ignore xdg_wm_base::XdgWmBase);
    delegate_noop!(SerialClient: ignore xdg_surface::XdgSurface);
    delegate_noop!(SerialClient: ignore xdg_toplevel::XdgToplevel);
    delegate_noop!(SerialClient: ignore cli_wl_seat::WlSeat);

    let rt = |display: &mut Display<WprsServerState>,
              state: &mut WprsServerState,
              conn: &Connection,
              queue: &mut EventQueue<SerialClient>,
              client: &mut SerialClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            queue.dispatch_pending(client).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let (serializer, rx) = Serializer::new_test();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        false,
        Duration::from_millis(16),
        false,
    )
    .unwrap();
    state.handle_event(RecvType::Connected);

    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    let writer = state.serializer.writer().into_inner();
    display
        .handle()
        .insert_client(srv_sock, Arc::new(ClientState::new(writer)))
        .unwrap();

    let conn = Connection::from_socket(cli_sock).unwrap();
    let mut queue: EventQueue<SerialClient> = conn.new_event_queue();
    let qh = queue.handle();
    let mut client = SerialClient::default();
    let _reg = conn.display().get_registry(&qh, ());
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);

    let comp = client.compositor.clone().unwrap();
    let wm = client.wm_base.clone().unwrap();
    let seat = client.seat.clone().unwrap();

    let surf = comp.create_surface(&qh, ());
    let xdg = wm.get_xdg_surface(&surf, &qh, ());
    let tl = xdg.get_toplevel(&qh, ());
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);

    let server_serial = state.session_mut().serial_map.insert(777);
    while rx.try_recv().is_ok() {}

    tl._move(&seat, u32::from(server_serial));
    tl.resize(
        &seat,
        u32::from(server_serial),
        xdg_toplevel::ResizeEdge::BottomRight,
    );
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);

    let payloads: Vec<ToplevelRequestPayload> = rx
        .try_iter()
        .filter_map(|msg| match msg {
            SendType::Object(Request::Toplevel(req)) => Some(req.payload),
            _ => None,
        })
        .collect();
    assert_eq!(payloads.len(), 2);
    assert!(matches!(
        payloads[0],
        ToplevelRequestPayload::Move(Move { serial: 777 })
    ));
    assert!(matches!(
        payloads[1],
        ToplevelRequestPayload::Resize(Resize { serial: 777, .. })
    ));
}

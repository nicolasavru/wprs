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
use wayland_client::Connection;
use wayland_client::Dispatch;
use wayland_client::EventQueue;
use wayland_client::Proxy;
use wayland_client::QueueHandle;
use wayland_client::delegate_noop;
use wayland_client::protocol::wl_callback;
use wayland_client::protocol::wl_compositor;
use wayland_client::protocol::wl_registry;
use wayland_client::protocol::wl_surface;
use wprs_protocol::serialization::ClientId as WireClientId;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::Move;
use wprs_protocol::serialization::xdg_shell::Resize;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::xdg_shell::WmCapabilities;

use super::*;
use crate::proto_conv::ClientIdExt;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::WlSurfaceIdExt;

fn drain_requests_from(
    rx: &wprs_protocol::serialization::PriorityReceiver<SendType<Request>>,
) -> Vec<Request> {
    let mut out = Vec::new();
    while let Ok(msg) = rx.try_recv() {
        if let SendType::Object(req) = msg {
            out.push(req);
        }
    }
    out
}

fn drain_messages_from(
    rx: &wprs_protocol::serialization::PriorityReceiver<SendType<Request>>,
) -> Vec<SendType<Request>> {
    let mut out = Vec::new();
    while let Ok(msg) = rx.try_recv() {
        out.push(msg);
    }
    out
}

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

    let (writer, rx) = SerializerWriter::new_test_writer();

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
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_positioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base;
    use wprs_protocol::serialization::Serializer;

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
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    assert!(state.seat.get_keyboard().is_some());
    assert!(state.seat.get_pointer().is_some());

    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    let writer = state.serializer.writer();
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
    use wayland_client::protocol::wl_seat as cli_wl_seat;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;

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
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    let writer = state.serializer.writer();
    let srv_client = display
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
    surf.commit();
    rt(&mut display, &mut state, &conn, &mut queue, &mut client);

    let sid = *state
        .object_map
        .keys()
        .next()
        .expect("committed toplevel surface must be tracked");
    state.handle_event(
        conn_id,
        RecvType::Object(wprs_protocol::serialization::Event::PointerFrame(vec![
            wprs_protocol::serialization::wayland::PointerEvent {
                surface_id: sid,
                position: (10.0, 10.0).into(),
                kind: wprs_protocol::serialization::wayland::PointerEventKind::Enter {
                    serial: 776,
                },
            },
        ])),
    );
    let server_serial = state.session_mut().serial_map.insert(
        <serialization::ClientId as crate::proto_conv::ClientIdExt>::from_client(&srv_client),
        crate::serial_map::SerialKind::PointerButtonPress,
        777,
    );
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

#[test]
fn test_sync_subsurface_role() {
    use wprs_protocol::serialization::wayland::ContentType;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SubSurfaceState;
    use wprs_protocol::serialization::wayland::SurfaceState;

    let make_surface_state = |id: u64, role: Option<Role>| SurfaceState {
        client: WireClientId(1),
        id: WlSurfaceId(id),
        buffer: None,
        role,
        buffer_delta: None,
        buffer_scale: 1,
        buffer_transform: None,
        opaque_region: None,
        input_region: None,
        z_ordered_children: Vec::new(),
        damage: None,
        output_ids: Vec::new(),
        viewport_state: None,
        content_type: ContentType::None,
        presentation_hint: wprs_protocol::serialization::wayland::PresentationHint::Vsync,
        fifo: wprs_protocol::serialization::wayland::FifoCommitState::default(),
        commit_timing_delay_ns: None,
        alpha_multiplier: None,
        blur_region: None,
        color_description: None,
        xdg_surface_state: None,
    };

    let p1 = WlSurfaceId(10);
    let p2 = WlSurfaceId(20);

    // Initial attach creates `Role::SubSurface`.
    let mut state = make_surface_state(1, None);
    sync_subsurface_role(&mut state, true, Some(p1));
    assert_eq!(
        state.role,
        Some(Role::SubSurface(SubSurfaceState {
            parent: p1,
            location: (0, 0).into(),
            sync: true,
        }))
    );

    // Reparenting updates `parent` in place.
    sync_subsurface_role(&mut state, true, Some(p2));
    assert_eq!(
        state.role,
        Some(Role::SubSurface(SubSurfaceState {
            parent: p2,
            location: (0, 0).into(),
            sync: true,
        }))
    );

    // Detached subsurface clears `role` to `None`.
    sync_subsurface_role(&mut state, true, None);
    assert_eq!(state.role, None);

    // Non-subsurface roles are untouched.
    let mut toplevel = make_surface_state(2, Some(Role::XdgToplevel(Default::default())));
    sync_subsurface_role(&mut toplevel, false, None);
    assert!(matches!(toplevel.role, Some(Role::XdgToplevel(_))));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_subsurface_reparent_and_detach_wire() {
    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
    use wayland_client::protocol::wl_subsurface::WlSubsurface;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SubSurfaceState;
    use wprs_protocol::serialization::wayland::SubsurfacePosition;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    #[derive(Default)]
    struct WireClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        subcompositor: Option<WlSubcompositor>,
        xdg_wm_base: Option<XdgWmBase>,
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
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor =
                            Some(registry.bind::<wl_compositor::WlCompositor, _, _>(
                                name,
                                version.min(6),
                                qh,
                                (),
                            ));
                    },
                    "wl_subcompositor" => {
                        state.subcompositor = Some(registry.bind::<WlSubcompositor, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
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

    delegate_noop!(WireClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(WireClientData: ignore WlSubcompositor);
    delegate_noop!(WireClientData: ignore ClientWlSurface);
    delegate_noop!(WireClientData: ignore WlSubsurface);
    delegate_noop!(WireClientData: ignore xdg_toplevel::XdgToplevel);

    impl Dispatch<XdgWmBase, ()> for WireClientData {
        fn event(
            _state: &mut Self,
            wm_base: &XdgWmBase,
            event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wayland_protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } =
                event
            {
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

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
    let qh = event_queue.handle();
    let mut client_data = WireClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

    let mut roundtrip = |display: &mut Display<WprsServerState>,
                         state: &mut WprsServerState,
                         conn: &Connection,
                         event_queue: &mut EventQueue<WireClientData>,
                         client_data: &mut WireClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn
            .display()
            .sync(&event_queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            event_queue.dispatch_pending(client_data).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
        state.drain_pending_encode(&mut event_loop);
        display.flush_clients().unwrap();
    };
    let drain_requests = || -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_surface_id = |state: &WprsServerState, surface: &ClientWlSurface| -> WlSurfaceId {
        let protocol_id = surface.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == protocol_id).then_some(sid))
            .expect("surface not registered in object_map")
    };

    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    drain_requests();

    let compositor = client_data.compositor.clone().unwrap();
    let subcompositor = client_data.subcompositor.clone().unwrap();
    let xdg_wm_base = client_data.xdg_wm_base.clone().unwrap();

    let p1 = compositor.create_surface(&qh, ());
    let p2 = compositor.create_surface(&qh, ());
    let child = compositor.create_surface(&qh, ());

    // Attach `child` to `p1` (desync, offset (10, 20)) and commit both.
    // Because `wl_subsurface.set_position` is double-buffered on the parent's
    // commit, `child.commit()` before `p1.commit()` still reports `(0, 0)`,
    // while `p1.commit()` carries `(10, 20)` in `z_ordered_children`.
    let sub1 = subcompositor.get_subsurface(&child, &p1, &qh, ());
    sub1.set_desync();
    sub1.set_position(10, 20);
    child.commit();
    p1.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );

    let p1_id = server_surface_id(&state, &p1);
    let child_id = server_surface_id(&state, &child);
    let reqs = drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && st.role == Some(Role::SubSurface(SubSurfaceState {
                parent: p1_id,
                location: (0, 0).into(),
                sync: false,
            }))
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == p1_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: child_id,
                position: (10, 20).into(),
            })
    )));

    // Destroy `p1` BEFORE `sub1` (orphans `child`, leaving `child` desync
    // and parentless): `child`'s next commit must clear `role` to `None`
    // and must not leak `child_id` into `sync_tree`.
    p1.destroy();
    child.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let reqs = drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Destroyed,
        }) if surface.surface == p1_id
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id && st.role.is_none()
    )));
    assert!(!state.session_mut().sync_tree.is_dirty_sync(child_id));

    // Destroy old inert `sub1` and reparent the reused `child` onto `p2`
    // (default sync=true, offset (30, 40)), like Firefox reusing a tooltip
    // child surface across tooltip windows.
    sub1.destroy();
    let sub2 = subcompositor.get_subsurface(&child, &p2, &qh, ());
    sub2.set_position(30, 40);
    child.commit();
    p2.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );

    let p2_id = server_surface_id(&state, &p2);
    let reqs = drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && matches!(
                st.role,
                Some(Role::SubSurface(SubSurfaceState {
                    parent,
                    sync: true,
                    ..
                })) if parent == p2_id
            )
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == p2_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: child_id,
                position: (30, 40).into(),
            })
    )));

    // Direct reparent from live `p2` to toplevel `p3` without an
    // intermediate detached commit on `child` must update `parent` to `p3`
    // and survive reconnect `sync_surface_tree`.
    let p3 = compositor.create_surface(&qh, ());
    let p3_xdg = xdg_wm_base.get_xdg_surface(&p3, &qh, ());
    let _p3_toplevel = p3_xdg.get_toplevel(&qh, ());
    sub2.destroy();
    let _sub3 = subcompositor.get_subsurface(&child, &p3, &qh, ());
    child.commit();
    p3.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );

    let p3_id = server_surface_id(&state, &p3);
    let reqs = drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && matches!(
                st.role,
                Some(Role::SubSurface(SubSurfaceState { parent, .. })) if parent == p3_id
            )
    )));

    // Reconnect: `sync_surface_tree` must send live `parent == p3_id` and
    // live `z_ordered_children` without deadlocking `PrivateSurfaceData`.
    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id2,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let sync_reqs = drain_requests_from(&rx2);
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == p3_id
            && st.z_ordered_children.iter().any(|c| c.id == child_id)
    )));
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && matches!(
                st.role,
                Some(Role::SubSurface(SubSurfaceState { parent, .. })) if parent == p3_id
            )
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pre_commit_toplevel_requests_and_reuse_commits_wire() {
    use std::os::fd::AsFd;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_buffer::WlBuffer;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
    use wayland_protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::DecorationMode;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;

    #[derive(Default)]
    struct WireClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        xdg_wm_base: Option<XdgWmBase>,
        xdg_decoration_manager: Option<ZxdgDecorationManagerV1>,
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
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor =
                            Some(registry.bind::<wl_compositor::WlCompositor, _, _>(
                                name,
                                version.min(6),
                                qh,
                                (),
                            ));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind::<wl_shm::WlShm, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    "zxdg_decoration_manager_v1" => {
                        state.xdg_decoration_manager =
                            Some(registry.bind::<ZxdgDecorationManagerV1, _, _>(
                                name,
                                version.min(1),
                                qh,
                                (),
                            ));
                    },
                    _ => {},
                }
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

    delegate_noop!(WireClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(WireClientData: ignore ClientWlSurface);
    delegate_noop!(WireClientData: ignore wl_shm::WlShm);
    delegate_noop!(WireClientData: ignore WlShmPool);
    delegate_noop!(WireClientData: ignore WlBuffer);
    delegate_noop!(WireClientData: ignore xdg_toplevel::XdgToplevel);
    delegate_noop!(WireClientData: ignore ZxdgDecorationManagerV1);
    delegate_noop!(WireClientData: ignore zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1);

    impl Dispatch<XdgWmBase, ()> for WireClientData {
        fn event(
            _state: &mut Self,
            wm_base: &XdgWmBase,
            event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wayland_protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } =
                event
            {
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

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
    let qh = event_queue.handle();
    let mut client_data = WireClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

    let mut roundtrip = |display: &mut Display<WprsServerState>,
                         state: &mut WprsServerState,
                         conn: &Connection,
                         event_queue: &mut EventQueue<WireClientData>,
                         client_data: &mut WireClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn
            .display()
            .sync(&event_queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            event_queue.dispatch_pending(client_data).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
        state.drain_pending_encode(&mut event_loop);
        display.flush_clients().unwrap();
    };
    let drain_requests = || -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_surface_id = |state: &WprsServerState, surface: &ClientWlSurface| -> WlSurfaceId {
        let protocol_id = surface.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == protocol_id).then_some(sid))
            .expect("surface not registered in object_map")
    };

    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    drain_requests();

    let compositor = client_data.compositor.clone().unwrap();
    let shm = client_data.shm.clone().unwrap();
    let xdg_wm_base = client_data.xdg_wm_base.clone().unwrap();
    let dec_mgr = client_data.xdg_decoration_manager.clone().unwrap();

    // 1. Startup sequence: `get_toplevel` + `get_toplevel_decoration`
    // + `set_mode(ServerSide)` + `unset_maximized()` BEFORE initial commit.
    // No `Request::Toplevel` may be sent before the initial commit.
    let surface = compositor.create_surface(&qh, ());
    let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &qh, ());
    let toplevel = xdg_surf.get_toplevel(&qh, ());
    let dec = dec_mgr.get_toplevel_decoration(&toplevel, &qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    toplevel.unset_maximized();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );

    let pre_commit_reqs = drain_requests();
    assert!(
        pre_commit_reqs.is_empty(),
        "expected no requests before initial commit, got {pre_commit_reqs:?}"
    );

    // Initial bufferless commit carries the buffered `maximized` and
    // `decoration_intent` state.
    surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let surface_id = server_surface_id(&state, &surface);
    let init_reqs = drain_requests();
    assert!(init_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl))
                    if tl.maximized == Some(false)
                        && tl.decoration_intent
                            == wprs_protocol::serialization::xdg_shell::DecorationIntent::Server
            )
    )));

    // 2. Post-commit `set_maximized` forwards `ToplevelRequest` and
    // post-commit `set_mode(ClientSide)` forwards a dedicated
    // `SetDecorationIntent` request without issuing a synthetic commit.
    toplevel.set_maximized();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let post_reqs = drain_requests();
    assert!(post_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetMaximized,
        }) if surface.surface == surface_id
    )));
    assert!(post_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetDecorationIntent(
                wprs_protocol::serialization::xdg_shell::DecorationIntent::Client
            ),
        }) if surface.surface == surface_id
    )));
    assert!(
        !post_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) if surface.surface == surface_id
        )),
        "Post-commit decoration change must not emit a synthetic SurfaceRequest::Commit.",
    );

    // 3. `attach(buffer)` -> `attach(NULL)` unmap -> bufferless remap commit
    // must NOT be deduplicated away.
    let shm_path = std::env::temp_dir().join(format!(
        "wprs_shm_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.set_len(4).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 4, &qh, ());
    let buffer = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Argb8888, &qh, ());

    // Deliver the deferred host configure so attaching a buffer is valid.
    state.handle_event(
        conn_id,
        RecvType::Object(wprs_protocol::serialization::Event::Toplevel(
            wprs_protocol::serialization::xdg_shell::ToplevelEvent::Configure(
                wprs_protocol::serialization::xdg_shell::ToplevelConfigure {
                    surface_id,
                    serial: 1,
                    new_size: (None, None).into(),
                    suggested_bounds: None,
                    decoration_mode: DecorationMode::Client,
                    state: wprs_protocol::serialization::xdg_shell::WindowState::ACTIVATED,
                    capabilities: wprs_protocol::serialization::xdg_shell::WmCapabilities::ALL,
                    session_restored: false,
                },
            ),
        )),
    );
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );

    surface.attach(Some(&buffer), 0, 0);
    surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    drain_requests();

    surface.attach(None, 0, 0);
    surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let unmap_reqs = drain_requests();
    assert!(unmap_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id && st.buffer == Some(BufferAssignment::Removed)
    )));

    // Remap commit (bufferless, identical metadata) must still be sent.
    surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let remap_reqs = drain_requests();
    assert!(
        remap_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id && st.buffer.is_none()
        )),
        "expected bufferless remap Commit after attach(NULL), got {remap_reqs:?}"
    );

    // 4. `Hide()` -> `Show()` reusing the same `wl_surface`:
    // destroying `xdg_toplevel` sends `Destroyed`, recreating it suppresses
    // pre-commit `unset_maximized()`, and the bufferless initial commit is
    // forwarded instead of deduplicated against the mutated `SurfaceState`.
    dec.destroy();
    toplevel.destroy();
    xdg_surf.destroy();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let hide_reqs = drain_requests();
    assert!(hide_reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::Destroyed,
        }) if surface.surface == surface_id
    )));

    let xdg_surf2 = xdg_wm_base.get_xdg_surface(&surface, &qh, ());
    let toplevel2 = xdg_surf2.get_toplevel(&qh, ());
    toplevel2.unset_maximized();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    assert!(
        drain_requests().is_empty(),
        "recreated toplevel must not send pre-commit requests"
    );

    surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let show_reqs = drain_requests();
    assert!(
        show_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(&st.role, Some(Role::XdgToplevel(tl)) if tl.maximized == Some(false))
        )),
        "reused wl_surface initial bufferless commit was dropped: {show_reqs:?}"
    );

    // 5. Uncommitted toplevel is skipped by reconnect `sync_surface_tree`
    // and does not emit `ToplevelRequestPayload::Destroyed` if destroyed
    // before committing.
    let uncommitted_surf = compositor.create_surface(&qh, ());
    let uncommitted_xdg = xdg_wm_base.get_xdg_surface(&uncommitted_surf, &qh, ());
    let uncommitted_tl = uncommitted_xdg.get_toplevel(&qh, ());
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let uncommitted_id = server_surface_id(&state, &uncommitted_surf);

    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id2,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let sync_reqs = drain_requests_from(&rx2);
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(_),
        }) if surface.surface == surface_id
    )));
    assert!(!sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest { surface, .. }) if surface.surface == uncommitted_id
    )));

    uncommitted_tl.destroy();
    uncommitted_xdg.destroy();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let destroy_uncommitted_reqs = drain_requests();
    assert!(
        !destroy_uncommitted_reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest { surface, .. }) if surface.surface == uncommitted_id
        )),
        "destroying uncommitted toplevel sent premature Destroyed: {destroy_uncommitted_reqs:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_skip_zombie_roleless_commit_and_nonreactive_popup_configure_wire() {
    use std::os::fd::AsFd;

    use smithay::reexports::calloop::EventLoop;
    use smithay::wayland::shell::xdg::XdgPopupSurfaceData;
    use wayland_client::protocol::wl_buffer::WlBuffer;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
    use wayland_client::protocol::wl_subsurface::WlSubsurface;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
    use wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_positioner::XdgPositioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::PopupConfigure;
    use wprs_protocol::serialization::xdg_shell::PopupConfigureKind;
    use wprs_protocol::serialization::xdg_shell::PopupEvent;
    use wprs_protocol::serialization::xdg_shell::PopupRequest;
    use wprs_protocol::serialization::xdg_shell::PopupRequestPayload;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;

    #[derive(Default)]
    struct WireClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        subcompositor: Option<WlSubcompositor>,
        shm: Option<wl_shm::WlShm>,
        viewporter: Option<WpViewporter>,
        xdg_wm_base: Option<XdgWmBase>,
        popup_configures: Vec<(i32, i32, i32, i32)>,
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
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor =
                            Some(registry.bind::<wl_compositor::WlCompositor, _, _>(
                                name,
                                version.min(6),
                                qh,
                                (),
                            ));
                    },
                    "wl_subcompositor" => {
                        state.subcompositor = Some(registry.bind::<WlSubcompositor, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind::<wl_shm::WlShm, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    },
                    "wp_viewporter" => {
                        state.viewporter =
                            Some(registry.bind::<WpViewporter, _, _>(name, version.min(1), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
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

    delegate_noop!(WireClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(WireClientData: ignore WlSubcompositor);
    delegate_noop!(WireClientData: ignore ClientWlSurface);
    delegate_noop!(WireClientData: ignore WlSubsurface);
    delegate_noop!(WireClientData: ignore wl_shm::WlShm);
    delegate_noop!(WireClientData: ignore WlShmPool);
    delegate_noop!(WireClientData: ignore WlBuffer);
    delegate_noop!(WireClientData: ignore WpViewporter);
    delegate_noop!(WireClientData: ignore WpViewport);
    delegate_noop!(WireClientData: ignore XdgPositioner);
    delegate_noop!(WireClientData: ignore xdg_toplevel::XdgToplevel);

    impl Dispatch<XdgWmBase, ()> for WireClientData {
        fn event(
            _state: &mut Self,
            wm_base: &XdgWmBase,
            event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wayland_protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } =
                event
            {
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

    impl Dispatch<xdg_popup::XdgPopup, ()> for WireClientData {
        fn event(
            state: &mut Self,
            _popup: &xdg_popup::XdgPopup,
            event: xdg_popup::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_popup::Event::Configure {
                x,
                y,
                width,
                height,
            } = event
            {
                state.popup_configures.push((x, y, width, height));
            }
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
    let qh = event_queue.handle();
    let mut client_data = WireClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

    let mut roundtrip = |display: &mut Display<WprsServerState>,
                         state: &mut WprsServerState,
                         conn: &Connection,
                         event_queue: &mut EventQueue<WireClientData>,
                         client_data: &mut WireClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn
            .display()
            .sync(&event_queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            event_queue.dispatch_pending(client_data).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
        state.drain_pending_encode(&mut event_loop);
        display.flush_clients().unwrap();
    };
    let drain_requests = || -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_surface_id = |state: &WprsServerState, surface: &ClientWlSurface| -> WlSurfaceId {
        let protocol_id = surface.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == protocol_id).then_some(sid))
            .expect("surface not registered in object_map")
    };

    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    drain_requests();

    let compositor = client_data.compositor.clone().unwrap();
    let subcompositor = client_data.subcompositor.clone().unwrap();
    let shm = client_data.shm.clone().unwrap();
    let viewporter = client_data.viewporter.clone().unwrap();
    let wm_base = client_data.xdg_wm_base.clone().unwrap();

    let shm_path = std::env::temp_dir().join(format!(
        "wprs_shm_zombie_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.set_len(16).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 16, &qh, ());
    let shm_buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &qh, ());

    // 1. Initial empty roleless commit (even with `wp_viewport` attached) does
    //    not emit a wire `Commit` or mark the surface committed.
    let empty_surface = compositor.create_surface(&qh, ());
    let empty_vp = viewporter.get_viewport(&empty_surface, &qh, ());
    empty_vp.set_destination(120, 90);
    empty_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let empty_sid = server_surface_id(&state, &empty_surface);
    assert!(drain_requests().is_empty());
    assert!(!state.session_mut().is_surface_committed(empty_sid));

    // 2. Toplevel destroy + trailing roleless `attach(NULL)` + `commit()` with
    //    `wp_viewport` still attached emits NO trailing `Commit`, while reuse
    //    with a fresh `xdg_toplevel` preserves the updated `viewport_state`.
    let tl_surface = compositor.create_surface(&qh, ());
    let tl_xdg = wm_base.get_xdg_surface(&tl_surface, &qh, ());
    let tl = tl_xdg.get_toplevel(&qh, ());
    let tl_vp = viewporter.get_viewport(&tl_surface, &qh, ());
    tl_vp.set_destination(640, 480);
    tl_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let tl_sid = server_surface_id(&state, &tl_surface);
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(
            wprs_protocol::serialization::xdg_shell::ToplevelEvent::Configure(
                wprs_protocol::serialization::xdg_shell::ToplevelConfigure {
                    surface_id: tl_sid,
                    serial: 1,
                    new_size: (None, None).into(),
                    suggested_bounds: None,
                    decoration_mode:
                        wprs_protocol::serialization::xdg_shell::DecorationMode::Client,
                    state: wprs_protocol::serialization::xdg_shell::WindowState::ACTIVATED,
                    capabilities: wprs_protocol::serialization::xdg_shell::WmCapabilities::ALL,
                    session_restored: false,
                },
            ),
        )),
    );
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    tl_surface.attach(Some(&shm_buf), 0, 0);
    tl_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    drain_requests();

    tl.destroy();
    tl_xdg.destroy();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    assert!(drain_requests().iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::Destroyed,
        }) if surface.surface == tl_sid
    )));

    tl_vp.set_destination(320, 240);
    tl_surface.attach(None, 0, 0);
    tl_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    assert!(drain_requests().is_empty());
    assert!(!state.session_mut().is_surface_committed(tl_sid));

    let tl_xdg2 = wm_base.get_xdg_surface(&tl_surface, &qh, ());
    let _tl2 = tl_xdg2.get_toplevel(&qh, ());
    tl_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let reuse_reqs = drain_requests();
    let reused_state = reuse_reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == tl_sid => Some(st),
            _ => None,
        })
        .expect("Reusing wl_surface with a new xdg_toplevel must forward Commit.");
    assert!(matches!(reused_state.role, Some(Role::XdgToplevel(_))));
    assert_eq!(
        reused_state.viewport_state.and_then(|vp| vp.dst),
        Some((320, 240).into()),
    );

    // 3. Roleless surface attaching a buffer or owning a subsurface child
    //    still forwards normally.
    let roleless_buf = compositor.create_surface(&qh, ());
    roleless_buf.attach(Some(&shm_buf), 0, 0);
    roleless_buf.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let roleless_buf_sid = server_surface_id(&state, &roleless_buf);
    assert!(drain_requests().iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == roleless_buf_sid && st.role.is_none() && st.buffer.is_some()
    )));

    let roleless_parent = compositor.create_surface(&qh, ());
    let sub_child = compositor.create_surface(&qh, ());
    let _sub = subcompositor.get_subsurface(&sub_child, &roleless_parent, &qh, ());
    sub_child.commit();
    roleless_parent.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let roleless_parent_sid = server_surface_id(&state, &roleless_parent);
    let sub_child_sid = server_surface_id(&state, &sub_child);
    assert!(drain_requests().iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == roleless_parent_sid
            && st.role.is_none()
            && st.z_ordered_children.iter().any(|c| c.id == sub_child_sid)
    )));

    // 4. Non-reactive popup ignores extra host configures cleanly without
    //    mutating pending geometry, while reactive popup forwards them; and
    //    trailing attach(NULL)+commit after popup destroy emits no Commit.
    let nonreactive_surface = compositor.create_surface(&qh, ());
    let nonreactive_xdg = wm_base.get_xdg_surface(&nonreactive_surface, &qh, ());
    let nonreactive_pos = wm_base.create_positioner(&qh, ());
    nonreactive_pos.set_size(200, 150);
    nonreactive_pos.set_anchor_rect(10, 10, 1, 1);
    let nonreactive_popup = nonreactive_xdg.get_popup(Some(&tl_xdg2), &nonreactive_pos, &qh, ());
    nonreactive_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let nonreactive_sid = server_surface_id(&state, &nonreactive_surface);
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: nonreactive_sid,
            serial: 1,
            position: (10, 10).into(),
            width: 200,
            height: 150,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    nonreactive_surface.attach(Some(&shm_buf), 0, 0);
    nonreactive_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    drain_requests();
    client_data.popup_configures.clear();

    for extra_kind in [PopupConfigureKind::Reactive, PopupConfigureKind::Initial] {
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
                surface_id: nonreactive_sid,
                serial: 2,
                position: (99, 88).into(),
                width: 300,
                height: 250,
                kind: extra_kind,
            }))),
        );
        roundtrip(
            &mut display,
            &mut state,
            &conn,
            &mut event_queue,
            &mut client_data,
        );
        assert!(client_data.popup_configures.is_empty());
        let popup_handle = state.find_popup_surface(nonreactive_sid).unwrap();
        let pending = compositor::with_states(popup_handle.wl_surface(), |states| {
            states
                .data_map
                .get::<XdgPopupSurfaceData>()
                .unwrap()
                .lock()
                .unwrap()
                .server_pending
        });
        assert!(pending.is_none());
    }

    nonreactive_popup.destroy();
    nonreactive_xdg.destroy();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    assert!(drain_requests().iter().any(|r| matches!(
        r,
        Request::Popup(PopupRequest {
            surface,
            payload: PopupRequestPayload::Destroyed,
        }) if surface.surface == nonreactive_sid
    )));
    nonreactive_surface.attach(None, 0, 0);
    nonreactive_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    assert!(drain_requests().is_empty());

    // Reactive v3+ popup forwards `PopupConfigureKind::Reactive`.
    let reactive_surface = compositor.create_surface(&qh, ());
    let reactive_xdg = wm_base.get_xdg_surface(&reactive_surface, &qh, ());
    let reactive_pos = wm_base.create_positioner(&qh, ());
    reactive_pos.set_size(180, 90);
    reactive_pos.set_anchor_rect(10, 10, 1, 1);
    reactive_pos.set_reactive();
    let _reactive_popup = reactive_xdg.get_popup(Some(&tl_xdg2), &reactive_pos, &qh, ());
    reactive_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    let reactive_sid = server_surface_id(&state, &reactive_surface);
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: reactive_sid,
            serial: 3,
            position: (10, 10).into(),
            width: 180,
            height: 90,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    reactive_surface.attach(Some(&shm_buf), 0, 0);
    reactive_surface.commit();
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    client_data.popup_configures.clear();

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: reactive_sid,
            serial: 4,
            position: (30, 45).into(),
            width: 210,
            height: 110,
            kind: PopupConfigureKind::Reactive,
        }))),
    );
    roundtrip(
        &mut display,
        &mut state,
        &conn,
        &mut event_queue,
        &mut client_data,
    );
    assert_eq!(client_data.popup_configures, vec![(30, 45, 210, 110)]);

    empty_vp.destroy();
    tl_vp.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connected_and_detached_toplevel_deferred_and_decoration_configures_wire() {
    use std::os::fd::AsFd;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_buffer::WlBuffer;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
    use wayland_protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::geometry::Size as SerSize;
    use wprs_protocol::serialization::xdg_shell::DecorationMode;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
    use wprs_protocol::serialization::xdg_shell::WindowState;

    #[derive(Debug, Eq, PartialEq)]
    enum ClientConfigureEvent {
        Decoration(zxdg_toplevel_decoration_v1::Mode),
        Toplevel {
            width: i32,
            height: i32,
            maximized: bool,
            activated: bool,
        },
        SurfaceConfigure,
    }

    #[derive(Default)]
    struct WireClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        xdg_wm_base: Option<XdgWmBase>,
        xdg_decoration_manager: Option<ZxdgDecorationManagerV1>,
        configures: Vec<ClientConfigureEvent>,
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
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor =
                            Some(registry.bind::<wl_compositor::WlCompositor, _, _>(
                                name,
                                version.min(6),
                                qh,
                                (),
                            ));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind::<wl_shm::WlShm, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    "zxdg_decoration_manager_v1" => {
                        state.xdg_decoration_manager =
                            Some(registry.bind::<ZxdgDecorationManagerV1, _, _>(
                                name,
                                version.min(1),
                                qh,
                                (),
                            ));
                    },
                    _ => {},
                }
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

    delegate_noop!(WireClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(WireClientData: ignore ClientWlSurface);
    delegate_noop!(WireClientData: ignore wl_shm::WlShm);
    delegate_noop!(WireClientData: ignore WlShmPool);
    delegate_noop!(WireClientData: ignore WlBuffer);
    delegate_noop!(WireClientData: ignore ZxdgDecorationManagerV1);

    impl Dispatch<XdgWmBase, ()> for WireClientData {
        fn event(
            _state: &mut Self,
            wm_base: &XdgWmBase,
            event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wayland_protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } =
                event
            {
                wm_base.pong(serial);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for WireClientData {
        fn event(
            state: &mut Self,
            xdg_surface: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                state
                    .configures
                    .push(ClientConfigureEvent::SurfaceConfigure);
                xdg_surface.ack_configure(serial);
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for WireClientData {
        fn event(
            state: &mut Self,
            _proxy: &xdg_toplevel::XdgToplevel,
            event: xdg_toplevel::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_toplevel::Event::Configure {
                width,
                height,
                states,
            } = event
            {
                let mut maximized = false;
                let mut activated = false;
                for &chunk in states.as_chunks::<4>().0 {
                    let raw = u32::from_ne_bytes(chunk);
                    if raw == xdg_toplevel::State::Maximized as u32 {
                        maximized = true;
                    } else if raw == xdg_toplevel::State::Activated as u32 {
                        activated = true;
                    }
                }
                state.configures.push(ClientConfigureEvent::Toplevel {
                    width,
                    height,
                    maximized,
                    activated,
                });
            }
        }
    }

    impl Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, ()> for WireClientData {
        fn event(
            state: &mut Self,
            _proxy: &zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1,
            event: zxdg_toplevel_decoration_v1::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let zxdg_toplevel_decoration_v1::Event::Configure {
                mode: wayland_client::WEnum::Value(mode),
            } = event
            {
                state
                    .configures
                    .push(ClientConfigureEvent::Decoration(mode));
            }
        }
    }

    let make_harness = |connected: bool| {
        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
            );
            state.handle_event(
                conn_id,
                wprs_protocol::serialization::RecvType::Object(
                    wprs_protocol::serialization::Event::Output(Box::new(
                        wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
                    )),
                ),
            );
            (conn_id, rx)
        } else {
            (0, wprs_protocol::serialization::PriorityReceiver::empty())
        };
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let mut client_data = WireClientData::default();
        let _registry = conn.display().get_registry(&qh, ());
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&qh, Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(&mut state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            event_queue.dispatch_pending(&mut client_data).unwrap();
            display.dispatch_clients(&mut state).unwrap();
            display.flush_clients().unwrap();
        }
        (
            display,
            event_loop,
            state,
            conn,
            event_queue,
            qh,
            client_data,
            rx,
            conn_id,
        )
    };

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     event_queue: &mut EventQueue<WireClientData>,
                     client_data: &mut WireClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn
            .display()
            .sync(&event_queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            event_queue.dispatch_pending(client_data).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };
    let server_surface_id = |state: &WprsServerState, surface: &ClientWlSurface| -> WlSurfaceId {
        let protocol_id = surface.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == protocol_id).then_some(sid))
            .expect("surface not registered in object_map")
    };

    // Part A: Connected mode defers initial configure until host configure.
    {
        let (mut display, _el, mut state, conn, mut eq, qh, mut cd, rx, conn_id) =
            make_harness(true);
        let compositor = cd.compositor.clone().unwrap();
        let xdg_wm_base = cd.xdg_wm_base.clone().unwrap();
        let dec_mgr = cd.xdg_decoration_manager.clone().unwrap();

        let surface = compositor.create_surface(&qh, ());
        let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg_surf.get_toplevel(&qh, ());
        let dec = dec_mgr.get_toplevel_decoration(&toplevel, &qh, ());
        dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        toplevel.unset_maximized();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert!(cd.configures.is_empty());

        surface.commit();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert!(cd.configures.is_empty());

        let surface_id = server_surface_id(&state, &surface);
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id,
                    serial: 1,
                    new_size: SerSize {
                        w: std::num::NonZeroU32::new(800),
                        h: std::num::NonZeroU32::new(600),
                    },
                    suggested_bounds: None,
                    decoration_mode: DecorationMode::Server,
                    state: WindowState::ACTIVATED,
                    capabilities: WmCapabilities::ALL,
                    session_restored: false,
                },
            ))),
        );
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert_eq!(
            cd.configures,
            vec![
                ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ServerSide),
                ClientConfigureEvent::Toplevel {
                    width: 800,
                    height: 600,
                    maximized: false,
                    activated: true,
                },
                ClientConfigureEvent::SurfaceConfigure,
            ]
        );

        // Post-commit no-op `set_mode(ServerSide)` still receives a configure.
        cd.configures.clear();
        dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert_eq!(
            cd.configures.last(),
            Some(&ClientConfigureEvent::SurfaceConfigure)
        );

        // Late `get_toplevel_decoration` created AFTER initial configure still
        // receives its mandatory initial `zxdg_toplevel_decoration_v1.configure`.
        let surf2 = compositor.create_surface(&qh, ());
        let xdg2 = xdg_wm_base.get_xdg_surface(&surf2, &qh, ());
        let tl2 = xdg2.get_toplevel(&qh, ());
        surf2.commit();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        let surf2_id = server_surface_id(&state, &surf2);
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id: surf2_id,
                    serial: 2,
                    new_size: SerSize { w: None, h: None },
                    suggested_bounds: None,
                    decoration_mode: DecorationMode::Client,
                    state: WindowState::ACTIVATED,
                    capabilities: WmCapabilities::ALL,
                    session_restored: false,
                },
            ))),
        );
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        while rx.try_recv().is_ok() {}
        cd.configures.clear();

        // While connected to a host advertising `zxdg_decoration_manager_v1`,
        // late `get_toplevel_decoration` upgrades `NoDecorationObject` ->
        // `ServerDefault` and forwards `SetDecorationIntent` to `wprsc` so the
        // host chooses the mode instead of `wprsd` replying locally.
        let _dec2 = dec_mgr.get_toplevel_decoration(&tl2, &qh, ());
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert!(cd.configures.is_empty());
        let mut late_reqs = Vec::new();
        while let Ok(SendType::Object(req)) = rx.try_recv() {
            late_reqs.push(req);
        }
        assert!(late_reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(wprs_protocol::serialization::xdg_shell::ToplevelRequest {
                surface,
                payload:
                    wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload::SetDecorationIntent(
                        wprs_protocol::serialization::xdg_shell::DecorationIntent::ServerDefault
                    ),
            }) if surface.surface == surf2_id
        )));
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id: surf2_id,
                    serial: 3,
                    new_size: (None, None).into(),
                    suggested_bounds: None,
                    decoration_mode: DecorationMode::Client,
                    state: WindowState::ACTIVATED,
                    capabilities: WmCapabilities::ALL,
                    session_restored: false,
                },
            ))),
        );
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert_eq!(
            cd.configures,
            vec![
                ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ClientSide),
                ClientConfigureEvent::Toplevel {
                    width: 0,
                    height: 0,
                    maximized: false,
                    activated: true,
                },
                ClientConfigureEvent::SurfaceConfigure,
            ]
        );
    }

    // Part B: Detached mode answers initial commit, post-commit changes, and remap.
    {
        let (mut display, _el, mut state, conn, mut eq, qh, mut cd, _rx, _conn_id) =
            make_harness(false);
        let compositor = cd.compositor.clone().unwrap();
        let shm = cd.shm.clone().unwrap();
        let xdg_wm_base = cd.xdg_wm_base.clone().unwrap();
        let dec_mgr = cd.xdg_decoration_manager.clone().unwrap();

        let surface = compositor.create_surface(&qh, ());
        let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg_surf.get_toplevel(&qh, ());
        let dec = dec_mgr.get_toplevel_decoration(&toplevel, &qh, ());
        dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        toplevel.set_maximized();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert!(cd.configures.is_empty());

        surface.commit();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert_eq!(
            cd.configures,
            vec![
                ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ServerSide),
                ClientConfigureEvent::Toplevel {
                    width: 0,
                    height: 0,
                    maximized: true,
                    activated: true,
                },
                ClientConfigureEvent::SurfaceConfigure,
            ]
        );

        cd.configures.clear();
        dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert_eq!(
            cd.configures,
            vec![
                ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ClientSide),
                ClientConfigureEvent::Toplevel {
                    width: 0,
                    height: 0,
                    maximized: true,
                    activated: true,
                },
                ClientConfigureEvent::SurfaceConfigure,
            ]
        );

        cd.configures.clear();
        toplevel.unset_maximized();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert_eq!(
            cd.configures,
            vec![
                ClientConfigureEvent::Toplevel {
                    width: 0,
                    height: 0,
                    maximized: false,
                    activated: true,
                },
                ClientConfigureEvent::SurfaceConfigure,
            ]
        );

        let shm_path = std::env::temp_dir().join(format!(
            "wprs_detached_shm_test_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let shm_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&shm_path)
            .unwrap();
        shm_file.set_len(4).unwrap();
        _ = std::fs::remove_file(&shm_path);
        let pool = shm.create_pool(shm_file.as_fd(), 4, &qh, ());
        let buffer = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Argb8888, &qh, ());

        cd.configures.clear();
        surface.attach(Some(&buffer), 0, 0);
        surface.commit();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert!(cd.configures.is_empty());

        surface.attach(None, 0, 0);
        surface.commit();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert!(cd.configures.is_empty());

        surface.commit();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        assert_eq!(
            cd.configures,
            vec![
                ClientConfigureEvent::Decoration(zxdg_toplevel_decoration_v1::Mode::ClientSide),
                ClientConfigureEvent::Toplevel {
                    width: 0,
                    height: 0,
                    maximized: false,
                    activated: true,
                },
                ClientConfigureEvent::SurfaceConfigure,
            ]
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_configure_forwards_suggested_bounds_wire() {
    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::geometry::Size;
    use wprs_protocol::serialization::xdg_shell::DecorationMode;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
    use wprs_protocol::serialization::xdg_shell::WindowState;

    #[derive(Default)]
    struct BoundsClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        xdg_wm_base: Option<XdgWmBase>,
        surface_configures: usize,
        toplevel_configure_bounds: Vec<(i32, i32)>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for BoundsClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor =
                            Some(registry.bind::<wl_compositor::WlCompositor, _, _>(
                                name,
                                version.min(6),
                                qh,
                                (),
                            ));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for BoundsClientData {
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

    delegate_noop!(BoundsClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(BoundsClientData: ignore ClientWlSurface);

    impl Dispatch<XdgWmBase, ()> for BoundsClientData {
        fn event(
            _state: &mut Self,
            wm_base: &XdgWmBase,
            event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wayland_protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } =
                event
            {
                wm_base.pong(serial);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for BoundsClientData {
        fn event(
            state: &mut Self,
            xdg_surface: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                state.surface_configures += 1;
                xdg_surface.ack_configure(serial);
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for BoundsClientData {
        fn event(
            state: &mut Self,
            _proxy: &xdg_toplevel::XdgToplevel,
            event: xdg_toplevel::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_toplevel::Event::ConfigureBounds { width, height } = event {
                state.toplevel_configure_bounds.push((width, height));
            }
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq: EventQueue<BoundsClientData> = conn.new_event_queue();
    let qh = eq.handle();
    let mut cd = BoundsClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     eq: &mut EventQueue<BoundsClientData>,
                     cd: &mut BoundsClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };

    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let compositor = cd.compositor.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();

    let surface = compositor.create_surface(&qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &qh, ());
    let _toplevel = xdg_surf.get_toplevel(&qh, ());
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let protocol_id = surface.id().protocol_id();
    let sid = *state
        .object_map
        .iter()
        .find_map(|(sid, oid)| (oid.protocol_id() == protocol_id).then_some(sid))
        .expect("surface registered");
    cd.surface_configures = 0;
    cd.toplevel_configure_bounds.clear();

    let mut send_bounds = |suggested_bounds: Option<Size<u32>>| {
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id: sid,
                    serial: 1,
                    new_size: (None, None).into(),
                    suggested_bounds,
                    decoration_mode: DecorationMode::Client,
                    state: WindowState::ACTIVATED,
                    capabilities: wprs_protocol::serialization::xdg_shell::WmCapabilities::ALL,
                    session_restored: false,
                },
            ))),
        );
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        (
            cd.surface_configures,
            std::mem::take(&mut cd.toplevel_configure_bounds),
        )
    };

    // 1. Initial configure with `suggested_bounds: Some((1920, 1040))`.
    assert_eq!(
        send_bounds(Some(Size { w: 1920, h: 1040 })),
        (1, vec![(1920, 1040)])
    );

    // 2. Identical bounds do not re-emit `configure_bounds`.
    assert_eq!(send_bounds(Some(Size { w: 1920, h: 1040 })), (2, vec![]));

    // 3. Updated bounds emit `configure_bounds(1280, 720)`.
    assert_eq!(
        send_bounds(Some(Size { w: 1280, h: 720 })),
        (3, vec![(1280, 720)])
    );

    // 4. Clearing bounds (`None`) emits `configure_bounds(0, 0)` per xdg-shell v4.
    assert_eq!(send_bounds(None), (4, vec![(0, 0)]));

    // 5. Out-of-range `u32` bounds clamp to `i32::MAX` instead of wrapping negative.
    assert_eq!(
        send_bounds(Some(Size {
            w: u32::MAX,
            h: 900,
        })),
        (5, vec![(i32::MAX, 900)]),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_output_forwards_multi_monitor_and_fractional_layout() {
    use std::collections::HashMap;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::WEnum;
    use wayland_client::protocol::wl_output;
    use wayland_protocols::xdg::xdg_output::zv1::client::zxdg_output_manager_v1::ZxdgOutputManagerV1;
    use wayland_protocols::xdg::xdg_output::zv1::client::zxdg_output_v1;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::Mode as SerMode;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::OutputInfo;
    use wprs_protocol::serialization::wayland::Subpixel as SerSubpixel;
    use wprs_protocol::serialization::wayland::Transform as SerTransform;

    #[derive(Debug, Default, Eq, PartialEq)]
    struct WireOutputSnapshot {
        wl_geometry: Option<(i32, i32)>,
        wl_mode: Option<(i32, i32, i32, bool)>,
        wl_scale: Option<i32>,
        wl_name: Option<String>,
        xdg_logical_position: Option<(i32, i32)>,
        xdg_logical_size: Option<(i32, i32)>,
        xdg_name: Option<String>,
    }

    #[derive(Default)]
    struct OutputClientData {
        xdg_output_manager: Option<ZxdgOutputManagerV1>,
        wl_outputs: HashMap<u32, wl_output::WlOutput>,
        xdg_outputs: HashMap<u32, zxdg_output_v1::ZxdgOutputV1>,
        output_snapshots: HashMap<u32, WireOutputSnapshot>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for OutputClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                    "zxdg_output_manager_v1" => {
                        let manager = registry.bind::<ZxdgOutputManagerV1, _, _>(
                            name,
                            version.min(3),
                            qh,
                            (),
                        );
                        for (&global_name, wl_out) in &state.wl_outputs {
                            state
                                .xdg_outputs
                                .entry(global_name)
                                .or_insert_with(|| manager.get_xdg_output(wl_out, qh, global_name));
                        }
                        state.xdg_output_manager = Some(manager);
                    },
                    "wl_output" => {
                        let wl_out = registry.bind::<wl_output::WlOutput, _, _>(
                            name,
                            version.min(4),
                            qh,
                            name,
                        );
                        if let Some(manager) = &state.xdg_output_manager {
                            state
                                .xdg_outputs
                                .insert(name, manager.get_xdg_output(&wl_out, qh, name));
                        }
                        state.wl_outputs.insert(name, wl_out);
                        state.output_snapshots.entry(name).or_default();
                    },
                    _ => {},
                }
            } else if let wl_registry::Event::GlobalRemove { name } = event {
                state.xdg_outputs.remove(&name);
                state.wl_outputs.remove(&name);
                state.output_snapshots.remove(&name);
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for OutputClientData {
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

    impl Dispatch<ZxdgOutputManagerV1, ()> for OutputClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ZxdgOutputManagerV1,
            _event: <ZxdgOutputManagerV1 as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<wl_output::WlOutput, u32> for OutputClientData {
        fn event(
            state: &mut Self,
            _proxy: &wl_output::WlOutput,
            event: wl_output::Event,
            global_name: &u32,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            let entry = state.output_snapshots.entry(*global_name).or_default();
            match event {
                wl_output::Event::Geometry { x, y, .. } => {
                    entry.wl_geometry = Some((x, y));
                },
                wl_output::Event::Mode {
                    flags: WEnum::Value(flags),
                    width,
                    height,
                    refresh,
                } => {
                    if flags.contains(wl_output::Mode::Current) {
                        entry.wl_mode = Some((
                            width,
                            height,
                            refresh,
                            flags.contains(wl_output::Mode::Preferred),
                        ));
                    }
                },
                wl_output::Event::Scale { factor } => {
                    entry.wl_scale = Some(factor);
                },
                wl_output::Event::Name { name } => {
                    entry.wl_name = Some(name);
                },
                _ => {},
            }
        }
    }

    impl Dispatch<zxdg_output_v1::ZxdgOutputV1, u32> for OutputClientData {
        fn event(
            state: &mut Self,
            _proxy: &zxdg_output_v1::ZxdgOutputV1,
            event: zxdg_output_v1::Event,
            global_name: &u32,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            let entry = state.output_snapshots.entry(*global_name).or_default();
            match event {
                zxdg_output_v1::Event::LogicalPosition { x, y } => {
                    entry.xdg_logical_position = Some((x, y));
                },
                zxdg_output_v1::Event::LogicalSize { width, height } => {
                    entry.xdg_logical_size = Some((width, height));
                },
                zxdg_output_v1::Event::Name { name } => {
                    entry.xdg_name = Some(name);
                },
                _ => {},
            }
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq: EventQueue<OutputClientData> = conn.new_event_queue();
    let qh = eq.handle();
    let mut cd = OutputClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     eq: &mut EventQueue<OutputClientData>,
                     cd: &mut OutputClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };

    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(
        cd.xdg_output_manager.is_some(),
        "wprsd must advertise zxdg_output_manager_v1"
    );

    let make_output = |id: u32,
                       name: &str,
                       dimensions: (i32, i32),
                       scale_factor: i32,
                       transform: SerTransform,
                       logical_position: (i32, i32),
                       logical_size: (i32, i32)| OutputInfo {
        id,
        model: format!("Model-{id}"),
        make: "Vendor".to_string(),
        // Sway reports `(0, 0)` on `wl_output.geometry` for every monitor.
        location: (0, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::HorizontalRgb,
        transform,
        scale_factor,
        mode: SerMode {
            dimensions: dimensions.into(),
            refresh_rate: 60000,
            current: true,
            preferred: true,
        },
        logical_position: Some(logical_position.into()),
        logical_size: Some(logical_size.into()),
        name: Some(name.to_string()),
        description: None,
    };

    let left = make_output(
        1,
        "DP-1",
        (1920, 1080),
        1,
        SerTransform::Normal,
        (0, 0),
        (1920, 1080),
    );
    let middle = make_output(
        2,
        "DP-2",
        (3840, 2160),
        2,
        SerTransform::Normal,
        (1920, 0),
        (2560, 1440),
    );
    let right = make_output(
        3,
        "HDMI-A-1",
        (1920, 1080),
        2,
        SerTransform::_90,
        (4480, 0),
        (720, 1280),
    );

    for output in [left, middle.clone(), right] {
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(output)))),
        );
    }
    // Two roundtrips: first discovers `wl_output` globals and sends
    // `get_xdg_output`; second receives initial `zxdg_output_v1` events.
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let by_name: HashMap<String, &WireOutputSnapshot> = cd
        .output_snapshots
        .values()
        .map(|snap| (snap.wl_name.clone().expect("wl_output.name"), snap))
        .collect();
    assert_eq!(by_name.len(), 3);

    assert_eq!(by_name["1_DP-1"].wl_geometry, Some((0, 0)));
    assert_eq!(by_name["1_DP-1"].wl_mode, Some((1920, 1080, 60000, true)));
    assert_eq!(by_name["1_DP-1"].wl_scale, Some(1));
    assert_eq!(by_name["1_DP-1"].xdg_logical_position, Some((0, 0)));
    assert_eq!(by_name["1_DP-1"].xdg_logical_size, Some((1920, 1080)));
    assert_eq!(by_name["1_DP-1"].xdg_name.as_deref(), Some("1_DP-1"));

    assert_eq!(by_name["2_DP-2"].wl_geometry, Some((1920, 0)));
    assert_eq!(by_name["2_DP-2"].wl_mode, Some((3840, 2160, 60000, true)));
    assert_eq!(by_name["2_DP-2"].wl_scale, Some(2));
    assert_eq!(by_name["2_DP-2"].xdg_logical_position, Some((1920, 0)));
    assert_eq!(by_name["2_DP-2"].xdg_logical_size, Some((2560, 1440)));

    assert_eq!(by_name["3_HDMI-A-1"].wl_geometry, Some((4480, 0)));
    assert_eq!(
        by_name["3_HDMI-A-1"].wl_mode,
        Some((1920, 1080, 60000, true))
    );
    assert_eq!(by_name["3_HDMI-A-1"].wl_scale, Some(2));
    assert_eq!(by_name["3_HDMI-A-1"].xdg_logical_position, Some((4480, 0)));
    assert_eq!(by_name["3_HDMI-A-1"].xdg_logical_size, Some((720, 1280)));

    // Updating position, mode, and fractional scale must update both
    // `wl_output` (preserving `Preferred`) and `zxdg_output_v1`.
    let mut updated_middle = middle;
    updated_middle.mode.dimensions = (2560, 1440).into();
    updated_middle.scale_factor = 1;
    updated_middle.logical_position = Some((1920, 100).into());
    updated_middle.logical_size = Some((2048, 1152).into());
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::Update(
            updated_middle.clone(),
        )))),
    );
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let middle_snap = cd
        .output_snapshots
        .values()
        .find(|snap| snap.wl_name.as_deref() == Some("2_DP-2"))
        .unwrap();
    assert_eq!(middle_snap.wl_geometry, Some((1920, 100)));
    assert_eq!(middle_snap.wl_mode, Some((2560, 1440, 60000, true)));
    assert_eq!(middle_snap.wl_scale, Some(1));
    assert_eq!(middle_snap.xdg_logical_position, Some((1920, 100)));
    assert_eq!(middle_snap.xdg_logical_size, Some((2048, 1152)));

    // Destroying an output withdraws its global cleanly.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::Destroy(
            updated_middle,
        )))),
    );
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.output_snapshots.len(), 2);
    assert!(
        cd.output_snapshots
            .values()
            .all(|snap| snap.wl_name.as_deref() != Some("2_DP-2"))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connected_popup_defers_configure_and_forwards_reposition_and_done_wire() {
    use smithay::reexports::calloop::EventLoop;
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_positioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Request;
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::PopupConfigure;
    use wprs_protocol::serialization::xdg_shell::PopupConfigureKind;
    use wprs_protocol::serialization::xdg_shell::PopupEvent;

    #[derive(Debug, Eq, PartialEq)]
    enum PopupWireEvent {
        Popup {
            x: i32,
            y: i32,
            width: i32,
            height: i32,
        },
        PopupRepositioned(u32),
        PopupDone,
        SurfaceConfigure,
    }

    #[derive(Default)]
    struct PopupClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        xdg_wm_base: Option<XdgWmBase>,
        configures: Vec<PopupWireEvent>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for PopupClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for PopupClientData {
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

    delegate_noop!(PopupClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(PopupClientData: ignore wl_surface::WlSurface);
    delegate_noop!(PopupClientData: ignore XdgWmBase);
    delegate_noop!(PopupClientData: ignore xdg_toplevel::XdgToplevel);
    delegate_noop!(PopupClientData: ignore xdg_positioner::XdgPositioner);

    impl Dispatch<xdg_surface::XdgSurface, ()> for PopupClientData {
        fn event(
            state: &mut Self,
            proxy: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                proxy.ack_configure(serial);
                state.configures.push(PopupWireEvent::SurfaceConfigure);
            }
        }
    }

    impl Dispatch<xdg_popup::XdgPopup, ()> for PopupClientData {
        fn event(
            state: &mut Self,
            _proxy: &xdg_popup::XdgPopup,
            event: xdg_popup::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                xdg_popup::Event::Configure {
                    x,
                    y,
                    width,
                    height,
                } => {
                    state.configures.push(PopupWireEvent::Popup {
                        x,
                        y,
                        width,
                        height,
                    });
                },
                xdg_popup::Event::Repositioned { token } => {
                    state
                        .configures
                        .push(PopupWireEvent::PopupRepositioned(token));
                },
                xdg_popup::Event::PopupDone => {
                    state.configures.push(PopupWireEvent::PopupDone);
                },
                _ => {},
            }
        }
    }

    let run = |connected: bool| {
        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
            );
            state.handle_event(
                conn_id,
                wprs_protocol::serialization::RecvType::Object(
                    wprs_protocol::serialization::Event::Output(Box::new(
                        wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
                    )),
                ),
            );
            (conn_id, rx)
        } else {
            (0, wprs_protocol::serialization::PriorityReceiver::empty())
        };

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let mut eq: EventQueue<PopupClientData> = conn.new_event_queue();
        let qh = eq.handle();
        let mut cd = PopupClientData::default();
        let _registry = conn.display().get_registry(&qh, ());

        let roundtrip = |display: &mut Display<WprsServerState>,
                         state: &mut WprsServerState,
                         conn: &Connection,
                         eq: &mut EventQueue<PopupClientData>,
                         cd: &mut PopupClientData| {
            let done = Arc::new(AtomicBool::new(false));
            let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
            conn.flush().unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
            while !done.load(Ordering::Acquire) {
                if let Some(guard) = conn.prepare_read() {
                    let _ = guard.read();
                }
                eq.dispatch_pending(cd).unwrap();
                display.dispatch_clients(state).unwrap();
                display.flush_clients().unwrap();
            }
        };

        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        let compositor = cd.compositor.clone().unwrap();
        let wm_base = cd.xdg_wm_base.clone().unwrap();

        let parent_surface = compositor.create_surface(&qh, ());
        let parent_xdg = wm_base.get_xdg_surface(&parent_surface, &qh, ());
        let _parent_toplevel = parent_xdg.get_toplevel(&qh, ());
        parent_surface.commit();
        roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
        while rx.try_recv().is_ok() {}
        cd.configures.clear();

        if connected {
            // Create a non-reactive popup with slide/flip constraints.
            let popup_surface = compositor.create_surface(&qh, ());
            let popup_xdg = wm_base.get_xdg_surface(&popup_surface, &qh, ());
            let pos = wm_base.create_positioner(&qh, ());
            pos.set_size(200, 150);
            pos.set_anchor_rect(100, 100, 1, 1);
            pos.set_anchor(xdg_positioner::Anchor::TopLeft);
            pos.set_gravity(xdg_positioner::Gravity::BottomRight);
            let constraints = xdg_positioner::ConstraintAdjustment::SlideX
                | xdg_positioner::ConstraintAdjustment::SlideY
                | xdg_positioner::ConstraintAdjustment::FlipX
                | xdg_positioner::ConstraintAdjustment::FlipY;
            pos.set_constraint_adjustment(constraints);
            let popup = popup_xdg.get_popup(Some(&parent_xdg), &pos, &qh, ());
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert!(cd.configures.is_empty());

            popup_surface.commit();
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert!(
                cd.configures.is_empty(),
                "connected popup must wait for host compositor configure"
            );
            let popup_pid = popup_surface.id().protocol_id();
            let popup_sid = *state
                .object_map
                .iter()
                .find_map(|(sid, oid)| (oid.protocol_id() == popup_pid).then_some(sid))
                .expect("popup registered");
            let mut reqs = Vec::new();
            while let Ok(SendType::Object(req)) = rx.try_recv() {
                reqs.push(req);
            }
            let popup_state = reqs
                .iter()
                .find_map(|req| match req {
                    Request::Surface(SurfaceRequest {
                        surface,
                        payload: SurfaceRequestPayload::Commit(state),
                    }) if surface.surface == popup_sid => state.xdg_popup().ok().copied(),
                    _ => None,
                })
                .expect("popup commit must be forwarded to wprsc");
            assert_eq!(
                popup_state.positioner.constraint_adjustment,
                constraints.bits()
            );
            assert_eq!(popup_state.reposition_token, None);

            // Host compositor replies with slid/flipped coordinates.
            state.handle_event(
                conn_id,
                RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
                    surface_id: popup_sid,
                    serial: 1,
                    position: (40, 20).into(),
                    width: 200,
                    height: 150,
                    kind: PopupConfigureKind::Initial,
                }))),
            );
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert_eq!(
                cd.configures,
                vec![
                    PopupWireEvent::Popup {
                        x: 40,
                        y: 20,
                        width: 200,
                        height: 150,
                    },
                    PopupWireEvent::SurfaceConfigure,
                ]
            );
            cd.configures.clear();

            // Reposition request forwards the token and waits for host reply.
            let pos2 = wm_base.create_positioner(&qh, ());
            pos2.set_size(220, 160);
            pos2.set_anchor_rect(120, 80, 1, 1);
            pos2.set_anchor(xdg_positioner::Anchor::TopLeft);
            pos2.set_gravity(xdg_positioner::Gravity::BottomRight);
            popup.reposition(&pos2, 42);
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert!(
                cd.configures.is_empty(),
                "connected reposition must wait for host constrained configure"
            );
            let mut reqs = Vec::new();
            while let Ok(SendType::Object(req)) = rx.try_recv() {
                reqs.push(req);
            }
            let (repositioned_pos, repositioned_token) = reqs
                .iter()
                .find_map(|req| match req {
                    Request::Popup(wprs_protocol::serialization::xdg_shell::PopupRequest {
                        surface,
                        payload:
                            wprs_protocol::serialization::xdg_shell::PopupRequestPayload::Reposition {
                                positioner,
                                token,
                            },
                    }) if surface.surface == popup_sid => Some((*positioner, *token)),
                    _ => None,
                })
                .expect("reposition must forward PopupRequestPayload::Reposition");
            assert!(
                !reqs.iter().any(|req| matches!(
                    req,
                    Request::Surface(SurfaceRequest {
                        surface,
                        payload: SurfaceRequestPayload::Commit(_),
                    }) if surface.surface == popup_sid
                )),
                "reposition must not emit a synthetic SurfaceRequestPayload::Commit",
            );
            assert_eq!(repositioned_token, 42);
            assert_eq!(repositioned_pos.width, 220);
            assert_eq!(repositioned_pos.height, 160);

            state.handle_event(
                conn_id,
                RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
                    surface_id: popup_sid,
                    serial: 2,
                    position: (10, 15).into(),
                    width: 220,
                    height: 160,
                    kind: PopupConfigureKind::Reposition { token: 42 },
                }))),
            );
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert_eq!(
                cd.configures,
                vec![
                    PopupWireEvent::PopupRepositioned(42),
                    PopupWireEvent::Popup {
                        x: 10,
                        y: 15,
                        width: 220,
                        height: 160,
                    },
                    PopupWireEvent::SurfaceConfigure,
                ]
            );
            cd.configures.clear();

            // Host dismissal forwards `xdg_popup.popup_done`.
            state.handle_event(
                conn_id,
                RecvType::Object(Event::Popup(PopupEvent::Done(popup_sid))),
            );
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert_eq!(cd.configures, vec![PopupWireEvent::PopupDone]);
        } else {
            let popup_surface = compositor.create_surface(&qh, ());
            let popup_xdg = wm_base.get_xdg_surface(&popup_surface, &qh, ());
            let pos = wm_base.create_positioner(&qh, ());
            pos.set_size(180, 90);
            pos.set_anchor_rect(50, 60, 1, 1);
            pos.set_anchor(xdg_positioner::Anchor::TopLeft);
            pos.set_gravity(xdg_positioner::Gravity::BottomRight);
            let popup = popup_xdg.get_popup(Some(&parent_xdg), &pos, &qh, ());
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert!(cd.configures.is_empty());

            popup_surface.commit();
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert_eq!(
                cd.configures,
                vec![
                    PopupWireEvent::Popup {
                        x: 50,
                        y: 60,
                        width: 180,
                        height: 90,
                    },
                    PopupWireEvent::SurfaceConfigure,
                ]
            );
            cd.configures.clear();

            // Detached reposition immediately answers with the UPDATED geometry.
            let pos2 = wm_base.create_positioner(&qh, ());
            pos2.set_size(240, 120);
            pos2.set_anchor_rect(75, 85, 1, 1);
            pos2.set_anchor(xdg_positioner::Anchor::TopLeft);
            pos2.set_gravity(xdg_positioner::Gravity::BottomRight);
            popup.reposition(&pos2, 7);
            roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
            assert_eq!(
                cd.configures,
                vec![
                    PopupWireEvent::PopupRepositioned(7),
                    PopupWireEvent::Popup {
                        x: 75,
                        y: 85,
                        width: 240,
                        height: 120,
                    },
                    PopupWireEvent::SurfaceConfigure,
                ]
            );
        }
    };

    run(true);
    run(false);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_popup_grab_forwards_mapped_serial_and_skips_unmapped_or_stale_wire() {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::WEnum;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor::WlCompositor;
    use wayland_client::protocol::wl_pointer;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_seat as client_seat;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_positioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::PopupEvent;

    #[derive(Default)]
    struct GrabClientData {
        compositor: Option<WlCompositor>,
        seat: Option<client_seat::WlSeat>,
        pointer: Option<wl_pointer::WlPointer>,
        last_button_serial: Option<u32>,
        xdg_wm_base: Option<XdgWmBase>,
        popup_done_count: usize,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for GrabClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor =
                            Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind::<client_seat::WlSeat, _, _>(
                            name,
                            version.min(7),
                            qh,
                            (),
                        ));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for GrabClientData {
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

    impl Dispatch<WlCompositor, ()> for GrabClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlCompositor,
            _event: <WlCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientWlSurface, ()> for GrabClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ClientWlSurface,
            _event: <ClientWlSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<client_seat::WlSeat, ()> for GrabClientData {
        fn event(
            state: &mut Self,
            seat: &client_seat::WlSeat,
            event: client_seat::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let client_seat::Event::Capabilities {
                capabilities: WEnum::Value(caps),
            } = event
                && caps.contains(client_seat::Capability::Pointer)
                && state.pointer.is_none()
            {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }

    impl Dispatch<wl_pointer::WlPointer, ()> for GrabClientData {
        fn event(
            state: &mut Self,
            _proxy: &wl_pointer::WlPointer,
            event: wl_pointer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wl_pointer::Event::Button { serial, .. } = event {
                state.last_button_serial = Some(serial);
            }
        }
    }

    impl Dispatch<XdgWmBase, ()> for GrabClientData {
        fn event(
            _state: &mut Self,
            _proxy: &XdgWmBase,
            _event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<xdg_positioner::XdgPositioner, ()> for GrabClientData {
        fn event(
            _state: &mut Self,
            _proxy: &xdg_positioner::XdgPositioner,
            _event: <xdg_positioner::XdgPositioner as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for GrabClientData {
        fn event(
            _state: &mut Self,
            proxy: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                proxy.ack_configure(serial);
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for GrabClientData {
        fn event(
            _state: &mut Self,
            _proxy: &xdg_toplevel::XdgToplevel,
            _event: xdg_toplevel::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<xdg_popup::XdgPopup, ()> for GrabClientData {
        fn event(
            state: &mut Self,
            _proxy: &xdg_popup::XdgPopup,
            event: xdg_popup::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if matches!(event, xdg_popup::Event::PopupDone) {
                state.popup_done_count += 1;
            }
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    while rx.try_recv().is_ok() {}

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq = conn.new_event_queue::<GrabClientData>();
    let qh = eq.handle();
    let mut cd = GrabClientData::default();
    let _reg = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     eq: &mut EventQueue<GrabClientData>,
                     cd: &mut GrabClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };
    let drain_requests = || {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_sid = |state: &WprsServerState, surface: &ClientWlSurface| {
        let pid = surface.id().protocol_id();
        state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .expect("surface registered")
    };

    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let compositor = cd.compositor.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();
    let seat = cd.seat.clone().unwrap();

    let parent_surface = compositor.create_surface(&qh, ());
    let parent_xdg = wm_base.get_xdg_surface(&parent_surface, &qh, ());
    let _parent_toplevel = parent_xdg.get_toplevel(&qh, ());
    parent_surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let parent_sid = server_sid(&state, &parent_surface);
    drain_requests();

    // Deliver a pointer button press carrying host serial 4242 so `wprsd`
    // records a `server_serial -> 4242` mapping in `serial_map`.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: parent_sid,
                position: (20.0, 20.0).into(),
                kind: PointerEventKind::Enter { serial: 4241 },
            },
            PointerEvent {
                surface_id: parent_sid,
                position: (20.0, 20.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
                    button: 0x110,
                    serial: 4242,
                },
            },
        ])),
    );
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let server_button_serial = cd
        .last_button_serial
        .expect("client must receive wl_pointer.button serial");

    let make_positioner = |wm_base: &XdgWmBase, qh: &QueueHandle<GrabClientData>| {
        let pos = wm_base.create_positioner(qh, ());
        pos.set_size(120, 80);
        pos.set_anchor_rect(10, 10, 1, 1);
        pos.set_anchor(xdg_positioner::Anchor::TopLeft);
        pos.set_gravity(xdg_positioner::Gravity::BottomRight);
        pos
    };

    // 1. Grabbing popup before initial commit forwards mapped host serial 4242.
    let popup1_surface = compositor.create_surface(&qh, ());
    let popup1_xdg = wm_base.get_xdg_surface(&popup1_surface, &qh, ());
    let pos1 = make_positioner(&wm_base, &qh);
    let popup1 = popup1_xdg.get_popup(Some(&parent_xdg), &pos1, &qh, ());
    popup1.grab(&seat, server_button_serial);
    popup1_surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let popup1_sid = server_sid(&state, &popup1_surface);
    let reqs = drain_requests();
    let popup1_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == popup1_sid => st.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup1 commit must be forwarded");
    assert_eq!(popup1_state.grab_serial, Some(4242));

    // 2. Nested grabbing popup reusing the SAME serial still resolves to
    //    4242 (non-destructive `SerialMap::get`).
    let popup2_surface = compositor.create_surface(&qh, ());
    let popup2_xdg = wm_base.get_xdg_surface(&popup2_surface, &qh, ());
    let pos2 = make_positioner(&wm_base, &qh);
    let popup2 = popup2_xdg.get_popup(Some(&popup1_xdg), &pos2, &qh, ());
    popup2.grab(&seat, server_button_serial);
    popup2_surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let popup2_sid = server_sid(&state, &popup2_surface);
    let reqs = drain_requests();
    let popup2_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == popup2_sid => st.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup2 commit must be forwarded");
    assert_eq!(popup2_state.grab_serial, Some(4242));

    // 3. Popup with an unmapped serial skips the grab (`grab_serial: None`).
    let popup3_surface = compositor.create_surface(&qh, ());
    let popup3_xdg = wm_base.get_xdg_surface(&popup3_surface, &qh, ());
    let pos3 = make_positioner(&wm_base, &qh);
    let popup3 = popup3_xdg.get_popup(Some(&parent_xdg), &pos3, &qh, ());
    popup3.grab(&seat, 999_999);
    popup3_surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let popup3_sid = server_sid(&state, &popup3_surface);
    let reqs = drain_requests();
    let popup3_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == popup3_sid => st.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup3 commit must be forwarded");
    assert_eq!(popup3_state.grab_serial, None);

    // 4. Reconnect clears `serial_map` and never replays stale `grab_serial`
    //    on synced popups OR new popups using a pre-reconnect serial.
    let (conn_id, rx2) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let sync_reqs = drain_requests_from(&rx2);
    for sid in [popup1_sid, popup2_sid] {
        let synced = sync_reqs
            .iter()
            .find_map(|req| match req {
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(st),
                }) if surface.surface == sid => st.xdg_popup().ok().copied(),
                _ => None,
            })
            .expect("existing popup must be synced on reconnect");
        assert_eq!(synced.grab_serial, None);
    }

    let popup4_surface = compositor.create_surface(&qh, ());
    let popup4_xdg = wm_base.get_xdg_surface(&popup4_surface, &qh, ());
    let pos4 = make_positioner(&wm_base, &qh);
    let popup4 = popup4_xdg.get_popup(Some(&parent_xdg), &pos4, &qh, ());
    popup4.grab(&seat, server_button_serial);
    popup4_surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let popup4_sid = server_sid(&state, &popup4_surface);
    let reqs = drain_requests_from(&rx2);
    let popup4_state = reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == popup4_sid => st.xdg_popup().ok().copied(),
            _ => None,
        })
        .expect("popup4 commit must be forwarded");
    assert_eq!(popup4_state.grab_serial, None);

    // 5. Host grab dismissal delivers `xdg_popup.popup_done`.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Popup(PopupEvent::Done(popup1_sid))),
    );
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.popup_done_count, 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_subsurface_parent_z_order_and_nested_subsurfaces_wire() {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor::WlCompositor;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
    use wayland_client::protocol::wl_subsurface::WlSubsurface;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::SubsurfacePosition;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    #[derive(Default)]
    struct ZOrderClientData {
        compositor: Option<WlCompositor>,
        subcompositor: Option<WlSubcompositor>,
        xdg_wm_base: Option<XdgWmBase>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for ZOrderClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor =
                            Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                    },
                    "wl_subcompositor" => {
                        state.subcompositor = Some(registry.bind::<WlSubcompositor, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for ZOrderClientData {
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

    impl Dispatch<WlCompositor, ()> for ZOrderClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlCompositor,
            _event: <WlCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlSubcompositor, ()> for ZOrderClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlSubcompositor,
            _event: <WlSubcompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlSubsurface, ()> for ZOrderClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlSubsurface,
            _event: <WlSubsurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientWlSurface, ()> for ZOrderClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ClientWlSurface,
            _event: <ClientWlSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<XdgWmBase, ()> for ZOrderClientData {
        fn event(
            _state: &mut Self,
            _proxy: &XdgWmBase,
            _event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for ZOrderClientData {
        fn event(
            _state: &mut Self,
            proxy: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                proxy.ack_configure(serial);
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for ZOrderClientData {
        fn event(
            _state: &mut Self,
            _proxy: &xdg_toplevel::XdgToplevel,
            _event: xdg_toplevel::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    while rx.try_recv().is_ok() {}

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq = conn.new_event_queue::<ZOrderClientData>();
    let qh = eq.handle();
    let mut cd = ZOrderClientData::default();
    let _reg = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     eq: &mut EventQueue<ZOrderClientData>,
                     cd: &mut ZOrderClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };
    let drain_requests = || {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_sid = |state: &WprsServerState, surface: &ClientWlSurface| {
        let pid = surface.id().protocol_id();
        state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .expect("surface registered")
    };

    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let compositor = cd.compositor.clone().unwrap();
    let subcompositor = cd.subcompositor.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();

    let p = compositor.create_surface(&qh, ());
    let p_xdg = wm_base.get_xdg_surface(&p, &qh, ());
    let _p_toplevel = p_xdg.get_toplevel(&qh, ());
    let c1 = compositor.create_surface(&qh, ());
    let c2 = compositor.create_surface(&qh, ());
    let c3 = compositor.create_surface(&qh, ());
    let gc = compositor.create_surface(&qh, ());

    let sub_c1 = subcompositor.get_subsurface(&c1, &p, &qh, ());
    sub_c1.set_position(10, 20);
    let sub_c2 = subcompositor.get_subsurface(&c2, &p, &qh, ());
    sub_c2.set_position(30, 40);
    let sub_c3 = subcompositor.get_subsurface(&c3, &p, &qh, ());
    sub_c3.set_position(50, 60);
    // Nested grandchild under `c1` must NOT appear in `p`'s direct z-order.
    let sub_gc = subcompositor.get_subsurface(&gc, &c1, &qh, ());
    sub_gc.set_position(7, 8);

    gc.commit();
    c1.commit();
    c2.commit();
    c3.commit();
    p.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let p_id = server_sid(&state, &p);
    let c1_id = server_sid(&state, &c1);
    let c2_id = server_sid(&state, &c2);
    let c3_id = server_sid(&state, &c3);
    let gc_id = server_sid(&state, &gc);
    let sp = |id, x, y| SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    let last_z_order = |reqs: &[Request], target_sid: WlSurfaceId| {
        reqs.iter()
            .rev()
            .find_map(|req| match req {
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(st),
                }) if surface.surface == target_sid => Some(st.z_ordered_children.clone()),
                _ => None,
            })
            .expect("expected Commit for surface")
    };

    // 1. Default stacking order: new subsurfaces stack above parent bottom-to-top.
    let reqs = drain_requests();
    assert_eq!(
        last_z_order(&reqs, p_id),
        vec![
            sp(p_id, 0, 0),
            sp(c1_id, 10, 20),
            sp(c2_id, 30, 40),
            sp(c3_id, 50, 60),
        ]
    );
    assert_eq!(
        last_z_order(&reqs, c1_id),
        vec![sp(c1_id, 0, 0), sp(gc_id, 7, 8)]
    );

    // 2. Place `c1` below `p`, `c2` below `c1`, and `gc` below `c1`.
    sub_c1.place_below(&p);
    sub_c2.place_below(&c1);
    sub_gc.place_below(&c1);
    c1.commit();
    p.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let reqs = drain_requests();
    assert_eq!(
        last_z_order(&reqs, p_id),
        vec![
            sp(c2_id, 30, 40),
            sp(c1_id, 10, 20),
            sp(p_id, 0, 0),
            sp(c3_id, 50, 60),
        ]
    );
    assert_eq!(
        last_z_order(&reqs, c1_id),
        vec![sp(gc_id, 7, 8), sp(c1_id, 0, 0)]
    );

    // 3. Reorder siblings across parent: `c3` below `p`, `c1` above `p` ->
    //    `[c2, c3, p, c1]`. Before `p.commit()`, `get_surface_z_order` must
    //    retain the last committed stacking order (`S15` double-buffering).
    sub_c3.place_below(&p);
    sub_c1.place_above(&p);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let (_, _, srv_p) = state.object_client_surface_from_id(&p_id).ok().unwrap();
    assert_eq!(
        crate::server::smithay_handlers::get_surface_z_order(&srv_p),
        vec![
            sp(c2_id, 30, 40),
            sp(c1_id, 10, 20),
            sp(p_id, 0, 0),
            sp(c3_id, 50, 60),
        ]
    );
    p.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let reqs = drain_requests();
    let expected_p_order = vec![
        sp(c2_id, 30, 40),
        sp(c3_id, 50, 60),
        sp(p_id, 0, 0),
        sp(c1_id, 10, 20),
    ];
    assert_eq!(last_z_order(&reqs, p_id), expected_p_order);

    // 4. Reconnect `sync_surface_tree` preserves exact stacking order for
    //    both parent and nested child without mixing grandchildren.
    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id2,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let sync_reqs = drain_requests_from(&rx2);
    assert_eq!(last_z_order(&sync_reqs, p_id), expected_p_order);
    assert_eq!(
        last_z_order(&sync_reqs, c1_id),
        vec![sp(gc_id, 7, 8), sp(c1_id, 0, 0)]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_show_window_menu_forwards_mapped_serial_and_skips_unmapped_wire() {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::WEnum;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor::WlCompositor;
    use wayland_client::protocol::wl_pointer;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_seat as client_seat;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;

    #[derive(Default)]
    struct MenuClientData {
        compositor: Option<WlCompositor>,
        seat: Option<client_seat::WlSeat>,
        pointer: Option<wl_pointer::WlPointer>,
        last_button_serial: Option<u32>,
        xdg_wm_base: Option<XdgWmBase>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for MenuClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor =
                            Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind::<client_seat::WlSeat, _, _>(
                            name,
                            version.min(7),
                            qh,
                            (),
                        ));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for MenuClientData {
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

    impl Dispatch<WlCompositor, ()> for MenuClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlCompositor,
            _event: <WlCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientWlSurface, ()> for MenuClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ClientWlSurface,
            _event: <ClientWlSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<client_seat::WlSeat, ()> for MenuClientData {
        fn event(
            state: &mut Self,
            seat: &client_seat::WlSeat,
            event: client_seat::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let client_seat::Event::Capabilities {
                capabilities: WEnum::Value(caps),
            } = event
                && caps.contains(client_seat::Capability::Pointer)
                && state.pointer.is_none()
            {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }

    impl Dispatch<wl_pointer::WlPointer, ()> for MenuClientData {
        fn event(
            state: &mut Self,
            _proxy: &wl_pointer::WlPointer,
            event: wl_pointer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wl_pointer::Event::Button { serial, .. } = event {
                state.last_button_serial = Some(serial);
            }
        }
    }

    impl Dispatch<XdgWmBase, ()> for MenuClientData {
        fn event(
            _state: &mut Self,
            _proxy: &XdgWmBase,
            _event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for MenuClientData {
        fn event(
            _state: &mut Self,
            proxy: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                proxy.ack_configure(serial);
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for MenuClientData {
        fn event(
            _state: &mut Self,
            _proxy: &xdg_toplevel::XdgToplevel,
            _event: xdg_toplevel::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    while rx.try_recv().is_ok() {}

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq = conn.new_event_queue::<MenuClientData>();
    let qh = eq.handle();
    let mut cd = MenuClientData::default();
    let _reg = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     eq: &mut EventQueue<MenuClientData>,
                     cd: &mut MenuClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };
    let drain_requests = || {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_sid = |state: &WprsServerState, surface: &ClientWlSurface| {
        let pid = surface.id().protocol_id();
        state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .expect("surface registered")
    };

    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let compositor = cd.compositor.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();
    let seat = cd.seat.clone().unwrap();

    let surface = compositor.create_surface(&qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &qh, ());
    let toplevel = xdg_surf.get_toplevel(&qh, ());
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let sid = server_sid(&state, &surface);

    // Deliver a pointer button press with host serial 777 so `serial_map`
    // maps the client's server serial back to 777.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (120.0, 45.0).into(),
                kind: PointerEventKind::Enter { serial: 776 },
            },
            PointerEvent {
                surface_id: sid,
                position: (120.0, 45.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
                    button: 0x111,
                    serial: 777,
                },
            },
        ])),
    );
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let server_button_serial = cd
        .last_button_serial
        .expect("client must receive wl_pointer.button serial");

    // 1. Pre-commit `show_window_menu` is suppressed by `is_surface_committed`.
    toplevel.show_window_menu(&seat, server_button_serial, 120, 45);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(drain_requests().is_empty());

    // 2. Post-commit `show_window_menu` forwards mapped serial 777 + coords.
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    drain_requests();

    toplevel.show_window_menu(&seat, server_button_serial, 120, 45);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let reqs = drain_requests();
    assert!(
        reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest {
                surface,
                payload: ToplevelRequestPayload::ShowWindowMenu {
                    serial: 777,
                    location,
                },
            }) if surface.surface == sid && *location == (120, 45).into()
        )),
        "expected ShowWindowMenu with serial 777 and location (120, 45), got {reqs:?}"
    );

    // 3. Unmapped serial is ignored.
    toplevel.show_window_menu(&seat, 888_888, 10, 20);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(drain_requests().is_empty());

    // 4. Stale serial from prior session is ignored after reconnect.
    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id2,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    drain_requests_from(&rx2);
    toplevel.show_window_menu(&seat, server_button_serial, 30, 40);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(drain_requests_from(&rx2).is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_buffer_delta_forwarded_once_and_not_replayed_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_buffer::WlBuffer;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor::WlCompositor;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    #[derive(Default)]
    struct DeltaClientData {
        compositor: Option<WlCompositor>,
        shm: Option<wl_shm::WlShm>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for DeltaClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor =
                            Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind::<wl_shm::WlShm, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for DeltaClientData {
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

    impl Dispatch<WlCompositor, ()> for DeltaClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlCompositor,
            _event: <WlCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientWlSurface, ()> for DeltaClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ClientWlSurface,
            _event: <ClientWlSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<wl_shm::WlShm, ()> for DeltaClientData {
        fn event(
            _state: &mut Self,
            _proxy: &wl_shm::WlShm,
            _event: wl_shm::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlShmPool, ()> for DeltaClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlShmPool,
            _event: <WlShmPool as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlBuffer, ()> for DeltaClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlBuffer,
            _event: <WlBuffer as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    while rx.try_recv().is_ok() {}

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq = conn.new_event_queue::<DeltaClientData>();
    let qh = eq.handle();
    let mut cd = DeltaClientData::default();
    let _reg = conn.display().get_registry(&qh, ());

    let mut roundtrip = |display: &mut Display<WprsServerState>,
                         state: &mut WprsServerState,
                         conn: &Connection,
                         eq: &mut EventQueue<DeltaClientData>,
                         cd: &mut DeltaClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
        state.drain_pending_encode(&mut event_loop);
        display.flush_clients().unwrap();
    };
    let drain_requests = || {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_sid = |state: &WprsServerState, surface: &ClientWlSurface| {
        let pid = surface.id().protocol_id();
        state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .expect("surface registered")
    };

    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let compositor = cd.compositor.clone().unwrap();
    let shm = cd.shm.clone().unwrap();

    let surface = compositor.create_surface(&qh, ());
    let shm_path = std::env::temp_dir().join(format!(
        "wprs_delta_shm_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.write_all(&[0x11; 16]).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 16, &qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &qh, ());

    // 1. Commit with non-zero `wl_surface.offset(-12, 7)` forwards `buffer_delta`.
    surface.attach(Some(&buf), 0, 0);
    surface.offset(-12, 7);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let sid = server_sid(&state, &surface);
    let reqs = drain_requests();
    let first_commit = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("first commit must be forwarded");
    assert_eq!(first_commit.buffer_delta, Some((-12, 7).into()));

    // 2. Next commit with updated pixels and NO offset must NOT replay `(-12, 7)`.
    shm_file.rewind().unwrap();
    shm_file.write_all(&[0x22; 16]).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let reqs = drain_requests();
    let second_commit = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("second commit with new pixels must be forwarded");
    assert_eq!(second_commit.buffer_delta, None);

    // 3. Bufferless commit with a non-zero offset is NOT deduplicated away.
    surface.offset(4, -3);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let reqs = drain_requests();
    let third_commit = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("offset-only commit must not be deduplicated");
    assert_eq!(third_commit.buffer, None);
    assert_eq!(third_commit.buffer_delta, Some((4, -3).into()));

    // 4. Subsequent zero-offset / delta-less bufferless commit is deduplicated.
    surface.offset(0, 0);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(drain_requests().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_fullscreen_output_forwarding_and_configure_state_wire() {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use smithay::reexports::calloop::EventLoop;
    use smithay::wayland::compositor;
    use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor::WlCompositor;
    use wayland_client::protocol::wl_output;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::geometry::Size as SerSize;
    use wprs_protocol::serialization::wayland::Mode as SerMode;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::OutputInfo;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::Subpixel as SerSubpixel;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::wayland::Transform as SerTransform;
    use wprs_protocol::serialization::xdg_shell::DecorationMode;
    use wprs_protocol::serialization::xdg_shell::FullscreenState;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
    use wprs_protocol::serialization::xdg_shell::WindowState;

    use crate::proto_conv::WlSurfaceIdExt;

    #[derive(Default)]
    struct FsClientData {
        compositor: Option<WlCompositor>,
        xdg_wm_base: Option<XdgWmBase>,
        wl_outputs: HashMap<u32, wl_output::WlOutput>,
        output_names: HashMap<u32, String>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for FsClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor =
                            Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base =
                            Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                    },
                    "wl_output" => {
                        let out = registry.bind::<wl_output::WlOutput, _, _>(
                            name,
                            version.min(4),
                            qh,
                            name,
                        );
                        state.wl_outputs.insert(name, out);
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for FsClientData {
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

    impl Dispatch<WlCompositor, ()> for FsClientData {
        fn event(
            _state: &mut Self,
            _proxy: &WlCompositor,
            _event: <WlCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientWlSurface, ()> for FsClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ClientWlSurface,
            _event: <ClientWlSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<wl_output::WlOutput, u32> for FsClientData {
        fn event(
            state: &mut Self,
            _proxy: &wl_output::WlOutput,
            event: wl_output::Event,
            &global_name: &u32,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wl_output::Event::Name { name } = event {
                state.output_names.insert(global_name, name);
            }
        }
    }

    impl Dispatch<XdgWmBase, ()> for FsClientData {
        fn event(
            _state: &mut Self,
            _proxy: &XdgWmBase,
            _event: <XdgWmBase as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for FsClientData {
        fn event(
            _state: &mut Self,
            proxy: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                proxy.ack_configure(serial);
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for FsClientData {
        fn event(
            _state: &mut Self,
            _proxy: &xdg_toplevel::XdgToplevel,
            _event: xdg_toplevel::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    while rx.try_recv().is_ok() {}

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq = conn.new_event_queue::<FsClientData>();
    let qh = eq.handle();
    let mut cd = FsClientData::default();
    let _reg = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     eq: &mut EventQueue<FsClientData>,
                     cd: &mut FsClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
    };
    let drain_requests = || {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    };
    let server_sid = |state: &WprsServerState, surface: &ClientWlSurface| {
        let pid = surface.id().protocol_id();
        state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .expect("surface registered")
    };

    let make_output = |id: u32, name: &str, x: i32| OutputInfo {
        id,
        model: format!("Model-{id}"),
        make: "Vendor".to_string(),
        location: (x, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::HorizontalRgb,
        transform: SerTransform::Normal,
        scale_factor: 1,
        mode: SerMode {
            dimensions: (1920, 1080).into(),
            refresh_rate: 60000,
            current: true,
            preferred: true,
        },
        logical_position: Some((x, 0).into()),
        logical_size: Some((1920, 1080).into()),
        name: Some(name.to_string()),
        description: None,
    };

    for output in [make_output(10, "DP-1", 0), make_output(20, "DP-2", 1920)] {
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(output)))),
        );
    }
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let find_client_output = |cd: &FsClientData, suffix: &str| {
        let global_name = *cd
            .output_names
            .iter()
            .find_map(|(name, out_name)| out_name.ends_with(suffix).then_some(name))
            .expect("client must bind output global");
        cd.wl_outputs[&global_name].clone()
    };
    let out_10 = find_client_output(&cd, "_DP-1");
    let out_20 = find_client_output(&cd, "_DP-2");

    let compositor = cd.compositor.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();
    let surface = compositor.create_surface(&qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &qh, ());
    let toplevel = xdg_surf.get_toplevel(&qh, ());

    // 1. Pre-commit `set_fullscreen(Some(out_20))` records `FullscreenState::Set(Some(20))`.
    toplevel.set_fullscreen(Some(&out_20));
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let sid = server_sid(&state, &surface);
    let reqs = drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == sid
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl)) if tl.fullscreen == Some(FullscreenState::Set(Some(20)))
            )
    )));

    // 2. Post-commit `set_fullscreen(Some(out_10))` sends `SetFullscreen(Some(10))`.
    toplevel.set_fullscreen(Some(&out_10));
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let reqs = drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetFullscreen(Some(10)),
        }) if surface.surface == sid
    )));

    // 3. Host fullscreen configure populates `state.fullscreen_output` on Smithay's
    //    pending toplevel state, and non-fullscreen configure clears it.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: sid,
                serial: 1,
                new_size: SerSize { w: None, h: None },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::FULLSCREEN | WindowState::ACTIVATED,
                capabilities: WmCapabilities::ALL,
                session_restored: false,
            },
        ))),
    );
    let server_tl = state
        .xdg_shell_state
        .toplevel_surfaces()
        .iter()
        .find(|tl| WlSurfaceId::from_surface(tl.wl_surface()) == sid)
        .unwrap()
        .clone();
    let configured_fs_out = compositor::with_states(server_tl.wl_surface(), |data| {
        data.data_map
            .get::<XdgToplevelSurfaceData>()
            .unwrap()
            .lock()
            .unwrap()
            .current_server_state()
            .fullscreen_output
    });
    assert_eq!(
        configured_fs_out
            .as_ref()
            .and_then(|o| state.output_id_for_wl_output(o)),
        Some(10)
    );

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: sid,
                serial: 2,
                new_size: SerSize { w: None, h: None },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::ACTIVATED,
                capabilities: WmCapabilities::ALL,
                session_restored: false,
            },
        ))),
    );
    let cleared_fs_out = compositor::with_states(server_tl.wl_surface(), |data| {
        data.data_map
            .get::<XdgToplevelSurfaceData>()
            .unwrap()
            .lock()
            .unwrap()
            .current_server_state()
            .fullscreen_output
    });
    assert!(cleared_fs_out.is_none());

    // 4. Reconnect clears stale `output_id` in `FullscreenState::Set` so the
    //    new session does not bind to an unrelated output ID.
    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id2,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let sync_reqs = drain_requests_from(&rx2);
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == sid
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl)) if tl.fullscreen == Some(FullscreenState::Set(None))
            )
    )));

    // 5. `set_fullscreen(None)` and `unset_fullscreen()` forward cleanly.
    toplevel.set_fullscreen(None);
    toplevel.unset_fullscreen();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let reqs = drain_requests_from(&rx2);
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetFullscreen(None),
        }) if surface.surface == sid
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::UnsetFullscreen,
        }) if surface.surface == sid
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_single_pixel_buffer_release_transitions_and_reconnect_wire() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_buffer;
    use wayland_client::protocol::wl_buffer::WlBuffer;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm::WlShm;
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
    use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
    use wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::geometry::Size as SerSize;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::SinglePixelBuffer;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::DecorationMode;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
    use wprs_protocol::serialization::xdg_shell::WindowState;

    #[derive(Default)]
    struct SpbClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<WlShm>,
        xdg_wm_base: Option<XdgWmBase>,
        single_pixel_buffer_manager: Option<WpSinglePixelBufferManagerV1>,
        viewporter: Option<WpViewporter>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for SpbClientData {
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
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                    },
                    "wp_single_pixel_buffer_manager_v1" => {
                        state.single_pixel_buffer_manager =
                            Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "wp_viewporter" => {
                        state.viewporter = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for SpbClientData {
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

    impl Dispatch<WlBuffer, Arc<AtomicBool>> for SpbClientData {
        fn event(
            _: &mut Self,
            _: &WlBuffer,
            event: wl_buffer::Event,
            released: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_buffer::Event::Release) {
                released.store(true, Ordering::Release);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for SpbClientData {
        fn event(
            _: &mut Self,
            proxy: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                proxy.ack_configure(serial);
            }
        }
    }

    delegate_noop!(SpbClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(SpbClientData: ignore wl_surface::WlSurface);
    delegate_noop!(SpbClientData: ignore WlShm);
    delegate_noop!(SpbClientData: ignore WlShmPool);
    delegate_noop!(SpbClientData: ignore WlBuffer);
    delegate_noop!(SpbClientData: ignore XdgWmBase);
    delegate_noop!(SpbClientData: ignore xdg_toplevel::XdgToplevel);
    delegate_noop!(SpbClientData: ignore WpSinglePixelBufferManagerV1);
    delegate_noop!(SpbClientData: ignore WpViewporter);
    delegate_noop!(SpbClientData: ignore WpViewport);

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut dh = display.handle();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        dh.clone(),
        event_loop.handle(),
        serializer,
        None,
        Duration::ZERO,
        false,
        None,
    )
    .unwrap();
    let mut roundtrip = |display: &mut Display<WprsServerState>,
                         state: &mut WprsServerState,
                         conn: &Connection,
                         eq: &mut EventQueue<SpbClientData>,
                         cd: &mut SpbClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(err) = conn.protocol_error() {
                panic!("Wayland protocol error during roundtrip: {err:?}");
            }
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
        }
        state.drain_pending_encode(&mut event_loop);
        display.flush_clients().unwrap();
    };
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    dh.insert_client(
        server_sock,
        Arc::new(ClientState::new(state.serializer.writer())),
    )
    .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq: EventQueue<SpbClientData> = conn.new_event_queue();
    let qh = eq.handle();
    let mut cd = SpbClientData::default();
    let registry = conn.display().get_registry(&qh, ());
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let compositor = cd.compositor.clone().unwrap();
    let shm = cd.shm.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();
    let viewporter = cd.viewporter.clone().unwrap();
    let spb_mgr = cd
        .single_pixel_buffer_manager
        .clone()
        .expect("wprsd must advertise wp_single_pixel_buffer_manager_v1");
    assert_eq!(spb_mgr.version(), 1);

    let drain_messages = || -> Vec<SendType<Request>> {
        let mut msgs = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            msgs.push(msg);
        }
        msgs
    };
    let server_sid = |state: &WprsServerState, surf: &wl_surface::WlSurface| -> WlSurfaceId {
        let proto_id = surf.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == proto_id).then_some(sid))
            .expect("surface must be tracked in object_map")
    };

    let surface = compositor.create_surface(&qh, ());
    let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
    let xdg_toplevel = xdg_surface.get_toplevel(&qh, ());
    let viewport = viewporter.get_viewport(&surface, &qh, ());
    viewport.set_destination(320, 240);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let sid = server_sid(&state, &surface);

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: sid,
                serial: 1,
                new_size: SerSize { w: None, h: None },
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::ACTIVATED,
                capabilities: WmCapabilities::ALL,
                session_restored: false,
            },
        ))),
    );
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    drain_messages();

    let shm_path = std::env::temp_dir().join(format!(
        "wprs_spb_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.write_all(&[0x42; 64]).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 64, &qh, ());
    let shm_buf = pool.create_buffer(0, 4, 4, 16, wl_shm::Format::Argb8888, &qh, ());

    surface.attach(Some(&shm_buf), 0, 0);
    surface.damage_buffer(0, 0, 4, 4);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let shm_msgs = drain_messages();
    assert_eq!(
        shm_msgs
            .iter()
            .filter(|m| matches!(m, SendType::RawBuffer(_)))
            .count(),
        1
    );

    // 1. Commit a translucent single-pixel buffer: must release `wl_buffer`
    //    immediately, emit zero `RawBuffer`s, and forward
    //    `BufferAssignment::SinglePixel` + `viewport_state`.
    let color1 = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x4000_0000,
        b: 0x2000_0000,
        a: 0x8000_0000,
    };
    let released1 = Arc::new(AtomicBool::new(false));
    let spb1 = spb_mgr.create_u32_rgba_buffer(
        color1.r,
        color1.g,
        color1.b,
        color1.a,
        &qh,
        Arc::clone(&released1),
    );
    surface.attach(Some(&spb1), 0, 0);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(
        released1.load(Ordering::Acquire),
        "wprsd must immediately release single-pixel wl_buffer after commit"
    );
    let msgs = drain_messages();
    assert!(
        !msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
        "Single-pixel commit must emit zero RawBuffer messages"
    );
    let spb1_commit = msgs
        .into_iter()
        .find_map(|m| match m {
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("SinglePixel commit must emit SurfaceRequest::Commit");
    assert_eq!(
        spb1_commit.buffer,
        Some(BufferAssignment::SinglePixel(color1))
    );
    assert_eq!(
        spb1_commit.viewport_state.and_then(|vp| vp.dst),
        Some((320, 240).into()),
    );

    // 2. Switching back to `wl_shm` emits a fresh `RawBuffer` cleanly.
    surface.attach(Some(&shm_buf), 0, 0);
    surface.damage_buffer(0, 0, 4, 4);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(
        drain_messages()
            .iter()
            .filter(|m| matches!(m, SendType::RawBuffer(_)))
            .count(),
        1
    );

    // 3. Switch to opaque `color2` and reconnect: resync replays
    //    `BufferAssignment::SinglePixel(color2)` + `viewport_state` with zero `RawBuffer`.
    let color2 = SinglePixelBuffer {
        r: 0,
        g: u32::MAX,
        b: 0,
        a: u32::MAX,
    };
    let released2 = Arc::new(AtomicBool::new(false));
    let spb2 = spb_mgr.create_u32_rgba_buffer(
        color2.r,
        color2.g,
        color2.b,
        color2.a,
        &qh,
        Arc::clone(&released2),
    );
    surface.attach(Some(&spb2), 0, 0);
    surface.commit();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(released2.load(Ordering::Acquire));
    drain_messages();

    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(
        conn_id2,
        RecvType::Connected(wprs_protocol::serialization::ClientAttachInfo::default()),
    );
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let resync_msgs = drain_messages_from(&rx2);
    assert!(
        !resync_msgs
            .iter()
            .any(|m| matches!(m, SendType::RawBuffer(_)))
    );
    let resync_commit = resync_msgs
        .into_iter()
        .find_map(|m| match m {
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("Reconnect resync must replay SinglePixel surface");
    assert_eq!(
        resync_commit.buffer,
        Some(BufferAssignment::SinglePixel(color2))
    );
    assert_eq!(
        resync_commit.viewport_state.and_then(|vp| vp.dst),
        Some((320, 240).into()),
    );

    spb1.destroy();
    spb2.destroy();
    viewport.destroy();
    roundtrip(&mut display, &mut state, &conn, &mut eq, &mut cd);
    drop((
        spb1,
        spb2,
        shm_buf,
        pool,
        viewport,
        xdg_toplevel,
        xdg_surface,
        surface,
        spb_mgr,
        viewporter,
        wm_base,
        shm,
        compositor,
        registry,
        cd,
        qh,
        eq,
        conn,
    ));
    display.dispatch_clients(&mut state).unwrap();
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum WirePointerFocusEvent {
    Enter(u32),
    Leave(u32),
}

#[derive(Default)]
struct AlphaWireClientData {
    registry: Option<
        wayland_client::protocol::wl_registry::WlRegistry,
    >,
    compositor: Option<
        wayland_client::protocol::wl_compositor::WlCompositor,
    >,
    shm: Option<wayland_client::protocol::wl_shm::WlShm>,
    subcompositor: Option<
        wayland_client::protocol::wl_subcompositor::WlSubcompositor,
    >,
    viewporter: Option<
        wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter,
    >,
    xdg_wm_base: Option<
        wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase,
    >,
    alpha_modifier_global: Option<(u32, u32)>,
    alpha_modifier: Option<
        wayland_protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1::WpAlphaModifierV1,
    >,
    background_effect_global: Option<(u32, u32)>,
    background_effect_manager: Option<
        wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1,
    >,
    background_effect_capabilities: Vec<u32>,
    seat: Option<wayland_client::protocol::wl_seat::WlSeat>,
    pointer: Option<wayland_client::protocol::wl_pointer::WlPointer>,
    keyboard: Option<wayland_client::protocol::wl_keyboard::WlKeyboard>,
    last_button_serial: Option<u32>,
    pointer_focus_events: Vec<WirePointerFocusEvent>,
    pointer_motions: Vec<(f64, f64)>,
    key_events: Vec<(u32, bool)>,
    frame_callbacks_done: Vec<u32>,
}

impl wayland_client::Dispatch<wayland_client::protocol::wl_registry::WlRegistry, ()>
    for AlphaWireClientData
{
    fn event(
        state: &mut Self,
        registry: &wayland_client::protocol::wl_registry::WlRegistry,
        event: wayland_client::protocol::wl_registry::Event,
        _data: &(),
        _conn: &wayland_client::Connection,
        qh: &wayland_client::QueueHandle<Self>,
    ) {
        if let wayland_client::protocol::wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_shm" => {
                    state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_seat" => {
                    state.seat = Some(registry.bind(name, version.min(9), qh, ()));
                },
                "wl_subcompositor" => {
                    state.subcompositor = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_viewporter" => {
                    state.viewporter = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wp_alpha_modifier_v1" => {
                    state.alpha_modifier_global = Some((name, version));
                    state.alpha_modifier = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "ext_background_effect_manager_v1" => {
                    state.background_effect_global = Some((name, version));
                    state.background_effect_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl
    wayland_client::Dispatch<
        wayland_client::protocol::wl_callback::WlCallback,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    > for AlphaWireClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &wayland_client::protocol::wl_callback::WlCallback,
        event: wayland_client::protocol::wl_callback::Event,
        done: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        _conn: &wayland_client::Connection,
        _qh: &wayland_client::QueueHandle<Self>,
    ) {
        if matches!(
            event,
            wayland_client::protocol::wl_callback::Event::Done { .. }
        ) {
            done.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

impl wayland_client::Dispatch<wayland_client::protocol::wl_callback::WlCallback, u32>
    for AlphaWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &wayland_client::protocol::wl_callback::WlCallback,
        event: wayland_client::protocol::wl_callback::Event,
        tag: &u32,
        _conn: &wayland_client::Connection,
        _qh: &wayland_client::QueueHandle<Self>,
    ) {
        if matches!(
            event,
            wayland_client::protocol::wl_callback::Event::Done { .. }
        ) {
            state.frame_callbacks_done.push(*tag);
        }
    }
}

delegate_noop!(AlphaWireClientData: ignore wl_compositor::WlCompositor);
delegate_noop!(AlphaWireClientData: ignore wayland_client::protocol::wl_shm::WlShm);
delegate_noop!(AlphaWireClientData: ignore wayland_client::protocol::wl_shm_pool::WlShmPool);
delegate_noop!(AlphaWireClientData: ignore wayland_client::protocol::wl_buffer::WlBuffer);
delegate_noop!(AlphaWireClientData: ignore wayland_client::protocol::wl_region::WlRegion);
delegate_noop!(AlphaWireClientData: ignore wl_surface::WlSurface);
delegate_noop!(AlphaWireClientData: ignore wayland_client::protocol::wl_subcompositor::WlSubcompositor);
delegate_noop!(AlphaWireClientData: ignore wayland_client::protocol::wl_subsurface::WlSubsurface);
delegate_noop!(AlphaWireClientData: ignore wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter);
delegate_noop!(AlphaWireClientData: ignore wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport);
delegate_noop!(AlphaWireClientData: ignore wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase);
delegate_noop!(AlphaWireClientData: ignore wayland_protocols::xdg::shell::client::xdg_toplevel::XdgToplevel);

impl wayland_client::Dispatch<wayland_protocols::xdg::shell::client::xdg_surface::XdgSurface, ()>
    for AlphaWireClientData
{
    fn event(
        _state: &mut Self,
        proxy: &wayland_protocols::xdg::shell::client::xdg_surface::XdgSurface,
        event: wayland_protocols::xdg::shell::client::xdg_surface::Event,
        _data: &(),
        _conn: &wayland_client::Connection,
        _qh: &wayland_client::QueueHandle<Self>,
    ) {
        if let wayland_protocols::xdg::shell::client::xdg_surface::Event::Configure { serial } =
            event
        {
            proxy.ack_configure(serial);
        }
    }
}
delegate_noop!(AlphaWireClientData: ignore wayland_protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1::WpAlphaModifierV1);
delegate_noop!(AlphaWireClientData: ignore wayland_protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1);
delegate_noop!(AlphaWireClientData: ignore wayland_protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1);

impl wayland_client::Dispatch<wayland_client::protocol::wl_seat::WlSeat, ()>
    for AlphaWireClientData
{
    fn event(
        state: &mut Self,
        seat: &wayland_client::protocol::wl_seat::WlSeat,
        event: wayland_client::protocol::wl_seat::Event,
        _data: &(),
        _conn: &wayland_client::Connection,
        qh: &wayland_client::QueueHandle<Self>,
    ) {
        use wayland_client::WEnum;
        use wayland_client::protocol::wl_seat;

        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
            if caps.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
        }
    }
}

impl wayland_client::Dispatch<wayland_client::protocol::wl_pointer::WlPointer, ()>
    for AlphaWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &wayland_client::protocol::wl_pointer::WlPointer,
        event: wayland_client::protocol::wl_pointer::Event,
        _data: &(),
        _conn: &wayland_client::Connection,
        _qh: &wayland_client::QueueHandle<Self>,
    ) {
        use wayland_client::protocol::wl_pointer;

        match event {
            wl_pointer::Event::Enter { surface, .. } => {
                state
                    .pointer_focus_events
                    .push(WirePointerFocusEvent::Enter(surface.id().protocol_id()));
            },
            wl_pointer::Event::Leave { surface, .. } => {
                state
                    .pointer_focus_events
                    .push(WirePointerFocusEvent::Leave(surface.id().protocol_id()));
            },
            wl_pointer::Event::Button { serial, .. } => {
                state.last_button_serial = Some(serial);
            },
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.pointer_motions.push((surface_x, surface_y));
            },
            _ => {},
        }
    }
}

impl wayland_client::Dispatch<wayland_client::protocol::wl_keyboard::WlKeyboard, ()>
    for AlphaWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &wayland_client::protocol::wl_keyboard::WlKeyboard,
        event: wayland_client::protocol::wl_keyboard::Event,
        _data: &(),
        _conn: &wayland_client::Connection,
        _qh: &wayland_client::QueueHandle<Self>,
    ) {
        use wayland_client::WEnum;
        use wayland_client::protocol::wl_keyboard;

        if let wl_keyboard::Event::Key {
            key,
            state: key_state,
            ..
        } = event
        {
            let pressed = matches!(key_state, WEnum::Value(wl_keyboard::KeyState::Pressed));
            state.key_events.push((key, pressed));
        }
    }
}

impl
    wayland_client::Dispatch<
        wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1,
        (),
    > for AlphaWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1,
        event: wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::Event,
        _data: &(),
        _conn: &wayland_client::Connection,
        _qh: &wayland_client::QueueHandle<Self>,
    ) {
        if let wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::Event::Capabilities { flags } = event {
            let bits = match flags {
                wayland_client::WEnum::Value(value) => value.bits(),
                wayland_client::WEnum::Unknown(raw) => raw,
            };
            state.background_effect_capabilities.push(bits);
        }
    }
}

struct AlphaWireHarness {
    display: Display<WprsServerState>,
    event_loop: smithay::reexports::calloop::EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: wprs_protocol::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<Connection>,
    queue: Option<wayland_client::EventQueue<AlphaWireClientData>>,
    qh: QueueHandle<AlphaWireClientData>,
    client_data: AlphaWireClientData,
}

impl Drop for AlphaWireHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl AlphaWireHarness {
    fn new(connected: bool) -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: smithay::reexports::calloop::EventLoop<WprsServerState> =
            smithay::reexports::calloop::EventLoop::try_new().unwrap();
        let serializer = wprs_protocol::serialization::Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                wprs_protocol::serialization::RecvType::Connected(
                    wprs_protocol::serialization::ClientAttachInfo {
                        supported_video_codecs: crate::video::supported_video_codecs(),
                        ..wprs_protocol::serialization::ClientAttachInfo::default()
                    },
                ),
            );
            state.handle_event(
                conn_id,
                wprs_protocol::serialization::RecvType::Object(
                    wprs_protocol::serialization::Event::Output(Box::new(
                        wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
                    )),
                ),
            );
            (conn_id, rx)
        } else {
            (0, wprs_protocol::serialization::PriorityReceiver::empty())
        };

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            event_loop,
            state,
            rx,
            conn_id,
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: AlphaWireClientData {
                registry: Some(reg),
                ..AlphaWireClientData::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn roundtrip_async(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn roundtrip(&mut self) {
        self.roundtrip_async();
        self.drain_pending_encode();
    }

    fn drain_pending_encode(&mut self) {
        self.state.drain_pending_encode(&mut self.event_loop);
        self.display.flush_clients().unwrap();
    }

    fn try_roundtrip(&mut self) -> Option<wayland_client::backend::protocol::ProtocolError> {
        let conn = self.conn.as_ref().expect("connection active");
        let queue = self.queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = queue.dispatch_pending(&mut self.client_data);
            if let Some(err) = conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("roundtrip did not finish");
    }

    fn drain_messages(&self) -> Vec<SendType<Request>> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            out.push(msg);
        }
        out
    }

    fn drain_requests(&self) -> Vec<Request> {
        self.drain_messages()
            .into_iter()
            .filter_map(|msg| match msg {
                SendType::Object(req) => Some(req),
                SendType::RawBuffer(_) | SendType::VideoFrame(_) => None,
            })
            .collect()
    }

    fn ack_frame_with_digest_async(&mut self, seq: u64, cache_state_digest: u64) {
        self.state.handle_event(
            self.conn_id,
            wprs_protocol::serialization::RecvType::Object(
                wprs_protocol::serialization::Event::FrameAck {
                    seq,
                    queue_depth: 0,
                    decode_us: 0,
                    client_recv_us: 0,
                    cache_state_digest,
                },
            ),
        );
    }

    fn ack_frame_async(&mut self, seq: u64) {
        let cache_state_digest = self
            .state
            .session
            .as_ref()
            .and_then(|s| s.frame_cache_seqs.get(&seq).copied())
            .and_then(|cache_seq| {
                self.state
                    .tile_cache
                    .as_ref()
                    .and_then(|tc| tc.expected_digest_at(cache_seq))
            })
            .unwrap_or(0);
        self.ack_frame_with_digest_async(seq, cache_state_digest);
    }

    fn ack_frame(&mut self, seq: u64) {
        self.ack_frame_async(seq);
        self.drain_pending_encode();
    }

    fn pump_timers(&mut self, duration: Duration) {
        let deadline = std::time::Instant::now() + duration;
        while std::time::Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            self.event_loop
                .dispatch(
                    Some(remaining.min(Duration::from_millis(5))),
                    &mut self.state,
                )
                .unwrap();
            self.display.flush_clients().unwrap();
        }
        // Final non-blocking dispatch ensures any timer that expired while
        // preempted past `deadline` still runs before the roundtrip.
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
        self.display.flush_clients().unwrap();
        self.roundtrip();
    }

    fn pump_timers_until(&mut self, timeout: Duration, cond: impl Fn(&Self) -> bool) {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            self.event_loop
                .dispatch(Some(Duration::from_millis(5)), &mut self.state)
                .unwrap();
            self.display.flush_clients().unwrap();
            self.roundtrip();
            if cond(self) || std::time::Instant::now() >= deadline {
                return;
            }
        }
    }

    fn server_surface_id(&self, surface: &wl_surface::WlSurface) -> WlSurfaceId {
        let proto_id = surface.id().protocol_id();
        self.state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == proto_id).then_some(sid))
            .expect("surface must be indexed in object_map")
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state.handle_event(
            conn_id,
            wprs_protocol::serialization::RecvType::Disconnected,
        );
    }

    fn connect_wprsc_async(&mut self) {
        if self.state.session.is_some() {
            let old_conn_id = self.conn_id;
            self.state.serializer.disconnect_test_client(old_conn_id);
            self.state.handle_event(
                old_conn_id,
                wprs_protocol::serialization::RecvType::Disconnected,
            );
        }
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = conn_id;
        self.rx = rx;
        self.state.handle_event(
            conn_id,
            wprs_protocol::serialization::RecvType::Connected(
                wprs_protocol::serialization::ClientAttachInfo::default(),
            ),
        );
        self.state.handle_event(
            conn_id,
            wprs_protocol::serialization::RecvType::Object(
                wprs_protocol::serialization::Event::Output(Box::new(
                    wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
                )),
            ),
        );
    }

    fn connect_wprsc(&mut self) {
        self.connect_wprsc_async();
        self.drain_pending_encode();
    }
}

fn last_committed_alpha(reqs: &[Request], target: WlSurfaceId) -> Option<Option<u32>> {
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    reqs.iter().rev().find_map(|req| match req {
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(state),
        }) if surface.surface == target => Some(state.alpha_multiplier),
        _ => None,
    })
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_alpha_modifier_v1_double_buffering_destroy_recreate_subsurface_and_reconnect_wire() {
    let mut h = AlphaWireHarness::new(true);
    assert_eq!(
        h.client_data.alpha_modifier_global.map(|(_, v)| v),
        Some(1),
        "wprsd must advertise wp_alpha_modifier_v1 at version 1."
    );

    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let alpha_mgr = h.client_data.alpha_modifier.clone().unwrap();

    // 1. Initial commit with no alpha modifier carries `alpha_multiplier: None`.
    let parent = compositor.create_surface(&h.qh, ());
    let xdg_surface = wm_base.get_xdg_surface(&parent, &h.qh, ());
    let _toplevel = xdg_surface.get_toplevel(&h.qh, ());
    parent.commit();
    h.roundtrip();
    let parent_id = h.server_surface_id(&parent);
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(None)
    );

    // 2. `set_multiplier` is strictly double-buffered: nothing emitted before `commit()`.
    let alpha_1 = alpha_mgr.get_surface(&parent, &h.qh, ());
    alpha_1.set_multiplier(0x8000_0001);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Uncommitted set_multiplier must not emit Surface(Commit)."
    );

    // Committing emits exact raw `u32` (preserving odd LSBs lost by `f32`).
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(0x8000_0001))
    );

    // Unchanged bufferless commit is deduplicated cleanly.
    parent.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unchanged bufferless commit must be deduplicated."
    );

    // 3. `0` (transparent), `u32::MAX` (normalized to `None`), and `u32::MAX - 1`.
    alpha_1.set_multiplier(0);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(0))
    );

    alpha_1.set_multiplier(u32::MAX);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(None)
    );

    alpha_1.set_multiplier(u32::MAX - 1);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(u32::MAX - 1))
    );

    // 4. `destroy()` resets multiplier on the NEXT commit (double-buffered) and
    //    immediately permits creating a new `wp_alpha_modifier_surface_v1`.
    alpha_1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Destroying wp_alpha_modifier_surface_v1 must not emit before wl_surface.commit."
    );

    let alpha_2 = alpha_mgr.get_surface(&parent, &h.qh, ());
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(None),
        "Commit after destroy() + re-get_surface without set_multiplier must apply reset."
    );

    alpha_2.set_multiplier(0x1234_5678);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_alpha(&h.drain_requests(), parent_id),
        Some(Some(0x1234_5678))
    );

    // 5. Synchronized subsurface alpha commits are deferred until parent commits.
    let child = compositor.create_surface(&h.qh, ());
    let _subsurface = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    let child_alpha = alpha_mgr.get_surface(&child, &h.qh, ());
    child_alpha.set_multiplier(0x4000_0003);
    child.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Synchronized subsurface alpha commit must wait for parent commit."
    );

    parent.commit();
    h.roundtrip();
    let child_id = h.server_surface_id(&child);
    let sync_commit_reqs = h.drain_requests();
    assert_eq!(
        last_committed_alpha(&sync_commit_reqs, child_id),
        Some(Some(0x4000_0003))
    );
    assert_eq!(
        last_committed_alpha(&sync_commit_reqs, parent_id),
        Some(Some(0x1234_5678))
    );

    // 6. Detached update + reconnect initial sync carries committed alpha for
    //    both parent and synchronized subsurface.
    h.disconnect_wprsc();
    alpha_2.set_multiplier(0x5555_AAAA);
    parent.commit();
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert_eq!(
        last_committed_alpha(&resync_reqs, parent_id),
        Some(Some(0x5555_AAAA))
    );
    assert_eq!(
        last_committed_alpha(&resync_reqs, child_id),
        Some(Some(0x4000_0003))
    );

    child_alpha.destroy();
    alpha_2.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_alpha_modifier_v1_protocol_errors_and_abrupt_disconnect_wire() {
    use wayland_protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1;
    use wayland_protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1;

    // 1. Duplicate `get_surface` on a surface with a live `wp_alpha_modifier_surface_v1`
    //    raises `wp_alpha_modifier_v1::Error::AlreadyConstructed` (code 0).
    let mut h1 = AlphaWireHarness::new(true);
    let comp1 = h1.client_data.compositor.clone().unwrap();
    let mgr1 = h1.client_data.alpha_modifier.clone().unwrap();
    let s1 = comp1.create_surface(&h1.qh, ());
    let _a1 = mgr1.get_surface(&s1, &h1.qh, ());
    h1.roundtrip();
    let _a2 = mgr1.get_surface(&s1, &h1.qh, ());
    let err1 = h1
        .try_roundtrip()
        .expect("Duplicate get_surface must raise already_constructed protocol error.");
    assert_eq!(
        err1.code,
        wp_alpha_modifier_v1::Error::AlreadyConstructed as u32
    );

    // 2. `set_multiplier` after `wl_surface.destroy()` raises `NoSurface` (code 0).
    let mut h2 = AlphaWireHarness::new(true);
    let comp2 = h2.client_data.compositor.clone().unwrap();
    let mgr2 = h2.client_data.alpha_modifier.clone().unwrap();
    let s2 = comp2.create_surface(&h2.qh, ());
    let a2 = mgr2.get_surface(&s2, &h2.qh, ());
    s2.destroy();
    a2.set_multiplier(0x8000_0000);
    let err2 = h2
        .try_roundtrip()
        .expect("set_multiplier after wl_surface.destroy must raise no_surface protocol error.");
    assert_eq!(
        err2.code,
        wp_alpha_modifier_surface_v1::Error::NoSurface as u32
    );

    // 3. `destroy()` after `wl_surface.destroy()` also raises `NoSurface` (code 0).
    let mut h3 = AlphaWireHarness::new(true);
    let comp3 = h3.client_data.compositor.clone().unwrap();
    let mgr3 = h3.client_data.alpha_modifier.clone().unwrap();
    let s3 = comp3.create_surface(&h3.qh, ());
    let a3 = mgr3.get_surface(&s3, &h3.qh, ());
    s3.destroy();
    a3.destroy();
    let err3 = h3
        .try_roundtrip()
        .expect("destroy after wl_surface.destroy must raise no_surface protocol error.");
    assert_eq!(
        err3.code,
        wp_alpha_modifier_surface_v1::Error::NoSurface as u32
    );

    // 4. Abrupt client disconnect with a live `wp_alpha_modifier_surface_v1`
    //    cleans up without panicking or posting spurious protocol errors.
    let mut h4 = AlphaWireHarness::new(true);
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    h4.display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(h4.state.serializer.writer())),
        )
        .unwrap();
    let conn_b = Connection::from_socket(client_sock).unwrap();
    let mut eq_b = conn_b.new_event_queue::<AlphaWireClientData>();
    let qh_b = eq_b.handle();
    let mut data_b = AlphaWireClientData::default();
    let reg_b = conn_b.display().get_registry(&qh_b, ());
    data_b.registry = Some(reg_b);
    let _ = conn_b.flush();
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    eq_b.blocking_dispatch(&mut data_b).unwrap();

    let comp_b = data_b.compositor.clone().unwrap();
    let mgr_b = data_b.alpha_modifier.clone().unwrap();
    let surf_b = comp_b.create_surface(&qh_b, ());
    let alpha_b = mgr_b.get_surface(&surf_b, &qh_b, ());
    alpha_b.set_multiplier(0x7777_0000);
    surf_b.commit();
    let _ = conn_b.flush();
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    h4.drain_requests();

    // Drop the client connection abruptly without destroying `alpha_b` or `surf_b`.
    drop((alpha_b, surf_b, mgr_b, comp_b, eq_b, data_b, conn_b));
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    assert!(
        h4.drain_requests()
            .iter()
            .any(|req| matches!(req, Request::ClientDisconnected(_))),
        "Abrupt client disconnect must cleanly emit ClientDisconnected."
    );
}

fn last_committed_blur_region(
    reqs: &[Request],
    target: WlSurfaceId,
) -> Option<Option<wprs_protocol::serialization::wayland::Region>> {
    reqs.iter().rev().find_map(|req| match req {
        Request::Surface(wprs_protocol::serialization::wayland::SurfaceRequest {
            surface,
            payload: wprs_protocol::serialization::wayland::SurfaceRequestPayload::Commit(state),
        }) if surface.surface == target => Some(state.blur_region.clone()),
        _ => None,
    })
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ext_background_effect_v1_snapshot_double_buffering_destroy_subsurface_and_reconnect_wire() {
    use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1;
    use wprs_protocol::serialization::geometry::Rectangle;
    use wprs_protocol::serialization::wayland::RectangleKind;
    use wprs_protocol::serialization::wayland::Region;

    let mut h = AlphaWireHarness::new(true);
    assert_eq!(
        h.client_data.background_effect_global.map(|(_, v)| v),
        Some(1),
        "wprsd must advertise ext_background_effect_manager_v1 at version 1."
    );
    assert_eq!(
        h.client_data.background_effect_capabilities,
        vec![ext_background_effect_manager_v1::Capability::Blur.bits()],
        "wprsd must advertise Capability::Blur upon bind."
    );

    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let mgr = h.client_data.background_effect_manager.clone().unwrap();

    // 1. Initial commit with no background effect carries `blur_region: None`.
    let parent = compositor.create_surface(&h.qh, ());
    let xdg_surface = wm_base.get_xdg_surface(&parent, &h.qh, ());
    let _toplevel = xdg_surface.get_toplevel(&h.qh, ());
    parent.commit();
    h.roundtrip();
    let parent_id = h.server_surface_id(&parent);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None)
    );

    // 2. `set_blur_region` is double-buffered AND copies `wl_region` contents
    //    at request time: mutating and destroying the `wl_region` before
    //    `wl_surface.commit()` must not affect the committed blur region.
    let be_1 = mgr.get_background_effect(&parent, &h.qh, ());
    let region_1 = compositor.create_region(&h.qh, ());
    region_1.add(0, 0, 200, 150);
    region_1.subtract(20, 20, 40, 30);
    be_1.set_blur_region(Some(&region_1));
    // Mutate and destroy `region_1` BEFORE commit to verify copy semantics.
    region_1.add(500, 500, 99, 99);
    region_1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Uncommitted set_blur_region must not emit Surface(Commit)."
    );

    let expected_1 = Region::from_rects(vec![
        (RectangleKind::Add, Rectangle::new(0, 0, 200, 150)),
        (RectangleKind::Subtract, Rectangle::new(20, 20, 40, 30)),
    ]);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_1))
    );

    // Unchanged bufferless commit is deduplicated cleanly.
    parent.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unchanged bufferless commit must be deduplicated."
    );

    // 3. Passing an empty `wl_region` normalizes to `None`.
    let empty_region = compositor.create_region(&h.qh, ());
    be_1.set_blur_region(Some(&empty_region));
    empty_region.destroy();
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None)
    );

    // Re-set a region, then clear via `set_blur_region(None)`.
    let region_2 = compositor.create_region(&h.qh, ());
    region_2.add(10, 12, 80, 60);
    be_1.set_blur_region(Some(&region_2));
    region_2.destroy();
    parent.commit();
    h.roundtrip();
    let expected_2 = Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(10, 12, 80, 60))]);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_2))
    );

    be_1.set_blur_region(None);
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None)
    );

    // 4. `ext_background_effect_manager_v1.destroy()` does not affect existing
    //    `ext_background_effect_surface_v1` objects.
    let (mgr_name, _) = h.client_data.background_effect_global.unwrap();
    mgr.destroy();
    let region_after_mgr_destroy = compositor.create_region(&h.qh, ());
    region_after_mgr_destroy.add(5, 6, 70, 50);
    be_1.set_blur_region(Some(&region_after_mgr_destroy));
    region_after_mgr_destroy.destroy();
    parent.commit();
    h.roundtrip();
    let expected_after_mgr_destroy =
        Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(5, 6, 70, 50))]);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_after_mgr_destroy))
    );

    // Rebind manager for subsequent creation tests.
    let mgr_2: ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind(mgr_name, 1, &h.qh, ());

    // 5. `ext_background_effect_surface_v1.destroy()` resets blur on the NEXT
    //    commit (double-buffered) and immediately permits creating a new object.
    be_1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Destroying ext_background_effect_surface_v1 must not emit before wl_surface.commit."
    );

    let be_2 = mgr_2.get_background_effect(&parent, &h.qh, ());
    parent.commit();
    h.roundtrip();
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(None),
        "Commit after destroy() + re-create without set_blur_region must apply reset."
    );

    let region_3 = compositor.create_region(&h.qh, ());
    region_3.add(1, 2, 120, 90);
    be_2.set_blur_region(Some(&region_3));
    region_3.destroy();
    parent.commit();
    h.roundtrip();
    let expected_3 = Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(1, 2, 120, 90))]);
    assert_eq!(
        last_committed_blur_region(&h.drain_requests(), parent_id),
        Some(Some(expected_3.clone()))
    );

    // 6. Synchronized subsurface blur commits wait for parent commit.
    let child = compositor.create_surface(&h.qh, ());
    let _subsurface = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    let child_be = mgr_2.get_background_effect(&child, &h.qh, ());
    let child_region = compositor.create_region(&h.qh, ());
    child_region.add(4, 4, 32, 24);
    child_be.set_blur_region(Some(&child_region));
    child_region.destroy();
    child.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Synchronized subsurface blur commit must wait for parent commit."
    );

    parent.commit();
    h.roundtrip();
    let child_id = h.server_surface_id(&child);
    let expected_child =
        Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(4, 4, 32, 24))]);
    let sync_commit_reqs = h.drain_requests();
    assert_eq!(
        last_committed_blur_region(&sync_commit_reqs, child_id),
        Some(Some(expected_child.clone()))
    );
    assert_eq!(
        last_committed_blur_region(&sync_commit_reqs, parent_id),
        Some(Some(expected_3))
    );

    // 7. Detached update + reconnect initial sync carries committed blur
    //    regions for both parent and synchronized subsurface.
    h.disconnect_wprsc();
    let region_detached = compositor.create_region(&h.qh, ());
    region_detached.add(8, 16, 160, 120);
    be_2.set_blur_region(Some(&region_detached));
    region_detached.destroy();
    parent.commit();
    h.roundtrip();

    let expected_detached =
        Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(8, 16, 160, 120))]);
    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert_eq!(
        last_committed_blur_region(&resync_reqs, parent_id),
        Some(Some(expected_detached))
    );
    assert_eq!(
        last_committed_blur_region(&resync_reqs, child_id),
        Some(Some(expected_child))
    );

    child_be.destroy();
    be_2.destroy();
    mgr_2.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ext_background_effect_v1_protocol_errors_inert_destroy_and_abrupt_disconnect_wire() {
    use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1;
    use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1;

    // 1. Duplicate `get_background_effect` on a surface with a live object
    //    raises `Error::BackgroundEffectExists` (code 0).
    let mut h1 = AlphaWireHarness::new(true);
    let comp1 = h1.client_data.compositor.clone().unwrap();
    let mgr1 = h1.client_data.background_effect_manager.clone().unwrap();
    let s1 = comp1.create_surface(&h1.qh, ());
    let _be1 = mgr1.get_background_effect(&s1, &h1.qh, ());
    h1.roundtrip();
    let _be2 = mgr1.get_background_effect(&s1, &h1.qh, ());
    let err1 = h1
        .try_roundtrip()
        .expect("Duplicate get_background_effect must raise background_effect_exists.");
    assert_eq!(
        err1.code,
        ext_background_effect_manager_v1::Error::BackgroundEffectExists as u32
    );

    // 2. `set_blur_region` after `wl_surface.destroy()` raises
    //    `Error::SurfaceDestroyed` (code 0).
    let mut h2 = AlphaWireHarness::new(true);
    let comp2 = h2.client_data.compositor.clone().unwrap();
    let mgr2 = h2.client_data.background_effect_manager.clone().unwrap();
    let s2 = comp2.create_surface(&h2.qh, ());
    let be2 = mgr2.get_background_effect(&s2, &h2.qh, ());
    s2.destroy();
    be2.set_blur_region(None);
    let err2 = h2
        .try_roundtrip()
        .expect("set_blur_region after wl_surface.destroy must raise surface_destroyed.");
    assert_eq!(
        err2.code,
        ext_background_effect_surface_v1::Error::SurfaceDestroyed as u32
    );

    // 3. `ext_background_effect_surface_v1.destroy()` after `wl_surface.destroy()`
    //    is valid on an inert object and must NOT raise a protocol error.
    let mut h3 = AlphaWireHarness::new(true);
    let comp3 = h3.client_data.compositor.clone().unwrap();
    let mgr3 = h3.client_data.background_effect_manager.clone().unwrap();
    let s3 = comp3.create_surface(&h3.qh, ());
    let be3 = mgr3.get_background_effect(&s3, &h3.qh, ());
    s3.destroy();
    be3.destroy();
    assert!(
        h3.try_roundtrip().is_none(),
        "Destroying an inert ext_background_effect_surface_v1 after wl_surface.destroy must succeed."
    );

    // 4. Abrupt client disconnect with a live `ext_background_effect_surface_v1`
    //    cleans up without panicking or posting spurious protocol errors.
    let mut h4 = AlphaWireHarness::new(true);
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    h4.display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(h4.state.serializer.writer())),
        )
        .unwrap();
    let conn_b = Connection::from_socket(client_sock).unwrap();
    let mut eq_b = conn_b.new_event_queue::<AlphaWireClientData>();
    let qh_b = eq_b.handle();
    let mut data_b = AlphaWireClientData::default();
    let reg_b = conn_b.display().get_registry(&qh_b, ());
    data_b.registry = Some(reg_b);
    let _ = conn_b.flush();
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    eq_b.blocking_dispatch(&mut data_b).unwrap();

    let comp_b = data_b.compositor.clone().unwrap();
    let mgr_b = data_b.background_effect_manager.clone().unwrap();
    let surf_b = comp_b.create_surface(&qh_b, ());
    let be_b = mgr_b.get_background_effect(&surf_b, &qh_b, ());
    let reg_region = comp_b.create_region(&qh_b, ());
    reg_region.add(0, 0, 50, 50);
    be_b.set_blur_region(Some(&reg_region));
    reg_region.destroy();
    surf_b.commit();
    let _ = conn_b.flush();
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    h4.drain_requests();

    // Drop the client connection abruptly without destroying `be_b` or `surf_b`.
    drop((be_b, surf_b, mgr_b, comp_b, eq_b, data_b, conn_b));
    h4.display.dispatch_clients(&mut h4.state).unwrap();
    h4.display.flush_clients().unwrap();
    assert!(
        h4.drain_requests()
            .iter()
            .any(|req| matches!(req, Request::ClientDisconnected(_))),
        "Abrupt client disconnect must cleanly emit ClientDisconnected."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_frame_backpressure_coalescing_fair_fifo_pixels_and_reconnect_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;
    use std::os::fd::AsFd;

    use speshka::filtering;
    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wayland_client::protocol::wl_shm;
    use wprs_protocol::constants;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::StreamingCompressedTiles;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let mut h = AlphaWireHarness::new(true);
    let seed_low_rtt = |h: &mut AlphaWireHarness| {
        // Keep `min_rtt` below one 60 Hz frame so contention delays never
        // BDP-scale `max_in_flight` above `MAX_IN_FLIGHT_FRAMES` mid-test.
        h.state
            .session_mut()
            .link_estimator
            .record_heartbeat_rtt(Duration::from_millis(1), std::time::Instant::now());
    };
    seed_low_rtt(&mut h);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let width = 16usize;
    let height = 16usize;
    let stride = width * 4;
    let byte_len = height * stride;

    let make_shm_surface = |tag: &str, h: &mut AlphaWireHarness| {
        let path = std::env::temp_dir().join(format!(
            "wprs_bp_test_{tag}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let pixels = vec![0x10u8; byte_len];
        file.write_all(&pixels).unwrap();
        _ = std::fs::remove_file(&path);
        let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
        let buf = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            stride as i32,
            wl_shm::Format::Argb8888,
            &h.qh,
            (),
        );
        let surf = compositor.create_surface(&h.qh, ());
        (surf, pool, buf, file, pixels)
    };

    let paint_rect = |pixels: &mut [u8], x: usize, y: usize, w: usize, hh: usize, px: [u8; 4]| {
        for row in y..(y + hh) {
            for col in x..(x + w) {
                let off = row * stride + col * 4;
                pixels[off..off + 4].copy_from_slice(&px);
            }
        }
    };

    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut client_cache = filtering::ClientTileCache::new();
    let decode_tiles = |tiles: StreamingCompressedTiles,
                        decompressor: &mut ShardingDecompressor,
                        client_cache: &mut filtering::ClientTileCache|
     -> Vec<u8> {
        let mut wire = Vec::new();
        tiles.framed_write(&mut wire).unwrap();
        let mut received = None;
        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
            received = Some(stream);
            Ok(())
        })
        .unwrap();
        let validated = ValidatedTileStream::new(received.unwrap()).unwrap();
        let mut out = vec![0u8; byte_len];
        filtering::decompress_and_unfilter_streaming(
            validated,
            decompressor,
            &mut out,
            Some(client_cache),
        )
        .unwrap();
        out
    };

    let (s1, _p1, b1, mut f1, mut px1) = make_shm_surface("s1", &mut h);
    let (s2, _p2, b2, mut f2, mut px2) = make_shm_surface("s2", &mut h);

    // 1. First `MAX_IN_FLIGHT_FRAMES` commits consume all credits immediately.
    let mut in_flight_seqs = Vec::new();
    let mut s1_canvas = Vec::new();
    for step in 0..constants::MAX_IN_FLIGHT_FRAMES {
        paint_rect(
            &mut px1,
            0,
            0,
            width,
            height,
            [0x20 + step as u8, 0x30, 0x40, 0xFF],
        );
        f1.rewind().unwrap();
        f1.write_all(&px1).unwrap();
        s1.attach(Some(&b1), 0, 0);
        s1.commit();
        h.roundtrip();
    }
    let sid1 = h.server_surface_id(&s1);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            let frame_seq = tiles.header.frame_seq;
            s1_canvas = decode_tiles(tiles, &mut decompressor, &mut client_cache);
            in_flight_seqs.push(frame_seq);
        }
    }
    assert_eq!(in_flight_seqs.len(), constants::MAX_IN_FLIGHT_FRAMES);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);
    assert_eq!(s1_canvas, px1);

    // 2. Rapidly commit 12 more frames on S1 (with disjoint partial damage rects
    //    and accumulated buffer_delta) interleaved with commits on S2 without
    //    any FrameAck -> zero extra RawBuffers sent, both coalesced in FIFO order!
    for i in 0..6u8 {
        paint_rect(&mut px1, 0, 0, 8, 8, [0xA0 + i, 0x11, 0x22, 0xFF]);
        f1.rewind().unwrap();
        f1.write_all(&px1).unwrap();
        s1.attach(Some(&b1), 0, 0);
        s1.damage_buffer(0, 0, 8, 8);
        if i == 0 {
            s1.offset(3, -1);
        }
        s1.commit();

        paint_rect(&mut px2, 0, 0, width, height, [0x50 + i, 0x60, 0x70, 0xFF]);
        f2.rewind().unwrap();
        f2.write_all(&px2).unwrap();
        s2.attach(Some(&b2), 0, 0);
        s2.commit();

        paint_rect(&mut px1, 8, 8, 8, 8, [0xB0 + i, 0x33, 0x44, 0xFF]);
        f1.rewind().unwrap();
        f1.write_all(&px1).unwrap();
        s1.attach(Some(&b1), 0, 0);
        s1.damage_buffer(8, 8, 8, 8);
        if i == 5 {
            s1.offset(-1, 5);
        }
        s1.commit();
        h.roundtrip();
    }
    let sid2 = h.server_surface_id(&s2);
    assert!(
        h.drain_messages().is_empty(),
        "no frames or commits should be emitted while credits are exhausted"
    );
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 2);

    // 3. Stale/unknown FrameAck is ignored and does not flush anything.
    h.ack_frame(99_999);
    assert!(h.drain_messages().is_empty());
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );

    // 4. Ack 1st credit -> S1 flushes FIRST (FIFO) with exact coalesced pixels
    //    and summed `buffer_delta == (2, 4)`.
    h.ack_frame(in_flight_seqs.remove(0));
    let msgs = h.drain_messages();
    let mut s1_flushed_seq = None;
    let mut s1_flushed_delta = None;
    for msg in msgs {
        match msg {
            SendType::RawBuffer(tiles) => {
                s1_flushed_seq = Some(tiles.header.frame_seq);
                s1_canvas = decode_tiles(tiles, &mut decompressor, &mut client_cache);
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) => {
                assert_eq!(surface.surface, sid1);
                s1_flushed_delta = st.buffer_delta;
            },
            other => panic!("unexpected message on S1 flush: {other:?}"),
        }
    }
    in_flight_seqs.push(s1_flushed_seq.expect("S1 must flush RawBuffer"));
    assert_eq!(s1_flushed_delta, Some((2, 4).into()));
    assert_eq!(
        s1_canvas, px1,
        "coalesced S1 pixels must match final frame bit-for-bit"
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 1);

    // 5. Ack 2nd credit -> S2 flushes NEXT (fair FIFO!) with exact final pixels.
    h.ack_frame(in_flight_seqs.remove(0));
    let msgs = h.drain_messages();
    let mut s2_flushed_seq = None;
    let mut s2_canvas = Vec::new();
    for msg in msgs {
        match msg {
            SendType::RawBuffer(tiles) => {
                s2_flushed_seq = Some(tiles.header.frame_seq);
                s2_canvas = decode_tiles(tiles, &mut decompressor, &mut client_cache);
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) => {
                assert_eq!(surface.surface, sid2);
            },
            other => panic!("unexpected message on S2 flush: {other:?}"),
        }
    }
    in_flight_seqs.push(s2_flushed_seq.expect("S2 must flush RawBuffer"));
    assert_eq!(
        s2_canvas, px2,
        "coalesced S2 pixels must match final frame bit-for-bit"
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);

    // 6. Unmap (`attach(None)`) on a deferred surface removes it from deferred
    //    queue and immediately forwards `BufferAssignment::Removed`.
    paint_rect(&mut px1, 0, 0, width, height, [0xCC, 0xCC, 0xCC, 0xFF]);
    f1.rewind().unwrap();
    f1.write_all(&px1).unwrap();
    s1.attach(Some(&b1), 0, 0);
    s1.commit();
    h.roundtrip();
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid1));
    assert!(h.drain_messages().is_empty());

    s1.attach(None, 0, 0);
    s1.commit();
    h.roundtrip();
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid1));
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == sid1 && matches!(st.buffer, Some(BufferAssignment::Removed))
    )));

    // 7. Destroying a deferred surface removes it cleanly from deferred queue.
    paint_rect(&mut px2, 0, 0, width, height, [0xDD, 0xDD, 0xDD, 0xFF]);
    f2.rewind().unwrap();
    f2.write_all(&px2).unwrap();
    s2.attach(Some(&b2), 0, 0);
    s2.commit();
    h.roundtrip();
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid2));
    s2.destroy();
    h.roundtrip();
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid2));
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Destroyed,
        }) if surface.surface == sid2
    )));

    // 8. Deferred sync subsurface: parent commits while sync child is deferred,
    //    then acking a credit flushes child AND emits a bufferless parent Commit
    //    so `wprsc` applies the sync child.
    let parent = compositor.create_surface(&h.qh, ());
    let (child, _pc, bc, mut fc, mut pxc) = make_shm_surface("sync_child", &mut h);
    let _sub = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    paint_rect(&mut pxc, 0, 0, width, height, [0x77, 0x88, 0x99, 0xFF]);
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    child.attach(Some(&bc), 0, 0);
    child.commit();
    parent.commit();
    h.roundtrip();
    let pid = h.server_surface_id(&parent);
    let cid = h.server_surface_id(&child);
    assert!(h.state.session_ref().frame_backpressure.is_deferred(cid));
    assert!(h.state.session_ref().sync_tree.is_deferred_ancestor(pid));
    h.drain_messages();

    h.ack_frame(in_flight_seqs.remove(0));
    let msgs = h.drain_messages();
    let mut saw_child_buf = false;
    let mut saw_child_commit = false;
    let mut saw_parent_flush_commit = false;
    for msg in msgs {
        match msg {
            SendType::RawBuffer(tiles) => {
                saw_child_buf = true;
                in_flight_seqs.push(tiles.header.frame_seq);
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) if surface.surface == cid => {
                saw_child_commit = true;
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == pid && st.buffer.is_none() => {
                saw_parent_flush_commit = true;
            },
            _ => {},
        }
    }
    assert!(saw_child_buf && saw_child_commit && saw_parent_flush_commit);
    assert!(!h.state.session_ref().sync_tree.is_deferred_ancestor(pid));

    // 9. Reconnect resets credits and caps initial `sync_surface_tree` across
    //    `MAX_IN_FLIGHT_FRAMES + 2` buffered toplevels.
    h.disconnect_wprsc();
    let mut toplevels = Vec::new();
    for idx in 0..(constants::MAX_IN_FLIGHT_FRAMES + 2) {
        let (surf, pool, buf, mut file, mut px) = make_shm_surface(&format!("tl_{idx}"), &mut h);
        let xdg_surf = wm_base.get_xdg_surface(&surf, &h.qh, ());
        let tl = xdg_surf.get_toplevel(&h.qh, ());
        surf.commit();
        h.roundtrip();
        paint_rect(
            &mut px,
            0,
            0,
            width,
            height,
            [0x10 + idx as u8, 0x20, 0x30, 0xFF],
        );
        file.rewind().unwrap();
        file.write_all(&px).unwrap();
        surf.attach(Some(&buf), 0, 0);
        surf.commit();
        toplevels.push((surf, xdg_surf, tl, pool, buf, file));
    }
    h.roundtrip();

    h.connect_wprsc();
    seed_low_rtt(&mut h);
    let sync_msgs = h.drain_messages();
    let mut sync_seqs: Vec<u64> = sync_msgs
        .iter()
        .filter_map(|m| match m {
            SendType::RawBuffer(tiles) => Some(tiles.header.frame_seq),
            SendType::Object(_) | SendType::VideoFrame(_) => None,
        })
        .collect();
    // All synced toplevels are unfocused while detached; with multiple mapped
    // toplevels, `Background` reserves 1 credit slot for interactive/cursor
    // commits (`bg_cap = MAX_IN_FLIGHT_FRAMES - 1`).
    let bg_cap = constants::MAX_IN_FLIGHT_FRAMES.saturating_sub(1).max(1);
    let expected_deferred = (constants::MAX_IN_FLIGHT_FRAMES + 2) - bg_cap;
    assert_eq!(sync_seqs.len(), bg_cap);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        bg_cap
    );
    assert_eq!(
        h.state.session_ref().frame_backpressure.deferred_len(),
        expected_deferred
    );

    // Acking synced frames flushes the remaining deferred toplevels one by one.
    for _ in 0..expected_deferred {
        h.ack_frame(sync_seqs.remove(0));
        let flushed_rbs: Vec<u64> = h
            .drain_messages()
            .into_iter()
            .filter_map(|m| match m {
                SendType::RawBuffer(tiles) => Some(tiles.header.frame_seq),
                SendType::Object(_) | SendType::VideoFrame(_) => None,
            })
            .collect();
        assert_eq!(flushed_rbs.len(), 1);
        sync_seqs.extend(flushed_rbs);
    }
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wl_surface_frame_pacing_deferred_detached_and_disconnect_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::os::fd::AsFd;

    use wayland_client::protocol::wl_shm;
    use wprs_protocol::constants;

    let mut h = AlphaWireHarness::new(true);
    // Use a short frame interval so timer tests finish in milliseconds.
    h.state.frame_interval = Duration::from_millis(5);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let path = std::env::temp_dir().join(format!(
        "wprs_frame_pace_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&[0x11; 16]).unwrap();
    _ = std::fs::remove_file(&path);
    let pool = shm.create_pool(file.as_fd(), 16, &h.qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &h.qh, ());
    let surface = compositor.create_surface(&h.qh, ());

    let mut in_flight_seqs = Vec::new();
    let commit_frame =
        |h: &mut AlphaWireHarness, file: &mut std::fs::File, fill: u8, cb_tag: u32| {
            file.rewind().unwrap();
            file.write_all(&[fill; 16]).unwrap();
            surface.attach(Some(&buf), 0, 0);
            let _cb = surface.frame(&h.qh, cb_tag);
            surface.commit();
            h.roundtrip();
        };

    // 1. Unthrottled commits consume credits and fire `wl_surface.frame` callbacks.
    for i in 0..constants::MAX_IN_FLIGHT_FRAMES {
        commit_frame(&mut h, &mut file, 0x20 + i as u8, 100 + i as u32);
    }
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            in_flight_seqs.push(tiles.header.frame_seq);
        }
    }
    assert_eq!(in_flight_seqs.len(), constants::MAX_IN_FLIGHT_FRAMES);
    h.pump_timers_until(Duration::from_secs(2), |h| {
        h.client_data.frame_callbacks_done.len() >= constants::MAX_IN_FLIGHT_FRAMES
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![100, 101, 102]);
    h.client_data.frame_callbacks_done.clear();

    // 2. Backpressured commit is deferred and HOLDS its `wl_surface.frame` callback.
    commit_frame(&mut h, &mut file, 0x40, 200);
    assert!(h.drain_messages().is_empty());
    h.pump_timers(Duration::from_millis(25));
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "frame callback must remain held while surface is deferred"
    );

    // 3. Acking a credit flushes the surface and releases its held frame callback.
    h.ack_frame(in_flight_seqs.remove(0));
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            in_flight_seqs.push(tiles.header.frame_seq);
        }
    }
    h.pump_timers_until(Duration::from_secs(2), |h| {
        !h.client_data.frame_callbacks_done.is_empty()
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![200]);
    h.client_data.frame_callbacks_done.clear();

    // 4. Disconnecting while a surface is deferred releases its held callback
    //    so apps never freeze on detach. Refill any extra BDP-scaled credits
    //    opened by `ack_frame(seq0)`'s simulated RTT before testing deferral.
    let mut filler_idx = 0u8;
    while h
        .state
        .session_ref()
        .has_frame_credit_for(crate::server::SurfacePriorityClass::Interactive, false)
    {
        commit_frame(
            &mut h,
            &mut file,
            0x41 + filler_idx,
            250 + u32::from(filler_idx),
        );
        filler_idx += 1;
    }
    h.pump_timers_until(Duration::from_secs(2), |h| {
        h.client_data.frame_callbacks_done.len() >= usize::from(filler_idx)
    });
    h.client_data.frame_callbacks_done.clear();
    commit_frame(&mut h, &mut file, 0x50, 300);
    assert_eq!(h.state.deferred_surface_count(), 1);
    h.pump_timers(Duration::from_millis(20));
    assert!(h.client_data.frame_callbacks_done.is_empty());

    h.disconnect_wprsc();
    h.pump_timers_until(Duration::from_secs(2), |h| {
        !h.client_data.frame_callbacks_done.is_empty()
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![300]);
    h.client_data.frame_callbacks_done.clear();

    // 5. Detached commits fire `wl_surface.frame` normally.
    commit_frame(&mut h, &mut file, 0x60, 400);
    h.pump_timers_until(Duration::from_secs(2), |h| {
        !h.client_data.frame_callbacks_done.is_empty()
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![400]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_detached_commits_store_external_buffer_and_compress_on_connect_wire() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use wayland_client::protocol::wl_shm;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let mut h = AlphaWireHarness::new(false);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let path = std::env::temp_dir().join(format!(
        "wprs_detached_ext_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&[0xAB; 16]).unwrap();
    _ = std::fs::remove_file(&path);
    let pool = shm.create_pool(file.as_fd(), 16, &h.qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &h.qh, ());

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surface, &h.qh, ());
    let _toplevel = xdg_surf.get_toplevel(&h.qh, ());
    surface.commit();
    h.roundtrip();

    // Commit a buffer while detached: no outbound messages, stored buffer is
    // metadata-only `BufferAssignment::New`.
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    assert!(h.drain_messages().is_empty());

    let sid = h.server_surface_id(&surface);
    let (_, _, server_surf) = h.state.object_client_surface_from_id(&sid).ok().unwrap();
    compositor::with_states(&server_surf, |surface_data| {
        let tracked = surface_data
            .data_map
            .get::<crate::server::LockedSurfaceState>()
            .unwrap()
            .0
            .lock()
            .unwrap();
        assert!(matches!(
            &tracked.state.buffer,
            Some(BufferAssignment::New(_))
        ));
    });

    // Connecting compresses the retained `WlBuffer` on demand and emits a
    // `RawBuffer` followed by `SurfaceRequestPayload::Commit` with metadata.
    h.connect_wprsc();
    let msgs = h.drain_messages();
    assert!(
        msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
        "handle_connect must compress retained detached WlBuffer on demand"
    );
    assert!(msgs.iter().any(|m| matches!(
        m,
        SendType::Object(Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        })) if surface.surface == sid && matches!(&st.buffer, Some(BufferAssignment::New(_)))
    )));
}

#[test]
#[cfg(all(unix, not(miri)))]
fn test_wprsd_commit_truncated_shm_worker_sigbus_posts_invalid_fd_without_crash() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use wayland_client::protocol::wl_shm;

    let mut h = AlphaWireHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels: Vec<u8> = (0..byte_len).map(|i| ((i * 19) ^ (i >> 5)) as u8).collect();

    let path = std::env::temp_dir().join(format!(
        "wprs_sigbus_commit_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);

    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buf = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());

    // 0. Enable tile cache so we can verify a Phase-A SIGBUS fails cleanly
    //    before mutating `tile_cache`, allocating a frame credit, or sending
    //    any `RawBuffer`.
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::SetTileCacheConfig(
                wprs_protocol::serialization::TileCacheConfig::DEFAULT,
            ),
        ),
    );

    // 1. Valid initial commit succeeds and populates `synced_buffer` and `tile_cache`.
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    let mut frame_seq = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            frame_seq = Some(tiles.header.frame_seq);
        }
    }
    h.ack_frame(frame_seq.expect("initial valid frame sent"));
    assert!(
        h.state
            .session_ref()
            .surfaces
            .get(&sid)
            .and_then(|s| s.synced_buffer.as_ref())
            .is_some()
    );
    let slots_before_fault = h.state.tile_cache.as_ref().unwrap().occupied_slots();
    assert!(slots_before_fault > 0);

    // 2. Truncate the backing shm file before an incremental commit so worker
    //    threads fault with `SIGBUS` during Phase A.
    file.set_len(4096).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, width as i32, height as i32);
    surface.commit();
    let conn = h.conn.as_ref().expect("connection active");
    let queue = h.queue.as_mut().expect("event queue active");
    let _ = conn.flush();
    let _ = h.display.dispatch_clients(&mut h.state);
    let _ = h.display.flush_clients();
    if let Some(guard) = conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = queue.dispatch_pending(&mut h.client_data);

    // Server stays alive, drops the corrupted shadow, fails cleanly before
    // sending any `RawBuffer` or `Commit` (zero leaked credit, untouched
    // `tile_cache`), and posts `wl_shm::Error::InvalidFd`.
    assert!(
        h.state.encode_in_flight.is_none(),
        "faulted Phase A must never launch Phase B"
    );
    assert!(
        h.state
            .session_ref()
            .surfaces
            .get(&sid)
            .and_then(|s| s.synced_buffer.as_ref())
            .is_none(),
        "faulted commit must not retain a corrupted shadow buffer"
    );
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        0,
        "faulted Phase A must not allocate or leak a frame credit"
    );
    assert_eq!(
        h.state.tile_cache.as_ref().unwrap().occupied_slots(),
        slots_before_fault,
        "faulted Phase A must not mutate or reset tile_cache"
    );
    let err = conn
        .protocol_error()
        .expect("client must receive InvalidFd protocol error");
    assert_eq!(
        err.code,
        smithay::reexports::wayland_server::protocol::wl_shm::Error::InvalidFd as u32
    );
    let msgs = h.drain_messages();
    assert!(
        !msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
        "Phase-A SIGBUS must fail pre-send without emitting a corrupt RawBuffer; got: {msgs:?}"
    );
    assert!(
        !msgs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(
                wprs_protocol::serialization::wayland::SurfaceRequest {
                    payload: wprs_protocol::serialization::wayland::SurfaceRequestPayload::Commit(
                        _
                    ),
                    ..
                }
            ))
        )),
        "Phase-A SIGBUS must fail pre-send without emitting Surface(Commit); got: {msgs:?}"
    );
}

#[test]
#[cfg(all(unix, not(miri)))]
fn test_wprsd_commit_truncated_shm_worker_sigbus_full_frame_fails_pre_send() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use wayland_client::protocol::wl_shm;

    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::SetTileCacheConfig(
                wprs_protocol::serialization::TileCacheConfig::DEFAULT,
            ),
        ),
    );
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels = vec![0x5Au8; byte_len];

    let path = std::env::temp_dir().join(format!(
        "wprs_sigbus_full_commit_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);

    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buf = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());
    h.roundtrip();
    h.drain_messages();

    // Truncate before the very first (full-frame) commit so Phase-A full
    // snapshot hits SIGBUS on WorkerPool threads.
    file.set_len(4096).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    let conn = h.conn.as_ref().expect("connection active");
    let queue = h.queue.as_mut().expect("event queue active");
    let _ = conn.flush();
    let _ = h.display.dispatch_clients(&mut h.state);
    let _ = h.display.flush_clients();
    if let Some(guard) = conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = queue.dispatch_pending(&mut h.client_data);

    assert!(h.state.encode_in_flight.is_none());
    assert!(
        h.state
            .session_ref()
            .surfaces
            .values()
            .all(|s| s.synced_buffer.is_none())
    );
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        0
    );
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    let err = conn
        .protocol_error()
        .expect("client must receive InvalidFd protocol error");
    assert_eq!(
        err.code,
        smithay::reexports::wayland_server::protocol::wl_shm::Error::InvalidFd as u32
    );
    let msgs = h.drain_messages();
    assert!(
        !msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
        "full-frame Phase-A SIGBUS must fail pre-send without emitting RawBuffer"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_tile_cache_aba_resync_disconnect_and_reconnect_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;
    use std::os::fd::AsFd;

    use speshka::filtering;
    use speshka::filtering::ClientTileCache;
    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wayland_client::protocol::wl_shm;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::StreamingCompressedTiles;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    let mut h = AlphaWireHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let width = 512usize;
    let height = 256usize;
    let stride = width * 4;
    let byte_len = height * stride;

    let make_frame = |seed: u8| -> Vec<u8> {
        (0..byte_len)
            .map(|i| {
                if i % 4 == 3 {
                    0xFF
                } else {
                    seed.wrapping_mul(37).wrapping_add(((i * 13) % 251) as u8)
                }
            })
            .collect()
    };
    let frame_a = make_frame(1);
    let frame_b = make_frame(2);

    let path = std::env::temp_dir().join(format!(
        "wprs_tile_cache_srv_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&frame_a).unwrap();
    _ = std::fs::remove_file(&path);
    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buf = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());
    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut client_cache = ClientTileCache::new();
    let mut canvas = vec![0u8; byte_len];

    let mut decode_rb =
        |rb: StreamingCompressedTiles, canvas: &mut [u8], cli: &mut ClientTileCache| {
            let mut wire = Vec::new();
            rb.framed_write(&mut wire).unwrap();
            let mut rx_opt = None;
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                rx_opt = Some(stream);
                Ok(())
            })
            .unwrap();
            let stream = rx_opt.unwrap();
            let header = stream.header.clone();
            let tiles: Vec<CompressedTile> = stream
                .tiles
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            let n_hits = tiles
                .iter()
                .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
                .count();
            let (tx, rx) = crossbeam_channel::unbounded();
            for t in tiles {
                tx.send(Ok(t)).unwrap();
            }
            drop(tx);
            let validated = ValidatedTileStream::new(CompressedTileStream {
                header: header.clone(),
                tiles: rx,
            })
            .unwrap();
            filtering::decompress_and_unfilter_streaming(
                validated,
                &mut decompressor,
                canvas,
                Some(cli),
            )
            .unwrap();
            (header, n_hits)
        };

    let mut commit_frame = |h: &mut AlphaWireHarness, pixels: &[u8]| {
        file.rewind().unwrap();
        file.write_all(pixels).unwrap();
        surface.attach(Some(&buf), 0, 0);
        surface.damage_buffer(0, 0, width as i32, height as i32);
        surface.commit();
        h.roundtrip();
    };

    // 0. Before `Event::SetTileCacheConfig`, `wprsd` starts with the tile
    //    cache disabled (`reset_tile_cache = Some(DISABLED)`) so initial
    //    sync frames never exceed a client's configured budget.
    commit_frame(&mut h, &frame_b);
    let sid = h.server_surface_id(&surface);
    let mut got_pre = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_pre = Some((hdr, hits));
        }
    }
    let (hdr_pre, hits_pre) = got_pre.expect("expected pre-negotiation RawBuffer");
    assert_eq!(hdr_pre.reset_tile_cache, Some(TileCacheConfig::DISABLED));
    assert_eq!(hits_pre, 0);
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    assert_eq!(canvas, frame_b);

    // 1. Client negotiates `DEFAULT` -> Frame A emits `reset_tile_cache = Some(DEFAULT)`.
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    commit_frame(&mut h, &frame_a);
    let mut got_a1 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_a1 = Some((hdr, hits));
        }
    }
    let (hdr_a1, hits_a1) = got_a1.expect("expected RawBuffer for frame A1");
    assert_eq!(hdr_a1.reset_tile_cache, Some(TileCacheConfig::DEFAULT));
    assert_eq!(hits_a1, 0);
    assert_eq!(canvas, frame_a);

    // 2. Frame B -> Frame A: return-to-A hits 100% of cached tiles!
    commit_frame(&mut h, &frame_b);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) = decode_rb(rb, &mut canvas, &mut client_cache);
            assert!(hdr.reset_tile_cache.is_none());
            h.ack_frame(hdr.frame_seq);
        }
    }
    assert_eq!(canvas, frame_b);

    commit_frame(&mut h, &frame_a);
    let mut got_a2 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_a2 = Some((hdr, hits));
        }
    }
    let (hdr_a2, hits_a2) = got_a2.expect("expected RawBuffer for frame A2");
    assert!(hdr_a2.reset_tile_cache.is_none());
    assert_eq!(hits_a2, hdr_a2.tile_rects.len());
    assert_eq!(canvas, frame_a);

    // 3. `BufferResyncRequested` resets server tile cache and sets
    //    `reset_tile_cache = Some(DEFAULT)` on the next emitted full frame
    //    (self-healing, 0 CacheHits).
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::BufferResyncRequested,
        })),
    );
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    commit_frame(&mut h, &frame_b);
    let mut got_resync = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_resync = Some((hdr, hits));
        }
    }
    let (hdr_resync, hits_resync) = got_resync.expect("expected RawBuffer after resync");
    assert_eq!(hdr_resync.reset_tile_cache, Some(TileCacheConfig::DEFAULT));
    assert!(!hdr_resync.incremental);
    assert_eq!(hits_resync, 0);
    assert_eq!(canvas, frame_b);

    // 4. `Event::SetTileCacheConfig(DISABLED)` emits an in-band disable reset
    //    and bypasses tile caching cleanly.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DISABLED)),
    );
    commit_frame(&mut h, &frame_a);
    let mut got_disabled = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_disabled = Some((hdr, hits));
        }
    }
    let (hdr_dis, hits_dis) = got_disabled.expect("expected RawBuffer after disable");
    assert_eq!(hdr_dis.reset_tile_cache, Some(TileCacheConfig::DISABLED));
    assert_eq!(hits_dis, 0);
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    assert_eq!(client_cache.occupied_slots(), 0);
    assert_eq!(canvas, frame_a);

    // 5. Disconnect drops the active `ClientSession` and clears the tile cache;
    //    reconnect starts conservative (`reset_tile_cache = Some(DISABLED)`)
    //    until the new client negotiates `SetTileCacheConfig`.
    h.disconnect_wprsc();
    assert!(h.state.session.is_none());
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    assert_eq!(h.state.tile_cache.as_ref().unwrap().used_bytes(), 0);

    h.connect_wprsc();
    client_cache.clear();
    commit_frame(&mut h, &frame_a);
    let mut got_reconn_sync = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_reconn_sync = Some((hdr, hits));
        }
    }
    let (hdr_reconn_sync, hits_reconn_sync) =
        got_reconn_sync.expect("expected initial sync RawBuffer on reconnect");
    assert_eq!(
        hdr_reconn_sync.reset_tile_cache,
        Some(TileCacheConfig::DISABLED)
    );
    assert_eq!(hits_reconn_sync, 0);
    assert_eq!(canvas, frame_a);

    let conn_id2 = h.conn_id;
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    commit_frame(&mut h, &frame_b);
    let mut got_reconn = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_reconn = Some((hdr, hits));
        }
    }
    let (hdr_reconn, hits_reconn) = got_reconn.expect("expected RawBuffer after reconnect");
    assert_eq!(hdr_reconn.reset_tile_cache, Some(TileCacheConfig::DEFAULT));
    assert_eq!(hits_reconn, 0);
    assert_eq!(canvas, frame_b);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dormant_shadow_compression_lifecycle_unchanged_wake_and_resize() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;
    use std::os::fd::AsFd;

    use speshka::filtering;
    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wayland_client::protocol::wl_shm;
    use wprs_protocol::constants;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::StreamingCompressedTiles;

    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    // 512x512 Xrgb8888 = 1,048,576 B == `MIN_DORMANT_COMPRESS_BYTES`.
    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let byte_len = height * stride;
    assert_eq!(byte_len, filtering::MIN_DORMANT_COMPRESS_BYTES);

    let path = std::env::temp_dir().join(format!(
        "wprs_dormant_shadow_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    let mut frame = vec![0u8; byte_len];
    for y in 0..height {
        for x in 0..width {
            let off = y * stride + x * 4;
            frame[off] = ((x / 32) * 19 + (y / 32) * 7) as u8;
            frame[off + 1] = ((y / 16) * 11) as u8;
            frame[off + 2] = ((x / 64) * 23) as u8;
            frame[off + 3] = 0xFF;
        }
    }
    file.write_all(&frame).unwrap();
    _ = std::fs::remove_file(&path);
    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buf = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surf = compositor.create_surface(&h.qh, ());

    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut client_cache = filtering::ClientTileCache::new();
    let mut canvas = vec![0u8; byte_len];
    let mut decode_rb = |rb: StreamingCompressedTiles,
                         dst: &mut [u8],
                         cache: &mut filtering::ClientTileCache|
     -> RawBufferHeader {
        let mut wire = Vec::new();
        rb.framed_write(&mut wire).unwrap();
        let mut cursor = wire.as_slice();
        let mut rx = None;
        CompressedTileStream::read_from_stream(&mut cursor, |s| {
            rx = Some(s);
            Ok(())
        })
        .unwrap();
        let stream = rx.unwrap();
        let hdr = stream.header.clone();
        let validated = ValidatedTileStream::new(stream).unwrap();
        filtering::decompress_and_unfilter_streaming(
            validated,
            &mut decompressor,
            dst,
            Some(cache),
        )
        .unwrap();
        hdr
    };

    fn synced(h: &AlphaWireHarness, sid: WlSurfaceId) -> &crate::server::SyncedSurfaceBuffer {
        h.state.session_ref().surfaces[&sid]
            .synced_buffer
            .as_ref()
            .unwrap()
    }

    // 1. Initial commit populates raw shadow + quadrant hashes.
    surf.attach(Some(&buf), 0, 0);
    surf.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surf);
    let mut got_initial = false;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let hdr = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            assert!(!hdr.incremental);
            got_initial = true;
        }
    }
    assert!(got_initial);
    assert_eq!(canvas, frame);
    assert!(!synced(&h, sid).shadow.is_compressed());

    // 2. Sweep before timeout is a no-op; sweep at timeout compresses the dormant shadow.
    let t_active = synced(&h, sid).last_active;
    assert_eq!(
        h.state.compress_dormant_shadows(
            t_active + constants::DORMANT_SHADOW_IDLE_TIMEOUT - Duration::from_secs(1)
        ),
        0
    );
    assert!(!synced(&h, sid).shadow.is_compressed());

    assert_eq!(
        h.state
            .compress_dormant_shadows(t_active + constants::DORMANT_SHADOW_IDLE_TIMEOUT),
        1
    );
    let compressed_len = synced(&h, sid)
        .shadow
        .compressed_bytes()
        .expect("expected shadow to be compressed after idle timeout");
    assert!(compressed_len < byte_len / 10);

    // 3. Unchanged repaint on a dormant compressed surface skips both wire bytes and decompression.
    surf.attach(Some(&buf), 0, 0);
    surf.commit();
    h.roundtrip();
    let raw_bufs = h
        .drain_messages()
        .into_iter()
        .filter(|m| matches!(m, SendType::RawBuffer(_)))
        .count();
    assert_eq!(raw_bufs, 0);
    assert!(
        synced(&h, sid).shadow.is_compressed(),
        "unchanged repaint must not decompress a dormant shadow with valid quad hashes"
    );

    // 4. Dirty edit wakes the dormant surface via incremental diff (zero full-frame resync).
    for y in 20..36 {
        for x in 20..36 {
            let off = y * stride + x * 4;
            frame[off] ^= 0x55;
            frame[off + 1] ^= 0xAA;
        }
    }
    file.rewind().unwrap();
    file.write_all(&frame).unwrap();
    surf.attach(Some(&buf), 0, 0);
    surf.commit();
    h.roundtrip();
    let mut woke_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let hdr = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            woke_hdr = Some(hdr);
        }
    }
    let woke_hdr = woke_hdr.expect("expected incremental RawBuffer on wake");
    assert!(woke_hdr.incremental);
    assert_eq!(woke_hdr.tile_rects.len(), 1);
    assert_eq!(canvas, frame);
    assert!(!synced(&h, sid).shadow.is_compressed());

    // 5. Re-compress and resize: full frame replaces compressed shadow cleanly without decompressing.
    let t_woke = synced(&h, sid).last_active;
    assert_eq!(
        h.state
            .compress_dormant_shadows(t_woke + constants::DORMANT_SHADOW_IDLE_TIMEOUT),
        1
    );
    assert!(synced(&h, sid).shadow.is_compressed());

    let new_w = 256usize;
    let new_h = 256usize;
    let new_stride = new_w * 4;
    let new_len = new_h * new_stride;
    let buf_resized = pool.create_buffer(
        0,
        new_w as i32,
        new_h as i32,
        new_stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let mut resized_canvas = vec![0u8; new_len];
    surf.attach(Some(&buf_resized), 0, 0);
    surf.commit();
    h.roundtrip();
    let mut resized_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let hdr = decode_rb(rb, &mut resized_canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            resized_hdr = Some(hdr);
        }
    }
    let resized_hdr = resized_hdr.expect("expected full RawBuffer on resize");
    assert!(!resized_hdr.incremental);
    assert_eq!(resized_canvas, frame[..new_len]);
    assert!(!synced(&h, sid).shadow.is_compressed());
    assert_eq!(synced(&h, sid).shadow.len(), new_len);
}

fn make_async_test_shm_surface(
    tag: &str,
    width: usize,
    height: usize,
    h: &mut AlphaWireHarness,
) -> (
    wl_surface::WlSurface,
    wayland_client::protocol::wl_shm_pool::WlShmPool,
    wayland_client::protocol::wl_buffer::WlBuffer,
    std::fs::File,
    Vec<u8>,
) {
    use std::io::Write;
    use std::os::fd::AsFd;

    use wayland_client::protocol::wl_shm;

    let stride = width * 4;
    let byte_len = height * stride;
    let path = std::env::temp_dir().join(format!(
        "wprs_async_enc_{tag}_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    let pixels = vec![0x20u8; byte_len];
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);
    let shm = h.client_data.shm.clone().unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buf = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());
    (surface, pool, buf, file, pixels)
}

fn install_encode_pause_gate(
    state: &mut WprsServerState,
) -> (
    crossbeam_channel::Receiver<()>,
    crossbeam_channel::Sender<()>,
) {
    let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded(1);
    state.next_encode_hook = Some(Box::new(move || {
        let _ = entered_tx.send(());
        let _ = release_rx.recv();
    }));
    (entered_rx, release_tx)
}

fn decode_wire_raw_buffer(
    rb: wprs_protocol::serialization::framing::StreamingCompressedTiles,
    canvas: &mut [u8],
    stride: usize,
    decompressor: &mut speshka::sharding_compression::ShardingDecompressor,
    client_cache: &mut speshka::filtering::ClientTileCache,
) -> (
    wprs_protocol::serialization::framing::RawBufferHeader,
    usize,
) {
    use speshka::filtering;
    use speshka::filtering::ValidatedTileStream;
    use wprs_protocol::serialization::framing::CompressedTileStream;

    let mut wire = Vec::new();
    rb.framed_write(&mut wire).unwrap();
    let mut cursor = wire.as_slice();
    let mut parsed = None;
    CompressedTileStream::read_from_stream(&mut cursor, |s| {
        parsed = Some(s);
        Ok(())
    })
    .unwrap();
    let stream = parsed.unwrap();
    let hdr = stream.header.clone();
    if let Some(cfg) = hdr.reset_tile_cache {
        client_cache.reset_in_band(cfg).unwrap();
    }
    let mut hits = 0usize;
    let (tx, rx) = crossbeam_channel::unbounded();
    for tile in stream.tiles {
        let tile = tile.unwrap();
        if matches!(
            tile.payload,
            wprs_protocol::serialization::framing::TilePayload::CacheHit(_)
        ) {
            hits += 1;
        }
        tx.send(Ok(tile)).unwrap();
    }
    drop(tx);
    let val = ValidatedTileStream::new(CompressedTileStream {
        header: hdr.clone(),
        tiles: rx,
    })
    .unwrap();
    if !val.copy_rects().is_empty() {
        filtering::apply_copy_rects_in_place(canvas, stride, val.copy_rects());
    }
    filtering::decompress_and_unfilter_streaming(val, decompressor, canvas, Some(client_cache))
        .unwrap();
    (hdr, hits)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_keeps_calloop_responsive_to_input_heartbeat_and_ack() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;
    use std::time::Instant;

    use speshka::filtering;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::wayland::KeyInner;
    use wprs_protocol::serialization::wayland::KeyState;
    use wprs_protocol::serialization::wayland::KeyboardEvent;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;

    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    let (width, height) = (512usize, 512usize);
    let stride = width * 4;
    let (surface, _pool, buf, mut file, mut pixels) =
        make_async_test_shm_surface("resp", width, height, &mut h);
    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(2).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();
    let mut canvas = vec![0u8; pixels.len()];

    // 1. Initial frame completes and leaves credit `seq0` in flight.
    for (i, b) in pixels.iter_mut().enumerate() {
        *b = if i % 4 == 3 { 0xFF } else { (i * 11) as u8 };
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    let mut seq0 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            seq0 = Some(hdr.frame_seq);
        }
    }
    let seq0 = seq0.expect("frame 0 RawBuffer");
    assert_eq!(canvas, pixels);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        1
    );

    // 2. Commit frame 1 with a pause gate on `"wprsd-encode"` so Phase B
    //    stays actively in flight while we exercise the main thread.
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    for y in 0..128 {
        for x in 0..128 {
            let off = y * stride + x * 4;
            pixels[off] = 0xEE;
            pixels[off + 1] = 0x22;
            pixels[off + 2] = 0x77;
            pixels[off + 3] = 0xFF;
        }
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 128, 128);
    surface.commit();
    h.roundtrip_async();
    entered_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("wprsd-encode must enter Phase B");

    assert!(h.state.encode_in_flight.is_some());
    assert!(h.state.compressor.is_none());
    assert!(h.state.tile_cache.is_none());
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        2
    );

    // 3. While Phase B is blocked: Heartbeat, PointerFrame, KeyboardEvent,
    //    FrameAck, dormant sweep, and unsynced-surface check ALL complete
    //    immediately on the main thread without blocking.
    let t_hb = Instant::now();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Heartbeat {
            seq: 77,
            last_rtt_us: None,
        }),
    );
    let hb_elapsed = t_hb.elapsed();
    assert!(
        h.state.encode_in_flight.is_some(),
        "Phase B must still be blocked during Heartbeat dispatch"
    );
    assert!(
        hb_elapsed < Duration::from_secs(1),
        "Heartbeat must not block on Phase B (took {hb_elapsed:?})"
    );
    // High-priority HeartbeatAck preempts queued Normal messages.
    let first_msg = h.rx.try_recv().unwrap();
    assert!(
        matches!(
            first_msg,
            SendType::Object(Request::HeartbeatAck {
                seq: 77,
                uplink_congested: false
            })
        ),
        "expected High-priority HeartbeatAck immediately, got {first_msg:?}"
    );

    let t_input = Instant::now();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (10.0, 20.0).into(),
                kind: PointerEventKind::Enter { serial: 10 },
            },
            PointerEvent {
                surface_id: sid,
                position: (123.0, 45.0).into(),
                kind: PointerEventKind::Motion { time: 0 },
            },
            PointerEvent {
                surface_id: sid,
                position: (123.0, 45.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
                    serial: 11,
                    button: 0x110,
                },
            },
        ])),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 12,
            surface_id: sid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 13,
            raw_code: 30,
            state: KeyState::Pressed,
        }))),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 14,
            raw_code: 30,
            state: KeyState::Released,
        }))),
    );
    h.roundtrip_async();
    let input_elapsed = t_input.elapsed();
    assert!(
        h.state.encode_in_flight.is_some(),
        "Phase B must still be blocked during input dispatch"
    );
    assert!(
        input_elapsed < Duration::from_secs(1),
        "input dispatch must stay responsive while Phase B is blocked (took {input_elapsed:?})"
    );
    assert!(h.client_data.pointer_motions.contains(&(123.0, 45.0)));
    assert!(h.client_data.last_button_serial.is_some());
    assert_eq!(h.client_data.key_events, vec![(30, true), (30, false)]);

    // FrameAck for seq0 frees its credit immediately without blocking.
    h.ack_frame_async(seq0);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        1
    );

    // Dormant sweep skips immediately while compressor is checked out.
    assert_eq!(
        h.state
            .compress_dormant_shadows(Instant::now() + Duration::from_secs(3600)),
        0
    );

    // `sync_surface_if_unsynced` recognizes the in-flight live shadow and
    // does not redundantly re-sync the surface.
    let srv_surface = {
        let oid = h.state.object_map[&sid].clone();
        let cli = h.state.dh.get_client(oid.clone()).unwrap();
        cli.object_from_protocol_id::<smithay::reexports::wayland_server::protocol::wl_surface::WlSurface>(
            &h.state.dh,
            oid.protocol_id(),
        )
        .unwrap()
    };
    h.state.sync_surface_if_unsynced(&srv_surface);
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid));

    // 4. Release Phase-B gate -> EncodeJobDone restores state and streams
    //    bit-exact frame 1 pixels.
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(h.state.encode_in_flight.is_none());
    assert!(h.state.compressor.is_some());
    assert!(h.state.tile_cache.is_some());
    assert!(
        h.state
            .session_ref()
            .surfaces
            .get(&sid)
            .and_then(|s| s.synced_buffer.as_ref())
            .is_some()
    );

    let mut got_frame1 = false;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            assert!(hdr.incremental);
            h.ack_frame(hdr.frame_seq);
            got_frame1 = true;
        }
    }
    assert!(got_frame1);
    assert_eq!(canvas, pixels);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_defers_coalesces_pipelines_3_frames_and_unchanged_skips_worker() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering;
    use wprs_protocol::constants;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;

    let mut h = AlphaWireHarness::new(true);
    // Keep `min_rtt` below one 60 Hz frame so contention delays never
    // BDP-scale `max_in_flight` above `MAX_IN_FLIGHT_FRAMES` mid-test.
    h.state
        .session_mut()
        .link_estimator
        .record_heartbeat_rtt(Duration::from_millis(1), std::time::Instant::now());
    h.state.frame_interval = Duration::ZERO;
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(
            wprs_protocol::serialization::TileCacheConfig::DEFAULT,
        )),
    );

    let (width, height) = (512usize, 512usize);
    let stride = width * 4;
    let (sa, _pa, ba, mut fa, mut pxa) =
        make_async_test_shm_surface("pipe_a", width, height, &mut h);
    let (sb, _pb, bb, mut fb, mut pxb) =
        make_async_test_shm_surface("pipe_b", width, height, &mut h);
    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(2).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();
    let mut canvas_a = vec![0u8; pxa.len()];
    let mut canvas_b = vec![0u8; pxb.len()];

    let paint = |buf: &mut [u8], rx: usize, ry: usize, rw: usize, rh: usize, c: [u8; 4]| {
        for y in ry..(ry + rh) {
            for x in rx..(rx + rw) {
                let off = y * stride + x * 4;
                buf[off..off + 4].copy_from_slice(&c);
            }
        }
    };

    // Initial commit for A (acked so 0 credits in flight).
    paint(&mut pxa, 0, 0, width, height, [0x10, 0x20, 0x30, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    sa.attach(Some(&ba), 0, 0);
    sa.commit();
    h.roundtrip();
    let sid_a = h.server_surface_id(&sa);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas_a, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }
    assert_eq!(canvas_a, pxa);

    // 1. Start A frame 1 paused in Phase B (`in_flight == 1`).
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    paint(&mut pxa, 0, 0, 128, 128, [0x44, 0x55, 0x66, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(0, 0, 128, 128);
    sa.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    // 2. While A1 is in Phase B: commit B1 (cb=101), A2 (cb=102, rect 1),
    //    and A3 (cb=103, rect 2) -> B defers first, A coalesces A2+A3
    //    second; frame callbacks stay held until each surface flushes.
    paint(&mut pxb, 0, 0, width, height, [0x99, 0x22, 0x11, 0xFF]);
    fb.rewind().unwrap();
    fb.write_all(&pxb).unwrap();
    let _cb_b1 = sb.frame(&h.qh, 101);
    sb.attach(Some(&bb), 0, 0);
    sb.commit();

    paint(&mut pxa, 128, 0, 128, 128, [0xAA, 0xBB, 0xCC, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    let _cb_a2 = sa.frame(&h.qh, 102);
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(128, 0, 128, 128);
    sa.commit();

    paint(&mut pxa, 256, 256, 128, 128, [0x12, 0x34, 0x56, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    let _cb_a3 = sa.frame(&h.qh, 103);
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(256, 256, 128, 128);
    sa.commit();
    h.roundtrip_async();

    let sid_b = h.server_surface_id(&sb);
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_b));
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_a));
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 2);
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "deferred frame callbacks must stay held until flush"
    );

    // 3. Release gate with ZERO FrameAcks: all 3 frames (`A1`, coalesced
    //    smaller-damage `A2+3`, and full-frame `B1`) pipeline up to
    //    `MAX_IN_FLIGHT_FRAMES == 3`, with smaller-damage `A2+3` flushing
    //    ahead of full-frame `B1`!
    let _ = release_tx.send(());
    h.drain_pending_encode();
    h.roundtrip_async();

    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);
    assert_eq!(h.client_data.frame_callbacks_done, vec![102, 103, 101]);

    let mut seqs = Vec::new();
    let mut rbs = Vec::new();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            rbs.push(rb);
        }
    }
    assert_eq!(rbs.len(), 3);
    assert_eq!(rbs[0].header.surface, sid_a.0);
    assert!(rbs[0].header.incremental);
    assert_eq!(rbs[1].header.surface, sid_a.0);
    assert!(
        rbs[1].header.incremental,
        "coalesced A2+3 must diff incrementally against A1's returned shadow"
    );
    assert_eq!(rbs[2].header.surface, sid_b.0);
    assert!(!rbs[2].header.incremental);
    for rb in rbs {
        let dst = if rb.header.surface == sid_a.0 {
            &mut canvas_a
        } else {
            &mut canvas_b
        };
        let (hdr, _) = decode_wire_raw_buffer(rb, dst, stride, &mut decomp, &mut cli_cache);
        seqs.push(hdr.frame_seq);
    }
    assert_eq!(canvas_a, pxa);
    assert_eq!(canvas_b, pxb);

    // 4. With all 3 credits full, a 4th commit defers until FrameAck arrives.
    paint(&mut pxb, 0, 0, 128, 128, [0xFE, 0xDC, 0xBA, 0xFF]);
    fb.rewind().unwrap();
    fb.write_all(&pxb).unwrap();
    sb.attach(Some(&bb), 0, 0);
    sb.damage_buffer(0, 0, 128, 128);
    sb.commit();
    h.roundtrip();
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_b));
    assert!(h.drain_messages().is_empty());

    h.ack_frame(seqs.remove(0));
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid_b));
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas_b, stride, &mut decomp, &mut cli_cache);
            seqs.push(hdr.frame_seq);
        }
    }
    assert_eq!(canvas_b, pxb);
    for seq in seqs {
        h.ack_frame(seq);
    }

    // 5. Unchanged incremental commit never dispatches `"wprsd-encode"`.
    h.state.next_encode_hook = Some(Box::new(|| {
        panic!("unchanged frame must never dispatch Phase B to wprsd-encode");
    }));
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(0, 0, width as i32, height as i32);
    sa.commit();
    h.roundtrip();
    assert!(
        h.state.next_encode_hook.is_some(),
        "unchanged frame must leave next_encode_hook untouched"
    );
    assert!(
        h.drain_messages()
            .into_iter()
            .all(|m| !matches!(m, SendType::RawBuffer(_)))
    );
    h.state.next_encode_hook = None;
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_mid_flight_invalidations_config_and_reconnect_lockstep() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );

    let (width, height) = (512usize, 512usize);
    let stride = width * 4;
    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(2).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();

    // (a) `attach(NULL)` mid-Phase-B discards returned shadow so next
    //     same-sized commit transmits a full frame.
    let (sa, _pa, ba, mut fa, mut pxa) =
        make_async_test_shm_surface("inv_a", width, height, &mut h);
    for (i, b) in pxa.iter_mut().enumerate() {
        *b = if i % 4 == 3 { 0xFF } else { (i * 7) as u8 };
    }
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sa.attach(Some(&ba), 0, 0);
    sa.commit();
    h.roundtrip_async();
    let sid_a = h.server_surface_id(&sa);
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    sa.attach(None, 0, 0);
    sa.commit();
    h.roundtrip_async();
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(
        h.state
            .session_ref()
            .surfaces
            .get(&sid_a)
            .and_then(|s| s.synced_buffer.as_ref())
            .is_none(),
        "attach(NULL) mid-Phase-B must discard the returned shadow"
    );
    let mut tmp_canvas = vec![0u8; pxa.len()];
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    // Next commit on A (same size) must send a full frame (`!incremental`).
    sa.attach(Some(&ba), 0, 0);
    sa.commit();
    h.roundtrip();
    let mut saw_full = false;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            assert!(!rb.header.incremental);
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
            saw_full = true;
        }
    }
    assert!(saw_full);
    assert_eq!(tmp_canvas, pxa);

    // (b) `Surface(Destroyed)` mid-Phase-B discards returned shadow cleanly.
    let (sb, _pb, bb, mut fb, mut pxb) =
        make_async_test_shm_surface("inv_b", width, height, &mut h);
    for (i, b) in pxb.iter_mut().enumerate() {
        *b = if i % 4 == 3 { 0xFF } else { (i * 13) as u8 };
    }
    fb.rewind().unwrap();
    fb.write_all(&pxb).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sb.attach(Some(&bb), 0, 0);
    sb.commit();
    h.roundtrip_async();
    let sid_b = h.server_surface_id(&sb);
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    sb.destroy();
    h.roundtrip_async();
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(
        h.state
            .session_ref()
            .surfaces
            .get(&sid_b)
            .and_then(|s| s.synced_buffer.as_ref())
            .is_none()
    );
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    // (c) `BufferResyncRequested` mid-Phase-B discards shadow and arms
    //     `PendingTileCacheOp::ResetForPeer`, self-healing on next frame.
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let (sc, _pc, bc, mut fc, mut pxc) =
        make_async_test_shm_surface("inv_c", width, height, &mut h);
    let xdg_c = wm_base.get_xdg_surface(&sc, &h.qh, ());
    let _tl_c = xdg_c.get_toplevel(&h.qh, ());
    sc.commit();
    h.roundtrip();
    let sid_c = h.server_surface_id(&sc);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(
            wprs_protocol::serialization::xdg_shell::ToplevelEvent::Configure(
                wprs_protocol::serialization::xdg_shell::ToplevelConfigure {
                    surface_id: sid_c,
                    serial: 1,
                    new_size: (None, None).into(),
                    suggested_bounds: None,
                    decoration_mode:
                        wprs_protocol::serialization::xdg_shell::DecorationMode::Client,
                    state: wprs_protocol::serialization::xdg_shell::WindowState::ACTIVATED,
                    capabilities: wprs_protocol::serialization::xdg_shell::WmCapabilities::ALL,
                    session_restored: false,
                },
            ),
        )),
    );
    h.roundtrip();
    h.drain_messages();

    for (i, b) in pxc.iter_mut().enumerate() {
        *b = if i % 4 == 3 {
            0xFF
        } else {
            ((i * 19) ^ (i >> 10) ^ (i >> 17)).wrapping_add(3) as u8
        };
    }
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sc.attach(Some(&bc), 0, 0);
    sc.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid_c,
            payload: SurfaceEventPayload::BufferResyncRequested,
        })),
    );
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(
        h.state
            .session_ref()
            .surfaces
            .get(&sid_c)
            .and_then(|s| s.synced_buffer.as_ref())
            .is_none()
    );
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    sc.attach(Some(&bc), 0, 0);
    sc.commit();
    h.roundtrip();
    let mut resync_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            assert_eq!(hits, 0);
            h.ack_frame(hdr.frame_seq);
            resync_hdr = Some(hdr);
        }
    }
    let resync_hdr = resync_hdr.expect("expected full frame after mid-encode resync");
    assert!(!resync_hdr.incremental);
    assert_eq!(resync_hdr.reset_tile_cache, Some(TileCacheConfig::DEFAULT));
    assert_eq!(tmp_canvas, pxc);

    // (d) `SetTileCacheConfig` mid-Phase-B updates logical config
    //     immediately and applies the latest reconfiguration on completion.
    pxc[0] ^= 0xFF;
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sc.attach(Some(&bc), 0, 0);
    sc.damage_buffer(0, 0, 64, 64);
    sc.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let custom_cfg = TileCacheConfig::new(32 * 1024 * 1024, 4096).unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(custom_cfg)),
    );
    assert_eq!(h.state.current_tile_cache_config(), custom_cfg);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DISABLED)),
    );
    assert_eq!(
        h.state.current_tile_cache_config(),
        TileCacheConfig::DISABLED
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    assert_eq!(
        h.state.current_tile_cache_config(),
        TileCacheConfig::DEFAULT
    );

    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    pxc[4] ^= 0xAA;
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    sc.attach(Some(&bc), 0, 0);
    sc.damage_buffer(0, 0, 64, 64);
    sc.commit();
    h.roundtrip();
    let mut reconf_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
            reconf_hdr = Some(hdr);
        }
    }
    assert_eq!(
        reconf_hdr.unwrap().reset_tile_cache,
        Some(TileCacheConfig::DEFAULT)
    );
    assert_eq!(tmp_canvas, pxc);

    // (e) `Disconnected` -> `Connected` mid-Phase-B: Client 2's initial
    //     sync defers until Client 1's Phase B finishes, then reconfigures
    //     to `DISABLED` and flushes Client 2's full frame cleanly.
    pxc[8] ^= 0x55;
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sc.attach(Some(&bc), 0, 0);
    sc.damage_buffer(0, 0, 64, 64);
    sc.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    // Client 1 disconnects and Client 2 connects BEFORE Phase B returns.
    h.connect_wprsc_async();
    assert_eq!(
        h.state.current_tile_cache_config(),
        TileCacheConfig::DISABLED
    );
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_c));

    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);

    let mut cli2_cache = filtering::ClientTileCache::new();
    let mut cli2_canvas = vec![0u8; pxc.len()];
    let mut reconn_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) =
                decode_wire_raw_buffer(rb, &mut cli2_canvas, stride, &mut decomp, &mut cli2_cache);
            assert_eq!(hits, 0);
            h.ack_frame(hdr.frame_seq);
            reconn_hdr = Some(hdr);
        }
    }
    let reconn_hdr = reconn_hdr.expect("Client 2 must receive full initial sync frame");
    assert!(!reconn_hdr.incremental);
    assert_eq!(reconn_hdr.reset_tile_cache, Some(TileCacheConfig::DISABLED));
    assert_eq!(cli2_canvas, pxc);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_sync_subsurface_atomic_commit_order() {
    use std::io::Seek;
    use std::io::Write;

    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let mut h = AlphaWireHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let (width, height) = (256usize, 256usize);

    // Case 1: Two sync children (`c1`, `c2`) + bufferless `parent`.
    // `c1` pauses in Phase B -> `c2` defers -> `parent` records itself as a
    // deferred sync ancestor -> releasing Phase B flushes `c2` then emits
    // `Commit(parent)` strictly after `[RawBuffer(c2), Commit(c2)]`.
    let parent = compositor.create_surface(&h.qh, ());
    let (c1, _p1, b1, mut f1, mut px1) =
        make_async_test_shm_surface("sub_c1", width, height, &mut h);
    let (c2, _p2, b2, mut f2, mut px2) =
        make_async_test_shm_surface("sub_c2", width, height, &mut h);
    let _sub1 = subcompositor.get_subsurface(&c1, &parent, &h.qh, ());
    let _sub2 = subcompositor.get_subsurface(&c2, &parent, &h.qh, ());

    px1.fill(0x33);
    f1.rewind().unwrap();
    f1.write_all(&px1).unwrap();
    px2.fill(0x66);
    f2.rewind().unwrap();
    f2.write_all(&px2).unwrap();

    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    c1.attach(Some(&b1), 0, 0);
    c1.commit();
    c2.attach(Some(&b2), 0, 0);
    c2.commit();
    parent.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let pid = h.server_surface_id(&parent);
    let c1_id = h.server_surface_id(&c1);
    let c2_id = h.server_surface_id(&c2);
    assert!(h.state.session_ref().frame_backpressure.is_deferred(c2_id));
    assert!(h.state.session_ref().sync_tree.is_deferred_ancestor(pid));

    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(!h.state.session_ref().sync_tree.is_deferred_ancestor(pid));

    let mut tags = Vec::new();
    let mut seqs = Vec::new();
    for msg in h.drain_messages() {
        match msg {
            SendType::RawBuffer(rb) => {
                seqs.push(rb.header.frame_seq);
                tags.push(("rb", WlSurfaceId(rb.header.surface)));
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) => {
                tags.push(("commit", surface.surface));
            },
            _ => {},
        }
    }
    assert_eq!(
        tags.last().copied(),
        Some(("commit", pid)),
        "final parent commit must arrive strictly after both sync children: {tags:?}"
    );
    let pos_c1_rb = tags.iter().position(|&t| t == ("rb", c1_id)).unwrap();
    let pos_c1_commit = tags.iter().position(|&t| t == ("commit", c1_id)).unwrap();
    let pos_c2_rb = tags.iter().position(|&t| t == ("rb", c2_id)).unwrap();
    let pos_c2_commit = tags.iter().position(|&t| t == ("commit", c2_id)).unwrap();
    assert!(pos_c1_rb < pos_c1_commit);
    assert!(pos_c1_commit < pos_c2_rb);
    assert!(pos_c2_rb < pos_c2_commit);
    assert!(pos_c2_commit < tags.len() - 1);
    for seq in seqs {
        h.ack_frame(seq);
    }

    // Case 2: Sync child `c3` paused in Phase B + buffered `parent`
    // committing in the same batch -> `parent` defers behind `c3`, then
    // flushes `[RawBuffer(c3), Commit(c3), RawBuffer(parent), Commit(parent)]`.
    let (pbuf_surf, _pp, bp, mut fp, mut pxp) =
        make_async_test_shm_surface("sub_pbuf", width, height, &mut h);
    let (c3, _p3, b3, mut f3, mut px3) =
        make_async_test_shm_surface("sub_c3", width, height, &mut h);
    let _sub3 = subcompositor.get_subsurface(&c3, &pbuf_surf, &h.qh, ());
    px3.fill(0x77);
    f3.rewind().unwrap();
    f3.write_all(&px3).unwrap();
    pxp.fill(0x88);
    fp.rewind().unwrap();
    fp.write_all(&pxp).unwrap();

    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    c3.attach(Some(&b3), 0, 0);
    c3.commit();
    pbuf_surf.attach(Some(&bp), 0, 0);
    pbuf_surf.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let pbuf_id = h.server_surface_id(&pbuf_surf);
    let c3_id = h.server_surface_id(&c3);
    assert!(
        h.state
            .session_ref()
            .frame_backpressure
            .is_deferred(pbuf_id)
    );

    let _ = release_tx.send(());
    h.drain_pending_encode();

    let tags2: Vec<(&str, WlSurfaceId)> = h
        .drain_messages()
        .into_iter()
        .filter_map(|msg| match msg {
            SendType::RawBuffer(rb) => Some(("rb", WlSurfaceId(rb.header.surface))),
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) => Some(("commit", surface.surface)),
            _ => None,
        })
        .collect();
    assert_eq!(
        tags2,
        vec![
            ("rb", c3_id),
            ("commit", c3_id),
            ("rb", pbuf_id),
            ("commit", pbuf_id),
        ],
        "buffered parent must flush atomically right after sync child"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_idle_refresh_gated_until_frame_ack_and_reanchored_on_ack() {
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::time::Instant;

    use speshka::filtering::tile_cache::LOSSY_MASK_FULL;
    use wayland_client::protocol::wl_shm;
    use wprs_protocol::args::AdaptiveHybridConfig;
    #[cfg(feature = "av1")]
    use wprs_protocol::args::VideoModeConfig;
    use wprs_protocol::serialization::CompressionMode;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::framing::TileRect;
    #[cfg(feature = "av1")]
    use wprs_protocol::serialization::wayland::ContentType;

    #[cfg(feature = "av1")]
    use crate::video::VideoSnapshotStats;
    #[cfg(feature = "av1")]
    use crate::video::tracker::ActiveVideoDecision;
    #[cfg(feature = "av1")]
    use crate::video::tracker::LinkSnapshot;
    #[cfg(feature = "av1")]
    use crate::video::tracker::SpeshkaFrameObservation;

    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetCompressionMode(CompressionMode::hybrid_default())),
    );
    h.state
        .set_adaptive_hybrid_config(AdaptiveHybridConfig {
            enabled: true,
            idle_refresh_delay_ms: 250,
            ..AdaptiveHybridConfig::default()
        })
        .unwrap();
    #[cfg(feature = "av1")]
    let video_cfg = VideoModeConfig {
        enabled: true,
        enter_frames: 1,
        min_fps: 1,
        exit_idle_ms: 250,
        max_bandwidth_bps: 0,
        ..VideoModeConfig::default()
    };
    #[cfg(feature = "av1")]
    h.state.set_video_mode_config(video_cfg.clone()).unwrap();

    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let width = 384usize;
    let height = 256usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels = vec![0x80u8; byte_len];

    let path = std::env::temp_dir().join(format!(
        "wprs_idle_refresh_ack_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);

    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buf = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);

    let mut frame_seq = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            frame_seq = Some(rb.header.frame_seq);
        }
    }
    let seq1 = frame_seq.expect("expected initial RawBuffer");
    assert!(
        h.state
            .session_ref()
            .frame_backpressure
            .has_in_flight_for_surface(sid)
    );

    // 1. `HybridSharp`: mark degraded quads with a fresh tick while `seq1` is
    //    still un-ACKed -> idle refresh must NOT fire or arm a timer.
    let now = Instant::now();
    let stale_ts = now - Duration::from_secs(1);
    let connected_at = h.state.session_ref().connected_at;
    let fresh_tick = crate::server::link_estimator::degraded_epoch_tick(
        now.saturating_duration_since(connected_at),
    );
    {
        let synced = h
            .state
            .session_mut()
            .surfaces
            .get_mut(&sid)
            .and_then(|s| s.synced_buffer.as_mut())
            .expect("synced buffer must exist after encode completes");
        synced.degraded_quads.apply_tile_mask(
            width as u32,
            height as u32,
            TileRect {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
            },
            LOSSY_MASK_FULL,
            fresh_tick,
        );
        synced.last_active = stale_ts;
    }
    h.state.maybe_schedule_or_run_idle_refresh(now);
    assert_eq!(h.state.session_ref().idle_refresh_frames, 0);
    assert!(h.state.encode_in_flight.is_none());
    assert!(h.state.idle_refresh_timer_deadline.is_none());

    // `FrameAck` clears in-flight status; because the quad's per-quadrant epoch
    // is `fresh_tick` (not yet aged by `idle_refresh_delay_ms`), `HybridSharp`
    // arms the timer instead of firing synchronously.
    h.ack_frame(seq1);
    assert!(
        !h.state
            .session_ref()
            .frame_backpressure
            .has_in_flight_for_surface(sid)
    );
    assert_eq!(h.state.session_ref().idle_refresh_frames, 0);
    assert!(h.state.encode_in_flight.is_none());
    assert!(h.state.idle_refresh_timer_deadline.is_some());

    // Once `idle_refresh_delay_ms` elapses past `fresh_tick`, `HybridSharp` fires.
    h.state
        .maybe_schedule_or_run_idle_refresh(now + Duration::from_secs(1));
    assert_eq!(h.state.session_ref().idle_refresh_frames, 1);
    assert!(h.state.encode_in_flight.is_some());
    h.drain_pending_encode();
    let mut seq2 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            seq2 = Some(rb.header.frame_seq);
        }
    }
    let seq2 = seq2.expect("expected HybridSharp idle refresh RawBuffer");
    assert_eq!(h.state.total_degraded_quad_count(), 0);

    // 2. `VideoLossless`: keep `seq2` (a non-video-touching frame) un-ACKed
    //    while putting the tracker into active AV1 mode with an expired
    //    `last_video_frame_at`.
    #[cfg(feature = "av1")]
    {
        let link = LinkSnapshot::default();
        let tracker = &mut h
            .state
            .session_mut()
            .surfaces
            .get_mut(&sid)
            .expect("surface state must exist")
            .video_tracker;
        assert!(tracker.observe_speshka_frame(
            &video_cfg,
            SpeshkaFrameObservation {
                width: width as u32,
                height: height as u32,
                dirty_pixels: (width * height) as u64,
                photo_pixels: (width * height) as u64,
                wire_bytes: 512 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: stale_ts,
            },
            link,
            None,
        ));
        assert!(matches!(
            tracker.evaluate_active_snapshot(
                &video_cfg,
                crate::video::tracker::VideoPolicy::AutoHybrid,
                width as u32,
                height as u32,
                VideoSnapshotStats {
                    dirty_pixels: (width * height) as u64,
                    has_translucent_alpha: false,
                },
                link,
                stale_ts,
                None,
            ),
            ActiveVideoDecision::Encode { .. }
        ));

        // Un-ACKed `seq2` blocks `VideoLossless` even though `stale_ts` is 1 s old.
        h.state.maybe_schedule_or_run_idle_refresh(Instant::now());
        assert_eq!(h.state.video_idle_lossless_refreshes(), 0);
        assert!(h.state.is_surface_in_video_mode(sid));
        assert!(h.state.encode_in_flight.is_none());
        assert!(h.state.idle_refresh_timer_deadline.is_none());

        // `seq2` did not touch any video region (`touches_video_region == false`),
        // so its `FrameAck` does NOT re-anchor `last_video_frame_at`; instead,
        // `VideoLossless` fires immediately once `seq2` drains.
        h.ack_frame_async(seq2);
        assert_eq!(h.state.video_idle_lossless_refreshes(), 1);
        assert!(!h.state.is_surface_in_video_mode(sid));
        assert!(h.state.encode_in_flight.is_some());
        h.drain_pending_encode();
        for msg in h.drain_messages() {
            if let SendType::RawBuffer(rb) = msg {
                h.ack_frame(rb.header.frame_seq);
            }
        }
    }

    #[cfg(not(feature = "av1"))]
    h.ack_frame(seq2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_frame_ack_cache_state_digest_mismatch_triggers_cold_reset() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::TileCacheConfig;

    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );

    let (width, height) = (128usize, 128usize);
    let stride = width * 4;
    let (surf, _pool, buf, mut file, mut pixels) =
        make_async_test_shm_surface("ack_digest_mismatch", width, height, &mut h);
    for (i, px) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = ((i * 7 + 13) & 0xFF) as u8;
        px[1] = ((i * 11 + 29) & 0xFF) as u8;
        px[2] = ((i * 13 + 47) & 0xFF) as u8;
        px[3] = 0xFF;
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();

    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(1).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();
    let mut canvas = vec![0u8; pixels.len()];

    // Frame 1: cold populate -> matching FrameAck digest keeps cache warm.
    surf.attach(Some(&buf), 0, 0);
    surf.damage_buffer(0, 0, width as i32, height as i32);
    surf.commit();
    h.roundtrip();

    let mut hdr1 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            hdr1 = Some(hdr);
        }
    }
    let hdr1 = hdr1.expect("Frame 1 RawBuffer missing");
    assert_eq!(canvas, pixels);
    assert!(hdr1.cache_seq > 0);
    let digest1 = cli_cache.state_digest();
    assert_ne!(digest1, 0);
    assert_eq!(
        h.state.tile_cache.as_ref().unwrap().state_digest(),
        digest1,
        "server and client XOR state_digest must match after Frame 1",
    );

    h.ack_frame_with_digest_async(hdr1.frame_seq, digest1);
    assert!(
        !h.state.tile_cache.as_ref().unwrap().is_reset_pending(),
        "matching FrameAck digest must not trigger cold reset",
    );
    assert!(h.state.tile_cache.as_ref().unwrap().occupied_slots() > 0);

    // Frame 2: modify pixels -> server commits seq 2 -> mismatched FrameAck
    // digest must immediately reset ServerTileCache and mark reset_pending.
    for (i, px) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] ^= ((i * 19 + 5) & 0xFF) as u8;
        px[1] ^= ((i * 23 + 11) & 0xFF) as u8;
        px[2] ^= ((i * 29 + 17) & 0xFF) as u8;
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();
    surf.attach(Some(&buf), 0, 0);
    surf.damage_buffer(0, 0, width as i32, height as i32);
    surf.commit();
    h.roundtrip();

    let mut hdr2 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            hdr2 = Some(hdr);
        }
    }
    let hdr2 = hdr2.expect("Frame 2 RawBuffer missing");
    assert_eq!(canvas, pixels);
    assert_eq!(hdr2.cache_seq, hdr1.cache_seq + 1);
    let digest2 = cli_cache.state_digest();
    assert_eq!(h.state.tile_cache.as_ref().unwrap().state_digest(), digest2);

    h.ack_frame_with_digest_async(hdr2.frame_seq, digest2 ^ 0xDEAD_BEEF);
    {
        let tc = h.state.tile_cache.as_ref().unwrap();
        assert!(
            tc.is_reset_pending(),
            "mismatched FrameAck digest must trigger reset_tile_cache_for_peer",
        );
        assert_eq!(tc.occupied_slots(), 0);
        assert_eq!(tc.state_digest(), 0);
        assert_eq!(tc.committed_seq(), 0);
    }

    // Frame 3: carries in-band `reset_tile_cache: Some(DEFAULT)` and restores lockstep.
    pixels[0] ^= 0xFF;
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();
    surf.attach(Some(&buf), 0, 0);
    surf.damage_buffer(0, 0, width as i32, height as i32);
    surf.commit();
    h.roundtrip();

    let mut hdr3 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            hdr3 = Some(hdr);
        }
    }
    let hdr3 = hdr3.expect("Frame 3 RawBuffer missing");
    assert_eq!(hdr3.reset_tile_cache, Some(TileCacheConfig::DEFAULT));
    assert_eq!(canvas, pixels);
    assert_eq!(
        h.state.tile_cache.as_ref().unwrap().state_digest(),
        cli_cache.state_digest(),
    );
    h.ack_frame_with_digest_async(hdr3.frame_seq, cli_cache.state_digest());
    assert!(!h.state.tile_cache.as_ref().unwrap().is_reset_pending());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_invalid_size_and_bufferless_damage_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering;
    use wayland_client::backend::WaylandError;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    // 1. Bufferless `damage_buffer` + `commit()` after in-place SHM write must
    //    re-encode and deliver the updated pixels without a new `attach()`.
    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    let (width, height) = (32usize, 32usize);
    let stride = width * 4;
    let (surf, _pool, buf, mut file, mut pixels) =
        make_async_test_shm_surface("bufferless_damage", width, height, &mut h);
    for px in pixels.as_chunks_mut::<4>().0 {
        *px = [0x11, 0x11, 0x11, 0xFF];
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();

    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(1).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();
    let mut canvas = vec![0u8; pixels.len()];

    surf.attach(Some(&buf), 0, 0);
    surf.damage_buffer(0, 0, width as i32, height as i32);
    surf.commit();
    h.roundtrip();
    let mut seq1 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            seq1 = Some(hdr.frame_seq);
        }
    }
    let seq1 = seq1.expect("Initial frame must be encoded.");
    assert_eq!(canvas, pixels);
    h.ack_frame(seq1);

    // Mutate SHM buffer in place and commit damage without calling `attach`.
    for px in pixels[0..16].as_chunks_mut::<4>().0 {
        *px = [0xEE, 0xEE, 0xEE, 0xFF];
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();
    surf.damage_buffer(0, 0, 4, 1);
    surf.commit();
    h.roundtrip();
    let mut saw_raw = false;
    let mut saw_commit = false;
    for msg in h.drain_messages() {
        match msg {
            SendType::RawBuffer(rb) => {
                let _ =
                    decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
                saw_raw = true;
            },
            SendType::Object(Request::Surface(sr))
                if matches!(sr.payload, SurfaceRequestPayload::Commit(_)) =>
            {
                saw_commit = true;
            },
            _ => {},
        }
    }
    assert!(saw_raw, "Bufferless damage must emit updated RawBuffer.");
    assert!(saw_commit, "Bufferless damage must emit Surface Commit.");
    assert_eq!(canvas[0..16], pixels[0..16]);

    // 2. Odd-dimension buffer at `buffer_scale = 2` without viewport must post
    //    `wl_surface::Error::InvalidSize` (2) and not forward a commit.
    let mut h_bad = AlphaWireHarness::new(true);
    let (bad_surf, _bad_pool, bad_buf, _bad_file, _bad_px) =
        make_async_test_shm_surface("invalid_size", 3, 2, &mut h_bad);
    let _ = h_bad.drain_messages();
    bad_surf.set_buffer_scale(2);
    bad_surf.attach(Some(&bad_buf), 0, 0);
    bad_surf.damage_buffer(0, 0, 3, 2);
    bad_surf.commit();
    let bad_conn = h_bad.conn.as_ref().unwrap();
    let _ = bad_conn.flush();
    let _ = h_bad.display.dispatch_clients(&mut h_bad.state);
    let _ = h_bad.display.flush_clients();
    if let Some(guard) = bad_conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = h_bad
        .queue
        .as_mut()
        .unwrap()
        .dispatch_pending(&mut h_bad.client_data);
    let err = bad_conn
        .protocol_error()
        .or_else(|| match bad_conn.backend().last_error() {
            Some(WaylandError::Protocol(p)) => Some(p),
            _ => None,
        })
        .expect("Odd buffer at scale=2 must raise a protocol error.");
    assert_eq!(err.code, 2, "Expected wl_surface::Error::InvalidSize (2).");
    assert!(
        !h_bad.drain_messages().into_iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(sr))
                if matches!(sr.payload, SurfaceRequestPayload::Commit(_))
        )),
        "Rejected InvalidSize commit must not be forwarded."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_shell_parent_configure_serial_grab_reposition_and_detach_wire() {
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use wayland_client::Connection;
    use wayland_client::Dispatch;
    use wayland_client::EventQueue;
    use wayland_client::Proxy;
    use wayland_client::QueueHandle;
    use wayland_client::delegate_noop;
    use wayland_client::protocol::wl_buffer;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor;
    use wayland_client::protocol::wl_pointer;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_seat;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm_pool;
    use wayland_client::protocol::wl_surface;
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_positioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Request;
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::DecorationMode;
    use wprs_protocol::serialization::xdg_shell::PopupRequest;
    use wprs_protocol::serialization::xdg_shell::PopupRequestPayload;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
    use wprs_protocol::serialization::xdg_shell::WindowState;
    use wprs_protocol::serialization::xdg_shell::WmCapabilities;

    #[derive(Default)]
    struct XdgSpecClient {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        wm_base: Option<XdgWmBase>,
        seat: Option<wl_seat::WlSeat>,
        pointer: Option<wl_pointer::WlPointer>,
        button_serial: Option<u32>,
        toplevel_configure_serial: Option<u32>,
        wm_capabilities: Vec<Vec<u32>>,
        popup_done_count: usize,
        popup_configure_count: usize,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for XdgSpecClient {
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
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_seat" => {
                        let seat: wl_seat::WlSeat = registry.bind(name, version.min(7), qh, ());
                        state.pointer = Some(seat.get_pointer(qh, ()));
                        state.seat = Some(seat);
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for XdgSpecClient {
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

    impl Dispatch<wl_pointer::WlPointer, ()> for XdgSpecClient {
        fn event(
            state: &mut Self,
            _: &wl_pointer::WlPointer,
            event: wl_pointer::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wl_pointer::Event::Button { serial, .. } = event {
                state.button_serial = Some(serial);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, bool> for XdgSpecClient {
        fn event(
            state: &mut Self,
            proxy: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            is_popup: &bool,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                proxy.ack_configure(serial);
                if *is_popup {
                    state.popup_configure_count += 1;
                } else {
                    state.toplevel_configure_serial = Some(serial);
                }
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for XdgSpecClient {
        fn event(
            state: &mut Self,
            _: &xdg_toplevel::XdgToplevel,
            event: xdg_toplevel::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_toplevel::Event::WmCapabilities { capabilities } = event {
                let mut decoded: Vec<u32> = capabilities
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect();
                decoded.sort_unstable();
                state.wm_capabilities.push(decoded);
            }
        }
    }

    impl Dispatch<xdg_popup::XdgPopup, ()> for XdgSpecClient {
        fn event(
            state: &mut Self,
            _: &xdg_popup::XdgPopup,
            event: xdg_popup::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, xdg_popup::Event::PopupDone) {
                state.popup_done_count += 1;
            }
        }
    }

    delegate_noop!(XdgSpecClient: ignore wl_compositor::WlCompositor);
    delegate_noop!(XdgSpecClient: ignore wl_shm::WlShm);
    delegate_noop!(XdgSpecClient: ignore wl_shm_pool::WlShmPool);
    delegate_noop!(XdgSpecClient: ignore wl_buffer::WlBuffer);
    delegate_noop!(XdgSpecClient: ignore wl_surface::WlSurface);
    delegate_noop!(XdgSpecClient: ignore wl_seat::WlSeat);
    delegate_noop!(XdgSpecClient: ignore XdgWmBase);
    delegate_noop!(XdgSpecClient: ignore xdg_positioner::XdgPositioner);

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        Serializer::new_test_server(),
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );

    let (srv, cli) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(srv, Arc::new(ClientState::new(state.serializer.writer())))
        .unwrap();
    let conn = Connection::from_socket(cli).unwrap();
    let mut eq: EventQueue<XdgSpecClient> = conn.new_event_queue();
    let qh = eq.handle();
    let reg = conn.display().get_registry(&qh, ());
    let mut cd = XdgSpecClient::default();

    let sync = |display: &mut Display<WprsServerState>,
                state: &mut WprsServerState,
                conn: &Connection,
                eq: &mut EventQueue<XdgSpecClient>,
                cd: &mut XdgSpecClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), done.clone());
        for _ in 0..16 {
            let _ = conn.flush();
            let _ = display.dispatch_clients(state);
            let _ = display.flush_clients();
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("roundtrip did not complete");
    };
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let comp = cd.compositor.clone().unwrap();
    let wm = cd.wm_base.clone().unwrap();
    let seat = cd.seat.clone().unwrap();
    let shm = cd.shm.clone().unwrap();

    let parent_surf = comp.create_surface(&qh, ());
    let parent_xdg = wm.get_xdg_surface(&parent_surf, &qh, false);
    let parent_tl = parent_xdg.get_toplevel(&qh, ());
    parent_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let sid_of = |state: &WprsServerState, s: &wl_surface::WlSurface| {
        let pid = s.id().protocol_id();
        state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .unwrap()
    };
    let parent_sid = sid_of(&state, &parent_surf);

    // F7: `wm_capabilities` forwarding + F5: host configure serial 777 tracking.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: parent_sid,
                serial: 777,
                new_size: (None, None).into(),
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::ACTIVATED,
                capabilities: WmCapabilities::WINDOW_MENU | WmCapabilities::MAXIMIZE,
                session_restored: false,
            },
        ))),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.wm_capabilities.last(), Some(&vec![1, 2]));
    let srv_cfg_serial = cd.toplevel_configure_serial.unwrap();

    // Pointer enter + press so popup grab has a valid focused serial (888).
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: parent_sid,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Enter { serial: 800 },
            },
            PointerEvent {
                surface_id: parent_sid,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
                    button: 0x110,
                    serial: 888,
                },
            },
        ])),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let srv_btn_serial = cd.button_serial.unwrap();

    let drain = || {
        let mut out = Vec::new();
        while let Ok(SendType::Object(req)) = rx.try_recv() {
            out.push(req);
        }
        out
    };
    let _ = drain();

    let make_pos = |parent_cfg: Option<u32>| {
        let p = wm.create_positioner(&qh, ());
        p.set_size(100, 60);
        p.set_anchor_rect(10, 10, 2, 2);
        p.set_anchor(xdg_positioner::Anchor::TopLeft);
        p.set_gravity(xdg_positioner::Gravity::BottomRight);
        if let Some(s) = parent_cfg {
            p.set_parent_configure(s);
        }
        p
    };

    // F5: mapped configure serial translates to 777; unmapped translates to None.
    let p_mapped_surf = comp.create_surface(&qh, ());
    let p_mapped_xdg = wm.get_xdg_surface(&p_mapped_surf, &qh, true);
    let p_mapped =
        p_mapped_xdg.get_popup(Some(&parent_xdg), &make_pos(Some(srv_cfg_serial)), &qh, ());
    p_mapped_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let p_mapped_sid = sid_of(&state, &p_mapped_surf);
    let reqs = drain();
    let forwarded = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == p_mapped_sid => st.xdg_popup().ok().copied(),
            _ => None,
        })
        .unwrap();
    assert_eq!(forwarded.positioner.parent_configure, Some(777));

    // F6: reused token + identical positioner emits two Reposition requests without Commit.
    let pos_same = make_pos(Some(999_999));
    p_mapped.reposition(&pos_same, 42);
    p_mapped.reposition(&pos_same, 42);
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let reqs = drain();
    let repositions: Vec<(u32, Option<u32>)> = reqs
        .iter()
        .filter_map(|r| match r {
            Request::Popup(PopupRequest {
                surface,
                payload: PopupRequestPayload::Reposition { positioner, token },
            }) if surface.surface == p_mapped_sid => Some((*token, positioner.parent_configure)),
            _ => None,
        })
        .collect();
    assert_eq!(repositions, vec![(42, None), (42, None)]);
    assert!(!reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            payload: SurfaceRequestPayload::Commit(_),
            ..
        })
    )));

    // F6: grab AFTER initial bufferless commit (before `ack_configure`) emits
    // immediate `PopupRequestPayload::Grab` on the next commit (Smithay queues
    // `requested_grab` until `wl_surface.commit()`).
    p_mapped.grab(&seat, srv_btn_serial);
    p_mapped_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(drain().iter().any(|r| matches!(
        r,
        Request::Popup(PopupRequest {
            surface,
            payload: PopupRequestPayload::Grab { serial: 888 },
        }) if surface.surface == p_mapped_sid
    )));

    // F20: genuine detach sends `popup_done` to grabbed popup and skips fallback configure.
    cd.popup_done_count = 0;
    cd.popup_configure_count = 0;
    state.end_session();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.popup_done_count, 1);
    assert_eq!(cd.popup_configure_count, 0);

    // F6: grab AFTER mapping (attaching SHM buffer) is rejected with `InvalidGrab`
    // and never forwarded as `PopupRequestPayload::Grab`.
    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn_id2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id2,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    state.handle_event(
        conn_id2,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: parent_sid,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Enter { serial: 900 },
            },
            PointerEvent {
                surface_id: parent_sid,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
                    button: 0x110,
                    serial: 901,
                },
            },
        ])),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let srv_btn_serial2 = cd.button_serial.unwrap();
    let tmp_path =
        std::env::temp_dir().join(format!("wprs-xdg-spec-shm-{}.bin", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)
        .unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    file.write_all(&[0u8; 16]).unwrap();
    let pool = shm.create_pool(file.as_fd(), 16, &qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &qh, ());
    let p2_surf = comp.create_surface(&qh, ());
    let p2_xdg = wm.get_xdg_surface(&p2_surf, &qh, true);
    let p2 = p2_xdg.get_popup(Some(&parent_xdg), &make_pos(None), &qh, ());
    p2_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let p2_sid = sid_of(&state, &p2_surf);
    state.handle_event(
        conn_id2,
        RecvType::Object(Event::Popup(
            wprs_protocol::serialization::xdg_shell::PopupEvent::Configure(
                wprs_protocol::serialization::xdg_shell::PopupConfigure {
                    surface_id: p2_sid,
                    serial: 902,
                    position: (0, 0).into(),
                    width: 100,
                    height: 60,
                    kind: wprs_protocol::serialization::xdg_shell::PopupConfigureKind::Initial,
                },
            ),
        )),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    p2_surf.attach(Some(&buf), 0, 0);
    p2_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    while rx2.try_recv().is_ok() {}
    p2.grab(&seat, srv_btn_serial2);
    p2_surf.commit();
    let _ = conn.flush();
    let _ = display.dispatch_clients(&mut state);
    let _ = display.flush_clients();
    if let Some(guard) = conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = eq.dispatch_pending(&mut cd);
    let mut after_reqs = Vec::new();
    while let Ok(SendType::Object(req)) = rx2.try_recv() {
        after_reqs.push(req);
    }
    assert!(!after_reqs.iter().any(|r| matches!(
        r,
        Request::Popup(PopupRequest {
            surface,
            payload: PopupRequestPayload::Grab { .. },
        }) if surface.surface == p2_sid
    )));

    drop((
        p2,
        p2_xdg,
        p2_surf,
        buf,
        pool,
        p_mapped,
        p_mapped_xdg,
        p_mapped_surf,
        parent_tl,
        parent_xdg,
        parent_surf,
        reg,
        conn,
        eq,
        cd,
    ));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_host_protocol_caps_gating_and_decoration_intent_wire() {
    use std::collections::BTreeSet;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    use std::time::Instant;

    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use smithay::wayland::background_effect::Capability as BackgroundEffectCapability;
    use smithay::wayland::background_effect::ExtBackgroundEffectHandler;
    use wayland_client::Connection;
    use wayland_client::Dispatch;
    use wayland_client::EventQueue;
    use wayland_client::Proxy;
    use wayland_client::QueueHandle;
    use wayland_client::WEnum;
    use wayland_client::delegate_noop;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor;
    use wayland_client::protocol::wl_data_device;
    use wayland_client::protocol::wl_data_device_manager;
    use wayland_client::protocol::wl_data_offer;
    use wayland_client::protocol::wl_data_source;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_seat;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1;
    use wayland_protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1;
    use wayland_protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base;
    use wayland_protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1;
    use wayland_protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1;
    use wayland_protocols_misc::server_decoration::client::org_kde_kwin_server_decoration;
    use wayland_protocols_misc::server_decoration::client::org_kde_kwin_server_decoration_manager;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::HostProtocolCaps;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Request;
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::DecorationIntent;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

    use crate::server::RETIRED_GLOBAL_GRACE;
    use crate::server::WprsServerState;
    use crate::server::smithay_handlers::ClientState;

    const GATED_INTERFACES: [&str; 8] = [
        "wp_pointer_warp_v1",
        "ext_background_effect_manager_v1",
        "xdg_system_bell_v1",
        "wp_cursor_shape_manager_v1",
        "xdg_toplevel_drag_manager_v1",
        "zwp_text_input_manager_v3",
        "zwp_text_input_manager_v1",
        "wp_color_manager_v1",
    ];

    #[derive(Default)]
    struct CapsClientData {
        globals: BTreeSet<String>,
        global_names: Vec<(u32, String)>,
        removed: Vec<u32>,
        compositor: Option<wl_compositor::WlCompositor>,
        xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
        xdg_dec_mgr: Option<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>,
        kde_dec_mgr:
            Option<org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager>,
        be_mgr: Option<ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1>,
        drag_mgr: Option<xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1>,
        ddm: Option<wl_data_device_manager::WlDataDeviceManager>,
        seat: Option<wl_seat::WlSeat>,
        deco_modes: Vec<zxdg_toplevel_decoration_v1::Mode>,
        surface_configures: usize,
        kde_modes: Vec<org_kde_kwin_server_decoration::Mode>,
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for CapsClientData {
        fn event(
            _: &mut Self,
            _: &wl_callback::WlCallback,
            _: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            done.store(true, Ordering::Release);
        }
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for CapsClientData {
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
                    state.globals.insert(interface.clone());
                    state.global_names.push((name, interface.clone()));
                    match interface.as_str() {
                        "wl_compositor" => {
                            state.compositor = Some(reg.bind(name, version.min(6), qh, ()));
                        },
                        "xdg_wm_base" => {
                            state.xdg_wm_base = Some(reg.bind(name, version.min(6), qh, ()));
                        },
                        "zxdg_decoration_manager_v1" => {
                            state.xdg_dec_mgr = Some(reg.bind(name, version.min(2), qh, ()));
                        },
                        "org_kde_kwin_server_decoration_manager" => {
                            state.kde_dec_mgr = Some(reg.bind(name, version.min(1), qh, ()));
                        },
                        "ext_background_effect_manager_v1" => {
                            state.be_mgr = Some(reg.bind(name, version.min(1), qh, ()));
                        },
                        "xdg_toplevel_drag_manager_v1" => {
                            state.drag_mgr = Some(reg.bind(name, version.min(1), qh, ()));
                        },
                        "wl_data_device_manager" => {
                            state.ddm = Some(reg.bind(name, version.min(3), qh, ()));
                        },
                        "wl_seat" => {
                            state.seat = Some(reg.bind(name, version.min(9), qh, ()));
                        },
                        _ => {},
                    }
                },
                wl_registry::Event::GlobalRemove { name } => {
                    state.removed.push(name);
                    if let Some((_, iface)) = state.global_names.iter().find(|(n, _)| *n == name) {
                        state.globals.remove(iface);
                    }
                },
                _ => {},
            }
        }
    }

    impl Dispatch<xdg_wm_base::XdgWmBase, ()> for CapsClientData {
        fn event(
            _: &mut Self,
            wm: &xdg_wm_base::XdgWmBase,
            event: xdg_wm_base::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_wm_base::Event::Ping { serial } = event {
                wm.pong(serial);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for CapsClientData {
        fn event(
            state: &mut Self,
            xdg: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                state.surface_configures += 1;
                xdg.ack_configure(serial);
            }
        }
    }

    impl Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, ()> for CapsClientData {
        fn event(
            state: &mut Self,
            _: &zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1,
            event: zxdg_toplevel_decoration_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let zxdg_toplevel_decoration_v1::Event::Configure {
                mode: WEnum::Value(mode),
            } = event
            {
                state.deco_modes.push(mode);
            }
        }
    }

    impl Dispatch<org_kde_kwin_server_decoration::OrgKdeKwinServerDecoration, ()> for CapsClientData {
        fn event(
            state: &mut Self,
            _: &org_kde_kwin_server_decoration::OrgKdeKwinServerDecoration,
            event: org_kde_kwin_server_decoration::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let org_kde_kwin_server_decoration::Event::Mode {
                mode: WEnum::Value(mode),
            } = event
            {
                state.kde_modes.push(mode);
            }
        }
    }

    delegate_noop!(CapsClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(CapsClientData: ignore ClientWlSurface);
    delegate_noop!(CapsClientData: ignore xdg_toplevel::XdgToplevel);
    delegate_noop!(CapsClientData: ignore zxdg_decoration_manager_v1::ZxdgDecorationManagerV1);
    delegate_noop!(CapsClientData: ignore org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager);
    delegate_noop!(CapsClientData: ignore ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1);
    delegate_noop!(CapsClientData: ignore xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1);
    delegate_noop!(CapsClientData: ignore xdg_toplevel_drag_v1::XdgToplevelDragV1);
    delegate_noop!(CapsClientData: ignore wl_data_device_manager::WlDataDeviceManager);
    delegate_noop!(CapsClientData: ignore wl_data_device::WlDataDevice);
    delegate_noop!(CapsClientData: ignore wl_data_offer::WlDataOffer);
    delegate_noop!(CapsClientData: ignore wl_data_source::WlDataSource);
    delegate_noop!(CapsClientData: ignore wl_seat::WlSeat);

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        Serializer::new_test_server(),
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    assert!(!state.host_protocol_caps_received());
    assert_eq!(state.host_protocol_caps(), HostProtocolCaps::ALL);

    let sync = |display: &mut Display<WprsServerState>,
                state: &mut WprsServerState,
                conn: &Connection,
                eq: &mut EventQueue<CapsClientData>,
                cd: &mut CapsClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        while !done.load(Ordering::Acquire) {
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
        }
    };
    let probe_globals =
        |display: &mut Display<WprsServerState>, state: &mut WprsServerState| -> BTreeSet<String> {
            let (srv, cli) = UnixStream::pair().unwrap();
            display
                .handle()
                .insert_client(srv, Arc::new(ClientState::new(state.serializer.writer())))
                .unwrap();
            let conn = Connection::from_socket(cli).unwrap();
            let mut eq: EventQueue<CapsClientData> = conn.new_event_queue();
            let mut cd = CapsClientData::default();
            let _reg = conn.display().get_registry(&eq.handle(), ());
            sync(display, state, &conn, &mut eq, &mut cd);
            cd.globals
        };

    let (srv, cli) = UnixStream::pair().unwrap();
    let server_client = display
        .handle()
        .insert_client(srv, Arc::new(ClientState::new(state.serializer.writer())))
        .unwrap();
    let conn = Connection::from_socket(cli).unwrap();
    let mut eq: EventQueue<CapsClientData> = conn.new_event_queue();
    let qh = eq.handle();
    let mut cd = CapsClientData::default();
    let reg = conn.display().get_registry(&qh, ());
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    for iface in GATED_INTERFACES {
        assert!(cd.globals.contains(iface), "Expected {iface} initially.");
    }
    assert_eq!(state.capabilities(), BackgroundEffectCapability::Blur);

    // 1. Clearing all host protocol caps retires all 8 gated globals through the
    //    5s grace queue, hides them from new clients, drops blur capability for
    //    in-flight binds, and rejects `xdg_toplevel_drag`.
    let before_retire = Instant::now();
    state.handle_event(
        conn_id,
        RecvType::Object(Event::HostProtocolCaps(HostProtocolCaps::EMPTY)),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    assert!(state.host_protocol_caps_received());
    assert_eq!(state.host_protocol_caps(), HostProtocolCaps::EMPTY);
    assert_eq!(state.capabilities(), BackgroundEffectCapability::empty());
    assert_eq!(state.retired_globals.len(), 8);
    assert_eq!(state.flush_expired_retired_globals(before_retire), 0);

    let fresh_empty = probe_globals(&mut display, &mut state);
    for iface in GATED_INTERFACES {
        assert!(
            !fresh_empty.contains(iface),
            "Hidden global {iface} leaked to fresh client.",
        );
    }

    // Existing client's pre-bound `xdg_toplevel_drag_manager_v1` degrades cleanly.
    let src = cd.ddm.as_ref().unwrap().create_data_source(&qh, ());
    let drag = cd
        .drag_mgr
        .as_ref()
        .unwrap()
        .get_xdg_toplevel_drag(&src, &qh, ());
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let srv_src = server_client
        .object_from_protocol_id::<smithay::reexports::wayland_server::protocol::wl_data_source::WlDataSource>(
            &display.handle(),
            src.id().protocol_id(),
        )
        .unwrap();
    assert!(state.on_xdg_toplevel_drag_started(&srv_src, 7).is_none());

    assert_eq!(
        state.flush_expired_retired_globals(
            before_retire + RETIRED_GLOBAL_GRACE + Duration::from_secs(1)
        ),
        8
    );

    // 2. Re-enabling caps re-advertises all 8 globals and restores blur capability.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::HostProtocolCaps(HostProtocolCaps::ALL)),
    );
    assert_eq!(state.capabilities(), BackgroundEffectCapability::Blur);
    let fresh_all = probe_globals(&mut display, &mut state);
    for iface in GATED_INTERFACES {
        assert!(
            fresh_all.contains(iface),
            "Expected {iface} to be re-advertised.",
        );
    }

    // 3. On a CSD-only host (missing `XDG_DECORATION`), post-commit `new_decoration`,
    //    `set_mode(ServerSide)`, and `unset_mode()` emit no `SetDecorationIntent`
    //    or synthetic `Commit` and immediately answer `ClientSide`, and KDE SSD
    //    `request_mode(Server)` clamps to `Client`.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::HostProtocolCaps(HostProtocolCaps::EMPTY)),
    );
    let compositor = cd.compositor.clone().unwrap();
    let wm = cd.xdg_wm_base.clone().unwrap();
    let dec_mgr = cd.xdg_dec_mgr.clone().unwrap();
    let kde_mgr = cd.kde_dec_mgr.clone().unwrap();

    let surf = compositor.create_surface(&qh, ());
    let xdg = wm.get_xdg_surface(&surf, &qh, ());
    let tl = xdg.get_toplevel(&qh, ());
    surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let sid = *state
        .object_map
        .iter()
        .find_map(|(sid, oid)| (oid.protocol_id() == surf.id().protocol_id()).then_some(sid))
        .unwrap();
    let mut initial_reqs = Vec::new();
    while let Ok(SendType::Object(req)) = rx.try_recv() {
        initial_reqs.push(req);
    }
    assert!(initial_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == sid
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(t))
                    if t.decoration_intent == DecorationIntent::NoDecorationObject
            )
    )));

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: sid,
                serial: 1,
                new_size: (None, None).into(),
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::EMPTY,
                capabilities: WmCapabilities::EMPTY,
                session_restored: false,
            },
        ))),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    while rx.try_recv().is_ok() {}
    cd.deco_modes.clear();
    cd.surface_configures = 0;

    let dec = dec_mgr.get_toplevel_decoration(&tl, &qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    dec.unset_mode();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(
        cd.deco_modes,
        vec![zxdg_toplevel_decoration_v1::Mode::ClientSide]
    );
    assert_eq!(cd.surface_configures, 3);
    dec.destroy();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let mut csd_reqs = Vec::new();
    while let Ok(SendType::Object(req)) = rx.try_recv() {
        csd_reqs.push(req);
    }
    assert!(
        !csd_reqs.iter().any(|r| matches!(
            r,
            Request::Toplevel(ToplevelRequest {
                payload: ToplevelRequestPayload::SetDecorationIntent(_),
                ..
            }) | Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(_),
                ..
            })
        )),
        "CSD-only host must not receive SetDecorationIntent or synthetic Commit: {csd_reqs:?}",
    );

    let kde_surf = compositor.create_surface(&qh, ());
    let kde_xdg = wm.get_xdg_surface(&kde_surf, &qh, ());
    let kde_tl = kde_xdg.get_toplevel(&qh, ());
    let kde_dec = kde_mgr.create(&kde_surf, &qh, ());
    kde_dec.request_mode(org_kde_kwin_server_decoration::Mode::Server);
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(
        cd.kde_modes.last().copied(),
        Some(org_kde_kwin_server_decoration::Mode::Client),
        "KDE SSD request must clamp to Client when host lacks xdg_decoration.",
    );

    drop((kde_dec, kde_tl, kde_xdg, kde_surf, tl, xdg, surf, drag, src));
    drop((reg, conn, eq, cd));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_initial_fractional_scale_unmapped_outputs_and_parent_inheritance_wire() {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use smithay::output::Output;
    use smithay::output::PhysicalProperties;
    use smithay::output::Scale;
    use smithay::output::Subpixel;
    use smithay::reexports::calloop::EventLoop;
    use wayland_client::Connection;
    use wayland_client::Dispatch;
    use wayland_client::EventQueue;
    use wayland_client::Proxy;
    use wayland_client::QueueHandle;
    use wayland_client::delegate_noop;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor::WlCompositor;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
    use wayland_client::protocol::wl_subsurface::WlSubsurface;
    use wayland_client::protocol::wl_surface;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1;
    use wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1;
    use wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1;
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_popup::XdgPopup;
    use wayland_protocols::xdg::shell::client::xdg_positioner::XdgPositioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_surface::XdgSurface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    #[derive(Default)]
    struct ScaleClient {
        compositor: Option<WlCompositor>,
        subcompositor: Option<WlSubcompositor>,
        xdg_wm_base: Option<XdgWmBase>,
        fs_mgr: Option<WpFractionalScaleManagerV1>,
        scales_by_tag: HashMap<&'static str, Vec<u32>>,
        preferred_buf_scales_by_tag: HashMap<&'static str, Vec<i32>>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for ScaleClient {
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
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(reg.bind(name, version.min(6), qh, ()));
                    },
                    "wl_subcompositor" => {
                        state.subcompositor = Some(reg.bind(name, 1, qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(reg.bind(name, version.min(5), qh, ()));
                    },
                    "wp_fractional_scale_manager_v1" => {
                        state.fs_mgr = Some(reg.bind(name, 1, qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }
    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for ScaleClient {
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
    impl Dispatch<ClientWlSurface, &'static str> for ScaleClient {
        fn event(
            state: &mut Self,
            _: &ClientWlSurface,
            event: wl_surface::Event,
            tag: &&'static str,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wl_surface::Event::PreferredBufferScale { factor } = event {
                state
                    .preferred_buf_scales_by_tag
                    .entry(*tag)
                    .or_default()
                    .push(factor);
            }
        }
    }
    impl Dispatch<WpFractionalScaleV1, &'static str> for ScaleClient {
        fn event(
            state: &mut Self,
            _: &WpFractionalScaleV1,
            event: wp_fractional_scale_v1::Event,
            tag: &&'static str,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
                state.scales_by_tag.entry(*tag).or_default().push(scale);
            }
        }
    }
    impl Dispatch<XdgWmBase, ()> for ScaleClient {
        fn event(
            _: &mut Self,
            wm: &XdgWmBase,
            event: xdg_wm_base::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_wm_base::Event::Ping { serial } = event {
                wm.pong(serial);
            }
        }
    }
    impl Dispatch<XdgSurface, ()> for ScaleClient {
        fn event(
            _: &mut Self,
            surf: &XdgSurface,
            event: xdg_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                surf.ack_configure(serial);
            }
        }
    }
    impl Dispatch<XdgToplevel, ()> for ScaleClient {
        fn event(
            _: &mut Self,
            _: &XdgToplevel,
            _: xdg_toplevel::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }
    impl Dispatch<XdgPopup, ()> for ScaleClient {
        fn event(
            _: &mut Self,
            _: &XdgPopup,
            _: xdg_popup::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }
    delegate_noop!(ScaleClient: ignore WlCompositor);
    delegate_noop!(ScaleClient: ignore WlSubcompositor);
    delegate_noop!(ScaleClient: ignore WlSubsurface);
    delegate_noop!(ScaleClient: ignore WpFractionalScaleManagerV1);
    delegate_noop!(ScaleClient: ignore XdgPositioner);

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        Serializer::new_test_server(),
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );

    // Register a 2.0x output on wprsd.
    let output = Output::new(
        "DP-1".to_string(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: Subpixel::Unknown,
            make: "Test".to_string(),
            model: "Test".to_string(),
            serial_number: String::new(),
        },
    );
    output.change_current_state(None, None, Some(Scale::Fractional(2.0)), None);
    let global_id = output.create_global::<WprsServerState>(&display.handle());
    state.outputs.insert(1, (output, global_id));

    let (srv, cli) = UnixStream::pair().unwrap();
    let _server_client = display
        .handle()
        .insert_client(srv, Arc::new(ClientState::new(state.serializer.writer())))
        .unwrap();
    let conn = Connection::from_socket(cli).unwrap();
    let mut eq: EventQueue<ScaleClient> = conn.new_event_queue();
    let qh = eq.handle();
    let mut cd = ScaleClient::default();
    let reg = conn.display().get_registry(&qh, ());

    let sync = |display: &mut Display<WprsServerState>,
                state: &mut WprsServerState,
                conn: &Connection,
                eq: &mut EventQueue<ScaleClient>,
                cd: &mut ScaleClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        while !done.load(Ordering::Acquire) {
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
        }
    };
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let compositor = cd.compositor.clone().unwrap();
    let subcompositor = cd.subcompositor.clone().unwrap();
    let wm = cd.xdg_wm_base.clone().unwrap();
    let fs_mgr = cd.fs_mgr.clone().unwrap();

    // 1. Brand-new unmapped toplevel gets best output scale (240 = 2.0x) and
    //    wl_compositor v6 preferred_buffer_scale(2) instead of 120.
    let parent_surf = compositor.create_surface(&qh, "parent");
    let parent_fs = fs_mgr.get_fractional_scale(&parent_surf, &qh, "parent");
    let parent_xdg = wm.get_xdg_surface(&parent_surf, &qh, ());
    let parent_tl = parent_xdg.get_toplevel(&qh, ());
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.scales_by_tag.get("parent"), Some(&vec![240]));
    assert_eq!(cd.preferred_buf_scales_by_tag.get("parent"), Some(&vec![2]));

    // Commit parent so it has a surface_id, then assign host fractional scale 180 (1.5x).
    parent_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let parent_sid = state
        .object_map
        .iter()
        .find_map(|(&sid, oid)| {
            (oid.protocol_id() == parent_surf.id().protocol_id()).then_some(sid)
        })
        .unwrap();
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: parent_sid,
            payload: SurfaceEventPayload::PreferredFractionalScale(180),
        })),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.scales_by_tag.get("parent"), Some(&vec![240, 180]));

    // 2. Uncommitted child subsurface inherits parent's 180 (1.5x) immediately
    //    before its first commit.
    let child_surf = compositor.create_surface(&qh, "child");
    let child_sub = subcompositor.get_subsurface(&child_surf, &parent_surf, &qh, ());
    let child_fs = fs_mgr.get_fractional_scale(&child_surf, &qh, "child");
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.scales_by_tag.get("child"), Some(&vec![180]));

    // 3. Uncommitted xdg_popup inherits parent's 180 (1.5x) immediately before
    //    its first commit.
    let popup_surf = compositor.create_surface(&qh, "popup");
    let popup_xdg = wm.get_xdg_surface(&popup_surf, &qh, ());
    let pos = wm.create_positioner(&qh, ());
    pos.set_size(100, 80);
    pos.set_anchor_rect(0, 0, 10, 10);
    let popup = popup_xdg.get_popup(Some(&parent_xdg), &pos, &qh, ());
    let popup_fs = fs_mgr.get_fractional_scale(&popup_surf, &qh, "popup");
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.scales_by_tag.get("popup"), Some(&vec![180]));

    // 4. Unrelated brand-new unmapped surface inherits the session's last host
    //    fractional scale (180) instead of falling back to 120.
    let other_surf = compositor.create_surface(&qh, "other");
    let other_fs = fs_mgr.get_fractional_scale(&other_surf, &qh, "other");
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert_eq!(cd.scales_by_tag.get("other"), Some(&vec![180]));

    drop((
        other_fs,
        other_surf,
        popup_fs,
        popup,
        pos,
        popup_xdg,
        popup_surf,
        child_fs,
        child_sub,
        child_surf,
        parent_fs,
        parent_tl,
        parent_xdg,
        parent_surf,
    ));
    drop((reg, conn, eq, cd));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_paused_propagates_to_subsurfaces_and_idle_frame_wake_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::os::fd::AsFd;

    use wayland_client::protocol::wl_shm;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let mut h = AlphaWireHarness::new(true);
    h.state.frame_interval = Duration::from_millis(300);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let path = std::env::temp_dir().join(format!(
        "wprs_pause_subsurface_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&[0x33; 16]).unwrap();
    _ = std::fs::remove_file(&path);
    let pool = shm.create_pool(file.as_fd(), 16, &h.qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &h.qh, ());

    // Create bufferless container parent + desync child subsurface.
    let parent = compositor.create_surface(&h.qh, ());
    let child = compositor.create_surface(&h.qh, ());
    let child_sub = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    child_sub.set_desync();

    // 1. Idle-to-active commit on `child` wakes `wl_surface.frame` immediately
    //    (without waiting for the 300 ms frame_interval timer).
    child.attach(Some(&buf), 0, 0);
    let _cb_idle = child.frame(&h.qh, 10);
    child.commit();
    parent.commit();
    h.roundtrip();
    assert_eq!(
        h.client_data.frame_callbacks_done,
        vec![10],
        "Idle-to-active commit must wake wl_surface.frame immediately.",
    );
    h.client_data.frame_callbacks_done.clear();

    // Back-to-back commit within `frame_interval` (300 ms) must stay paced rather
    // than firing immediately before timers advance.
    let parent_sid = h.server_surface_id(&parent);
    let child_sid = h.server_surface_id(&child);
    let mut ack_seqs = Vec::new();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            ack_seqs.push(tiles.header.frame_seq);
        }
    }
    for seq in ack_seqs {
        h.ack_frame(seq);
    }

    // Re-anchor the virtual vblank grid right before the paced commit so
    // the next phase-locked wake is a full interval away.
    h.state.presentation_pacer =
        crate::server::presentation::PresentationPacer::new(std::time::Instant::now());
    file.rewind().unwrap();
    file.write_all(&[0x44; 16]).unwrap();
    child.attach(Some(&buf), 0, 0);
    child.damage_buffer(0, 0, 2, 2);
    let _cb_paced = child.frame(&h.qh, 11);
    child.commit();
    h.roundtrip();
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "Back-to-back commit within frame_interval must stay paced, not fire immediately.",
    );
    h.pump_timers_until(Duration::from_secs(5), |h| {
        h.client_data.frame_callbacks_done == vec![11]
    });
    h.client_data.frame_callbacks_done.clear();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            h.ack_frame(tiles.header.frame_seq);
        }
    }

    // 2. Paused(true) on parent propagates to child subsurface and bufferless
    //    container parent: commits are deferred and frame callbacks are held.
    h.state.frame_interval = Duration::from_millis(50);
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: parent_sid,
            payload: SurfaceEventPayload::Paused(true),
        })),
    );
    assert!(h.state.is_surface_id_or_ancestor_paused(parent_sid));
    assert!(h.state.is_surface_id_or_ancestor_paused(child_sid));

    file.rewind().unwrap();
    file.write_all(&[0x55; 16]).unwrap();
    child.attach(Some(&buf), 0, 0);
    child.damage_buffer(0, 0, 2, 2);
    let _cb_child_paused = child.frame(&h.qh, 20);
    child.commit();
    let _cb_parent_paused = parent.frame(&h.qh, 21);
    parent.commit();
    h.roundtrip();
    assert!(
        h.drain_messages().is_empty(),
        "Paused parent must suppress child subsurface and bufferless parent commits.",
    );
    h.pump_timers(Duration::from_millis(80));
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "Paused parent must hold both child and container parent frame callbacks.",
    );

    // 3. Paused(false) on parent resumes and flushes child + releases held frame
    //    callbacks for both child and parent.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: parent_sid,
            payload: SurfaceEventPayload::Paused(false),
        })),
    );
    h.roundtrip();
    let resumed_msgs = h.drain_messages();
    assert!(
        resumed_msgs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) if surface.surface == child_sid
        )),
        "Paused(false) on parent must flush deferred child subsurface commit: {resumed_msgs:?}",
    );
    h.pump_timers_until(Duration::from_secs(5), |h| {
        h.client_data.frame_callbacks_done.contains(&20)
            && h.client_data.frame_callbacks_done.contains(&21)
    });

    // 4. Regression: committing an idle-wake frame while an earlier paced
    //    callback for the same surface is already overdue must not
    //    self-deadlock by re-entering `compositor::with_states` via
    //    `flush_due_frame_callbacks` -> `is_surface_or_ancestor_paused`.
    h.client_data.frame_callbacks_done.clear();
    for msg in resumed_msgs.into_iter().chain(h.drain_messages()) {
        if let SendType::RawBuffer(tiles) = msg {
            h.ack_frame(tiles.header.frame_seq);
        }
    }
    h.state.frame_interval = Duration::from_millis(5);
    file.rewind().unwrap();
    file.write_all(&[0x66; 16]).unwrap();
    child.attach(Some(&buf), 0, 0);
    child.damage_buffer(0, 0, 2, 2);
    let _cb_seed = child.frame(&h.qh, 30);
    child.commit();
    h.roundtrip();
    h.pump_timers_until(Duration::from_secs(5), |h| {
        h.client_data.frame_callbacks_done == vec![30]
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![30]);
    h.client_data.frame_callbacks_done.clear();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            h.ack_frame(tiles.header.frame_seq);
        }
    }
    // Widen `frame_interval` and re-anchor the virtual vblank grid right before
    // callback 31 so it cannot hit idle-wake or expire inside `h.roundtrip()`
    // even under slow ASan/UBSan scheduling.
    h.state.frame_interval = Duration::from_millis(300);
    h.state.presentation_pacer =
        crate::server::presentation::PresentationPacer::new(std::time::Instant::now());
    file.rewind().unwrap();
    file.write_all(&[0x77; 16]).unwrap();
    child.attach(Some(&buf), 0, 0);
    child.damage_buffer(0, 0, 2, 2);
    let _cb_queued = child.frame(&h.qh, 31);
    child.commit();
    h.roundtrip();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(tiles) = msg {
            h.ack_frame(tiles.header.frame_seq);
        }
    }
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        0
    );
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "Second commit inside frame_interval must stay queued before sleeping.",
    );
    // Sleep past two full intervals so both callback 31's deadline and
    // `last_frame_callback_at + frame_interval` have elapsed without pumping
    // the event loop, forcing callback 32 onto the immediate-wake path while
    // callback 31 for the same surface is still queued and overdue.
    std::thread::sleep(Duration::from_millis(650));
    file.rewind().unwrap();
    file.write_all(&[0x88; 16]).unwrap();
    child.attach(Some(&buf), 0, 0);
    child.damage_buffer(0, 0, 2, 2);
    let _cb_overdue_wake = child.frame(&h.qh, 32);
    child.commit();
    h.roundtrip();
    h.pump_timers_until(Duration::from_secs(5), |h| {
        h.client_data.frame_callbacks_done == vec![31, 32]
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![31, 32]);

    drop((child_sub, child, parent, buf, pool));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_detach_suspends_mapped_toplevel_subsurface_destroy_and_popup_focus_transfer_wire() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_buffer::WlBuffer;
    use wayland_client::protocol::wl_data_device;
    use wayland_client::protocol::wl_data_device_manager;
    use wayland_client::protocol::wl_data_offer;
    use wayland_client::protocol::wl_data_source;
    use wayland_client::protocol::wl_keyboard;
    use wayland_client::protocol::wl_seat;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
    use wayland_client::protocol::wl_subsurface::WlSubsurface;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_positioner::XdgPositioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::KeyInner;
    use wprs_protocol::serialization::wayland::KeyState;
    use wprs_protocol::serialization::wayland::KeyboardEvent;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::SelectionMessage;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;

    #[derive(Default)]
    struct LifecycleClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        subcompositor: Option<WlSubcompositor>,
        shm: Option<wl_shm::WlShm>,
        xdg_wm_base: Option<XdgWmBase>,
        seat: Option<wl_seat::WlSeat>,
        ddm: Option<wl_data_device_manager::WlDataDeviceManager>,
        toplevel_states: Vec<Vec<xdg_toplevel::State>>,
        source_cancelled: bool,
        kbd_entered_surfaces: Vec<u32>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for LifecycleClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_subcompositor" => {
                        state.subcompositor = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind(name, version.min(8), qh, ()));
                    },
                    "wl_data_device_manager" => {
                        state.ddm = Some(registry.bind(name, version.min(3), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for LifecycleClientData {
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

    impl Dispatch<xdg_surface::XdgSurface, ()> for LifecycleClientData {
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

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for LifecycleClientData {
        fn event(
            state: &mut Self,
            _proxy: &xdg_toplevel::XdgToplevel,
            event: xdg_toplevel::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_toplevel::Event::Configure { states, .. } = event {
                let parsed: Vec<xdg_toplevel::State> = states
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter_map(|&c| xdg_toplevel::State::try_from(u32::from_ne_bytes(c)).ok())
                    .collect();
                state.toplevel_states.push(parsed);
            }
        }
    }

    impl Dispatch<wl_keyboard::WlKeyboard, ()> for LifecycleClientData {
        fn event(
            state: &mut Self,
            _proxy: &wl_keyboard::WlKeyboard,
            event: wl_keyboard::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wl_keyboard::Event::Enter { surface, .. } = event {
                state.kbd_entered_surfaces.push(surface.id().protocol_id());
            }
        }
    }

    impl Dispatch<wl_data_source::WlDataSource, ()> for LifecycleClientData {
        fn event(
            state: &mut Self,
            _proxy: &wl_data_source::WlDataSource,
            event: wl_data_source::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_data_source::Event::Cancelled) {
                state.source_cancelled = true;
            }
        }
    }

    impl Dispatch<wl_data_device::WlDataDevice, ()> for LifecycleClientData {
        fn event(
            _state: &mut Self,
            _proxy: &wl_data_device::WlDataDevice,
            _event: wl_data_device::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }

        wayland_client::event_created_child!(LifecycleClientData, wl_data_device::WlDataDevice, [
            wl_data_device::EVT_DATA_OFFER_OPCODE => (wl_data_offer::WlDataOffer, ()),
        ]);
    }

    delegate_noop!(LifecycleClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(LifecycleClientData: ignore WlSubcompositor);
    delegate_noop!(LifecycleClientData: ignore WlSubsurface);
    delegate_noop!(LifecycleClientData: ignore ClientWlSurface);
    delegate_noop!(LifecycleClientData: ignore wl_shm::WlShm);
    delegate_noop!(LifecycleClientData: ignore WlShmPool);
    delegate_noop!(LifecycleClientData: ignore WlBuffer);
    delegate_noop!(LifecycleClientData: ignore XdgWmBase);
    delegate_noop!(LifecycleClientData: ignore XdgPositioner);
    delegate_noop!(LifecycleClientData: ignore xdg_popup::XdgPopup);
    delegate_noop!(LifecycleClientData: ignore wl_seat::WlSeat);
    delegate_noop!(LifecycleClientData: ignore wl_data_device_manager::WlDataDeviceManager);
    delegate_noop!(LifecycleClientData: ignore wl_data_offer::WlDataOffer);

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq: EventQueue<LifecycleClientData> = conn.new_event_queue();
    let qh = eq.handle();
    let _reg = conn.display().get_registry(&qh, ());
    let mut cd = LifecycleClientData::default();

    let sync = |display: &mut Display<WprsServerState>,
                state: &mut WprsServerState,
                conn: &Connection,
                eq: &mut EventQueue<LifecycleClientData>,
                cd: &mut LifecycleClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        for _ in 0..64 {
            conn.flush().unwrap();
            display.dispatch_clients(state).unwrap();
            state.reconcile_destroyed_subsurfaces();
            display.flush_clients().unwrap();
            if let Some(guard) = eq.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("sync did not complete");
    };
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let compositor = cd.compositor.clone().unwrap();
    let subcompositor = cd.subcompositor.clone().unwrap();
    let shm = cd.shm.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();
    let seat = cd.seat.clone().unwrap();
    let ddm = cd.ddm.clone().unwrap();
    let _kbd = seat.get_keyboard(&qh, ());
    let data_device = ddm.get_data_device(&seat, &qh, ());

    let shm_path = std::env::temp_dir().join(format!(
        "wprs_commit3_wire_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.write_all(&[0x77; 16]).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 16, &qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &qh, ());

    // Map toplevel surface.
    let tl_surf = compositor.create_surface(&qh, ());
    let tl_xdg = wm_base.get_xdg_surface(&tl_surf, &qh, ());
    let tl = tl_xdg.get_toplevel(&qh, ());
    tl_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let find_sid = |state: &WprsServerState, surf: &ClientWlSurface| -> WlSurfaceId {
        let pid = surf.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .expect("surface must be in object_map")
    };
    let tl_sid = find_sid(&state, &tl_surf);

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: tl_sid,
                serial: 1,
                new_size: (None, None).into(),
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::ACTIVATED,
                capabilities: WmCapabilities::EMPTY,
                session_restored: false,
            },
        ))),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    tl_surf.attach(Some(&buf), 0, 0);
    tl_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);

    // 1. FF2: `wl_subsurface.destroy()` without parent/child commit emits
    //    detach `Commit(role: None)` immediately after `reconcile_destroyed_subsurfaces`.
    let child_surf = compositor.create_surface(&qh, ());
    let child_sub = subcompositor.get_subsurface(&child_surf, &tl_surf, &qh, ());
    child_surf.attach(Some(&buf), 0, 0);
    child_surf.commit();
    tl_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let child_sid = find_sid(&state, &child_surf);
    while rx.try_recv().is_ok() {}

    child_sub.destroy();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let mut detach_reqs = Vec::new();
    while let Ok(msg) = rx.try_recv() {
        detach_reqs.push(msg);
    }
    assert!(
        detach_reqs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(s),
            })) if surface.surface == child_sid && s.role.is_none()
        )),
        "wl_subsurface.destroy() without commit must emit detach Commit(role: None): {detach_reqs:?}",
    );

    // 2. FF7: Destroying a keyboard-focused `xdg_popup` transfers keyboard &
    //    selection focus immediately to live same-client parent toplevel without
    //    clearing `pressed_keys`, so a same-flush `set_selection` succeeds.
    let pos = wm_base.create_positioner(&qh, ());
    pos.set_size(100, 60);
    pos.set_anchor_rect(0, 0, 10, 10);
    let popup_surf = compositor.create_surface(&qh, ());
    let popup_xdg = wm_base.get_xdg_surface(&popup_surf, &qh, ());
    let popup = popup_xdg.get_popup(Some(&tl_xdg), &pos, &qh, ());
    popup_surf.commit();
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    let popup_sid = find_sid(&state, &popup_surf);

    state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 50,
            surface_id: popup_sid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 51,
            time: 100,
            raw_code: 29,
            state: KeyState::Pressed,
        }))),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(
        !state
            .active_session()
            .unwrap()
            .seat_focus
            .pressed_keys()
            .is_empty(),
        "pressed_keys must contain the held key before popup teardown.",
    );
    while rx.try_recv().is_ok() {}

    // In ONE client flush: tear down the grabbed popup AND call `set_selection`.
    let copy_source = ddm.create_data_source(&qh, ());
    copy_source.offer("text/plain;charset=utf-8".to_string());
    popup.destroy();
    popup_xdg.destroy();
    popup_surf.destroy();
    data_device.set_selection(Some(&copy_source), 51);
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);

    let current_focus = state
        .seat
        .get_keyboard()
        .unwrap()
        .current_focus()
        .expect("keyboard focus must transfer immediately to parent toplevel");
    assert_eq!(
        WlSurfaceId::from_surface(&current_focus),
        tl_sid,
        "Destroyed popup must transfer keyboard focus to live same-client parent toplevel.",
    );
    assert!(
        state
            .active_session()
            .unwrap()
            .seat_focus
            .pressed_keys()
            .contains(&29),
        "Transferring popup focus to parent must not release pressed_keys.",
    );
    assert!(
        !cd.source_cancelled,
        "Same-flush set_selection after popup destroy must not be cancelled.",
    );
    let mut sel_reqs = Vec::new();
    while let Ok(msg) = rx.try_recv() {
        sel_reqs.push(msg);
    }
    assert!(
        sel_reqs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Selection(SelectionMessage::Offer { mime_types, .. }))
                if mime_types.iter().any(|mt| mt == "text/plain;charset=utf-8")
        )),
        "Same-flush set_selection must propagate Offer to wprsc: {sel_reqs:?}",
    );

    // 3. G2: Genuine detach sends `State::Suspended` (and clears `Activated`)
    //    on mapped toplevels; reattach configure clears `Suspended`.
    cd.toplevel_states.clear();
    state.handle_event(conn_id, RecvType::Disconnected);
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(
        cd.toplevel_states.iter().any(|states| {
            states.contains(&xdg_toplevel::State::Suspended)
                && !states.contains(&xdg_toplevel::State::Activated)
        }),
        "Detach must send Suspended and clear Activated on mapped toplevel: {:?}",
        cd.toplevel_states,
    );

    cd.toplevel_states.clear();
    let (conn2, _rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn2,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: tl_sid,
                serial: 2,
                new_size: (None, None).into(),
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::ACTIVATED,
                capabilities: WmCapabilities::EMPTY,
                session_restored: false,
            },
        ))),
    );
    sync(&mut display, &mut state, &conn, &mut eq, &mut cd);
    assert!(
        cd.toplevel_states.iter().any(|states| {
            states.contains(&xdg_toplevel::State::Activated)
                && !states.contains(&xdg_toplevel::State::Suspended)
        }),
        "Reconnect host configure must clear Suspended and restore Activated: {:?}",
        cd.toplevel_states,
    );

    drop((
        copy_source,
        data_device,
        child_surf,
        pos,
        tl,
        tl_xdg,
        tl_surf,
        buf,
        pool,
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pre_ack_reactive_popup_stash_and_early_wl_shm_release_resync_wire() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use smithay::reexports::calloop::EventLoop;
    use wayland_client::protocol::wl_buffer;
    use wayland_client::protocol::wl_shm;
    use wayland_client::protocol::wl_shm_pool::WlShmPool;
    use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use wayland_protocols::xdg::shell::client::xdg_popup;
    use wayland_protocols::xdg::shell::client::xdg_positioner::XdgPositioner;
    use wayland_protocols::xdg::shell::client::xdg_surface;
    use wayland_protocols::xdg::shell::client::xdg_toplevel;
    use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::xdg_shell::PopupConfigure;
    use wprs_protocol::serialization::xdg_shell::PopupConfigureKind;
    use wprs_protocol::serialization::xdg_shell::PopupEvent;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;

    #[derive(Default)]
    struct ShmPopupClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        xdg_wm_base: Option<XdgWmBase>,
        buffer_releases: usize,
        popup_configures: Vec<(i32, i32, i32, i32)>,
        last_popup_serial: Option<u32>,
        auto_ack_popup: bool,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for ShmPopupClientData {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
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
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for ShmPopupClientData {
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

    impl Dispatch<wl_buffer::WlBuffer, ()> for ShmPopupClientData {
        fn event(
            state: &mut Self,
            _proxy: &wl_buffer::WlBuffer,
            event: wl_buffer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_buffer::Event::Release) {
                state.buffer_releases += 1;
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, bool> for ShmPopupClientData {
        fn event(
            state: &mut Self,
            xdg_surface: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            &is_popup: &bool,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                if is_popup {
                    state.last_popup_serial = Some(serial);
                    if state.auto_ack_popup {
                        xdg_surface.ack_configure(serial);
                    }
                } else {
                    xdg_surface.ack_configure(serial);
                }
            }
        }
    }

    impl Dispatch<xdg_popup::XdgPopup, ()> for ShmPopupClientData {
        fn event(
            state: &mut Self,
            _proxy: &xdg_popup::XdgPopup,
            event: xdg_popup::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_popup::Event::Configure {
                x,
                y,
                width,
                height,
            } = event
            {
                state.popup_configures.push((x, y, width, height));
            }
        }
    }

    delegate_noop!(ShmPopupClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(ShmPopupClientData: ignore ClientWlSurface);
    delegate_noop!(ShmPopupClientData: ignore wl_shm::WlShm);
    delegate_noop!(ShmPopupClientData: ignore WlShmPool);
    delegate_noop!(ShmPopupClientData: ignore XdgWmBase);
    delegate_noop!(ShmPopupClientData: ignore XdgPositioner);
    delegate_noop!(ShmPopupClientData: ignore xdg_toplevel::XdgToplevel);

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn1,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq: EventQueue<ShmPopupClientData> = conn.new_event_queue();
    let qh = eq.handle();
    let _reg = conn.display().get_registry(&qh, ());
    let mut cd = ShmPopupClientData::default();

    let sync = |display: &mut Display<WprsServerState>,
                event_loop: &mut EventLoop<WprsServerState>,
                state: &mut WprsServerState,
                conn: &Connection,
                eq: &mut EventQueue<ShmPopupClientData>,
                cd: &mut ShmPopupClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), Arc::clone(&done));
        for _ in 0..64 {
            conn.flush().unwrap();
            display.dispatch_clients(state).unwrap();
            state.drain_pending_encode(event_loop);
            display.flush_clients().unwrap();
            if let Some(guard) = eq.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("sync did not finish");
    };
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );

    let compositor = cd.compositor.clone().unwrap();
    let shm = cd.shm.clone().unwrap();
    let wm_base = cd.xdg_wm_base.clone().unwrap();

    let shm_path = std::env::temp_dir().join(format!(
        "wprs_commit4_shm_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.write_all(&[0x5A; 16]).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 16, &qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &qh, ());

    let tl_surf = compositor.create_surface(&qh, ());
    let tl_xdg = wm_base.get_xdg_surface(&tl_surf, &qh, false);
    let tl = tl_xdg.get_toplevel(&qh, ());
    tl_surf.commit();
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );

    let find_sid = |state: &WprsServerState, surf: &ClientWlSurface| -> WlSurfaceId {
        let pid = surf.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .expect("surface must be in object_map")
    };
    let tl_sid = find_sid(&state, &tl_surf);

    state.handle_event(
        conn1,
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: tl_sid,
                serial: 1,
                new_size: (None, None).into(),
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::ACTIVATED,
                capabilities: WmCapabilities::EMPTY,
                session_restored: false,
            },
        ))),
    );
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );

    // 1. G6: Early `wl_buffer.release()` on synchronous SHM copy/encode +
    //    release on same-buffer re-attach + pixel-exact reconnect resync even
    //    after client destroys the released `WlBuffer`.
    tl_surf.attach(Some(&buf), 0, 0);
    tl_surf.commit();
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );
    assert_eq!(
        cd.buffer_releases, 1,
        "wl_shm buffer must receive immediate wl_buffer.release() after synchronous encode.",
    );
    while let Ok(msg) = rx1.try_recv() {
        if let SendType::RawBuffer(tiles) = msg {
            state.handle_event(
                conn1,
                RecvType::Object(Event::FrameAck {
                    seq: tiles.header.frame_seq,
                    queue_depth: 0,
                    decode_us: 0,
                    client_recv_us: 0,
                    cache_state_digest: 0,
                }),
            );
        }
    }

    // Same-buffer re-attach (unchanged pixels) must ALSO release immediately.
    tl_surf.attach(Some(&buf), 0, 0);
    tl_surf.commit();
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );
    assert_eq!(
        cd.buffer_releases, 2,
        "Same-buffer re-attach must also emit wl_buffer.release() immediately.",
    );

    // Client destroys the released `WlBuffer`, then `wprsc` disconnects and
    // reconnects -> `wprsd` resyncs the mapped surface from its retained shadow
    // snapshot without losing the buffer!
    buf.destroy();
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );
    state.handle_event(conn1, RecvType::Disconnected);
    let (conn2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn2,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    state.drain_pending_encode(&mut event_loop);
    let mut resync_msgs = Vec::new();
    while let Ok(msg) = rx2.try_recv() {
        resync_msgs.push(msg);
    }
    assert!(
        resync_msgs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(s),
            })) if surface.surface == tl_sid && matches!(s.buffer, Some(BufferAssignment::New(_)))
        )),
        "Reconnect resync must still deliver BufferAssignment::New after client destroyed released wl_shm buffer: {resync_msgs:?}",
    );

    // 2. C14: Pre-ack `PopupConfigureKind::Reactive` arriving before client
    //    acks+commits initial configure is stashed and emitted immediately on
    //    the commit that populates `last_acked`.
    let pos = wm_base.create_positioner(&qh, ());
    pos.set_size(120, 80);
    pos.set_anchor_rect(0, 0, 10, 10);
    pos.set_reactive();
    let popup_surf = compositor.create_surface(&qh, ());
    let popup_xdg = wm_base.get_xdg_surface(&popup_surf, &qh, true);
    let popup = popup_xdg.get_popup(Some(&tl_xdg), &pos, &qh, ());
    popup_surf.commit();
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );
    let popup_sid = find_sid(&state, &popup_surf);

    // Deliver Initial (10, 20, 120, 80) followed immediately by Reactive
    // (40, 60, 150, 90) BEFORE client acks+commits.
    state.handle_event(
        conn2,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: popup_sid,
            serial: 10,
            position: (10, 20).into(),
            width: 120,
            height: 80,
            kind: PopupConfigureKind::Initial,
        }))),
    );
    state.handle_event(
        conn2,
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id: popup_sid,
            serial: 11,
            position: (40, 60).into(),
            width: 150,
            height: 90,
            kind: PopupConfigureKind::Reactive,
        }))),
    );
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );
    assert_eq!(
        cd.popup_configures,
        vec![(10, 20, 120, 80)],
        "Reactive configure must stay stashed until initial configure is acked+committed.",
    );

    // Client acks initial configure and commits a buffer (mapping the popup) ->
    // stashed reactive geometry is emitted immediately!
    let popup_buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &qh, ());
    let init_serial = cd.last_popup_serial.expect("initial popup serial expected");
    popup_xdg.ack_configure(init_serial);
    popup_surf.attach(Some(&popup_buf), 0, 0);
    popup_surf.commit();
    sync(
        &mut display,
        &mut event_loop,
        &mut state,
        &conn,
        &mut eq,
        &mut cd,
    );
    assert_eq!(
        cd.popup_configures,
        vec![(10, 20, 120, 80), (40, 60, 150, 90)],
        "Stashed reactive popup configure must flush immediately upon initial ack+commit.",
    );

    drop((
        popup_buf, popup, popup_xdg, popup_surf, pos, tl, tl_xdg, tl_surf, pool,
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_video_only_client_suppresses_idle_video_lossless_refresh() {
    use std::io::Write;
    use std::os::fd::AsFd;
    #[cfg(feature = "av1")]
    use std::time::Instant;

    use wayland_client::protocol::wl_shm;
    use wprs_protocol::args::VideoModeConfig;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::CompressionMode;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::VideoCodec;

    #[cfg(feature = "av1")]
    use crate::video::VideoSnapshotStats;
    #[cfg(feature = "av1")]
    use crate::video::tracker::ActiveVideoDecision;
    #[cfg(feature = "av1")]
    use crate::video::tracker::LinkSnapshot;
    #[cfg(feature = "av1")]
    use crate::video::tracker::VideoPolicy;

    let mut h = AlphaWireHarness::new(false);
    let (conn_id, rx) = h.state.serializer.connect_test_client();
    h.conn_id = conn_id;
    h.rx = rx;
    h.state.handle_event(
        conn_id,
        RecvType::Connected(ClientAttachInfo {
            supported_video_codecs: vec![VideoCodec::Av1],
            video_only: true,
            ..ClientAttachInfo::default()
        }),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(
            wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
        ))),
    );
    h.drain_pending_encode();
    let _ = h.drain_messages();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetCompressionMode(CompressionMode::Video)),
    );
    h.state
        .set_video_mode_config(VideoModeConfig {
            enabled: true,
            exit_idle_ms: 100,
            max_concurrent_encoders: 3,
            ..VideoModeConfig::default()
        })
        .unwrap();

    let info = h.state.collect_info();
    assert_eq!(info.compression_mode, CompressionMode::Video);
    assert!(info.client_video_only);
    #[cfg(feature = "av1")]
    assert_eq!(info.av1_encoders_max, 3);
    #[cfg(not(feature = "av1"))]
    assert_eq!(info.av1_encoders_max, 0);

    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let width = 128usize;
    let height = 96usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels = vec![0xFFu8; byte_len];

    let path = std::env::temp_dir().join(format!(
        "wprs_video_only_idle_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.write_all(&pixels).unwrap();
    let _ = std::fs::remove_file(&path);

    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buffer = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());
    surface.attach(Some(&buffer), 0, 0);
    surface.damage_buffer(0, 0, width as i32, height as i32);
    surface.commit();
    h.roundtrip();

    let sid = h.state.object_map.keys().next().copied().unwrap();
    let msgs = h.drain_messages();
    for msg in &msgs {
        match msg {
            SendType::RawBuffer(rb) => h.ack_frame(rb.header.frame_seq),
            SendType::VideoFrame(vf) => {
                if let Ok(Some(frame)) = vf.frame.recv() {
                    h.ack_frame(frame.frame_seq);
                }
            },
            SendType::Object(_) => {},
        }
    }

    #[cfg(feature = "av1")]
    {
        assert!(h.state.is_surface_in_video_mode(sid));
        assert_eq!(h.state.collect_info().av1_encoders_active, 1);

        // Even far past `exit_idle_ms`, `client_video_only == true` must NEVER
        // schedule or dispatch a `VideoLossless` speshka refresh.
        let stale_ts = Instant::now() - Duration::from_secs(5);
        let video_cfg = h.state.video_mode.clone();
        let tracker = &mut h
            .state
            .session_mut()
            .surfaces
            .get_mut(&sid)
            .unwrap()
            .video_tracker;
        assert!(matches!(
            tracker.evaluate_active_snapshot(
                &video_cfg,
                VideoPolicy::FullAv1,
                width as u32,
                height as u32,
                VideoSnapshotStats {
                    dirty_pixels: (width * height) as u64,
                    has_translucent_alpha: false,
                },
                LinkSnapshot::default(),
                stale_ts,
                None,
            ),
            ActiveVideoDecision::Encode { .. }
        ));

        h.state
            .maybe_schedule_or_run_idle_refresh(Instant::now() + Duration::from_secs(5));
        assert_eq!(h.state.video_idle_lossless_refreshes(), 0);
        assert!(h.state.is_surface_in_video_mode(sid));
        assert!(h.state.encode_in_flight.is_none());
        assert!(h.state.idle_refresh_timer_deadline.is_none());
        assert!(h.drain_messages().is_empty());

        // Switching from `Video` to `Hybrid` drops full-AV1 encoders cleanly.
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::SetCompressionMode(CompressionMode::hybrid_default())),
        );
        assert_eq!(h.state.collect_info().av1_encoders_active, 0);
        assert!(!h.state.is_surface_in_video_mode(sid));
    }

    #[cfg(not(feature = "av1"))]
    {
        let _ = sid;
        assert!(
            msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
            "non-av1 build must fall back cleanly to speshka RawBuffer"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_subsurface_set_position_double_buffered_on_parent_commit_wire() {
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SubSurfaceState;
    use wprs_protocol::serialization::wayland::SubsurfacePosition;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let mut h = AlphaWireHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();

    // 1. Desync child commit must not apply a pending `set_position` before the
    //    parent commits.
    let parent = compositor.create_surface(&h.qh, ());
    let child = compositor.create_surface(&h.qh, ());
    let sub = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    sub.set_desync();
    parent.commit();
    h.roundtrip();
    let parent_id = h.server_surface_id(&parent);
    h.drain_requests();

    sub.set_position(15, 25);
    child.commit();
    h.roundtrip();

    let child_id = h.server_surface_id(&child);
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && st.role == Some(Role::SubSurface(SubSurfaceState {
                parent: parent_id,
                location: (0, 0).into(),
                sync: false,
            }))
    )));

    // Committing `parent` latches `(15, 25)` into `parent`'s committed child
    // positions and subsequent `child` commits report `(15, 25)`.
    parent.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == parent_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: child_id,
                position: (15, 25).into(),
            })
    )));

    // Trigger an observable state change on `child` so `child.commit()` isn't
    // deduplicated away.
    child.set_buffer_scale(2);
    child.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && st.role == Some(Role::SubSurface(SubSurfaceState {
                parent: parent_id,
                location: (15, 25).into(),
                sync: false,
            }))
    )));

    // 2. Multilevel sync chain `gp -> mid -> leaf`: committing only `gp`
    //    without committing `mid` must NOT apply `sub_leaf.set_position(40, 50)`.
    let gp = compositor.create_surface(&h.qh, ());
    let mid = compositor.create_surface(&h.qh, ());
    let leaf = compositor.create_surface(&h.qh, ());
    let _sub_mid = subcompositor.get_subsurface(&mid, &gp, &h.qh, ());
    let sub_leaf = subcompositor.get_subsurface(&leaf, &mid, &h.qh, ());
    leaf.commit();
    mid.commit();
    gp.commit();
    h.roundtrip();
    let mid_id = h.server_surface_id(&mid);
    let leaf_id = h.server_surface_id(&leaf);
    h.drain_requests();

    sub_leaf.set_position(40, 50);
    leaf.commit();
    gp.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(
        !reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if st.z_ordered_children.contains(&SubsurfacePosition {
                id: leaf_id,
                position: (40, 50).into(),
            })
        )),
        "grandparent commit without mid commit must not latch leaf position: {reqs:?}"
    );

    // Committing `mid` then `gp` applies `sub_leaf.set_position(40, 50)`.
    mid.commit();
    gp.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == mid_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: leaf_id,
                position: (40, 50).into(),
            })
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_viewport_bad_size_and_bufferless_scale_out_of_buffer_wire() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use wayland_client::protocol::wl_shm;
    use wayland_protocols::wp::viewporter::client::wp_viewport;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let make_shm_buffer = |h: &AlphaWireHarness, tag: &str, w: i32, hh: i32| {
        let shm = h.client_data.shm.clone().unwrap();
        let stride = w * 4;
        let len = (stride * hh) as usize;
        let path = std::env::temp_dir().join(format!(
            "wprs_vp_test_{tag}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.write_all(&vec![0x33u8; len]).unwrap();
        std::fs::remove_file(&path).unwrap();
        let pool = shm.create_pool(file.as_fd(), len as i32, &h.qh, ());
        let buf = pool.create_buffer(0, w, hh, stride, wl_shm::Format::Argb8888, &h.qh, ());
        (pool, buf, file)
    };

    // 1. Fractional source size without destination after an initial buffer
    //    commit must raise `wp_viewport::Error::BadSize` and must NOT forward
    //    the invalid commit to `wprsc`.
    {
        let mut h = AlphaWireHarness::new(true);
        let compositor = h.client_data.compositor.clone().unwrap();
        let viewporter = h.client_data.viewporter.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let (_pool, buf, _file) = make_shm_buffer(&h, "bad_size", 4, 4);

        surface.attach(Some(&buf), 0, 0);
        surface.commit();
        h.roundtrip();
        h.drain_requests();

        let vp = viewporter.get_viewport(&surface, &h.qh, ());
        vp.set_source(0.0, 0.0, 2.5, 2.0);
        surface.commit();
        let err = h
            .try_roundtrip()
            .expect("fractional source without destination must trigger wp_viewport::BadSize");
        assert_eq!(err.object_interface, "wp_viewport");
        assert_eq!(err.code, wp_viewport::Error::BadSize as u32);
        let reqs = h.drain_requests();
        assert!(
            !reqs.iter().any(|r| matches!(
                r,
                Request::Surface(SurfaceRequest {
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                })
            )),
            "invalid BadSize commit must not be forwarded to wprsc: {reqs:?}"
        );
    }

    // 2. Bufferless `set_buffer_scale(2)` shrinking logical buffer size below
    //    the active viewport source rectangle must raise
    //    `wp_viewport::Error::OutOfBuffer` and must NOT forward to `wprsc`.
    {
        let mut h = AlphaWireHarness::new(true);
        let compositor = h.client_data.compositor.clone().unwrap();
        let viewporter = h.client_data.viewporter.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let (_pool, buf, _file) = make_shm_buffer(&h, "oob_scale", 8, 4);

        surface.attach(Some(&buf), 0, 0);
        surface.commit();
        h.roundtrip();

        let vp = viewporter.get_viewport(&surface, &h.qh, ());
        vp.set_source(2.0, 0.0, 4.0, 4.0);
        vp.set_destination(4, 4);
        surface.commit();
        h.roundtrip();
        h.drain_requests();

        surface.set_buffer_scale(2);
        surface.commit();
        let err = h.try_roundtrip().expect(
            "bufferless set_buffer_scale shrinking below viewport source must trigger OutOfBuffer",
        );
        assert_eq!(err.object_interface, "wp_viewport");
        assert_eq!(err.code, wp_viewport::Error::OutOfBuffer as u32);
        let reqs = h.drain_requests();
        assert!(
            !reqs.iter().any(|r| matches!(
                r,
                Request::Surface(SurfaceRequest {
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                })
            )),
            "invalid OutOfBuffer commit must not be forwarded to wprsc: {reqs:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_leave_emitted_synchronously_when_focused_surface_destroyed_wire() {
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;

    let mut h = AlphaWireHarness::new(true);
    let conn_id = h.conn_id;
    let compositor = h.client_data.compositor.clone().unwrap();

    let s1 = compositor.create_surface(&h.qh, ());
    let s2 = compositor.create_surface(&h.qh, ());
    s1.commit();
    s2.commit();
    h.roundtrip();

    let sid1 = h.server_surface_id(&s1);
    let sid2 = h.server_surface_id(&s2);
    let s1_proto = s1.id().protocol_id();
    let s2_proto = s2.id().protocol_id();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: sid1,
            position: (12.0, 18.0).into(),
            kind: PointerEventKind::Enter { serial: 1 },
        }])),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.pointer_focus_events,
        vec![WirePointerFocusEvent::Enter(s1_proto)]
    );
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .current_focus()
            .is_some()
    );
    h.client_data.pointer_focus_events.clear();

    // Destroying the pointer-focused surface must synchronously emit
    // `wl_pointer.leave` and clear Smithay's pointer focus.
    s1.destroy();
    h.roundtrip();
    assert_eq!(
        h.client_data.pointer_focus_events,
        vec![WirePointerFocusEvent::Leave(s1_proto)]
    );
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .current_focus()
            .is_none()
    );
    h.client_data.pointer_focus_events.clear();

    // Subsequent enter on `s2` must emit only `Enter(s2)` with no stale leave.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: sid2,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 2 },
        }])),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.pointer_focus_events,
        vec![WirePointerFocusEvent::Enter(s2_proto)]
    );
}

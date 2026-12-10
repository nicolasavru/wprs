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

use std::collections::HashMap;
use std::io;
use std::num::NonZeroU32;
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crossbeam_channel::Receiver;
use nix::fcntl;
use nix::fcntl::FcntlArg;
use nix::fcntl::SealFlag;
use nix::sys::memfd;
use nix::sys::memfd::MFdFlags;
use nix::unistd;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_protocols::wp::viewporter::client::wp_viewport;
use smithay::reexports::wayland_protocols::wp::viewporter::client::wp_viewporter;
use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_popup;
use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_positioner;
use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_surface;
use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_toplevel;
use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_wm_base;
use smithay::reexports::wayland_protocols_misc::server_decoration::client::org_kde_kwin_server_decoration;
use smithay::reexports::wayland_protocols_misc::server_decoration::client::org_kde_kwin_server_decoration_manager;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::shm::BufferAccessError;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::WaylandError;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
use smithay_client_toolkit::reexports::client::protocol::wl_output;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;

use super::*;
use crate::serialization::ClientId as WireClientId;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Serializer;
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;
use crate::serialization::geometry::Size;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::Mode;
use crate::serialization::wayland::Output;
use crate::serialization::wayland::OutputEvent;
use crate::serialization::wayland::OutputInfo;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::Subpixel;
use crate::serialization::wayland::SurfaceEvent;
use crate::serialization::wayland::SurfaceEventPayload;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::Transform;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::Move;
use crate::serialization::xdg_shell::PopupConfigure;
use crate::serialization::xdg_shell::PopupConfigureKind;
use crate::serialization::xdg_shell::PopupEvent;
use crate::serialization::xdg_shell::PopupRequest;
use crate::serialization::xdg_shell::PopupRequestPayload;
use crate::serialization::xdg_shell::Resize;
use crate::serialization::xdg_shell::ToplevelClose;
use crate::serialization::xdg_shell::ToplevelConfigure;
use crate::serialization::xdg_shell::ToplevelEvent;
use crate::serialization::xdg_shell::ToplevelRequestPayload;
use crate::serialization::xdg_shell::WindowState;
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

fn roundtrip<S, C>(
    display: &mut Display<S>,
    server: &mut S,
    conn: &Connection,
    queue: &mut EventQueue<C>,
    client: &mut C,
) where
    C: Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> + 'static,
{
    let done = Arc::new(AtomicBool::new(false));
    let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
    conn.flush().unwrap();
    display.dispatch_clients(server).unwrap();
    display.flush_clients().unwrap();
    for _ in 0..64 {
        if let Some(guard) = conn.prepare_read() {
            match guard.read() {
                Ok(_) => {},
                Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {},
                Err(err) => panic!("Wayland read failed during roundtrip: {err}."),
            }
        }
        queue.dispatch_pending(client).unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        if done.load(Ordering::Acquire) {
            return;
        }
    }
    panic!("Roundtrip did not complete within 64 iterations.");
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
fn test_client_id_from_client_panics_without_client_state() {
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

#[derive(Default)]
struct ShmTestClient {
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for ShmTestClient {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        else {
            return;
        };
        match interface.as_str() {
            "wl_compositor" => {
                state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
            },
            "wl_shm" => {
                state.shm = Some(registry.bind(name, version.min(1), qh, ()));
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for ShmTestClient {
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

delegate_noop!(ShmTestClient: ignore wl_compositor::WlCompositor);
delegate_noop!(ShmTestClient: ignore wl_surface::WlSurface);
delegate_noop!(ShmTestClient: ignore wl_shm::WlShm);
delegate_noop!(ShmTestClient: ignore wl_shm_pool::WlShmPool);
delegate_noop!(ShmTestClient: ignore wl_buffer::WlBuffer);

struct ConnectedShmClient {
    conn: Connection,
    queue: EventQueue<ShmTestClient>,
    qh: QueueHandle<ShmTestClient>,
    _registry: wl_registry::WlRegistry,
    data: ShmTestClient,
}

impl ConnectedShmClient {
    fn compositor(&self) -> &wl_compositor::WlCompositor {
        self.data.compositor.as_ref().unwrap()
    }

    fn shm(&self) -> &wl_shm::WlShm {
        self.data.shm.as_ref().unwrap()
    }
}

struct ShmTestHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: Receiver<SendType<Request>>,
}

impl ShmTestHarness {
    fn new() -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let (mut serializer, rx) = Serializer::new_test();
        serializer.set_other_end_connected(true);
        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            true,
            Duration::from_millis(16),
            false,
        )
        .unwrap();
        Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
        }
    }

    fn connect_client(&mut self) -> ConnectedShmClient {
        let (srv, cli) = UnixStream::pair().unwrap();
        let writer = self.state.serializer.writer().into_inner();
        self.display
            .handle()
            .insert_client(srv, Arc::new(ClientState::new(writer)))
            .unwrap();
        let conn = Connection::from_socket(cli).unwrap();
        let queue: EventQueue<ShmTestClient> = conn.new_event_queue();
        let qh = queue.handle();
        let registry = conn.display().get_registry(&qh, ());
        let mut connected = ConnectedShmClient {
            conn,
            queue,
            qh,
            _registry: registry,
            data: ShmTestClient::default(),
        };
        self.roundtrip(&mut connected);
        connected
    }

    fn pump_server(&mut self) {
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
    }

    fn roundtrip(&mut self, cli: &mut ConnectedShmClient) {
        roundtrip(
            &mut self.display,
            &mut self.state,
            &cli.conn,
            &mut cli.queue,
            &mut cli.data,
        );
    }

    fn sole_surface(&self) -> ServerWlSurface {
        assert_eq!(self.state.object_map.len(), 1);
        let obj_id = self.state.object_map.values().next().unwrap().clone();
        ServerWlSurface::from_id(&self.display.handle(), obj_id).unwrap()
    }
}

fn create_memfd(size: usize, allow_sealing: bool) -> OwnedFd {
    let mut flags = MFdFlags::MFD_CLOEXEC;
    if allow_sealing {
        flags |= MFdFlags::MFD_ALLOW_SEALING;
    }
    let fd = memfd::memfd_create(c"wprs-shm-test", flags).unwrap();
    unistd::ftruncate(&fd, size as i64).unwrap();
    fd
}

#[test]
#[cfg_attr(miri, ignore)]
fn commit_impl_posts_invalid_stride_and_clears_buffer_on_unaligned_shm_stride() {
    let mut harness = ShmTestHarness::new();

    // Direct `commit` call verifies `commit_impl` clears `surface_attributes.buffer`
    // itself while the surface is still alive (before disconnect cleanup runs),
    // and queues `wl_shm::Error::InvalidStride` on `wl_buffer`.
    let mut cli = harness.connect_client();
    let surface = cli.compositor().create_surface(&cli.qh, ());
    surface.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.rx.try_iter().count();
    let server_surface = harness.sole_surface();

    let fd = create_memfd(4096, false);
    let pool = cli.shm().create_pool(fd.as_fd(), 4096, &cli.qh, ());
    let bad_buf = pool.create_buffer(0, 1, 1, 5, wl_shm::Format::Xrgb8888, &cli.qh, ());
    surface.attach(Some(&bad_buf), 0, 0);
    harness.roundtrip(&mut cli);
    compositor::with_states(&server_surface, |data| {
        let mut guard = data.cached_state.get::<SurfaceAttributes>();
        let pending_buf = guard.pending().buffer.take();
        assert!(matches!(
            pending_buf,
            Some(SmithayBufferAssignment::NewBuffer(_))
        ));
        guard.current().buffer = pending_buf;
    });

    let err =
        commit(&server_surface, &mut harness.state).expect_err("unaligned stride must return Err");
    assert!(
        err.root_cause().to_string().contains("not a multiple of 4"),
        "unexpected error: {err:#}"
    );
    assert!(
        server_surface.is_alive(),
        "surface must still be alive so buffer clearing is verified before disconnect cleanup"
    );
    let buffer_cleared = compositor::with_states(&server_surface, |data| {
        data.cached_state
            .get::<SurfaceAttributes>()
            .current()
            .buffer
            .is_none()
    });
    assert!(
        buffer_cleared,
        "rejected unaligned-stride buffer must not remain wedged in surface_attributes.buffer"
    );
    let emitted: Vec<_> = harness.rx.try_iter().collect();
    assert!(
        matches!(
            emitted.as_slice(),
            [SendType::Object(Request::ClientDisconnected(_))]
        ),
        "rejected unaligned-stride commit must emit only ClientDisconnected (no RawBuffer/Commit): {emitted:?}"
    );

    harness.display.flush_clients().unwrap();
    if let Some(guard) = cli.conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = cli.queue.dispatch_pending(&mut cli.data);
    let proto_err = cli
        .conn
        .protocol_error()
        .expect("client must receive wl_shm::Error::InvalidStride protocol error");
    assert_eq!(proto_err.code, wl_shm::Error::InvalidStride as u32);
    assert_eq!(proto_err.object_interface, "wl_buffer");
    assert!(
        proto_err.message.contains("not a multiple of 4"),
        "unexpected protocol error message: {}",
        proto_err.message
    );

    // Full Wayland wire commit path also delivers `wl_shm::Error::InvalidStride`
    // without forwarding any RawBuffer or Commit messages.
    let mut wire_cli = harness.connect_client();
    let _ = harness.rx.try_iter().count();
    let wire_fd = create_memfd(4096, false);
    let wire_pool = wire_cli
        .shm()
        .create_pool(wire_fd.as_fd(), 4096, &wire_cli.qh, ());
    let wire_bad_buf =
        wire_pool.create_buffer(0, 1, 1, 5, wl_shm::Format::Xrgb8888, &wire_cli.qh, ());
    let wire_surface = wire_cli.compositor().create_surface(&wire_cli.qh, ());
    wire_surface.attach(Some(&wire_bad_buf), 0, 0);
    wire_surface.commit();
    wire_cli.conn.flush().unwrap();

    harness.pump_server();
    let emitted: Vec<_> = harness.rx.try_iter().collect();
    assert!(
        !emitted.iter().any(|msg| matches!(
            msg,
            SendType::RawBuffer(_)
                | SendType::Object(Request::Surface(SurfaceRequest {
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                }))
        )),
        "rejected wire commit must not emit RawBuffer or Commit messages: {emitted:?}"
    );
    if let Some(guard) = wire_cli.conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = wire_cli.queue.dispatch_pending(&mut wire_cli.data);
    let wire_err = wire_cli
        .conn
        .protocol_error()
        .expect("wire client must receive wl_shm::Error::InvalidStride protocol error");
    assert_eq!(wire_err.code, wl_shm::Error::InvalidStride as u32);
    assert_eq!(wire_err.object_interface, "wl_buffer");
}

#[test]
#[cfg_attr(miri, ignore)]
fn commit_impl_clears_buffer_without_panicking_on_bad_map() {
    let mut harness = ShmTestHarness::new();
    let mut cli = harness.connect_client();

    let surface = cli.compositor().create_surface(&cli.qh, ());
    surface.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.rx.try_iter().count();
    let server_surface = harness.sole_surface();

    let fd = create_memfd(4096, true);
    let pool = cli.shm().create_pool(fd.as_fd(), 4096, &cli.qh, ());
    let buf = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Xrgb8888, &cli.qh, ());
    surface.attach(Some(&buf), 0, 0);
    harness.roundtrip(&mut cli);
    let pending_buf = compositor::with_states(&server_surface, |data| {
        data.cached_state
            .get::<SurfaceAttributes>()
            .pending()
            .buffer
            .take()
    });
    assert!(
        matches!(pending_buf, Some(SmithayBufferAssignment::NewBuffer(_))),
        "expected attached wl_buffer in pending surface attributes"
    );

    fcntl::fcntl(&fd, FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_FUTURE_WRITE)).unwrap();
    pool.resize(8192);
    cli.conn.flush().unwrap();
    harness
        .display
        .dispatch_clients(&mut harness.state)
        .unwrap();
    let _ = harness.rx.try_iter().count();

    let err = compositor::with_states(&server_surface, |surface_data| {
        surface_data
            .cached_state
            .get::<SurfaceAttributes>()
            .current()
            .buffer = pending_buf;
        commit_impl(
            &server_surface,
            surface_data,
            &mut harness.state,
            false,
            None,
            Vec::new(),
            false,
        )
    })
    .expect_err("commit_impl with nullified shm pool map must return Err(BadMap)");
    assert!(
        err.chain().any(|cause| matches!(
            cause.downcast_ref::<BufferAccessError>(),
            Some(BufferAccessError::BadMap)
        )),
        "expected BufferAccessError::BadMap in error chain, got: {err:#}"
    );

    let buffer_cleared = compositor::with_states(&server_surface, |data| {
        data.cached_state
            .get::<SurfaceAttributes>()
            .current()
            .buffer
            .is_none()
    });
    assert!(
        buffer_cleared,
        "BadMap commit must clear surface_attributes.buffer without panicking"
    );
    assert!(
        harness.rx.try_iter().next().is_none(),
        "BadMap commit must not emit RawBuffer or Commit messages"
    );
}

#[derive(Debug, Eq, PartialEq)]
enum ClientConfigureEvent {
    Decoration(zxdg_toplevel_decoration_v1::Mode),
    Toplevel {
        width: i32,
        height: i32,
        maximized: bool,
        fullscreen: bool,
        activated: bool,
        resizing: bool,
        suspended: bool,
    },
    SurfaceConfigure,
}

#[derive(Default)]
struct FullClient {
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    subcompositor: Option<wl_subcompositor::WlSubcompositor>,
    seat: Option<wl_seat::WlSeat>,
    viewporter: Option<wp_viewporter::WpViewporter>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    xdg_deco_mgr: Option<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>,
    kde_deco_mgr: Option<org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager>,
    output_names: HashMap<u32, String>,
    removed_globals: Vec<u32>,
    surface_enters: Vec<(u32, u32)>,
    surface_leaves: Vec<(u32, u32)>,
    toplevel_configures: Vec<(u32, i32, i32)>,
    toplevel_closes: Vec<u32>,
    popup_configures: Vec<(u32, i32, i32, i32, i32)>,
    configures: Vec<ClientConfigureEvent>,
}

impl FullClient {
    fn clear_xdg_events(&mut self) {
        self.toplevel_configures.clear();
        self.toplevel_closes.clear();
        self.popup_configures.clear();
        self.configures.clear();
    }

    fn clear_output_events(&mut self) {
        self.removed_globals.clear();
        self.surface_enters.clear();
        self.surface_leaves.clear();
    }

    fn output_global_by_name(&self, expected: &str) -> u32 {
        let mut matches = self
            .output_names
            .iter()
            .filter_map(|(&global, name)| (name == expected).then_some(global));
        let global = matches
            .next()
            .unwrap_or_else(|| panic!("Missing wl_output global named {expected:?}."));
        assert!(
            matches.next().is_none(),
            "Duplicate wl_output global named {expected:?}."
        );
        global
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for FullClient {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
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
            } => match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_shm" => {
                    state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_subcompositor" => {
                    state.subcompositor = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_seat" => {
                    state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                },
                "wp_viewporter" => {
                    state.viewporter = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "zxdg_decoration_manager_v1" => {
                    state.xdg_deco_mgr = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "org_kde_kwin_server_decoration_manager" => {
                    state.kde_deco_mgr = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_output" => {
                    let _: wl_output::WlOutput = registry.bind(name, version.min(4), qh, name);
                },
                _ => {},
            },
            wl_registry::Event::GlobalRemove { name } => {
                state.removed_globals.push(name);
                state.output_names.remove(&name);
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_output::WlOutput, u32> for FullClient {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        &global_name: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            state.output_names.insert(global_name, name);
        }
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for FullClient {
    fn event(
        state: &mut Self,
        surface: &wl_surface::WlSurface,
        event: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_surface::Event::Enter { output } => {
                let global_name = *output.data::<u32>().unwrap();
                state
                    .surface_enters
                    .push((surface.id().protocol_id(), global_name));
            },
            wl_surface::Event::Leave { output } => {
                let global_name = *output.data::<u32>().unwrap();
                state
                    .surface_leaves
                    .push((surface.id().protocol_id(), global_name));
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for FullClient {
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

impl Dispatch<xdg_surface::XdgSurface, ()> for FullClient {
    fn event(
        state: &mut Self,
        xdg_surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg_surface.ack_configure(serial);
            state
                .configures
                .push(ClientConfigureEvent::SurfaceConfigure);
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for FullClient {
    fn event(
        state: &mut Self,
        toplevel: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure {
                width,
                height,
                states,
            } => {
                state
                    .toplevel_configures
                    .push((toplevel.id().protocol_id(), width, height));
                let mut maximized = false;
                let mut fullscreen = false;
                let mut activated = false;
                let mut resizing = false;
                let mut suspended = false;
                for &chunk in states.as_chunks::<4>().0 {
                    let raw = u32::from_ne_bytes(chunk);
                    if raw == xdg_toplevel::State::Maximized as u32 {
                        maximized = true;
                    } else if raw == xdg_toplevel::State::Fullscreen as u32 {
                        fullscreen = true;
                    } else if raw == xdg_toplevel::State::Activated as u32 {
                        activated = true;
                    } else if raw == xdg_toplevel::State::Resizing as u32 {
                        resizing = true;
                    } else if raw == xdg_toplevel::State::Suspended as u32 {
                        suspended = true;
                    }
                }
                state.configures.push(ClientConfigureEvent::Toplevel {
                    width,
                    height,
                    maximized,
                    fullscreen,
                    activated,
                    resizing,
                    suspended,
                });
            },
            xdg_toplevel::Event::Close => {
                state.toplevel_closes.push(toplevel.id().protocol_id());
            },
            _ => {},
        }
    }
}

impl Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, ()> for FullClient {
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
            state
                .configures
                .push(ClientConfigureEvent::Decoration(mode));
        }
    }
}

impl Dispatch<xdg_popup::XdgPopup, ()> for FullClient {
    fn event(
        state: &mut Self,
        popup: &xdg_popup::XdgPopup,
        event: xdg_popup::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_popup::Event::Configure {
            x,
            y,
            width,
            height,
        } = event
        {
            state
                .popup_configures
                .push((popup.id().protocol_id(), x, y, width, height));
        }
    }
}

impl Dispatch<wl_buffer::WlBuffer, Arc<AtomicUsize>> for FullClient {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        event: wl_buffer::Event,
        releases: &Arc<AtomicUsize>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_buffer::Event::Release) {
            releases.fetch_add(1, Ordering::AcqRel);
        }
    }
}

delegate_noop!(FullClient: ignore wl_compositor::WlCompositor);
delegate_noop!(FullClient: ignore wl_seat::WlSeat);
delegate_noop!(FullClient: ignore wl_shm::WlShm);
delegate_noop!(FullClient: ignore wl_shm_pool::WlShmPool);
delegate_noop!(FullClient: ignore wl_subcompositor::WlSubcompositor);
delegate_noop!(FullClient: ignore wl_subsurface::WlSubsurface);
delegate_noop!(FullClient: ignore wp_viewporter::WpViewporter);
delegate_noop!(FullClient: ignore wp_viewport::WpViewport);
delegate_noop!(FullClient: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(FullClient: ignore xdg_positioner::XdgPositioner);
delegate_noop!(FullClient: ignore zxdg_decoration_manager_v1::ZxdgDecorationManagerV1);
delegate_noop!(FullClient: ignore org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager);
delegate_noop!(FullClient: ignore org_kde_kwin_server_decoration::OrgKdeKwinServerDecoration);

struct ConnectedClient {
    conn: Connection,
    queue: EventQueue<FullClient>,
    qh: QueueHandle<FullClient>,
    _registry: wl_registry::WlRegistry,
    data: FullClient,
}

impl ConnectedClient {
    fn compositor(&self) -> &wl_compositor::WlCompositor {
        self.data.compositor.as_ref().unwrap()
    }

    fn subcompositor(&self) -> &wl_subcompositor::WlSubcompositor {
        self.data.subcompositor.as_ref().unwrap()
    }

    fn seat(&self) -> &wl_seat::WlSeat {
        self.data.seat.as_ref().unwrap()
    }

    fn viewporter(&self) -> &wp_viewporter::WpViewporter {
        self.data.viewporter.as_ref().unwrap()
    }

    fn xdg_wm_base(&self) -> &xdg_wm_base::XdgWmBase {
        self.data.xdg_wm_base.as_ref().unwrap()
    }

    fn xdg_deco_mgr(&self) -> &zxdg_decoration_manager_v1::ZxdgDecorationManagerV1 {
        self.data.xdg_deco_mgr.as_ref().unwrap()
    }

    fn kde_deco_mgr(
        &self,
    ) -> &org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager {
        self.data.kde_deco_mgr.as_ref().unwrap()
    }

    fn make_positioner(&self) -> xdg_positioner::XdgPositioner {
        let pos = self.xdg_wm_base().create_positioner(&self.qh, ());
        pos.set_size(10, 10);
        pos.set_anchor_rect(0, 0, 10, 10);
        pos
    }

    fn make_shm_buffer(
        &self,
        width: i32,
        height: i32,
        stride: i32,
    ) -> (wl_buffer::WlBuffer, Arc<AtomicUsize>) {
        let byte_len = stride * height;
        let fd = memfd::memfd_create(c"wprs-test-shm", MFdFlags::MFD_CLOEXEC).unwrap();
        unistd::ftruncate(&fd, i64::from(byte_len)).unwrap();
        let pool = self
            .data
            .shm
            .as_ref()
            .unwrap()
            .create_pool(fd.as_fd(), byte_len, &self.qh, ());
        let releases = Arc::new(AtomicUsize::new(0));
        let buf = pool.create_buffer(
            0,
            width,
            height,
            stride,
            wl_shm::Format::Argb8888,
            &self.qh,
            Arc::clone(&releases),
        );
        pool.destroy();
        (buf, releases)
    }

    fn make_1x1_buffer(&self) -> wl_buffer::WlBuffer {
        self.make_shm_buffer(1, 1, 4).0
    }
}

struct ServerHarness {
    display: Display<WprsServerState>,
    event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: Receiver<SendType<Request>>,
}

impl ServerHarness {
    fn new_detached() -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let (serializer, rx) = Serializer::new_test();
        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            true,
            Duration::from_millis(16),
            false,
        )
        .unwrap();
        Self {
            display,
            event_loop,
            state,
            rx,
        }
    }

    fn new() -> Self {
        let mut harness = Self::new_detached();
        harness.state.handle_event(RecvType::Connected);
        let _ = harness.rx.try_iter().count();
        harness
    }

    fn surface_id(&self, surface: &wl_surface::WlSurface) -> WlSurfaceId {
        let protocol_id = surface.id().protocol_id();
        *self
            .state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == protocol_id).then_some(sid))
            .expect("surface not registered in object_map")
    }

    fn connect_client(&mut self) -> ConnectedClient {
        let (srv, cli) = UnixStream::pair().unwrap();
        let writer = self.state.serializer.writer().into_inner();
        self.display
            .handle()
            .insert_client(srv, Arc::new(ClientState::new(writer)))
            .unwrap();
        let conn = Connection::from_socket(cli).unwrap();
        let queue: EventQueue<FullClient> = conn.new_event_queue();
        let qh = queue.handle();
        let registry = conn.display().get_registry(&qh, ());
        let mut connected = ConnectedClient {
            conn,
            queue,
            qh,
            _registry: registry,
            data: FullClient::default(),
        };
        self.roundtrip(&mut connected);
        connected
    }

    fn roundtrip(&mut self, cli: &mut ConnectedClient) {
        roundtrip(
            &mut self.display,
            &mut self.state,
            &cli.conn,
            &mut cli.queue,
            &mut cli.data,
        );
    }

    fn ensure_initial_toplevel_configure(&mut self, cli: &mut ConnectedClient, idx: usize) {
        let toplevel = self.state.xdg_shell_state.toplevel_surfaces()[idx].clone();
        if !toplevel.is_initial_configure_sent() {
            toplevel.send_configure();
            self.roundtrip(cli);
        }
    }

    fn ensure_initial_popup_configure(&mut self, cli: &mut ConnectedClient, idx: usize) {
        let popup = self.state.xdg_shell_state.popup_surfaces()[idx].clone();
        if !popup.is_initial_configure_sent() {
            popup.send_configure().unwrap();
            self.roundtrip(cli);
        }
    }

    fn drain_send_types(&self) -> Vec<SendType<Request>> {
        self.rx.try_iter().collect()
    }

    fn drain_requests(&self) -> Vec<Request> {
        self.rx
            .try_iter()
            .filter_map(|msg| match msg {
                SendType::Object(req) => Some(req),
                SendType::RawBuffer(_) => None,
            })
            .collect()
    }

    fn drain_surface_role_requests(&self) -> Vec<Request> {
        self.drain_requests()
            .into_iter()
            .filter(|req| {
                matches!(
                    req,
                    Request::Surface(_) | Request::Toplevel(_) | Request::Popup(_)
                )
            })
            .collect()
    }

    fn drain_committed_surface_ids(&self) -> Vec<WlSurfaceId> {
        self.drain_requests()
            .into_iter()
            .filter_map(|req| match req {
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                }) => Some(surface.surface),
                _ => None,
            })
            .collect()
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_handle_connect_skips_uncommitted_child_subsurface() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let parent = cli.compositor().create_surface(&cli.qh, ());
    let xdg_surface = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
    let _toplevel = xdg_surface.get_toplevel(&cli.qh, ());
    parent.commit();

    // Attach a child subsurface without committing it so it has no LockedSurfaceState.
    let child = cli.compositor().create_surface(&cli.qh, ());
    let _subsurface = cli
        .subcompositor()
        .get_subsurface(&child, &parent, &cli.qh, ());
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    let parent_id = WlSurfaceId::from_surface(
        harness.state.xdg_shell_state.toplevel_surfaces()[0].wl_surface(),
    );

    harness.state.handle_event(RecvType::Connected);

    assert_eq!(harness.drain_committed_surface_ids(), vec![parent_id]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_kde_decoration_skips_uncommitted_non_toplevel_and_unchanged_surfaces() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let bare_surface = cli.compositor().create_surface(&cli.qh, ());
    let deco = cli.kde_deco_mgr().create(&bare_surface, &cli.qh, ());
    deco.request_mode(org_kde_kwin_server_decoration::Mode::Server);
    deco.release();
    harness.roundtrip(&mut cli);

    assert!(harness.state.object_map.is_empty());

    bare_surface.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.drain_requests().is_empty());

    // Calling KDE decoration requests on a committed non-toplevel must not run
    // `get_surface_z_order` and mint `WlSurfaceId`s on uncommitted child
    // subsurfaces.
    let committed_bare = cli.compositor().create_surface(&cli.qh, ());
    let committed_bare_buf = cli.make_1x1_buffer();
    committed_bare.attach(Some(&committed_bare_buf), 0, 0);
    committed_bare.commit();
    let uncommitted_bare_child = cli.compositor().create_surface(&cli.qh, ());
    let _bare_sub =
        cli.subcompositor()
            .get_subsurface(&uncommitted_bare_child, &committed_bare, &cli.qh, ());
    let committed_bare_deco = cli.kde_deco_mgr().create(&committed_bare, &cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_eq!(harness.drain_committed_surface_ids().len(), 1);

    committed_bare_deco.request_mode(org_kde_kwin_server_decoration::Mode::Server);
    uncommitted_bare_child.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.drain_requests().is_empty());

    // Calling KDE decoration requests with an unchanged mode on a committed
    // toplevel must also avoid running `get_surface_z_order` and minting
    // `WlSurfaceId`s on uncommitted child subsurfaces.
    let parent = cli.compositor().create_surface(&cli.qh, ());
    let parent_xdg = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
    let _parent_tl = parent_xdg.get_toplevel(&cli.qh, ());
    parent.commit();
    let uncommitted_child = cli.compositor().create_surface(&cli.qh, ());
    let _sub = cli
        .subcompositor()
        .get_subsurface(&uncommitted_child, &parent, &cli.qh, ());
    let parent_deco = cli.kde_deco_mgr().create(&parent, &cli.qh, ());
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    // `release()` sets mode to `None`, which is unchanged from initial `None`.
    parent_deco.release();
    uncommitted_child.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.drain_requests().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dead_surface_xdg_requests_do_not_panic_or_leak() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    // Part A: destroy wl_surface before get_toplevel, then send toplevel requests and destroy.
    let dead_tl_surf = cli.compositor().create_surface(&cli.qh, ());
    let dead_tl_xdg = cli
        .xdg_wm_base()
        .get_xdg_surface(&dead_tl_surf, &cli.qh, ());
    harness.roundtrip(&mut cli);
    dead_tl_surf.destroy();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    let dead_tl = dead_tl_xdg.get_toplevel(&cli.qh, ());
    dead_tl.set_maximized();
    dead_tl.set_minimized();
    harness.roundtrip(&mut cli);
    assert!(harness.state.object_map.is_empty());
    assert!(harness.state.toplevel_surfaces.is_empty());

    dead_tl.destroy();
    dead_tl_xdg.destroy();
    harness.roundtrip(&mut cli);

    assert!(harness.state.object_map.is_empty());
    assert!(harness.state.toplevel_surfaces.is_empty());
    let emitted = harness.drain_surface_role_requests();
    assert!(
        emitted.is_empty(),
        "unexpected zombie requests: {emitted:?}"
    );

    // Part B: destroy wl_surface before get_popup, then send reposition and destroy.
    let parent = cli.compositor().create_surface(&cli.qh, ());
    let parent_xdg = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
    let _parent_tl = parent_xdg.get_toplevel(&cli.qh, ());
    parent.commit();
    harness.roundtrip(&mut cli);
    let base_map_len = harness.state.object_map.len();
    assert_eq!(base_map_len, 1);
    let parent_id = *harness.state.object_map.keys().next().unwrap();

    let dead_pop_surf = cli.compositor().create_surface(&cli.qh, ());
    let dead_pop_xdg = cli
        .xdg_wm_base()
        .get_xdg_surface(&dead_pop_surf, &cli.qh, ());
    harness.roundtrip(&mut cli);
    dead_pop_surf.destroy();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    let pos = cli.make_positioner();
    let dead_pop = dead_pop_xdg.get_popup(Some(&parent_xdg), &pos, &cli.qh, ());
    dead_pop.reposition(&pos, 1);
    harness.roundtrip(&mut cli);
    assert_eq!(harness.state.object_map.len(), base_map_len);
    assert!(harness.state.popup_surfaces.is_empty());

    dead_pop.destroy();
    dead_pop_xdg.destroy();
    harness.roundtrip(&mut cli);

    assert_eq!(harness.state.object_map.len(), base_map_len);
    assert!(harness.state.popup_surfaces.is_empty());
    let emitted = harness.drain_surface_role_requests();
    assert!(
        emitted.is_empty(),
        "unexpected zombie requests: {emitted:?}"
    );

    // Part C: destroy live toplevel/popup wl_surface before role object; no zombie wire messages.
    let live_tl_surf = cli.compositor().create_surface(&cli.qh, ());
    let live_tl_xdg = cli
        .xdg_wm_base()
        .get_xdg_surface(&live_tl_surf, &cli.qh, ());
    let live_tl = live_tl_xdg.get_toplevel(&cli.qh, ());
    live_tl_surf.commit();

    let live_pop_surf = cli.compositor().create_surface(&cli.qh, ());
    let live_pop_xdg = cli
        .xdg_wm_base()
        .get_xdg_surface(&live_pop_surf, &cli.qh, ());
    let live_pop = live_pop_xdg.get_popup(Some(&parent_xdg), &pos, &cli.qh, ());
    live_pop_surf.commit();
    harness.roundtrip(&mut cli);
    assert_eq!(harness.state.toplevel_surfaces.len(), 2);
    assert_eq!(harness.state.popup_surfaces.len(), 1);
    let live_tl_id = *harness
        .state
        .object_map
        .iter()
        .find_map(|(id, obj_id)| {
            (*id != parent_id && harness.state.toplevel_surfaces.contains_key(obj_id)).then_some(id)
        })
        .unwrap();
    let live_pop_id = *harness
        .state
        .object_map
        .iter()
        .find_map(|(id, obj_id)| {
            harness
                .state
                .popup_surfaces
                .contains_key(obj_id)
                .then_some(id)
        })
        .unwrap();

    live_tl_surf.destroy();
    live_pop_surf.destroy();
    harness.roundtrip(&mut cli);
    // `surface_destruction_callback` must drop both index entries immediately,
    // before the orphaned role objects are destroyed.
    assert_eq!(harness.state.toplevel_surfaces.len(), 1);
    assert!(harness.state.popup_surfaces.is_empty());
    assert!(harness.state.find_toplevel_surface(parent_id).is_some());
    assert!(harness.state.find_toplevel_surface(live_tl_id).is_none());
    assert!(harness.state.find_popup_surface(live_pop_id).is_none());
    let _ = harness.drain_requests();

    // Reconnecting while orphaned role objects outlive their destroyed
    // `wl_surface`s must not resurrect either dead surface from `XdgShellState`.
    harness.state.handle_event(RecvType::Connected);
    assert_eq!(harness.drain_committed_surface_ids(), vec![parent_id]);

    live_tl.set_maximized();
    live_tl.set_minimized();
    live_tl.destroy();
    live_tl_xdg.destroy();
    live_pop.reposition(&pos, 2);
    live_pop.destroy();
    live_pop_xdg.destroy();
    harness.roundtrip(&mut cli);

    assert_eq!(harness.state.toplevel_surfaces.len(), 1);
    assert!(harness.state.popup_surfaces.is_empty());
    let emitted = harness.drain_surface_role_requests();
    assert!(
        emitted.is_empty(),
        "unexpected zombie requests: {emitted:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dirty_sync_subsurfaces_flush_bufferless_parent_commit() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let parent = cli.compositor().create_surface(&cli.qh, ());
    let xdg_surface = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
    let _toplevel = xdg_surface.get_toplevel(&cli.qh, ());

    let child = cli.compositor().create_surface(&cli.qh, ());
    let _child_sub = cli
        .subcompositor()
        .get_subsurface(&child, &parent, &cli.qh, ());

    let grandchild = cli.compositor().create_surface(&cli.qh, ());
    let grandchild_sub = cli
        .subcompositor()
        .get_subsurface(&grandchild, &child, &cli.qh, ());

    // Frame 1: map the full 3-level tree and drain initial commits.
    grandchild.commit();
    child.commit();
    parent.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    let parent_wl = harness.state.xdg_shell_state.toplevel_surfaces()[0]
        .wl_surface()
        .clone();
    let child_wl = compositor::get_children(&parent_wl).pop().unwrap();
    let grandchild_wl = compositor::get_children(&child_wl).pop().unwrap();
    let parent_id = WlSurfaceId::from_surface(&parent_wl);
    let child_id = WlSurfaceId::from_surface(&child_wl);
    let grandchild_id = WlSurfaceId::from_surface(&grandchild_wl);

    assert!(
        !harness
            .state
            .session_mut()
            .sync_tree
            .is_dirty_sync(child_id)
    );
    assert!(
        !harness
            .state
            .session_mut()
            .sync_tree
            .is_dirty_sync(grandchild_id)
    );

    // Frame 2: dirty sync child forces unchanged bufferless parent commit.
    child.set_buffer_scale(2);
    child.commit();
    parent.commit();
    harness.roundtrip(&mut cli);
    assert_eq!(
        harness.drain_committed_surface_ids(),
        vec![child_id, parent_id]
    );
    assert!(
        !harness
            .state
            .session_mut()
            .sync_tree
            .is_dirty_sync(child_id)
    );

    // Frame 3: clean unchanged bufferless parent commit is deduplicated.
    parent.commit();
    harness.roundtrip(&mut cli);
    assert!(harness.drain_committed_surface_ids().is_empty());

    // Frame 4: dirty sync grandchild forces bufferless parent commit without
    // re-sending the unchanged intermediate sync child.
    grandchild.set_buffer_scale(2);
    grandchild.commit();
    parent.commit();
    harness.roundtrip(&mut cli);
    assert_eq!(
        harness.drain_committed_surface_ids(),
        vec![grandchild_id, parent_id]
    );
    assert!(
        !harness
            .state
            .session_mut()
            .sync_tree
            .is_dirty_sync(grandchild_id)
    );

    // Frame 5: destroying grandchild's wl_subsurface after its commit was
    // already merged into child's pending transaction resets Smithay's sync
    // flag to true while clearing parent; committing parent applies
    // grandchild without leaking a dirty_sync mark for the detached surface.
    grandchild.set_buffer_scale(3);
    grandchild.commit();
    child.commit();
    grandchild_sub.destroy();
    parent.commit();
    harness.roundtrip(&mut cli);
    assert_eq!(
        harness.drain_committed_surface_ids(),
        vec![grandchild_id, child_id, parent_id]
    );
    assert!(
        !harness
            .state
            .session_mut()
            .sync_tree
            .is_dirty_sync(grandchild_id)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_indexed_xdg_shell_lookups_track_create_destroy_and_reuse() {
    let mut harness = ServerHarness::new();
    assert!(harness.state.seat.get_keyboard().is_some());
    assert!(harness.state.seat.get_pointer().is_some());
    let mut cli = harness.connect_client();

    // Unknown surface IDs return None.
    let unknown_id = WlSurfaceId(999_999);
    assert!(harness.state.find_toplevel_surface(unknown_id).is_none());
    assert!(harness.state.find_popup_surface(unknown_id).is_none());

    // Creating an xdg_toplevel indexes it immediately (before commit).
    let tl_surf = cli.compositor().create_surface(&cli.qh, ());
    let tl_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
    let tl = tl_xdg.get_toplevel(&cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_eq!(harness.state.toplevel_surfaces.len(), 1);
    let tl_id = *harness.state.object_map.keys().next().unwrap();
    let tl_handle = harness.state.find_toplevel_surface(tl_id).unwrap();
    assert!(harness.state.find_popup_surface(tl_id).is_none());

    // Initial commit marks the toplevel committed in the active session so
    // host Configure and Close events are delivered.
    tl_surf.commit();
    harness.roundtrip(&mut cli);

    // Creating a reactive popup indexes it cleanly; ack + mapped buffer commit
    // enables reactive configures in Smithay (`PopupSurface::send_configure`).
    let pos = cli.make_positioner();
    pos.set_reactive();
    let pop_surf = cli.compositor().create_surface(&cli.qh, ());
    let pop_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
    let pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &cli.qh, ());
    harness.roundtrip(&mut cli);
    let pop_buf = cli.make_1x1_buffer();
    pop_surf.attach(Some(&pop_buf), 0, 0);
    pop_surf.commit();
    harness.roundtrip(&mut cli);
    assert_eq!(harness.state.popup_surfaces.len(), 1);
    let pop_id = *harness
        .state
        .object_map
        .keys()
        .find(|&&id| id != tl_id)
        .unwrap();
    let pop_handle = harness.state.find_popup_surface(pop_id).unwrap();

    // Dispatch client_handlers.rs xdg events for live surfaces and verify delivery.
    cli.data.clear_xdg_events();
    let make_toplevel_configure = |surface_id| {
        RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id,
                new_size: (NonZeroU32::new(640), NonZeroU32::new(480)).into(),
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: WindowState::EMPTY,
            },
        )))
    };
    let make_toplevel_close = |surface_id| {
        RecvType::Object(Event::Toplevel(ToplevelEvent::Close(ToplevelClose {
            surface_id,
        })))
    };
    let make_popup_configure = |surface_id| {
        RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
            surface_id,
            position: (12, 34).into(),
            width: 120,
            height: 60,
            kind: PopupConfigureKind::Reactive,
        })))
    };

    harness.state.handle_event(make_toplevel_configure(tl_id));
    harness.state.handle_event(make_toplevel_close(tl_id));
    harness.state.handle_event(make_popup_configure(pop_id));
    harness.roundtrip(&mut cli);
    assert_eq!(
        cli.data.toplevel_configures,
        vec![(tl.id().protocol_id(), 640, 480)]
    );
    assert_eq!(cli.data.toplevel_closes, vec![tl.id().protocol_id()]);
    assert_eq!(
        cli.data.popup_configures,
        vec![(pop.id().protocol_id(), 12, 34, 120, 60)]
    );

    // Unknown surface IDs produce no wire events.
    cli.data.clear_xdg_events();
    harness
        .state
        .handle_event(make_toplevel_configure(unknown_id));
    harness.state.handle_event(make_toplevel_close(unknown_id));
    harness.state.handle_event(make_popup_configure(unknown_id));
    harness.roundtrip(&mut cli);
    assert!(cli.data.toplevel_configures.is_empty());
    assert!(cli.data.toplevel_closes.is_empty());
    assert!(cli.data.popup_configures.is_empty());

    // Role-only destroy (keeping wl_surface alive) removes index entries via *_destroyed.
    pop.destroy();
    pop_xdg.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.state.object_map.contains_key(&pop_id));
    assert!(harness.state.popup_surfaces.is_empty());
    assert!(harness.state.find_popup_surface(pop_id).is_none());

    cli.data.clear_xdg_events();
    harness.state.handle_event(make_popup_configure(pop_id));
    harness.roundtrip(&mut cli);
    assert!(cli.data.popup_configures.is_empty());

    tl.destroy();
    tl_xdg.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.state.object_map.contains_key(&tl_id));
    assert!(harness.state.toplevel_surfaces.is_empty());
    assert!(harness.state.find_toplevel_surface(tl_id).is_none());

    cli.data.clear_xdg_events();
    harness.state.handle_event(make_toplevel_configure(tl_id));
    harness.state.handle_event(make_toplevel_close(tl_id));
    harness.roundtrip(&mut cli);
    assert!(cli.data.toplevel_configures.is_empty());
    assert!(cli.data.toplevel_closes.is_empty());

    // Re-roling the surviving wl_surfaces installs distinct live handles under the same IDs.
    let tl_reused_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
    let tl_reused = tl_reused_xdg.get_toplevel(&cli.qh, ());
    let pop_reused_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
    let pop_reused = pop_reused_xdg.get_popup(Some(&tl_reused_xdg), &pos, &cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_eq!(harness.state.toplevel_surfaces.len(), 1);
    assert_eq!(harness.state.popup_surfaces.len(), 1);
    let tl_reused_handle = harness.state.find_toplevel_surface(tl_id).unwrap();
    let pop_reused_handle = harness.state.find_popup_surface(pop_id).unwrap();
    assert_ne!(tl_reused_handle.xdg_toplevel(), tl_handle.xdg_toplevel());
    assert_eq!(
        tl_reused_handle.xdg_toplevel().id().protocol_id(),
        tl_reused.id().protocol_id()
    );
    assert_ne!(pop_reused_handle.xdg_popup(), pop_handle.xdg_popup());
    assert_eq!(
        pop_reused_handle.xdg_popup().id().protocol_id(),
        pop_reused.id().protocol_id()
    );

    // Stale in-flight host Configure and Close events for the previous toplevel
    // must be dropped while the reused toplevel has not yet committed.
    cli.data.clear_xdg_events();
    harness.state.handle_event(make_toplevel_configure(tl_id));
    harness.state.handle_event(make_toplevel_close(tl_id));
    harness.roundtrip(&mut cli);
    assert!(cli.data.toplevel_configures.is_empty());
    assert!(cli.data.toplevel_closes.is_empty());
    assert!(!tl_reused_handle.is_initial_configure_sent());

    // Once the reused toplevel performs its initial commit, host events deliver.
    tl_surf.commit();
    harness.roundtrip(&mut cli);
    harness.state.handle_event(make_toplevel_configure(tl_id));
    harness.state.handle_event(make_toplevel_close(tl_id));
    harness.roundtrip(&mut cli);
    assert_eq!(
        cli.data.toplevel_configures,
        vec![(tl_reused.id().protocol_id(), 640, 480)]
    );
    assert_eq!(cli.data.toplevel_closes, vec![tl_reused.id().protocol_id()]);

    // Duplicate same-role xdg_surfaces on one wl_surface keep the oldest handle,
    // ignore non-indexed destroys, and backfill on indexed destroy (popups).
    let pop_dup_b_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
    let pop_dup_b = pop_dup_b_xdg.get_popup(Some(&tl_reused_xdg), &pos, &cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_eq!(
        harness
            .state
            .find_popup_surface(pop_id)
            .unwrap()
            .xdg_popup(),
        pop_reused_handle.xdg_popup()
    );
    pop_dup_b.destroy();
    pop_dup_b_xdg.destroy();
    harness.roundtrip(&mut cli);
    assert_eq!(
        harness
            .state
            .find_popup_surface(pop_id)
            .unwrap()
            .xdg_popup(),
        pop_reused_handle.xdg_popup()
    );
    let pop_dup_c_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
    let pop_dup_c = pop_dup_c_xdg.get_popup(Some(&tl_reused_xdg), &pos, &cli.qh, ());
    harness.roundtrip(&mut cli);
    pop_reused.destroy();
    pop_reused_xdg.destroy();
    harness.roundtrip(&mut cli);
    let pop_promoted_handle = harness.state.find_popup_surface(pop_id).unwrap();
    assert_ne!(
        pop_promoted_handle.xdg_popup(),
        pop_reused_handle.xdg_popup()
    );
    assert_eq!(
        pop_promoted_handle.xdg_popup().id().protocol_id(),
        pop_dup_c.id().protocol_id()
    );
    pop_dup_c.destroy();
    pop_dup_c_xdg.destroy();
    pop_surf.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.state.popup_surfaces.is_empty());
    assert!(harness.state.find_popup_surface(pop_id).is_none());

    // Same duplicate-role oldest-wins, identity-guard, and backfill checks for toplevels.
    let tl_dup_b_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
    let tl_dup_b = tl_dup_b_xdg.get_toplevel(&cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_eq!(
        harness
            .state
            .find_toplevel_surface(tl_id)
            .unwrap()
            .xdg_toplevel(),
        tl_reused_handle.xdg_toplevel()
    );
    tl_dup_b.destroy();
    tl_dup_b_xdg.destroy();
    harness.roundtrip(&mut cli);
    assert_eq!(
        harness
            .state
            .find_toplevel_surface(tl_id)
            .unwrap()
            .xdg_toplevel(),
        tl_reused_handle.xdg_toplevel()
    );
    let tl_dup_c_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
    let tl_dup_c = tl_dup_c_xdg.get_toplevel(&cli.qh, ());
    harness.roundtrip(&mut cli);
    tl_reused.destroy();
    tl_reused_xdg.destroy();
    harness.roundtrip(&mut cli);
    let tl_promoted_handle = harness.state.find_toplevel_surface(tl_id).unwrap();
    assert_ne!(
        tl_promoted_handle.xdg_toplevel(),
        tl_reused_handle.xdg_toplevel()
    );
    assert_eq!(
        tl_promoted_handle.xdg_toplevel().id().protocol_id(),
        tl_dup_c.id().protocol_id()
    );
    tl_dup_c.destroy();
    tl_dup_c_xdg.destroy();
    tl_surf.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.state.toplevel_surfaces.is_empty());
    assert!(harness.state.find_toplevel_surface(tl_id).is_none());

    // Creating a fresh wl_surface allocates a new WlSurfaceId and resolves cleanly.
    let tl2_surf = cli.compositor().create_surface(&cli.qh, ());
    let tl2_xdg = cli.xdg_wm_base().get_xdg_surface(&tl2_surf, &cli.qh, ());
    let _tl2 = tl2_xdg.get_toplevel(&cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_eq!(harness.state.toplevel_surfaces.len(), 1);
    let tl2_id = *harness.state.object_map.keys().next().unwrap();
    assert_ne!(tl2_id, tl_id);
    assert!(harness.state.find_toplevel_surface(tl2_id).is_some());
    assert!(harness.state.find_toplevel_surface(tl_id).is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_move_and_resize_serial_lookup_is_nondestructive() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let surf = cli.compositor().create_surface(&cli.qh, ());
    let xdg = cli.xdg_wm_base().get_xdg_surface(&surf, &cli.qh, ());
    let tl = xdg.get_toplevel(&cli.qh, ());
    surf.commit();
    harness.roundtrip(&mut cli);

    let server_serial = harness.state.session_mut().serial_map.insert(777);
    let known_serial = u32::from(server_serial);
    let unknown_serial = known_serial.wrapping_add(1);
    let _ = harness.drain_requests();

    tl._move(cli.seat(), known_serial);
    tl.resize(
        cli.seat(),
        known_serial,
        xdg_toplevel::ResizeEdge::BottomRight,
    );
    // Reusing the serial after resize verifies resize_request is also non-destructive.
    tl._move(cli.seat(), known_serial);
    tl._move(cli.seat(), unknown_serial);
    tl.resize(
        cli.seat(),
        unknown_serial,
        xdg_toplevel::ResizeEdge::BottomRight,
    );
    harness.roundtrip(&mut cli);

    let payloads: Vec<ToplevelRequestPayload> = harness
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Toplevel(req) => Some(req.payload),
            _ => None,
        })
        .collect();
    assert_eq!(
        payloads,
        vec![
            ToplevelRequestPayload::Move(Move { serial: 777 }),
            ToplevelRequestPayload::Resize(Resize {
                serial: 777,
                edge: xdg_toplevel::ResizeEdge::BottomRight.into(),
            }),
            ToplevelRequestPayload::Move(Move { serial: 777 }),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_decoration_destroyed_emits_single_atomic_commit() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let surf = cli.compositor().create_surface(&cli.qh, ());
    let xdg = cli.xdg_wm_base().get_xdg_surface(&surf, &cli.qh, ());
    let tl = xdg.get_toplevel(&cli.qh, ());
    let dec = cli.xdg_deco_mgr().get_toplevel_decoration(&tl, &cli.qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    surf.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    // `zxdg_toplevel_decoration_v1.destroy` is double-buffered and runs in
    // Smithay's `post_commit_hook` right before `commit_impl`: it must fold
    // into the single atomic commit alongside co-committed geometry instead of
    // emitting an early synthetic commit.
    dec.destroy();
    xdg.set_window_geometry(1, 2, 30, 40);
    surf.commit();
    harness.roundtrip(&mut cli);

    let commits: Vec<_> = harness
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) => Some(st),
            _ => None,
        })
        .collect();
    assert_eq!(commits.len(), 1);
    assert!(matches!(
        &commits[0].role,
        Some(Role::XdgToplevel(tl_state)) if tl_state.decoration_mode == Some(DecorationMode::Client)
    ));
    assert_eq!(
        commits[0]
            .xdg_surface_state
            .as_ref()
            .and_then(|s| s.window_geometry),
        Some(Rectangle {
            loc: Point { x: 1, y: 2 },
            size: Size { w: 30, h: 40 },
        })
    );

    // Pin `tracked.dirty = true` in `decoration_destroyed`: a standalone
    // bufferless `dec.destroy(); surf.commit();` with no other state change
    // must still bypass deduplication and emit a single `DecorationMode::Client`
    // commit.
    let dec2 = cli.xdg_deco_mgr().get_toplevel_decoration(&tl, &cli.qh, ());
    dec2.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    surf.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    dec2.destroy();
    surf.commit();
    harness.roundtrip(&mut cli);
    let standalone_commits: Vec<_> = harness
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) => Some(st),
            _ => None,
        })
        .collect();
    assert_eq!(standalone_commits.len(), 1);
    assert!(matches!(
        &standalone_commits[0].role,
        Some(Role::XdgToplevel(tl_state)) if tl_state.decoration_mode == Some(DecorationMode::Client)
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_popup_committed_state_gating_and_reuse() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let parent_surf = cli.compositor().create_surface(&cli.qh, ());
    let parent_xdg = cli.xdg_wm_base().get_xdg_surface(&parent_surf, &cli.qh, ());
    let _parent_tl = parent_xdg.get_toplevel(&cli.qh, ());
    parent_surf.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();
    let parent_id = WlSurfaceId::from_surface(
        harness.state.xdg_shell_state.toplevel_surfaces()[0].wl_surface(),
    );

    // 1. Pre-commit `popup.reposition()` must not emit a wire commit, and the
    // uncommitted popup must be skipped by reconnect sync; its initial commit
    // must deliver the updated positioner.
    let popup_surf = cli.compositor().create_surface(&cli.qh, ());
    let popup_xdg = cli.xdg_wm_base().get_xdg_surface(&popup_surf, &cli.qh, ());
    let pos1 = cli.make_positioner();
    let popup = popup_xdg.get_popup(Some(&parent_xdg), &pos1, &cli.qh, ());
    pos1.destroy();

    let pos2 = cli.xdg_wm_base().create_positioner(&cli.qh, ());
    pos2.set_size(42, 24);
    pos2.set_anchor_rect(0, 0, 10, 10);
    popup.reposition(&pos2, 7);
    pos2.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.drain_requests().is_empty());

    harness.state.handle_event(RecvType::Connected);
    assert_eq!(harness.drain_committed_surface_ids(), vec![parent_id]);

    popup_surf.commit();
    harness.roundtrip(&mut cli);
    let popup_id =
        WlSurfaceId::from_surface(harness.state.xdg_shell_state.popup_surfaces()[0].wl_surface());
    let init_commits: Vec<_> = harness
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) => Some((surface.surface, st)),
            _ => None,
        })
        .collect();
    assert_eq!(init_commits.len(), 1);
    assert_eq!(init_commits[0].0, popup_id);
    assert!(matches!(
        &init_commits[0].1.role,
        Some(Role::XdgPopup(ps)) if ps.positioner.width == 42 && ps.positioner.height == 24
    ));

    // 2. Destroying an uncommitted popup must not emit `PopupRequestPayload::Destroyed`.
    let uncomm_surf = cli.compositor().create_surface(&cli.qh, ());
    let uncomm_xdg = cli.xdg_wm_base().get_xdg_surface(&uncomm_surf, &cli.qh, ());
    let pos3 = cli.make_positioner();
    let uncomm_popup = uncomm_xdg.get_popup(Some(&parent_xdg), &pos3, &cli.qh, ());
    pos3.destroy();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    uncomm_popup.destroy();
    uncomm_xdg.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.drain_requests().is_empty());

    // 3. Destroying a committed popup emits `PopupRequestPayload::Destroyed`,
    // and reusing its `wl_surface` for a new popup forwards the new initial
    // bufferless commit.
    popup.destroy();
    popup_xdg.destroy();
    harness.roundtrip(&mut cli);
    let destroy_reqs = harness.drain_requests();
    assert_eq!(destroy_reqs.len(), 1);
    assert!(matches!(
        &destroy_reqs[0],
        Request::Popup(PopupRequest {
            surface,
            payload: PopupRequestPayload::Destroyed,
        }) if surface.surface == popup_id
    ));

    let reused_xdg = cli.xdg_wm_base().get_xdg_surface(&popup_surf, &cli.qh, ());
    let pos4 = cli.make_positioner();
    let reused_popup = reused_xdg.get_popup(Some(&parent_xdg), &pos4, &cli.qh, ());
    pos4.destroy();
    let pos5 = cli.xdg_wm_base().create_positioner(&cli.qh, ());
    pos5.set_size(64, 32);
    pos5.set_anchor_rect(0, 0, 10, 10);
    reused_popup.reposition(&pos5, 8);
    pos5.destroy();
    harness.roundtrip(&mut cli);
    assert!(harness.drain_requests().is_empty());

    popup_surf.commit();
    harness.roundtrip(&mut cli);

    let reused_commits: Vec<_> = harness
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) => Some((surface.surface, st)),
            _ => None,
        })
        .collect();
    assert_eq!(reused_commits.len(), 1);
    assert_eq!(reused_commits[0].0, popup_id);
    assert!(matches!(
        &reused_commits[0].1.role,
        Some(Role::XdgPopup(ps)) if ps.positioner.width == 64 && ps.positioner.height == 32
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_reconnect_marks_synced_toplevel_committed() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let surf = cli.compositor().create_surface(&cli.qh, ());
    let xdg = cli.xdg_wm_base().get_xdg_surface(&surf, &cli.qh, ());
    let tl = xdg.get_toplevel(&cli.qh, ());
    surf.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();
    let surface_id = WlSurfaceId::from_surface(
        harness.state.xdg_shell_state.toplevel_surfaces()[0].wl_surface(),
    );

    harness.state.handle_event(RecvType::Connected);
    assert_eq!(harness.drain_committed_surface_ids(), vec![surface_id]);

    tl.set_maximized();
    harness.roundtrip(&mut cli);
    let reqs = harness.drain_requests();
    assert_eq!(reqs.len(), 1);
    assert!(matches!(
        &reqs[0],
        Request::Toplevel(req)
            if req.surface.surface == surface_id
                && matches!(req.payload, ToplevelRequestPayload::SetMaximized)
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_attach_null_without_prior_buffer_not_treated_as_unmap() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    // 1. Initial `attach(NULL) + commit()` on toplevel and popup must emit
    // `Commit(buffer: None)` (never `BufferAssignment::Removed`) and stay
    // syncable on reconnect.
    let tl_surf = cli.compositor().create_surface(&cli.qh, ());
    let tl_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
    let _tl = tl_xdg.get_toplevel(&cli.qh, ());
    tl_surf.attach(None, 0, 0);
    tl_surf.commit();
    harness.roundtrip(&mut cli);

    let tl_id = WlSurfaceId::from_surface(
        harness.state.xdg_shell_state.toplevel_surfaces()[0].wl_surface(),
    );
    let init_tl = harness.drain_requests();
    assert_eq!(init_tl.len(), 1);
    assert!(matches!(
        &init_tl[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == tl_id && st.buffer.is_none()
    ));

    let pop_surf = cli.compositor().create_surface(&cli.qh, ());
    let pop_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
    let pos = cli.make_positioner();
    let _pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &cli.qh, ());
    pos.destroy();
    pop_surf.attach(None, 0, 0);
    pop_surf.commit();
    harness.roundtrip(&mut cli);

    let pop_id =
        WlSurfaceId::from_surface(harness.state.xdg_shell_state.popup_surfaces()[0].wl_surface());
    let init_pop = harness.drain_requests();
    assert_eq!(init_pop.len(), 1);
    assert!(matches!(
        &init_pop[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == pop_id && st.buffer.is_none()
    ));

    // Reconnect syncs both committed surfaces.
    harness.state.handle_event(RecvType::Connected);
    assert_eq!(harness.drain_committed_surface_ids(), vec![tl_id, pop_id]);

    // 2. Post-configure pre-draw `attach(NULL) + commit()` with updated
    // geometry still emits `Commit(buffer: None)` (never `Removed`) on both
    // toplevel and popup.
    harness.ensure_initial_toplevel_configure(&mut cli, 0);
    harness.ensure_initial_popup_configure(&mut cli, 0);
    tl_xdg.set_window_geometry(0, 0, 100, 80);
    tl_surf.attach(None, 0, 0);
    tl_surf.commit();
    pop_xdg.set_window_geometry(0, 0, 10, 10);
    pop_surf.attach(None, 0, 0);
    pop_surf.commit();
    harness.roundtrip(&mut cli);
    let pre_draw = harness.drain_requests();
    assert_eq!(pre_draw.len(), 2);
    assert!(matches!(
        &pre_draw[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == tl_id && st.buffer.is_none()
    ));
    assert!(matches!(
        &pre_draw[1],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == pop_id && st.buffer.is_none()
    ));

    // 3. After mapping and genuinely unmapping via `attach(NULL)`, a subsequent
    // toplevel remap `attach(NULL) + commit()` must emit `Commit(buffer: None)`
    // (not `Removed`).
    let tl_buf = cli.make_1x1_buffer();
    let pop_buf = cli.make_1x1_buffer();
    tl_surf.attach(Some(&tl_buf), 0, 0);
    tl_surf.commit();
    pop_surf.attach(Some(&pop_buf), 0, 0);
    pop_surf.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    tl_surf.attach(None, 0, 0);
    tl_surf.commit();
    pop_surf.attach(None, 0, 0);
    pop_surf.commit();
    harness.roundtrip(&mut cli);
    let real_unmaps = harness.drain_requests();
    assert_eq!(real_unmaps.len(), 2);
    assert!(matches!(
        &real_unmaps[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == tl_id
            && st.buffer == Some(BufferAssignment::Removed)
            && st
                .xdg_surface_state
                .as_ref()
                .and_then(|s| s.window_geometry)
                .is_none()
    ));
    assert!(matches!(
        &real_unmaps[1],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == pop_id
            && st.buffer == Some(BufferAssignment::Removed)
            && st
                .xdg_surface_state
                .as_ref()
                .and_then(|s| s.window_geometry)
                .is_none()
    ));

    tl_surf.attach(None, 0, 0);
    tl_surf.commit();
    harness.roundtrip(&mut cli);
    let remap_null = harness.drain_requests();
    assert_eq!(remap_null.len(), 1);
    assert!(matches!(
        &remap_null[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == tl_id
            && st.buffer.is_none()
            && st
                .xdg_surface_state
                .as_ref()
                .and_then(|s| s.window_geometry)
                .is_none()
    ));

    // 4. An unmap commit carrying a distinct `set_window_geometry(g2)` must
    // clear both current and pending cached geometry so a subsequent remap
    // without `set_window_geometry` emits `window_geometry == None`.
    harness.ensure_initial_toplevel_configure(&mut cli, 0);
    let tl_buf2 = cli.make_1x1_buffer();
    tl_xdg.set_window_geometry(1, 2, 120, 90);
    tl_surf.attach(Some(&tl_buf2), 0, 0);
    tl_surf.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    tl_xdg.set_window_geometry(3, 4, 200, 150);
    tl_surf.attach(None, 0, 0);
    tl_surf.commit();
    harness.roundtrip(&mut cli);
    let unmap_with_new_geom = harness.drain_requests();
    assert_eq!(unmap_with_new_geom.len(), 1);
    assert!(matches!(
        &unmap_with_new_geom[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == tl_id
            && st.buffer == Some(BufferAssignment::Removed)
            && st
                .xdg_surface_state
                .as_ref()
                .and_then(|s| s.window_geometry)
                .is_none()
    ));

    tl_surf.commit();
    harness.roundtrip(&mut cli);
    let remap_without_geom = harness.drain_requests();
    assert_eq!(remap_without_geom.len(), 1);
    assert!(matches!(
        &remap_without_geom[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == tl_id
            && st.buffer.is_none()
            && st
                .xdg_surface_state
                .as_ref()
                .and_then(|s| s.window_geometry)
                .is_none()
    ));

    harness.ensure_initial_toplevel_configure(&mut cli, 0);
    let tl_buf3 = cli.make_1x1_buffer();
    tl_surf.attach(Some(&tl_buf3), 0, 0);
    tl_surf.commit();
    harness.roundtrip(&mut cli);
    let remapped_buf_commit = harness.drain_requests();
    assert_eq!(remapped_buf_commit.len(), 1);
    assert!(matches!(
        &remapped_buf_commit[0],
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == tl_id
            && st
                .xdg_surface_state
                .as_ref()
                .and_then(|s| s.window_geometry)
                .is_none()
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_destroy_clears_buffer_on_reused_wl_surface() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let tl_surf = cli.compositor().create_surface(&cli.qh, ());
    let tl_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
    let tl = tl_xdg.get_toplevel(&cli.qh, ());
    tl_surf.commit();
    harness.roundtrip(&mut cli);
    harness.ensure_initial_toplevel_configure(&mut cli, 0);
    let (tl_buf, tl_rel) = cli.make_shm_buffer(1, 1, 4);
    tl_surf.attach(Some(&tl_buf), 0, 0);
    tl_surf.commit();
    harness.roundtrip(&mut cli);
    assert_eq!(tl_rel.load(Ordering::Acquire), 0);

    let pop_surf = cli.compositor().create_surface(&cli.qh, ());
    let pop_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
    let pos1 = cli.make_positioner();
    let pop = pop_xdg.get_popup(Some(&tl_xdg), &pos1, &cli.qh, ());
    pos1.destroy();
    pop_surf.commit();
    harness.roundtrip(&mut cli);
    harness.ensure_initial_popup_configure(&mut cli, 0);
    let (pop_buf, pop_rel) = cli.make_shm_buffer(1, 1, 4);
    pop_surf.attach(Some(&pop_buf), 0, 0);
    pop_surf.commit();
    harness.roundtrip(&mut cli);
    assert_eq!(pop_rel.load(Ordering::Acquire), 0);
    let _ = harness.drain_send_types();

    let tl_id = WlSurfaceId::from_surface(
        harness.state.xdg_shell_state.toplevel_surfaces()[0].wl_surface(),
    );
    let pop_id =
        WlSurfaceId::from_surface(harness.state.xdg_shell_state.popup_surfaces()[0].wl_surface());

    // Destroy both shell roles WITHOUT `attach(NULL)` (valid Hide() -> Show()
    // pattern): both committed `wl_buffer`s must be released immediately, and
    // reusing both `wl_surface`s with bufferless initial commits must not
    // replay stale pre-destroy buffers.
    pop.destroy();
    pop_xdg.destroy();
    tl.destroy();
    tl_xdg.destroy();
    harness.roundtrip(&mut cli);
    assert_eq!(tl_rel.load(Ordering::Acquire), 1);
    assert_eq!(pop_rel.load(Ordering::Acquire), 1);
    let _ = harness.drain_send_types();

    let tl_xdg2 = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
    let _tl2 = tl_xdg2.get_toplevel(&cli.qh, ());
    tl_surf.commit();
    harness.roundtrip(&mut cli);

    let pop_xdg2 = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
    let pos2 = cli.make_positioner();
    let _pop2 = pop_xdg2.get_popup(Some(&tl_xdg2), &pos2, &cli.qh, ());
    pos2.destroy();
    pop_surf.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_send_types();

    // Reconnect `sync_surface_tree` must NOT replay any stale pre-destroy
    // `RawBuffer` for either reused surface.
    harness.state.handle_event(RecvType::Connected);
    let synced = harness.drain_send_types();
    assert!(
        !synced
            .iter()
            .any(|msg| matches!(msg, SendType::RawBuffer(_))),
        "Reconnect must not replay stale pre-destroy RawBuffer: {synced:?}"
    );
    let commits: Vec<_> = synced
        .into_iter()
        .filter_map(|msg| match msg {
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) => Some((surface.surface, st.buffer)),
            _ => None,
        })
        .collect();
    assert_eq!(commits, vec![(tl_id, None), (pop_id, None)]);
}

fn test_output_info(id: u32, name: &str) -> OutputInfo {
    OutputInfo {
        id,
        model: "TestModel".to_string(),
        make: "TestMake".to_string(),
        location: (0, 0).into(),
        physical_size: (300, 200).into(),
        subpixel: Subpixel::Unknown,
        transform: Transform::Normal,
        scale_factor: 1,
        mode: Mode {
            dimensions: (1920, 1080).into(),
            refresh_rate: 60_000,
            current: true,
            preferred: true,
        },
        name: Some(name.to_string()),
        description: None,
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_output_sync_lifecycle_and_out_of_order_races() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let surf = cli.compositor().create_surface(&cli.qh, ());
    let xdg = cli.xdg_wm_base().get_xdg_surface(&surf, &cli.qh, ());
    let _tl = xdg.get_toplevel(&cli.qh, ());
    surf.commit();
    harness.roundtrip(&mut cli);
    let surf_proto_id = surf.id().protocol_id();
    let surf_id = *harness.state.object_map.keys().next().unwrap();

    // 1. OutputsChanged arrives before OutputEvent::New (zxdg_output_v1 race):
    // output 10 must backfill wl_surface.enter once OutputEvent::New(10) binds.
    // 2. Output 20 is also in OutputsChanged but Destroy(20) arrives before New(20):
    // output 20 must be pruned so a subsequent New(20) does not enter the surface.
    harness
        .state
        .handle_event(RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: surf_id,
            payload: SurfaceEventPayload::OutputsChanged(vec![
                Output { id: 10 },
                Output { id: 20 },
            ]),
        })));
    harness
        .state
        .handle_event(RecvType::Object(Event::Output(OutputEvent::Destroy(
            test_output_info(20, "out20"),
        ))));
    harness
        .state
        .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
            test_output_info(10, "out10"),
        ))));
    harness
        .state
        .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
            test_output_info(20, "out20"),
        ))));
    // Two roundtrips: first receives wl_registry.global and queues bind,
    // second delivers wl_output.name and wl_surface.enter from bind.
    harness.roundtrip(&mut cli);
    harness.roundtrip(&mut cli);

    let global_10 = cli.data.output_global_by_name("10_out10");
    let global_20 = cli.data.output_global_by_name("20_out20");
    assert_eq!(cli.data.surface_enters, vec![(surf_proto_id, global_10)]);
    assert!(cli.data.surface_leaves.is_empty());
    cli.data.clear_output_events();

    // 3. Destroying active output 10 emits wl_surface.leave + global_remove
    // and prunes output 10 so re-adding ID 10 does not spuriously re-enter.
    harness
        .state
        .handle_event(RecvType::Object(Event::Output(OutputEvent::Destroy(
            test_output_info(10, "out10"),
        ))));
    harness.roundtrip(&mut cli);
    assert_eq!(cli.data.surface_leaves, vec![(surf_proto_id, global_10)]);
    assert_eq!(cli.data.removed_globals, vec![global_10]);
    cli.data.clear_output_events();

    harness
        .state
        .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
            test_output_info(10, "out10_readded"),
        ))));
    harness.roundtrip(&mut cli);
    harness.roundtrip(&mut cli);
    let global_10_readded = cli.data.output_global_by_name("10_out10_readded");
    assert!(cli.data.surface_enters.is_empty());
    cli.data.clear_output_events();

    // 4. Reconnect (RecvType::Connected) leaves live outputs, removes old
    // wl_output globals, and clears pending pre-New output_ids so reused IDs
    // in the new session do not falsely re-enter.
    harness
        .state
        .handle_event(RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: surf_id,
            payload: SurfaceEventPayload::OutputsChanged(vec![
                Output { id: 10 },
                Output { id: 30 },
            ]),
        })));
    harness.roundtrip(&mut cli);
    assert_eq!(
        cli.data.surface_enters,
        vec![(surf_proto_id, global_10_readded)]
    );
    cli.data.clear_output_events();

    harness.state.handle_event(RecvType::Connected);
    harness.roundtrip(&mut cli);
    assert_eq!(
        cli.data.surface_leaves,
        vec![(surf_proto_id, global_10_readded)]
    );
    let mut removed = cli.data.removed_globals.clone();
    removed.sort_unstable();
    let mut expected_removed = vec![global_20, global_10_readded];
    expected_removed.sort_unstable();
    assert_eq!(removed, expected_removed);
    cli.data.clear_output_events();

    // Reusing output IDs 10 and 30 in the new session must not re-enter.
    harness
        .state
        .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
            test_output_info(10, "out10_next"),
        ))));
    harness
        .state
        .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
            test_output_info(30, "out30_next"),
        ))));
    harness.roundtrip(&mut cli);
    harness.roundtrip(&mut cli);
    let _ = cli.data.output_global_by_name("10_out10_next");
    let _ = cli.data.output_global_by_name("30_out30_next");
    assert!(cli.data.surface_enters.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_handle_connect_emits_place_above_and_place_below_subsurfaces_before_parent() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let tl_parent = cli.compositor().create_surface(&cli.qh, ());
    let tl_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_parent, &cli.qh, ());
    let _tl = tl_xdg.get_toplevel(&cli.qh, ());

    let tl_above = cli.compositor().create_surface(&cli.qh, ());
    let tl_above_sub = cli
        .subcompositor()
        .get_subsurface(&tl_above, &tl_parent, &cli.qh, ());
    tl_above_sub.place_above(&tl_parent);

    let tl_below = cli.compositor().create_surface(&cli.qh, ());
    let tl_below_sub = cli
        .subcompositor()
        .get_subsurface(&tl_below, &tl_parent, &cli.qh, ());
    tl_below_sub.place_below(&tl_parent);

    let tl_grandchild = cli.compositor().create_surface(&cli.qh, ());
    let tl_grandchild_sub =
        cli.subcompositor()
            .get_subsurface(&tl_grandchild, &tl_below, &cli.qh, ());
    tl_grandchild_sub.place_below(&tl_below);

    tl_grandchild.commit();
    tl_above.commit();
    tl_below.commit();
    tl_parent.commit();

    let pos = cli.make_positioner();
    let pop_parent = cli.compositor().create_surface(&cli.qh, ());
    let pop_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_parent, &cli.qh, ());
    let _pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &cli.qh, ());

    let pop_above = cli.compositor().create_surface(&cli.qh, ());
    let pop_above_sub = cli
        .subcompositor()
        .get_subsurface(&pop_above, &pop_parent, &cli.qh, ());
    pop_above_sub.place_above(&pop_parent);

    let pop_below = cli.compositor().create_surface(&cli.qh, ());
    let pop_below_sub = cli
        .subcompositor()
        .get_subsurface(&pop_below, &pop_parent, &cli.qh, ());
    pop_below_sub.place_below(&pop_parent);

    pop_above.commit();
    pop_below.commit();
    pop_parent.commit();
    harness.roundtrip(&mut cli);
    let _ = harness.drain_requests();

    let surface_id_of = |surf: &wl_surface::WlSurface| {
        let proto_id = surf.id().protocol_id();
        *harness
            .state
            .object_map
            .iter()
            .find_map(|(id, obj_id)| (obj_id.protocol_id() == proto_id).then_some(id))
            .unwrap()
    };
    let tl_parent_id = surface_id_of(&tl_parent);
    let tl_above_id = surface_id_of(&tl_above);
    let tl_below_id = surface_id_of(&tl_below);
    let tl_grandchild_id = surface_id_of(&tl_grandchild);
    let pop_parent_id = surface_id_of(&pop_parent);
    let pop_above_id = surface_id_of(&pop_above);
    let pop_below_id = surface_id_of(&pop_below);

    harness.state.handle_event(RecvType::Connected);
    let emitted = harness.drain_committed_surface_ids();
    let pos_of = |id| {
        emitted
            .iter()
            .position(|&seen| seen == id)
            .unwrap_or_else(|| {
                panic!("Surface {id:?} missing from reconnect commits: {emitted:?}.")
            })
    };

    assert!(
        pos_of(tl_grandchild_id) < pos_of(tl_below_id),
        "Nested place_below grandchild must precede its parent subsurface: {emitted:?}."
    );
    assert!(
        pos_of(tl_above_id) < pos_of(tl_parent_id),
        "place_above toplevel child must precede parent: {emitted:?}."
    );
    assert!(
        pos_of(tl_below_id) < pos_of(tl_parent_id),
        "place_below toplevel child must precede parent: {emitted:?}."
    );
    assert!(
        pos_of(pop_above_id) < pos_of(pop_parent_id),
        "place_above popup child must precede parent: {emitted:?}."
    );
    assert!(
        pos_of(pop_below_id) < pos_of(pop_parent_id),
        "place_below popup child must precede parent: {emitted:?}."
    );
}

#[test]
fn test_sync_subsurface_role() {
    use crate::serialization::wayland::Role;
    use crate::serialization::wayland::SubSurfaceState;
    use crate::serialization::wayland::SurfaceState;

    let make_surface_state = |id: u64, role: Option<Role>| SurfaceState {
        client: WireClientId(1),
        id: WlSurfaceId(id),
        buffer: None,
        role,
        buffer_scale: 1,
        buffer_transform: None,
        opaque_region: None,
        input_region: None,
        z_ordered_children: Vec::new(),
        damage: None,
        output_ids: Vec::new(),
        viewport_state: None,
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

    // Reparenting updates `parent` in place without resetting `location` or `sync`.
    let Some(Role::SubSurface(subsurface)) = &mut state.role else {
        panic!("expected SubSurface role");
    };
    subsurface.location = (5, 7).into();
    subsurface.sync = false;
    sync_subsurface_role(&mut state, true, Some(p2));
    assert_eq!(
        state.role,
        Some(Role::SubSurface(SubSurfaceState {
            parent: p2,
            location: (5, 7).into(),
            sync: false,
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
    use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::WlSubsurface;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;

    use crate::serialization::RecvType;
    use crate::serialization::Serializer;
    use crate::serialization::wayland::Role;
    use crate::serialization::wayland::SubSurfaceState;
    use crate::serialization::wayland::SubsurfacePosition;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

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
            if let smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } = event {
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

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer().into_inner())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
    let qh = event_queue.handle();
    let mut client_data = WireClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     event_queue: &mut EventQueue<WireClientData>,
                     client_data: &mut WireClientData| {
        roundtrip(display, state, conn, event_queue, client_data);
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
                location: (10, 20).into(),
                sync: false,
            }))
    )));

    // Destroy `p1` BEFORE `sub1` (orphans `child`, leaving `child` desync
    // and parentless): `child`'s next commit must clear `role` to `None`.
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
            && st.role == Some(Role::SubSurface(SubSurfaceState {
                parent: p2_id,
                location: (30, 40).into(),
                sync: true,
            }))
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
    state.handle_event(RecvType::Connected);
    let sync_reqs = drain_requests();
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
fn test_sync_surface_tree_refreshes_stale_state_and_popup_reposition_refreshes_children() {
    use crate::serialization::wayland::Role;
    use crate::serialization::wayland::SubSurfaceState;

    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let surface_id_of = |state: &WprsServerState, surface: &wl_surface::WlSurface| {
        let proto_id = surface.id().protocol_id();
        *state
            .object_map
            .iter()
            .find_map(|(id, obj_id)| (obj_id.protocol_id() == proto_id).then_some(id))
            .expect("surface registered in object_map")
    };

    // Part 1: Commit `child` (sync=true) under `p1` and an empty `p2`.
    let p1 = cli.compositor().create_surface(&cli.qh, ());
    let p1_xdg = cli.xdg_wm_base().get_xdg_surface(&p1, &cli.qh, ());
    let _p1_tl = p1_xdg.get_toplevel(&cli.qh, ());

    let p2 = cli.compositor().create_surface(&cli.qh, ());
    let p2_xdg = cli.xdg_wm_base().get_xdg_surface(&p2, &cli.qh, ());
    let _p2_tl = p2_xdg.get_toplevel(&cli.qh, ());

    let child = cli.compositor().create_surface(&cli.qh, ());
    let sub1 = cli.subcompositor().get_subsurface(&child, &p1, &cli.qh, ());
    child.commit();
    p1.commit();
    p2.commit();
    harness.roundtrip(&mut cli);
    harness.drain_requests();

    let p1_id = surface_id_of(&harness.state, &p1);
    let p2_id = surface_id_of(&harness.state, &p2);
    let child_id = surface_id_of(&harness.state, &child);

    // Reparent `child` onto `p2` and switch to desync WITHOUT committing `p1`,
    // `p2`, or `child`, so `LockedSurfaceState` stays stale until reconnect.
    sub1.destroy();
    let sub2 = cli.subcompositor().get_subsurface(&child, &p2, &cli.qh, ());
    sub2.set_desync();
    harness.roundtrip(&mut cli);
    harness.drain_requests();

    harness.state.handle_event(RecvType::Connected);
    let sync_reqs = harness.drain_requests();
    assert!(
        sync_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == p1_id
                && !st.z_ordered_children.iter().any(|c| c.id == child_id)
        )),
        "p1 reconnect commit must omit reparented child: {sync_reqs:?}"
    );
    assert!(
        sync_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == p2_id
                && st.z_ordered_children.iter().any(|c| c.id == child_id)
        )),
        "p2 reconnect commit must include reparented child: {sync_reqs:?}"
    );
    assert!(
        sync_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == child_id
                && matches!(
                    st.role,
                    Some(Role::SubSurface(SubSurfaceState { parent, sync: false, .. }))
                        if parent == p2_id
                )
        )),
        "child reconnect commit must carry live parent=p2 and sync=false: {sync_reqs:?}"
    );

    // Reverting `child` back to its pre-reconnect state (`parent == p1`,
    // `sync == true`) with bufferless commits must NOT be deduplicated away
    // against stale pre-reconnect `LockedSurfaceState`.
    sub2.destroy();
    let _sub3 = cli.subcompositor().get_subsurface(&child, &p1, &cli.qh, ());
    child.commit();
    p1.commit();
    harness.roundtrip(&mut cli);
    let revert_reqs = harness.drain_requests();
    assert!(
        revert_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == child_id
                && matches!(
                    st.role,
                    Some(Role::SubSurface(SubSurfaceState { parent, sync: true, .. }))
                        if parent == p1_id
                )
        )),
        "bufferless reversion commit after reconnect must not be dropped: {revert_reqs:?}"
    );

    // Part 2: `reposition_request` refreshes `z_ordered_children` on a
    // committed popup even when the popup itself has not recommitted.
    let popup_surf = cli.compositor().create_surface(&cli.qh, ());
    let popup_xdg = cli.xdg_wm_base().get_xdg_surface(&popup_surf, &cli.qh, ());
    let popup_pos = cli.make_positioner();
    let popup = popup_xdg.get_popup(Some(&p1_xdg), &popup_pos, &cli.qh, ());
    popup_surf.commit();
    harness.roundtrip(&mut cli);
    harness.drain_requests();

    let popup_child = cli.compositor().create_surface(&cli.qh, ());
    let popup_sub = cli
        .subcompositor()
        .get_subsurface(&popup_child, &popup_surf, &cli.qh, ());
    popup_sub.set_desync();
    popup_child.commit();
    harness.roundtrip(&mut cli);
    harness.drain_requests();

    let popup_id = surface_id_of(&harness.state, &popup_surf);
    let popup_child_id = surface_id_of(&harness.state, &popup_child);

    let new_pos = cli.make_positioner();
    popup.reposition(&new_pos, 42);
    harness.roundtrip(&mut cli);
    let repo_reqs = harness.drain_requests();
    assert!(
        repo_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == popup_id
                && st.z_ordered_children.iter().any(|c| c.id == popup_child_id)
        )),
        "popup reposition commit must carry refreshed z_ordered_children: {repo_reqs:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_uncommitted_exposed_surface_emits_destroyed_once() {
    use crate::serialization::wayland::Role;
    use crate::serialization::wayland::SubSurfaceState;

    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let count_destroyed = |reqs: &[Request], target: WlSurfaceId| -> usize {
        reqs.iter()
            .filter(|r| {
                matches!(
                    r,
                    Request::Surface(SurfaceRequest {
                        surface,
                        payload: SurfaceRequestPayload::Destroyed,
                    }) if surface.surface == target
                )
            })
            .count()
    };

    // 1. Committed parent with an uncommitted desync child subsurface:
    // committing the parent exposes the child's `WlSurfaceId` in
    // `z_ordered_children` without triggering `state.commit(&child)`.
    let parent = cli.compositor().create_surface(&cli.qh, ());
    let parent_xdg = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
    let _parent_tl = parent_xdg.get_toplevel(&cli.qh, ());

    let uncommitted_child = cli.compositor().create_surface(&cli.qh, ());
    let uncommitted_child_sub =
        cli.subcompositor()
            .get_subsurface(&uncommitted_child, &parent, &cli.qh, ());
    uncommitted_child_sub.set_desync();
    parent.commit();
    harness.roundtrip(&mut cli);
    let reqs = harness.drain_requests();

    let parent_id = *harness.state.object_map.keys().next().unwrap();
    let uncommitted_child_id = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == parent_id => st
                .z_ordered_children
                .iter()
                .find(|c| c.id != parent_id)
                .map(|c| c.id),
            _ => None,
        })
        .expect("parent commit must expose uncommitted child WlSurfaceId");
    assert!(
        !harness.state.object_map.contains_key(&uncommitted_child_id),
        "uncommitted child must not be inserted into object_map"
    );

    // An unexposed uncommitted bare surface and an uncommitted grandchild under
    // the uncommitted child (even after a reconnect `sync_surface_tree` walk)
    // must NOT emit `Destroyed`.
    let unexposed = cli.compositor().create_surface(&cli.qh, ());
    let uncommitted_grandchild = cli.compositor().create_surface(&cli.qh, ());
    let _uncommitted_grandchild_sub = cli.subcompositor().get_subsurface(
        &uncommitted_grandchild,
        &uncommitted_child,
        &cli.qh,
        (),
    );
    harness.roundtrip(&mut cli);
    harness.state.handle_event(RecvType::Connected);
    harness.drain_requests();

    unexposed.destroy();
    uncommitted_grandchild.destroy();
    uncommitted_child.destroy();
    harness.roundtrip(&mut cli);
    let reqs = harness.drain_requests();
    let destroyed_ids: Vec<WlSurfaceId> = reqs
        .iter()
        .filter_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Destroyed,
            }) => Some(surface.surface),
            _ => None,
        })
        .collect();
    assert_eq!(
        destroyed_ids,
        vec![uncommitted_child_id],
        "expected Destroyed once for exposed uncommitted child and none for unexposed surfaces: {reqs:?}"
    );

    // 2. Uncommitted bare parent exposed via a committed desync child's
    // `role.parent`: destroying the bare parent must emit `Destroyed` once.
    let bare_parent = cli.compositor().create_surface(&cli.qh, ());
    let desync_child = cli.compositor().create_surface(&cli.qh, ());
    let desync_sub = cli
        .subcompositor()
        .get_subsurface(&desync_child, &bare_parent, &cli.qh, ());
    desync_sub.set_desync();
    desync_child.commit();
    harness.roundtrip(&mut cli);
    let reqs = harness.drain_requests();
    let bare_parent_id = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) => match st.role {
                Some(Role::SubSurface(SubSurfaceState { parent, .. })) => Some(parent),
                _ => None,
            },
            _ => None,
        })
        .expect("desync child commit must expose uncommitted bare parent WlSurfaceId");
    assert!(
        !harness.state.object_map.contains_key(&bare_parent_id),
        "uncommitted bare parent must not be inserted into object_map"
    );

    bare_parent.destroy();
    harness.roundtrip(&mut cli);
    let reqs = harness.drain_requests();
    assert_eq!(
        count_destroyed(&reqs, bare_parent_id),
        1,
        "destroying uncommitted exposed bare parent must emit Destroyed once: {reqs:?}"
    );

    // 3. Committed child subsurface must still emit `Destroyed` strictly once
    // (no duplicate between `CompositorHandler::destroyed` and
    // `surface_destruction_callback`).
    let committed_child = cli.compositor().create_surface(&cli.qh, ());
    let _committed_sub = cli
        .subcompositor()
        .get_subsurface(&committed_child, &parent, &cli.qh, ());
    committed_child.commit();
    parent.commit();
    harness.roundtrip(&mut cli);
    harness.drain_requests();

    let committed_child_proto_id = committed_child.id().protocol_id();
    let committed_child_id = *harness
        .state
        .object_map
        .iter()
        .find_map(|(id, obj_id)| (obj_id.protocol_id() == committed_child_proto_id).then_some(id))
        .expect("committed child must be in object_map");

    committed_child.destroy();
    harness.roundtrip(&mut cli);
    let reqs = harness.drain_requests();
    assert_eq!(
        count_destroyed(&reqs, committed_child_id),
        1,
        "destroying committed subsurface must emit Destroyed strictly once: {reqs:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pre_commit_toplevel_requests_and_reuse_commits_wire() {
    use smithay::reexports::calloop::EventLoop;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool::WlShmPool;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
    use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;

    use crate::serialization::RecvType;
    use crate::serialization::Serializer;
    use crate::serialization::wayland::BufferAssignment;
    use crate::serialization::wayland::Role;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;
    use crate::serialization::xdg_shell::DecorationMode;
    use crate::serialization::xdg_shell::ToplevelRequest;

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
            if let smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } = event {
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

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer().into_inner())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
    let qh = event_queue.handle();
    let mut client_data = WireClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

    let roundtrip = |display: &mut Display<WprsServerState>,
                     state: &mut WprsServerState,
                     conn: &Connection,
                     event_queue: &mut EventQueue<WireClientData>,
                     client_data: &mut WireClientData| {
        roundtrip(display, state, conn, event_queue, client_data);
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
    // `decoration_mode` state.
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
                        && tl.decoration_mode == Some(DecorationMode::Server)
            )
    )));

    // 2. Post-commit `set_maximized` forwards `ToplevelRequest` and
    // post-commit `set_mode(ClientSide)` forwards an immediate bufferless
    // `Commit` without waiting for `wl_surface.commit()`.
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
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl))
                    if tl.decoration_mode == Some(DecorationMode::Client)
            )
    )));

    // 3. `attach(buffer)` -> `attach(NULL)` unmap -> bufferless remap commit
    // must NOT be deduplicated away.
    let shm_file = memfd::memfd_create(c"wprs-test-shm", MFdFlags::MFD_CLOEXEC).unwrap();
    unistd::ftruncate(&shm_file, 4).unwrap();
    let pool = shm.create_pool(shm_file.as_fd(), 4, &qh, ());
    let buffer = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Argb8888, &qh, ());

    // Deliver the deferred host configure so attaching a buffer is valid.
    state.handle_event(RecvType::Object(crate::serialization::Event::Toplevel(
        crate::serialization::xdg_shell::ToplevelEvent::Configure(
            crate::serialization::xdg_shell::ToplevelConfigure {
                surface_id,
                new_size: (None, None).into(),
                suggested_bounds: None,
                decoration_mode: DecorationMode::Client,
                state: crate::serialization::xdg_shell::WindowState::ACTIVATED,
            },
        ),
    )));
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

    state.handle_event(RecvType::Connected);
    let sync_reqs = drain_requests();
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

mod viewport_and_buffer_release_tests {
    use smithay::utils::Logical;
    use smithay::utils::Rectangle as SmithayRect;
    use smithay::wayland::viewporter::ViewportCachedState;
    use smithay_client_toolkit::reexports::client::DispatchError;
    use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;

    use super::*;
    use crate::serialization::wayland::ViewportState;
    use crate::server::LockedSurfaceState;

    fn expect_protocol_error(
        harness: &mut ServerHarness,
        cli: &mut ConnectedClient,
    ) -> ProtocolError {
        match cli.conn.flush() {
            Ok(()) => {},
            Err(WaylandError::Protocol(err)) => return err,
            // The server may have already closed the socket after posting a
            // protocol error; continue to read the queued `wl_display.error`.
            Err(WaylandError::Io(_)) => {},
        }
        harness
            .display
            .dispatch_clients(&mut harness.state)
            .unwrap();
        harness.display.flush_clients().unwrap();
        for _ in 0..64 {
            if let Some(guard) = cli.conn.prepare_read() {
                match guard.read() {
                    Ok(_) => {},
                    Err(WaylandError::Protocol(err)) => return err,
                    Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {},
                    Err(err) => {
                        panic!("Unexpected Wayland error waiting for protocol error: {err}.")
                    },
                }
            }
            if let Err(DispatchError::Backend(WaylandError::Protocol(err))) =
                cli.queue.dispatch_pending(&mut cli.data)
            {
                return err;
            }
            if let Some(err) = cli.conn.protocol_error() {
                return err;
            }
            harness
                .display
                .dispatch_clients(&mut harness.state)
                .unwrap();
            harness.display.flush_clients().unwrap();
        }
        panic!("Timed out waiting for Wayland protocol error.");
    }

    fn server_surface_for(
        state: &WprsServerState,
        surface: &wl_surface::WlSurface,
    ) -> (WlSurfaceId, ServerWlSurface) {
        let protocol_id = surface.id().protocol_id();
        let (surface_id, object_id) = state
            .object_map
            .iter()
            .find_map(|(sid, oid)| {
                (oid.protocol_id() == protocol_id).then_some((*sid, oid.clone()))
            })
            .expect("surface not registered in object_map");
        let client = state.dh.get_client(object_id.clone()).unwrap();
        let server_surface = client
            .object_from_protocol_id(&state.dh, object_id.protocol_id())
            .unwrap();
        (surface_id, server_surface)
    }

    fn committed_surface_states(
        harness: &ServerHarness,
        surface_id: WlSurfaceId,
    ) -> Vec<crate::serialization::wayland::SurfaceState> {
        harness
            .drain_requests()
            .into_iter()
            .filter_map(|req| match req {
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(st),
                }) if surface.surface == surface_id => Some(st),
                _ => None,
            })
            .collect()
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_wp_viewport_bad_size_and_out_of_buffer_wire() {
        // 1. BadSize after an initial buffer commit (catches registering
        // viewport_pre_commit_hook after a prior commit).
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let surface = cli.compositor().create_surface(&cli.qh, ());
            let (buf, _) = cli.make_shm_buffer(8, 4, 32);
            surface.attach(Some(&buf), 0, 0);
            surface.commit();
            harness.roundtrip(&mut cli);
            let (surface_id, _) = server_surface_for(&harness.state, &surface);
            let initial = committed_surface_states(&harness, surface_id);
            assert_eq!(initial.len(), 1);
            assert_eq!(initial[0].viewport_state, None);

            let vp = cli.viewporter().get_viewport(&surface, &cli.qh, ());
            vp.set_source(0.0, 0.0, 2.5, 2.0);
            surface.commit();

            let err = expect_protocol_error(&mut harness, &mut cli);
            assert_eq!(err.object_interface, "wp_viewport");
            assert_eq!(err.code, wp_viewport::Error::BadSize as u32);
            assert!(
                committed_surface_states(&harness, surface_id).is_empty(),
                "BadSize commit must not be forwarded to wprsc"
            );
        }

        // 2. OutOfBuffer on a smaller incoming NewBuffer.
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let surface = cli.compositor().create_surface(&cli.qh, ());
            let vp = cli.viewporter().get_viewport(&surface, &cli.qh, ());
            let (buf_large, _) = cli.make_shm_buffer(8, 4, 32);
            vp.set_source(0.0, 0.0, 6.0, 4.0);
            surface.attach(Some(&buf_large), 0, 0);
            surface.commit();
            harness.roundtrip(&mut cli);
            let (surface_id, _) = server_surface_for(&harness.state, &surface);
            assert_eq!(committed_surface_states(&harness, surface_id).len(), 1);

            let (buf_small, _) = cli.make_shm_buffer(4, 4, 16);
            surface.attach(Some(&buf_small), 0, 0);
            surface.commit();

            let err = expect_protocol_error(&mut harness, &mut cli);
            assert_eq!(err.object_interface, "wp_viewport");
            assert_eq!(err.code, wp_viewport::Error::OutOfBuffer as u32);
            assert!(
                committed_surface_states(&harness, surface_id).is_empty(),
                "smaller-buffer OutOfBuffer commit must not be forwarded"
            );
        }

        // 3. OutOfBuffer on a bufferless set_buffer_scale commit.
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let surface = cli.compositor().create_surface(&cli.qh, ());
            let vp = cli.viewporter().get_viewport(&surface, &cli.qh, ());
            let (buf, _) = cli.make_shm_buffer(8, 4, 32);
            vp.set_source(0.0, 0.0, 6.0, 4.0);
            surface.attach(Some(&buf), 0, 0);
            surface.commit();
            harness.roundtrip(&mut cli);
            let (surface_id, _) = server_surface_for(&harness.state, &surface);
            assert_eq!(committed_surface_states(&harness, surface_id).len(), 1);

            surface.set_buffer_scale(2);
            surface.commit();

            let err = expect_protocol_error(&mut harness, &mut cli);
            assert_eq!(err.object_interface, "wp_viewport");
            assert_eq!(err.code, wp_viewport::Error::OutOfBuffer as u32);
            assert!(
                committed_surface_states(&harness, surface_id).is_empty(),
                "bufferless set_buffer_scale OutOfBuffer commit must not be forwarded"
            );
        }

        // 4. OutOfBuffer on a bufferless set_buffer_transform commit (8x4 -> 4x8).
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let surface = cli.compositor().create_surface(&cli.qh, ());
            let vp = cli.viewporter().get_viewport(&surface, &cli.qh, ());
            let (buf, _) = cli.make_shm_buffer(8, 4, 32);
            vp.set_source(0.0, 0.0, 6.0, 4.0);
            surface.attach(Some(&buf), 0, 0);
            surface.commit();
            harness.roundtrip(&mut cli);
            let (surface_id, _) = server_surface_for(&harness.state, &surface);
            assert_eq!(committed_surface_states(&harness, surface_id).len(), 1);

            surface.set_buffer_transform(wl_output::Transform::_90);
            surface.commit();

            let err = expect_protocol_error(&mut harness, &mut cli);
            assert_eq!(err.object_interface, "wp_viewport");
            assert_eq!(err.code, wp_viewport::Error::OutOfBuffer as u32);
            assert!(
                committed_surface_states(&harness, surface_id).is_empty(),
                "bufferless set_buffer_transform OutOfBuffer commit must not be forwarded"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_wp_viewport_destroy_clears_viewport_state_wire() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();
        let surface = cli.compositor().create_surface(&cli.qh, ());
        let (buf, _) = cli.make_shm_buffer(8, 8, 32);

        // Without wp_viewport, ViewportCachedState is not eagerly initialized.
        surface.attach(Some(&buf), 0, 0);
        surface.commit();
        harness.roundtrip(&mut cli);
        let (surface_id, server_surface) = server_surface_for(&harness.state, &surface);
        let commits = committed_surface_states(&harness, surface_id);
        assert_eq!(commits.len(), 1);
        assert_eq!(commits[0].viewport_state, None);
        compositor::with_states(&server_surface, |data| {
            assert!(!data.cached_state.has::<ViewportCachedState>());
        });

        // Setting source + destination forwards viewport_state.
        let vp = cli.viewporter().get_viewport(&surface, &cli.qh, ());
        vp.set_source(0.0, 0.0, 4.0, 4.0);
        vp.set_destination(8, 8);
        surface.commit();
        harness.roundtrip(&mut cli);
        let commits = committed_surface_states(&harness, surface_id);
        assert_eq!(commits.len(), 1);
        assert_eq!(
            commits[0].viewport_state,
            Some(ViewportState {
                src: Some(Rectangle {
                    loc: Point { x: 0.0, y: 0.0 },
                    size: Size { w: 4.0, h: 4.0 },
                }),
                dst: Some(Size { w: 8, h: 8 }),
            })
        );

        // Destroying wp_viewport clears src and dst on the next commit.
        vp.destroy();
        surface.commit();
        harness.roundtrip(&mut cli);
        let commits = committed_surface_states(&harness, surface_id);
        assert_eq!(commits.len(), 1);
        assert_eq!(
            commits[0].viewport_state,
            Some(ViewportState {
                src: None,
                dst: None,
            })
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_committed_wl_buffer_release_lifecycle_wire() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();
        let surface = cli.compositor().create_surface(&cli.qh, ());
        let (buf1, rel1) = cli.make_shm_buffer(4, 4, 16);
        let (buf2, rel2) = cli.make_shm_buffer(4, 4, 16);
        let (buf3, rel3) = cli.make_shm_buffer(4, 4, 16);

        // 1. Active buffer stays unreleased on initial commit and same-buffer
        // re-attachment, then releases once when replaced.
        surface.attach(Some(&buf1), 0, 0);
        surface.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(rel1.load(Ordering::Acquire), 0);

        surface.attach(Some(&buf1), 0, 0);
        surface.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(rel1.load(Ordering::Acquire), 0);

        surface.attach(Some(&buf2), 0, 0);
        surface.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(rel1.load(Ordering::Acquire), 1);
        assert_eq!(rel2.load(Ordering::Acquire), 0);

        // 2. Detach via attach(NULL) releases the committed buffer once.
        surface.attach(None, 0, 0);
        surface.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(rel2.load(Ordering::Acquire), 1);

        // 3. Surface destruction releases the committed buffer once.
        surface.attach(Some(&buf3), 0, 0);
        surface.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(rel3.load(Ordering::Acquire), 0);

        surface.destroy();
        harness.roundtrip(&mut cli);
        assert_eq!(rel3.load(Ordering::Acquire), 1);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_rejected_and_errored_commits_do_not_poison_state_or_leak_buffers_wire() {
        // 1. Invalid `wl_shm` metadata (`stride % 4 != 0`): posts
        // `wl_shm::Error::InvalidStride` on `wl_buffer`, emits no `RawBuffer`
        // or `Commit`, and does not poison `tracked.state` before disconnect.
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let surface = cli.compositor().create_surface(&cli.qh, ());
            let xdg_surface = cli.xdg_wm_base().get_xdg_surface(&surface, &cli.qh, ());
            let _toplevel = xdg_surface.get_toplevel(&cli.qh, ());
            surface.commit();
            harness.roundtrip(&mut cli);
            harness.ensure_initial_toplevel_configure(&mut cli, 0);
            let vp = cli.viewporter().get_viewport(&surface, &cli.qh, ());
            let (good_buf, good_rel) = cli.make_shm_buffer(8, 8, 32);
            vp.set_source(0.0, 0.0, 8.0, 8.0);
            surface.attach(Some(&good_buf), 0, 0);
            surface.commit();
            harness.roundtrip(&mut cli);
            let (_surface_id, server_surface) = server_surface_for(&harness.state, &surface);
            let _ = harness.drain_send_types();

            // 32x32 buffer at scale 2 has logical size 16x16 (so src=16x16
            // passes ensure_viewport_valid), while stride = 129 satisfies
            // Smithay's CreateBuffer (129 / 4 == 32 >= 32) but fails
            // BufferMetadata::validate() (129 % 4 != 0) and posts
            // `wl_shm::Error::InvalidStride`.
            let (bad_buf, _bad_rel) = cli.make_shm_buffer(32, 32, 129);
            let frame_done = Arc::new(AtomicBool::new(false));
            let _cb = surface.frame(&cli.qh, Arc::clone(&frame_done));
            vp.set_source(0.0, 0.0, 16.0, 16.0);
            surface.set_buffer_scale(2);
            surface.damage_buffer(0, 0, 32, 32);
            surface.attach(Some(&bad_buf), 0, 0);
            surface.commit();
            cli.conn.flush().unwrap();
            harness
                .display
                .dispatch_clients(&mut harness.state)
                .unwrap();

            // Before `flush_clients` runs disconnect cleanup, `tracked.state`
            // must still hold the original 8x8 baseline and `damage` /
            // `frame_callbacks` must be cleared.
            compositor::with_states(&server_surface, |data| {
                let mut guard = data.cached_state.get::<SurfaceAttributes>();
                let attrs = guard.current();
                assert!(attrs.buffer.is_none());
                assert!(attrs.damage.is_empty());
                assert!(attrs.frame_callbacks.is_empty());
                let tracked = data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .unwrap()
                    .0
                    .lock()
                    .unwrap();
                assert_eq!(tracked.state.buffer_scale, 1);
                assert_eq!(
                    tracked.state.viewport_state,
                    Some(ViewportState {
                        src: Some(Rectangle {
                            loc: Point { x: 0.0, y: 0.0 },
                            size: Size { w: 8.0, h: 8.0 },
                        }),
                        dst: None,
                    })
                );
            });
            assert_eq!(good_rel.load(Ordering::Acquire), 0);

            let err = expect_protocol_error(&mut harness, &mut cli);
            assert_eq!(err.object_interface, "wl_buffer");
            assert_eq!(err.code, wl_shm::Error::InvalidStride as u32);
            assert_no_commit_after_disconnect(&harness);
        }

        // 2. Live-client sync-subsurface bad_size deferral (parent commit
        // latches uncommitted child pending state via commit_sync_surface_tree
        // without running viewport_pre_commit_hook): staged buffer, damage, and
        // frame callbacks are preserved across the interleave and forwarded
        // once dst is set, while re-attaching the committed buffer under
        // bad_size does not release it prematurely or twice.
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let parent = cli.compositor().create_surface(&cli.qh, ());
            let xdg_surface = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
            let _toplevel = xdg_surface.get_toplevel(&cli.qh, ());
            parent.commit();
            harness.roundtrip(&mut cli);
            harness.ensure_initial_toplevel_configure(&mut cli, 0);
            let child = cli.compositor().create_surface(&cli.qh, ());
            let _sub = cli
                .subcompositor()
                .get_subsurface(&child, &parent, &cli.qh, ());

            let child_vp = cli.viewporter().get_viewport(&child, &cli.qh, ());
            let (parent_buf, _) = cli.make_shm_buffer(8, 8, 32);
            let (child_buf1, child_rel1) = cli.make_shm_buffer(8, 8, 32);
            child_vp.set_source(0.0, 0.0, 8.0, 8.0);
            child.attach(Some(&child_buf1), 0, 0);
            child.commit();
            parent.attach(Some(&parent_buf), 0, 0);
            parent.commit();
            harness.roundtrip(&mut cli);
            let (child_id, _) = server_surface_for(&harness.state, &child);
            let _ = harness.drain_requests();

            // Stage non-integer src without dst on sync child (no child.commit())
            // so parent.commit() triggers commit_sync_surface_tree without
            // viewport_pre_commit_hook.
            let (child_buf2, child_rel2) = cli.make_shm_buffer(8, 8, 32);
            let frame_done = Arc::new(AtomicBool::new(false));
            let _cb = child.frame(&cli.qh, Arc::clone(&frame_done));
            child_vp.set_source(0.0, 0.0, 4.5, 4.5);
            child.damage_buffer(0, 0, 4, 4);
            child.attach(Some(&child_buf2), 0, 0);
            parent.commit();
            harness.roundtrip(&mut cli);

            assert_eq!(child_rel2.load(Ordering::Acquire), 0);
            assert_eq!(child_rel1.load(Ordering::Acquire), 0);
            assert!(committed_surface_states(&harness, child_id).is_empty());

            // Frame callback must stay deferred while the commit is deferred.
            harness
                .event_loop
                .dispatch(Some(Duration::from_millis(30)), &mut harness.state)
                .unwrap();
            harness.roundtrip(&mut cli);
            assert!(!frame_done.load(Ordering::Acquire));

            // Reconnect resync must still replay the original 8x8 state.
            harness.state.handle_event(RecvType::Connected);
            let synced = committed_surface_states(&harness, child_id);
            assert_eq!(synced.len(), 1);
            assert_eq!(
                synced[0].viewport_state,
                Some(ViewportState {
                    src: Some(Rectangle {
                        loc: Point { x: 0.0, y: 0.0 },
                        size: Size { w: 8.0, h: 8.0 },
                    }),
                    dst: None,
                })
            );

            // Completing the viewport with set_destination + commit forwards
            // the preserved buffer, damage, and frame callback.
            child_vp.set_destination(9, 9);
            child.commit();
            parent.commit();
            harness.roundtrip(&mut cli);

            assert_eq!(child_rel1.load(Ordering::Acquire), 1);
            assert_eq!(child_rel2.load(Ordering::Acquire), 0);
            let msgs: Vec<SendType<Request>> = harness.rx.try_iter().collect();
            let raw_buffers = msgs
                .iter()
                .filter(|msg| matches!(msg, SendType::RawBuffer(_)))
                .count();
            assert_eq!(raw_buffers, 1);
            let child_commits: Vec<crate::serialization::wayland::SurfaceState> = msgs
                .into_iter()
                .filter_map(|msg| match msg {
                    SendType::Object(Request::Surface(SurfaceRequest {
                        surface,
                        payload: SurfaceRequestPayload::Commit(st),
                    })) if surface.surface == child_id => Some(st),
                    _ => None,
                })
                .collect();
            assert_eq!(child_commits.len(), 1);
            assert_eq!(
                child_commits[0].viewport_state,
                Some(ViewportState {
                    src: Some(Rectangle {
                        loc: Point { x: 0.0, y: 0.0 },
                        size: Size { w: 4.5, h: 4.5 },
                    }),
                    dst: Some(Size { w: 9, h: 9 }),
                })
            );
            assert_eq!(
                child_commits[0].damage,
                Some(vec![Rectangle {
                    loc: Point { x: 0, y: 0 },
                    size: Size { w: 4, h: 4 },
                }])
            );

            harness
                .event_loop
                .dispatch(Some(Duration::from_millis(30)), &mut harness.state)
                .unwrap();
            harness.roundtrip(&mut cli);
            assert!(frame_done.load(Ordering::Acquire));

            // Re-attaching the committed buffer under bad_size must not release
            // it prematurely when a subsequent buffer is staged via merge_into,
            // nor double-release it once that replacement commits.
            let (child_buf3, child_rel3) = cli.make_shm_buffer(8, 8, 32);
            child_vp.set_destination(-1, -1);
            child.attach(Some(&child_buf2), 0, 0);
            parent.commit();
            harness.roundtrip(&mut cli);
            assert_eq!(child_rel2.load(Ordering::Acquire), 0);
            assert!(committed_surface_states(&harness, child_id).is_empty());

            child.attach(Some(&child_buf3), 0, 0);
            parent.commit();
            harness.roundtrip(&mut cli);
            assert_eq!(child_rel2.load(Ordering::Acquire), 0);
            assert_eq!(child_rel3.load(Ordering::Acquire), 0);

            child_vp.set_destination(9, 9);
            child.commit();
            parent.commit();
            harness.roundtrip(&mut cli);
            assert_eq!(child_rel2.load(Ordering::Acquire), 1);
            assert_eq!(child_rel3.load(Ordering::Acquire), 0);

            // Re-attaching the committed buffer under bad_size followed by
            // surface destruction must release it exactly once.
            child_vp.set_destination(-1, -1);
            child.attach(Some(&child_buf3), 0, 0);
            parent.commit();
            harness.roundtrip(&mut cli);
            assert_eq!(child_rel3.load(Ordering::Acquire), 0);

            child.destroy();
            harness.roundtrip(&mut cli);
            assert_eq!(child_rel3.load(Ordering::Acquire), 1);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_wp_viewport_destroy_cached_sync_out_of_buffer_rejected_wire() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();
        let root = cli.compositor().create_surface(&cli.qh, ());
        let xdg_surface = cli.xdg_wm_base().get_xdg_surface(&root, &cli.qh, ());
        let _toplevel = xdg_surface.get_toplevel(&cli.qh, ());
        root.commit();
        harness.roundtrip(&mut cli);
        harness.ensure_initial_toplevel_configure(&mut cli, 0);

        let parent = cli.compositor().create_surface(&cli.qh, ());
        let _parent_sub = cli
            .subcompositor()
            .get_subsurface(&parent, &root, &cli.qh, ());
        let child = cli.compositor().create_surface(&cli.qh, ());
        let child_sub = cli
            .subcompositor()
            .get_subsurface(&child, &parent, &cli.qh, ());

        let child_vp = cli.viewporter().get_viewport(&child, &cli.qh, ());
        let (root_buf, _) = cli.make_shm_buffer(8, 8, 32);
        let (parent_buf, _) = cli.make_shm_buffer(8, 8, 32);
        let (child_buf1, child_rel1) = cli.make_shm_buffer(8, 8, 32);
        child_vp.set_source(0.0, 0.0, 8.0, 8.0);
        child.attach(Some(&child_buf1), 0, 0);
        child.commit();
        parent.attach(Some(&parent_buf), 0, 0);
        parent.commit();
        root.attach(Some(&root_buf), 0, 0);
        root.commit();
        harness.roundtrip(&mut cli);
        let (child_id, server_child) = server_surface_for(&harness.state, &child);
        assert_eq!(committed_surface_states(&harness, child_id).len(), 1);
        assert_eq!(child_rel1.load(Ordering::Acquire), 0);

        // Queue a cached sync-subsurface commit with an integer-sized
        // out-of-bounds `src` (passes `viewport_pre_commit_hook`), merge it
        // into `parent`'s pending transaction, then destroy `wp_viewport`
        // (clearing `ViewporterSurfaceState` eagerly) and `wl_subsurface`
        // (detaching `child` so `root.commit()` applies the queued transaction
        // without committing `child`'s reset pending viewport).
        let (child_buf2, child_rel2) = cli.make_shm_buffer(4, 4, 16);
        let frame_done = Arc::new(AtomicBool::new(false));
        let _cb = child.frame(&cli.qh, Arc::clone(&frame_done));
        child_vp.set_source(0.0, 0.0, 6.0, 6.0);
        child.set_buffer_scale(2);
        child.damage_buffer(0, 0, 4, 4);
        child.attach(Some(&child_buf2), 0, 0);
        child.commit();
        parent.commit();
        child_vp.destroy();
        child_sub.destroy();
        root.commit();
        harness.roundtrip(&mut cli);

        let msgs: Vec<SendType<Request>> = harness.rx.try_iter().collect();
        assert!(
            !msgs.iter().any(|msg| matches!(msg, SendType::RawBuffer(_))),
            "out-of-buffer cached commit after wp_viewport.destroy must not emit RawBuffer: {msgs:?}"
        );
        assert!(
            !msgs.iter().any(|msg| matches!(
                msg,
                SendType::Object(Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                })) if surface.surface == child_id
            )),
            "out-of-buffer cached commit after wp_viewport.destroy must not be forwarded: {msgs:?}"
        );
        assert_eq!(child_rel2.load(Ordering::Acquire), 1);
        assert_eq!(child_rel1.load(Ordering::Acquire), 0);

        harness
            .event_loop
            .dispatch(Some(Duration::from_millis(30)), &mut harness.state)
            .unwrap();
        harness.roundtrip(&mut cli);
        assert!(frame_done.load(Ordering::Acquire));
        compositor::with_states(&server_child, |data| {
            let mut guard = data.cached_state.get::<SurfaceAttributes>();
            let attrs = guard.current();
            assert!(attrs.damage.is_empty());
            assert!(attrs.frame_callbacks.is_empty());
        });

        // Re-attach `child` without committing so reconnect resync walks it and
        // verifies `tracked.state` still holds the original 8x8 baseline state.
        let child_sub2 = cli
            .subcompositor()
            .get_subsurface(&child, &parent, &cli.qh, ());
        harness.roundtrip(&mut cli);
        let _ = harness.drain_requests();
        harness.state.handle_event(RecvType::Connected);
        let synced = committed_surface_states(&harness, child_id);
        assert_eq!(synced.len(), 1);
        assert_eq!(synced[0].buffer_scale, 1);
        assert_eq!(
            synced[0].viewport_state,
            Some(ViewportState {
                src: Some(Rectangle {
                    loc: Point { x: 0.0, y: 0.0 },
                    size: Size { w: 8.0, h: 8.0 },
                }),
                dst: None,
            })
        );

        // Re-attaching the already-committed buffer on the same destroyed-
        // viewport OutOfBuffer path must reject without releasing it.
        let child_vp2 = cli.viewporter().get_viewport(&child, &cli.qh, ());
        child_vp2.set_source(0.0, 0.0, 10.0, 10.0);
        child.attach(Some(&child_buf1), 0, 0);
        child.commit();
        parent.commit();
        child_vp2.destroy();
        child_sub2.destroy();
        root.commit();
        harness.roundtrip(&mut cli);
        assert!(committed_surface_states(&harness, child_id).is_empty());
        assert_eq!(child_rel1.load(Ordering::Acquire), 0);

        // Exact boundary (`src == logical_size`) on the same destroyed-viewport
        // path must still be accepted and forwarded.
        let child_sub3 = cli
            .subcompositor()
            .get_subsurface(&child, &parent, &cli.qh, ());
        let child_vp3 = cli.viewporter().get_viewport(&child, &cli.qh, ());
        let (child_buf3, child_rel3) = cli.make_shm_buffer(4, 4, 16);
        child_vp3.set_source(0.0, 0.0, 4.0, 4.0);
        child.set_buffer_scale(1);
        child.attach(Some(&child_buf3), 0, 0);
        child.commit();
        parent.commit();
        child_vp3.destroy();
        child_sub3.destroy();
        root.commit();
        harness.roundtrip(&mut cli);
        let boundary_commits = committed_surface_states(&harness, child_id);
        assert_eq!(boundary_commits.len(), 1);
        assert_eq!(
            boundary_commits[0].viewport_state,
            Some(ViewportState {
                src: Some(Rectangle {
                    loc: Point { x: 0.0, y: 0.0 },
                    size: Size { w: 4.0, h: 4.0 },
                }),
                dst: None,
            })
        );
        assert_eq!(child_rel1.load(Ordering::Acquire), 1);
        assert_eq!(child_rel3.load(Ordering::Acquire), 0);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_rejected_parent_commit_restores_dirty_sync_subsurface_wire() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();
        let parent = cli.compositor().create_surface(&cli.qh, ());
        let child = cli.compositor().create_surface(&cli.qh, ());
        let _sub = cli
            .subcompositor()
            .get_subsurface(&child, &parent, &cli.qh, ());
        // Attach a `wp_viewport` before the baseline commit so
        // `ViewportCachedState` already exists on `parent` and a later reset to
        // `ViewportCachedState::default()` does not bypass deduplication via a
        // `None -> Some(default)` viewport diff.
        let _parent_vp = cli.viewporter().get_viewport(&parent, &cli.qh, ());

        let (parent_buf, _) = cli.make_shm_buffer(8, 8, 32);
        let (child_buf1, _) = cli.make_shm_buffer(4, 4, 16);
        child.attach(Some(&child_buf1), 0, 0);
        child.commit();
        parent.attach(Some(&parent_buf), 0, 0);
        parent.commit();
        harness.roundtrip(&mut cli);
        let (parent_id, server_parent) = server_surface_for(&harness.state, &parent);
        let (child_id, _) = server_surface_for(&harness.state, &child);
        let _ = harness.drain_requests();

        // Mark both `child_id` and `parent_id` dirty in `sync_tree` (modeling a
        // dirty synchronized subsurface with a dirty sync child that flipped to
        // desync right before a rejected commit).
        let sync_tree = &mut harness.state.session.as_mut().unwrap().sync_tree;
        sync_tree.mark_dirty_sync(parent_id);
        sync_tree.mark_dirty_sync(child_id);

        // Stage a bad_size ViewportCachedState on parent and invoke commit()
        // directly so commit_impl returns Ok(false) without killing the client.
        compositor::with_states(&server_parent, |data| {
            let mut vp = data.cached_state.get::<ViewportCachedState>();
            *vp.current() = ViewportCachedState {
                src: Some(SmithayRect::<f64, Logical>::new(
                    (0.0, 0.0).into(),
                    (4.5, 4.5).into(),
                )),
                dst: None,
            };
        });
        commit(&server_parent, &mut harness.state).unwrap();

        let sync_tree = &harness.state.session.as_ref().unwrap().sync_tree;
        assert!(
            sync_tree.is_dirty_sync(child_id),
            "rejected parent commit must restore drained dirty sync-subsurface marks"
        );
        assert!(
            sync_tree.is_dirty_sync(parent_id),
            "rejected desync commit must not clear its own dirty_sync mark"
        );

        // Clearing the invalid viewport and issuing a bufferless parent commit
        // must flush the restored dirty child (and clear both marks) instead of
        // deduplicating away.
        compositor::with_states(&server_parent, |data| {
            let mut vp = data.cached_state.get::<ViewportCachedState>();
            *vp.current() = ViewportCachedState::default();
        });
        let _ = harness.drain_requests();
        parent.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(
            committed_surface_states(&harness, parent_id).len(),
            1,
            "subsequent bufferless parent commit must flush restored dirty sync child"
        );
        let sync_tree = &harness.state.session.as_ref().unwrap().sync_tree;
        assert!(!sync_tree.is_dirty_sync(child_id));
        assert!(!sync_tree.is_dirty_sync(parent_id));

        // A second identical bufferless parent commit now deduplicates away,
        // confirming the prior commit fired strictly because of `children_dirty`.
        parent.commit();
        harness.roundtrip(&mut cli);
        assert!(
            committed_surface_states(&harness, parent_id).is_empty(),
            "bufferless parent commit with no dirty children must deduplicate away"
        );
    }

    fn assert_no_commit_after_disconnect(harness: &ServerHarness) {
        let msgs: Vec<SendType<Request>> = harness.rx.try_iter().collect();
        let disconnect_indices: Vec<usize> = msgs
            .iter()
            .enumerate()
            .filter_map(|(idx, msg)| {
                matches!(msg, SendType::Object(Request::ClientDisconnected(_))).then_some(idx)
            })
            .collect();
        assert_eq!(
            disconnect_indices.len(),
            1,
            "expected exactly one ClientDisconnected, got {msgs:?}"
        );
        let trailing = &msgs[disconnect_indices[0] + 1..];
        assert!(
            !trailing.iter().any(|msg| matches!(
                msg,
                SendType::RawBuffer(_)
                    | SendType::Object(Request::Surface(SurfaceRequest {
                        payload: SurfaceRequestPayload::Commit(_),
                        ..
                    }))
            )),
            "unexpected RawBuffer or Commit emitted after ClientDisconnected: {trailing:?}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_multi_surface_viewport_error_emits_no_commit_after_disconnect_wire() {
        // 1. Synchronized child OutOfBuffer during parent commit must not emit
        // RawBuffer or Commit for the parent after ClientDisconnected.
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let parent = cli.compositor().create_surface(&cli.qh, ());
            let child = cli.compositor().create_surface(&cli.qh, ());
            let _sub = cli
                .subcompositor()
                .get_subsurface(&child, &parent, &cli.qh, ());

            let child_vp = cli.viewporter().get_viewport(&child, &cli.qh, ());
            let (parent_buf1, _) = cli.make_shm_buffer(8, 8, 32);
            let (child_buf1, _) = cli.make_shm_buffer(8, 4, 32);
            child_vp.set_source(0.0, 0.0, 6.0, 4.0);
            child.attach(Some(&child_buf1), 0, 0);
            child.commit();
            parent.attach(Some(&parent_buf1), 0, 0);
            parent.commit();
            harness.roundtrip(&mut cli);
            let _ = harness.rx.try_iter().count();

            // Bufferless scale=2 on 8x4 yields logical 4x2 (< src 6x4), passing
            // viewport_pre_commit_hook and firing OutOfBuffer in child's commit
            // before Transaction::apply runs parent's commit.
            child.set_buffer_scale(2);
            child.commit();
            let (parent_buf2, _) = cli.make_shm_buffer(8, 8, 32);
            parent.attach(Some(&parent_buf2), 0, 0);
            parent.commit();

            let err = expect_protocol_error(&mut harness, &mut cli);
            assert_eq!(err.object_interface, "wp_viewport");
            assert_eq!(err.code, wp_viewport::Error::OutOfBuffer as u32);
            assert_no_commit_after_disconnect(&harness);
        }

        // 2. Parent BadSize in viewport_pre_commit_hook with a pending valid
        // sync child commit must not emit RawBuffer or Commit for the child
        // after ClientDisconnected.
        {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let parent = cli.compositor().create_surface(&cli.qh, ());
            let child = cli.compositor().create_surface(&cli.qh, ());
            let _sub = cli
                .subcompositor()
                .get_subsurface(&child, &parent, &cli.qh, ());

            let (parent_buf1, _) = cli.make_shm_buffer(8, 8, 32);
            let (child_buf1, _) = cli.make_shm_buffer(8, 8, 32);
            child.attach(Some(&child_buf1), 0, 0);
            child.commit();
            parent.attach(Some(&parent_buf1), 0, 0);
            parent.commit();
            harness.roundtrip(&mut cli);
            let _ = harness.rx.try_iter().count();

            let (child_buf2, _) = cli.make_shm_buffer(8, 8, 32);
            child.attach(Some(&child_buf2), 0, 0);
            child.commit();

            let parent_vp = cli.viewporter().get_viewport(&parent, &cli.qh, ());
            let (parent_buf2, _) = cli.make_shm_buffer(8, 8, 32);
            parent_vp.set_source(0.0, 0.0, 4.5, 4.5);
            parent.attach(Some(&parent_buf2), 0, 0);
            parent.commit();

            let err = expect_protocol_error(&mut harness, &mut cli);
            assert_eq!(err.object_interface, "wp_viewport");
            assert_eq!(err.code, wp_viewport::Error::BadSize as u32);
            assert_no_commit_after_disconnect(&harness);
        }
    }

    /// Queues 4092 outbound bytes on the server's 4 KiB `BufferedSocket`
    /// without flushing so the next 8-byte `wl_buffer.release` flushes against
    /// a closed client socket and synchronously emits `ClientDisconnected`
    /// inside `commit_impl`.
    fn queue_outbound_buffer_near_limit(cli: &ConnectedClient) {
        // Each `wl_display.sync` queues `wl_callback.done` (12 B) +
        // `wl_display.delete_id` (12 B) = 24 B; 170 syncs = 4080 B.
        for _ in 0..170 {
            let _ = cli
                .conn
                .display()
                .sync(&cli.qh, Arc::new(AtomicBool::new(false)));
        }
        // Destroying a throwaway surface queues one `wl_display.delete_id`
        // (12 B), bringing the server outbound buffer to 4092 / 4096 bytes.
        let filler = cli.compositor().create_surface(&cli.qh, ());
        filler.destroy();
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_buffer_release_disconnect_emits_no_commit_after_disconnect_wire() {
        for replace_with_new_buffer in [true, false] {
            let mut harness = ServerHarness::new();
            let mut cli = harness.connect_client();
            let surface = cli.compositor().create_surface(&cli.qh, ());
            let (buf1, _) = cli.make_shm_buffer(4, 4, 16);
            let buf2 = replace_with_new_buffer.then(|| cli.make_shm_buffer(4, 4, 16).0);

            surface.attach(Some(&buf1), 0, 0);
            surface.commit();
            harness.roundtrip(&mut cli);
            let _ = harness.rx.try_iter().count();

            queue_outbound_buffer_near_limit(&cli);
            surface.attach(buf2.as_ref(), 0, 0);
            surface.commit();
            cli.conn.flush().unwrap();
            drop(cli);

            harness
                .display
                .dispatch_clients(&mut harness.state)
                .unwrap();

            let msgs: Vec<SendType<Request>> = harness.rx.try_iter().collect();
            let disconnect_count = msgs
                .iter()
                .filter(|msg| matches!(msg, SendType::Object(Request::ClientDisconnected(_))))
                .count();
            assert_eq!(
                disconnect_count, 1,
                "expected exactly one ClientDisconnected (replace={replace_with_new_buffer}), got {msgs:?}"
            );
            assert!(
                !msgs.iter().any(|msg| matches!(
                    msg,
                    SendType::RawBuffer(_)
                        | SendType::Object(Request::Surface(SurfaceRequest {
                            payload: SurfaceRequestPayload::Commit(_),
                            ..
                        }))
                )),
                "unexpected RawBuffer or Commit emitted when wl_buffer.release disconnected client (replace={replace_with_new_buffer}): {msgs:?}"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_client_state_disconnected_deduplicates_event() {
        let harness = ServerHarness::new();
        let (srv, _cli) = UnixStream::pair().unwrap();
        let client = harness
            .display
            .handle()
            .insert_client(
                srv,
                Arc::new(ClientState::new(
                    harness.state.serializer.writer().into_inner(),
                )),
            )
            .unwrap();
        let client_state = client.get_data::<ClientState>().unwrap();
        assert!(!client_state.is_disconnected());

        client_state.disconnected(client.id(), DisconnectReason::ConnectionClosed);
        assert!(client_state.is_disconnected());
        client_state.disconnected(client.id(), DisconnectReason::ConnectionClosed);

        let disconnected: Vec<WireClientId> = harness
            .drain_requests()
            .into_iter()
            .filter_map(|req| match req {
                Request::ClientDisconnected(id) => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(disconnected, vec![client_state.id()]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_sync_surface_tree_skips_disconnected_client() {
        let mut harness = ServerHarness::new();
        let mut live_cli = harness.connect_client();
        let mut dead_cli = harness.connect_client();

        let live_surf = live_cli.compositor().create_surface(&live_cli.qh, ());
        let live_xdg = live_cli
            .xdg_wm_base()
            .get_xdg_surface(&live_surf, &live_cli.qh, ());
        let _live_tl = live_xdg.get_toplevel(&live_cli.qh, ());
        live_surf.commit();
        harness.roundtrip(&mut live_cli);
        harness.ensure_initial_toplevel_configure(&mut live_cli, 0);
        let live_buf = live_cli.make_1x1_buffer();
        live_surf.attach(Some(&live_buf), 0, 0);
        live_surf.commit();
        harness.roundtrip(&mut live_cli);

        let dead_surf = dead_cli.compositor().create_surface(&dead_cli.qh, ());
        let dead_xdg = dead_cli
            .xdg_wm_base()
            .get_xdg_surface(&dead_surf, &dead_cli.qh, ());
        let _dead_tl = dead_xdg.get_toplevel(&dead_cli.qh, ());
        dead_surf.commit();
        harness.roundtrip(&mut dead_cli);
        harness.ensure_initial_toplevel_configure(&mut dead_cli, 1);
        let dead_buf = dead_cli.make_1x1_buffer();
        dead_surf.attach(Some(&dead_buf), 0, 0);
        dead_surf.commit();
        harness.roundtrip(&mut dead_cli);

        let live_server_surface = harness.state.xdg_shell_state.toplevel_surfaces()[0]
            .wl_surface()
            .clone();
        let dead_server_surface = harness.state.xdg_shell_state.toplevel_surfaces()[1]
            .wl_surface()
            .clone();
        let live_id = WlSurfaceId::from_surface(&live_server_surface);
        let dead_id = WlSurfaceId::from_surface(&dead_server_surface);

        // Simulate `ClientState::disconnected` firing during an out-of-dispatch
        // `flush_clients()` before `wayland-backend` cleans up resources, so
        // `dead_server_surface.is_alive()` is still true when reconnect runs.
        let dead_client = dead_server_surface.client().unwrap();
        dead_client
            .get_data::<ClientState>()
            .unwrap()
            .disconnected(dead_client.id(), DisconnectReason::ConnectionClosed);
        assert!(dead_server_surface.is_alive());
        assert!(is_client_disconnected(&dead_server_surface));
        let _ = harness.drain_send_types();

        harness.state.handle_event(RecvType::Connected);
        let synced = harness.drain_send_types();
        let raw_buffers = synced
            .iter()
            .filter(|msg| matches!(msg, SendType::RawBuffer(_)))
            .count();
        assert_eq!(
            raw_buffers, 1,
            "reconnect sync must send RawBuffer only for live client: {synced:?}"
        );
        let committed_ids: Vec<WlSurfaceId> = synced
            .into_iter()
            .filter_map(|msg| match msg {
                SendType::Object(Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                })) => Some(surface.surface),
                _ => None,
            })
            .collect();
        assert_eq!(committed_ids, vec![live_id]);
        assert_ne!(dead_id, live_id);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_skip_zombie_roleless_commit_and_nonreactive_popup_configure_wire() {
    use std::os::fd::AsFd;

    use smithay::reexports::calloop::EventLoop;
    use smithay::wayland::shell::xdg::XdgPopupSurfaceData;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool::WlShmPool;
    use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::WlSubsurface;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
    use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_popup;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner::XdgPositioner;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::Serializer;
    use crate::serialization::wayland::Role;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;
    use crate::serialization::xdg_shell::PopupConfigure;
    use crate::serialization::xdg_shell::PopupConfigureKind;
    use crate::serialization::xdg_shell::PopupEvent;
    use crate::serialization::xdg_shell::PopupRequest;
    use crate::serialization::xdg_shell::PopupRequestPayload;
    use crate::serialization::xdg_shell::ToplevelRequest;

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
            if let smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } = event {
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

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer().into_inner())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
    let qh = event_queue.handle();
    let mut client_data = WireClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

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

    let shm_file = memfd::memfd_create(c"wprs-test-shm", MFdFlags::MFD_CLOEXEC).unwrap();
    unistd::ftruncate(&shm_file, 16).unwrap();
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
    state.handle_event(RecvType::Object(Event::Toplevel(
        crate::serialization::xdg_shell::ToplevelEvent::Configure(
            crate::serialization::xdg_shell::ToplevelConfigure {
                surface_id: tl_sid,
                new_size: (None, None).into(),
                suggested_bounds: None,
                decoration_mode: crate::serialization::xdg_shell::DecorationMode::Client,
                state: crate::serialization::xdg_shell::WindowState::ACTIVATED,
            },
        ),
    )));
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
        state.handle_event(RecvType::Object(Event::Popup(PopupEvent::Configure(
            PopupConfigure {
                surface_id: nonreactive_sid,
                position: (99, 88).into(),
                width: 300,
                height: 250,
                kind: extra_kind,
            },
        ))));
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

    state.handle_event(RecvType::Object(Event::Popup(PopupEvent::Configure(
        PopupConfigure {
            surface_id: reactive_sid,
            position: (30, 45).into(),
            width: 210,
            height: 110,
            kind: PopupConfigureKind::Reactive,
        },
    ))));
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

fn host_toplevel_configure(
    surface_id: WlSurfaceId,
    new_size: (Option<u32>, Option<u32>),
    decoration_mode: DecorationMode,
    state: WindowState,
) -> RecvType<Event> {
    RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
        ToplevelConfigure {
            surface_id,
            new_size: (
                new_size.0.and_then(NonZeroU32::new),
                new_size.1.and_then(NonZeroU32::new),
            )
                .into(),
            suggested_bounds: None,
            decoration_mode,
            state,
        },
    )))
}

fn assert_configure_sequence(
    actual: &[ClientConfigureEvent],
    decoration: Option<zxdg_toplevel_decoration_v1::Mode>,
    (width, height): (i32, i32),
    states: WindowState,
) {
    let mut expected = Vec::new();
    if let Some(mode) = decoration {
        expected.push(ClientConfigureEvent::Decoration(mode));
    }
    expected.push(ClientConfigureEvent::Toplevel {
        width,
        height,
        maximized: states.contains(WindowState::MAXIMIZED),
        fullscreen: states.contains(WindowState::FULLSCREEN),
        activated: states.contains(WindowState::ACTIVATED),
        resizing: states.contains(WindowState::RESIZING),
        suspended: states.contains(WindowState::SUSPENDED),
    });
    expected.push(ClientConfigureEvent::SurfaceConfigure);
    assert_eq!(actual, expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connected_toplevel_deferred_and_decoration_configures_wire() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    let surface = cli.compositor().create_surface(&cli.qh, ());
    let xdg_surf = cli.xdg_wm_base().get_xdg_surface(&surface, &cli.qh, ());
    let toplevel = xdg_surf.get_toplevel(&cli.qh, ());
    let dec = cli
        .xdg_deco_mgr()
        .get_toplevel_decoration(&toplevel, &cli.qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    toplevel.unset_maximized();
    harness.roundtrip(&mut cli);
    assert!(cli.data.configures.is_empty());

    surface.commit();
    harness.roundtrip(&mut cli);
    assert!(cli.data.configures.is_empty());

    let surface_id = harness.surface_id(&surface);
    harness.state.handle_event(host_toplevel_configure(
        surface_id,
        (Some(800), Some(600)),
        DecorationMode::Server,
        WindowState::ACTIVATED,
    ));
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ServerSide),
        (800, 600),
        WindowState::ACTIVATED,
    );

    // Post-commit no-op `set_mode(ServerSide)` emits a local configure without
    // forwarding a wire update to `wprsc`.
    let _ = harness.drain_send_types();
    cli.data.configures.clear();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (800, 600),
        WindowState::ACTIVATED,
    );
    assert!(harness.drain_send_types().is_empty());

    // Post-commit changing `set_mode(ClientSide)` forwards to `wprsc` and
    // suppresses any premature local configure.
    cli.data.configures.clear();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
    harness.roundtrip(&mut cli);
    assert!(cli.data.configures.is_empty());
    let forwarded = harness.drain_send_types();
    assert_eq!(forwarded.len(), 1);
    assert!(matches!(
        &forwarded[0],
        SendType::Object(Request::Surface(SurfaceRequest {
            surface: wire_surface,
            payload: SurfaceRequestPayload::Commit(st),
        })) if wire_surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl))
                    if tl.decoration_mode == Some(DecorationMode::Client)
            )
    ));

    // Post-commit changing `unset_mode()` forwards to `wprsc` and suppresses
    // a premature local configure; repeating `unset_mode()` as a no-op emits
    // a local configure without forwarding.
    cli.data.configures.clear();
    dec.unset_mode();
    harness.roundtrip(&mut cli);
    assert!(cli.data.configures.is_empty());
    let forwarded = harness.drain_send_types();
    assert_eq!(forwarded.len(), 1);
    assert!(matches!(
        &forwarded[0],
        SendType::Object(Request::Surface(SurfaceRequest {
            surface: wire_surface,
            payload: SurfaceRequestPayload::Commit(st),
        })) if wire_surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl)) if tl.decoration_mode.is_none()
            )
    ));

    cli.data.configures.clear();
    dec.unset_mode();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (800, 600),
        WindowState::ACTIVATED,
    );
    assert!(harness.drain_send_types().is_empty());

    // Late `get_toplevel_decoration` created AFTER initial configure still
    // receives its mandatory initial `zxdg_toplevel_decoration_v1.configure`.
    let surf2 = cli.compositor().create_surface(&cli.qh, ());
    let xdg2 = cli.xdg_wm_base().get_xdg_surface(&surf2, &cli.qh, ());
    let tl2 = xdg2.get_toplevel(&cli.qh, ());
    surf2.commit();
    harness.roundtrip(&mut cli);
    let surf2_id = harness.surface_id(&surf2);
    harness.state.handle_event(host_toplevel_configure(
        surf2_id,
        (None, None),
        DecorationMode::Client,
        WindowState::ACTIVATED,
    ));
    harness.roundtrip(&mut cli);
    cli.data.configures.clear();

    let _dec2 = cli
        .xdg_deco_mgr()
        .get_toplevel_decoration(&tl2, &cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ClientSide),
        (0, 0),
        WindowState::ACTIVATED,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_detached_toplevel_deferred_decoration_and_remap_configures_wire() {
    let mut harness = ServerHarness::new_detached();
    let mut cli = harness.connect_client();

    let surface = cli.compositor().create_surface(&cli.qh, ());
    let xdg_surf = cli.xdg_wm_base().get_xdg_surface(&surface, &cli.qh, ());
    let toplevel = xdg_surf.get_toplevel(&cli.qh, ());
    let dec = cli
        .xdg_deco_mgr()
        .get_toplevel_decoration(&toplevel, &cli.qh, ());
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    toplevel.set_maximized();
    toplevel.set_fullscreen(None);
    harness.roundtrip(&mut cli);
    assert!(cli.data.configures.is_empty());

    let max_fs_act = WindowState::MAXIMIZED | WindowState::FULLSCREEN | WindowState::ACTIVATED;
    surface.commit();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ServerSide),
        (0, 0),
        max_fs_act,
    );

    cli.data.configures.clear();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ClientSide),
        (0, 0),
        max_fs_act,
    );

    cli.data.configures.clear();
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ServerSide),
        (0, 0),
        max_fs_act,
    );

    cli.data.configures.clear();
    dec.unset_mode();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ClientSide),
        (0, 0),
        max_fs_act,
    );

    cli.data.configures.clear();
    toplevel.unset_maximized();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (0, 0),
        WindowState::FULLSCREEN | WindowState::ACTIVATED,
    );

    cli.data.configures.clear();
    toplevel.unset_fullscreen();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(&cli.data.configures, None, (0, 0), WindowState::ACTIVATED);

    cli.data.configures.clear();
    toplevel.set_fullscreen(None);
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (0, 0),
        WindowState::FULLSCREEN | WindowState::ACTIVATED,
    );

    cli.data.configures.clear();
    toplevel.unset_fullscreen();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(&cli.data.configures, None, (0, 0), WindowState::ACTIVATED);

    // Re-request ServerSide, Maximized, and Fullscreen before mapping so unmap
    // exercises resetting maximized/fullscreen while keeping
    // `zxdg_toplevel_decoration_v1` mode across remap.
    dec.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    toplevel.set_maximized();
    toplevel.set_fullscreen(None);
    harness.roundtrip(&mut cli);

    let buffer = cli.make_1x1_buffer();
    cli.data.configures.clear();
    surface.attach(Some(&buffer), 0, 0);
    surface.commit();
    harness.roundtrip(&mut cli);
    assert!(cli.data.configures.is_empty());

    surface.attach(None, 0, 0);
    surface.commit();
    harness.roundtrip(&mut cli);
    assert!(cli.data.configures.is_empty());

    surface.commit();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ServerSide),
        (0, 0),
        WindowState::ACTIVATED,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_connected_to_detached_toplevel_requests_preserve_host_state_wire() {
    let mut harness = ServerHarness::new();
    let mut cli = harness.connect_client();

    // Window 1: has a decoration object with `decoration_mode == None`, stale
    // client-requested `maximized = Some(true)` and `fullscreen = Some(true)`,
    // and a host configure with ServerSide, Suspended | Resizing (neither
    // Maximized, Fullscreen, nor Activated).
    let surf1 = cli.compositor().create_surface(&cli.qh, ());
    let xdg1 = cli.xdg_wm_base().get_xdg_surface(&surf1, &cli.qh, ());
    let tl1 = xdg1.get_toplevel(&cli.qh, ());
    let _dec1 = cli
        .xdg_deco_mgr()
        .get_toplevel_decoration(&tl1, &cli.qh, ());
    tl1.set_maximized();
    tl1.set_fullscreen(None);
    surf1.commit();
    harness.roundtrip(&mut cli);
    let surf1_id = harness.surface_id(&surf1);
    harness.state.handle_event(host_toplevel_configure(
        surf1_id,
        (Some(800), Some(600)),
        DecorationMode::Server,
        WindowState::SUSPENDED | WindowState::RESIZING,
    ));

    // Window 2: no decoration object yet, stale client-requested
    // `maximized = Some(false)` and `fullscreen = Some(true)`, and a host
    // configure with ServerSide, Suspended | Resizing | Maximized.
    let surf2 = cli.compositor().create_surface(&cli.qh, ());
    let xdg2 = cli.xdg_wm_base().get_xdg_surface(&surf2, &cli.qh, ());
    let tl2 = xdg2.get_toplevel(&cli.qh, ());
    tl2.unset_maximized();
    tl2.set_fullscreen(None);
    surf2.commit();
    harness.roundtrip(&mut cli);
    let surf2_id = harness.surface_id(&surf2);
    harness.state.handle_event(host_toplevel_configure(
        surf2_id,
        (Some(640), Some(480)),
        DecorationMode::Server,
        WindowState::SUSPENDED | WindowState::RESIZING | WindowState::MAXIMIZED,
    ));
    harness.roundtrip(&mut cli);

    // Disconnect wprsc.
    harness.state.serializer.set_other_end_connected(false);
    harness.state.end_session();

    // Detached `set_fullscreen` on Window 1 unsets `Resizing`, sets
    // `Fullscreen`, and preserves `ServerSide` (no Decoration event),
    // `Maximized: false`, `Activated: false`, and `Suspended: true`.
    cli.data.configures.clear();
    tl1.set_fullscreen(None);
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (800, 600),
        WindowState::FULLSCREEN | WindowState::SUSPENDED,
    );

    cli.data.configures.clear();
    tl1.unset_fullscreen();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (800, 600),
        WindowState::SUSPENDED,
    );

    cli.data.configures.clear();
    tl1.set_maximized();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (800, 600),
        WindowState::MAXIMIZED | WindowState::SUSPENDED,
    );

    cli.data.configures.clear();
    tl1.unset_maximized();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        None,
        (800, 600),
        WindowState::SUSPENDED,
    );

    // Late `get_toplevel_decoration` on detached Window 2 unsets `Resizing`,
    // preserves host-configured `ServerSide`, `Maximized: true`,
    // `Fullscreen: false`, `Activated: false`, and `Suspended: true`.
    cli.data.configures.clear();
    let dec2 = cli
        .xdg_deco_mgr()
        .get_toplevel_decoration(&tl2, &cli.qh, ());
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ServerSide),
        (640, 480),
        WindowState::MAXIMIZED | WindowState::SUSPENDED,
    );

    // Detached `set_mode(ClientSide)`, `set_mode(ServerSide)`, and
    // `unset_mode()` update only `decoration_mode` without clobbering host
    // states.
    cli.data.configures.clear();
    dec2.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ClientSide),
        (640, 480),
        WindowState::MAXIMIZED | WindowState::SUSPENDED,
    );

    cli.data.configures.clear();
    dec2.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ServerSide),
        (640, 480),
        WindowState::MAXIMIZED | WindowState::SUSPENDED,
    );

    cli.data.configures.clear();
    dec2.unset_mode();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ClientSide),
        (640, 480),
        WindowState::MAXIMIZED | WindowState::SUSPENDED,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_decoration_defers_while_connected_and_uncommitted_wire() {
    // Start with a prior session, then drop transport connectivity before
    // `end_session` runs so detached-created toplevels receive fallback initial
    // configures while `self.session` still holds the prior session.
    let mut harness = ServerHarness::new();
    harness.state.serializer.set_other_end_connected(false);
    assert!(!harness.state.is_connected());
    let mut cli = harness.connect_client();

    // Window 1: configured while detached with ServerSide decoration.
    let surf1 = cli.compositor().create_surface(&cli.qh, ());
    let xdg1 = cli.xdg_wm_base().get_xdg_surface(&surf1, &cli.qh, ());
    let tl1 = xdg1.get_toplevel(&cli.qh, ());
    let dec1 = cli
        .xdg_deco_mgr()
        .get_toplevel_decoration(&tl1, &cli.qh, ());
    dec1.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    surf1.commit();
    harness.roundtrip(&mut cli);
    let surf1_id = harness.surface_id(&surf1);
    assert_configure_sequence(
        &cli.data.configures,
        Some(zxdg_toplevel_decoration_v1::Mode::ServerSide),
        (0, 0),
        WindowState::ACTIVATED,
    );

    // Window 2: configured while detached without a decoration object yet.
    cli.data.configures.clear();
    let surf2 = cli.compositor().create_surface(&cli.qh, ());
    let xdg2 = cli.xdg_wm_base().get_xdg_surface(&surf2, &cli.qh, ());
    let tl2 = xdg2.get_toplevel(&cli.qh, ());
    surf2.commit();
    harness.roundtrip(&mut cli);
    assert_configure_sequence(&cli.data.configures, None, (0, 0), WindowState::ACTIVATED);

    // Enter the connected-before-sync window: `accept_loop` flips
    // `other_end_connected = true` while neither surface is committed in the
    // session yet (`is_connected() == true && !is_surface_committed`).
    harness.state.serializer.set_other_end_connected(true);
    assert!(harness.state.is_connected());
    cli.data.configures.clear();
    let _ = harness.drain_send_types();

    dec1.set_mode(zxdg_toplevel_decoration_v1::Mode::ClientSide);
    harness.roundtrip(&mut cli);
    assert!(
        cli.data.configures.is_empty(),
        "request_mode must defer without sending a stale configure while connected and uncommitted"
    );
    assert!(harness.drain_send_types().is_empty());

    // Also cover a fresh empty `ClientSession` before `sync_surface_tree`.
    harness.state.session = Some(crate::server::ClientSession::new());
    dec1.unset_mode();
    let _dec2 = cli
        .xdg_deco_mgr()
        .get_toplevel_decoration(&tl2, &cli.qh, ());
    harness.roundtrip(&mut cli);
    assert!(
        cli.data.configures.is_empty(),
        "unset_mode and new_decoration must defer without sending a stale configure while connected and uncommitted"
    );
    assert!(harness.drain_send_types().is_empty());

    // Reconnect sync delivers the buffered `decoration_mode: None` for `surf1`.
    harness.state.handle_event(RecvType::Connected);
    let synced_surf1: Vec<_> = harness
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surf1_id => Some(st),
            _ => None,
        })
        .collect();
    assert_eq!(synced_surf1.len(), 1);
    assert!(matches!(
        &synced_surf1[0].role,
        Some(Role::XdgToplevel(tl)) if tl.decoration_mode.is_none()
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_configure_forwards_suggested_bounds_wire() {
    use smithay::reexports::calloop::EventLoop;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::Serializer;
    use crate::serialization::geometry::Size;
    use crate::serialization::xdg_shell::DecorationMode;
    use crate::serialization::xdg_shell::ToplevelConfigure;
    use crate::serialization::xdg_shell::ToplevelEvent;
    use crate::serialization::xdg_shell::WindowState;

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
            if let smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } = event {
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
    state.handle_event(RecvType::Connected);

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer().into_inner())),
        )
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut eq: EventQueue<BoundsClientData> = conn.new_event_queue();
    let qh = eq.handle();
    let mut cd = BoundsClientData::default();
    let _registry = conn.display().get_registry(&qh, ());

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
        state.handle_event(RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
            ToplevelConfigure {
                surface_id: sid,
                new_size: (None, None).into(),
                suggested_bounds,
                decoration_mode: DecorationMode::Client,
                state: WindowState::ACTIVATED,
            },
        ))));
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

    // 5. `(0, 0)` normalizes to `None` and does not re-emit `configure_bounds`.
    assert_eq!(send_bounds(Some(Size { w: 0, h: 0 })), (5, vec![]));

    // 6. Single-axis zero bounds are preserved per xdg-shell v4.
    assert_eq!(
        send_bounds(Some(Size { w: 1280, h: 0 })),
        (6, vec![(1280, 0)]),
    );
    assert_eq!(
        send_bounds(Some(Size { w: 0, h: 720 })),
        (7, vec![(0, 720)]),
    );

    // 7. Out-of-range `u32` bounds clamp to `i32::MAX` instead of wrapping negative.
    assert_eq!(
        send_bounds(Some(Size {
            w: u32::MAX,
            h: 900,
        })),
        (8, vec![(i32::MAX, 900)]),
    );
}

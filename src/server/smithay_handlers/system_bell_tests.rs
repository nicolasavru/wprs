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

//! Server wire tests for `xdg_system_bell_v1`.

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::serialization::PriorityReceiver;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::protocol::ProtocolError;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay::wayland::xdg_system_bell::XdgSystemBellHandler;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
use smithay_client_toolkit::reexports::protocols::xdg::system_bell::v1::client::xdg_system_bell_v1::XdgSystemBellV1;

use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::SystemBellRequest;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Default)]
struct SbClientData {
    compositor: Option<WlCompositor>,
    xdg_wm_base: Option<XdgWmBase>,
    system_bell_global: Option<(u32, u32)>,
    system_bell: Option<XdgSystemBellV1>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for SbClientData {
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
                "xdg_system_bell_v1" => {
                    state.system_bell_global = Some((name, version));
                    state.system_bell = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for SbClientData {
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

smithay_client_toolkit::reexports::client::delegate_noop!(SbClientData: ignore WlCompositor);
smithay_client_toolkit::reexports::client::delegate_noop!(SbClientData: ignore WlSurface);
smithay_client_toolkit::reexports::client::delegate_noop!(SbClientData: ignore XdgWmBase);
smithay_client_toolkit::reexports::client::delegate_noop!(SbClientData: ignore XdgSurface);
smithay_client_toolkit::reexports::client::delegate_noop!(SbClientData: ignore XdgToplevel);
smithay_client_toolkit::reexports::client::delegate_noop!(SbClientData: ignore XdgSystemBellV1);

struct SbWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<Connection>,
    queue: Option<EventQueue<SbClientData>>,
    qh: QueueHandle<SbClientData>,
    client_data: SbClientData,
}

impl Drop for SbWireHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl SbWireHarness {
    fn new(connected: bool) -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
            );
            state.handle_event(
                conn_id,
                crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                    crate::serialization::wayland::OutputEvent::SyncComplete,
                )),
            );
            (conn_id, rx)
        } else {
            (0, PriorityReceiver::empty())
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
        let _reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: SbClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn connect_wprsc(&mut self) {
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = conn_id;
        self.rx = rx;
        self.state.handle_event(
            conn_id,
            RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
        );
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                crate::serialization::wayland::OutputEvent::SyncComplete,
            )),
        );
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state.handle_event(conn_id, RecvType::Disconnected);
    }

    fn roundtrip(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip(&mut self) -> Option<ProtocolError> {
        let conn = self.conn.as_ref().expect("connection active");
        let queue = self.queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        let _ = conn.flush();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        for _ in 0..64 {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            let _ = queue.dispatch_pending(&mut self.client_data);
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(err) = conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        conn.protocol_error()
    }

    fn server_surface_id(&self, surface: &WlSurface) -> WlSurfaceId {
        let proto_id = surface.id().protocol_id();
        self.state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == proto_id).then_some(sid))
            .expect("Expected surface in server object_map.")
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_system_bell_v1_ring_surface_resolution_and_suppression_wire() {
    let mut h = SbWireHarness::new(true);
    assert_eq!(
        h.client_data.system_bell_global.map(|(_, version)| version),
        Some(1),
        "wprsd must advertise xdg_system_bell_v1 at version 1."
    );
    let bell = h
        .client_data
        .system_bell
        .clone()
        .expect("wprsd must advertise xdg_system_bell_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    // Committed toplevel surface A, uncommitted bare surface B, and
    // uncommitted xdg_toplevel surface C.
    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let _tl_a = xdg_a.get_toplevel(&h.qh, ());
    surface_a.commit();

    let surface_b = compositor.create_surface(&h.qh, ());

    let surface_c = compositor.create_surface(&h.qh, ());
    let xdg_c = xdg_wm_base.get_xdg_surface(&surface_c, &h.qh, ());
    let tl_c = xdg_c.get_toplevel(&h.qh, ());

    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    let object_map_len_before = h.state.object_map.len();
    h.drain_requests();

    // 1. `ring(Some(committed_surface))` and `ring(None)` forward cleanly.
    bell.ring(Some(&surface_a));
    bell.ring(None);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let cs_a = match &reqs[0] {
        Request::SystemBell(SystemBellRequest { surface: Some(cs) }) => {
            assert_eq!(cs.surface, sid_a);
            *cs
        },
        other => panic!("Expected SystemBell(Some(cs_a)), got {other:?}"),
    };
    assert_eq!(
        reqs[1],
        Request::SystemBell(SystemBellRequest { surface: None })
    );

    // 2. Unindexed bare surface B degrades cleanly to `surface: None` without
    //    inserting into `object_map`, and uncommitted toplevel surface C
    //    degrades to `surface: None` until committed.
    bell.ring(Some(&surface_b));
    bell.ring(Some(&surface_c));
    h.roundtrip();
    assert_eq!(
        h.state.object_map.len(),
        object_map_len_before,
        "ring() on an unindexed surface must not insert into object_map."
    );
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::SystemBell(SystemBellRequest { surface: None }),
            Request::SystemBell(SystemBellRequest { surface: None }),
        ]
    );

    // Once C commits, `ring(Some(&surface_c))` forwards `Some(cs_c)`.
    surface_c.commit();
    h.roundtrip();
    let sid_c = h.server_surface_id(&surface_c);
    h.drain_requests();
    bell.ring(Some(&surface_c));
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::SystemBell(SystemBellRequest {
            surface: Some(ClientSurface {
                client: cs_a.client,
                surface: sid_c,
            }),
        })]
    );

    // 3. Dead `WlSurface` (`!is_alive()`) is ignored cleanly.
    let oid_c = h.state.object_map.get(&sid_c).unwrap().clone();
    let server_client = h.state.dh.get_client(oid_c.clone()).unwrap();
    let server_surface_c: ServerWlSurface = server_client
        .object_from_protocol_id(&h.state.dh, oid_c.protocol_id())
        .unwrap();
    assert!(server_surface_c.is_alive());
    tl_c.destroy();
    xdg_c.destroy();
    surface_c.destroy();
    h.roundtrip();
    h.drain_requests();
    assert!(!server_surface_c.is_alive());
    XdgSystemBellHandler::ring(&mut h.state, Some(server_surface_c));
    assert!(
        h.drain_requests().is_empty(),
        "ring() for a dead WlSurface must be ignored."
    );

    // 4. Detached (`wprsc` disconnected) suppresses rings, and reconnect does
    //    not replay them (fire-and-forget), while subsequent rings forward.
    h.disconnect_wprsc();
    bell.ring(Some(&surface_a));
    bell.ring(None);
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert!(
        !resync_reqs
            .iter()
            .any(|req| matches!(req, Request::SystemBell(_))),
        "Reconnect resync must not replay detached system bells: {resync_reqs:?}"
    );

    bell.ring(Some(&surface_a));
    bell.ring(None);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::SystemBell(SystemBellRequest {
                surface: Some(cs_a),
            }),
            Request::SystemBell(SystemBellRequest { surface: None }),
        ]
    );

    // 5. Explicit destructor `bell.destroy()` succeeds cleanly with no error.
    bell.destroy();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying xdg_system_bell_v1 must not trigger a protocol error."
    );
}

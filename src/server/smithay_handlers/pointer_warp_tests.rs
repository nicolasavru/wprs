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

//! Server wire tests for `wp_pointer_warp_v1`.

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_pointer::WlPointer as ServerWlPointer;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay::utils::Point as SmithayPoint;
use smithay::utils::Serial;
use smithay::wayland::pointer_warp::PointerWarpHandler;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::protocols::wp::pointer_warp::v1::client::wp_pointer_warp_v1::WpPointerWarpV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::geometry::Point;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::PointerWarpRequest;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Default)]
struct PointerWarpWireClientData {
    compositor: Option<wl_compositor::WlCompositor>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    seat: Option<wl_seat::WlSeat>,
    pointer: Option<wl_pointer::WlPointer>,
    pointer_warp_global: Option<(u32, u32)>,
    pointer_warp: Option<WpPointerWarpV1>,
    last_pointer_enter_serial: Option<u32>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for PointerWarpWireClientData {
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
                "wl_seat" => {
                    let seat: wl_seat::WlSeat = registry.bind(name, version.min(7), qh, ());
                    if state.seat.is_none() {
                        state.pointer = Some(seat.get_pointer(qh, ()));
                        state.seat = Some(seat);
                    }
                },
                "wp_pointer_warp_v1" => {
                    state.pointer_warp_global = Some((name, version));
                    state.pointer_warp = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for PointerWarpWireClientData {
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

impl Dispatch<wl_pointer::WlPointer, ()> for PointerWarpWireClientData {
    fn event(
        state: &mut Self,
        _proxy: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_pointer::Event::Enter { serial, .. } = event {
            state.last_pointer_enter_serial = Some(serial);
        }
    }
}

delegate_noop!(PointerWarpWireClientData: ignore wl_compositor::WlCompositor);
delegate_noop!(PointerWarpWireClientData: ignore wl_surface::WlSurface);
delegate_noop!(PointerWarpWireClientData: ignore wl_seat::WlSeat);
delegate_noop!(PointerWarpWireClientData: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(PointerWarpWireClientData: ignore xdg_surface::XdgSurface);
delegate_noop!(PointerWarpWireClientData: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(PointerWarpWireClientData: ignore WpPointerWarpV1);

struct ExtraPointerWarpClient {
    conn: Connection,
    queue: EventQueue<PointerWarpWireClientData>,
    qh: QueueHandle<PointerWarpWireClientData>,
    client_data: PointerWarpWireClientData,
}

struct PointerWarpWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<Connection>,
    queue: Option<EventQueue<PointerWarpWireClientData>>,
    qh: QueueHandle<PointerWarpWireClientData>,
    client_data: PointerWarpWireClientData,
}

impl Drop for PointerWarpWireHarness {
    fn drop(&mut self) {
        // Close the client socket and dispatch EOF before `display` drops so
        // Smithay clears `PrivateSurfaceData`'s self-referential `children`
        // entries instead of leaking `WlSurface`s under LeakSanitizer.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl PointerWarpWireHarness {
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
            (0, crate::serialization::PriorityReceiver::empty())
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
            client_data: PointerWarpWireClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn add_extra_client(&mut self) -> ExtraPointerWarpClient {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());
        let mut extra = ExtraPointerWarpClient {
            conn,
            queue,
            qh,
            client_data: PointerWarpWireClientData::default(),
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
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

    fn roundtrip_extra(&mut self, extra: &mut ExtraPointerWarpClient) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = extra.conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = extra.queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = extra.queue.dispatch_pending(&mut extra.client_data);
            if let Some(err) = extra.conn.protocol_error() {
                panic!("unexpected extra client protocol error: {err:?}");
            }
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("extra roundtrip did not finish");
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
        self.state.handle_event(conn_id, RecvType::Disconnected);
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

fn send_pointer_enter(h: &mut PointerWarpWireHarness, surface_id: WlSurfaceId, host_serial: u32) {
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id,
            position: Point { x: 10.0, y: 20.0 },
            kind: PointerEventKind::Enter {
                serial: host_serial,
            },
        }])),
    );
}

fn send_pointer_leave(h: &mut PointerWarpWireHarness, surface_id: WlSurfaceId, host_serial: u32) {
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id,
            position: Point { x: 10.0, y: 20.0 },
            kind: PointerEventKind::Leave {
                serial: host_serial,
            },
        }])),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_warp_v1_forwarding_validation_isolation_and_suppression_wire() {
    let mut h = PointerWarpWireHarness::new(true);
    assert_eq!(
        h.client_data
            .pointer_warp_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise wp_pointer_warp_v1 at version 1."
    );
    let warp_mgr = h
        .client_data
        .pointer_warp
        .clone()
        .expect("wprsd must advertise wp_pointer_warp_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let pointer_a = h.client_data.pointer.clone().unwrap();

    // Committed toplevel surface A1, second committed surface A2 (same client),
    // unindexed bare surface U1, and uncommitted toplevel surface U2.
    let surface_a1 = compositor.create_surface(&h.qh, ());
    let xdg_a1 = xdg_wm_base.get_xdg_surface(&surface_a1, &h.qh, ());
    let _tl_a1 = xdg_a1.get_toplevel(&h.qh, ());
    surface_a1.commit();

    let surface_a2 = compositor.create_surface(&h.qh, ());
    let xdg_a2 = xdg_wm_base.get_xdg_surface(&surface_a2, &h.qh, ());
    let tl_a2 = xdg_a2.get_toplevel(&h.qh, ());
    surface_a2.commit();

    let surface_u1 = compositor.create_surface(&h.qh, ());

    let surface_u2 = compositor.create_surface(&h.qh, ());
    let xdg_u2 = xdg_wm_base.get_xdg_surface(&surface_u2, &h.qh, ());
    let _tl_u2 = xdg_u2.get_toplevel(&h.qh, ());

    h.roundtrip();
    let sid_a1 = h.server_surface_id(&surface_a1);
    let sid_a2 = h.server_surface_id(&surface_a2);
    let object_map_len_before = h.state.object_map.len();
    h.drain_requests();

    // 1. Before any pointer enter (`current_focus() == None`), warps are ignored.
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 12.5, 24.25, 1);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer without pointer focus must be ignored."
    );

    // 2. Deliver host pointer enter (host serial 4242) -> client receives
    //    server enter serial mapped in `SerialMap`.
    send_pointer_enter(&mut h, sid_a1, 4242);
    h.roundtrip();
    let server_enter_serial = h
        .client_data
        .last_pointer_enter_serial
        .expect("Client must receive wl_pointer.enter serial.");
    h.drain_requests();

    // Valid focused warp forwards exact coordinates and translated host serial,
    // and repeated warps keep working because `SerialMap::get` is non-destructive.
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 42.5, 19.25, server_enter_serial);
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 80.0, 12.75, server_enter_serial);
    warp_mgr.warp_pointer(&surface_a2, &pointer_a, 5.5, 6.5, server_enter_serial);
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 3);
    let cs_a1 = match &reqs[0] {
        Request::PointerWarp(PointerWarpRequest {
            surface,
            position,
            serial,
        }) => {
            assert_eq!(surface.surface, sid_a1);
            assert_eq!(*position, Point { x: 42.5, y: 19.25 });
            assert_eq!(*serial, 4242);
            *surface
        },
        other => panic!("Expected Request::PointerWarp, got {other:?}"),
    };
    let cs_a2 = ClientSurface {
        client: cs_a1.client,
        surface: sid_a2,
    };
    assert_eq!(
        reqs[1],
        Request::PointerWarp(PointerWarpRequest {
            surface: cs_a1,
            position: Point { x: 80.0, y: 12.75 },
            serial: 4242,
        })
    );
    assert_eq!(
        reqs[2],
        Request::PointerWarp(PointerWarpRequest {
            surface: cs_a2,
            position: Point { x: 5.5, y: 6.5 },
            serial: 4242,
        })
    );
    assert_eq!(
        h.state
            .active_session()
            .unwrap()
            .serial_map
            .get_entry(server_enter_serial.into())
            .map(|e| e.host_serial),
        Some(4242),
        "warp_pointer must use non-destructive SerialMap::get."
    );

    // 3. Unknown serial is ignored.
    warp_mgr.warp_pointer(
        &surface_a1,
        &pointer_a,
        10.0,
        10.0,
        server_enter_serial.wrapping_add(999),
    );
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer with unknown serial must be ignored."
    );

    // 4. Unindexed and uncommitted surfaces are ignored without polluting
    //    `object_map`; once committed, warping succeeds.
    warp_mgr.warp_pointer(&surface_u1, &pointer_a, 1.0, 2.0, server_enter_serial);
    warp_mgr.warp_pointer(&surface_u2, &pointer_a, 3.0, 4.0, server_enter_serial);
    h.roundtrip();
    assert_eq!(
        h.state.object_map.len(),
        object_map_len_before,
        "warp_pointer on unindexed surface must not insert into object_map."
    );
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer on unindexed/uncommitted surfaces must be ignored."
    );

    surface_u2.commit();
    h.roundtrip();
    let sid_u2 = h.server_surface_id(&surface_u2);
    h.drain_requests();
    warp_mgr.warp_pointer(&surface_u2, &pointer_a, 3.5, 4.5, server_enter_serial);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::PointerWarp(PointerWarpRequest {
            surface: ClientSurface {
                client: cs_a1.client,
                surface: sid_u2,
            },
            position: Point { x: 3.5, y: 4.5 },
            serial: 4242,
        })]
    );

    // Resolve live server-side `WlSurface` and `WlPointer` handles for Client A.
    let oid_a1 = h.state.object_map.get(&sid_a1).unwrap().clone();
    let server_client_a = h.state.dh.get_client(oid_a1.clone()).unwrap();
    let server_surface_a1: ServerWlSurface = server_client_a
        .object_from_protocol_id(&h.state.dh, oid_a1.protocol_id())
        .unwrap();
    let server_pointer_a: ServerWlPointer = server_client_a
        .object_from_protocol_id(&h.state.dh, pointer_a.id().protocol_id())
        .unwrap();
    let oid_a2 = h.state.object_map.get(&sid_a2).unwrap().clone();
    let server_surface_a2: ServerWlSurface = server_client_a
        .object_from_protocol_id(&h.state.dh, oid_a2.protocol_id())
        .unwrap();

    // 5. Non-finite coordinates are ignored.
    for (x, y) in [
        (f64::NAN, 10.0),
        (10.0, f64::NAN),
        (f64::INFINITY, 10.0),
        (10.0, f64::NEG_INFINITY),
    ] {
        PointerWarpHandler::warp_pointer(
            &mut h.state,
            server_surface_a1.clone(),
            server_pointer_a.clone(),
            SmithayPoint::from((x, y)),
            Serial::from(server_enter_serial),
        );
    }
    assert!(
        h.drain_requests().is_empty(),
        "Non-finite coordinates must be ignored."
    );

    // 6. Dead surface (`!is_alive()`) is ignored.
    tl_a2.destroy();
    xdg_a2.destroy();
    surface_a2.destroy();
    h.roundtrip();
    h.drain_requests();
    assert!(!server_surface_a2.is_alive());
    PointerWarpHandler::warp_pointer(
        &mut h.state,
        server_surface_a2,
        server_pointer_a,
        SmithayPoint::from((12.0, 14.0)),
        Serial::from(server_enter_serial),
    );
    assert!(
        h.drain_requests().is_empty(),
        "Dead wl_surface must be ignored."
    );

    // 7. Cross-client isolation: while Client A holds focus, Client B cannot
    //    warp onto Client B's surface, and mismatched surface/pointer clients
    //    are ignored.
    let mut client_b = h.add_extra_client();
    let comp_b = client_b.client_data.compositor.clone().unwrap();
    let wm_b = client_b.client_data.xdg_wm_base.clone().unwrap();
    let pointer_b = client_b.client_data.pointer.clone().unwrap();
    let warp_mgr_b = client_b
        .client_data
        .pointer_warp
        .clone()
        .expect("Second client must bind wp_pointer_warp_v1.");
    let surface_b = comp_b.create_surface(&client_b.qh, ());
    let xdg_b = wm_b.get_xdg_surface(&surface_b, &client_b.qh, ());
    let _tl_b = xdg_b.get_toplevel(&client_b.qh, ());
    surface_b.commit();
    h.roundtrip_extra(&mut client_b);
    let oid_b = h
        .state
        .object_map
        .values()
        .find(|oid| {
            oid.protocol_id() == surface_b.id().protocol_id()
                && h.state.dh.get_client((*oid).clone()).ok().as_ref() != Some(&server_client_a)
        })
        .expect("Client B surface must be registered in object_map.")
        .clone();
    let server_client_b = h.state.dh.get_client(oid_b).unwrap();
    assert_ne!(server_client_a, server_client_b);
    let server_pointer_b: ServerWlPointer = server_client_b
        .object_from_protocol_id(&h.state.dh, pointer_b.id().protocol_id())
        .unwrap();
    h.drain_requests();

    warp_mgr_b.warp_pointer(&surface_b, &pointer_b, 20.0, 30.0, server_enter_serial);
    h.roundtrip_extra(&mut client_b);
    assert!(
        h.drain_requests().is_empty(),
        "Unfocused Client B must not be allowed to warp while Client A has focus."
    );

    PointerWarpHandler::warp_pointer(
        &mut h.state,
        server_surface_a1.clone(),
        server_pointer_b,
        SmithayPoint::from((20.0, 30.0)),
        Serial::from(server_enter_serial),
    );
    assert!(
        h.drain_requests().is_empty(),
        "Mismatched surface/pointer client ownership must be ignored."
    );

    // Dead pointer (`!is_alive()`) is ignored.
    let second_pointer_a = h.client_data.seat.as_ref().unwrap().get_pointer(&h.qh, ());
    h.roundtrip();
    let server_second_pointer_a: ServerWlPointer = server_client_a
        .object_from_protocol_id(&h.state.dh, second_pointer_a.id().protocol_id())
        .unwrap();
    second_pointer_a.release();
    h.roundtrip();
    assert!(!server_second_pointer_a.is_alive());
    PointerWarpHandler::warp_pointer(
        &mut h.state,
        server_surface_a1,
        server_second_pointer_a,
        SmithayPoint::from((12.0, 14.0)),
        Serial::from(server_enter_serial),
    );
    assert!(
        h.drain_requests().is_empty(),
        "Dead wl_pointer must be ignored."
    );

    // 8. After `wl_pointer.leave`, Client A no longer holds focus so warps are
    //    ignored until focus returns.
    send_pointer_leave(&mut h, sid_a1, 4243);
    h.roundtrip();
    h.drain_requests();
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 15.0, 16.0, server_enter_serial);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "warp_pointer after wl_pointer.leave must be ignored."
    );

    send_pointer_enter(&mut h, sid_a1, 4343);
    h.roundtrip();
    let enter_serial_2 = h
        .client_data
        .last_pointer_enter_serial
        .expect("Client must receive second wl_pointer.enter serial.");
    h.drain_requests();

    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 25.0, 35.0, enter_serial_2);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::PointerWarp(PointerWarpRequest {
            surface: cs_a1,
            position: Point { x: 25.0, y: 35.0 },
            serial: 4343,
        })]
    );

    // 9. Detached (`wprsc` disconnected) suppresses warps; reconnect does not
    //    replay them and clears `SerialMap` so stale serials are rejected,
    //    while a fresh post-reconnect enter enables warping again.
    h.disconnect_wprsc();
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 50.0, 60.0, enter_serial_2);
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert!(
        !resync_reqs
            .iter()
            .any(|req| matches!(req, Request::PointerWarp(_))),
        "Reconnect resync must not replay detached pointer warps: {resync_reqs:?}"
    );
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 50.0, 60.0, enter_serial_2);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Stale pre-reconnect serial must be rejected after reconnect."
    );

    send_pointer_enter(&mut h, sid_a1, 5555);
    h.roundtrip();
    let enter_serial_3 = h
        .client_data
        .last_pointer_enter_serial
        .expect("Client must receive post-reconnect wl_pointer.enter serial.");
    h.drain_requests();
    warp_mgr.warp_pointer(&surface_a1, &pointer_a, 70.5, 81.25, enter_serial_3);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::PointerWarp(PointerWarpRequest {
            surface: cs_a1,
            position: Point { x: 70.5, y: 81.25 },
            serial: 5555,
        })]
    );

    // 10. Explicit destructor `warp_mgr.destroy()` succeeds cleanly with no error.
    warp_mgr.destroy();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying wp_pointer_warp_v1 must not trigger a protocol error."
    );
}

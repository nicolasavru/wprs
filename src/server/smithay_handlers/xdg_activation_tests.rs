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

use std::collections::HashSet;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::serialization::PriorityReceiver;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum as ClientWEnum;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1 as client_activation_token;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1::XdgActivationTokenV1 as ClientXdgActivationToken;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_v1::XdgActivationV1 as ClientXdgActivation;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

use super::*;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Serializer;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::smithay_handlers::ClientState;

#[test]
fn test_pending_activation_tokens_cap_fallback_complete_and_drain() {
    let mut pending = PendingActivationTokens::new();
    assert_eq!(pending.len(), 0);

    // Fill up to `MAX_PENDING_ACTIVATION_TOKENS` with strictly monotonic IDs.
    let mut ids = Vec::with_capacity(MAX_PENDING_ACTIVATION_TOKENS);
    for idx in 0..MAX_PENDING_ACTIVATION_TOKENS {
        let id = pending
            .try_insert(idx)
            .expect("Pending slot below limit must succeed.");
        assert_eq!(id, (idx as u64) + 1);
        ids.push(id);
    }
    assert_eq!(pending.len(), MAX_PENDING_ACTIVATION_TOKENS);

    // Exceeding the cap returns unique valid fallback tokens without growing
    // the pending map.
    let overflow_a = pending.try_insert(1000).unwrap_err();
    let overflow_b = pending.try_insert(1001).unwrap_err();
    assert_eq!(pending.len(), MAX_PENDING_ACTIVATION_TOKENS);
    assert_ne!(overflow_a, overflow_b);
    assert!(sanitize_activation_token(overflow_a.clone()).is_some());
    assert!(sanitize_activation_token(overflow_b.clone()).is_some());

    // Valid host token completes verbatim and frees a pending slot.
    assert_eq!(
        pending.complete(ids[0], Some("host-tok-1".to_string())),
        Some((0, "host-tok-1".to_string()))
    );
    assert_eq!(pending.len(), MAX_PENDING_ACTIVATION_TOKENS - 1);
    // Duplicate or unknown request IDs are ignored.
    assert_eq!(pending.complete(ids[0], Some("dup".to_string())), None);
    assert_eq!(pending.complete(999_999, Some("unknown".to_string())), None);

    // `None` and invalid host tokens fall back to unique local tokens.
    let (entry_1, fallback_none) = pending.complete(ids[1], None).unwrap();
    assert_eq!(entry_1, 1);
    assert_eq!(
        fallback_none,
        PendingActivationTokens::<usize>::fallback_token(ids[1])
    );
    let (entry_2, fallback_empty) = pending.complete(ids[2], Some(String::new())).unwrap();
    assert_eq!(entry_2, 2);
    assert_eq!(
        fallback_empty,
        PendingActivationTokens::<usize>::fallback_token(ids[2])
    );
    let (entry_3, fallback_oversized) = pending
        .complete(ids[3], Some("x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1)))
        .unwrap();
    assert_eq!(entry_3, 3);
    assert_eq!(
        fallback_oversized,
        PendingActivationTokens::<usize>::fallback_token(ids[3])
    );
    let (entry_4, fallback_nul) = pending
        .complete(ids[4], Some("bad\0tok".to_string()))
        .unwrap();
    assert_eq!(entry_4, 4);
    assert_eq!(
        fallback_nul,
        PendingActivationTokens::<usize>::fallback_token(ids[4])
    );

    // Explicit removal (destroyed client token) frees a slot cleanly.
    assert_eq!(pending.remove(ids[5]), Some(5));
    assert_eq!(pending.remove(ids[5]), None);

    // Newly freed slots accept fresh requests with continuing monotonic IDs.
    let fresh_id = pending.try_insert(777).unwrap();
    assert!(fresh_id > *ids.last().unwrap());

    // Immediate fallback also allocates unique monotonic tokens.
    let immediate_a = pending.mint_immediate_fallback();
    let immediate_b = pending.mint_immediate_fallback();
    assert_ne!(immediate_a, immediate_b);

    // Draining completes every remaining entry with a distinct valid fallback.
    let remaining_count = pending.len();
    let drained = pending.drain_all_with_fallback();
    assert_eq!(pending.len(), 0);
    assert_eq!(drained.len(), remaining_count);
    let mut seen_tokens: HashSet<String> = [
        overflow_a,
        overflow_b,
        fallback_none,
        fallback_empty,
        fallback_oversized,
        fallback_nul,
        immediate_a,
        immediate_b,
    ]
    .into_iter()
    .collect();
    for (_, tok) in drained {
        assert!(sanitize_activation_token(tok.clone()).is_some());
        assert!(
            seen_tokens.insert(tok),
            "Every fallback activation token must be unique."
        );
    }
}

#[derive(Default)]
struct ActivationClientData {
    compositor: Option<wl_compositor::WlCompositor>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    seat: Option<wl_seat::WlSeat>,
    pointer: Option<wl_pointer::WlPointer>,
    xdg_activation: Option<ClientXdgActivation>,
    last_button_serial: Option<u32>,
}

impl ClientDispatch<wl_registry::WlRegistry, ()> for ActivationClientData {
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
                    state.xdg_wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                },
                "wl_seat" => {
                    let seat: wl_seat::WlSeat = registry.bind(name, version.min(8), qh, ());
                    state.pointer = Some(seat.get_pointer(qh, ()));
                    state.seat = Some(seat);
                },
                "xdg_activation_v1" => {
                    state.xdg_activation = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl ClientDispatch<wl_callback::WlCallback, Arc<AtomicBool>> for ActivationClientData {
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

impl ClientDispatch<wl_pointer::WlPointer, ()> for ActivationClientData {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_pointer::Event::Button {
            serial,
            state: ClientWEnum::Value(wl_pointer::ButtonState::Pressed),
            ..
        } = event
        {
            state.last_button_serial = Some(serial);
        }
    }
}

impl ClientDispatch<xdg_surface::XdgSurface, ()> for ActivationClientData {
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

impl ClientDispatch<ClientXdgActivation, ()> for ActivationClientData {
    fn event(
        _: &mut Self,
        _: &ClientXdgActivation,
        _: <ClientXdgActivation as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientXdgActivationToken, Arc<Mutex<Option<String>>>> for ActivationClientData {
    fn event(
        _: &mut Self,
        _: &ClientXdgActivationToken,
        event: client_activation_token::Event,
        received: &Arc<Mutex<Option<String>>>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let client_activation_token::Event::Done { token } = event {
            *received.lock().unwrap() = Some(token);
        }
    }
}

smithay_client_toolkit::reexports::client::delegate_noop!(ActivationClientData: ignore wl_compositor::WlCompositor);
smithay_client_toolkit::reexports::client::delegate_noop!(ActivationClientData: ignore wl_surface::WlSurface);
smithay_client_toolkit::reexports::client::delegate_noop!(ActivationClientData: ignore wl_seat::WlSeat);
smithay_client_toolkit::reexports::client::delegate_noop!(ActivationClientData: ignore xdg_wm_base::XdgWmBase);
smithay_client_toolkit::reexports::client::delegate_noop!(ActivationClientData: ignore xdg_toplevel::XdgToplevel);

struct ActivationWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<Connection>,
    event_queue: Option<EventQueue<ActivationClientData>>,
    qh: QueueHandle<ActivationClientData>,
    client_data: ActivationClientData,
}

impl Drop for ActivationWireHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.event_queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl ActivationWireHarness {
    fn new(connected: bool) -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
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
        let event_queue = conn.new_event_queue::<ActivationClientData>();
        let qh = event_queue.handle();
        let _registry = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn: Some(conn),
            event_queue: Some(event_queue),
            qh,
            client_data: ActivationClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn try_roundtrip(&mut self) -> Option<ProtocolError> {
        let conn = self.conn.as_ref().expect("connection active");
        let event_queue = self.event_queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        let _ = conn.flush();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(err) = conn.protocol_error() {
                return Some(err);
            }
            if let Some(guard) = conn.prepare_read()
                && guard.read().is_err()
            {
                return conn.protocol_error();
            }
            if event_queue.dispatch_pending(&mut self.client_data).is_err() {
                return conn.protocol_error();
            }
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
        }
        conn.protocol_error()
    }

    fn roundtrip(&mut self) {
        if let Some(err) = self.try_roundtrip() {
            panic!("Unexpected Wayland protocol error: {err:?}");
        }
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

    fn server_surface_id(&self, surface: &wl_surface::WlSurface) -> WlSurfaceId {
        let pid = surface.id().protocol_id();
        self.state
            .object_map
            .iter()
            .find_map(|(&wid, oid)| (oid.protocol_id() == pid).then_some(wid))
            .expect("surface must be tracked in server object_map")
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state.handle_event(conn_id, RecvType::Disconnected);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_activation_already_used_protocol_errors_wire() {
    #[derive(Copy, Clone)]
    enum PostCommitOp {
        SetSerial,
        SetAppId,
        SetSurface,
        Commit,
    }

    for op in [
        PostCommitOp::SetSerial,
        PostCommitOp::SetAppId,
        PostCommitOp::SetSurface,
        PostCommitOp::Commit,
    ] {
        let mut h = ActivationWireHarness::new(false);
        let activation = h
            .client_data
            .xdg_activation
            .clone()
            .expect("wprsd must advertise xdg_activation_v1.");
        let compositor = h.client_data.compositor.clone().unwrap();
        let seat = h.client_data.seat.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let received = Arc::new(Mutex::new(None));
        let token = activation.get_activation_token(&h.qh, Arc::clone(&received));
        token.commit();
        h.roundtrip();
        assert!(received.lock().unwrap().is_some());

        match op {
            PostCommitOp::SetSerial => token.set_serial(1, &seat),
            PostCommitOp::SetAppId => token.set_app_id("org.example.late".to_string()),
            PostCommitOp::SetSurface => token.set_surface(&surface),
            PostCommitOp::Commit => token.commit(),
        }
        let err = h
            .try_roundtrip()
            .expect("Post-commit request must trigger AlreadyUsed protocol error.");
        assert_eq!(err.code, xdg_activation_token_v1::Error::AlreadyUsed as u32);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_activation_serial_mapping_host_token_activate_and_disconnect_wire() {
    let mut h = ActivationWireHarness::new(true);
    let activation = h
        .client_data
        .xdg_activation
        .clone()
        .expect("wprsd must advertise xdg_activation_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    // Map two committed toplevel surfaces A and B.
    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let _tl_a = xdg_a.get_toplevel(&h.qh, ());
    surface_a.commit();

    let surface_b = compositor.create_surface(&h.qh, ());
    let xdg_b = xdg_wm_base.get_xdg_surface(&surface_b, &h.qh, ());
    let _tl_b = xdg_b.get_toplevel(&h.qh, ());
    surface_b.commit();
    h.roundtrip();

    let sid_a = h.server_surface_id(&surface_a);
    let sid_b = h.server_surface_id(&surface_b);
    h.drain_requests();

    // Deliver a host pointer enter + press with host serial 4242 on surface A
    // so `SerialMap` maps `server_serial -> 4242`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid_a,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Enter { serial: 4241 },
            },
            PointerEvent {
                surface_id: sid_a,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
                    button: 0x110,
                    serial: 4242,
                },
            },
        ])),
    );
    h.roundtrip();
    let server_button_serial = h
        .client_data
        .last_button_serial
        .expect("Client must receive pointer button serial.");

    // 1. Commit token with mapped serial + surface A + app_id -> `wprsd`
    //    forwards `CreateToken` and awaits `Event::ActivationTokenDone`.
    let received_1 = Arc::new(Mutex::new(None));
    let tok_1 = activation.get_activation_token(&h.qh, Arc::clone(&received_1));
    tok_1.set_serial(server_button_serial, &seat);
    tok_1.set_surface(&surface_a);
    tok_1.set_app_id("org.example.target".to_string());
    tok_1.commit();
    h.roundtrip();

    assert_eq!(h.state.pending_activation_token_count(), 1);
    assert_eq!(*received_1.lock().unwrap(), None);
    let reqs = h.drain_requests();
    let (req_id_1, cs_a) = match reqs.as_slice() {
        [
            Request::Activation(ActivationRequest::CreateToken {
                request_id,
                serial,
                surface: Some(cs),
                app_id,
            }),
        ] => {
            assert_eq!(*serial, Some(4242));
            assert_eq!(cs.surface, sid_a);
            assert_eq!(app_id.as_deref(), Some("org.example.target"));
            (*request_id, *cs)
        },
        other => panic!("Expected single ActivationRequest::CreateToken, got {other:?}"),
    };

    // Host replies with `"host-tok-42"` -> remote client receives exact token.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::ActivationTokenDone {
            request_id: req_id_1,
            token: Some("host-tok-42".to_string()),
        }),
    );
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 0);
    assert_eq!(received_1.lock().unwrap().as_deref(), Some("host-tok-42"));
    tok_1.destroy();
    h.roundtrip();

    // 2. Host replying `token: None`, unknown serial, and oversized app_id
    //    produces a non-empty fallback token cleanly.
    let received_2 = Arc::new(Mutex::new(None));
    let tok_2 = activation.get_activation_token(&h.qh, Arc::clone(&received_2));
    tok_2.set_serial(999_999, &seat);
    tok_2.set_app_id("a".repeat(MAX_ACTIVATION_APP_ID_LEN + 1));
    tok_2.commit();
    h.roundtrip();
    let req_id_2 = match h.drain_requests().as_slice() {
        [
            Request::Activation(ActivationRequest::CreateToken {
                request_id,
                serial,
                surface,
                app_id,
            }),
        ] => {
            assert_eq!(*serial, None);
            assert_eq!(*surface, None);
            assert_eq!(*app_id, None);
            *request_id
        },
        other => panic!("Expected CreateToken with sanitized fields, got {other:?}"),
    };
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::ActivationTokenDone {
            request_id: req_id_2,
            token: None,
        }),
    );
    h.roundtrip();
    let fallback_2 = received_2
        .lock()
        .unwrap()
        .clone()
        .expect("Fallback token must be delivered on token: None.");
    assert!(!fallback_2.is_empty());
    tok_2.destroy();
    h.roundtrip();

    // 3. `activate` forwards valid tokens and ignores empty/oversized tokens.
    activation.activate(String::new(), &surface_b);
    activation.activate("x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1), &surface_b);
    activation.activate("host-tok-42".to_string(), &surface_b);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Activation(ActivationRequest::Activate {
            token: "host-tok-42".to_string(),
            surface: ClientSurface {
                client: cs_a.client,
                surface: sid_b,
            },
        })]
    );

    // 4. Destroying a pending token before `ActivationTokenDone` frees its slot.
    let received_3 = Arc::new(Mutex::new(None));
    let tok_3 = activation.get_activation_token(&h.qh, Arc::clone(&received_3));
    tok_3.commit();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 1);
    let req_id_3 = match h.drain_requests().as_slice() {
        [Request::Activation(ActivationRequest::CreateToken { request_id, .. })] => *request_id,
        other => panic!("Expected CreateToken for tok_3, got {other:?}"),
    };
    tok_3.destroy();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 0);
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::ActivationTokenDone {
            request_id: req_id_3,
            token: Some("late-tok".to_string()),
        }),
    );
    h.roundtrip();
    assert_eq!(*received_3.lock().unwrap(), None);

    // 5. Disconnecting `wprsc` while a token is pending immediately completes
    //    it with a fallback token so the client never hangs.
    let received_5 = Arc::new(Mutex::new(None));
    let tok_5 = activation.get_activation_token(&h.qh, Arc::clone(&received_5));
    tok_5.commit();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 1);
    assert_eq!(*received_5.lock().unwrap(), None);

    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 0);
    let fallback_5 = received_5
        .lock()
        .unwrap()
        .clone()
        .expect("Disconnect must complete pending activation token.");
    assert!(!fallback_5.is_empty());
    tok_5.destroy();

    // While detached, commits complete immediately with unique fallback tokens.
    let received_6 = Arc::new(Mutex::new(None));
    let tok_6 = activation.get_activation_token(&h.qh, Arc::clone(&received_6));
    tok_6.commit();
    activation.activate("suppressed-while-detached".to_string(), &surface_b);
    h.roundtrip();
    let fallback_6 = received_6
        .lock()
        .unwrap()
        .clone()
        .expect("Detached commit must complete immediately with fallback.");
    assert!(!fallback_6.is_empty());
    assert_ne!(fallback_5, fallback_6);
    tok_6.destroy();
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pre_commit_activate_and_create_token_stashing_and_destroy_cleanup_wire() {
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = ActivationWireHarness::new(true);
    let activation = h.client_data.xdg_activation.clone().unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    // 1. Pre-commit `activate` + `CreateToken(set_surface)` on a newly created
    //    uncommitted `xdg_toplevel` are stashed until initial `Commit`, then
    //    flushed strictly after `SurfaceRequestPayload::Commit`.
    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let _tl_a = xdg_a.get_toplevel(&h.qh, ());
    let tok_received = Arc::new(Mutex::new(None));
    let tok = activation.get_activation_token(&h.qh, Arc::clone(&tok_received));
    tok.set_surface(&surface_a);
    tok.set_app_id("org.example.precommit".to_string());
    tok.commit();
    activation.activate("precommit-tok-1".to_string(), &surface_a);
    h.roundtrip();

    let sid_a = h.server_surface_id(&surface_a);
    assert!(
        h.drain_requests().is_empty(),
        "Pre-commit Activate and CreateToken(uncommitted surface) must wait for initial Commit.",
    );

    surface_a.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let commit_pos = reqs
        .iter()
        .position(|r| {
            matches!(
                r,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                }) if surface.surface == sid_a
            )
        })
        .expect("Initial Commit must be emitted.");
    let create_pos = reqs
        .iter()
        .position(|r| {
            matches!(
                r,
                Request::Activation(ActivationRequest::CreateToken {
                    surface: Some(cs),
                    ..
                }) if cs.surface == sid_a
            )
        })
        .expect("Stashed CreateToken must flush after initial Commit.");
    let activate_pos = reqs
        .iter()
        .position(|r| {
            matches!(
                r,
                Request::Activation(ActivationRequest::Activate { token, surface })
                    if token == "precommit-tok-1" && surface.surface == sid_a
            )
        })
        .expect("Stashed Activate must flush after initial Commit.");
    assert!(commit_pos < create_pos);
    assert!(commit_pos < activate_pos);
    tok.destroy();

    // 2. Destroying an uncommitted surface drops stashed `Activate` and flushes
    //    stashed `CreateToken` with `surface: None` so the requester never hangs.
    let surface_b = compositor.create_surface(&h.qh, ());
    let xdg_b = xdg_wm_base.get_xdg_surface(&surface_b, &h.qh, ());
    let tl_b = xdg_b.get_toplevel(&h.qh, ());
    let tok_b_received = Arc::new(Mutex::new(None));
    let tok_b = activation.get_activation_token(&h.qh, Arc::clone(&tok_b_received));
    tok_b.set_surface(&surface_b);
    tok_b.commit();
    activation.activate("dropped-tok-2".to_string(), &surface_b);
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    tl_b.destroy();
    xdg_b.destroy();
    surface_b.destroy();
    h.roundtrip();
    let destroy_reqs = h.drain_requests();
    assert!(
        !destroy_reqs
            .iter()
            .any(|r| matches!(r, Request::Activation(ActivationRequest::Activate { .. }))),
        "Destroying uncommitted surface must drop stashed Activate: {destroy_reqs:?}",
    );
    assert!(
        destroy_reqs.iter().any(|r| matches!(
            r,
            Request::Activation(ActivationRequest::CreateToken { surface: None, .. })
        )),
        "Destroying uncommitted surface must flush stashed CreateToken with surface: None: {destroy_reqs:?}",
    );
    tok_b.destroy();
    h.roundtrip();
}

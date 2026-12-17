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

//! Pure-Rust (Miri-verified) unit tests for [`IdleInhibitRegistry`].

use super::IdleInhibitRegistry;
use crate::serialization::ClientId;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::IdleInhibitRequest;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

#[test]
fn test_idle_inhibit_registry_refcount_transitions_and_idempotent_destroy() {
    let mut reg = IdleInhibitRegistry::new();
    let s1 = cs(1, 10);

    // 0 -> 1 emits transition.
    let (h1, became_inhibited) = reg.create(s1, true);
    assert!(became_inhibited);
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);

    // 1 -> 2 does not emit a duplicate inhibit transition.
    let (h2, became_inhibited) = reg.create(s1, true);
    assert!(!became_inhibited);
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 2);
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 2);

    // 2 -> 1 keeps the surface inhibited and emits no uninhibit transition.
    assert_eq!(reg.destroy(h1), None);
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);
    assert_eq!(reg.inhibitor_count(), 1);

    // Re-destroying `h1` (e.g., `Dispatch::destroyed` after `Request::Destroy`)
    // is strictly idempotent and must not decrement `h2`'s refcount.
    assert_eq!(reg.destroy(h1), None);
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);

    // 1 -> 0 emits uninhibit and cleans up surface entry.
    assert_eq!(reg.destroy(h2), Some(s1));
    assert!(!reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibited_surface_count(), 0);
    assert_eq!(reg.inhibitor_count(), 0);

    // Second destroy on `h2` is idempotent.
    assert_eq!(reg.destroy(h2), None);

    // Re-inhibiting the same surface transitions 0 -> 1 again.
    let (h3, became_inhibited) = reg.create(s1, true);
    assert!(became_inhibited);
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);
    assert_eq!(reg.destroy(h3), Some(s1));
    assert_eq!(reg.inhibited_surface_count(), 0);
}

#[test]
fn test_idle_inhibit_registry_surface_destroy_clears_all_inhibitors() {
    let mut reg = IdleInhibitRegistry::new();
    let s1 = cs(1, 20);
    let s2 = cs(2, 30);

    let (h1, _) = reg.create(s1, true);
    let (h2, _) = reg.create(s1, true);
    let (h3, _) = reg.create(s2, true);

    assert_eq!(reg.on_surface_destroyed(s1.surface), Some(s1));
    assert!(!reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);

    // Destroying an uninhibited or already-destroyed surface is a no-op.
    assert_eq!(reg.on_surface_destroyed(s1.surface), None);
    assert_eq!(reg.on_surface_destroyed(WlSurfaceId(999)), None);

    // Late inhibitor destructions after surface destruction are no-ops and do
    // not disturb other surfaces.
    assert_eq!(reg.destroy(h1), None);
    assert_eq!(reg.destroy(h2), None);
    assert!(reg.is_surface_inhibited(s2.surface));
    assert_eq!(reg.destroy(h3), Some(s2));
    assert_eq!(reg.inhibited_surface_count(), 0);
    assert_eq!(reg.inhibitor_count(), 0);
}

#[test]
fn test_idle_inhibit_registry_resync_prunes_dead_and_sorts_deterministically() {
    let mut reg = IdleInhibitRegistry::new();
    let s_live_high = cs(3, 50);
    let s_live_partial = cs(1, 40);
    let s_dead_inhibitors = cs(1, 10);
    let s_dead_surface = cs(2, 20);

    let _ = reg.create(s_live_high, true);
    // One dead + one live inhibitor: surface must stay inhibited with count 1.
    let _ = reg.create(s_live_partial, false);
    let _ = reg.create(s_live_partial, true);
    // All inhibitors dead: surface must be pruned.
    let _ = reg.create(s_dead_inhibitors, false);
    let _ = reg.create(s_dead_inhibitors, false);
    // Surface dead even though inhibitor reports alive: must be pruned.
    let _ = reg.create(s_dead_surface, true);

    let reqs = reg.resync_requests(|&alive| alive, |sid| sid != s_dead_surface.surface);
    assert_eq!(
        reqs,
        vec![
            IdleInhibitRequest {
                surface: s_live_partial,
                inhibit: true,
            },
            IdleInhibitRequest {
                surface: s_live_high,
                inhibit: true,
            },
        ]
    );
    assert_eq!(reg.inhibited_surface_count(), 2);
    assert_eq!(reg.inhibitor_count(), 2);
    assert_eq!(reg.surface_inhibitor_count(s_live_partial.surface), 1);
    assert_eq!(reg.surface_inhibitor_count(s_live_high.surface), 1);
    assert!(!reg.is_surface_inhibited(s_dead_inhibitors.surface));
    assert!(!reg.is_surface_inhibited(s_dead_surface.surface));
}

#[derive(Default)]
struct IiClientData {
    compositor: Option<
        smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor,
    >,
    xdg_wm_base: Option<
        smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase,
    >,
    idle_inhibit_global: Option<(u32, u32)>,
    idle_inhibit_manager: Option<
        smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1,
    >,
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        (),
    > for IiClientData
{
    fn event(
        state: &mut Self,
        registry: &smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        event: smithay_client_toolkit::reexports::client::protocol::wl_registry::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        if let smithay_client_toolkit::reexports::client::protocol::wl_registry::Event::Global {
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
                "zwp_idle_inhibit_manager_v1" => {
                    state.idle_inhibit_global = Some((name, version));
                    state.idle_inhibit_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    > for IiClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        event: smithay_client_toolkit::reexports::client::protocol::wl_callback::Event,
        done: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        if matches!(
            event,
            smithay_client_toolkit::reexports::client::protocol::wl_callback::Event::Done { .. }
        ) {
            done.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

smithay_client_toolkit::reexports::client::delegate_noop!(
    IiClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    IiClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    IiClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    IiClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    IiClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    IiClientData: ignore smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    IiClientData: ignore smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1
);

struct ExtraIiClient {
    conn: smithay_client_toolkit::reexports::client::Connection,
    queue: smithay_client_toolkit::reexports::client::EventQueue<IiClientData>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<IiClientData>,
    client_data: IiClientData,
}

struct IiWireHarness {
    display: smithay::reexports::wayland_server::Display<WprsServerState>,
    _event_loop: smithay::reexports::calloop::EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<smithay_client_toolkit::reexports::client::Connection>,
    queue: Option<smithay_client_toolkit::reexports::client::EventQueue<IiClientData>>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<IiClientData>,
    client_data: IiClientData,
}

impl Drop for IiWireHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl IiWireHarness {
    fn new(connected: bool) -> Self {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;
        use std::time::Duration;

        use smithay::reexports::calloop::EventLoop;
        use smithay::reexports::wayland_server::Display;
        use smithay_client_toolkit::reexports::client::Connection;

        use crate::serialization::RecvType;
        use crate::serialization::Serializer;
        use crate::server::smithay_handlers::ClientState;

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
            client_data: IiClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn add_extra_client(&mut self) -> ExtraIiClient {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;

        use smithay_client_toolkit::reexports::client::Connection;

        use crate::server::smithay_handlers::ClientState;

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
        let mut extra = ExtraIiClient {
            conn,
            queue,
            qh,
            client_data: IiClientData::default(),
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    fn connect_wprsc(&mut self) {
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = conn_id;
        self.rx = rx;
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Connected(
                crate::serialization::ClientAttachInfo::default(),
            ),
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
        self.state
            .handle_event(conn_id, crate::serialization::RecvType::Disconnected);
    }

    fn roundtrip(&mut self) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let conn = self.conn.as_ref().expect("connection active");
        let queue = self.queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(&mut self.client_data).unwrap();
        }
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraIiClient) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        extra.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            extra
                .queue
                .blocking_dispatch(&mut extra.client_data)
                .unwrap();
        }
    }

    fn server_surface_id(
        &self,
        surface: &smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface,
    ) -> WlSurfaceId {
        use smithay_client_toolkit::reexports::client::Proxy;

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
fn test_idle_inhibit_global_v1_refcounting_immediate_and_surface_destroy_wire() {
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = IiWireHarness::new(true);
    assert_eq!(
        h.client_data
            .idle_inhibit_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_idle_inhibit_manager_v1 at version 1."
    );
    let mgr = h
        .client_data
        .idle_inhibit_manager
        .clone()
        .expect("wprsd must advertise zwp_idle_inhibit_manager_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();

    // Committed surface `a` and uncommitted surface `b`.
    let surface_a = compositor.create_surface(&h.qh, ());
    surface_a.commit();
    let surface_b = compositor.create_surface(&h.qh, ());
    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    h.drain_requests();

    // 1. First inhibitor on `surface_a` takes effect immediately without commit (0 -> 1).
    let inh_a1 = mgr.create_inhibitor(&surface_a, &h.qh, ());
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 1);
    let cs_a = match &reqs[0] {
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_a);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected IdleInhibit(true), got {other:?}"),
    };
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    // 2. Second inhibitor on `surface_a` (1 -> 2) emits no duplicate wire message.
    let inh_a2 = mgr.create_inhibitor(&surface_a, &h.qh, ());
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Second inhibitor on already-inhibited surface must not re-emit IdleInhibit."
    );
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 2);

    // 3. Destroying first inhibitor (2 -> 1) keeps inhibition active.
    inh_a1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Destroying 1 of 2 inhibitors must not uninhibit surface."
    );
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    // 4. Destroying second inhibitor (1 -> 0) emits IdleInhibit(false).
    inh_a2.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })]
    );
    assert_eq!(h.state.inhibited_surface_count(), 0);
    assert_eq!(h.state.live_idle_inhibitor_count(), 0);

    // 5. Re-inhibiting `surface_a` (0 -> 1) emits IdleInhibit(true) again.
    let inh_a3 = mgr.create_inhibitor(&surface_a, &h.qh, ());
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })]
    );

    // 6. Creating an inhibitor on uncommitted `surface_b` emits immediately,
    //    and destroying `surface_b` while its inhibitor is still alive emits
    //    `IdleInhibit(false)` strictly BEFORE `Surface(Destroyed)`.
    let inh_b = mgr.create_inhibitor(&surface_b, &h.qh, ());
    h.roundtrip();
    let sid_b = h.server_surface_id(&surface_b);
    let reqs_b = h.drain_requests();
    assert_eq!(reqs_b.len(), 1);
    let cs_b = match &reqs_b[0] {
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_b);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected IdleInhibit(true) for uncommitted surface, got {other:?}"),
    };
    assert_eq!(h.state.inhibited_surface_count(), 2);
    assert_eq!(h.state.live_idle_inhibitor_count(), 2);

    surface_b.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::IdleInhibit(IdleInhibitRequest {
                surface: cs_b,
                inhibit: false,
            }),
            Request::Surface(SurfaceRequest {
                surface: cs_b,
                payload: SurfaceRequestPayload::Destroyed,
            }),
        ]
    );
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    // Late destroy of `inh_b` after surface destruction is a clean no-op.
    inh_b.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    inh_a3.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })]
    );
    assert_eq!(h.state.inhibited_surface_count(), 0);
    assert_eq!(h.state.live_idle_inhibitor_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_idle_inhibit_client_disconnect_and_wprsc_reconnect_resync_wire() {
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = IiWireHarness::new(true);
    let mgr = h.client_data.idle_inhibit_manager.clone().unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let surface_1 = compositor.create_surface(&h.qh, ());
    let xdg_1 = xdg_wm_base.get_xdg_surface(&surface_1, &h.qh, ());
    let _tl_1 = xdg_1.get_toplevel(&h.qh, ());
    surface_1.commit();

    let surface_2 = compositor.create_surface(&h.qh, ());
    let xdg_2 = xdg_wm_base.get_xdg_surface(&surface_2, &h.qh, ());
    let _tl_2 = xdg_2.get_toplevel(&h.qh, ());
    surface_2.commit();
    h.roundtrip();
    let sid_1 = h.server_surface_id(&surface_1);
    let sid_2 = h.server_surface_id(&surface_2);
    h.drain_requests();

    let inh_1a = mgr.create_inhibitor(&surface_1, &h.qh, ());
    let _inh_1b = mgr.create_inhibitor(&surface_1, &h.qh, ());
    let inh_2 = mgr.create_inhibitor(&surface_2, &h.qh, ());
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let cs_1 = match &reqs[0] {
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_1);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected IdleInhibit(true) for surface_1, got {other:?}"),
    };
    assert!(matches!(
        reqs[1],
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit: true })
            if surface.surface == sid_2
    ));
    assert_eq!(h.state.inhibited_surface_count(), 2);
    assert_eq!(h.state.live_idle_inhibitor_count(), 3);

    // Extra client creates an inhibitor (without destroying it) and disconnects
    // abruptly: `Dispatch::destroyed` / surface destruction must clean up its
    // inhibitor cleanly without leaking counts in `wprsd`.
    let mut extra = h.add_extra_client();
    let extra_compositor = extra.client_data.compositor.clone().unwrap();
    let extra_mgr = extra.client_data.idle_inhibit_manager.clone().unwrap();
    let extra_surface = extra_compositor.create_surface(&extra.qh, ());
    let _extra_inh_1 = extra_mgr.create_inhibitor(&extra_surface, &extra.qh, ());
    let _extra_inh_2 = extra_mgr.create_inhibitor(&extra_surface, &extra.qh, ());
    h.roundtrip_extra(&mut extra);
    let extra_reqs = h.drain_requests();
    assert_eq!(extra_reqs.len(), 1);
    let cs_extra = match &extra_reqs[0] {
        Request::IdleInhibit(IdleInhibitRequest {
            surface,
            inhibit: true,
        }) => *surface,
        other => panic!("Expected IdleInhibit(true) for extra client, got {other:?}"),
    };
    assert_eq!(h.state.inhibited_surface_count(), 3);
    assert_eq!(h.state.live_idle_inhibitor_count(), 5);

    drop(extra);
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    let disconnect_reqs = h.drain_requests();
    assert!(
        disconnect_reqs.contains(&Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_extra,
            inhibit: false,
        })),
        "Abrupt client disconnect must emit IdleInhibit(false): {disconnect_reqs:?}"
    );
    let uninhibit_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::IdleInhibit(IdleInhibitRequest {
                surface: cs_extra,
                inhibit: false,
            })
        })
        .unwrap();
    let surf_destroy_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::Surface(SurfaceRequest {
                surface: cs_extra,
                payload: SurfaceRequestPayload::Destroyed,
            })
        })
        .unwrap();
    assert!(
        disconnect_reqs.contains(&Request::ClientDisconnected(cs_extra.client)),
        "Abrupt client disconnect must emit ClientDisconnected: {disconnect_reqs:?}"
    );
    assert!(
        uninhibit_idx < surf_destroy_idx,
        "IdleInhibit(false) must precede Surface(Destroyed) on client disconnect: {disconnect_reqs:?}"
    );
    assert_eq!(h.state.inhibited_surface_count(), 2);
    assert_eq!(h.state.live_idle_inhibitor_count(), 3);

    // Disconnect `wprsc`, mutate inhibitors while detached (`surface_1`: 2 -> 1,
    // `surface_2`: 1 -> 0), then reconnect `wprsc` and verify resync replays
    // ONLY `surface_1` after `Surface(Commit)`.
    h.disconnect_wprsc();
    inh_1a.destroy();
    inh_2.destroy();
    h.roundtrip();
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    let commit_1_idx = resync_reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                }) if surface.surface == sid_1
            )
        })
        .expect("Reconnect resync must emit Surface(Commit) for surface_1.");
    let idle_resyncs: Vec<(usize, IdleInhibitRequest)> = resync_reqs
        .iter()
        .enumerate()
        .filter_map(|(idx, req)| match *req {
            Request::IdleInhibit(r) => Some((idx, r)),
            _ => None,
        })
        .collect();
    assert_eq!(
        idle_resyncs.len(),
        1,
        "Reconnect resync must replay only live inhibited surface_1: {resync_reqs:?}"
    );
    assert_eq!(
        idle_resyncs[0].1,
        IdleInhibitRequest {
            surface: cs_1,
            inhibit: true,
        }
    );
    assert!(
        commit_1_idx < idle_resyncs[0].0,
        "Surface(Commit) must precede IdleInhibit resync: {resync_reqs:?}"
    );
}

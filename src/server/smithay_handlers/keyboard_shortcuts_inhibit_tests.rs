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
use crate::serialization::ClientId;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

#[test]
fn test_registry_already_inhibited_and_coexistence_with_xwayland_grabs() {
    let mut reg: KeyboardShortcutsInhibitRegistry<u32, u32> =
        KeyboardShortcutsInhibitRegistry::new();
    let s1 = cs(1, 10);

    // First inhibitor transitions 0 -> 1.
    let (h1, out1) = reg.create_inhibitor(s1, 101, false).unwrap();
    assert_eq!(
        out1,
        InsertInhibitorOutcome {
            send_inhibit: true,
            activate_immediately: false,
        }
    );
    assert!(reg.has_shortcut_inhibitor(s1.surface));
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);
    assert_eq!(reg.grab_count(), 0);

    // Duplicate shortcut inhibitor on the same surface is rejected with AlreadyInhibited.
    assert_eq!(
        reg.create_inhibitor(s1, 102, false),
        Err(AlreadyInhibitedError)
    );
    assert_eq!(reg.inhibitor_count(), 1);

    // Coexisting XWayland grabs on the same surface are allowed and do not
    // re-emit wire inhibition (1 -> 2 -> 3).
    let (g1, g1_wire) = reg.create_grab(s1, 201);
    let (g2, g2_wire) = reg.create_grab(s1, 202);
    assert!(!g1_wire);
    assert!(!g2_wire);
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.grab_count(), 2);

    // Host activation marks the live inhibitor active and caches `host_active`.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        Some((101, true))
    );
    assert!(reg.is_inhibitor_active(s1.surface));

    // Destroying the shortcut inhibitor while grabs remain does NOT uninhibit
    // on the wire (3 -> 2), and frees the shortcut-inhibitor slot.
    assert_eq!(reg.destroy_inhibitor(h1), None);
    assert_eq!(reg.destroy_inhibitor(h1), None);
    assert!(!reg.has_shortcut_inhibitor(s1.surface));
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibitor_count(), 0);
    assert_eq!(reg.grab_count(), 2);

    // Creating a new shortcut inhibitor while `host_active == true` (via the
    // surviving grabs) activates it immediately without re-sending wire inhibit.
    let (h2, out2) = reg.create_inhibitor(s1, 103, false).unwrap();
    assert_eq!(
        out2,
        InsertInhibitorOutcome {
            send_inhibit: false,
            activate_immediately: true,
        }
    );
    assert!(reg.is_inhibitor_active(s1.surface));

    // Destroying both grabs while `h2` survives keeps inhibition alive;
    // destroying `h2` finally transitions 1 -> 0.
    assert_eq!(reg.destroy_grab(g1), None);
    assert_eq!(reg.destroy_grab(g1), None);
    assert_eq!(reg.destroy_grab(g2), None);
    assert_eq!(reg.grab_count(), 0);
    assert_eq!(reg.destroy_inhibitor(h2), Some(s1));
    assert_eq!(reg.inhibited_surface_count(), 0);
    assert_eq!(reg.inhibitor_count(), 0);
}

#[test]
fn test_registry_grab_first_then_host_active_then_inhibitor_and_dedup() {
    let mut reg: KeyboardShortcutsInhibitRegistry<u32, u32> =
        KeyboardShortcutsInhibitRegistry::new();
    let s1 = cs(2, 20);

    // XWayland grab starts inhibition (0 -> 1).
    let (g1, g1_wire) = reg.create_grab(s1, 301);
    assert!(g1_wire);

    // Host reports active while only a grab exists: no inhibitor resource to
    // notify yet, but `host_active` is recorded.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        None
    );

    // While session-locked, a new inhibitor must NOT activate immediately.
    let (h_locked, out_locked) = reg.create_inhibitor(s1, 401, true).unwrap();
    assert_eq!(
        out_locked,
        InsertInhibitorOutcome {
            send_inhibit: false,
            activate_immediately: false,
        }
    );
    assert!(!reg.is_inhibitor_active(s1.surface));
    assert_eq!(reg.destroy_inhibitor(h_locked), None);

    // When unlocked, creating an inhibitor picks up `host_active == true`.
    let (h1, out1) = reg.create_inhibitor(s1, 402, false).unwrap();
    assert!(out1.activate_immediately);
    assert!(!out1.send_inhibit);

    // Duplicate `active: true` is deduplicated.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        None
    );

    // Mismatched ClientId is ignored.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: cs(99, 20),
                active: false,
            },
            false,
        ),
        None
    );
    assert!(reg.is_inhibitor_active(s1.surface));

    // `active: false` transitions active -> inactive once; duplicate is ignored.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: false,
            },
            false,
        ),
        Some((402, false))
    );
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: false,
            },
            false,
        ),
        None
    );

    // `active: true` while `session_locked == true` is suppressed.
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            true,
        ),
        None
    );
    assert!(!reg.is_inhibitor_active(s1.surface));

    assert_eq!(reg.destroy_inhibitor(h1), None);
    assert_eq!(reg.destroy_grab(g1), Some(s1));
}

#[test]
fn test_registry_deactivate_all_surface_destroy_and_resync_pruning() {
    let mut reg: KeyboardShortcutsInhibitRegistry<(u32, bool), (u32, bool)> =
        KeyboardShortcutsInhibitRegistry::new();
    let s1 = cs(2, 30);
    let s2 = cs(1, 10);
    let s3 = cs(1, 20);
    let s4 = cs(3, 40);

    let (h1, _) = reg.create_inhibitor(s1, (1, true), false).unwrap();
    let (h2, _) = reg.create_inhibitor(s2, (2, true), false).unwrap();
    let (_h3, _) = reg.create_inhibitor(s3, (3, false), false).unwrap();
    let (g4, _) = reg.create_grab(s4, (4, true));
    let (_g2_dead, _) = reg.create_grab(s2, (5, false));

    // Activate only `s1` and `s4` (`s2` and `s3` stay inactive).
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s1,
                active: true,
            },
            false,
        ),
        Some(((1, true), true))
    );
    assert_eq!(
        reg.on_host_event(
            KeyboardShortcutsInhibitEvent {
                surface: s4,
                active: true,
            },
            false,
        ),
        None
    );

    // `deactivate_all` emits inactive ONLY for previously-active inhibitors
    // (`s1`), and also clears `s4`'s cached `host_active`.
    assert_eq!(reg.deactivate_all(), vec![(1, true)]);
    assert!(!reg.is_inhibitor_active(s1.surface));
    assert!(reg.deactivate_all().is_empty());

    // Creating an inhibitor on `s4` after `deactivate_all` starts inactive.
    let (h4, out4) = reg.create_inhibitor(s4, (6, true), false).unwrap();
    assert!(!out4.activate_immediately);
    assert_eq!(reg.destroy_inhibitor(h4), None);

    // Surface destruction clears both inhibitor and grabs; subsequent destroys
    // of removed handles are no-ops.
    assert_eq!(reg.on_surface_destroyed(s1.surface), Some(s1));
    assert_eq!(reg.on_surface_destroyed(s1.surface), None);
    assert_eq!(reg.destroy_inhibitor(h1), None);

    // Reconnect resync prunes dead surfaces (`s4` surface dead -> pruned),
    // dead inhibitors (`s3` resource dead -> pruned), and dead grabs (`g2_dead`
    // pruned while `h2` stays alive), returning deterministic `(client, surface)`
    // order.
    let reqs = reg.resync_requests(
        |&(_, alive)| alive,
        |&(_, alive)| alive,
        |sid| sid != s4.surface,
    );
    assert_eq!(
        reqs,
        vec![KeyboardShortcutsInhibitRequest {
            surface: s2,
            inhibit: true,
        }]
    );
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);
    assert_eq!(reg.grab_count(), 0);
    assert_eq!(reg.destroy_grab(g4), None);
    assert_eq!(reg.destroy_inhibitor(h2), Some(s2));
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum WireKeyboardShortcutsInhibitEvent {
    Active,
    Inactive,
}

#[derive(Default)]
struct KsiWireClientData {
    registry: Option<
        smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
    >,
    compositor: Option<
        smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor,
    >,
    xdg_wm_base: Option<
        smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase,
    >,
    seat_global: Option<(u32, u32)>,
    seat: Option<smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat>,
    keyboard_shortcuts_inhibit_global: Option<(u32, u32)>,
    keyboard_shortcuts_inhibit_manager: Option<
        smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1,
    >,
    xwayland_keyboard_grab_global: Option<(u32, u32)>,
    xwayland_keyboard_grab_manager: Option<
        smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_manager_v1::ZwpXwaylandKeyboardGrabManagerV1,
    >,
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        (),
    > for KsiWireClientData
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
                "wl_seat" => {
                    state.seat_global = Some((name, version));
                    state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                },
                "zwp_keyboard_shortcuts_inhibit_manager_v1" => {
                    state.keyboard_shortcuts_inhibit_global = Some((name, version));
                    state.keyboard_shortcuts_inhibit_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwp_xwayland_keyboard_grab_manager_v1" => {
                    state.xwayland_keyboard_grab_global = Some((name, version));
                    state.xwayland_keyboard_grab_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1,
        std::sync::Arc<std::sync::Mutex<Vec<WireKeyboardShortcutsInhibitEvent>>>,
    > for KsiWireClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1,
        event: smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::Event,
        events: &std::sync::Arc<std::sync::Mutex<Vec<WireKeyboardShortcutsInhibitEvent>>>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1;
        match event {
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Active => {
                events
                    .lock()
                    .unwrap()
                    .push(WireKeyboardShortcutsInhibitEvent::Active);
            },
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Inactive => {
                events
                    .lock()
                    .unwrap()
                    .push(WireKeyboardShortcutsInhibitEvent::Inactive);
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    > for KsiWireClientData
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
    KsiWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_manager_v1::ZwpXwaylandKeyboardGrabManagerV1
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    KsiWireClientData: ignore smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_v1::ZwpXwaylandKeyboardGrabV1
);

struct ExtraKsiWireClient {
    conn: smithay_client_toolkit::reexports::client::Connection,
    queue: smithay_client_toolkit::reexports::client::EventQueue<KsiWireClientData>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<KsiWireClientData>,
    client_data: KsiWireClientData,
}

struct KsiWireHarness {
    display: smithay::reexports::wayland_server::Display<crate::server::WprsServerState>,
    _event_loop: smithay::reexports::calloop::EventLoop<'static, crate::server::WprsServerState>,
    state: crate::server::WprsServerState,
    rx: crate::serialization::PriorityReceiver<
        crate::serialization::SendType<crate::serialization::Request>,
    >,
    conn_id: u64,
    conn: Option<smithay_client_toolkit::reexports::client::Connection>,
    queue: Option<smithay_client_toolkit::reexports::client::EventQueue<KsiWireClientData>>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<KsiWireClientData>,
    client_data: KsiWireClientData,
}

impl Drop for KsiWireHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl KsiWireHarness {
    fn new(connected: bool) -> Self {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;
        use std::time::Duration;

        use smithay::reexports::calloop::EventLoop;
        use smithay::reexports::wayland_server::Display;
        use smithay_client_toolkit::reexports::client::Connection;

        use crate::serialization::RecvType;
        use crate::serialization::Serializer;
        use crate::server::WprsServerState;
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
        let reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: KsiWireClientData {
                registry: Some(reg),
                ..KsiWireClientData::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn roundtrip(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip(
        &mut self,
    ) -> Option<smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError> {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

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

    fn dispatch_until(&mut self, pred: impl Fn(&crate::server::WprsServerState) -> bool) {
        use std::thread;
        use std::time::Duration;
        use std::time::Instant;

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if pred(&self.state) || Instant::now() >= deadline {
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn add_extra_client(&mut self) -> ExtraKsiWireClient {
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
        let reg = conn.display().get_registry(&qh, ());
        let mut extra = ExtraKsiWireClient {
            conn,
            queue,
            qh,
            client_data: KsiWireClientData {
                registry: Some(reg),
                ..KsiWireClientData::default()
            },
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraKsiWireClient) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        for _ in 0..64 {
            extra.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = extra.queue.prepare_read() {
                let _ = guard.read();
            }
            extra
                .queue
                .dispatch_pending(&mut extra.client_data)
                .unwrap();
            if done.load(Ordering::Acquire) {
                break;
            }
        }
        assert!(
            done.load(Ordering::Acquire),
            "extra client roundtrip did not finish"
        );
    }

    fn drain_requests(&self) -> Vec<crate::serialization::Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let crate::serialization::SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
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
            .expect("surface must be indexed in object_map")
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state
            .handle_event(conn_id, crate::serialization::RecvType::Disconnected);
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
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_keyboard_shortcuts_inhibit_v1_active_inactive_dedup_and_surface_destroy_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::Request;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = KsiWireHarness::new(true);
    assert_eq!(
        h.client_data
            .keyboard_shortcuts_inhibit_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_keyboard_shortcuts_inhibit_manager_v1 at version 1."
    );
    assert_eq!(
        h.client_data
            .xwayland_keyboard_grab_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_xwayland_keyboard_grab_manager_v1 at version 1."
    );

    let mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .expect("wprsd must advertise zwp_keyboard_shortcuts_inhibit_manager_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    // Committed surface `a` and uncommitted surface `b`.
    let surface_a = compositor.create_surface(&h.qh, ());
    surface_a.commit();
    let surface_b = compositor.create_surface(&h.qh, ());
    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    h.drain_requests();

    // 1. Inhibitor takes effect immediately without commit (0 -> 1).
    let events_a = Arc::new(Mutex::new(Vec::new()));
    let inh_a = mgr.inhibit_shortcuts(&surface_a, &seat, &h.qh, Arc::clone(&events_a));
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 1);
    let cs_a = match &reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_a);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true), got {other:?}"),
    };
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);
    assert!(events_a.lock().unwrap().is_empty());

    // 2. Inhibitor starts inactive: `active: false` before `active: true` emits nothing.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            },
        )),
    );
    h.roundtrip();
    assert!(
        events_a.lock().unwrap().is_empty(),
        "Inactive inhibitor must not emit spurious inactive event."
    );

    // 3. `active: true` delivers once; duplicate `active: true` is deduplicated.
    for _ in 0..2 {
        h.state.handle_event(
            h.conn_id,
            RecvType::Object(Event::KeyboardShortcutsInhibit(
                KeyboardShortcutsInhibitEvent {
                    surface: cs_a,
                    active: true,
                },
            )),
        );
    }
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );

    // 4. `active: false` delivers once; duplicate `active: false` is deduplicated.
    for _ in 0..2 {
        h.state.handle_event(
            h.conn_id,
            RecvType::Object(Event::KeyboardShortcutsInhibit(
                KeyboardShortcutsInhibitEvent {
                    surface: cs_a,
                    active: false,
                },
            )),
        );
    }
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![
            WireKeyboardShortcutsInhibitEvent::Active,
            WireKeyboardShortcutsInhibitEvent::Inactive,
        ]
    );

    // 5. Explicit destroy emits `inhibit: false` and allows immediate re-creation.
    inh_a.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: false,
            }
        )]
    );
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 0);

    let events_a2 = Arc::new(Mutex::new(Vec::new()));
    let inh_a2 = mgr.inhibit_shortcuts(&surface_a, &seat, &h.qh, Arc::clone(&events_a2));
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            }
        )]
    );

    // 6. Destroying uncommitted `surface_b` while its inhibitor is active emits
    //    `KeyboardShortcutsInhibit(false)` strictly BEFORE `Surface(Destroyed)`
    //    and does NOT emit `Inactive` (per spec).
    let events_b = Arc::new(Mutex::new(Vec::new()));
    let inh_b = mgr.inhibit_shortcuts(&surface_b, &seat, &h.qh, Arc::clone(&events_b));
    h.roundtrip();
    let sid_b = h.server_surface_id(&surface_b);
    let reqs_b = h.drain_requests();
    assert_eq!(reqs_b.len(), 1);
    let cs_b = match &reqs_b[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => {
            assert_eq!(surface.surface, sid_b);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true) for surface_b, got {other:?}"),
    };
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_b,
                active: true,
            },
        )),
    );
    h.roundtrip();
    assert_eq!(
        *events_b.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );

    surface_b.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
                surface: cs_b,
                inhibit: false,
            }),
            Request::Surface(SurfaceRequest {
                surface: cs_b,
                payload: SurfaceRequestPayload::Destroyed,
            }),
        ]
    );
    assert_eq!(
        *events_b.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active],
        "Destroying wl_surface must not emit inactive event on the inhibitor."
    );
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);

    // Late destroy of `inh_b` after surface destruction is a clean no-op.
    inh_b.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    inh_a2.destroy();
    h.roundtrip();
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_keyboard_shortcuts_inhibit_already_inhibited_protocol_error_and_duplicate_seat_bind() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
    use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1;

    // 1. Duplicate `inhibit_shortcuts` on the same `(surface, seat)` raises
    //    `already_inhibited` protocol error (code 0).
    let mut h = KsiWireHarness::new(true);
    let mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let _inh1 = mgr.inhibit_shortcuts(&surface, &seat, &h.qh, Arc::new(Mutex::new(Vec::new())));
    h.roundtrip();
    h.drain_requests();

    let _inh2 = mgr.inhibit_shortcuts(&surface, &seat, &h.qh, Arc::new(Mutex::new(Vec::new())));
    let err = h
        .try_roundtrip()
        .expect("Duplicate inhibit_shortcuts on same (surface, seat) must raise protocol error.");
    assert_eq!(
        err.code,
        zwp_keyboard_shortcuts_inhibit_manager_v1::Error::AlreadyInhibited as u32
    );

    // 2. Binding `wl_seat` a SECOND time on the same client must STILL trigger
    //    `already_inhibited` rather than bypassing the check via distinct WlSeat ObjectIds.
    let mut h2 = KsiWireHarness::new(true);
    let mgr2 = h2
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let compositor2 = h2.client_data.compositor.clone().unwrap();
    let seat_a = h2.client_data.seat.clone().unwrap();
    let (seat_name, seat_ver) = h2.client_data.seat_global.unwrap();
    let seat_b = h2
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<WlSeat, _, _>(seat_name, seat_ver.min(7), &h2.qh, ());

    let surface2 = compositor2.create_surface(&h2.qh, ());
    let _inh_a =
        mgr2.inhibit_shortcuts(&surface2, &seat_a, &h2.qh, Arc::new(Mutex::new(Vec::new())));
    h2.roundtrip();
    h2.drain_requests();

    let _inh_b =
        mgr2.inhibit_shortcuts(&surface2, &seat_b, &h2.qh, Arc::new(Mutex::new(Vec::new())));
    let err2 = h2.try_roundtrip().expect(
        "Duplicate inhibit_shortcuts via second wl_seat bind must raise already_inhibited.",
    );
    assert_eq!(
        err2.code,
        zwp_keyboard_shortcuts_inhibit_manager_v1::Error::AlreadyInhibited as u32
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_keyboard_shortcuts_inhibit_disconnect_and_wprsc_reconnect_resync_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::Request;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = KsiWireHarness::new(true);
    let mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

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

    let events_1 = Arc::new(Mutex::new(Vec::new()));
    let events_2 = Arc::new(Mutex::new(Vec::new()));
    let _inh_1 = mgr.inhibit_shortcuts(&surface_1, &seat, &h.qh, Arc::clone(&events_1));
    let inh_2 = mgr.inhibit_shortcuts(&surface_2, &seat, &h.qh, Arc::clone(&events_2));
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let cs_1 = match &reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => {
            assert_eq!(surface.surface, sid_1);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true) for surface_1, got {other:?}"),
    };
    assert!(matches!(
        reqs[1],
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest { surface, inhibit: true })
            if surface.surface == sid_2
    ));

    // Activate ONLY `surface_1` (leave `surface_2` inactive).
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_1,
                active: true,
            },
        )),
    );
    h.roundtrip();
    assert_eq!(
        *events_1.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );
    assert!(events_2.lock().unwrap().is_empty());

    // Extra client creates an inhibitor and disconnects abruptly.
    let mut extra = h.add_extra_client();
    let extra_compositor = extra.client_data.compositor.clone().unwrap();
    let extra_seat = extra.client_data.seat.clone().unwrap();
    let extra_mgr = extra
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let extra_surface = extra_compositor.create_surface(&extra.qh, ());
    let extra_inh = extra_mgr.inhibit_shortcuts(
        &extra_surface,
        &extra_seat,
        &extra.qh,
        Arc::new(Mutex::new(Vec::new())),
    );
    h.roundtrip_extra(&mut extra);
    let extra_reqs = h.drain_requests();
    assert_eq!(extra_reqs.len(), 1);
    let cs_extra = match &extra_reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => *surface,
        other => panic!("Expected KeyboardShortcutsInhibit(true) for extra client, got {other:?}"),
    };
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 3);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 3);

    drop((
        extra_inh,
        extra_surface,
        extra_mgr,
        extra_seat,
        extra_compositor,
        extra,
    ));
    h.dispatch_until(|state| state.live_keyboard_shortcuts_inhibitor_count() == 2);
    let disconnect_reqs = h.drain_requests();
    let uninhibit_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
                surface: cs_extra,
                inhibit: false,
            })
        })
        .expect("Abrupt client disconnect must emit KeyboardShortcutsInhibit(false).");
    let surf_destroy_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::Surface(SurfaceRequest {
                surface: cs_extra,
                payload: SurfaceRequestPayload::Destroyed,
            })
        })
        .expect("Abrupt client disconnect must emit Surface(Destroyed).");
    assert!(
        uninhibit_idx < surf_destroy_idx,
        "KeyboardShortcutsInhibit(false) must precede Surface(Destroyed): {disconnect_reqs:?}"
    );
    assert!(disconnect_reqs.contains(&Request::ClientDisconnected(cs_extra.client)));
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 2);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 2);

    // Disconnect `wprsc`: active `surface_1` receives `Inactive`; inactive
    // `surface_2` receives NO spurious `Inactive`. Destroy `inh_2` while detached,
    // then reconnect `wprsc` and verify resync replays ONLY `surface_1` after Commit.
    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(
        *events_1.lock().unwrap(),
        vec![
            WireKeyboardShortcutsInhibitEvent::Active,
            WireKeyboardShortcutsInhibitEvent::Inactive,
        ]
    );
    assert!(
        events_2.lock().unwrap().is_empty(),
        "Inactive inhibitor must not receive spurious inactive on wprsc disconnect."
    );

    inh_2.destroy();
    h.roundtrip();
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);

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
    let ksi_resyncs: Vec<(usize, KeyboardShortcutsInhibitRequest)> = resync_reqs
        .iter()
        .enumerate()
        .filter_map(|(idx, req)| match *req {
            Request::KeyboardShortcutsInhibit(r) => Some((idx, r)),
            _ => None,
        })
        .collect();
    assert_eq!(
        ksi_resyncs.len(),
        1,
        "Reconnect resync must replay only live inhibited surface_1: {resync_reqs:?}"
    );
    assert_eq!(
        ksi_resyncs[0].1,
        KeyboardShortcutsInhibitRequest {
            surface: cs_1,
            inhibit: true,
        }
    );
    assert!(
        commit_1_idx < ksi_resyncs[0].0,
        "Surface(Commit) must precede KeyboardShortcutsInhibit resync: {resync_reqs:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xwayland_keyboard_grab_v1_refcounting_disconnect_and_coexistence_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::Request;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = KsiWireHarness::new(true);
    let ksi_mgr = h
        .client_data
        .keyboard_shortcuts_inhibit_manager
        .clone()
        .unwrap();
    let grab_mgr = h
        .client_data
        .xwayland_keyboard_grab_manager
        .clone()
        .unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    h.drain_requests();

    // 1. Multi-grab refcounting (0 -> 1 -> 2 -> 1 -> 0).
    let g1 = grab_mgr.grab_keyboard(&surface, &seat, &h.qh, ());
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 1);
    let cs = match &reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => {
            assert_eq!(surface.surface, sid);
            *surface
        },
        other => panic!("Expected KeyboardShortcutsInhibit(true), got {other:?}"),
    };
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 1);

    let g2 = grab_mgr.grab_keyboard(&surface, &seat, &h.qh, ());
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 2);

    // Host activates inhibition while grabs hold the surface.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs,
                active: true,
            },
        )),
    );
    h.roundtrip();

    // 2. Coexistence: creating a `zwp_keyboard_shortcuts_inhibitor_v1` on the
    //    same surface while XWayland grabs exist MUST NOT raise `already_inhibited`,
    //    emits NO duplicate wire `inhibit: true`, and immediately receives `Active`
    //    since host inhibition is already active!
    let inh_events = Arc::new(Mutex::new(Vec::new()));
    let inh = ksi_mgr.inhibit_shortcuts(&surface, &seat, &h.qh, Arc::clone(&inh_events));
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        *inh_events.lock().unwrap(),
        vec![WireKeyboardShortcutsInhibitEvent::Active]
    );
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 2);

    // Destroying both grabs keeps inhibition active while `inh` is alive.
    g1.destroy();
    g2.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 0);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 1);

    // Adding a grab back, then destroying `inh`, STILL keeps inhibition active!
    let g3 = grab_mgr.grab_keyboard(&surface, &seat, &h.qh, ());
    h.roundtrip();
    assert!(h.drain_requests().is_empty());

    inh.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 1);
    assert_eq!(h.state.live_keyboard_shortcuts_inhibitor_count(), 0);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 1);

    // Destroying final grab `g3` (1 -> 0) emits `inhibit: false`.
    g3.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs,
                inhibit: false,
            }
        )]
    );
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 0);

    // 3. Abrupt extra-client disconnect with active XWayland grab cleans up and
    //    emits `inhibit: false` strictly BEFORE `Surface(Destroyed)`.
    let mut extra = h.add_extra_client();
    let extra_compositor = extra.client_data.compositor.clone().unwrap();
    let extra_seat = extra.client_data.seat.clone().unwrap();
    let extra_grab_mgr = extra
        .client_data
        .xwayland_keyboard_grab_manager
        .clone()
        .unwrap();
    let extra_surface = extra_compositor.create_surface(&extra.qh, ());
    let extra_grab = extra_grab_mgr.grab_keyboard(&extra_surface, &extra_seat, &extra.qh, ());
    h.roundtrip_extra(&mut extra);
    let extra_reqs = h.drain_requests();
    assert_eq!(extra_reqs.len(), 1);
    let cs_extra = match &extra_reqs[0] {
        Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
            surface,
            inhibit: true,
        }) => *surface,
        other => panic!("Expected KeyboardShortcutsInhibit(true) for extra grab, got {other:?}"),
    };
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 1);

    drop((
        extra_grab,
        extra_surface,
        extra_grab_mgr,
        extra_seat,
        extra_compositor,
        extra,
    ));
    h.dispatch_until(|state| state.live_xwayland_keyboard_grab_count() == 0);
    let disconnect_reqs = h.drain_requests();
    let uninhibit_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
                surface: cs_extra,
                inhibit: false,
            })
        })
        .expect("Abrupt grab client disconnect must emit KeyboardShortcutsInhibit(false).");
    let surf_destroy_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::Surface(SurfaceRequest {
                surface: cs_extra,
                payload: SurfaceRequestPayload::Destroyed,
            })
        })
        .expect("Abrupt grab client disconnect must emit Surface(Destroyed).");
    assert!(uninhibit_idx < surf_destroy_idx);
    assert_eq!(h.state.keyboard_shortcuts_inhibited_surface_count(), 0);
    assert_eq!(h.state.live_xwayland_keyboard_grab_count(), 0);
}

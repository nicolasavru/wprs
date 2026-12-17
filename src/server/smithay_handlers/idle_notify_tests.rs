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

//! Pure-Rust (Miri-verified) unit tests for [`IdleNotifyRegistry`].

use super::IdleNotifyRegistry;
use super::InsertIdleNotificationOutcome;
use super::ReconnectResyncPlan;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::wayland::IdleNotifyKey;
use crate::server::WprsServerState;

#[test]
fn test_idle_notify_registry_refcounting_timeout_zero_and_immediate_idled() {
    let mut reg: IdleNotifyRegistry<u32> = IdleNotifyRegistry::new();
    let key_zero = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: false,
    };
    let key_input = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: true,
    };

    // 1. First subscription for `timeout = 0` (`ignore_inhibitors = false`) transitions `0 -> 1`.
    let (h1, out1) = reg.create(key_zero, 101);
    assert_eq!(
        out1,
        InsertIdleNotificationOutcome {
            send_subscribe: true,
            emit_idled_immediately: false,
        }
    );
    assert_eq!(reg.subscribed_key_count(), 1);
    assert_eq!(reg.notification_count(), 1);
    assert_eq!(reg.key_refcount(key_zero), 1);

    // 2. Distinct `ignore_inhibitors` flag with identical timeout creates a distinct key (`0 -> 1`).
    let (hi1, out_i1) = reg.create(key_input, 201);
    assert_eq!(
        out_i1,
        InsertIdleNotificationOutcome {
            send_subscribe: true,
            emit_idled_immediately: false,
        }
    );
    assert_eq!(reg.subscribed_key_count(), 2);

    // 3. `resumed` prior to `idled` must be suppressed (protocol invariant).
    assert!(reg.on_host_event(key_zero.event(false)).is_empty());
    assert!(!reg.is_host_idled(key_zero));

    // 4. First `idled` notifies `h1`; duplicate `idled` is deduplicated.
    assert_eq!(reg.on_host_event(key_zero.event(true)), vec![101]);
    assert!(reg.is_host_idled(key_zero));
    assert!(reg.on_host_event(key_zero.event(true)).is_empty());

    // 5. Joining an already-idle key does NOT re-subscribe on the wire, and
    //    immediately emits `idled` to the newcomer while leaving `h1` alone.
    let (h2, out2) = reg.create(key_zero, 102);
    assert_eq!(
        out2,
        InsertIdleNotificationOutcome {
            send_subscribe: false,
            emit_idled_immediately: true,
        }
    );
    assert_eq!(reg.key_refcount(key_zero), 2);
    assert!(reg.on_host_event(key_zero.event(true)).is_empty());

    // 6. `resumed` notifies both `h1` and `h2` in creation order; duplicate `resumed` is ignored.
    assert_eq!(reg.on_host_event(key_zero.event(false)), vec![101, 102]);
    assert!(!reg.is_host_idled(key_zero));
    assert!(reg.on_host_event(key_zero.event(false)).is_empty());

    // 7. Destroying `h1` (`2 -> 1`) keeps the subscription alive; destroying again is idempotent.
    assert_eq!(reg.destroy(h1), None);
    assert_eq!(reg.destroy(h1), None);
    assert_eq!(reg.key_refcount(key_zero), 1);

    // 8. Destroying `h2` (`1 -> 0`) returns `Some(key_zero)` for wire unsubscribe.
    assert_eq!(reg.destroy(h2), Some(key_zero));
    assert_eq!(reg.destroy(h2), None);
    assert_eq!(reg.key_refcount(key_zero), 0);
    assert_eq!(reg.subscribed_key_count(), 1);

    // 9. Events for unsubscribed keys are ignored cleanly.
    assert!(reg.on_host_event(key_zero.event(true)).is_empty());

    // 10. Teardown remaining input-idle subscription (`1 -> 0`).
    assert_eq!(reg.destroy(hi1), Some(key_input));
    assert_eq!(reg.subscribed_key_count(), 0);
    assert_eq!(reg.notification_count(), 0);
}

#[test]
fn test_idle_notify_registry_detach_preserves_idled_and_reconnect_resumes_and_prunes() {
    let mut reg: IdleNotifyRegistry<(u32, bool)> = IdleNotifyRegistry::new();
    let key_long = IdleNotifyKey {
        timeout_ms: 300_000,
        ignore_inhibitors: false,
    };
    let key_short_input = IdleNotifyKey {
        timeout_ms: 5_000,
        ignore_inhibitors: true,
    };
    let key_dead_only = IdleNotifyKey {
        timeout_ms: 10_000,
        ignore_inhibitors: false,
    };

    // 1. Subscribe three keys: `key_long` (live + dead), `key_short_input`
    //    (live, never idled), and `key_dead_only` (dead, idled before detach).
    let (_h_long_live, _) = reg.create(key_long, (1, true));
    let (_h_long_dead, _) = reg.create(key_long, (2, false));
    let (_h_short_live, _) = reg.create(key_short_input, (3, true));
    let (_h_dead_only, _) = reg.create(key_dead_only, (4, false));

    // Mark `key_long` and `key_dead_only` idle before detach.
    assert_eq!(
        reg.on_host_event(key_long.event(true)),
        vec![(1, true), (2, false)]
    );
    assert_eq!(
        reg.on_host_event(key_dead_only.event(true)),
        vec![(4, false)]
    );

    // 2. Detach (`wprsc` disconnect): clears `host_idled` without emitting any
    //    `resumed` event, so apps stay idle while detached.
    reg.on_wprsc_disconnected();
    assert!(!reg.is_host_idled(key_long));
    assert!(!reg.is_host_idled(key_dead_only));

    // 3. A new notification created on `key_long` while detached must NOT
    //    inherit stale `host_idled` (no immediate `idled`) and must NOT
    //    receive a bogus `resumed` on reconnect.
    let (_h_long_new_while_detached, out_detached) = reg.create(key_long, (5, true));
    assert_eq!(
        out_detached,
        InsertIdleNotificationOutcome {
            send_subscribe: false,
            emit_idled_immediately: false,
        }
    );

    // 4. Reconnect: prunes dead resources `(2, false)` and `(4, false)` (dropping
    //    `key_dead_only`), resumes ONLY `(1, true)` (not `(3, true)` or `(5, true)`),
    //    and emits `active = true` in deterministic `(timeout_ms, ignore_inhibitors)` order.
    let plan = reg.prepare_reconnect_resync(|&(_, alive)| alive);
    assert_eq!(
        plan,
        ReconnectResyncPlan {
            to_resume: vec![(1, true)],
            requests: vec![key_short_input.request(true), key_long.request(true)],
        }
    );
    assert_eq!(reg.subscribed_key_count(), 2);
    assert_eq!(reg.notification_count(), 3);
    assert_eq!(reg.key_refcount(key_dead_only), 0);
    assert_eq!(reg.key_refcount(key_long), 2);

    // 5. After reconnect, if the new host immediately fires `idled` on
    //    `key_long`, BOTH live resources `(1, true)` and `(5, true)` receive it.
    assert_eq!(
        reg.on_host_event(key_long.event(true)),
        vec![(1, true), (5, true)]
    );
    // And a second reconnect without an intervening disconnect still cleanly
    // resumes both live idled resources and re-subscribes.
    let plan2 = reg.prepare_reconnect_resync(|&(_, alive)| alive);
    assert_eq!(
        plan2,
        ReconnectResyncPlan {
            to_resume: vec![(1, true), (5, true)],
            requests: vec![key_short_input.request(true), key_long.request(true)],
        }
    );
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum WireIdleNotifyEvent {
    Idled,
    Resumed,
}

#[derive(Default)]
struct IdleNotifyWireClientData {
    registry: Option<smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry>,
    seat: Option<smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat>,
    extra_seats: Vec<smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat>,
    idle_notify_global: Option<(u32, u32)>,
    idle_notifier: Option<
        smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1,
    >,
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        (),
    > for IdleNotifyWireClientData
{
    fn event(
        state: &mut Self,
        registry: &smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        event: smithay_client_toolkit::reexports::client::protocol::wl_registry::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::protocol::wl_registry;
        use smithay_client_toolkit::reexports::client::protocol::wl_seat;
        use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;

        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_seat" => {
                    let bound =
                        registry.bind::<wl_seat::WlSeat, _, _>(name, version.min(7), qh, ());
                    if state.seat.is_none() {
                        state.seat = Some(bound);
                    } else {
                        state.extra_seats.push(bound);
                    }
                },
                "ext_idle_notifier_v1" => {
                    state.idle_notify_global = Some((name, version));
                    state.idle_notifier = Some(registry.bind::<ExtIdleNotifierV1, _, _>(
                        name,
                        version.min(2),
                        qh,
                        (),
                    ));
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
    > for IdleNotifyWireClientData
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

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1::ExtIdleNotificationV1,
        std::sync::Arc<std::sync::Mutex<Vec<WireIdleNotifyEvent>>>,
    > for IdleNotifyWireClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1::ExtIdleNotificationV1,
        event: smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1::Event,
        events: &std::sync::Arc<std::sync::Mutex<Vec<WireIdleNotifyEvent>>>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1;
        match event {
            ext_idle_notification_v1::Event::Idled => {
                events.lock().unwrap().push(WireIdleNotifyEvent::Idled);
            },
            ext_idle_notification_v1::Event::Resumed => {
                events.lock().unwrap().push(WireIdleNotifyEvent::Resumed);
            },
            _ => {},
        }
    }
}

smithay_client_toolkit::reexports::client::delegate_noop!(
    IdleNotifyWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    IdleNotifyWireClientData: ignore smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1
);

struct ExtraIdleNotifyWireClient {
    conn: smithay_client_toolkit::reexports::client::Connection,
    queue: smithay_client_toolkit::reexports::client::EventQueue<IdleNotifyWireClientData>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<IdleNotifyWireClientData>,
    client_data: IdleNotifyWireClientData,
}

struct IdleNotifyWireHarness {
    display: smithay::reexports::wayland_server::Display<WprsServerState>,
    _event_loop: smithay::reexports::calloop::EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: smithay_client_toolkit::reexports::client::Connection,
    queue: smithay_client_toolkit::reexports::client::EventQueue<IdleNotifyWireClientData>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<IdleNotifyWireClientData>,
    client_data: IdleNotifyWireClientData,
}

impl IdleNotifyWireHarness {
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
        let reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn,
            queue,
            qh,
            client_data: IdleNotifyWireClientData {
                registry: Some(reg),
                ..IdleNotifyWireClientData::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn add_extra_client(&mut self) -> ExtraIdleNotifyWireClient {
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
        let mut extra = ExtraIdleNotifyWireClient {
            conn,
            queue,
            qh,
            client_data: IdleNotifyWireClientData {
                registry: Some(reg),
                ..IdleNotifyWireClientData::default()
            },
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    fn roundtrip(&mut self) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = self.conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = self.queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = self.queue.dispatch_pending(&mut self.client_data);
            if let Some(err) = self.conn.protocol_error() {
                panic!("unexpected protocol error: {err:?}");
            }
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("roundtrip did not finish");
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraIdleNotifyWireClient) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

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
fn test_ext_idle_notify_v1_v2_refcount_dedup_notifier_destroy_and_invalid_seat_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;

    use crate::serialization::Event;
    use crate::serialization::RecvType;

    let mut h = IdleNotifyWireHarness::new(true);
    let (global_name, global_version) = h
        .client_data
        .idle_notify_global
        .expect("wprsd must advertise ext_idle_notifier_v1.");
    assert_eq!(
        global_version, 2,
        "wprsd must advertise ext_idle_notifier_v1 at version 2."
    );

    let notifier_v2 = h
        .client_data
        .idle_notifier
        .clone()
        .expect("wprsd must allow binding ext_idle_notifier_v1 v2.");
    let notifier_v1 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<ExtIdleNotifierV1, _, _>(global_name, 1, &h.qh, ());
    let seat = h.client_data.seat.clone().unwrap();

    let key_zero_v1 = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: false,
    };
    let key_zero_v2 = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: true,
    };

    // 1. v1 `get_idle_notification(timeout = 0)` and v2
    //    `get_input_idle_notification(timeout = 0)` create distinct keys.
    let events_v1_a = Arc::new(Mutex::new(Vec::new()));
    let notif_v1_a = notifier_v1.get_idle_notification(0, &seat, &h.qh, Arc::clone(&events_v1_a));
    let events_v2_a = Arc::new(Mutex::new(Vec::new()));
    let notif_v2_a =
        notifier_v2.get_input_idle_notification(0, &seat, &h.qh, Arc::clone(&events_v2_a));
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::IdleNotify(key_zero_v1.request(true)),
            Request::IdleNotify(key_zero_v2.request(true)),
        ]
    );
    assert_eq!(h.state.idle_notify_manager_state.subscribed_key_count(), 2);
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        2
    );

    // 2. Destroying the `ext_idle_notifier_v1` manager preserves all live
    //    `ext_idle_notification_v1` objects (per spec).
    notifier_v1.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        2
    );

    // 3. `resumed` prior to `idled` is suppressed; `idled` delivers once;
    //    duplicate `idled` is deduplicated.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::IdleNotify(key_zero_v1.event(false))),
    );
    h.roundtrip();
    assert!(events_v1_a.lock().unwrap().is_empty());

    for _ in 0..2 {
        h.state.handle_event(
            h.conn_id,
            RecvType::Object(Event::IdleNotify(key_zero_v1.event(true))),
        );
    }
    h.roundtrip();
    assert_eq!(
        *events_v1_a.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled]
    );
    assert!(events_v2_a.lock().unwrap().is_empty());

    // 4. Joining an already-idle key (from a second notification on `notifier_v2`)
    //    must NOT re-emit wire subscribe, and must immediately emit `idled` to
    //    the newcomer while not double-emitting to `notif_v1_a`.
    let events_v1_b = Arc::new(Mutex::new(Vec::new()));
    let notif_v1_b = notifier_v2.get_idle_notification(0, &seat, &h.qh, Arc::clone(&events_v1_b));
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        *events_v1_a.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled]
    );
    assert_eq!(
        *events_v1_b.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled]
    );
    assert_eq!(h.state.idle_notify_manager_state.subscribed_key_count(), 2);
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        3
    );

    // 5. `resumed` notifies both `notif_v1_a` and `notif_v1_b`; duplicate
    //    `resumed` is ignored.
    for _ in 0..2 {
        h.state.handle_event(
            h.conn_id,
            RecvType::Object(Event::IdleNotify(key_zero_v1.event(false))),
        );
    }
    h.roundtrip();
    assert_eq!(
        *events_v1_a.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled, WireIdleNotifyEvent::Resumed]
    );
    assert_eq!(
        *events_v1_b.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled, WireIdleNotifyEvent::Resumed]
    );

    // 6. v2 `get_input_idle_notification` delivers `idled` / `resumed` cleanly.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::IdleNotify(key_zero_v2.event(true))),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::IdleNotify(key_zero_v2.event(false))),
    );
    h.roundtrip();
    assert_eq!(
        *events_v2_a.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled, WireIdleNotifyEvent::Resumed]
    );

    // 7. Unknown/foreign `wl_seat` initializes inert without panicking, without
    //    emitting wire subscribe, and destroying it does not affect live keys.
    let _foreign_seat = h
        .state
        .seat_state
        .new_wl_seat(&h.display.handle(), "foreign-seat");
    h.roundtrip();
    h.roundtrip();
    let foreign_seat = h
        .client_data
        .extra_seats
        .pop()
        .expect("Client must bind foreign wl_seat global.");
    let foreign_events = Arc::new(Mutex::new(Vec::new()));
    let inert_notif =
        notifier_v2.get_idle_notification(0, &foreign_seat, &h.qh, Arc::clone(&foreign_events));
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        3
    );
    assert!(foreign_events.lock().unwrap().is_empty());
    inert_notif.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        3
    );

    // 8. Refcount teardown: destroying `notif_v1_a` (2 -> 1) emits nothing;
    //    destroying `notif_v1_b` (1 -> 0) and `notif_v2_a` (1 -> 0) emits
    //    `active: false` for each.
    notif_v1_a.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        2
    );

    notif_v1_b.destroy();
    notif_v2_a.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::IdleNotify(key_zero_v1.request(false)),
            Request::IdleNotify(key_zero_v2.request(false)),
        ]
    );
    assert_eq!(h.state.idle_notify_manager_state.subscribed_key_count(), 0);
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        0
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ext_idle_notify_abrupt_client_disconnect_and_detach_reconnect_resync_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use crate::serialization::Event;
    use crate::serialization::RecvType;

    let mut h = IdleNotifyWireHarness::new(true);
    let notifier = h.client_data.idle_notifier.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let key_shared = IdleNotifyKey {
        timeout_ms: 60_000,
        ignore_inhibitors: false,
    };
    let key_extra_only = IdleNotifyKey {
        timeout_ms: 15_000,
        ignore_inhibitors: true,
    };
    let key_active = IdleNotifyKey {
        timeout_ms: 5_000,
        ignore_inhibitors: false,
    };

    // 1. Primary client subscribes `key_shared` and `key_active`; extra client
    //    subscribes `key_shared` (refcount 2) and `key_extra_only` (refcount 1).
    let events_shared_1 = Arc::new(Mutex::new(Vec::new()));
    let _notif_shared_1 =
        notifier.get_idle_notification(60_000, &seat, &h.qh, Arc::clone(&events_shared_1));
    let events_active = Arc::new(Mutex::new(Vec::new()));
    let _notif_active =
        notifier.get_idle_notification(5_000, &seat, &h.qh, Arc::clone(&events_active));
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::IdleNotify(key_shared.request(true)),
            Request::IdleNotify(key_active.request(true)),
        ]
    );

    let mut extra = h.add_extra_client();
    let extra_notifier = extra.client_data.idle_notifier.clone().unwrap();
    let extra_seat = extra.client_data.seat.clone().unwrap();
    let extra_shared_events = Arc::new(Mutex::new(Vec::new()));
    let _extra_shared = extra_notifier.get_idle_notification(
        60_000,
        &extra_seat,
        &extra.qh,
        Arc::clone(&extra_shared_events),
    );
    let extra_only_events = Arc::new(Mutex::new(Vec::new()));
    let _extra_only = extra_notifier.get_input_idle_notification(
        15_000,
        &extra_seat,
        &extra.qh,
        Arc::clone(&extra_only_events),
    );
    h.roundtrip_extra(&mut extra);
    assert_eq!(
        h.drain_requests(),
        vec![Request::IdleNotify(key_extra_only.request(true))]
    );
    assert_eq!(h.state.idle_notify_manager_state.subscribed_key_count(), 3);
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        4
    );

    // 2. Abrupt extra-client disconnect (`Dispatch::destroyed`) tears down
    //    `key_extra_only` (`1 -> 0` emits `active: false`) while preserving
    //    `key_shared` (`2 -> 1`, no wire unsubscribe).
    drop(extra);
    h.roundtrip();
    let disconnect_reqs = h.drain_requests();
    assert!(
        disconnect_reqs.contains(&Request::IdleNotify(key_extra_only.request(false))),
        "Abrupt client disconnect must emit IdleNotify(active: false) for 1 -> 0 key: {disconnect_reqs:?}"
    );
    assert!(
        !disconnect_reqs.contains(&Request::IdleNotify(key_shared.request(false))),
        "Shared key with surviving subscriber must stay subscribed: {disconnect_reqs:?}"
    );
    assert_eq!(h.state.idle_notify_manager_state.subscribed_key_count(), 2);
    assert_eq!(
        h.state.idle_notify_manager_state.live_notification_count(),
        2
    );

    // 3. Mark `key_shared` idle (leaving `key_active` non-idle), then detach
    //    `wprsc`: MUST NOT emit a fake `resumed` while detached!
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::IdleNotify(key_shared.event(true))),
    );
    h.roundtrip();
    assert_eq!(
        *events_shared_1.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled]
    );
    assert!(events_active.lock().unwrap().is_empty());

    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(
        *events_shared_1.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled],
        "Detaching wprsc must NOT emit a false resumed event while detached."
    );

    // 4. Create a second notification on `key_shared` while detached: must NOT
    //    receive stale immediate `idled` and must NOT get spurious `resumed` on
    //    reconnect.
    let events_shared_2 = Arc::new(Mutex::new(Vec::new()));
    let _notif_shared_2 =
        notifier.get_idle_notification(60_000, &seat, &h.qh, Arc::clone(&events_shared_2));
    h.roundtrip();
    assert!(events_shared_2.lock().unwrap().is_empty());

    // 5. Reconnect `wprsc`: resumes ONLY `notif_shared_1` (not `notif_active`
    //    and not `notif_shared_2`), and re-sends `active: true` for both live
    //    keys in deterministic `(timeout_ms, ignore_inhibitors)` order.
    h.connect_wprsc();
    h.roundtrip();
    assert_eq!(
        *events_shared_1.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled, WireIdleNotifyEvent::Resumed]
    );
    assert!(events_shared_2.lock().unwrap().is_empty());
    assert!(events_active.lock().unwrap().is_empty());

    let resync_reqs: Vec<_> = h
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::IdleNotify(r) => Some(r),
            _ => None,
        })
        .collect();
    assert_eq!(
        resync_reqs,
        vec![key_active.request(true), key_shared.request(true)]
    );

    // 6. Post-reconnect host `idled` on `key_shared` delivers cleanly to BOTH
    //    `notif_shared_1` and `notif_shared_2`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::IdleNotify(key_shared.event(true))),
    );
    h.roundtrip();
    assert_eq!(
        *events_shared_1.lock().unwrap(),
        vec![
            WireIdleNotifyEvent::Idled,
            WireIdleNotifyEvent::Resumed,
            WireIdleNotifyEvent::Idled,
        ]
    );
    assert_eq!(
        *events_shared_2.lock().unwrap(),
        vec![WireIdleNotifyEvent::Idled]
    );
}

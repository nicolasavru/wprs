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

//! Server wire tests for `ext_idle_notify_v1` (v1 & v2).

use std::sync::Arc;
use std::sync::Mutex;

use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;

use super::WaylandTestHarness;
use super::WireIdleNotifyEvent;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::wayland::IdleNotifyKey;

#[test]
#[cfg_attr(miri, ignore)]
fn test_ext_idle_notify_v1_v2_refcount_dedup_notifier_destroy_and_invalid_seat_wire() {
    let mut h = WaylandTestHarness::new(true);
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
    // Also bind a v1 handle to verify both v1 and v2 clients work seamlessly.
    let notifier_v1 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<ExtIdleNotifierV1, _, _>(global_name, 1, &h.qh, ());
    let seat = h.client_data.seat.clone().unwrap();
    let conn_id = h.conn_id.unwrap();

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
    //    duplicate `idled` is deduplicated; `SessionLocked(true)` does NOT
    //    suppress or resume idle notifications.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::IdleNotify(key_zero_v1.event(false))),
    );
    h.roundtrip();
    assert!(events_v1_a.lock().unwrap().is_empty());

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    for _ in 0..2 {
        h.state.handle_event(
            conn_id,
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

    // 5. `resumed` notifies both `notif_v1_a` and `notif_v1_b` (still while
    //    SessionLocked(true)); duplicate `resumed` is ignored.
    for _ in 0..2 {
        h.state.handle_event(
            conn_id,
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
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));

    // 6. v2 `get_input_idle_notification` delivers `idled` / `resumed` cleanly.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::IdleNotify(key_zero_v2.event(true))),
    );
    h.state.handle_event(
        conn_id,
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
    let mut h = WaylandTestHarness::new(true);
    let notifier = h.client_data.idle_notifier.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();
    let conn_id = h.conn_id.unwrap();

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
        conn_id,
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
    let new_conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        new_conn_id,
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

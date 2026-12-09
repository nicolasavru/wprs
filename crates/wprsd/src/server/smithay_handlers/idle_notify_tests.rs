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

use wprs_proto::serialization::wayland::IdleNotifyKey;

use super::IdleNotifyRegistry;
use super::InsertIdleNotificationOutcome;
use super::ReconnectResyncPlan;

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

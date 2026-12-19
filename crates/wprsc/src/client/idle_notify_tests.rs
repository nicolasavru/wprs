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

//! Pure-Rust (Miri-verified) unit tests for [`ClientIdleNotifyState`].

use std::cell::RefCell;
use std::rc::Rc;

use wprs_protocol::serialization::wayland::IdleNotifyKey;

use super::ClientIdleNotifyState;
use super::supports_input_idle_notification;

#[derive(Debug)]
struct FakeProxy {
    id: u32,
    drops: Rc<RefCell<Vec<u32>>>,
}

impl FakeProxy {
    fn new(id: u32, drops: &Rc<RefCell<Vec<u32>>>) -> Self {
        Self {
            id,
            drops: Rc::clone(drops),
        }
    }
}

impl Drop for FakeProxy {
    fn drop(&mut self) {
        self.drops.borrow_mut().push(self.id);
    }
}

#[test]
fn test_client_idle_notify_multi_seat_aggregation_and_stale_proxy_rejection() {
    assert!(!supports_input_idle_notification(1));
    assert!(supports_input_idle_notification(2));

    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state: ClientIdleNotifyState<u32, FakeProxy> = ClientIdleNotifyState::new();
    let key = IdleNotifyKey {
        timeout_ms: 60_000,
        ignore_inhibitors: true,
    };

    assert!(state.is_empty());
    assert!(state.set_active(key, true));
    assert_eq!(state.desired_count(), 1);
    assert!(!state.is_idled(key));

    // Materialize seat 1 and seat 2 (both start active).
    assert!(!state.insert_proxy(key, 1, FakeProxy::new(10, &drops)));
    assert!(!state.insert_proxy(key, 2, FakeProxy::new(20, &drops)));
    assert_eq!(state.materialized_count(), 2);
    assert!(state.has_proxy(key, &1));
    assert!(state.has_proxy(key, &2));

    // Seat 1 idles while seat 2 is still active -> aggregate stays active!
    assert!(!state.on_host_idled(key, &1, |p| p.id == 10));
    assert!(!state.is_idled(key));

    // Duplicate idled on seat 1 or stale proxy event on seat 2 -> ignored.
    assert!(!state.on_host_idled(key, &1, |p| p.id == 10));
    assert!(!state.on_host_idled(key, &2, |p| p.id == 999));
    assert!(!state.is_idled(key));

    // Resuming seat 1 while aggregate was never idled -> must NOT emit resumed!
    assert!(!state.on_host_resumed(key, &1, |p| p.id == 10));
    assert!(!state.is_idled(key));

    // Now both seat 1 and seat 2 become idle -> aggregate transitions `resumed -> idled` on the 2nd.
    assert!(!state.on_host_idled(key, &1, |p| p.id == 10));
    assert!(state.on_host_idled(key, &2, |p| p.id == 20));
    assert!(state.is_idled(key));

    // Adding a 3rd (initially active) seat while aggregate is idle transitions `idled -> resumed`!
    assert!(state.insert_proxy(key, 3, FakeProxy::new(30, &drops)));
    assert!(!state.is_idled(key));

    // Removing the only active seat (seat 3) leaves seats 1 & 2 both idle -> `resumed -> idled`!
    assert_eq!(state.on_seat_removed(&3), vec![(key, true)]);
    assert_eq!(*drops.borrow(), vec![30]);
    assert!(state.is_idled(key));

    // Removing one of two idle seats (seat 2) keeps aggregate idle (no transition).
    assert!(state.on_seat_removed(&2).is_empty());
    assert_eq!(*drops.borrow(), vec![30, 20]);
    assert!(state.is_idled(key));

    // Stale proxy resume on seat 1 is rejected; real proxy resume transitions `idled -> resumed`.
    assert!(!state.on_host_resumed(key, &1, |p| p.id == 999));
    assert!(state.is_idled(key));
    assert!(state.on_host_resumed(key, &1, |p| p.id == 10));
    assert!(!state.is_idled(key));
    // Duplicate resumed is ignored.
    assert!(!state.on_host_resumed(key, &1, |p| p.id == 10));

    // Idle seat 1 again, then remove the last seat -> transitions `idled -> resumed`!
    assert!(state.on_host_idled(key, &1, |p| p.id == 10));
    assert_eq!(state.on_seat_removed(&1), vec![(key, false)]);
    assert_eq!(*drops.borrow(), vec![30, 20, 10]);
    assert!(!state.is_idled(key));
    assert_eq!(state.materialized_count(), 0);
    assert!(state.is_desired(key));
}

#[test]
fn test_client_idle_notify_global_removal_deterministic_drop_order_and_unsubscribe() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state: ClientIdleNotifyState<u32, FakeProxy> = ClientIdleNotifyState::new();

    let key_a = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: false,
    };
    let key_b = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: true,
    };
    let key_c = IdleNotifyKey {
        timeout_ms: 10_000,
        ignore_inhibitors: false,
    };

    // Insert out of sorted order to verify deterministic sorting.
    assert!(state.set_active(key_c, true));
    assert!(state.set_active(key_b, true));
    assert!(state.set_active(key_a, true));
    assert_eq!(state.desired_keys_sorted(), vec![key_a, key_b, key_c]);

    assert!(!state.insert_proxy(key_a, 1, FakeProxy::new(1, &drops)));
    assert!(!state.insert_proxy(key_b, 1, FakeProxy::new(2, &drops)));
    assert!(!state.insert_proxy(key_c, 1, FakeProxy::new(3, &drops)));

    // Idle key_a and key_c; leave key_b active.
    assert!(state.on_host_idled(key_a, &1, |p| p.id == 1));
    assert!(state.on_host_idled(key_c, &1, |p| p.id == 3));

    // Global removal drops proxies in deterministic `(timeout_ms, ignore_inhibitors)`
    // order, returns only the previously idled keys in sorted order, and retains
    // desired keys for future re-advertisement.
    assert_eq!(state.clear_all_proxies(), vec![key_a, key_c]);
    assert_eq!(*drops.borrow(), vec![1, 2, 3]);
    assert_eq!(state.materialized_count(), 0);
    assert_eq!(state.desired_count(), 3);
    assert!(!state.is_idled(key_a));
    assert!(!state.is_idled(key_c));

    // Re-materializing after global re-advertisement works cleanly.
    drops.borrow_mut().clear();
    assert!(!state.insert_proxy(key_b, 1, FakeProxy::new(20, &drops)));
    assert_eq!(state.materialized_count(), 1);

    // Unsubscribing drops materialized proxies immediately and is idempotent.
    assert!(!state.set_active(key_b, false));
    assert_eq!(*drops.borrow(), vec![20]);
    assert!(!state.is_desired(key_b));
    assert!(!state.set_active(key_b, false));
    assert_eq!(state.desired_count(), 2);
}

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

use std::cell::RefCell;
use std::rc::Rc;

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::*;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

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
fn test_client_keyboard_shortcuts_inhibit_multiseat_active_and_stale_proxy() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state: ClientKeyboardShortcutsInhibitState<u32, FakeProxy> =
        ClientKeyboardShortcutsInhibitState::new();
    let s1 = cs(1, 10);

    assert!(state.is_empty());
    assert_eq!(
        state.set_inhibited(s1, true),
        SetInhibitedOutcome::Desired {
            already_active: false,
        }
    );
    assert!(state.is_desired(s1));
    assert!(state.is_remote_desired(s1));
    assert_eq!(state.desired_count(), 1);
    assert_eq!(state.materialized_count(), 0);

    // Materialize across two seats.
    state.insert_proxy(s1, 1, FakeProxy::new(101, &drops));
    state.insert_proxy(s1, 2, FakeProxy::new(102, &drops));
    assert_eq!(state.materialized_count(), 2);
    assert!(state.has_proxy(s1, &1));
    assert!(state.has_proxy(s1, &2));

    // Stale proxy IDs and locked sessions never transition active state.
    assert!(!state.on_host_active(s1, &1, false, |p| p.id == 999));
    assert!(!state.on_host_active(s1, &1, true, |p| p.id == 101));
    assert!(!state.on_host_inactive(s1, &1, |p| p.id == 101));
    assert!(!state.is_active(s1));

    // Seat 1 activates -> 0 -> 1 emits `active: true`; duplicate is suppressed.
    assert!(state.on_host_active(s1, &1, false, |p| p.id == 101));
    assert!(state.is_active(s1));
    assert!(!state.on_host_active(s1, &1, false, |p| p.id == 101));

    // Seat 2 also activates -> 1 -> 2 does not re-emit `active: true`.
    assert!(!state.on_host_active(s1, &2, false, |p| p.id == 102));

    // Seat 1 deactivates while seat 2 stays active -> no `inactive` yet.
    assert!(!state.on_host_inactive(s1, &1, |p| p.id == 101));
    assert!(state.is_active(s1));

    // Removing seat 2 drops proxy 102 and transitions 1 -> 0 (`inactive`).
    assert_eq!(state.on_seat_removed(&2), vec![s1]);
    assert_eq!(*drops.borrow(), vec![102]);
    assert!(!state.is_active(s1));
    assert_eq!(state.materialized_count(), 1);

    // Setting `inhibit = false` drops remaining proxy 101 immediately.
    assert_eq!(state.set_inhibited(s1, false), SetInhibitedOutcome::Cleared);
    assert_eq!(*drops.borrow(), vec![102, 101]);
    assert!(state.is_empty());
    // Idempotent repeat `inhibit = false`.
    assert_eq!(state.set_inhibited(s1, false), SetInhibitedOutcome::Cleared);
}

#[test]
fn test_client_keyboard_shortcuts_inhibit_lock_clear_and_deterministic_drop_order() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state: ClientKeyboardShortcutsInhibitState<u32, FakeProxy> =
        ClientKeyboardShortcutsInhibitState::new();
    let s_b = cs(2, 20);
    let s_a2 = cs(1, 30);
    let s_a1 = cs(1, 10);

    for s in [s_b, s_a2, s_a1] {
        assert_eq!(
            state.set_inhibited(s, true),
            SetInhibitedOutcome::Desired {
                already_active: false,
            }
        );
    }
    state.insert_proxy(s_b, 1, FakeProxy::new(3, &drops));
    state.insert_proxy(s_a2, 1, FakeProxy::new(2, &drops));
    state.insert_proxy(s_a1, 1, FakeProxy::new(1, &drops));

    // Activate only `s_b` and `s_a1` (`s_a2` stays inactive).
    assert!(state.on_host_active(s_b, &1, false, |p| p.id == 3));
    assert!(state.on_host_active(s_a1, &1, false, |p| p.id == 1));

    // `clear_all_proxies` drops proxies in deterministic `(client, surface)`
    // order, returns ONLY previously active surfaces, and preserves desired keys.
    assert_eq!(state.clear_all_proxies(), vec![s_a1, s_b]);
    assert_eq!(*drops.borrow(), vec![1, 2, 3]);
    assert_eq!(state.desired_count(), 3);
    assert_eq!(state.materialized_count(), 0);
    assert_eq!(state.desired_surfaces_sorted(), vec![s_a1, s_a2, s_b]);

    // Re-materialize after unlock / global re-add.
    drops.borrow_mut().clear();
    state.insert_proxy(s_a1, 1, FakeProxy::new(11, &drops));
    state.insert_proxy(s_a2, 1, FakeProxy::new(12, &drops));
    state.insert_proxy(s_b, 1, FakeProxy::new(13, &drops));

    // Removing client 1 drops `s_a1` then `s_a2` deterministically without
    // touching client 2 (`s_b`).
    assert_eq!(state.remove_client(ClientId(1)), 2);
    assert_eq!(*drops.borrow(), vec![11, 12]);
    assert_eq!(state.desired_count(), 1);
    assert_eq!(state.materialized_count(), 1);

    // Removing `s_b` drops proxy 13 immediately.
    assert!(state.remove_surface(s_b));
    assert!(!state.remove_surface(s_b));
    assert_eq!(*drops.borrow(), vec![11, 12, 13]);
    assert!(state.is_empty());
}

#[test]
fn test_client_keyboard_shortcuts_inhibit_local_override_and_escape_isolation() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state: ClientKeyboardShortcutsInhibitState<u32, FakeProxy> =
        ClientKeyboardShortcutsInhibitState::new();
    let local_s = cs(1, 10);
    let remote_s = cs(1, 20);
    let other_s = cs(1, 30);

    // Pure local override: host active/inactive never emit wire events.
    state.set_local_override(local_s, true);
    assert!(state.is_desired(local_s));
    assert!(!state.is_remote_desired(local_s));
    state.insert_proxy(local_s, 1, FakeProxy::new(100, &drops));
    assert!(!state.on_host_active(local_s, &1, false, |p| p.id == 100));
    assert!(state.is_active(local_s));
    assert!(!state.on_host_inactive(local_s, &1, |p| p.id == 100));
    assert!(!state.is_active(local_s));
    assert!(!state.on_host_active(local_s, &1, false, |p| p.id == 100));

    // Upgrading an active local-override surface to remote-desired reports
    // `already_active: true` so the caller notifies `wprsd` without recreating
    // the host proxy.
    assert_eq!(
        state.set_inhibited(local_s, true),
        SetInhibitedOutcome::Desired {
            already_active: true,
        }
    );
    assert!(state.is_remote_desired(local_s));
    // Clearing remote desired while local override stays active keeps the proxy.
    assert_eq!(
        state.set_inhibited(local_s, false),
        SetInhibitedOutcome::Cleared
    );
    assert!(state.is_desired(local_s));
    assert!(!state.is_remote_desired(local_s));
    assert_eq!(state.materialized_count(), 1);
    assert!(drops.borrow().is_empty());

    // Remote-desired surfaces on `remote_s` (escaped) and `other_s` (untouched).
    assert_eq!(
        state.set_inhibited(remote_s, true),
        SetInhibitedOutcome::Desired {
            already_active: false,
        }
    );
    assert_eq!(
        state.set_inhibited(other_s, true),
        SetInhibitedOutcome::Desired {
            already_active: false,
        }
    );
    state.insert_proxy(remote_s, 1, FakeProxy::new(200, &drops));
    state.insert_proxy(other_s, 1, FakeProxy::new(300, &drops));
    assert!(state.on_host_active(remote_s, &1, false, |p| p.id == 200));
    assert!(state.on_host_active(other_s, &1, false, |p| p.id == 300));
    assert_eq!(
        state.materialized_surfaces(),
        vec![local_s, remote_s, other_s]
    );

    // Escaping `local_s` + `remote_s` drops both proxies in deterministic order,
    // removes pure-local `local_s`, keeps `remote_s` desired (unmaterialized),
    // leaves `other_s` untouched, and emits deactivation ONLY for `remote_s`.
    let deactivated = state.escape_surfaces(|s| s == local_s || s == remote_s);
    assert_eq!(deactivated, vec![remote_s]);
    assert_eq!(*drops.borrow(), vec![100, 200]);
    assert!(!state.is_desired(local_s));
    assert!(state.is_remote_desired(remote_s));
    assert!(!state.any_materialized_matching(|s| s == remote_s));
    assert!(state.any_materialized_matching(|s| s == other_s));
    assert_eq!(state.materialized_surfaces(), vec![other_s]);
}

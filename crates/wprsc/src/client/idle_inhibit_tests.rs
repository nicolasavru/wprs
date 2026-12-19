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

//! Pure-Rust (Miri-verified) unit tests for [`ClientIdleInhibitState`].

use std::cell::RefCell;
use std::rc::Rc;

use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::ClientIdleInhibitState;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

struct DropRecorder {
    id: u32,
    log: Rc<RefCell<Vec<u32>>>,
}

impl DropRecorder {
    fn new(id: u32, log: &Rc<RefCell<Vec<u32>>>) -> Self {
        Self {
            id,
            log: Rc::clone(log),
        }
    }
}

impl Drop for DropRecorder {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
    }
}

#[test]
fn test_client_idle_inhibit_deduplication_and_idempotent_uninhibit() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state = ClientIdleInhibitState::new();
    let s1 = cs(1, 10);

    // Uninhibit on unknown surface is an idempotent no-op.
    assert!(!state.set_inhibited(s1, false));
    assert!(state.is_empty());

    // First inhibit requests materialization.
    assert!(state.set_inhibited(s1, true));
    assert!(state.is_desired(s1));
    assert!(!state.is_materialized(s1));
    assert_eq!(state.desired_count(), 1);
    assert_eq!(state.materialized_count(), 0);

    // Repeated inhibit before materialization still requests materialization
    // without creating duplicate entries.
    assert!(state.set_inhibited(s1, true));
    assert_eq!(state.desired_count(), 1);

    state.set_proxy(s1, DropRecorder::new(1, &drops));
    assert!(state.is_materialized(s1));
    assert_eq!(state.materialized_count(), 1);

    // Duplicate inhibit while already materialized must NOT request another proxy.
    assert!(!state.set_inhibited(s1, true));
    assert!(drops.borrow().is_empty());

    // Uninhibit drops the proxy immediately and removes the desired entry.
    assert!(!state.set_inhibited(s1, false));
    assert_eq!(*drops.borrow(), vec![1]);
    assert!(!state.is_desired(s1));
    assert!(state.is_empty());

    // Second uninhibit is idempotent.
    assert!(!state.set_inhibited(s1, false));
    assert_eq!(*drops.borrow(), vec![1]);
}

#[test]
fn test_client_idle_inhibit_session_lock_suspend_and_restore() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state = ClientIdleInhibitState::new();
    let s_b = cs(2, 20);
    let s_a = cs(1, 10);
    let s_c = cs(1, 30);

    assert!(state.set_inhibited(s_b, true));
    state.set_proxy(s_b, DropRecorder::new(20, &drops));
    assert!(state.set_inhibited(s_a, true));
    state.set_proxy(s_a, DropRecorder::new(10, &drops));

    // Session lock (or global removal) drops all host proxies in deterministic
    // `(client, surface)` order while keeping desired keys for restore.
    state.clear_all_proxies();
    assert_eq!(*drops.borrow(), vec![10, 20]);
    assert_eq!(state.desired_count(), 2);
    assert_eq!(state.materialized_count(), 0);

    // Changes while locked: `s_c` becomes inhibited and `s_a` uninhibits.
    assert!(state.set_inhibited(s_c, true));
    assert!(!state.set_inhibited(s_a, false));

    // Unlock restores only `s_c` and `s_b` in deterministic order.
    let to_restore = state.unmaterialized_surfaces_sorted();
    assert_eq!(to_restore, vec![s_c, s_b]);
    for (idx, surface) in to_restore.into_iter().enumerate() {
        state.set_proxy(surface, DropRecorder::new(100 + idx as u32, &drops));
    }
    assert_eq!(state.materialized_count(), 2);
    assert!(state.unmaterialized_surfaces_sorted().is_empty());
}

#[test]
fn test_client_idle_inhibit_surface_and_client_removal() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut state = ClientIdleInhibitState::new();
    let c1_s2 = cs(1, 20);
    let c1_s1 = cs(1, 10);
    let c2_s1 = cs(2, 10);

    for (surface, id) in [(c1_s2, 12), (c1_s1, 11), (c2_s1, 21)] {
        assert!(state.set_inhibited(surface, true));
        state.set_proxy(surface, DropRecorder::new(id, &drops));
    }

    assert!(state.remove_surface(c2_s1));
    assert!(!state.remove_surface(c2_s1));
    assert_eq!(*drops.borrow(), vec![21]);
    assert_eq!(state.desired_count(), 2);

    assert_eq!(state.remove_client(ClientId(1)), 2);
    assert_eq!(state.remove_client(ClientId(1)), 0);
    assert_eq!(*drops.borrow(), vec![21, 11, 12]);
    assert!(state.is_empty());
}

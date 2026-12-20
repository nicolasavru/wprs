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

//! Kani bounded model-checking proofs for `SyncTreeTracker` termination,
//! dirty-descendant drain/restore invariants, and deferred-ancestor readiness
//! over arbitrary small acyclic subsurface graphs.

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::SyncTreeTracker;

fn check_nearest_and_deferred_4_node<const P2: usize, const P3: usize>() {
    let parents: [Option<usize>; 4] = [None, Some(0), Some(P2), Some(P3)];
    let is_sync: [bool; 4] = [false, kani::any(), kani::any(), kani::any()];
    let is_deferred: [bool; 4] = [false, kani::any(), kani::any(), kani::any()];

    // Concrete per-topology children lists let CBMC constant-propagate node
    // indices across recursive frames and avoid dead-branch recursion blowup.
    let children = |&node: &usize| -> Vec<usize> {
        match (node, P2, P3) {
            (0, 0, 0) => vec![1, 2, 3],
            (0, 0, _) => vec![1, 2],
            (0, _, 0) => vec![1, 3],
            (0, _, _) => vec![1],
            (1, 1, 1) => vec![2, 3],
            (1, 1, _) => vec![2],
            (1, _, 1) => vec![3],
            (2, _, 2) => vec![3],
            _ => Vec::new(),
        }
    };
    let parent_of = |&node: &usize| parents[node];
    let sync_fn = |&node: &usize| is_sync[node];
    let id_fn = |&node: &usize| WlSurfaceId(node as u64 + 1);
    let deferred_fn = |&node: &usize| is_deferred[node];

    // Every non-root node has a desynchronized strict ancestor (at worst root `0`),
    // and `nearest_desync_ancestor_in` terminates and returns one.
    let target: usize = kani::any();
    kani::assume((1..4).contains(&target));
    let nearest =
        SyncTreeTracker::nearest_desync_ancestor_in(parents[target], &parent_of, &sync_fn, &id_fn);
    let Some(anc_id) = nearest else {
        panic!("every node in a rooted desync tree has a desync ancestor");
    };
    let anc_idx = (anc_id.0 - 1) as usize;
    assert!(anc_idx < target && !is_sync[anc_idx]);

    // Check `has_deferred_sync_descendant_in` against exact path-from-root spec.
    let s1_path = is_sync[1];
    let s2_path = is_sync[2] && (P2 == 0 || s1_path);
    let s3_path = is_sync[3] && (P3 == 0 || (P3 == 1 && s1_path) || (P3 == 2 && s2_path));
    let expected_has_deferred =
        (is_deferred[1] && s1_path) || (is_deferred[2] && s2_path) || (is_deferred[3] && s3_path);
    assert_eq!(
        SyncTreeTracker::has_deferred_sync_descendant_in(&0, &children, &sync_fn, &deferred_fn),
        expected_has_deferred
    );
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_sync_tree_nearest_ancestor_and_deferred_descendant() {
    // Exhaustively covers all 6 rooted trees on 4 nodes `{0, 1, 2, 3}` with
    // root `0` desynchronized (`p1 = 0`, `p2 in {0, 1}`, `p3 in {0, 1, 2}`).
    let topology: u8 = kani::any();
    kani::assume(topology < 6);
    match topology {
        0 => check_nearest_and_deferred_4_node::<0, 0>(),
        1 => check_nearest_and_deferred_4_node::<0, 1>(),
        2 => check_nearest_and_deferred_4_node::<0, 2>(),
        3 => check_nearest_and_deferred_4_node::<1, 0>(),
        4 => check_nearest_and_deferred_4_node::<1, 1>(),
        _ => check_nearest_and_deferred_4_node::<1, 2>(),
    }
}

fn check_drain_restore_3_node<const P2: usize>() {
    let is_sync: [bool; 3] = [false, kani::any(), kani::any()];
    let initial_dirty: [bool; 3] = [false, kani::any(), kani::any()];

    let children = |&node: &usize| -> Vec<usize> {
        match (node, P2) {
            (0, 0) => vec![1, 2],
            (0, _) => vec![1],
            (1, 1) => vec![2],
            _ => Vec::new(),
        }
    };
    let sync_fn = |&node: &usize| is_sync[node];
    let id_fn = |&node: &usize| WlSurfaceId(node as u64 + 1);

    let mut tracker = SyncTreeTracker::default();
    if initial_dirty[1] {
        tracker.mark_dirty_sync(id_fn(&1));
    }
    if initial_dirty[2] {
        tracker.mark_dirty_sync(id_fn(&2));
    }

    // Drain + restore must be an exact inverse on all dirty marks, and every
    // effectively-synchronized descendant is cleared during drain.
    let drained = tracker.drain_dirty_descendants_in(&0, &children, &sync_fn, &id_fn);
    assert!(!tracker.is_dirty_sync(id_fn(&1)));
    let node2_drained = P2 == 0 || is_sync[1] || initial_dirty[1];
    if node2_drained {
        assert!(!tracker.is_dirty_sync(id_fn(&2)));
    } else {
        assert_eq!(tracker.is_dirty_sync(id_fn(&2)), initial_dirty[2]);
    }

    tracker.restore_dirty(drained);
    assert_eq!(tracker.is_dirty_sync(id_fn(&1)), initial_dirty[1]);
    assert_eq!(tracker.is_dirty_sync(id_fn(&2)), initial_dirty[2]);
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_sync_tree_drain_and_restore_siblings() {
    check_drain_restore_3_node::<0>();
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_sync_tree_drain_and_restore_nested() {
    check_drain_restore_3_node::<1>();
}

fn check_try_drain_ready_ancestor_3_node<const P2: usize>() {
    let is_sync: [bool; 3] = [false, kani::any(), kani::any()];
    let initial_dirty: [bool; 3] = [false, kani::any(), kani::any()];
    let is_deferred: [bool; 3] = [false, kani::any(), kani::any()];

    let children = |&node: &usize| -> Vec<usize> {
        match (node, P2) {
            (0, 0) => vec![1, 2],
            (0, _) => vec![1],
            (1, 1) => vec![2],
            _ => Vec::new(),
        }
    };
    let sync_fn = |&node: &usize| is_sync[node];
    let id_fn = |&node: &usize| WlSurfaceId(node as u64 + 1);
    let deferred_fn = |&node: &usize| is_deferred[node];

    let mut tracker = SyncTreeTracker::default();
    if initial_dirty[1] {
        tracker.mark_dirty_sync(id_fn(&1));
    }
    if initial_dirty[2] {
        tracker.mark_dirty_sync(id_fn(&2));
    }

    // `try_drain_ready_ancestor_in` never drains while an effectively-sync
    // descendant is deferred, and clears deferred-ancestor mark once ready.
    let expected_has_deferred =
        (is_deferred[1] && is_sync[1]) || (is_deferred[2] && is_sync[2] && (P2 == 0 || is_sync[1]));
    let root_id = id_fn(&0);
    tracker.mark_deferred_ancestor(root_id);
    let any_deferred = is_deferred[1] || is_deferred[2];
    let ready_drain = tracker.try_drain_ready_ancestor_in(
        &0,
        root_id,
        any_deferred,
        &children,
        &sync_fn,
        &id_fn,
        &deferred_fn,
    );
    if expected_has_deferred {
        assert!(ready_drain.is_none());
        assert!(tracker.is_deferred_ancestor(root_id));
        assert_eq!(tracker.is_dirty_sync(id_fn(&1)), initial_dirty[1]);
        assert_eq!(tracker.is_dirty_sync(id_fn(&2)), initial_dirty[2]);
    } else {
        assert!(!tracker.is_deferred_ancestor(root_id));
        let expected_any_drained =
            initial_dirty[1] || (initial_dirty[2] && (P2 == 0 || is_sync[1]));
        assert_eq!(ready_drain.is_some(), expected_any_drained);
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_sync_tree_try_drain_ready_ancestor_siblings() {
    check_try_drain_ready_ancestor_3_node::<0>();
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_sync_tree_try_drain_ready_ancestor_nested() {
    check_try_drain_ready_ancestor_3_node::<1>();
}

fn check_record_commit_outcome(
    mut tracker: SyncTreeTracker,
    sid: WlSurfaceId,
    was_dirty: bool,
    was_deferred: bool,
) {
    let sync: bool = kani::any();
    let sent: bool = kani::any();
    let has_deferred_descendant: bool = kani::any();
    tracker.record_commit_outcome(sid, sync, sent, has_deferred_descendant);

    if sync {
        assert_eq!(tracker.is_dirty_sync(sid), was_dirty || sent);
        assert_eq!(tracker.is_deferred_ancestor(sid), was_deferred);
    } else {
        assert!(!tracker.is_dirty_sync(sid));
        assert_eq!(tracker.is_deferred_ancestor(sid), has_deferred_descendant);
    }

    tracker.remove_surface(sid);
    assert!(!tracker.is_dirty_sync(sid));
    assert!(!tracker.is_deferred_ancestor(sid));
    std::mem::forget(tracker);
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_sync_tree_record_commit_outcome() {
    let sid = WlSurfaceId(kani::any());
    let init_dirty: bool = kani::any();
    let init_deferred: bool = kani::any();
    match (init_dirty, init_deferred) {
        (false, false) => {
            check_record_commit_outcome(SyncTreeTracker::default(), sid, false, false);
        },
        (true, false) => {
            let mut tracker = SyncTreeTracker::default();
            tracker.mark_dirty_sync(sid);
            check_record_commit_outcome(tracker, sid, true, false);
        },
        (false, true) => {
            let mut tracker = SyncTreeTracker::default();
            tracker.mark_deferred_ancestor(sid);
            check_record_commit_outcome(tracker, sid, false, true);
        },
        (true, true) => {
            let mut tracker = SyncTreeTracker::default();
            tracker.mark_dirty_sync(sid);
            tracker.mark_deferred_ancestor(sid);
            check_record_commit_outcome(tracker, sid, true, true);
        },
    }
}

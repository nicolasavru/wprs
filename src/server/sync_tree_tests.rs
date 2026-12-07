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

use std::collections::HashMap;
use std::collections::HashSet;

use super::*;

#[test]
fn test_drain_dirty_descendants_and_restore_rollback() {
    // Tree:
    //   0 (desync root)
    //   ├─ 1 (sync)
    //   │  └─ 2 (sync)
    //   └─ 3 (desync)
    //      └─ 4 (sync)
    let tree: HashMap<u64, Vec<u64>> = HashMap::from([(0, vec![1, 3]), (1, vec![2]), (3, vec![4])]);
    let sync_nodes: HashSet<u64> = HashSet::from([1, 2, 4]);

    let cases: &[(&str, &[u64], &[u64], &[u64])] = &[
        // (label, initial dirty, expected taken, expected remaining)
        ("empty dirty set", &[], &[], &[]),
        ("dirty sync child", &[1], &[1], &[]),
        (
            "clean sync child with dirty sync grandchild",
            &[2],
            &[2],
            &[],
        ),
        ("dirty child flipped desync", &[3, 4], &[3, 4], &[]),
        ("clean desync child with dirty grandchild", &[4], &[], &[4]),
    ];

    for &(label, initial, expected_taken, expected_remaining) in cases {
        let mut tracker = SyncTreeTracker::default();
        for &id in initial {
            tracker.mark_dirty_sync(WlSurfaceId(id));
        }

        let drained = tracker.drain_dirty_descendants_in(
            &0,
            &|n| tree.get(n).cloned().unwrap_or_default(),
            &|n| sync_nodes.contains(n),
            &|n| WlSurfaceId(*n),
        );
        let mut taken = drained.into_vec();
        taken.sort_unstable_by_key(|id| id.0);
        let expected_taken: Vec<WlSurfaceId> =
            expected_taken.iter().copied().map(WlSurfaceId).collect();
        let expected_remaining: HashSet<WlSurfaceId> = expected_remaining
            .iter()
            .copied()
            .map(WlSurfaceId)
            .collect();
        assert_eq!(taken, expected_taken, "{label}: taken");
        for id in 0..=4 {
            let sid = WlSurfaceId(id);
            assert_eq!(
                tracker.is_dirty_sync(sid),
                expected_remaining.contains(&sid),
                "{label}: remaining dirty for {sid:?}"
            );
        }

        // Restoring the drained set puts back every drained mark without
        // disturbing untouched marks.
        tracker.restore_dirty(DrainedDirtySync(taken));
        let expected_initial: HashSet<WlSurfaceId> =
            initial.iter().copied().map(WlSurfaceId).collect();
        for id in 0..=4 {
            let sid = WlSurfaceId(id);
            assert_eq!(
                tracker.is_dirty_sync(sid),
                expected_initial.contains(&sid),
                "{label}: restored dirty for {sid:?}"
            );
        }
    }
}

#[test]
fn test_record_commit_outcome_and_remove_surface() {
    let mut tracker = SyncTreeTracker::default();
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);

    // Sync commit only marks dirty when `sent == true`.
    tracker.record_commit_outcome(s1, true, false, false);
    assert!(!tracker.is_dirty_sync(s1));
    tracker.record_commit_outcome(s1, true, true, false);
    assert!(tracker.is_dirty_sync(s1));

    // Flipping to desync clears `dirty_sync` and updates `deferred_ancestors`
    // according to `has_deferred_descendant`.
    tracker.record_commit_outcome(s1, false, true, true);
    assert!(!tracker.is_dirty_sync(s1));
    assert!(tracker.is_deferred_ancestor(s1));

    tracker.record_commit_outcome(s1, false, false, false);
    assert!(!tracker.is_deferred_ancestor(s1));

    // `remove_surface` prunes both sets for `s1` without affecting `s2`.
    tracker.mark_dirty_sync(s1);
    tracker.mark_deferred_ancestor(s1);
    tracker.mark_dirty_sync(s2);
    tracker.mark_deferred_ancestor(s2);

    tracker.remove_surface(s1);
    assert!(!tracker.is_dirty_sync(s1));
    assert!(!tracker.is_deferred_ancestor(s1));
    assert!(tracker.is_dirty_sync(s2));
    assert!(tracker.is_deferred_ancestor(s2));
    assert_eq!(tracker.deferred_ancestor_candidates(), vec![s2]);
}

#[test]
fn test_deferred_ancestors_ready_drain_and_sync_refresh() {
    // Tree:
    //   10 (desync root)
    //   ├─ 11 (sync)
    //   │  └─ 12 (sync)
    //   └─ 13 (desync)
    //      └─ 14 (sync)
    let children: HashMap<u64, Vec<u64>> =
        HashMap::from([(10, vec![11, 13]), (11, vec![12]), (13, vec![14])]);
    let parents: HashMap<u64, u64> = HashMap::from([(11, 10), (12, 11), (13, 10), (14, 13)]);
    let sync_nodes: HashSet<u64> = HashSet::from([11, 12, 14]);
    let mut deferred: HashSet<u64> = HashSet::from([12, 14]);

    let mut tracker = SyncTreeTracker::default();
    assert!(tracker.deferred_ancestor_candidates().is_empty());

    // Nearest desync ancestor walks through nested sync chains and stops at
    // the first desync surface.
    assert!(tracker.mark_sync_refresh_in(
        WlSurfaceId(12),
        Some(11),
        &|n| parents.get(n).copied(),
        &|n| sync_nodes.contains(n),
        &|n| WlSurfaceId(*n),
    ));
    assert!(tracker.is_dirty_sync(WlSurfaceId(12)));
    assert!(tracker.is_deferred_ancestor(WlSurfaceId(10)));

    assert!(tracker.mark_sync_refresh_in(
        WlSurfaceId(14),
        Some(13),
        &|n| parents.get(n).copied(),
        &|n| sync_nodes.contains(n),
        &|n| WlSurfaceId(*n),
    ));
    assert!(tracker.is_dirty_sync(WlSurfaceId(14)));
    assert!(tracker.is_deferred_ancestor(WlSurfaceId(13)));
    // Candidates are sorted deterministically by surface ID.
    assert_eq!(
        tracker.deferred_ancestor_candidates(),
        vec![WlSurfaceId(10), WlSurfaceId(13)]
    );

    // Sync refresh with no desync ancestor still marks dirty_sync but returns
    // `false` without adding a deferred ancestor.
    assert!(!tracker.mark_sync_refresh_in(
        WlSurfaceId(99),
        None::<u64>,
        &|n| parents.get(n).copied(),
        &|n| sync_nodes.contains(n),
        &|n| WlSurfaceId(*n),
    ));
    assert!(tracker.is_dirty_sync(WlSurfaceId(99)));
    assert_eq!(
        tracker.deferred_ancestor_candidates(),
        vec![WlSurfaceId(10), WlSurfaceId(13)]
    );

    // Root `10` is still blocked because sync grandchild `12` is deferred.
    assert!(
        tracker
            .try_drain_ready_ancestor_in(
                &10,
                WlSurfaceId(10),
                !deferred.is_empty(),
                &|n| children.get(n).cloned().unwrap_or_default(),
                &|n| sync_nodes.contains(n),
                &|n| WlSurfaceId(*n),
                &|n| deferred.contains(n),
            )
            .is_none()
    );
    assert!(tracker.is_deferred_ancestor(WlSurfaceId(10)));
    assert!(tracker.is_dirty_sync(WlSurfaceId(12)));

    // Unblocking `12` lets `10` drain `12`, even while `14` (under desync `13`)
    // is still deferred.
    deferred.remove(&12);
    let drained_10 = tracker
        .try_drain_ready_ancestor_in(
            &10,
            WlSurfaceId(10),
            !deferred.is_empty(),
            &|n| children.get(n).cloned().unwrap_or_default(),
            &|n| sync_nodes.contains(n),
            &|n| WlSurfaceId(*n),
            &|n| deferred.contains(n),
        )
        .expect("root 10 must drain once its sync descendants flush");
    assert_eq!(drained_10.into_vec(), vec![WlSurfaceId(12)]);
    assert!(!tracker.is_deferred_ancestor(WlSurfaceId(10)));
    assert!(!tracker.is_dirty_sync(WlSurfaceId(12)));
    assert!(tracker.is_deferred_ancestor(WlSurfaceId(13)));
    assert!(tracker.is_dirty_sync(WlSurfaceId(14)));

    // Unblocking `14` when `14` is no longer dirty clears `13` and returns
    // `None` (no redundant parent flush).
    deferred.remove(&14);
    tracker.clear_dirty_sync(WlSurfaceId(14));
    assert!(
        tracker
            .try_drain_ready_ancestor_in(
                &13,
                WlSurfaceId(13),
                !deferred.is_empty(),
                &|n| children.get(n).cloned().unwrap_or_default(),
                &|n| sync_nodes.contains(n),
                &|n| WlSurfaceId(*n),
                &|n| deferred.contains(n),
            )
            .is_none()
    );
    assert!(!tracker.is_deferred_ancestor(WlSurfaceId(13)));
    assert!(tracker.deferred_ancestor_candidates().is_empty());
}

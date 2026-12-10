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
    tracker.record_commit_outcome(s1, true, false);
    assert!(!tracker.is_dirty_sync(s1));
    tracker.record_commit_outcome(s1, true, true);
    assert!(tracker.is_dirty_sync(s1));

    // Flipping to desync clears `dirty_sync`.
    tracker.record_commit_outcome(s1, false, true);
    assert!(!tracker.is_dirty_sync(s1));

    // `remove_surface` prunes `s1` without affecting `s2`.
    tracker.mark_dirty_sync(s1);
    tracker.mark_dirty_sync(s2);

    tracker.remove_surface(s1);
    assert!(!tracker.is_dirty_sync(s1));
    assert!(tracker.is_dirty_sync(s2));
}

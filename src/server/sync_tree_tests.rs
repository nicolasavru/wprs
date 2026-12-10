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

use std::cell::Cell;
use std::collections::HashMap;
use std::collections::HashSet;

use super::*;

#[test]
fn test_has_and_clear_dirty_descendants() {
    // Tree:
    //   0 (desync root)
    //   ├─ 1 (sync)
    //   │  └─ 2 (sync)
    //   └─ 3 (desync)
    //      └─ 4 (sync)
    let tree: HashMap<u64, Vec<u64>> = HashMap::from([(0, vec![1, 3]), (1, vec![2]), (3, vec![4])]);
    let sync_nodes: HashSet<u64> = HashSet::from([1, 2, 4]);

    let cases: &[(&str, &[u64], bool, &[u64])] = &[
        // (label, initial dirty, expected has_dirty, expected remaining after clear)
        ("empty dirty set", &[], false, &[]),
        ("dirty sync child", &[1], true, &[]),
        (
            "clean sync child with dirty sync grandchild",
            &[2],
            true,
            &[],
        ),
        ("dirty child flipped desync", &[3, 4], true, &[]),
        ("dirty child flipped desync alone", &[3], true, &[]),
        (
            "clean desync child with dirty grandchild",
            &[4],
            false,
            &[4],
        ),
        (
            "mixed dirty sync and desync subtrees",
            &[1, 2, 4],
            true,
            &[4],
        ),
    ];

    for &(label, initial, expected_has_dirty, expected_remaining) in cases {
        let mut tracker = SyncTreeTracker::default();
        for &id in initial {
            tracker.mark_dirty_sync(WlSurfaceId(id));
        }

        let has_dirty = tracker.has_dirty_descendants_in(
            &0,
            &|n| tree.get(n).cloned().unwrap_or_default(),
            &|n| sync_nodes.contains(n),
            &|n| WlSurfaceId(*n),
        );
        assert_eq!(has_dirty, expected_has_dirty, "{label}: has_dirty");

        // Querying is read-only: marks remain intact if the parent commit
        // errors or does not send and never calls `clear_dirty_descendants`.
        let expected_initial: HashSet<WlSurfaceId> =
            initial.iter().copied().map(WlSurfaceId).collect();
        for id in 0..=4 {
            let sid = WlSurfaceId(id);
            assert_eq!(
                tracker.is_dirty_sync(sid),
                expected_initial.contains(&sid),
                "{label}: preserved dirty mark before clear for {sid:?}"
            );
        }

        tracker.clear_dirty_descendants_in(
            &0,
            &|n| tree.get(n).cloned().unwrap_or_default(),
            &|n| sync_nodes.contains(n),
            &|n| WlSurfaceId(*n),
        );
        let expected_remaining: HashSet<WlSurfaceId> = expected_remaining
            .iter()
            .copied()
            .map(WlSurfaceId)
            .collect();
        for id in 0..=4 {
            let sid = WlSurfaceId(id);
            assert_eq!(
                tracker.is_dirty_sync(sid),
                expected_remaining.contains(&sid),
                "{label}: remaining dirty after clear for {sid:?}"
            );
        }
        assert!(
            !tracker.has_dirty_descendants_in(
                &0,
                &|n| tree.get(n).cloned().unwrap_or_default(),
                &|n| sync_nodes.contains(n),
                &|n| WlSurfaceId(*n),
            ),
            "{label}: has_dirty after clear must be false"
        );
    }
}

#[test]
fn test_empty_fast_path_and_query_short_circuit() {
    let mut tracker = SyncTreeTracker::default();
    let child_calls = Cell::new(0usize);

    assert!(!tracker.has_dirty_descendants_in(
        &0u64,
        &|_| {
            child_calls.set(child_calls.get() + 1);
            vec![1]
        },
        &|_| true,
        &|n| WlSurfaceId(*n),
    ));
    tracker.clear_dirty_descendants_in(
        &0u64,
        &|_| {
            child_calls.set(child_calls.get() + 1);
            vec![1]
        },
        &|_| true,
        &|n| WlSurfaceId(*n),
    );
    assert_eq!(
        child_calls.get(),
        0,
        "empty dirty set must skip tree traversal"
    );

    // When the first child is already dirty, `has_dirty_descendants_in`
    // short-circuits without inspecting its subtree or later siblings.
    tracker.mark_dirty_sync(WlSurfaceId(1));
    let visited = Cell::new(0usize);
    assert!(tracker.has_dirty_descendants_in(
        &0u64,
        &|n| {
            visited.set(visited.get() + 1);
            match *n {
                0 => vec![1, 2],
                _ => panic!("unexpected descent into node {n}"),
            }
        },
        &|_| true,
        &|n| WlSurfaceId(*n),
    ));
    assert_eq!(visited.get(), 1);
}

#[test]
fn test_record_commit_outcome_and_remove_surface() {
    let mut tracker = SyncTreeTracker::default();
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);

    // Sync commit only marks dirty when `sent == true` and preserves an
    // existing dirty mark when `sent == false`.
    tracker.record_commit_outcome(s1, true, false);
    assert!(!tracker.is_dirty_sync(s1));
    tracker.record_commit_outcome(s1, true, true);
    assert!(tracker.is_dirty_sync(s1));
    tracker.record_commit_outcome(s1, true, false);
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

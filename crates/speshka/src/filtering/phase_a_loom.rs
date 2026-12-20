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

use loom::sync::Arc;
use loom::sync::atomic::AtomicUsize;
use loom::sync::atomic::Ordering;
use loom::thread;

use super::WorkBucket;
use super::WorkStealIter;
use super::contiguous_slice;

fn verify_steal_exact_once(
    bucket_ranges: &[(usize, usize)],
    worker_indices: &[usize],
    total_items: usize,
) {
    let buckets = Arc::new(
        bucket_ranges
            .iter()
            .map(|&(start, end)| WorkBucket::new(start, end))
            .collect::<Vec<_>>(),
    );
    let claims = Arc::new(
        (0..total_items)
            .map(|_| AtomicUsize::new(0))
            .collect::<Vec<_>>(),
    );

    let mut handles = Vec::with_capacity(worker_indices.len().saturating_sub(1));
    for &worker_idx in &worker_indices[1..] {
        let buckets = Arc::clone(&buckets);
        let claims = Arc::clone(&claims);
        handles.push(thread::spawn(move || {
            let mut iter = WorkStealIter::new(&buckets, worker_idx);
            while let Some(idx) = iter.next_idx() {
                assert!(idx < total_items, "claimed out-of-range task index {idx}");
                claims[idx].fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    let mut main_iter = WorkStealIter::new(&buckets, worker_indices[0]);
    while let Some(idx) = main_iter.next_idx() {
        assert!(idx < total_items, "claimed out-of-range task index {idx}");
        claims[idx].fetch_add(1, Ordering::Relaxed);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    for (idx, count) in claims.iter().enumerate() {
        assert_eq!(
            count.load(Ordering::Acquire),
            1,
            "work item {idx} must be claimed exactly once"
        );
    }
}

#[test]
fn loom_work_steal_balanced_buckets_exact_once() {
    loom::model(|| {
        verify_steal_exact_once(&[(0, 2), (2, 4)], &[0, 1], 4);
    });
}

#[test]
fn loom_work_steal_unbalanced_and_empty_buckets_three_threads() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        verify_steal_exact_once(&[(0, 3), (3, 3), (3, 4)], &[0, 1, 2], 4);
    });
}

#[test]
fn loom_work_steal_single_bucket_three_threads() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        verify_steal_exact_once(&[(0, 3)], &[0, 1, 2], 3);
    });
}

#[test]
fn loom_work_steal_fewer_active_workers_than_buckets() {
    loom::model(|| {
        verify_steal_exact_once(&[(0, 1), (1, 1), (1, 3), (3, 4)], &[0, 2], 4);
    });
}

#[test]
fn loom_work_steal_contiguous_slice_partition_three_threads() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let ranges: Vec<(usize, usize)> = (0..3).map(|w| contiguous_slice(5, 3, w)).collect();
        verify_steal_exact_once(&ranges, &[0, 1, 2], 5);
    });
}

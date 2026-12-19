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

use super::*;

#[test]
fn generation_tracker_rejects_stale_and_double_releases() {
    let mut tracker = BufferGenerationTracker::new();
    assert_eq!(tracker.generation(), 1);

    let l1 = tracker.hold(10, "buf_a");
    let l2 = tracker.hold(10, "buf_b");
    assert_eq!(tracker.held_len(), 2);

    assert_eq!(tracker.release(l1), ReleaseDecision::Release("buf_a"));
    assert_eq!(tracker.release(l1), ReleaseDecision::NotHeld);

    // PipeWire invokes `on_remove_buffer` for buf_b, bumping generation.
    let removed = tracker.on_remove_buffer(|&b| b == "buf_b");
    assert_eq!(removed, vec!["buf_b"]);
    assert_eq!(tracker.generation(), 2);
    assert_eq!(tracker.held_len(), 0);

    // Deferred release from generation 1 must be rejected as stale.
    assert_eq!(tracker.release(l2), ReleaseDecision::StaleGeneration);

    let l3 = tracker.hold(10, "buf_c");
    assert_eq!(l3.generation, 2);
    let drained = tracker.clear();
    assert_eq!(drained, vec!["buf_c"]);
    assert_eq!(tracker.generation(), 3);
    assert_eq!(tracker.release(l3), ReleaseDecision::StaleGeneration);
}

#[test]
fn timeline_release_planner_clears_unscheduled_release_only_when_scheduled_or_signaled() {
    let other_bit = 1u32 << 4;
    let initial = SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE | other_bit;

    let unused = plan_timeline_release(initial, ReleaseDisposition::Unused);
    assert_eq!(unused.updated_flags, initial);
    assert!(!unused.signal_release_point);

    let ext = plan_timeline_release(initial, ReleaseDisposition::ScheduledExternally);
    assert_eq!(ext.updated_flags, other_bit);
    assert!(!ext.signal_release_point);

    let now = plan_timeline_release(initial, ReleaseDisposition::SignalNow);
    assert_eq!(now.updated_flags, other_bit);
    assert!(now.signal_release_point);
}

#[test]
fn split_timeline_point_preserves_high_and_low_words() {
    assert_eq!(
        split_timeline_point(0x1234_5678_9abc_def0),
        (0x1234_5678, 0x9abc_def0)
    );
    assert_eq!(split_timeline_point(0), (0, 0));
    assert_eq!(split_timeline_point(u64::MAX), (u32::MAX, u32::MAX));
}

#[test]
fn merge_sync_file_slice_empty_returns_none() {
    assert!(
        merge_sync_file_slice(Vec::new())
            .expect("empty ok")
            .is_none()
    );
}

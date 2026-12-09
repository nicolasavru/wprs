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
fn test_touch_v6_version_gating() {
    for v in 1..=5 {
        assert!(!supports_touch_shape(v));
        assert!(!supports_touch_orientation(v));
    }
    for v in [6, 7, 9] {
        assert!(supports_touch_shape(v));
        assert!(supports_touch_orientation(v));
    }
}

#[test]
fn test_server_touch_tracker_multiclient_slots_frames_cancel_and_teardown() {
    let mut tracker = ServerTouchTracker::<u32, u64, u32>::default();
    assert!(tracker.is_empty());

    // Two slots on Client 1 (surfaces 10 and 11) and one on Client 2 (surface 20).
    assert!(tracker.record_down(0, 1, WlSurfaceId(10), 100, 1001, (12.0, 34.0)));
    assert!(!tracker.record_down(0, 2, WlSurfaceId(20), 200, 1002, (0.0, 0.0)));
    assert!(tracker.record_down(1, 1, WlSurfaceId(11), 101, 1003, (50.0, 60.0)));
    assert!(tracker.record_down(2, 2, WlSurfaceId(20), 200, 1004, (5.0, 6.0)));
    assert_eq!(tracker.active_slot_count(), 3);

    // Frame dirty marking deduplicates per touch handle and preserves order.
    tracker.mark_touch_dirty(1, 70);
    tracker.mark_touch_dirty(1, 70);
    tracker.mark_touch_dirty(2, 80);
    assert_eq!(tracker.take_pending_frame_touches(), vec![70, 80]);
    assert_eq!(tracker.take_pending_frame_touches(), Vec::<u32>::new());

    // Motion updates coordinates and grab_location_for_serial matches exact
    // serial + surface.
    let moved = tracker.record_motion(0, (15.5, 36.5)).unwrap();
    assert_eq!(moved.location, (15.5, 36.5));
    assert_eq!(
        tracker.grab_location_for_serial(1001, |&s| s == 100),
        Some((15.5, 36.5))
    );
    assert_eq!(tracker.grab_location_for_serial(1001, |&s| s == 101), None);
    assert_eq!(tracker.grab_location_for_serial(9999, |&s| s == 100), None);

    // Surface destruction removes only slots on that surface, sorted by ID.
    let removed = tracker.remove_surface_slots(WlSurfaceId(10));
    assert_eq!(removed.len(), 1);
    assert_eq!(removed[0].0, 0);
    assert_eq!(removed[0].1.client, 1);
    assert_eq!(tracker.active_slot_count(), 2);

    // Up removes slot 1, leaving pending frame marker for Client 1.
    let up = tracker.take_up(1).unwrap();
    assert_eq!(up.surface_id, WlSurfaceId(11));
    tracker.mark_touch_dirty(1, 70);

    // Cancel clears both remaining active slot (Client 2) and unframed
    // pending-frame client (Client 1), deduplicated deterministically.
    assert_eq!(tracker.clear_all_for_cancel(), vec![2, 1]);
    assert!(tracker.is_empty());
    assert_eq!(tracker.clear_all_for_cancel(), Vec::<u32>::new());

    // clear_pending_frame_touch removes only the specified touch handle.
    tracker.mark_touch_dirty(1, 70);
    tracker.mark_touch_dirty(2, 80);
    tracker.clear_pending_frame_touch(&70);
    assert_eq!(tracker.take_pending_frame_touches(), vec![80]);
    assert!(tracker.is_empty());
}

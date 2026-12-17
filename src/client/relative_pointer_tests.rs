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
fn test_standalone_relative_motion_forwards_immediately_when_focused_and_drops_unfocused() {
    let mut state = RelativePointerFrameState::default();
    let target = (ClientId(1), WlSurfaceId(10));
    let ev1 = PointerRelativeMotionEvent::from_parts(1, 500, 3.5, -1.25, 4.0, -2.0);
    let ev2 = PointerRelativeMotionEvent::from_parts(1, 1_500, -2.0, 5.5, -2.5, 6.0);

    let t0 = Instant::now();
    // Unfocused: standalone relative motion is dropped.
    assert_eq!(
        state.on_relative_motion(ev1, None, None, false, t0),
        (None, None)
    );
    assert_eq!(state.pending_len(), 0);

    // Enter remote surface (frame closes).
    assert!(
        state
            .on_pointer_frame(Some(Some(target)), Some(10), None, false)
            .is_empty()
    );
    assert_eq!(state.entered_surface(), Some(target));

    // Leading-edge standalone `relative_motion` forwards immediately; a second
    // event within `1 ms` coalesces into the pending batch with a deadline and
    // flushes once `1 ms` elapses.
    assert_eq!(
        state.on_relative_motion(ev1, Some(10), None, false, t0),
        (Some(ev1), None)
    );
    assert_eq!(
        state.on_relative_motion(ev2, Some(10), None, false, t0 + Duration::from_micros(250),),
        (None, Some(t0 + RELATIVE_MOTION_BATCH_INTERVAL))
    );
    let ev3 = PointerRelativeMotionEvent::from_parts(1, 2_000, 1.0, 0.5, 0.5, 1.0);
    assert_eq!(
        state.on_relative_motion(ev3, Some(10), None, false, t0 + Duration::from_micros(500),),
        (None, Some(t0 + RELATIVE_MOTION_BATCH_INTERVAL))
    );
    assert_eq!(
        state.flush_pending_batch_if_due(t0 + Duration::from_micros(999)),
        None
    );
    assert_eq!(
        state.flush_pending_batch_if_due(t0 + RELATIVE_MOTION_BATCH_INTERVAL),
        ev2.try_merge(ev3)
    );
    assert_eq!(state.pending_batch_deadline(), None);
    assert_eq!(state.pending_len(), 0);

    // Leave clears focus -> subsequent standalone relative motion is dropped.
    assert!(
        state
            .on_pointer_frame(Some(None), Some(10), None, false)
            .is_empty()
    );
    assert_eq!(state.entered_surface(), None);
    assert_eq!(
        state.on_relative_motion(ev1, Some(10), None, false, t0 + Duration::from_millis(5)),
        (None, None)
    );
}

#[test]
fn test_same_frame_enter_and_button_barriers_buffer_until_pointer_frame() {
    let mut state = RelativePointerFrameState::default();
    let s1 = (ClientId(1), WlSurfaceId(10));
    let s2 = (ClientId(1), WlSurfaceId(20));
    let ev1 = PointerRelativeMotionEvent::from_parts(2, 100, 1.5, 2.5, 2.0, 3.0);
    let ev2 = PointerRelativeMotionEvent::from_parts(2, 200, -0.5, 1.0, -1.0, 1.5);
    let ev3 = PointerRelativeMotionEvent::from_parts(2, 300, 4.0, -4.0, 5.0, -5.0);

    let t0 = Instant::now();
    // 1. Same-frame `wl_pointer.enter(s1, serial=10)` + `relative_motion` + `wl_pointer.frame`:
    //    `latest_enter_serial` jumped to `Some(10)` before `pointer_frame` ran.
    assert_eq!(
        state.on_relative_motion(ev1, Some(10), None, false, t0),
        (None, None)
    );
    assert_eq!(state.pending_len(), 1);
    assert_eq!(
        state.on_pointer_frame(Some(Some(s1)), Some(10), None, false),
        vec![ev1]
    );
    assert_eq!(state.pending_len(), 0);

    // 2. Same-frame `wl_pointer.button(serial=11)` + `relative_motion` + `wl_pointer.frame`:
    assert_eq!(
        state.on_relative_motion(ev2, Some(10), Some(11), false, t0),
        (None, None)
    );
    assert_eq!(state.pending_len(), 1);
    assert_eq!(
        state.on_pointer_frame(None, Some(10), Some(11), false),
        vec![ev2]
    );

    // 3. Same-frame `Leave(s1)` + `Enter(s2, serial=12)` + `relative_motion` + `wl_pointer.frame`:
    assert_eq!(
        state.on_relative_motion(ev3, Some(12), Some(11), false, t0),
        (None, None)
    );
    assert_eq!(
        state.on_pointer_frame(Some(Some(s2)), Some(12), Some(11), false),
        vec![ev3]
    );
    assert_eq!(state.entered_surface(), Some(s2));

    // 4. Same-frame `Enter(non_remote, serial=13)` + `relative_motion` + `wl_pointer.frame`
    //    discards buffered deltas instead of forwarding to stale focus.
    assert_eq!(
        state.on_relative_motion(ev1, Some(13), Some(11), false, t0),
        (None, None)
    );
    assert_eq!(state.pending_len(), 1);
    assert!(
        state
            .on_pointer_frame(Some(None), Some(13), Some(11), false)
            .is_empty()
    );
    assert_eq!(state.entered_surface(), None);
    assert_eq!(state.pending_len(), 0);
}

#[test]
fn test_non_finite_suppression_teardown_and_pending_cap() {
    let mut state = RelativePointerFrameState::default();
    let s1 = (ClientId(1), WlSurfaceId(10));
    let s2 = (ClientId(2), WlSurfaceId(20));

    assert!(
        state
            .on_pointer_frame(Some(Some(s1)), Some(1), None, false)
            .is_empty()
    );

    let t0 = Instant::now();
    // 1. Non-finite floats are rejected in both immediate and buffered paths.
    let bad = PointerRelativeMotionEvent::from_parts(0, 1, f64::NAN, 0.0, 0.0, 0.0);
    assert_eq!(
        state.on_relative_motion(bad, Some(1), None, false, t0),
        (None, None)
    );
    assert_eq!(
        state.on_relative_motion(bad, Some(2), None, false, t0),
        (None, None)
    );
    assert_eq!(state.pending_len(), 0);

    // 2. Suppression clears pending buffered events and drops immediate events.
    let ev = PointerRelativeMotionEvent::from_parts(0, 10, 2.0, -3.0, 2.5, -3.5);
    assert_eq!(
        state.on_relative_motion(ev, Some(2), None, false, t0),
        (None, None)
    );
    assert_eq!(state.pending_len(), 1);
    assert_eq!(
        state.on_relative_motion(ev, Some(2), None, true, t0),
        (None, None)
    );
    assert_eq!(state.pending_len(), 0);

    // Suppressed `pointer_frame` still syncs serials while discarding buffered events.
    assert_eq!(
        state.on_relative_motion(ev, Some(2), None, false, t0),
        (None, None)
    );
    assert!(
        state
            .on_pointer_frame(Some(Some(s1)), Some(2), None, true)
            .is_empty()
    );
    assert_eq!(state.pending_len(), 0);
    // Once unsuppressed, synced serials let standalone events forward immediately.
    assert_eq!(
        state.on_relative_motion(ev, Some(2), None, false, t0),
        (Some(ev), None)
    );

    // 3. Surface and client teardown clear matching focus and pending events
    //    without disturbing unrelated clients/surfaces.
    assert_eq!(
        state.on_relative_motion(ev, Some(3), None, false, t0),
        (None, None)
    );
    state.clear_for_surface(s2.0, s2.1);
    assert_eq!(state.entered_surface(), Some(s1));
    assert_eq!(state.pending_len(), 1);
    state.clear_for_surface(s1.0, s1.1);
    assert_eq!(state.entered_surface(), None);
    assert_eq!(state.pending_len(), 0);

    assert!(
        state
            .on_pointer_frame(Some(Some(s2)), Some(3), None, false)
            .is_empty()
    );
    assert_eq!(
        state.on_relative_motion(ev, Some(4), None, false, t0),
        (None, None)
    );
    state.clear_for_client(s1.0);
    assert_eq!(state.entered_surface(), Some(s2));
    assert_eq!(state.pending_len(), 1);
    state.clear_for_client(s2.0);
    assert_eq!(state.entered_surface(), None);
    assert_eq!(state.pending_len(), 0);

    // 4. Pending frame buffer never grows past `MAX_PENDING_RELATIVE_MOTION`
    //    and merges overflow events into the tail slot.
    assert!(
        state
            .on_pointer_frame(Some(Some(s1)), Some(4), None, false)
            .is_empty()
    );
    for i in 0..(MAX_PENDING_RELATIVE_MOTION + 5) {
        let step = PointerRelativeMotionEvent::from_parts(0, i as u32, 1.0, -0.5, 2.0, -1.0);
        assert_eq!(
            state.on_relative_motion(step, Some(5), None, false, t0),
            (None, None)
        );
    }
    assert_eq!(state.pending_len(), MAX_PENDING_RELATIVE_MOTION);
    let flushed = state.on_pointer_frame(Some(Some(s1)), Some(5), None, false);
    assert_eq!(flushed.len(), MAX_PENDING_RELATIVE_MOTION);
    let total_dx: f64 = flushed.iter().map(|e| e.dx).sum();
    let total_dy: f64 = flushed.iter().map(|e| e.dy).sum();
    assert_eq!(total_dx, (MAX_PENDING_RELATIVE_MOTION + 5) as f64);
    assert_eq!(total_dy, -0.5 * (MAX_PENDING_RELATIVE_MOTION + 5) as f64);
    assert_eq!(
        flushed.last().unwrap().utime,
        (MAX_PENDING_RELATIVE_MOTION + 4) as u64
    );
}

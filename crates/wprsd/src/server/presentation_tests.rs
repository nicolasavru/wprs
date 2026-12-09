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
use std::time::Duration;
use std::time::Instant;

use wprs_proto::serialization::wayland::WlSurfaceId;

use super::DEFAULT_REFRESH_NS;
use super::PresentationDelivery;
use super::PresentationPacer;
use super::SurfacePresentationSlot;
use super::monotonic_ms;
use super::monotonic_now_ns;
use super::refresh_ns_from_mhz;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum FeedbackOutcome {
    Presented(u32),
    Discarded(u32),
}

struct TrackedFeedback {
    id: u32,
    settled: bool,
    log: Rc<RefCell<Vec<FeedbackOutcome>>>,
}

impl TrackedFeedback {
    fn new(id: u32, log: &Rc<RefCell<Vec<FeedbackOutcome>>>) -> Self {
        Self {
            id,
            settled: false,
            log: Rc::clone(log),
        }
    }

    fn present(mut self) {
        self.settled = true;
        self.log
            .borrow_mut()
            .push(FeedbackOutcome::Presented(self.id));
    }
}

impl Drop for TrackedFeedback {
    fn drop(&mut self) {
        if !self.settled {
            self.log
                .borrow_mut()
                .push(FeedbackOutcome::Discarded(self.id));
        }
    }
}

#[test]
fn test_refresh_ns_from_mhz_conversions_and_guards() {
    assert_eq!(refresh_ns_from_mhz(Some(60_000)), DEFAULT_REFRESH_NS);
    assert_eq!(refresh_ns_from_mhz(Some(60_000)), 16_666_667);
    assert_eq!(refresh_ns_from_mhz(Some(120_000)), 8_333_333);
    assert_eq!(refresh_ns_from_mhz(Some(144_000)), 6_944_444);
    assert_eq!(refresh_ns_from_mhz(Some(59_940)), 16_683_350);
    assert_eq!(refresh_ns_from_mhz(Some(240_000)), 4_166_667);
    assert_eq!(refresh_ns_from_mhz(Some(0)), DEFAULT_REFRESH_NS);
    assert_eq!(refresh_ns_from_mhz(Some(-60_000)), DEFAULT_REFRESH_NS);
    assert_eq!(refresh_ns_from_mhz(None), DEFAULT_REFRESH_NS);
    assert_eq!(refresh_ns_from_mhz(Some(1)), u32::MAX);
    assert_eq!(refresh_ns_from_mhz(Some(i32::MAX)), 466);
}

#[test]
fn test_pacer_monotonicity_frame_callback_ordering_seq_and_flags() {
    let mut pacer = PresentationPacer::default();
    let s1 = WlSurfaceId(1);
    let outputs = [(10, Some(120_000))];

    // Frame callback at 1_000_500_000 ns (1000 ms).
    pacer.record_frame_callback(1_000_500_000);
    // Even if a sample were slightly earlier, `presented` clamps to >= frame callback.
    let d1 = pacer.present(s1, &[10], &outputs, 1_000_400_000);
    assert_eq!(
        d1,
        PresentationDelivery {
            output_id: Some(10),
            timestamp_ns: 1_000_500_000,
            refresh_ns: 8_333_333,
            seq: 1,
            flags: 0,
        }
    );
    assert!(d1.timestamp_ns >= u64::from(monotonic_ms(1_000_500_000)) * 1_000_000);

    // Non-decreasing even if the next sample is behind `last_presented_ns`.
    let d2 = pacer.present(s1, &[10], &outputs, 1_000_200_000);
    assert_eq!(d2.timestamp_ns, d1.timestamp_ns);
    assert_eq!(d2.seq, 2);
    assert_eq!(d2.flags, 0);

    // Normal advancing clock.
    let d3 = pacer.present(s1, &[10], &outputs, 1_008_833_333);
    assert_eq!(d3.timestamp_ns, 1_008_833_333);
    assert_eq!(d3.seq, 3);
    assert_eq!(d3.flags, 0);
}

#[test]
fn test_pacer_output_selection_stability_refresh_update_and_fallback() {
    let mut pacer = PresentationPacer::default();
    let s1 = WlSurfaceId(7);

    // No outputs connected -> fallback 60 Hz with `output_id == None`.
    let d0 = pacer.present(s1, &[], &[], 5_000_000);
    assert_eq!(d0.output_id, None);
    assert_eq!(d0.refresh_ns, DEFAULT_REFRESH_NS);
    assert_eq!(d0.seq, 1);

    // Surface on outputs 1 (60 Hz) and 2 (144 Hz): picks highest refresh (2).
    let both = [(1, Some(60_000)), (2, Some(144_000))];
    let d1 = pacer.present(s1, &[1, 2], &both, 20_000_000);
    assert_eq!(d1.output_id, Some(2));
    assert_eq!(d1.refresh_ns, 6_944_444);
    assert_eq!(d1.seq, 1);

    // Even if output 1 upgrades to 240 Hz, surface stays stably on output 2
    // while still intersecting output 2 (per presentation-time.xml).
    let upgraded = [(1, Some(240_000)), (2, Some(144_000))];
    let d2 = pacer.present(s1, &[1, 2], &upgraded, 30_000_000);
    assert_eq!(d2.output_id, Some(2));
    assert_eq!(d2.seq, 2);

    // Refresh rate update on output 2 takes effect immediately on the next
    // presentation while keeping `seq` monotonic on output 2.
    let updated_mode = [(1, Some(240_000)), (2, Some(60_000))];
    let d3 = pacer.present(s1, &[1, 2], &updated_mode, 45_000_000);
    assert_eq!(d3.output_id, Some(2));
    assert_eq!(d3.refresh_ns, 16_666_667);
    assert_eq!(d3.seq, 3);

    // Removing output 2 switches cleanly to output 1 without timestamps ever
    // going backwards.
    pacer.on_output_removed(2);
    let only_one = [(1, Some(240_000))];
    let d4 = pacer.present(s1, &[1], &only_one, 40_000_000);
    assert_eq!(d4.output_id, Some(1));
    assert_eq!(d4.refresh_ns, 4_166_667);
    assert_eq!(d4.timestamp_ns, 45_000_000);
    assert_eq!(d4.seq, 1);

    // Destroying the surface clears its cached output preference.
    pacer.on_surface_destroyed(s1);
    let tied = [(5, Some(60_000)), (3, Some(60_000))];
    let d5 = pacer.present(s1, &[], &tied, 60_000_000);
    assert_eq!(d5.output_id, Some(3));
}

#[test]
fn test_slot_supersede_discards_earlier_and_preserves_latest() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut slot = SurfacePresentationSlot::<TrackedFeedback>::default();
    let t0 = Instant::now();

    assert!(slot.is_empty());
    // Deferred commit 1 queued.
    assert!(
        slot.replace_deferred(Some(TrackedFeedback::new(1, &log)), t0)
            .is_none()
    );
    assert!(!slot.is_empty());

    // Bufferless commit without feedback does NOT discard commit 1's feedback.
    assert!(
        slot.update_deferred_bufferless(None, t0 + Duration::from_millis(1))
            .is_none()
    );
    assert!(log.borrow().is_empty());

    // Commit 2 supersedes commit 1 -> commit 1 discarded immediately on drop.
    drop(slot.replace_deferred(
        Some(TrackedFeedback::new(2, &log)),
        t0 + Duration::from_millis(2),
    ));
    assert_eq!(*log.borrow(), vec![FeedbackOutcome::Discarded(1)]);

    // Bufferless commit WITH feedback 3 supersedes commit 2.
    drop(slot.update_deferred_bufferless(
        Some(TrackedFeedback::new(3, &log)),
        t0 + Duration::from_millis(3),
    ));
    assert_eq!(
        *log.borrow(),
        vec![FeedbackOutcome::Discarded(1), FeedbackOutcome::Discarded(2)]
    );

    // Flush presents latest commit 3.
    let flushed = slot.take_deferred().expect("commit 3 must be pending");
    assert!(slot.is_empty());
    flushed.feedback.present();
    assert_eq!(
        *log.borrow(),
        vec![
            FeedbackOutcome::Discarded(1),
            FeedbackOutcome::Discarded(2),
            FeedbackOutcome::Presented(3),
        ]
    );

    // Deferred commit 4 superseded by a buffer commit carrying NO feedback ->
    // commit 4 must still be discarded!
    drop(slot.replace_deferred(
        Some(TrackedFeedback::new(4, &log)),
        t0 + Duration::from_millis(4),
    ));
    drop(slot.replace_deferred(None, t0 + Duration::from_millis(5)));
    assert!(slot.is_empty());
    assert_eq!(
        *log.borrow(),
        vec![
            FeedbackOutcome::Discarded(1),
            FeedbackOutcome::Discarded(2),
            FeedbackOutcome::Presented(3),
            FeedbackOutcome::Discarded(4),
        ]
    );
}

#[test]
fn test_slot_async_encode_attach_and_timer_orderings() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut slot = SurfacePresentationSlot::<TrackedFeedback>::default();

    // Ordering A: Phase-B encode finishes BEFORE the paced timer fires.
    slot.reserve_scheduled(1, None);
    assert!(
        slot.attach_to_scheduled(1, TrackedFeedback::new(10, &log))
            .is_ok()
    );
    let fired = slot
        .take_scheduled(1)
        .expect("token 1 must exist")
        .expect("feedback 10 must be attached");
    fired.present();
    assert!(slot.is_empty());

    // Ordering B: Paced timer fires BEFORE Phase-B encode finishes.
    slot.reserve_scheduled(2, None);
    assert_eq!(slot.take_scheduled(2).map(|f| f.is_some()), Some(false));
    let returned = slot
        .attach_to_scheduled(2, TrackedFeedback::new(20, &log))
        .expect_err("already-fired timer returns feedback for immediate presentation");
    returned.present();
    assert!(slot.is_empty());

    assert_eq!(
        *log.borrow(),
        vec![
            FeedbackOutcome::Presented(10),
            FeedbackOutcome::Presented(20)
        ]
    );
}

#[test]
fn test_slot_unmap_destroy_and_drop_discard_all_with_zero_leaks() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let t0 = Instant::now();

    // Unmap (`clear_all`) discards both deferred and scheduled feedbacks.
    let mut slot = SurfacePresentationSlot::<TrackedFeedback>::default();
    drop(slot.replace_deferred(Some(TrackedFeedback::new(1, &log)), t0));
    slot.reserve_scheduled(10, Some(TrackedFeedback::new(2, &log)));
    slot.reserve_scheduled(11, None);
    slot.clear_all();
    assert!(slot.is_empty());
    assert!(slot.take_scheduled(10).is_none());
    assert!(slot.take_scheduled(11).is_none());
    assert_eq!(
        *log.borrow(),
        vec![FeedbackOutcome::Discarded(1), FeedbackOutcome::Discarded(2)]
    );

    // Dropping the slot (surface destroy / session disconnect) discards every
    // remaining deferred and scheduled feedback automatically.
    {
        let mut owned = SurfacePresentationSlot::<TrackedFeedback>::default();
        drop(owned.replace_deferred(Some(TrackedFeedback::new(3, &log)), t0));
        owned.reserve_scheduled(12, Some(TrackedFeedback::new(4, &log)));
    }
    assert_eq!(
        *log.borrow(),
        vec![
            FeedbackOutcome::Discarded(1),
            FeedbackOutcome::Discarded(2),
            FeedbackOutcome::Discarded(3),
            FeedbackOutcome::Discarded(4),
        ]
    );
}

#[test]
fn test_monotonic_now_ns_and_ms_conversion() {
    let t1 = monotonic_now_ns();
    let t2 = monotonic_now_ns();
    assert!(t2 >= t1);
    assert_eq!(monotonic_ms(123_456_789), 123);
    assert_eq!(monotonic_ms((u64::from(u32::MAX) + 5) * 1_000_000), 4);
}

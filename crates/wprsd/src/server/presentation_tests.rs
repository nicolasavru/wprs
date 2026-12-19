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

use wprs_protocol::args::FramerateSetting;
use wprs_protocol::serialization::wayland::OutputPresentationFeedback;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::server::presentation::DEFAULT_REFRESH_NS;
use crate::server::presentation::MAX_PLL_SLEW_NS;
use crate::server::presentation::PresentationDelivery;
use crate::server::presentation::PresentationPacer;
use crate::server::presentation::PresentationRefresh;
use crate::server::presentation::SurfacePresentationSlot;
use crate::server::presentation::monotonic_ms;
use crate::server::presentation::monotonic_now_ns;
use crate::server::presentation::refresh_ns_from_mhz;
use crate::server::presentation::validate_presentation_timestamp;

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
fn test_presentation_pacer_locks_cadence_across_render_times() {
    let epoch = Instant::now();
    let pacer = PresentationPacer::new_with_clock(epoch, 0);

    for (hz, render_fracs) in [
        (60u32, &[0.03_f64, 0.30, 0.72][..]),
        (120u32, &[0.05_f64, 0.50, 0.80][..]),
        (144u32, &[0.05_f64, 0.40, 0.75][..]),
        (240u32, &[0.05_f64, 0.35, 0.70][..]),
    ] {
        let period = FramerateSetting::frame_interval_for_hz(hz);
        let period_ns = period.as_nanos() as f64;
        for &frac in render_fracs {
            let render_time = Duration::from_nanos((period_ns * frac) as u64);
            let mut wakes = Vec::with_capacity(100);
            let mut prev_wake = pacer.next_frame_wake(epoch, period, Duration::ZERO);
            for _ in 0..100 {
                let commit_at = prev_wake + render_time;
                let next_wake = pacer.next_frame_wake(commit_at, period, Duration::ZERO);
                assert!(next_wake > commit_at);
                assert!(next_wake > prev_wake);
                wakes.push(next_wake);
                prev_wake = next_wake;
            }
            let total = wakes.last().unwrap().duration_since(wakes[0]);
            let mean_ms = (total.as_secs_f64() * 1_000.0) / 99.0;
            let expected_ms = period.as_secs_f64() * 1_000.0;
            assert!(
                (mean_ms - expected_ms).abs() < 0.05,
                "hz={hz} frac={frac}: mean_ms={mean_ms:.4} expected={expected_ms:.4}",
            );
        }
    }
}

#[test]
fn test_presentation_pacer_zero_period_extra_pace_and_monotonic_vblank() {
    let epoch = Instant::now();
    let pacer = PresentationPacer::new_with_clock(epoch, 0);
    assert_eq!(
        pacer.next_frame_wake(epoch, Duration::ZERO, Duration::ZERO),
        epoch
    );
    assert_eq!(
        pacer.next_frame_wake(epoch, Duration::ZERO, Duration::from_millis(5)),
        epoch + Duration::from_millis(5)
    );

    let period = Duration::from_millis(20);
    let base = pacer.next_frame_wake(epoch + Duration::from_millis(3), period, Duration::ZERO);
    let half = pacer.next_frame_wake(epoch + Duration::from_millis(3), period, period / 2);
    let full = pacer.next_frame_wake(epoch + Duration::from_millis(3), period, period);
    assert_eq!(half, base + period / 2);
    assert_eq!(full, base + period);

    let mut prev = epoch;
    for step in 0..50u64 {
        let probe = epoch + Duration::from_millis(step * 20);
        let vb = pacer.next_vblank(probe, period);
        assert!(vb > prev || step == 0 && vb > probe);
        assert_eq!(vb.duration_since(epoch).as_millis() % 20, 0);
        prev = vb;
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
fn test_validate_presentation_timestamp_rejects_invalid_tv_nsec() {
    assert_eq!(validate_presentation_timestamp(0, 0), Some(0));
    assert_eq!(
        validate_presentation_timestamp(12, 999_999_999),
        Some(12_999_999_999)
    );
    assert_eq!(validate_presentation_timestamp(12, 1_000_000_000), None);
    assert_eq!(validate_presentation_timestamp(12, u32::MAX), None);
    assert_eq!(validate_presentation_timestamp(u64::MAX, 0), None);
}

#[test]
fn test_pacer_monotonicity_frame_callback_ordering_refresh_cycle_seq_and_flags() {
    let epoch = Instant::now();
    let mut pacer = PresentationPacer::new_with_clock(epoch, 1_000_000_000);
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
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
            refresh: PresentationRefresh::Fixed(8_333_333),
            seq: 1,
            flags: 0,
        }
    );
    assert!(d1.timestamp_ns >= u64::from(monotonic_ms(1_000_500_000)) * 1_000_000);

    // Distinct surface (e.g. OSD/subtitle) presenting within the SAME 120 Hz
    // refresh window gets the exact same refresh-cycle `seq` (`dmsc == 0`, F11).
    let d2 = pacer.present(s2, &[10], &outputs, 1_002_000_000);
    assert_eq!(d2.timestamp_ns, 1_002_000_000);
    assert_eq!(d2.seq, 1);
    assert_eq!(d2.flags, 0);

    // Next 120 Hz refresh cycle advances `seq` by 1.
    let d3 = pacer.present(s1, &[10], &outputs, 1_008_833_333);
    assert_eq!(d3.timestamp_ns, 1_008_833_333);
    assert_eq!(d3.seq, 2);
    assert_eq!(d3.flags, 0);
}

#[test]
fn test_pacer_24fps_on_60hz_refresh_cycle_seq_matches_2_5_avg_dmsc() {
    let epoch = Instant::now();
    let mut pacer = PresentationPacer::new_with_clock(epoch, 0);
    let video = WlSurfaceId(1);
    let osd = WlSurfaceId(2);
    let outputs = [(1, Some(60_000))];
    let refresh_ns = u64::from(DEFAULT_REFRESH_NS);

    // Two surfaces inside the same 16.667 ms refresh share `seq` (`dmsc == 0`).
    let first = pacer.present(video, &[1], &outputs, refresh_ns);
    let sibling = pacer.present(osd, &[1], &outputs, refresh_ns + 4_000_000);
    assert_eq!(first.seq, 1);
    assert_eq!(sibling.seq, 1);

    // 100 frames at 24 fps (`2.5 * refresh_ns` spacing on a 60 Hz display) ->
    // 100 * 2.5 = 250 refresh ticks (alternating `dmsc` of 2 and 3, mean 2.5).
    let mut prev_seq = first.seq;
    let mut total_dmsc = 0u64;
    for idx in 1..=100u64 {
        let ts = refresh_ns + (idx * 5 * refresh_ns) / 2;
        let delivery = pacer.present(video, &[1], &outputs, ts);
        assert!(delivery.seq >= prev_seq);
        let dmsc = delivery.seq - prev_seq;
        assert!(
            matches!(dmsc, 2 | 3),
            "24 fps on 60 Hz must step by 2 or 3 refreshes, got {dmsc} at frame {idx}"
        );
        total_dmsc += dmsc;
        prev_seq = delivery.seq;
    }
    assert_eq!(total_dmsc, 250);
}

#[test]
fn test_pacer_pll_slew_clamped_to_quarter_ms_per_frame_and_vrr_refresh_zero() {
    let epoch = Instant::now();
    let mut pacer = PresentationPacer::new_with_clock(epoch, 0);
    let period = Duration::from_nanos(u64::from(DEFAULT_REFRESH_NS));
    let outputs = [(1, Some(60_000))];
    let s1 = WlSurfaceId(42);

    // Reject malformed `tv_nsec >= 1_000_000_000` (46.3.A).
    let bad = OutputPresentationFeedback {
        output_id: 1,
        tv_sec: 1,
        tv_nsec: 1_000_000_000,
        refresh_ns: DEFAULT_REFRESH_NS,
        age_ns: 0,
        flags: 0,
    };
    assert!(!pacer.observe_host_presentation(bad, 1_000_000_000, Some(60_000)));

    // Host scanout is +2.0 ms ahead of our initial epoch (0 ns):
    // single observation slews by at most +0.25 ms (`MAX_PLL_SLEW_NS`).
    let host_phase_ns = 2_000_000u64;
    let good = OutputPresentationFeedback {
        output_id: 1,
        tv_sec: 0,
        tv_nsec: host_phase_ns as u32,
        refresh_ns: DEFAULT_REFRESH_NS,
        age_ns: 0,
        flags: 0,
    };
    assert!(pacer.observe_host_presentation(good, host_phase_ns, Some(60_000)));
    let vb1 = pacer.next_vblank_for_output(Some(1), epoch + Duration::from_millis(5), period);
    let offset1_ns = vb1.duration_since(epoch).as_nanos() as u64 - u64::from(DEFAULT_REFRESH_NS);
    assert_eq!(offset1_ns, MAX_PLL_SLEW_NS as u64);

    // 7 subsequent frames drain the remaining 1.75 ms at +0.25 ms/frame until
    // locked to exactly `host_phase_ns` (2.0 ms) with monotonic timestamps.
    let mut prev_ts = 0u64;
    for frame in 1..=8u64 {
        let now_ns = frame * u64::from(DEFAULT_REFRESH_NS) + 3_000_000;
        let d = pacer.present(s1, &[1], &outputs, now_ns);
        assert!(d.timestamp_ns >= prev_ts);
        assert_eq!(d.refresh, PresentationRefresh::Fixed(DEFAULT_REFRESH_NS));
        prev_ts = d.timestamp_ns;
    }
    let locked_vb = pacer.next_vblank_for_output(Some(1), epoch + Duration::from_millis(5), period);
    let locked_offset_ns =
        locked_vb.duration_since(epoch).as_nanos() as u64 - u64::from(DEFAULT_REFRESH_NS);
    assert_eq!(locked_offset_ns, host_phase_ns);

    // Host VRR feedback (`refresh_ns == 0`) sets VRR mode and makes `present()`
    // emit `PresentationRefresh::Unknown` instead of lying with `DEFAULT_REFRESH_NS` (G8).
    let vrr_fb = OutputPresentationFeedback {
        output_id: 1,
        tv_sec: 1,
        tv_nsec: 0,
        refresh_ns: 0,
        age_ns: 0,
        flags: 0,
    };
    assert!(pacer.observe_host_presentation(vrr_fb, 1_000_000_000, Some(144_000)));
    assert!(pacer.is_output_vrr(1));
    let vrr_delivery = pacer.present(s1, &[1], &outputs, 1_000_000_000);
    assert_eq!(vrr_delivery.refresh, PresentationRefresh::Unknown);

    // Switching back to fixed refresh clears VRR cleanly.
    let fixed_fb = OutputPresentationFeedback {
        output_id: 1,
        tv_sec: 1,
        tv_nsec: 16_666_667,
        refresh_ns: DEFAULT_REFRESH_NS,
        age_ns: 0,
        flags: 0,
    };
    assert!(pacer.observe_host_presentation(fixed_fb, 1_016_666_667, Some(60_000)));
    assert!(!pacer.is_output_vrr(1));
    let fixed_delivery = pacer.present(s1, &[1], &outputs, 1_016_666_667);
    assert_eq!(
        fixed_delivery.refresh,
        PresentationRefresh::Fixed(DEFAULT_REFRESH_NS)
    );
}

#[test]
fn test_pacer_output_selection_stability_refresh_update_and_fallback() {
    let epoch = Instant::now();
    let mut pacer = PresentationPacer::new_with_clock(epoch, 0);
    let s1 = WlSurfaceId(7);

    // No outputs connected -> fallback 60 Hz with `output_id == None`.
    let d0 = pacer.present(s1, &[], &[], 5_000_000);
    assert_eq!(d0.output_id, None);
    assert_eq!(d0.refresh, PresentationRefresh::Fixed(DEFAULT_REFRESH_NS));
    assert_eq!(d0.seq, 1);

    // Surface on outputs 1 (60 Hz) and 2 (144 Hz): picks highest refresh (2).
    let both = [(1, Some(60_000)), (2, Some(144_000))];
    let d1 = pacer.present(s1, &[1, 2], &both, 20_000_000);
    assert_eq!(d1.output_id, Some(2));
    assert_eq!(d1.refresh, PresentationRefresh::Fixed(6_944_444));
    assert_eq!(d1.seq, 1);

    // Even if output 1 upgrades to 240 Hz, surface stays stably on output 2
    // while still intersecting output 2 (per presentation-time.xml).
    // At 144 Hz (6.944 ms), `20 ms` is in vblank #2 and `30 ms` is in vblank #4
    // (two refresh cycles later -> `seq == 3`).
    let upgraded = [(1, Some(240_000)), (2, Some(144_000))];
    let d2 = pacer.present(s1, &[1, 2], &upgraded, 30_000_000);
    assert_eq!(d2.output_id, Some(2));
    assert_eq!(d2.seq, 3);

    // Refresh rate update on output 2 takes effect immediately on the next
    // presentation while keeping `seq` monotonic on output 2.
    let updated_mode = [(1, Some(240_000)), (2, Some(60_000))];
    let d3 = pacer.present(s1, &[1, 2], &updated_mode, 48_000_000);
    assert_eq!(d3.output_id, Some(2));
    assert_eq!(d3.refresh, PresentationRefresh::Fixed(16_666_667));
    assert!(d3.seq >= d2.seq);

    // Removing output 2 switches cleanly to output 1 without timestamps ever
    // going backwards.
    pacer.on_output_removed(2);
    let only_one = [(1, Some(240_000))];
    let d4 = pacer.present(s1, &[1], &only_one, 40_000_000);
    assert_eq!(d4.output_id, Some(1));
    assert_eq!(d4.refresh, PresentationRefresh::Fixed(4_166_667));
    assert_eq!(d4.timestamp_ns, 48_000_000);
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
    assert!(
        slot.replace_deferred(Some(TrackedFeedback::new(1, &log)), t0)
            .is_none()
    );
    assert!(!slot.is_empty());

    assert!(
        slot.update_deferred_bufferless(None, t0 + Duration::from_millis(1))
            .is_none()
    );
    assert!(log.borrow().is_empty());

    drop(slot.replace_deferred(
        Some(TrackedFeedback::new(2, &log)),
        t0 + Duration::from_millis(2),
    ));
    assert_eq!(*log.borrow(), vec![FeedbackOutcome::Discarded(1)]);

    drop(slot.update_deferred_bufferless(
        Some(TrackedFeedback::new(3, &log)),
        t0 + Duration::from_millis(3),
    ));
    assert_eq!(
        *log.borrow(),
        vec![FeedbackOutcome::Discarded(1), FeedbackOutcome::Discarded(2)]
    );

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

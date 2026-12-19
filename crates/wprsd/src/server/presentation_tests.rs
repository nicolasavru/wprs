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

use std::time::Duration;
use std::time::Instant;

use wprs_protocol::args::FramerateSetting;

use crate::server::presentation::PresentationPacer;

#[test]
fn test_presentation_pacer_locks_cadence_across_render_times() {
    let epoch = Instant::now();
    let pacer = PresentationPacer::new(epoch);

    for (hz, render_fracs) in [
        (60u32, &[0.03_f64, 0.30, 0.72][..]),
        (120u32, &[0.05_f64, 0.50, 0.80][..]),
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
    let pacer = PresentationPacer::new(epoch);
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

    // Consecutive vblanks stay strictly monotonic and align to `epoch + k * period`.
    let mut prev = epoch;
    for step in 0..50u64 {
        let probe = epoch + Duration::from_millis(step * 20);
        let vb = pacer.next_vblank(probe, period);
        assert!(vb > prev || step == 0 && vb > probe);
        assert_eq!(vb.duration_since(epoch).as_millis() % 20, 0);
        prev = vb;
    }
}

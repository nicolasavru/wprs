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

use super::*;

#[test]
fn test_build_output_presentation_feedback_rejects_invalid_tv_nsec() {
    assert!(
        build_output_presentation_feedback(
            7,
            0,
            100,
            1_000_000_000,
            16_666_666,
            0,
            Some(CLOCK_MONOTONIC_ID),
            100_500_000_000,
        )
        .is_none()
    );
    assert!(
        build_output_presentation_feedback(
            7,
            0,
            100,
            u32::MAX,
            16_666_666,
            0,
            Some(CLOCK_MONOTONIC_ID),
            100_500_000_000,
        )
        .is_none()
    );
}

#[test]
fn test_build_output_presentation_feedback_vrr_zero_refresh_and_age() {
    let fb = build_output_presentation_feedback(
        42,
        0,
        50,
        250_000_000,
        0,
        0x3,
        Some(CLOCK_MONOTONIC_ID),
        50_255_000_000,
    )
    .expect("valid sample with VRR refresh == 0");
    assert_eq!(fb.output_id, 42);
    assert_eq!(fb.tv_sec, 50);
    assert_eq!(fb.tv_nsec, 250_000_000);
    assert_eq!(fb.refresh_ns, 0);
    assert_eq!(fb.age_ns, 5_000_000);
    assert_eq!(fb.flags, 0x3);

    // Non-monotonic host clock leaves age_ns at 0 rather than mixing clock domains.
    let non_mono = build_output_presentation_feedback(
        42,
        0,
        50,
        250_000_000,
        8_333_333,
        0,
        Some(CLOCK_MONOTONIC_ID.wrapping_add(1)),
        50_255_000_000,
    )
    .expect("valid sample on non-monotonic clock");
    assert_eq!(non_mono.age_ns, 0);
    assert_eq!(non_mono.refresh_ns, 8_333_333);
}

#[test]
fn test_compute_commit_timing_timestamp_splits_and_clamps() {
    assert_eq!(compute_commit_timing_timestamp(10_000_000_000, 0), None);

    let now_ns = 123_900_000_000;
    let (hi, lo, nsec) =
        compute_commit_timing_timestamp(now_ns, 250_000_000).expect("positive delay");
    assert_eq!(hi, 0);
    assert_eq!(lo, 124);
    assert_eq!(nsec, 150_000_000);
    assert!(nsec <= MAX_VALID_TV_NSEC);

    // Huge wire delay is clamped to MAX_COMMIT_TIMING_DELAY_NS.
    let (hi_c, lo_c, nsec_c) =
        compute_commit_timing_timestamp(1_000_000_000, u64::MAX).expect("clamped delay");
    let sec_c = (u64::from(hi_c) << 32) | u64::from(lo_c);
    assert_eq!(sec_c, 1 + MAX_COMMIT_TIMING_DELAY_NS / NANOS_PER_SEC);
    assert_eq!(nsec_c, 0);
}

#[test]
fn test_should_probe_presentation_throttling_and_in_flight_cap() {
    let t0 = Instant::now();
    assert!(should_probe_presentation(None, 0, false, t0));
    // While first probe is in flight and recent, do not fire another immediately.
    assert!(!should_probe_presentation(
        Some(t0),
        1,
        false,
        t0 + Duration::from_millis(10)
    ));
    // After the throttle window, allow a retry even if an earlier probe stalled.
    assert!(should_probe_presentation(
        Some(t0),
        1,
        false,
        t0 + PRESENTATION_PROBE_INTERVAL
    ));
    // Once a sample has succeeded, throttle steady-state probes.
    assert!(!should_probe_presentation(
        Some(t0),
        0,
        true,
        t0 + Duration::from_millis(100)
    ));
    assert!(should_probe_presentation(
        Some(t0),
        0,
        true,
        t0 + PRESENTATION_PROBE_INTERVAL
    ));
    // Never exceed MAX_IN_FLIGHT_PROBES.
    assert!(!should_probe_presentation(
        Some(t0),
        MAX_IN_FLIGHT_PROBES,
        true,
        t0 + Duration::from_secs(10)
    ));
}

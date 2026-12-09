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

//! Kani bounded model-checking proofs for `MotionBypassTracker` streak
//! saturation, threshold activation, reset, and overflow-free dirty/hit math.

use super::MOTION_BYPASS_DIRTY_PCT;
use super::MOTION_BYPASS_HIT_PCT;
use super::MOTION_BYPASS_STREAK_THRESHOLD;
use super::MotionBypassTracker;

#[kani::proof]
#[kani::unwind(12)]
fn verify_motion_bypass_tracker_streak_and_reset() {
    let mut tracker = MotionBypassTracker::default();
    assert!(!tracker.is_bypassing());

    let mut consecutive = 0u8;
    let steps: usize = kani::any();
    kani::assume(steps <= 10);

    for _ in 0..steps {
        let is_churn: bool = kani::any();
        if is_churn {
            tracker.record_churn();
            consecutive = consecutive.saturating_add(1);
        } else {
            tracker.reset();
            consecutive = 0;
        }
        assert_eq!(
            tracker.is_bypassing(),
            consecutive >= MOTION_BYPASS_STREAK_THRESHOLD
        );
    }

    // Saturation from near `u8::MAX` must never overflow or drop bypass.
    let mut saturated = MotionBypassTracker {
        churn_streak: kani::any(),
        bypass_active: false,
    };
    let before = saturated.churn_streak;
    saturated.record_churn();
    assert_eq!(saturated.churn_streak, before.saturating_add(1));
    assert_eq!(
        saturated.is_bypassing(),
        saturated.churn_streak >= MOTION_BYPASS_STREAK_THRESHOLD
    );

    saturated.reset();
    assert_eq!(saturated.churn_streak, 0);
    assert!(!saturated.is_bypassing());
}

#[kani::proof]
fn verify_motion_bypass_ratio_thresholds_no_overflow() {
    let surface_px: u64 = kani::any();
    let non_solid_px: u64 = kani::any();
    let hit_px: u64 = kani::any();
    kani::assume(hit_px <= non_solid_px);

    let dirty_threshold = surface_px.saturating_mul(MOTION_BYPASS_DIRTY_PCT);
    let is_churn = non_solid_px > 0
        && non_solid_px.saturating_mul(100) >= dirty_threshold
        && hit_px.saturating_mul(100) < non_solid_px.saturating_mul(MOTION_BYPASS_HIT_PCT);

    // Zero non-solid pixels or 100% cache hits can never trigger churn.
    if non_solid_px == 0 || hit_px == non_solid_px {
        assert!(!is_churn);
    }
    // When surface_px == 0 and non_solid_px > 0 with zero hits, churn is true.
    if surface_px == 0 && non_solid_px > 0 && hit_px == 0 {
        assert!(is_churn);
    }
}

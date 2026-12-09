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

//! Kani bounded model-checking proofs for `BootTime` monotonic duration math.

use std::time::Duration;

use super::BootTime;

fn any_duration() -> Duration {
    let secs: u64 = kani::any();
    let nanos: u32 = kani::any();
    kani::assume(nanos < 1_000_000_000);
    Duration::new(secs, nanos)
}

#[kani::proof]
fn verify_boot_time_monotonic_arithmetic() {
    let a = BootTime::from_duration(any_duration());
    let b = BootTime::from_duration(any_duration());
    let delta = a.saturating_duration_since(b);

    if a >= b {
        assert_eq!(b.checked_add(delta), Some(a));
        assert_eq!(a.checked_sub(delta), Some(b));
    } else {
        assert_eq!(delta, Duration::ZERO);
    }

    let step = any_duration();
    if let Some(added) = a.checked_add(step) {
        assert!(added >= a);
        assert_eq!(added.saturating_duration_since(a), step);
        assert_eq!(added.checked_sub(step), Some(a));
    }
    if let Some(subbed) = a.checked_sub(step) {
        assert!(subbed <= a);
        assert_eq!(a.saturating_duration_since(subbed), step);
        assert_eq!(subbed.checked_add(step), Some(a));
    }
}

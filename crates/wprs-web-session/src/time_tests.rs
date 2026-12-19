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
fn boot_time_is_monotonic_and_supports_synthetic_suspend_jumps() {
    let t0 = BootTime::now();
    let t1 = BootTime::now();
    assert!(t1 >= t0);

    let before_sleep = BootTime::from_duration(Duration::from_secs(1_000));
    let after_sleep = before_sleep + Duration::from_secs(86_400);
    assert_eq!(
        after_sleep.saturating_duration_since(before_sleep),
        Duration::from_secs(86_400)
    );
    assert_eq!(
        before_sleep.saturating_duration_since(after_sleep),
        Duration::ZERO
    );
    assert_eq!(after_sleep - Duration::from_secs(86_400), before_sleep);
}

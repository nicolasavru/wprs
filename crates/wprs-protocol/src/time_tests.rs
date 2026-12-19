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

use super::BootTime;
use super::monotonic_now_us;

#[test]
fn test_boot_time_arithmetic_ordering_and_suspend_jump() {
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let t1 = t0 + Duration::from_secs(3600);
    assert_eq!(t1.as_duration(), Duration::from_secs(3700));
    assert!(t1 > t0);
    assert_eq!(t1.saturating_duration_since(t0), Duration::from_secs(3600));
    assert_eq!(t0.saturating_duration_since(t1), Duration::ZERO);
    assert_eq!(
        t1 - Duration::from_secs(600),
        BootTime::from_duration(Duration::from_secs(3100))
    );

    assert_eq!(
        BootTime::from_duration(Duration::MAX).checked_add(Duration::from_nanos(1)),
        None,
    );
    assert_eq!(
        BootTime::from_duration(Duration::from_secs(5)).checked_sub(Duration::from_secs(6)),
        None,
    );
}

#[test]
fn test_boot_time_now_is_monotonic() {
    let a = BootTime::now();
    let b = BootTime::now();
    assert!(b >= a);
    assert!(a.elapsed() >= b.saturating_duration_since(a));
    let m0 = monotonic_now_us();
    let m1 = monotonic_now_us();
    assert!(m0 > 0);
    assert!(m1 >= m0);
}

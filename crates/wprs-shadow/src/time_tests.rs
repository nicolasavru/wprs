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

use super::*;

#[test]
fn arithmetic_and_monotonic_ordering() {
    let t0 = BootTime::from_duration(Duration::from_millis(100));
    let t1 = t0 + Duration::from_millis(250);
    assert_eq!(t1.as_duration(), Duration::from_millis(350));
    assert_eq!(
        t1.checked_duration_since(t0),
        Some(Duration::from_millis(250))
    );
    assert_eq!(t0.checked_duration_since(t1), None);
    assert_eq!(t0.saturating_duration_since(t1), Duration::ZERO);
    assert_eq!(t1.as_micros_saturating(), 350_000);
}

#[test]
fn overflow_saturates_safely() {
    let max = BootTime::from_duration(Duration::MAX);
    assert_eq!(max.checked_add(Duration::from_nanos(1)), None);
    assert_eq!(max.saturating_add(Duration::from_secs(1)), max);
    assert_eq!(max.as_micros_saturating(), u64::MAX);
}

#[test]
fn now_is_non_decreasing() {
    let a = BootTime::now();
    let b = BootTime::now();
    assert!(b >= a);
    assert!(a.elapsed() <= Duration::from_secs(60));
}

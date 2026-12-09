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

use std::net::Ipv4Addr;

use super::*;

#[test]
fn rate_limiter_enforces_per_ip_and_per_account_caps_and_recovers() {
    let mut limiter = LoginRateLimiter::new(3, 2, 10_000, 16);
    let ip1 = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 1));
    let ip2 = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 2));

    assert!(limiter.check_and_record(ip1, "alice", 1_000).is_ok());
    assert!(limiter.check_and_record(ip1, "ALICE", 2_000).is_ok());

    // Third attempt for alice hits per-account limit even from a different IP.
    let err = limiter.check_and_record(ip2, "alice", 3_000).unwrap_err();
    assert_eq!(err.retry_after_secs, 8);

    // ip1 still has one remaining slot for another account, then hits per-IP cap.
    assert!(limiter.check_and_record(ip1, "bob", 3_500).is_ok());
    let err = limiter.check_and_record(ip1, "carol", 4_000).unwrap_err();
    assert_eq!(err.retry_after_secs, 7);

    // After sliding window passes oldest attempt, slots recover.
    assert!(limiter.check_and_record(ip1, "alice", 11_000).is_ok());
}

#[test]
fn rate_limiter_bounds_tracked_key_cardinality() {
    let mut limiter = LoginRateLimiter::new(5, 5, 60_000, 4);
    for i in 0..12u8 {
        let ip = IpAddr::V4(Ipv4Addr::new(203, 0, 113, i));
        let user = format!("user-{i}");
        assert!(
            limiter
                .check_and_record(ip, &user, 1_000 + u64::from(i))
                .is_ok()
        );
    }
    let (ip_count, account_count) = limiter.tracked_counts();
    assert!(ip_count <= 4);
    assert!(account_count <= 4);
}

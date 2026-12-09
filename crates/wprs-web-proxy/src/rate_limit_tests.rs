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

use std::net::IpAddr;
use std::net::Ipv4Addr;

use super::*;

#[test]
fn enforces_per_account_limit_across_different_ips() {
    let mut limiter = LoginRateLimiter::new(10, 3, 60_000, 128);
    let ips = [
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 3)),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 4)),
    ];

    assert_eq!(limiter.check_and_record(ips[0], "alice", 1_000), Ok(()));
    assert_eq!(limiter.check_and_record(ips[1], "ALICE", 2_000), Ok(()));
    assert_eq!(limiter.check_and_record(ips[2], "alice", 3_000), Ok(()));

    let blocked = limiter
        .check_and_record(ips[3], "alice", 10_000)
        .unwrap_err();
    // Oldest attempt was at 1_000 ms; window expires at 61_000 ms -> 51s left.
    assert_eq!(blocked.retry_after_secs, 51);

    // Unrelated account from a fresh IP is unaffected.
    assert_eq!(limiter.check_and_record(ips[3], "bob", 10_000), Ok(()));

    // Once the oldest attempt slides out of the window, alice succeeds again.
    assert_eq!(limiter.check_and_record(ips[3], "alice", 61_000), Ok(()));
}

#[test]
fn enforces_per_ip_limit_across_different_accounts() {
    let mut limiter = LoginRateLimiter::new(2, 10, 30_000, 128);
    let ip = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 9));

    assert_eq!(limiter.check_and_record(ip, "user1", 5_000), Ok(()));
    assert_eq!(limiter.check_and_record(ip, "user2", 6_000), Ok(()));

    let blocked = limiter.check_and_record(ip, "user3", 7_000).unwrap_err();
    assert_eq!(blocked.retry_after_secs, 28);

    // Blocked attempt did not consume user3's account quota.
    let other_ip = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10));
    assert_eq!(limiter.check_and_record(other_ip, "user3", 7_000), Ok(()));
}

#[test]
fn bounds_tracked_keys_when_under_flood() {
    let mut limiter = LoginRateLimiter::new(5, 5, 60_000, 4);
    for i in 0u8..20 {
        let ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, i));
        let account = format!("acct-{i}");
        assert_eq!(
            limiter.check_and_record(ip, &account, 1_000 + u64::from(i) * 100),
            Ok(())
        );
    }
    let (ip_count, account_count) = limiter.tracked_counts();
    assert!(ip_count <= 4);
    assert!(account_count <= 4);
}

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

#[test]
fn flood_cannot_evict_locked_out_accounts_and_truncates_long_account_keys() {
    // Cap tracked keys at 3; lock out "alice" with 2 attempts.
    let mut limiter = LoginRateLimiter::new(100, 2, 60_000, 3);
    let ip_base = |n: u8| IpAddr::V4(Ipv4Addr::new(198, 51, 100, n));
    assert_eq!(limiter.check_and_record(ip_base(1), "alice", 1_000), Ok(()));
    assert_eq!(limiter.check_and_record(ip_base(2), "alice", 1_100), Ok(()));
    assert!(
        limiter
            .check_and_record(ip_base(3), "alice", 1_200)
            .is_err()
    );

    // Flood 20 distinct dummy accounts (each with 1 attempt < max_attempts).
    // Unlocked dummy entries get evicted, while locked-out "alice" remains pinned.
    for i in 0u8..20 {
        let acct = format!("dummy-{i}");
        assert_eq!(
            limiter.check_and_record(ip_base(10 + i), &acct, 2_000 + u64::from(i) * 10),
            Ok(())
        );
    }
    assert!(
        limiter
            .check_and_record(ip_base(99), "alice", 3_000)
            .is_err(),
        "locked-out target account must survive key-table eviction flood"
    );

    // When ALL slots are actively locked out, new unknown keys fail closed with 429.
    assert_eq!(limiter.check_and_record(ip_base(40), "bob", 3_100), Ok(()));
    assert_eq!(limiter.check_and_record(ip_base(41), "bob", 3_200), Ok(()));
    assert_eq!(
        limiter.check_and_record(ip_base(42), "carol", 3_300),
        Ok(())
    );
    assert_eq!(
        limiter.check_and_record(ip_base(43), "carol", 3_400),
        Ok(())
    );
    assert!(
        limiter
            .check_and_record(ip_base(44), "dave", 3_500)
            .is_err()
    );

    // Account keys longer than MAX_ACCOUNT_KEY_CHARS are truncated cleanly.
    let long_a = format!("{}{}", "a".repeat(MAX_ACCOUNT_KEY_CHARS), "suffix-one");
    let long_b = format!("{}{}", "A".repeat(MAX_ACCOUNT_KEY_CHARS), "suffix-two");
    let mut trunc_limiter = LoginRateLimiter::new(10, 1, 60_000, 8);
    assert_eq!(
        trunc_limiter.check_and_record(ip_base(1), &long_a, 1_000),
        Ok(())
    );
    assert!(
        trunc_limiter
            .check_and_record(ip_base(2), &long_b, 1_100)
            .is_err()
    );
    for key in trunc_limiter.by_account.entries.keys() {
        assert!(key.chars().count() <= MAX_ACCOUNT_KEY_CHARS);
    }
}

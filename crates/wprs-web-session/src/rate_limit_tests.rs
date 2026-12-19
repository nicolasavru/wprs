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

#[test]
fn rate_limiter_protects_locked_out_accounts_from_flood_eviction_and_caps_key_len() {
    let mut limiter = LoginRateLimiter::new(10, 2, 60_000, 3);
    let ip_a = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10));
    let ip_b = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 11));

    // Lock out "victim" with 2 attempts.
    assert!(limiter.check_and_record(ip_a, "victim", 1_000).is_ok());
    assert!(limiter.check_and_record(ip_a, "victim", 1_100).is_ok());
    assert!(limiter.check_and_record(ip_a, "victim", 1_200).is_err());

    // Flood distinct dummy accounts: unlocked dummies are evicted first while
    // "victim" stays locked out.
    for i in 0..20u8 {
        assert!(
            limiter
                .check_and_record(ip_b, &format!("dummy-{i}"), 2_000 + u64::from(i))
                .is_ok()
                || i >= 10
        );
    }
    assert!(limiter.check_and_record(ip_a, "victim", 3_000).is_err());

    // Saturating all 3 account slots with locked-out entries rejects new keys
    // with 429 rather than evicting any locked-out account.
    let mut full = LoginRateLimiter::new(100, 2, 60_000, 2);
    assert!(full.check_and_record(ip_a, "u1", 1_000).is_ok());
    assert!(full.check_and_record(ip_a, "u1", 1_100).is_ok());
    assert!(full.check_and_record(ip_a, "u2", 1_200).is_ok());
    assert!(full.check_and_record(ip_a, "u2", 1_300).is_ok());
    assert!(full.check_and_record(ip_a, "u3", 1_400).is_err());
    assert!(full.check_and_record(ip_a, "u1", 1_500).is_err());

    // Account keys are normalized and capped at MAX_ACCOUNT_KEY_CHARS.
    let prefix = "a".repeat(MAX_ACCOUNT_KEY_CHARS);
    let long_a = format!("{prefix}-suffix1");
    let long_b = format!("{prefix}-suffix2");
    assert_eq!(normalize_account_key(&long_a).len(), MAX_ACCOUNT_KEY_CHARS);
    assert_eq!(
        normalize_account_key(&long_a),
        normalize_account_key(&long_b)
    );
}

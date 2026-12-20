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

//! Bounded per-IP and per-account sliding-window login rate limiter.

#[cfg(not(kani))]
use std::collections::HashMap;
#[cfg(not(kani))]
use std::collections::VecDeque;
use std::hash::Hash;
use std::net::IpAddr;

#[cfg(kani)]
use self::kani_proofs::KaniMap as HashMap;
#[cfg(kani)]
use self::kani_proofs::KaniQueue as VecDeque;

/// Default maximum login attempts per source IP within [`DEFAULT_WINDOW_MS`].
pub const DEFAULT_MAX_IP_ATTEMPTS: usize = 10;

/// Default maximum login attempts per account within [`DEFAULT_WINDOW_MS`].
pub const DEFAULT_MAX_ACCOUNT_ATTEMPTS: usize = 5;

/// Default sliding-window duration in milliseconds (60 seconds).
pub const DEFAULT_WINDOW_MS: u64 = 60_000;

/// Default cap on tracked keys per map to prevent unbounded memory growth.
pub const DEFAULT_MAX_TRACKED_KEYS: usize = 4096;

/// Maximum Unicode scalar characters retained in a normalized account key to
/// bound per-entry memory under long username submissions.
pub const MAX_ACCOUNT_KEY_CHARS: usize = 128;

/// Returned when a login attempt exceeds the per-IP or per-account limit.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct RateLimitExceeded {
    /// Minimum whole seconds until a retry can succeed (`>= 1`).
    pub retry_after_secs: u64,
}

fn normalize_account_key(account: &str) -> String {
    let mut out = String::with_capacity(account.len().min(MAX_ACCOUNT_KEY_CHARS * 4));
    for ch in account.chars().take(MAX_ACCOUNT_KEY_CHARS) {
        out.push(ch.to_ascii_lowercase());
    }
    out
}

#[derive(Debug)]
struct WindowTable<K> {
    entries: HashMap<K, VecDeque<u64>>,
    max_attempts: usize,
    window_ms: u64,
    max_keys: usize,
}

impl<K: Eq + Hash + Clone> WindowTable<K> {
    fn new(max_attempts: usize, window_ms: u64, max_keys: usize) -> Self {
        assert!(
            max_attempts > 0,
            "Rate limit max_attempts must be non-zero."
        );
        assert!(window_ms > 0, "Rate limit window_ms must be non-zero.");
        assert!(max_keys > 0, "Rate limit max_keys must be non-zero.");
        Self {
            entries: HashMap::new(),
            max_attempts,
            window_ms,
            max_keys,
        }
    }

    fn prune_queue(queue: &mut VecDeque<u64>, window_ms: u64, now_ms: u64) {
        let cutoff = now_ms.saturating_sub(window_ms);
        while let Some(&ts) = queue.front() {
            if ts <= cutoff {
                queue.pop_front();
            } else {
                break;
            }
        }
    }

    fn remaining_wait_ms(&mut self, key: &K, now_ms: u64) -> Option<u64> {
        let queue = self.entries.get_mut(key)?;
        Self::prune_queue(queue, self.window_ms, now_ms);
        if queue.is_empty() {
            self.entries.remove(key);
            return None;
        }
        if queue.len() >= self.max_attempts {
            let oldest = *queue.front()?;
            let expires_at = oldest.saturating_add(self.window_ms);
            Some(expires_at.saturating_sub(now_ms).max(1))
        } else {
            None
        }
    }

    /// Ensures there is room to insert `key` without evicting an actively
    /// locked-out entry (`queue.len() >= max_attempts`).
    ///
    /// Returns `Ok(())` when `key` is already tracked or a slot is available
    /// (possibly after pruning expired entries or evicting an unlocked entry).
    /// Returns `Err(wait_ms)` if every tracked slot is actively locked out so
    /// flooding unknown keys can never clear a target's brute-force lockout.
    fn ensure_insert_capacity(&mut self, key: &K, now_ms: u64) -> Result<(), u64> {
        if self.entries.contains_key(key) || self.entries.len() < self.max_keys {
            return Ok(());
        }
        let window_ms = self.window_ms;
        self.entries.retain(|_, queue| {
            Self::prune_queue(queue, window_ms, now_ms);
            !queue.is_empty()
        });
        if self.entries.len() < self.max_keys {
            return Ok(());
        }
        // Prefer evicting the oldest non-locked-out entry so active lockouts
        // cannot be purged by flooding dummy keys.
        let max_attempts = self.max_attempts;
        if let Some(victim) = self
            .entries
            .iter()
            .filter(|(_, queue)| queue.len() < max_attempts)
            .min_by_key(|(_, queue)| queue.back().copied().unwrap_or(0))
            .map(|(k, _)| k.clone())
        {
            self.entries.remove(&victim);
            return Ok(());
        }
        // Every tracked entry is actively locked out: compute shortest time
        // until any lockout expires and fail closed with 429.
        let soonest_wait_ms = self
            .entries
            .values()
            .filter_map(|queue| queue.front().copied())
            .map(|oldest| {
                oldest
                    .saturating_add(self.window_ms)
                    .saturating_sub(now_ms)
                    .max(1)
            })
            .min()
            .unwrap_or(1_000);
        Err(soonest_wait_ms)
    }

    fn record(&mut self, key: K, now_ms: u64) {
        let queue = self.entries.entry(key).or_default();
        Self::prune_queue(queue, self.window_ms, now_ms);
        queue.push_back(now_ms);
    }
}

/// Sliding-window login rate limiter enforcing both per-IP and per-account
/// attempt limits with bounded memory.
#[derive(Debug)]
pub struct LoginRateLimiter {
    by_ip: WindowTable<IpAddr>,
    by_account: WindowTable<String>,
}

impl Default for LoginRateLimiter {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_IP_ATTEMPTS,
            DEFAULT_MAX_ACCOUNT_ATTEMPTS,
            DEFAULT_WINDOW_MS,
            DEFAULT_MAX_TRACKED_KEYS,
        )
    }
}

impl LoginRateLimiter {
    /// Creates a limiter with explicit IP/account limits, window, and map cap.
    pub fn new(
        max_ip_attempts: usize,
        max_account_attempts: usize,
        window_ms: u64,
        max_keys: usize,
    ) -> Self {
        Self {
            by_ip: WindowTable::new(max_ip_attempts, window_ms, max_keys),
            by_account: WindowTable::new(max_account_attempts, window_ms, max_keys),
        }
    }

    /// Checks both IP and account buckets at `now_ms`.
    ///
    /// If either bucket is full (or saturated exclusively with actively
    /// locked-out entries), returns `Err(RateLimitExceeded)` without mutating
    /// the other bucket. Otherwise records the attempt in both buckets.
    pub fn check_and_record(
        &mut self,
        ip: IpAddr,
        account: &str,
        now_ms: u64,
    ) -> Result<(), RateLimitExceeded> {
        let account_key = normalize_account_key(account);
        let ip_wait = self.by_ip.remaining_wait_ms(&ip, now_ms);
        let account_wait = self.by_account.remaining_wait_ms(&account_key, now_ms);

        let wait_ms = match (ip_wait, account_wait) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some(ms) = wait_ms {
            let retry_after_secs = ms.div_ceil(1000).max(1);
            return Err(RateLimitExceeded { retry_after_secs });
        }

        let ip_cap = self.by_ip.ensure_insert_capacity(&ip, now_ms);
        let account_cap = self.by_account.ensure_insert_capacity(&account_key, now_ms);
        let cap_wait_ms = match (ip_cap, account_cap) {
            (Err(a), Err(b)) => Some(a.max(b)),
            (Err(a), Ok(())) => Some(a),
            (Ok(()), Err(b)) => Some(b),
            (Ok(()), Ok(())) => None,
        };
        if let Some(ms) = cap_wait_ms {
            let retry_after_secs = ms.div_ceil(1000).max(1);
            return Err(RateLimitExceeded { retry_after_secs });
        }

        self.by_ip.record(ip, now_ms);
        self.by_account.record(account_key, now_ms);
        Ok(())
    }

    #[cfg(test)]
    fn tracked_counts(&self) -> (usize, usize) {
        (self.by_ip.entries.len(), self.by_account.entries.len())
    }
}

#[cfg(kani)]
#[path = "rate_limit_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "rate_limit_tests.rs"]
mod tests;

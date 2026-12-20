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

//! Kani bounded model-checking proofs for `LoginRateLimiter` and `WindowTable`
//! map cap enforcement, lockout-preserving eviction, backoff saturation, and
//! overflow-free sliding-window time arithmetic.

use std::net::IpAddr;
use std::net::Ipv4Addr;

use super::LoginRateLimiter;
use super::MAX_ACCOUNT_KEY_CHARS;
use super::WindowTable;
use super::normalize_account_key;

const KANI_MAP_CAP: usize = 3;
const KANI_QUEUE_CAP: usize = 2;

/// Fixed-capacity stack-backed FIFO queue substituting `VecDeque` exclusively
/// under `#[cfg(kani)]` so CBMC verifies `WindowTable` with zero heap growth.
#[derive(Debug, Default)]
pub(super) struct KaniQueue<T: Copy + Default> {
    items: [T; KANI_QUEUE_CAP],
    len: usize,
}

impl<T: Copy + Default> KaniQueue<T> {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn front(&self) -> Option<&T> {
        (self.len > 0).then(|| &self.items[0])
    }

    pub(super) fn back(&self) -> Option<&T> {
        (self.len > 0).then(|| &self.items[self.len - 1])
    }

    pub(super) fn push_back(&mut self, value: T) {
        assert!(self.len < KANI_QUEUE_CAP, "KaniQueue capacity exceeded");
        self.items[self.len] = value;
        self.len += 1;
    }

    pub(super) fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let val = self.items[0];
        if self.len == 2 {
            self.items[0] = self.items[1];
        }
        self.len -= 1;
        Some(val)
    }
}

/// Fixed-capacity linear-scan map substituting `std::collections::HashMap`
/// exclusively under `#[cfg(kani)]` so CBMC verifies the unmodified production
/// `WindowTable` / `LoginRateLimiter` logic without SipHash or `getrandom`.
#[derive(Debug)]
pub(super) struct KaniMap<K, V> {
    slots: [Option<(K, V)>; KANI_MAP_CAP],
}

pub(super) struct KaniEntry<'a, K, V> {
    map: &'a mut KaniMap<K, V>,
    key: K,
}

impl<'a, K: Eq, V: Default> KaniEntry<'a, K, V> {
    pub(super) fn or_default(self) -> &'a mut V {
        let mut idx = 0;
        while idx < KANI_MAP_CAP {
            if let Some((k, _)) = &self.map.slots[idx]
                && *k == self.key
            {
                return &mut self.map.slots[idx].as_mut().unwrap().1;
            }
            idx += 1;
        }
        let mut free_idx = 0;
        while free_idx < KANI_MAP_CAP {
            if self.map.slots[free_idx].is_none() {
                self.map.slots[free_idx] = Some((self.key, V::default()));
                return &mut self.map.slots[free_idx].as_mut().unwrap().1;
            }
            free_idx += 1;
        }
        panic!("KaniMap capacity exceeded ({KANI_MAP_CAP})");
    }
}

impl<K: Eq, V> KaniMap<K, V> {
    pub(super) fn new() -> Self {
        Self {
            slots: [const { None }; KANI_MAP_CAP],
        }
    }

    pub(super) fn len(&self) -> usize {
        usize::from(self.slots[0].is_some())
            + usize::from(self.slots[1].is_some())
            + usize::from(self.slots[2].is_some())
    }

    pub(super) fn contains_key(&self, key: &K) -> bool {
        self.slots
            .iter()
            .any(|slot| matches!(slot, Some((k, _)) if k == key))
    }

    pub(super) fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        for slot in &mut self.slots {
            if let Some((k, v)) = slot
                && k == key
            {
                return Some(v);
            }
        }
        None
    }

    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        for slot in &mut self.slots {
            if matches!(slot, Some((k, _)) if k == key) {
                return slot.take().map(|(_, v)| v);
            }
        }
        None
    }

    pub(super) fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        for slot in &mut self.slots {
            let keep = match slot {
                Some((k, v)) => f(k, v),
                None => false,
            };
            if !keep {
                *slot = None;
            }
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(k, v)| (k, v)))
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(_, v)| v))
    }

    pub(super) fn entry(&mut self, key: K) -> KaniEntry<'_, K, V> {
        KaniEntry { map: self, key }
    }
}

fn push_bounded_queue(timestamps: &[u64]) -> KaniQueue<u64> {
    let mut q = KaniQueue::default();
    for &ts in timestamps {
        q.push_back(ts);
    }
    q
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_rate_limit_time_arithmetic_no_overflow() {
    let window_ms: u64 = kani::any();
    kani::assume(window_ms > 0);
    let now_ms: u64 = kani::any();
    let ts0: u64 = kani::any();
    let ts1: u64 = kani::any();
    kani::assume(ts0 <= ts1);

    let mut table: WindowTable<u8> = WindowTable::new(2, window_ms, 2);
    *table.entries.entry(1).or_default() = push_bounded_queue(&[ts0, ts1]);

    let cutoff = now_ms.saturating_sub(window_ms);
    let wait = table.remaining_wait_ms(&1, now_ms);

    if ts1 <= cutoff {
        assert_eq!(wait, None);
        assert!(!table.entries.contains_key(&1));
    } else if ts0 <= cutoff {
        assert_eq!(wait, None);
        assert!(table.entries.contains_key(&1));
    } else {
        let Some(ms) = wait else {
            panic!("locked-out entry must report positive remaining wait");
        };
        assert!(ms >= 1);
        let expected_ms = ts0.saturating_add(window_ms).saturating_sub(now_ms).max(1);
        assert_eq!(ms, expected_ms);
        let retry_after_secs = ms.div_ceil(1000).max(1);
        assert!(retry_after_secs >= 1);
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_rate_limit_evict_preserves_locked_entries_and_caps_map() {
    // Full-`u64` overflow safety is proven in
    // `verify_rate_limit_time_arithmetic_no_overflow`; using 16-bit ms here
    // (spanning `1..=65536 ms`, including `DEFAULT_WINDOW_MS = 60_000`) keeps
    // the 3-way branching eviction proof fast in CBMC.
    let window_ms: u64 = u64::from(kani::any::<u16>()) + 1;
    let now_ms: u64 = u64::from(kani::any::<u16>());
    let cutoff = now_ms.saturating_sub(window_ms);

    // Full 2-key table (`max_keys = 2`, `max_attempts = 2`) where key 0 is
    // actively locked out and key 1 is locked out, unlocked, or expired.
    let k0_t0: u64 = u64::from(kani::any::<u16>());
    let k0_t1: u64 = u64::from(kani::any::<u16>());
    kani::assume(k0_t0 > cutoff && k0_t0 <= k0_t1);

    let k1_mode: u8 = kani::any();
    kani::assume(k1_mode < 3);

    let mut table: WindowTable<u8> = WindowTable::new(2, window_ms, 2);
    *table.entries.entry(0).or_default() = push_bounded_queue(&[k0_t0, k0_t1]);
    let k1_locked = match k1_mode {
        0 => {
            let t0: u64 = u64::from(kani::any::<u16>());
            let t1: u64 = u64::from(kani::any::<u16>());
            kani::assume(t0 > cutoff && t0 <= t1);
            *table.entries.entry(1).or_default() = push_bounded_queue(&[t0, t1]);
            true
        },
        1 => {
            let t0: u64 = u64::from(kani::any::<u16>());
            kani::assume(t0 > cutoff);
            *table.entries.entry(1).or_default() = push_bounded_queue(&[t0]);
            false
        },
        _ => {
            let t0: u64 = u64::from(kani::any::<u16>());
            kani::assume(t0 <= cutoff);
            *table.entries.entry(1).or_default() = push_bounded_queue(&[t0]);
            false
        },
    };

    // Flooding a new key `2` must NEVER evict actively locked-out key `0`.
    let cap_res = table.ensure_insert_capacity(&2, now_ms);
    assert!(table.entries.contains_key(&0));
    assert!(table.entries.len() <= 2);

    if k1_locked {
        let Err(wait_ms) = cap_res else {
            panic!("saturated locked-out table must fail closed");
        };
        assert!(wait_ms >= 1);
        assert!(table.entries.contains_key(&1));
        assert_eq!(table.entries.len(), 2);
    } else {
        assert!(cap_res.is_ok());
        assert!(!table.entries.contains_key(&1));
        assert_eq!(table.entries.len(), 1);
        table.record(2, now_ms);
        assert_eq!(table.entries.len(), 2);
        assert!(table.entries.contains_key(&0));
        assert!(table.entries.contains_key(&2));
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_rate_limit_evicts_oldest_unlocked_victim() {
    let window_ms: u64 = 60_000;
    let now_ms: u64 = 100_000;
    let cutoff = now_ms - window_ms;

    let l0: u64 = kani::any();
    let l1: u64 = kani::any();
    let u1: u64 = kani::any();
    let u2: u64 = kani::any();
    kani::assume(l0 > cutoff && l0 <= l1 && l1 <= now_ms);
    kani::assume(u1 > cutoff && u1 <= now_ms);
    kani::assume(u2 > cutoff && u2 <= now_ms);
    kani::assume(u1 != u2);

    let mut table: WindowTable<u8> = WindowTable::new(2, window_ms, 3);
    *table.entries.entry(0).or_default() = push_bounded_queue(&[l0, l1]);
    *table.entries.entry(1).or_default() = push_bounded_queue(&[u1]);
    *table.entries.entry(2).or_default() = push_bounded_queue(&[u2]);

    assert!(table.ensure_insert_capacity(&3, now_ms).is_ok());
    assert!(table.entries.contains_key(&0));
    if u1 < u2 {
        assert!(!table.entries.contains_key(&1));
        assert!(table.entries.contains_key(&2));
    } else {
        assert!(table.entries.contains_key(&1));
        assert!(!table.entries.contains_key(&2));
    }
    assert_eq!(table.entries.len(), 2);
}

#[allow(dead_code)]
fn stub_normalize_account_key(account: &str) -> String {
    match account {
        "A" | "a" => String::from("a"),
        "b" => String::from("b"),
        _ => String::from("c"),
    }
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(normalize_account_key, stub_normalize_account_key)]
fn verify_login_rate_limiter_rejection_preserves_other_bucket() {
    let window_ms: u64 = 60_000;
    let t0: u64 = 10_000;
    let dt: u64 = u64::from(kani::any::<u16>());
    kani::assume(dt < window_ms);
    let t1 = t0 + dt;

    let mut limiter = LoginRateLimiter::new(1, 2, window_ms, 2);
    let ip1 = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1));
    assert!(limiter.check_and_record(ip1, "A", t0).is_ok());

    // Second attempt from locked `ip1` with distinct account `"b"` must fail
    // closed without recording `"b"` into `by_account`.
    let err = limiter
        .check_and_record(ip1, "b", t1)
        .expect_err("locked IP must reject attempt");
    assert!(err.retry_after_secs >= 1);
    assert!(!limiter.by_account.entries.contains_key(&String::from("b")));
    assert_eq!(limiter.by_ip.entries.len(), 1);
    assert_eq!(limiter.by_account.entries.len(), 1);
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(normalize_account_key, stub_normalize_account_key)]
fn verify_login_rate_limiter_saturation_fails_closed() {
    let window_ms: u64 = 60_000;
    let t0: u64 = 10_000;
    let dt: u64 = u64::from(kani::any::<u16>());
    kani::assume(dt < window_ms);
    let t1 = t0 + dt;

    let mut limiter = LoginRateLimiter::new(1, 2, window_ms, 2);
    let ip1 = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1));
    let ip2 = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2));
    let ip3 = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 3));
    *limiter.by_ip.entries.entry(ip1).or_default() = push_bounded_queue(&[t0]);
    *limiter.by_ip.entries.entry(ip2).or_default() = push_bounded_queue(&[t0]);

    // Both tracked IP slots are actively locked out: flooding `ip3` + `"c"`
    // must fail closed without evicting `ip1`/`ip2` or recording `"c"`.
    let sat_err = limiter
        .check_and_record(ip3, "c", t1)
        .expect_err("saturated locked-out IP table must fail closed");
    assert!(sat_err.retry_after_secs >= 1);
    assert_eq!(limiter.by_ip.entries.len(), 2);
    assert!(limiter.by_ip.entries.contains_key(&ip1));
    assert!(limiter.by_ip.entries.contains_key(&ip2));
    assert!(!limiter.by_account.entries.contains_key(&String::from("c")));
}

#[allow(dead_code)]
unsafe fn stub_realloc_nonnull(
    _ptr: std::ptr::NonNull<u8>,
    _layout: std::alloc::Layout,
    _new_size: usize,
) -> *mut u8 {
    unreachable!("pre-allocated String must not reallocate")
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_normalize_account_key_ascii_case() {
    let b0: u8 = kani::any();
    let b1: u8 = kani::any();
    kani::assume(b0.is_ascii() && b1.is_ascii());
    let pair = [b0, b1];
    // SAFETY: `b0` and `b1` are valid ASCII bytes.
    let s = unsafe { std::str::from_utf8_unchecked(&pair) };
    let norm = normalize_account_key(s);
    assert_eq!(norm.len(), 2);
    assert_eq!(norm.as_bytes()[0], b0.to_ascii_lowercase());
    assert_eq!(norm.as_bytes()[1], b1.to_ascii_lowercase());
    assert!(!norm.bytes().any(|b| b.is_ascii_uppercase()));
}

#[kani::proof]
#[kani::unwind(132)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_normalize_account_key_cap() {
    let over = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    let capped = normalize_account_key(over);
    assert_eq!(capped.len(), MAX_ACCOUNT_KEY_CHARS);
    assert!(capped.bytes().all(|b| b == b'a'));
}

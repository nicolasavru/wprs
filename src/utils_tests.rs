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

use std::env;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use super::*;

#[test]
fn test_serial_map_get_is_nondestructive() {
    let mut map = SerialMap::new();
    let s1 = map.insert(42);
    let s2 = map.insert(99);

    assert_eq!(map.get(s1), Some(42));
    assert_eq!(map.get(s1), Some(42));
    assert_eq!(map.get(s2), Some(99));
    assert_eq!(
        map.get(Serial::from(u32::from(s2).wrapping_add(1000))),
        None
    );
}

#[test]
fn test_serial_map_prune_monotonic() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;

    for s in 1..=threshold {
        map.insert_with_server_serial(s, s + 10_000);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(map.get(Serial::from(1)), Some(10_001));

    let last = threshold + 1;
    let ret = map.insert_with_server_serial(last, last + 10_000);
    assert_eq!(ret, Serial::from(last));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = last - (prune_age - 1);
    let newest_pruned = last - prune_age;
    assert_eq!(
        map.get(Serial::from(oldest_kept)),
        Some(oldest_kept + 10_000)
    );
    assert_eq!(map.get(Serial::from(newest_pruned)), None);
    assert_eq!(map.get(Serial::from(1)), None);
    assert_eq!(map.get(Serial::from(last)), Some(last + 10_000));

    for s in 1..=last {
        let expected = (last - s < prune_age).then_some(s + 10_000);
        assert_eq!(map.get(Serial::from(s)), expected);
    }
}

#[test]
fn test_serial_map_prune_survives_large_unmapped_serial_gap() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;

    for s in 1..=threshold {
        map.insert_with_server_serial(s, s + 20_000);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);

    // Jump past `PRUNE_AGE` unmapped `SERIAL_COUNTER` ticks right before the
    // insert that triggers pruning: the 999 most recent prior mapped entries
    // plus the new entry must all survive.
    let gapped = threshold + prune_age + 500;
    let ret = map.insert_with_server_serial(gapped, 999_999);
    assert_eq!(ret, Serial::from(gapped));
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get(Serial::from(gapped)), Some(999_999));

    let oldest_kept = threshold - (prune_age - 2);
    for s in 1..=threshold {
        let expected = (s >= oldest_kept).then_some(s + 20_000);
        assert_eq!(map.get(Serial::from(s)), expected);
    }
}

#[test]
fn test_serial_map_prune_out_of_order_insert_preserves_newer_entries() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let base = 10_000u32;

    for offset in 1..=threshold {
        let s = base + offset;
        map.insert_with_server_serial(s, offset);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);

    // Inserting a numerically smaller serial must not rewind a watermark and
    // evict the newer entries already in the map.
    let out_of_order = 500u32;
    let ret = map.insert_with_server_serial(out_of_order, 777_777);
    assert_eq!(ret, Serial::from(out_of_order));
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get(Serial::from(out_of_order)), Some(777_777));

    let oldest_kept_offset = threshold - (prune_age - 2);
    for offset in 1..=threshold {
        let expected = (offset >= oldest_kept_offset).then_some(offset);
        assert_eq!(map.get(Serial::from(base + offset)), expected);
    }
}

#[test]
fn test_serial_map_duplicate_key_overwrite_refreshes_sequence() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;

    for s in 1..=threshold {
        map.insert_with_server_serial(s, s);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);

    // Overwriting the oldest key refreshes its insertion sequence without
    // growing the map past `PRUNE_THRESHOLD`.
    map.insert_with_server_serial(1, 888_888);
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(map.get(Serial::from(1)), Some(888_888));

    // Trigger prune with one new key: key `1` must survive with its refreshed
    // value alongside the newest `PRUNE_AGE - 2` prior entries and the new key.
    let extra = threshold + 1;
    map.insert_with_server_serial(extra, extra);
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get(Serial::from(1)), Some(888_888));
    assert_eq!(map.get(Serial::from(extra)), Some(extra));

    let oldest_kept = threshold - (prune_age - 3);
    for s in 2..=threshold {
        let expected = (s >= oldest_kept).then_some(s);
        assert_eq!(map.get(Serial::from(s)), expected);
    }
}

#[test]
fn test_serial_map_prune_wraparound_at_zero() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let start = u32::MAX - (threshold - 1);

    for offset in 0..threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, offset);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(map.get(Serial::from(start)), Some(0));
    assert_eq!(map.get(Serial::from(u32::MAX)), Some(threshold - 1));

    // Wrapping past `u32::MAX` to serial `0` triggers prune.
    let ret = map.insert_with_server_serial(0, threshold);
    assert_eq!(ret, Serial::from(0));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = 0u32.wrapping_sub(prune_age - 1);
    let newest_pruned = 0u32.wrapping_sub(prune_age);
    assert_eq!(map.get(Serial::from(0)), Some(threshold));
    assert_eq!(map.get(Serial::from(u32::MAX)), Some(threshold - 1));
    assert_eq!(
        map.get(Serial::from(oldest_kept)),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get(Serial::from(newest_pruned)), None);
    assert_eq!(map.get(Serial::from(start)), None);

    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        let expected = (0u32.wrapping_sub(s) < prune_age).then_some(offset);
        assert_eq!(map.get(Serial::from(s)), expected);
    }
}

#[test]
fn test_serial_map_prune_wraparound_post_zero_evicts_stale_pre_wrap() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let post_zero = 500u32;
    let start = post_zero.wrapping_sub(threshold);

    // Insert 2001 consecutive wrapping serials ending at serial `500`.
    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, offset);
    }
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = post_zero.wrapping_sub(prune_age - 1);
    let newest_pruned = post_zero.wrapping_sub(prune_age);
    assert_eq!(map.get(Serial::from(post_zero)), Some(threshold));
    assert_eq!(map.get(Serial::from(0)), Some(threshold - post_zero));
    assert_eq!(
        map.get(Serial::from(u32::MAX)),
        Some(threshold - post_zero - 1)
    );
    assert_eq!(
        map.get(Serial::from(oldest_kept)),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get(Serial::from(newest_pruned)), None);
    assert_eq!(map.get(Serial::from(start)), None);

    // Advance past `PRUNE_AGE` to trigger a second prune and confirm every
    // pre-wrap entry near `u32::MAX` is evicted.
    let second_last = post_zero + (threshold - prune_age) + 1;
    for s in (post_zero + 1)..=second_last {
        map.insert_with_server_serial(s, s + 50_000);
    }
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get(Serial::from(u32::MAX)), None);
    assert_eq!(map.get(Serial::from(oldest_kept)), None);
    assert_eq!(map.get(Serial::from(0)), None);
    assert_eq!(map.get(Serial::from(second_last - prune_age)), None);
    for s in (second_last - (prune_age - 1))..=second_last {
        assert_eq!(map.get(Serial::from(s)), Some(s + 50_000));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_bind_user_socket_mode_and_error_preserves_dir_exec() {
    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            // Best-effort cleanup of temp dir on teardown.
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let base = env::temp_dir();
    let pid = process::id();
    let dir = loop {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("wprs-u-{pid}-{id}"));
        match fs::create_dir(&path) {
            Ok(()) => break TempDir(path),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => panic!("Failed to create temp dir {}: {err}", path.display()),
        }
    };

    let sock_path = dir.0.join("s.sock");
    let _listener = bind_user_socket(&sock_path).expect("bind_user_socket should succeed.");
    let sock_mode = fs::symlink_metadata(&sock_path)
        .expect("Socket metadata should exist.")
        .permissions()
        .mode();
    assert_eq!(sock_mode & 0o777, 0o600);

    let missing_sock = dir.0.join("missing").join("s.sock");
    assert!(bind_user_socket(&missing_sock).is_err());

    let sibling = dir.0.join("sub");
    fs::create_dir(&sibling).expect("Sibling create_dir should succeed.");
    let sibling_mode = fs::symlink_metadata(&sibling)
        .expect("Sibling metadata should exist.")
        .permissions()
        .mode();
    assert_eq!(sibling_mode & 0o700, 0o700);
}

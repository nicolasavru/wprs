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
    map.clear();
    assert_eq!(map.get(s1), None);
    assert_eq!(map.get(s2), None);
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

    // Wrapping past `u32::MAX` to `last_serial == 0` triggers prune.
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

    // Insert 2001 consecutive wrapping serials ending at `last_serial == 500`.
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

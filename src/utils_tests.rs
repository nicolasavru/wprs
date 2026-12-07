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

use super::*;

#[test]
fn capture_panic_backtrace_for_respects_opt_out() {
    let disabled = capture_panic_backtrace_for(Some(OsStr::new("0")));
    assert_eq!(disabled.status(), BacktraceStatus::Disabled);

    for env_val in [
        None,
        Some(OsStr::new("1")),
        Some(OsStr::new("full")),
        Some(OsStr::new("")),
    ] {
        let backtrace = capture_panic_backtrace_for(env_val);
        assert_eq!(
            backtrace.status(),
            BacktraceStatus::Captured,
            "Expected captured backtrace for RUST_BACKTRACE={env_val:?}.",
        );
    }
}

#[test]
fn format_panic_message_omits_missing_backtrace() {
    assert_eq!(
        format_panic_message(
            Some("wprsd-encode"),
            "panicked at src/foo.rs:10:5:\nboom",
            None::<&str>,
        ),
        "panic!:\nthread 'wprsd-encode' panicked at src/foo.rs:10:5:\nboom",
    );
    assert_eq!(
        format_panic_message(None, "panicked at src/foo.rs:10:5:\nboom", None::<&str>),
        "panic!:\nthread '<unnamed>' panicked at src/foo.rs:10:5:\nboom",
    );
}

#[test]
fn format_panic_message_includes_captured_backtrace_and_trims_trailing_newlines() {
    assert_eq!(
        format_panic_message(
            Some("worker"),
            "panicked at src/foo.rs:10:5:\nboom",
            Some("   0: frame_a\n   1: frame_b\n\n"),
        ),
        "panic!:\nthread 'worker' panicked at src/foo.rs:10:5:\nboom\nstack backtrace:\n   0: frame_a\n   1: frame_b",
    );
}

#[test]
#[cfg_attr(miri, ignore)] // `<Backtrace as Display>::fmt` calls `getcwd` under Miri isolation.
fn format_panic_message_with_live_backtrace() {
    let backtrace = capture_panic_backtrace_for(None);
    let captured = (backtrace.status() == BacktraceStatus::Captured).then_some(&backtrace);
    let message = format_panic_message(
        Some("worker"),
        "panicked at src/foo.rs:10:5:\nboom",
        captured,
    );
    assert!(!message.contains("disabled backtrace"));
    assert!(!message.ends_with('\n'));
    assert!(
        message.starts_with(
            "panic!:\nthread 'worker' panicked at src/foo.rs:10:5:\nboom\nstack backtrace:\n"
        ),
        "Unexpected formatted panic message:\n{message}",
    );
    assert!(
        message.contains("format_panic_message_with_live_backtrace"),
        "Expected test symbol in captured backtrace:\n{message}",
    );
}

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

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
    let c1 = ClientId(1);
    let c2 = ClientId(2);
    let s1 = map.insert(c1, SerialKind::PointerButtonPress, 42);
    let s2 = map.insert(c2, SerialKind::KeyboardKey, 99);

    assert_eq!(
        map.get_for_client(s1, c1),
        Some(SerialEntry {
            host_serial: 42,
            client: c1,
            kind: SerialKind::PointerButtonPress,
        })
    );
    assert_eq!(map.get_for_client(s1, c1).map(|e| e.host_serial), Some(42));
    assert_eq!(map.get_for_client(s1, c2), None);
    assert_eq!(map.get_for_client(s2, c1), None);
    assert_eq!(
        map.get_for_client(s2, c2),
        Some(SerialEntry {
            host_serial: 99,
            client: c2,
            kind: SerialKind::KeyboardKey,
        })
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::from(s2).wrapping_add(1000))),
        None
    );
    map.clear();
    assert_eq!(map.get_entry(s1), None);
    assert_eq!(map.get_entry(s2), None);
}

#[test]
fn test_serial_map_prune_monotonic() {
    let mut map = SerialMap::new();
    let client = ClientId(7);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;

    for s in 1..=threshold {
        map.insert_with_server_serial(s, client, SerialKind::PointerEnter, s + 10_000);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(
        map.get_for_client(Serial::from(1), client)
            .map(|e| e.host_serial),
        Some(10_001)
    );

    let last = threshold + 1;
    let ret = map.insert_with_server_serial(last, client, SerialKind::PointerEnter, last + 10_000);
    assert_eq!(ret, Serial::from(last));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = last - (prune_age - 1);
    let newest_pruned = last - prune_age;
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(oldest_kept + 10_000)
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(1)), None);
    assert_eq!(
        map.get_entry(Serial::from(last)).map(|e| e.host_serial),
        Some(last + 10_000)
    );

    for s in 1..=last {
        let expected = (last - s < prune_age).then_some(s + 10_000);
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            expected
        );
    }
}

#[test]
fn test_serial_map_prune_wraparound_at_zero() {
    let mut map = SerialMap::new();
    let client = ClientId(3);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let start = u32::MAX - (threshold - 1);

    for offset in 0..threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, client, SerialKind::TouchDown, offset);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(
        map.get_entry(Serial::from(start)).map(|e| e.host_serial),
        Some(0)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - 1)
    );

    // Wrapping past `u32::MAX` to `last_serial == 0` triggers prune.
    let ret = map.insert_with_server_serial(0, client, SerialKind::TouchDown, threshold);
    assert_eq!(ret, Serial::from(0));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = 0u32.wrapping_sub(prune_age - 1);
    let newest_pruned = 0u32.wrapping_sub(prune_age);
    assert_eq!(
        map.get_entry(Serial::from(0)).map(|e| e.host_serial),
        Some(threshold)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - 1)
    );
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(start)), None);

    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        let expected = (0u32.wrapping_sub(s) < prune_age).then_some(offset);
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            expected
        );
    }
}

#[test]
fn test_serial_map_prune_wraparound_post_zero_evicts_stale_pre_wrap() {
    let mut map = SerialMap::new();
    let client = ClientId(9);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let post_zero = 500u32;
    let start = post_zero.wrapping_sub(threshold);

    // Insert 2001 consecutive wrapping serials ending at `last_serial == 500`.
    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, client, SerialKind::KeyboardEnter, offset);
    }
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = post_zero.wrapping_sub(prune_age - 1);
    let newest_pruned = post_zero.wrapping_sub(prune_age);
    assert_eq!(
        map.get_entry(Serial::from(post_zero))
            .map(|e| e.host_serial),
        Some(threshold)
    );
    assert_eq!(
        map.get_entry(Serial::from(0)).map(|e| e.host_serial),
        Some(threshold - post_zero)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - post_zero - 1)
    );
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(start)), None);

    // Advance past `PRUNE_AGE` to trigger a second prune and confirm every
    // pre-wrap entry near `u32::MAX` is evicted.
    let second_last = post_zero + (threshold - prune_age) + 1;
    for s in (post_zero + 1)..=second_last {
        map.insert_with_server_serial(s, client, SerialKind::KeyboardEnter, s + 50_000);
    }
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get_entry(Serial::from(u32::MAX)), None);
    assert_eq!(map.get_entry(Serial::from(oldest_kept)), None);
    assert_eq!(map.get_entry(Serial::from(0)), None);
    assert_eq!(map.get_entry(Serial::from(second_last - prune_age)), None);
    for s in (second_last - (prune_age - 1))..=second_last {
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            Some(s + 50_000)
        );
    }
}

#[test]
fn test_serial_kind_classification() {
    assert!(SerialKind::PointerButtonPress.is_interactive_grab());
    assert!(SerialKind::TouchDown.is_interactive_grab());
    assert!(SerialKind::TabletToolDown.is_interactive_grab());
    assert!(!SerialKind::PointerEnter.is_interactive_grab());
    assert!(!SerialKind::KeyboardKey.is_interactive_grab());
    assert!(!SerialKind::PointerLeave.is_interactive_grab());
    assert!(SerialKind::KeyboardKey.is_popup_or_menu_grab());
    assert!(!SerialKind::PointerEnter.is_popup_or_menu_grab());
    assert!(!SerialKind::DataDeviceEnter.is_activation_input());
    assert!(!SerialKind::PointerLeave.is_activation_input());
    assert!(!SerialKind::KeyboardLeave.is_activation_input());
    assert!(!SerialKind::TabletPadLeave.is_activation_input());
    assert!(SerialKind::PointerEnter.is_activation_input());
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

#[test]
fn test_serial_map_insert_mapped_configure_serial() {
    let mut map = SerialMap::new();
    let c1 = ClientId(10);
    let c2 = ClientId(20);
    let server_serial = Serial::from(512);
    map.insert_mapped(server_serial, c1, SerialKind::Configure, 9001);

    assert_eq!(
        map.get_for_client(server_serial, c1),
        Some(SerialEntry {
            host_serial: 9001,
            client: c1,
            kind: SerialKind::Configure,
        })
    );
    assert_eq!(map.get_for_client(server_serial, c2), None);
    assert!(!SerialKind::Configure.is_interactive_grab());
    assert!(!SerialKind::Configure.is_popup_or_menu_grab());
}

#[test]
fn test_input_timestamp_rebaser_preserves_deltas_and_wraparound() {
    let mut rebaser = InputTimestampRebaser::new();
    // Anchor host=u32::MAX-10 to local=1000, ignoring subsequent local arrival jitter.
    assert_eq!(rebaser.rebase(u32::MAX - 10, 1_000), 1_000);
    assert_eq!(rebaser.rebase(u32::MAX, 50_000), 1_010);
    // Wraps across u32::MAX -> 0 cleanly (+1 ms).
    assert_eq!(rebaser.rebase(0, 99_999), 1_011);
    assert_eq!(rebaser.rebase(25, 100_000), 1_036);
}

#[test]
fn test_retry_eintr_retries_interrupted_and_propagates_other_errors() {
    let mut attempts = 0usize;
    let value = retry_eintr(|| {
        attempts += 1;
        if attempts < 3 {
            Err(io::Error::new(io::ErrorKind::Interrupted, "signal"))
        } else {
            Ok(42usize)
        }
    })
    .unwrap();
    assert_eq!((attempts, value), (3, 42));

    let err =
        retry_eintr::<()>(|| Err(io::Error::new(io::ErrorKind::BrokenPipe, "eof"))).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
}

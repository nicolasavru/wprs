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

use std::collections::HashSet;
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use calloop::EventLoop;

use super::*;

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let pid = process::id();
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("wprs-state-dir-{pid}-{id}-{tag}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("Failed to create temp dir {}: {err}", path.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_resolve_wprs_state_dir() {
    assert_eq!(
        resolve_wprs_state_dir(
            Some(OsStr::new("/var/lib/custom-state")),
            Some(Path::new("/home/alice")),
        ),
        Some(PathBuf::from("/var/lib/custom-state/wprs")),
    );
    // Relative XDG_STATE_HOME must be ignored per XDG Base Directory Spec.
    assert_eq!(
        resolve_wprs_state_dir(
            Some(OsStr::new("relative/state")),
            Some(Path::new("/home/alice")),
        ),
        Some(PathBuf::from("/home/alice/.local/state/wprs")),
    );
    assert_eq!(
        resolve_wprs_state_dir(Some(OsStr::new("")), Some(Path::new("/home/alice"))),
        Some(PathBuf::from("/home/alice/.local/state/wprs")),
    );
    assert_eq!(
        resolve_wprs_state_dir(None, Some(Path::new("/home/alice"))),
        Some(PathBuf::from("/home/alice/.local/state/wprs")),
    );
    assert_eq!(resolve_wprs_state_dir(None, None), None);
}

#[test]
fn test_id_128_hex_roundtrip_and_validation() {
    let id = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32,
        0x10,
    ];
    let hex = format_id_128_hex(id);
    assert_eq!(hex, "0123456789abcdeffedcba9876543210");
    assert_eq!(parse_id_128_hex(&hex), Some(id));
    assert_eq!(
        parse_id_128_hex(&format!("  {}\n", hex.to_ascii_uppercase())),
        Some(id)
    );
    assert_eq!(parse_id_128_hex("0123456789abcdef"), None);
    assert_eq!(parse_id_128_hex("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_load_or_create_host_id_persists_permissions_and_handles_errors() {
    let dir = TempTestDir::new("host-id");
    let state_dir = dir.path().join("nested/state");

    let id1 = load_or_create_host_id(Some(&state_dir));
    assert_ne!(id1, [0u8; 16]);

    let host_id_path = state_dir.join("host-id");
    let raw = fs::read_to_string(&host_id_path).expect("host-id file must exist");
    assert_eq!(raw.len(), 32);
    assert_eq!(raw, format_id_128_hex(id1));
    assert_eq!(
        fs::metadata(&state_dir).unwrap().permissions().mode() & 0o777,
        0o700,
    );
    assert_eq!(
        fs::metadata(&host_id_path).unwrap().permissions().mode() & 0o777,
        0o600,
    );

    // Reloading returns the exact same persistent host ID.
    let id2 = load_or_create_host_id(Some(&state_dir));
    assert_eq!(id2, id1);

    // Corrupt or all-zero host-id regenerates cleanly.
    fs::write(&host_id_path, "00000000000000000000000000000000").unwrap();
    let id3 = load_or_create_host_id(Some(&state_dir));
    assert_ne!(id3, [0u8; 16]);
    assert_eq!(load_or_create_host_id(Some(&state_dir)), id3);

    // Unreadable/unwritable state path falls back to an ephemeral non-zero ID
    // without panicking.
    let blocker = dir.path().join("file-blocker");
    fs::write(&blocker, b"not a dir").unwrap();
    let ephemeral = load_or_create_host_id(Some(&blocker));
    assert_ne!(ephemeral, [0u8; 16]);

    // `None` state_dir mints ephemeral IDs without touching disk.
    let eph_none = load_or_create_host_id(None);
    assert_ne!(eph_none, [0u8; 16]);
}

#[test]
fn test_i25_mint_random_id_128_uses_csprng_and_respects_avoid() {
    let mut seen = HashSet::new();
    let mut prev = [0u8; 16];
    for _ in 0..16 {
        let id = mint_random_id_128(prev);
        assert_ne!(id, [0u8; 16]);
        assert_ne!(id, prev);
        assert!(seen.insert(id), "CSPRNG must not repeat 128-bit IDs.");
        prev = id;
    }
}

#[test]
fn test_k7_async_slot_writer_coalesces_flushes_and_joins_on_drop() {
    let writes = Arc::new(Mutex::new(Vec::<u64>::new()));
    let writes_cb = Arc::clone(&writes);
    {
        let mut writer = DebouncedStateWriter::new(
            "test-slot-writer",
            Duration::from_millis(250),
            |dst: &mut u64, src: u64| *dst = src,
            move |value: u64| {
                writes_cb.lock().unwrap().push(value);
                Ok(())
            },
        );
        for v in 1..=8 {
            writer.submit_direct(v);
        }
        writer.flush_now();
        assert_eq!(*writes.lock().unwrap().last().unwrap(), 8);

        // Final submission is flushed durably by `Drop`.
        writer.submit_direct(42);
    }
    assert_eq!(*writes.lock().unwrap().last().unwrap(), 42);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_k7_calloop_debounced_writer_coalesces_burst_and_flushes_on_drop() {
    struct LoopState {
        writer: DebouncedStateWriter<Vec<u8>>,
    }

    let dir = TempTestDir::new("k7-debounce");
    let target_path = dir.path().join("state.json");
    let write_count = Arc::new(AtomicUsize::new(0));
    let write_count_cb = Arc::clone(&write_count);
    let target_path_cb = target_path.clone();

    let mut event_loop: EventLoop<LoopState> = EventLoop::try_new().unwrap();
    let lh = event_loop.handle();
    let mut state = LoopState {
        writer: DebouncedStateWriter::new(
            "test-debounce-io",
            Duration::from_millis(60),
            |dst: &mut Vec<u8>, src: Vec<u8>| *dst = src,
            move |bytes: Vec<u8>| {
                write_count_cb.fetch_add(1, Ordering::SeqCst);
                write_private_file_atomic(&target_path_cb, &bytes)
            },
        ),
    };

    // Burst of 50 rapid mutations must return immediately and coalesce into
    // <= 2 atomic disk writes once the debounce timer fires.
    let burst_start = Instant::now();
    for i in 0u32..50 {
        state.writer.schedule(
            &lh,
            format!("{{\"seq\":{i}}}").into_bytes(),
            |s, timer_gen| s.writer.on_debounce_timer(timer_gen),
        );
    }
    assert!(
        burst_start.elapsed() < Duration::from_millis(50),
        "schedule() must not block calloop.",
    );
    assert_eq!(write_count.load(Ordering::SeqCst), 0);

    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        event_loop
            .dispatch(Some(Duration::from_millis(15)), &mut state)
            .unwrap();
        if write_count.load(Ordering::SeqCst) > 0 {
            break;
        }
    }
    state.writer.flush_now();
    let writes_after_burst = write_count.load(Ordering::SeqCst);
    assert!(
        (1..=2).contains(&writes_after_burst),
        "Expected 50 rapid mutations to coalesce into <= 2 writes, got {writes_after_burst}.",
    );
    assert_eq!(fs::read_to_string(&target_path).unwrap(), "{\"seq\":49}");

    // A final staged write not yet fired by the timer MUST be flushed durably
    // on `Drop`.
    state
        .writer
        .schedule(&lh, b"{\"seq\":999}".to_vec(), |s, timer_gen| {
            s.writer.on_debounce_timer(timer_gen);
        });
    drop(state);
    assert_eq!(fs::read_to_string(&target_path).unwrap(), "{\"seq\":999}");
}

#[test]
fn test_app_session_key_formatting_and_validation() {
    let sid = "0123456789abcdeffedcba9876543210";
    assert!(is_valid_app_session_id(sid));
    assert!(!is_valid_app_session_id("00000000000000000000000000000000"));
    assert!(!is_valid_app_session_id("0123456789ABCDEFFEDCBA9876543210"));
    assert!(!is_valid_app_session_id("0123456789abcdef"));

    // Names containing `:` remain unambiguous because `session_id` is fixed-width hex.
    let key = format_app_session_key(sid, "profile:1:main");
    assert_eq!(key, "app:0123456789abcdeffedcba9876543210:profile:1:main");
    assert!(is_app_session_key(&key));
    assert!(is_valid_session_string(&key));
    assert!(!is_app_session_key(
        "surf:0123456789abcdeffedcba9876543210:1"
    ));
    assert!(!is_app_session_key(""));

    assert!(!is_valid_app_toplevel_name(sid, ""));
    assert!(!is_valid_app_toplevel_name(sid, "bad\0name"));

    let max_name_len = MAX_SESSION_STRING_LEN - APP_SESSION_KEY_PREFIX.len() - sid.len() - 1;
    let exact_max = "x".repeat(max_name_len);
    assert!(is_valid_app_toplevel_name(sid, &exact_max));
    assert_eq!(
        format_app_session_key(sid, &exact_max).len(),
        MAX_SESSION_STRING_LEN
    );
    let too_long = "x".repeat(max_name_len + 1);
    assert!(!is_valid_app_toplevel_name(sid, &too_long));
}

#[test]
fn test_resolve_runtime_dir_uses_absolute_xdg_or_private_uid_fallback() {
    let tmp = Path::new("/tmp");
    assert_eq!(
        resolve_runtime_dir(Some(OsStr::new("/run/user/1000")), tmp, 1000),
        PathBuf::from("/run/user/1000"),
    );
    // Relative or empty XDG_RUNTIME_DIR must fall back to private UID-scoped dir.
    assert_eq!(
        resolve_runtime_dir(Some(OsStr::new("relative/runtime")), tmp, 1000),
        PathBuf::from("/tmp/wprs-1000"),
    );
    assert_eq!(
        resolve_runtime_dir(Some(OsStr::new("")), tmp, 42),
        PathBuf::from("/tmp/wprs-42"),
    );
    assert_eq!(
        resolve_runtime_dir(None, tmp, 42),
        PathBuf::from("/tmp/wprs-42"),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ensure_private_dir_0700_enforces_mode_and_rejects_symlinks_and_files() {
    let root = TempTestDir::new("priv-dir");

    // 1. Creates missing nested directory with mode 0o700.
    let nested = root.path().join("sub/wprs-runtime");
    ensure_private_dir_0700(&nested).unwrap();
    assert_eq!(
        fs::symlink_metadata(&nested).unwrap().permissions().mode() & 0o777,
        0o700,
    );

    // 2. Tightens an overly permissive existing directory owned by euid.
    let loose = root.path().join("loose");
    fs::create_dir(&loose).unwrap();
    fs::set_permissions(&loose, fs::Permissions::from_mode(0o755)).unwrap();
    ensure_private_dir_0700(&loose).unwrap();
    assert_eq!(
        fs::symlink_metadata(&loose).unwrap().permissions().mode() & 0o777,
        0o700,
    );

    // 3. Refuses a symlink pointing to a directory without modifying the target.
    let target = root.path().join("target");
    fs::create_dir(&target).unwrap();
    fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
    let link = root.path().join("link-dir");
    symlink(&target, &link).unwrap();
    let err = ensure_private_dir_0700(&link).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    assert_eq!(
        fs::symlink_metadata(&target).unwrap().permissions().mode() & 0o777,
        0o755,
    );

    // 4. Refuses a regular file.
    let file = root.path().join("not-a-dir");
    fs::write(&file, b"x").unwrap();
    let err = ensure_private_dir_0700(&file).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
}

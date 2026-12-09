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
use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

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
fn test_resolve_runtime_dir_linux_and_macos() {
    // Non-empty XDG_RUNTIME_DIR wins on both Linux and macOS.
    assert_eq!(
        resolve_runtime_dir(
            Some(OsStr::new("/run/user/1000")),
            Path::new("/tmp"),
            1000,
            false,
        ),
        PathBuf::from("/run/user/1000"),
    );
    assert_eq!(
        resolve_runtime_dir(
            Some(OsStr::new("/custom/runtime")),
            Path::new("/var/folders/ab/cd/T"),
            501,
            true,
        ),
        PathBuf::from("/custom/runtime"),
    );

    // Unset or empty XDG_RUNTIME_DIR falls back to `<temp_dir>/wprs-<uid>` on
    // macOS and `temp_dir` on Linux.
    for missing in [None, Some(OsStr::new(""))] {
        assert_eq!(
            resolve_runtime_dir(missing, Path::new("/var/folders/ab/cd/T"), 501, true),
            PathBuf::from("/var/folders/ab/cd/T/wprs-501"),
        );
        assert_eq!(
            resolve_runtime_dir(missing, Path::new("/tmp"), 1000, false),
            PathBuf::from("/tmp"),
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ensure_private_dir_0700_creates_tightens_and_rejects_symlinks() {
    let dir = TempTestDir::new("private-runtime");
    let target = dir.path().join("nested/wprs-501");

    ensure_private_dir_0700(&target).unwrap();
    assert_eq!(
        fs::metadata(&target).unwrap().permissions().mode() & 0o777,
        0o700,
    );

    // Widened permissions are tightened back to 0o700.
    fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
    ensure_private_dir_0700(&target).unwrap();
    assert_eq!(
        fs::metadata(&target).unwrap().permissions().mode() & 0o777,
        0o700,
    );

    // Symlinked target is refused.
    let link_path = dir.path().join("link-runtime");
    std::os::unix::fs::symlink(&target, &link_path).unwrap();
    assert!(ensure_private_dir_0700(&link_path).is_err());

    // Regular file target is refused.
    let file_path = dir.path().join("file-runtime");
    fs::write(&file_path, b"x").unwrap();
    assert!(ensure_private_dir_0700(&file_path).is_err());
}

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

use std::os::fd::IntoRawFd;
use std::os::unix::fs::symlink;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::*;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    #[cfg(target_os = "macos")]
    let base = PathBuf::from("/tmp");
    #[cfg(not(target_os = "macos"))]
    let base = env::temp_dir();
    let dir = base.join(format!(
        "af-sys-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn resolve_default_socket_path_prefers_xdg_runtime_dir_and_scopes_fallback_by_uid() {
    assert_eq!(
        resolve_default_socket_path(Some(OsStr::new("/run/user/1000")), Path::new("/tmp"), 1000),
        PathBuf::from("/run/user/1000/audiofwd.sock"),
    );
    assert_eq!(
        resolve_default_socket_path(Some(OsStr::new("")), Path::new("/tmp"), 1000),
        PathBuf::from("/tmp/audiofwd-1000/audiofwd.sock"),
    );
    assert_eq!(
        resolve_default_socket_path(None, Path::new("/tmp"), 1234),
        PathBuf::from("/tmp/audiofwd-1234/audiofwd.sock"),
    );
}

#[test]
fn parse_systemd_listen_fd_cases() {
    assert_eq!(parse_systemd_listen_fd(None, Some("1"), 42).unwrap(), None);
    assert_eq!(
        parse_systemd_listen_fd(Some("99"), Some("1"), 42).unwrap(),
        None,
    );
    assert_eq!(parse_systemd_listen_fd(Some("42"), None, 42).unwrap(), None);
    assert_eq!(
        parse_systemd_listen_fd(Some("42"), Some("0"), 42).unwrap(),
        None,
    );
    assert_eq!(
        parse_systemd_listen_fd(Some("42"), Some("1"), 42).unwrap(),
        Some(SD_LISTEN_FDS_START),
    );
    assert!(parse_systemd_listen_fd(Some("42"), Some("2"), 42).is_err());
    assert!(parse_systemd_listen_fd(Some("bad"), Some("1"), 42).is_err());
    assert!(parse_systemd_listen_fd(Some("42"), Some("bad"), 42).is_err());
}

#[cfg_attr(miri, ignore)]
#[test]
fn bind_unix_socket_sets_mode_and_inode_safe_cleanup() {
    let dir = temp_dir("bind");
    let sock_path = dir.join("audiofwd.sock");

    {
        let (_listener, _guard) = bind_unix_socket(&sock_path, 0o600).unwrap();
        let mode = fs::symlink_metadata(&sock_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        assert!(bind_unix_socket(&sock_path, 0o600).is_err());
    }
    assert!(!sock_path.exists());

    // Guard must NOT unlink a replacement file with a different inode.
    let (_listener, guard) = bind_unix_socket(&sock_path, 0o600).unwrap();
    fs::remove_file(&sock_path).unwrap();
    fs::write(&sock_path, b"replacement").unwrap();
    drop(guard);
    assert!(sock_path.exists());

    // Refuses to overwrite a non-socket file.
    assert!(bind_unix_socket(&sock_path, 0o600).is_err());

    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn bind_unix_socket_removes_stale_socket() {
    let dir = temp_dir("stale");
    let sock_path = dir.join("stale.sock");

    let stale = UnixListener::bind(&sock_path).unwrap();
    drop(stale);
    assert!(sock_path.exists());

    let (_listener, guard) = bind_unix_socket(&sock_path, 0o600).unwrap();
    let mode = fs::symlink_metadata(&sock_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    drop(guard);
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn ensure_private_dir_tightens_mode_and_rejects_symlinks() {
    let dir = temp_dir("priv");
    let sub = dir.join("sub");
    let euid = nix::unistd::geteuid().as_raw();
    fs::create_dir(&sub).unwrap();
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o755)).unwrap();

    ensure_private_dir(&sub, euid).unwrap();
    let mode = fs::symlink_metadata(&sub).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700);

    let link = dir.join("link");
    symlink(&sub, &link).unwrap();
    assert!(ensure_private_dir(&link, euid).is_err());

    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn send_notify_delivers_ready_and_stopping_messages() {
    let dir = temp_dir("notify");
    let sock_path = dir.join("notify.sock");
    let receiver = UnixDatagram::bind(&sock_path).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();

    send_notify_to(sock_path.as_os_str(), "READY=1");
    let mut buf = [0u8; 64];
    let n = receiver.recv(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"READY=1\n");

    send_notify_to(sock_path.as_os_str(), "STOPPING=1");
    let n = receiver.recv(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"STOPPING=1\n");

    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn adopt_listening_unix_fd_accepts_listener_and_rejects_stream() {
    let dir = temp_dir("adopt");
    let sock_path = dir.join("adopt.sock");

    let listener = UnixListener::bind(&sock_path).unwrap();
    let raw_fd = listener.into_raw_fd();
    // SAFETY: `listener` transferred exclusive ownership of `raw_fd` via
    // `into_raw_fd`, and no other thread touches `raw_fd`.
    let adopted = unsafe { adopt_listening_unix_fd(raw_fd) }.unwrap();
    let client = UnixStream::connect(&sock_path).unwrap();
    let (accepted, _) = adopted.accept().unwrap();
    let (pair_a, _pair_b) = UnixStream::pair().unwrap();

    // Connected client/accepted streams and unnamed socketpairs must all be
    // rejected without closing the caller's descriptor.
    for stream in [client, accepted, pair_a] {
        let raw_stream_fd = stream.into_raw_fd();
        // SAFETY: `stream` transferred exclusive ownership of `raw_stream_fd`,
        // and rejection leaves ownership with us so we drop it cleanly below.
        let res = unsafe { adopt_listening_unix_fd(raw_stream_fd) };
        assert!(res.is_err());
        // SAFETY: `adopt_listening_unix_fd` failed before calling `from_raw_fd`,
        // so `raw_stream_fd` is still open and exclusively owned here.
        drop(unsafe { OwnedFd::from_raw_fd(raw_stream_fd) });
    }

    fs::remove_dir_all(&dir).unwrap();
}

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

use super::*;

#[test]
fn parse_systemd_listen_fd_validates_pid_and_count() {
    assert_eq!(parse_systemd_listen_fd(None, None, 100).unwrap(), None);
    assert_eq!(
        parse_systemd_listen_fd(Some("99"), Some("1"), 100).unwrap(),
        None
    );
    assert_eq!(
        parse_systemd_listen_fd(Some("100"), Some("0"), 100).unwrap(),
        None
    );
    assert_eq!(
        parse_systemd_listen_fd(Some("100"), Some("1"), 100).unwrap(),
        Some(SD_LISTEN_FDS_START)
    );
    assert!(parse_systemd_listen_fd(Some("100"), Some("2"), 100).is_err());
    assert!(parse_systemd_listen_fd(Some("bad"), Some("1"), 100).is_err());
    assert!(parse_systemd_listen_fd(Some("100"), Some("bad"), 100).is_err());
}

#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn adopt_listening_unix_fd_validates_and_preserves_socket_file() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-sd-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock_path = dir.join("systemd.sock");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let raw_fd = listener.into_raw_fd();
    assert!(raw_fd >= SD_LISTEN_FDS_START);

    // SAFETY: `raw_fd` was just converted via `into_raw_fd()` and is unowned.
    let adopted = unsafe { adopt_listening_unix_fd(raw_fd) }.unwrap();
    drop(adopted);

    // Systemd-owned socket path must NOT be unlinked when the adopted listener drops.
    assert!(sock_path.exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn bind_control_socket_sets_mode_and_unlinks_only_matching_inode() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-bind-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock_path = dir.join("session.sock");

    let (listener, guard) = bind_control_socket(&sock_path, 0o600, None).unwrap();
    let mode = fs::symlink_metadata(&sock_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    // Refuses to bind while live listener exists.
    assert!(bind_control_socket(&sock_path, 0o600, None).is_err());

    // Dropping listener + guard unlinks our socket cleanly.
    drop(listener);
    drop(guard);
    assert!(!sock_path.exists());

    // Refuses to overwrite a regular file.
    let reg = dir.join("regular");
    fs::write(&reg, b"keep").unwrap();
    assert!(bind_control_socket(&reg, 0o600, None).is_err());
    assert_eq!(fs::read(&reg).unwrap(), b"keep");

    // Inode check protects a replaced path on drop (create replacement before
    // renaming so the filesystem allocates a distinct inode).
    let (l2, g2) = bind_control_socket(&sock_path, 0o660, None).unwrap();
    let replacement = dir.join("replacement-inode");
    fs::write(&replacement, b"new-inode").unwrap();
    fs::rename(&replacement, &sock_path).unwrap();
    drop(l2);
    drop(g2);
    assert_eq!(fs::read(&sock_path).unwrap(), b"new-inode");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn send_sd_notify_to_delivers_stopping_datagram() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-notify-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock_path = dir.join("notify.sock");
    let sock = UnixDatagram::bind(&sock_path).unwrap();
    sock.set_read_timeout(Some(std::time::Duration::from_secs(2)))
        .unwrap();

    send_sd_notify_to(sock_path.as_os_str(), "STOPPING=1\n");
    let mut buf = [0u8; 64];
    let n = sock.recv(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"STOPPING=1\n");
    let _ = fs::remove_dir_all(&dir);
}

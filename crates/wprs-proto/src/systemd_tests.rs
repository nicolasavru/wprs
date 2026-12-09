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

use std::path::PathBuf;
use std::process;

use super::*;

#[test]
fn test_parse_listen_fds_env_cases() {
    // Unset LISTEN_PID -> empty.
    assert_eq!(
        parse_listen_fds_env(&SystemdEnv::default(), 42).unwrap(),
        vec![]
    );

    // Mismatched LISTEN_PID -> ignored even when LISTEN_FDS is populated.
    let wrong_pid = SystemdEnv {
        listen_pid: Some("99".to_string()),
        listen_fds: Some("2".to_string()),
        listen_fdnames: Some("wprs:wayland".to_string()),
        ..SystemdEnv::default()
    };
    assert_eq!(parse_listen_fds_env(&wrong_pid, 42).unwrap(), vec![]);

    // Invalid LISTEN_PID fails loudly.
    let bad_pid = SystemdEnv {
        listen_pid: Some("not-a-pid".to_string()),
        listen_fds: Some("1".to_string()),
        ..SystemdEnv::default()
    };
    assert!(parse_listen_fds_env(&bad_pid, 42).is_err());

    // Matching PID with unset or zero LISTEN_FDS -> empty.
    for fds in [None, Some(String::new()), Some("0".to_string())] {
        let env = SystemdEnv {
            listen_pid: Some("42".to_string()),
            listen_fds: fds,
            ..SystemdEnv::default()
        };
        assert_eq!(parse_listen_fds_env(&env, 42).unwrap(), vec![]);
    }

    // Invalid or oversized LISTEN_FDS fails loudly.
    for bad_fds in ["-1", "abc", "65", "999999999999999999999999"] {
        let env = SystemdEnv {
            listen_pid: Some("42".to_string()),
            listen_fds: Some(bad_fds.to_string()),
            ..SystemdEnv::default()
        };
        assert!(
            parse_listen_fds_env(&env, 42).is_err(),
            "expected error for LISTEN_FDS={bad_fds:?}"
        );
    }

    // Valid unnamed single fd.
    let single_unnamed = SystemdEnv {
        listen_pid: Some("42".to_string()),
        listen_fds: Some("1".to_string()),
        ..SystemdEnv::default()
    };
    assert_eq!(
        parse_listen_fds_env(&single_unnamed, 42).unwrap(),
        vec![(3, None)]
    );

    // Valid named dual fds (and empty entry inside `:` list).
    let dual_named = SystemdEnv {
        listen_pid: Some("42".to_string()),
        listen_fds: Some("2".to_string()),
        listen_fdnames: Some("wprs:wayland".to_string()),
        ..SystemdEnv::default()
    };
    assert_eq!(
        parse_listen_fds_env(&dual_named, 42).unwrap(),
        vec![
            (3, Some("wprs".to_string())),
            (4, Some("wayland".to_string()))
        ]
    );

    let dual_partial = SystemdEnv {
        listen_pid: Some("42".to_string()),
        listen_fds: Some("2".to_string()),
        listen_fdnames: Some("wprs:".to_string()),
        ..SystemdEnv::default()
    };
    assert_eq!(
        parse_listen_fds_env(&dual_partial, 42).unwrap(),
        vec![(3, Some("wprs".to_string())), (4, None)]
    );

    // Mismatched LISTEN_FDNAMES count fails loudly.
    for (fds, names) in [("2", "wprs"), ("1", "wprs:wayland"), ("2", "a:b:c")] {
        let env = SystemdEnv {
            listen_pid: Some("42".to_string()),
            listen_fds: Some(fds.to_string()),
            listen_fdnames: Some(names.to_string()),
            ..SystemdEnv::default()
        };
        assert!(
            parse_listen_fds_env(&env, 42).is_err(),
            "expected error for LISTEN_FDS={fds}, LISTEN_FDNAMES={names:?}"
        );
    }
}

#[test]
fn test_classify_listen_fds_cases() {
    // Empty inputs and --wayland-fd only.
    assert_eq!(
        classify_listen_fds(&[], None).unwrap(),
        ResolvedListenFds::default()
    );
    assert_eq!(
        classify_listen_fds(&[], Some(5)).unwrap(),
        ResolvedListenFds {
            transport_fd: None,
            wayland_fd: Some(5),
        }
    );
    for bad_fd in [-1, 0, 1, 2] {
        assert!(classify_listen_fds(&[], Some(bad_fd)).is_err());
    }

    // Single unnamed, generic unit name, or explicit transport aliases.
    for name in [
        None,
        Some(""),
        Some("unknown"),
        Some("wprsd.socket"),
        Some("wprs"),
        Some("wprsd"),
        Some("transport"),
    ] {
        assert_eq!(
            classify_listen_fds(&[(3, name.map(str::to_string))], None).unwrap(),
            ResolvedListenFds {
                transport_fd: Some(3),
                wayland_fd: None,
            },
            "name={name:?}"
        );
    }

    // Single explicit Wayland aliases.
    for name in ["wayland", "wayland-display"] {
        assert_eq!(
            classify_listen_fds(&[(3, Some(name.to_string()))], None).unwrap(),
            ResolvedListenFds {
                transport_fd: None,
                wayland_fd: Some(3),
            },
            "name={name:?}"
        );
    }

    // Single unrecognized non-default name fails loudly.
    assert!(classify_listen_fds(&[(3, Some("control".to_string()))], None).is_err());

    // Two named sockets in either order.
    assert_eq!(
        classify_listen_fds(
            &[
                (3, Some("wprs".to_string())),
                (4, Some("wayland".to_string())),
            ],
            None
        )
        .unwrap(),
        ResolvedListenFds {
            transport_fd: Some(3),
            wayland_fd: Some(4),
        }
    );
    assert_eq!(
        classify_listen_fds(
            &[
                (3, Some("wayland-display".to_string())),
                (4, Some("transport".to_string())),
            ],
            None
        )
        .unwrap(),
        ResolvedListenFds {
            transport_fd: Some(4),
            wayland_fd: Some(3),
        }
    );

    // Two unnamed sockets fail loudly with actionable FileDescriptorName guidance.
    let unnamed_two_err = classify_listen_fds(&[(3, None), (4, None)], None)
        .unwrap_err()
        .to_string();
    assert!(
        unnamed_two_err.contains("FileDescriptorName=wprs")
            && unnamed_two_err.contains("FileDescriptorName=wayland"),
        "unexpected error: {unnamed_two_err}"
    );

    // Two generic `.socket` unit names without FileDescriptorName fail loudly.
    assert!(
        classify_listen_fds(
            &[
                (3, Some("wprsd.socket".to_string())),
                (4, Some("wprsd-wayland.socket".to_string())),
            ],
            None
        )
        .is_err()
    );

    // Duplicate roles fail loudly.
    assert!(
        classify_listen_fds(
            &[
                (3, Some("wprs".to_string())),
                (4, Some("wprsd".to_string())),
            ],
            None
        )
        .is_err()
    );
    assert!(
        classify_listen_fds(
            &[
                (3, Some("wayland".to_string())),
                (4, Some("wayland-display".to_string())),
            ],
            None
        )
        .is_err()
    );

    // Combining socket-activated transport fd 3 with disjoint --wayland-fd 4 works.
    assert_eq!(
        classify_listen_fds(&[(3, Some("wprs".to_string()))], Some(4)).unwrap(),
        ResolvedListenFds {
            transport_fd: Some(3),
            wayland_fd: Some(4),
        }
    );

    // Colliding fd number or conflicting Wayland sources fail loudly.
    assert!(classify_listen_fds(&[(3, Some("wprs".to_string()))], Some(3)).is_err());
    assert!(classify_listen_fds(&[(3, Some("wayland".to_string()))], Some(4)).is_err());
}

#[test]
fn test_watchdog_interval_cases() {
    assert_eq!(watchdog_interval(None, None, 100), None);
    assert_eq!(watchdog_interval(Some(""), None, 100), None);
    assert_eq!(watchdog_interval(Some("0"), None, 100), None);
    assert_eq!(watchdog_interval(Some("not-a-number"), None, 100), None);
    assert_eq!(watchdog_interval(Some("-500"), None, 100), None);

    // Half of WATCHDOG_USEC when WATCHDOG_PID is unset or matches.
    assert_eq!(
        watchdog_interval(Some("30000000"), None, 100),
        Some(Duration::from_secs(15))
    );
    assert_eq!(
        watchdog_interval(Some("30000000"), Some(""), 100),
        Some(Duration::from_secs(15))
    );
    assert_eq!(
        watchdog_interval(Some("30000000"), Some("100"), 100),
        Some(Duration::from_secs(15))
    );
    assert_eq!(
        watchdog_interval(Some("400000"), Some("100"), 100),
        Some(Duration::from_millis(200))
    );

    // Minimum clamp at 100 ms.
    assert_eq!(
        watchdog_interval(Some("200000"), None, 100),
        Some(MIN_WATCHDOG_INTERVAL)
    );
    assert_eq!(
        watchdog_interval(Some("1000"), None, 100),
        Some(MIN_WATCHDOG_INTERVAL)
    );
    assert_eq!(
        watchdog_interval(Some("1"), None, 100),
        Some(MIN_WATCHDOG_INTERVAL)
    );

    // Mismatched or invalid WATCHDOG_PID disables watchdog.
    assert_eq!(watchdog_interval(Some("30000000"), Some("200"), 100), None);
    assert_eq!(watchdog_interval(Some("30000000"), Some("bad"), 100), None);
}

#[test]
fn test_format_notify_payloads() {
    assert_eq!(
        format_ready_payload(STATUS_DETACHED),
        "READY=1\nSTATUS=Listening (detached)"
    );
    assert_eq!(format_ready_payload(""), "READY=1");
    assert_eq!(
        format_ready_payload("line1\nSTOPPING=1\r\nline2"),
        "READY=1\nSTATUS=line1 STOPPING=1  line2"
    );
    assert_eq!(
        format_status_payload(STATUS_ATTACHED),
        "STATUS=Client attached"
    );
    assert_eq!(format_status_payload("a\nb\rc"), "STATUS=a b c");
}

#[test]
fn test_derive_wayland_display() {
    let runtime = Path::new("/run/user/1000");
    assert_eq!(
        derive_wayland_display(None, Some(runtime), "wprs-0"),
        "wprs-0"
    );
    assert_eq!(
        derive_wayland_display(
            Some(Path::new("/run/user/1000/wprs-wayland")),
            Some(runtime),
            "wprs-0"
        ),
        "wprs-wayland"
    );
    assert_eq!(
        derive_wayland_display(
            Some(Path::new("/run/user/1000/nested/wprs-0")),
            Some(runtime),
            "wprs-0"
        ),
        "/run/user/1000/nested/wprs-0"
    );
    assert_eq!(
        derive_wayland_display(Some(Path::new("/tmp/custom-wl")), Some(runtime), "wprs-0"),
        "/tmp/custom-wl"
    );
    assert_eq!(
        derive_wayland_display(Some(Path::new("/tmp/custom-wl")), None, "wprs-0"),
        "/tmp/custom-wl"
    );
    assert_eq!(
        derive_wayland_display(Some(Path::new("relative-sock")), Some(runtime), "wprs-0"),
        "wprs-0"
    );
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let pid = process::id();
    // Keep Unix socket paths below macOS's 103-byte `sun_path` limit when `$TMPDIR` is long.
    #[cfg(target_os = "macos")]
    let base = PathBuf::from("/tmp");
    #[cfg(not(target_os = "macos"))]
    let base = env::temp_dir();
    loop {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("wprs-sd-{pid}-{id}-{tag}"));
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
                    .expect("Failed to chmod temp dir.");
                return dir;
            },
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => panic!("Failed to create temp dir {}: {err}", dir.display()),
        }
    }
}

fn recv_datagram_str(sock: &UnixDatagram) -> String {
    let mut buf = [0u8; 512];
    let n = sock
        .recv(&mut buf)
        .expect("Failed to receive sd_notify datagram.");
    String::from_utf8(buf[..n].to_vec()).expect("sd_notify datagram must be valid UTF-8.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_systemd_notifier_filesystem_and_abstract_sockets() {
    let dir = unique_temp_dir("notify");

    // 1. Filesystem NOTIFY_SOCKET.
    let sock_path = dir.join("notify.sock");
    let receiver = UnixDatagram::bind(&sock_path).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();

    let env = SystemdEnv {
        notify_socket: Some(sock_path.as_os_str().to_os_string()),
        watchdog_usec: Some("400000".to_string()),
        watchdog_pid: Some("1234".to_string()),
        ..SystemdEnv::default()
    };
    let notifier = SystemdNotifier::from_env(&env, 1234);
    assert!(notifier.is_enabled());
    assert_eq!(
        notifier.watchdog_interval(),
        Some(Duration::from_millis(200))
    );

    assert!(notifier.notify_ready(STATUS_DETACHED));
    assert_eq!(
        recv_datagram_str(&receiver),
        "READY=1\nSTATUS=Listening (detached)"
    );
    assert!(notifier.notify_status(STATUS_ATTACHED));
    assert_eq!(recv_datagram_str(&receiver), "STATUS=Client attached");
    assert!(notifier.notify_watchdog());
    assert_eq!(recv_datagram_str(&receiver), "WATCHDOG=1");
    assert!(notifier.notify_stopping());
    assert_eq!(recv_datagram_str(&receiver), "STOPPING=1");

    // Unreachable receiver degrades gracefully without panicking.
    drop(receiver);
    _ = std::fs::remove_file(&sock_path);
    assert!(!notifier.notify_watchdog());

    // 2. Linux abstract namespace `@...` NOTIFY_SOCKET.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let abstract_name = format!(
            "wprs-test-notify-{}-{}",
            process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let abstract_addr = SocketAddr::from_abstract_name(abstract_name.as_bytes()).unwrap();
        let abstract_receiver = UnixDatagram::bind_addr(&abstract_addr).unwrap();
        abstract_receiver
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();

        let abstract_env_val = OsString::from(format!("@{abstract_name}"));
        let abstract_notifier = SystemdNotifier::try_new(&abstract_env_val, None).unwrap();
        assert!(abstract_notifier.is_enabled());
        assert_eq!(abstract_notifier.watchdog_interval(), None);

        assert!(abstract_notifier.notify_ready(STATUS_DETACHED));
        assert_eq!(
            recv_datagram_str(&abstract_receiver),
            "READY=1\nSTATUS=Listening (detached)"
        );
        assert!(abstract_notifier.notify_status(STATUS_ATTACHED));
        assert_eq!(
            recv_datagram_str(&abstract_receiver),
            "STATUS=Client attached"
        );
        assert!(abstract_notifier.notify_watchdog());
        assert_eq!(recv_datagram_str(&abstract_receiver), "WATCHDOG=1");
        assert!(abstract_notifier.notify_stopping());
        assert_eq!(recv_datagram_str(&abstract_receiver), "STOPPING=1");
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        assert!(SystemdNotifier::try_new(OsStr::new("@wprs-unsupported"), None).is_err());
    }

    // 3. Invalid NOTIFY_SOCKET values fail strict `try_new` and disable `from_env`.
    for bad in ["", "@", "relative/notify.sock"] {
        assert!(SystemdNotifier::try_new(OsStr::new(bad), None).is_err());
        let bad_env = SystemdEnv {
            notify_socket: Some(OsString::from(bad)),
            watchdog_usec: Some("200000".to_string()),
            ..SystemdEnv::default()
        };
        let disabled = SystemdNotifier::from_env(&bad_env, 1234);
        assert!(!disabled.is_enabled());
        assert_eq!(disabled.watchdog_interval(), None);
        assert!(!disabled.notify_ready(STATUS_DETACHED));
    }

    _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_validate_and_prepare_inherited_listener() {
    use std::fs::File;
    use std::net::TcpListener;
    use std::os::fd::IntoRawFd;

    let dir = unique_temp_dir("validate");
    let sock_path = dir.join("listen.sock");
    let listener = UnixListener::bind(&sock_path).unwrap();

    // Clear FD_CLOEXEC explicitly so we verify `prepare_inherited_listener` sets it.
    fcntl::fcntl(&listener, FcntlArg::F_SETFD(FdFlag::empty())).unwrap();
    let flags_before =
        FdFlag::from_bits_truncate(fcntl::fcntl(&listener, FcntlArg::F_GETFD).unwrap());
    assert!(!flags_before.contains(FdFlag::FD_CLOEXEC));

    let owned_fd: OwnedFd = listener.into();
    let adopted = prepare_inherited_listener(owned_fd).unwrap();
    assert_eq!(adopted.bound_path.as_deref(), Some(sock_path.as_path()));

    let flags_after =
        FdFlag::from_bits_truncate(fcntl::fcntl(&adopted.listener, FcntlArg::F_GETFD).unwrap());
    assert!(flags_after.contains(FdFlag::FD_CLOEXEC));

    // Reject non-listening AF_UNIX stream (UnixStream::pair).
    let (stream_a, _stream_b) = UnixStream::pair().unwrap();
    assert!(validate_listening_unix_socket(stream_a.as_fd()).is_err());

    // Reject AF_UNIX datagram socket.
    let dgram = UnixDatagram::unbound().unwrap();
    assert!(validate_listening_unix_socket(dgram.as_fd()).is_err());

    // Reject non-AF_UNIX listening TCP socket.
    let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
    assert!(validate_listening_unix_socket(tcp.as_fd()).is_err());

    // Reject regular file.
    let reg_file = File::create(dir.join("regular.txt")).unwrap();
    assert!(validate_listening_unix_socket(reg_file.as_fd()).is_err());

    // Reject raw fds < SD_LISTEN_FDS_START without touching stdio.
    for bad_fd in [-1, 0, 1, 2] {
        // SAFETY: `bad_fd < SD_LISTEN_FDS_START` returns early before borrowing.
        assert!(unsafe { validate_raw_listening_socket(bad_fd) }.is_err());
    }

    // Reject a closed raw fd cleanly.
    let closed_fd = {
        let tmp_listener = UnixListener::bind(dir.join("ephemeral.sock")).unwrap();
        let raw = tmp_listener.as_raw_fd();
        drop(tmp_listener);
        raw
    };
    // SAFETY: `closed_fd` was just closed above and is only probed via `getsockname`.
    assert!(unsafe { validate_raw_listening_socket(closed_fd) }.is_err());

    // `activate_from_env` with `--wayland-fd` adopts a real listener fd and sets FD_CLOEXEC.
    let wl_path = dir.join("wayland.sock");
    let wl_listener = UnixListener::bind(&wl_path).unwrap();
    fcntl::fcntl(&wl_listener, FcntlArg::F_SETFD(FdFlag::empty())).unwrap();
    let wl_raw = wl_listener.into_raw_fd();
    // SAFETY: `wl_raw` was transferred out of `wl_listener` via `into_raw_fd` and
    // has no other owner in this process; `SystemdEnv::default()` references no other fds.
    let activation = unsafe { activate_from_env(&SystemdEnv::default(), Some(wl_raw)) }.unwrap();
    assert!(activation.transport_listener.is_none());
    let adopted_wl = activation.wayland_listener.unwrap();
    assert_eq!(adopted_wl.bound_path.as_deref(), Some(wl_path.as_path()));
    let wl_flags =
        FdFlag::from_bits_truncate(fcntl::fcntl(&adopted_wl.listener, FcntlArg::F_GETFD).unwrap());
    assert!(wl_flags.contains(FdFlag::FD_CLOEXEC));

    drop(adopted);
    drop(adopted_wl);
    // Dropping adopted listeners must NEVER unlink their socket files.
    assert!(sock_path.exists());
    assert!(wl_path.exists());

    _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_inherited_socket_source_accepts_and_preserves_socket_across_restart() {
    use std::io::Read;
    use std::io::Write;

    let dir = unique_temp_dir("source");
    let sock_path = dir.join("wprs-wayland");
    let manager_listener = UnixListener::bind(&sock_path).unwrap();

    // First daemon instance adopts a dup of the service-manager listener.
    {
        let daemon1_listener = manager_listener.try_clone().unwrap();
        let source = InheritedSocketSource::new(daemon1_listener).unwrap();
        let mut event_loop: calloop::EventLoop<Vec<UnixStream>> =
            calloop::EventLoop::try_new().unwrap();
        event_loop
            .handle()
            .insert_source(source, |stream, _, accepted| {
                accepted.push(stream);
            })
            .unwrap();

        let mut client1 = UnixStream::connect(&sock_path).unwrap();
        client1.write_all(b"hello-1").unwrap();

        let mut accepted = Vec::new();
        event_loop
            .dispatch(Some(Duration::from_secs(2)), &mut accepted)
            .unwrap();
        assert_eq!(accepted.len(), 1);
        let mut buf = [0u8; 7];
        accepted[0].read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"hello-1");
    }

    // After first daemon exits, the socket file still exists, no `.lock` file
    // was created, and a client connecting before restart queues cleanly.
    assert!(sock_path.exists());
    assert!(!sock_path.with_extension("lock").exists());

    let mut client2 = UnixStream::connect(&sock_path).unwrap();
    client2.write_all(b"hello-2").unwrap();

    // Second daemon instance adopts another dup of the same listener and
    // immediately accepts the queued client.
    {
        let daemon2_listener = manager_listener.try_clone().unwrap();
        let source = InheritedSocketSource::new(daemon2_listener).unwrap();
        let mut event_loop: calloop::EventLoop<Vec<UnixStream>> =
            calloop::EventLoop::try_new().unwrap();
        event_loop
            .handle()
            .insert_source(source, |stream, _, accepted| {
                accepted.push(stream);
            })
            .unwrap();

        let mut accepted = Vec::new();
        event_loop
            .dispatch(Some(Duration::from_secs(2)), &mut accepted)
            .unwrap();
        assert_eq!(accepted.len(), 1);
        let mut buf = [0u8; 7];
        accepted[0].read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"hello-2");
    }

    assert!(sock_path.exists());
    drop(manager_listener);
    _ = std::fs::remove_dir_all(&dir);
}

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

use std::ffi::OsStr;
use std::time::Duration;

use super::*;

#[test]
fn watchdog_interval_parsing_and_pid_filtering() {
    assert_eq!(watchdog_interval(None, None, 100), None);
    assert_eq!(watchdog_interval(Some("0"), None, 100), None);
    assert_eq!(watchdog_interval(Some("not-a-num"), None, 100), None);
    assert_eq!(
        watchdog_interval(Some("30000000"), None, 100),
        Some(Duration::from_secs(15))
    );
    // Clamped to minimum 100 ms.
    assert_eq!(
        watchdog_interval(Some("1000"), None, 100),
        Some(Duration::from_millis(100))
    );
    assert_eq!(
        watchdog_interval(Some("10000000"), Some("100"), 100),
        Some(Duration::from_secs(5))
    );
    assert_eq!(watchdog_interval(Some("10000000"), Some("999"), 100), None);
    assert_eq!(watchdog_interval(Some("10000000"), Some("bad"), 100), None);
}

#[test]
fn notify_socket_address_validation() {
    assert!(parse_notify_socket_addr(OsStr::new("")).is_err());
    assert!(parse_notify_socket_addr(OsStr::new("@")).is_err());
    assert!(parse_notify_socket_addr(OsStr::new("relative/sock")).is_err());
    assert!(parse_notify_socket_addr(OsStr::new("/run/user/1000/systemd/notify")).is_ok());
    assert!(parse_notify_socket_addr(OsStr::new("@wprs-shadow-test-notify")).is_ok());
}

#[test]
fn disabled_notifier_when_env_missing() {
    let notifier = SystemdNotifier::from_env(&SystemdEnv::default(), 42);
    assert!(!notifier.is_enabled());
    assert_eq!(notifier.watchdog_interval(), None);
    assert!(!notifier.notify_ready("ok"));
    assert!(!notifier.notify_watchdog());
    assert!(!notifier.notify_stopping());
}

#[test]
#[cfg_attr(miri, ignore)]
fn sd_notify_sends_ready_watchdog_stopping_over_unix_datagram() {
    use std::fs;

    let mut rand_bytes = [0u8; 8];
    getrandom::fill(&mut rand_bytes).expect("getrandom");
    let suffix = u64::from_ne_bytes(rand_bytes);
    let sock_path = env::temp_dir().join(format!("wprs-shadow-notify-{suffix}.sock"));
    let _ = fs::remove_file(&sock_path);

    let server = UnixDatagram::bind(&sock_path).expect("bind notify sock");
    server
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set read timeout");

    let env = SystemdEnv {
        notify_socket: Some(sock_path.as_os_str().to_os_string()),
        watchdog_usec: Some("30000000".to_string()),
        watchdog_pid: Some("777".to_string()),
    };
    let notifier = SystemdNotifier::from_env(&env, 777);
    assert!(notifier.is_enabled());
    assert_eq!(notifier.watchdog_interval(), Some(Duration::from_secs(15)));

    assert!(notifier.notify_ready("Shadowing 2 monitors\nline2"));
    assert!(notifier.notify_watchdog());
    assert!(notifier.notify_stopping());

    let mut buf = [0u8; 256];
    let n1 = server.recv(&mut buf).expect("recv ready");
    assert_eq!(&buf[..n1], b"READY=1\nSTATUS=Shadowing 2 monitors line2");
    let n2 = server.recv(&mut buf).expect("recv watchdog");
    assert_eq!(&buf[..n2], b"WATCHDOG=1");
    let n3 = server.recv(&mut buf).expect("recv stopping");
    assert_eq!(&buf[..n3], b"STOPPING=1");

    let _ = fs::remove_file(&sock_path);
}

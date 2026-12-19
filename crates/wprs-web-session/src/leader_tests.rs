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

use std::os::unix::fs::PermissionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::fs::symlink;

use super::*;
use crate::config::DEFAULT_DESKTOP_SERVICE;
use crate::config::DEFAULT_PROXY_BIN;

fn sample_worker_cfg() -> WorkerLaunchConfig {
    WorkerLaunchConfig {
        proxy_bin: PathBuf::from(DEFAULT_PROXY_BIN),
        auto_start_desktop: false,
        desktop_service: DEFAULT_DESKTOP_SERVICE.to_string(),
        allow_de: vec!["sway".to_string()],
        allow_desktop_app: Vec::new(),
        apps_config: None,
        app_desktop_dirs: Vec::new(),
        wprsd_socket: None,
        wprsd_control_socket: None,
        audiofwd_socket: None,
        log_level: "info".to_string(),
        runtime_dir_override: None,
    }
}

fn sample_account() -> UserAccount {
    UserAccount {
        username: "alice".to_string(),
        uid: 1000,
        gid: 1000,
        home: PathBuf::from("/home/alice"),
        shell: "/bin/bash".to_string(),
    }
}

#[test]
fn leader_request_debug_redacts_password_and_roundtrips() {
    let req = LeaderStartRequest {
        pam_service: "wprs-web".to_string(),
        account: sample_account(),
        groups: vec![1000, 44],
        password: "super-secret-leader-pw".to_string(),
        client_ip: "198.51.100.10".to_string(),
        worker_config: sample_worker_cfg(),
        worker_terminate_grace_ms: 2_000,
    };
    let dbg = format!("{req:?}");
    assert!(!dbg.contains("super-secret-leader-pw"));
    assert!(dbg.contains("<redacted>"));

    let encoded = encode_leader_request(&req).unwrap();
    let decoded = decode_leader_request(encoded.as_bytes()).unwrap();
    assert_eq!(decoded, req);
}

#[test]
fn leader_reply_roundtrips_all_variants() {
    let replies = [
        LeaderReply::Started {},
        LeaderReply::AuthDenied {
            reason: "bad password".to_string(),
        },
        LeaderReply::SystemError {
            message: "pam failed".to_string(),
        },
    ];
    for reply in replies {
        let encoded = encode_leader_reply(&reply).unwrap();
        let decoded = decode_leader_reply(&encoded).unwrap();
        assert_eq!(decoded, reply);
    }
}

#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn verify_runtime_dir_ownership_rejects_symlinks_files_and_wrong_uid() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-rtdir-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let uid = nix::unistd::Uid::effective().as_raw();

    // Missing directory is allowed (non-systemd hosts).
    verify_runtime_dir_ownership(&dir.join("missing"), uid).unwrap();

    // Real directory owned by expected UID passes.
    let real_dir = dir.join("real");
    fs::create_dir(&real_dir).unwrap();
    verify_runtime_dir_ownership(&real_dir, uid).unwrap();

    // Wrong UID fails closed.
    let wrong_uid_err = verify_runtime_dir_ownership(&real_dir, uid.saturating_add(1)).unwrap_err();
    assert!(wrong_uid_err.to_string().contains("owned by uid"));

    // Symlink to real directory fails closed.
    let link_path = dir.join("link");
    symlink(&real_dir, &link_path).unwrap();
    let link_err = verify_runtime_dir_ownership(&link_path, uid).unwrap_err();
    assert!(link_err.to_string().contains("symlink"));

    // Regular file fails closed.
    let file_path = dir.join("regular");
    fs::write(&file_path, b"x").unwrap();
    let file_err = verify_runtime_dir_ownership(&file_path, uid).unwrap_err();
    assert!(file_err.to_string().contains("not a directory"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn subprocess_session_leader_isolates_concurrent_sessions_and_cleans_up() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-leader-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let log_path = dir.join("leader.log");
    let script_path = dir.join("mock_leader.py");
    let script = format!(
        r#"#!/usr/bin/env python3
import array, json, os, select, signal, socket, struct, sys

stop = False
def on_term(_signum, _frame):
    global stop
    stop = True
signal.signal(signal.SIGTERM, on_term)

fd = None
args = sys.argv[1:]
for i, arg in enumerate(args):
    if arg == "--session-leader-fd":
        fd = int(args[i + 1])
assert fd is not None and fd >= 3
assert "LISTEN_PID" not in os.environ
assert "NOTIFY_SOCKET" not in os.environ

ctl = socket.socket(fileno=fd)
hdr = b""
while len(hdr) < 4:
    chunk = ctl.recv(4 - len(hdr))
    assert chunk
    hdr += chunk
n = struct.unpack(">I", hdr)[0]
body = b""
while len(body) < n:
    chunk = ctl.recv(n - len(body))
    assert chunk
    body += chunk
req = json.loads(body.decode("utf-8"))

if req["password"] != "good-pw":
    payload = json.dumps({{"type": "auth_denied", "reason": "bad pw"}}).encode("utf-8")
    ctl.sendall(struct.pack(">I", len(payload)) + payload)
    sys.exit(0)

s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
payload = json.dumps({{"type": "started"}}).encode("utf-8")
frame = struct.pack(">I", len(payload)) + payload
ctl.sendmsg([frame], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [s1.fileno()]))])
s1.close()

with open({log_path:?}, "a", encoding="utf-8") as f:
    f.write(f"started:{{os.getpid()}}:{{req['account']['username']}}\n")

while not stop:
    r, _, _ = select.select([ctl], [], [], 0.05)
    if r:
        data = ctl.recv(1)
        if not data:
            break

s2.close()
with open({log_path:?}, "a", encoding="utf-8") as f:
    f.write(f"closed:{{os.getpid()}}\n")
"#,
        log_path = log_path.display().to_string(),
    );
    fs::write(&script_path, script).unwrap();
    fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755)).unwrap();

    let launcher = SubprocessSessionLauncher::new(
        script_path,
        sample_worker_cfg(),
        Duration::from_millis(500),
    )
    .with_handshake_timeout(Duration::from_secs(5));

    let account = sample_account();

    // Denied password maps cleanly to AuthDenied and reaps the leader.
    match launcher.launch_session(
        "wprs-web",
        &account,
        &[1000],
        ZeroizingBytes::from_bytes(b"wrong-pw"),
        "127.0.0.1",
        None,
    ) {
        Err(SessionLaunchError::AuthDenied(reason)) => assert_eq!(reason, "bad pw"),
        other => panic!("expected AuthDenied, got {other:?}"),
    }

    // Two concurrent sessions spawn distinct per-session leader PIDs.
    let (fd1, mut h1) = launcher
        .launch_session(
            "wprs-web",
            &account,
            &[1000],
            ZeroizingBytes::from_bytes(b"good-pw"),
            "127.0.0.1",
            None,
        )
        .unwrap();
    let (fd2, mut h2) = launcher
        .launch_session(
            "wprs-web",
            &account,
            &[1000],
            ZeroizingBytes::from_bytes(b"good-pw"),
            "127.0.0.1",
            None,
        )
        .unwrap();

    let parent_pid = std::process::id();
    let pid1 = h1.pid();
    let pid2 = h2.pid();
    assert_ne!(pid1, parent_pid);
    assert_ne!(pid2, parent_pid);
    assert_ne!(pid1, pid2);
    assert!(fd1.as_raw_fd() >= 0);
    assert!(fd2.as_raw_fd() >= 0);
    assert!(!h1.try_wait().unwrap());
    assert!(!h2.try_wait().unwrap());

    // Closing control channel + SIGTERM shuts down both leaders cleanly.
    h1.request_terminate();
    h2.request_terminate();
    let deadline = crate::time::BootTime::now() + Duration::from_secs(3);
    while (!h1.try_wait().unwrap() || !h2.try_wait().unwrap())
        && crate::time::BootTime::now() < deadline
    {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(h1.try_wait().unwrap());
    assert!(h2.try_wait().unwrap());
    h1.finish_exited();
    h2.finish_exited();
    drop((fd1, fd2));

    let log = fs::read_to_string(&log_path).unwrap();
    assert!(log.contains(&format!("started:{pid1}:alice")), "log={log}");
    assert!(log.contains(&format!("started:{pid2}:alice")), "log={log}");
    assert!(log.contains(&format!("closed:{pid1}")), "log={log}");
    assert!(log.contains(&format!("closed:{pid2}")), "log={log}");

    let _ = fs::remove_dir_all(&dir);
}

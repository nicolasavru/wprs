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
use std::fs;
use std::io::BufRead;
use std::io::BufReader;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use calloop::EventLoop;
use nix::fcntl::FcntlArg;
use nix::fcntl::FdFlag;
use nix::fcntl::fcntl;
use nix::sys::socket;
use nix::sys::socket::AddressFamily;
use nix::sys::socket::SockFlag;
use nix::sys::socket::SockType;
use wprs_protocol::args::XwaylandBackend;

use super::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let dir = env::temp_dir().join(format!(
            "wprsd-xw-listen-{label}-{}-{}",
            process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn allocate_dead_pid() -> u32 {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "exit 0"])
        .spawn()
        .unwrap();
    let pid = child.id();
    let _ = child.wait().unwrap();
    pid
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_prebound_display_dynamic_allocation_skips_occupied_and_reclaims_stale_lock() {
    let dir = TempDir::new("dyn-alloc");
    let lock_dir = dir.path().join("locks");
    let sock_dir = dir.path().join("sockets");
    fs::create_dir_all(&lock_dir).unwrap();

    // Simulate another live user squatting :100 and a crashed server leaving a
    // stale dead-PID lock on :101.
    let live_lock = lock_dir.join(".X100-lock");
    fs::write(&live_lock, format!("{:>10}\n", process::id())).unwrap();
    let dead_pid = allocate_dead_pid();
    let stale_lock = lock_dir.join(".X101-lock");
    fs::write(&stale_lock, format!("{dead_pid:>10}\n")).unwrap();

    let bound = PreboundX11Display::bind_in_dirs(None, &lock_dir, &sock_dir, false, false).unwrap();
    assert_eq!(bound.display_number(), 101);
    assert_eq!(bound.listen_fds().len(), 1);

    let mode = fs::symlink_metadata(bound.socket_path())
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "Pre-bound X11 socket must be mode 0600.");

    let lock_contents = fs::read_to_string(bound.lock_path()).unwrap();
    assert_eq!(lock_contents.trim().parse::<u32>().unwrap(), process::id());

    let fd_flags =
        FdFlag::from_bits_truncate(fcntl(&bound.listen_fds()[0], FcntlArg::F_GETFD).unwrap());
    assert!(
        fd_flags.contains(FdFlag::FD_CLOEXEC),
        "Pre-bound listen fd must keep FD_CLOEXEC set when idle."
    );

    let sock_path = bound.socket_path().to_path_buf();
    let lock_path = bound.lock_path().to_path_buf();
    drop(bound);

    assert!(!sock_path.exists(), "Socket must be unlinked on drop.");
    assert!(!lock_path.exists(), "Lockfile must be unlinked on drop.");
    assert!(
        live_lock.exists(),
        "Another live process's lockfile must not be touched."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_prebound_display_rejects_live_explicit_display_and_xauth_lifecycle() {
    let dir = TempDir::new("explicit-lock");
    let lock_dir = dir.path().join("locks");
    let sock_dir = dir.path().join("sockets");
    fs::create_dir_all(&lock_dir).unwrap();

    let live_lock = lock_dir.join(".X105-lock");
    fs::write(&live_lock, format!("{:>10}\n", process::id())).unwrap();

    let err = PreboundX11Display::bind_in_dirs(Some(105), &lock_dir, &sock_dir, false, false)
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::AddrInUse);
    assert!(live_lock.exists());

    let xauth = WprsdXauthorityFile::create_in(dir.path()).unwrap();
    let auth_path = xauth.path().to_path_buf();
    let mode = fs::symlink_metadata(&auth_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
    assert_eq!(
        fs::read(&auth_path).unwrap(),
        encode_xauth_cookie_entry(xauth.cookie())
    );
    drop(xauth);
    assert!(!auth_path.exists(), "Xauthority file must unlink on drop.");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_build_xwayland_command_for_xdg_shell_and_satellite_with_listenfds() {
    let runtime_dir = PathBuf::from("/run/user/1000");
    let auth_path = PathBuf::from("/run/user/1000/wprsd-xauth-test.xauth");

    let xdg_spec = XwaylandLaunchSpec {
        backend: XwaylandBackend::XwaylandXdgShell,
        program: PathBuf::from("/usr/bin/xwayland-xdg-shell"),
        runtime_dir: runtime_dir.clone(),
        wayland_display: "wprs-0".to_string(),
        wayland_debug: true,
        extra_args: vec!["--decoration-behavior".to_string(), "Auto".to_string()],
    };
    let xdg_cmd = build_xwayland_command(&xdg_spec, 107, &[11, 12], Some(&auth_path));
    assert_eq!(
        xdg_cmd.get_args().collect::<Vec<_>>(),
        vec![
            OsStr::new("--display"),
            OsStr::new("107"),
            OsStr::new("--listenfd"),
            OsStr::new("11"),
            OsStr::new("--listenfd"),
            OsStr::new("12"),
            OsStr::new("--xauthority"),
            auth_path.as_os_str(),
            OsStr::new("--decoration-behavior"),
            OsStr::new("Auto"),
        ]
    );
    let xdg_envs: Vec<_> = xdg_cmd.get_envs().collect();
    assert!(xdg_envs.contains(&(OsStr::new("XAUTHORITY"), Some(auth_path.as_os_str()))));
    assert!(xdg_envs.contains(&(OsStr::new("WAYLAND_DISPLAY"), Some(OsStr::new("wprs-0")))));
    assert!(xdg_envs.contains(&(OsStr::new("WAYLAND_DEBUG"), Some(OsStr::new("1")))));

    let sat_spec = XwaylandLaunchSpec {
        backend: XwaylandBackend::XwaylandSatellite,
        program: PathBuf::from("/usr/bin/xwayland-satellite"),
        runtime_dir,
        wayland_display: "wprs-1".to_string(),
        wayland_debug: false,
        extra_args: vec!["--extra".to_string()],
    };
    let sat_cmd = build_xwayland_command(&sat_spec, 103, &[14], None);
    assert_eq!(
        sat_cmd.get_args().collect::<Vec<_>>(),
        vec![
            OsStr::new(":103"),
            OsStr::new("-listenfd"),
            OsStr::new("14"),
            OsStr::new("--extra"),
        ]
    );
    let sat_envs: Vec<_> = sat_cmd.get_envs().collect();
    assert!(!sat_envs.iter().any(|(k, _)| *k == OsStr::new("XAUTHORITY")));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_lazy_xwayland_activation_listenfd_cloexec_and_crash_respawn() {
    let dir = TempDir::new("lazy-respawn");
    let lock_dir = dir.path().join("locks");
    let sock_dir = dir.path().join("sockets");
    fs::create_dir_all(&lock_dir).unwrap();

    // Unrelated CLOEXEC canary socket in the parent; must NOT leak into child.
    let canary_fd = socket::socket(
        AddressFamily::Unix,
        SockType::Stream,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
        None,
    )
    .unwrap();
    let canary_num = canary_fd.as_raw_fd();

    let count_file = dir.path().join("run_count.txt");
    let log_file = dir.path().join("helper.log");
    let helper_script = dir.path().join("fake_xwayland_helper.py");
    fs::write(
        &helper_script,
        format!(
            r#"#!/usr/bin/env python3
import os, socket, sys

count_path = {count_path:?}
log_path = {log_path:?}
canary_fd = {canary_num}

run = int(open(count_path).read().strip()) + 1 if os.path.exists(count_path) else 1
open(count_path, "w").write(str(run))

listen_fd = None
args = sys.argv[1:]
for i, arg in enumerate(args):
    if arg in ("--listenfd", "-listenfd") and i + 1 < len(args):
        listen_fd = int(args[i + 1])

canary_open = os.path.exists(f"/proc/self/fd/{{canary_fd}}")
with open(log_path, "a") as f:
    f.write(f"run={{run}} args={{' '.join(args)}} xauth={{os.environ.get('XAUTHORITY', '')}} canary_open={{canary_open}}\n")

srv = socket.fromfd(listen_fd, socket.AF_UNIX, socket.SOCK_STREAM)
srv.setblocking(True)
srv.settimeout(5.0)
conn, _ = srv.accept()
conn.settimeout(5.0)
data = conn.recv(64)
conn.sendall(f"pong:{{run}}:{{data.decode().strip()}}\n".encode())
conn.close()
srv.close()

# Simulate a crash on run 1 and a clean exit on run 2.
sys.exit(1 if run == 1 else 0)
"#,
            count_path = count_file.to_str().unwrap(),
            log_path = log_file.to_str().unwrap(),
            canary_num = canary_num,
        ),
    )
    .unwrap();
    fs::set_permissions(&helper_script, Permissions::from_mode(0o755)).unwrap();

    let bound = PreboundX11Display::bind_in_dirs(None, &lock_dir, &sock_dir, false, false).unwrap();
    let display_num = bound.display_number();
    let listen_fd_raw = bound.listen_raw_fds()[0];
    let xauth = WprsdXauthorityFile::create_in(dir.path()).unwrap();
    let auth_path = xauth.path().to_path_buf();

    let mut event_loop: EventLoop<()> = EventLoop::try_new().unwrap();
    let spec = XwaylandLaunchSpec {
        backend: XwaylandBackend::XwaylandXdgShell,
        program: helper_script,
        runtime_dir: dir.path().to_path_buf(),
        wayland_display: "wprs-lazy-test".to_string(),
        wayland_debug: false,
        extra_args: vec!["--test-marker".to_string()],
    };
    let supervisor =
        LazyXwaylandSupervisor::start(spec, bound, Some(xauth), event_loop.handle()).unwrap();
    let socket_path = supervisor.socket_path();
    let lock_path = supervisor.lock_path();

    // Before any X11 client connects, no helper process may be spawned.
    for _ in 0..5 {
        event_loop
            .dispatch(Some(Duration::from_millis(15)), &mut ())
            .unwrap();
    }
    assert_eq!(supervisor.spawn_count(), 0);
    assert!(!supervisor.is_child_running());
    assert!(!log_file.exists());

    // First X11 connection triggers lazy activation and is accepted by child #1.
    let mut client1 = UnixStream::connect(&socket_path).unwrap();
    client1
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    client1.write_all(b"hello1\n").unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    while supervisor.spawn_count() < 1 {
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for lazy spawn #1."
        );
        event_loop
            .dispatch(Some(Duration::from_millis(10)), &mut ())
            .unwrap();
    }

    // Verify FD_CLOEXEC was immediately restored on the parent's listen fd.
    let parent_fd_flags = FdFlag::from_bits_truncate(
        fcntl(
            &supervisor.inner.borrow().display.listen_fds()[0],
            FcntlArg::F_GETFD,
        )
        .unwrap(),
    );
    assert!(
        parent_fd_flags.contains(FdFlag::FD_CLOEXEC),
        "Parent must restore FD_CLOEXEC on listen fd immediately after spawn."
    );

    let mut line1 = String::new();
    BufReader::new(&client1).read_line(&mut line1).unwrap();
    assert_eq!(line1, "pong:1:hello1\n");
    drop(client1);

    // Wait for child #1's simulated crash exit to be reaped AND the fast-crash
    // backoff timer to re-arm the pre-bound listener.
    let deadline = Instant::now() + Duration::from_secs(5);
    while supervisor.is_child_running() || !supervisor.inner.borrow().listen_armed {
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for crash exit and listener re-arm."
        );
        event_loop
            .dispatch(Some(Duration::from_millis(20)), &mut ())
            .unwrap();
    }

    // Display lock, socket, and Xauthority file must all survive the crash.
    assert!(socket_path.exists());
    assert!(lock_path.exists());
    assert!(auth_path.exists());
    assert_eq!(supervisor.display_number(), display_num);

    // Second X11 connection transparently respawns helper #2 on the same display.
    let mut client2 = UnixStream::connect(&socket_path).unwrap();
    client2
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    client2.write_all(b"hello2\n").unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    while supervisor.spawn_count() < 2 {
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for transparent crash respawn #2."
        );
        event_loop
            .dispatch(Some(Duration::from_millis(10)), &mut ())
            .unwrap();
    }

    let mut line2 = String::new();
    BufReader::new(&client2).read_line(&mut line2).unwrap();
    assert_eq!(line2, "pong:2:hello2\n");
    drop(client2);

    let log = fs::read_to_string(&log_file).unwrap();
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(lines.len(), 2, "Expected 2 helper runs, got:\n{log}");
    let expected_args = format!(
        "--display {display_num} --listenfd {listen_fd_raw} --xauthority {} --test-marker",
        auth_path.display()
    );
    for (idx, line) in lines.iter().enumerate() {
        let run = idx + 1;
        assert!(
            line.contains(&format!("run={run} args={expected_args}")),
            "Unexpected argv on run {run}: {line}",
        );
        assert!(
            line.contains(&format!("xauth={}", auth_path.display())),
            "Missing XAUTHORITY env on run {run}: {line}",
        );
        assert!(
            line.contains("canary_open=False"),
            "Unrelated CLOEXEC canary fd {canary_num} leaked into child on run {run}: {line}",
        );
    }

    let _ = supervisor.shutdown(Duration::from_secs(2)).unwrap();
    drop(event_loop);
    drop(canary_fd);
    assert!(!socket_path.exists(), "Socket must unlink on shutdown.");
    assert!(!lock_path.exists(), "Lockfile must unlink on shutdown.");
    assert!(
        !auth_path.exists(),
        "Xauthority file must unlink on shutdown."
    );
}

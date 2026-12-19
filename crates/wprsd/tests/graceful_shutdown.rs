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
use std::fs;
use std::io;
use std::io::BufRead;
use std::io::BufReader;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixDatagram;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Child;
use std::process::Command;
use std::process::ExitStatus;
use std::process::Stdio;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use nix::libc;
use nix::unistd::Uid;

const SHUTDOWN_LOG_LINE: &str = "Received termination signal; shutting down wprsd.";
const TIMEOUT: Duration = Duration::from_secs(10);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(tag: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "wprs-graceful-shutdown-{tag}-{}-{seq}",
            process::id(),
        ));
        fs::create_dir_all(&path).expect("Failed to create temp test directory.");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700))
            .expect("Failed to set temp test directory permissions.");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        // Best-effort cleanup of temporary sockets, scripts, and logs.
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn send_sigterm_and_wait(&mut self, timeout: Duration) -> ExitStatus {
        let child = self.child.as_mut().expect("Child already waited.");
        let pid = libc::pid_t::try_from(child.id()).expect("Child PID must fit in pid_t.");
        // SAFETY:
        // Operation: `libc::kill(pid, libc::SIGTERM)`.
        // Contract: POSIX `kill(2)` takes an integer PID and signal number.
        // Evidence: `pid` is the live unreaped child's validated `pid_t`.
        let rc = unsafe { libc::kill(pid, libc::SIGTERM) };
        assert_eq!(
            rc,
            0,
            "Failed to send SIGTERM to pid {pid}: {}",
            io::Error::last_os_error(),
        );
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = child.try_wait().expect("Failed to poll child exit status.") {
                self.child = None;
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "Timed out waiting for child {pid} to exit after SIGTERM.",
            );
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            // Best-effort cleanup if a test panics before stopping the child.
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn process_exists(pid: u32) -> bool {
    let pid = libc::pid_t::try_from(pid).expect("PID must fit in pid_t.");
    // SAFETY:
    // Operation: `libc::kill(pid, 0)`.
    // Contract: POSIX `kill(2)` with signal `0` probes process existence
    // without delivering a signal.
    // Evidence: `pid` is a validated `pid_t`.
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        true
    } else {
        io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
}

fn write_mock_xwayland_script(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let script_path = dir.join("mock-xwayland.sh");
    let pid_file = dir.join("xwayland.pid");
    let term_file = dir.join("xwayland.term");
    let script = format!(
        concat!(
            "#!/bin/sh\n",
            "child=''\n",
            "on_term() {{\n",
            "    if [ -n \"$child\" ]; then\n",
            "        kill \"$child\" 2>/dev/null || true\n",
            "    fi\n",
            "    printf 'sigterm\\n' > '{term_tmp}'\n",
            "    mv '{term_tmp}' '{term}'\n",
            "    exit 0\n",
            "}}\n",
            "trap on_term TERM\n",
            "sleep 60 >/dev/null 2>&1 &\n",
            "child=$!\n",
            "printf '%s\\n' \"$$\" > '{pid_tmp}'\n",
            "mv '{pid_tmp}' '{pid}'\n",
            "wait \"$child\"\n",
        ),
        term_tmp = dir.join("xwayland.term.tmp").display(),
        term = term_file.display(),
        pid_tmp = dir.join("xwayland.pid.tmp").display(),
        pid = pid_file.display(),
    );
    fs::write(&script_path, script).expect("Failed to write mock XWayland script.");
    fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755))
        .expect("Failed to mark mock XWayland script executable.");
    (script_path, pid_file, term_file)
}

fn spawn_retrying_etxtbsy(cmd: &mut Command) -> io::Result<Child> {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match cmd.spawn() {
            Ok(child) => return Ok(child),
            Err(err)
                if err.kind() == io::ErrorKind::ExecutableFileBusy && Instant::now() < deadline =>
            {
                thread::sleep(Duration::from_millis(10));
            },
            Err(err) => return Err(err),
        }
    }
}

fn wait_for_path(path: &Path, description: &str) {
    let deadline = Instant::now() + TIMEOUT;
    while !path.exists() {
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for {description} at {}",
            path.display(),
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn query_xwayland_display(control_sock: &Path) -> u32 {
    let mut stream = UnixStream::connect(control_sock)
        .expect("Failed to connect to wprsd control socket for info query.");
    stream
        .set_read_timeout(Some(TIMEOUT))
        .expect("Failed to set read timeout on control socket.");
    stream
        .write_all(b"{\"cmd\":\"info\"}\n")
        .expect("Failed to send info request to wprsd.");
    let mut line = String::new();
    BufReader::new(stream)
        .read_line(&mut line)
        .expect("Failed to read info response from wprsd.");
    let resp: serde_json::Value =
        serde_json::from_str(&line).expect("Invalid JSON control response from wprsd.");
    assert_eq!(resp["status"], "Ok", "wprsd info failed: {resp}");
    let payload: serde_json::Value = serde_json::from_str(
        resp["payload"]
            .as_str()
            .expect("Expected JSON string payload in wprsd info response."),
    )
    .expect("Invalid JSON payload inside wprsd info response.");
    payload["xwayland_display"]
        .as_u64()
        .expect("Expected numeric xwayland_display in wprsd info.") as u32
}

fn wait_for_notify_datagram(notify_rx: &UnixDatagram, expected: &str) {
    let deadline = Instant::now() + TIMEOUT;
    let mut seen = Vec::new();
    let mut buf = [0u8; 512];
    loop {
        if seen.iter().any(|msg| msg == expected) {
            return;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            panic!("Timed out waiting for sd_notify {expected:?}; received: {seen:?}");
        };
        notify_rx
            .set_read_timeout(Some(remaining.min(Duration::from_millis(100))))
            .expect("Failed to set notify socket read timeout.");
        match notify_rx.recv(&mut buf) {
            Ok(n) => {
                let msg = String::from_utf8(buf[..n].to_vec())
                    .expect("sd_notify datagram must be valid UTF-8.");
                seen.push(msg);
            },
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) => {},
            Err(err) => panic!("Error reading sd_notify datagram: {err}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn wprsd_self_bound_graceful_sigterm_unlinks_sockets_stops_xwayland_and_flushes_log() {
        let dir = TempTestDir::new("self-bound");
        let transport_sock = dir.path().join("wprs.sock");
        let control_sock = dir.path().join("wprsd-ctrl.sock");
        let wayland_name = "wprs-graceful-0";
        let wayland_sock = dir.path().join(wayland_name);
        let log_file = dir.path().join("wprsd.log");
        let missing_cfg = dir.path().join("nonexistent.ron");
        let (mock_xwayland, pid_file, term_file) = write_mock_xwayland_script(dir.path());

        let mut cmd = Command::new(env!("CARGO_BIN_EXE_wprsd"));
        cmd.args([
            "--config-file",
            missing_cfg.to_str().unwrap(),
            "--wayland-display",
            wayland_name,
            "--socket",
            transport_sock.to_str().unwrap(),
            "--control-socket",
            control_sock.to_str().unwrap(),
            "--log-file",
            log_file.to_str().unwrap(),
            // Keep stderr at WARN and file at INFO so the INFO shutdown line
            // stays in the 64 KiB BufWriter until LogFlushGuard drops on exit.
            "--stderr-log-level",
            "warn",
            "--file-log-level",
            "info",
            "--xwayland",
            "xwayland-satellite",
            "--xwayland-path",
            mock_xwayland.to_str().unwrap(),
        ])
        .env("XDG_RUNTIME_DIR", dir.path())
        .env_remove("LISTEN_PID")
        .env_remove("LISTEN_FDS")
        .env_remove("LISTEN_FDNAMES")
        .env_remove("NOTIFY_SOCKET")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

        let mut wprsd = ChildGuard::new(cmd.spawn().expect("Failed to spawn wprsd."));

        wait_for_path(&transport_sock, "self-bound transport socket");
        wait_for_path(&control_sock, "self-bound control socket");
        wait_for_path(&wayland_sock, "self-bound Wayland socket");

        let xwayland_display = query_xwayland_display(&control_sock);
        let x11_sock = PathBuf::from(format!("/tmp/.X11-unix/X{xwayland_display}"));
        let x11_lock = PathBuf::from(format!("/tmp/.X{xwayland_display}-lock"));
        wait_for_path(&x11_sock, "pre-bound X11 listening socket");
        assert_eq!(
            fs::symlink_metadata(&x11_sock)
                .expect("Failed to stat pre-bound X11 socket.")
                .permissions()
                .mode()
                & 0o777,
            0o600,
            "Pre-bound X11 socket must be mode 0600.",
        );
        // Lazy activation: mock XWayland must not spawn before an X11 client connects.
        thread::sleep(Duration::from_millis(80));
        assert!(
            !pid_file.exists(),
            "XWayland backend must stay lazily unspawned before any X11 connection.",
        );

        let _x11_trigger = UnixStream::connect(&x11_sock)
            .expect("Failed connecting to pre-bound X11 socket to trigger lazy activation.");
        wait_for_path(&pid_file, "mock XWayland PID file");

        let xwayland_pid: u32 = fs::read_to_string(&pid_file)
            .expect("Failed to read mock XWayland PID file.")
            .trim()
            .parse()
            .expect("Invalid mock XWayland PID.");
        assert!(
            process_exists(xwayland_pid),
            "Mock XWayland child {xwayland_pid} should be running before SIGTERM.",
        );

        let status = wprsd.send_sigterm_and_wait(TIMEOUT);
        assert!(
            status.success(),
            "Expected wprsd to exit 0 on SIGTERM, got {status:?}",
        );

        assert_eq!(
            fs::symlink_metadata(&transport_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its self-bound transport socket on graceful shutdown.",
        );
        assert_eq!(
            fs::symlink_metadata(&control_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its self-bound control socket on graceful shutdown.",
        );
        assert_eq!(
            fs::symlink_metadata(&wayland_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its self-bound Wayland socket on graceful shutdown.",
        );
        assert_eq!(
            fs::symlink_metadata(&x11_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its pre-bound X11 socket on graceful shutdown.",
        );
        assert_eq!(
            fs::symlink_metadata(&x11_lock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its X11 lockfile on graceful shutdown.",
        );

        let term_marker = fs::read_to_string(&term_file)
            .expect("Mock XWayland child should have caught SIGTERM before wprsd exited.");
        assert_eq!(term_marker.trim(), "sigterm");
        assert!(
            !process_exists(xwayland_pid),
            "Mock XWayland child {xwayland_pid} must be reaped with no orphan left alive.",
        );

        let log_contents = fs::read_to_string(&log_file).expect("Failed to read wprsd --log-file.");
        assert!(
            log_contents.contains(SHUTDOWN_LOG_LINE),
            "Expected buffered INFO shutdown line in --log-file:\n{log_contents}",
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn wprsd_systemd_socket_activated_sigterm_preserves_sockets_stops_xwayland_and_flushes_log() {
        let dir = TempTestDir::new("systemd");
        let transport_sock = dir.path().join("wprs.sock");
        let control_sock = dir.path().join("wprsd-ctrl.sock");
        let wayland_sock = dir.path().join("wprs-activated");
        let notify_sock = dir.path().join("notify.sock");
        let log_file = dir.path().join("wprsd.log");
        let missing_cfg = dir.path().join("nonexistent.ron");
        let (mock_xwayland, pid_file, term_file) = write_mock_xwayland_script(dir.path());

        let manager_transport =
            UnixListener::bind(&transport_sock).expect("Failed to bind manager transport socket.");
        let manager_wayland =
            UnixListener::bind(&wayland_sock).expect("Failed to bind manager Wayland socket.");
        let notify_rx = UnixDatagram::bind(&notify_sock).expect("Failed to bind sd_notify socket.");

        let src_transport = manager_transport.as_raw_fd();
        let src_wayland = manager_wayland.as_raw_fd();

        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg("export LISTEN_PID=$$; exec \"$@\"")
            .arg("--")
            .arg(env!("CARGO_BIN_EXE_wprsd"))
            .args([
                "--config-file",
                missing_cfg.to_str().unwrap(),
                "--socket",
                transport_sock.to_str().unwrap(),
                "--log-file",
                log_file.to_str().unwrap(),
                "--stderr-log-level",
                "warn",
                "--file-log-level",
                "info",
                "--xwayland",
                "xwayland-satellite",
                "--xwayland-path",
                mock_xwayland.to_str().unwrap(),
            ])
            .env("XDG_RUNTIME_DIR", dir.path())
            .env("LISTEN_FDS", "2")
            .env("LISTEN_FDNAMES", "wprs:wayland")
            .env("NOTIFY_SOCKET", &notify_sock)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        // SAFETY:
        // Operation: `CommandExt::pre_exec` invoking `libc::fcntl` and
        // `libc::dup2`.
        // Contract from `CommandExt::pre_exec`: only async-signal-safe
        // operations may run between `fork` and `exec`.
        // Evidence: `fcntl` and `dup2` are async-signal-safe per POSIX
        // `signal-safety(7)`, and copying to temporary slots `>= 10` avoids
        // colliding with target descriptors `3` and `4` while `dup2` clears
        // `FD_CLOEXEC`.
        unsafe {
            cmd.pre_exec(move || {
                let tmp_t = libc::fcntl(src_transport, libc::F_DUPFD_CLOEXEC, 10);
                if tmp_t < 0 {
                    return Err(io::Error::last_os_error());
                }
                let tmp_w = libc::fcntl(src_wayland, libc::F_DUPFD_CLOEXEC, 10);
                if tmp_w < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::dup2(tmp_t, 3) < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::dup2(tmp_w, 4) < 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut wprsd = ChildGuard::new(
            cmd.spawn()
                .expect("Failed to spawn socket-activated wprsd."),
        );

        wait_for_notify_datagram(&notify_rx, "READY=1\nSTATUS=Listening (detached)");
        wait_for_path(&control_sock, "self-bound control socket");
        let xwayland_display = query_xwayland_display(&control_sock);
        let x11_sock = PathBuf::from(format!("/tmp/.X11-unix/X{xwayland_display}"));
        let x11_lock = PathBuf::from(format!("/tmp/.X{xwayland_display}-lock"));
        wait_for_path(&x11_sock, "pre-bound X11 listening socket");
        thread::sleep(Duration::from_millis(80));
        assert!(
            !pid_file.exists(),
            "Socket-activated wprsd must keep XWayland lazy until first X11 connect.",
        );
        let _x11_trigger = UnixStream::connect(&x11_sock)
            .expect("Failed connecting to pre-bound X11 socket to trigger lazy activation.");
        wait_for_path(&pid_file, "mock XWayland PID file");

        let xwayland_pid: u32 = fs::read_to_string(&pid_file)
            .expect("Failed to read mock XWayland PID file.")
            .trim()
            .parse()
            .expect("Invalid mock XWayland PID.");

        let status = wprsd.send_sigterm_and_wait(TIMEOUT);
        assert!(
            status.success(),
            "Expected socket-activated wprsd to exit 0 on SIGTERM, got {status:?}",
        );

        // Both systemd-owned sockets must remain intact and connectable!
        assert!(
            transport_sock.exists(),
            "wprsd must NEVER unlink a systemd-inherited transport socket.",
        );
        assert!(
            wayland_sock.exists(),
            "wprsd must NEVER unlink a systemd-inherited Wayland socket.",
        );
        assert_eq!(
            fs::symlink_metadata(&control_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its self-bound control socket even when transport/Wayland sockets are systemd-inherited.",
        );
        assert_eq!(
            fs::symlink_metadata(&x11_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its pre-bound X11 socket on graceful shutdown.",
        );
        assert_eq!(
            fs::symlink_metadata(&x11_lock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink its X11 lockfile on graceful shutdown.",
        );
        let _transport_probe = UnixStream::connect(&transport_sock)
            .expect("Systemd transport socket must remain connectable after wprsd exits.");

        let term_marker = fs::read_to_string(&term_file)
            .expect("Mock XWayland child should have caught SIGTERM before wprsd exited.");
        assert_eq!(term_marker.trim(), "sigterm");
        assert!(
            !process_exists(xwayland_pid),
            "Mock XWayland child {xwayland_pid} must be reaped with no orphan left alive.",
        );

        let log_contents = fs::read_to_string(&log_file).expect("Failed to read wprsd --log-file.");
        assert!(
            log_contents.contains(SHUTDOWN_LOG_LINE),
            "Expected buffered INFO shutdown line in --log-file:\n{log_contents}",
        );

        drop(manager_transport);
        drop(manager_wayland);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn wprsd_invalid_xwayland_path_fails_without_panic_and_unlinks_self_bound_socket() {
        let dir = TempTestDir::new("spawn-err");
        let transport_sock = dir.path().join("wprs.sock");
        let control_sock = dir.path().join("wprsd-ctrl.sock");
        let wayland_name = "wprs-spawn-err-0";
        let wayland_sock = dir.path().join(wayland_name);
        let missing_cfg = dir.path().join("nonexistent.ron");
        let missing_xwayland = dir.path().join("no-such-xwayland-binary");

        let output = Command::new(env!("CARGO_BIN_EXE_wprsd"))
            .args([
                "--config-file",
                missing_cfg.to_str().unwrap(),
                "--wayland-display",
                wayland_name,
                "--socket",
                transport_sock.to_str().unwrap(),
                "--control-socket",
                control_sock.to_str().unwrap(),
                "--xwayland",
                "xwayland-satellite",
                "--xwayland-path",
                missing_xwayland.to_str().unwrap(),
            ])
            .env("XDG_RUNTIME_DIR", dir.path())
            .env_remove("LISTEN_PID")
            .env_remove("LISTEN_FDS")
            .env_remove("LISTEN_FDNAMES")
            .env_remove("NOTIFY_SOCKET")
            .output()
            .expect("Failed to execute wprsd.");

        assert!(
            !output.status.success(),
            "Expected non-zero exit when --xwayland-path does not exist.",
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("panic!:"),
            "XWayland spawn failure should propagate as an error, not panic:\n{stderr}",
        );
        assert_eq!(
            fs::symlink_metadata(&transport_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink self-bound transport socket when startup fails in start_xwayland.",
        );
        assert_eq!(
            fs::symlink_metadata(&control_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink self-bound control socket when startup fails in start_xwayland.",
        );
        assert_eq!(
            fs::symlink_metadata(&wayland_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
            "wprsd must unlink self-bound Wayland socket when startup fails in start_xwayland.",
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    #[cfg_attr(
        feature = "tracy",
        ignore = "tracy spawns pre-main threads, so wprsd skips env::set_var XKB_CONFIG_ROOT fallback"
    )]
    fn wprsd_headless_without_xdg_runtime_dir_xkb_or_xwayland_starts_and_shuts_down_cleanly() {
        let dir = TempTestDir::new("headless");
        let isolated_bin_dir = dir.path().join("bin");
        fs::create_dir(&isolated_bin_dir).expect("Failed to create isolated bin dir.");
        let isolated_wprsd = isolated_bin_dir.join("wprsd");
        if fs::hard_link(env!("CARGO_BIN_EXE_wprsd"), &isolated_wprsd).is_err() {
            fs::copy(env!("CARGO_BIN_EXE_wprsd"), &isolated_wprsd)
                .expect("Failed to copy wprsd binary into isolated dir.");
            fs::set_permissions(&isolated_wprsd, fs::Permissions::from_mode(0o755))
                .expect("Failed to mark isolated wprsd executable.");
        }

        let empty_xkb = dir.path().join("empty-xkb");
        fs::create_dir(&empty_xkb).expect("Failed to create empty XKB dir.");
        let empty_path = dir.path().join("empty-path");
        fs::create_dir(&empty_path).expect("Failed to create empty PATH dir.");

        let uid = Uid::effective().as_raw();
        let expected_runtime_dir = dir.path().join(format!("wprs-{uid}"));
        let transport_sock = expected_runtime_dir.join("wprs.sock");
        let wayland_name = "wprs-headless-0";
        let wayland_sock = expected_runtime_dir.join(wayland_name);
        let log_file = dir.path().join("wprsd-headless.log");
        let missing_cfg = dir.path().join("nonexistent.ron");

        let mut cmd = Command::new(&isolated_wprsd);
        cmd.args([
            "--config-file",
            missing_cfg.to_str().unwrap(),
            "--wayland-display",
            wayland_name,
            "--log-file",
            log_file.to_str().unwrap(),
            "--stderr-log-level",
            "warn",
            "--file-log-level",
            "info",
        ])
        .env_remove("XDG_RUNTIME_DIR")
        .env("TMPDIR", dir.path())
        .env("XKB_CONFIG_ROOT", &empty_xkb)
        .env("XKB_DEFAULT_LAYOUT", "wprs_nonexistent_layout")
        .env("PATH", &empty_path)
        .env_remove("LISTEN_PID")
        .env_remove("LISTEN_FDS")
        .env_remove("LISTEN_FDNAMES")
        .env_remove("NOTIFY_SOCKET")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

        let mut wprsd = ChildGuard::new(
            spawn_retrying_etxtbsy(&mut cmd).expect("Failed to spawn headless wprsd."),
        );

        wait_for_path(&transport_sock, "fallback runtime transport socket");
        wait_for_path(&wayland_sock, "fallback runtime Wayland socket");

        let runtime_mode = fs::symlink_metadata(&expected_runtime_dir)
            .expect("Fallback runtime dir must exist.")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(runtime_mode, 0o700);
        let transport_mode = fs::symlink_metadata(&transport_sock)
            .expect("Transport socket must exist.")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(transport_mode, 0o600);

        let _wayland_probe = UnixStream::connect(&wayland_sock)
            .expect("Headless wprsd Wayland socket must accept connections.");

        let status = wprsd.send_sigterm_and_wait(TIMEOUT);
        assert!(
            status.success(),
            "Expected headless wprsd to exit 0 on SIGTERM, got {status:?}",
        );
        assert_eq!(
            fs::symlink_metadata(&transport_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
        );
        assert_eq!(
            fs::symlink_metadata(&wayland_sock).unwrap_err().kind(),
            io::ErrorKind::NotFound,
        );

        let log_contents = fs::read_to_string(&log_file).expect("Failed to read headless log.");
        assert!(
            log_contents.contains("minimal XKB fallback"),
            "Expected minimal XKB fallback warning in log:\n{log_contents}",
        );
        assert!(
            log_contents.contains("running Wayland-only"),
            "Expected Wayland-only XWayland fallback warning in log:\n{log_contents}",
        );
        assert!(
            log_contents.contains(SHUTDOWN_LOG_LINE),
            "Expected shutdown log line:\n{log_contents}",
        );
    }
}

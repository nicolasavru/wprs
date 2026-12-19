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

//! Session discovery, health probing, and safe argv command execution for
//! `wprs-tray`.
//!
//! `wprs-tray` never owns `wprsc` processes, Wayland connections, or SSH
//! tunnels: it only reads session JSON records written by the `wprs` launcher,
//! probes `wprsc`'s control socket with short timeouts, and checks process or
//! systemd-unit liveness read-only when a control socket is unreachable.

use std::env;
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs;
use std::fs::OpenOptions;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::ExitStatus;
use std::process::Stdio;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use nix::errno::Errno;
use nix::libc;
use nix::sys::signal;
use nix::unistd::Pid;
use nix::unistd::Uid;
use wprs_protocol::control_server;
use wprs_protocol::control_server::WprscControlRequest;
use wprs_protocol::control_server::WprscInfo;
use wprs_protocol::prelude::*;
use wprs_protocol::state_dir;
use wprs_protocol::systemd;

use crate::tray::SessionHealth;
use crate::tray::SessionSnapshot;
use crate::tray::TraySnapshot;

/// Expected `version` field in launcher session JSON files.
pub const SESSION_RECORD_VERSION: u32 = 1;

/// Hard upper bound on `*.json` files inspected in `sessions_dir` per poll.
pub const MAX_SESSION_RECORD_FILES: usize = 64;

/// Hard upper bound on bytes read from a single session record JSON file (`64 KiB`).
pub const MAX_SESSION_RECORD_BYTES: u64 = 64 * 1024;

/// Default timeout for probing a single session's `wprsc` control socket.
pub const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_millis(1500);

/// Default timeout for read-only supervisor liveness probes (`systemctl`).
pub const DEFAULT_LIVENESS_TIMEOUT: Duration = Duration::from_millis(1500);

/// Polling interval while waiting for a bounded helper subprocess to exit.
const SUBPROCESS_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Maximum stdout bytes captured from a read-only `systemctl --user is-active`
/// probe.
const MAX_SYSTEMCTL_STDOUT_BYTES: u64 = 128;

fn default_transport() -> String {
    "ssh".to_string()
}

/// Session metadata record written by the `wprs` launcher under
/// `<runtime-dir>/wprs/sessions/*.json`.
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
pub struct SessionRecord {
    pub version: u32,
    pub destination: String,
    pub destination_hash: String,
    pub supervisor: String,
    #[serde(default)]
    pub unit_name: Option<String>,
    #[serde(default)]
    pub pid: Option<u32>,
    #[serde(default)]
    pub log_file: Option<String>,
    pub socket_path: String,
    pub control_socket_path: String,
    #[serde(default = "default_transport")]
    pub transport: String,
}

/// Parses and validates a launcher session JSON record.
pub fn parse_session_record(raw: &str) -> Result<SessionRecord> {
    let record: SessionRecord =
        serde_json::from_str(raw).context(loc!(), "Failed to parse session JSON.")?;
    if record.version != SESSION_RECORD_VERSION {
        bail!(
            "Unsupported session record version {} (expected {SESSION_RECORD_VERSION}).",
            record.version
        );
    }
    if !matches!(record.supervisor.as_str(), "systemd" | "detached") {
        bail!("Unsupported session supervisor {:?}.", record.supervisor);
    }
    if !matches!(
        record.transport.as_str(),
        "ssh" | "local" | "direct" | "quic"
    ) {
        bail!("Unsupported session transport {:?}.", record.transport);
    }
    if record.destination.trim().is_empty() {
        bail!("Session record destination must not be empty.");
    }
    if record.control_socket_path.trim().is_empty() {
        bail!("Session record control_socket_path must not be empty.");
    }
    Ok(record)
}

/// Resolves the sessions directory from an optional CLI override or the
/// per-UID runtime-directory fallback order (`XDG_RUNTIME_DIR` ->
/// `/run/user/<uid>` -> `<TMPDIR or /tmp>/wprs-<uid>`).
pub fn resolve_sessions_dir(
    override_dir: Option<&Path>,
    xdg_runtime_dir: Option<&OsStr>,
    run_user_dir: Option<&Path>,
    tmpdir: Option<&OsStr>,
    uid: u32,
) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    if let Some(dir) = xdg_runtime_dir.filter(|val| !val.is_empty()) {
        let path = Path::new(dir);
        if path.is_absolute() {
            return path.join("wprs").join("sessions");
        }
    }
    if let Some(dir) = run_user_dir {
        return dir.join("wprs").join("sessions");
    }
    let tmp_base = tmpdir
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    state_dir::resolve_runtime_dir(None, &tmp_base, uid)
        .join("wprs")
        .join("sessions")
}

/// Returns the default launcher sessions directory for the current process
/// environment.
pub fn default_sessions_dir() -> PathBuf {
    let uid = Uid::effective().as_raw();
    let xdg_runtime_dir = env::var_os("XDG_RUNTIME_DIR");
    let run_user_candidate = PathBuf::from(format!("/run/user/{uid}"));
    let run_user_dir = run_user_candidate
        .is_dir()
        .then_some(run_user_candidate.as_path());
    let tmpdir = env::var_os("TMPDIR");
    resolve_sessions_dir(
        None,
        xdg_runtime_dir.as_deref(),
        run_user_dir,
        tmpdir.as_deref(),
        uid,
    )
}

fn read_bounded_session_file(path: &Path) -> io::Result<String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "session record path is not a regular file",
        ));
    }
    if meta.len() > MAX_SESSION_RECORD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "session record size {} exceeds limit {MAX_SESSION_RECORD_BYTES}",
                meta.len()
            ),
        ));
    }
    let mut raw_bytes = Vec::with_capacity(meta.len().min(MAX_SESSION_RECORD_BYTES) as usize);
    file.take(MAX_SESSION_RECORD_BYTES + 1)
        .read_to_end(&mut raw_bytes)?;
    if raw_bytes.len() as u64 > MAX_SESSION_RECORD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("session record exceeds limit {MAX_SESSION_RECORD_BYTES}"),
        ));
    }
    String::from_utf8(raw_bytes).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

/// Discovers and parses all valid `*.json` session records in `sessions_dir`,
/// sorted deterministically by `(destination, destination_hash)`.
///
/// Missing `sessions_dir` returns an empty list cleanly; symlinks, non-regular
/// files (such as FIFOs), oversized files (`> MAX_SESSION_RECORD_BYTES`), and
/// corrupt/unreadable JSON files are skipped with a warning log, and at most
/// [`MAX_SESSION_RECORD_FILES`] `.json` files are read per poll.
#[instrument(level = "debug")]
pub fn discover_session_records(sessions_dir: &Path) -> Result<Vec<SessionRecord>> {
    let entries = match fs::read_dir(sessions_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err).with_context(loc!(), || {
                format!(
                    "Failed to read sessions directory {}.",
                    sessions_dir.display()
                )
            });
        },
    };

    let mut json_paths = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) => {
                warn!(
                    dir = %sessions_dir.display(),
                    "Ignoring unreadable sessions directory entry: {err}",
                );
                continue;
            },
        };
        let path = entry.path();
        if path.extension() == Some(OsStr::new("json")) {
            json_paths.push(path);
        }
    }
    json_paths.sort();
    if json_paths.len() > MAX_SESSION_RECORD_FILES {
        warn!(
            dir = %sessions_dir.display(),
            total = json_paths.len(),
            cap = MAX_SESSION_RECORD_FILES,
            "Sessions directory exceeds record cap; ignoring extra files.",
        );
        json_paths.truncate(MAX_SESSION_RECORD_FILES);
    }

    let mut records = Vec::new();
    for path in json_paths {
        let raw = match read_bounded_session_file(&path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => {
                warn!(
                    path = %path.display(),
                    "Ignoring unreadable session record file: {err}",
                );
                continue;
            },
        };
        match parse_session_record(&raw) {
            Ok(record) => records.push(record),
            Err(err) => {
                warn!(
                    path = %path.display(),
                    "Ignoring invalid session record file: {err:#}",
                );
            },
        }
    }

    records.sort_by(|a, b| {
        a.destination
            .cmp(&b.destination)
            .then_with(|| a.destination_hash.cmp(&b.destination_hash))
    });
    Ok(records)
}

/// Parses Linux `/proc/<pid>/stat` content and returns `true` when the process
/// is alive and neither zombie (`'Z'`) nor dead (`'X'` / `'x'`).
pub fn parse_proc_stat_is_alive(stat_contents: &str) -> bool {
    let Some(close_paren) = stat_contents.rfind(')') else {
        return false;
    };
    let rest = stat_contents[close_paren + 1..].trim_start();
    let Some(state) = rest.chars().next() else {
        return false;
    };
    !matches!(state, 'Z' | 'X' | 'x')
}

/// Checks whether `pid` is alive and non-zombie, consulting `/proc/<pid>/stat`
/// first and falling back to `kill(pid, 0)` when `/proc` is restricted.
pub fn is_pid_alive(pid: u32) -> bool {
    let Ok(pid_raw) = i32::try_from(pid) else {
        return false;
    };
    if pid_raw <= 0 {
        return false;
    }
    let stat_path = format!("/proc/{pid}/stat");
    match fs::read_to_string(&stat_path) {
        Ok(contents) => parse_proc_stat_is_alive(&contents),
        Err(err) if err.kind() == io::ErrorKind::NotFound => false,
        Err(_) => matches!(
            signal::kill(Pid::from_raw(pid_raw), None),
            Ok(()) | Err(Errno::EPERM)
        ),
    }
}

fn wait_child_bounded(child: &mut std::process::Child, timeout: Duration) -> Result<ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().location(loc!())? {
            return Ok(status);
        }
        let now = Instant::now();
        if now >= deadline {
            // Best-effort cleanup of a timed-out helper subprocess.
            let _ = child.kill();
            let _ = child.wait();
            bail!("Timed out waiting for subprocess after {timeout:?}.");
        }
        let sleep_for = (deadline - now).min(SUBPROCESS_POLL_INTERVAL);
        thread::sleep(sleep_for);
    }
}

/// Returns `true` when `systemctl --user is-active <unit_name>` reports the
/// unit is `active`, `activating`, or `reloading` within `timeout`.
#[instrument(level = "debug")]
pub fn is_systemd_unit_active(unit_name: &str, timeout: Duration) -> bool {
    if unit_name.is_empty() || unit_name.starts_with('-') || unit_name.contains('\0') {
        return false;
    }
    let mut cmd = Command::new("systemctl");
    systemd::scrub_child_command_env(&mut cmd);
    cmd.args(["--user", "is-active", unit_name])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            debug!(unit_name, "Failed to spawn systemctl liveness check: {err}");
            return false;
        },
    };
    let Ok(status) = wait_child_bounded(&mut child, timeout) else {
        debug!(unit_name, "Timed out waiting for systemctl liveness check.");
        return false;
    };
    if status.success() {
        return true;
    }
    let mut stdout = String::new();
    if let Some(mut pipe) = child.stdout.take() {
        let _ = pipe
            .by_ref()
            .take(MAX_SYSTEMCTL_STDOUT_BYTES)
            .read_to_string(&mut stdout);
    }
    matches!(stdout.trim(), "active" | "activating" | "reloading")
}

/// Checks supervisor liveness without taking ownership of `record`.
#[instrument(skip(record), fields(destination = %record.destination, supervisor = %record.supervisor), level = "debug")]
pub fn check_supervisor_alive(record: &SessionRecord, timeout: Duration) -> Option<bool> {
    match record.supervisor.as_str() {
        "systemd" => record
            .unit_name
            .as_deref()
            .map(|unit| is_systemd_unit_active(unit, timeout)),
        "detached" => record.pid.map(is_pid_alive),
        _ => None,
    }
}

/// Classifies a single session's health from its optional [`WprscInfo`] probe
/// result and fallback supervisor liveness check.
pub fn classify_session_health(
    info: Option<&WprscInfo>,
    supervisor_alive: Option<bool>,
) -> SessionHealth {
    match info {
        Some(info) => {
            if !info.connected || info.transport_closed {
                SessionHealth::Reconnecting
            } else if info.session_locked
                || info
                    .server_info
                    .as_ref()
                    .is_some_and(|server| server.session_locked)
            {
                SessionHealth::Paused
            } else if info.server_info_error.is_some() {
                SessionHealth::Error
            } else {
                SessionHealth::Connected
            }
        },
        None => {
            if supervisor_alive == Some(true) {
                SessionHealth::Reconnecting
            } else {
                SessionHealth::Error
            }
        },
    }
}

/// Probes `wprsc`'s control socket with `WprscControlRequest::Info { include_server: true }`.
#[instrument(level = "debug")]
pub fn probe_session_info(control_socket_path: &Path, timeout: Duration) -> Result<WprscInfo> {
    let line = serde_json::to_string(&WprscControlRequest::Info {
        include_server: true,
    })
    .context(loc!(), "Failed to serialize wprsc info request.")?;
    let payload =
        control_server::send_request(control_socket_path, &line, timeout).location(loc!())?;
    serde_json::from_str(&payload).context(loc!(), "Failed to parse WprscInfo response.")
}

/// Discovers all sessions under `sessions_dir`, probes each control socket
/// (falling back to read-only supervisor liveness on probe failure), and
/// returns the aggregated [`TraySnapshot`], stopping early if `stop_flag` is set.
#[instrument(skip(stop_flag), level = "debug")]
pub fn poll_sessions_until(
    sessions_dir: &Path,
    probe_timeout: Duration,
    stop_flag: &AtomicBool,
) -> TraySnapshot {
    let records = match discover_session_records(sessions_dir) {
        Ok(records) => records,
        Err(err) => {
            warn!("Failed to discover wprs sessions: {err:#}");
            return TraySnapshot::from_sessions(Vec::new());
        },
    };

    let mut sessions = Vec::with_capacity(records.len());
    for record in records {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        match probe_session_info(Path::new(&record.control_socket_path), probe_timeout) {
            Ok(info) => {
                let health = classify_session_health(Some(&info), None);
                sessions.push(SessionSnapshot {
                    record,
                    health,
                    info: Some(info),
                    probe_error: None,
                    supervisor_alive: None,
                });
            },
            Err(err) => {
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                let supervisor_alive = check_supervisor_alive(&record, DEFAULT_LIVENESS_TIMEOUT);
                let health = classify_session_health(None, supervisor_alive);
                sessions.push(SessionSnapshot {
                    record,
                    health,
                    info: None,
                    probe_error: Some(err.to_string()),
                    supervisor_alive,
                });
            },
        }
    }

    TraySnapshot::from_sessions(sessions)
}

/// Discovers all sessions under `sessions_dir`, probes each control socket
/// (falling back to read-only supervisor liveness on probe failure), and
/// returns the aggregated [`TraySnapshot`].
#[instrument(level = "debug")]
pub fn poll_sessions(sessions_dir: &Path, probe_timeout: Duration) -> TraySnapshot {
    let never_stop = AtomicBool::new(false);
    poll_sessions_until(sessions_dir, probe_timeout, &never_stop)
}

/// Pure argv command specification executed directly without a shell.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CommandSpec {
    pub program: OsString,
    pub args: Vec<OsString>,
}

fn is_safe_cli_arg(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('-') && !value.contains('\0')
}

/// Plans argv commands for detaching a session: `<wprs-bin> detach <dest>`,
/// falling back to `systemctl --user stop <unit_name>` if `wprs-bin` is
/// unavailable and `supervisor == "systemd"`.
pub fn plan_detach_commands(
    wprs_bin: &Path,
    destination: &str,
    supervisor: &str,
    unit_name: Option<&str>,
) -> Vec<CommandSpec> {
    let mut commands = Vec::new();
    if is_safe_cli_arg(destination) {
        commands.push(CommandSpec {
            program: wprs_bin.as_os_str().to_os_string(),
            args: vec![OsString::from("detach"), OsString::from(destination)],
        });
    }
    if supervisor == "systemd"
        && let Some(unit) = unit_name
        && is_safe_cli_arg(unit)
    {
        commands.push(CommandSpec {
            program: OsString::from("systemctl"),
            args: vec![
                OsString::from("--user"),
                OsString::from("stop"),
                OsString::from(unit),
            ],
        });
    }
    commands
}

/// Plans argv commands for restarting `wprsd`: `<wprs-bin> restart-wprsd <dest>`,
/// falling back to `systemctl --user restart wprsd.service` if `wprs-bin` is
/// unavailable and `transport == "local"`. Returns an empty list for
/// `transport == "direct"`, where no remote daemon control channel exists.
pub fn plan_restart_wprsd_commands(
    wprs_bin: &Path,
    destination: &str,
    transport: &str,
) -> Vec<CommandSpec> {
    if transport == "direct" {
        return Vec::new();
    }
    let mut commands = Vec::new();
    if is_safe_cli_arg(destination) {
        commands.push(CommandSpec {
            program: wprs_bin.as_os_str().to_os_string(),
            args: vec![OsString::from("restart-wprsd"), OsString::from(destination)],
        });
    }
    if transport == "local" {
        commands.push(CommandSpec {
            program: OsString::from("systemctl"),
            args: vec![
                OsString::from("--user"),
                OsString::from("restart"),
                OsString::from("wprsd.service"),
            ],
        });
    }
    commands
}

/// Ordered clipboard helper argv specs (`wl-copy`, `xclip`, `xsel`).
pub const fn plan_clipboard_commands() -> [(&'static str, &'static [&'static str]); 3] {
    [
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ]
}

/// Executes the first available command in `commands` (falling back to the next
/// entry only when `spawn` fails with [`io::ErrorKind::NotFound`]).
#[instrument(skip(commands), fields(candidates = commands.len()), level = "debug")]
pub fn run_command_with_fallback(commands: &[CommandSpec], timeout: Duration) -> Result<()> {
    if commands.is_empty() {
        bail!("No valid command available to execute.");
    }
    let mut last_not_found: Option<String> = None;
    for spec in commands {
        let mut cmd = Command::new(&spec.program);
        systemd::scrub_child_command_env(&mut cmd);
        cmd.args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        match cmd.spawn() {
            Ok(mut child) => {
                let status = wait_child_bounded(&mut child, timeout).location(loc!())?;
                if status.success() {
                    return Ok(());
                }
                bail!(
                    "Command {:?} exited with status {status}.",
                    spec.program.to_string_lossy(),
                );
            },
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                last_not_found = Some(format!(
                    "Executable {:?} not found.",
                    spec.program.to_string_lossy()
                ));
            },
            Err(err) => {
                return Err(err).with_context(loc!(), || {
                    format!("Failed to spawn {:?}.", spec.program.to_string_lossy())
                });
            },
        }
    }
    Err(anyhow!(
        "{}",
        last_not_found.unwrap_or_else(|| "No command could be spawned.".to_string())
    ))
}

/// Copies `text` to the desktop clipboard using `wl-copy`, falling back to
/// `xclip -selection clipboard` and `xsel --clipboard --input`.
#[instrument(skip(text), fields(bytes = text.len()), level = "debug")]
pub fn copy_text_to_clipboard(text: &str, timeout: Duration) -> Result<()> {
    let mut last_error: Option<String> = None;
    for (program, args) in plan_clipboard_commands() {
        let mut cmd = Command::new(program);
        systemd::scrub_child_command_env(&mut cmd);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                last_error = Some(format!("{program} not found"));
                continue;
            },
            Err(err) => {
                last_error = Some(format!("{program} spawn error: {err}"));
                continue;
            },
        };
        if let Some(mut stdin) = child.stdin.take()
            && let Err(err) = stdin.write_all(text.as_bytes())
        {
            last_error = Some(format!("{program} stdin write failed: {err}"));
            let _ = child.kill();
            let _ = child.wait();
            continue;
        }
        match wait_child_bounded(&mut child, timeout) {
            Ok(status) if status.success() => return Ok(()),
            Ok(status) => {
                last_error = Some(format!("{program} exited with {status}"));
            },
            Err(err) => {
                last_error = Some(format!("{program} timed out: {err:#}"));
            },
        }
    }
    bail!(
        "Failed to copy text to clipboard ({}).",
        last_error.unwrap_or_else(|| "no clipboard utility available".to_string())
    )
}

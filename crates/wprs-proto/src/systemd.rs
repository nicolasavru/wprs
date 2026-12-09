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

//! Lightweight zero-dependency systemd socket activation (`LISTEN_FDS` /
//! `LISTEN_PID` / `LISTEN_FDNAMES`), `--wayland-fd` adoption, and `$NOTIFY_SOCKET`
//! (`sd_notify` / watchdog) support for `wprsd`.

use std::env;
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs::File;
use std::io;
use std::io::Read;
use std::mem;
#[cfg(target_os = "linux")]
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::fd::BorrowedFd;
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::SocketAddr;
use std::os::unix::net::UnixDatagram;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Component;
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::process;
use std::process::Command;
use std::ptr;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::Ordering;
use std::time::Duration;

use calloop::EventSource;
use calloop::Interest;
use calloop::Mode;
use calloop::Poll;
use calloop::PostAction;
use calloop::Readiness;
use calloop::Token;
use calloop::TokenFactory;
use calloop::generic::Generic;
use nix::errno::Errno;
#[cfg(target_os = "linux")]
use nix::fcntl;
#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::FdFlag;
#[cfg(target_os = "linux")]
use nix::sys::socket;
#[cfg(target_os = "linux")]
use nix::sys::socket::UnixAddr;
#[cfg(target_os = "linux")]
use nix::sys::socket::sockopt;

use crate::prelude::*;

/// First file descriptor number assigned by systemd socket activation
/// (`SD_LISTEN_FDS_START` in `sd_listen_fds(3)`).
pub const SD_LISTEN_FDS_START: RawFd = 3;

/// `sd_notify` status string reported while `wprsd` is listening without an
/// attached `wprsc` client.
pub const STATUS_DETACHED: &str = "Listening (detached)";

/// `sd_notify` status string reported while a `wprsc` client is attached.
pub const STATUS_ATTACHED: &str = "Client attached";

const MAX_LISTEN_FDS: usize = 64;
const MIN_WATCHDOG_INTERVAL: Duration = Duration::from_millis(100);

const ENV_LISTEN_PID: &str = "LISTEN_PID";
const ENV_LISTEN_FDS: &str = "LISTEN_FDS";
const ENV_LISTEN_FDNAMES: &str = "LISTEN_FDNAMES";
const ENV_NOTIFY_SOCKET: &str = "NOTIFY_SOCKET";
const ENV_WATCHDOG_USEC: &str = "WATCHDOG_USEC";
const ENV_WATCHDOG_PID: &str = "WATCHDOG_PID";

/// Snapshot of systemd socket-activation and notification environment variables
/// captured once during single-threaded startup before scrubbing them from the
/// process environment.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SystemdEnv {
    pub listen_pid: Option<String>,
    pub listen_fds: Option<String>,
    pub listen_fdnames: Option<String>,
    pub notify_socket: Option<OsString>,
    pub watchdog_usec: Option<String>,
    pub watchdog_pid: Option<String>,
}

/// Logical role assigned to an inherited listening socket file descriptor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ListenFdRole {
    /// Client transport socket (`wprs.sock`).
    Transport,
    /// Wayland display socket (`wprs-0`).
    Wayland,
}

/// Resolved file descriptor assignments from `LISTEN_FDS` / `LISTEN_FDNAMES`
/// and `--wayland-fd`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResolvedListenFds {
    pub transport_fd: Option<RawFd>,
    pub wayland_fd: Option<RawFd>,
}

/// Validated, `FD_CLOEXEC`-marked listening `AF_UNIX` `SOCK_STREAM` socket
/// adopted from systemd or `--wayland-fd`.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct AdoptedListener {
    pub listener: UnixListener,
    pub bound_path: Option<PathBuf>,
}

/// Result of systemd startup activation for `wprsd`.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct SystemdActivation {
    pub transport_listener: Option<AdoptedListener>,
    pub wayland_listener: Option<AdoptedListener>,
    pub notifier: SystemdNotifier,
}

#[derive(Debug)]
struct NotifySocket {
    socket: UnixDatagram,
    addr: SocketAddr,
}

/// Lightweight zero-dependency `$NOTIFY_SOCKET` `sd_notify` sender and watchdog
/// configuration.
///
/// Cloning is cheap (`Arc` bump). All notification methods are non-blocking,
/// thread-safe, and ignore non-fatal send errors so a missing, unreachable, or
/// full `$NOTIFY_SOCKET` never crashes or stalls `wprsd`.
#[derive(Clone, Debug, Default)]
pub struct SystemdNotifier {
    inner: Option<Arc<NotifySocket>>,
    watchdog_interval: Option<Duration>,
}

const SYSTEMD_ENV_KEYS: [&str; 6] = [
    ENV_LISTEN_PID,
    ENV_LISTEN_FDS,
    ENV_LISTEN_FDNAMES,
    ENV_NOTIFY_SOCKET,
    ENV_WATCHDOG_USEC,
    ENV_WATCHDOG_PID,
];

/// Captures `LISTEN_PID`, `LISTEN_FDS`, `LISTEN_FDNAMES`, `NOTIFY_SOCKET`,
/// `WATCHDOG_USEC`, and `WATCHDOG_PID` from the current process environment
/// without mutating it.
pub fn capture_systemd_env() -> SystemdEnv {
    let read_lossy = |key: &str| -> Option<String> {
        env::var_os(key).map(|v| v.to_string_lossy().into_owned())
    };

    SystemdEnv {
        listen_pid: read_lossy(ENV_LISTEN_PID),
        listen_fds: read_lossy(ENV_LISTEN_FDS),
        listen_fdnames: read_lossy(ENV_LISTEN_FDNAMES),
        notify_socket: env::var_os(ENV_NOTIFY_SOCKET),
        watchdog_usec: read_lossy(ENV_WATCHDOG_USEC),
        watchdog_pid: read_lossy(ENV_WATCHDOG_PID),
    }
}

/// Removes all systemd socket-activation and notification variables from a
/// child [`Command`]'s environment so spawned helpers (such as XWayland
/// backends) cannot inherit `LISTEN_*` or spoof `sd_notify`/`WATCHDOG`.
pub fn scrub_child_command_env(cmd: &mut Command) {
    for key in SYSTEMD_ENV_KEYS {
        cmd.env_remove(key);
    }
}

/// Captures `LISTEN_PID`, `LISTEN_FDS`, `LISTEN_FDNAMES`, `NOTIFY_SOCKET`,
/// `WATCHDOG_USEC`, and `WATCHDOG_PID` and removes all of them from the current
/// process environment so child processes (such as XWayland backends) cannot
/// inherit socket-activation state or spoof readiness/watchdog messages.
///
/// # Safety
///
/// The caller must ensure no other threads exist in the current process (or
/// that no other thread concurrently reads or writes the process environment)
/// for the duration of this call, as required by [`std::env::remove_var`].
pub unsafe fn take_systemd_env() -> SystemdEnv {
    let captured = capture_systemd_env();

    for key in SYSTEMD_ENV_KEYS {
        // SAFETY:
        // Operation: `std::env::remove_var(key)`.
        // Contract from `std::env::remove_var`: no other thread may
        // concurrently read or mutate the process environment.
        // Evidence:
        // - By this function's `# Safety` precondition, the caller guarantees
        //   single-threaded execution (no concurrent environment access) for
        //   the duration of this call.
        // - No threads are spawned inside this function.
        unsafe {
            env::remove_var(key);
        }
    }

    captured
}

/// Parses `LISTEN_PID`, `LISTEN_FDS`, and optional `LISTEN_FDNAMES` from `env`
/// for `current_pid`, returning `(fd, optional_name)` pairs starting at
/// [`SD_LISTEN_FDS_START`] (`3`).
///
/// Returns an empty vector when `LISTEN_PID` is unset, matches a different PID,
/// or `LISTEN_FDS` is unset/zero. Fails loudly on malformed `LISTEN_PID`,
/// `LISTEN_FDS`, or `LISTEN_FDNAMES` count mismatches.
pub fn parse_listen_fds_env(
    env: &SystemdEnv,
    current_pid: u32,
) -> Result<Vec<(RawFd, Option<String>)>> {
    let Some(pid_raw) = env.listen_pid.as_deref().filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let listen_pid: u32 = pid_raw.parse().with_context(loc!(), || {
        format!("Invalid {ENV_LISTEN_PID} {pid_raw:?}: expected a positive process ID.")
    })?;
    if listen_pid != current_pid {
        debug!(
            listen_pid,
            current_pid, "Ignoring {ENV_LISTEN_PID}/{ENV_LISTEN_FDS} intended for another process.",
        );
        return Ok(Vec::new());
    }

    let Some(fds_raw) = env.listen_fds.as_deref().filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let fd_count: usize = fds_raw.parse().with_context(loc!(), || {
        format!("Invalid {ENV_LISTEN_FDS} {fds_raw:?}: expected a non-negative integer.")
    })?;
    if fd_count == 0 {
        return Ok(Vec::new());
    }
    if fd_count > MAX_LISTEN_FDS {
        bail!("{ENV_LISTEN_FDS}={fd_count} exceeds maximum supported ({MAX_LISTEN_FDS}).");
    }

    let names: Vec<Option<String>> = match env.listen_fdnames.as_deref().filter(|s| !s.is_empty()) {
        Some(raw_names) => {
            let parts: Vec<&str> = raw_names.split(':').collect();
            if parts.len() != fd_count {
                bail!(
                    "{ENV_LISTEN_FDNAMES} has {} entries, which does not match {ENV_LISTEN_FDS}={fd_count}.",
                    parts.len()
                );
            }
            parts
                .into_iter()
                .map(|part| (!part.is_empty()).then(|| part.to_string()))
                .collect()
        },
        None => vec![None; fd_count],
    };

    let mut entries = Vec::with_capacity(fd_count);
    for (idx, name) in names.into_iter().enumerate() {
        let offset = RawFd::try_from(idx).location(loc!())?;
        let fd = SD_LISTEN_FDS_START
            .checked_add(offset)
            .context(loc!(), "File descriptor number overflow in LISTEN_FDS.")?;
        entries.push((fd, name));
    }
    Ok(entries)
}

fn role_from_fd_name(name: &str) -> Option<ListenFdRole> {
    match name {
        "wprs" | "wprsd" | "transport" => Some(ListenFdRole::Transport),
        "wayland" | "wayland-display" => Some(ListenFdRole::Wayland),
        _ => None,
    }
}

fn is_default_single_socket_name(name: Option<&str>) -> bool {
    match name {
        None | Some("" | "unknown") => true,
        Some(unit) => unit.ends_with(".socket"),
    }
}

/// Classifies parsed `LISTEN_FDS` / `LISTEN_FDNAMES` entries and an optional
/// `--wayland-fd` CLI override into transport and Wayland socket roles.
///
/// Naming rules:
/// - `"wprs"`, `"wprsd"`, or `"transport"` -> [`ListenFdRole::Transport`]
/// - `"wayland"` or `"wayland-display"` -> [`ListenFdRole::Wayland`]
/// - A single unnamed fd (or generic systemd default unit name such as
///   `"wprsd.socket"` / `"unknown"`) defaults to [`ListenFdRole::Transport`].
/// - Two or more fds require explicit recognized names (fails loudly if
///   unnamed, unknown, or duplicated).
/// - Fails loudly if `--wayland-fd` is `< 3`, conflicts with a `wayland`
///   socket from `LISTEN_FDS`, or duplicates the transport fd.
pub fn classify_listen_fds(
    fds: &[(RawFd, Option<String>)],
    cli_wayland_fd: Option<RawFd>,
) -> Result<ResolvedListenFds> {
    let mut resolved = ResolvedListenFds::default();

    if fds.len() == 1 {
        let (fd, name) = &fds[0];
        if *fd < SD_LISTEN_FDS_START {
            bail!(
                "Invalid socket-activated fd {fd}: expected file descriptor >= {SD_LISTEN_FDS_START}."
            );
        }
        let role = match name.as_deref().and_then(role_from_fd_name) {
            Some(role) => role,
            None if is_default_single_socket_name(name.as_deref()) => ListenFdRole::Transport,
            None => {
                let raw = name.as_deref().unwrap_or("");
                bail!(
                    "Unrecognized {ENV_LISTEN_FDNAMES} entry {raw:?} for fd {fd}: expected \"wprs\"/\"wprsd\"/\"transport\" or \"wayland\"/\"wayland-display\"."
                );
            },
        };
        match role {
            ListenFdRole::Transport => resolved.transport_fd = Some(*fd),
            ListenFdRole::Wayland => resolved.wayland_fd = Some(*fd),
        }
    } else if fds.len() >= 2 {
        for (fd, name) in fds {
            if *fd < SD_LISTEN_FDS_START {
                bail!(
                    "Invalid socket-activated fd {fd}: expected file descriptor >= {SD_LISTEN_FDS_START}."
                );
            }
            let Some(role) = name.as_deref().and_then(role_from_fd_name) else {
                bail!(
                    "Received {} socket-activated file descriptors with unrecognized or missing name {:?} on fd {fd}: set FileDescriptorName=wprs and FileDescriptorName=wayland in your .socket units.",
                    fds.len(),
                    name.as_deref().unwrap_or("<unnamed>")
                );
            };
            match role {
                ListenFdRole::Transport => {
                    if let Some(prev) = resolved.transport_fd {
                        bail!(
                            "Duplicate transport socket in {ENV_LISTEN_FDS}/{ENV_LISTEN_FDNAMES} (fds {prev} and {fd})."
                        );
                    }
                    resolved.transport_fd = Some(*fd);
                },
                ListenFdRole::Wayland => {
                    if let Some(prev) = resolved.wayland_fd {
                        bail!(
                            "Duplicate Wayland socket in {ENV_LISTEN_FDS}/{ENV_LISTEN_FDNAMES} (fds {prev} and {fd})."
                        );
                    }
                    resolved.wayland_fd = Some(*fd);
                },
            }
        }
    }

    if let Some(wfd) = cli_wayland_fd {
        if wfd < SD_LISTEN_FDS_START {
            bail!(
                "Invalid --wayland-fd {wfd}: expected an inherited file descriptor >= {SD_LISTEN_FDS_START}."
            );
        }
        if let Some(existing) = resolved.wayland_fd {
            bail!(
                "Conflicting Wayland socket sources: both {ENV_LISTEN_FDS} (fd {existing}) and --wayland-fd {wfd} were specified."
            );
        }
        if resolved.transport_fd == Some(wfd) {
            bail!(
                "Conflicting file descriptor {wfd}: --wayland-fd duplicates the socket-activated transport fd."
            );
        }
        resolved.wayland_fd = Some(wfd);
    }

    Ok(resolved)
}

/// Computes the systemd watchdog keepalive interval from `WATCHDOG_USEC` and
/// optional `WATCHDOG_PID` for `current_pid`.
///
/// Returns `Some(max(WATCHDOG_USEC / 2, 100ms))` when enabled for this process,
/// or `None` when `WATCHDOG_USEC` is unset/zero/invalid or `WATCHDOG_PID` does
/// not match `current_pid`.
pub fn watchdog_interval(
    watchdog_usec: Option<&str>,
    watchdog_pid: Option<&str>,
    current_pid: u32,
) -> Option<Duration> {
    let raw_usec = watchdog_usec.filter(|s| !s.is_empty())?;
    let usec: u64 = match raw_usec.parse() {
        Ok(val) if val > 0 => val,
        Ok(_) => return None,
        Err(err) => {
            warn!("Ignoring invalid {ENV_WATCHDOG_USEC} {raw_usec:?}: {err}");
            return None;
        },
    };
    if let Some(raw_pid) = watchdog_pid.filter(|s| !s.is_empty()) {
        match raw_pid.parse::<u32>() {
            Ok(pid) if pid == current_pid => {},
            Ok(pid) => {
                debug!(
                    watchdog_pid = pid,
                    current_pid, "Ignoring {ENV_WATCHDOG_USEC} intended for another process.",
                );
                return None;
            },
            Err(err) => {
                warn!("Ignoring invalid {ENV_WATCHDOG_PID} {raw_pid:?}: {err}");
                return None;
            },
        }
    }
    Some(Duration::from_micros(usec / 2).max(MIN_WATCHDOG_INTERVAL))
}

fn sanitize_status(status: &str) -> String {
    status
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect()
}

/// Formats an `sd_notify` `READY=1` payload with an optional single-line
/// `STATUS=...` field.
pub fn format_ready_payload(status: &str) -> String {
    let clean = sanitize_status(status);
    if clean.is_empty() {
        "READY=1".to_string()
    } else {
        format!("READY=1\nSTATUS={clean}")
    }
}

/// Formats an `sd_notify` single-line `STATUS=...` payload.
pub fn format_status_payload(status: &str) -> String {
    let clean = sanitize_status(status);
    format!("STATUS={clean}")
}

/// Derives the `WAYLAND_DISPLAY` value (for logging and spawning XWayland) from
/// an inherited Wayland listener's bound filesystem path.
///
/// When `bound_path` is a direct child of `runtime_dir` (`XDG_RUNTIME_DIR`),
/// returns the short socket filename (e.g. `"wprs-0"`). When `bound_path` is an
/// absolute path elsewhere, returns the full path so `wayland-client` connects
/// directly to it. Falls back to `configured_display` if `bound_path` is absent
/// or non-UTF-8.
pub fn derive_wayland_display(
    bound_path: Option<&Path>,
    runtime_dir: Option<&Path>,
    configured_display: &str,
) -> String {
    let Some(path) = bound_path else {
        return configured_display.to_string();
    };
    if let Some(dir) = runtime_dir
        && let Ok(rel) = path.strip_prefix(dir)
    {
        let mut comps = rel.components();
        if let (Some(Component::Normal(name)), None) = (comps.next(), comps.next())
            && let Some(name_str) = name.to_str()
            && !name_str.is_empty()
        {
            return name_str.to_string();
        }
    }
    if path.is_absolute()
        && let Some(path_str) = path.to_str()
        && !path_str.is_empty()
    {
        return path_str.to_string();
    }
    configured_display.to_string()
}

fn parse_notify_socket_addr(raw: &OsStr) -> Result<SocketAddr> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() {
        bail!("{ENV_NOTIFY_SOCKET} is empty.");
    }
    if bytes[0] == b'@' {
        if bytes.len() == 1 {
            bail!("{ENV_NOTIFY_SOCKET} abstract socket name is empty.");
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            return SocketAddr::from_abstract_name(&bytes[1..]).with_context(loc!(), || {
                format!("Invalid abstract {ENV_NOTIFY_SOCKET} {raw:?}.")
            });
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            bail!("Abstract {ENV_NOTIFY_SOCKET} addresses are only supported on Linux.");
        }
    }
    if bytes[0] == b'/' {
        return SocketAddr::from_pathname(Path::new(raw)).with_context(loc!(), || {
            format!("Invalid {ENV_NOTIFY_SOCKET} path {raw:?}.")
        });
    }
    bail!(
        "Invalid {ENV_NOTIFY_SOCKET} {raw:?}: expected an absolute path ('/...') or abstract socket ('@...')."
    );
}

impl SystemdNotifier {
    /// Creates a [`SystemdNotifier`] targeting `notify_socket` (absolute
    /// filesystem path or Linux `'@'` abstract socket), failing loudly if the
    /// address is invalid or the datagram socket cannot be created.
    #[instrument(skip(notify_socket), level = "debug")]
    pub fn try_new(notify_socket: &OsStr, watchdog_interval: Option<Duration>) -> Result<Self> {
        let addr = parse_notify_socket_addr(notify_socket).location(loc!())?;
        let socket = UnixDatagram::unbound().location(loc!())?;
        socket.set_nonblocking(true).location(loc!())?;
        Ok(Self {
            inner: Some(Arc::new(NotifySocket { socket, addr })),
            watchdog_interval,
        })
    }

    /// Creates a [`SystemdNotifier`] from a captured [`SystemdEnv`], returning
    /// a disabled no-op notifier when `NOTIFY_SOCKET` is unset or invalid.
    #[instrument(skip(env), fields(current_pid), level = "debug")]
    pub fn from_env(env: &SystemdEnv, current_pid: u32) -> Self {
        let Some(raw_socket) = env.notify_socket.as_deref().filter(|s| !s.is_empty()) else {
            return Self::default();
        };
        let wd_interval = watchdog_interval(
            env.watchdog_usec.as_deref(),
            env.watchdog_pid.as_deref(),
            current_pid,
        );
        match Self::try_new(raw_socket, wd_interval) {
            Ok(notifier) => {
                debug!(
                    notify_socket = ?raw_socket,
                    watchdog_interval = ?wd_interval,
                    "Configured systemd sd_notify notifier.",
                );
                notifier
            },
            Err(err) => {
                warn!("Disabling systemd sd_notify due to invalid {ENV_NOTIFY_SOCKET}: {err:#}");
                Self::default()
            },
        }
    }

    /// Returns whether `$NOTIFY_SOCKET` is active.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    /// Returns the configured watchdog keepalive interval when both
    /// `$NOTIFY_SOCKET` and a matching `WATCHDOG_USEC` are active.
    #[inline]
    pub const fn watchdog_interval(&self) -> Option<Duration> {
        self.watchdog_interval
    }

    fn send_raw(&self, payload: &str) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        match inner.socket.send_to_addr(payload.as_bytes(), &inner.addr) {
            Ok(written) if written == payload.len() => true,
            Ok(written) => {
                warn!(
                    written,
                    expected = payload.len(),
                    "Truncated sd_notify datagram.",
                );
                false
            },
            Err(err) => {
                debug!("Ignoring non-fatal sd_notify send error: {err}");
                false
            },
        }
    }

    /// Sends `READY=1` (with `STATUS={status}` when non-empty).
    #[instrument(skip(self), level = "debug")]
    pub fn notify_ready(&self, status: &str) -> bool {
        let payload = format_ready_payload(status);
        self.send_raw(&payload)
    }

    /// Sends `STATUS={status}`.
    #[instrument(skip(self), level = "debug")]
    pub fn notify_status(&self, status: &str) -> bool {
        let payload = format_status_payload(status);
        self.send_raw(&payload)
    }

    /// Sends `WATCHDOG=1`.
    pub fn notify_watchdog(&self) -> bool {
        self.send_raw("WATCHDOG=1")
    }

    /// Sends `STOPPING=1`.
    #[instrument(skip(self), level = "debug")]
    pub fn notify_stopping(&self) -> bool {
        self.send_raw("STOPPING=1")
    }
}

#[cfg(target_os = "linux")]
fn validate_listening_unix_socket_options(fd: BorrowedFd<'_>, raw_fd: RawFd) -> Result<()> {
    let sock_type = socket::getsockopt(&fd, sockopt::SockType).with_context(loc!(), || {
        format!("Failed to query SO_TYPE on inherited fd {raw_fd}.")
    })?;
    if sock_type != socket::SockType::Stream {
        bail!("Inherited fd {raw_fd} has socket type {sock_type:?}: expected SOCK_STREAM.");
    }
    let listening = socket::getsockopt(&fd, sockopt::AcceptConn).with_context(loc!(), || {
        format!("Failed to query SO_ACCEPTCONN on inherited fd {raw_fd}.")
    })?;
    if !listening {
        bail!("Inherited fd {raw_fd} is not a listening socket (SO_ACCEPTCONN == 0).");
    }
    Ok(())
}

/// Validates that `fd` is an `AF_UNIX`, `SOCK_STREAM` socket currently in the
/// listening state (`SO_ACCEPTCONN == 1`), returning its bound filesystem path
/// when path-backed.
#[cfg(target_os = "linux")]
pub fn validate_listening_unix_socket(fd: BorrowedFd<'_>) -> Result<Option<PathBuf>> {
    let raw_fd = fd.as_raw_fd();
    let addr = socket::getsockname::<UnixAddr>(raw_fd).with_context(loc!(), || {
        format!("Inherited fd {raw_fd} is not an AF_UNIX socket.")
    })?;
    validate_listening_unix_socket_options(fd, raw_fd)?;
    Ok(addr.path().map(Path::to_path_buf))
}

/// Validates an owned file descriptor as a listening `AF_UNIX` `SOCK_STREAM`
/// socket, sets `FD_CLOEXEC`, and converts it into an [`AdoptedListener`].
#[cfg(target_os = "linux")]
pub fn prepare_inherited_listener(fd: OwnedFd) -> Result<AdoptedListener> {
    let bound_path = validate_listening_unix_socket(fd.as_fd()).location(loc!())?;
    let raw_fd = fd.as_raw_fd();
    fcntl::fcntl(&fd, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)).with_context(loc!(), || {
        format!("Failed to set FD_CLOEXEC on inherited socket fd {raw_fd}.")
    })?;
    Ok(AdoptedListener {
        listener: UnixListener::from(fd),
        bound_path,
    })
}

/// Validates that `raw_fd` is an open, listening `AF_UNIX` `SOCK_STREAM` socket
/// with `raw_fd >= SD_LISTEN_FDS_START`, without taking ownership of `raw_fd`.
///
/// # Safety
///
/// The caller must ensure `raw_fd` is not concurrently closed or reassigned on
/// another thread for the duration of this call.
#[cfg(target_os = "linux")]
unsafe fn validate_raw_listening_socket(raw_fd: RawFd) -> Result<Option<PathBuf>> {
    if raw_fd < SD_LISTEN_FDS_START {
        bail!(
            "Invalid inherited socket fd {raw_fd}: expected file descriptor >= {SD_LISTEN_FDS_START}."
        );
    }
    // `getsockname` takes `RawFd` safely and returns `EBADF` for closed fds,
    // `ENOTSOCK` for non-sockets, and `EINVAL` for non-`AF_UNIX` sockets.
    let addr = socket::getsockname::<UnixAddr>(raw_fd).with_context(loc!(), || {
        format!("Inherited fd {raw_fd} is not an open AF_UNIX socket.")
    })?;
    // SAFETY:
    // Operation: `BorrowedFd::borrow_raw(raw_fd)`.
    // Contract from `BorrowedFd::borrow_raw`: `raw_fd` must be a valid open
    // file descriptor (`!= -1`) and must remain open for the lifetime of the
    // returned `BorrowedFd`.
    // Evidence:
    // - `raw_fd >= SD_LISTEN_FDS_START` (`3`) was checked above, so `raw_fd != -1`.
    // - `socket::getsockname::<UnixAddr>(raw_fd)` just succeeded, proving
    //   `raw_fd` refers to an open kernel socket file descriptor.
    // - By this function's `# Safety` precondition, no other thread closes or
    //   reassigns `raw_fd` during this call.
    // - `borrowed` is confined to this stack frame and never escapes.
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw_fd) };
    validate_listening_unix_socket_options(borrowed, raw_fd)?;
    Ok(addr.path().map(Path::to_path_buf))
}

/// Takes exclusive ownership of an already-validated open listening socket fd,
/// sets `FD_CLOEXEC`, and wraps it as an [`AdoptedListener`].
///
/// # Safety
///
/// The caller must ensure `raw_fd` is an open file descriptor (`>= 0`) with no
/// other owner in this process. Exclusive ownership transfers to the returned
/// [`AdoptedListener`] (or the descriptor is closed on error inside this
/// function).
#[cfg(target_os = "linux")]
unsafe fn adopt_validated_listener(
    raw_fd: RawFd,
    bound_path: Option<PathBuf>,
) -> Result<AdoptedListener> {
    // SAFETY:
    // Operation: `OwnedFd::from_raw_fd(raw_fd)`.
    // Contract from `OwnedFd::from_raw_fd`: `raw_fd` must be a valid open file
    // descriptor (`!= -1`) with exclusive ownership transferred to `OwnedFd`.
    // Evidence:
    // - By this function's `# Safety` precondition, `raw_fd` is open (`>= 0`)
    //   and unowned by any other Rust value in this process.
    // Postcondition: `owned` exclusively owns `raw_fd` and closes it on drop
    // unless moved into `UnixListener`.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    fcntl::fcntl(&owned, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)).with_context(loc!(), || {
        format!("Failed to set FD_CLOEXEC on inherited socket fd {raw_fd}.")
    })?;
    Ok(AdoptedListener {
        listener: UnixListener::from(owned),
        bound_path,
    })
}

/// Validates and adopts socket-activated `LISTEN_FDS` and/or `--wayland-fd`
/// listeners and initializes [`SystemdNotifier`] from a captured [`SystemdEnv`].
///
/// All inherited file descriptors are validated before exclusive ownership is
/// taken so validation failures never close unrelated descriptors.
///
/// # Safety
///
/// The caller must ensure that any inherited file descriptors referenced by
/// `env` (`3..3 + LISTEN_FDS` when `LISTEN_PID` matches `process::id()`) and
/// `cli_wayland_fd` are not owned or concurrently closed by any other code in
/// this process. On `Ok`, exclusive ownership of every adopted descriptor
/// transfers to the returned [`UnixListener`]s.
#[cfg(target_os = "linux")]
#[instrument(skip(env), fields(cli_wayland_fd), level = "debug")]
pub unsafe fn activate_from_env(
    env: &SystemdEnv,
    cli_wayland_fd: Option<RawFd>,
) -> Result<SystemdActivation> {
    let current_pid = process::id();
    let parsed_fds = parse_listen_fds_env(env, current_pid).location(loc!())?;
    let resolved = classify_listen_fds(&parsed_fds, cli_wayland_fd).location(loc!())?;

    // Validate all candidate fds before taking `OwnedFd` ownership of any of them.
    let validated_transport = match resolved.transport_fd {
        Some(fd) => {
            // SAFETY:
            // Operation: `validate_raw_listening_socket(fd)`.
            // Contract: `fd` must not be concurrently closed or reassigned.
            // Evidence: By `activate_from_env`'s `# Safety` precondition, `fd`
            // came from `LISTEN_FDS` and is unowned and not closed elsewhere.
            let path = unsafe { validate_raw_listening_socket(fd) }.location(loc!())?;
            Some((fd, path))
        },
        None => None,
    };
    let validated_wayland = match resolved.wayland_fd {
        Some(fd) => {
            // SAFETY:
            // Operation: `validate_raw_listening_socket(fd)`.
            // Contract: `fd` must not be concurrently closed or reassigned.
            // Evidence: By `activate_from_env`'s `# Safety` precondition, `fd`
            // came from `LISTEN_FDS` or `cli_wayland_fd` and is unowned and not
            // closed elsewhere.
            let path = unsafe { validate_raw_listening_socket(fd) }.location(loc!())?;
            Some((fd, path))
        },
        None => None,
    };

    let transport_listener = match validated_transport {
        Some((fd, path)) => {
            // SAFETY:
            // Operation: `adopt_validated_listener(fd, path)`.
            // Contract: `fd` is open (`>= 0`) and exclusively owned by this call.
            // Evidence: `validate_raw_listening_socket(fd)` just verified `fd` is
            // an open `AF_UNIX` `SOCK_STREAM` listener (`>= 3`), `classify_listen_fds`
            // verified `transport_fd != wayland_fd`, and `activate_from_env`'s
            // `# Safety` precondition guarantees no other owner in this process.
            Some(unsafe { adopt_validated_listener(fd, path) }.location(loc!())?)
        },
        None => None,
    };
    let wayland_listener = match validated_wayland {
        Some((fd, path)) => {
            // SAFETY:
            // Operation: `adopt_validated_listener(fd, path)`.
            // Contract: `fd` is open (`>= 0`) and exclusively owned by this call.
            // Evidence: `validate_raw_listening_socket(fd)` just verified `fd` is
            // an open `AF_UNIX` `SOCK_STREAM` listener (`>= 3`), `classify_listen_fds`
            // verified `wayland_fd != transport_fd`, and `activate_from_env`'s
            // `# Safety` precondition guarantees no other owner in this process.
            Some(unsafe { adopt_validated_listener(fd, path) }.location(loc!())?)
        },
        None => None,
    };

    let notifier = SystemdNotifier::from_env(env, current_pid);

    Ok(SystemdActivation {
        transport_listener,
        wayland_listener,
        notifier,
    })
}

/// Calloop [`EventSource`] wrapping an inherited Wayland [`UnixListener`]
/// without creating a `.lock` file or unlinking the socket path on drop.
///
/// Unlike `wayland_server::ListeningSocket`, dropping this source closes only
/// this process's file descriptor so a service-manager-owned socket remains
/// bound and queued clients survive `wprsd` restarts.
// TODO: Replace with `smithay::wayland::socket::ListeningSocketSource::from_listener`
// (backed by `wayland_server::ListeningSocket::from_listener`) once upstream
// supports wrapping an externally bound `UnixListener` without creating a
// `.lock` file or unlinking the socket path on drop.
#[derive(Debug)]
pub struct InheritedSocketSource {
    socket: Generic<UnixListener>,
}

impl InheritedSocketSource {
    /// Configures `listener` as non-blocking and wraps it as a calloop event
    /// source yielding accepted [`UnixStream`] connections.
    pub fn new(listener: UnixListener) -> io::Result<Self> {
        listener.set_nonblocking(true)?;
        Ok(Self {
            socket: Generic::new(listener, Interest::READ, Mode::Level),
        })
    }
}

impl EventSource for InheritedSocketSource {
    type Event = UnixStream;
    type Metadata = ();
    type Ret = ();
    type Error = io::Error;

    fn process_events<F>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: F,
    ) -> io::Result<PostAction>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        self.socket.process_events(readiness, token, |_, listener| {
            loop {
                match listener.accept() {
                    Ok((stream, _)) => {
                        debug!(
                            client = ?stream,
                            "New Wayland client connected on inherited listening socket.",
                        );
                        callback(stream, &mut ());
                    },
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset
                        ) =>
                    {
                        debug!("Wayland client disconnected before accept completed: {err}");
                        continue;
                    },
                    Err(err) => return Err(err),
                }
            }
            Ok(PostAction::Continue)
        })
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.socket.register(poll, token_factory)
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.socket.reregister(poll, token_factory)
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.socket.unregister(poll)
    }
}

/// Termination signal delivered to [`TerminationSignalSource`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerminationSignal {
    SigInt,
    SigTerm,
}

static TERMINATION_PIPE_WRITE_FD: AtomicI32 = AtomicI32::new(-1);
static TERMINATION_PIPE_WRITE_OWNER: OnceLock<OwnedFd> = OnceLock::new();

extern "C" fn handle_termination_signal(sig: nix::libc::c_int) {
    let fd = TERMINATION_PIPE_WRITE_FD.load(Ordering::Acquire);
    if fd < 0 {
        return;
    }
    let byte = sig as u8;
    let saved_errno = Errno::last_raw();
    // SAFETY:
    // Operation: `libc::write(fd, &byte, 1)`.
    // Contract: Signal handlers may only call async-signal-safe functions;
    // `write(2)` is async-signal-safe per POSIX `signal-safety(7)`.
    // Evidence:
    // - `fd >= 0` was checked above and was published with `Release` only after
    //   storing its owning `OwnedFd` in `TERMINATION_PIPE_WRITE_OWNER`, so `fd`
    //   remains open and valid for the lifetime of the process.
    // - `&raw const byte` points to 1 initialized stack byte valid for the call.
    // - `errno` is saved before and restored after the call via `Errno`.
    unsafe {
        let _ = nix::libc::write(fd, (&raw const byte).cast(), 1);
    }
    Errno::set_raw(saved_errno);
}

/// Process-wide `SIGINT`/`SIGTERM` self-pipe [`EventSource`] for calloop.
///
/// Unlike `signalfd` (which misses signals delivered to third-party C/C++
/// background threads spawned before `main()`, such as Tracy), a process-wide
/// `sigaction` handler catches termination signals regardless of which thread
/// receives them and leaves the process signal mask unblocked for child
/// processes.
#[derive(Debug)]
pub struct TerminationSignalSource {
    read_end: Generic<File>,
}

impl TerminationSignalSource {
    /// Installs process-wide `SIGINT` and `SIGTERM` handlers (with
    /// `SA_RESTART | SA_RESETHAND`) wired into a non-blocking `O_CLOEXEC`
    /// self-pipe. May only be called once per process.
    #[instrument(level = "debug")]
    pub fn install() -> Result<Self> {
        let mut fds = [-1 as RawFd; 2];
        // SAFETY:
        // Operation: `libc::pipe2(fds.as_mut_ptr(), O_NONBLOCK | O_CLOEXEC)`.
        // Contract: `fds.as_mut_ptr()` must point to writable storage for 2
        // `c_int` values.
        // Evidence: `fds` is a local `[RawFd; 2]` array valid for writes of 2
        // `c_int` values.
        let rc = unsafe {
            nix::libc::pipe2(
                fds.as_mut_ptr(),
                nix::libc::O_NONBLOCK | nix::libc::O_CLOEXEC,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error())
                .context(loc!(), "Failed to create termination signal self-pipe.");
        }
        // SAFETY:
        // Operation: `OwnedFd::from_raw_fd(fds[0])` and `OwnedFd::from_raw_fd(fds[1])`.
        // Contract: Each fd must be a freshly opened valid descriptor (`!= -1`)
        // with exclusive ownership transferred to `OwnedFd`.
        // Evidence: `pipe2` just returned `0`, initializing `fds[0]` and
        // `fds[1]` to two distinct open pipe descriptors owned exclusively by
        // this function.
        let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        // SAFETY: Same proof as `read_fd` above (`pipe2` succeeded).
        let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };
        let write_raw = write_fd.as_raw_fd();

        if TERMINATION_PIPE_WRITE_OWNER.set(write_fd).is_err() {
            bail!("TerminationSignalSource::install may only be called once per process.");
        }
        TERMINATION_PIPE_WRITE_FD.store(write_raw, Ordering::Release);

        for sig in [nix::libc::SIGINT, nix::libc::SIGTERM] {
            // SAFETY:
            // Operation: `mem::zeroed::<libc::sigaction>()`,
            // `libc::sigemptyset`, and `libc::sigaction`.
            // Contract:
            // - `libc::sigaction` is a C POD struct for which all-zeros is a
            //   valid initial representation.
            // - `sa.sa_mask` is initialized via `sigemptyset` before calling
            //   `sigaction`.
            // - `handle_termination_signal` is an `extern "C" fn(c_int)` that
            //   calls only async-signal-safe operations and never unwinds.
            // Evidence: `TERMINATION_PIPE_WRITE_FD` was already published with
            // `Release` ordering above before registering the handler.
            unsafe {
                let mut sa: nix::libc::sigaction = mem::zeroed();
                sa.sa_sigaction = handle_termination_signal as *const () as nix::libc::sighandler_t;
                sa.sa_flags = nix::libc::SA_RESTART | nix::libc::SA_RESETHAND;
                if nix::libc::sigemptyset(&raw mut sa.sa_mask) != 0 {
                    return Err(io::Error::last_os_error())
                        .context(loc!(), "Failed to initialize sigaction mask.");
                }
                if nix::libc::sigaction(sig, &raw const sa, ptr::null_mut()) != 0 {
                    return Err(io::Error::last_os_error()).with_context(loc!(), || {
                        format!("Failed to install signal handler {sig}.")
                    });
                }
            }
        }

        Ok(Self {
            read_end: Generic::new(File::from(read_fd), Interest::READ, Mode::Level),
        })
    }
}

impl EventSource for TerminationSignalSource {
    type Event = TerminationSignal;
    type Metadata = ();
    type Ret = ();
    type Error = io::Error;

    fn process_events<F>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: F,
    ) -> io::Result<PostAction>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        self.read_end.process_events(readiness, token, |_, file| {
            let mut reader: &File = file;
            let mut buf = [0u8; 16];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        for &byte in &buf[..n] {
                            let sig = i32::from(byte);
                            if sig == nix::libc::SIGINT {
                                callback(TerminationSignal::SigInt, &mut ());
                            } else if sig == nix::libc::SIGTERM {
                                callback(TerminationSignal::SigTerm, &mut ());
                            }
                        }
                    },
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err),
                }
            }
            Ok(PostAction::Continue)
        })
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.read_end.register(poll, token_factory)
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.read_end.reregister(poll, token_factory)
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.read_end.unregister(poll)
    }
}

#[cfg(test)]
#[path = "systemd_tests.rs"]
mod tests;

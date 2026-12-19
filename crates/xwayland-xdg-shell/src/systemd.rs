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

//! Lightweight zero-dependency `$NOTIFY_SOCKET` (`sd_notify` / watchdog) and
//! `SIGINT`/`SIGTERM` self-pipe support for `xwayland-xdg-shell`.

use std::env;
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs::File;
use std::io;
use std::io::Read;
use std::mem;
use std::os::fd::AsRawFd;
use std::os::fd::OwnedFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::SocketAddr;
use std::os::unix::net::UnixDatagram;
use std::path::Path;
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
use nix::fcntl::OFlag;
use nix::unistd;

use crate::prelude::*;

const MIN_WATCHDOG_INTERVAL: Duration = Duration::from_millis(100);

const ENV_LISTEN_PID: &str = "LISTEN_PID";
const ENV_LISTEN_FDS: &str = "LISTEN_FDS";
const ENV_LISTEN_FDNAMES: &str = "LISTEN_FDNAMES";
const ENV_NOTIFY_SOCKET: &str = "NOTIFY_SOCKET";
const ENV_WATCHDOG_USEC: &str = "WATCHDOG_USEC";
const ENV_WATCHDOG_PID: &str = "WATCHDOG_PID";

const SYSTEMD_ENV_KEYS: [&str; 6] = [
    ENV_LISTEN_PID,
    ENV_LISTEN_FDS,
    ENV_LISTEN_FDNAMES,
    ENV_NOTIFY_SOCKET,
    ENV_WATCHDOG_USEC,
    ENV_WATCHDOG_PID,
];

/// Snapshot of systemd notification environment variables captured once during
/// single-threaded startup before scrubbing them from the process environment.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SystemdEnv {
    pub notify_socket: Option<OsString>,
    pub watchdog_usec: Option<String>,
    pub watchdog_pid: Option<String>,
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
/// full `$NOTIFY_SOCKET` never crashes or stalls `xwayland-xdg-shell`.
#[derive(Clone, Debug, Default)]
pub struct SystemdNotifier {
    inner: Option<Arc<NotifySocket>>,
    watchdog_interval: Option<Duration>,
}

/// Captures `NOTIFY_SOCKET`, `WATCHDOG_USEC`, and `WATCHDOG_PID` from the
/// current process environment without mutating it.
pub fn capture_systemd_env() -> SystemdEnv {
    let read_lossy = |key: &str| -> Option<String> {
        env::var_os(key).map(|v| v.to_string_lossy().into_owned())
    };

    SystemdEnv {
        notify_socket: env::var_os(ENV_NOTIFY_SOCKET),
        watchdog_usec: read_lossy(ENV_WATCHDOG_USEC),
        watchdog_pid: read_lossy(ENV_WATCHDOG_PID),
    }
}

/// Captures systemd notification variables and removes all systemd
/// socket-activation and notification variables from the current process
/// environment so child processes (such as `Xwayland`) cannot inherit
/// `LISTEN_*` or spoof readiness/watchdog messages.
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
        let (read_fd, write_fd) = unistd::pipe2(OFlag::O_NONBLOCK | OFlag::O_CLOEXEC)
            .context(loc!(), "Failed to create termination signal self-pipe.")?;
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

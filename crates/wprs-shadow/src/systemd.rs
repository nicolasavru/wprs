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

//! Systemd `sd_notify` (`READY=1`, `STOPPING=1`, `WATCHDOG=1`) helpers and a
//! process-wide `SIGINT`/`SIGTERM` self-pipe [`EventSource`] for `calloop`.

use std::env;
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs::File;
use std::io;
use std::io::Read;
use std::mem;
use std::os::fd::AsRawFd;
use std::os::fd::OwnedFd;
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::SocketAddr;
use std::os::unix::net::UnixDatagram;
use std::path::Path;
use std::process;
use std::ptr;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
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
use tracing::debug;
use tracing::warn;

#[cfg(test)]
#[path = "systemd_tests.rs"]
mod tests;

const MIN_WATCHDOG_INTERVAL: Duration = Duration::from_millis(100);
const ENV_NOTIFY_SOCKET: &str = "NOTIFY_SOCKET";
const ENV_WATCHDOG_USEC: &str = "WATCHDOG_USEC";
const ENV_WATCHDOG_PID: &str = "WATCHDOG_PID";

/// Snapshot of systemd notification and watchdog environment variables.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SystemdEnv {
    /// Raw `$NOTIFY_SOCKET` value.
    pub notify_socket: Option<OsString>,
    /// Raw `$WATCHDOG_USEC` value.
    pub watchdog_usec: Option<String>,
    /// Raw `$WATCHDOG_PID` value.
    pub watchdog_pid: Option<String>,
}

/// Captures `NOTIFY_SOCKET`, `WATCHDOG_USEC`, and `WATCHDOG_PID` from the environment.
pub fn capture_systemd_env() -> SystemdEnv {
    let read_lossy = |key: &str| env::var_os(key).map(|v| v.to_string_lossy().into_owned());
    SystemdEnv {
        notify_socket: env::var_os(ENV_NOTIFY_SOCKET),
        watchdog_usec: read_lossy(ENV_WATCHDOG_USEC),
        watchdog_pid: read_lossy(ENV_WATCHDOG_PID),
    }
}

/// Computes the watchdog keepalive interval (`max(WATCHDOG_USEC / 2, 100ms)`)
/// when `watchdog_usec` is enabled and `watchdog_pid` (if set) matches `current_pid`.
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
            warn!("Ignoring invalid {ENV_WATCHDOG_USEC} {raw_usec:?}: {err}.");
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
                warn!("Ignoring invalid {ENV_WATCHDOG_PID} {raw_pid:?}: {err}.");
                return None;
            },
        }
    }
    Some(Duration::from_micros(usec / 2).max(MIN_WATCHDOG_INTERVAL))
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
        return SocketAddr::from_abstract_name(&bytes[1..])
            .with_context(|| format!("Invalid abstract {ENV_NOTIFY_SOCKET} {raw:?}."));
    }
    if bytes[0] == b'/' {
        return SocketAddr::from_pathname(Path::new(raw))
            .with_context(|| format!("Invalid {ENV_NOTIFY_SOCKET} path {raw:?}."));
    }
    bail!(
        "Invalid {ENV_NOTIFY_SOCKET} {raw:?}: expected an absolute path ('/...') or abstract socket ('@...').",
    );
}

#[derive(Debug)]
struct NotifySocket {
    socket: UnixDatagram,
    addr: SocketAddr,
}

/// Non-blocking, thread-safe `$NOTIFY_SOCKET` sender and watchdog interval holder.
#[derive(Clone, Debug, Default)]
pub struct SystemdNotifier {
    inner: Option<Arc<NotifySocket>>,
    watchdog_interval: Option<Duration>,
}

impl SystemdNotifier {
    /// Creates a notifier targeting `notify_socket` (absolute path or Linux `'@'` abstract socket).
    pub fn try_new(notify_socket: &OsStr, watchdog_interval: Option<Duration>) -> Result<Self> {
        let addr = parse_notify_socket_addr(notify_socket)?;
        let socket = UnixDatagram::unbound()
            .context("Failed to create Unix datagram socket for sd_notify.")?;
        socket
            .set_nonblocking(true)
            .context("Failed to mark sd_notify socket non-blocking.")?;
        Ok(Self {
            inner: Some(Arc::new(NotifySocket { socket, addr })),
            watchdog_interval,
        })
    }

    /// Creates a notifier from `env` for `current_pid`, disabling notifications
    /// when `NOTIFY_SOCKET` is absent or invalid.
    pub fn from_env(env: &SystemdEnv, current_pid: u32) -> Self {
        let Some(raw_socket) = env.notify_socket.as_deref().filter(|s| !s.is_empty()) else {
            return Self::default();
        };
        let interval = watchdog_interval(
            env.watchdog_usec.as_deref(),
            env.watchdog_pid.as_deref(),
            current_pid,
        );
        match Self::try_new(raw_socket, interval) {
            Ok(notifier) => notifier,
            Err(err) => {
                warn!("Disabling systemd sd_notify due to invalid {ENV_NOTIFY_SOCKET}: {err:#}");
                Self::default()
            },
        }
    }

    /// Creates a notifier from the current process environment.
    pub fn from_current_env() -> Self {
        Self::from_env(&capture_systemd_env(), process::id())
    }

    /// Returns whether `$NOTIFY_SOCKET` is active.
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    /// Returns the configured watchdog keepalive interval, if enabled.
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
                debug!("Ignoring non-fatal sd_notify send error: {err}.");
                false
            },
        }
    }

    /// Sends `READY=1` (with an optional single-line `STATUS=` suffix).
    pub fn notify_ready(&self, status: &str) -> bool {
        let clean: String = status
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .collect();
        if clean.is_empty() {
            self.send_raw("READY=1")
        } else {
            self.send_raw(&format!("READY=1\nSTATUS={clean}"))
        }
    }

    /// Sends `WATCHDOG=1`.
    pub fn notify_watchdog(&self) -> bool {
        self.send_raw("WATCHDOG=1")
    }

    /// Sends `STOPPING=1`.
    pub fn notify_stopping(&self) -> bool {
        self.send_raw("STOPPING=1")
    }
}

/// Termination signal delivered by [`TerminationSignalSource`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerminationSignal {
    /// `SIGINT`.
    SigInt,
    /// `SIGTERM`.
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
    // `write(2)` is async-signal-safe per POSIX `signal-safety(7)`. `fd >= 0`
    // was verified above and was published with `Release` only after storing
    // its owning `OwnedFd` in `TERMINATION_PIPE_WRITE_OWNER`, so it stays open
    // for the lifetime of the process. `&raw const byte` points to 1
    // initialized stack byte valid for the call, and `errno` is restored below.
    unsafe {
        let _ = nix::libc::write(fd, (&raw const byte).cast(), 1);
    }
    Errno::set_raw(saved_errno);
}

/// Process-wide `SIGINT`/`SIGTERM` self-pipe [`EventSource`] for `calloop`.
///
/// Using `sigaction` with a self-pipe catches signals delivered to any thread
/// (including `pw_thread_loop` and `zbus` helper threads) without mutating the
/// inherited signal mask.
#[derive(Debug)]
pub struct TerminationSignalSource {
    read_end: Generic<File>,
}

impl TerminationSignalSource {
    /// Installs process-wide `SIGINT` and `SIGTERM` handlers wired into a
    /// non-blocking `O_CLOEXEC` self-pipe. May only be called once per process.
    pub fn install() -> Result<Self> {
        let (read_fd, write_fd) = unistd::pipe2(OFlag::O_NONBLOCK | OFlag::O_CLOEXEC)
            .context("Failed to create termination signal self-pipe.")?;
        let write_raw = write_fd.as_raw_fd();

        if TERMINATION_PIPE_WRITE_OWNER.set(write_fd).is_err() {
            bail!("TerminationSignalSource::install may only be called once per process.");
        }
        TERMINATION_PIPE_WRITE_FD.store(write_raw, Ordering::Release);

        for sig in [nix::libc::SIGINT, nix::libc::SIGTERM] {
            // SAFETY:
            // `libc::sigaction` is a C POD struct for which all-zero bytes are
            // valid; `sa_mask` is initialized via `sigemptyset` before calling
            // `sigaction`. `handle_termination_signal` is an `extern "C"`
            // function (aborting on unwind) that uses only async-signal-safe
            // operations, and `TERMINATION_PIPE_WRITE_FD` was published with
            // `Release` ordering above before registration.
            unsafe {
                let mut sa: nix::libc::sigaction = mem::zeroed();
                sa.sa_sigaction = handle_termination_signal as *const () as nix::libc::sighandler_t;
                sa.sa_flags = nix::libc::SA_RESTART | nix::libc::SA_RESETHAND;
                if nix::libc::sigemptyset(&raw mut sa.sa_mask) != 0 {
                    return Err(io::Error::last_os_error())
                        .context("Failed to initialize sigaction mask.");
                }
                if nix::libc::sigaction(sig, &raw const sa, ptr::null_mut()) != 0 {
                    return Err(io::Error::last_os_error())
                        .with_context(|| format!("Failed to install signal handler {sig}."));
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

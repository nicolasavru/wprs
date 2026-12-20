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

//! Systemd socket activation (`LISTEN_PID` / `LISTEN_FDS`), optional
//! `sd_notify` readiness/shutdown signaling, default runtime socket resolution,
//! and TOCTOU-free inode-verified Unix socket binding.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io;
#[cfg(not(target_os = "linux"))]
use std::mem;
use std::os::fd::AsFd;
#[cfg(not(target_os = "linux"))]
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::SocketAddr;
use std::os::unix::net::UnixDatagram;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;
#[cfg(not(target_os = "linux"))]
use std::ptr;
#[cfg(not(target_os = "linux"))]
use std::sync::OnceLock;
#[cfg(not(target_os = "linux"))]
use std::sync::atomic::AtomicI32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::fcntl::FcntlArg;
use nix::fcntl::FdFlag;
use nix::fcntl::OFlag;
#[cfg(target_os = "linux")]
use nix::sys::eventfd::EfdFlags;
#[cfg(target_os = "linux")]
use nix::sys::eventfd::EventFd;
#[cfg(target_os = "linux")]
use nix::sys::signal::SigSet;
#[cfg(target_os = "linux")]
use nix::sys::signal::Signal;
#[cfg(target_os = "linux")]
use nix::sys::signalfd::SfdFlags;
#[cfg(target_os = "linux")]
use nix::sys::signalfd::SignalFd;
use nix::sys::socket::AddressFamily;
use nix::sys::socket::SockType;
use nix::sys::socket::SockaddrLike;
use nix::sys::socket::SockaddrStorage;
use nix::sys::socket::UnixAddr;
use nix::sys::socket::sockopt::AcceptConn;
use nix::sys::socket::sockopt::SockType as SockTypeOpt;
use nix::sys::stat::Mode;
use nix::sys::stat::SFlag;
use tracing::debug;
use tracing::warn;

#[cfg(test)]
#[path = "systemd_tests.rs"]
mod tests;

/// First file descriptor passed by systemd socket activation (`SD_LISTEN_FDS_START`).
pub const SD_LISTEN_FDS_START: RawFd = 3;

/// Default filename under `$XDG_RUNTIME_DIR` for the `audiofwdd` Unix socket.
pub const DEFAULT_SOCKET_FILENAME: &str = "audiofwd.sock";

static BIND_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Resolves the default Unix socket path using `xdg_runtime_dir` if non-empty,
/// falling back to a UID-scoped subdirectory `<fallback_dir>/audiofwd-<uid>/`
/// so the socket never lives directly in a shared world-writable directory.
pub fn resolve_default_socket_path(
    xdg_runtime_dir: Option<&OsStr>,
    fallback_dir: &Path,
    uid: u32,
) -> PathBuf {
    match xdg_runtime_dir.filter(|dir| !dir.is_empty()) {
        Some(dir) => PathBuf::from(dir).join(DEFAULT_SOCKET_FILENAME),
        None => fallback_dir
            .join(format!("audiofwd-{uid}"))
            .join(DEFAULT_SOCKET_FILENAME),
    }
}

/// Returns `$XDG_RUNTIME_DIR/audiofwd.sock` (falling back to
/// `<temp_dir>/audiofwd-<euid>/audiofwd.sock` when `XDG_RUNTIME_DIR` is unset).
pub fn default_socket_path() -> PathBuf {
    let runtime_dir = env::var_os("XDG_RUNTIME_DIR");
    let temp = env::temp_dir();
    let uid = nix::unistd::geteuid().as_raw();
    resolve_default_socket_path(runtime_dir.as_deref(), &temp, uid)
}

/// Parses `LISTEN_PID` and `LISTEN_FDS` for `current_pid`, returning
/// `Ok(Some(SD_LISTEN_FDS_START))` when systemd passed a single listening fd.
pub fn parse_systemd_listen_fd(
    listen_pid: Option<&str>,
    listen_fds: Option<&str>,
    current_pid: u32,
) -> Result<Option<RawFd>> {
    let Some(pid_raw) = listen_pid.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let pid: u32 = pid_raw
        .parse()
        .with_context(|| format!("Invalid LISTEN_PID value {pid_raw:?}."))?;
    if pid != current_pid {
        return Ok(None);
    }
    let Some(fds_raw) = listen_fds.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let count: u32 = fds_raw
        .parse()
        .with_context(|| format!("Invalid LISTEN_FDS value {fds_raw:?}."))?;
    match count {
        0 => Ok(None),
        1 => Ok(Some(SD_LISTEN_FDS_START)),
        other => bail!("Expected exactly 1 socket-activated fd in LISTEN_FDS, got {other}."),
    }
}

fn validate_listening_unix_stream_options(
    fd: BorrowedFd<'_>,
    raw_fd: RawFd,
    bound_addr: &SockaddrStorage,
) -> Result<()> {
    let sock_type = nix::sys::socket::getsockopt(&fd, SockTypeOpt)
        .with_context(|| format!("Failed to query SO_TYPE on inherited fd {raw_fd}."))?;
    if sock_type != SockType::Stream {
        bail!("Inherited fd {raw_fd} is not a SOCK_STREAM socket (got {sock_type:?}).");
    }
    match nix::sys::socket::getsockopt(&fd, AcceptConn) {
        Ok(true) => Ok(()),
        Ok(false) => bail!("Inherited fd {raw_fd} is not a listening socket."),
        Err(Errno::ENOPROTOOPT) if cfg!(target_os = "macos") => {
            // XNU does not implement `SO_ACCEPTCONN` in `sogetopt`, returning
            // `ENOPROTOOPT` for `AF_UNIX` sockets. Reject connected streams via
            // `getpeername` and unbound sockets via missing bound Unix path.
            match nix::sys::socket::getpeername::<SockaddrStorage>(raw_fd) {
                Err(Errno::ENOTCONN) => {},
                Ok(_) | Err(Errno::EINVAL) => {
                    bail!("Inherited fd {raw_fd} is a connected stream, not a listening socket.");
                },
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("Failed to query peer state on inherited fd {raw_fd}.")
                    });
                },
            }
            if bound_addr.as_unix_addr().and_then(UnixAddr::path).is_none() {
                bail!("Inherited fd {raw_fd} is not bound to a Unix socket path.");
            }
            Ok(())
        },
        Err(err) => Err(err)
            .with_context(|| format!("Failed to query SO_ACCEPTCONN on inherited fd {raw_fd}.")),
    }
}

/// Validates and adopts raw descriptor `raw_fd` (`>= SD_LISTEN_FDS_START`) as
/// an owned, `FD_CLOEXEC`-marked listening `AF_UNIX` `SOCK_STREAM` socket.
///
/// Validation completes before taking ownership so validation failures never
/// close unrelated file descriptors.
///
/// # Safety
///
/// The caller must ensure `raw_fd` is not concurrently closed or reassigned on
/// another thread for the duration of this call, and either is not owned by any
/// other Rust value in this process or will be rejected by validation before
/// ownership transfer. On `Ok`, exclusive ownership of `raw_fd` transfers to
/// the returned [`UnixListener`].
pub unsafe fn adopt_listening_unix_fd(raw_fd: RawFd) -> Result<UnixListener> {
    if raw_fd < SD_LISTEN_FDS_START {
        bail!("Invalid inherited socket fd {raw_fd}: expected fd >= {SD_LISTEN_FDS_START}.");
    }
    // `getsockname::<SockaddrStorage>` safely rejects closed fds (`EBADF`) and
    // non-sockets (`ENOTSOCK`) without tripping `nix::UnixAddr` length asserts
    // on unnamed macOS `socketpair` descriptors.
    let bound_addr = nix::sys::socket::getsockname::<SockaddrStorage>(raw_fd)
        .with_context(|| format!("Inherited fd {raw_fd} is not an open AF_UNIX socket."))?;
    if bound_addr.family() != Some(AddressFamily::Unix) {
        bail!("Inherited fd {raw_fd} is not an AF_UNIX socket.");
    }

    // SAFETY:
    // Operation: `BorrowedFd::borrow_raw(raw_fd)`.
    // Contract from `BorrowedFd::borrow_raw`: `raw_fd` must be a valid open
    // file descriptor (`!= -1`) and must remain open for the lifetime of the
    // returned `BorrowedFd`.
    // Evidence:
    // - `raw_fd >= SD_LISTEN_FDS_START` (`3`) was checked above, so `raw_fd != -1`.
    // - `getsockname::<SockaddrStorage>(raw_fd)` succeeded immediately above,
    //   proving `raw_fd` is currently an open kernel socket descriptor.
    // - By this function's `# Safety` precondition, no other thread closes or
    //   reassigns `raw_fd` during this call.
    // - `borrowed` does not escape this stack frame.
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw_fd) };
    validate_listening_unix_stream_options(borrowed, raw_fd, &bound_addr)?;

    // SAFETY:
    // Operation: `OwnedFd::from_raw_fd(raw_fd)`.
    // Contract from `OwnedFd::from_raw_fd`: `raw_fd` must be a valid open file
    // descriptor (`!= -1`) and exclusive ownership must transfer to `OwnedFd`.
    // Evidence:
    // - `raw_fd` was verified open above and remains unclosed.
    // - By this function's `# Safety` precondition, no other value in this
    //   process owns `raw_fd`.
    // Postcondition: `owned` exclusively owns `raw_fd` and transfers ownership
    // into `UnixListener` on success (or closes it on error).
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    nix::fcntl::fcntl(&owned, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
        .with_context(|| format!("Failed to set FD_CLOEXEC on inherited socket fd {raw_fd}."))?;
    Ok(UnixListener::from(owned))
}

/// Adopts the systemd socket-activated listening socket when `LISTEN_PID` and
/// `LISTEN_FDS` match the current process.
///
/// # Safety
///
/// The caller must ensure this is called at most once before any other code
/// claims or closes fd `3` (`SD_LISTEN_FDS_START`) when `LISTEN_PID` matches
/// `process::id()`.
pub unsafe fn adopt_systemd_socket() -> Result<Option<UnixListener>> {
    let listen_pid = env::var("LISTEN_PID").ok();
    let listen_fds = env::var("LISTEN_FDS").ok();
    let Some(fd) =
        parse_systemd_listen_fd(listen_pid.as_deref(), listen_fds.as_deref(), process::id())?
    else {
        return Ok(None);
    };
    // SAFETY:
    // Operation: `adopt_listening_unix_fd(fd)`.
    // Contract: `fd` must be unowned and not concurrently closed or reassigned.
    // Evidence: `fd == SD_LISTEN_FDS_START` (`3`) from matching `LISTEN_PID` /
    // `LISTEN_FDS`, and this function's `# Safety` precondition guarantees no
    // other owner or concurrent close on fd `3`.
    let listener = unsafe { adopt_listening_unix_fd(fd) }?;
    Ok(Some(listener))
}

fn parse_notify_socket_addr(raw: &OsStr) -> Result<SocketAddr> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() {
        bail!("NOTIFY_SOCKET is empty.");
    }
    if bytes[0] == b'@' {
        if bytes.len() == 1 {
            bail!("NOTIFY_SOCKET abstract socket name is empty.");
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            return SocketAddr::from_abstract_name(&bytes[1..])
                .with_context(|| format!("Invalid abstract NOTIFY_SOCKET {raw:?}."));
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            bail!("Abstract NOTIFY_SOCKET addresses are only supported on Linux.");
        }
    }
    if bytes[0] == b'/' {
        return SocketAddr::from_pathname(Path::new(raw))
            .with_context(|| format!("Invalid NOTIFY_SOCKET path {raw:?}."));
    }
    bail!("Invalid NOTIFY_SOCKET {raw:?}: expected '/...' or '@...'.");
}

fn send_notify_to(raw: &OsStr, state: &str) {
    let addr = match parse_notify_socket_addr(raw) {
        Ok(addr) => addr,
        Err(err) => {
            warn!("Ignoring invalid NOTIFY_SOCKET: {err:#}");
            return;
        },
    };
    let payload = format!("{state}\n");
    match UnixDatagram::unbound().and_then(|sock| sock.send_to_addr(payload.as_bytes(), &addr)) {
        Ok(_) => debug!(state, "Sent systemd sd_notify message."),
        Err(err) => warn!(state, "Failed to send systemd sd_notify message: {err}."),
    }
}

/// Sends `READY=1` to `$NOTIFY_SOCKET` when running under systemd `Type=notify`.
pub fn notify_ready() {
    let Some(raw) = env::var_os("NOTIFY_SOCKET").filter(|s| !s.is_empty()) else {
        return;
    };
    send_notify_to(&raw, "READY=1");
}

/// Sends `STOPPING=1` to `$NOTIFY_SOCKET` on clean daemon shutdown.
pub fn notify_stopping() {
    let Some(raw) = env::var_os("NOTIFY_SOCKET").filter(|s| !s.is_empty()) else {
        return;
    };
    send_notify_to(&raw, "STOPPING=1");
}

/// RAII cleanup guard for a daemon-bound Unix socket path that unlinks the
/// socket on drop only if its `(st_dev, st_ino)` still matches the bound file.
#[derive(Debug)]
pub struct BoundSocketGuard {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

impl Drop for BoundSocketGuard {
    fn drop(&mut self) {
        let Ok(meta) = fs::symlink_metadata(&self.path) else {
            return;
        };
        if meta.dev() == self.dev
            && meta.ino() == self.ino
            && let Err(err) = fs::remove_file(&self.path)
            && err.kind() != io::ErrorKind::NotFound
        {
            warn!(
                path = %self.path.display(),
                "Failed to unlink bound socket on exit: {err}",
            );
        }
    }
}

/// Ensures `dir` exists as a non-symlink directory owned by `expected_uid`
/// with mode `0o700` (creating it privately if absent).
pub fn ensure_private_dir(dir: &Path, expected_uid: u32) -> Result<()> {
    match fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => {},
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {},
        Err(_) => {
            fs::create_dir_all(dir).with_context(|| {
                format!("Failed to create private directory {}.", dir.display())
            })?;
        },
    }
    let dir_fd = nix::fcntl::open(
        dir,
        OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .with_context(|| {
        format!(
            "Failed to open private directory {} safely (refusing symlinks).",
            dir.display(),
        )
    })?;
    let st = nix::sys::stat::fstat(&dir_fd)
        .with_context(|| format!("Failed to fstat directory {}.", dir.display()))?;
    if st.st_uid != expected_uid {
        bail!(
            "Refusing to use directory {} owned by uid {} (expected uid {}).",
            dir.display(),
            st.st_uid,
            expected_uid,
        );
    }
    let perms = st.st_mode & 0o777;
    if perms & 0o077 != 0 {
        nix::sys::stat::fchmod(&dir_fd, Mode::from_bits_truncate(0o700)).with_context(|| {
            format!(
                "Failed to tighten permissions on directory {} to 0o700.",
                dir.display(),
            )
        })?;
    }
    Ok(())
}

/// Binds a Unix stream listening socket at `path` with file permissions `mode`
/// without any `bind -> chmod` `umask` TOCTOU window, safely removing a stale
/// unreferenced socket file owned by the current user if present, and returns
/// an inode-verified [`BoundSocketGuard`] for cleanup on exit.
pub fn bind_unix_socket(path: &Path, mode: u32) -> Result<(UnixListener, BoundSocketGuard)> {
    let euid = nix::unistd::geteuid().as_raw();
    let parent = match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent,
        None => Path::new("."),
    };
    if !parent.exists() {
        ensure_private_dir(parent, euid)?;
    }

    match nix::sys::stat::lstat(path) {
        Ok(st) => {
            let file_type = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
            if file_type != SFlag::S_IFSOCK {
                bail!(
                    "Refusing to overwrite non-socket file at {}.",
                    path.display()
                );
            }
            if st.st_uid != euid {
                bail!(
                    "Refusing to touch socket {} owned by uid {} (expected uid {}).",
                    path.display(),
                    st.st_uid,
                    euid,
                );
            }
            match UnixStream::connect(path) {
                Ok(_) => {
                    bail!("Another server is already listening on {}.", path.display());
                },
                Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                    fs::remove_file(path).with_context(|| {
                        format!("Failed to remove stale socket {}.", path.display())
                    })?;
                },
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("Existing socket at {} could not be probed.", path.display())
                    });
                },
            }
        },
        Err(Errno::ENOENT) => {},
        Err(err) => {
            return Err(err).with_context(|| format!("Failed to lstat {}.", path.display()));
        },
    }

    // Bind inside a freshly created `0o700` sibling staging directory, apply
    // `mode`, and atomically rename into place so no other user can connect
    // during any `umask` window between `bind(2)` and `chmod(2)`.
    let seq = BIND_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = parent.join(format!(".af{}-{seq}", process::id()));
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&stage_dir)
        .with_context(|| {
            format!(
                "Failed to create private staging directory {}.",
                stage_dir.display(),
            )
        })?;
    let stage_sock = stage_dir.join("s");

    let bind_result = (|| -> Result<(UnixListener, BoundSocketGuard)> {
        let listener = UnixListener::bind(&stage_sock).with_context(|| {
            format!(
                "Failed to bind Unix socket in staging path {}.",
                stage_sock.display(),
            )
        })?;
        fs::set_permissions(&stage_sock, fs::Permissions::from_mode(mode)).with_context(|| {
            format!(
                "Failed to set permissions 0o{mode:03o} on {}.",
                stage_sock.display(),
            )
        })?;
        fs::rename(&stage_sock, path).with_context(|| {
            format!(
                "Failed to publish Unix socket {} from staging path {}.",
                path.display(),
                stage_sock.display(),
            )
        })?;
        let meta = fs::symlink_metadata(path)
            .with_context(|| format!("Failed to stat newly bound socket {}.", path.display()))?;
        Ok((
            listener,
            BoundSocketGuard {
                path: path.to_path_buf(),
                dev: meta.dev(),
                ino: meta.ino(),
            },
        ))
    })();

    let _ = fs::remove_file(&stage_sock);
    let _ = fs::remove_dir(&stage_dir);
    bind_result
}

/// Creates a portable non-blocking, `FD_CLOEXEC` pipe pair (`(read_end, write_end)`).
pub fn create_nonblocking_cloexec_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    #[cfg(target_os = "linux")]
    {
        nix::unistd::pipe2(OFlag::O_NONBLOCK | OFlag::O_CLOEXEC).map_err(io::Error::from)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let (read_fd, write_fd) = nix::unistd::pipe().map_err(io::Error::from)?;
        for fd in [&read_fd, &write_fd] {
            nix::fcntl::fcntl(fd, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
                .map_err(io::Error::from)?;
            let flags = nix::fcntl::fcntl(fd, FcntlArg::F_GETFL).map_err(io::Error::from)?;
            let next = OFlag::from_bits_truncate(flags) | OFlag::O_NONBLOCK;
            nix::fcntl::fcntl(fd, FcntlArg::F_SETFL(next)).map_err(io::Error::from)?;
        }
        Ok((read_fd, write_fd))
    }
}

/// Portable non-blocking `poll(2)` wakeup descriptor backed by Linux `eventfd`
/// and a non-blocking `FD_CLOEXEC` self-pipe on macOS / non-Linux Unix.
#[derive(Debug)]
pub struct WakeupFd {
    #[cfg(target_os = "linux")]
    inner: EventFd,
    #[cfg(not(target_os = "linux"))]
    read_fd: OwnedFd,
    #[cfg(not(target_os = "linux"))]
    write_fd: OwnedFd,
}

impl WakeupFd {
    /// Creates a new non-blocking `FD_CLOEXEC` wakeup descriptor.
    pub fn new() -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let inner =
                EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                    .map_err(io::Error::from)?;
            Ok(Self { inner })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let (read_fd, write_fd) = create_nonblocking_cloexec_pipe()?;
            Ok(Self { read_fd, write_fd })
        }
    }

    /// Signals readability without blocking (safe to call from audio callback
    /// threads; silently coalesces when already signaled).
    pub fn wake(&self) {
        #[cfg(target_os = "linux")]
        {
            let _ = self.inner.write(1);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = nix::unistd::write(&self.write_fd, &[1u8]);
        }
    }

    /// Drains all pending wake notifications without blocking.
    pub fn drain(&self) {
        #[cfg(target_os = "linux")]
        {
            let _ = self.inner.read();
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut buf = [0u8; 64];
            loop {
                match nix::unistd::read(&self.read_fd, &mut buf) {
                    Ok(0) => break,
                    Ok(_) => continue,
                    Err(Errno::EINTR) => continue,
                    Err(_) => break,
                }
            }
        }
    }
}

impl AsFd for WakeupFd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        #[cfg(target_os = "linux")]
        {
            self.inner.as_fd()
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.read_fd.as_fd()
        }
    }
}

#[cfg(not(target_os = "linux"))]
static SHUTDOWN_PIPE_WRITE_FD: AtomicI32 = AtomicI32::new(-1);
#[cfg(not(target_os = "linux"))]
static SHUTDOWN_PIPE_WRITE_OWNER: OnceLock<OwnedFd> = OnceLock::new();

#[cfg(not(target_os = "linux"))]
extern "C" fn handle_shutdown_signal(sig: nix::libc::c_int) {
    let fd = SHUTDOWN_PIPE_WRITE_FD.load(Ordering::Acquire);
    if fd < 0 {
        return;
    }
    let byte = sig as u8;
    let saved_errno = Errno::last_raw();
    // SAFETY:
    // Operation: `libc::write(fd, &byte, 1)`.
    // Contract: Signal handlers may only invoke async-signal-safe functions;
    // `write(2)` is async-signal-safe per POSIX `signal-safety(7)`.
    // Evidence:
    // - `fd >= 0` was published with `Release` strictly after storing its
    //   owning `OwnedFd` in `SHUTDOWN_PIPE_WRITE_OWNER`, so `fd` stays open for
    //   the lifetime of the process.
    // - `&raw const byte` points to 1 initialized stack byte valid for the call.
    // - `errno` is saved before and restored after the syscall.
    unsafe {
        let _ = nix::libc::write(fd, (&raw const byte).cast(), 1);
    }
    Errno::set_raw(saved_errno);
}

/// Portable `poll(2)`-able `SIGINT`/`SIGTERM` shutdown notification handle.
///
/// Uses `signalfd(2)` on Linux and an async-signal-safe `sigaction(2)`
/// self-pipe on macOS / non-Linux Unix.
#[derive(Debug)]
pub struct ShutdownSignal {
    #[cfg(target_os = "linux")]
    inner: SignalFd,
    #[cfg(not(target_os = "linux"))]
    read_fd: OwnedFd,
}

impl ShutdownSignal {
    /// Installs `SIGINT` and `SIGTERM` shutdown handling for the process.
    pub fn install() -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let mut mask = SigSet::empty();
            mask.add(Signal::SIGINT);
            mask.add(Signal::SIGTERM);
            mask.thread_block()
                .context("Failed to block SIGINT/SIGTERM for signalfd handling.")?;
            let inner = SignalFd::with_flags(&mask, SfdFlags::SFD_NONBLOCK | SfdFlags::SFD_CLOEXEC)
                .context("Failed to create signalfd for SIGINT/SIGTERM.")?;
            Ok(Self { inner })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let (read_fd, write_fd) = create_nonblocking_cloexec_pipe()
                .context("Failed to create shutdown signal self-pipe.")?;
            let write_raw = write_fd.as_raw_fd();
            if SHUTDOWN_PIPE_WRITE_OWNER.set(write_fd).is_err() {
                bail!("ShutdownSignal::install may only be called once per process.");
            }
            SHUTDOWN_PIPE_WRITE_FD.store(write_raw, Ordering::Release);

            for sig in [nix::libc::SIGINT, nix::libc::SIGTERM] {
                // SAFETY:
                // Operation: `mem::zeroed::<libc::sigaction>()`,
                // `libc::sigemptyset`, and `libc::sigaction`.
                // Contract:
                // - `libc::sigaction` is a C POD struct whose all-zero bit
                //   pattern is a valid initial representation.
                // - `sa.sa_mask` is initialized with `sigemptyset` before use.
                // - `handle_shutdown_signal` is an `extern "C" fn(c_int)` that
                //   only invokes async-signal-safe operations and never unwinds.
                // Evidence: `SHUTDOWN_PIPE_WRITE_FD` was already published with
                // `Release` ordering above before registering the handler.
                unsafe {
                    let mut sa: nix::libc::sigaction = mem::zeroed();
                    sa.sa_sigaction =
                        handle_shutdown_signal as *const () as nix::libc::sighandler_t;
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
            Ok(Self { read_fd })
        }
    }
}

impl AsFd for ShutdownSignal {
    fn as_fd(&self) -> BorrowedFd<'_> {
        #[cfg(target_os = "linux")]
        {
            self.inner.as_fd()
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.read_fd.as_fd()
        }
    }
}

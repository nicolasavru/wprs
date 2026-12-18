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
//! `sd_notify` readiness signaling, default runtime socket resolution, and
//! inode-verified Unix socket binding.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io;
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

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::fcntl::AtFlags;
use nix::fcntl::FcntlArg;
use nix::fcntl::FdFlag;
use nix::fcntl::OFlag;
use nix::sys::socket::AddressFamily;
use nix::sys::socket::Backlog;
use nix::sys::socket::SockFlag;
use nix::sys::socket::SockType;
use nix::sys::socket::UnixAddr;
use nix::sys::socket::sockopt::AcceptConn;
use nix::sys::socket::sockopt::SockType as SockTypeOpt;
use nix::sys::stat::Mode;
use nix::sys::stat::SFlag;
use nix::unistd::Uid;
use nix::unistd::UnlinkatFlags;
use tracing::debug;
use tracing::warn;

#[cfg(test)]
#[path = "systemd_tests.rs"]
mod tests;

/// First file descriptor passed by systemd socket activation (`SD_LISTEN_FDS_START`).
pub const SD_LISTEN_FDS_START: RawFd = 3;

/// Default filename under `$XDG_RUNTIME_DIR` for the `shellfwdd` Unix socket.
pub const DEFAULT_SOCKET_FILENAME: &str = "shellfwd.sock";

/// Resolves the default runtime directory using `xdg_runtime_dir` when
/// non-empty and absolute, falling back to a per-UID subdirectory
/// `<fallback_dir>/shellfwd-<uid>` so the socket never sits directly in a
/// shared world-writable `/tmp`.
pub fn resolve_default_runtime_dir(
    xdg_runtime_dir: Option<&OsStr>,
    fallback_dir: &Path,
    uid: u32,
) -> PathBuf {
    match xdg_runtime_dir
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
    {
        Some(dir) => dir,
        None => fallback_dir.join(format!("shellfwd-{uid}")),
    }
}

/// Resolves the default Unix socket path using `xdg_runtime_dir` when
/// non-empty and absolute, falling back to
/// `<fallback_dir>/shellfwd-<uid>/shellfwd.sock`.
pub fn resolve_default_socket_path(
    xdg_runtime_dir: Option<&OsStr>,
    fallback_dir: &Path,
    uid: u32,
) -> PathBuf {
    resolve_default_runtime_dir(xdg_runtime_dir, fallback_dir, uid).join(DEFAULT_SOCKET_FILENAME)
}

/// Returns `$XDG_RUNTIME_DIR/shellfwd.sock` (falling back to
/// `<temp_dir>/shellfwd-<euid>/shellfwd.sock` when `XDG_RUNTIME_DIR` is unset
/// or relative).
pub fn default_socket_path() -> PathBuf {
    let runtime_dir = env::var_os("XDG_RUNTIME_DIR");
    let temp = env::temp_dir();
    resolve_default_socket_path(runtime_dir.as_deref(), &temp, Uid::effective().as_raw())
}

/// Ensures `dir` exists as a real (non-symlink) directory owned by the
/// effective UID with strict `0o700` permissions.
pub fn ensure_private_dir_0700(dir: &Path) -> Result<()> {
    match fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
    {
        Ok(()) => {},
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {},
        Err(err) => {
            return Err(err)
                .with_context(|| format!("Failed to create private directory {}.", dir.display()));
        },
    }

    let dir_fd = nix::fcntl::open(
        dir,
        OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .with_context(|| {
        format!(
            "Refusing to use {}: must be a real directory (not a symlink).",
            dir.display(),
        )
    })?;

    let st = nix::sys::stat::fstat(&dir_fd)
        .with_context(|| format!("Failed to fstat directory {}.", dir.display()))?;
    let file_type = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
    if file_type != SFlag::S_IFDIR {
        bail!("Path {} is not a directory.", dir.display());
    }
    let euid = Uid::effective().as_raw();
    if st.st_uid != euid {
        bail!(
            "Refusing to use directory {} owned by uid {} (expected effective uid {euid}).",
            dir.display(),
            st.st_uid,
        );
    }
    if (st.st_mode & 0o777) != 0o700 {
        nix::sys::stat::fchmod(&dir_fd, Mode::from_bits_truncate(0o700)).with_context(|| {
            format!(
                "Failed to tighten permissions on {} to 0o700.",
                dir.display(),
            )
        })?;
    }
    Ok(())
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

fn validate_listening_unix_stream_options(fd: BorrowedFd<'_>, raw_fd: RawFd) -> Result<()> {
    let sock_type = nix::sys::socket::getsockopt(&fd, SockTypeOpt)
        .with_context(|| format!("Failed to query SO_TYPE on inherited fd {raw_fd}."))?;
    if sock_type != SockType::Stream {
        bail!("Inherited fd {raw_fd} is not a SOCK_STREAM socket (got {sock_type:?}).");
    }
    let listening = nix::sys::socket::getsockopt(&fd, AcceptConn)
        .with_context(|| format!("Failed to query SO_ACCEPTCONN on inherited fd {raw_fd}."))?;
    if !listening {
        bail!("Inherited fd {raw_fd} is not a listening socket.");
    }
    Ok(())
}

/// Validates and adopts raw descriptor `raw_fd` (`>= SD_LISTEN_FDS_START`) as
/// an owned, `FD_CLOEXEC`-marked listening `AF_UNIX` `SOCK_STREAM` socket.
///
/// Validation completes before taking ownership so validation failures never
/// close unrelated file descriptors.
///
/// # Safety
///
/// The caller must ensure that:
///
/// 1. `raw_fd` is not concurrently closed or reassigned on another thread for
///    the entire duration of this call (this applies unconditionally across all
///    branches, because [`BorrowedFd::borrow_raw`] borrows `raw_fd` during
///    socket-option and `FD_CLOEXEC` validation before a non-listening
///    `AF_UNIX` socket is rejected).
/// 2. Either no other Rust value or foreign owner in this process owns
///    `raw_fd`, or validation will reject `raw_fd` before ownership transfer
///    (for example, `raw_fd < SD_LISTEN_FDS_START`, not an open `AF_UNIX`
///    socket, not `SOCK_STREAM`, or not listening).
///
/// On `Ok`, exclusive ownership of `raw_fd` transfers to the returned
/// [`UnixListener`]. On `Err`, ownership is never taken and `raw_fd` is not
/// closed.
pub unsafe fn adopt_listening_unix_fd(raw_fd: RawFd) -> Result<UnixListener> {
    if raw_fd < SD_LISTEN_FDS_START {
        bail!("Invalid inherited socket fd {raw_fd}: expected fd >= {SD_LISTEN_FDS_START}.");
    }
    // `getsockname::<UnixAddr>` safely rejects closed fds (`EBADF`),
    // non-sockets (`ENOTSOCK`), and non-`AF_UNIX` sockets (`EINVAL`).
    let _addr = nix::sys::socket::getsockname::<UnixAddr>(raw_fd)
        .with_context(|| format!("Inherited fd {raw_fd} is not an open AF_UNIX socket."))?;

    // SAFETY:
    // Operation: `BorrowedFd::borrow_raw(raw_fd)`.
    // Contract from `BorrowedFd::borrow_raw`: `raw_fd` must be a valid open
    // file descriptor (`!= -1`) and must remain open for the lifetime of the
    // returned `BorrowedFd`.
    // Evidence:
    // - `raw_fd >= SD_LISTEN_FDS_START` (`3`) was checked above, so `raw_fd != -1`.
    // - `getsockname::<UnixAddr>(raw_fd)` succeeded immediately above, proving
    //   `raw_fd` is currently an open kernel socket descriptor.
    // - By precondition (1) of this function's `# Safety` contract, no other
    //   thread closes or reassigns `raw_fd` during this call.
    // - `borrowed` does not escape this stack frame.
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw_fd) };
    validate_listening_unix_stream_options(borrowed, raw_fd)?;
    nix::fcntl::fcntl(borrowed, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
        .with_context(|| format!("Failed to set FD_CLOEXEC on inherited socket fd {raw_fd}."))?;

    // SAFETY:
    // Operation: `OwnedFd::from_raw_fd(raw_fd)`.
    // Contract from `OwnedFd::from_raw_fd`: `raw_fd` must be a valid open file
    // descriptor (`!= -1`) and exclusive ownership must transfer to `OwnedFd`.
    // Evidence:
    // - `raw_fd` was verified open above, passed all socket validation, and
    //   remains unclosed (precondition 1).
    // - Because validation succeeded, precondition (2) guarantees no other
    //   value or foreign owner in this process owns `raw_fd`.
    // Postcondition: `owned` exclusively owns `raw_fd` and transfers ownership
    // infallibly into `UnixListener`.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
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

fn send_sd_notify_to(raw: &OsStr, payload: &str) -> Result<()> {
    let addr = parse_notify_socket_addr(raw)?;
    UnixDatagram::unbound()
        .context("Failed creating unbound Unix datagram socket for sd_notify.")?
        .send_to_addr(payload.as_bytes(), &addr)
        .context("Failed sending sd_notify datagram.")?;
    Ok(())
}

fn send_sd_notify(payload: &str) {
    let Some(raw) = env::var_os("NOTIFY_SOCKET").filter(|s| !s.is_empty()) else {
        return;
    };
    match send_sd_notify_to(&raw, payload) {
        Ok(()) => debug!(payload = payload.trim(), "Sent systemd notify message."),
        Err(err) => warn!(
            payload = payload.trim(),
            "Failed to send systemd notify message: {err:#}",
        ),
    }
}

/// Sends `READY=1` to `$NOTIFY_SOCKET` when running under systemd `Type=notify`.
pub fn notify_ready() {
    send_sd_notify("READY=1\n");
}

/// Sends `STOPPING=1` to `$NOTIFY_SOCKET` when shutting down under systemd
/// `Type=notify`.
pub fn notify_stopping() {
    send_sd_notify("STOPPING=1\n");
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

/// Binds a Unix stream listening socket at `path` with file permissions `mode`
/// without mutating process-global `umask`, safely removing a stale
/// unreferenced socket file if present, and returns an inode-verified
/// [`BoundSocketGuard`] for cleanup on exit.
///
/// On Linux, `fchmod` is applied to the unbound socket descriptor before
/// `bind(2)` so the socket inode is created atomically with permissions no
/// wider than `mode` (closing the `bind` -> `chmod` permission race window).
pub fn bind_unix_socket(path: &Path, mode: u32) -> Result<(UnixListener, BoundSocketGuard)> {
    let file_name = path
        .file_name()
        .with_context(|| format!("Socket path {} must include a filename.", path.display()))?;
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };

    if !parent.exists() {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .with_context(|| {
                format!(
                    "Failed to create socket parent directory {}.",
                    parent.display()
                )
            })?;
    }

    let parent_fd = nix::fcntl::open(
        parent,
        OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .with_context(|| {
        format!(
            "Failed to open socket parent directory {} (must be a real directory).",
            parent.display(),
        )
    })?;

    match nix::sys::stat::fstatat(&parent_fd, file_name, AtFlags::AT_SYMLINK_NOFOLLOW) {
        Ok(st) => {
            let file_type = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
            if file_type != SFlag::S_IFSOCK {
                bail!(
                    "Refusing to overwrite non-socket file at {}.",
                    path.display()
                );
            }
            match UnixStream::connect(path) {
                Ok(_) => {
                    bail!("Another server is already listening on {}.", path.display());
                },
                Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                    nix::unistd::unlinkat(&parent_fd, file_name, UnlinkatFlags::NoRemoveDir)
                        .with_context(|| {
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
            return Err(err).with_context(|| format!("Failed to stat {}.", path.display()));
        },
    }

    let sock_fd = nix::sys::socket::socket(
        AddressFamily::Unix,
        SockType::Stream,
        SockFlag::SOCK_CLOEXEC,
        None,
    )
    .context("Failed to create AF_UNIX listening socket.")?;
    // Apply `fchmod` to the unbound socket fd before `bind(2)` so Linux sets
    // the filesystem socket mode atomically (`mode & ~umask`) with zero
    // process-global `umask` mutation and no permissive-window race.
    let mode_bits = mode & 0o777;
    nix::sys::stat::fchmod(&sock_fd, Mode::from_bits_truncate(mode_bits)).with_context(|| {
        format!(
            "Failed to pre-set permissions 0o{mode_bits:03o} on socket fd for {}.",
            path.display(),
        )
    })?;
    let unix_addr = UnixAddr::new(path)
        .with_context(|| format!("Invalid Unix socket path {}.", path.display()))?;
    nix::sys::socket::bind(sock_fd.as_raw_fd(), &unix_addr)
        .with_context(|| format!("Failed to bind Unix socket at {}.", path.display()))?;
    nix::sys::socket::listen(&sock_fd, Backlog::MAXCONN)
        .with_context(|| format!("Failed to listen on Unix socket {}.", path.display()))?;
    let listener = UnixListener::from(sock_fd);

    let st = nix::sys::stat::fstatat(&parent_fd, file_name, AtFlags::AT_SYMLINK_NOFOLLOW)
        .with_context(|| format!("Failed to stat newly bound socket {}.", path.display()))?;
    let bound_mode = st.st_mode & 0o777;
    if bound_mode != mode_bits {
        fs::set_permissions(path, fs::Permissions::from_mode(mode_bits)).with_context(|| {
            format!(
                "Failed to set permissions 0o{mode_bits:03o} on {}.",
                path.display(),
            )
        })?;
    }
    let guard = BoundSocketGuard {
        path: path.to_path_buf(),
        dev: st.st_dev,
        ino: st.st_ino,
    };
    Ok((listener, guard))
}

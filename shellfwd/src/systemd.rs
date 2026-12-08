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
use std::os::fd::BorrowedFd;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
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
use nix::fcntl::FcntlArg;
use nix::fcntl::FdFlag;
use nix::sys::socket::SockType;
use nix::sys::socket::UnixAddr;
use nix::sys::socket::sockopt::AcceptConn;
use nix::sys::socket::sockopt::SockType as SockTypeOpt;
use nix::sys::stat::SFlag;
use tracing::debug;
use tracing::warn;

#[cfg(test)]
#[path = "systemd_tests.rs"]
mod tests;

/// First file descriptor passed by systemd socket activation (`SD_LISTEN_FDS_START`).
pub const SD_LISTEN_FDS_START: RawFd = 3;

/// Default filename under `$XDG_RUNTIME_DIR` for the `shellfwdd` Unix socket.
pub const DEFAULT_SOCKET_FILENAME: &str = "shellfwd.sock";

/// Resolves the default Unix socket path using `xdg_runtime_dir` if non-empty,
/// falling back to `fallback_dir`.
pub fn resolve_default_socket_path(
    xdg_runtime_dir: Option<&OsStr>,
    fallback_dir: &Path,
) -> PathBuf {
    match xdg_runtime_dir.filter(|dir| !dir.is_empty()) {
        Some(dir) => PathBuf::from(dir).join(DEFAULT_SOCKET_FILENAME),
        None => fallback_dir.join(DEFAULT_SOCKET_FILENAME),
    }
}

/// Returns `$XDG_RUNTIME_DIR/shellfwd.sock` (falling back to
/// `std::env::temp_dir()/shellfwd.sock` when `XDG_RUNTIME_DIR` is unset).
pub fn default_socket_path() -> PathBuf {
    let runtime_dir = env::var_os("XDG_RUNTIME_DIR");
    let temp = env::temp_dir();
    resolve_default_socket_path(runtime_dir.as_deref(), &temp)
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
/// The caller must ensure `raw_fd` is either not owned by any other Rust value
/// in this process (and not concurrently closed or reassigned on another
/// thread) or that validation will reject it before ownership transfer. On
/// `Ok`, exclusive ownership of `raw_fd` transfers to the returned
/// [`UnixListener`].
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
    // - By this function's `# Safety` precondition, no other thread closes or
    //   reassigns `raw_fd` during this call.
    // - `borrowed` does not escape this stack frame.
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw_fd) };
    validate_listening_unix_stream_options(borrowed, raw_fd)?;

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

/// Sends `READY=1` to `$NOTIFY_SOCKET` when running under systemd `Type=notify`.
pub fn notify_ready() {
    let Some(raw) = env::var_os("NOTIFY_SOCKET").filter(|s| !s.is_empty()) else {
        return;
    };
    let addr = match parse_notify_socket_addr(&raw) {
        Ok(addr) => addr,
        Err(err) => {
            warn!("Ignoring invalid NOTIFY_SOCKET: {err:#}");
            return;
        },
    };
    match UnixDatagram::unbound().and_then(|sock| sock.send_to_addr(b"READY=1\n", &addr)) {
        Ok(_) => debug!("Sent systemd READY=1 notification."),
        Err(err) => warn!("Failed to send systemd READY=1 notification: {err}."),
    }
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

/// Binds a Unix stream listening socket at `path` with file permissions `mode`,
/// safely removing a stale unreferenced socket file if present, and returns an
/// inode-verified [`BoundSocketGuard`] for cleanup on exit.
pub fn bind_unix_socket(path: &Path, mode: u32) -> Result<(UnixListener, BoundSocketGuard)> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "Failed to create socket parent directory {}.",
                parent.display()
            )
        })?;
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
        Err(nix::errno::Errno::ENOENT) => {},
        Err(err) => {
            return Err(err).with_context(|| format!("Failed to lstat {}.", path.display()));
        },
    }

    let listener = UnixListener::bind(path)
        .with_context(|| format!("Failed to bind Unix socket at {}.", path.display()))?;
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).with_context(|| {
        format!(
            "Failed to set permissions 0o{mode:03o} on {}.",
            path.display(),
        )
    })?;
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("Failed to stat newly bound socket {}.", path.display()))?;
    let guard = BoundSocketGuard {
        path: path.to_path_buf(),
        dev: meta.dev(),
        ino: meta.ino(),
    };
    Ok((listener, guard))
}

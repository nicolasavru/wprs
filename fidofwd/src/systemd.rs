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
//! `sd_notify` readiness signaling, and inode-verified Unix socket binding.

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
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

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
/// - `raw_fd` is not concurrently closed or reassigned on another thread for
///   the duration of this call (including if validation fails before ownership
///   transfer).
/// - Either `raw_fd` is not owned by any other Rust value in this process, or
///   validation will reject it before ownership transfer. On `Ok`, exclusive
///   ownership of `raw_fd` transfers to the returned [`UnixListener`].
pub unsafe fn adopt_listening_unix_fd(raw_fd: RawFd) -> Result<UnixListener> {
    if raw_fd < SD_LISTEN_FDS_START {
        bail!("Invalid inherited socket fd {raw_fd}: expected fd >= {SD_LISTEN_FDS_START}.",);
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
    // Contract: `fd` must be unowned and not concurrently closed/reassigned.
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

fn send_notify(payload: &[u8], label: &str) {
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
    match UnixDatagram::unbound().and_then(|sock| sock.send_to_addr(payload, &addr)) {
        Ok(_) => debug!("Sent systemd {label} notification."),
        Err(err) => warn!("Failed to send systemd {label} notification: {err}."),
    }
}

/// Sends `READY=1` to `$NOTIFY_SOCKET` when running under systemd `Type=notify`.
pub fn notify_ready() {
    send_notify(b"READY=1\n", "READY=1");
}

/// Sends `STOPPING=1` to `$NOTIFY_SOCKET` when shutting down under systemd.
pub fn notify_stopping() {
    send_notify(b"STOPPING=1\n", "STOPPING=1");
}

/// Strips any `system.posix_acl_access` extended attribute from `fd` so
/// `systemd-logind` `uaccess` ACL entries cannot outlive `fchown`/`fchmod`.
///
/// Returns `Ok(())` when no ACL attribute exists (`ENODATA`) or when the
/// underlying filesystem does not support extended attributes (`EOPNOTSUPP` /
/// `ENOSYS`).
#[cfg(target_os = "linux")]
pub fn remove_posix_acl_access(fd: BorrowedFd<'_>) -> io::Result<()> {
    // SAFETY:
    // Operation: `nix::libc::fremovexattr(fd, name)`.
    // Required contract: `fd` must be a valid open file descriptor and `name`
    // must be a valid NUL-terminated C string readable for the duration of the
    // call.
    // Evidence:
    // - `fd: BorrowedFd<'_>` guarantees an open descriptor for this call.
    // - `c"system.posix_acl_access"` is a `'static` NUL-terminated C literal.
    // - `fremovexattr` does not retain `name` after returning.
    let rc =
        unsafe { nix::libc::fremovexattr(fd.as_raw_fd(), c"system.posix_acl_access".as_ptr()) };
    if rc == 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(code)
            if code == nix::libc::ENODATA
                || code == nix::libc::EOPNOTSUPP
                || code == nix::libc::ENOSYS =>
        {
            Ok(())
        },
        _ => Err(err),
    }
}

/// Non-Linux no-op for POSIX ACL removal.
#[cfg(not(target_os = "linux"))]
pub fn remove_posix_acl_access(_fd: BorrowedFd<'_>) -> io::Result<()> {
    Ok(())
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

struct TempDirCleanup(Option<PathBuf>);

impl Drop for TempDirCleanup {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

static BIND_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

// Linux `sockaddr_un.sun_path` holds 108 bytes including NUL terminator.
const MAX_UNIX_SUN_PATH_LEN: usize = 107;

/// Binds a Unix stream listening socket at `path` with file permissions `mode`,
/// safely removing a stale unreferenced socket file if present, and returns an
/// inode-verified [`BoundSocketGuard`] for cleanup on exit.
///
/// To eliminate the `bind()`-then-`chmod()` `umask` TOCTOU window without
/// mutating process-global `umask`, the socket is bound inside a private
/// `0o700` temporary sibling directory, `chmod`'d to `mode`, and atomically
/// renamed into place whenever the temporary socket path fits `sun_path`.
pub fn bind_unix_socket(path: &Path, mode: u32) -> Result<(UnixListener, BoundSocketGuard)> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            fs::create_dir_all(p).with_context(|| {
                format!("Failed to create socket parent directory {}.", p.display())
            })?;
            p
        },
        _ => Path::new("."),
    };

    let mut stale_present = false;
    match nix::sys::stat::lstat(path) {
        Ok(st) => {
            let file_type = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
            if file_type != SFlag::S_IFSOCK {
                bail!(
                    "Refusing to overwrite non-socket file at {}.",
                    path.display(),
                );
            }
            match UnixStream::connect(path) {
                Ok(_) => {
                    bail!("Another server is already listening on {}.", path.display(),);
                },
                Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                    stale_present = true;
                },
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("Existing socket at {} could not be probed.", path.display(),)
                    });
                },
            }
        },
        Err(nix::errno::Errno::ENOENT) => {},
        Err(err) => {
            return Err(err).with_context(|| format!("Failed to lstat {}.", path.display()));
        },
    }

    let seq = BIND_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = parent.join(format!(".fido-b-{}-{seq}", process::id()));
    let tmp_sock = tmp_dir.join("s");
    let listener = if tmp_sock.as_os_str().as_bytes().len() <= MAX_UNIX_SUN_PATH_LEN {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&tmp_dir)
            .with_context(|| {
                format!(
                    "Failed to create private temporary socket directory {}.",
                    tmp_dir.display()
                )
            })?;
        let mut cleanup = TempDirCleanup(Some(tmp_dir.clone()));
        let listener = UnixListener::bind(&tmp_sock).with_context(|| {
            format!(
                "Failed to bind temporary Unix socket at {}.",
                tmp_sock.display()
            )
        })?;
        fs::set_permissions(&tmp_sock, fs::Permissions::from_mode(mode)).with_context(|| {
            format!(
                "Failed to set permissions 0o{mode:03o} on {}.",
                tmp_sock.display(),
            )
        })?;
        fs::rename(&tmp_sock, path).with_context(|| {
            format!(
                "Failed to atomically move bound socket into {}.",
                path.display(),
            )
        })?;
        cleanup.0 = None;
        if let Err(err) = fs::remove_dir(&tmp_dir)
            && err.kind() != io::ErrorKind::NotFound
        {
            debug!(
                dir = %tmp_dir.display(),
                "Failed to remove temporary socket bind directory: {err}",
            );
        }
        listener
    } else {
        if stale_present {
            fs::remove_file(path)
                .with_context(|| format!("Failed to remove stale socket {}.", path.display()))?;
        }
        let listener = UnixListener::bind(path)
            .with_context(|| format!("Failed to bind Unix socket at {}.", path.display()))?;
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).with_context(|| {
            format!(
                "Failed to set permissions 0o{mode:03o} on {}.",
                path.display(),
            )
        })?;
        listener
    };

    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("Failed to stat newly bound socket {}.", path.display()))?;
    let guard = BoundSocketGuard {
        path: path.to_path_buf(),
        dev: meta.dev(),
        ino: meta.ino(),
    };
    Ok((listener, guard))
}

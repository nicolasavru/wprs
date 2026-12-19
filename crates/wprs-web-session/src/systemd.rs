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

//! Systemd socket activation (`LISTEN_PID` / `LISTEN_FDS` with `SO_ACCEPTCONN`
//! validation), optional `sd_notify` readiness signaling, and safe
//! inode-verified Unix control socket binding.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io;
#[cfg(target_os = "linux")]
use std::os::fd::BorrowedFd;
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
#[cfg(target_os = "linux")]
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
#[cfg(target_os = "linux")]
use std::process;
use std::sync::Mutex;
use std::sync::MutexGuard;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::FdFlag;
#[cfg(target_os = "linux")]
use nix::sys::socket::SockType;
#[cfg(target_os = "linux")]
use nix::sys::socket::UnixAddr;
#[cfg(target_os = "linux")]
use nix::sys::socket::sockopt::AcceptConn;
#[cfg(target_os = "linux")]
use nix::sys::socket::sockopt::SockType as SockTypeOpt;
use nix::sys::stat::Mode;
use nix::sys::stat::SFlag;
use tracing::debug;
use tracing::warn;

/// First file descriptor assigned by systemd socket activation
/// (`SD_LISTEN_FDS_START`).
pub const SD_LISTEN_FDS_START: RawFd = 3;

/// Serializes temporary process-wide `umask` scoping during `bind_control_socket`
/// so parallel tests cannot interleave umask mutations.
static UMASK_LOCK: Mutex<()> = Mutex::new(());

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

#[cfg(target_os = "linux")]
fn validate_listening_unix_stream_options(fd: BorrowedFd<'_>, raw_fd: RawFd) -> Result<()> {
    let sock_type = nix::sys::socket::getsockopt(&fd, SockTypeOpt)
        .with_context(|| format!("Failed to query SO_TYPE on inherited fd {raw_fd}."))?;
    if sock_type != SockType::Stream {
        bail!("Inherited fd {raw_fd} is not a SOCK_STREAM socket (got {sock_type:?}).");
    }
    let listening = nix::sys::socket::getsockopt(&fd, AcceptConn)
        .with_context(|| format!("Failed to query SO_ACCEPTCONN on inherited fd {raw_fd}."))?;
    if !listening {
        bail!("Inherited fd {raw_fd} is not a listening socket (SO_ACCEPTCONN == 0).");
    }
    Ok(())
}

/// Validates and adopts raw descriptor `raw_fd` (`>= SD_LISTEN_FDS_START`) as
/// an owned, `FD_CLOEXEC`-marked listening `AF_UNIX` `SOCK_STREAM` socket.
///
/// Socket-type and listening-state validation completes before taking ownership
/// so mismatched descriptor errors never close unrelated file descriptors. Note
/// that once validation succeeds and `OwnedFd` takes ownership, a subsequent
/// `fcntl(FD_CLOEXEC)` failure closes `raw_fd` on error return. The caller
/// never unlinks systemd-owned socket paths.
///
/// # Safety
///
/// The caller must ensure `raw_fd` is not owned by any other Rust value in this
/// process and is not concurrently closed or reassigned on another thread. On
/// `Ok`, exclusive ownership transfers to the returned [`UnixListener`]; on
/// `fcntl(FD_CLOEXEC)` failure after validation passes, `raw_fd` is closed.
#[cfg(target_os = "linux")]
pub unsafe fn adopt_listening_unix_fd(raw_fd: RawFd) -> Result<UnixListener> {
    if raw_fd < SD_LISTEN_FDS_START {
        bail!("Invalid inherited socket fd {raw_fd}: expected fd >= {SD_LISTEN_FDS_START}.");
    }
    let _addr = nix::sys::socket::getsockname::<UnixAddr>(raw_fd)
        .with_context(|| format!("Inherited fd {raw_fd} is not an open AF_UNIX socket."))?;

    // SAFETY:
    // Operation: `BorrowedFd::borrow_raw(raw_fd)`.
    // Contract: `raw_fd` must be a valid open descriptor (`!= -1`) remaining
    // open for the borrow's lifetime.
    // Evidence: `raw_fd >= 3`, `getsockname` just succeeded, `# Safety` forbids
    // concurrent close/reassignment, and `borrowed` stays local to this frame.
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw_fd) };
    validate_listening_unix_stream_options(borrowed, raw_fd)?;

    // SAFETY:
    // Operation: `OwnedFd::from_raw_fd(raw_fd)`.
    // Contract: `raw_fd` is open (`!= -1`) and exclusively owned here.
    // Evidence: Verified open above and `# Safety` guarantees no other owner.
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
/// Must be called at most once during single-threaded startup before any other
/// code claims or closes fd `3` (`SD_LISTEN_FDS_START`) when `LISTEN_PID`
/// matches `process::id()`.
#[cfg(target_os = "linux")]
pub unsafe fn adopt_systemd_socket() -> Result<Option<UnixListener>> {
    let listen_pid = env::var("LISTEN_PID").ok();
    let listen_fds = env::var("LISTEN_FDS").ok();
    let Some(fd) =
        parse_systemd_listen_fd(listen_pid.as_deref(), listen_fds.as_deref(), process::id())?
    else {
        return Ok(None);
    };
    // SAFETY: `fd == SD_LISTEN_FDS_START` from matching `LISTEN_PID`/`LISTEN_FDS`,
    // and this function's `# Safety` contract guarantees sole ownership of fd `3`.
    let listener = unsafe { adopt_listening_unix_fd(fd) }?;
    Ok(Some(listener))
}

/// Fallback socket activation adoption for non-Linux targets.
///
/// # Safety
///
/// Matches the Linux signature; always returns `Ok(None)` on non-Linux targets.
#[cfg(not(target_os = "linux"))]
pub unsafe fn adopt_systemd_socket() -> Result<Option<UnixListener>> {
    Ok(None)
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
        #[cfg(target_os = "linux")]
        {
            return SocketAddr::from_abstract_name(&bytes[1..])
                .with_context(|| format!("Invalid abstract NOTIFY_SOCKET {raw:?}."));
        }
        #[cfg(not(target_os = "linux"))]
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

/// Sends a systemd `sd_notify` datagram to an explicit socket path or abstract
/// name (`@name`).
pub fn send_sd_notify_to(raw: &OsStr, payload: &str) {
    let addr = match parse_notify_socket_addr(raw) {
        Ok(addr) => addr,
        Err(err) => {
            warn!("Ignoring invalid NOTIFY_SOCKET: {err:#}");
            return;
        },
    };
    match UnixDatagram::unbound().and_then(|sock| sock.send_to_addr(payload.as_bytes(), &addr)) {
        Ok(_) => debug!(payload = payload.trim(), "Sent systemd notification."),
        Err(err) => warn!("Failed to send systemd notification: {err}."),
    }
}

fn send_sd_notify(payload: &str) {
    let Some(raw) = env::var_os("NOTIFY_SOCKET").filter(|s| !s.is_empty()) else {
        return;
    };
    send_sd_notify_to(&raw, payload);
}

/// Sends `READY=1` to `$NOTIFY_SOCKET` when running under systemd.
pub fn notify_ready() {
    send_sd_notify("READY=1\n");
}

/// Sends `STOPPING=1` to `$NOTIFY_SOCKET` when shutting down under systemd.
pub fn notify_stopping() {
    send_sd_notify("STOPPING=1\n");
}

/// RAII cleanup guard for a helper-bound Unix socket path that unlinks the
/// socket on drop only if its `(st_dev, st_ino)` still matches the bound node.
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
                "Failed to unlink bound control socket on exit: {err}."
            );
        }
    }
}

struct ScopedUmask {
    previous: Mode,
    _lock: MutexGuard<'static, ()>,
}

impl ScopedUmask {
    fn restrict_to_owner_only() -> Self {
        let lock = UMASK_LOCK.lock().expect("Umask mutex poisoned.");
        // Mask group and other bits (`0o077`) while leaving owner execute bit
        // intact so sockets are never group/world-accessible before `chmod`.
        let previous = nix::sys::stat::umask(Mode::S_IRWXG | Mode::S_IRWXO);
        Self {
            previous,
            _lock: lock,
        }
    }
}

impl Drop for ScopedUmask {
    fn drop(&mut self) {
        nix::sys::stat::umask(self.previous);
    }
}

/// Binds the control Unix stream socket at `path` with permissions `mode`
/// (optionally setting group ownership `group_gid` when running as root),
/// removes stale unreferenced sockets safely, and returns an inode-verified
/// [`BoundSocketGuard`] for cleanup on exit.
pub fn bind_control_socket(
    path: &Path,
    mode: u32,
    group_gid: Option<u32>,
) -> Result<(UnixListener, BoundSocketGuard)> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "Failed to create control socket directory {}.",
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
                        format!("Failed to remove stale control socket {}.", path.display())
                    })?;
                },
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "Existing control socket at {} could not be probed.",
                            path.display()
                        )
                    });
                },
            }
        },
        Err(nix::errno::Errno::ENOENT) => {},
        Err(err) => {
            return Err(err).with_context(|| format!("Failed to lstat {}.", path.display()));
        },
    }

    let listener = {
        let _umask = ScopedUmask::restrict_to_owner_only();
        UnixListener::bind(path)
            .with_context(|| format!("Failed to bind control Unix socket at {}.", path.display()))?
    };
    if let Some(gid) = group_gid
        && nix::unistd::Uid::effective().is_root()
    {
        nix::unistd::chown(path, None, Some(nix::unistd::Gid::from_raw(gid))).with_context(
            || {
                format!(
                    "Failed to set group {gid} on control socket {}.",
                    path.display()
                )
            },
        )?;
    }
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).with_context(|| {
        format!(
            "Failed to set permissions 0o{mode:03o} on control socket {}.",
            path.display()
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

#[cfg(test)]
#[path = "systemd_tests.rs"]
mod tests;

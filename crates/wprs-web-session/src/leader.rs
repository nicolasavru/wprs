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

//! Per-session privileged leader subprocess (`--session-leader-fd <fd>`).
//!
//! Follows the `sshd`/`greetd` model so each authenticated web user runs its
//! full PAM lifecycle (`pam_start` -> `pam_authenticate` -> `pam_acct_mgmt` ->
//! `pam_setcred(ESTABLISH)` -> `pam_open_session` .. `pam_close_session` ->
//! `pam_setcred(DELETE)` -> `pam_end`) in a dedicated child process. That
//! gives every session its own `pam_loginuid`, `pam_systemd` `session-N.scope`,
//! `pam_limits`, and non-blocking parallel PAM authentication without a
//! daemon-wide PAM mutex bottleneck.

use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io;
use std::io::Read;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::fd::BorrowedFd;
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use nix::errno::Errno;
#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::FdFlag;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::poll::poll;
#[cfg(target_os = "linux")]
use nix::sys::socket::SockType;
#[cfg(target_os = "linux")]
use nix::sys::socket::UnixAddr;
#[cfg(target_os = "linux")]
use nix::sys::socket::sockopt::SockType as SockTypeOpt;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use tracing::debug;
use tracing::warn;

use crate::config::WorkerLaunchConfig;
use crate::fd_passing::create_stream_pair;
use crate::fd_passing::recv_framed_no_fds;
use crate::fd_passing::recv_framed_with_optional_fd;
use crate::fd_passing::send_framed_with_optional_fd;
use crate::pam::ActivePamSession;
use crate::pam::LibPamSessionBackend;
use crate::pam::PamOpenError;
use crate::passwd::UserAccount;
use crate::passwd::build_worker_env;
use crate::session_manager::ManagedSessionHandle;
use crate::session_manager::SessionLaunchError;
use crate::session_manager::SessionLauncher;
use crate::worker::ChildWorker;
use crate::worker::WorkerHandle;
use crate::worker::ensure_fd_above_stdio;
use crate::worker::max_open_fd_limit;
use crate::worker::reset_signals_async_signal_safe;
use crate::worker::scrub_fds_for_exec;
use crate::worker::spawn_worker_direct;
use crate::zeroize::ZeroizingBytes;
use crate::zeroize::zeroize_slice;

/// Hard upper bound on a single serialized leader IPC frame (32 KiB).
pub const MAX_LEADER_MSG_BYTES: usize = 32 * 1024;

/// Default timeout for the parent <-> leader PAM + worker startup handshake.
pub const DEFAULT_LEADER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);

const LEADER_POLL_INTERVAL_MS: u16 = 100;

/// Environment variables belonging to the parent systemd service that must
/// never leak into per-session leader children.
const STRIPPED_SYSTEMD_ENV_VARS: &[&str] = &[
    "LISTEN_PID",
    "LISTEN_FDS",
    "LISTEN_FDNAMES",
    "NOTIFY_SOCKET",
    "WATCHDOG_PID",
    "WATCHDOG_USEC",
    "INVOCATION_ID",
];

/// Startup request sent once from the parent `wprs-web-session` daemon to a
/// freshly spawned `--session-leader-fd` subprocess.
#[derive(Clone, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LeaderStartRequest {
    pub pam_service: String,
    pub account: UserAccount,
    pub groups: Vec<u32>,
    pub password: String,
    pub client_ip: String,
    pub worker_config: WorkerLaunchConfig,
    pub worker_terminate_grace_ms: u64,
}

impl fmt::Debug for LeaderStartRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LeaderStartRequest")
            .field("pam_service", &self.pam_service)
            .field("account", &self.account)
            .field("groups", &self.groups)
            .field("password", &"<redacted>")
            .field("client_ip", &self.client_ip)
            .field("worker_config", &self.worker_config)
            .field("worker_terminate_grace_ms", &self.worker_terminate_grace_ms)
            .finish()
    }
}

/// Reply returned once by `--session-leader-fd` to the parent daemon after
/// authenticating and (on success) spawning the per-user worker.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum LeaderReply {
    Started {},
    AuthDenied { reason: String },
    SystemError { message: String },
}

/// Encodes a [`LeaderStartRequest`] into [`ZeroizingBytes`] so serialized
/// credential bytes are wiped on drop.
pub fn encode_leader_request(req: &LeaderStartRequest) -> Result<ZeroizingBytes> {
    let mut bytes = serde_json::to_vec(req).context("Failed to serialize LeaderStartRequest.")?;
    if bytes.is_empty() || bytes.len() > MAX_LEADER_MSG_BYTES {
        zeroize_slice(&mut bytes);
        bail!("Serialized LeaderStartRequest exceeds {MAX_LEADER_MSG_BYTES} bytes.");
    }
    Ok(ZeroizingBytes::from_vec(bytes))
}

/// Decodes a bounded [`LeaderStartRequest`] from raw JSON bytes.
pub fn decode_leader_request(bytes: &[u8]) -> Result<LeaderStartRequest> {
    if bytes.is_empty() || bytes.len() > MAX_LEADER_MSG_BYTES {
        bail!(
            "LeaderStartRequest length {} exceeds limit (1..={MAX_LEADER_MSG_BYTES}).",
            bytes.len()
        );
    }
    serde_json::from_slice(bytes).context("Invalid LeaderStartRequest JSON.")
}

/// Encodes a [`LeaderReply`] into bounded JSON bytes.
pub fn encode_leader_reply(reply: &LeaderReply) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec(reply).context("Failed to serialize LeaderReply.")?;
    if bytes.is_empty() || bytes.len() > MAX_LEADER_MSG_BYTES {
        bail!("Serialized LeaderReply exceeds {MAX_LEADER_MSG_BYTES} bytes.");
    }
    Ok(bytes)
}

/// Decodes a bounded [`LeaderReply`] from raw JSON bytes.
pub fn decode_leader_reply(bytes: &[u8]) -> Result<LeaderReply> {
    if bytes.is_empty() || bytes.len() > MAX_LEADER_MSG_BYTES {
        bail!(
            "LeaderReply length {} exceeds limit (1..={MAX_LEADER_MSG_BYTES}).",
            bytes.len()
        );
    }
    serde_json::from_slice(bytes).context("Invalid LeaderReply JSON.")
}

/// Validates and adopts the inherited `AF_UNIX` `SOCK_STREAM` descriptor passed
/// via `--session-leader-fd <fd>` during single-threaded leader startup.
///
/// # Safety
///
/// Must be called at most once during single-threaded startup before any other
/// code claims or closes `raw_fd`.
#[cfg(target_os = "linux")]
pub unsafe fn adopt_session_leader_fd(raw_fd: RawFd) -> Result<OwnedFd> {
    if raw_fd < 3 {
        bail!("Invalid --session-leader-fd {raw_fd}: expected fd >= 3.");
    }
    let _addr = nix::sys::socket::getsockname::<UnixAddr>(raw_fd)
        .with_context(|| format!("Inherited leader fd {raw_fd} is not an open AF_UNIX socket."))?;
    // SAFETY: `raw_fd >= 3` was just validated open by `getsockname`, `# Safety`
    // forbids concurrent close/reassignment, and `borrowed` stays local.
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw_fd) };
    let sock_type = nix::sys::socket::getsockopt(&borrowed, SockTypeOpt)
        .with_context(|| format!("Failed querying SO_TYPE on leader fd {raw_fd}."))?;
    if sock_type != SockType::Stream {
        bail!("Inherited leader fd {raw_fd} is not SOCK_STREAM (got {sock_type:?}).");
    }
    // SAFETY: Verified open above and `# Safety` guarantees exclusive ownership.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    nix::fcntl::fcntl(&owned, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
        .with_context(|| format!("Failed setting FD_CLOEXEC on leader fd {raw_fd}."))?;
    Ok(owned)
}

/// Fallback leader fd adoption for non-Linux targets.
///
/// # Safety
///
/// Matches the Linux signature; always returns an error on non-Linux targets.
#[cfg(not(target_os = "linux"))]
pub unsafe fn adopt_session_leader_fd(_raw_fd: RawFd) -> Result<OwnedFd> {
    bail!("--session-leader-fd is only supported on Linux.");
}

/// Verifies that `dir`, if already present on disk after `pam_open_session`, is
/// a real directory (never a symlink) owned by `expected_uid`.
///
/// Missing directories are allowed so hosts without `pam_systemd` (or test
/// harnesses) still work, while pre-planted symlinks or foreign-owned paths
/// fail closed before the worker starts.
pub fn verify_runtime_dir_ownership(dir: &Path, expected_uid: u32) -> Result<()> {
    let meta = match fs::symlink_metadata(dir) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            debug!(
                path = %dir.display(),
                uid = expected_uid,
                "Runtime directory does not exist yet after pam_open_session."
            );
            return Ok(());
        },
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "Failed to lstat user runtime directory {} after pam_open_session.",
                    dir.display()
                )
            });
        },
    };
    if meta.file_type().is_symlink() {
        bail!(
            "Refusing symlink runtime directory {} for uid {expected_uid}.",
            dir.display()
        );
    }
    if !meta.is_dir() {
        bail!(
            "Runtime path {} is not a directory for uid {expected_uid}.",
            dir.display()
        );
    }
    if meta.uid() != expected_uid {
        bail!(
            "Runtime directory {} is owned by uid {}, expected uid {expected_uid}.",
            dir.display(),
            meta.uid()
        );
    }
    Ok(())
}

fn send_leader_reply(stream: &UnixStream, reply: &LeaderReply, fd: Option<OwnedFd>) -> Result<()> {
    let bytes = encode_leader_reply(reply)?;
    send_framed_with_optional_fd(
        stream.as_fd(),
        &bytes,
        MAX_LEADER_MSG_BYTES,
        fd.as_ref().map(AsFd::as_fd),
    )
}

fn poll_leader_ctl_closed(stream: &UnixStream) -> io::Result<bool> {
    let mut pfd = [PollFd::new(
        stream.as_fd(),
        PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR,
    )];
    loop {
        match poll(&mut pfd, PollTimeout::from(LEADER_POLL_INTERVAL_MS)) {
            Ok(0) => return Ok(false),
            Ok(_) => {
                let Some(revents) = pfd[0].revents() else {
                    return Ok(false);
                };
                if revents.intersects(PollFlags::POLLHUP | PollFlags::POLLERR | PollFlags::POLLNVAL)
                {
                    return Ok(true);
                }
                if revents.contains(PollFlags::POLLIN) {
                    let mut byte = [0u8; 1];
                    let mut s = stream;
                    match s.read(&mut byte) {
                        // EOF or explicit parent teardown byte ends the leader.
                        Ok(_) => return Ok(true),
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => return Ok(true),
                    }
                }
                return Ok(false);
            },
            Err(Errno::EINTR) => return Ok(false),
            Err(err) => return Err(io::Error::from_raw_os_error(err as i32)),
        }
    }
}

/// Runs the dedicated `--session-leader-fd` subprocess lifecycle:
///
/// 1. Reads one [`LeaderStartRequest`] from `ctl_fd`.
/// 2. Opens the full PAM session in this isolated process (`pam_loginuid`,
///    `pam_systemd`, `pam_limits`).
/// 3. Validates `XDG_RUNTIME_DIR` ownership if present.
/// 4. Spawns the privilege-dropped per-user worker and passes `frontend_fd`
///    back to the parent daemon over `SCM_RIGHTS`.
/// 5. Waits until the worker exits, the parent closes `ctl_fd`, or `shutdown`
///    fires, then terminates/reaps the worker and closes PAM cleanly.
pub fn run_session_leader(ctl_fd: OwnedFd, shutdown: &AtomicBool) -> Result<()> {
    let stream = UnixStream::from(ctl_fd);
    stream
        .set_read_timeout(Some(DEFAULT_LEADER_HANDSHAKE_TIMEOUT))
        .context("Failed setting read timeout on leader control socket.")?;
    stream
        .set_write_timeout(Some(DEFAULT_LEADER_HANDSHAKE_TIMEOUT))
        .context("Failed setting write timeout on leader control socket.")?;

    let Some(raw_req) = recv_framed_no_fds(stream.as_fd(), MAX_LEADER_MSG_BYTES)
        .context("Failed reading LeaderStartRequest from parent daemon.")?
    else {
        return Ok(());
    };
    let req = decode_leader_request(raw_req.as_bytes())?;
    drop(raw_req);

    let password = ZeroizingBytes::from_string(req.password);
    let pam_backend = Arc::new(LibPamSessionBackend::default());
    let (pam_session, pam_env) = match ActivePamSession::open(
        pam_backend,
        &req.pam_service,
        &req.account.username,
        password,
        &req.client_ip,
    ) {
        Ok(pair) => pair,
        Err(PamOpenError::AuthDenied(reason)) => {
            let _ = send_leader_reply(&stream, &LeaderReply::AuthDenied { reason }, None);
            return Ok(());
        },
        Err(PamOpenError::SystemError(err)) => {
            let _ = send_leader_reply(
                &stream,
                &LeaderReply::SystemError {
                    message: format!("{err:#}"),
                },
                None,
            );
            return Ok(());
        },
    };

    let worker_env = build_worker_env(
        &req.account,
        &pam_env,
        req.worker_config.runtime_dir_override.as_deref(),
    );
    if let Some((_, runtime_dir)) = worker_env.iter().find(|(k, _)| k == "XDG_RUNTIME_DIR")
        && let Err(err) = verify_runtime_dir_ownership(Path::new(runtime_dir), req.account.uid)
    {
        warn!(
            username = %req.account.username,
            uid = req.account.uid,
            error = %err,
            "Runtime directory ownership verification failed; rolling back PAM session."
        );
        pam_session.close();
        let _ = send_leader_reply(
            &stream,
            &LeaderReply::SystemError {
                message: format!("{err:#}"),
            },
            None,
        );
        return Ok(());
    }

    let (frontend_fd, mut worker) =
        match spawn_worker_direct(&req.worker_config, &req.account, &req.groups, &worker_env) {
            Ok(pair) => pair,
            Err(err) => {
                warn!(
                    username = %req.account.username,
                    uid = req.account.uid,
                    error = %err,
                    "Worker spawn failed inside session leader; rolling back PAM session."
                );
                pam_session.close();
                let _ = send_leader_reply(
                    &stream,
                    &LeaderReply::SystemError {
                        message: format!("{err:#}"),
                    },
                    None,
                );
                return Ok(());
            },
        };

    let worker_grace = Duration::from_millis(req.worker_terminate_grace_ms);
    if let Err(err) = send_leader_reply(&stream, &LeaderReply::Started {}, Some(frontend_fd)) {
        warn!(
            username = %req.account.username,
            error = %err,
            "Failed sending LeaderReply::Started to parent; rolling back worker and PAM session."
        );
        worker.terminate_and_reap(worker_grace);
        pam_session.close();
        return Ok(());
    }

    // `frontend_fd` was moved into `send_leader_reply` and dropped immediately
    // after `sendmsg` so only the parent/front-end holds that SEQPACKET end.
    let _ = stream.set_read_timeout(None);
    let _ = stream.set_nonblocking(true);

    while !shutdown.load(Ordering::Acquire) {
        match worker.try_wait() {
            Ok(true) => break,
            Ok(false) => {},
            Err(err) => {
                warn!(
                    username = %req.account.username,
                    error = %err,
                    "Failed polling worker inside session leader; tearing down."
                );
                break;
            },
        }
        match poll_leader_ctl_closed(&stream) {
            Ok(true) => break,
            Ok(false) => {},
            Err(err) => {
                debug!(
                    username = %req.account.username,
                    error = %err,
                    "Leader control socket poll error; tearing down."
                );
                break;
            },
        }
    }

    worker.terminate_and_reap(worker_grace);
    pam_session.close();
    Ok(())
}

/// Handle held by [`crate::session_manager::SessionManager`] for one running
/// `--session-leader-fd` subprocess.
#[derive(Debug)]
pub struct SubprocessLeaderHandle {
    ctl: Option<UnixStream>,
    child: ChildWorker,
}

impl SubprocessLeaderHandle {
    /// Returns the OS PID of the per-session leader process.
    pub fn pid(&self) -> u32 {
        self.child.pid()
    }
}

impl ManagedSessionHandle for SubprocessLeaderHandle {
    fn try_wait(&mut self) -> Result<bool> {
        self.child.try_wait()
    }

    fn request_terminate(&mut self) {
        // Closing `ctl` wakes the leader's `poll()` immediately on `POLLHUP` so
        // it tears down its worker and closes PAM cleanly; `SIGTERM` serves as
        // a redundant wakeup if the leader is blocked in a syscall.
        let _ = self.ctl.take();
        self.child.request_terminate();
    }

    fn force_kill_and_reap(&mut self) {
        let _ = self.ctl.take();
        self.child.force_kill_and_reap();
    }

    fn finish_exited(&mut self) {
        let _ = self.ctl.take();
        // Ensure exited child is reaped (no-op if `try_wait` already reaped it).
        let _ = self.child.try_wait();
    }
}

impl Drop for SubprocessLeaderHandle {
    fn drop(&mut self) {
        let _ = self.ctl.take();
    }
}

struct LeaderForkRequest {
    reply: mpsc::SyncSender<Result<(UnixStream, ChildWorker)>>,
}

struct LeaderSpawnerThread {
    tx: Mutex<Option<mpsc::Sender<LeaderForkRequest>>>,
    join: Mutex<Option<thread::JoinHandle<()>>>,
}

impl fmt::Debug for LeaderSpawnerThread {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LeaderSpawnerThread")
            .finish_non_exhaustive()
    }
}

impl Drop for LeaderSpawnerThread {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            let _ = guard.take();
        }
        if let Ok(mut join_guard) = self.join.lock()
            && let Some(handle) = join_guard.take()
        {
            let _ = handle.join();
        }
    }
}

fn spawn_leader_process(leader_bin: &Path, log_level: &str) -> Result<(UnixStream, ChildWorker)> {
    if !leader_bin.exists() {
        bail!(
            "Session leader binary {} does not exist.",
            leader_bin.display()
        );
    }

    let (parent_fd, child_fd_raw) =
        create_stream_pair().context("Failed creating leader control SOCK_STREAM pair.")?;
    let child_fd = ensure_fd_above_stdio(child_fd_raw)
        .context("Failed moving leader control fd above stdio descriptors.")?;
    let child_raw = child_fd.as_raw_fd();
    let parent_pid = libc::pid_t::try_from(std::process::id()).expect("current PID fits in pid_t");
    let max_fd = max_open_fd_limit();

    let mut cmd = Command::new(leader_bin);
    cmd.args([
        OsString::from("--session-leader-fd"),
        OsString::from(child_raw.to_string()),
        OsString::from("--log-level"),
        OsString::from(log_level),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::inherit());
    for var in STRIPPED_SYSTEMD_ENV_VARS {
        cmd.env_remove(var);
    }

    // SAFETY:
    // Operation: `CommandExt::pre_exec`.
    // Contract: Runs in the single-threaded post-`fork()` child using only
    // async-signal-safe operations with zero allocation or locking.
    // Evidence: `reset_signals_async_signal_safe`, `prctl`, `scrub_fds_for_exec`,
    // and `getppid` are direct kernel syscalls or POSIX async-signal-safe calls
    // operating on precomputed stack values.
    unsafe {
        cmd.pre_exec(move || {
            reset_signals_async_signal_safe()?;
            #[cfg(target_os = "linux")]
            {
                if libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            scrub_fds_for_exec(child_raw, max_fd)?;
            #[cfg(target_os = "linux")]
            {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    return Err(io::Error::from_raw_os_error(libc::EPIPE));
                }
            }
            Ok(())
        });
    }

    let child = cmd.spawn().with_context(|| {
        format!(
            "Failed spawning per-session leader {}.",
            leader_bin.display()
        )
    })?;
    drop(child_fd);

    Ok((UnixStream::from(parent_fd), ChildWorker::from_child(child)))
}

/// Production [`SessionLauncher`] spawning a dedicated `--session-leader-fd`
/// child process per authenticated web session.
///
/// The persistent `leader-spawner` thread only forks and execs the leader
/// binary (so `PR_SET_PDEATHSIG(SIGTERM)` tracks the daemon's lifetime rather
/// than short-lived control threads), while the PAM conversation and worker
/// startup handshake run concurrently on the calling control thread.
#[derive(Debug, Clone)]
pub struct SubprocessSessionLauncher {
    spawner: Arc<LeaderSpawnerThread>,
    worker_config: WorkerLaunchConfig,
    worker_terminate_grace: Duration,
    handshake_timeout: Duration,
}

impl SubprocessSessionLauncher {
    /// Creates a launcher that spawns `leader_bin --session-leader-fd <fd>` for
    /// each session.
    pub fn new(
        leader_bin: PathBuf,
        worker_config: WorkerLaunchConfig,
        worker_terminate_grace: Duration,
    ) -> Self {
        let log_level = worker_config.log_level.clone();
        let (tx, rx) = mpsc::channel::<LeaderForkRequest>();
        let join = thread::Builder::new()
            .name("leader-spawner".to_string())
            .spawn(move || {
                while let Ok(req) = rx.recv() {
                    let res = spawn_leader_process(&leader_bin, &log_level);
                    let _ = req.reply.send(res);
                }
            })
            .expect("Failed to spawn persistent leader-spawner thread.");
        Self {
            spawner: Arc::new(LeaderSpawnerThread {
                tx: Mutex::new(Some(tx)),
                join: Mutex::new(Some(join)),
            }),
            worker_config,
            worker_terminate_grace,
            handshake_timeout: DEFAULT_LEADER_HANDSHAKE_TIMEOUT,
        }
    }

    /// Overrides the handshake timeout used while waiting for the leader's
    /// initial reply (for tests).
    #[cfg(test)]
    pub(crate) fn with_handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout;
        self
    }

    fn fork_leader(&self) -> Result<(UnixStream, ChildWorker)> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        {
            let guard = self
                .spawner
                .tx
                .lock()
                .expect("Leader spawner mutex poisoned.");
            let Some(tx) = guard.as_ref() else {
                bail!("Leader spawner thread has shut down.");
            };
            tx.send(LeaderForkRequest { reply: reply_tx })
                .map_err(|_| anyhow!("Leader spawner thread exited unexpectedly."))?;
        }
        reply_rx
            .recv()
            .context("Leader spawner thread dropped reply channel.")?
    }
}

impl SessionLauncher for SubprocessSessionLauncher {
    type Channel = OwnedFd;
    type Handle = SubprocessLeaderHandle;

    fn launch_session(
        &self,
        pam_service: &str,
        account: &UserAccount,
        groups: &[u32],
        password: ZeroizingBytes,
        client_ip: &str,
        runtime_dir_override: Option<&Path>,
    ) -> std::result::Result<(Self::Channel, Self::Handle), SessionLaunchError> {
        let (stream, mut child) = self
            .fork_leader()
            .map_err(SessionLaunchError::SystemError)?;

        if let Err(err) = stream
            .set_read_timeout(Some(self.handshake_timeout))
            .and_then(|()| stream.set_write_timeout(Some(self.handshake_timeout)))
        {
            drop(password);
            drop(stream);
            child.terminate_and_reap(Duration::from_millis(500));
            return Err(SessionLaunchError::SystemError(
                anyhow!(err).context("Failed setting leader handshake socket timeout."),
            ));
        }

        let mut worker_config = self.worker_config.clone();
        if let Some(override_dir) = runtime_dir_override {
            worker_config.runtime_dir_override = Some(override_dir.to_path_buf());
        }

        let password_str = match password.as_str() {
            Some(s) => s.to_string(),
            None => {
                drop(password);
                drop(stream);
                child.terminate_and_reap(Duration::from_millis(500));
                return Err(SessionLaunchError::SystemError(anyhow!(
                    "Password contains invalid UTF-8."
                )));
            },
        };
        drop(password);

        let mut req = LeaderStartRequest {
            pam_service: pam_service.to_string(),
            account: account.clone(),
            groups: groups.to_vec(),
            password: password_str,
            client_ip: client_ip.to_string(),
            worker_config,
            worker_terminate_grace_ms: u64::try_from(self.worker_terminate_grace.as_millis())
                .unwrap_or(u64::MAX),
        };
        let encoded = encode_leader_request(&req);
        // Wipe plaintext password inside `req` immediately after serializing.
        let pw_zero = ZeroizingBytes::from_string(std::mem::take(&mut req.password));
        drop(pw_zero);

        let encoded = match encoded {
            Ok(bytes) => bytes,
            Err(err) => {
                drop(stream);
                child.terminate_and_reap(Duration::from_millis(500));
                return Err(SessionLaunchError::SystemError(err));
            },
        };
        let send_res = send_framed_with_optional_fd(
            stream.as_fd(),
            encoded.as_bytes(),
            MAX_LEADER_MSG_BYTES,
            None,
        );
        drop(encoded);
        if let Err(err) = send_res {
            drop(stream);
            child.terminate_and_reap(Duration::from_millis(500));
            return Err(SessionLaunchError::SystemError(
                err.context("Failed sending LeaderStartRequest to session leader."),
            ));
        }

        let reply_pair = match recv_framed_with_optional_fd(stream.as_fd(), MAX_LEADER_MSG_BYTES) {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                drop(stream);
                child.terminate_and_reap(Duration::from_millis(500));
                return Err(SessionLaunchError::SystemError(anyhow!(
                    "Session leader closed control channel before replying."
                )));
            },
            Err(err) => {
                drop(stream);
                child.terminate_and_reap(Duration::from_millis(500));
                return Err(SessionLaunchError::SystemError(
                    err.context("Failed reading LeaderReply from session leader."),
                ));
            },
        };
        let (raw_reply, maybe_fd) = reply_pair;
        let reply = match decode_leader_reply(raw_reply.as_bytes()) {
            Ok(r) => r,
            Err(err) => {
                drop(maybe_fd);
                drop(stream);
                child.terminate_and_reap(Duration::from_millis(500));
                return Err(SessionLaunchError::SystemError(err));
            },
        };

        match reply {
            LeaderReply::Started {} => {
                let Some(frontend_fd) = maybe_fd else {
                    drop(stream);
                    child.terminate_and_reap(Duration::from_millis(500));
                    return Err(SessionLaunchError::SystemError(anyhow!(
                        "Session leader replied Started without attaching frontend fd."
                    )));
                };
                let _ = stream.set_read_timeout(None);
                let _ = stream.set_write_timeout(None);
                Ok((
                    frontend_fd,
                    SubprocessLeaderHandle {
                        ctl: Some(stream),
                        child,
                    },
                ))
            },
            LeaderReply::AuthDenied { reason } => {
                drop(maybe_fd);
                drop(stream);
                child.terminate_and_reap(Duration::from_millis(500));
                Err(SessionLaunchError::AuthDenied(reason))
            },
            LeaderReply::SystemError { message } => {
                drop(maybe_fd);
                drop(stream);
                child.terminate_and_reap(Duration::from_millis(500));
                Err(SessionLaunchError::SystemError(anyhow!("{message}")))
            },
        }
    }
}

#[cfg(test)]
#[path = "leader_tests.rs"]
mod tests;

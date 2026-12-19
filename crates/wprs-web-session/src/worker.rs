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

//! Per-user `wprs-web-proxy --worker-fd <fd>` spawning with strict
//! async-signal-safe privilege dropping, descriptor scrubbing, clean `stderr`,
//! and parallel-capable `SIGTERM` -> `SIGKILL` reaping.

use std::ffi::CString;
use std::ffi::OsString;
use std::fmt;
#[cfg(target_os = "linux")]
use std::fs;
use std::io;
use std::mem;
use std::os::fd::AsRawFd;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::path::PathBuf;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::ptr;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::fcntl::FcntlArg;
#[cfg(not(target_os = "linux"))]
use nix::fcntl::FdFlag;
use nix::fcntl::fcntl;
use nix::sys::signal::Signal;
use nix::sys::signal::kill;
use nix::unistd::Pid;
use nix::unistd::SysconfVar;
use nix::unistd::sysconf;
use tracing::debug;
use tracing::warn;

use crate::config::WorkerLaunchConfig;
use crate::fd_passing::create_seqpacket_pair;
use crate::passwd::UserAccount;
use crate::time::BootTime;

/// Handle to a running per-user worker process managed by `SessionManager`.
pub trait WorkerHandle: Send + fmt::Debug {
    /// Non-blocking check whether the worker has exited (reaping it if so).
    fn try_wait(&mut self) -> Result<bool>;

    /// Initiates graceful termination (`SIGTERM`) without blocking so callers
    /// can tear down many workers concurrently against one shared deadline.
    fn request_terminate(&mut self) {}

    /// Escalates immediately to `SIGKILL` and reaps the worker.
    fn force_kill_and_reap(&mut self) {
        self.terminate_and_reap(Duration::ZERO);
    }

    /// Escalates `SIGTERM` -> bounded wait -> `SIGKILL` and reaps the worker.
    fn terminate_and_reap(&mut self, grace: Duration);
}

/// Factory spawning per-user worker processes and returning their paired
/// front-end channel and [`WorkerHandle`].
pub trait WorkerSpawner: Send + Sync + fmt::Debug {
    type Channel: Send + fmt::Debug;
    type Worker: WorkerHandle;

    fn spawn_worker(
        &self,
        account: &UserAccount,
        groups: &[u32],
        env: &[(String, String)],
    ) -> Result<(Self::Channel, Self::Worker)>;
}

/// Expands optional `{uid}` placeholders and resolves relative socket paths
/// against the target user's runtime directory.
pub fn resolve_user_socket_path(template: &Path, uid: u32, runtime_dir: &Path) -> PathBuf {
    let raw = template.to_string_lossy();
    let expanded = raw.replace("{uid}", &uid.to_string());
    let path = PathBuf::from(expanded);
    if path.is_absolute() {
        path
    } else {
        runtime_dir.join(path)
    }
}

/// Constructs the CLI argument list passed to `wprs-web-proxy --worker-fd <fd>`.
pub fn build_worker_args(
    cfg: &WorkerLaunchConfig,
    account: &UserAccount,
    worker_fd: RawFd,
) -> Vec<OsString> {
    let runtime_dir = cfg
        .runtime_dir_override
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("/run/user/{}", account.uid)));

    let mut args: Vec<OsString> = vec![
        OsString::from("--worker-fd"),
        OsString::from(worker_fd.to_string()),
        OsString::from("--trust-proxy"),
        OsString::from("--desktop-service"),
        OsString::from(&cfg.desktop_service),
        OsString::from("--log-level"),
        OsString::from(&cfg.log_level),
    ];

    if cfg.auto_start_desktop {
        args.push(OsString::from("--auto-start-desktop"));
    }
    for de in &cfg.allow_de {
        args.push(OsString::from("--allow-de"));
        args.push(OsString::from(de));
    }
    for app_id in &cfg.allow_desktop_app {
        args.push(OsString::from("--allow-desktop-app"));
        args.push(OsString::from(app_id));
    }
    if let Some(apps_cfg) = &cfg.apps_config {
        args.push(OsString::from("--apps-config"));
        args.push(apps_cfg.as_os_str().to_os_string());
    }
    for dir in &cfg.app_desktop_dirs {
        args.push(OsString::from("--app-desktop-dirs"));
        args.push(dir.as_os_str().to_os_string());
    }
    if let Some(sock) = &cfg.wprsd_socket {
        args.push(OsString::from("--wprsd-socket"));
        args.push(resolve_user_socket_path(sock, account.uid, &runtime_dir).into_os_string());
    }
    if let Some(ctrl_sock) = &cfg.wprsd_control_socket {
        args.push(OsString::from("--wprsd-control-socket"));
        args.push(resolve_user_socket_path(ctrl_sock, account.uid, &runtime_dir).into_os_string());
    }
    if let Some(audio_sock) = &cfg.audiofwd_socket {
        args.push(OsString::from("--audiofwd-socket"));
        args.push(resolve_user_socket_path(audio_sock, account.uid, &runtime_dir).into_os_string());
    }

    args
}

/// Live OS child worker process backed by [`std::process::Child`].
#[derive(Debug)]
pub struct ChildWorker {
    child: Child,
    exited: bool,
}

impl ChildWorker {
    /// Wraps an already-spawned [`Child`].
    pub(crate) fn from_child(child: Child) -> Self {
        Self {
            child,
            exited: false,
        }
    }

    /// Returns the OS process ID of the worker child.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    fn send_signal(&self, sig: Signal) {
        let Ok(raw_pid) = libc::pid_t::try_from(self.child.id()) else {
            return;
        };
        if raw_pid <= 0 {
            return;
        }
        if let Err(err) = kill(Pid::from_raw(raw_pid), sig)
            && err != Errno::ESRCH
        {
            debug!(pid = raw_pid, ?sig, error = %err, "Failed signaling child process.");
        }
    }
}

impl WorkerHandle for ChildWorker {
    fn try_wait(&mut self) -> Result<bool> {
        if self.exited {
            return Ok(true);
        }
        match self
            .child
            .try_wait()
            .context("waitpid(WNOHANG) on worker failed.")?
        {
            Some(status) => {
                debug!(pid = self.child.id(), %status, "Per-user web worker exited.");
                self.exited = true;
                Ok(true)
            },
            None => Ok(false),
        }
    }

    fn request_terminate(&mut self) {
        if self.exited || matches!(self.try_wait(), Ok(true)) {
            return;
        }
        self.send_signal(Signal::SIGTERM);
    }

    fn force_kill_and_reap(&mut self) {
        if self.exited || matches!(self.try_wait(), Ok(true)) {
            return;
        }
        warn!(
            pid = self.child.id(),
            "Per-user web worker did not exit after SIGTERM grace period; sending SIGKILL."
        );
        self.send_signal(Signal::SIGKILL);
        match self.child.wait() {
            Ok(status) => {
                debug!(pid = self.child.id(), %status, "Reaped worker after SIGKILL.");
                self.exited = true;
            },
            Err(err) => {
                warn!(pid = self.child.id(), error = %err, "Failed waiting on worker after SIGKILL.");
                self.exited = true;
            },
        }
    }

    fn terminate_and_reap(&mut self, grace: Duration) {
        if self.exited || matches!(self.try_wait(), Ok(true)) {
            return;
        }

        self.request_terminate();
        let deadline = BootTime::now() + grace;
        while BootTime::now() < deadline {
            if matches!(self.try_wait(), Ok(true)) {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }

        self.force_kill_and_reap();
    }
}

impl Drop for ChildWorker {
    fn drop(&mut self) {
        if !self.exited {
            self.terminate_and_reap(Duration::from_millis(200));
        }
    }
}

/// Ensures `fd` has a descriptor number `> 2` so stdin/stdout/stderr setup
/// cannot collide with it.
pub(crate) fn ensure_fd_above_stdio(fd: OwnedFd) -> io::Result<OwnedFd> {
    if fd.as_raw_fd() > 2 {
        return Ok(fd);
    }
    #[cfg(target_os = "linux")]
    let duped = fcntl(&fd, FcntlArg::F_DUPFD_CLOEXEC(3))
        .map_err(|err| io::Error::from_raw_os_error(err as i32))?;
    #[cfg(not(target_os = "linux"))]
    let duped =
        fcntl(&fd, FcntlArg::F_DUPFD(3)).map_err(|err| io::Error::from_raw_os_error(err as i32))?;
    if duped < 3 {
        return Err(io::Error::other(
            "fcntl(F_DUPFD) returned unexpected descriptor < 3.",
        ));
    }
    // SAFETY: `duped >= 3` is a freshly duplicated open descriptor returned by
    // `fcntl(F_DUPFD[_CLOEXEC])` with exclusive ownership transferred here.
    let owned = unsafe { OwnedFd::from_raw_fd(duped) };
    #[cfg(not(target_os = "linux"))]
    {
        fcntl(&owned, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
            .map_err(|err| io::Error::from_raw_os_error(err as i32))?;
    }
    Ok(owned)
}

pub(crate) fn max_open_fd_limit() -> libc::c_int {
    match sysconf(SysconfVar::OPEN_MAX) {
        Ok(Some(raw)) if raw > 0 => raw.clamp(1024, 65_536) as libc::c_int,
        _ => 4096,
    }
}

/// Decides whether `pre_exec` should invoke `setgroups(2)`.
///
/// Inside unprivileged user namespaces where `/proc/self/setgroups` contains
/// `"deny"`, the kernel rejects `setgroups(2)` with `EPERM` even when keeping
/// the current UID/GID unchanged (`drop_privs` triggered solely by `euid == 0`).
/// When the target UID/GID differs from the current process credentials, we
/// always fail closed and still require `setgroups(2)`.
pub(crate) fn should_call_setgroups(
    current_euid: u32,
    current_egid: u32,
    target_uid: u32,
    target_gid: u32,
    setgroups_denied: bool,
) -> bool {
    let changing_id = target_uid != current_euid || target_gid != current_egid;
    if changing_id {
        return true;
    }
    current_euid == 0 && !setgroups_denied
}

#[cfg(target_os = "linux")]
fn proc_setgroups_is_denied() -> bool {
    fs::read_to_string("/proc/self/setgroups")
        .map(|s| s.trim() == "deny")
        .unwrap_or(false)
}

#[cfg(not(target_os = "linux"))]
fn proc_setgroups_is_denied() -> bool {
    false
}

/// Async-signal-safe helper resetting default signal dispositions **before**
/// unblocking the signal mask in the post-fork child (`SB28`).
///
/// # Safety
///
/// Must only be invoked inside a post-`fork()` child (`pre_exec`) with no
/// concurrent threads running in the child address space.
pub(crate) unsafe fn reset_signals_async_signal_safe() -> io::Result<()> {
    // SAFETY: `libc::sigaction` and `libc::sigset_t` are C POD types;
    // `sigemptyset`, `sigaction`, and `sigprocmask` are async-signal-safe per
    // POSIX `signal-safety(7)`. Resetting dispositions before unblocking avoids
    // delivering a pending signal to a parent handler before `execve`.
    unsafe {
        let mut dfl: libc::sigaction = mem::zeroed();
        dfl.sa_sigaction = libc::SIG_DFL;
        if libc::sigemptyset(&raw mut dfl.sa_mask) != 0 {
            return Err(io::Error::last_os_error());
        }
        for sig in [
            libc::SIGINT,
            libc::SIGTERM,
            libc::SIGHUP,
            libc::SIGQUIT,
            libc::SIGPIPE,
            libc::SIGCHLD,
            libc::SIGALRM,
            libc::SIGUSR1,
            libc::SIGUSR2,
        ] {
            if libc::sigaction(sig, &raw const dfl, ptr::null_mut()) != 0 {
                return Err(io::Error::last_os_error());
            }
        }

        let mut empty: libc::sigset_t = mem::zeroed();
        if libc::sigemptyset(&raw mut empty) != 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::sigprocmask(libc::SIG_SETMASK, &raw const empty, ptr::null_mut()) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Async-signal-safe helper marking every file descriptor `> 2` except
/// `keep_fd` as `FD_CLOEXEC` (so `execve` closes them atomically without
/// disrupting `std::process::Command`'s internal exec-error pipe) and clearing
/// `FD_CLOEXEC` on `keep_fd`.
///
/// # Safety
///
/// Must only be invoked in a single-threaded post-`fork()` child (`pre_exec`)
/// where `keep_fd > 2` is a valid open descriptor.
pub(crate) unsafe fn scrub_fds_for_exec(keep_fd: RawFd, max_fd: libc::c_int) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    let used_close_range = {
        const CLOSE_RANGE_CLOEXEC: libc::c_uint = 1 << 2;
        let mut ok = true;
        if keep_fd > 3 {
            let last = (keep_fd - 1) as libc::c_uint;
            // SAFETY: Direct `SYS_close_range` syscall with
            // `CLOSE_RANGE_CLOEXEC` is async-signal-safe and touches only fd
            // flags in `[3, keep_fd - 1]`.
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_close_range,
                    3 as libc::c_uint,
                    last,
                    CLOSE_RANGE_CLOEXEC,
                )
            };
            if rc != 0 {
                let err = io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(libc::ENOSYS | libc::EINVAL)) {
                    ok = false;
                } else {
                    return Err(err);
                }
            }
        }
        if ok && (keep_fd as libc::c_uint) < libc::c_uint::MAX {
            // Cast to `c_uint` BEFORE `+ 1` so `keep_fd == i32::MAX` cannot
            // signed-overflow (`SB28`).
            let first = (keep_fd as libc::c_uint) + 1;
            // SAFETY: Direct `SYS_close_range` syscall with
            // `CLOSE_RANGE_CLOEXEC` marks all descriptors `> keep_fd` as
            // close-on-exec without closing Rust's exec-error reporting pipe.
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_close_range,
                    first,
                    libc::c_uint::MAX,
                    CLOSE_RANGE_CLOEXEC,
                )
            };
            if rc != 0 {
                let err = io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(libc::ENOSYS | libc::EINVAL)) {
                    ok = false;
                } else {
                    return Err(err);
                }
            }
        }
        ok
    };

    #[cfg(not(target_os = "linux"))]
    let used_close_range = false;

    if !used_close_range {
        // Fallback when `close_range(2)` is unavailable (pre-5.9 Linux or
        // non-Linux): walk `3..max_fd` (clamped at 65,536 to bound startup time
        // under high `RLIMIT_NOFILE`) and propagate any non-`EBADF` `F_SETFD`
        // failure.
        for fd in 3..max_fd {
            if fd == keep_fd {
                continue;
            }
            // SAFETY: `fcntl(F_GETFD)` / `fcntl(F_SETFD)` are async-signal-safe
            // and fail cleanly with `EBADF` for unused descriptor numbers.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags >= 0
                    && (flags & libc::FD_CLOEXEC) == 0
                    && libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) < 0
                {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() != Some(libc::EBADF) {
                        return Err(err);
                    }
                }
            }
        }
    }

    // Clear `FD_CLOEXEC` on `keep_fd` so the worker inherits it across `execve`.
    // SAFETY: `keep_fd` is open per `# Safety` and `fcntl` is async-signal-safe.
    unsafe {
        let flags = libc::fcntl(keep_fd, libc::F_GETFD);
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::fcntl(keep_fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

struct SpawnRequest {
    account: UserAccount,
    groups: Vec<u32>,
    env: Vec<(String, String)>,
    reply: mpsc::SyncSender<Result<(OwnedFd, ChildWorker)>>,
}

struct SpawnerThread {
    tx: Mutex<Option<mpsc::Sender<SpawnRequest>>>,
    join: Mutex<Option<thread::JoinHandle<()>>>,
}

impl fmt::Debug for SpawnerThread {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpawnerThread").finish_non_exhaustive()
    }
}

impl Drop for SpawnerThread {
    fn drop(&mut self) {
        if let Ok(mut tx_guard) = self.tx.lock() {
            let _ = tx_guard.take();
        }
        if let Ok(mut join_guard) = self.join.lock()
            && let Some(handle) = join_guard.take()
        {
            let _ = handle.join();
        }
    }
}

/// Production [`WorkerSpawner`] spawning per-user `wprs-web-proxy --worker-fd`
/// processes with full privilege dropping, clean `stderr`, and fd/env
/// isolation.
///
/// All child processes are forked from a single persistent spawner thread that
/// stays alive for the lifetime of this spawner so Linux's
/// `PR_SET_PDEATHSIG(SIGTERM)` fires only if the session helper exits or
/// crashes, never when a short-lived control-connection thread finishes.
#[derive(Debug, Clone)]
pub struct PrivilegeDroppingSpawner {
    inner: Arc<SpawnerThread>,
}

/// Spawns a single per-user `wprs-web-proxy --worker-fd <fd>` process directly
/// from the calling thread (used by both [`PrivilegeDroppingSpawner`] and the
/// single-threaded `--session-leader-fd` subprocess).
pub(crate) fn spawn_worker_direct(
    cfg: &WorkerLaunchConfig,
    account: &UserAccount,
    groups: &[u32],
    env: &[(String, String)],
) -> Result<(OwnedFd, ChildWorker)> {
    if !cfg.proxy_bin.exists() {
        bail!("Worker binary {} does not exist.", cfg.proxy_bin.display());
    }

    let (frontend_fd, worker_fd_raw) =
        create_seqpacket_pair().context("Failed creating worker SOCK_SEQPACKET pair.")?;
    let worker_fd = ensure_fd_above_stdio(worker_fd_raw)
        .context("Failed moving worker fd above stdio descriptors.")?;
    let worker_raw = worker_fd.as_raw_fd();

    let args = build_worker_args(cfg, account, worker_raw);
    let home_c = CString::new(account.home.as_os_str().as_bytes())
        .context("User home directory contains an interior NUL byte.")?;
    let groups_vec: Vec<libc::gid_t> = groups.to_vec();
    let target_uid: libc::uid_t = account.uid;
    let target_gid: libc::gid_t = account.gid;
    let current_euid = nix::unistd::Uid::effective().as_raw();
    let current_egid = nix::unistd::Gid::effective().as_raw();
    let drop_privs = current_euid == 0 || target_uid != current_euid || target_gid != current_egid;
    let setgroups_denied = proc_setgroups_is_denied();
    let call_setgroups = should_call_setgroups(
        current_euid,
        current_egid,
        target_uid,
        target_gid,
        setgroups_denied,
    );
    let parent_pid = libc::pid_t::try_from(std::process::id()).expect("current PID fits in pid_t");
    let max_fd = max_open_fd_limit();

    let mut cmd = Command::new(&cfg.proxy_bin);
    // Attach `/dev/null` to `stderr` (`P9`) so unprivileged per-user workers
    // never inherit root `wprs-web-session.service`'s pre-tagged journald fd
    // (preventing root log spoofing and journal rate-limit flooding).
    cmd.args(&args)
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    // SAFETY:
    // Operation: `CommandExt::pre_exec`.
    // Contract: The closure runs in the post-`fork()` child before `execve()`
    // and must execute only async-signal-safe operations with zero heap
    // allocation, locking, or logging.
    // Evidence:
    // - `home_c`, `groups_vec`, `target_uid`, `target_gid`, `drop_privs`,
    //   `call_setgroups`, `parent_pid`, `max_fd`, and `worker_raw` are prepared
    //   before `fork()`.
    // - On Linux, credential transitions invoke direct kernel syscalls
    //   (`SYS_setgroups`, `SYS_setresgid`, `SYS_setresuid`), bypassing glibc
    //   NPTL `setxid` synchronization and clearing saved-set-UID/GID (`SB28`).
    //   When `groups_vec` is empty, `ptr::null()` is passed instead of a
    //   dangling `Vec` pointer.
    // - All other calls (`sigaction`, `sigprocmask`, `prctl`, `close_range`,
    //   `fcntl`, `getuid`/`geteuid`/`getgid`/`getegid`, `getppid`, `chdir`) are
    //   direct syscalls or POSIX async-signal-safe functions returning raw
    //   `io::Error` without allocating.
    unsafe {
        cmd.pre_exec(move || {
            reset_signals_async_signal_safe()?;

            // Disable core dumps/ptrace BEFORE dropping privileges so the
            // target user cannot attach to the pre-exec address space.
            #[cfg(target_os = "linux")]
            {
                if libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
            }

            scrub_fds_for_exec(worker_raw, max_fd)?;

            if drop_privs {
                #[cfg(target_os = "linux")]
                {
                    if call_setgroups {
                        let groups_ptr = if groups_vec.is_empty() {
                            ptr::null()
                        } else {
                            groups_vec.as_ptr()
                        };
                        if libc::syscall(libc::SYS_setgroups, groups_vec.len(), groups_ptr) != 0 {
                            return Err(io::Error::last_os_error());
                        }
                    }
                    if libc::syscall(libc::SYS_setresgid, target_gid, target_gid, target_gid) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::syscall(libc::SYS_setresuid, target_uid, target_uid, target_uid) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (&groups_vec, call_setgroups);
                    return Err(io::Error::from_raw_os_error(libc::ENOSYS));
                }
            }

            // Fail hard if real or effective credentials do not match target.
            if libc::geteuid() != target_uid
                || libc::getegid() != target_gid
                || libc::getuid() != target_uid
                || libc::getgid() != target_gid
            {
                return Err(io::Error::from_raw_os_error(libc::EPERM));
            }

            // Re-apply PR_SET_DUMPABLE and set PR_SET_PDEATHSIG AFTER
            // credential transitions (setresuid resets both on Linux) and check
            // `getppid()` to close the fork-to-prctl race.
            #[cfg(target_os = "linux")]
            {
                if libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    return Err(io::Error::from_raw_os_error(libc::EPIPE));
                }
            }

            if libc::chdir(home_c.as_ptr()) != 0 && libc::chdir(c"/".as_ptr()) != 0 {
                return Err(io::Error::last_os_error());
            }

            Ok(())
        });
    }

    let child = cmd.spawn().with_context(|| {
        format!(
            "Failed to spawn per-user worker {} for {:?} (uid {}).",
            cfg.proxy_bin.display(),
            account.username,
            account.uid
        )
    })?;
    // Parent drops its copy of `worker_fd` immediately so only the child
    // holds the worker end of the anonymous SEQPACKET pair.
    drop(worker_fd);

    Ok((frontend_fd, ChildWorker::from_child(child)))
}

impl PrivilegeDroppingSpawner {
    /// Creates a spawner backed by a persistent spawner thread using `cfg`.
    pub fn new(cfg: WorkerLaunchConfig) -> Self {
        let (tx, rx) = mpsc::channel::<SpawnRequest>();
        let join = thread::Builder::new()
            .name("worker-spawner".to_string())
            .spawn(move || {
                while let Ok(req) = rx.recv() {
                    let res = spawn_worker_direct(&cfg, &req.account, &req.groups, &req.env);
                    let _ = req.reply.send(res);
                }
            })
            .expect("Failed to spawn persistent worker-spawner thread.");
        Self {
            inner: Arc::new(SpawnerThread {
                tx: Mutex::new(Some(tx)),
                join: Mutex::new(Some(join)),
            }),
        }
    }
}

impl WorkerSpawner for PrivilegeDroppingSpawner {
    type Channel = OwnedFd;
    type Worker = ChildWorker;

    fn spawn_worker(
        &self,
        account: &UserAccount,
        groups: &[u32],
        env: &[(String, String)],
    ) -> Result<(Self::Channel, Self::Worker)> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let req = SpawnRequest {
            account: account.clone(),
            groups: groups.to_vec(),
            env: env.to_vec(),
            reply: reply_tx,
        };
        {
            let tx_guard = self.inner.tx.lock().expect("Spawner mutex poisoned.");
            let Some(tx) = tx_guard.as_ref() else {
                bail!("Worker spawner thread has shut down.");
            };
            tx.send(req)
                .map_err(|_| anyhow::anyhow!("Worker spawner thread exited unexpectedly."))?;
        }
        reply_rx
            .recv()
            .context("Worker spawner thread dropped reply channel.")?
    }
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;

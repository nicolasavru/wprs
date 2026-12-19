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

//! Pre-bound X11 listening socket management, per-session `.Xauthority`
//! generation, and lazy on-demand XWayland child supervision for `wprsd`.
//!
//! `wprsd` owns `/tmp/.X<N>-lock`, the mode-`0600` `/tmp/.X11-unix/X<N>`
//! listening socket, and (for `xwayland-xdg-shell`) a `0600`
//! `MIT-MAGIC-COOKIE-1` `.Xauthority` file across the full daemon lifetime.
//! Polling the pre-bound listening socket in `calloop` avoids spawning any
//! XWayland process during Wayland-only sessions and allows transparent respawn
//! after a clean exit or crash without invalidating `DISPLAY` or `XAUTHORITY`.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::env;
use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::fs::Permissions;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Command;
use std::process::ExitStatus;
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::time::Duration;
use std::time::Instant;

use calloop::Interest;
use calloop::LoopHandle;
use calloop::Mode;
use calloop::PostAction;
use calloop::RegistrationToken;
use calloop::generic::Generic;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use nix::errno::Errno;
use nix::fcntl::FcntlArg;
use nix::fcntl::FdFlag;
use nix::fcntl::fcntl;
use nix::sys::signal;
use nix::sys::socket;
use nix::sys::socket::AddressFamily;
use nix::sys::socket::Backlog;
use nix::sys::socket::SockFlag;
use nix::sys::socket::SockType;
use nix::sys::socket::UnixAddr;
use nix::unistd;
use nix::unistd::Pid;
use wprs_protocol::args::XwaylandBackend;
use wprs_protocol::child_supervisor::ChildExitMonitor;
use wprs_protocol::child_supervisor::SupervisedChild;
use wprs_protocol::prelude::*;
use wprs_protocol::systemd;

const DEFAULT_X11_LOCK_DIR: &str = "/tmp";
const DEFAULT_X11_SOCKET_DIR: &str = "/tmp/.X11-unix";
const DYNAMIC_DISPLAY_START: u32 = 100;
const DYNAMIC_DISPLAY_MAX: u32 = 1024;
const DYNAMIC_DISPLAY_FALLBACK_START: u32 = 33;
const MIT_MAGIC_COOKIE_1: &[u8] = b"MIT-MAGIC-COOKIE-1";
const XAUTH_FAMILY_WILD: u16 = 0xFFFF;
const FAST_CRASH_THRESHOLD: Duration = Duration::from_secs(1);
const FAST_CRASH_REARM_BACKOFF: Duration = Duration::from_millis(250);
const SPAWN_FAILURE_REARM_BACKOFF: Duration = Duration::from_secs(1);

static SPAWN_FD_LOCK: Mutex<()> = Mutex::new(());

/// Encodes a single `FamilyWild` `MIT-MAGIC-COOKIE-1` `.Xauthority` entry in
/// big-endian `libXau` binary format so the file authenticates any local X11
/// display number without embedding a hostname.
pub(crate) fn encode_xauth_cookie_entry(cookie: [u8; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + 2 + 2 + 2 + MIT_MAGIC_COOKIE_1.len() + 2 + cookie.len());
    out.extend_from_slice(&XAUTH_FAMILY_WILD.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&(MIT_MAGIC_COOKIE_1.len() as u16).to_be_bytes());
    out.extend_from_slice(MIT_MAGIC_COOKIE_1);
    out.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
    out.extend_from_slice(&cookie);
    out
}

/// Private `0o600` `.Xauthority` file owned by `wprsd` for the full daemon
/// lifetime (surviving XWayland restarts) and unlinked on [`Drop`].
#[derive(Debug)]
pub struct WprsdXauthorityFile {
    path: PathBuf,
    cookie: [u8; 16],
}

impl WprsdXauthorityFile {
    /// Creates a uniquely named `0o600` `.Xauthority` file in `dir` seeded
    /// with 16 random bytes from `/dev/urandom`.
    pub fn create_in(dir: &Path) -> io::Result<Self> {
        let mut urandom = File::open("/dev/urandom")?;
        let mut cookie = [0u8; 16];
        urandom.read_exact(&mut cookie)?;
        let entry = encode_xauth_cookie_entry(cookie);
        let pid = process::id();
        for _ in 0..32 {
            let mut suffix = [0u8; 8];
            urandom.read_exact(&mut suffix)?;
            let suffix_u64 = u64::from_ne_bytes(suffix);
            let path = dir.join(format!("wprsd-xauth-{pid}-{suffix_u64:016x}.xauth"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(mut file) => {
                    if let Err(err) = file
                        .write_all(&entry)
                        .and_then(|()| file.set_permissions(Permissions::from_mode(0o600)))
                    {
                        drop(file);
                        let _ = fs::remove_file(&path);
                        return Err(err);
                    }
                    return Ok(Self { path, cookie });
                },
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Failed to allocate a unique wprsd Xauthority filename.",
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn cookie(&self) -> [u8; 16] {
        self.cookie
    }
}

impl Drop for WprsdXauthorityFile {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_file(&self.path)
            && err.kind() != io::ErrorKind::NotFound
        {
            warn!(path = %self.path.display(), "Failed to remove wprsd Xauthority file: {err}");
        }
    }
}

struct CleanupPathGuard {
    path: Option<PathBuf>,
}

impl CleanupPathGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn defuse(mut self) -> PathBuf {
        self.path.take().expect("CleanupPathGuard already defused")
    }
}

impl Drop for CleanupPathGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(&path);
        }
    }
}

fn try_create_lockfile(lock_path: &Path) -> io::Result<CleanupPathGuard> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o644)
        .open(lock_path)?;
    let guard = CleanupPathGuard::new(lock_path.to_path_buf());
    writeln!(file, "{:>10}", process::id())?;
    Ok(guard)
}

fn lockfile_owner_is_dead(lock_path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(lock_path) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    let Ok(file) = File::open(lock_path) else {
        return false;
    };
    let mut raw = String::new();
    if file.take(64).read_to_string(&mut raw).is_err() {
        return false;
    }
    let Ok(pid) = raw.trim().parse::<i32>() else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    matches!(signal::kill(Pid::from_raw(pid), None), Err(Errno::ESRCH))
}

fn acquire_x11_lock(lock_dir: &Path, display: u32) -> io::Result<CleanupPathGuard> {
    let lock_path = lock_dir.join(format!(".X{display}-lock"));
    match try_create_lockfile(&lock_path) {
        Ok(guard) => Ok(guard),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            if lockfile_owner_is_dead(&lock_path) && fs::remove_file(&lock_path).is_ok() {
                return try_create_lockfile(&lock_path).map_err(|retry_err| {
                    if retry_err.kind() == io::ErrorKind::AlreadyExists {
                        io::Error::new(
                            io::ErrorKind::AddrInUse,
                            format!("X11 display :{display} lockfile is in use."),
                        )
                    } else {
                        retry_err
                    }
                });
            }
            Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                format!("X11 display :{display} lockfile is in use."),
            ))
        },
        Err(err) => Err(err),
    }
}

#[cfg(target_os = "linux")]
fn abstract_x11_socket_is_occupied(display: u32) -> io::Result<bool> {
    let probe = socket::socket(
        AddressFamily::Unix,
        SockType::Stream,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
        None,
    )
    .map_err(io::Error::from)?;
    let addr = UnixAddr::new_abstract(format!("/tmp/.X11-unix/X{display}").as_bytes())
        .map_err(io::Error::from)?;
    match socket::bind(probe.as_raw_fd(), &addr) {
        Ok(()) => Ok(false),
        Err(Errno::EADDRINUSE) => Ok(true),
        Err(err) => Err(io::Error::from(err)),
    }
}

#[cfg(not(target_os = "linux"))]
fn abstract_x11_socket_is_occupied(_display: u32) -> io::Result<bool> {
    Ok(false)
}

fn ensure_x11_socket_dir(socket_dir: &Path) -> io::Result<()> {
    if socket_dir.exists() {
        return Ok(());
    }
    fs::create_dir_all(socket_dir)?;
    if socket_dir == Path::new(DEFAULT_X11_SOCKET_DIR) {
        let _ = fs::set_permissions(socket_dir, Permissions::from_mode(0o1777));
    }
    Ok(())
}

fn bind_filesystem_x11_socket(socket_path: &Path) -> io::Result<(OwnedFd, CleanupPathGuard)> {
    let euid = unistd::geteuid().as_raw();
    match fs::symlink_metadata(socket_path) {
        Ok(meta) => {
            if meta.file_type().is_socket() && meta.uid() == euid {
                fs::remove_file(socket_path)?;
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!(
                        "X11 socket {} already exists and is not owned by UID {euid}.",
                        socket_path.display(),
                    ),
                ));
            }
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => {},
        Err(err) => return Err(err),
    }

    let fd = socket::socket(
        AddressFamily::Unix,
        SockType::Stream,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
        None,
    )
    .map_err(io::Error::from)?;
    let addr = UnixAddr::new(socket_path).map_err(io::Error::from)?;
    socket::bind(fd.as_raw_fd(), &addr).map_err(io::Error::from)?;
    let sock_guard = CleanupPathGuard::new(socket_path.to_path_buf());

    // Restrict permissions to 0600 before listen(2) so no other local user can
    // connect even briefly during startup.
    let bound_meta = fs::symlink_metadata(socket_path)?;
    if !bound_meta.file_type().is_socket() || bound_meta.uid() != euid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "Bound X11 socket {} is not a socket owned by UID {euid}.",
                socket_path.display(),
            ),
        ));
    }
    fs::set_permissions(socket_path, Permissions::from_mode(0o600))?;
    socket::listen(&fd, Backlog::MAXCONN).map_err(io::Error::from)?;
    Ok((fd, sock_guard))
}

#[cfg(target_os = "linux")]
fn bind_abstract_x11_socket(display: u32) -> io::Result<OwnedFd> {
    let fd = socket::socket(
        AddressFamily::Unix,
        SockType::Stream,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
        None,
    )
    .map_err(io::Error::from)?;
    let addr = UnixAddr::new_abstract(format!("/tmp/.X11-unix/X{display}").as_bytes())
        .map_err(io::Error::from)?;
    socket::bind(fd.as_raw_fd(), &addr).map_err(io::Error::from)?;
    socket::listen(&fd, Backlog::MAXCONN).map_err(io::Error::from)?;
    Ok(fd)
}

/// Owns `/tmp/.X<N>-lock` and the pre-bound X11 listening socket descriptor(s)
/// for display `:<N>`, cleaning both up on [`Drop`].
#[derive(Debug)]
pub struct PreboundX11Display {
    display_number: u32,
    lock_path: PathBuf,
    socket_path: PathBuf,
    listen_fds: Vec<OwnedFd>,
}

impl PreboundX11Display {
    fn try_bind_single(
        display: u32,
        lock_dir: &Path,
        socket_dir: &Path,
        bind_abstract: bool,
        probe_abstract_conflict: bool,
    ) -> io::Result<Self> {
        let lock_guard = acquire_x11_lock(lock_dir, display)?;
        if probe_abstract_conflict && !bind_abstract && abstract_x11_socket_is_occupied(display)? {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                format!("Abstract X11 socket for display :{display} is already bound."),
            ));
        }
        ensure_x11_socket_dir(socket_dir)?;
        let socket_path = socket_dir.join(format!("X{display}"));
        let (fs_fd, sock_guard) = bind_filesystem_x11_socket(&socket_path)?;
        let mut listen_fds = vec![fs_fd];
        #[cfg(target_os = "linux")]
        if bind_abstract {
            listen_fds.push(bind_abstract_x11_socket(display)?);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = bind_abstract;

        Ok(Self {
            display_number: display,
            lock_path: lock_guard.defuse(),
            socket_path: sock_guard.defuse(),
            listen_fds,
        })
    }

    /// Pre-binds either the explicit `display` or the first free dynamic X11
    /// display (`100..=1024`, then `33..100`) under `/tmp` and `/tmp/.X11-unix`.
    ///
    /// Only binds the mode-`0600` filesystem socket (never an abstract socket,
    /// which ignores POSIX permissions), while probing abstract collisions so
    /// another local user squatting `\0/tmp/.X11-unix/X<N>` is skipped cleanly.
    pub fn bind(display: Option<u32>) -> io::Result<Self> {
        Self::bind_in_dirs(
            display,
            Path::new(DEFAULT_X11_LOCK_DIR),
            Path::new(DEFAULT_X11_SOCKET_DIR),
            false,
            true,
        )
    }

    /// Pre-binds an X11 display inside custom `lock_dir` and `socket_dir`
    /// directories (primarily for isolated tests).
    pub fn bind_in_dirs(
        display: Option<u32>,
        lock_dir: &Path,
        socket_dir: &Path,
        bind_abstract: bool,
        probe_abstract_conflict: bool,
    ) -> io::Result<Self> {
        if let Some(explicit) = display {
            return Self::try_bind_single(
                explicit,
                lock_dir,
                socket_dir,
                bind_abstract,
                probe_abstract_conflict,
            );
        }

        let mut last_err = io::Error::new(
            io::ErrorKind::AddrInUse,
            "No free X11 display slot was available.",
        );
        for candidate in (DYNAMIC_DISPLAY_START..=DYNAMIC_DISPLAY_MAX)
            .chain(DYNAMIC_DISPLAY_FALLBACK_START..DYNAMIC_DISPLAY_START)
        {
            match Self::try_bind_single(
                candidate,
                lock_dir,
                socket_dir,
                bind_abstract,
                probe_abstract_conflict,
            ) {
                Ok(bound) => return Ok(bound),
                Err(err) if err.kind() == io::ErrorKind::AddrInUse => {
                    last_err = err;
                },
                Err(err) => return Err(err),
            }
        }
        Err(last_err)
    }

    pub const fn display_number(&self) -> u32 {
        self.display_number
    }

    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn listen_fds(&self) -> &[OwnedFd] {
        &self.listen_fds
    }

    pub fn listen_raw_fds(&self) -> Vec<i32> {
        self.listen_fds.iter().map(AsRawFd::as_raw_fd).collect()
    }
}

impl Drop for PreboundX11Display {
    fn drop(&mut self) {
        self.listen_fds.clear();
        if let Err(err) = fs::remove_file(&self.socket_path)
            && err.kind() != io::ErrorKind::NotFound
        {
            warn!(
                path = %self.socket_path.display(),
                "Failed to remove pre-bound X11 socket: {err}",
            );
        }
        if let Err(err) = fs::remove_file(&self.lock_path)
            && err.kind() != io::ErrorKind::NotFound
        {
            warn!(
                path = %self.lock_path.display(),
                "Failed to remove X11 lockfile: {err}",
            );
        }
    }
}

/// Resolves the XWayland helper executable path, preferring an explicit path,
/// then a sibling executable next to `current_exe`, then bare `PATH` lookup.
pub fn resolve_xwayland_program(
    explicit_path: Option<&str>,
    default_binary: &str,
    current_exe: Option<&Path>,
) -> PathBuf {
    if let Some(path) = explicit_path {
        return PathBuf::from(path);
    }
    if let Some(sibling) = current_exe
        .and_then(Path::parent)
        .map(|dir| dir.join(default_binary))
        && sibling.is_file()
    {
        return sibling;
    }
    PathBuf::from(default_binary)
}

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && (meta.permissions().mode() & 0o111) != 0)
}

/// Checks whether `program` resolves to an existing executable file (either at
/// a direct path containing a separator or along `PATH`).
pub fn resolve_executable_path(program: &Path) -> Option<PathBuf> {
    if program.components().count() > 1 {
        return is_executable_file(program).then(|| program.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(program);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Parameters required to build and spawn an XWayland helper child on demand.
#[derive(Debug, Clone)]
pub struct XwaylandLaunchSpec {
    pub backend: XwaylandBackend,
    pub program: PathBuf,
    pub runtime_dir: PathBuf,
    pub wayland_display: String,
    pub wayland_debug: bool,
    pub extra_args: Vec<String>,
}

/// Builds the helper `Command` for `spec`, wiring `display_number`, pre-bound
/// `listen_fds`, and optional `xauthority` path.
pub fn build_xwayland_command(
    spec: &XwaylandLaunchSpec,
    display_number: u32,
    listen_fds: &[i32],
    xauthority: Option<&Path>,
) -> Command {
    let mut cmd = Command::new(&spec.program);
    cmd.env("XDG_RUNTIME_DIR", &spec.runtime_dir)
        .env("WAYLAND_DISPLAY", &spec.wayland_display)
        .env("WAYLAND_DEBUG", if spec.wayland_debug { "1" } else { "0" });
    match spec.backend {
        XwaylandBackend::Disabled => unreachable!("XwaylandLaunchSpec requires an enabled backend"),
        XwaylandBackend::XwaylandXdgShell => {
            cmd.args(["--display", &display_number.to_string()]);
            for &fd in listen_fds {
                cmd.args(["--listenfd", &fd.to_string()]);
            }
            if let Some(auth_path) = xauthority {
                cmd.arg("--xauthority").arg(auth_path);
                cmd.env("XAUTHORITY", auth_path);
            }
        },
        XwaylandBackend::XwaylandSatellite => {
            cmd.arg(format!(":{display_number}"));
            for &fd in listen_fds {
                cmd.args(["-listenfd", &fd.to_string()]);
            }
        },
    }
    cmd.args(&spec.extra_args);
    systemd::scrub_child_command_env(&mut cmd);
    cmd
}

/// RAII guard that temporarily clears `FD_CLOEXEC` only on the given listen
/// descriptors across `Command::spawn` and unconditionally restores
/// `FD_CLOEXEC` on drop.
struct InheritableFdGuard<'a> {
    _lock: MutexGuard<'static, ()>,
    fds: &'a [OwnedFd],
    cleared: usize,
}

impl<'a> InheritableFdGuard<'a> {
    fn new(fds: &'a [OwnedFd]) -> io::Result<Self> {
        let lock = SPAWN_FD_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let mut guard = Self {
            _lock: lock,
            fds,
            cleared: 0,
        };
        for fd in fds {
            fcntl(fd, FcntlArg::F_SETFD(FdFlag::empty())).map_err(io::Error::from)?;
            guard.cleared += 1;
        }
        Ok(guard)
    }
}

impl Drop for InheritableFdGuard<'_> {
    fn drop(&mut self) {
        for fd in &self.fds[..self.cleared] {
            if let Err(err) = fcntl(fd, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)) {
                warn!(fd = fd.as_raw_fd(), "Failed to restore FD_CLOEXEC: {err}");
            }
        }
    }
}

struct LazyXwaylandInner<Data: 'static> {
    spec: XwaylandLaunchSpec,
    display: PreboundX11Display,
    xauthority: Option<WprsdXauthorityFile>,
    loop_handle: LoopHandle<'static, Data>,
    listen_tokens: Vec<RegistrationToken>,
    listen_armed: bool,
    rearm_timer_token: Option<RegistrationToken>,
    active_child: Option<(ChildExitMonitor<'static, Data>, Instant)>,
    spawn_count: u64,
    shutting_down: bool,
}

impl<Data: 'static> LazyXwaylandInner<Data> {
    fn disable_listeners(&mut self, skip_idx: Option<usize>) {
        if !self.listen_armed {
            return;
        }
        for (idx, token) in self.listen_tokens.iter().enumerate() {
            if skip_idx == Some(idx) {
                continue;
            }
            let _ = self.loop_handle.disable(token);
        }
        self.listen_armed = false;
    }

    fn arm_listeners(&mut self) {
        if self.shutting_down || self.listen_armed || self.active_child.is_some() {
            return;
        }
        for token in &self.listen_tokens {
            if let Err(err) = self.loop_handle.enable(token) {
                warn!(
                    display = self.display.display_number(),
                    "Failed to re-arm pre-bound X11 listener: {err}",
                );
                return;
            }
        }
        self.listen_armed = true;
    }

    fn schedule_rearm(this: &Rc<RefCell<Self>>, delay: Duration) {
        let mut inner = this.borrow_mut();
        if inner.shutting_down || inner.active_child.is_some() {
            return;
        }
        if let Some(old_token) = inner.rearm_timer_token.take() {
            inner.loop_handle.remove(old_token);
        }
        let weak = Rc::downgrade(this);
        match inner
            .loop_handle
            .insert_source(Timer::from_duration(delay), move |_, _, _| {
                if let Some(strong) = weak.upgrade() {
                    let mut inner = strong.borrow_mut();
                    inner.rearm_timer_token = None;
                    inner.arm_listeners();
                }
                TimeoutAction::Drop
            }) {
            Ok(token) => inner.rearm_timer_token = Some(token),
            Err(err) => {
                warn!(
                    display = inner.display.display_number(),
                    "Failed to schedule XWayland listener re-arm timer: {err}",
                );
                inner.arm_listeners();
            },
        }
    }

    fn spawn_on_demand(this: &Rc<RefCell<Self>>, triggered_idx: usize) {
        let spawn_result = {
            let mut inner = this.borrow_mut();
            if inner.shutting_down || inner.active_child.is_some() {
                inner.disable_listeners(Some(triggered_idx));
                return;
            }
            inner.disable_listeners(Some(triggered_idx));
            if let Some(old_token) = inner.rearm_timer_token.take() {
                inner.loop_handle.remove(old_token);
            }

            let display_number = inner.display.display_number();
            let raw_fds = inner.display.listen_raw_fds();
            let xauth_path = inner.xauthority.as_ref().map(WprsdXauthorityFile::path);
            let cmd = build_xwayland_command(&inner.spec, display_number, &raw_fds, xauth_path);
            let backend = inner.spec.backend;
            info!(
                display = %format!(":{display_number}"),
                backend = %backend,
                listen_fds = ?raw_fds,
                "Activating XWayland backend on demand after X11 client connection.",
            );

            let child_res = InheritableFdGuard::new(inner.display.listen_fds())
                .and_then(|_guard| SupervisedChild::spawn(cmd));
            (child_res, backend, display_number)
        };

        let (child_res, backend, display_number) = spawn_result;
        let child = match child_res {
            Ok(child) => child,
            Err(err) => {
                error!(
                    display = %format!(":{display_number}"),
                    backend = %backend,
                    "Failed spawning on-demand XWayland backend: {err}",
                );
                Self::schedule_rearm(this, SPAWN_FAILURE_REARM_BACKOFF);
                return;
            },
        };

        let pid = child.id();
        let spawned_at = Instant::now();
        let weak = Rc::downgrade(this);
        let loop_handle = this.borrow().loop_handle.clone();
        match ChildExitMonitor::register(child, &loop_handle, move |status, _data| {
            let Some(strong) = weak.upgrade() else {
                return;
            };
            let (shutting_down, lifetime) = {
                let mut inner = strong.borrow_mut();
                let lifetime = inner
                    .active_child
                    .take()
                    .map(|(_, started)| started.elapsed())
                    .unwrap_or_default();
                (inner.shutting_down, lifetime)
            };
            if shutting_down {
                return;
            }
            if lifetime < FAST_CRASH_THRESHOLD {
                warn!(
                    pid,
                    display = %format!(":{display_number}"),
                    backend = %backend,
                    lifetime_ms = lifetime.as_millis(),
                    "XWayland backend exited quickly ({status}) right after startup; re-arming lazy activation after backoff.",
                );
                Self::schedule_rearm(&strong, FAST_CRASH_REARM_BACKOFF);
            } else if status.success() {
                info!(
                    pid,
                    display = %format!(":{display_number}"),
                    backend = %backend,
                    "XWayland backend exited cleanly ({status}); retaining display and re-arming lazy activation.",
                );
                strong.borrow_mut().arm_listeners();
            } else {
                error!(
                    pid,
                    display = %format!(":{display_number}"),
                    backend = %backend,
                    "XWayland backend exited abnormally ({status}); retaining display and re-arming lazy activation for respawn.",
                );
                strong.borrow_mut().arm_listeners();
            }
        }) {
            Ok(monitor) => {
                let mut inner = this.borrow_mut();
                if inner.shutting_down {
                    drop(inner);
                    let _ = monitor.shutdown(Duration::from_secs(2));
                    return;
                }
                inner.spawn_count += 1;
                inner.active_child = Some((monitor, spawned_at));
            },
            Err(err) => {
                error!(
                    pid,
                    display = %format!(":{display_number}"),
                    backend = %backend,
                    "Failed registering exit monitor for on-demand XWayland backend: {err}",
                );
                Self::schedule_rearm(this, SPAWN_FAILURE_REARM_BACKOFF);
            },
        }
    }

    fn detach_sources(&mut self) {
        self.shutting_down = true;
        self.listen_armed = false;
        if let Some(token) = self.rearm_timer_token.take() {
            self.loop_handle.remove(token);
        }
        for token in self.listen_tokens.drain(..) {
            self.loop_handle.remove(token);
        }
    }
}

/// Supervises a pre-bound X11 display for lazy on-demand XWayland activation
/// and transparent crash respawn.
#[must_use = "dropping `LazyXwaylandSupervisor` stops any running XWayland child and unlinks the X11 socket"]
pub struct LazyXwaylandSupervisor<Data: 'static> {
    inner: Rc<RefCell<LazyXwaylandInner<Data>>>,
}

impl<Data: 'static> LazyXwaylandSupervisor<Data> {
    /// Registers readiness listeners on `display`'s pre-bound X11 socket(s) in
    /// `loop_handle` without spawning the XWayland helper until the first X11
    /// client connects.
    pub fn start(
        spec: XwaylandLaunchSpec,
        display: PreboundX11Display,
        xauthority: Option<WprsdXauthorityFile>,
        loop_handle: LoopHandle<'static, Data>,
    ) -> Result<Self> {
        let poll_fds: Vec<OwnedFd> = display
            .listen_fds()
            .iter()
            .map(OwnedFd::try_clone)
            .collect::<io::Result<Vec<_>>>()
            .location(loc!())?;

        let inner = Rc::new(RefCell::new(LazyXwaylandInner {
            spec,
            display,
            xauthority,
            loop_handle: loop_handle.clone(),
            listen_tokens: Vec::with_capacity(poll_fds.len()),
            listen_armed: true,
            rearm_timer_token: None,
            active_child: None,
            spawn_count: 0,
            shutting_down: false,
        }));

        for (idx, poll_fd) in poll_fds.into_iter().enumerate() {
            let weak = Rc::downgrade(&inner);
            let token = match loop_handle.insert_source(
                Generic::new(poll_fd, Interest::READ, Mode::Level),
                move |_, _, _data| {
                    if let Some(strong) = weak.upgrade() {
                        LazyXwaylandInner::spawn_on_demand(&strong, idx);
                    }
                    Ok(PostAction::Disable)
                },
            ) {
                Ok(token) => token,
                Err(err) => {
                    inner.borrow_mut().detach_sources();
                    return Err(anyhow!("{err}")).location(loc!());
                },
            };
            inner.borrow_mut().listen_tokens.push(token);
        }

        Ok(Self { inner })
    }

    pub fn display_number(&self) -> u32 {
        self.inner.borrow().display.display_number()
    }

    pub fn xauthority_path(&self) -> Option<PathBuf> {
        self.inner
            .borrow()
            .xauthority
            .as_ref()
            .map(|auth| auth.path().to_path_buf())
    }

    pub fn socket_path(&self) -> PathBuf {
        self.inner.borrow().display.socket_path().to_path_buf()
    }

    pub fn lock_path(&self) -> PathBuf {
        self.inner.borrow().display.lock_path().to_path_buf()
    }

    pub fn is_child_running(&self) -> bool {
        self.inner.borrow().active_child.is_some()
    }

    pub fn spawn_count(&self) -> u64 {
        self.inner.borrow().spawn_count
    }

    /// Gracefully stops any active XWayland child process, then releases the
    /// pre-bound X11 socket, lockfile, and `.Xauthority` file.
    pub fn shutdown(self, grace_period: Duration) -> io::Result<Option<ExitStatus>> {
        let active_child = {
            let mut inner = self.inner.borrow_mut();
            inner.detach_sources();
            inner.active_child.take().map(|(monitor, _)| monitor)
        };
        let status = match active_child {
            Some(monitor) => Some(monitor.shutdown(grace_period)?),
            None => None,
        };
        drop(self);
        Ok(status)
    }
}

impl<Data: 'static> Drop for LazyXwaylandSupervisor<Data> {
    fn drop(&mut self) {
        let active_child = {
            let mut inner = self.inner.borrow_mut();
            inner.detach_sources();
            inner.active_child.take().map(|(monitor, _)| monitor)
        };
        drop(active_child);
    }
}

#[cfg(test)]
#[path = "xwayland_listen_tests.rs"]
mod tests;

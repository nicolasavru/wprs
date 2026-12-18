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

//! XDG state directory resolution, atomic private file writes, and persistent
//! 128-bit host identity helpers shared by `wprsd` and `wprsc`.

use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::fs::DirBuilder;
use std::fs::OpenOptions;
use std::io;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use calloop::LoopHandle;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use nix::errno::Errno;
use nix::fcntl;
use nix::fcntl::OFlag;
use nix::sys::stat;
use nix::sys::stat::Mode;
use nix::unistd::Uid;

use crate::prelude::*;

#[cfg(test)]
#[path = "state_dir_tests.rs"]
mod tests;

const HOST_ID_FILE_NAME: &str = "host-id";

/// Maximum UTF-8 byte length accepted for Wayland session IDs and toplevel
/// names (safely below Wayland's 4 KiB wire message cap).
pub const MAX_SESSION_STRING_LEN: usize = 3840;

/// Namespace prefix for `wprsd`-terminated app session keys inside `wprsc`'s
/// host `xdg_session_v1`.
pub const APP_SESSION_KEY_PREFIX: &str = "app:";

/// Returns whether `value` is a valid non-empty Wayland UTF-8 session
/// identifier or toplevel name without interior NUL bytes.
pub fn is_valid_session_string(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_SESSION_STRING_LEN && !value.contains('\0')
}

/// Returns whether `session_id` is a canonical 32-character lowercase
/// hexadecimal non-zero app session ID minted by `wprsd`.
pub fn is_valid_app_session_id(session_id: &str) -> bool {
    session_id.len() == 32
        && session_id
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && parse_id_128_hex(session_id).is_some_and(|id| id != [0u8; 16])
}

/// Formats an unambiguous host session key `"app:<session_id>:<name>"` for an
/// app-managed toplevel.
///
/// Unambiguous even when `name` contains `:` because `session_id` is always 32
/// lowercase hexadecimal characters with no `:`.
pub fn format_app_session_key(session_id: &str, name: &str) -> String {
    format!("{APP_SESSION_KEY_PREFIX}{session_id}:{name}")
}

/// Returns whether `key` belongs to `wprsd`'s `"app:"` toplevel key namespace.
pub fn is_app_session_key(key: &str) -> bool {
    key.starts_with(APP_SESSION_KEY_PREFIX)
}

/// Returns whether `name` is non-empty, contains no NUL bytes, and produces an
/// `"app:<session_id>:<name>"` key within [`MAX_SESSION_STRING_LEN`].
pub fn is_valid_app_toplevel_name(session_id: &str, name: &str) -> bool {
    let prefix_len = APP_SESSION_KEY_PREFIX
        .len()
        .saturating_add(session_id.len())
        .saturating_add(1);
    !name.is_empty()
        && !name.contains('\0')
        && prefix_len.saturating_add(name.len()) <= MAX_SESSION_STRING_LEN
}

/// Returns the current Unix epoch timestamp in seconds (`0` if system clock
/// predates `UNIX_EPOCH`).
pub(crate) fn unix_epoch_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Resolves the `wprs` XDG state directory from explicit `XDG_STATE_HOME` and
/// home-directory inputs.
///
/// Follows the XDG Base Directory Specification: relative `XDG_STATE_HOME`
/// values are ignored in favor of `$HOME/.local/state/wprs`.
pub fn resolve_wprs_state_dir(
    xdg_state_home: Option<&OsStr>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(xdg_state_home) = xdg_state_home
        && !xdg_state_home.is_empty()
    {
        let base = Path::new(xdg_state_home);
        if base.is_absolute() {
            return Some(base.join("wprs"));
        }
    }
    home_dir
        .filter(|home| !home.as_os_str().is_empty())
        .map(|home| home.join(".local").join("state").join("wprs"))
}

/// Resolves the default `wprs` XDG state directory (`$XDG_STATE_HOME/wprs`,
/// falling back to `$HOME/.local/state/wprs`).
pub fn default_wprs_state_dir() -> Option<PathBuf> {
    resolve_wprs_state_dir(
        env::var_os("XDG_STATE_HOME").as_deref(),
        home::home_dir().as_deref(),
    )
}

/// Resolves the per-user runtime directory from explicit `XDG_RUNTIME_DIR`,
/// `temp_dir`, and `uid` inputs.
///
/// Uses `xdg_runtime_dir` when set, non-empty, and absolute; otherwise falls
/// back to `<temp_dir>/wprs-<uid>` (never a shared or username-keyed directory).
pub fn resolve_runtime_dir(xdg_runtime_dir: Option<&OsStr>, temp_dir: &Path, uid: u32) -> PathBuf {
    if let Some(dir) = xdg_runtime_dir
        && !dir.is_empty()
    {
        let path = Path::new(dir);
        if path.is_absolute() {
            return path.to_path_buf();
        }
    }
    temp_dir.join(format!("wprs-{uid}"))
}

/// Resolves the default runtime directory (`$XDG_RUNTIME_DIR` when absolute and
/// non-empty, falling back to `$TMPDIR/wprs-<euid>`).
pub fn default_runtime_dir() -> PathBuf {
    resolve_runtime_dir(
        env::var_os("XDG_RUNTIME_DIR").as_deref(),
        &env::temp_dir(),
        Uid::effective().as_raw(),
    )
}

/// Ensures `path` exists as a real (non-symlink) directory owned by the
/// effective UID with mode `0o700`.
///
/// Opens the final component with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` and
/// validates ownership and permissions via `fstat`/`fchmod` on the opened
/// descriptor so symlink swaps cannot redirect permission changes or socket
/// placement.
pub fn ensure_private_dir_0700(path: &Path) -> io::Result<()> {
    match DirBuilder::new().mode(0o700).create(path) {
        Ok(()) => {},
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {},
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let Some(parent) = path.parent() else {
                return Err(err);
            };
            DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)?;
            match DirBuilder::new().mode(0o700).create(path) {
                Ok(()) => {},
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {},
                Err(err) => return Err(err),
            }
        },
        Err(err) => return Err(err),
    }

    let dir_fd = fcntl::open(
        path,
        OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .map_err(|errno| match errno {
        Errno::ELOOP => io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("Refusing symlink runtime directory {}.", path.display()),
        ),
        Errno::ENOTDIR => io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("Refusing non-directory runtime path {}.", path.display()),
        ),
        other => io::Error::from_raw_os_error(other as i32),
    })?;

    let st = stat::fstat(&dir_fd).map_err(|errno| io::Error::from_raw_os_error(errno as i32))?;
    let euid = Uid::effective().as_raw();
    if st.st_uid != euid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "Refusing runtime directory {}: owned by uid {}, expected uid {euid}.",
                path.display(),
                st.st_uid,
            ),
        ));
    }

    let mode_bits = st.st_mode & 0o7777;
    if mode_bits != 0o700 {
        stat::fchmod(&dir_fd, Mode::S_IRWXU)
            .map_err(|errno| io::Error::from_raw_os_error(errno as i32))?;
    }
    Ok(())
}

/// Resolves [`default_runtime_dir`] and ensures it exists as a private `0o700`
/// non-symlink directory owned by the effective UID.
pub fn ensure_runtime_dir() -> io::Result<PathBuf> {
    let dir = default_runtime_dir();
    ensure_private_dir_0700(&dir)?;
    Ok(dir)
}

/// Ensures the parent directory of `socket_path` exists, enforcing
/// [`ensure_private_dir_0700`] whenever it matches `runtime_dir` and creating
/// any missing custom directories with mode `0o700`.
pub fn ensure_socket_parent_dir(socket_path: &Path, runtime_dir: &Path) -> io::Result<()> {
    let parent = socket_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Socket path {} has no parent directory.",
                    socket_path.display()
                ),
            )
        })?;
    if parent == runtime_dir {
        ensure_private_dir_0700(parent)
    } else {
        DirBuilder::new().recursive(true).mode(0o700).create(parent)
    }
}

/// Formats a 128-bit identifier as 32 lowercase hexadecimal characters.
pub fn format_id_128_hex(id: [u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for byte in id {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Parses a 32-character hexadecimal 128-bit identifier (ignoring surrounding
/// ASCII whitespace).
pub fn parse_id_128_hex(raw: &str) -> Option<[u8; 16]> {
    let bytes = raw.trim().as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    let (pairs, _) = bytes.as_chunks::<2>();
    for (dst, &[hi_b, lo_b]) in out.iter_mut().zip(pairs) {
        let hi = hex_nibble(hi_b)?;
        let lo = hex_nibble(lo_b)?;
        *dst = (hi << 4) | lo;
    }
    Some(out)
}

/// Mints a cryptographically random non-zero 128-bit identifier distinct from
/// `avoid` using the OS CSPRNG.
pub(crate) fn mint_random_id_128(avoid: [u8; 16]) -> [u8; 16] {
    loop {
        let mut id = [0u8; 16];
        getrandom::fill(&mut id).expect("OS CSPRNG getrandom failed.");
        if id != [0u8; 16] && id != avoid {
            return id;
        }
    }
}

/// Atomically writes `contents` to `path` via a sibling `0o600` temp file and
/// `rename`, ensuring the parent directory exists with mode `0o700`.
pub fn write_private_file_atomic(path: &Path, contents: &[u8]) -> io::Result<()> {
    static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Target file path has no parent directory.",
        )
    })?;
    let file_name = path
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Target file path has no valid UTF-8 file name.",
            )
        })?;

    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(parent)?;
    fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;

    let pid = process::id();
    let (mut file, tmp_path) = loop {
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
        {
            Ok(file) => break (file, tmp_path),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };

    let write_res = (|| -> io::Result<()> {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(contents)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Loads the persistent 128-bit `wprsd` host identity from `<state_dir>/host-id`
/// or atomically creates one if absent or invalid.
///
/// When `state_dir` is `None` or the path cannot be read or written, logs a
/// warning (on I/O error) and returns a freshly minted ephemeral non-zero ID
/// rather than failing startup.
pub fn load_or_create_host_id(state_dir: Option<&Path>) -> [u8; 16] {
    let Some(state_dir) = state_dir else {
        return mint_random_id_128([0u8; 16]);
    };
    let path = state_dir.join(HOST_ID_FILE_NAME);
    match fs::read_to_string(&path) {
        Ok(raw) => {
            if let Some(id) = parse_id_128_hex(&raw).filter(|id| *id != [0u8; 16]) {
                return id;
            }
            warn!(
                path = %path.display(),
                "Ignoring invalid host-id file; regenerating persistent host ID.",
            );
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => {},
        Err(err) => {
            warn!(
                path = %path.display(),
                "Failed to read host-id file: {err}; using ephemeral host ID.",
            );
            return mint_random_id_128([0u8; 16]);
        },
    }

    let id = mint_random_id_128([0u8; 16]);
    let hex = format_id_128_hex(id);
    if let Err(err) = write_private_file_atomic(&path, hex.as_bytes()) {
        warn!(
            path = %path.display(),
            "Failed to persist host-id file: {err}; using ephemeral host ID.",
        );
    }
    id
}

/// Default debounce window for coalescing state-file persistence bursts off
/// `calloop` event loops.
pub const STATE_WRITE_DEBOUNCE: Duration = Duration::from_millis(250);

type StateWriteFn<T> = Arc<dyn Fn(T) -> io::Result<()> + Send + Sync>;

struct SlotState<T> {
    pending: Option<T>,
    in_flight: bool,
    closed: bool,
}

struct InFlightGuard<'a, T> {
    shared: &'a (Mutex<SlotState<T>>, Condvar),
}

impl<T> Drop for InFlightGuard<'_, T> {
    fn drop(&mut self) {
        let (lock, cv) = self.shared;
        let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        guard.in_flight = false;
        cv.notify_all();
    }
}

struct AsyncSlotWorker<T: Send + 'static> {
    thread_name: &'static str,
    merge_fn: fn(&mut T, T),
    write_fn: StateWriteFn<T>,
    shared: Arc<(Mutex<SlotState<T>>, Condvar)>,
    join_handle: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> AsyncSlotWorker<T> {
    fn new(thread_name: &'static str, merge_fn: fn(&mut T, T), write_fn: StateWriteFn<T>) -> Self {
        Self {
            thread_name,
            merge_fn,
            write_fn,
            shared: Arc::new((
                Mutex::new(SlotState {
                    pending: None,
                    in_flight: false,
                    closed: false,
                }),
                Condvar::new(),
            )),
            join_handle: None,
        }
    }

    fn is_spawned(&self) -> bool {
        self.join_handle.is_some()
    }

    fn ensure_spawned(&mut self) -> bool {
        if self.join_handle.is_some() {
            return true;
        }
        let shared = Arc::clone(&self.shared);
        let write_fn = Arc::clone(&self.write_fn);
        let thread_name = self.thread_name;
        match thread::Builder::new()
            .name(thread_name.to_owned())
            .spawn(move || {
                let (lock, cv) = &*shared;
                loop {
                    let job = {
                        let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
                        while guard.pending.is_none() && !guard.closed {
                            guard = cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                        }
                        if let Some(job) = guard.pending.take() {
                            guard.in_flight = true;
                            job
                        } else {
                            break;
                        }
                    };
                    let _in_flight = InFlightGuard { shared: &shared };
                    if let Err(err) = (write_fn)(job) {
                        warn!(worker = thread_name, "Failed to persist state file: {err}.",);
                    }
                }
            }) {
            Ok(handle) => {
                self.join_handle = Some(handle);
                true
            },
            Err(err) => {
                warn!(
                    worker = thread_name,
                    "Failed to spawn state writer thread: {err}; falling back to synchronous write.",
                );
                false
            },
        }
    }

    fn submit(&mut self, job: T) {
        if !self.ensure_spawned() {
            if let Err(err) = (self.write_fn)(job) {
                warn!(
                    worker = self.thread_name,
                    "Failed to persist state file: {err}.",
                );
            }
            return;
        }
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        match &mut guard.pending {
            Some(existing) => (self.merge_fn)(existing, job),
            None => guard.pending = Some(job),
        }
        cv.notify_one();
    }

    fn flush_now(&self) {
        if self.join_handle.is_none() {
            return;
        }
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.pending.is_some() || guard.in_flight {
            guard = cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn shutdown_and_join(&mut self) {
        let Some(handle) = self.join_handle.take() else {
            return;
        };
        {
            let (lock, cv) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
            guard.closed = true;
            cv.notify_all();
        }
        let _ = handle.join();
    }
}

/// Coalesces bursts of state-file mutations behind a one-shot `calloop` timer
/// and executes atomic writes on a lazily spawned single-slot background thread.
///
/// Calling [`Self::flush_now`] or dropping the writer synchronously flushes any
/// staged or in-flight write so clean shutdown and tests remain durable.
pub struct DebouncedStateWriter<T: Send + 'static> {
    thread_name: &'static str,
    debounce: Duration,
    merge_fn: fn(&mut T, T),
    write_fn: StateWriteFn<T>,
    staged: Option<T>,
    timer_armed: bool,
    timer_gen: u64,
    worker: AsyncSlotWorker<T>,
}

impl<T: Send + 'static> fmt::Debug for DebouncedStateWriter<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DebouncedStateWriter")
            .field("thread_name", &self.thread_name)
            .field("debounce", &self.debounce)
            .field("timer_armed", &self.timer_armed)
            .field("has_staged", &self.staged.is_some())
            .field("worker_spawned", &self.worker.is_spawned())
            .finish()
    }
}

impl<T: Send + 'static> DebouncedStateWriter<T> {
    pub fn new(
        thread_name: &'static str,
        debounce: Duration,
        merge_fn: fn(&mut T, T),
        write_fn: impl Fn(T) -> io::Result<()> + Send + Sync + 'static,
    ) -> Self {
        let write_fn: StateWriteFn<T> = Arc::new(write_fn);
        let worker = AsyncSlotWorker::new(thread_name, merge_fn, Arc::clone(&write_fn));
        Self {
            thread_name,
            debounce,
            merge_fn,
            write_fn,
            staged: None,
            timer_armed: false,
            timer_gen: 0,
            worker,
        }
    }

    pub fn new_snapshot(
        thread_name: &'static str,
        write_fn: impl Fn(T) -> io::Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self::new(
            thread_name,
            STATE_WRITE_DEBOUNCE,
            |dst, src| *dst = src,
            write_fn,
        )
    }

    /// Merges `payload` into the staged slot and arms a single `calloop`
    /// debounce timer when one is not already active.
    pub fn schedule<S: 'static>(
        &mut self,
        lh: &LoopHandle<'static, S>,
        payload: T,
        on_timer: fn(&mut S, u64),
    ) {
        match &mut self.staged {
            Some(existing) => (self.merge_fn)(existing, payload),
            None => self.staged = Some(payload),
        }
        if self.timer_armed {
            return;
        }
        self.timer_gen = self.timer_gen.wrapping_add(1);
        let expected_gen = self.timer_gen;
        self.timer_armed = true;
        if let Err(err) =
            lh.insert_source(Timer::from_duration(self.debounce), move |_, _, state| {
                on_timer(state, expected_gen);
                TimeoutAction::Drop
            })
        {
            warn!(
                worker = self.thread_name,
                "Failed to arm state writer debounce timer: {err}; submitting immediately.",
            );
            self.timer_armed = false;
            if let Some(job) = self.staged.take() {
                self.worker.submit(job);
            }
        }
    }

    /// Dispatches the coalesced staged payload to the background worker thread
    /// when `timer_gen` matches the active timer generation.
    pub fn on_debounce_timer(&mut self, timer_gen: u64) {
        if !self.timer_armed || self.timer_gen != timer_gen {
            return;
        }
        self.timer_armed = false;
        if let Some(job) = self.staged.take() {
            self.worker.submit(job);
        }
    }

    /// Synchronously flushes any staged and in-flight writes to durable storage.
    pub fn flush_now(&mut self) {
        self.timer_gen = self.timer_gen.wrapping_add(1);
        self.timer_armed = false;
        if let Some(job) = self.staged.take() {
            if self.worker.is_spawned() {
                self.worker.submit(job);
                self.worker.flush_now();
            } else if let Err(err) = (self.write_fn)(job) {
                warn!(
                    worker = self.thread_name,
                    "Failed to persist state file: {err}.",
                );
            }
        } else {
            self.worker.flush_now();
        }
    }

    /// Merges `payload` into the staged slot and immediately flushes durably.
    pub fn flush_payload_now(&mut self, payload: T) {
        match &mut self.staged {
            Some(existing) => (self.merge_fn)(existing, payload),
            None => self.staged = Some(payload),
        }
        self.flush_now();
    }

    #[cfg(test)]
    pub(crate) fn submit_direct(&mut self, payload: T) {
        self.worker.submit(payload);
    }
}

impl<T: Send + 'static> Drop for DebouncedStateWriter<T> {
    fn drop(&mut self) {
        self.flush_now();
        self.worker.shutdown_and_join();
    }
}

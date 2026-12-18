// Copyright 2024 Google LLC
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

use std::backtrace::Backtrace;
use std::backtrace::BacktraceStatus;
use std::collections::HashMap;
use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::fmt::Display;
use std::fs;
use std::fs::DirBuilder;
use std::fs::File;
use std::io;
use std::io::BufWriter;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::panic;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::sync::TryLockError;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::ScopedJoinHandle;

use nix::sys::resource;
use nix::sys::resource::Resource;
use nix::unistd::Uid;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use tracing::Level;
use tracing::Metadata;
use tracing::Subscriber;
use tracing_subscriber::Layer;
use tracing_subscriber::Registry;
use tracing_subscriber::field::RecordFields;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::FormatFields;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::fmt::format::DefaultFields;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::fmt::format::Format;
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::prelude::*;

use crate::prelude::*;
use crate::serialization::ClientId;

type SharedBufWriter<W> = Arc<Mutex<BufWriter<W>>>;

struct BufferedFileWriterGuard<'a, W: Write> {
    guard: MutexGuard<'a, BufWriter<W>>,
    flush_on_drop: bool,
}

impl<W: Write> Write for BufferedFileWriterGuard<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.guard.write(buf)
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.guard.write_all(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.guard.flush()
    }
}

impl<W: Write> Drop for BufferedFileWriterGuard<'_, W> {
    fn drop(&mut self) {
        if self.flush_on_drop {
            // Best-effort flush on WARN/ERROR write completion; `Drop` cannot
            // propagate I/O errors.
            let _ = self.guard.flush();
        }
    }
}

struct BufferedFileWriter<W: Write> {
    writer: SharedBufWriter<W>,
}

impl<'a, W: Write + 'a> MakeWriter<'a> for BufferedFileWriter<W> {
    type Writer = BufferedFileWriterGuard<'a, W>;

    fn make_writer(&'a self) -> Self::Writer {
        BufferedFileWriterGuard {
            guard: self.writer.lock().unwrap_or_else(PoisonError::into_inner),
            flush_on_drop: false,
        }
    }

    fn make_writer_for(&'a self, meta: &Metadata<'_>) -> Self::Writer {
        BufferedFileWriterGuard {
            guard: self.writer.lock().unwrap_or_else(PoisonError::into_inner),
            flush_on_drop: *meta.level() <= Level::WARN,
        }
    }
}

/// Distinct `FormatFields` wrapper for the non-ANSI file layer so its cached
/// span `FormattedFields<FileFormatFields>` extension does not collide with
/// ANSI-styled span fields cached by the `stderr` layer's `DefaultFields`.
#[derive(Default)]
struct FileFormatFields(DefaultFields);

impl<'writer> FormatFields<'writer> for FileFormatFields {
    fn format_fields<R: RecordFields>(&self, writer: Writer<'writer>, fields: R) -> fmt::Result {
        self.0.format_fields(writer, fields)
    }
}

fn try_flush_writer<W: Write>(writer: &Mutex<BufWriter<W>>) {
    let mut guard = match writer.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(err)) => err.into_inner(),
        Err(TryLockError::WouldBlock) => return,
    };
    // Best-effort flush at panic/shutdown boundaries where I/O errors cannot be
    // propagated.
    let _ = guard.flush();
}

fn flush_writer_on_drop<W: Write>(writer: &Mutex<BufWriter<W>>) {
    if thread::panicking() {
        try_flush_writer(writer);
    } else {
        let mut guard = writer.lock().unwrap_or_else(PoisonError::into_inner);
        // Best-effort flush on graceful shutdown; `Drop` cannot return I/O
        // errors.
        let _ = guard.flush();
    }
}

static ACTIVE_LOG_FILE: Mutex<Option<SharedBufWriter<File>>> = Mutex::new(None);

/// Performs a non-blocking best-effort flush of the active buffered `--log-file`.
///
/// Safe to call from panic hooks: uses `try_lock` on both the global handle and
/// the writer mutex so it cannot deadlock if a thread panicked while logging.
pub fn flush_log_file() {
    let writer = match ACTIVE_LOG_FILE.try_lock() {
        Ok(guard) => guard.clone(),
        Err(TryLockError::Poisoned(err)) => err.into_inner().clone(),
        Err(TryLockError::WouldBlock) => return,
    };
    if let Some(writer) = writer {
        try_flush_writer(&writer);
    }
}

/// Flushes the buffered `--log-file` writer when dropped on graceful shutdown
/// or normal exit.
#[must_use = "dropping `LogFlushGuard` immediately flushes only at startup instead of on exit"]
#[derive(Debug)]
pub struct LogFlushGuard {
    writer: Option<SharedBufWriter<File>>,
}

impl Drop for LogFlushGuard {
    fn drop(&mut self) {
        if let Some(writer) = &self.writer {
            flush_writer_on_drop(writer);
        }
    }
}

fn fmt_layer<W>(writer: W) -> tracing_subscriber::fmt::Layer<Registry, DefaultFields, Format, W>
where
    W: for<'writer> MakeWriter<'writer> + 'static,
{
    tracing_subscriber::fmt::layer()
        .with_writer(writer)
        // TODO(https://github.com/tokio-rs/tracing/pull/2655): uncomment
        // .with_binary_name(true, None)
        // .with_process_id(true)
        .with_thread_ids(true)
        .with_file(true)
        .with_line_number(true)
        .with_span_events(FmtSpan::NEW | FmtSpan::CLOSE)
}

const LOG_FILE_BUFFER_CAPACITY: usize = 64 * 1024;

fn build_tracing_subscriber<S, F>(
    stderr_writer: S,
    stderr_log_level: Level,
    file: Option<(F, Level)>,
) -> (
    impl Subscriber + Send + Sync + 'static,
    Option<SharedBufWriter<F>>,
)
where
    S: for<'writer> MakeWriter<'writer> + Send + Sync + 'static,
    F: Write + Send + 'static,
{
    let mut layers: Vec<Box<dyn Layer<Registry> + Send + Sync>> = Vec::new();

    layers.push(
        fmt_layer(stderr_writer)
            .with_filter(LevelFilter::from_level(stderr_log_level))
            .boxed(),
    );

    let shared_file = file.map(|(file, file_log_level)| {
        let shared = Arc::new(Mutex::new(BufWriter::with_capacity(
            LOG_FILE_BUFFER_CAPACITY,
            file,
        )));
        let buffered_writer = BufferedFileWriter {
            writer: Arc::clone(&shared),
        };
        layers.push(
            fmt_layer(buffered_writer)
                .fmt_fields(FileFormatFields::default())
                .with_ansi(false)
                .with_filter(LevelFilter::from_level(file_log_level))
                .boxed(),
        );
        shared
    });

    #[cfg(feature = "tracy")]
    {
        layers
            .push(tracing_tracy::TracyLayer::new(tracing_tracy::DefaultConfig::default()).boxed());
    }

    (tracing_subscriber::registry().with(layers), shared_file)
}

/// Initializes the global `tracing` subscriber with per-layer `LevelFilter`s
/// for `stderr` and an optional buffered `--log-file`, returning a guard that
/// flushes the log file on drop.
pub fn configure_tracing<P: AsRef<Path>>(
    stderr_log_level: Level,
    path: Option<P>,
    file_log_level: Level,
) -> Result<LogFlushGuard> {
    let file = match path {
        Some(path) => Some((File::create(path).location(loc!())?, file_log_level)),
        None => None,
    };
    let (subscriber, active_file) = build_tracing_subscriber(io::stderr, stderr_log_level, file);
    subscriber.init();
    *ACTIVE_LOG_FILE
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = active_file.clone();
    Ok(LogFlushGuard {
        writer: active_file,
    })
}

fn capture_panic_backtrace_for(rust_backtrace: Option<&OsStr>) -> Backtrace {
    if rust_backtrace == Some(OsStr::new("0")) {
        Backtrace::disabled()
    } else {
        Backtrace::force_capture()
    }
}

fn format_panic_message(
    thread_name: Option<&str>,
    panic_info: impl Display,
    backtrace: Option<impl Display>,
) -> String {
    let thread_name = thread_name.unwrap_or("<unnamed>");
    match backtrace {
        Some(trace) => format!(
            "panic!:\nthread '{thread_name}' {panic_info}\nstack backtrace:\n{}",
            trace.to_string().trim_end_matches('\n'),
        ),
        None => format!("panic!:\nthread '{thread_name}' {panic_info}"),
    }
}

/// Installs a panic hook that captures a backtrace by default (unless
/// `RUST_BACKTRACE=0`), writes the panic report once via `tracing::error!` when
/// a global subscriber is installed (or directly to `stderr` otherwise), flushes
/// any buffered log file, and exits the process with code 1.
pub fn exit_on_thread_panic() {
    panic::set_hook(Box::new(|panic_info| {
        let backtrace = capture_panic_backtrace_for(env::var_os("RUST_BACKTRACE").as_deref());
        let captured = (backtrace.status() == BacktraceStatus::Captured).then_some(&backtrace);
        let message = format_panic_message(thread::current().name(), panic_info, captured);
        if tracing::dispatcher::has_been_set() {
            error!("{message}");
            flush_log_file();
        } else {
            eprintln!("{message}");
        }
        process::exit(1);
    }));
}

pub fn join_unwrap<T>(handle: ScopedJoinHandle<T>) -> T {
    match handle.join() {
        Ok(t) => t,
        Err(e) => panic::resume_unwind(e),
    }
}

/// Wayland event category associated with a tracked server-to-host serial.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub enum SerialKind {
    PointerEnter,
    PointerLeave,
    PointerButtonPress,
    PointerButtonRelease,
    PointerGesture,
    KeyboardEnter,
    KeyboardLeave,
    KeyboardKey,
    TouchDown,
    TouchUp,
    DataDeviceEnter,
    TabletToolProximity,
    TabletToolDown,
    TabletToolButton,
    TabletPadEnter,
    TabletPadLeave,
    TabletPadModeSwitch,
    Configure,
}

impl SerialKind {
    /// Returns whether this serial kind may authorize an `xdg_activation_v1`
    /// token (input events and enters, excluding leave and DnD enter serials).
    pub const fn is_activation_input(self) -> bool {
        matches!(
            self,
            Self::PointerEnter
                | Self::PointerButtonPress
                | Self::PointerButtonRelease
                | Self::PointerGesture
                | Self::KeyboardEnter
                | Self::KeyboardKey
                | Self::TouchDown
                | Self::TouchUp
                | Self::TabletToolProximity
                | Self::TabletToolDown
                | Self::TabletToolButton
                | Self::TabletPadEnter
                | Self::TabletPadModeSwitch
        )
    }

    /// Returns whether this serial kind represents an implicit press/down grab
    /// suitable for interactive `xdg_toplevel.move`/`resize` or `start_drag`.
    pub const fn is_interactive_grab(self) -> bool {
        matches!(
            self,
            Self::PointerButtonPress
                | Self::TouchDown
                | Self::TabletToolDown
                | Self::TabletToolButton
        )
    }

    /// Returns whether this serial kind may authorize `xdg_popup.grab` or
    /// `xdg_toplevel.show_window_menu`.
    pub const fn is_popup_or_menu_grab(self) -> bool {
        matches!(
            self,
            Self::PointerButtonPress
                | Self::KeyboardKey
                | Self::TouchDown
                | Self::TabletToolDown
                | Self::TabletToolButton
        )
    }
}

/// Server-to-host serial mapping tagged with its owning client and event kind.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct SerialEntry {
    pub host_serial: u32,
    pub client: ClientId,
    pub kind: SerialKind,
}

#[derive(Debug)]
pub struct SerialMap {
    map: HashMap<u32, SerialEntry>,
    last_serial: u32,
}

impl SerialMap {
    const PRUNE_THRESHOLD: usize = 2000;
    const PRUNE_AGE: u32 = 1000;

    pub fn new() -> Self {
        Self {
            map: HashMap::with_capacity(Self::PRUNE_THRESHOLD),
            last_serial: 0,
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn prune(&mut self) {
        if self.map.len() > Self::PRUNE_THRESHOLD {
            self.map
                .retain(|&k, _| self.last_serial.wrapping_sub(k) < Self::PRUNE_AGE);
        }
    }

    fn insert_with_server_serial(
        &mut self,
        server_serial: u32,
        client: ClientId,
        kind: SerialKind,
        host_serial: u32,
    ) -> Serial {
        self.last_serial = server_serial;
        self.map.insert(
            self.last_serial,
            SerialEntry {
                host_serial,
                client,
                kind,
            },
        );
        self.prune();
        self.last_serial.into()
    }

    pub fn insert(&mut self, client: ClientId, kind: SerialKind, host_serial: u32) -> Serial {
        self.insert_with_server_serial(
            SERIAL_COUNTER.next_serial().into(),
            client,
            kind,
            host_serial,
        )
    }

    /// Records a mapping for a server serial already allocated by Smithay
    /// (such as `ToplevelSurface::send_configure` or
    /// `PopupSurface::send_configure`).
    pub fn insert_mapped(
        &mut self,
        server_serial: Serial,
        client: ClientId,
        kind: SerialKind,
        host_serial: u32,
    ) {
        let _ = self.insert_with_server_serial(server_serial.into(), client, kind, host_serial);
    }

    /// Returns the raw tracked entry for `server_serial` regardless of owner.
    pub fn get_entry(&self, server_serial: Serial) -> Option<SerialEntry> {
        self.map.get(&server_serial.into()).copied()
    }

    /// Returns the tracked entry for `server_serial` only when it was issued to
    /// `client`.
    pub fn get_for_client(&self, server_serial: Serial, client: ClientId) -> Option<SerialEntry> {
        self.get_entry(server_serial)
            .filter(|entry| entry.client == client)
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }
}

impl Default for SerialMap {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard that unlinks a bound Unix domain socket path on drop only if the
/// directory entry still refers to the exact `(dev, ino)` created when the
/// socket was bound.
///
/// Checking device and inode before unlinking ensures graceful shutdown never
/// deletes a newer instance's socket that replaced the same filesystem path.
#[must_use = "dropping `OwnedSocketPath` immediately unlinks the bound socket path"]
#[derive(Debug)]
pub struct OwnedSocketPath {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

impl OwnedSocketPath {
    /// Records the filesystem device and inode of an already-bound socket at
    /// `path` (via `lstat`, without following symlinks) so it can be safely
    /// unlinked on drop.
    pub fn for_bound_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let meta = fs::symlink_metadata(&path).location(loc!())?;
        Ok(Self {
            path,
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }

    /// Returns the guarded socket path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for OwnedSocketPath {
    fn drop(&mut self) {
        let meta = match fs::symlink_metadata(&self.path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return,
            Err(err) => {
                warn!(
                    path = %self.path.display(),
                    "Failed to stat owned socket path before cleanup: {err}",
                );
                return;
            },
        };
        if (meta.dev(), meta.ino()) != (self.dev, self.ino) {
            debug!(
                path = %self.path.display(),
                expected_dev = self.dev,
                expected_ino = self.ino,
                found_dev = meta.dev(),
                found_ino = meta.ino(),
                "Skipping socket cleanup because path now refers to a different inode.",
            );
            return;
        }
        match fs::remove_file(&self.path) {
            Ok(()) => {
                debug!(path = %self.path.display(), "Removed owned socket path.");
            },
            Err(err) if err.kind() == io::ErrorKind::NotFound => {},
            Err(err) => {
                warn!(
                    path = %self.path.display(),
                    "Failed to remove owned socket path: {err}",
                );
            },
        }
    }
}

fn validate_socket_bind_target(sock_path: &Path) -> Result<()> {
    match fs::symlink_metadata(sock_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "Refusing to bind Unix socket over symlink {}.",
                    sock_path.display(),
                );
            }
            if !meta.file_type().is_socket() {
                bail!(
                    "Refusing to bind Unix socket over non-socket path {}.",
                    sock_path.display(),
                );
            }
            match UnixStream::connect(sock_path) {
                Ok(_stream) => bail!(
                    "Unix socket {} is already in use by an active listener.",
                    sock_path.display(),
                ),
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::ConnectionRefused | io::ErrorKind::NotFound
                    ) =>
                {
                    Ok(())
                },
                Err(err)
                    if err.kind() == io::ErrorKind::WouldBlock
                        || err.raw_os_error() == Some(nix::libc::EAGAIN) =>
                {
                    bail!(
                        "Unix socket {} is already in use by an active listener.",
                        sock_path.display(),
                    );
                },
                Err(err) => Err(err).with_context(loc!(), || {
                    format!(
                        "Failed to probe existing Unix socket {}.",
                        sock_path.display(),
                    )
                }),
            }
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(loc!(), || {
            format!("Failed to stat socket path {}.", sock_path.display())
        }),
    }
}

fn is_private_owned_dir(dir: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    let euid = Uid::effective().as_raw();
    meta.file_type().is_dir()
        && !meta.file_type().is_symlink()
        && meta.uid() == euid
        && (meta.mode() & 0o077) == 0
}

struct SocketStageCleanup {
    stage_sock: Option<PathBuf>,
    stage_dir: Option<PathBuf>,
}

impl Drop for SocketStageCleanup {
    fn drop(&mut self) {
        if let Some(sock) = &self.stage_sock {
            let _ = fs::remove_file(sock);
        }
        if let Some(dir) = &self.stage_dir {
            let _ = fs::remove_dir(dir);
        }
    }
}

fn bind_user_socket_inner(sock_path: &Path) -> Result<(UnixListener, u64, u64)> {
    static NEXT_STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

    let parent = match sock_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        Some(_) => Path::new("."),
        None => bail!(
            "Socket path {} has no parent directory.",
            sock_path.display()
        ),
    };
    if sock_path.file_name().is_none() {
        bail!("Socket path {} has no file name.", sock_path.display());
    }

    validate_socket_bind_target(sock_path).location(loc!())?;

    let pid = process::id();
    let mut cleanup = SocketStageCleanup {
        stage_sock: None,
        stage_dir: None,
    };

    // Bind without mutating process-global `umask`: when `parent` is already a
    // private directory owned by our euid with no group/other bits, bind a
    // short sibling temp socket directly inside it; otherwise create a private
    // `0o700` staging subdirectory first so the socket is never reachable by
    // other users before `chmod(0o600)` + atomic `rename`.
    let (listener, stage_sock) = if is_private_owned_dir(parent) {
        loop {
            let seq = NEXT_STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".w{seq:x}"));
            match UnixListener::bind(&candidate) {
                Ok(listener) => {
                    cleanup.stage_sock = Some(candidate.clone());
                    break (listener, candidate);
                },
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(loc!(), || {
                        format!(
                            "Failed to bind temporary socket {} for {}.",
                            candidate.display(),
                            sock_path.display(),
                        )
                    });
                },
            }
        }
    } else {
        let stage_dir = loop {
            let seq = NEXT_STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".w{pid:x}_{seq:x}"));
            match DirBuilder::new().mode(0o700).create(&candidate) {
                Ok(()) => {
                    cleanup.stage_dir = Some(candidate.clone());
                    break candidate;
                },
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(loc!(), || {
                        format!(
                            "Failed to create private socket staging directory in {}.",
                            parent.display(),
                        )
                    });
                },
            }
        };
        fs::set_permissions(&stage_dir, fs::Permissions::from_mode(0o700)).location(loc!())?;
        let candidate = stage_dir.join("s");
        let listener = UnixListener::bind(&candidate).with_context(loc!(), || {
            format!(
                "Failed to bind staged socket {} for {}.",
                candidate.display(),
                sock_path.display(),
            )
        })?;
        cleanup.stage_sock = Some(candidate.clone());
        (listener, candidate)
    };

    fs::set_permissions(&stage_sock, fs::Permissions::from_mode(0o600)).location(loc!())?;
    let meta = fs::symlink_metadata(&stage_sock).location(loc!())?;
    let (dev, ino) = (meta.dev(), meta.ino());
    fs::rename(&stage_sock, sock_path).with_context(loc!(), || {
        format!(
            "Failed to atomically publish socket {} from {}.",
            sock_path.display(),
            stage_sock.display(),
        )
    })?;
    cleanup.stage_sock = None;
    drop(cleanup);

    Ok((listener, dev, ino))
}

/// Binds a user-only (`0o600`) Unix domain socket at `sock_path` without
/// mutating process-global `umask`.
///
/// Refuses symlinks, non-socket paths, and actively listening sockets; replaces
/// stale sockets atomically via `rename`.
pub fn bind_user_socket<P: AsRef<Path>>(sock_path: P) -> Result<UnixListener> {
    let (listener, _, _) = bind_user_socket_inner(sock_path.as_ref()).location(loc!())?;
    Ok(listener)
}

/// Retries an I/O operation while it fails with [`io::ErrorKind::Interrupted`].
pub fn retry_eintr<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match f() {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

/// Binds a user-only (`0o600`) Unix domain socket at `sock_path` and returns
/// both the listening socket and an inode-safe [`OwnedSocketPath`] guard that
/// unlinks the path on drop.
pub fn bind_user_socket_owned<P: AsRef<Path>>(
    sock_path: P,
) -> Result<(UnixListener, OwnedSocketPath)> {
    let path = sock_path.as_ref();
    let (listener, dev, ino) = bind_user_socket_inner(path).location(loc!())?;
    let guard = OwnedSocketPath {
        path: path.to_path_buf(),
        dev,
        ino,
    };
    Ok((listener, guard))
}

/// Target soft `RLIMIT_NOFILE` limit raised on daemon startup to avoid hitting
/// legacy 1024-FD `EMFILE` / `MSG_CTRUNC` limits under systemd 240+ while
/// keeping child FD-closing loops fast.
pub const DEFAULT_NOFILE_SOFT_LIMIT: u64 = 65_536;

/// Raises the process `RLIMIT_NOFILE` soft limit up to `min(rlim_max, target)`
/// without lowering an already-higher soft limit.
///
/// Returns the resulting soft limit on success, or logs a warning and returns
/// `None` if `getrlimit` / `setrlimit` fails.
pub fn raise_nofile_soft_limit(target: u64) -> Option<u64> {
    let (soft, hard) = match resource::getrlimit(Resource::RLIMIT_NOFILE) {
        Ok(limits) => limits,
        Err(err) => {
            warn!("Failed to read RLIMIT_NOFILE: {err}");
            return None;
        },
    };
    let desired = hard.min(target);
    if soft >= desired {
        return Some(soft);
    }
    match resource::setrlimit(Resource::RLIMIT_NOFILE, desired, hard) {
        Ok(()) => {
            debug!(
                old_soft = soft,
                new_soft = desired,
                hard,
                "Raised RLIMIT_NOFILE soft limit.",
            );
            Some(desired)
        },
        Err(err) => {
            warn!(
                soft,
                hard, desired, "Failed to raise RLIMIT_NOFILE soft limit: {err}",
            );
            None
        },
    }
}

// https://github.com/nvzqz/static-assertions/issues/21
/// Rebases 32-bit wrapping host input millisecond timestamps onto the server's
/// local clock epoch while preserving exact inter-event deltas.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct InputTimestampRebaser {
    offset: Option<u32>,
}

impl InputTimestampRebaser {
    pub const fn new() -> Self {
        Self { offset: None }
    }

    /// Anchors the first `host_ms` to `local_now_ms` and returns
    /// `host_ms.wrapping_add(offset)` thereafter.
    pub fn rebase(&mut self, host_ms: u32, local_now_ms: u32) -> u32 {
        let offset = *self
            .offset
            .get_or_insert_with(|| local_now_ms.wrapping_sub(host_ms));
        host_ms.wrapping_add(offset)
    }
}

pub struct AssertN<const N: usize>;

impl<const N: usize> AssertN<N> {
    pub const NE_0: () = assert!(N != 0);
}

pub struct AssertN3<const N1: usize, const N2: usize, const N3: usize>;

impl<const N1: usize, const N2: usize, const N3: usize> AssertN3<N1, N2, N3> {
    pub const N1_X_N2_EQ_N3: () = assert!(N1.checked_mul(N2).unwrap() == N3);
}

#[cfg(test)]
#[path = "utils_tests.rs"]
mod tests;

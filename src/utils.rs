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
use std::fs::File;
use std::io;
use std::io::BufWriter;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::panic;
use std::path::Path;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::sync::TryLockError;
use std::thread;
use std::thread::ScopedJoinHandle;

use nix::sys::stat;
use nix::sys::stat::Mode;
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

pub fn bind_user_socket<P: AsRef<Path>>(sock_path: P) -> Result<UnixListener> {
    let sock_path = sock_path.as_ref();
    if sock_path.try_exists().location(loc!())? {
        fs::remove_file(sock_path).location(loc!())?;
    }

    static UMASK_LOCK: Mutex<()> = Mutex::new(());
    let listener = {
        let _guard = UMASK_LOCK.lock().expect("UMASK_LOCK mutex poisoned");
        // Mask group and other bits (0o077) while keeping S_IXUSR intact so
        // the socket is never group- or world-accessible before chmod and
        // concurrent mkdir calls in other threads keep owner search
        // permission.
        let old_umask = stat::umask(Mode::S_IRWXG | Mode::S_IRWXO);
        let listener = UnixListener::bind(sock_path);
        stat::umask(old_umask);
        listener.location(loc!())?
    };
    fs::set_permissions(sock_path, fs::Permissions::from_mode(0o600)).location(loc!())?;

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

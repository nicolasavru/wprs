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

//! Tracing setup and panic hook for `xwayland-xdg-shell`.

use std::backtrace::Backtrace;
use std::backtrace::BacktraceStatus;
use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::fmt::Display;
use std::fs::DirBuilder;
use std::fs::File;
use std::io;
use std::io::BufWriter;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::panic;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::thread;

use nix::errno::Errno;
use nix::fcntl;
use nix::fcntl::OFlag;
use nix::sys::resource;
use nix::sys::resource::Resource;
use nix::sys::stat;
use nix::sys::stat::Mode;
use nix::unistd::Uid;
use tracing::Level;
use tracing::Metadata;
use tracing_subscriber::Layer;
use tracing_subscriber::Registry;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::filter::Targets;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::prelude::*;

use crate::prelude::*;

type SharedBufWriter<W> = Arc<Mutex<BufWriter<W>>>;

struct BufferedFileWriterGuard<'a, W: Write> {
    guard: MutexGuard<'a, BufWriter<W>>,
    flush_on_drop: bool,
}

impl<W: Write> Write for BufferedFileWriterGuard<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.guard.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.guard.flush()
    }
}

impl<W: Write> Drop for BufferedFileWriterGuard<'_, W> {
    fn drop(&mut self) {
        if self.flush_on_drop {
            let _ = self.guard.flush();
        }
    }
}

#[derive(Clone)]
struct BufferedFileWriter<W: Write> {
    writer: SharedBufWriter<W>,
}

impl<'a, W: Write + 'static> MakeWriter<'a> for BufferedFileWriter<W> {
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

static ACTIVE_LOG_FILE: Mutex<Option<SharedBufWriter<File>>> = Mutex::new(None);

/// Flushes the active buffered log file (if any).
pub fn flush_log_file() {
    let guard = ACTIVE_LOG_FILE
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(writer) = guard.as_ref() {
        let mut buf = writer.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = buf.flush();
    }
}

/// RAII guard that flushes the configured log file when dropped.
#[must_use = "dropping LogFlushGuard immediately flushes the log file"]
pub struct LogFlushGuard {
    writer: Option<SharedBufWriter<File>>,
}

impl fmt::Debug for LogFlushGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LogFlushGuard")
            .field("has_file", &self.writer.is_some())
            .finish()
    }
}

impl Drop for LogFlushGuard {
    fn drop(&mut self) {
        if let Some(writer) = &self.writer {
            let mut buf = writer.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = buf.flush();
        }
    }
}

const LOG_FILE_BUFFER_CAPACITY: usize = 64 * 1024;

type BoxedLayer = Box<dyn Layer<Registry> + Send + Sync>;

/// Initializes the global `tracing` subscriber for `stderr` and an optional
/// buffered `--log-file`.
pub fn configure_tracing<P: AsRef<Path>>(
    stderr_log_level: Level,
    path: Option<P>,
    file_log_level: Level,
) -> Result<LogFlushGuard> {
    let mut layers: Vec<BoxedLayer> = Vec::new();
    let stderr_targets = Targets::new().with_default(LevelFilter::from_level(stderr_log_level));
    layers.push(
        tracing_subscriber::fmt::layer()
            .with_writer(io::stderr)
            .with_thread_names(true)
            .with_file(true)
            .with_line_number(true)
            .with_span_events(FmtSpan::NONE)
            .with_filter(stderr_targets)
            .boxed(),
    );

    let active_file = match path {
        Some(path) => {
            let file = File::create(path).location(loc!())?;
            let shared = Arc::new(Mutex::new(BufWriter::with_capacity(
                LOG_FILE_BUFFER_CAPACITY,
                file,
            )));
            let file_targets = Targets::new().with_default(LevelFilter::from_level(file_log_level));
            layers.push(
                tracing_subscriber::fmt::layer()
                    .with_writer(BufferedFileWriter {
                        writer: Arc::clone(&shared),
                    })
                    .with_thread_names(true)
                    .with_file(true)
                    .with_line_number(true)
                    .with_span_events(FmtSpan::NONE)
                    .with_ansi(false)
                    .with_filter(file_targets)
                    .boxed(),
            );
            Some(shared)
        },
        None => None,
    };

    #[cfg(feature = "tracy")]
    {
        layers
            .push(tracing_tracy::TracyLayer::new(tracing_tracy::DefaultConfig::default()).boxed());
    }

    tracing_subscriber::registry().with(layers).init();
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

/// Installs a panic hook that logs panics (with backtrace unless
/// `RUST_BACKTRACE=0`) and terminates the process.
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

/// Retries `f` while it fails with [`io::ErrorKind::Interrupted`] (`EINTR`).
pub fn retry_eintr<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match f() {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

/// Target `RLIMIT_NOFILE` soft limit raised at startup (`65_536`, clamped to
/// the process's `rlim_max` hard limit).
pub const DEFAULT_NOFILE_SOFT_LIMIT: u64 = 65_536;

/// Raises the process `RLIMIT_NOFILE` soft limit up to `min(rlim_max, target)`
/// without lowering an already-higher soft limit.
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

fn resolve_runtime_dir(xdg_runtime_dir: Option<&OsStr>, temp_dir: &Path, uid: u32) -> PathBuf {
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

fn ensure_private_dir_0700(path: &Path) -> io::Result<()> {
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

/// Resolves `$XDG_RUNTIME_DIR` (or `$TMPDIR/wprs-<euid>`) and ensures it
/// exists as a private `0o700` non-symlink directory owned by the effective UID.
pub fn ensure_runtime_dir() -> io::Result<PathBuf> {
    let dir = resolve_runtime_dir(
        env::var_os("XDG_RUNTIME_DIR").as_deref(),
        &env::temp_dir(),
        Uid::effective().as_raw(),
    );
    ensure_private_dir_0700(&dir)?;
    Ok(dir)
}

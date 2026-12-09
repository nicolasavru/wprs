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
use std::fs::File;
use std::io;
use std::io::BufWriter;
use std::io::Write;
use std::panic;
use std::path::Path;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::thread;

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

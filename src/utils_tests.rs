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

use std::fs;
use std::io;
use std::io::BufWriter;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::panic;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use super::*;

#[derive(Clone, Default)]
struct SharedBuffer {
    bytes: Arc<Mutex<Vec<u8>>>,
}

impl SharedBuffer {
    fn contents(&self) -> String {
        let guard = self.bytes.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8(guard.clone()).expect("Captured log bytes must be valid UTF-8.")
    }
}

impl Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for SharedBuffer {
    type Writer = Self;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

struct TempLogFile {
    path: PathBuf,
}

impl TempLogFile {
    fn new(tag: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            path: env::temp_dir()
                .join(format!("wprs-utils-test-{tag}-{}-{seq}.log", process::id())),
        }
    }
}

impl Drop for TempLogFile {
    fn drop(&mut self) {
        // Best-effort cleanup of the temporary test log file on teardown.
        let _ = fs::remove_file(&self.path);
    }
}

#[test]
fn tracing_subscriber_max_level_hint_matches_most_verbose_layer() {
    let (stderr_info_only, _) =
        build_tracing_subscriber(io::sink, Level::INFO, None::<(Vec<u8>, Level)>);
    let (stderr_warn_only, _) =
        build_tracing_subscriber(io::sink, Level::WARN, None::<(Vec<u8>, Level)>);
    let (info_and_debug_file, _) = build_tracing_subscriber(
        io::sink,
        Level::INFO,
        Some((Vec::<u8>::new(), Level::DEBUG)),
    );
    let (info_and_trace_file, _) = build_tracing_subscriber(
        io::sink,
        Level::INFO,
        Some((Vec::<u8>::new(), Level::TRACE)),
    );
    let (debug_and_warn_file, _) = build_tracing_subscriber(
        io::sink,
        Level::DEBUG,
        Some((Vec::<u8>::new(), Level::WARN)),
    );

    #[cfg(not(feature = "tracy"))]
    {
        assert_eq!(stderr_info_only.max_level_hint(), Some(LevelFilter::INFO));
        assert_eq!(stderr_warn_only.max_level_hint(), Some(LevelFilter::WARN));
        assert_eq!(
            info_and_debug_file.max_level_hint(),
            Some(LevelFilter::DEBUG),
        );
        assert_eq!(
            info_and_trace_file.max_level_hint(),
            Some(LevelFilter::TRACE),
        );
        assert_eq!(
            debug_and_warn_file.max_level_hint(),
            Some(LevelFilter::DEBUG),
        );

        let mut debug_evaluated = false;
        let mut trace_evaluated = false;
        tracing::subscriber::with_default(stderr_info_only, || {
            debug!(
                evaluated = {
                    debug_evaluated = true;
                    1
                },
                "debug event must short-circuit at callsite",
            );
            trace!(
                evaluated = {
                    trace_evaluated = true;
                    1
                },
                "trace event must short-circuit at callsite",
            );
        });
        assert!(!debug_evaluated);
        assert!(!trace_evaluated);
    }

    #[cfg(feature = "tracy")]
    {
        assert_eq!(stderr_info_only.max_level_hint(), None);
        assert_eq!(stderr_warn_only.max_level_hint(), None);
        assert_eq!(info_and_debug_file.max_level_hint(), None);
        assert_eq!(info_and_trace_file.max_level_hint(), None);
        assert_eq!(debug_and_warn_file.max_level_hint(), None);
    }
}

#[test]
fn buffered_file_writer_flushes_on_drop_and_recovers_from_poison_and_contention() {
    let sink = SharedBuffer::default();
    let shared: SharedBufWriter<SharedBuffer> = Arc::new(Mutex::new(BufWriter::with_capacity(
        LOG_FILE_BUFFER_CAPACITY,
        sink.clone(),
    )));
    let make_writer = BufferedFileWriter {
        writer: Arc::clone(&shared),
    };

    // Unfiltered `make_writer()` keeps bytes buffered in memory until flushed.
    {
        let mut writer = make_writer.make_writer();
        writer
            .write_all(b"buffered-line\n")
            .expect("In-memory buffered write should succeed.");
    }
    assert!(sink.contents().is_empty());

    // Holding the mutex causes `try_flush_writer` to return without blocking.
    {
        let _held = shared.lock().expect("Shared writer mutex should lock.");
        try_flush_writer(&shared);
    }
    assert!(sink.contents().is_empty());

    // Dropping the lock lets `try_flush_writer` flush the buffered line.
    try_flush_writer(&shared);
    assert_eq!(sink.contents(), "buffered-line\n");

    // Poisoning the mutex does not cause a secondary panic on write or flush.
    let poisoned = Arc::clone(&shared);
    let _ = panic::catch_unwind(panic::AssertUnwindSafe(move || {
        let mut guard = poisoned
            .lock()
            .expect("Shared writer mutex should lock before panic.");
        guard
            .write_all(b"before-poison\n")
            .expect("In-memory write before poison should succeed.");
        panic!("intentional poison");
    }));
    assert!(shared.is_poisoned());

    {
        let mut writer = make_writer.make_writer();
        writer
            .write_all(b"after-poison\n")
            .expect("Write after poison recovery should succeed.");
    }
    flush_writer_on_drop(&shared);
    assert_eq!(
        sink.contents(),
        "buffered-line\nbefore-poison\nafter-poison\n",
    );
}

#[test]
#[cfg_attr(miri, ignore)] // Real filesystem I/O and `SystemTime` timestamps are blocked under Miri isolation.
fn per_layer_filtering_buffers_debug_until_warn_or_error_and_omits_ansi() {
    let temp_log = TempLogFile::new("per-layer");
    let file = File::create(&temp_log.path).expect("Failed to create temp log file.");
    let stderr = SharedBuffer::default();

    let (subscriber, active_file) =
        build_tracing_subscriber(stderr.clone(), Level::WARN, Some((file, Level::DEBUG)));
    let _guard = LogFlushGuard {
        writer: active_file,
    };

    tracing::subscriber::with_default(subscriber, || {
        trace!("trace-filtered-out");

        let debug_span = debug_span!("buffered_span", item = 42);
        let debug_enter = debug_span.enter();
        debug!("buffered-debug-line");
        drop(debug_enter);
        drop(debug_span);

        assert!(
            stderr.contents().is_empty(),
            "Expected stderr at WARN to drop DEBUG/TRACE, got:\n{}",
            stderr.contents(),
        );
        assert!(
            fs::read_to_string(&temp_log.path)
                .expect("Failed to read temp log file.")
                .is_empty(),
            "Expected DEBUG line to remain buffered in memory before WARN/ERROR.",
        );

        let warn_span = warn_span!("warn_span", code = 7);
        let warn_enter = warn_span.enter();
        warn!("warn-triggers-flush");
        drop(warn_enter);
        drop(warn_span);

        let stderr_after_warn = stderr.contents();
        assert!(stderr_after_warn.contains("warn-triggers-flush"));
        assert!(stderr_after_warn.contains("warn_span"));
        assert!(!stderr_after_warn.contains("buffered-debug-line"));
        assert!(!stderr_after_warn.contains("trace-filtered-out"));

        let disk_after_warn =
            fs::read_to_string(&temp_log.path).expect("Failed to read temp log file after WARN.");
        assert!(disk_after_warn.contains("buffered_span"));
        assert!(disk_after_warn.contains("item=42"));
        assert!(disk_after_warn.contains("buffered-debug-line"));
        assert!(disk_after_warn.contains("warn_span"));
        assert!(disk_after_warn.contains("code=7"));
        assert!(disk_after_warn.contains("warn-triggers-flush"));
        assert!(!disk_after_warn.contains("trace-filtered-out"));
        assert!(
            !disk_after_warn.contains("\x1b["),
            "Expected no ANSI escape sequences in log file:\n{disk_after_warn}",
        );

        info!("buffered-info-before-error");
        let disk_before_error =
            fs::read_to_string(&temp_log.path).expect("Failed to read temp log file after INFO.");
        assert!(!disk_before_error.contains("buffered-info-before-error"));

        error!("error-triggers-flush");
        let disk_after_error =
            fs::read_to_string(&temp_log.path).expect("Failed to read temp log file after ERROR.");
        assert!(disk_after_error.contains("buffered-info-before-error"));
        assert!(disk_after_error.contains("error-triggers-flush"));
        assert!(
            !disk_after_error.contains("\x1b["),
            "Expected no ANSI escape sequences in log file:\n{disk_after_error}",
        );
    });
}

#[test]
#[cfg_attr(miri, ignore)] // Real filesystem I/O and `SystemTime` timestamps are blocked under Miri isolation.
fn log_flush_guard_drop_flushes_buffered_info_and_debug_to_disk() {
    let temp_log = TempLogFile::new("guard-drop");
    let file = File::create(&temp_log.path).expect("Failed to create temp log file.");
    let stderr = SharedBuffer::default();

    let (subscriber, active_file) =
        build_tracing_subscriber(stderr.clone(), Level::WARN, Some((file, Level::DEBUG)));
    let guard = LogFlushGuard {
        writer: active_file,
    };

    tracing::subscriber::with_default(subscriber, || {
        info!("buffered-info-only");
        debug!("buffered-debug-only");
    });

    assert!(stderr.contents().is_empty());
    assert!(
        fs::read_to_string(&temp_log.path)
            .expect("Failed to read temp log file before guard drop.")
            .is_empty(),
        "Expected INFO/DEBUG lines to stay buffered until LogFlushGuard drops.",
    );

    drop(guard);

    let disk_after_drop =
        fs::read_to_string(&temp_log.path).expect("Failed to read temp log file after guard drop.");
    assert!(disk_after_drop.contains("buffered-info-only"));
    assert!(disk_after_drop.contains("buffered-debug-only"));
    assert!(
        !disk_after_drop.contains("\x1b["),
        "Expected no ANSI escape sequences in log file:\n{disk_after_drop}",
    );
}

#[test]
fn capture_panic_backtrace_for_respects_opt_out() {
    let disabled = capture_panic_backtrace_for(Some(OsStr::new("0")));
    assert_eq!(disabled.status(), BacktraceStatus::Disabled);

    for env_val in [
        None,
        Some(OsStr::new("1")),
        Some(OsStr::new("full")),
        Some(OsStr::new("")),
    ] {
        let backtrace = capture_panic_backtrace_for(env_val);
        assert_eq!(
            backtrace.status(),
            BacktraceStatus::Captured,
            "Expected captured backtrace for RUST_BACKTRACE={env_val:?}.",
        );
    }
}

#[test]
fn format_panic_message_omits_missing_backtrace() {
    assert_eq!(
        format_panic_message(
            Some("wprsd-encode"),
            "panicked at src/foo.rs:10:5:\nboom",
            None::<&str>,
        ),
        "panic!:\nthread 'wprsd-encode' panicked at src/foo.rs:10:5:\nboom",
    );
    assert_eq!(
        format_panic_message(None, "panicked at src/foo.rs:10:5:\nboom", None::<&str>),
        "panic!:\nthread '<unnamed>' panicked at src/foo.rs:10:5:\nboom",
    );
}

#[test]
fn format_panic_message_includes_captured_backtrace_and_trims_trailing_newlines() {
    assert_eq!(
        format_panic_message(
            Some("worker"),
            "panicked at src/foo.rs:10:5:\nboom",
            Some("   0: frame_a\n   1: frame_b\n\n"),
        ),
        "panic!:\nthread 'worker' panicked at src/foo.rs:10:5:\nboom\nstack backtrace:\n   0: frame_a\n   1: frame_b",
    );
}

#[test]
#[cfg_attr(miri, ignore)] // `<Backtrace as Display>::fmt` calls `getcwd` under Miri isolation.
fn format_panic_message_with_live_backtrace() {
    let backtrace = capture_panic_backtrace_for(None);
    let captured = (backtrace.status() == BacktraceStatus::Captured).then_some(&backtrace);
    let message = format_panic_message(
        Some("worker"),
        "panicked at src/foo.rs:10:5:\nboom",
        captured,
    );
    assert!(!message.contains("disabled backtrace"));
    assert!(!message.ends_with('\n'));
    assert!(
        message.starts_with(
            "panic!:\nthread 'worker' panicked at src/foo.rs:10:5:\nboom\nstack backtrace:\n"
        ),
        "Unexpected formatted panic message:\n{message}",
    );
    assert!(
        message.contains("format_panic_message_with_live_backtrace"),
        "Expected test symbol in captured backtrace:\n{message}",
    );
}

#[test]
fn test_serial_map_get_is_nondestructive() {
    let mut map = SerialMap::new();
    let s1 = map.insert(42);
    let s2 = map.insert(99);

    assert_eq!(map.get(s1), Some(42));
    assert_eq!(map.get(s1), Some(42));
    assert_eq!(map.get(s2), Some(99));
    assert_eq!(
        map.get(Serial::from(u32::from(s2).wrapping_add(1000))),
        None
    );
    map.clear();
    assert_eq!(map.get(s1), None);
    assert_eq!(map.get(s2), None);
}

#[test]
fn test_serial_map_prune_monotonic() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;

    for s in 1..=threshold {
        map.insert_with_server_serial(s, s + 10_000);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(map.get(Serial::from(1)), Some(10_001));

    let last = threshold + 1;
    let ret = map.insert_with_server_serial(last, last + 10_000);
    assert_eq!(ret, Serial::from(last));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = last - (prune_age - 1);
    let newest_pruned = last - prune_age;
    assert_eq!(
        map.get(Serial::from(oldest_kept)),
        Some(oldest_kept + 10_000)
    );
    assert_eq!(map.get(Serial::from(newest_pruned)), None);
    assert_eq!(map.get(Serial::from(1)), None);
    assert_eq!(map.get(Serial::from(last)), Some(last + 10_000));

    for s in 1..=last {
        let expected = (last - s < prune_age).then_some(s + 10_000);
        assert_eq!(map.get(Serial::from(s)), expected);
    }
}

#[test]
fn test_serial_map_prune_wraparound_at_zero() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let start = u32::MAX - (threshold - 1);

    for offset in 0..threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, offset);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(map.get(Serial::from(start)), Some(0));
    assert_eq!(map.get(Serial::from(u32::MAX)), Some(threshold - 1));

    // Wrapping past `u32::MAX` to `last_serial == 0` triggers prune.
    let ret = map.insert_with_server_serial(0, threshold);
    assert_eq!(ret, Serial::from(0));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = 0u32.wrapping_sub(prune_age - 1);
    let newest_pruned = 0u32.wrapping_sub(prune_age);
    assert_eq!(map.get(Serial::from(0)), Some(threshold));
    assert_eq!(map.get(Serial::from(u32::MAX)), Some(threshold - 1));
    assert_eq!(
        map.get(Serial::from(oldest_kept)),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get(Serial::from(newest_pruned)), None);
    assert_eq!(map.get(Serial::from(start)), None);

    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        let expected = (0u32.wrapping_sub(s) < prune_age).then_some(offset);
        assert_eq!(map.get(Serial::from(s)), expected);
    }
}

#[test]
fn test_serial_map_prune_wraparound_post_zero_evicts_stale_pre_wrap() {
    let mut map = SerialMap::new();
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let post_zero = 500u32;
    let start = post_zero.wrapping_sub(threshold);

    // Insert 2001 consecutive wrapping serials ending at `last_serial == 500`.
    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, offset);
    }
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = post_zero.wrapping_sub(prune_age - 1);
    let newest_pruned = post_zero.wrapping_sub(prune_age);
    assert_eq!(map.get(Serial::from(post_zero)), Some(threshold));
    assert_eq!(map.get(Serial::from(0)), Some(threshold - post_zero));
    assert_eq!(
        map.get(Serial::from(u32::MAX)),
        Some(threshold - post_zero - 1)
    );
    assert_eq!(
        map.get(Serial::from(oldest_kept)),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get(Serial::from(newest_pruned)), None);
    assert_eq!(map.get(Serial::from(start)), None);

    // Advance past `PRUNE_AGE` to trigger a second prune and confirm every
    // pre-wrap entry near `u32::MAX` is evicted.
    let second_last = post_zero + (threshold - prune_age) + 1;
    for s in (post_zero + 1)..=second_last {
        map.insert_with_server_serial(s, s + 50_000);
    }
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get(Serial::from(u32::MAX)), None);
    assert_eq!(map.get(Serial::from(oldest_kept)), None);
    assert_eq!(map.get(Serial::from(0)), None);
    assert_eq!(map.get(Serial::from(second_last - prune_age)), None);
    for s in (second_last - (prune_age - 1))..=second_last {
        assert_eq!(map.get(Serial::from(s)), Some(s + 50_000));
    }
}

fn unique_test_socket_path(tag: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!(
        "wprs-owned-sock-{tag}-{}-{seq}.sock",
        process::id(),
    ))
}

#[test]
#[cfg_attr(miri, ignore)] // Unix domain sockets and filesystem I/O are blocked under Miri isolation.
fn owned_socket_path_unlinks_bound_socket_on_drop() {
    let sock_path = unique_test_socket_path("unlink");
    let (listener, guard) =
        bind_user_socket_owned(&sock_path).expect("Failed to bind owned user socket.");
    assert_eq!(guard.path(), sock_path.as_path());
    assert!(fs::symlink_metadata(&sock_path).is_ok());

    drop(listener);
    assert!(
        fs::symlink_metadata(&sock_path).is_ok(),
        "Dropping UnixListener alone must leave socket path until OwnedSocketPath drops.",
    );

    drop(guard);
    assert_eq!(
        fs::symlink_metadata(&sock_path).unwrap_err().kind(),
        io::ErrorKind::NotFound,
        "OwnedSocketPath must unlink its own bound socket on drop.",
    );
}

#[test]
#[cfg_attr(miri, ignore)] // Unix domain sockets and filesystem I/O are blocked under Miri isolation.
fn owned_socket_path_does_not_unlink_replaced_inode() {
    let sock_path = unique_test_socket_path("replaced");
    let (old_listener, old_guard) =
        bind_user_socket_owned(&sock_path).expect("Failed to bind initial socket.");
    let old_meta = fs::symlink_metadata(&sock_path).expect("Initial socket metadata missing.");

    // Simulate a newer instance replacing the same path with a new socket inode.
    let (new_listener, new_guard) =
        bind_user_socket_owned(&sock_path).expect("Failed to bind replacement socket.");
    let new_meta = fs::symlink_metadata(&sock_path).expect("Replacement socket metadata missing.");
    assert_ne!(
        (old_meta.dev(), old_meta.ino()),
        (new_meta.dev(), new_meta.ino()),
        "Replacement socket must have a distinct inode.",
    );

    // Dropping the older instance's guard must NOT remove the newer socket.
    drop(old_listener);
    drop(old_guard);
    let after_old_drop = fs::symlink_metadata(&sock_path)
        .expect("Dropping stale OwnedSocketPath must not remove replacement socket.");
    assert_eq!(
        (after_old_drop.dev(), after_old_drop.ino()),
        (new_meta.dev(), new_meta.ino()),
    );
    let _conn = UnixStream::connect(&sock_path)
        .expect("Replacement socket must remain connectable after stale guard drops.");

    drop(new_listener);
    drop(new_guard);
    assert_eq!(
        fs::symlink_metadata(&sock_path).unwrap_err().kind(),
        io::ErrorKind::NotFound,
        "Dropping active OwnedSocketPath must unlink the replacement socket.",
    );
}

#[test]
#[cfg_attr(miri, ignore)] // Unix domain sockets and filesystem I/O are blocked under Miri isolation.
fn owned_socket_path_tolerates_already_removed_path() {
    let sock_path = unique_test_socket_path("already-gone");
    let (listener, guard) =
        bind_user_socket_owned(&sock_path).expect("Failed to bind owned user socket.");
    fs::remove_file(&sock_path).expect("Failed to pre-remove socket path.");
    assert_eq!(
        fs::symlink_metadata(&sock_path).unwrap_err().kind(),
        io::ErrorKind::NotFound,
    );

    drop(listener);
    drop(guard);
    assert_eq!(
        fs::symlink_metadata(&sock_path).unwrap_err().kind(),
        io::ErrorKind::NotFound,
    );
}

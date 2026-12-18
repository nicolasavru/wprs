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

use std::env;
use std::fs;
use std::io;
use std::io::BufWriter;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::os::unix::net::UnixStream;
use std::panic;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Barrier;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::PoisonError;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use super::*;

/// Serializes unit tests that install thread-local `tracing` subscribers or
/// trigger `tracing_core::callsite::rebuild_interest_cache()` via reload
/// handles so process-global callsite interest caches never race across tests.
pub(crate) fn lock_tracing_dispatch() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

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
    let (stderr_info_only, _, _) =
        build_tracing_subscriber(io::sink, Level::INFO, None::<(Vec<u8>, Level)>);
    let (stderr_warn_only, _, _) =
        build_tracing_subscriber(io::sink, Level::WARN, None::<(Vec<u8>, Level)>);
    let (info_and_debug_file, _, _) = build_tracing_subscriber(
        io::sink,
        Level::INFO,
        Some((Vec::<u8>::new(), Level::DEBUG)),
    );
    let (info_and_trace_file, _, _) = build_tracing_subscriber(
        io::sink,
        Level::INFO,
        Some((Vec::<u8>::new(), Level::TRACE)),
    );
    let (debug_and_warn_file, _, _) = build_tracing_subscriber(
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

        let _tracing_guard = lock_tracing_dispatch();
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
    let _tracing_guard = lock_tracing_dispatch();
    let temp_log = TempLogFile::new("per-layer");
    let file = File::create(&temp_log.path).expect("Failed to create temp log file.");
    let stderr = SharedBuffer::default();

    let (subscriber, active_file, _) =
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
    let _tracing_guard = lock_tracing_dispatch();
    let temp_log = TempLogFile::new("guard-drop");
    let file = File::create(&temp_log.path).expect("Failed to create temp log file.");
    let stderr = SharedBuffer::default();

    let (subscriber, active_file, _) =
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
    let c1 = ClientId(1);
    let c2 = ClientId(2);
    let s1 = map.insert(c1, SerialKind::PointerButtonPress, 42);
    let s2 = map.insert(c2, SerialKind::KeyboardKey, 99);

    assert_eq!(
        map.get_for_client(s1, c1),
        Some(SerialEntry {
            host_serial: 42,
            client: c1,
            kind: SerialKind::PointerButtonPress,
        })
    );
    assert_eq!(map.get_for_client(s1, c1).map(|e| e.host_serial), Some(42));
    assert_eq!(map.get_for_client(s1, c2), None);
    assert_eq!(map.get_for_client(s2, c1), None);
    assert_eq!(
        map.get_for_client(s2, c2),
        Some(SerialEntry {
            host_serial: 99,
            client: c2,
            kind: SerialKind::KeyboardKey,
        })
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::from(s2).wrapping_add(1000))),
        None
    );
    map.clear();
    assert_eq!(map.get_entry(s1), None);
    assert_eq!(map.get_entry(s2), None);
}

#[test]
fn test_serial_map_prune_monotonic() {
    let mut map = SerialMap::new();
    let client = ClientId(7);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;

    for s in 1..=threshold {
        map.insert_with_server_serial(s, client, SerialKind::PointerEnter, s + 10_000);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(
        map.get_for_client(Serial::from(1), client)
            .map(|e| e.host_serial),
        Some(10_001)
    );

    let last = threshold + 1;
    let ret = map.insert_with_server_serial(last, client, SerialKind::PointerEnter, last + 10_000);
    assert_eq!(ret, Serial::from(last));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = last - (prune_age - 1);
    let newest_pruned = last - prune_age;
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(oldest_kept + 10_000)
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(1)), None);
    assert_eq!(
        map.get_entry(Serial::from(last)).map(|e| e.host_serial),
        Some(last + 10_000)
    );

    for s in 1..=last {
        let expected = (last - s < prune_age).then_some(s + 10_000);
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            expected
        );
    }
}

#[test]
fn test_serial_map_prune_wraparound_at_zero() {
    let mut map = SerialMap::new();
    let client = ClientId(3);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let start = u32::MAX - (threshold - 1);

    for offset in 0..threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, client, SerialKind::TouchDown, offset);
    }
    assert_eq!(map.map.len(), SerialMap::PRUNE_THRESHOLD);
    assert_eq!(
        map.get_entry(Serial::from(start)).map(|e| e.host_serial),
        Some(0)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - 1)
    );

    // Wrapping past `u32::MAX` to `last_serial == 0` triggers prune.
    let ret = map.insert_with_server_serial(0, client, SerialKind::TouchDown, threshold);
    assert_eq!(ret, Serial::from(0));
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = 0u32.wrapping_sub(prune_age - 1);
    let newest_pruned = 0u32.wrapping_sub(prune_age);
    assert_eq!(
        map.get_entry(Serial::from(0)).map(|e| e.host_serial),
        Some(threshold)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - 1)
    );
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(start)), None);

    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        let expected = (0u32.wrapping_sub(s) < prune_age).then_some(offset);
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            expected
        );
    }
}

#[test]
fn test_serial_map_prune_wraparound_post_zero_evicts_stale_pre_wrap() {
    let mut map = SerialMap::new();
    let client = ClientId(9);
    let threshold = SerialMap::PRUNE_THRESHOLD as u32;
    let prune_age = SerialMap::PRUNE_AGE;
    let post_zero = 500u32;
    let start = post_zero.wrapping_sub(threshold);

    // Insert 2001 consecutive wrapping serials ending at `last_serial == 500`.
    for offset in 0..=threshold {
        let s = start.wrapping_add(offset);
        map.insert_with_server_serial(s, client, SerialKind::KeyboardEnter, offset);
    }
    assert_eq!(map.map.len(), prune_age as usize);

    let oldest_kept = post_zero.wrapping_sub(prune_age - 1);
    let newest_pruned = post_zero.wrapping_sub(prune_age);
    assert_eq!(
        map.get_entry(Serial::from(post_zero))
            .map(|e| e.host_serial),
        Some(threshold)
    );
    assert_eq!(
        map.get_entry(Serial::from(0)).map(|e| e.host_serial),
        Some(threshold - post_zero)
    );
    assert_eq!(
        map.get_entry(Serial::from(u32::MAX)).map(|e| e.host_serial),
        Some(threshold - post_zero - 1)
    );
    assert_eq!(
        map.get_entry(Serial::from(oldest_kept))
            .map(|e| e.host_serial),
        Some(threshold - (prune_age - 1))
    );
    assert_eq!(map.get_entry(Serial::from(newest_pruned)), None);
    assert_eq!(map.get_entry(Serial::from(start)), None);

    // Advance past `PRUNE_AGE` to trigger a second prune and confirm every
    // pre-wrap entry near `u32::MAX` is evicted.
    let second_last = post_zero + (threshold - prune_age) + 1;
    for s in (post_zero + 1)..=second_last {
        map.insert_with_server_serial(s, client, SerialKind::KeyboardEnter, s + 50_000);
    }
    assert_eq!(map.map.len(), prune_age as usize);
    assert_eq!(map.get_entry(Serial::from(u32::MAX)), None);
    assert_eq!(map.get_entry(Serial::from(oldest_kept)), None);
    assert_eq!(map.get_entry(Serial::from(0)), None);
    assert_eq!(map.get_entry(Serial::from(second_last - prune_age)), None);
    for s in (second_last - (prune_age - 1))..=second_last {
        assert_eq!(
            map.get_entry(Serial::from(s)).map(|e| e.host_serial),
            Some(s + 50_000)
        );
    }
}

#[test]
fn test_serial_kind_classification() {
    assert!(SerialKind::PointerButtonPress.is_interactive_grab());
    assert!(SerialKind::TouchDown.is_interactive_grab());
    assert!(SerialKind::TabletToolDown.is_interactive_grab());
    assert!(!SerialKind::PointerEnter.is_interactive_grab());
    assert!(!SerialKind::KeyboardKey.is_interactive_grab());
    assert!(!SerialKind::PointerLeave.is_interactive_grab());
    assert!(SerialKind::KeyboardKey.is_popup_or_menu_grab());
    assert!(!SerialKind::PointerEnter.is_popup_or_menu_grab());
    assert!(!SerialKind::DataDeviceEnter.is_activation_input());
    assert!(!SerialKind::PointerLeave.is_activation_input());
    assert!(!SerialKind::KeyboardLeave.is_activation_input());
    assert!(!SerialKind::TabletPadLeave.is_activation_input());
    assert!(SerialKind::PointerEnter.is_activation_input());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_bind_user_socket_mode_and_error_preserves_dir_exec() {
    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            // Best-effort cleanup of temp dir on teardown.
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let base = env::temp_dir();
    let pid = process::id();
    let dir = loop {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("wprs-u-{pid}-{id}"));
        match fs::create_dir(&path) {
            Ok(()) => break TempDir(path),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => panic!("Failed to create temp dir {}: {err}", path.display()),
        }
    };

    let sock_path = dir.0.join("s.sock");
    let _listener = bind_user_socket(&sock_path).expect("bind_user_socket should succeed.");
    let sock_mode = fs::symlink_metadata(&sock_path)
        .expect("Socket metadata should exist.")
        .permissions()
        .mode();
    assert_eq!(sock_mode & 0o777, 0o600);

    let missing_sock = dir.0.join("missing").join("s.sock");
    assert!(bind_user_socket(&missing_sock).is_err());

    let sibling = dir.0.join("sub");
    fs::create_dir(&sibling).expect("Sibling create_dir should succeed.");
    let sibling_mode = fs::symlink_metadata(&sibling)
        .expect("Sibling metadata should exist.")
        .permissions()
        .mode();
    assert_eq!(sibling_mode & 0o700, 0o700);
}

#[test]
fn test_serial_map_insert_mapped_configure_serial() {
    let mut map = SerialMap::new();
    let c1 = ClientId(10);
    let c2 = ClientId(20);
    let server_serial = Serial::from(512);
    map.insert_mapped(server_serial, c1, SerialKind::Configure, 9001);

    assert_eq!(
        map.get_for_client(server_serial, c1),
        Some(SerialEntry {
            host_serial: 9001,
            client: c1,
            kind: SerialKind::Configure,
        })
    );
    assert_eq!(map.get_for_client(server_serial, c2), None);
    assert!(!SerialKind::Configure.is_interactive_grab());
    assert!(!SerialKind::Configure.is_popup_or_menu_grab());
}

#[test]
fn test_input_timestamp_rebaser_preserves_deltas_and_wraparound() {
    let mut rebaser = InputTimestampRebaser::new();
    // Anchor host=u32::MAX-10 to local=1000, ignoring subsequent local arrival jitter.
    assert_eq!(rebaser.rebase(u32::MAX - 10, 1_000), 1_000);
    assert_eq!(rebaser.rebase(u32::MAX, 50_000), 1_010);
    // Wraps across u32::MAX -> 0 cleanly (+1 ms).
    assert_eq!(rebaser.rebase(0, 99_999), 1_011);
    assert_eq!(rebaser.rebase(25, 100_000), 1_036);
}

#[test]
fn test_retry_eintr_retries_interrupted_and_propagates_other_errors() {
    let mut attempts = 0usize;
    let value = retry_eintr(|| {
        attempts += 1;
        if attempts < 3 {
            Err(io::Error::new(io::ErrorKind::Interrupted, "signal"))
        } else {
            Ok(42usize)
        }
    })
    .unwrap();
    assert_eq!((attempts, value), (3, 42));

    let err =
        retry_eintr::<()>(|| Err(io::Error::new(io::ErrorKind::BrokenPipe, "eof"))).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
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

    // Close the older listener first (leaving a stale socket entry while
    // `old_guard` is still live), then let a newer instance replace the path.
    drop(old_listener);
    let (new_listener, new_guard) =
        bind_user_socket_owned(&sock_path).expect("Failed to bind replacement socket.");
    let new_meta = fs::symlink_metadata(&sock_path).expect("Replacement socket metadata missing.");
    assert_ne!(
        (old_meta.dev(), old_meta.ino()),
        (new_meta.dev(), new_meta.ino()),
        "Replacement socket must have a distinct inode.",
    );

    // Dropping the older instance's guard must NOT remove the newer socket.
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

#[test]
#[cfg_attr(miri, ignore)] // Unix domain sockets and filesystem I/O are blocked under Miri isolation.
fn test_bind_user_socket_refuses_live_socket_symlinks_and_non_sockets_and_replaces_stale() {
    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static NEXT_DIR: AtomicU64 = AtomicU64::new(1);
    let dir = TempDir(env::temp_dir().join(format!(
        "wprs-bind-guard-{}-{}",
        process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed),
    )));
    fs::create_dir(&dir.0).unwrap();
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o700)).unwrap();

    // 1. Refuse dangling symlink and preserve the symlink entry.
    let dangling = dir.0.join("dangling.sock");
    symlink(dir.0.join("does-not-exist"), &dangling).unwrap();
    let err = bind_user_socket(&dangling).unwrap_err();
    assert!(
        format!("{err:#}").contains("symlink"),
        "Expected symlink refusal, got: {err:#}",
    );
    assert!(
        fs::symlink_metadata(&dangling)
            .unwrap()
            .file_type()
            .is_symlink()
    );

    // 2. Refuse symlink pointing to an existing file and preserve target contents.
    let target_file = dir.0.join("target.txt");
    fs::write(&target_file, b"keep-me").unwrap();
    let live_link = dir.0.join("link.sock");
    symlink(&target_file, &live_link).unwrap();
    assert!(bind_user_socket(&live_link).is_err());
    assert_eq!(fs::read(&target_file).unwrap(), b"keep-me");

    // 3. Refuse regular file and directory without unlinking them.
    let reg_file = dir.0.join("regular.sock");
    fs::write(&reg_file, b"untouched").unwrap();
    assert!(bind_user_socket(&reg_file).is_err());
    assert_eq!(fs::read(&reg_file).unwrap(), b"untouched");

    let sub_dir = dir.0.join("dir.sock");
    fs::create_dir(&sub_dir).unwrap();
    assert!(bind_user_socket(&sub_dir).is_err());
    assert!(sub_dir.is_dir());

    // 4. Refuse an actively listening socket while leaving the live listener working.
    let sock_path = dir.0.join("live.sock");
    let (live_listener, live_guard) = bind_user_socket_owned(&sock_path).unwrap();
    let live_meta = fs::symlink_metadata(&sock_path).unwrap();
    assert_eq!(live_meta.permissions().mode() & 0o777, 0o600);
    let active_err = bind_user_socket(&sock_path).unwrap_err();
    assert!(
        format!("{active_err:#}").contains("active listener"),
        "Expected active-listener refusal, got: {active_err:#}",
    );
    let _conn = UnixStream::connect(&sock_path).expect("Active listener must stay reachable.");

    // 5. Once the listener closes (stale socket), rebinding atomically replaces it.
    drop(live_listener);
    let (rebound_listener, rebound_guard) = bind_user_socket_owned(&sock_path).unwrap();
    let rebound_meta = fs::symlink_metadata(&sock_path).unwrap();
    assert_eq!(rebound_meta.permissions().mode() & 0o777, 0o600);
    assert_ne!(
        (live_meta.dev(), live_meta.ino()),
        (rebound_meta.dev(), rebound_meta.ino()),
    );
    let _conn2 = UnixStream::connect(&sock_path).expect("Rebound listener must accept clients.");
    drop((live_guard, rebound_listener, rebound_guard));
}

#[test]
#[cfg_attr(miri, ignore)] // Multithreaded filesystem and Unix socket I/O are blocked under Miri.
fn test_bind_user_socket_concurrent_threads_preserve_dir_permissions_without_umask_race() {
    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static NEXT_DIR: AtomicU64 = AtomicU64::new(1);
    let root = TempDir(env::temp_dir().join(format!(
        "wprs-bind-mt-{}-{}",
        process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed),
    )));
    fs::create_dir(&root.0).unwrap();
    // Leave root with shared-like 0o755 permissions to exercise the private
    // staging-subdir path in addition to a 0o700 subdir.
    fs::set_permissions(&root.0, fs::Permissions::from_mode(0o755)).unwrap();
    let priv_dir = root.0.join("priv");
    fs::create_dir(&priv_dir).unwrap();
    fs::set_permissions(&priv_dir, fs::Permissions::from_mode(0o700)).unwrap();

    let barrier = Arc::new(Barrier::new(6));
    thread::scope(|scope| {
        for t in 0..3usize {
            let b = Arc::clone(&barrier);
            let dir = if t == 0 {
                priv_dir.clone()
            } else {
                root.0.clone()
            };
            scope.spawn(move || {
                b.wait();
                for i in 0..25usize {
                    let path = dir.join(format!("s{t}_{i}.sock"));
                    let (_listener, _guard) =
                        bind_user_socket_owned(&path).expect("Concurrent bind must succeed.");
                    let mode = fs::symlink_metadata(&path).unwrap().permissions().mode() & 0o777;
                    assert_eq!(mode, 0o600);
                }
            });
        }
        for t in 0..3usize {
            let b = Arc::clone(&barrier);
            let dir = root.0.clone();
            scope.spawn(move || {
                b.wait();
                for i in 0..50usize {
                    let d = dir.join(format!("d{t}_{i}"));
                    fs::create_dir(&d).expect("Concurrent create_dir must succeed.");
                    let mode = fs::symlink_metadata(&d).unwrap().permissions().mode();
                    assert_eq!(
                        mode & 0o700,
                        0o700,
                        "Concurrent bind_user_socket must never strip owner rwx via umask.",
                    );
                }
            });
        }
    });
}

#[test]
fn parse_log_filter_accepts_levels_and_scoped_targets_and_rejects_invalid_specs() {
    for (spec, expected_canonical, expected_max) in [
        ("off", "off", LevelFilter::OFF),
        ("error", "error", LevelFilter::ERROR),
        ("warn", "warn", LevelFilter::WARN),
        ("info", "info", LevelFilter::INFO),
        ("debug", "debug", LevelFilter::DEBUG),
        ("trace", "trace", LevelFilter::TRACE),
        ("  DEBUG  ", "debug", LevelFilter::DEBUG),
        ("INFO", "info", LevelFilter::INFO),
        (
            "INFO, wprs::server = DEBUG, wprs::client::decode_worker = TRACE",
            "info,wprs::client::decode_worker=trace,wprs::server=debug",
            LevelFilter::TRACE,
        ),
        (
            "wprs::server=debug",
            "wprs::server=debug",
            LevelFilter::DEBUG,
        ),
        (
            "my-crate::mod_1=warn",
            "my-crate::mod_1=warn",
            LevelFilter::WARN,
        ),
        // Last-wins deduplication recomputes an exact `max_level_hint`.
        (
            "trace,info,wprs::server=trace,wprs::server=warn",
            "info,wprs::server=warn",
            LevelFilter::INFO,
        ),
    ] {
        let (targets, canonical) = parse_log_filter_canonical(spec)
            .unwrap_or_else(|err| panic!("Expected {spec:?} to parse cleanly, got: {err}"));
        assert_eq!(canonical, expected_canonical, "spec={spec:?}");
        assert_eq!(
            Layer::<Registry>::max_level_hint(&targets),
            Some(expected_max),
            "spec={spec:?}",
        );
        assert_eq!(parse_log_filter(spec).unwrap(), targets);
    }

    // Exact `MAX_LOG_FILTER_BYTES` succeeds; one byte over fails.
    let prefix = "wprs::";
    let suffix = "=info";
    let pad_len = MAX_LOG_FILTER_BYTES - prefix.len() - suffix.len();
    let exact_max = format!("{prefix}{}{suffix}", "a".repeat(pad_len));
    assert_eq!(exact_max.len(), MAX_LOG_FILTER_BYTES);
    assert!(parse_log_filter(&exact_max).is_ok());

    let over_max = format!("{prefix}{}{suffix}", "a".repeat(pad_len + 1));
    assert_eq!(over_max.len(), MAX_LOG_FILTER_BYTES + 1);
    let err = parse_log_filter(&over_max).unwrap_err();
    assert!(err.to_string().contains("maximum length"), "got: {err}");

    for invalid in [
        "",
        "   ",
        "deubg",
        "notalevel",
        "warning",
        "verbose",
        "wprs::server",
        "wprs::server=nope",
        "wprs::server=",
        "wprs::server=3",
        "3",
        "=debug",
        "::wprs=debug",
        "wprs::=debug",
        "wprs::::server=debug",
        "wprs:server=debug",
        "wprs server=debug",
        "wprs[{field}]=debug",
        "---=debug",
        "info,",
        ",info",
        "info,,debug",
        "wprs::server=debug=trace",
        "info\n",
        "info\r",
        "info\0",
        "info\t",
        "info\x1b[31m",
    ] {
        assert!(
            parse_log_filter(invalid).is_err(),
            "Expected invalid log filter {invalid:?} to fail loudly.",
        );
    }
}

#[test]
fn log_reload_controller_updates_max_level_hint_and_rejects_missing_file_or_dropped_subscriber() {
    let _tracing_guard = lock_tracing_dispatch();
    let (sub_no_file, _, mut ctrl_no_file) =
        build_reloadable_tracing_subscriber(io::sink, Level::INFO, None::<(Vec<u8>, Level)>);
    assert_eq!(
        ctrl_no_file.levels(),
        LogLevels {
            stderr: "info".to_string(),
            file: None,
        }
    );

    // `File` target fails loudly without mutating `stderr` when no log file exists.
    let err = ctrl_no_file
        .reload(LogTarget::File, "debug")
        .expect_err("Reloading File without --log-file must fail.");
    assert!(err.to_string().contains("--log-file"), "got: {err}");
    assert_eq!(ctrl_no_file.levels().stderr, "info");

    // `All` succeeds when only stderr is configured.
    let updated = ctrl_no_file
        .reload(LogTarget::All, "DEBUG")
        .expect("Reloading All without log file must update stderr.");
    assert_eq!(
        updated,
        LogLevels {
            stderr: "debug".to_string(),
            file: None,
        }
    );
    assert_eq!(sub_no_file.max_level_hint(), Some(LevelFilter::DEBUG));

    // Module-scoped directive raises `max_level_hint` and `off` lowers it back.
    ctrl_no_file
        .reload(LogTarget::Stderr, "warn,wprs::server=trace")
        .unwrap();
    assert_eq!(sub_no_file.max_level_hint(), Some(LevelFilter::TRACE));

    ctrl_no_file.reload(LogTarget::Stderr, "off").unwrap();
    assert_eq!(sub_no_file.max_level_hint(), Some(LevelFilter::OFF));

    // Dropping the subscriber makes subsequent reloads fail loudly without
    // corrupting the stored state.
    drop(sub_no_file);
    assert!(ctrl_no_file.reload(LogTarget::Stderr, "info").is_err());
    assert_eq!(ctrl_no_file.levels().stderr, "off");
}

#[test]
#[cfg_attr(miri, ignore)] // `tracing_subscriber::fmt` timestamps call `SystemTime` under Miri isolation.
fn dynamic_log_reload_toggles_live_tracing_dispatch_for_global_scoped_and_file_layers() {
    let _tracing_guard = lock_tracing_dispatch();
    let stderr = SharedBuffer::default();
    let file_buf = SharedBuffer::default();
    let (subscriber, active_file, controller) = build_reloadable_tracing_subscriber(
        stderr.clone(),
        Level::INFO,
        Some((file_buf.clone(), Level::WARN)),
    );
    let active_file = active_file.expect("file writer must exist");
    let reloader = LogReloader::from_controller(controller);
    assert_eq!(
        reloader.levels(),
        Some(LogLevels {
            stderr: "info".to_string(),
            file: Some("warn".to_string()),
        })
    );

    fn emit_reusable_debug_callsite(tag: &str, evaluated: &mut bool) {
        debug!(
            evaluated = {
                *evaluated = true;
                1
            },
            "{tag}",
        );
    }

    tracing::subscriber::with_default(subscriber, || {
        // 1. Initial levels: stderr=INFO, file=WARN.
        info!("phase1-info");
        debug!("phase1-debug");
        trace!("phase1-trace");
        warn!("phase1-warn");
        let mut phase1_eval = false;
        emit_reusable_debug_callsite("same-callsite-phase1", &mut phase1_eval);
        assert!(!phase1_eval);
        flush_writer_on_drop(&active_file);

        let stderr_out = stderr.contents();
        assert!(stderr_out.contains("phase1-info"));
        assert!(stderr_out.contains("phase1-warn"));
        assert!(!stderr_out.contains("phase1-debug"));
        assert!(!stderr_out.contains("phase1-trace"));
        assert!(!stderr_out.contains("same-callsite-phase1"));

        let file_out = file_buf.contents();
        assert!(file_out.contains("phase1-warn"));
        assert!(!file_out.contains("phase1-info"));
        assert!(!file_out.contains("phase1-debug"));

        // 2. Reload `Stderr` only to `debug`: stderr emits debug (not trace),
        //    including a previously-cached callsite, while file stays at `warn`.
        let levels = reloader.reload(LogTarget::Stderr, "debug").unwrap();
        assert_eq!(
            levels,
            LogLevels {
                stderr: "debug".to_string(),
                file: Some("warn".to_string()),
            }
        );
        debug!("phase2-debug");
        trace!("phase2-trace");
        warn!("phase2-warn");
        let mut phase2_eval = false;
        emit_reusable_debug_callsite("same-callsite-phase2", &mut phase2_eval);
        assert!(phase2_eval);
        flush_writer_on_drop(&active_file);

        let stderr_out = stderr.contents();
        assert!(stderr_out.contains("phase2-debug"));
        assert!(stderr_out.contains("same-callsite-phase2"));
        assert!(!stderr_out.contains("phase2-trace"));
        let file_out = file_buf.contents();
        assert!(file_out.contains("phase2-warn"));
        assert!(!file_out.contains("phase2-debug"));

        // 3. Reload `All` to module-scoped directive: trace emitted ONLY for
        //    `wprs::test_reload_target` (and submodules), info suppressed elsewhere.
        let levels = reloader
            .reload(LogTarget::All, "warn,wprs::test_reload_target=trace")
            .unwrap();
        assert_eq!(
            levels,
            LogLevels {
                stderr: "warn,wprs::test_reload_target=trace".to_string(),
                file: Some("warn,wprs::test_reload_target=trace".to_string()),
            }
        );
        info!("phase3-default-info");
        warn!("phase3-default-warn");
        tracing::trace!(target: "wprs::test_reload_target", "phase3-scoped-trace");
        tracing::trace!(
            target: "wprs::test_reload_target::sub",
            "phase3-scoped-sub-trace"
        );
        tracing::trace!(target: "wprs::other_target", "phase3-other-trace");
        flush_writer_on_drop(&active_file);

        for out in [stderr.contents(), file_buf.contents()] {
            assert!(out.contains("phase3-default-warn"));
            assert!(out.contains("phase3-scoped-trace"));
            assert!(out.contains("phase3-scoped-sub-trace"));
            assert!(!out.contains("phase3-default-info"));
            assert!(!out.contains("phase3-other-trace"));
        }

        // 4. Reload `File` independently of `Stderr`.
        let levels = reloader.reload(LogTarget::File, "debug").unwrap();
        assert_eq!(
            levels,
            LogLevels {
                stderr: "warn,wprs::test_reload_target=trace".to_string(),
                file: Some("debug".to_string()),
            }
        );
        tracing::debug!(target: "wprs::other_target", "phase4-file-only-debug");
        flush_writer_on_drop(&active_file);

        assert!(!stderr.contents().contains("phase4-file-only-debug"));
        assert!(file_buf.contents().contains("phase4-file-only-debug"));

        // 5. Invalid reload leaves both filters untouched and active.
        assert!(reloader.reload(LogTarget::All, "deubg").is_err());
        assert_eq!(
            reloader.levels(),
            Some(LogLevels {
                stderr: "warn,wprs::test_reload_target=trace".to_string(),
                file: Some("debug".to_string()),
            })
        );
        tracing::debug!(target: "wprs::other_target", "phase5-still-debug-in-file");
        flush_writer_on_drop(&active_file);
        assert!(file_buf.contents().contains("phase5-still-debug-in-file"));

        // 6. Reloading `Stderr` to `off` suppresses even `error!`, then back to `info`.
        reloader.reload(LogTarget::Stderr, "off").unwrap();
        error!("phase6-suppressed-stderr-error");
        assert!(!stderr.contents().contains("phase6-suppressed-stderr-error"));

        reloader.reload(LogTarget::All, "info").unwrap();
        info!("phase6-restored-info");
        let mut phase6_eval = false;
        emit_reusable_debug_callsite("same-callsite-phase6", &mut phase6_eval);
        assert!(!phase6_eval);
        assert!(stderr.contents().contains("phase6-restored-info"));
        assert!(!stderr.contents().contains("same-callsite-phase6"));
    });
}

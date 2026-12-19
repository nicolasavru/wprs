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
use std::hint;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Command;
use std::process::Output;

const CHILD_MODE_ENV: &str = "WPRS_TEST_PANIC_BACKTRACE_CHILD";
const LOG_FILE_ENV: &str = "WPRS_TEST_PANIC_BACKTRACE_LOG_FILE";
const PANIC_SENTINEL: &str = "wprs intentional panic backtrace test sentinel";
const BUFFERED_INFO_SENTINEL: &str = "wprs buffered info line before panic";

struct TempLogFile {
    path: PathBuf,
}

impl TempLogFile {
    fn new(tag: &str) -> Self {
        Self {
            path: env::temp_dir().join(format!("wprs-panic-backtrace-{tag}-{}.log", process::id())),
        }
    }
}

impl Drop for TempLogFile {
    fn drop(&mut self) {
        // Best-effort cleanup of the temporary test log file on teardown.
        let _ = fs::remove_file(&self.path);
    }
}

#[inline(always)]
fn inlined_panic_leaf(trigger: bool) {
    if trigger {
        panic!("{PANIC_SENTINEL}");
    }
}

#[inline(never)]
fn outer_panic_frame(trigger: bool) {
    inlined_panic_leaf(trigger);
    hint::black_box(trigger);
}

fn spawn_child(test_name: &str, rust_backtrace: Option<&str>, log_file: Option<&Path>) -> Output {
    let exe = env::current_exe().expect("Failed to locate current test executable.");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test_name, "--nocapture"])
        .env(CHILD_MODE_ENV, "1");
    match rust_backtrace {
        Some(value) => {
            cmd.env("RUST_BACKTRACE", value);
        },
        None => {
            cmd.env_remove("RUST_BACKTRACE");
        },
    }
    match log_file {
        Some(path) => {
            cmd.env(LOG_FILE_ENV, path);
        },
        None => {
            cmd.env_remove(LOG_FILE_ENV);
        },
    }
    cmd.output()
        .expect("Failed to spawn panic test subprocess.")
}

fn assert_symbolized_backtrace(text: &str, stream_name: &str) {
    assert!(
        text.contains("panic!:"),
        "Expected `panic!:` header in {stream_name}:\n{text}",
    );
    assert_eq!(
        text.matches(PANIC_SENTINEL).count(),
        1,
        "Expected panic sentinel once in {stream_name}:\n{text}",
    );
    assert_eq!(
        text.matches("stack backtrace:").count(),
        1,
        "Expected `stack backtrace:` once in {stream_name}:\n{text}",
    );
    assert!(
        !text.contains("disabled backtrace"),
        "Unexpected `disabled backtrace` in {stream_name}:\n{text}",
    );
    assert!(
        text.contains("outer_panic_frame"),
        "Expected demangled `outer_panic_frame` in {stream_name}:\n{text}",
    );
    assert!(
        text.contains("inlined_panic_leaf"),
        "Expected inlined `inlined_panic_leaf` frame in {stream_name}:\n{text}",
    );
    let has_source_line = text.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("at ") && trimmed.contains("panic_backtrace.rs:")
    });
    assert!(
        has_source_line,
        "Expected `at ...panic_backtrace.rs:<line>` frame in {stream_name}:\n{text}",
    );
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::hint;
    use std::path::PathBuf;

    use tracing::Level;
    use tracing::level_filters::LevelFilter;
    use wprs_protocol::utils;

    use super::BUFFERED_INFO_SENTINEL;
    use super::CHILD_MODE_ENV;
    use super::LOG_FILE_ENV;
    use super::PANIC_SENTINEL;
    use super::TempLogFile;
    use super::assert_symbolized_backtrace;
    use super::outer_panic_frame;
    use super::spawn_child;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn exit_on_thread_panic_captures_symbolized_backtrace_when_env_unset() {
        if env::var_os(CHILD_MODE_ENV).is_some() {
            utils::exit_on_thread_panic();
            outer_panic_frame(hint::black_box(true));
            return;
        }

        let output = spawn_child(
            "tests::exit_on_thread_panic_captures_symbolized_backtrace_when_env_unset",
            None,
            None,
        );
        assert_eq!(
            output.status.code(),
            Some(1),
            "Expected exit code 1, got {:?}.\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_symbolized_backtrace(&stderr, "stderr");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn exit_on_thread_panic_respects_rust_backtrace_zero() {
        if env::var_os(CHILD_MODE_ENV).is_some() {
            utils::exit_on_thread_panic();
            outer_panic_frame(hint::black_box(true));
            return;
        }

        let output = spawn_child(
            "tests::exit_on_thread_panic_respects_rust_backtrace_zero",
            Some("0"),
            None,
        );
        assert_eq!(
            output.status.code(),
            Some(1),
            "Expected exit code 1, got {:?}.\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("panic!:"),
            "Expected `panic!:` header in stderr:\n{stderr}",
        );
        assert_eq!(
            stderr.matches(PANIC_SENTINEL).count(),
            1,
            "Expected panic sentinel once in stderr:\n{stderr}",
        );
        assert!(
            !stderr.contains("disabled backtrace"),
            "Unexpected `disabled backtrace` in stderr:\n{stderr}",
        );
        assert!(
            !stderr.contains("stack backtrace:"),
            "Expected no backtrace header when RUST_BACKTRACE=0:\n{stderr}",
        );
        assert!(
            !stderr.contains("outer_panic_frame"),
            "Expected no captured frames when RUST_BACKTRACE=0:\n{stderr}",
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn exit_on_thread_panic_with_tracing_and_rust_backtrace_one_prints_once() {
        if env::var_os(CHILD_MODE_ENV).is_some() {
            let log_path = env::var_os(LOG_FILE_ENV)
                .expect("Missing log file path in child test environment.");
            let _log_guard = utils::configure_tracing(Level::INFO, Some(log_path), Level::TRACE)
                .expect("Failed to configure tracing in child test.");
            utils::exit_on_thread_panic();
            outer_panic_frame(hint::black_box(true));
            return;
        }

        let temp_log = TempLogFile::new("tracing");
        let output = spawn_child(
            "tests::exit_on_thread_panic_with_tracing_and_rust_backtrace_one_prints_once",
            Some("1"),
            Some(&temp_log.path),
        );
        assert_eq!(
            output.status.code(),
            Some(1),
            "Expected exit code 1, got {:?}.\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_symbolized_backtrace(&stderr, "stderr");

        let log_contents =
            fs::read_to_string(&temp_log.path).expect("Failed to read child tracing log file.");
        assert_symbolized_backtrace(&log_contents, "log file");
        assert!(
            !log_contents.contains("\x1b["),
            "Expected no ANSI escape sequences in log file:\n{log_contents}",
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn exit_on_thread_panic_flushes_buffered_info_before_exit() {
        if env::var_os(CHILD_MODE_ENV).is_some() {
            let log_path = env::var_os(LOG_FILE_ENV)
                .expect("Missing log file path in child test environment.");
            let _log_guard = utils::configure_tracing(Level::WARN, Some(log_path), Level::INFO)
                .expect("Failed to configure tracing in child test.");
            #[cfg(not(feature = "tracy"))]
            assert_eq!(LevelFilter::current(), LevelFilter::INFO);
            #[cfg(feature = "tracy")]
            assert_eq!(LevelFilter::current(), LevelFilter::TRACE);
            utils::exit_on_thread_panic();
            tracing::info!("{BUFFERED_INFO_SENTINEL}");
            outer_panic_frame(hint::black_box(true));
            return;
        }

        let temp_log = TempLogFile::new("buffered-info");
        let output = spawn_child(
            "tests::exit_on_thread_panic_flushes_buffered_info_before_exit",
            Some("1"),
            Some(&temp_log.path),
        );
        assert_eq!(
            output.status.code(),
            Some(1),
            "Expected exit code 1, got {:?}.\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains(BUFFERED_INFO_SENTINEL),
            "Expected stderr at WARN to filter out INFO sentinel:\n{stderr}",
        );
        assert_symbolized_backtrace(&stderr, "stderr");

        let log_contents =
            fs::read_to_string(&temp_log.path).expect("Failed to read child tracing log file.");
        assert!(
            log_contents.contains(BUFFERED_INFO_SENTINEL),
            "Expected buffered INFO line to be flushed to log file before process::exit(1):\n{log_contents}",
        );
        assert_symbolized_backtrace(&log_contents, "log file");
        assert!(
            !log_contents.contains("\x1b["),
            "Expected no ANSI escape sequences in log file:\n{log_contents}",
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn configure_tracing_without_log_file_caps_global_max_level_to_stderr() {
        if env::var_os(CHILD_MODE_ENV).is_some() {
            let _log_guard = utils::configure_tracing(Level::INFO, None::<PathBuf>, Level::TRACE)
                .expect("Failed to configure tracing in child test.");
            #[cfg(not(feature = "tracy"))]
            assert_eq!(LevelFilter::current(), LevelFilter::INFO);
            #[cfg(feature = "tracy")]
            assert_eq!(LevelFilter::current(), LevelFilter::TRACE);
            return;
        }

        let output = spawn_child(
            "tests::configure_tracing_without_log_file_caps_global_max_level_to_stderr",
            None,
            None,
        );
        assert!(
            output.status.success(),
            "Expected child process to succeed, got {:?}.\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

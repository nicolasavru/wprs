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

//! Kani bounded model-checking proofs for log-target validation and level
//! filter round-tripping in `utils.rs`.

use tracing_subscriber::filter::LevelFilter;

use super::is_valid_log_target;
use super::level_filter_str;
use super::parse_level_filter;

#[allow(dead_code)]
fn stub_backtrace_fmt(
    _: &std::backtrace::Backtrace,
    _: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    Ok(())
}

#[allow(dead_code)]
fn stub_fmt_format(_: std::fmt::Arguments<'_>) -> String {
    String::new()
}

#[allow(dead_code)]
fn stub_anyhow_drop(_: &mut anyhow::Error) {}

#[kani::proof]
#[kani::unwind(4)]
fn verify_is_valid_log_target_invariants() {
    let b0: u8 = kani::any();
    let b1: u8 = kani::any();
    kani::assume(matches!(b0, b'a' | b'-' | b':' | b'='));
    kani::assume(matches!(b1, b'a' | b'-' | b':' | b'='));
    let pair = [b0, b1];
    // SAFETY: `b0` and `b1` are valid ASCII bytes.
    let s = unsafe { std::str::from_utf8_unchecked(&pair) };

    let valid = is_valid_log_target(s);
    assert_eq!(
        valid,
        (b0 == b'a' || b1 == b'a') && (b0 == b'a' || b0 == b'-') && (b1 == b'a' || b1 == b'-')
    );
}

#[kani::proof]
fn verify_is_valid_log_target_segment_patterns() {
    match kani::any::<u8>() % 11 {
        0 => {
            assert!(!is_valid_log_target(""));
        },
        1 => {
            assert!(!is_valid_log_target("-"));
        },
        2 => {
            assert!(!is_valid_log_target("a::"));
        },
        3 => {
            assert!(!is_valid_log_target("::a"));
        },
        4 => {
            assert!(is_valid_log_target("a::b"));
        },
        5 => {
            assert!(!is_valid_log_target("a::-"));
        },
        6 => {
            assert!(!is_valid_log_target("a:::b"));
        },
        7 => {
            assert!(!is_valid_log_target("a::::b"));
        },
        8 => {
            assert!(is_valid_log_target("a-b::_c"));
        },
        9 => {
            assert!(!is_valid_log_target("a::b=c"));
        },
        _ => {
            assert!(!is_valid_log_target("a\n::b"));
        },
    }
}

#[kani::proof]
#[kani::unwind(8)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_level_filter_roundtrip() {
    let level = match kani::any::<u8>() % 6 {
        0 => LevelFilter::OFF,
        1 => LevelFilter::ERROR,
        2 => LevelFilter::WARN,
        3 => LevelFilter::INFO,
        4 => LevelFilter::DEBUG,
        _ => LevelFilter::TRACE,
    };
    let s = level_filter_str(level);
    assert_eq!(parse_level_filter(s).unwrap(), level);
}

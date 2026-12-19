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

use std::ffi::OsStr;
use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;

use super::*;

#[test]
fn parses_url_and_control_socket_precedence() {
    // 1. Bare URL uses default wprsd-ctrl.sock when env is unset or empty.
    let action = parse_cli_args(["https://example.com/hello"], None).unwrap();
    let CliAction::Open {
        control_socket,
        url,
    } = action
    else {
        panic!("expected CliAction::Open");
    };
    assert_eq!(url.as_str(), "https://example.com/hello");
    assert_eq!(
        control_socket.file_name(),
        Some(OsStr::new("wprsd-ctrl.sock"))
    );

    let action_empty_env = parse_cli_args(["https://example.com"], Some(OsString::new())).unwrap();
    let CliAction::Open {
        control_socket: default_sock,
        url: canonical_url,
    } = action_empty_env
    else {
        panic!("expected CliAction::Open");
    };
    assert_eq!(canonical_url.as_str(), "https://example.com/");
    assert_eq!(
        default_sock.file_name(),
        Some(OsStr::new("wprsd-ctrl.sock"))
    );

    // 2. WPRS_CONTROL_SOCKET overrides default.
    let action_env = parse_cli_args(
        ["--", "http://example.org:8080/a?b=1"],
        Some(OsString::from("/tmp/env-wprsd.sock")),
    )
    .unwrap();
    assert_eq!(
        action_env,
        CliAction::Open {
            control_socket: PathBuf::from("/tmp/env-wprsd.sock"),
            url: url_open::validate_open_url("http://example.org:8080/a?b=1").unwrap(),
        }
    );

    // 3. `--control-socket <PATH>` and `--control-socket=<PATH>` override env.
    let action_flag_sep = parse_cli_args(
        [
            "--control-socket",
            "/tmp/flag.sock",
            "https://example.com/path",
        ],
        Some(OsString::from("/tmp/env-wprsd.sock")),
    )
    .unwrap();
    assert_eq!(
        action_flag_sep,
        CliAction::Open {
            control_socket: PathBuf::from("/tmp/flag.sock"),
            url: url_open::validate_open_url("https://example.com/path").unwrap(),
        }
    );

    let action_flag_eq = parse_cli_args(
        [
            "--control-socket=/tmp/eq.sock",
            "--",
            "https://example.com/after-dd",
        ],
        Some(OsString::from("/tmp/env-wprsd.sock")),
    )
    .unwrap();
    assert_eq!(
        action_flag_eq,
        CliAction::Open {
            control_socket: PathBuf::from("/tmp/eq.sock"),
            url: url_open::validate_open_url("https://example.com/after-dd").unwrap(),
        }
    );
}

#[test]
fn help_flag_returns_help_unless_after_double_dash() {
    assert_eq!(parse_cli_args(["-h"], None).unwrap(), CliAction::Help);
    assert_eq!(parse_cli_args(["--help"], None).unwrap(), CliAction::Help);

    // After `--`, `--help` is treated as a positional URL and rejected.
    assert!(parse_cli_args(["--", "--help"], None).is_err());
    assert!(parse_cli_args(["--", "-h"], None).is_err());
}

#[test]
fn rejects_missing_extra_unknown_flags_and_invalid_urls() {
    // Missing URL.
    let empty: [&str; 0] = [];
    assert!(parse_cli_args(empty, None).is_err());
    assert!(parse_cli_args(["--"], None).is_err());

    // Extra positional argument.
    assert!(parse_cli_args(["https://a.example", "https://b.example"], None).is_err());
    assert!(parse_cli_args(["--", "https://a.example", "https://b.example"], None).is_err());

    // Missing or empty `--control-socket` value.
    assert!(parse_cli_args(["--control-socket"], None).is_err());
    assert!(parse_cli_args(["--control-socket", "", "https://example.com"], None).is_err());
    assert!(parse_cli_args(["--control-socket=", "https://example.com"], None).is_err());

    // Unknown options before `--`.
    let err = parse_cli_args(["--unknown", "https://example.com"], None).unwrap_err();
    assert!(err.to_string().contains("Unknown option"), "got: {err}");
    assert!(parse_cli_args(["-x", "https://example.com"], None).is_err());

    // Invalid URLs rejected at CLI boundary.
    for bad in [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@example.com/",
        "https://example.com/\n",
        "-https://example.com/",
    ] {
        assert!(
            parse_cli_args(["--", bad], None).is_err(),
            "expected CLI rejection for {bad:?}"
        );
    }

    // Non-UTF-8 URL rejected cleanly.
    let non_utf8 = OsString::from_vec(vec![b'h', b't', b't', b'p', 0xff]);
    let err = parse_cli_args([non_utf8], None).unwrap_err();
    assert!(err.to_string().contains("UTF-8"), "got: {err}");
}

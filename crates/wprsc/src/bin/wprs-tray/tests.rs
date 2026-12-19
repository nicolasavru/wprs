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

use std::path::PathBuf;
use std::time::Duration;

use tracing::Level;
use wprs_protocol::args::SerializableLevel;

use super::*;

#[test]
fn parses_defaults_and_overrides() {
    let defaults = parse_cli_args_from::<[&str; 0], &str>([]).unwrap();
    assert!(!defaults.build_info);
    assert_eq!(defaults.poll_interval_ms, 2000);
    assert_eq!(defaults.sessions_dir, None);
    assert_eq!(defaults.wprs_bin, PathBuf::from("wprs"));
    assert_eq!(defaults.bus_name, None);
    assert_eq!(defaults.stderr_log_level, SerializableLevel(Level::INFO));
    assert_eq!(defaults.file_log_level, SerializableLevel(Level::TRACE));
    assert_eq!(defaults.log_file, None);

    let custom = parse_cli_args_from([
        "--poll-interval-ms",
        "250",
        "--sessions-dir",
        "/tmp/custom-sessions",
        "--wprs-bin",
        "/usr/local/bin/wprs",
        "--bus-name",
        "org.kde.StatusNotifierItem-test-1",
        "--stderr-log-level",
        "debug",
        "--file-log-level",
        "warn",
        "--log-file",
        "/tmp/wprs-tray.log",
        "--build-info",
    ])
    .unwrap();
    assert!(custom.build_info);
    assert_eq!(custom.poll_interval_ms, 250);
    assert_eq!(
        custom.sessions_dir,
        Some(PathBuf::from("/tmp/custom-sessions"))
    );
    assert_eq!(custom.wprs_bin, PathBuf::from("/usr/local/bin/wprs"));
    assert_eq!(
        custom.bus_name.as_deref(),
        Some("org.kde.StatusNotifierItem-test-1")
    );
    assert_eq!(custom.stderr_log_level, SerializableLevel(Level::DEBUG));
    assert_eq!(custom.file_log_level, SerializableLevel(Level::WARN));
    assert_eq!(custom.log_file, Some(PathBuf::from("/tmp/wprs-tray.log")));

    let svc_cfg = build_service_config(&custom);
    assert_eq!(svc_cfg.sessions_dir, PathBuf::from("/tmp/custom-sessions"));
    assert_eq!(svc_cfg.poll_interval, Duration::from_millis(250));
    assert_eq!(svc_cfg.wprs_bin, PathBuf::from("/usr/local/bin/wprs"));
    assert_eq!(
        svc_cfg.bus_name.as_deref(),
        Some("org.kde.StatusNotifierItem-test-1")
    );
}

#[test]
fn rejects_invalid_poll_interval_and_empty_bus_name() {
    for bad in ["0", "249", "-1", "abc"] {
        assert!(
            parse_cli_args_from(["--poll-interval-ms", bad]).is_err(),
            "expected rejection for --poll-interval-ms {bad:?}"
        );
    }
    assert!(parse_cli_args_from(["--bus-name", ""]).is_err());
    assert!(parse_cli_args_from(["--bus-name", "   "]).is_err());
    assert!(parse_cli_args_from(["--unknown-flag"]).is_err());
}

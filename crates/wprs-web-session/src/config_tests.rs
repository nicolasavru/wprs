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

use super::*;

fn parse_args(args: &[&str]) -> SessionHelperConfig {
    cli_parser().run_inner(args).unwrap()
}

#[test]
fn cli_defaults_and_forwarding_flags_parse_cleanly() {
    let cfg = parse_args(&[]);
    assert_eq!(cfg.session_leader_fd, None);
    assert_eq!(cfg.socket, PathBuf::from(DEFAULT_SESSION_SOCKET));
    assert_eq!(cfg.pam_service, DEFAULT_PAM_SERVICE);
    assert_eq!(cfg.min_uid, DEFAULT_MIN_UID);
    assert!(!cfg.allow_root);
    assert_eq!(cfg.max_sessions, DEFAULT_MAX_SESSIONS);
    assert_eq!(cfg.max_sessions_per_user, DEFAULT_MAX_SESSIONS_PER_USER);
    assert_eq!(cfg.session_ttl_secs, DEFAULT_SESSION_TTL_SECS);
    assert_eq!(DEFAULT_SESSION_TTL_SECS, 86_400);
    assert_eq!(cfg.proxy_bin, PathBuf::from(DEFAULT_PROXY_BIN));
    assert!(cfg.validate().is_ok());

    let leader = parse_args(&["--session-leader-fd", "5"]);
    assert_eq!(leader.session_leader_fd, Some(5));
    assert!(leader.validate().is_ok());

    let custom = parse_args(&[
        "--socket",
        "/tmp/test.sock",
        "--allowed-peer-uid",
        "999",
        "--allowed-peer-gid",
        "998",
        "--min-uid",
        "500",
        "--max-sessions",
        "16",
        "--max-sessions-per-user",
        "2",
        "--session-ttl-secs",
        "3600",
        "--auto-start-desktop",
        "--allow-de",
        "sway",
        "--allow-app",
        "foot",
        "--app-desktop-dirs",
        "/usr/share/applications",
        "--wprs-socket",
        "/run/user/{uid}/wprs.sock",
        "--wprs-ctrl-socket",
        "/run/user/{uid}/wprsd-ctrl.sock",
        "--audio-socket",
        "/run/user/{uid}/audiofwd.sock",
    ]);
    assert!(custom.validate().is_ok());
    assert_eq!(custom.allowed_peer_uid, Some(999));
    assert_eq!(custom.allowed_peer_gid, Some(998));
    assert_eq!(custom.allow_de, vec!["sway"]);
    assert_eq!(custom.allow_desktop_app, vec!["foot"]);
    assert!(custom.auto_start_desktop);
}

#[test]
fn config_validation_rejects_invalid_limits_and_conflicts() {
    assert!(
        parse_args(&["--session-leader-fd", "2"])
            .validate()
            .is_err()
    );
    assert!(
        parse_args(&[
            "--allowed-peer-user",
            "wprs-web",
            "--allowed-peer-uid",
            "100"
        ])
        .validate()
        .is_err()
    );
    assert!(parse_args(&["--max-sessions", "0"]).validate().is_err());
    assert!(
        parse_args(&["--max-sessions-per-user", "0"])
            .validate()
            .is_err()
    );
    assert!(
        parse_args(&["--max-sessions", "2", "--max-sessions-per-user", "3"])
            .validate()
            .is_err()
    );
    assert!(parse_args(&["--session-ttl-secs", "0"]).validate().is_err());
    assert!(parse_args(&["--allow-de", "not-a-de"]).validate().is_err());
    assert!(
        parse_args(&["--desktop-service", "../evil.service"])
            .validate()
            .is_err()
    );
}

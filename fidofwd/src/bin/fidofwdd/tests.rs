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

#[test]
fn parse_octal_mode_accepts_valid_and_rejects_invalid() {
    assert_eq!(parse_octal_mode("0666").unwrap(), 0o666);
    assert_eq!(parse_octal_mode("600").unwrap(), 0o600);
    assert_eq!(parse_octal_mode("0o660").unwrap(), 0o660);
    assert!(parse_octal_mode("0888").is_err());
    assert!(parse_octal_mode("1777").is_err());
    assert!(parse_octal_mode("abc").is_err());
}

#[test]
fn cli_args_parse_defaults_and_overrides() {
    let default_args = Args::try_parse_from(["fidofwdd"]).unwrap();
    assert_eq!(default_args.socket, PathBuf::from(DEFAULT_SOCKET_PATH));
    assert_eq!(default_args.socket_mode, 0o666);
    assert_eq!(default_args.max_sessions, MAX_CONCURRENT_SESSIONS);
    assert_eq!(default_args.max_sessions_per_uid, MAX_SESSIONS_PER_UID);

    let custom = Args::try_parse_from([
        "fidofwdd",
        "--socket",
        "/tmp/custom.sock",
        "--socket-mode",
        "0600",
        "--max-sessions",
        "8",
        "--max-sessions-per-uid",
        "2",
        "--log-level",
        "debug",
    ])
    .unwrap();
    assert_eq!(custom.socket, PathBuf::from("/tmp/custom.sock"));
    assert_eq!(custom.socket_mode, 0o600);
    assert_eq!(custom.max_sessions, 8);
    assert_eq!(custom.max_sessions_per_uid, 2);
    assert_eq!(custom.log_level, "debug");
}

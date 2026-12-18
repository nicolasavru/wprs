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
fn cli_args_parse_defaults_and_options() {
    let defaults = Args::try_parse_from(["fidofwd"]).unwrap();
    assert_eq!(defaults.socket, PathBuf::from(DEFAULT_SOCKET_PATH));
    assert!(!defaults.no_prompt);
    assert_eq!(defaults.prompt_delay_ms, 0);
    assert_eq!(defaults.device_path, None);
    assert!(!defaults.allow_client_pin);
    assert!(!defaults.allow_admin_commands);
    assert!(!defaults.no_reconnect);
    assert_eq!(defaults.log_level, "info");

    let custom = Args::try_parse_from([
        "fidofwd",
        "--socket",
        "/tmp/fido.sock",
        "--no-prompt",
        "--prompt-delay-ms",
        "150",
        "--device-path",
        "/dev/hidraw4",
        "--allow-client-pin",
        "--allow-admin-commands",
        "--no-reconnect",
        "--log-level",
        "debug",
    ])
    .unwrap();
    assert_eq!(custom.socket, PathBuf::from("/tmp/fido.sock"));
    assert!(custom.no_prompt);
    assert_eq!(custom.prompt_delay_ms, 150);
    assert_eq!(custom.device_path.as_deref(), Some("/dev/hidraw4"));
    assert!(custom.allow_client_pin);
    assert!(custom.allow_admin_commands);
    assert!(custom.no_reconnect);
    assert_eq!(custom.log_level, "debug");
}

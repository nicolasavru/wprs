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

use clap::CommandFactory;

use super::*;

#[test]
fn parses_default_args() {
    let args = Args::try_parse_from(["shellfwdd"]).unwrap();
    assert!(args.socket.is_none());
    assert!(args.dbus_address.is_none());
    assert!(args.tray);
    assert!(args.theme);
    assert!(args.fontconfig_overlay.is_none());
    assert_eq!(args.log_level, "info");

    let fc_arg = Args::command()
        .get_arguments()
        .find(|arg| arg.get_id() == "fontconfig_overlay")
        .expect("fontconfig_overlay argument exists")
        .clone();
    assert_eq!(
        fc_arg.get_env().and_then(|v| v.to_str()),
        Some("SHELLFWD_FONTCONFIG_OVERLAY"),
    );
}

#[test]
fn parses_explicit_socket_dbus_tray_theme_fontconfig_and_log_level() {
    let args = Args::try_parse_from([
        "shellfwdd",
        "--socket",
        "/tmp/custom-shellfwd.sock",
        "--dbus-address",
        "unix:path=/tmp/test-bus.sock",
        "--tray=false",
        "--theme=false",
        "--fontconfig-overlay",
        "/run/user/1000/wprs/fonts.conf",
        "--log-level",
        "debug",
    ])
    .unwrap();
    assert_eq!(
        args.socket.as_deref(),
        Some(std::path::Path::new("/tmp/custom-shellfwd.sock")),
    );
    assert_eq!(
        args.dbus_address.as_deref(),
        Some("unix:path=/tmp/test-bus.sock"),
    );
    assert!(!args.tray);
    assert!(!args.theme);
    assert_eq!(
        args.fontconfig_overlay.as_deref(),
        Some(std::path::Path::new("/run/user/1000/wprs/fonts.conf")),
    );
    assert_eq!(args.log_level, "debug");

    let bare_flags = Args::try_parse_from(["shellfwdd", "--tray", "--theme"]).unwrap();
    assert!(bare_flags.tray);
    assert!(bare_flags.theme);
}

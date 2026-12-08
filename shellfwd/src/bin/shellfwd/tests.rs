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
    let args = Args::try_parse_from(["shellfwd"]).unwrap();
    assert!(args.socket.is_none());
    assert!(args.dbus_address.is_none());
    assert!(args.prefix.is_none());
    assert!(!args.tray);
    assert!(args.theme);
    assert!(args.reconnect);
    assert_eq!(args.log_level, "info");

    let tray_arg = Args::command()
        .get_arguments()
        .find(|arg| arg.get_id() == "tray")
        .expect("tray argument exists")
        .clone();
    assert_eq!(
        tray_arg.get_env().and_then(|v| v.to_str()),
        Some("SHELLFWD_TRAY"),
    );

    let theme_arg = Args::command()
        .get_arguments()
        .find(|arg| arg.get_id() == "theme")
        .expect("theme argument exists")
        .clone();
    assert_eq!(
        theme_arg.get_env().and_then(|v| v.to_str()),
        Some("SHELLFWD_THEME"),
    );
}

#[test]
fn parses_explicit_flags_and_rejects_invalid_prefix() {
    let args = Args::try_parse_from([
        "shellfwd",
        "--socket",
        "/tmp/shellfwd.sock",
        "--dbus-address",
        "unix:path=/tmp/local-bus.sock",
        "--prefix",
        "[dev] ",
        "--tray",
        "--theme=false",
        "--reconnect=false",
        "--log-level=debug",
    ])
    .unwrap();
    assert_eq!(
        args.socket.as_deref(),
        Some(std::path::Path::new("/tmp/shellfwd.sock")),
    );
    assert_eq!(
        args.dbus_address.as_deref(),
        Some("unix:path=/tmp/local-bus.sock"),
    );
    assert_eq!(args.prefix.as_deref(), Some("[dev] "));
    assert!(args.tray);
    assert!(!args.theme);
    assert!(!args.reconnect);
    assert_eq!(args.log_level, "debug");

    let tray_false = Args::try_parse_from(["shellfwd", "--tray=false"]).unwrap();
    assert!(!tray_false.tray);
    let tray_true = Args::try_parse_from(["shellfwd", "--tray=true"]).unwrap();
    assert!(tray_true.tray);
    let theme_bare = Args::try_parse_from(["shellfwd", "--theme"]).unwrap();
    assert!(theme_bare.theme);
    let theme_true = Args::try_parse_from(["shellfwd", "--theme=true"]).unwrap();
    assert!(theme_true.theme);

    assert!(Args::try_parse_from(["shellfwd", "--prefix", "bad\nprefix"]).is_err());
    assert!(Args::try_parse_from(["shellfwd", "--prefix", &"x".repeat(65)]).is_err());
}

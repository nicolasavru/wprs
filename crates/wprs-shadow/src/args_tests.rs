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

use std::num::NonZeroU32;
use std::path::PathBuf;

use tracing::Level;

use super::*;

#[test]
fn defaults_match_spec() {
    let args = parser()
        .run_inner(&[] as &[&str])
        .expect("empty args parse");
    assert_eq!(args.wayland_display, None);
    assert_eq!(args.restore_token_file, None);
    assert!(!args.no_restore_token);
    assert!(!args.reset_token);
    assert!(!args.no_interactive);
    assert_eq!(args.cursor_mode, CursorMode::Metadata);
    assert_eq!(args.fixed_fps, None);
    assert!(!args.no_input);
    assert!(!args.clipboard);
    assert!(!args.allow_cross_gpu_dmabuf);
    assert_eq!(args.session_desktop, None);
    assert_eq!(args.log_level, Level::INFO);
}

#[test]
fn parses_all_flags_and_aliases() {
    let args = parser()
        .run_inner(
            &[
                "--wayland-display",
                "wprs-0",
                "--restore-token-file",
                "/tmp/custom.token",
                "--no-restore-token",
                "--reset-token",
                "--no-interactive",
                "--cursor-mode",
                "embedded",
                "--fixed-fps",
                "60",
                "--no-input",
                "--enable-clipboard",
                "--allow-cross-gpu-dmabuf",
                "--session-desktop",
                "KDE",
                "--log-level",
                "debug",
            ][..],
        )
        .expect("full args parse");

    assert_eq!(args.wayland_display.as_deref(), Some("wprs-0"));
    assert_eq!(
        args.restore_token_file,
        Some(PathBuf::from("/tmp/custom.token"))
    );
    assert!(args.no_restore_token);
    assert!(args.reset_token);
    assert!(args.no_interactive);
    assert_eq!(args.cursor_mode, CursorMode::Embedded);
    assert_eq!(args.fixed_fps, NonZeroU32::new(60));
    assert!(args.no_input);
    assert!(args.clipboard);
    assert!(args.allow_cross_gpu_dmabuf);
    assert_eq!(args.session_desktop.as_deref(), Some("KDE"));
    assert_eq!(args.log_level, Level::DEBUG);
}

#[test]
fn cursor_mode_values_and_roundtrip() {
    for (mode, portal_val, text) in [
        (CursorMode::Hidden, 1, "hidden"),
        (CursorMode::Embedded, 2, "embedded"),
        (CursorMode::Metadata, 4, "metadata"),
    ] {
        assert_eq!(mode.portal_value(), portal_val);
        assert_eq!(mode.to_string(), text);
        assert_eq!(text.parse::<CursorMode>(), Ok(mode));
        assert_eq!(text.to_ascii_uppercase().parse::<CursorMode>(), Ok(mode));
    }
    assert!("bogus".parse::<CursorMode>().is_err());
}

#[test]
fn rejects_empty_strings_and_zero_fps() {
    assert!(parser().run_inner(&["--wayland-display", ""][..]).is_err());
    assert!(parser().run_inner(&["--session-desktop", ""][..]).is_err());
    assert!(parser().run_inner(&["--fixed-fps", "0"][..]).is_err());
    assert!(
        parser()
            .run_inner(&["--cursor-mode", "unknown"][..])
            .is_err()
    );
}

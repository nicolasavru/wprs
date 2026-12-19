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

//! Command-line configuration and `bpaf` parser for `wprs-shadow`.

#![forbid(unsafe_code)]

use std::fmt;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::str::FromStr;

use bpaf::OptionParser;
use bpaf::Parser;
use bpaf::construct;
use tracing::Level;

#[cfg(test)]
#[path = "args_tests.rs"]
mod tests;

/// Cursor delivery mode requested from `org.freedesktop.portal.ScreenCast`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CursorMode {
    /// Hide the remote cursor completely (`ScreenCast` `cursor_mode = 1`).
    Hidden,
    /// Composite the remote cursor into the captured video frames (`cursor_mode = 2`).
    Embedded,
    /// Receive cursor position and bitmap in `SPA_META_Cursor` metadata (`cursor_mode = 4`).
    #[default]
    Metadata,
}

impl CursorMode {
    /// Returns the `org.freedesktop.portal.ScreenCast` bitmask value.
    pub const fn portal_value(self) -> u32 {
        match self {
            Self::Hidden => 1,
            Self::Embedded => 2,
            Self::Metadata => 4,
        }
    }
}

impl fmt::Display for CursorMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Hidden => "hidden",
            Self::Embedded => "embedded",
            Self::Metadata => "metadata",
        };
        f.write_str(name)
    }
}

impl FromStr for CursorMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "metadata" => Ok(Self::Metadata),
            "embedded" => Ok(Self::Embedded),
            "hidden" => Ok(Self::Hidden),
            _ => Err(format!(
                "Invalid cursor mode {s:?}: expected one of metadata, embedded, or hidden.",
            )),
        }
    }
}

/// Parsed runtime options for `wprs-shadow`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Args {
    /// Target Wayland display name or absolute socket path (defaults to `$WAYLAND_DISPLAY`).
    pub wayland_display: Option<String>,
    /// Override path for the per-desktop portal `restore_token` file.
    pub restore_token_file: Option<PathBuf>,
    /// Disable loading and persisting the portal `restore_token`.
    pub no_restore_token: bool,
    /// Delete any stored portal `restore_token` before starting a new session.
    pub reset_token: bool,
    /// Fail immediately instead of opening a consent dialog when no valid token exists.
    pub no_interactive: bool,
    /// Cursor mode negotiated with `org.freedesktop.portal.ScreenCast`.
    pub cursor_mode: CursorMode,
    /// Optional fixed capture framerate (`N/1`) overriding the variable `0/1` default.
    pub fixed_fps: Option<NonZeroU32>,
    /// Open a read-only `ScreenCast` session without `RemoteDesktop` input or EIS.
    pub no_input: bool,
    /// Request `org.freedesktop.portal.Clipboard` on `RemoteDesktop` sessions (default off).
    pub clipboard: bool,
    /// Allow forwarding tiled DMA-BUFs across different GPUs.
    pub allow_cross_gpu_dmabuf: bool,
    /// Override `XDG_SESSION_DESKTOP` used to scope the default token filename.
    pub session_desktop: Option<String>,
    /// Minimum stderr tracing log level.
    pub log_level: Level,
}

fn parse_non_empty(flag: &'static str) -> impl Fn(String) -> Result<String, String> {
    move |value| {
        if value.is_empty() {
            Err(format!("--{flag} must not be empty."))
        } else {
            Ok(value)
        }
    }
}

/// Builds the `bpaf` [`OptionParser`] for `wprs-shadow`.
pub fn parser() -> OptionParser<Args> {
    let wayland_display = bpaf::long("wayland-display")
        .argument::<String>("NAME")
        .help("Wayland display socket name or path to connect to (defaults to $WAYLAND_DISPLAY).")
        .parse(parse_non_empty("wayland-display"))
        .optional();
    let restore_token_file = bpaf::long("restore-token-file")
        .argument::<PathBuf>("PATH")
        .help("Override path for the persistent portal restore_token file.")
        .optional();
    let no_restore_token = bpaf::long("no-restore-token")
        .help("Do not read or save a portal restore_token.")
        .switch();
    let reset_token = bpaf::long("reset-token")
        .help("Remove any saved portal restore_token before requesting a new session.")
        .switch();
    let no_interactive = bpaf::long("no-interactive")
        .help("Fail instead of prompting interactively when no valid restore_token exists.")
        .switch();
    let cursor_mode = bpaf::long("cursor-mode")
        .argument::<CursorMode>("MODE")
        .help("Cursor delivery mode: metadata, embedded, or hidden (default: metadata).")
        .fallback(CursorMode::Metadata);
    let fixed_fps = bpaf::long("fixed-fps")
        .argument::<NonZeroU32>("FPS")
        .help("Request a fixed N/1 capture framerate instead of variable 0/1 (workaround for KWin 6.7 half-speed animations).")
        .optional();
    let no_input = bpaf::long("no-input")
        .help("Capture read-only via ScreenCast without RemoteDesktop input or EIS.")
        .switch();
    let clipboard = bpaf::long("clipboard")
        .long("enable-clipboard")
        .help("Request org.freedesktop.portal.Clipboard on RemoteDesktop sessions (default: off).")
        .switch();
    let allow_cross_gpu_dmabuf = bpaf::long("allow-cross-gpu-dmabuf")
        .help("Allow forwarding tiled DMA-BUFs across different PCI GPUs (default: false).")
        .switch();
    let session_desktop = bpaf::long("session-desktop")
        .argument::<String>("NAME")
        .help("Override XDG_SESSION_DESKTOP for scoping the default restore_token filename.")
        .parse(parse_non_empty("session-desktop"))
        .optional();
    let log_level = bpaf::long("log-level")
        .argument::<Level>("LEVEL")
        .help("Stderr log level: error, warn, info, debug, or trace (default: info).")
        .fallback(Level::INFO);

    construct!(Args {
        wayland_display,
        restore_token_file,
        no_restore_token,
        reset_token,
        no_interactive,
        cursor_mode,
        fixed_fps,
        no_input,
        clipboard,
        allow_cross_gpu_dmabuf,
        session_desktop,
        log_level,
    })
    .to_options()
    .descr("Shadow a live Wayland desktop session into wprsd via xdg-desktop-portal, PipeWire, and EIS.")
}

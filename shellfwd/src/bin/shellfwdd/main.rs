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

//! Remote desktop shell forwarding daemon (`shellfwdd`) claiming
//! `org.freedesktop.Notifications` (and optionally
//! `org.kde.StatusNotifierWatcher` and `org.freedesktop.portal.Desktop` /
//! `org.freedesktop.portal.Settings`) on the remote session D-Bus and relaying
//! notifications, system-tray state, and desktop appearance/font settings over
//! a Unix stream socket with 0% idle CPU while detached.

use std::os::fd::AsFd;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use clap::ArgAction;
use clap::Parser;
use nix::sys::signal::SigSet;
use nix::sys::signal::Signal;
use nix::sys::signalfd::SfdFlags;
use nix::sys::signalfd::SignalFd;
use shellfwd::dbus::ZbusRemoteNotifications;
use shellfwd::fontconfig::FontconfigOverlayWriter;
use shellfwd::protocol::CAP_THEME;
use shellfwd::protocol::CAP_TRAY;
use shellfwd::server::ServerConfig;
use shellfwd::server::run_server;
use shellfwd::systemd::adopt_systemd_socket;
use shellfwd::systemd::bind_unix_socket;
use shellfwd::systemd::default_socket_path;
use shellfwd::systemd::ensure_private_dir_0700;
use shellfwd::systemd::notify_ready;
use shellfwd::systemd::notify_stopping;
use shellfwd::theme_dbus::CompositeRemoteTheme;
use shellfwd::theme_dbus::ZbusRemoteTheme;
use shellfwd::tray_dbus::ZbusRemoteTray;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[cfg(test)]
mod tests;

const SOCKET_MODE: u32 = 0o600;

#[derive(Debug, Parser)]
#[command(
    name = "shellfwdd",
    version,
    about = "Remote desktop shell forwarding daemon (notifications, StatusNotifierItem tray, and desktop theme/font sync) over Unix stream sockets"
)]
struct Args {
    /// Unix socket path to bind when not running under systemd socket
    /// activation (defaults to `$XDG_RUNTIME_DIR/shellfwd.sock`).
    #[arg(long, env = "SHELLFWD_SOCKET")]
    socket: Option<PathBuf>,

    /// Optional explicit session D-Bus address (defaults to
    /// `$DBUS_SESSION_BUS_ADDRESS`).
    #[arg(long)]
    dbus_address: Option<String>,

    /// Claim `org.kde.StatusNotifierWatcher` and proxy remote system-tray items
    /// (`true` by default; degrades cleanly to notifications-only if another
    /// watcher owns the bus name).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    tray: bool,

    /// Claim `org.freedesktop.portal.Desktop` and serve
    /// `org.freedesktop.portal.Settings` for synced desktop appearance,
    /// interface, and font settings (`true` by default; degrades cleanly if an
    /// existing or activatable `xdg-desktop-portal` is present).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    theme: bool,

    /// Optional path inside a private `0700` session directory where
    /// `shellfwdd` atomically writes a per-session `FONTCONFIG_FILE` XML
    /// overlay reflecting synced font hinting, antialiasing, RGBA order, and
    /// LCD filter preferences.
    #[arg(long, env = "SHELLFWD_FONTCONFIG_OVERLAY")]
    fontconfig_overlay: Option<PathBuf>,

    /// Log level filter (error, warn, info, debug, trace).
    #[arg(long, default_value = "info")]
    log_level: String,
}

fn init_logging(log_level: &str) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(log_level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

fn setup_shutdown_signalfd() -> Result<SignalFd> {
    let mut mask = SigSet::empty();
    mask.add(Signal::SIGINT);
    mask.add(Signal::SIGTERM);
    mask.thread_block()
        .context("Failed to block SIGINT/SIGTERM for signalfd handling.")?;
    SignalFd::with_flags(&mask, SfdFlags::SFD_NONBLOCK | SfdFlags::SFD_CLOEXEC)
        .context("Failed to create signalfd for SIGINT/SIGTERM.")
}

fn main() -> Result<()> {
    let args = Args::parse();
    init_logging(&args.log_level);

    // Adopt systemd socket-activated fd 3 FIRST on the initial single thread
    // before opening `signalfd` or connecting to D-Bus (`zbus` spawns helper
    // threads and opens sockets).
    //
    // SAFETY:
    // Operation: `adopt_systemd_socket()`.
    // Contract: Must be called at most once before any other code claims or
    // closes fd 3 (`SD_LISTEN_FDS_START`) when `LISTEN_PID` matches
    // `process::id()`.
    // Evidence: This is the sole call in `main()` on the initial single thread
    // before any additional fds are opened or background threads are spawned.
    let (listener, _socket_guard) = match unsafe { adopt_systemd_socket() }? {
        Some(listener) => {
            info!("Adopted systemd socket-activated listener on fd 3.");
            (listener, None)
        },
        None => {
            let (socket_path, enforce_private_parent) = match args.socket {
                Some(path) => (path, false),
                None => (default_socket_path(), true),
            };
            if enforce_private_parent && let Some(parent) = socket_path.parent() {
                ensure_private_dir_0700(parent)?;
            }
            let (listener, guard) = bind_unix_socket(&socket_path, SOCKET_MODE)?;
            info!(
                socket = %socket_path.display(),
                mode = format_args!("{SOCKET_MODE:04o}"),
                "Listening for shellfwd clients.",
            );
            (listener, Some(guard))
        },
    };

    // Block SIGINT/SIGTERM BEFORE connecting to D-Bus so `zbus` worker threads
    // inherit the blocked mask and signals always land on `signal_fd`.
    let signal_fd = setup_shutdown_signalfd()?;
    let mut bus = ZbusRemoteNotifications::connect(args.dbus_address.as_deref())?;
    info!("Claimed org.freedesktop.Notifications on remote session D-Bus.");

    let mut tray = if args.tray {
        ZbusRemoteTray::try_connect(args.dbus_address.as_deref())
    } else {
        info!("System-tray proxying disabled (--tray=false).");
        None
    };

    let portal_theme = if args.theme {
        ZbusRemoteTheme::try_connect(args.dbus_address.as_deref())
    } else {
        info!("Desktop theme portal service disabled (--theme=false).");
        None
    };

    let fontconfig_overlay = match args.fontconfig_overlay {
        Some(path) => {
            let writer = FontconfigOverlayWriter::new(path)?;
            info!(
                overlay = %writer.path().display(),
                "Initialized per-session Fontconfig overlay.",
            );
            Some(writer)
        },
        None => None,
    };

    let mut theme = CompositeRemoteTheme::new(portal_theme, fontconfig_overlay);

    let mut config = ServerConfig::default();
    if tray.is_some() {
        config.supported_capabilities |= CAP_TRAY;
    }
    if theme.is_active() {
        config.supported_capabilities |= CAP_THEME;
    }

    notify_ready();

    let res = run_server(
        listener,
        config,
        &mut bus,
        &mut tray,
        &mut theme,
        signal_fd.as_fd(),
    );
    notify_stopping();
    res
}

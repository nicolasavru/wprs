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

//! Local desktop shell forwarding client (`shellfwd`).

#![forbid(unsafe_code)]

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
use shellfwd::client::ClientConfig;
use shellfwd::client::run_client_with_resume;
use shellfwd::dbus::ZbusLocalNotifications;
use shellfwd::dbus::ZbusSleepMonitor;
use shellfwd::notifications::validate_prefix;
use shellfwd::systemd::default_socket_path;
use shellfwd::theme_dbus::ZbusLocalTheme;
use shellfwd::tray_dbus::ZbusLocalTray;
use tracing_subscriber::EnvFilter;

#[cfg(test)]
mod tests;

fn parse_prefix(raw: &str) -> Result<String, String> {
    validate_prefix(raw).map_err(|reason| format!("Invalid prefix {raw:?}: {reason}."))?;
    Ok(raw.to_string())
}

#[derive(Debug, Parser)]
#[command(
    name = "shellfwd",
    version,
    about = "Forward remote shellfwdd notifications, optional StatusNotifierItem tray icons, and desktop theme/font settings"
)]
struct Args {
    /// Unix socket path connected (locally or via SSH `-L`) to `shellfwdd`
    /// (defaults to `$XDG_RUNTIME_DIR/shellfwd.sock`).
    #[arg(short, long, env = "SHELLFWD_SOCKET")]
    socket: Option<PathBuf>,

    /// Optional explicit local session D-Bus address (defaults to
    /// `$DBUS_SESSION_BUS_ADDRESS`).
    #[arg(long)]
    dbus_address: Option<String>,

    /// Optional display prefix prepended to forwarded notification summaries
    /// and tray item titles/tooltips (for example `"[host] "`; disabled by
    /// default).
    #[arg(long, value_parser = parse_prefix)]
    prefix: Option<String>,

    /// Opt in to proxying remote `org.kde.StatusNotifierItem` /
    /// `com.canonical.dbusmenu` system-tray icons locally (`false` by default).
    #[arg(
        long,
        env = "SHELLFWD_TRAY",
        default_value_t = false,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    tray: bool,

    /// Sync local desktop appearance, interface, and font-rendering settings
    /// (`org.freedesktop.portal.Settings`) to `shellfwdd` (`true` by default).
    #[arg(
        long,
        env = "SHELLFWD_THEME",
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    theme: bool,

    /// Automatically reconnect with bounded backoff (`200ms..5s`) on disconnect.
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    reconnect: bool,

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

    let socket_path = args.socket.unwrap_or_else(default_socket_path);
    // Block SIGINT/SIGTERM BEFORE connecting to D-Bus so `zbus` helper threads
    // and our signal listener thread inherit the blocked mask.
    let signal_fd = setup_shutdown_signalfd()?;
    let mut bus = ZbusLocalNotifications::connect(args.dbus_address.as_deref())?;
    let mut tray = if args.tray {
        Some(ZbusLocalTray::connect(args.dbus_address.as_deref())?)
    } else {
        None
    };
    let mut theme = if args.theme {
        Some(ZbusLocalTheme::connect(args.dbus_address.as_deref())?)
    } else {
        None
    };
    let mut sleep_monitor = ZbusSleepMonitor::try_connect();

    let config = ClientConfig {
        prefix: args.prefix,
        reconnect: args.reconnect,
        tray: args.tray,
        theme: args.theme,
        ..ClientConfig::default()
    };

    run_client_with_resume(
        &socket_path,
        config,
        &mut bus,
        &mut tray,
        &mut theme,
        signal_fd.as_fd(),
        sleep_monitor.as_mut(),
    )
}

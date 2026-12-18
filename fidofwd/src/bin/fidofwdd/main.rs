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

//! Remote privileged helper daemon (`fidofwdd`) that creates isolated FIDO-only
//! `/dev/uhid` virtual security keys for authenticated Unix-socket peers.

use std::os::fd::AsFd;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use clap::Parser;
use fidofwd::server::MAX_CONCURRENT_SESSIONS;
use fidofwd::server::MAX_SESSIONS_PER_UID;
use fidofwd::server::ServerConfig;
use fidofwd::server::run_server;
use fidofwd::systemd::adopt_systemd_socket;
use fidofwd::systemd::bind_unix_socket;
use fidofwd::systemd::notify_ready;
#[cfg(target_os = "linux")]
use fidofwd::uhid::LinuxUhidFactory;
use nix::sys::signal::SigSet;
use nix::sys::signal::Signal;
use nix::sys::signalfd::SfdFlags;
use nix::sys::signalfd::SignalFd;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[cfg(test)]
mod tests;

const DEFAULT_SOCKET_PATH: &str = "/run/fidofwd/fidofwd.sock";

#[derive(Debug, Parser)]
#[command(
    name = "fidofwdd",
    version,
    about = "Remote FIDO2/CTAPHID UHID virtual security key daemon"
)]
struct Args {
    /// Unix socket path to bind when not running under systemd socket activation.
    #[arg(long, default_value = DEFAULT_SOCKET_PATH, env = "FIDOFWD_SOCKET")]
    socket: PathBuf,

    /// Octal file permissions applied to `--socket` when bound directly.
    #[arg(long, default_value = "0666", value_parser = parse_octal_mode)]
    socket_mode: u32,

    /// Maximum concurrent client sessions across all UIDs.
    #[arg(long, default_value_t = MAX_CONCURRENT_SESSIONS)]
    max_sessions: usize,

    /// Maximum concurrent client sessions for any single UID.
    #[arg(long, default_value_t = MAX_SESSIONS_PER_UID)]
    max_sessions_per_uid: usize,

    /// Log level filter (error, warn, info, debug, trace).
    #[arg(long, default_value = "info")]
    log_level: String,
}

fn parse_octal_mode(raw: &str) -> Result<u32, String> {
    let trimmed = raw.trim().strip_prefix("0o").unwrap_or(raw.trim());
    let mode = u32::from_str_radix(trimmed, 8)
        .map_err(|err| format!("Invalid octal socket mode {raw:?}: {err}."))?;
    if mode > 0o777 {
        return Err(format!(
            "Socket mode 0o{mode:o} exceeds 0o777 permission mask.",
        ));
    }
    Ok(mode)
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

    if args.max_sessions == 0 || args.max_sessions_per_uid == 0 {
        bail!("--max-sessions and --max-sessions-per-uid must be greater than zero.");
    }

    // Adopt systemd socket-activated fd 3 FIRST on the initial single thread
    // before opening `signalfd` or spawning worker threads.
    //
    // SAFETY:
    // Operation: `adopt_systemd_socket()`.
    // Contract: Must be called at most once before any other code claims or
    // closes fd 3 (`SD_LISTEN_FDS_START`).
    // Evidence: This is the sole call in `main()` on the initial single thread
    // before any additional fds are opened or worker threads are spawned.
    let (listener, _socket_guard) = match unsafe { adopt_systemd_socket() }? {
        Some(listener) => {
            info!("Adopted systemd socket-activated listener on fd 3.");
            (listener, None)
        },
        None => {
            let (listener, guard) = bind_unix_socket(&args.socket, args.socket_mode)?;
            info!(
                socket = %args.socket.display(),
                mode = format_args!("{:04o}", args.socket_mode),
                "Listening for fidofwd clients.",
            );
            (listener, Some(guard))
        },
    };

    // Block SIGINT/SIGTERM before spawning any worker threads so all child
    // threads inherit the blocked signal mask and signals route solely to
    // `signal_fd`.
    let signal_fd = setup_shutdown_signalfd()?;

    notify_ready();

    let config = ServerConfig {
        max_sessions: args.max_sessions,
        max_sessions_per_uid: args.max_sessions_per_uid,
    };

    #[cfg(target_os = "linux")]
    {
        let factory = Arc::new(LinuxUhidFactory::default());
        run_server(listener, config, factory, signal_fd.as_fd())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (listener, config, signal_fd);
        bail!("fidofwdd requires Linux /dev/uhid support.");
    }
}

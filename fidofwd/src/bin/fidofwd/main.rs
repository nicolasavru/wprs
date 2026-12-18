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

//! Local FIDO2/CTAPHID security key forwarder (`fidofwd`).

#![forbid(unsafe_code)]

use std::os::fd::AsFd;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use clap::Parser;
use fidofwd::client::ClientConfig;
use fidofwd::client::run_client;
use fidofwd::ctaphid::CommandPolicy;
use fidofwd::hid::HidApiBackend;
use fidofwd::prompt::NoopPromptController;
use fidofwd::prompt::WaylandPromptController;
use nix::sys::signal::SigSet;
use nix::sys::signal::Signal;
use nix::sys::signalfd::SfdFlags;
use nix::sys::signalfd::SignalFd;
use tracing_subscriber::EnvFilter;

#[cfg(test)]
mod tests;

const DEFAULT_SOCKET_PATH: &str = "/run/fidofwd/fidofwd.sock";

#[derive(Debug, Parser)]
#[command(
    name = "fidofwd",
    version,
    about = "Forward local physical FIDO2/CTAPHID security keys to a remote fidofwdd socket"
)]
struct Args {
    /// Unix socket path connected (locally or via SSH `-L`) to `fidofwdd`.
    #[arg(short, long, default_value = DEFAULT_SOCKET_PATH, env = "FIDOFWD_SOCKET")]
    socket: PathBuf,

    /// Disable the floating Wayland touch-prompt window.
    #[arg(long)]
    no_prompt: bool,

    /// Optional delay in milliseconds before showing the Wayland touch prompt.
    #[arg(long, default_value_t = 0)]
    prompt_delay_ms: u64,

    /// Restrict forwarding to a specific local HID device path (e.g. `/dev/hidraw3`).
    #[arg(long)]
    device_path: Option<String>,

    /// Permit CTAP2 ClientPIN authentication commands (still blocks setPIN /
    /// changePIN and caps consecutive PIN errors unless `--allow-admin-commands`
    /// is also passed).
    #[arg(long)]
    allow_client_pin: bool,

    /// Permit administrative and vendor CTAPHID/CTAP2 commands (Reset, Config,
    /// CredentialManagement, BioEnrollment, LargeBlobs, LOCK, setPIN/changePIN,
    /// and vendor 0xC0..=0xFF).
    #[arg(long)]
    allow_admin_commands: bool,

    /// Exit on disconnect instead of automatically reconnecting.
    #[arg(long)]
    no_reconnect: bool,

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

    let signal_fd = setup_shutdown_signalfd()?;
    let backend = HidApiBackend::try_new()?;
    let config = ClientConfig {
        enable_prompt: !args.no_prompt,
        prompt_delay: Duration::from_millis(args.prompt_delay_ms),
        device_path_filter: args.device_path,
        command_policy: CommandPolicy {
            allow_client_pin: args.allow_client_pin,
            allow_admin_commands: args.allow_admin_commands,
        },
        reconnect: !args.no_reconnect,
        ..ClientConfig::default()
    };

    if config.enable_prompt {
        run_client(
            &args.socket,
            config,
            backend,
            WaylandPromptController::new(),
            signal_fd.as_fd(),
        )
    } else {
        run_client(
            &args.socket,
            config,
            backend,
            NoopPromptController,
            signal_fd.as_fd(),
        )
    }
}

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

//! Local Opus audio playback (and opt-in reverse microphone) client (`audiofwd`).

#![forbid(unsafe_code)]

use std::os::fd::AsFd;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use audiofwd::client::ClientConfig;
use audiofwd::client::PulseCliMicInputFactory;
use audiofwd::client::run_client;
use audiofwd::codec::ChannelLayout;
use audiofwd::codec::MAX_PLC_FRAMES;
use audiofwd::codec::OpusAudioDecoder;
use audiofwd::jitter::DEFAULT_MAX_JITTER_FRAMES;
use audiofwd::jitter::DEFAULT_MIN_JITTER_FRAMES;
use audiofwd::jitter::JitterConfig;
use audiofwd::protocol::DEFAULT_MIC_BITRATE_KBPS;
use audiofwd::protocol::FRAME_DURATION_MS;
use audiofwd::protocol::FrameDuration;
use audiofwd::protocol::MAX_BITRATE_KBPS;
use audiofwd::protocol::MIN_BITRATE_KBPS;
use audiofwd::protocol::is_valid_bitrate_kbps;
use audiofwd::pulse::PulseCliPlayback;
use audiofwd::pulse::validate_pulse_device;
use audiofwd::systemd::default_socket_path;
use clap::ArgAction;
use clap::Parser;
use nix::sys::signal::SigSet;
use nix::sys::signal::Signal;
use nix::sys::signalfd::SfdFlags;
use nix::sys::signalfd::SignalFd;
use tracing_subscriber::EnvFilter;

#[cfg(test)]
mod tests;

const DEFAULT_MIN_JITTER_MS: u32 = DEFAULT_MIN_JITTER_FRAMES as u32 * FRAME_DURATION_MS;
const DEFAULT_MAX_JITTER_MS: u32 = DEFAULT_MAX_JITTER_FRAMES as u32 * FRAME_DURATION_MS;

fn parse_bitrate_kbps(raw: &str) -> Result<u16, String> {
    let kbps: u16 = raw
        .trim()
        .parse()
        .map_err(|err| format!("Invalid bitrate {raw:?}: {err}."))?;
    if !is_valid_bitrate_kbps(kbps) {
        return Err(format!(
            "Bitrate {kbps} kbps is out of range ({MIN_BITRATE_KBPS}..={MAX_BITRATE_KBPS}).",
        ));
    }
    Ok(kbps)
}

fn parse_frame_ms(raw: &str) -> Result<FrameDuration, String> {
    let ms: u32 = raw
        .trim()
        .parse()
        .map_err(|err| format!("Invalid frame duration {raw:?}: {err}."))?;
    FrameDuration::from_ms(ms).map_err(|err| err.to_string())
}

fn build_jitter_config(
    min_jitter_ms: u32,
    max_jitter_ms: u32,
    frame_duration: FrameDuration,
) -> Result<JitterConfig> {
    let frame_ms = frame_duration.duration_ms();
    if min_jitter_ms < frame_ms {
        bail!("--min-jitter-ms ({min_jitter_ms}) must be at least {frame_ms} ms.");
    }
    if max_jitter_ms < min_jitter_ms {
        bail!("--max-jitter-ms ({max_jitter_ms}) must be >= --min-jitter-ms ({min_jitter_ms}).");
    }
    let min_frames = min_jitter_ms.div_ceil(frame_ms) as usize;
    let max_frames = max_jitter_ms.div_ceil(frame_ms) as usize;
    let initial_frames = (min_frames + 1).min(max_frames);
    JitterConfig::try_new_with_duration(
        min_frames,
        max_frames,
        initial_frames,
        MAX_PLC_FRAMES,
        frame_duration,
    )
}

#[derive(Debug, Parser)]
#[command(
    name = "audiofwd",
    version,
    about = "Play Opus audio forwarded from a remote audiofwdd Unix socket"
)]
struct Args {
    /// Unix socket path connected (locally or via SSH `-L`) to `audiofwdd`
    /// (defaults to `$XDG_RUNTIME_DIR/audiofwd.sock`).
    #[arg(short, long, env = "AUDIOFWD_SOCKET")]
    socket: Option<PathBuf>,

    /// Optional local PulseAudio/PipeWire playback sink name passed to `pacat`.
    #[arg(long)]
    device: Option<String>,

    /// Optional target Opus bitrate override in kbps (`16..=510`).
    #[arg(long, value_parser = parse_bitrate_kbps)]
    bitrate_kbps: Option<u16>,

    /// Optional DTX silence suppression override (`true` or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    dtx: Option<bool>,

    /// Optional Opus frame duration in milliseconds (`10` or `20`).
    #[arg(long, value_parser = parse_frame_ms)]
    frame_ms: Option<FrameDuration>,

    /// Minimum adaptive jitter buffer depth in milliseconds (default `40`).
    #[arg(long, default_value_t = DEFAULT_MIN_JITTER_MS)]
    min_jitter_ms: u32,

    /// Maximum adaptive jitter buffer depth in milliseconds (default `240`).
    #[arg(long, default_value_t = DEFAULT_MAX_JITTER_MS)]
    max_jitter_ms: u32,

    /// Optional 64-byte `0o600` seqlock shm file shared with `wprsc` for
    /// shared-host `CLOCK_MONOTONIC` AV lip-sync.
    #[arg(long, env = "AUDIOFWD_AV_SYNC_SHM")]
    av_sync_shm: Option<PathBuf>,

    /// Optional estimated local playback sink/DAC latency in milliseconds for
    /// AV lip-sync telemetry.
    #[arg(long)]
    output_latency_ms: Option<u32>,

    /// Automatically reconnect with bounded backoff (`200ms..5s`) on disconnect.
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    reconnect: bool,

    /// Opt in to reverse mono VoIP Opus microphone capture from the local
    /// microphone to the remote virtual microphone (disabled by default).
    #[arg(
        long,
        default_value_t = false,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
        env = "AUDIOFWD_MIC",
    )]
    mic: bool,

    /// Optional local PulseAudio/PipeWire capture source name passed to `parec`
    /// when `--mic` is enabled (defaults to system default source).
    #[arg(long)]
    mic_device: Option<String>,

    /// Target Opus bitrate in kbps (`16..=510`, default `30`) for reverse mono
    /// microphone capture.
    #[arg(
        long,
        default_value_t = DEFAULT_MIC_BITRATE_KBPS,
        value_parser = parse_bitrate_kbps,
    )]
    mic_bitrate_kbps: u16,

    /// Enable DTX silence suppression on reverse microphone capture (default `true`).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    mic_dtx: bool,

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

    let frame_duration = args.frame_ms.unwrap_or(FrameDuration::Ms20);
    let jitter = build_jitter_config(args.min_jitter_ms, args.max_jitter_ms, frame_duration)?;
    let socket_path = args.socket.unwrap_or_else(default_socket_path);
    let playback = PulseCliPlayback::try_new(args.device, ChannelLayout::Stereo)?;
    let decoder = OpusAudioDecoder::try_new(ChannelLayout::Stereo)?;
    let mic_factory = if args.mic {
        Some(PulseCliMicInputFactory::try_new(args.mic_device)?)
    } else {
        if let Some(dev) = &args.mic_device {
            validate_pulse_device(dev)?;
        }
        None
    };
    let signal_fd = setup_shutdown_signalfd()?;

    let config = ClientConfig {
        requested_bitrate_kbps: args.bitrate_kbps,
        requested_dtx: args.dtx,
        requested_frame_duration: args.frame_ms,
        jitter,
        reconnect: args.reconnect,
        av_sync_shm_path: args.av_sync_shm,
        output_latency_ms: args.output_latency_ms,
        mic_enabled: args.mic,
        mic_bitrate_kbps: args.mic_bitrate_kbps,
        mic_dtx: args.mic_dtx,
        ..ClientConfig::default()
    };

    run_client(
        &socket_path,
        config,
        decoder,
        playback,
        mic_factory.as_ref(),
        signal_fd.as_fd(),
    )
}

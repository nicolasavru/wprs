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

use anyhow::Result;
use anyhow::bail;
use audiofwd::client::ClientConfig;
use audiofwd::client::PulseCliMicInputFactory;
use audiofwd::client::run_client;
#[cfg(feature = "quic")]
use audiofwd::client::run_client_with_connector;
use audiofwd::codec::ChannelLayout;
use audiofwd::codec::MAX_PLC_FRAMES;
use audiofwd::codec::OpusAudioDecoder;
#[cfg(target_os = "macos")]
use audiofwd::coreaudio::CoreAudioMicInputFactory;
#[cfg(target_os = "macos")]
use audiofwd::coreaudio::CoreAudioPlayback;
use audiofwd::coreaudio::validate_coreaudio_device_uid;
use audiofwd::jitter::DEFAULT_MAX_JITTER_FRAMES;
use audiofwd::jitter::DEFAULT_MIN_JITTER_FRAMES;
use audiofwd::jitter::JitterConfig;
use audiofwd::pipewire::AudioBackend;
use audiofwd::pipewire::AudioPlaybackSink;
use audiofwd::pipewire::PipeWireMicInputFactory;
use audiofwd::pipewire::PipeWirePlayback;
use audiofwd::pipewire::ResolvedBackend;
use audiofwd::pipewire::SelectedMicInputFactory;
use audiofwd::pipewire::resolve_backend;
use audiofwd::protocol::DEFAULT_MIC_BITRATE_KBPS;
use audiofwd::protocol::FRAME_DURATION_MS;
use audiofwd::protocol::FrameDuration;
use audiofwd::protocol::MAX_BITRATE_KBPS;
use audiofwd::protocol::MIN_BITRATE_KBPS;
use audiofwd::protocol::is_valid_bitrate_kbps;
use audiofwd::pulse::PulseCliPlayback;
use audiofwd::pulse::validate_pulse_device;
#[cfg(feature = "quic")]
use audiofwd::quic::QuicAudioClientBridge;
#[cfg(feature = "quic")]
use audiofwd::quic::format_endpoint_id;
#[cfg(feature = "quic")]
use audiofwd::quic::parse_quic_connect_target;
use audiofwd::systemd::ShutdownSignal;
use audiofwd::systemd::default_socket_path;
use clap::ArgAction;
use clap::Parser;
#[cfg(feature = "quic")]
use tracing::info;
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
    about = "Play Opus audio forwarded from a remote audiofwdd Unix socket or QUIC endpoint"
)]
struct Args {
    /// Unix socket path connected (locally or via SSH `-L`) to `audiofwdd`
    /// (defaults to `$XDG_RUNTIME_DIR/audiofwd.sock`).
    #[arg(short, long, env = "AUDIOFWD_SOCKET")]
    socket: Option<PathBuf>,

    /// Audio playback/capture backend (`auto`, `pipewire`, `pulse`, or
    /// `coreaudio`; default `auto` selects CoreAudio on macOS, or PipeWire
    /// with PulseAudio CLI fallback on Linux).
    #[arg(long, value_enum, default_value_t = AudioBackend::Auto, env = "AUDIOFWD_BACKEND")]
    backend: AudioBackend,

    /// Optional local playback sink name (PulseAudio/PipeWire name on Linux,
    /// CoreAudio device UID on macOS).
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

    /// Optional local PulseAudio/PipeWire capture source name when `--mic` is
    /// enabled (defaults to system default source).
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

    /// Connect directly to a remote `audiofwdd` over mutually authenticated
    /// `iroh` QUIC (`<ENDPOINT_ID>@<HOST:PORT>`, `wprs/audio/1`).
    #[cfg(feature = "quic")]
    #[arg(long, conflicts_with = "socket", env = "AUDIOFWD_QUIC_CONNECT")]
    quic_connect: Option<String>,

    /// Path to persistent `0o600` Ed25519 QUIC client private key
    /// (defaults to `$XDG_STATE_HOME/audiofwd/quic-client.key`).
    #[cfg(feature = "quic")]
    #[arg(long, env = "AUDIOFWD_QUIC_KEY")]
    quic_key: Option<PathBuf>,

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

fn build_playback_sink(
    resolved: ResolvedBackend,
    device: Option<String>,
) -> Result<AudioPlaybackSink> {
    match resolved {
        ResolvedBackend::PipeWire => Ok(AudioPlaybackSink::PipeWire(PipeWirePlayback::try_new(
            device,
            ChannelLayout::Stereo,
        )?)),
        ResolvedBackend::Pulse => Ok(AudioPlaybackSink::Pulse(PulseCliPlayback::try_new(
            device,
            ChannelLayout::Stereo,
        )?)),
        #[cfg(target_os = "macos")]
        ResolvedBackend::CoreAudio => Ok(AudioPlaybackSink::CoreAudio(CoreAudioPlayback::try_new(
            device,
            ChannelLayout::Stereo,
        )?)),
        #[cfg(not(target_os = "macos"))]
        ResolvedBackend::CoreAudio => {
            bail!("CoreAudio backend is only supported on macOS.")
        },
    }
}

fn build_mic_input_factory(
    resolved: ResolvedBackend,
    mic_device: Option<String>,
) -> Result<SelectedMicInputFactory> {
    match resolved {
        ResolvedBackend::PipeWire => Ok(SelectedMicInputFactory::PipeWire(
            PipeWireMicInputFactory::try_new(mic_device)?,
        )),
        ResolvedBackend::Pulse => Ok(SelectedMicInputFactory::Pulse(
            PulseCliMicInputFactory::try_new(mic_device)?,
        )),
        #[cfg(target_os = "macos")]
        ResolvedBackend::CoreAudio => Ok(SelectedMicInputFactory::CoreAudio(
            CoreAudioMicInputFactory::try_new(mic_device)?,
        )),
        #[cfg(not(target_os = "macos"))]
        ResolvedBackend::CoreAudio => {
            bail!("CoreAudio backend is only supported on macOS.")
        },
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    init_logging(&args.log_level);

    let frame_duration = args.frame_ms.unwrap_or(FrameDuration::Ms20);
    let jitter = build_jitter_config(args.min_jitter_ms, args.max_jitter_ms, frame_duration)?;
    let resolved_backend = resolve_backend(args.backend)?;
    let playback = build_playback_sink(resolved_backend, args.device)?;
    let decoder = OpusAudioDecoder::try_new(ChannelLayout::Stereo)?;
    let mic_factory = if args.mic {
        Some(build_mic_input_factory(resolved_backend, args.mic_device)?)
    } else {
        if let Some(dev) = &args.mic_device {
            if resolved_backend == ResolvedBackend::CoreAudio {
                validate_coreaudio_device_uid(dev)?;
            } else {
                validate_pulse_device(dev)?;
            }
        }
        None
    };
    let signal_fd = ShutdownSignal::install()?;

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

    #[cfg(feature = "quic")]
    if let Some(raw_target) = args.quic_connect {
        let target = parse_quic_connect_target(&raw_target)?;
        let bridge = QuicAudioClientBridge::load(args.quic_key.as_deref(), target.clone())?;
        info!(
            endpoint_id = %format_endpoint_id(bridge.endpoint_id()),
            target = %target,
            "Connecting to audiofwdd over QUIC (wprs/audio/1).",
        );
        return run_client_with_connector(
            &target.to_string(),
            || bridge.connect(),
            config,
            decoder,
            playback,
            mic_factory.as_ref(),
            signal_fd.as_fd(),
        );
    }

    let socket_path = args.socket.unwrap_or_else(default_socket_path);
    run_client(
        &socket_path,
        config,
        decoder,
        playback,
        mic_factory.as_ref(),
        signal_fd.as_fd(),
    )
}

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

//! Remote Opus audio capture daemon (`audiofwdd`) that maintains a persistent
//! PulseAudio/PipeWire null sink, streams DTX-gated Opus frames over a Unix
//! socket (or optional `iroh` QUIC datagrams + control stream) with 0% idle CPU
//! while detached, and lazily provisions a persistent virtual microphone source
//! when a client opts into reverse mic forwarding.

use std::os::fd::AsFd;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use audiofwd::codec::ChannelLayout;
use audiofwd::codec::OpusAudioEncoderFactory;
use audiofwd::pipewire::AudioBackend;
use audiofwd::pipewire::PipeWireCaptureFactory;
use audiofwd::pipewire::PipeWireMicOutputFactory;
use audiofwd::pipewire::ResolvedBackend;
use audiofwd::pipewire::SelectedCaptureFactory;
use audiofwd::pipewire::SelectedMicOutputFactory;
use audiofwd::pipewire::resolve_backend;
use audiofwd::protocol::DEFAULT_BITRATE_KBPS;
use audiofwd::protocol::FrameDuration;
use audiofwd::protocol::MAX_BITRATE_KBPS;
use audiofwd::protocol::MIN_BITRATE_KBPS;
use audiofwd::protocol::is_valid_bitrate_kbps;
use audiofwd::pulse::DEFAULT_MIC_SOURCE_DESCRIPTION;
use audiofwd::pulse::DEFAULT_MIC_SOURCE_NAME;
use audiofwd::pulse::DEFAULT_SINK_DESCRIPTION;
use audiofwd::pulse::DEFAULT_SINK_NAME;
use audiofwd::pulse::PulseCliCaptureFactory;
use audiofwd::pulse::ensure_persistent_null_sink;
use audiofwd::pulse::mic_backing_sink_name;
use audiofwd::pulse::validate_pulse_description;
use audiofwd::pulse::validate_pulse_identifier;
#[cfg(feature = "quic")]
use audiofwd::quic::QuicAudioServerBridge;
#[cfg(feature = "quic")]
use audiofwd::quic::QuicAudioServerConfig;
#[cfg(feature = "quic")]
use audiofwd::quic::format_endpoint_id;
#[cfg(feature = "quic")]
use audiofwd::quic::parse_host_port;
use audiofwd::server::PulseCliMicOutputFactory;
use audiofwd::server::ServerConfig;
use audiofwd::server::run_server;
use audiofwd::systemd::adopt_systemd_socket;
use audiofwd::systemd::bind_unix_socket;
use audiofwd::systemd::default_socket_path;
use audiofwd::systemd::notify_ready;
use clap::ArgAction;
use clap::Parser;
use nix::sys::signal::SigSet;
use nix::sys::signal::Signal;
use nix::sys::signalfd::SfdFlags;
use nix::sys::signalfd::SignalFd;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[cfg(test)]
mod tests;

const SOCKET_MODE: u32 = 0o600;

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

#[derive(Debug, Parser)]
#[command(
    name = "audiofwdd",
    version,
    about = "Remote Opus audio capture daemon over Unix stream sockets or QUIC"
)]
struct Args {
    /// Unix socket path to bind when not running under systemd socket
    /// activation (defaults to `$XDG_RUNTIME_DIR/audiofwd.sock`).
    #[arg(long, env = "AUDIOFWD_SOCKET")]
    socket: Option<PathBuf>,

    /// Audio capture/playback backend (`auto`, `pipewire`, or `pulse`; default
    /// `auto` prefers in-process PipeWire and falls back to PulseAudio CLI).
    #[arg(long, value_enum, default_value_t = AudioBackend::Auto, env = "AUDIOFWD_BACKEND")]
    backend: AudioBackend,

    /// Persistent PulseAudio/PipeWire virtual null sink name.
    #[arg(long, default_value = DEFAULT_SINK_NAME, env = "AUDIOFWD_SINK_NAME")]
    sink_name: String,

    /// Human-readable `device.description` property for a newly created null sink.
    #[arg(long, default_value = DEFAULT_SINK_DESCRIPTION)]
    sink_description: String,

    /// Set the newly created null sink as the default PulseAudio/PipeWire sink.
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    set_default_sink: bool,

    /// Skip creating the persistent virtual null sink at startup (assumes
    /// `--sink-name` already exists).
    #[arg(long)]
    no_create_sink: bool,

    /// Default Opus target bitrate in kbps (`16..=510`).
    #[arg(long, default_value_t = DEFAULT_BITRATE_KBPS, value_parser = parse_bitrate_kbps)]
    bitrate_kbps: u16,

    /// Default Opus frame duration in milliseconds (`10` or `20`, default `20`).
    #[arg(long, default_value = "20", value_parser = parse_frame_ms)]
    frame_ms: FrameDuration,

    /// Enable Discontinuous Transmission (DTX) silence suppression by default.
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    dtx: bool,

    /// Allow clients to opt into reverse mono microphone forwarding (default
    /// `true`; clients still disable mic capture unless `--mic` is passed).
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    allow_mic: bool,

    /// Persistent PulseAudio/PipeWire virtual microphone source name (created
    /// lazily on first mic-enabled client attach).
    #[arg(
        long,
        default_value = DEFAULT_MIC_SOURCE_NAME,
        env = "AUDIOFWD_MIC_SOURCE_NAME",
    )]
    mic_source_name: String,

    /// Human-readable `device.description` property for a newly created virtual
    /// microphone source.
    #[arg(long, default_value = DEFAULT_MIC_SOURCE_DESCRIPTION)]
    mic_source_description: String,

    /// Set the newly created virtual microphone as the default PulseAudio/PipeWire
    /// source.
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
    )]
    set_default_mic_source: bool,

    /// Skip creating the persistent virtual microphone source (assumes
    /// `--mic-source-name` and `<mic-source-name>_sink` already exist).
    #[arg(long)]
    no_create_mic_source: bool,

    /// Optional UDP `<HOST:PORT>` to listen on for mutually authenticated
    /// `iroh` QUIC audio connections (`wprs/audio/1`).
    #[cfg(feature = "quic")]
    #[arg(long, env = "AUDIOFWD_QUIC_LISTEN")]
    quic_listen: Option<String>,

    /// Path to persistent `0o600` Ed25519 QUIC server private key
    /// (defaults to `$XDG_STATE_HOME/audiofwd/quic-server.key`).
    #[cfg(feature = "quic")]
    #[arg(long, env = "AUDIOFWD_QUIC_KEY")]
    quic_key: Option<PathBuf>,

    /// Path to static `authorized_clients` Ed25519 EndpointId allowlist
    /// (defaults to `$XDG_CONFIG_HOME/audiofwd/authorized_clients`).
    #[cfg(feature = "quic")]
    #[arg(long, env = "AUDIOFWD_QUIC_AUTHORIZED_CLIENTS")]
    quic_authorized_clients: Option<PathBuf>,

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

fn validate_args(args: &Args) -> Result<()> {
    validate_pulse_identifier(&args.sink_name, "sink_name")?;
    validate_pulse_description(&args.sink_description)?;
    let mic_backing_sink = mic_backing_sink_name(&args.mic_source_name)?;
    validate_pulse_description(&args.mic_source_description)?;
    if args.mic_source_name == args.sink_name || mic_backing_sink == args.sink_name {
        bail!(
            "Virtual mic source {:?} (backing sink {:?}) must not collide with playback sink {:?}.",
            args.mic_source_name,
            mic_backing_sink,
            args.sink_name,
        );
    }
    #[cfg(feature = "quic")]
    if let Some(listen) = &args.quic_listen {
        parse_host_port(listen, true)?;
    }
    Ok(())
}

fn build_capture_factory(resolved: ResolvedBackend, args: &Args) -> Result<SelectedCaptureFactory> {
    if !args.no_create_sink {
        ensure_persistent_null_sink(
            &args.sink_name,
            &args.sink_description,
            args.set_default_sink,
        )?;
    }
    match resolved {
        ResolvedBackend::PipeWire => {
            let factory = if args.no_create_sink {
                PipeWireCaptureFactory::try_new_monitor(args.sink_name.clone())?
            } else {
                PipeWireCaptureFactory::with_ensure_sink(
                    args.sink_name.clone(),
                    args.sink_description.clone(),
                    args.set_default_sink,
                )?
            };
            Ok(SelectedCaptureFactory::PipeWire(factory))
        },
        ResolvedBackend::Pulse => {
            let factory = if args.no_create_sink {
                PulseCliCaptureFactory::try_new_monitor(args.sink_name.clone())?
            } else {
                PulseCliCaptureFactory::with_ensure_sink(
                    args.sink_name.clone(),
                    args.sink_description.clone(),
                    args.set_default_sink,
                )?
            };
            Ok(SelectedCaptureFactory::Pulse(factory))
        },
    }
}

fn build_mic_output_factory(
    resolved: ResolvedBackend,
    args: &Args,
    preferred_default_sink: Option<String>,
) -> Result<SelectedMicOutputFactory> {
    match resolved {
        ResolvedBackend::PipeWire => Ok(SelectedMicOutputFactory::PipeWire(
            PipeWireMicOutputFactory::try_new(
                args.mic_source_name.clone(),
                args.mic_source_description.clone(),
                args.set_default_mic_source,
                !args.no_create_mic_source,
                preferred_default_sink,
            )?,
        )),
        ResolvedBackend::Pulse => Ok(SelectedMicOutputFactory::Pulse(
            PulseCliMicOutputFactory::try_new(
                args.mic_source_name.clone(),
                args.mic_source_description.clone(),
                args.set_default_mic_source,
                !args.no_create_mic_source,
                preferred_default_sink,
            )?,
        )),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    init_logging(&args.log_level);
    validate_args(&args)?;

    // Adopt systemd socket-activated fd 3 FIRST on the initial single thread
    // before opening `signalfd` or spawning any child processes (`pactl`/`parec`).
    //
    // SAFETY:
    // Operation: `adopt_systemd_socket()`.
    // Contract: Must be called at most once before any other code claims or
    // closes fd 3 (`SD_LISTEN_FDS_START`).
    // Evidence: This is the sole call in `main()` on the initial single thread
    // before any additional fds are opened or subprocesses/threads are spawned.
    let (listener, _socket_guard, unix_socket_path) = match unsafe { adopt_systemd_socket() }? {
        Some(listener) => {
            info!("Adopted systemd socket-activated listener on fd 3.");
            let path = listener
                .local_addr()
                .ok()
                .and_then(|addr| addr.as_pathname().map(PathBuf::from));
            (listener, None, path)
        },
        None => {
            let socket_path = args.socket.clone().unwrap_or_else(default_socket_path);
            let (listener, guard) = bind_unix_socket(&socket_path, SOCKET_MODE)?;
            info!(
                socket = %socket_path.display(),
                mode = format_args!("{SOCKET_MODE:04o}"),
                "Listening for audiofwd clients.",
            );
            (listener, Some(guard), Some(socket_path))
        },
    };

    let signal_fd = setup_shutdown_signalfd()?;
    let resolved_backend = resolve_backend(args.backend)?;
    let preferred_default_sink = args.set_default_sink.then(|| args.sink_name.clone());
    let mic_output_factory =
        build_mic_output_factory(resolved_backend, &args, preferred_default_sink)?;
    let capture_factory = build_capture_factory(resolved_backend, &args)?;
    let encoder_factory = OpusAudioEncoderFactory::new(ChannelLayout::Stereo);
    let config = ServerConfig {
        default_bitrate_kbps: args.bitrate_kbps,
        default_dtx: args.dtx,
        default_frame_duration: args.frame_ms,
        allow_mic: args.allow_mic,
        ..ServerConfig::default()
    };

    #[cfg(feature = "quic")]
    let _quic_bridge = if let Some(listen_raw) = &args.quic_listen {
        let listen_addr = parse_host_port(listen_raw, true)?;
        let target_unix = unix_socket_path.ok_or_else(|| {
            anyhow::anyhow!(
                "--quic-listen requires a pathname-bound Unix socket (cannot bridge to an unnamed inherited fd).",
            )
        })?;
        let quic_cfg = QuicAudioServerConfig::load(
            args.quic_key.as_deref(),
            args.quic_authorized_clients.as_deref(),
        )?;
        let bridge = QuicAudioServerBridge::bind(&listen_addr, quic_cfg, target_unix)?;
        info!(
            endpoint_id = %format_endpoint_id(bridge.endpoint_id()),
            addrs = ?bridge.bound_addrs(),
            "Listening for QUIC audiofwd clients (wprs/audio/1).",
        );
        Some(bridge)
    } else {
        let _ = unix_socket_path;
        None
    };
    #[cfg(not(feature = "quic"))]
    let _ = unix_socket_path;

    notify_ready();

    run_server(
        listener,
        config,
        &capture_factory,
        &encoder_factory,
        Some(&mic_output_factory),
        signal_fd.as_fd(),
    )
}

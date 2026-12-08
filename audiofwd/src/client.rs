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

//! Local `audiofwd` playback client with `poll(2)` + 20 ms playout ticker,
//! adaptive jitter buffer, Opus FEC/PLC fade-out, extended-DTX playback idle
//! pause, bounded-backoff auto-reconnect, and optional (disabled by default)
//! reverse mono Opus microphone capture.

#![forbid(unsafe_code)]

use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::codec::AudioDecoder;
use crate::codec::AudioEncoder;
use crate::codec::AudioEncoderFactory;
use crate::codec::ChannelLayout;
use crate::codec::OpusAudioEncoder;
use crate::codec::OpusAudioEncoderFactory;
use crate::dtx::DtxConfig;
pub use crate::jitter::DEFAULT_IDLE_PAUSE_FRAMES;
use crate::jitter::JitterBuffer;
use crate::jitter::JitterConfig;
use crate::jitter::PlayoutDriver;
use crate::protocol::DEFAULT_MIC_BITRATE_KBPS;
use crate::protocol::FRAME_DURATION_MS;
use crate::protocol::FRAME_SAMPLES_PER_CH;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::HELLO_FLAG_MIC_ENABLED;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::MONO_FRAME_SAMPLES;
use crate::protocol::ProtocolError;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::STEREO_CHANNELS;
use crate::protocol::STREAM_MIC;
use crate::protocol::STREAM_PLAYBACK;
use crate::protocol::WriteQueue;
use crate::protocol::encode_frame_vec;
use crate::protocol::is_valid_bitrate_kbps;
use crate::pulse::AudioCapture;
use crate::pulse::AudioCaptureFactory;
use crate::pulse::AudioPlayback;
use crate::pulse::CaptureRead;
use crate::pulse::PulseCliCapture;
use crate::pulse::PulseCliCaptureFactory;
use crate::server::CaptureSender;
use crate::server::DEFAULT_CAPTURE_SUSPEND_KEEPALIVE;
use crate::server::DEFAULT_CAPTURE_SUSPEND_TIMEOUT;
use crate::server::DEFAULT_MAX_QUEUED_AUDIO_FRAMES;

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;

/// Default initial reconnect backoff (`200 ms`).
pub const DEFAULT_RECONNECT_INITIAL_BACKOFF: Duration = Duration::from_millis(200);

/// Default maximum reconnect backoff (`5 s`).
pub const DEFAULT_RECONNECT_MAX_BACKOFF: Duration = Duration::from_secs(5);

/// Default cooldown between local microphone reopen attempts after device
/// unplug/EOF (`2 s`).
pub const DEFAULT_MIC_RETRY_INTERVAL: Duration = Duration::from_secs(2);

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const READ_CHUNK_SIZE: usize = 8192;
const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
const DEFAULT_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Factory opening a local mono microphone capture stream and Opus encoder
/// only when the user explicitly opted into `--mic` AND `audiofwdd` confirmed
/// [`HELLO_FLAG_MIC_ENABLED`].
pub trait MicInputFactory: Send + Sync {
    /// Concrete local mono capture stream.
    type Capture: AudioCapture;
    /// Concrete mono VoIP encoder.
    type Encoder: AudioEncoder;

    /// Opens a fresh local mono microphone capture stream.
    fn open_capture(&self) -> Result<Self::Capture>;

    /// Creates a mono microphone encoder for `bitrate_kbps` and `dtx_enabled`.
    fn create_encoder(&self, bitrate_kbps: u16, dtx_enabled: bool) -> Result<Self::Encoder>;
}

/// Uninhabited pure-Rust placeholder audio device for [`NoMicInput`].
#[derive(Debug)]
pub enum DisabledMicInput {}

impl AudioCapture for DisabledMicInput {
    fn layout(&self) -> ChannelLayout {
        match *self {}
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        match *self {}
    }

    fn try_read_frame(&mut self, _out: &mut [i16]) -> io::Result<CaptureRead> {
        match *self {}
    }
}

impl AudioEncoder for DisabledMicInput {
    fn layout(&self) -> ChannelLayout {
        match *self {}
    }

    fn encode_frame(&mut self, _pcm: &[i16]) -> Result<Vec<u8>> {
        match *self {}
    }

    fn reset(&mut self) -> Result<()> {
        match *self {}
    }
}

/// Stateless [`MicInputFactory`] placeholder for playback-only clients.
#[derive(Debug, Default, Copy, Clone)]
pub struct NoMicInput;

impl MicInputFactory for NoMicInput {
    type Capture = DisabledMicInput;
    type Encoder = DisabledMicInput;

    fn open_capture(&self) -> Result<Self::Capture> {
        bail!("Local microphone capture is disabled.")
    }

    fn create_encoder(&self, _bitrate_kbps: u16, _dtx_enabled: bool) -> Result<Self::Encoder> {
        bail!("Local microphone capture is disabled.")
    }
}

/// Production [`MicInputFactory`] spawning 1-channel `parec` and mono VoIP
/// [`OpusAudioEncoder`] instances.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PulseCliMicInputFactory {
    capture: PulseCliCaptureFactory,
    encoder: OpusAudioEncoderFactory,
}

impl PulseCliMicInputFactory {
    /// Validates optional `device` and creates a lazy mono microphone factory
    /// without opening any local capture stream yet.
    pub fn try_new(device: Option<String>) -> Result<Self> {
        let capture = PulseCliCaptureFactory::try_new_source(device, ChannelLayout::Mono)?;
        Ok(Self {
            capture,
            encoder: OpusAudioEncoderFactory::new(ChannelLayout::Mono),
        })
    }
}

impl MicInputFactory for PulseCliMicInputFactory {
    type Capture = PulseCliCapture;
    type Encoder = OpusAudioEncoder;

    fn open_capture(&self) -> Result<Self::Capture> {
        self.capture.open_capture()
    }

    fn create_encoder(&self, bitrate_kbps: u16, dtx_enabled: bool) -> Result<Self::Encoder> {
        self.encoder.create_encoder(bitrate_kbps, dtx_enabled)
    }
}

/// Configuration for the local `audiofwd` playback (and optional reverse mic)
/// client.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ClientConfig {
    /// Optional target Opus bitrate override requested in `ClientHello`.
    pub requested_bitrate_kbps: Option<u16>,
    /// Optional DTX silence suppression override requested in `ClientHello`.
    pub requested_dtx: Option<bool>,
    /// Adaptive jitter buffer and PLC cap parameters.
    pub jitter: JitterConfig,
    /// Consecutive silence frames before calling [`AudioPlayback::pause_idle`].
    pub idle_pause_frames: u32,
    /// Automatically reconnect with bounded backoff when the socket disconnects.
    pub reconnect: bool,
    /// Starting backoff delay on disconnect.
    pub reconnect_initial_backoff: Duration,
    /// Maximum backoff delay on repeated failures.
    pub reconnect_max_backoff: Duration,
    /// Idle period before sending a `Frame::Ping` liveness probe.
    pub keepalive_interval: Duration,
    /// Maximum wait for `Frame::Pong` after sending a keepalive `Frame::Ping`.
    pub keepalive_timeout: Duration,
    /// Opt-in reverse mono microphone forwarding (`false` by default).
    pub mic_enabled: bool,
    /// Target Opus bitrate in kbps for reverse mono VoIP mic (`16..=510`,
    /// default `30`).
    pub mic_bitrate_kbps: u16,
    /// Enable DTX silence suppression on reverse mic (`true` by default).
    pub mic_dtx: bool,
    /// PCM DTX silence detector parameters for reverse mic (`enabled` is
    /// overridden by `mic_dtx`).
    pub mic_dtx_config: DtxConfig,
    /// Maximum unsent outbound `STREAM_MIC` frames queued before shedding.
    pub max_queued_mic_frames: usize,
    /// Cooldown between local mic reopen attempts after device unplug/EOF.
    pub mic_retry_interval: Duration,
    /// Capture inactivity duration before emitting a `STREAM_MIC` silence
    /// marker.
    pub mic_suspend_timeout: Duration,
    /// Keepalive interval for `STREAM_MIC` silence markers while suspended.
    pub mic_suspend_keepalive: Duration,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            jitter: JitterConfig::default(),
            idle_pause_frames: DEFAULT_IDLE_PAUSE_FRAMES,
            reconnect: true,
            reconnect_initial_backoff: DEFAULT_RECONNECT_INITIAL_BACKOFF,
            reconnect_max_backoff: DEFAULT_RECONNECT_MAX_BACKOFF,
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            keepalive_timeout: DEFAULT_KEEPALIVE_TIMEOUT,
            mic_enabled: false,
            mic_bitrate_kbps: DEFAULT_MIC_BITRATE_KBPS,
            mic_dtx: true,
            mic_dtx_config: DtxConfig::default(),
            max_queued_mic_frames: DEFAULT_MAX_QUEUED_AUDIO_FRAMES,
            mic_retry_interval: DEFAULT_MIC_RETRY_INTERVAL,
            mic_suspend_timeout: DEFAULT_CAPTURE_SUSPEND_TIMEOUT,
            mic_suspend_keepalive: DEFAULT_CAPTURE_SUSPEND_KEEPALIVE,
        }
    }
}

/// Outcome of a single [`run_client_on_stream`] session.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SessionOutcome {
    /// Terminated cleanly because `shutdown_fd` became readable.
    Shutdown,
    /// Peer closed or errored out; `handshake_completed` indicates whether
    /// `ServerHello` was reached (allowing reconnect backoff reset).
    Disconnected { handshake_completed: bool },
}

/// Computes the next bounded exponential reconnect backoff delay.
pub fn next_reconnect_backoff(current: Duration, max: Duration) -> Duration {
    current.saturating_mul(2).min(max)
}

fn poll_interruptible(fds: &mut [PollFd<'_>], timeout: PollTimeout) -> io::Result<i32> {
    loop {
        match nix::poll::poll(fds, timeout) {
            Ok(ready) => return Ok(ready),
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

fn is_shutdown_signaled(shutdown_fd: BorrowedFd<'_>) -> io::Result<bool> {
    let mut fds = [PollFd::new(shutdown_fd, PollFlags::POLLIN)];
    let ready = poll_interruptible(&mut fds, PollTimeout::ZERO)?;
    Ok(ready > 0
        && fds[0]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR)))
}

fn wait_for_backoff_or_shutdown(
    duration: Duration,
    shutdown_fd: BorrowedFd<'_>,
) -> io::Result<bool> {
    let deadline = Instant::now() + duration;
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Ok(false);
        };
        let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
        let mut fds = [PollFd::new(shutdown_fd, PollFlags::POLLIN)];
        let ready = poll_interruptible(&mut fds, PollTimeout::from(ms.max(1)))?;
        if ready > 0
            && fds[0]
                .revents()
                .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            return Ok(true);
        }
    }
}

fn timeout_until(deadline: Instant) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(Instant::now())?;
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

enum ServerHandshakeResult {
    Ready {
        bitrate_bps: u32,
        dtx_enabled: bool,
        flags: u16,
    },
    Shutdown,
}

fn read_server_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: Instant,
) -> Result<ServerHandshakeResult> {
    let mut magic = [0u8; MAGIC_HEADER.len()];
    let mut magic_read = 0usize;
    while magic_read < magic.len() {
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Timed out waiting for audiofwdd protocol header.");
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        let ready = poll_interruptible(&mut fds, timeout)?;
        if ready == 0 {
            continue;
        }
        if fds[1]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            return Ok(ServerHandshakeResult::Shutdown);
        }
        match stream.read(&mut magic[magic_read..]) {
            Ok(0) => return Err(ProtocolError::UnexpectedEof.into()),
            Ok(n) => magic_read += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => return Err(err.into()),
        }
    }
    if &magic != MAGIC_HEADER {
        return Err(ProtocolError::InvalidMagic(magic).into());
    }

    let mut scratch = [0u8; 512];
    loop {
        if let Some(frame) = decoder.next_frame()? {
            return match frame {
                Frame::ServerHello {
                    sample_rate,
                    channels,
                    frame_samples,
                    bitrate_bps,
                    dtx_enabled,
                    flags,
                } => {
                    if sample_rate != SAMPLE_RATE
                        || channels != STEREO_CHANNELS
                        || usize::from(frame_samples) != FRAME_SAMPLES_PER_CH
                    {
                        bail!(
                            "Unsupported server audio format: rate={sample_rate}, channels={channels}, frame_samples={frame_samples} (expected 48000 Hz, 2 ch, 960 samples).",
                        );
                    }
                    Ok(ServerHandshakeResult::Ready {
                        bitrate_bps,
                        dtx_enabled,
                        flags,
                    })
                },
                Frame::Error(msg) => bail!("audiofwdd rejected session: {msg}"),
                other => bail!("Unexpected handshake response from audiofwdd: {other:?}."),
            };
        }
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Timed out waiting for audiofwdd ServerHello frame.");
        };
        let mut fds = [
            PollFd::new(stream.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        let ready = poll_interruptible(&mut fds, timeout)?;
        if ready == 0 {
            continue;
        }
        if fds[1]
            .revents()
            .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
        {
            return Ok(ServerHandshakeResult::Shutdown);
        }
        match stream.read(&mut scratch) {
            Ok(0) => return Err(ProtocolError::UnexpectedEof.into()),
            Ok(n) => decoder.push_bytes(&scratch[..n]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => return Err(err.into()),
        }
    }
}

struct ActiveMic<C: AudioCapture, E: AudioEncoder> {
    capture: Option<C>,
    sender: CaptureSender<E>,
    retry_at: Option<Instant>,
}

impl<C: AudioCapture, E: AudioEncoder> ActiveMic<C, E> {
    fn next_deadline(&self, config: &ClientConfig) -> Instant {
        match (&self.capture, self.retry_at) {
            (Some(_), _) => self
                .sender
                .next_suspend_deadline(config.mic_suspend_timeout, config.mic_suspend_keepalive),
            (None, Some(at)) => at,
            (None, None) => Instant::now() + config.mic_retry_interval,
        }
    }
}

fn init_active_mic<M: MicInputFactory>(
    config: &ClientConfig,
    mic_factory: &M,
) -> Option<ActiveMic<M::Capture, M::Encoder>> {
    let encoder = match mic_factory.create_encoder(config.mic_bitrate_kbps, config.mic_dtx) {
        Ok(enc) => enc,
        Err(err) => {
            warn!(
                "Failed to initialize local microphone Opus encoder ({err:#}); continuing with playback only.",
            );
            return None;
        },
    };
    if encoder.layout() != ChannelLayout::Mono {
        warn!(
            layout = ?encoder.layout(),
            "Local microphone encoder must use mono layout; continuing with playback only.",
        );
        return None;
    }

    let now = Instant::now();
    let mut dtx_cfg = config.mic_dtx_config;
    dtx_cfg.enabled = config.mic_dtx;
    let sender = CaptureSender::new(STREAM_MIC, encoder, dtx_cfg, now);

    match mic_factory.open_capture() {
        Ok(cap) if cap.layout() == ChannelLayout::Mono => {
            info!(
                bitrate_kbps = config.mic_bitrate_kbps,
                dtx = config.mic_dtx,
                "Reverse mono Opus microphone capture active.",
            );
            Some(ActiveMic {
                capture: Some(cap),
                sender,
                retry_at: None,
            })
        },
        Ok(cap) => {
            warn!(
                layout = ?cap.layout(),
                "Local microphone capture must use mono layout; continuing with playback only.",
            );
            None
        },
        Err(err) => {
            warn!(
                retry_ms = config.mic_retry_interval.as_millis(),
                "Failed to open local microphone capture ({err:#}); keeping playback alive and retrying.",
            );
            Some(ActiveMic {
                capture: None,
                sender,
                retry_at: Some(now + config.mic_retry_interval),
            })
        },
    }
}

fn validate_client_config<D: AudioDecoder, P: AudioPlayback, M: MicInputFactory>(
    config: &ClientConfig,
    decoder: &D,
    playback: &P,
    mic_factory: Option<&M>,
) -> Result<()> {
    if decoder.layout() != ChannelLayout::Stereo {
        bail!(
            "Playback decoder must use stereo layout, got {:?}.",
            decoder.layout(),
        );
    }
    if playback.layout() != ChannelLayout::Stereo {
        bail!(
            "Playback sink must use stereo layout, got {:?}.",
            playback.layout(),
        );
    }
    if !is_valid_bitrate_kbps(config.mic_bitrate_kbps) {
        bail!(
            "Invalid mic_bitrate_kbps {}: expected 16..=510.",
            config.mic_bitrate_kbps,
        );
    }
    if config.max_queued_mic_frames == 0 {
        bail!("max_queued_mic_frames must be greater than zero.");
    }
    if config.mic_enabled && mic_factory.is_none() {
        bail!("mic_enabled is true but no MicInputFactory was provided.");
    }
    Ok(())
}

fn handle_server_frame(
    frame: Frame,
    jitter: &mut JitterBuffer,
    write_queue: &mut WriteQueue,
    arrival: Duration,
    ping_sent_at: &mut Option<Instant>,
) -> Result<bool> {
    match frame {
        Frame::AudioPacket {
            stream_id,
            seq,
            timestamp_samples: _,
            opus_data,
        } => {
            if stream_id == STREAM_PLAYBACK {
                jitter.push_audio(seq, opus_data, arrival);
            }
            Ok(true)
        },
        Frame::Silence {
            stream_id,
            seq,
            timestamp_samples: _,
        } => {
            if stream_id == STREAM_PLAYBACK {
                jitter.push_silence(seq, arrival);
            }
            Ok(true)
        },
        Frame::Ping => {
            if !write_queue.enqueue_frame(&Frame::Pong)? {
                bail!("Client outbound write queue overflowed.");
            }
            Ok(true)
        },
        Frame::Pong => {
            *ping_sent_at = None;
            Ok(true)
        },
        Frame::Error(msg) => {
            warn!("audiofwdd sent error: {msg}");
            Ok(false)
        },
        other => {
            bail!("Unexpected frame from audiofwdd after handshake: {other:?}.");
        },
    }
}

/// Runs a single `audiofwd` playback (and optional reverse mic) session over
/// an already-connected `UnixStream` until server EOF, fatal error, or
/// `shutdown_fd` readability.
///
/// Always drops local mic capture immediately and pauses `playback` cleanly
/// before returning.
pub fn run_client_on_stream<D: AudioDecoder, P: AudioPlayback, M: MicInputFactory>(
    mut stream: UnixStream,
    config: ClientConfig,
    decoder: &mut D,
    playback: &mut P,
    mic_factory: Option<&M>,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<SessionOutcome> {
    validate_client_config(&config, decoder, playback, mic_factory)?;

    let client_flags = if config.mic_enabled {
        HELLO_FLAG_MIC_ENABLED
    } else {
        0
    };
    let client_hello = Frame::ClientHello {
        requested_bitrate_kbps: config.requested_bitrate_kbps,
        requested_dtx: config.requested_dtx,
        flags: client_flags,
    };
    let mut hello_wire = Vec::from(MAGIC_HEADER.as_slice());
    hello_wire.extend_from_slice(&encode_frame_vec(&client_hello)?);
    stream
        .write_all(&hello_wire)
        .context("Failed to send ClientHello handshake to audiofwdd.")?;
    stream
        .set_nonblocking(true)
        .context("Failed to set client socket non-blocking.")?;

    let mut frame_decoder = FrameDecoder::new();
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let (bitrate_bps, dtx_enabled, server_flags) =
        match read_server_handshake(&mut stream, &mut frame_decoder, shutdown_fd, deadline)? {
            ServerHandshakeResult::Shutdown => return Ok(SessionOutcome::Shutdown),
            ServerHandshakeResult::Ready {
                bitrate_bps,
                dtx_enabled,
                flags,
            } => (bitrate_bps, dtx_enabled, flags),
        };

    let mut mic: Option<ActiveMic<M::Capture, M::Encoder>> = if config.mic_enabled {
        if server_flags & HELLO_FLAG_MIC_ENABLED != 0 {
            let factory = mic_factory.expect("validated mic_factory present when mic_enabled");
            init_active_mic(&config, factory)
        } else {
            warn!(
                "Requested microphone forwarding, but audiofwdd declined it (mic disabled or virtual mic unavailable); continuing with playback only.",
            );
            None
        }
    } else {
        None
    };

    info!(
        bitrate_kbps = bitrate_bps / 1000,
        dtx = dtx_enabled,
        mic = mic.is_some(),
        min_jitter_ms = config.jitter.min_frames * FRAME_DURATION_MS as usize,
        max_jitter_ms = config.jitter.max_frames * FRAME_DURATION_MS as usize,
        "Connected to audiofwdd; audio session ready.",
    );

    let session_start = Instant::now();
    let mut write_queue = WriteQueue::default();
    let mut last_rx = Instant::now();
    let mut ping_sent_at: Option<Instant> = None;

    let mut driver = PlayoutDriver::new(
        JitterBuffer::new(config.jitter),
        decoder,
        playback,
        config.idle_pause_frames,
        "local-playback",
    );

    // Drain any frames pipelined immediately behind ServerHello.
    let mut running = true;
    while running {
        match frame_decoder.next_frame()? {
            Some(frame) => {
                last_rx = Instant::now();
                running = handle_server_frame(
                    frame,
                    &mut driver.jitter,
                    &mut write_queue,
                    session_start.elapsed(),
                    &mut ping_sent_at,
                )?;
            },
            None => break,
        }
    }
    if running && !write_queue.is_empty() {
        write_queue.flush_to(&mut stream)?;
    }

    let mut next_tick: Option<Instant> = if driver.is_parked_idle() {
        None
    } else {
        Some(Instant::now())
    };
    let mut read_buf = [0u8; READ_CHUNK_SIZE];
    let mut mic_pcm_buf = [0i16; MONO_FRAME_SAMPLES];
    let mut shutdown = false;

    while running {
        let now = Instant::now();
        driver.advance_ticks(&mut next_tick, now);

        // Drive local mic reopen cooldown or suspend-silence markers.
        if let Some(active_mic) = mic.as_mut() {
            if active_mic.capture.is_none() {
                if active_mic.retry_at.is_some_and(|at| now >= at)
                    && let Some(factory) = mic_factory
                {
                    match factory.open_capture() {
                        Ok(cap) if cap.layout() == ChannelLayout::Mono => {
                            active_mic.sender.on_capture_reopened(Instant::now());
                            active_mic.capture = Some(cap);
                            active_mic.retry_at = None;
                            info!("Reopened local microphone capture stream.");
                        },
                        Ok(cap) => {
                            warn!(
                                layout = ?cap.layout(),
                                "Reopened local microphone capture returned non-mono layout; retrying later.",
                            );
                            active_mic.retry_at = Some(Instant::now() + config.mic_retry_interval);
                        },
                        Err(err) => {
                            warn!(
                                retry_ms = config.mic_retry_interval.as_millis(),
                                "Failed to reopen local microphone capture ({err:#}); will retry.",
                            );
                            active_mic.retry_at = Some(Instant::now() + config.mic_retry_interval);
                        },
                    }
                }
            } else {
                match active_mic.sender.maybe_emit_suspend_silence(
                    &mut write_queue,
                    config.mic_suspend_timeout,
                    config.mic_suspend_keepalive,
                    config.max_queued_mic_frames,
                ) {
                    Ok(true) => {
                        if let Err(err) = write_queue.flush_to(&mut stream) {
                            debug!("Client socket write error during mic silence flush: {err}");
                            break;
                        }
                    },
                    Ok(false) => {},
                    Err(err) => {
                        warn!("Failed encoding local mic suspend silence marker: {err:#}");
                    },
                }
            }
        }

        // Liveness keepalive ping/timeout check.
        if let Some(sent_at) = ping_sent_at {
            if sent_at.elapsed() >= config.keepalive_timeout {
                warn!("Keepalive ping timed out; disconnecting from audiofwdd.");
                break;
            }
        } else if last_rx.elapsed() >= config.keepalive_interval {
            if !write_queue.enqueue_frame(&Frame::Ping)? {
                warn!("Outbound write queue full during keepalive ping; disconnecting.");
                break;
            }
            ping_sent_at = Some(Instant::now());
            if let Err(err) = write_queue.flush_to(&mut stream) {
                debug!("Socket write error while sending keepalive ping: {err}");
                break;
            }
        }

        let keepalive_deadline = match ping_sent_at {
            Some(sent_at) => sent_at + config.keepalive_timeout,
            None => last_rx + config.keepalive_interval,
        };
        let mut wake_deadline = match next_tick {
            Some(tick_due) => tick_due.min(keepalive_deadline),
            None => keepalive_deadline,
        };
        if let Some(active_mic) = mic.as_ref() {
            wake_deadline = wake_deadline.min(active_mic.next_deadline(&config));
        }
        let remaining = wake_deadline.saturating_duration_since(Instant::now());
        let poll_timeout = if remaining.is_zero() {
            PollTimeout::ZERO
        } else {
            let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
            PollTimeout::from(ms.max(1))
        };

        let mut sock_events = PollFlags::POLLIN;
        if !write_queue.is_empty() {
            sock_events |= PollFlags::POLLOUT;
        }
        let mut fds = Vec::with_capacity(3);
        fds.push(PollFd::new(stream.as_fd(), sock_events));
        fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));
        if let Some(cap) = mic.as_ref().and_then(|m| m.capture.as_ref()) {
            fds.push(PollFd::new(cap.poll_fd(), PollFlags::POLLIN));
        }
        poll_interruptible(&mut fds, poll_timeout)?;

        let sock_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let shut_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let mic_revents = fds
            .get(2)
            .and_then(PollFd::revents)
            .unwrap_or_else(PollFlags::empty);

        if shut_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL) {
            debug!("Client received shutdown signal.");
            shutdown = true;
            break;
        }

        let mut eof = false;
        let mut enqueued_output = false;

        if sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP) {
            loop {
                match stream.read(&mut read_buf) {
                    Ok(0) => {
                        eof = true;
                        break;
                    },
                    Ok(n) => frame_decoder.push_bytes(&read_buf[..n]),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => {
                        debug!("Client socket read error: {err}");
                        eof = true;
                        break;
                    },
                }
            }

            let arrival = session_start.elapsed();
            let was_parked = driver.is_parked_idle();
            let queued_before = write_queue.queued_bytes();
            while running {
                match frame_decoder.next_frame() {
                    Ok(Some(frame)) => {
                        last_rx = Instant::now();
                        running = handle_server_frame(
                            frame,
                            &mut driver.jitter,
                            &mut write_queue,
                            arrival,
                            &mut ping_sent_at,
                        )?;
                    },
                    Ok(None) => break,
                    Err(err) => {
                        warn!("Server frame decode error: {err}");
                        running = false;
                    },
                }
            }
            if write_queue.queued_bytes() > queued_before {
                enqueued_output = true;
            }
            if was_parked && !driver.is_parked_idle() && next_tick.is_none() {
                next_tick = Some(Instant::now());
            }
        }

        if running
            && !eof
            && mic_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR)
            && let Some(active_mic) = mic.as_mut()
        {
            let mut drop_capture_reason: Option<String> = None;
            if let Some(cap) = active_mic.capture.as_mut() {
                loop {
                    match cap.try_read_frame(&mut mic_pcm_buf) {
                        Ok(CaptureRead::Frame) => {
                            match active_mic.sender.handle_captured_pcm(
                                &mic_pcm_buf,
                                &mut write_queue,
                                config.max_queued_mic_frames,
                            ) {
                                Ok(enqueued) => enqueued_output |= enqueued,
                                Err(err) => {
                                    drop_capture_reason =
                                        Some(format!("Opus mic encode failed ({err:#})"));
                                    break;
                                },
                            }
                        },
                        Ok(CaptureRead::WouldBlock) => break,
                        Ok(CaptureRead::Eof) => {
                            drop_capture_reason = Some("stream reached EOF".to_string());
                            break;
                        },
                        Err(err) => {
                            drop_capture_reason = Some(format!("read error ({err})"));
                            break;
                        },
                    }
                }
            }
            if let Some(reason) = drop_capture_reason {
                warn!(
                    retry_ms = config.mic_retry_interval.as_millis(),
                    "Local microphone capture {reason}; closing mic while keeping playback alive and retrying.",
                );
                active_mic.capture = None;
                active_mic.retry_at = Some(Instant::now() + config.mic_retry_interval);
                match active_mic
                    .sender
                    .on_capture_lost(&mut write_queue, config.max_queued_mic_frames)
                {
                    Ok(emitted) => enqueued_output |= emitted,
                    Err(err) => {
                        warn!("Failed encoding local mic loss silence marker: {err:#}");
                    },
                }
            }
        }

        if !write_queue.is_empty()
            && (sock_revents.contains(PollFlags::POLLOUT) || enqueued_output)
            && let Err(err) = write_queue.flush_to(&mut stream)
        {
            debug!("Client socket write error: {err}");
            break;
        }

        if eof || sock_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
            break;
        }
    }

    // Drop local mic capture immediately so the local microphone indicator
    // turns off right away on disconnect or shutdown.
    drop(mic);
    let (_dec, playback) = driver.into_parts();
    if let Err(err) = playback.pause_idle() {
        debug!("Playback pause on session exit returned error: {err:#}");
    }
    if shutdown {
        Ok(SessionOutcome::Shutdown)
    } else {
        Ok(SessionOutcome::Disconnected {
            handshake_completed: true,
        })
    }
}

/// Connects to `socket_path` and runs [`run_client_on_stream`], automatically
/// reconnecting with bounded exponential backoff (`200 ms..=5 s` by default)
/// when `config.reconnect` is `true`.
pub fn run_client<D: AudioDecoder, P: AudioPlayback, M: MicInputFactory>(
    socket_path: &Path,
    config: ClientConfig,
    mut decoder: D,
    mut playback: P,
    mic_factory: Option<&M>,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    validate_client_config(&config, &decoder, &playback, mic_factory)?;
    let mut backoff = config.reconnect_initial_backoff;

    loop {
        if is_shutdown_signaled(shutdown_fd)? {
            break;
        }

        match UnixStream::connect(socket_path) {
            Ok(stream) => {
                if let Err(err) = decoder.reset() {
                    debug!("Decoder reset before session returned error: {err:#}");
                }
                match run_client_on_stream(
                    stream,
                    config,
                    &mut decoder,
                    &mut playback,
                    mic_factory,
                    shutdown_fd,
                ) {
                    Ok(SessionOutcome::Shutdown) => break,
                    Ok(SessionOutcome::Disconnected {
                        handshake_completed,
                    }) => {
                        if !config.reconnect {
                            break;
                        }
                        if handshake_completed {
                            backoff = config.reconnect_initial_backoff;
                        }
                        info!(
                            retry_ms = backoff.as_millis(),
                            "Disconnected from audiofwdd; will reconnect.",
                        );
                    },
                    Err(err) => {
                        if !config.reconnect {
                            if let Err(pause_err) = playback.pause_idle() {
                                debug!("Playback pause on fatal error returned: {pause_err:#}");
                            }
                            return Err(err);
                        }
                        warn!(
                            retry_ms = backoff.as_millis(),
                            "audiofwd session error ({err:#}); will reconnect.",
                        );
                    },
                }
            },
            Err(err) => {
                if !config.reconnect {
                    return Err(err).with_context(|| {
                        format!(
                            "Failed to connect to audiofwdd at {}.",
                            socket_path.display(),
                        )
                    });
                }
                debug!(
                    socket = %socket_path.display(),
                    retry_ms = backoff.as_millis(),
                    "Waiting for audiofwdd socket ({err}); will retry.",
                );
            },
        }

        if let Err(err) = playback.pause_idle() {
            debug!("Playback pause before reconnect backoff returned error: {err:#}");
        }
        if wait_for_backoff_or_shutdown(backoff, shutdown_fd)? {
            break;
        }
        backoff = next_reconnect_backoff(backoff, config.reconnect_max_backoff);
    }

    if let Err(err) = playback.pause_idle() {
        debug!("Playback pause on client exit returned error: {err:#}");
    }
    Ok(())
}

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

//! Local `audiofwd` playback (and optional opt-in reverse microphone) client
//! with `poll(2)` + suspend-aware `BootTime` playout ticker, adaptive jitter
//! buffer + PI Hermite fractional resampler, Opus FEC/PLC fade-out & clickless
//! resume fade-in, shared-host AV lip-sync (`Frame::ClockSync` + 64-byte
//! seqlock shm), extended-DTX playback idle pause, and healthy-session-gated
//! bounded reconnect backoff.

#![forbid(unsafe_code)]

use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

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

use crate::av_sync::AvSyncController;
use crate::av_sync::AvSyncShm;
use crate::av_sync::VideoSyncSnapshot;
use crate::codec::AudioDecoder;
use crate::codec::AudioEncoder;
use crate::codec::AudioEncoderFactory;
use crate::codec::ChannelLayout;
use crate::codec::OpusAudioEncoder;
use crate::codec::OpusAudioEncoderFactory;
use crate::dtx::DtxConfig;
use crate::jitter::DEFAULT_IDLE_PAUSE_FRAMES;
use crate::jitter::JitterBuffer;
use crate::jitter::JitterConfig;
use crate::jitter::PlayoutDriver;
use crate::protocol::DEFAULT_MIC_BITRATE_KBPS;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::FrameDuration;
use crate::protocol::HELLO_FLAG_MIC_ENABLED;
use crate::protocol::MAGIC_HEADER;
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
use crate::time::BootTime;
use crate::time::DEFAULT_KEEPALIVE_INTERVAL;
use crate::time::DEFAULT_KEEPALIVE_TIMEOUT;
use crate::time::KeepaliveAction;
use crate::time::KeepaliveState;
use crate::time::monotonic_now_us;

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;

/// Default initial reconnect backoff (`200 ms`).
pub const DEFAULT_RECONNECT_INITIAL_BACKOFF: Duration = Duration::from_millis(200);

/// Default maximum reconnect backoff (`5 s`).
pub const DEFAULT_RECONNECT_MAX_BACKOFF: Duration = Duration::from_secs(5);

/// Minimum healthy session duration (`5 s`) before resetting reconnect backoff
/// back to [`DEFAULT_RECONNECT_INITIAL_BACKOFF`].
pub const DEFAULT_MIN_HEALTHY_SESSION: Duration = Duration::from_secs(5);

/// Default cooldown (`2 s`) before retrying local microphone capture after
/// unplug, EOF, or startup failure while keeping playback uninterrupted.
pub const DEFAULT_MIC_RETRY_INTERVAL: Duration = Duration::from_secs(2);

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const READ_CHUNK_SIZE: usize = 8192;
const MAX_FRAMES_PER_TICK: usize = 32;
const AV_SYNC_UPDATE_INTERVAL: Duration = Duration::from_millis(500);

/// Factory opening a local mono microphone capture stream and encoder when the
/// user opts into `--mic` and the server confirms [`HELLO_FLAG_MIC_ENABLED`].
pub trait MicInputFactory: Send + Sync {
    /// Concrete mono capture handle reading local microphone PCM.
    type Capture: AudioCapture;
    /// Concrete mono encoder compressing microphone PCM into [`STREAM_MIC`].
    type Encoder: AudioEncoder;

    /// Opens local microphone capture configured for `frame_duration`.
    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture>;

    /// Creates a mono VoIP encoder for `bitrate_kbps`, `dtx_enabled`, and
    /// `frame_duration`.
    fn create_encoder(
        &self,
        bitrate_kbps: u16,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder>;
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

    fn frame_samples(&self) -> usize {
        match *self {}
    }

    fn encode_frame(&mut self, _pcm: &[i16], _out: &mut Vec<u8>) -> Result<()> {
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

    fn open_capture(&self, _frame_duration: FrameDuration) -> Result<Self::Capture> {
        bail!("Local microphone capture is disabled.")
    }

    fn create_encoder(
        &self,
        _bitrate_kbps: u16,
        _dtx_enabled: bool,
        _frame_duration: FrameDuration,
    ) -> Result<Self::Encoder> {
        bail!("Local microphone capture is disabled.")
    }
}

/// Production [`MicInputFactory`] spawning 1-channel `parec` (tagged with
/// `media.role=phone` and `filter.want=echo-cancel`) and mono VoIP
/// `Signal::Voice` [`OpusAudioEncoder`] instances.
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

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        self.capture.open_capture(frame_duration)
    }

    fn create_encoder(
        &self,
        bitrate_kbps: u16,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder> {
        self.encoder
            .create_encoder(bitrate_kbps, dtx_enabled, frame_duration)
    }
}

/// Configuration for the local `audiofwd` playback (and optional reverse mic)
/// client.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ClientConfig {
    /// Optional target Opus bitrate override requested in `ClientHello`.
    pub requested_bitrate_kbps: Option<u16>,
    /// Optional DTX silence suppression override requested in `ClientHello`.
    pub requested_dtx: Option<bool>,
    /// Optional preferred Opus frame duration (`10 ms` or `20 ms`).
    pub requested_frame_duration: Option<FrameDuration>,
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
    /// Minimum session lifetime required before resetting reconnect backoff.
    pub min_healthy_session: Duration,
    /// Idle period before sending a `Frame::Ping` liveness probe.
    pub keepalive_interval: Duration,
    /// Maximum wait for `Frame::Pong` after sending a keepalive `Frame::Ping`.
    pub keepalive_timeout: Duration,
    /// Optional 64-byte `0o600` seqlock shm file shared with standalone `wprsc`
    /// for shared-host `CLOCK_MONOTONIC` AV lip-sync.
    pub av_sync_shm_path: Option<PathBuf>,
    /// Optional estimated local DAC/sink output latency in milliseconds for
    /// AV lip-sync (`None` defaults to one negotiated frame duration).
    pub output_latency_ms: Option<u32>,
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
            requested_frame_duration: None,
            jitter: JitterConfig::default(),
            idle_pause_frames: DEFAULT_IDLE_PAUSE_FRAMES,
            reconnect: true,
            reconnect_initial_backoff: DEFAULT_RECONNECT_INITIAL_BACKOFF,
            reconnect_max_backoff: DEFAULT_RECONNECT_MAX_BACKOFF,
            min_healthy_session: DEFAULT_MIN_HEALTHY_SESSION,
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            keepalive_timeout: DEFAULT_KEEPALIVE_TIMEOUT,
            av_sync_shm_path: None,
            output_latency_ms: None,
            mic_enabled: false,
            mic_bitrate_kbps: DEFAULT_MIC_BITRATE_KBPS,
            mic_dtx: true,
            mic_dtx_config: DtxConfig::mic_default(),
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
    /// Peer closed or errored out; `handshake_completed` and `session_duration`
    /// gate whether reconnect backoff resets.
    Disconnected {
        handshake_completed: bool,
        session_duration: Duration,
    },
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
    let deadline = BootTime::now() + duration;
    loop {
        let Some(remaining) = deadline.checked_duration_since(BootTime::now()) else {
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

fn timeout_until(deadline: BootTime) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(BootTime::now())?;
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

enum ServerHandshakeResult {
    Ready {
        bitrate_bps: u32,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
        mic_granted: bool,
    },
    Shutdown,
}

fn read_server_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: BootTime,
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
                    if sample_rate != SAMPLE_RATE || channels != STEREO_CHANNELS {
                        bail!(
                            "Unsupported server audio format: rate={sample_rate}, channels={channels} (expected 48000 Hz, 2 ch).",
                        );
                    }
                    let frame_duration = FrameDuration::from_samples_per_ch(frame_samples)?;
                    Ok(ServerHandshakeResult::Ready {
                        bitrate_bps,
                        dtx_enabled,
                        frame_duration,
                        mic_granted: flags & HELLO_FLAG_MIC_ENABLED != 0,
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
        let cap = decoder.remaining_capacity().min(scratch.len());
        if cap == 0 {
            bail!("Server handshake exceeded frame decoder buffer limit.");
        }
        match stream.read(&mut scratch[..cap]) {
            Ok(0) => return Err(ProtocolError::UnexpectedEof.into()),
            Ok(n) => decoder.push_bytes(&scratch[..n])?,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => continue,
            Err(err) => return Err(err.into()),
        }
    }
}

fn handle_server_frame<D: AudioDecoder, P: AudioPlayback>(
    frame: Frame,
    driver: &mut PlayoutDriver<D, P>,
    av_sync: &mut AvSyncController,
    video_snapshot: Option<VideoSyncSnapshot>,
    write_queue: &mut WriteQueue,
    arrival: Duration,
    now: BootTime,
) -> Result<bool> {
    match frame {
        Frame::AudioPacket {
            stream_id,
            seq,
            timestamp_samples,
            opus_data,
        } => {
            if stream_id == STREAM_PLAYBACK {
                if driver.in_reinit_drop_window(now) {
                    return Ok(true);
                }
                if av_sync.should_shed_stale_audio(
                    timestamp_samples,
                    video_snapshot,
                    monotonic_now_us(),
                ) {
                    debug!(
                        seq,
                        timestamp_samples,
                        "Shedding stale post-hiccup audio frame >200 ms behind live video.",
                    );
                    return Ok(true);
                }
                driver
                    .jitter
                    .push_audio_ts(seq, timestamp_samples, opus_data, arrival);
            }
            Ok(true)
        },
        Frame::Silence {
            stream_id,
            seq,
            timestamp_samples: _,
        } => {
            if stream_id == STREAM_PLAYBACK {
                driver.jitter.push_silence(seq, arrival);
            }
            Ok(true)
        },
        Frame::ClockSync {
            stream_id,
            timestamp_samples,
            monotonic_us,
        } => {
            if stream_id == STREAM_PLAYBACK {
                av_sync.on_clock_sync(timestamp_samples, monotonic_us);
            }
            Ok(true)
        },
        Frame::Ping => {
            if !write_queue.enqueue_frame(&Frame::Pong)? {
                bail!("Client outbound write queue overflowed.");
            }
            Ok(true)
        },
        Frame::Pong => Ok(true),
        Frame::Error(msg) => {
            warn!("audiofwdd sent error: {msg}");
            Ok(false)
        },
        other => {
            bail!("Unexpected frame from audiofwdd after handshake: {other:?}.");
        },
    }
}

fn try_open_av_sync_shm(path: &Path) -> Option<AvSyncShm> {
    match AvSyncShm::open_existing_rw(path) {
        Ok(Some(shm)) => Some(shm),
        Ok(None) => None,
        Err(err) => match AvSyncShm::open_existing_readonly(path) {
            Ok(Some(shm)) => Some(shm),
            Ok(None) => None,
            Err(_) => {
                debug!(path = %path.display(), "Skipping AV sync shm: {err:#}");
                None
            },
        },
    }
}

struct ActiveMic<C: AudioCapture, E: AudioEncoder> {
    capture: Option<C>,
    sender: CaptureSender<E>,
    pcm_buf: Vec<i16>,
    retry_at: Option<BootTime>,
}

impl<C: AudioCapture, E: AudioEncoder> ActiveMic<C, E> {
    fn maybe_reopen<MF: MicInputFactory<Capture = C, Encoder = E>>(
        &mut self,
        factory: &MF,
        frame_duration: FrameDuration,
        retry_interval: Duration,
        now: BootTime,
    ) {
        if self.capture.is_some() {
            return;
        }
        if let Some(due) = self.retry_at
            && now < due
        {
            return;
        }
        match factory.open_capture(frame_duration) {
            Ok(cap) => {
                if cap.layout() != ChannelLayout::Mono {
                    warn!(
                        layout = ?cap.layout(),
                        "Local microphone factory returned non-mono capture; retrying later.",
                    );
                    self.retry_at = Some(now + retry_interval);
                    return;
                }
                info!("Opened local mono microphone capture stream.");
                self.capture = Some(cap);
                self.retry_at = None;
            },
            Err(err) => {
                warn!(
                    retry_ms = retry_interval.as_millis(),
                    "Failed to open local microphone capture ({err:#}); will retry.",
                );
                self.retry_at = Some(now + retry_interval);
            },
        }
    }
}

/// Runs a single `audiofwd` playback (and optional reverse microphone) session
/// over an already-connected `UnixStream` until server EOF, fatal error, or
/// `shutdown_fd` readability.
///
/// Always pauses `playback` and drops any local microphone capture cleanly
/// before returning.
pub fn run_client_on_stream<D: AudioDecoder, P: AudioPlayback, MF: MicInputFactory>(
    mut stream: UnixStream,
    config: &ClientConfig,
    decoder: &mut D,
    playback: &mut P,
    mic_factory: Option<&MF>,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<SessionOutcome> {
    if config.mic_enabled && !is_valid_bitrate_kbps(config.mic_bitrate_kbps) {
        bail!(
            "Invalid mic_bitrate_kbps {}: expected 16..=510.",
            config.mic_bitrate_kbps,
        );
    }

    let request_mic = config.mic_enabled && mic_factory.is_some();
    let mut client_flags = config
        .requested_frame_duration
        .map_or(0, FrameDuration::hello_flag);
    if request_mic {
        client_flags |= HELLO_FLAG_MIC_ENABLED;
    }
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
    let deadline = BootTime::now() + HANDSHAKE_TIMEOUT;
    let (bitrate_bps, dtx_enabled, frame_duration, mic_granted) =
        match read_server_handshake(&mut stream, &mut frame_decoder, shutdown_fd, deadline)? {
            ServerHandshakeResult::Shutdown => return Ok(SessionOutcome::Shutdown),
            ServerHandshakeResult::Ready {
                bitrate_bps,
                dtx_enabled,
                frame_duration,
                mic_granted,
            } => (bitrate_bps, dtx_enabled, frame_duration, mic_granted),
        };

    playback.configure_frame_duration(frame_duration);
    let jitter_cfg = config.jitter.with_frame_duration(frame_duration);
    let session_start = BootTime::now();

    let mut active_mic: Option<ActiveMic<MF::Capture, MF::Encoder>> = if request_mic && mic_granted
    {
        let factory = mic_factory.expect("request_mic implies mic_factory.is_some()");
        match factory.create_encoder(config.mic_bitrate_kbps, config.mic_dtx, frame_duration) {
            Ok(mic_enc) => {
                let mut mic_dtx_cfg = config.mic_dtx_config;
                mic_dtx_cfg.enabled = config.mic_dtx;
                let mut mic = ActiveMic {
                    capture: None,
                    sender: CaptureSender::new(
                        STREAM_MIC,
                        frame_duration,
                        mic_enc,
                        mic_dtx_cfg,
                        false,
                        session_start,
                    ),
                    pcm_buf: vec![0i16; ChannelLayout::Mono.frame_samples(frame_duration)],
                    retry_at: None,
                };
                mic.maybe_reopen(
                    factory,
                    frame_duration,
                    config.mic_retry_interval,
                    session_start,
                );
                Some(mic)
            },
            Err(err) => {
                warn!("Failed to initialize mono mic encoder ({err:#}); continuing playback-only.");
                None
            },
        }
    } else {
        if request_mic && !mic_granted {
            warn!("audiofwdd declined reverse microphone forwarding; continuing playback-only.");
        }
        None
    };

    info!(
        bitrate_kbps = bitrate_bps / 1000,
        dtx = dtx_enabled,
        frame_ms = frame_duration.duration_ms(),
        mic = active_mic.is_some(),
        min_jitter_ms = jitter_cfg.min_frames * jitter_cfg.frame_duration_ms as usize,
        max_jitter_ms = jitter_cfg.max_frames * jitter_cfg.frame_duration_ms as usize,
        "Connected to audiofwdd; playback stream ready.",
    );

    let mut write_queue = WriteQueue::default();
    let mut keepalive = KeepaliveState::new(
        config.keepalive_interval,
        config.keepalive_timeout,
        session_start,
    );
    let output_latency_us = config
        .output_latency_ms
        .map(|ms| ms.saturating_mul(1000))
        .or_else(|| playback.estimated_output_latency_us())
        .unwrap_or_else(|| frame_duration.duration_ms().saturating_mul(1000));
    let mut av_sync = AvSyncController::new_48khz(output_latency_us);
    let mut av_sync_shm = config
        .av_sync_shm_path
        .as_deref()
        .and_then(try_open_av_sync_shm);
    let mut last_av_sync_update = session_start;

    let mut driver = PlayoutDriver::new(
        JitterBuffer::new(jitter_cfg),
        decoder,
        playback,
        frame_duration,
        config.idle_pause_frames,
        "playback",
    );

    let mut running = true;
    let mut pipelined = 0usize;
    while running && pipelined < MAX_FRAMES_PER_TICK {
        match frame_decoder.next_frame()? {
            Some(frame) => {
                pipelined += 1;
                let now = BootTime::now();
                keepalive.on_rx(now);
                let video_snap = av_sync_shm
                    .as_ref()
                    .and_then(AvSyncShm::read_video_snapshot);
                running = handle_server_frame(
                    frame,
                    &mut driver,
                    &mut av_sync,
                    video_snap,
                    &mut write_queue,
                    now.saturating_duration_since(session_start),
                    now,
                )?;
            },
            None => break,
        }
    }
    if running && !write_queue.is_empty() {
        write_queue.flush_to(&mut stream)?;
    }

    let mut next_tick: Option<BootTime> = if driver.is_parked_idle() {
        None
    } else {
        Some(BootTime::now())
    };
    let mut read_buf = [0u8; READ_CHUNK_SIZE];
    let mut shutdown = false;

    while running {
        let now = BootTime::now();
        driver.advance_ticks(&mut next_tick, now);

        if let Some(mic) = &mut active_mic
            && let Some(factory) = mic_factory
        {
            mic.maybe_reopen(factory, frame_duration, config.mic_retry_interval, now);
            if mic.capture.is_some() {
                match mic.sender.maybe_emit_periodic(
                    &mut write_queue,
                    config.mic_suspend_timeout,
                    config.mic_suspend_keepalive,
                    config.max_queued_mic_frames,
                    now,
                ) {
                    Ok(true) => {
                        if let Err(err) = write_queue.flush_to(&mut stream) {
                            debug!("Socket write error flushing mic suspend frame: {err}");
                            break;
                        }
                    },
                    Ok(false) => {},
                    Err(err) => {
                        warn!("Failed emitting mic suspend silence frame: {err:#}");
                        break;
                    },
                }
            }
        }

        if now.saturating_duration_since(last_av_sync_update) >= AV_SYNC_UPDATE_INTERVAL {
            last_av_sync_update = now;
            if config.output_latency_ms.is_none()
                && let Some(est_us) = driver.playback.estimated_output_latency_us()
            {
                av_sync.set_output_latency_us(est_us);
            }
            if av_sync_shm.is_none()
                && let Some(path) = config.av_sync_shm_path.as_deref()
            {
                av_sync_shm = try_open_av_sync_shm(path);
            }
            if let Some(playout_ts) = driver.jitter.last_played_timestamp_samples() {
                let video_snap = av_sync_shm
                    .as_ref()
                    .and_then(AvSyncShm::read_video_snapshot);
                let local_mono_us = monotonic_now_us();
                if let Some((decision, telemetry)) = av_sync.update(
                    playout_ts,
                    driver.queued_playout_us(),
                    local_mono_us,
                    video_snap,
                ) {
                    let extra_frames = (decision.extra_audio_delay_ms
                        / f64::from(frame_duration.duration_ms()))
                    .round() as usize;
                    driver.jitter.set_extra_target_frames(extra_frames);
                    if let Some(shm) = &av_sync_shm {
                        shm.write_audio_telemetry(telemetry);
                    }
                    if video_snap.is_some() {
                        debug!(
                            av_skew_ms = format_args!("{:.1}", decision.av_skew_ms),
                            extra_audio_delay_ms =
                                format_args!("{:.1}", decision.extra_audio_delay_ms),
                            recommended_video_delay_ms =
                                format_args!("{:.1}", decision.recommended_video_delay_ms),
                            "Updated shared-host AV lip-sync state.",
                        );
                    }
                }
            }
        }

        match keepalive.poll(now) {
            KeepaliveAction::Idle => {},
            KeepaliveAction::SendPing => {
                if !write_queue.enqueue_frame(&Frame::Ping)? {
                    warn!("Outbound write queue full during keepalive ping; disconnecting.");
                    break;
                }
                if let Err(err) = write_queue.flush_to(&mut stream) {
                    debug!("Socket write error while sending keepalive ping: {err}");
                    break;
                }
            },
            KeepaliveAction::TimedOut => {
                warn!("Keepalive ping timed out; disconnecting from audiofwdd.");
                break;
            },
        }

        let poll_timeout = if frame_decoder.has_complete_frame() {
            PollTimeout::ZERO
        } else {
            let mut wake_deadline: Option<BootTime> = keepalive.next_deadline();
            if let Some(tick_due) = next_tick {
                wake_deadline = Some(match wake_deadline {
                    Some(cur) => cur.min(tick_due),
                    None => tick_due,
                });
            }
            if config.av_sync_shm_path.is_some() && !driver.is_parked_idle() {
                let sync_due = last_av_sync_update + AV_SYNC_UPDATE_INTERVAL;
                wake_deadline = Some(match wake_deadline {
                    Some(cur) => cur.min(sync_due),
                    None => sync_due,
                });
            }
            if let Some(mic) = &active_mic {
                let mic_due = if mic.capture.is_some() {
                    Some(mic.sender.next_periodic_deadline(
                        config.mic_suspend_timeout,
                        config.mic_suspend_keepalive,
                    ))
                } else {
                    mic.retry_at
                };
                if let Some(due) = mic_due {
                    wake_deadline = Some(match wake_deadline {
                        Some(cur) => cur.min(due),
                        None => due,
                    });
                }
            }
            match wake_deadline {
                None => PollTimeout::NONE,
                Some(deadline) => {
                    let remaining = deadline.saturating_duration_since(BootTime::now());
                    if remaining.is_zero() {
                        PollTimeout::ZERO
                    } else {
                        let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
                        PollTimeout::from(ms.max(1))
                    }
                },
            }
        };

        let mut sock_events = PollFlags::POLLIN;
        if !write_queue.is_empty() {
            sock_events |= PollFlags::POLLOUT;
        }
        let mut fds = Vec::with_capacity(3);
        fds.push(PollFd::new(stream.as_fd(), sock_events));
        fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));
        let has_mic_fd = if let Some(mic) = &active_mic
            && let Some(cap) = &mic.capture
        {
            fds.push(PollFd::new(cap.poll_fd(), PollFlags::POLLIN));
            true
        } else {
            false
        };
        poll_interruptible(&mut fds, poll_timeout)?;

        let sock_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let shut_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let mic_revents = if has_mic_fd {
            fds[2].revents().unwrap_or_else(PollFlags::empty)
        } else {
            PollFlags::empty()
        };
        drop(fds);

        if shut_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL) {
            debug!("Client received shutdown signal.");
            shutdown = true;
            break;
        }

        if has_mic_fd
            && mic_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR)
            && let Some(mic) = &mut active_mic
        {
            let mut mic_lost = false;
            let mut frames_read = 0usize;
            if let Some(cap) = &mut mic.capture {
                while frames_read < MAX_FRAMES_PER_TICK {
                    match cap.try_read_frame(&mut mic.pcm_buf) {
                        Ok(CaptureRead::Frame) => {
                            frames_read += 1;
                            if let Err(err) = mic.sender.handle_captured_pcm(
                                &mic.pcm_buf,
                                &mut write_queue,
                                config.max_queued_mic_frames,
                            ) {
                                warn!("Failed encoding local microphone frame: {err:#}");
                                mic_lost = true;
                                break;
                            }
                        },
                        Ok(CaptureRead::WouldBlock) => break,
                        Ok(CaptureRead::Eof) => {
                            warn!(
                                retry_ms = config.mic_retry_interval.as_millis(),
                                "Local microphone capture reached EOF; will retry while keeping playback alive.",
                            );
                            mic_lost = true;
                            break;
                        },
                        Err(err) => {
                            warn!(
                                retry_ms = config.mic_retry_interval.as_millis(),
                                "Local microphone capture error ({err}); will retry while keeping playback alive.",
                            );
                            mic_lost = true;
                            break;
                        },
                    }
                }
            }
            if mic_lost {
                mic.capture = None;
                let lost_now = BootTime::now();
                mic.retry_at = Some(lost_now + config.mic_retry_interval);
                let _ = mic.sender.on_capture_lost(
                    &mut write_queue,
                    config.max_queued_mic_frames,
                    lost_now,
                );
            }
            if !write_queue.is_empty()
                && let Err(err) = write_queue.flush_to(&mut stream)
            {
                debug!("Client socket write error sending mic audio: {err}");
                break;
            }
        }

        if sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP)
            || frame_decoder.has_complete_frame()
        {
            let mut eof = false;
            let mut frames_processed = 0usize;
            let was_parked = driver.is_parked_idle();
            let video_snap = av_sync_shm
                .as_ref()
                .and_then(AvSyncShm::read_video_snapshot);

            loop {
                while running && frames_processed < MAX_FRAMES_PER_TICK {
                    match frame_decoder.next_frame() {
                        Ok(Some(frame)) => {
                            frames_processed += 1;
                            let rx_now = BootTime::now();
                            keepalive.on_rx(rx_now);
                            running = handle_server_frame(
                                frame,
                                &mut driver,
                                &mut av_sync,
                                video_snap,
                                &mut write_queue,
                                rx_now.saturating_duration_since(session_start),
                                rx_now,
                            )?;
                        },
                        Ok(None) => break,
                        Err(err) => {
                            warn!("Server frame decode error: {err}");
                            running = false;
                        },
                    }
                }
                if !running || frames_processed >= MAX_FRAMES_PER_TICK || eof {
                    break;
                }
                let cap = frame_decoder.remaining_capacity().min(read_buf.len());
                if cap == 0 {
                    warn!(
                        "Server input buffer reached cap with no decodable frame; disconnecting."
                    );
                    running = false;
                    break;
                }
                match stream.read(&mut read_buf[..cap]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    },
                    Ok(n) => {
                        if let Err(err) = frame_decoder.push_bytes(&read_buf[..n]) {
                            warn!("Server decoder overflow: {err}");
                            running = false;
                            break;
                        }
                    },
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => {
                        debug!("Client socket read error: {err}");
                        eof = true;
                        break;
                    },
                }
            }

            if was_parked && !driver.is_parked_idle() && next_tick.is_none() {
                next_tick = Some(BootTime::now());
            }

            if !write_queue.is_empty()
                && let Err(err) = write_queue.flush_to(&mut stream)
            {
                debug!("Client socket write error: {err}");
                break;
            }
            if eof {
                break;
            }
        }

        if !write_queue.is_empty()
            && sock_revents.contains(PollFlags::POLLOUT)
            && let Err(err) = write_queue.flush_to(&mut stream)
        {
            debug!("Client socket write error: {err}");
            break;
        }

        if sock_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
            break;
        }
    }

    // Immediately drop local mic capture on disconnect/shutdown so the local
    // microphone indicator turns off right away.
    drop(active_mic);
    let session_duration = session_start.elapsed();
    driver.pause_idle();
    if shutdown {
        Ok(SessionOutcome::Shutdown)
    } else {
        Ok(SessionOutcome::Disconnected {
            handshake_completed: true,
            session_duration,
        })
    }
}

/// Connects using `connect_stream` and runs [`run_client_on_stream`],
/// automatically reconnecting with bounded exponential backoff
/// (`200 ms..=5 s` by default) when `config.reconnect` is `true`.
pub fn run_client_with_connector<F, D, P, MF>(
    target_label: &str,
    mut connect_stream: F,
    config: ClientConfig,
    mut decoder: D,
    mut playback: P,
    mic_factory: Option<&MF>,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()>
where
    F: FnMut() -> Result<UnixStream>,
    D: AudioDecoder,
    P: AudioPlayback,
    MF: MicInputFactory,
{
    let mut backoff = config.reconnect_initial_backoff;

    loop {
        if is_shutdown_signaled(shutdown_fd)? {
            break;
        }

        match connect_stream() {
            Ok(stream) => {
                if let Err(err) = decoder.reset() {
                    debug!("Decoder reset before session returned error: {err:#}");
                }
                match run_client_on_stream(
                    stream,
                    &config,
                    &mut decoder,
                    &mut playback,
                    mic_factory,
                    shutdown_fd,
                ) {
                    Ok(SessionOutcome::Shutdown) => break,
                    Ok(SessionOutcome::Disconnected {
                        handshake_completed,
                        session_duration,
                    }) => {
                        if !config.reconnect {
                            break;
                        }
                        if handshake_completed && session_duration >= config.min_healthy_session {
                            backoff = config.reconnect_initial_backoff;
                        }
                        info!(
                            retry_ms = backoff.as_millis(),
                            session_ms = session_duration.as_millis(),
                            "Disconnected from audiofwdd; will reconnect.",
                        );
                    },
                    Err(err) => {
                        if !config.reconnect {
                            let _ = playback.pause_idle();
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
                    return Err(err);
                }
                debug!(
                    target = target_label,
                    retry_ms = backoff.as_millis(),
                    "Waiting for audiofwdd ({err:#}); will retry.",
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

/// Connects to `socket_path` and runs [`run_client_on_stream`], automatically
/// reconnecting with bounded exponential backoff (`200 ms..=5 s` by default)
/// when `config.reconnect` is `true`.
pub fn run_client<D: AudioDecoder, P: AudioPlayback, MF: MicInputFactory>(
    socket_path: &Path,
    config: ClientConfig,
    decoder: D,
    playback: P,
    mic_factory: Option<&MF>,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    let label = socket_path.display().to_string();
    run_client_with_connector(
        &label,
        || {
            UnixStream::connect(socket_path).with_context(|| {
                format!(
                    "Failed to connect to audiofwdd at {}.",
                    socket_path.display(),
                )
            })
        },
        config,
        decoder,
        playback,
        mic_factory,
        shutdown_fd,
    )
}

impl<D: AudioDecoder> AudioDecoder for &mut D {
    fn layout(&self) -> ChannelLayout {
        (**self).layout()
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()> {
        (**self).decode_packet(packet, out)
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        (**self).decode_fec(next_packet, out)
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        (**self).decode_plc(out)
    }

    fn reset(&mut self) -> Result<()> {
        (**self).reset()
    }
}

impl<P: AudioPlayback> AudioPlayback for &mut P {
    fn layout(&self) -> ChannelLayout {
        (**self).layout()
    }

    fn configure_frame_duration(&mut self, frame_duration: FrameDuration) {
        (**self).configure_frame_duration(frame_duration);
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        (**self).write_frame(pcm)
    }

    fn pause_idle(&mut self) -> Result<()> {
        (**self).pause_idle()
    }

    fn is_active(&self) -> bool {
        (**self).is_active()
    }
}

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

//! Single-active-client `audiofwdd` server with clean client displacement,
//! lazy audio capture (0% idle CPU while detached), DTX silence suppression,
//! latency-bounded outbound congestion dropping, and optional lazy-then-persistent
//! reverse mono microphone forwarding.

#![forbid(unsafe_code)]

use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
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
use crate::codec::OpusAudioDecoder;
use crate::dtx::DtxAction;
use crate::dtx::DtxConfig;
use crate::dtx::SilenceDetector;
use crate::jitter::DEFAULT_IDLE_PAUSE_FRAMES;
use crate::jitter::JitterBuffer;
use crate::jitter::JitterConfig;
use crate::jitter::PlayoutDriver;
use crate::protocol::DEFAULT_BITRATE_KBPS;
use crate::protocol::FRAME_SAMPLES_INTERLEAVED;
use crate::protocol::FRAME_SAMPLES_PER_CH;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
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
use crate::pulse::PulseCliPlayback;
use crate::pulse::ensure_persistent_virtual_mic;
use crate::pulse::mic_backing_sink_name;
use crate::pulse::validate_pulse_description;
use crate::pulse::validate_pulse_identifier;

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;

/// Default maximum queued unsent audio frames (`6 * 20 ms = 120 ms`) on a
/// socket before dropping stale frames under WAN congestion.
pub const DEFAULT_MAX_QUEUED_AUDIO_FRAMES: usize = 6;

/// Default capture inactivity duration (e.g. suspended PulseAudio sink or
/// source) before emitting a `Frame::Silence` marker.
pub const DEFAULT_CAPTURE_SUSPEND_TIMEOUT: Duration = Duration::from_millis(200);

/// Default keepalive interval for `Frame::Silence` while capture stays
/// suspended.
pub const DEFAULT_CAPTURE_SUSPEND_KEEPALIVE: Duration = Duration::from_secs(1);

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const READ_CHUNK_SIZE: usize = 4096;

/// Factory ensuring the remote persistent virtual microphone source exists and
/// opening a mono decoder + playback sink targeting its backing null sink when
/// a client negotiates [`HELLO_FLAG_MIC_ENABLED`].
pub trait MicOutputFactory: Send + Sync {
    /// Concrete mono decoder for incoming [`STREAM_MIC`] packets.
    type Decoder: AudioDecoder;
    /// Concrete mono playback sink feeding the virtual mic's backing sink.
    type Playback: AudioPlayback;

    /// Lazily ensures the virtual mic source exists (reusing it across
    /// reconnects) and returns a fresh mono decoder and playback sink.
    fn open_mic_output(&self) -> Result<(Self::Decoder, Self::Playback)>;
}

/// Uninhabited pure-Rust placeholder audio device for [`NoMicOutput`].
#[derive(Debug)]
pub enum DisabledMicOutput {}

impl AudioDecoder for DisabledMicOutput {
    fn layout(&self) -> ChannelLayout {
        match *self {}
    }

    fn decode_packet(&mut self, _packet: &[u8], _out: &mut [i16]) -> Result<()> {
        match *self {}
    }

    fn decode_fec(&mut self, _next_packet: &[u8], _out: &mut [i16]) -> Result<()> {
        match *self {}
    }

    fn decode_plc(&mut self, _out: &mut [i16]) -> Result<()> {
        match *self {}
    }

    fn reset(&mut self) -> Result<()> {
        match *self {}
    }
}

impl AudioPlayback for DisabledMicOutput {
    fn layout(&self) -> ChannelLayout {
        match *self {}
    }

    fn write_frame(&mut self, _pcm: &[i16]) -> Result<()> {
        match *self {}
    }

    fn pause_idle(&mut self) -> Result<()> {
        match *self {}
    }

    fn is_active(&self) -> bool {
        match *self {}
    }
}

/// Stateless [`MicOutputFactory`] placeholder used when reverse microphone
/// forwarding is disabled or not configured.
#[derive(Debug, Default, Copy, Clone)]
pub struct NoMicOutput;

impl MicOutputFactory for NoMicOutput {
    type Decoder = DisabledMicOutput;
    type Playback = DisabledMicOutput;

    fn open_mic_output(&self) -> Result<(Self::Decoder, Self::Playback)> {
        bail!("Reverse microphone output is not configured.")
    }
}

/// Production [`MicOutputFactory`] that lazily ensures a persistent
/// PulseAudio/PipeWire virtual microphone (`module-null-sink` +
/// `module-remap-source`) and writes decoded mono PCM into its backing sink.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PulseCliMicOutputFactory {
    source_name: String,
    description: String,
    backing_sink_name: String,
    set_default_source: bool,
    create_source: bool,
    preferred_default_sink: Option<String>,
}

impl PulseCliMicOutputFactory {
    /// Validates PulseAudio/PipeWire identifiers and creates a lazy virtual mic
    /// output factory without touching the audio daemon yet.
    pub fn try_new(
        source_name: impl Into<String>,
        description: impl Into<String>,
        set_default_source: bool,
        create_source: bool,
        preferred_default_sink: Option<String>,
    ) -> Result<Self> {
        let source_name = source_name.into();
        let description = description.into();
        let backing_sink_name = mic_backing_sink_name(&source_name)?;
        validate_pulse_description(&description)?;
        if let Some(pref) = &preferred_default_sink {
            validate_pulse_identifier(pref, "preferred_default_sink")?;
            if pref == &backing_sink_name {
                bail!(
                    "Preferred default sink {pref:?} collides with virtual mic backing sink {backing_sink_name:?}.",
                );
            }
        }
        Ok(Self {
            source_name,
            description,
            backing_sink_name,
            set_default_source,
            create_source,
            preferred_default_sink,
        })
    }

    /// Returns the backing mono null sink name (`<source_name>_sink`).
    pub fn backing_sink_name(&self) -> &str {
        &self.backing_sink_name
    }
}

impl MicOutputFactory for PulseCliMicOutputFactory {
    type Decoder = OpusAudioDecoder;
    type Playback = PulseCliPlayback;

    fn open_mic_output(&self) -> Result<(Self::Decoder, Self::Playback)> {
        if self.create_source {
            ensure_persistent_virtual_mic(
                &self.source_name,
                &self.description,
                &self.backing_sink_name,
                self.set_default_source,
                self.preferred_default_sink.as_deref(),
            )?;
        }
        let decoder = OpusAudioDecoder::try_new(ChannelLayout::Mono)?;
        let playback =
            PulseCliPlayback::try_new(Some(self.backing_sink_name.clone()), ChannelLayout::Mono)?;
        Ok((decoder, playback))
    }
}

/// Shared outbound capture-to-wire sender pipeline (`SilenceDetector` +
/// `AudioEncoder` + suspend-silence keepalive + bounded `WriteQueue` shedding)
/// reused by both `audiofwdd` playback capture and `audiofwd` reverse mic
/// capture.
pub(crate) struct CaptureSender<E: AudioEncoder> {
    stream_id: u8,
    encoder: E,
    dtx: SilenceDetector,
    next_seq: u32,
    next_timestamp_samples: u64,
    last_capture_at: Instant,
    suspend_silence_sent: bool,
    last_suspend_marker_at: Instant,
    dropped_audio_frames: u64,
}

impl<E: AudioEncoder> CaptureSender<E> {
    pub(crate) fn new(stream_id: u8, encoder: E, dtx_config: DtxConfig, now: Instant) -> Self {
        Self {
            stream_id,
            encoder,
            dtx: SilenceDetector::new(dtx_config),
            next_seq: 0,
            next_timestamp_samples: 0,
            last_capture_at: now,
            suspend_silence_sent: false,
            last_suspend_marker_at: now,
            dropped_audio_frames: 0,
        }
    }

    pub(crate) fn emit_silence_frame(
        &mut self,
        write_queue: &mut WriteQueue,
        max_queued_audio_frames: usize,
    ) -> Result<()> {
        let seq = self.next_seq;
        let timestamp_samples = self.next_timestamp_samples;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_timestamp_samples = self
            .next_timestamp_samples
            .wrapping_add(FRAME_SAMPLES_PER_CH as u64);

        // Clear stale queued audio frames behind an explicit silence transition
        // so the receiver stops playback promptly.
        let cleared = write_queue.clear_unsent_audio();
        self.dropped_audio_frames += cleared as u64;

        let dropped = write_queue.enqueue_audio_frame_bounded(
            &Frame::Silence {
                stream_id: self.stream_id,
                seq,
                timestamp_samples,
            },
            max_queued_audio_frames,
        )?;
        self.dropped_audio_frames += dropped as u64;
        Ok(())
    }

    pub(crate) fn handle_captured_pcm(
        &mut self,
        pcm: &[i16],
        write_queue: &mut WriteQueue,
        max_queued_audio_frames: usize,
    ) -> Result<bool> {
        self.last_capture_at = Instant::now();
        self.suspend_silence_sent = false;

        match self.dtx.classify(pcm) {
            DtxAction::TransmitAudio => {
                let seq = self.next_seq;
                let timestamp_samples = self.next_timestamp_samples;
                self.next_seq = self.next_seq.wrapping_add(1);
                self.next_timestamp_samples = self
                    .next_timestamp_samples
                    .wrapping_add(FRAME_SAMPLES_PER_CH as u64);

                let opus_data = self.encoder.encode_frame(pcm)?;
                let dropped = write_queue.enqueue_audio_frame_bounded(
                    &Frame::AudioPacket {
                        stream_id: self.stream_id,
                        seq,
                        timestamp_samples,
                        opus_data,
                    },
                    max_queued_audio_frames,
                )?;
                if dropped > 0 {
                    self.dropped_audio_frames += dropped as u64;
                    debug!(
                        stream_id = self.stream_id,
                        dropped,
                        total_dropped = self.dropped_audio_frames,
                        "Dropped stale outbound audio frame(s) under link congestion.",
                    );
                }
                Ok(true)
            },
            DtxAction::EmitSilenceMarker => {
                if let Err(err) = self.encoder.reset() {
                    debug!(
                        stream_id = self.stream_id,
                        "Encoder reset on DTX silence returned error: {err:#}",
                    );
                }
                self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
                Ok(true)
            },
            DtxAction::Suppress => {
                self.next_seq = self.next_seq.wrapping_add(1);
                self.next_timestamp_samples = self
                    .next_timestamp_samples
                    .wrapping_add(FRAME_SAMPLES_PER_CH as u64);
                Ok(false)
            },
        }
    }

    pub(crate) fn next_suspend_deadline(
        &self,
        suspend_timeout: Duration,
        suspend_keepalive: Duration,
    ) -> Instant {
        if self.suspend_silence_sent {
            self.last_suspend_marker_at + suspend_keepalive
        } else {
            self.last_capture_at + suspend_timeout
        }
    }

    pub(crate) fn maybe_emit_suspend_silence(
        &mut self,
        write_queue: &mut WriteQueue,
        suspend_timeout: Duration,
        suspend_keepalive: Duration,
        max_queued_audio_frames: usize,
    ) -> Result<bool> {
        if !self.suspend_silence_sent {
            if self.last_capture_at.elapsed() >= suspend_timeout {
                self.suspend_silence_sent = true;
                self.last_suspend_marker_at = Instant::now();
                if !self.dtx.is_in_silence() {
                    if let Err(err) = self.encoder.reset() {
                        debug!(
                            stream_id = self.stream_id,
                            "Encoder reset on capture suspend returned error: {err:#}",
                        );
                    }
                    self.dtx.reset();
                    self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
                    return Ok(true);
                }
            }
        } else if self.last_suspend_marker_at.elapsed() >= suspend_keepalive {
            self.last_suspend_marker_at = Instant::now();
            self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn on_capture_lost(
        &mut self,
        write_queue: &mut WriteQueue,
        max_queued_audio_frames: usize,
    ) -> Result<bool> {
        if let Err(err) = self.encoder.reset() {
            debug!(
                stream_id = self.stream_id,
                "Encoder reset on capture loss returned error: {err:#}",
            );
        }
        self.dtx.reset();
        if !self.suspend_silence_sent {
            self.suspend_silence_sent = true;
            self.last_suspend_marker_at = Instant::now();
            self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn on_capture_reopened(&mut self, now: Instant) {
        if let Err(err) = self.encoder.reset() {
            debug!(
                stream_id = self.stream_id,
                "Encoder reset on capture reopen returned error: {err:#}",
            );
        }
        self.dtx.reset();
        self.last_capture_at = now;
        self.suspend_silence_sent = false;
        self.last_suspend_marker_at = now;
    }
}

/// Configuration for [`run_server`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ServerConfig {
    /// Default Opus bitrate in kbps (`16..=510`) when client does not override.
    pub default_bitrate_kbps: u16,
    /// Default DTX silence suppression setting when client does not override.
    pub default_dtx: bool,
    /// Maximum unsent `AudioPacket` frames queued before dropping stale audio.
    pub max_queued_audio_frames: usize,
    /// PCM DTX silence detector parameters (`enabled` is overridden per session).
    pub dtx_config: DtxConfig,
    /// Capture inactivity duration (e.g. suspended PulseAudio null sink) before
    /// emitting a `Frame::Silence` marker.
    pub capture_suspend_timeout: Duration,
    /// Keepalive interval for `Frame::Silence` while capture stays suspended.
    pub capture_suspend_keepalive: Duration,
    /// Whether clients are allowed to negotiate reverse mono microphone
    /// forwarding (`true` by default; clients must still explicitly opt in).
    pub allow_mic: bool,
    /// Adaptive jitter buffer and PLC settings for incoming reverse microphone
    /// audio on [`STREAM_MIC`].
    pub mic_jitter: JitterConfig,
    /// Consecutive silence frames before pausing the remote virtual mic
    /// playback stream so idle CPU stays at 0%.
    pub mic_idle_pause_frames: u32,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            default_bitrate_kbps: DEFAULT_BITRATE_KBPS,
            default_dtx: true,
            max_queued_audio_frames: DEFAULT_MAX_QUEUED_AUDIO_FRAMES,
            dtx_config: DtxConfig::default(),
            capture_suspend_timeout: DEFAULT_CAPTURE_SUSPEND_TIMEOUT,
            capture_suspend_keepalive: DEFAULT_CAPTURE_SUSPEND_KEEPALIVE,
            allow_mic: true,
            mic_jitter: JitterConfig::default(),
            mic_idle_pause_frames: DEFAULT_IDLE_PAUSE_FRAMES,
        }
    }
}

/// Negotiated per-session audio parameters derived from [`ServerConfig`] and
/// client [`Frame::ClientHello`] preferences.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct NegotiatedSession {
    pub bitrate_kbps: u16,
    pub dtx_enabled: bool,
}

/// Validates [`ServerConfig`] and resolves effective `(bitrate_kbps, dtx)`
/// against optional client handshake overrides.
pub fn negotiate_session_params(
    config: &ServerConfig,
    requested_bitrate_kbps: Option<u16>,
    requested_dtx: Option<bool>,
) -> Result<NegotiatedSession> {
    let bitrate_kbps = requested_bitrate_kbps.unwrap_or(config.default_bitrate_kbps);
    if !is_valid_bitrate_kbps(bitrate_kbps) {
        bail!("Negotiated bitrate {bitrate_kbps} kbps is outside 16..=510.");
    }
    let dtx_enabled = requested_dtx.unwrap_or(config.default_dtx);
    Ok(NegotiatedSession {
        bitrate_kbps,
        dtx_enabled,
    })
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

fn timeout_until(deadline: Instant) -> Option<PollTimeout> {
    let remaining = deadline.checked_duration_since(Instant::now())?;
    let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
    Some(PollTimeout::from(ms.max(1)))
}

fn send_handshake_error(stream: &mut UnixStream, message: &str) {
    let mut payload = Vec::from(MAGIC_HEADER.as_slice());
    if let Ok(frame) = encode_frame_vec(&Frame::Error(message.to_string())) {
        payload.extend_from_slice(&frame);
    }
    if let Err(err) = stream.set_nonblocking(false) {
        debug!("Failed to switch socket blocking for error reply: {err}");
        return;
    }
    if let Err(err) = stream.set_write_timeout(Some(Duration::from_secs(1))) {
        debug!("Failed to set write timeout for error reply: {err}");
    }
    if let Err(err) = stream.write_all(&payload) {
        debug!("Failed to send error frame to client: {err}");
    }
}

enum HandshakeRead {
    Hello {
        requested_bitrate_kbps: Option<u16>,
        requested_dtx: Option<bool>,
        flags: u16,
    },
    Shutdown,
}

fn read_client_handshake(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
    shutdown_fd: BorrowedFd<'_>,
    deadline: Instant,
) -> Result<HandshakeRead> {
    let mut magic = [0u8; MAGIC_HEADER.len()];
    let mut magic_read = 0usize;
    while magic_read < magic.len() {
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Client handshake timed out waiting for protocol header.");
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
            return Ok(HandshakeRead::Shutdown);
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
                Frame::ClientHello {
                    requested_bitrate_kbps,
                    requested_dtx,
                    flags,
                } => Ok(HandshakeRead::Hello {
                    requested_bitrate_kbps,
                    requested_dtx,
                    flags,
                }),
                other => bail!("Expected initial ClientHello frame, got {other:?}."),
            };
        }
        let Some(timeout) = timeout_until(deadline) else {
            bail!("Client handshake timed out waiting for ClientHello frame.");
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
            return Ok(HandshakeRead::Shutdown);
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

struct ActiveSession<C: AudioCapture, E: AudioEncoder, MD: AudioDecoder, MP: AudioPlayback> {
    stream: UnixStream,
    decoder: FrameDecoder,
    write_queue: WriteQueue,
    capture: C,
    sender: CaptureSender<E>,
    session_start: Instant,
    mic_playout: Option<PlayoutDriver<MD, MP>>,
    mic_next_tick: Option<Instant>,
}

impl<C: AudioCapture, E: AudioEncoder, MD: AudioDecoder, MP: AudioPlayback>
    ActiveSession<C, E, MD, MP>
{
    fn pause_mic(&mut self) {
        if let Some(mic) = self.mic_playout.as_mut() {
            mic.pause_idle();
        }
        self.mic_next_tick = None;
    }

    fn handle_client_frame(&mut self, frame: Frame, arrival: Duration) -> Result<bool> {
        match frame {
            Frame::AudioPacket {
                stream_id: STREAM_MIC,
                seq,
                timestamp_samples: _,
                opus_data,
            } => {
                if let Some(mic) = self.mic_playout.as_mut() {
                    let was_parked = mic.is_parked_idle();
                    mic.jitter.push_audio(seq, opus_data, arrival);
                    if was_parked && !mic.is_parked_idle() && self.mic_next_tick.is_none() {
                        self.mic_next_tick = Some(Instant::now());
                    }
                } else {
                    debug!("Ignoring STREAM_MIC packet because mic forwarding is not negotiated.");
                }
                Ok(true)
            },
            Frame::Silence {
                stream_id: STREAM_MIC,
                seq,
                timestamp_samples: _,
            } => {
                if let Some(mic) = self.mic_playout.as_mut() {
                    mic.jitter.push_silence(seq, arrival);
                } else {
                    debug!(
                        "Ignoring STREAM_MIC silence marker because mic forwarding is not negotiated.",
                    );
                }
                Ok(true)
            },
            Frame::Ping => Ok(self.write_queue.enqueue_frame(&Frame::Pong)?),
            Frame::Pong => Ok(true),
            Frame::Error(msg) => {
                warn!("Client reported error: {msg}");
                Ok(false)
            },
            other => {
                warn!("Unexpected frame from client after handshake: {other:?}");
                Ok(false)
            },
        }
    }

    fn next_poll_timeout(&self, config: &ServerConfig) -> PollTimeout {
        let suspend_deadline = self.sender.next_suspend_deadline(
            config.capture_suspend_timeout,
            config.capture_suspend_keepalive,
        );
        let wake_deadline = match self.mic_next_tick {
            Some(mic_due) => suspend_deadline.min(mic_due),
            None => suspend_deadline,
        };
        let remaining = wake_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            PollTimeout::ZERO
        } else {
            let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
            PollTimeout::from(ms.max(1))
        }
    }
}

enum AttachOutcome<C: AudioCapture, E: AudioEncoder, MD: AudioDecoder, MP: AudioPlayback> {
    Attached(ActiveSession<C, E, MD, MP>),
    Rejected,
    Shutdown,
}

fn attach_client<CF: AudioCaptureFactory, EF: AudioEncoderFactory, MF: MicOutputFactory>(
    mut stream: UnixStream,
    config: &ServerConfig,
    capture_factory: &CF,
    encoder_factory: &EF,
    mic_output_factory: Option<&MF>,
    shutdown_fd: BorrowedFd<'_>,
) -> AttachOutcome<CF::Capture, EF::Encoder, MF::Decoder, MF::Playback> {
    if let Err(err) = stream.set_nonblocking(true) {
        warn!("Failed to set accepted client socket non-blocking: {err}");
        return AttachOutcome::Rejected;
    }

    let mut decoder = FrameDecoder::new();
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let (requested_bitrate_kbps, requested_dtx, client_flags) =
        match read_client_handshake(&mut stream, &mut decoder, shutdown_fd, deadline) {
            Ok(HandshakeRead::Shutdown) => return AttachOutcome::Shutdown,
            Ok(HandshakeRead::Hello {
                requested_bitrate_kbps,
                requested_dtx,
                flags,
            }) => (requested_bitrate_kbps, requested_dtx, flags),
            Err(err) => {
                warn!("Client handshake failed: {err:#}");
                send_handshake_error(&mut stream, &format!("Handshake failed: {err}"));
                return AttachOutcome::Rejected;
            },
        };

    let negotiated = match negotiate_session_params(config, requested_bitrate_kbps, requested_dtx) {
        Ok(n) => n,
        Err(err) => {
            warn!("Session negotiation failed: {err:#}");
            send_handshake_error(&mut stream, &format!("Negotiation failed: {err}"));
            return AttachOutcome::Rejected;
        },
    };

    let encoder =
        match encoder_factory.create_encoder(negotiated.bitrate_kbps, negotiated.dtx_enabled) {
            Ok(enc) => enc,
            Err(err) => {
                warn!("Failed to initialize audio encoder: {err:#}");
                send_handshake_error(&mut stream, &format!("Encoder setup failed: {err}"));
                return AttachOutcome::Rejected;
            },
        };
    if encoder.layout() != ChannelLayout::Stereo {
        warn!(
            layout = ?encoder.layout(),
            "Playback encoder factory produced non-stereo encoder.",
        );
        send_handshake_error(&mut stream, "Playback encoder must use stereo layout.");
        return AttachOutcome::Rejected;
    }

    let capture = match capture_factory.open_capture() {
        Ok(cap) => cap,
        Err(err) => {
            warn!("Failed to open audio capture stream: {err:#}");
            send_handshake_error(&mut stream, &format!("Audio capture setup failed: {err}"));
            return AttachOutcome::Rejected;
        },
    };
    if capture.layout() != ChannelLayout::Stereo {
        warn!(
            layout = ?capture.layout(),
            "Playback capture factory produced non-stereo capture stream.",
        );
        send_handshake_error(&mut stream, "Playback capture must use stereo layout.");
        return AttachOutcome::Rejected;
    }

    let mut server_flags = 0u16;
    let mut mic_playout = None;
    let client_wants_mic = (client_flags & HELLO_FLAG_MIC_ENABLED) != 0;
    if client_wants_mic {
        if !config.allow_mic {
            info!(
                "Client requested microphone forwarding, but server has --allow-mic=false; continuing with playback only.",
            );
        } else if let Some(factory) = mic_output_factory {
            match factory.open_mic_output() {
                Ok((mic_decoder, mic_playback)) => {
                    if mic_decoder.layout() != ChannelLayout::Mono
                        || mic_playback.layout() != ChannelLayout::Mono
                    {
                        warn!(
                            decoder_layout = ?mic_decoder.layout(),
                            playback_layout = ?mic_playback.layout(),
                            "Virtual mic factory returned non-mono layout; declining mic forwarding.",
                        );
                    } else {
                        mic_playout = Some(PlayoutDriver::new(
                            JitterBuffer::new(config.mic_jitter),
                            mic_decoder,
                            mic_playback,
                            config.mic_idle_pause_frames,
                            "remote-mic",
                        ));
                        server_flags |= HELLO_FLAG_MIC_ENABLED;
                    }
                },
                Err(err) => {
                    warn!(
                        "Failed to set up remote virtual microphone ({err:#}); declining mic forwarding and continuing with playback only.",
                    );
                },
            }
        } else {
            info!(
                "Client requested microphone forwarding, but no virtual microphone backend is configured; continuing with playback only.",
            );
        }
    }

    let mut write_queue = WriteQueue::default();
    let mut hello_wire = Vec::from(MAGIC_HEADER.as_slice());
    let server_hello = Frame::ServerHello {
        sample_rate: SAMPLE_RATE,
        channels: STEREO_CHANNELS,
        frame_samples: FRAME_SAMPLES_PER_CH as u16,
        bitrate_bps: u32::from(negotiated.bitrate_kbps) * 1000,
        dtx_enabled: negotiated.dtx_enabled,
        flags: server_flags,
    };
    let encoded_hello =
        encode_frame_vec(&server_hello).expect("validated ServerHello always encodes");
    hello_wire.extend_from_slice(&encoded_hello);
    assert!(
        write_queue.enqueue(hello_wire),
        "initial ServerHello must fit in fresh WriteQueue",
    );

    let now = Instant::now();
    let mut dtx_cfg = config.dtx_config;
    dtx_cfg.enabled = negotiated.dtx_enabled;
    let mut session = ActiveSession {
        stream,
        decoder,
        write_queue,
        capture,
        sender: CaptureSender::new(STREAM_PLAYBACK, encoder, dtx_cfg, now),
        session_start: now,
        mic_playout,
        mic_next_tick: None,
    };

    // Process any frames pipelined right after ClientHello.
    loop {
        match session.decoder.next_frame() {
            Ok(Some(frame)) => {
                let arrival = session.session_start.elapsed();
                match session.handle_client_frame(frame, arrival) {
                    Ok(true) => {},
                    Ok(false) => {
                        session.pause_mic();
                        return AttachOutcome::Rejected;
                    },
                    Err(err) => {
                        warn!("Failed handling pipelined client frame: {err:#}");
                        session.pause_mic();
                        return AttachOutcome::Rejected;
                    },
                }
            },
            Ok(None) => break,
            Err(err) => {
                warn!("Invalid pipelined frame from client: {err}");
                session.pause_mic();
                return AttachOutcome::Rejected;
            },
        }
    }

    if let Err(err) = session.write_queue.flush_to(&mut session.stream) {
        debug!("Failed flushing ServerHello to client: {err}");
        session.pause_mic();
        return AttachOutcome::Rejected;
    }

    info!(
        bitrate_kbps = negotiated.bitrate_kbps,
        dtx = negotiated.dtx_enabled,
        mic = (server_flags & HELLO_FLAG_MIC_ENABLED) != 0,
        "Attached audiofwd client.",
    );
    AttachOutcome::Attached(session)
}

fn accept_latest_client(listener: &UnixListener) -> Option<UnixStream> {
    let mut latest = None;
    loop {
        match listener.accept() {
            Ok((stream, _addr)) => {
                if latest.replace(stream).is_some() {
                    debug!("Displaced backlogged pending client in accept burst.");
                }
            },
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                warn!("Accept error on listening socket: {err}");
                break;
            },
        }
    }
    latest
}

/// Runs the single-active-client `audiofwdd` server loop on `listener` until
/// `shutdown_fd` becomes readable.
///
/// While no client is connected, no `AudioCapture` or mic playback instance
/// exists and `poll(2)` sleeps indefinitely (0% idle CPU). When a new client
/// connects while an old client is attached, the old client and its capture /
/// mic playback streams are torn down cleanly before attaching the new client.
pub fn run_server<CF: AudioCaptureFactory, EF: AudioEncoderFactory, MF: MicOutputFactory>(
    listener: UnixListener,
    config: ServerConfig,
    capture_factory: &CF,
    encoder_factory: &EF,
    mic_output_factory: Option<&MF>,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
    if !is_valid_bitrate_kbps(config.default_bitrate_kbps) {
        bail!(
            "Invalid default_bitrate_kbps {}: expected 16..=510.",
            config.default_bitrate_kbps,
        );
    }
    if config.max_queued_audio_frames == 0 {
        bail!("max_queued_audio_frames must be greater than zero.");
    }

    listener
        .set_nonblocking(true)
        .context("Failed to set listening socket non-blocking.")?;

    let mut active: Option<ActiveSession<CF::Capture, EF::Encoder, MF::Decoder, MF::Playback>> =
        None;
    let mut pcm_buf = [0i16; FRAME_SAMPLES_INTERLEAVED];
    let mut read_buf = [0u8; READ_CHUNK_SIZE];

    loop {
        let Some(session) = active.as_mut() else {
            let mut fds = [
                PollFd::new(listener.as_fd(), PollFlags::POLLIN),
                PollFd::new(shutdown_fd, PollFlags::POLLIN),
            ];
            poll_interruptible(&mut fds, PollTimeout::NONE)?;

            if fds[1]
                .revents()
                .is_some_and(|flags| flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR))
            {
                info!("Shutdown signal received; stopping audiofwdd.");
                break;
            }
            if fds[0]
                .revents()
                .is_some_and(|flags| flags.contains(PollFlags::POLLIN))
                && let Some(stream) = accept_latest_client(&listener)
            {
                match attach_client(
                    stream,
                    &config,
                    capture_factory,
                    encoder_factory,
                    mic_output_factory,
                    shutdown_fd,
                ) {
                    AttachOutcome::Attached(new_session) => active = Some(new_session),
                    AttachOutcome::Rejected => {},
                    AttachOutcome::Shutdown => {
                        info!("Shutdown signal received during client handshake.");
                        break;
                    },
                }
            }
            continue;
        };

        if let Some(mic) = session.mic_playout.as_mut() {
            mic.advance_ticks(&mut session.mic_next_tick, Instant::now());
        }

        let mut sock_events = PollFlags::POLLIN;
        if !session.write_queue.is_empty() {
            sock_events |= PollFlags::POLLOUT;
        }
        let timeout = session.next_poll_timeout(&config);
        let mut fds = [
            PollFd::new(listener.as_fd(), PollFlags::POLLIN),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
            PollFd::new(session.stream.as_fd(), sock_events),
            PollFd::new(session.capture.poll_fd(), PollFlags::POLLIN),
        ];
        poll_interruptible(&mut fds, timeout)?;

        let listener_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let shutdown_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);
        let sock_revents = fds[2].revents().unwrap_or_else(PollFlags::empty);
        let capture_revents = fds[3].revents().unwrap_or_else(PollFlags::empty);

        if shutdown_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL)
        {
            info!("Shutdown signal received; closing active audio session.");
            break;
        }

        if listener_revents.contains(PollFlags::POLLIN)
            && let Some(new_stream) = accept_latest_client(&listener)
        {
            info!("New client connected; displacing active audio session.");
            // Pause mic playback and drop old session (closing socket +
            // stopping capture) before attaching the replacement client.
            if let Some(mut old) = active.take() {
                old.pause_mic();
            }
            match attach_client(
                new_stream,
                &config,
                capture_factory,
                encoder_factory,
                mic_output_factory,
                shutdown_fd,
            ) {
                AttachOutcome::Attached(new_session) => active = Some(new_session),
                AttachOutcome::Rejected => {},
                AttachOutcome::Shutdown => {
                    info!("Shutdown signal received during replacement client handshake.");
                    break;
                },
            }
            continue;
        }

        let mut disconnect = false;
        let mut enqueued_output = false;

        if capture_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR) {
            loop {
                match session.capture.try_read_frame(&mut pcm_buf) {
                    Ok(CaptureRead::Frame) => {
                        match session.sender.handle_captured_pcm(
                            &pcm_buf,
                            &mut session.write_queue,
                            config.max_queued_audio_frames,
                        ) {
                            Ok(enqueued) => enqueued_output |= enqueued,
                            Err(err) => {
                                warn!("Failed encoding captured audio frame: {err:#}");
                                disconnect = true;
                                break;
                            },
                        }
                    },
                    Ok(CaptureRead::WouldBlock) => break,
                    Ok(CaptureRead::Eof) => {
                        warn!("Audio capture stream reached EOF; disconnecting client.");
                        disconnect = true;
                        break;
                    },
                    Err(err) => {
                        warn!("Audio capture read error: {err}; disconnecting client.");
                        disconnect = true;
                        break;
                    },
                }
            }
        }

        if !disconnect {
            match session.sender.maybe_emit_suspend_silence(
                &mut session.write_queue,
                config.capture_suspend_timeout,
                config.capture_suspend_keepalive,
                config.max_queued_audio_frames,
            ) {
                Ok(emitted) => enqueued_output |= emitted,
                Err(err) => {
                    warn!("Failed encoding suspend silence marker: {err:#}");
                    disconnect = true;
                },
            }
        }

        if !disconnect && sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP) {
            let mut eof = false;
            loop {
                match session.stream.read(&mut read_buf) {
                    Ok(0) => {
                        eof = true;
                        break;
                    },
                    Ok(n) => session.decoder.push_bytes(&read_buf[..n]),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => {
                        debug!("Client socket read error: {err}");
                        eof = true;
                        break;
                    },
                }
            }

            let arrival = session.session_start.elapsed();
            let queued_before = session.write_queue.queued_bytes();
            while !disconnect {
                match session.decoder.next_frame() {
                    Ok(Some(frame)) => match session.handle_client_frame(frame, arrival) {
                        Ok(true) => {},
                        Ok(false) => disconnect = true,
                        Err(err) => {
                            warn!("Client frame handling failed: {err:#}");
                            disconnect = true;
                        },
                    },
                    Ok(None) => break,
                    Err(err) => {
                        warn!("Client frame decode error: {err}");
                        disconnect = true;
                    },
                }
            }
            if session.write_queue.queued_bytes() > queued_before {
                enqueued_output = true;
            }

            if eof {
                disconnect = true;
            }
        }

        if !disconnect
            && !session.write_queue.is_empty()
            && (sock_revents.contains(PollFlags::POLLOUT) || enqueued_output)
            && let Err(err) = session.write_queue.flush_to(&mut session.stream)
        {
            debug!("Client socket write error: {err}");
            disconnect = true;
        }

        if sock_revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
            disconnect = true;
        }

        if disconnect {
            info!("Detached audiofwd client; stopping capture until next attach.");
            if let Some(mut old) = active.take() {
                old.pause_mic();
            }
        }
    }

    if let Some(mut old) = active.take() {
        old.pause_mic();
    }
    Ok(())
}

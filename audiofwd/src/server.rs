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

//! Single-active-client `audiofwdd` server with async non-blocking pending
//! handshakes (validated before displacing the active client), lazy audio
//! capture (0% idle CPU while detached), DTX silence suppression, `1 Hz`
//! `Frame::ClockSync` lip-sync anchoring, latency-bounded congestion shedding,
//! and optional lazy reverse mono microphone playout.

#![forbid(unsafe_code)]

use std::io;
use std::io::Read;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::sys::socket::sockopt::SndBuf;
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
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::FrameDuration;
use crate::protocol::HELLO_FLAG_FRAME_10MS;
use crate::protocol::HELLO_FLAG_MIC_ENABLED;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::MAX_OPUS_PACKET_LEN;
use crate::protocol::ProtocolError;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::STEREO_CHANNELS;
use crate::protocol::STREAM_MIC;
use crate::protocol::STREAM_PLAYBACK;
use crate::protocol::WriteQueue;
use crate::protocol::encode_audio_packet_into;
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
use crate::systemd::notify_stopping;
use crate::time::BootTime;
use crate::time::monotonic_now_us;

#[cfg(test)]
#[cfg(not(loom))]
#[path = "server_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(loom)]
#[path = "server_loom.rs"]
mod loom_tests;

/// Default maximum queued unsent audio frames (`6` frames) on a socket before
/// dropping stale frames under WAN congestion.
pub const DEFAULT_MAX_QUEUED_AUDIO_FRAMES: usize = 6;

/// Default capture inactivity duration (e.g. suspended PulseAudio sink or
/// source) before emitting a `Frame::Silence` marker.
pub const DEFAULT_CAPTURE_SUSPEND_TIMEOUT: Duration = Duration::from_millis(200);

/// Default keepalive interval for `Frame::Silence` while capture stays
/// suspended.
pub const DEFAULT_CAPTURE_SUSPEND_KEEPALIVE: Duration = Duration::from_secs(1);

/// Target `SO_SNDBUF` size (`8 KiB`; Linux kernel doubles to `16 KiB`) on
/// accepted `AF_UNIX` streams so kernel buffering cannot build 12+ seconds of
/// stale audio behind the `WriteQueue`.
pub const SOCKET_SNDBUF_BYTES: usize = 8 * 1024;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const ERROR_FLUSH_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_PENDING_CLIENTS: usize = 4;
const READ_CHUNK_SIZE: usize = 4096;
const MAX_FRAMES_PER_TICK: usize = 32;
const CLOCK_SYNC_INTERVAL: Duration = Duration::from_secs(1);

/// Factory ensuring the remote persistent virtual microphone source exists and
/// opening a mono decoder + playback sink targeting its backing null sink when
/// a client negotiates [`HELLO_FLAG_MIC_ENABLED`].
pub trait MicOutputFactory: Send + Sync {
    /// Concrete mono decoder for incoming [`STREAM_MIC`] packets.
    type Decoder: AudioDecoder;
    /// Concrete mono playback sink feeding the virtual mic's backing sink.
    type Playback: AudioPlayback;

    /// Lazily ensures the virtual mic source exists (reusing it across
    /// reconnects) and returns a fresh mono decoder and playback sink
    /// configured for `frame_duration`.
    fn open_mic_output(
        &self,
        frame_duration: FrameDuration,
    ) -> Result<(Self::Decoder, Self::Playback)>;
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

    fn open_mic_output(
        &self,
        _frame_duration: FrameDuration,
    ) -> Result<(Self::Decoder, Self::Playback)> {
        bail!("Reverse microphone output is not configured.")
    }
}

/// Production [`MicOutputFactory`] that lazily ensures a persistent
/// PulseAudio/PipeWire virtual microphone (`module-null-sink` with
/// `priority.session=0` + `module-remap-source`) and writes decoded mono PCM
/// into its backing sink.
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
}

impl MicOutputFactory for PulseCliMicOutputFactory {
    type Decoder = OpusAudioDecoder;
    type Playback = PulseCliPlayback;

    fn open_mic_output(
        &self,
        frame_duration: FrameDuration,
    ) -> Result<(Self::Decoder, Self::Playback)> {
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
        let mut playback =
            PulseCliPlayback::try_new(Some(self.backing_sink_name.clone()), ChannelLayout::Mono)?;
        playback.configure_frame_duration(frame_duration);
        Ok((decoder, playback))
    }
}

fn elapsed_samples(elapsed: Duration) -> u64 {
    ((elapsed.as_micros() * u128::from(SAMPLE_RATE)) / 1_000_000) as u64
}

/// Shared outbound capture-encode-DTX pipeline used by both `audiofwdd`
/// (`STREAM_PLAYBACK`, stereo) and `audiofwd` (`STREAM_MIC`, mono).
pub(crate) struct CaptureSender<E: AudioEncoder> {
    stream_id: u8,
    frame_duration: FrameDuration,
    encoder: E,
    dtx: SilenceDetector,
    opus_scratch: Vec<u8>,
    next_seq: u32,
    next_timestamp_samples: u64,
    last_capture_at: BootTime,
    last_clock_sync_at: BootTime,
    suspend_silence_sent: bool,
    last_suspend_marker_at: BootTime,
    dropped_audio_frames: u64,
    emit_clock_sync_enabled: bool,
}

impl<E: AudioEncoder> CaptureSender<E> {
    pub(crate) fn new(
        stream_id: u8,
        frame_duration: FrameDuration,
        encoder: E,
        dtx_config: DtxConfig,
        emit_clock_sync_enabled: bool,
        now: BootTime,
    ) -> Self {
        Self {
            stream_id,
            frame_duration,
            encoder,
            dtx: SilenceDetector::new(dtx_config),
            opus_scratch: Vec::with_capacity(MAX_OPUS_PACKET_LEN),
            next_seq: 0,
            next_timestamp_samples: 0,
            last_capture_at: now,
            last_clock_sync_at: now,
            suspend_silence_sent: false,
            last_suspend_marker_at: now,
            dropped_audio_frames: 0,
            emit_clock_sync_enabled,
        }
    }

    pub(crate) fn emit_clock_sync(
        &mut self,
        write_queue: &mut WriteQueue,
        now: BootTime,
    ) -> Result<bool> {
        if !self.emit_clock_sync_enabled {
            return Ok(true);
        }
        let capture_latency_us = u64::from(self.frame_duration.duration_ms()) * 1000;
        let monotonic_us = monotonic_now_us().saturating_sub(capture_latency_us);
        self.last_clock_sync_at = now;
        let ok = write_queue.enqueue_frame(&Frame::ClockSync {
            stream_id: self.stream_id,
            timestamp_samples: self.next_timestamp_samples,
            monotonic_us,
        })?;
        Ok(ok)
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
            .wrapping_add(self.frame_duration.samples_per_ch() as u64);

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
        let now = BootTime::now();
        let samples_per_ch = self.frame_duration.samples_per_ch() as u64;
        if self.suspend_silence_sent {
            let wall_gap = now.saturating_duration_since(self.last_suspend_marker_at);
            let gap_samples = elapsed_samples(wall_gap);
            if gap_samples > samples_per_ch {
                self.next_timestamp_samples = self
                    .next_timestamp_samples
                    .wrapping_add(gap_samples.saturating_sub(samples_per_ch));
            }
        }
        let was_in_silence = self.dtx.is_in_silence() || self.suspend_silence_sent;
        self.last_capture_at = now;
        self.suspend_silence_sent = false;

        let pcm_below_threshold = self.dtx.is_below_threshold(pcm);
        let pre_action = if !self.dtx.is_enabled() {
            self.dtx.reset();
            DtxAction::TransmitAudio
        } else if pcm_below_threshold {
            self.dtx.classify_silent()
        } else {
            // Defer clearing `in_silence` until after encoding so steady noise
            // above the PCM peak floor that libopus VAD still flags as `in_dtx`
            // remains suppressed until keepalive instead of emitting a fresh
            // Silence marker on every frame.
            DtxAction::TransmitAudio
        };

        match pre_action {
            DtxAction::TransmitAudio => {
                self.encoder.encode_frame(pcm, &mut self.opus_scratch)?;
                // When libopus internal speech VAD (mono VoIP mic) enters DTX,
                // suppress 1-2 byte TOC-only frames and emit clean Silence
                // markers instead of 50-100 Hz AudioPackets.
                if self.dtx.is_enabled() && self.encoder.is_in_dtx() && self.opus_scratch.len() <= 2
                {
                    return match self.dtx.classify_external_silence() {
                        DtxAction::EmitSilenceMarker => {
                            self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
                            Ok(true)
                        },
                        DtxAction::Suppress => {
                            self.next_seq = self.next_seq.wrapping_add(1);
                            self.next_timestamp_samples =
                                self.next_timestamp_samples.wrapping_add(samples_per_ch);
                            Ok(false)
                        },
                        DtxAction::TransmitAudio => {
                            self.enqueue_encoded_packet(
                                write_queue,
                                max_queued_audio_frames,
                                was_in_silence,
                                now,
                            )?;
                            Ok(true)
                        },
                    };
                }
                if !pcm_below_threshold {
                    self.dtx.reset();
                }
                self.enqueue_encoded_packet(
                    write_queue,
                    max_queued_audio_frames,
                    was_in_silence,
                    now,
                )?;
                Ok(true)
            },
            DtxAction::EmitSilenceMarker => {
                // Keep Opus encoder state warm across short DTX pauses.
                self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
                Ok(true)
            },
            DtxAction::Suppress => {
                self.next_seq = self.next_seq.wrapping_add(1);
                self.next_timestamp_samples =
                    self.next_timestamp_samples.wrapping_add(samples_per_ch);
                Ok(false)
            },
        }
    }

    fn enqueue_encoded_packet(
        &mut self,
        write_queue: &mut WriteQueue,
        max_queued_audio_frames: usize,
        was_in_silence: bool,
        now: BootTime,
    ) -> Result<()> {
        if was_in_silence {
            let _ = self.emit_clock_sync(write_queue, now)?;
        }
        let seq = self.next_seq;
        let timestamp_samples = self.next_timestamp_samples;
        let samples_per_ch = self.frame_duration.samples_per_ch() as u64;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_timestamp_samples = self.next_timestamp_samples.wrapping_add(samples_per_ch);

        let mut wire = Vec::with_capacity(16 + self.opus_scratch.len());
        encode_audio_packet_into(
            self.stream_id,
            seq,
            timestamp_samples,
            &self.opus_scratch,
            &mut wire,
        )?;
        let dropped = write_queue.enqueue_audio_bounded(wire, max_queued_audio_frames);
        if dropped > 0 {
            self.dropped_audio_frames += dropped as u64;
            debug!(
                stream_id = self.stream_id,
                dropped,
                total_dropped = self.dropped_audio_frames,
                "Dropped stale outbound audio frame(s) under link congestion.",
            );
        }
        Ok(())
    }

    pub(crate) fn next_periodic_deadline(
        &self,
        suspend_timeout: Duration,
        suspend_keepalive: Duration,
    ) -> BootTime {
        let suspend_deadline = if self.suspend_silence_sent {
            self.last_suspend_marker_at + suspend_keepalive
        } else {
            self.last_capture_at + suspend_timeout
        };
        if self.emit_clock_sync_enabled {
            suspend_deadline.min(self.last_clock_sync_at + CLOCK_SYNC_INTERVAL)
        } else {
            suspend_deadline
        }
    }

    pub(crate) fn maybe_emit_periodic(
        &mut self,
        write_queue: &mut WriteQueue,
        suspend_timeout: Duration,
        suspend_keepalive: Duration,
        max_queued_audio_frames: usize,
        now: BootTime,
    ) -> Result<bool> {
        let mut enqueued = false;
        if !self.suspend_silence_sent {
            if now.saturating_duration_since(self.last_capture_at) >= suspend_timeout {
                let gap = now.saturating_duration_since(self.last_capture_at);
                self.next_timestamp_samples = self
                    .next_timestamp_samples
                    .wrapping_add(elapsed_samples(gap));
                self.suspend_silence_sent = true;
                self.last_suspend_marker_at = now;
                if !self.dtx.is_in_silence() {
                    self.dtx.reset();
                    self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
                    enqueued = true;
                }
            }
        } else if now.saturating_duration_since(self.last_suspend_marker_at) >= suspend_keepalive {
            let gap = now.saturating_duration_since(self.last_suspend_marker_at);
            self.next_timestamp_samples = self
                .next_timestamp_samples
                .wrapping_add(elapsed_samples(gap));
            self.last_suspend_marker_at = now;
            self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
            enqueued = true;
        }

        if self.emit_clock_sync_enabled
            && now.saturating_duration_since(self.last_clock_sync_at) >= CLOCK_SYNC_INTERVAL
        {
            if !self.emit_clock_sync(write_queue, now)? {
                bail!("Control write queue overflowed emitting ClockSync.");
            }
            enqueued = true;
        }
        Ok(enqueued)
    }

    pub(crate) fn on_capture_lost(
        &mut self,
        write_queue: &mut WriteQueue,
        max_queued_audio_frames: usize,
        now: BootTime,
    ) -> Result<bool> {
        if let Err(err) = self.encoder.reset() {
            debug!(
                stream_id = self.stream_id,
                "Encoder reset on capture loss returned error: {err:#}",
            );
        }
        let was_active = !self.dtx.is_in_silence() && !self.suspend_silence_sent;
        self.dtx.reset();
        self.suspend_silence_sent = true;
        self.last_suspend_marker_at = now;
        if was_active {
            self.emit_silence_frame(write_queue, max_queued_audio_frames)?;
            return Ok(true);
        }
        Ok(false)
    }
}

/// Configuration for [`run_server`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ServerConfig {
    /// Default Opus bitrate in kbps (`16..=510`) when client does not override.
    pub default_bitrate_kbps: u16,
    /// Default DTX silence suppression setting when client does not override.
    pub default_dtx: bool,
    /// Default Opus frame duration (`10 ms` or `20 ms`) when client does not
    /// explicitly request `10 ms` via [`HELLO_FLAG_FRAME_10MS`].
    pub default_frame_duration: FrameDuration,
    /// Maximum unsent `AudioPacket` frames queued before dropping stale audio.
    pub max_queued_audio_frames: usize,
    /// PCM DTX silence detector parameters (`enabled` is overridden per session).
    pub dtx_config: DtxConfig,
    /// Capture inactivity duration (e.g. suspended PulseAudio null sink) before
    /// emitting a `Frame::Silence` marker.
    pub capture_suspend_timeout: Duration,
    /// Keepalive interval for `Frame::Silence` while capture stays suspended.
    pub capture_suspend_keepalive: Duration,
    /// Allow clients to opt into reverse mono microphone forwarding via
    /// [`HELLO_FLAG_MIC_ENABLED`] (default `true`; clients still default off).
    pub allow_mic: bool,
    /// Adaptive jitter buffer configuration for incoming [`STREAM_MIC`] frames.
    pub mic_jitter: JitterConfig,
    /// Consecutive silence frames before pausing remote virtual-mic playback.
    pub mic_idle_pause_frames: u32,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            default_bitrate_kbps: DEFAULT_BITRATE_KBPS,
            default_dtx: true,
            default_frame_duration: FrameDuration::Ms20,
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
    pub frame_duration: FrameDuration,
    pub mic_enabled: bool,
}

/// Validates [`ServerConfig`] and resolves effective `(bitrate_kbps, dtx,
/// frame_duration, mic_enabled)` against optional client handshake overrides
/// and flags.
pub fn negotiate_session_params(
    config: &ServerConfig,
    requested_bitrate_kbps: Option<u16>,
    requested_dtx: Option<bool>,
    client_flags: u16,
) -> Result<NegotiatedSession> {
    let bitrate_kbps = requested_bitrate_kbps.unwrap_or(config.default_bitrate_kbps);
    if !is_valid_bitrate_kbps(bitrate_kbps) {
        bail!("Negotiated bitrate {bitrate_kbps} kbps is outside 16..=510.");
    }
    let dtx_enabled = requested_dtx.unwrap_or(config.default_dtx);
    let frame_duration = if client_flags & HELLO_FLAG_FRAME_10MS != 0 {
        FrameDuration::Ms10
    } else {
        config.default_frame_duration
    };
    let mic_enabled = config.allow_mic && (client_flags & HELLO_FLAG_MIC_ENABLED != 0);
    Ok(NegotiatedSession {
        bitrate_kbps,
        dtx_enabled,
        frame_duration,
        mic_enabled,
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

fn configure_accepted_stream(stream: &UnixStream) -> io::Result<()> {
    stream.set_nonblocking(true)?;
    if let Err(err) = nix::sys::socket::setsockopt(stream, SndBuf, &SOCKET_SNDBUF_BYTES) {
        debug!("Failed to shrink accepted AF_UNIX SO_SNDBUF to {SOCKET_SNDBUF_BYTES}: {err}");
    }
    Ok(())
}

enum PendingPhase {
    ReadingMagic {
        buf: [u8; MAGIC_HEADER.len()],
        read: usize,
    },
    ReadingHello {
        decoder: FrameDecoder,
    },
    SendingError {
        write_queue: WriteQueue,
    },
}

struct PendingClient {
    stream: UnixStream,
    deadline: BootTime,
    phase: PendingPhase,
}

impl PendingClient {
    fn new(stream: UnixStream, now: BootTime) -> Self {
        Self {
            stream,
            deadline: now + HANDSHAKE_TIMEOUT,
            phase: PendingPhase::ReadingMagic {
                buf: [0u8; MAGIC_HEADER.len()],
                read: 0,
            },
        }
    }

    fn poll_events(&self) -> PollFlags {
        match self.phase {
            PendingPhase::ReadingMagic { .. } | PendingPhase::ReadingHello { .. } => {
                PollFlags::POLLIN
            },
            PendingPhase::SendingError { .. } => PollFlags::POLLOUT,
        }
    }

    fn begin_error_reply(&mut self, message: &str, now: BootTime) {
        let mut queue = WriteQueue::new(1024);
        let mut payload = Vec::from(MAGIC_HEADER.as_slice());
        if let Ok(frame) = encode_frame_vec(&Frame::Error(message.to_string())) {
            payload.extend_from_slice(&frame);
        }
        let _ = queue.enqueue(payload);
        let _ = queue.flush_to(&mut self.stream);
        self.deadline = now + ERROR_FLUSH_TIMEOUT;
        self.phase = PendingPhase::SendingError { write_queue: queue };
    }
}

enum PendingStep {
    KeepWaiting,
    Drop,
    ReadyToAttach {
        stream: UnixStream,
        decoder: FrameDecoder,
        negotiated: NegotiatedSession,
    },
}

fn step_pending_client(
    mut pending: PendingClient,
    revents: PollFlags,
    now: BootTime,
    config: &ServerConfig,
) -> (Option<PendingClient>, PendingStep) {
    if revents.intersects(PollFlags::POLLERR | PollFlags::POLLNVAL) {
        return (None, PendingStep::Drop);
    }

    match &mut pending.phase {
        PendingPhase::SendingError { write_queue } => {
            if now >= pending.deadline {
                return (None, PendingStep::Drop);
            }
            if revents.contains(PollFlags::POLLOUT)
                && (write_queue.flush_to(&mut pending.stream).is_err() || write_queue.is_empty())
            {
                return (None, PendingStep::Drop);
            }
            if write_queue.is_empty() {
                return (None, PendingStep::Drop);
            }
            (Some(pending), PendingStep::KeepWaiting)
        },
        PendingPhase::ReadingMagic { .. } | PendingPhase::ReadingHello { .. } => {
            if now >= pending.deadline {
                warn!("Pending client handshake timed out.");
                pending.begin_error_reply("Handshake timed out.", now);
                return if matches!(
                    &pending.phase,
                    PendingPhase::SendingError { write_queue } if write_queue.is_empty()
                ) {
                    (None, PendingStep::Drop)
                } else {
                    (Some(pending), PendingStep::KeepWaiting)
                };
            }
            if !revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP) {
                return (Some(pending), PendingStep::KeepWaiting);
            }

            if let PendingPhase::ReadingMagic { buf, read } = &mut pending.phase {
                while *read < buf.len() {
                    match pending.stream.read(&mut buf[*read..]) {
                        Ok(0) => {
                            debug!("Pending client closed before sending handshake header.");
                            return (None, PendingStep::Drop);
                        },
                        Ok(n) => *read += n,
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                            return (Some(pending), PendingStep::KeepWaiting);
                        },
                        Err(err) => {
                            debug!("Pending client socket read error during magic: {err}");
                            return (None, PendingStep::Drop);
                        },
                    }
                }
                if buf != MAGIC_HEADER {
                    let bad = *buf;
                    let err = ProtocolError::InvalidMagic(bad);
                    warn!("Pending client handshake failed: {err}");
                    pending.begin_error_reply(&format!("Handshake failed: {err}"), now);
                    return (Some(pending), PendingStep::KeepWaiting);
                }
                pending.phase = PendingPhase::ReadingHello {
                    decoder: FrameDecoder::new(),
                };
            }

            let mut scratch = [0u8; 512];
            if let PendingPhase::ReadingHello { decoder } = &mut pending.phase {
                loop {
                    match decoder.next_frame() {
                        Ok(Some(Frame::ClientHello {
                            requested_bitrate_kbps,
                            requested_dtx,
                            flags,
                        })) => {
                            match negotiate_session_params(
                                config,
                                requested_bitrate_kbps,
                                requested_dtx,
                                flags,
                            ) {
                                Ok(negotiated) => {
                                    let PendingPhase::ReadingHello { decoder } = pending.phase
                                    else {
                                        unreachable!();
                                    };
                                    return (
                                        None,
                                        PendingStep::ReadyToAttach {
                                            stream: pending.stream,
                                            decoder,
                                            negotiated,
                                        },
                                    );
                                },
                                Err(err) => {
                                    warn!("Pending client negotiation failed: {err:#}");
                                    pending.begin_error_reply(
                                        &format!("Negotiation failed: {err}"),
                                        now,
                                    );
                                    return (Some(pending), PendingStep::KeepWaiting);
                                },
                            }
                        },
                        Ok(Some(other)) => {
                            warn!("Expected initial ClientHello frame, got {other:?}.");
                            pending.begin_error_reply(
                                "Handshake failed: expected initial ClientHello frame.",
                                now,
                            );
                            return (Some(pending), PendingStep::KeepWaiting);
                        },
                        Ok(None) => {},
                        Err(err) => {
                            warn!("Pending client frame decode error: {err}");
                            pending.begin_error_reply(&format!("Handshake failed: {err}"), now);
                            return (Some(pending), PendingStep::KeepWaiting);
                        },
                    }

                    let cap = decoder.remaining_capacity().min(scratch.len());
                    if cap == 0 {
                        warn!("Pending client overflowed handshake decoder buffer.");
                        pending.begin_error_reply("Handshake failed: buffer overflow.", now);
                        return (Some(pending), PendingStep::KeepWaiting);
                    }
                    match pending.stream.read(&mut scratch[..cap]) {
                        Ok(0) => {
                            debug!("Pending client disconnected before ClientHello.");
                            return (None, PendingStep::Drop);
                        },
                        Ok(n) => {
                            if let Err(err) = decoder.push_bytes(&scratch[..n]) {
                                warn!("Pending client decoder overflow: {err}");
                                pending.begin_error_reply(&format!("Handshake failed: {err}"), now);
                                return (Some(pending), PendingStep::KeepWaiting);
                            }
                        },
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                            return (Some(pending), PendingStep::KeepWaiting);
                        },
                        Err(err) => {
                            debug!("Pending client socket read error during hello: {err}");
                            return (None, PendingStep::Drop);
                        },
                    }
                }
            }

            (Some(pending), PendingStep::KeepWaiting)
        },
    }
}

struct MicReceiver<D: AudioDecoder, P: AudioPlayback> {
    driver: PlayoutDriver<D, P>,
    next_tick: Option<BootTime>,
}

struct ActiveSession<C: AudioCapture, E: AudioEncoder, MD: AudioDecoder, MP: AudioPlayback> {
    stream: UnixStream,
    decoder: FrameDecoder,
    write_queue: WriteQueue,
    capture: C,
    sender: CaptureSender<E>,
    pcm_buf: Vec<i16>,
    session_start: BootTime,
    mic: Option<MicReceiver<MD, MP>>,
}

impl<C: AudioCapture, E: AudioEncoder, MD: AudioDecoder, MP: AudioPlayback>
    ActiveSession<C, E, MD, MP>
{
    fn handle_client_frame(&mut self, frame: Frame, now: BootTime) -> Result<bool> {
        let arrival = now.saturating_duration_since(self.session_start);
        match frame {
            Frame::AudioPacket {
                stream_id,
                seq,
                timestamp_samples,
                opus_data,
            } => {
                if stream_id == STREAM_MIC
                    && let Some(mic) = &mut self.mic
                {
                    let was_parked = mic.driver.is_parked_idle();
                    mic.driver
                        .jitter
                        .push_audio_ts(seq, timestamp_samples, opus_data, arrival);
                    if was_parked && !mic.driver.is_parked_idle() && mic.next_tick.is_none() {
                        mic.next_tick = Some(now);
                    }
                }
                Ok(true)
            },
            Frame::Silence {
                stream_id,
                seq,
                timestamp_samples: _,
            } => {
                if stream_id == STREAM_MIC
                    && let Some(mic) = &mut self.mic
                {
                    mic.driver.jitter.push_silence(seq, arrival);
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

    fn next_deadline(&self, config: &ServerConfig) -> BootTime {
        let mut deadline = self.sender.next_periodic_deadline(
            config.capture_suspend_timeout,
            config.capture_suspend_keepalive,
        );
        if let Some(mic) = &self.mic
            && let Some(tick_due) = mic.next_tick
        {
            deadline = deadline.min(tick_due);
        }
        deadline
    }

    fn shutdown_mic(&mut self) {
        if let Some(mic) = &mut self.mic {
            mic.driver.pause_idle();
            mic.next_tick = None;
        }
    }
}

fn promote_validated_client<
    CF: AudioCaptureFactory,
    EF: AudioEncoderFactory,
    MF: MicOutputFactory,
>(
    stream: UnixStream,
    decoder: FrameDecoder,
    negotiated: NegotiatedSession,
    config: &ServerConfig,
    capture_factory: &CF,
    encoder_factory: &EF,
    mic_output_factory: Option<&MF>,
    now: BootTime,
) -> std::result::Result<
    ActiveSession<CF::Capture, EF::Encoder, MF::Decoder, MF::Playback>,
    PendingClient,
> {
    let encoder = match encoder_factory.create_encoder(
        negotiated.bitrate_kbps,
        negotiated.dtx_enabled,
        negotiated.frame_duration,
    ) {
        Ok(enc) => enc,
        Err(err) => {
            warn!("Failed to initialize audio encoder: {err:#}");
            let mut rejected = PendingClient::new(stream, now);
            rejected.begin_error_reply(&format!("Encoder setup failed: {err}"), now);
            return Err(rejected);
        },
    };

    let capture = match capture_factory.open_capture(negotiated.frame_duration) {
        Ok(cap) => cap,
        Err(err) => {
            warn!("Failed to open audio capture stream: {err:#}");
            let mut rejected = PendingClient::new(stream, now);
            rejected.begin_error_reply(&format!("Audio capture setup failed: {err}"), now);
            return Err(rejected);
        },
    };

    let mic = if negotiated.mic_enabled {
        match mic_output_factory {
            Some(factory) => match factory.open_mic_output(negotiated.frame_duration) {
                Ok((mic_dec, mic_pb)) => {
                    let mic_jitter = config
                        .mic_jitter
                        .with_frame_duration(negotiated.frame_duration);
                    Some(MicReceiver {
                        driver: PlayoutDriver::new(
                            JitterBuffer::new(mic_jitter),
                            mic_dec,
                            mic_pb,
                            negotiated.frame_duration,
                            config.mic_idle_pause_frames,
                            "mic-remote",
                        ),
                        next_tick: None,
                    })
                },
                Err(err) => {
                    warn!(
                        "Failed to set up virtual microphone ({err:#}); declining reverse mic for this session.",
                    );
                    None
                },
            },
            None => None,
        }
    } else {
        None
    };

    let mut server_flags = negotiated.frame_duration.hello_flag();
    if mic.is_some() {
        server_flags |= HELLO_FLAG_MIC_ENABLED;
    }

    let mut write_queue = WriteQueue::default();
    let mut hello_wire = Vec::from(MAGIC_HEADER.as_slice());
    let server_hello = Frame::ServerHello {
        sample_rate: SAMPLE_RATE,
        channels: STEREO_CHANNELS,
        frame_samples: negotiated.frame_duration.samples_per_ch() as u16,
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

    let mut dtx_cfg = config.dtx_config;
    dtx_cfg.enabled = negotiated.dtx_enabled;
    let layout = capture.layout();
    let mut sender = CaptureSender::new(
        STREAM_PLAYBACK,
        negotiated.frame_duration,
        encoder,
        dtx_cfg,
        true,
        now,
    );
    let _ = sender.emit_clock_sync(&mut write_queue, now);

    let mut session = ActiveSession {
        stream,
        decoder,
        write_queue,
        capture,
        sender,
        pcm_buf: vec![0i16; layout.frame_samples(negotiated.frame_duration)],
        session_start: now,
        mic,
    };

    let mut pipelined = 0usize;
    while pipelined < MAX_FRAMES_PER_TICK {
        match session.decoder.next_frame() {
            Ok(Some(frame)) => {
                pipelined += 1;
                match session.handle_client_frame(frame, now) {
                    Ok(true) => {},
                    Ok(false) => {
                        session.shutdown_mic();
                        let mut rejected = PendingClient::new(session.stream, now);
                        rejected.begin_error_reply("Rejected pipelined frame.", now);
                        return Err(rejected);
                    },
                    Err(err) => {
                        warn!("Failed handling pipelined client frame: {err:#}");
                        session.shutdown_mic();
                        let mut rejected = PendingClient::new(session.stream, now);
                        rejected.begin_error_reply("Failed handling pipelined frame.", now);
                        return Err(rejected);
                    },
                }
            },
            Ok(None) => break,
            Err(err) => {
                warn!("Invalid pipelined frame from client: {err}");
                session.shutdown_mic();
                let mut rejected = PendingClient::new(session.stream, now);
                rejected.begin_error_reply(&format!("Invalid pipelined frame: {err}"), now);
                return Err(rejected);
            },
        }
    }

    if let Err(err) = session.write_queue.flush_to(&mut session.stream) {
        debug!("Failed flushing ServerHello to client: {err}");
        session.shutdown_mic();
        let mut dropped = PendingClient::new(session.stream, now);
        dropped.phase = PendingPhase::SendingError {
            write_queue: WriteQueue::new(0),
        };
        return Err(dropped);
    }

    info!(
        bitrate_kbps = negotiated.bitrate_kbps,
        dtx = negotiated.dtx_enabled,
        frame_ms = negotiated.frame_duration.duration_ms(),
        mic = session.mic.is_some(),
        "Attached audiofwd client.",
    );
    Ok(session)
}

fn accept_pending_clients(
    listener: &UnixListener,
    pending: &mut Vec<PendingClient>,
    now: BootTime,
) {
    loop {
        match listener.accept() {
            Ok((stream, _addr)) => {
                if let Err(err) = configure_accepted_stream(&stream) {
                    warn!("Failed to configure accepted client socket: {err}");
                    continue;
                }
                if pending.len() >= MAX_PENDING_CLIENTS {
                    debug!("Evicting oldest pending handshake client on accept burst.");
                    pending.remove(0);
                }
                pending.push(PendingClient::new(stream, now));
            },
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                warn!("Accept error on listening socket: {err}");
                break;
            },
        }
    }
}

fn compute_poll_timeout<C: AudioCapture, E: AudioEncoder, MD: AudioDecoder, MP: AudioPlayback>(
    active: Option<&ActiveSession<C, E, MD, MP>>,
    pending: &[PendingClient],
    config: &ServerConfig,
    now: BootTime,
) -> PollTimeout {
    if let Some(session) = active
        && session.decoder.has_complete_frame()
    {
        return PollTimeout::ZERO;
    }
    let mut earliest: Option<BootTime> = active.map(|session| session.next_deadline(config));
    for p in pending {
        earliest = Some(match earliest {
            Some(cur) => cur.min(p.deadline),
            None => p.deadline,
        });
    }
    let Some(deadline) = earliest else {
        return PollTimeout::NONE;
    };
    let remaining = deadline.saturating_duration_since(now);
    if remaining.is_zero() {
        PollTimeout::ZERO
    } else {
        let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
        PollTimeout::from(ms.max(1))
    }
}

/// Runs the single-active-client `audiofwdd` server loop on `listener` until
/// `shutdown_fd` becomes readable.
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
    let mut pending: Vec<PendingClient> = Vec::with_capacity(MAX_PENDING_CLIENTS);
    let mut read_buf = [0u8; READ_CHUNK_SIZE];

    loop {
        let now = BootTime::now();
        if let Some(session) = active.as_mut()
            && let Some(mic) = &mut session.mic
        {
            mic.driver.advance_ticks(&mut mic.next_tick, now);
        }

        let timeout = compute_poll_timeout(active.as_ref(), &pending, &config, now);

        let mut poll_fds: Vec<PollFd<'_>> = Vec::with_capacity(4 + pending.len());
        poll_fds.push(PollFd::new(listener.as_fd(), PollFlags::POLLIN));
        poll_fds.push(PollFd::new(shutdown_fd, PollFlags::POLLIN));

        let active_sock_idx = if let Some(session) = active.as_ref() {
            let mut sock_events = PollFlags::POLLIN;
            if !session.write_queue.is_empty() {
                sock_events |= PollFlags::POLLOUT;
            }
            let idx = poll_fds.len();
            poll_fds.push(PollFd::new(session.stream.as_fd(), sock_events));
            poll_fds.push(PollFd::new(session.capture.poll_fd(), PollFlags::POLLIN));
            Some(idx)
        } else {
            None
        };
        let pending_start_idx = poll_fds.len();
        for p in &pending {
            poll_fds.push(PollFd::new(p.stream.as_fd(), p.poll_events()));
        }

        poll_interruptible(&mut poll_fds, timeout)?;

        let listener_revents = poll_fds[0].revents().unwrap_or_else(PollFlags::empty);
        let shutdown_revents = poll_fds[1].revents().unwrap_or_else(PollFlags::empty);
        let active_revents = active_sock_idx.map(|idx| {
            (
                poll_fds[idx].revents().unwrap_or_else(PollFlags::empty),
                poll_fds[idx + 1].revents().unwrap_or_else(PollFlags::empty),
            )
        });
        let pending_revents: Vec<PollFlags> = poll_fds[pending_start_idx..]
            .iter()
            .map(|pfd| pfd.revents().unwrap_or_else(PollFlags::empty))
            .collect();
        drop(poll_fds);

        if shutdown_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL)
        {
            info!("Shutdown signal received; stopping audiofwdd.");
            if let Some(session) = active.as_mut() {
                session.shutdown_mic();
            }
            notify_stopping();
            break;
        }

        let now = BootTime::now();

        let mut next_pending = Vec::with_capacity(pending.len());
        let mut ready_replacement: Option<(UnixStream, FrameDecoder, NegotiatedSession)> = None;
        for (p, revents) in pending.into_iter().zip(pending_revents) {
            match step_pending_client(p, revents, now, &config) {
                (Some(still_pending), PendingStep::KeepWaiting) => {
                    next_pending.push(still_pending);
                },
                (None, PendingStep::Drop) => {},
                (
                    None,
                    PendingStep::ReadyToAttach {
                        stream,
                        decoder,
                        negotiated,
                    },
                ) => {
                    if ready_replacement
                        .replace((stream, decoder, negotiated))
                        .is_some()
                    {
                        debug!("Superseded earlier ready pending client in same poll tick.");
                    }
                },
                _ => {},
            }
        }
        pending = next_pending;

        if listener_revents.contains(PollFlags::POLLIN) {
            accept_pending_clients(&listener, &mut pending, now);
            let mut after_accept = Vec::with_capacity(pending.len());
            for p in pending {
                match step_pending_client(p, PollFlags::POLLIN, now, &config) {
                    (Some(still_pending), PendingStep::KeepWaiting) => {
                        after_accept.push(still_pending);
                    },
                    (None, PendingStep::Drop) => {},
                    (
                        None,
                        PendingStep::ReadyToAttach {
                            stream,
                            decoder,
                            negotiated,
                        },
                    ) => {
                        ready_replacement = Some((stream, decoder, negotiated));
                    },
                    _ => {},
                }
            }
            pending = after_accept;
        }

        if let Some((stream, decoder, negotiated)) = ready_replacement {
            if let Some(old_session) = active.as_mut() {
                info!("Validated replacement client connected; displacing active audio session.");
                old_session.shutdown_mic();
                active = None;
            }
            match promote_validated_client(
                stream,
                decoder,
                negotiated,
                &config,
                capture_factory,
                encoder_factory,
                mic_output_factory,
                now,
            ) {
                Ok(new_session) => active = Some(new_session),
                Err(error_client) => {
                    if !matches!(
                        &error_client.phase,
                        PendingPhase::SendingError { write_queue } if write_queue.is_empty()
                    ) && pending.len() < MAX_PENDING_CLIENTS
                    {
                        pending.push(error_client);
                    }
                },
            }
            continue;
        }

        let Some(session) = active.as_mut() else {
            continue;
        };
        let (sock_revents, capture_revents) =
            active_revents.unwrap_or((PollFlags::empty(), PollFlags::empty()));
        let mut disconnect = false;

        if capture_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR) {
            let mut frames_read = 0usize;
            while frames_read < MAX_FRAMES_PER_TICK {
                match session.capture.try_read_frame(&mut session.pcm_buf) {
                    Ok(CaptureRead::Frame) => {
                        frames_read += 1;
                        if let Err(err) = session.sender.handle_captured_pcm(
                            &session.pcm_buf,
                            &mut session.write_queue,
                            config.max_queued_audio_frames,
                        ) {
                            warn!("Failed encoding captured audio frame: {err:#}");
                            disconnect = true;
                            break;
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

        if !disconnect
            && let Err(err) = session.sender.maybe_emit_periodic(
                &mut session.write_queue,
                config.capture_suspend_timeout,
                config.capture_suspend_keepalive,
                config.max_queued_audio_frames,
                now,
            )
        {
            warn!("Failed encoding periodic frame: {err:#}");
            disconnect = true;
        }

        if !disconnect
            && (sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP)
                || session.decoder.has_complete_frame())
        {
            let mut eof = false;
            let mut frames_processed = 0usize;
            loop {
                while !disconnect && frames_processed < MAX_FRAMES_PER_TICK {
                    match session.decoder.next_frame() {
                        Ok(Some(frame)) => {
                            frames_processed += 1;
                            match session.handle_client_frame(frame, BootTime::now()) {
                                Ok(true) => {},
                                Ok(false) => disconnect = true,
                                Err(err) => {
                                    warn!("Client frame handling failed: {err:#}");
                                    disconnect = true;
                                },
                            }
                        },
                        Ok(None) => break,
                        Err(err) => {
                            warn!("Client frame decode error: {err}");
                            disconnect = true;
                        },
                    }
                }
                if disconnect || frames_processed >= MAX_FRAMES_PER_TICK || eof {
                    break;
                }
                let cap = session.decoder.remaining_capacity().min(read_buf.len());
                if cap == 0 {
                    warn!(
                        "Client input buffer reached cap with no decodable frame; disconnecting."
                    );
                    disconnect = true;
                    break;
                }
                match session.stream.read(&mut read_buf[..cap]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    },
                    Ok(n) => {
                        if let Err(err) = session.decoder.push_bytes(&read_buf[..n]) {
                            warn!("Client decoder overflow: {err}");
                            disconnect = true;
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
            if eof {
                disconnect = true;
            }
        }

        if !disconnect
            && !session.write_queue.is_empty()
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
            session.shutdown_mic();
            active = None;
        }
    }

    Ok(())
}

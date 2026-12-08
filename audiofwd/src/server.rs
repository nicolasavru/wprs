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
//! and latency-bounded outbound congestion dropping.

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

use crate::codec::AudioEncoder;
use crate::codec::AudioEncoderFactory;
use crate::dtx::DtxAction;
use crate::dtx::DtxConfig;
use crate::dtx::SilenceDetector;
use crate::protocol::DEFAULT_BITRATE_KBPS;
use crate::protocol::FRAME_SAMPLES_INTERLEAVED;
use crate::protocol::FRAME_SAMPLES_PER_CH;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::ProtocolError;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::STEREO_CHANNELS;
use crate::protocol::STREAM_PLAYBACK;
use crate::protocol::WriteQueue;
use crate::protocol::encode_frame_vec;
use crate::protocol::is_valid_bitrate_kbps;
use crate::pulse::AudioCapture;
use crate::pulse::AudioCaptureFactory;
use crate::pulse::CaptureRead;

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;

/// Default maximum queued unsent audio frames (`6 * 20 ms = 120 ms`) on the
/// server socket before dropping stale frames under WAN congestion.
pub const DEFAULT_MAX_QUEUED_AUDIO_FRAMES: usize = 6;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const READ_CHUNK_SIZE: usize = 4096;
const DEFAULT_CAPTURE_SUSPEND_TIMEOUT: Duration = Duration::from_millis(200);
const DEFAULT_CAPTURE_SUSPEND_KEEPALIVE: Duration = Duration::from_secs(1);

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
                    flags: _,
                } => Ok(HandshakeRead::Hello {
                    requested_bitrate_kbps,
                    requested_dtx,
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

struct ActiveSession<C: AudioCapture, E: AudioEncoder> {
    stream: UnixStream,
    decoder: FrameDecoder,
    write_queue: WriteQueue,
    capture: C,
    encoder: E,
    dtx: SilenceDetector,
    next_seq: u32,
    next_timestamp_samples: u64,
    last_capture_at: Instant,
    suspend_silence_sent: bool,
    last_suspend_marker_at: Instant,
    dropped_audio_frames: u64,
}

impl<C: AudioCapture, E: AudioEncoder> ActiveSession<C, E> {
    fn emit_silence_frame(&mut self) -> Result<bool> {
        let seq = self.next_seq;
        let timestamp_samples = self.next_timestamp_samples;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_timestamp_samples = self
            .next_timestamp_samples
            .wrapping_add(FRAME_SAMPLES_PER_CH as u64);

        // Clear any stale queued audio frames behind an explicit silence
        // transition so the client stops playback promptly.
        let cleared = self.write_queue.clear_unsent_audio();
        self.dropped_audio_frames += cleared as u64;

        let ok = self.write_queue.enqueue_frame(&Frame::Silence {
            stream_id: STREAM_PLAYBACK,
            seq,
            timestamp_samples,
        })?;
        Ok(ok)
    }

    fn handle_captured_pcm(
        &mut self,
        pcm: &[i16; FRAME_SAMPLES_INTERLEAVED],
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
                let wire = encode_frame_vec(&Frame::AudioPacket {
                    stream_id: STREAM_PLAYBACK,
                    seq,
                    timestamp_samples,
                    opus_data,
                })?;
                let dropped = self
                    .write_queue
                    .enqueue_audio_bounded(wire, max_queued_audio_frames);
                if dropped > 0 {
                    self.dropped_audio_frames += dropped as u64;
                    debug!(
                        dropped,
                        total_dropped = self.dropped_audio_frames,
                        "Dropped stale outbound audio frame(s) under link congestion.",
                    );
                }
                Ok(true)
            },
            DtxAction::EmitSilenceMarker => {
                if let Err(err) = self.encoder.reset() {
                    debug!("Encoder reset on DTX silence returned error: {err:#}");
                }
                self.emit_silence_frame()
            },
            DtxAction::Suppress => {
                self.next_seq = self.next_seq.wrapping_add(1);
                self.next_timestamp_samples = self
                    .next_timestamp_samples
                    .wrapping_add(FRAME_SAMPLES_PER_CH as u64);
                Ok(true)
            },
        }
    }

    fn handle_client_frame(&mut self, frame: Frame) -> Result<bool> {
        match frame {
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
        let deadline = if self.suspend_silence_sent {
            self.last_suspend_marker_at + config.capture_suspend_keepalive
        } else {
            self.last_capture_at + config.capture_suspend_timeout
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        let ms = remaining.as_millis().min(u128::from(u16::MAX)) as u16;
        PollTimeout::from(ms.max(1))
    }

    fn maybe_emit_suspend_silence(&mut self, config: &ServerConfig) -> Result<bool> {
        if !self.suspend_silence_sent {
            if self.last_capture_at.elapsed() >= config.capture_suspend_timeout {
                self.suspend_silence_sent = true;
                self.last_suspend_marker_at = Instant::now();
                if !self.dtx.is_in_silence() {
                    if let Err(err) = self.encoder.reset() {
                        debug!("Encoder reset on capture suspend returned error: {err:#}");
                    }
                    self.dtx.reset();
                    return self.emit_silence_frame();
                }
            }
        } else if self.last_suspend_marker_at.elapsed() >= config.capture_suspend_keepalive {
            self.last_suspend_marker_at = Instant::now();
            return self.emit_silence_frame();
        }
        Ok(true)
    }
}

enum AttachOutcome<C: AudioCapture, E: AudioEncoder> {
    Attached(ActiveSession<C, E>),
    Rejected,
    Shutdown,
}

fn attach_client<CF: AudioCaptureFactory, EF: AudioEncoderFactory>(
    mut stream: UnixStream,
    config: &ServerConfig,
    capture_factory: &CF,
    encoder_factory: &EF,
    shutdown_fd: BorrowedFd<'_>,
) -> AttachOutcome<CF::Capture, EF::Encoder> {
    if let Err(err) = stream.set_nonblocking(true) {
        warn!("Failed to set accepted client socket non-blocking: {err}");
        return AttachOutcome::Rejected;
    }

    let mut decoder = FrameDecoder::new();
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let (requested_bitrate_kbps, requested_dtx) =
        match read_client_handshake(&mut stream, &mut decoder, shutdown_fd, deadline) {
            Ok(HandshakeRead::Shutdown) => return AttachOutcome::Shutdown,
            Ok(HandshakeRead::Hello {
                requested_bitrate_kbps,
                requested_dtx,
            }) => (requested_bitrate_kbps, requested_dtx),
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

    let capture = match capture_factory.open_capture() {
        Ok(cap) => cap,
        Err(err) => {
            warn!("Failed to open audio capture stream: {err:#}");
            send_handshake_error(&mut stream, &format!("Audio capture setup failed: {err}"));
            return AttachOutcome::Rejected;
        },
    };

    let mut write_queue = WriteQueue::default();
    let mut hello_wire = Vec::from(MAGIC_HEADER.as_slice());
    let server_hello = Frame::ServerHello {
        sample_rate: SAMPLE_RATE,
        channels: STEREO_CHANNELS,
        frame_samples: FRAME_SAMPLES_PER_CH as u16,
        bitrate_bps: u32::from(negotiated.bitrate_kbps) * 1000,
        dtx_enabled: negotiated.dtx_enabled,
        flags: 0,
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
        encoder,
        dtx: SilenceDetector::new(dtx_cfg),
        next_seq: 0,
        next_timestamp_samples: 0,
        last_capture_at: now,
        suspend_silence_sent: false,
        last_suspend_marker_at: now,
        dropped_audio_frames: 0,
    };

    // Process any frames pipelined right after ClientHello.
    loop {
        match session.decoder.next_frame() {
            Ok(Some(frame)) => match session.handle_client_frame(frame) {
                Ok(true) => {},
                Ok(false) => return AttachOutcome::Rejected,
                Err(err) => {
                    warn!("Failed handling pipelined client frame: {err:#}");
                    return AttachOutcome::Rejected;
                },
            },
            Ok(None) => break,
            Err(err) => {
                warn!("Invalid pipelined frame from client: {err}");
                return AttachOutcome::Rejected;
            },
        }
    }

    if let Err(err) = session.write_queue.flush_to(&mut session.stream) {
        debug!("Failed flushing ServerHello to client: {err}");
        return AttachOutcome::Rejected;
    }

    info!(
        bitrate_kbps = negotiated.bitrate_kbps,
        dtx = negotiated.dtx_enabled,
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
/// While no client is connected, no `AudioCapture` instance exists and `poll(2)`
/// sleeps indefinitely (0% idle CPU). When a new client connects while an old
/// client is attached, the old client and its capture stream are torn down
/// cleanly before attaching the new client.
pub fn run_server<CF: AudioCaptureFactory, EF: AudioEncoderFactory>(
    listener: UnixListener,
    config: ServerConfig,
    capture_factory: &CF,
    encoder_factory: &EF,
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

    let mut active: Option<ActiveSession<CF::Capture, EF::Encoder>> = None;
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
            // Drop old session (closing socket + stopping capture) before
            // attaching the replacement client.
            active = None;
            match attach_client(
                new_stream,
                &config,
                capture_factory,
                encoder_factory,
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

        if capture_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR) {
            loop {
                match session.capture.try_read_frame(&mut pcm_buf) {
                    Ok(CaptureRead::Frame) => {
                        match session.handle_captured_pcm(&pcm_buf, config.max_queued_audio_frames)
                        {
                            Ok(true) => {},
                            Ok(false) => {
                                warn!("Client control write queue overflowed; disconnecting.");
                                disconnect = true;
                                break;
                            },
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
            match session.maybe_emit_suspend_silence(&config) {
                Ok(true) => {},
                Ok(false) => {
                    warn!("Client write queue overflowed on silence marker; disconnecting.");
                    disconnect = true;
                },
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

            while !disconnect {
                match session.decoder.next_frame() {
                    Ok(Some(frame)) => match session.handle_client_frame(frame) {
                        Ok(true) => {},
                        Ok(false) => disconnect = true,
                        Err(err) => {
                            warn!("Client control frame handling failed: {err:#}");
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

            if eof {
                disconnect = true;
            }
        }

        if !disconnect
            && !session.write_queue.is_empty()
            && (sock_revents.contains(PollFlags::POLLOUT)
                || capture_revents.intersects(PollFlags::POLLIN)
                || sock_revents.intersects(PollFlags::POLLIN)
                || session.suspend_silence_sent)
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
            active = None;
        }
    }

    Ok(())
}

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
//! pause, and bounded-backoff auto-reconnect.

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
use crate::codec::apply_plc_fade_out;
use crate::jitter::JitterBuffer;
use crate::jitter::JitterConfig;
use crate::jitter::PlayoutDecision;
use crate::protocol::FRAME_DURATION_MS;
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
use crate::pulse::AudioPlayback;

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;

/// Default initial reconnect backoff (`200 ms`).
pub const DEFAULT_RECONNECT_INITIAL_BACKOFF: Duration = Duration::from_millis(200);

/// Default maximum reconnect backoff (`5 s`).
pub const DEFAULT_RECONNECT_MAX_BACKOFF: Duration = Duration::from_secs(5);

/// Default consecutive silence frames (`25 * 20 ms = 500 ms`) before pausing
/// the local playback stream so local audio hardware can suspend.
pub const DEFAULT_IDLE_PAUSE_FRAMES: u32 = 25;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const FRAME_INTERVAL: Duration = Duration::from_millis(FRAME_DURATION_MS as u64);
const READ_CHUNK_SIZE: usize = 8192;
const MAX_TICKS_PER_WAKE: usize = 4;
const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
const DEFAULT_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Configuration for the local `audiofwd` playback client.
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
    Ready { bitrate_bps: u32, dtx_enabled: bool },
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
                    flags: _,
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

struct PlayoutDriver<D: AudioDecoder, P: AudioPlayback> {
    jitter: JitterBuffer,
    decoder: D,
    playback: P,
    idle_pause_frames: u32,
    consecutive_silence_frames: u32,
    pcm_buf: [i16; FRAME_SAMPLES_INTERLEAVED],
}

impl<D: AudioDecoder, P: AudioPlayback> PlayoutDriver<D, P> {
    fn new(jitter: JitterBuffer, decoder: D, playback: P, idle_pause_frames: u32) -> Self {
        Self {
            jitter,
            decoder,
            playback,
            idle_pause_frames,
            consecutive_silence_frames: 0,
            pcm_buf: [0i16; FRAME_SAMPLES_INTERLEAVED],
        }
    }

    fn is_parked_idle(&self) -> bool {
        self.jitter.is_in_dtx_silence() && !self.playback.is_active()
    }

    fn handle_silence_tick(&mut self) {
        if !self.playback.is_active() {
            return;
        }
        self.consecutive_silence_frames = self.consecutive_silence_frames.saturating_add(1);
        if self.consecutive_silence_frames >= self.idle_pause_frames {
            if let Err(err) = self.playback.pause_idle() {
                warn!("Failed pausing idle local playback stream: {err:#}");
            }
            if let Err(err) = self.decoder.reset() {
                debug!("Decoder reset on extended silence returned error: {err:#}");
            }
        } else {
            self.pcm_buf.fill(0);
            if let Err(err) = self.playback.write_frame(&self.pcm_buf) {
                warn!("Local playback silence frame write failed: {err:#}");
            }
        }
    }

    fn tick_once(&mut self) {
        let max_plc = self.jitter.config().max_plc_frames;
        match self.jitter.tick_playout() {
            PlayoutDecision::DecodePacket(opus_data) => {
                self.consecutive_silence_frames = 0;
                if let Err(err) = self.decoder.decode_packet(&opus_data, &mut self.pcm_buf) {
                    warn!("Opus packet decode failed ({err:#}); falling back to PLC.");
                    if let Err(plc_err) = self.decoder.decode_plc(&mut self.pcm_buf) {
                        warn!("Fallback PLC decode failed: {plc_err:#}");
                        self.pcm_buf.fill(0);
                    }
                }
                if let Err(err) = self.playback.write_frame(&self.pcm_buf) {
                    warn!("Local playback write failed: {err:#}");
                }
            },
            PlayoutDecision::DecodeFec(next_packet) => {
                self.consecutive_silence_frames = 0;
                if let Err(err) = self.decoder.decode_fec(&next_packet, &mut self.pcm_buf) {
                    debug!("Opus FEC decode failed ({err:#}); falling back to PLC.");
                    if let Err(plc_err) = self.decoder.decode_plc(&mut self.pcm_buf) {
                        warn!("Fallback PLC decode failed: {plc_err:#}");
                        self.pcm_buf.fill(0);
                    }
                }
                if let Err(err) = self.playback.write_frame(&self.pcm_buf) {
                    warn!("Local playback write failed: {err:#}");
                }
            },
            PlayoutDecision::ConcealLoss { consecutive_plc } => {
                if consecutive_plc <= max_plc.saturating_add(1) {
                    self.consecutive_silence_frames = 0;
                    if let Err(err) = self.decoder.decode_plc(&mut self.pcm_buf) {
                        warn!("Opus PLC decode failed: {err:#}");
                        self.pcm_buf.fill(0);
                    }
                    apply_plc_fade_out(&mut self.pcm_buf, consecutive_plc, max_plc);
                    if let Err(err) = self.playback.write_frame(&self.pcm_buf) {
                        warn!("Local playback PLC write failed: {err:#}");
                    }
                } else {
                    self.handle_silence_tick();
                }
            },
            PlayoutDecision::Silence => {
                self.handle_silence_tick();
            },
        }
    }

    fn into_parts(self) -> (D, P) {
        (self.decoder, self.playback)
    }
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

/// Runs a single `audiofwd` playback session over an already-connected
/// `UnixStream` until server EOF, fatal error, or `shutdown_fd` readability.
///
/// Always pauses `playback` cleanly before returning.
pub fn run_client_on_stream<D: AudioDecoder, P: AudioPlayback>(
    mut stream: UnixStream,
    config: ClientConfig,
    decoder: &mut D,
    playback: &mut P,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<SessionOutcome> {
    let client_hello = Frame::ClientHello {
        requested_bitrate_kbps: config.requested_bitrate_kbps,
        requested_dtx: config.requested_dtx,
        flags: 0,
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
    let (bitrate_bps, dtx_enabled) =
        match read_server_handshake(&mut stream, &mut frame_decoder, shutdown_fd, deadline)? {
            ServerHandshakeResult::Shutdown => return Ok(SessionOutcome::Shutdown),
            ServerHandshakeResult::Ready {
                bitrate_bps,
                dtx_enabled,
            } => (bitrate_bps, dtx_enabled),
        };
    info!(
        bitrate_kbps = bitrate_bps / 1000,
        dtx = dtx_enabled,
        min_jitter_ms = config.jitter.min_frames * FRAME_DURATION_MS as usize,
        max_jitter_ms = config.jitter.max_frames * FRAME_DURATION_MS as usize,
        "Connected to audiofwdd; playback stream ready.",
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
    let mut shutdown = false;

    while running {
        let now = Instant::now();
        if let Some(tick_due) = next_tick {
            if now >= tick_due {
                let mut due = tick_due;
                let mut ran = 0usize;
                while now >= due && ran < MAX_TICKS_PER_WAKE && !driver.is_parked_idle() {
                    driver.tick_once();
                    due += FRAME_INTERVAL;
                    ran += 1;
                }
                if driver.is_parked_idle() {
                    next_tick = None;
                } else if now.saturating_duration_since(due) > FRAME_INTERVAL * 4 {
                    // Resync after system suspend or severe host stall.
                    next_tick = Some(Instant::now() + FRAME_INTERVAL);
                } else {
                    next_tick = Some(due);
                }
            }
        } else if !driver.is_parked_idle() {
            next_tick = Some(now);
            continue;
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
        let wake_deadline = match next_tick {
            Some(tick_due) => tick_due.min(keepalive_deadline),
            None => keepalive_deadline,
        };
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
        let mut fds = [
            PollFd::new(stream.as_fd(), sock_events),
            PollFd::new(shutdown_fd, PollFlags::POLLIN),
        ];
        poll_interruptible(&mut fds, poll_timeout)?;

        let sock_revents = fds[0].revents().unwrap_or_else(PollFlags::empty);
        let shut_revents = fds[1].revents().unwrap_or_else(PollFlags::empty);

        if shut_revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLNVAL) {
            debug!("Client received shutdown signal.");
            shutdown = true;
            break;
        }

        if sock_revents.intersects(PollFlags::POLLIN | PollFlags::POLLHUP) {
            let mut eof = false;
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
            if was_parked && !driver.is_parked_idle() && next_tick.is_none() {
                next_tick = Some(Instant::now());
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
pub fn run_client<D: AudioDecoder, P: AudioPlayback>(
    socket_path: &Path,
    config: ClientConfig,
    mut decoder: D,
    mut playback: P,
    shutdown_fd: BorrowedFd<'_>,
) -> Result<()> {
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
                match run_client_on_stream(stream, config, &mut decoder, &mut playback, shutdown_fd)
                {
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

impl<D: AudioDecoder> AudioDecoder for &mut D {
    fn decode_packet(
        &mut self,
        packet: &[u8],
        out: &mut [i16; FRAME_SAMPLES_INTERLEAVED],
    ) -> Result<()> {
        (**self).decode_packet(packet, out)
    }

    fn decode_fec(
        &mut self,
        next_packet: &[u8],
        out: &mut [i16; FRAME_SAMPLES_INTERLEAVED],
    ) -> Result<()> {
        (**self).decode_fec(next_packet, out)
    }

    fn decode_plc(&mut self, out: &mut [i16; FRAME_SAMPLES_INTERLEAVED]) -> Result<()> {
        (**self).decode_plc(out)
    }

    fn reset(&mut self) -> Result<()> {
        (**self).reset()
    }
}

impl<P: AudioPlayback> AudioPlayback for &mut P {
    fn write_frame(&mut self, pcm: &[i16; FRAME_SAMPLES_INTERLEAVED]) -> Result<()> {
        (**self).write_frame(pcm)
    }

    fn pause_idle(&mut self) -> Result<()> {
        (**self).pause_idle()
    }

    fn is_active(&self) -> bool {
        (**self).is_active()
    }
}

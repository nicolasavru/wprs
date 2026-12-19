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

//! RFC 6455 WebSocket upgrade validation and bidirectional binary WebSocket <->
//! Unix stream bridging with bounded backpressure, write/liveness timeouts,
//! session cancellation, and framing-aware `/ws-audio` shedding.

use std::collections::VecDeque;
use std::time::Duration;

use anyhow::Result;
use anyhow::bail;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use bytes::BytesMut;
use futures_util::SinkExt;
use futures_util::StreamExt;
use http::HeaderMap;
use http::Method;
use http::header;
use sha1_smol::Sha1;
use tokio::io::AsyncRead;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWrite;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio::sync::watch;
use tokio_websockets::CloseCode;
use tokio_websockets::Limits;
use tokio_websockets::Message;
use tokio_websockets::ServerBuilder;
use tokio_websockets::WebSocketStream;
use wprs_protocol::time::BootTime;

/// RFC 6455 Section 1.3 handshake GUID.
const WEBSOCKET_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Maximum permitted incoming WebSocket message size on `/ws` (12 MiB).
pub const MAX_WS_PAYLOAD_BYTES: usize = 12 * 1024 * 1024;

/// Maximum permitted incoming WebSocket message size on `/ws-audio` (64 KiB).
pub const MAX_WS_AUDIO_PAYLOAD_BYTES: usize = 64 * 1024;

/// Reusable read buffer target size when coalescing Unix socket reads into
/// outbound WebSocket binary frames (256 KiB).
const UNIX_READ_BATCH_BYTES: usize = 256 * 1024;

/// Bounded capacity of the `ws -> unix_write` handoff queue.
const UNIX_WRITE_QUEUE_CAP: usize = 4;

/// Default timeout for flushing a WebSocket or Unix write before tearing down a
/// stalled connection.
pub const DEFAULT_WS_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Default interval between server-initiated WebSocket Ping probes.
pub const DEFAULT_WS_PING_INTERVAL: Duration = Duration::from_secs(15);

/// Default timeout awaiting a Pong (or any frame) after sending a Ping probe.
pub const DEFAULT_WS_PONG_TIMEOUT: Duration = Duration::from_secs(30);

/// Bounded timeout used when flushing a best-effort Close frame during teardown.
const CLOSE_FLUSH_TIMEOUT: Duration = Duration::from_secs(1);

// `audiofwd` wire framing constants (`audiofwd/src/protocol.rs`).
const AUDIOFWD_MAGIC: &[u8; 9] = b"AUDIOFWD\x01";
const AUDIOFWD_FRAME_HEADER_LEN: usize = 3;
const AUDIOFWD_KIND_AUDIO_PACKET: u8 = 0x03;
const AUDIOFWD_MAX_PAYLOAD_LEN: usize = 4096;
const MAX_QUEUED_AUDIO_PACKETS: usize = 6;

/// Low-watermark (`8 KiB`) applied to `/ws-audio` TCP sockets on Linux so
/// kernel TCP buffers do not accumulate seconds of stale audio.
#[cfg(target_os = "linux")]
const AUDIO_TCP_NOTSENT_LOWAT: libc::c_int = 8 * 1024;

/// DiffServ Expedited Forwarding (`DSCP EF = 46`, TOS byte `0xb8`) for
/// interactive real-time audio streams.
#[cfg(target_os = "linux")]
const AUDIO_DSCP_EF_TOS: libc::c_int = 0xb8;

/// Applies best-effort low-latency TCP socket tuning (`TCP_NOTSENT_LOWAT` and
/// DSCP EF traffic class) to a `/ws-audio` TCP connection on Linux.
#[cfg(target_os = "linux")]
pub fn tune_audio_tcp_stream(stream: &tokio::net::TcpStream) {
    use std::os::fd::AsFd;
    use std::os::fd::AsRawFd;

    let fd = stream.as_fd().as_raw_fd();
    let lowat = AUDIO_TCP_NOTSENT_LOWAT;
    // SAFETY: `fd` is borrowed from live `stream` for the duration of this
    // call, and `lowat` is a valid `c_int` matching `TCP_NOTSENT_LOWAT`.
    unsafe {
        libc::setsockopt(
            fd,
            libc::IPPROTO_TCP,
            libc::TCP_NOTSENT_LOWAT,
            (&raw const lowat).cast::<libc::c_void>(),
            std::mem::size_of_val(&lowat) as libc::socklen_t,
        );
    }

    let tos = AUDIO_DSCP_EF_TOS;
    match stream.local_addr() {
        Ok(std::net::SocketAddr::V4(_)) => {
            // SAFETY: `fd` is an IPv4 TCP socket and `tos` is a valid `c_int`.
            unsafe {
                libc::setsockopt(
                    fd,
                    libc::IPPROTO_IP,
                    libc::IP_TOS,
                    (&raw const tos).cast::<libc::c_void>(),
                    std::mem::size_of_val(&tos) as libc::socklen_t,
                );
            }
        },
        Ok(std::net::SocketAddr::V6(_)) => {
            // SAFETY: `fd` is an IPv6 TCP socket and `tos` is a valid `c_int`.
            unsafe {
                libc::setsockopt(
                    fd,
                    libc::IPPROTO_IPV6,
                    libc::IPV6_TCLASS,
                    (&raw const tos).cast::<libc::c_void>(),
                    std::mem::size_of_val(&tos) as libc::socklen_t,
                );
            }
        },
        Err(_) => {},
    }
}

#[cfg(not(target_os = "linux"))]
pub fn tune_audio_tcp_stream(_stream: &tokio::net::TcpStream) {}

fn header_contains_token(headers: &HeaderMap, name: &header::HeaderName, token: &str) -> bool {
    headers.get_all(name).iter().any(|val| {
        val.to_str().is_ok_and(|raw| {
            raw.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(token))
        })
    })
}

/// Computes the RFC 6455 `Sec-WebSocket-Accept` header value for `key`.
pub fn compute_websocket_accept(key: &str) -> String {
    let mut hasher = Sha1::new();
    hasher.update(key.as_bytes());
    hasher.update(WEBSOCKET_GUID.as_bytes());
    STANDARD.encode(hasher.digest().bytes())
}

/// Validates an incoming HTTP/1.1 WebSocket upgrade request and returns the
/// computed `Sec-WebSocket-Accept` response header value.
pub fn validate_ws_upgrade(method: &Method, headers: &HeaderMap) -> Result<String> {
    if method != Method::GET {
        bail!("WebSocket upgrade requires GET.");
    }
    if !header_contains_token(headers, &header::UPGRADE, "websocket") {
        bail!("Missing or invalid Upgrade: websocket header.");
    }
    if !header_contains_token(headers, &header::CONNECTION, "upgrade") {
        bail!("Missing or invalid Connection: Upgrade header.");
    }
    let version = headers
        .get(header::SEC_WEBSOCKET_VERSION)
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    if version != Some("13") {
        bail!("Unsupported or missing Sec-WebSocket-Version (expected 13).");
    }

    let mut key_values = headers.get_all(header::SEC_WEBSOCKET_KEY).iter();
    let Some(first_key) = key_values.next() else {
        bail!("Missing Sec-WebSocket-Key header.");
    };
    if key_values.next().is_some() {
        bail!("Duplicate Sec-WebSocket-Key header.");
    }
    let key_str = first_key
        .to_str()
        .map(str::trim)
        .map_err(|_| anyhow::anyhow!("Non-UTF-8 Sec-WebSocket-Key header."))?;
    let decoded = STANDARD
        .decode(key_str)
        .map_err(|_| anyhow::anyhow!("Invalid base64 Sec-WebSocket-Key header."))?;
    if decoded.len() != 16 {
        bail!("Sec-WebSocket-Key must decode to exactly 16 bytes.");
    }

    Ok(compute_websocket_accept(key_str))
}

/// Constructs a server-side [`WebSocketStream`] over an upgraded HTTP stream
/// with an explicit maximum incoming payload size in bytes.
pub fn server_stream_with_limit<S: AsyncRead + AsyncWrite + Unpin>(
    stream: S,
    max_payload_len: usize,
) -> WebSocketStream<S> {
    ServerBuilder::new()
        .limits(Limits::default().max_payload_len(Some(max_payload_len)))
        .serve(stream)
}

/// Constructs a server-side [`WebSocketStream`] over an upgraded HTTP stream
/// with [`MAX_WS_PAYLOAD_BYTES`] enforced.
pub fn server_stream<S: AsyncRead + AsyncWrite + Unpin>(stream: S) -> WebSocketStream<S> {
    server_stream_with_limit(stream, MAX_WS_PAYLOAD_BYTES)
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum AudioParseState {
    DetectMagic,
    Framed,
    Passthrough,
}

#[derive(Debug, Clone)]
struct QueuedAudioChunk {
    is_audio_packet: bool,
    bytes: Bytes,
}

/// Framing-aware outbound queue for `/ws-audio` (`audiofwd` wire protocol).
///
/// Parses the 9-byte `AUDIOFWD\x01` header followed by
/// `[kind: u8][len: u16 BE][payload]` frames. Whenever more than
/// [`MAX_QUEUED_AUDIO_PACKETS`] `AudioPacket` (`0x03`) frames accumulate before
/// flushing to WebSocket, the oldest `AudioPacket` frames are dropped while
/// control/handshake/silence/clock-sync frames are always preserved.
#[derive(Debug)]
pub(crate) struct AudioShedQueue {
    state: AudioParseState,
    buf: BytesMut,
    queue: VecDeque<QueuedAudioChunk>,
    queued_audio_packets: usize,
    shed_packets: u64,
}

impl Default for AudioShedQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioShedQueue {
    pub(crate) fn new() -> Self {
        Self {
            state: AudioParseState::DetectMagic,
            buf: BytesMut::with_capacity(8 * 1024),
            queue: VecDeque::new(),
            queued_audio_packets: 0,
            shed_packets: 0,
        }
    }

    fn push_frame(&mut self, is_audio_packet: bool, bytes: Bytes) {
        if is_audio_packet {
            while self.queued_audio_packets >= MAX_QUEUED_AUDIO_PACKETS {
                if let Some(pos) = self.queue.iter().position(|c| c.is_audio_packet) {
                    self.queue.remove(pos);
                    self.queued_audio_packets -= 1;
                    self.shed_packets += 1;
                } else {
                    break;
                }
            }
            self.queued_audio_packets += 1;
        }
        self.queue.push_back(QueuedAudioChunk {
            is_audio_packet,
            bytes,
        });
    }

    pub(crate) fn push_bytes(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        if self.state == AudioParseState::Passthrough {
            self.push_frame(false, Bytes::copy_from_slice(chunk));
            return;
        }

        self.buf.extend_from_slice(chunk);

        if self.state == AudioParseState::DetectMagic {
            let check_len = self.buf.len().min(AUDIOFWD_MAGIC.len());
            if self.buf[..check_len] != AUDIOFWD_MAGIC[..check_len] {
                self.state = AudioParseState::Passthrough;
                let all = self.buf.split().freeze();
                self.push_frame(false, all);
                return;
            }
            if self.buf.len() < AUDIOFWD_MAGIC.len() {
                return;
            }
            let magic = self.buf.split_to(AUDIOFWD_MAGIC.len()).freeze();
            self.push_frame(false, magic);
            self.state = AudioParseState::Framed;
        }

        while self.buf.len() >= AUDIOFWD_FRAME_HEADER_LEN {
            let kind = self.buf[0];
            let payload_len = usize::from(u16::from_be_bytes([self.buf[1], self.buf[2]]));
            if payload_len > AUDIOFWD_MAX_PAYLOAD_LEN {
                // Unexpected framing; fall back to raw passthrough without
                // silently corrupting bytes.
                self.state = AudioParseState::Passthrough;
                let all = self.buf.split().freeze();
                self.push_frame(false, all);
                return;
            }
            let total_len = AUDIOFWD_FRAME_HEADER_LEN + payload_len;
            if self.buf.len() < total_len {
                break;
            }
            let frame = self.buf.split_to(total_len).freeze();
            self.push_frame(kind == AUDIOFWD_KIND_AUDIO_PACKET, frame);
        }
    }

    pub(crate) fn pop_next(&mut self) -> Option<Bytes> {
        let item = self.queue.pop_front()?;
        if item.is_audio_packet {
            self.queued_audio_packets = self.queued_audio_packets.saturating_sub(1);
        }
        Some(item.bytes)
    }

    #[cfg(test)]
    pub(crate) fn shed_packets(&self) -> u64 {
        self.shed_packets
    }
}

/// Configurable timeouts, cancellation handle, and audio-shedding behavior for
/// [`bridge_ws_and_unix_with_options`].
#[derive(Debug)]
pub struct WsBridgeOptions {
    pub write_timeout: Duration,
    pub ping_interval: Duration,
    pub pong_timeout: Duration,
    pub cancel: Option<watch::Receiver<bool>>,
    pub audio_shed: bool,
}

impl Default for WsBridgeOptions {
    fn default() -> Self {
        Self {
            write_timeout: DEFAULT_WS_WRITE_TIMEOUT,
            ping_interval: DEFAULT_WS_PING_INTERVAL,
            pong_timeout: DEFAULT_WS_PONG_TIMEOUT,
            cancel: None,
            audio_shed: false,
        }
    }
}

async fn wait_cancelled(cancel: &mut Option<watch::Receiver<bool>>) {
    match cancel {
        Some(rx) => {
            if *rx.borrow() {
                return;
            }
            while rx.changed().await.is_ok() {
                if *rx.borrow() {
                    return;
                }
            }
            std::future::pending::<()>().await;
        },
        None => std::future::pending::<()>().await,
    }
}

async fn flush_close<S: AsyncRead + AsyncWrite + Unpin>(
    ws: &mut WebSocketStream<S>,
    code: CloseCode,
    reason: &'static str,
) {
    let _ = tokio::time::timeout(CLOSE_FLUSH_TIMEOUT, async {
        let _ = ws.send(Message::close(Some(code), reason)).await;
        let _ = ws.flush().await;
    })
    .await;
}

/// Bridges binary WebSocket frames bidirectionally with a raw Unix byte stream
/// using default timeouts and no external cancellation handle.
pub async fn bridge_ws_and_unix<S: AsyncRead + AsyncWrite + Unpin>(
    ws: WebSocketStream<S>,
    unix: UnixStream,
) -> Result<()> {
    bridge_ws_and_unix_with_options(ws, unix, WsBridgeOptions::default()).await
}

/// Bridges binary WebSocket frames bidirectionally with a raw Unix byte stream.
///
/// Key guarantees:
/// - `ws -> unix_write` runs on a dedicated bounded writer task so large
///   outbound Unix writes never deadlock against concurrent `unix_read -> ws`
///   streaming while still applying backpressure before polling `ws.next()`.
/// - `unix_read -> ws` reuses a `BytesMut` buffer and coalesces immediately
///   available reads via `ws.feed()` + a single bounded `ws.flush()`.
/// - Any `ws.next()` protocol/size error flushes queued RFC 6455 Close frames
///   within a bounded timeout before closing.
/// - Periodic server-initiated Ping/Pong probes and bounded write timeouts tear
///   down half-open clients promptly.
/// - Session logout/TTL expiry via `opts.cancel` terminates the stream
///   immediately.
pub async fn bridge_ws_and_unix_with_options<S: AsyncRead + AsyncWrite + Unpin>(
    mut ws: WebSocketStream<S>,
    unix: UnixStream,
    mut opts: WsBridgeOptions,
) -> Result<()> {
    let (mut unix_read, mut unix_write) = unix.into_split();
    let (unix_tx, mut unix_rx) = mpsc::channel::<Bytes>(UNIX_WRITE_QUEUE_CAP);
    let write_timeout = opts.write_timeout;

    let writer_handle = tokio::spawn(async move {
        while let Some(chunk) = unix_rx.recv().await {
            match tokio::time::timeout(write_timeout, unix_write.write_all(&chunk)).await {
                Ok(Ok(())) => {},
                Ok(Err(err)) => return Err(anyhow::Error::from(err)),
                Err(_) => bail!("Timed out writing WebSocket payload to Unix backend."),
            }
        }
        let _ = unix_write.shutdown().await;
        Ok(())
    });

    let mut read_buf = BytesMut::with_capacity(UNIX_READ_BATCH_BYTES);
    let mut audio_queue = opts.audio_shed.then(AudioShedQueue::new);
    let mut pending_ws_bytes: Option<Bytes> = None;

    let mut last_rx = BootTime::now();
    let mut awaiting_pong_since: Option<BootTime> = None;
    let tick_period = (opts.ping_interval / 2)
        .min(opts.pong_timeout / 2)
        .max(Duration::from_millis(5));
    let mut liveness_tick = tokio::time::interval(tick_period);
    liveness_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the immediate zero-delay first tick.
    liveness_tick.tick().await;

    let result: Result<()> = loop {
        if read_buf.capacity() < UNIX_READ_BATCH_BYTES / 2 {
            read_buf.reserve(UNIX_READ_BATCH_BYTES);
        }

        let has_pending_unix = pending_ws_bytes.is_some();

        tokio::select! {
            _ = wait_cancelled(&mut opts.cancel) => {
                flush_close(&mut ws, CloseCode::POLICY_VIOLATION, "Session ended").await;
                break Ok(());
            },
            _ = liveness_tick.tick() => {
                if let Some(sent_at) = awaiting_pong_since {
                    if sent_at.elapsed() >= opts.pong_timeout {
                        flush_close(&mut ws, CloseCode::GOING_AWAY, "Ping timeout").await;
                        break Err(anyhow::anyhow!("WebSocket client failed Pong liveness check."));
                    }
                } else if last_rx.elapsed() >= opts.ping_interval {
                    match tokio::time::timeout(opts.write_timeout, ws.send(Message::ping(Bytes::new()))).await {
                        Ok(Ok(())) => {
                            awaiting_pong_since = Some(BootTime::now());
                        },
                        Ok(Err(err)) => break Err(err.into()),
                        Err(_) => {
                            break Err(anyhow::anyhow!("Timed out sending WebSocket Ping probe."));
                        },
                    }
                }
            },
            unix_res = unix_read.read_buf(&mut read_buf) => {
                match unix_res {
                    Ok(0) => {
                        flush_close(&mut ws, CloseCode::NORMAL_CLOSURE, "").await;
                        break Ok(());
                    },
                    Ok(_) => {
                        // Coalesce any immediately buffered Unix bytes up to
                        // `UNIX_READ_BATCH_BYTES` before flushing once.
                        while read_buf.len() < UNIX_READ_BATCH_BYTES {
                            match unix_read.try_read_buf(&mut read_buf) {
                                Ok(0) => break,
                                Ok(_) => continue,
                                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                                Err(_) => break,
                            }
                        }

                        let flush_res = if let Some(queue) = audio_queue.as_mut() {
                            let raw = read_buf.split();
                            queue.push_bytes(&raw);
                            let mut had_frames = false;
                            let mut feed_err = None;
                            while let Some(frame) = queue.pop_next() {
                                had_frames = true;
                                if let Err(err) = ws.feed(Message::binary(frame)).await {
                                    feed_err = Some(err);
                                    break;
                                }
                            }
                            if let Some(err) = feed_err {
                                Ok(Err(err))
                            } else if had_frames {
                                tokio::time::timeout(opts.write_timeout, ws.flush()).await
                            } else {
                                Ok(Ok(()))
                            }
                        } else {
                            let payload = read_buf.split().freeze();
                            match ws.feed(Message::binary(payload)).await {
                                Ok(()) => tokio::time::timeout(opts.write_timeout, ws.flush()).await,
                                Err(err) => Ok(Err(err)),
                            }
                        };

                        match flush_res {
                            Ok(Ok(())) => {},
                            Ok(Err(err)) => break Err(err.into()),
                            Err(_) => {
                                break Err(anyhow::anyhow!(
                                    "Timed out flushing WebSocket binary frame to client."
                                ));
                            },
                        }
                    },
                    Err(err) => {
                        flush_close(
                            &mut ws,
                            CloseCode::INTERNAL_SERVER_ERROR,
                            "Backend I/O error",
                        )
                        .await;
                        break Err(err.into());
                    },
                }
            },
            permit = unix_tx.reserve(), if has_pending_unix => {
                match permit {
                    Ok(permit) => {
                        if let Some(chunk) = pending_ws_bytes.take() {
                            permit.send(chunk);
                        }
                    },
                    Err(_) => {
                        flush_close(
                            &mut ws,
                            CloseCode::INTERNAL_SERVER_ERROR,
                            "Backend write failed",
                        )
                        .await;
                        break Err(anyhow::anyhow!("Unix backend writer closed unexpectedly."));
                    },
                }
            },
            ws_item = ws.next(), if !has_pending_unix => {
                match ws_item {
                    Some(Ok(msg)) => {
                        last_rx = BootTime::now();
                        awaiting_pong_since = None;
                        if msg.is_binary() {
                            let bytes: Bytes = msg.into_payload().into();
                            if !bytes.is_empty() {
                                match unix_tx.try_send(bytes) {
                                    Ok(()) => {},
                                    Err(mpsc::error::TrySendError::Full(b)) => {
                                        pending_ws_bytes = Some(b);
                                    },
                                    Err(mpsc::error::TrySendError::Closed(_)) => {
                                        flush_close(
                                            &mut ws,
                                            CloseCode::INTERNAL_SERVER_ERROR,
                                            "Backend write failed",
                                        )
                                        .await;
                                        break Err(anyhow::anyhow!(
                                            "Unix backend writer closed unexpectedly."
                                        ));
                                    },
                                }
                            }
                        } else if msg.is_ping() {
                            // `tokio-websockets` automatically queues the Pong reply;
                            // flushing transmits it promptly with a bounded timeout.
                            match tokio::time::timeout(opts.write_timeout, ws.flush()).await {
                                Ok(Ok(())) => {},
                                Ok(Err(err)) => break Err(err.into()),
                                Err(_) => {
                                    break Err(anyhow::anyhow!(
                                        "Timed out flushing WebSocket Pong reply."
                                    ));
                                },
                            }
                        } else if msg.is_pong() {
                            continue;
                        } else if msg.is_close() {
                            let _ = tokio::time::timeout(CLOSE_FLUSH_TIMEOUT, ws.flush()).await;
                            break Ok(());
                        } else if msg.is_text() {
                            flush_close(
                                &mut ws,
                                CloseCode::UNSUPPORTED_DATA,
                                "Binary WebSocket frames required",
                            )
                            .await;
                            break Err(anyhow::anyhow!(
                                "Rejected unexpected text WebSocket frame."
                            ));
                        }
                    },
                    Some(Err(err)) => {
                        // Flush any Close frame (e.g., 1009 MESSAGE_TOO_BIG or
                        // 1002 PROTOCOL_ERROR) queued internally by `tokio-websockets`.
                        let _ = tokio::time::timeout(CLOSE_FLUSH_TIMEOUT, ws.flush()).await;
                        break Err(err.into());
                    },
                    None => {
                        break Ok(());
                    },
                }
            },
        }
    };

    drop(unix_tx);
    let writer_res = writer_handle
        .await
        .unwrap_or_else(|err| Err(anyhow::anyhow!("Unix backend writer task panicked: {err}.")));

    result.and(writer_res)
}

#[cfg(test)]
#[path = "ws_bridge_tests.rs"]
mod tests;

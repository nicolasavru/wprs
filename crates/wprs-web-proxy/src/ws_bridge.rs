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
//! Unix stream bridging.

use anyhow::Result;
use anyhow::bail;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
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
use tokio_websockets::CloseCode;
use tokio_websockets::Limits;
use tokio_websockets::Message;
use tokio_websockets::ServerBuilder;
use tokio_websockets::WebSocketStream;

/// RFC 6455 Section 1.3 handshake GUID.
const WEBSOCKET_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Maximum permitted incoming WebSocket message size (32 MiB).
pub const MAX_WS_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;

/// Chunk size used when pumping raw Unix socket bytes into WebSocket binary
/// frames (64 KiB).
const UNIX_READ_CHUNK_BYTES: usize = 64 * 1024;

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
/// with [`MAX_WS_PAYLOAD_BYTES`] enforced.
pub fn server_stream<S: AsyncRead + AsyncWrite + Unpin>(stream: S) -> WebSocketStream<S> {
    ServerBuilder::new()
        .limits(Limits::default().max_payload_len(Some(MAX_WS_PAYLOAD_BYTES)))
        .serve(stream)
}

/// Bridges binary WebSocket frames bidirectionally with a raw Unix byte stream.
///
/// Closes both sides cleanly on EOF, close frame, or I/O error, flushes
/// auto-queued Pong replies on incoming Ping frames, and rejects text frames
/// with `CloseCode::UNSUPPORTED_DATA`.
pub async fn bridge_ws_and_unix<S: AsyncRead + AsyncWrite + Unpin>(
    mut ws: WebSocketStream<S>,
    unix: UnixStream,
) -> Result<()> {
    let (mut unix_read, mut unix_write) = unix.into_split();
    let mut read_buf = vec![0u8; UNIX_READ_CHUNK_BYTES];

    loop {
        tokio::select! {
            unix_res = unix_read.read(&mut read_buf) => {
                match unix_res {
                    Ok(0) => {
                        let _ = ws
                            .send(Message::close(Some(CloseCode::NORMAL_CLOSURE), ""))
                            .await;
                        let _ = ws.flush().await;
                        let _ = unix_write.shutdown().await;
                        return Ok(());
                    },
                    Ok(n) => {
                        let payload = Bytes::copy_from_slice(&read_buf[..n]);
                        ws.send(Message::binary(payload)).await?;
                    },
                    Err(err) => {
                        let _ = ws
                            .send(Message::close(Some(CloseCode::INTERNAL_SERVER_ERROR), "Backend I/O error"))
                            .await;
                        let _ = ws.flush().await;
                        let _ = unix_write.shutdown().await;
                        return Err(err.into());
                    },
                }
            },
            ws_item = ws.next() => {
                match ws_item {
                    Some(Ok(msg)) => {
                        if msg.is_binary() {
                            let bytes = msg.into_payload();
                            if !bytes.is_empty() {
                                unix_write.write_all(&bytes).await?;
                            }
                        } else if msg.is_ping() {
                            // `tokio-websockets` automatically queues the Pong reply;
                            // flushing transmits it promptly even while Unix side is idle.
                            ws.flush().await?;
                        } else if msg.is_pong() {
                            continue;
                        } else if msg.is_close() {
                            let _ = ws.flush().await;
                            let _ = unix_write.shutdown().await;
                            return Ok(());
                        } else if msg.is_text() {
                            let _ = ws
                                .send(Message::close(
                                    Some(CloseCode::UNSUPPORTED_DATA),
                                    "Binary WebSocket frames required",
                                ))
                                .await;
                            let _ = ws.flush().await;
                            let _ = unix_write.shutdown().await;
                            bail!("Rejected unexpected text WebSocket frame.");
                        }
                    },
                    Some(Err(err)) => {
                        let _ = unix_write.shutdown().await;
                        return Err(err.into());
                    },
                    None => {
                        let _ = unix_write.shutdown().await;
                        return Ok(());
                    },
                }
            },
        }
    }
}

#[cfg(test)]
#[path = "ws_bridge_tests.rs"]
mod tests;

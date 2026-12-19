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

use http::HeaderMap;
use http::HeaderValue;
use http::Method;
use http::header;

use super::*;

fn make_audio_frame(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(AUDIOFWD_FRAME_HEADER_LEN + payload.len());
    out.push(kind);
    out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn rfc6455_accept_vector_and_upgrade_validation() {
    // RFC 6455 Section 1.3 official test vector.
    assert_eq!(
        compute_websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="),
        "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    );

    let mut headers = HeaderMap::new();
    headers.insert(header::UPGRADE, HeaderValue::from_static("WebSocket"));
    headers.insert(
        header::CONNECTION,
        HeaderValue::from_static("keep-alive, Upgrade"),
    );
    headers.insert(
        header::SEC_WEBSOCKET_VERSION,
        HeaderValue::from_static("13"),
    );
    headers.insert(
        header::SEC_WEBSOCKET_KEY,
        HeaderValue::from_static("dGhlIHNhbXBsZSBub25jZQ=="),
    );
    assert_eq!(
        validate_ws_upgrade(&Method::GET, &headers).unwrap(),
        "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    );

    // Reject non-GET method, wrong version, and invalid key length.
    assert!(validate_ws_upgrade(&Method::POST, &headers).is_err());

    let mut bad_ver = headers.clone();
    bad_ver.insert(header::SEC_WEBSOCKET_VERSION, HeaderValue::from_static("8"));
    assert!(validate_ws_upgrade(&Method::GET, &bad_ver).is_err());

    let mut bad_key = headers.clone();
    bad_key.insert(header::SEC_WEBSOCKET_KEY, HeaderValue::from_static("AAAA"));
    assert!(validate_ws_upgrade(&Method::GET, &bad_key).is_err());
}

#[test]
fn audio_shed_queue_drops_oldest_audio_packets_and_preserves_control_frames() {
    let mut queue = AudioShedQueue::new();
    let mut stream = Vec::new();
    stream.extend_from_slice(AUDIOFWD_MAGIC);
    // ServerHello control frame (0x02).
    stream.extend_from_slice(&make_audio_frame(0x02, b"hello"));
    // Push 10 audio packets (seqs 0..10), interleaved with a Silence control frame (0x04).
    for seq in 0u8..5 {
        stream.extend_from_slice(&make_audio_frame(AUDIOFWD_KIND_AUDIO_PACKET, &[seq]));
    }
    stream.extend_from_slice(&make_audio_frame(0x04, b"silence"));
    for seq in 5u8..10 {
        stream.extend_from_slice(&make_audio_frame(AUDIOFWD_KIND_AUDIO_PACKET, &[seq]));
    }

    // Feed in fragmented chunks to verify incremental framing.
    for chunk in stream.chunks(7) {
        queue.push_bytes(chunk);
    }

    assert_eq!(queue.shed_packets(), 4);
    let mut drained = Vec::new();
    while let Some(frame) = queue.pop_next() {
        drained.push(frame);
    }

    // Expected order: magic, ServerHello, audio(4), Silence, audio(5..10).
    assert_eq!(drained[0].as_ref(), AUDIOFWD_MAGIC);
    assert_eq!(
        drained[1].as_ref(),
        make_audio_frame(0x02, b"hello").as_slice()
    );
    assert_eq!(
        drained[2].as_ref(),
        make_audio_frame(AUDIOFWD_KIND_AUDIO_PACKET, &[4]).as_slice()
    );
    assert_eq!(
        drained[3].as_ref(),
        make_audio_frame(0x04, b"silence").as_slice()
    );
    for (idx, seq) in (5u8..10).enumerate() {
        assert_eq!(
            drained[4 + idx].as_ref(),
            make_audio_frame(AUDIOFWD_KIND_AUDIO_PACKET, &[seq]).as_slice()
        );
    }
    assert_eq!(drained.len(), 9);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn bridge_pumps_binary_frames_ping_pong_and_clean_close() {
    let (ws_client_io, ws_server_io) = tokio::io::duplex(64 * 1024);
    let (unix_backend, unix_bridge_side) = UnixStream::pair().unwrap();

    let server_ws = server_stream(ws_server_io);
    let mut client_ws = tokio_websockets::ClientBuilder::new().take_over(ws_client_io);

    let bridge_task = tokio::spawn(bridge_ws_and_unix(server_ws, unix_bridge_side));

    let (mut backend_read, mut backend_write) = unix_backend.into_split();

    // Client -> Unix stream binary message.
    client_ws
        .send(Message::binary(Bytes::from_static(b"hello-wprsd")))
        .await
        .unwrap();
    let mut got = [0u8; 11];
    backend_read.read_exact(&mut got).await.unwrap();
    assert_eq!(&got, b"hello-wprsd");

    // Ping -> Pong reply.
    client_ws
        .send(Message::ping(Bytes::from_static(b"ping1")))
        .await
        .unwrap();
    let pong = client_ws.next().await.unwrap().unwrap();
    assert!(pong.is_pong());
    assert_eq!(pong.as_payload().as_ref(), b"ping1");

    // Unix stream -> Client binary message.
    backend_write.write_all(b"frame-bytes").await.unwrap();
    let msg = client_ws.next().await.unwrap().unwrap();
    assert!(msg.is_binary());
    assert_eq!(msg.as_payload().as_ref(), b"frame-bytes");

    // Closing backend sends WS close frame and ends bridge cleanly.
    drop(backend_write);
    drop(backend_read);
    let close = client_ws.next().await.unwrap().unwrap();
    assert!(close.is_close());
    bridge_task.await.unwrap().unwrap();
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn bridge_flushes_message_too_big_close_frame_on_oversized_audio_payload() {
    let (ws_client_io, ws_server_io) = tokio::io::duplex(256 * 1024);
    let (_unix_backend, unix_bridge_side) = UnixStream::pair().unwrap();

    let server_ws = server_stream_with_limit(ws_server_io, MAX_WS_AUDIO_PAYLOAD_BYTES);
    let mut client_ws = tokio_websockets::ClientBuilder::new().take_over(ws_client_io);

    let bridge_task = tokio::spawn(bridge_ws_and_unix(server_ws, unix_bridge_side));

    // Send 64 KiB + 1 byte, exceeding MAX_WS_AUDIO_PAYLOAD_BYTES.
    let oversized = vec![0xABu8; MAX_WS_AUDIO_PAYLOAD_BYTES + 1];
    client_ws
        .send(Message::binary(Bytes::from(oversized)))
        .await
        .unwrap();

    let frame = tokio::time::timeout(Duration::from_secs(3), client_ws.next())
        .await
        .expect("timed out waiting for flushed Close frame")
        .expect("stream ended before Close frame")
        .expect("expected valid Close frame");
    assert!(frame.is_close());
    assert_eq!(
        frame.as_close().map(|(c, _)| c),
        Some(CloseCode::MESSAGE_TOO_BIG)
    );
    assert!(bridge_task.await.unwrap().is_err());
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn bridge_terminates_immediately_on_session_cancel_signal() {
    let (ws_client_io, ws_server_io) = tokio::io::duplex(64 * 1024);
    let (_unix_backend, unix_bridge_side) = UnixStream::pair().unwrap();
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let server_ws = server_stream(ws_server_io);
    let mut client_ws = tokio_websockets::ClientBuilder::new().take_over(ws_client_io);
    let opts = WsBridgeOptions {
        cancel: Some(cancel_rx),
        ..WsBridgeOptions::default()
    };

    let bridge_task = tokio::spawn(bridge_ws_and_unix_with_options(
        server_ws,
        unix_bridge_side,
        opts,
    ));

    cancel_tx.send(true).unwrap();

    let close = tokio::time::timeout(Duration::from_secs(3), client_ws.next())
        .await
        .expect("timed out waiting for cancel Close frame")
        .unwrap()
        .unwrap();
    assert!(close.is_close());
    assert_eq!(
        close.as_close().map(|(c, _)| c),
        Some(CloseCode::POLICY_VIOLATION)
    );
    bridge_task.await.unwrap().unwrap();
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn bridge_handles_simultaneous_bidirectional_saturation_without_deadlock() {
    let (ws_client_io, ws_server_io) = tokio::io::duplex(64 * 1024);
    let (unix_backend, unix_bridge_side) = UnixStream::pair().unwrap();

    let server_ws = server_stream(ws_server_io);
    let client_ws = tokio_websockets::ClientBuilder::new().take_over(ws_client_io);

    let bridge_task = tokio::spawn(bridge_ws_and_unix(server_ws, unix_bridge_side));

    // Transfer 1 MiB in BOTH directions simultaneously (well above the ~212 KiB
    // Unix socket kernel buffer and 64 KiB duplex buffer).
    const TOTAL: usize = 1024 * 1024;
    let client_payload = vec![0x5Au8; TOTAL];
    let backend_payload = vec![0xA5u8; TOTAL];

    let (mut backend_read, mut backend_write) = unix_backend.into_split();
    let mut client_ws = client_ws;

    let client_duplex = tokio::spawn(async move {
        use std::pin::Pin;
        use std::task::Poll;

        use futures_util::Sink;
        use futures_util::Stream;

        let mut sent = 0usize;
        let mut received = 0usize;
        let mut flushed = false;

        futures_util::future::poll_fn(|cx| {
            let mut progressed = true;
            while progressed {
                progressed = false;

                while sent < TOTAL {
                    let ws = Pin::new(&mut client_ws);
                    match ws.poll_ready(cx) {
                        Poll::Ready(Ok(())) => {
                            let end = (sent + 64 * 1024).min(TOTAL);
                            let chunk = Bytes::copy_from_slice(&client_payload[sent..end]);
                            Pin::new(&mut client_ws)
                                .start_send(Message::binary(chunk))
                                .unwrap();
                            sent = end;
                            progressed = true;
                        },
                        Poll::Ready(Err(err)) => panic!("client ws poll_ready error: {err}"),
                        Poll::Pending => break,
                    }
                }

                if sent == TOTAL && !flushed {
                    match Pin::new(&mut client_ws).poll_flush(cx) {
                        Poll::Ready(Ok(())) => {
                            flushed = true;
                            progressed = true;
                        },
                        Poll::Ready(Err(err)) => panic!("client ws flush error: {err}"),
                        Poll::Pending => {},
                    }
                }

                while received < TOTAL {
                    match Pin::new(&mut client_ws).poll_next(cx) {
                        Poll::Ready(Some(Ok(msg))) => {
                            if msg.is_binary() {
                                let bytes = msg.as_payload();
                                assert!(bytes.iter().all(|&b| b == 0xA5));
                                received += bytes.len();
                            }
                            progressed = true;
                        },
                        Poll::Ready(Some(Err(err))) => panic!("client ws read error: {err}"),
                        Poll::Ready(None) => panic!("client ws ended early at {received}/{TOTAL}"),
                        Poll::Pending => break,
                    }
                }
            }

            if sent == TOTAL && flushed && received == TOTAL {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
        client_ws
    });

    let b2c_send = tokio::spawn(async move {
        backend_write.write_all(&backend_payload).await.unwrap();
        backend_write
    });
    let c2b_recv = tokio::spawn(async move {
        let mut received = 0usize;
        let mut buf = vec![0u8; 32 * 1024];
        while received < TOTAL {
            let n = backend_read.read(&mut buf).await.unwrap();
            assert!(n > 0);
            assert!(buf[..n].iter().all(|&b| b == 0x5A));
            received += n;
        }
        backend_read
    });

    let res = tokio::time::timeout(Duration::from_secs(10), async {
        let mut client_ws = client_duplex.await.unwrap();
        let backend_write = b2c_send.await.unwrap();
        let backend_read = c2b_recv.await.unwrap();
        drop(backend_write);
        drop(backend_read);
        let close = client_ws.next().await.unwrap().unwrap();
        assert!(close.is_close());
    })
    .await;
    assert!(
        res.is_ok(),
        "bidirectional saturation deadlocked or timed out"
    );
    bridge_task.await.unwrap().unwrap();
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn bridge_tears_down_stalled_client_on_pong_timeout() {
    let (_ws_client_io, ws_server_io) = tokio::io::duplex(64 * 1024);
    let (_unix_backend, unix_bridge_side) = UnixStream::pair().unwrap();

    let server_ws = server_stream(ws_server_io);
    let opts = WsBridgeOptions {
        write_timeout: Duration::from_secs(2),
        ping_interval: Duration::from_millis(40),
        pong_timeout: Duration::from_millis(80),
        cancel: None,
        audio_shed: false,
    };

    let res = tokio::time::timeout(
        Duration::from_secs(3),
        bridge_ws_and_unix_with_options(server_ws, unix_bridge_side, opts),
    )
    .await
    .expect("bridge did not tear down silent client within timeout");
    assert!(res.is_err());
}

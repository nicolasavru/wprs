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

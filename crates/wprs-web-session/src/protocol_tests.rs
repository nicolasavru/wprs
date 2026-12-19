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

use std::os::fd::AsFd;

use super::*;
use crate::fd_passing::create_seqpacket_pair;
use crate::fd_passing::create_stream_pair;

#[test]
fn protocol_request_and_response_roundtrip_and_bounds() {
    let open = ControlRequest::OpenSession {
        username: "alice".to_string(),
        password: "secret-value".to_string(),
        client_ip: "127.0.0.1".to_string(),
    };
    // Debug must never leak password bytes.
    let dbg = format!("{open:?}");
    assert!(!dbg.contains("secret-value"));
    assert!(dbg.contains("redacted"));

    let encoded = encode_request(&open).unwrap();
    let decoded = decode_request(encoded.as_bytes()).unwrap();
    assert_eq!(decoded, open);

    for resp in [
        ControlResponse::SessionOpened {
            session_id: "sess-1".to_string(),
            username: "alice".to_string(),
            uid: 1000,
            ttl_secs: 3_600,
        },
        ControlResponse::Ok {},
        ControlResponse::Pong {},
        ControlResponse::AuthFailed {
            reason: "bad password".to_string(),
        },
        ControlResponse::RateLimited {
            retry_after_secs: 42,
        },
        ControlResponse::Error {
            message: "capacity".to_string(),
        },
    ] {
        let bytes = encode_response(&resp).unwrap();
        assert_eq!(decode_response(&bytes).unwrap(), resp);
    }

    // Unknown fields and oversized payloads are rejected.
    assert!(decode_request(br#"{"type":"ping","extra":1}"#).is_err());
    assert!(decode_response(br#"{"type":"pong","extra":1}"#).is_err());
    assert!(decode_request(&[]).is_err());
    assert!(decode_request(&vec![b' '; MAX_CONTROL_MSG_BYTES + 1]).is_err());
    assert!(decode_response(&vec![b' '; MAX_CONTROL_MSG_BYTES + 1]).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn protocol_socket_roundtrip_enforces_fd_attachment_rules() {
    let (client, server) = create_stream_pair().unwrap();
    send_request(client.as_fd(), &ControlRequest::Ping {}).unwrap();
    assert_eq!(
        recv_request(server.as_fd()).unwrap(),
        Some(ControlRequest::Ping {})
    );
    send_response(server.as_fd(), &ControlResponse::Pong {}, None).unwrap();
    let (resp, fd) = recv_response(client.as_fd()).unwrap();
    assert_eq!(resp, ControlResponse::Pong {});
    assert!(fd.is_none());

    // SessionOpened requires an attached fd; mismatched send fails loudly.
    let opened = ControlResponse::SessionOpened {
        session_id: "abc".to_string(),
        username: "alice".to_string(),
        uid: 1000,
        ttl_secs: 86_400,
    };
    assert!(send_response(server.as_fd(), &opened, None).is_err());

    let (front, _worker) = create_seqpacket_pair().unwrap();
    send_response(server.as_fd(), &opened, Some(front.as_fd())).unwrap();
    drop(front);
    let (resp, fd) = recv_response(client.as_fd()).unwrap();
    assert_eq!(resp, opened);
    assert!(fd.is_some());
}

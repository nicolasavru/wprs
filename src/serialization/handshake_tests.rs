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

use std::io::Cursor;

use super::*;

#[test]
fn test_client_and_server_handshake_roundtrip_and_trailing_bytes() {
    for force in [false, true] {
        let client_hs = ClientHandshake::new(force, "deadbeef01234567");
        let mut wire = Vec::new();
        client_hs.write_to(&mut wire).unwrap();
        // Append trailing post-handshake payload to ensure exact unbuffered read.
        wire.extend_from_slice(&[0xAA, 0xBB, 0xCC]);

        let mut cursor = Cursor::new(&wire);
        let decoded = ClientHandshake::read_from(&mut cursor).unwrap();
        assert_eq!(decoded, client_hs);
        assert_eq!(&wire[cursor.position() as usize..], &[0xAA, 0xBB, 0xCC]);
    }

    for status in [
        HandshakeStatus::Accepted,
        HandshakeStatus::AlreadyConnected,
        HandshakeStatus::VersionMismatch,
    ] {
        let server_hs = ServerHandshake {
            status,
            server_version: "cafebabe89abcdef".to_string(),
        };
        let mut wire = Vec::new();
        server_hs.write_to(&mut wire).unwrap();
        wire.push(0x42);

        let mut cursor = Cursor::new(&wire);
        let decoded = ServerHandshake::read_from(&mut cursor).unwrap();
        assert_eq!(decoded, server_hs);
        assert_eq!(&wire[cursor.position() as usize..], &[0x42]);
    }
}

#[test]
fn test_handshake_validation_rejects_malformed_inputs() {
    // Write bounds: empty or oversized version fails loudly.
    let mut wire = Vec::new();
    assert!(ClientHandshake::new(true, "").write_to(&mut wire).is_err());
    assert!(
        ClientHandshake::new(true, "a".repeat(MAX_HANDSHAKE_VERSION_BYTES + 1))
            .write_to(&mut wire)
            .is_err()
    );
    assert!(ServerHandshake::accepted("").write_to(&mut wire).is_err());

    // Valid max-length version succeeds.
    let max_ver = "f".repeat(MAX_HANDSHAKE_VERSION_BYTES);
    let mut max_wire = Vec::new();
    ClientHandshake::new(true, max_ver.clone())
        .write_to(&mut max_wire)
        .unwrap();
    assert_eq!(
        ClientHandshake::read_from(&mut max_wire.as_slice()).unwrap(),
        ClientHandshake::new(true, max_ver)
    );

    // Invalid magic (HTTP probe, old u32 length prefix, short EOF).
    for bad in [
        b"".as_slice(),
        b"WPR".as_slice(),
        b"GET / HTTP/1.1\r\n".as_slice(),
        &[0x00, 0x00, 0x00, 0x40, 0x61, 0x62, 0x63, 0x64],
    ] {
        assert!(ClientHandshake::read_from(&mut Cursor::new(bad)).is_err());
        assert!(ServerHandshake::read_from(&mut Cursor::new(bad)).is_err());
    }

    // Unsupported protocol version.
    let mut bad_proto = Vec::new();
    ClientHandshake::new(true, "v1")
        .write_to(&mut bad_proto)
        .unwrap();
    bad_proto[4] = HANDSHAKE_PROTOCOL_VERSION + 1;
    assert!(ClientHandshake::read_from(&mut bad_proto.as_slice()).is_err());

    // Unknown client flags bits.
    let mut bad_flags = Vec::new();
    ClientHandshake::new(true, "v1")
        .write_to(&mut bad_flags)
        .unwrap();
    bad_flags[5] = 0x02;
    assert!(ClientHandshake::read_from(&mut bad_flags.as_slice()).is_err());

    // Zero or oversized version length on wire.
    let zero_len = [b'W', b'P', b'R', b'S', HANDSHAKE_PROTOCOL_VERSION, 0, 0, 0];
    assert!(ClientHandshake::read_from(&mut zero_len.as_slice()).is_err());
    let over_len = [
        b'W',
        b'P',
        b'R',
        b'S',
        HANDSHAKE_PROTOCOL_VERSION,
        0,
        ((MAX_HANDSHAKE_VERSION_BYTES + 1) >> 8) as u8,
        ((MAX_HANDSHAKE_VERSION_BYTES + 1) & 0xFF) as u8,
    ];
    assert!(ClientHandshake::read_from(&mut over_len.as_slice()).is_err());

    // Truncated version bytes.
    let mut trunc = Vec::new();
    ClientHandshake::new(false, "abcdef")
        .write_to(&mut trunc)
        .unwrap();
    trunc.pop();
    assert!(ClientHandshake::read_from(&mut trunc.as_slice()).is_err());

    // Non-UTF-8 version bytes.
    let bad_utf8 = [
        b'W',
        b'P',
        b'R',
        b'S',
        HANDSHAKE_PROTOCOL_VERSION,
        0,
        0,
        2,
        0xFF,
        0xFE,
    ];
    assert!(ClientHandshake::read_from(&mut bad_utf8.as_slice()).is_err());

    // Unknown server status tag.
    let bad_status = [
        b'W',
        b'P',
        b'R',
        b'S',
        HANDSHAKE_PROTOCOL_VERSION,
        99,
        0,
        2,
        b'v',
        b'1',
    ];
    assert!(ServerHandshake::read_from(&mut bad_status.as_slice()).is_err());
}

#[test]
fn test_decide_handshake_exhaustive_truth_table() {
    for same_version in [false, true] {
        for client_force in [false, true] {
            for server_allow in [false, true] {
                for has_active_peer in [false, true] {
                    let client_ver = if same_version { "hash-a" } else { "hash-b" };
                    let got = decide_handshake(
                        client_ver,
                        "hash-a",
                        client_force,
                        server_allow,
                        has_active_peer,
                    );
                    let expected = if !same_version {
                        HandshakeDecision::RejectVersionMismatch
                    } else if !has_active_peer {
                        HandshakeDecision::Accept
                    } else if client_force && server_allow {
                        HandshakeDecision::DisplaceAndAccept
                    } else {
                        HandshakeDecision::RejectAlreadyConnected
                    };
                    assert_eq!(
                        got, expected,
                        "same_version={same_version} client_force={client_force} \
                         server_allow={server_allow} has_active_peer={has_active_peer}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_disconnect_reason_should_reconnect_and_display() {
    let non_reconnectable = [
        DisconnectReason::LocalClose,
        DisconnectReason::Displaced,
        DisconnectReason::AlreadyConnected,
        DisconnectReason::VersionMismatch {
            client_version: "aaa".to_string(),
            server_version: "bbb".to_string(),
        },
    ];
    for reason in &non_reconnectable {
        assert!(!reason.should_reconnect(), "must not reconnect: {reason:?}");
        assert!(!reason.to_string().is_empty());
    }

    let reconnectable = [
        DisconnectReason::StallTimeout,
        DisconnectReason::PeerClosed,
        DisconnectReason::TransportError("broken pipe".to_string()),
    ];
    for reason in &reconnectable {
        assert!(reason.should_reconnect(), "should reconnect: {reason:?}");
        assert!(!reason.to_string().is_empty());
    }

    assert!(ServerOptions::default().allow_force_disconnect);
    assert!(ClientConnectOptions::default().force);
}

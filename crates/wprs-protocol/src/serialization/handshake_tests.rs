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
use crate::serialization::framing::MAX_TILE_CACHE_L2_BYTES;

#[test]
fn test_tile_cache_resume_token_32_byte_wire_roundtrip() {
    assert_eq!(TILE_CACHE_RESUME_TOKEN_LEN, 32);
    assert!(TileCacheResumeToken::NONE.is_none());
    assert_eq!(TileCacheResumeToken::NONE.to_bytes(), [0u8; 32]);
    assert_eq!(
        TileCacheResumeToken::from_bytes([0u8; 32]),
        TileCacheResumeToken::NONE,
    );

    let session_id = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32,
        0x10,
    ];
    let token = TileCacheResumeToken {
        session_id,
        last_applied_seq: 0x0102_0304_0506_0708,
        state_digest: 0x090A_0B0C_0D0E_0F10,
    };
    assert!(!token.is_none());
    let wire = token.to_bytes();
    assert_eq!(&wire[0..16], &session_id);
    assert_eq!(&wire[16..24], &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(&wire[24..32], &[9, 10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(TileCacheResumeToken::from_bytes(wire), token);
}

#[test]
fn test_client_and_server_handshake_roundtrip_and_trailing_bytes() {
    let resume = TileCacheResumeToken {
        session_id: [0xA5; 16],
        last_applied_seq: 42,
        state_digest: 0xDEAD_BEEF_CAFE_BABE,
    };
    for force in [false, true] {
        for local_shm in [false, true] {
            for (token, cfg) in [
                (TileCacheResumeToken::NONE, TileCacheConfig::DISABLED),
                (resume, TileCacheConfig::DEFAULT),
                (resume, TileCacheConfig::from_l2_bytes(64 * 1024 * 1024)),
            ] {
                for codecs in [
                    Vec::new(),
                    vec![VideoCodec::Av1],
                    vec![VideoCodec::H264],
                    vec![VideoCodec::H265],
                    vec![VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264],
                ] {
                    let client_hs = ClientHandshake::new(
                        force,
                        local_shm,
                        "deadbeef01234567",
                        token,
                        cfg,
                        codecs.clone(),
                    );
                    let mut wire = Vec::new();
                    client_hs.write_to(&mut wire).unwrap();
                    assert_eq!(
                        wire.len(),
                        HANDSHAKE_HEADER_LEN
                            + "deadbeef01234567".len()
                            + CLIENT_HANDSHAKE_FIXED_TRAILER_LEN
                            + codecs.len(),
                    );
                    // Append trailing post-handshake payload to ensure exact unbuffered read.
                    wire.extend_from_slice(&[0xAA, 0xBB, 0xCC]);

                    let mut cursor = Cursor::new(&wire);
                    let decoded = ClientHandshake::read_from(&mut cursor).unwrap();
                    assert_eq!(decoded, client_hs);
                    assert_eq!(&wire[cursor.position() as usize..], &[0xAA, 0xBB, 0xCC]);
                }
            }
        }
    }

    for (status, local_shm_probe) in [
        (HandshakeStatus::Accepted, false),
        (HandshakeStatus::Accepted, true),
        (HandshakeStatus::AlreadyConnected, false),
        (HandshakeStatus::VersionMismatch, false),
    ] {
        let server_hs = ServerHandshake {
            status,
            server_version: "cafebabe89abcdef".to_string(),
            local_shm_probe,
        };
        let mut wire = Vec::new();
        server_hs.write_to(&mut wire).unwrap();
        assert_eq!(
            wire.len(),
            HANDSHAKE_HEADER_LEN + "cafebabe89abcdef".len() + SERVER_HANDSHAKE_TRAILER_LEN,
        );
        wire.push(0x42);

        let mut cursor = Cursor::new(&wire);
        let decoded = ServerHandshake::read_from(&mut cursor).unwrap();
        assert_eq!(decoded, server_hs);
        assert_eq!(&wire[cursor.position() as usize..], &[0x42]);
    }
}

#[test]
fn test_handshake_validation_rejects_malformed_inputs() {
    let no_resume = TileCacheResumeToken::NONE;
    let disabled = TileCacheConfig::DISABLED;

    // Write bounds: empty/oversized version or malformed TileCacheConfig fails loudly.
    let mut wire = Vec::new();
    assert!(
        ClientHandshake::new(true, false, "", no_resume, disabled, Vec::new())
            .write_to(&mut wire)
            .is_err()
    );
    assert!(
        ClientHandshake::new(
            true,
            false,
            "a".repeat(MAX_HANDSHAKE_VERSION_BYTES + 1),
            no_resume,
            disabled,
            Vec::new(),
        )
        .write_to(&mut wire)
        .is_err()
    );
    assert!(
        ClientHandshake::new(
            true,
            false,
            "v2",
            no_resume,
            TileCacheConfig {
                l2_budget_bytes: MAX_TILE_CACHE_L2_BYTES as u32 + 1,
                max_slots: 64,
            },
            Vec::new(),
        )
        .write_to(&mut wire)
        .is_err()
    );
    assert!(
        ClientHandshake::new(
            true,
            false,
            "v2",
            no_resume,
            disabled,
            vec![VideoCodec::Av1, VideoCodec::Av1],
        )
        .write_to(&mut wire)
        .is_err()
    );
    assert!(ServerHandshake::accepted("").write_to(&mut wire).is_err());

    // Valid max-length version succeeds.
    let max_ver = "f".repeat(MAX_HANDSHAKE_VERSION_BYTES);
    let mut max_wire = Vec::new();
    let max_hs = ClientHandshake::new(
        true,
        true,
        max_ver,
        no_resume,
        TileCacheConfig::DEFAULT,
        vec![VideoCodec::Av1],
    );
    max_hs.write_to(&mut max_wire).unwrap();
    assert_eq!(
        ClientHandshake::read_from(&mut max_wire.as_slice()).unwrap(),
        max_hs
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

    // Unsupported protocol version (both older v1 and future v3).
    for bad_ver in [1u8, HANDSHAKE_PROTOCOL_VERSION + 1] {
        let mut bad_proto = Vec::new();
        ClientHandshake::new(true, false, "v2", no_resume, disabled, Vec::new())
            .write_to(&mut bad_proto)
            .unwrap();
        bad_proto[4] = bad_ver;
        assert!(ClientHandshake::read_from(&mut bad_proto.as_slice()).is_err());
    }

    // Unknown client flags bits.
    let mut bad_flags = Vec::new();
    ClientHandshake::new(true, false, "v2", no_resume, disabled, Vec::new())
        .write_to(&mut bad_flags)
        .unwrap();
    bad_flags[5] = 0x04;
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

    // Truncated trailer or version bytes.
    let mut trunc = Vec::new();
    ClientHandshake::new(false, false, "abcdef", no_resume, disabled, Vec::new())
        .write_to(&mut trunc)
        .unwrap();
    trunc.pop();
    assert!(ClientHandshake::read_from(&mut trunc.as_slice()).is_err());
    assert!(
        ClientHandshake::read_from(&mut &trunc[..HANDSHAKE_HEADER_LEN + 6]).is_err(),
        "ClientHandshake missing resume/config/codec trailer must fail",
    );

    // Malformed TileCacheConfig inside trailer on wire (budget=0 with max_slots=1).
    let mut bad_cfg_wire = Vec::new();
    ClientHandshake::new(true, false, "v2", no_resume, disabled, Vec::new())
        .write_to(&mut bad_cfg_wire)
        .unwrap();
    let tail_start = bad_cfg_wire.len() - TILE_CACHE_CONFIG_WIRE_LEN - 1;
    bad_cfg_wire[tail_start..tail_start + 4].copy_from_slice(&0u32.to_be_bytes());
    bad_cfg_wire[tail_start + 4..tail_start + 8].copy_from_slice(&1u32.to_be_bytes());
    assert!(ClientHandshake::read_from(&mut bad_cfg_wire.as_slice()).is_err());

    // Oversized video codec count, unknown codec tag, and duplicate codec tag on wire.
    let mut bad_codec_count = Vec::new();
    ClientHandshake::new(true, false, "v2", no_resume, disabled, Vec::new())
        .write_to(&mut bad_codec_count)
        .unwrap();
    *bad_codec_count.last_mut().unwrap() = (MAX_HANDSHAKE_VIDEO_CODECS + 1) as u8;
    assert!(ClientHandshake::read_from(&mut bad_codec_count.as_slice()).is_err());

    for bad_tag in [0u8, 4, 255] {
        let mut unknown_codec = Vec::new();
        ClientHandshake::new(
            true,
            false,
            "v2",
            no_resume,
            disabled,
            vec![VideoCodec::Av1],
        )
        .write_to(&mut unknown_codec)
        .unwrap();
        *unknown_codec.last_mut().unwrap() = bad_tag;
        assert!(
            ClientHandshake::read_from(&mut unknown_codec.as_slice()).is_err(),
            "Unknown VideoCodec tag {bad_tag} must be rejected."
        );
    }

    for dup in [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265] {
        let mut dup_codec = Vec::new();
        ClientHandshake::new(true, false, "v2", no_resume, disabled, Vec::new())
            .write_to(&mut dup_codec)
            .unwrap();
        *dup_codec.last_mut().unwrap() = 2;
        dup_codec.push(dup.into());
        dup_codec.push(dup.into());
        assert!(
            ClientHandshake::read_from(&mut dup_codec.as_slice()).is_err(),
            "Duplicate VideoCodec {dup:?} must be rejected."
        );
    }

    // Non-UTF-8 version bytes.
    let mut bad_utf8 = vec![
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
    bad_utf8.extend_from_slice(&[0u8; CLIENT_HANDSHAKE_FIXED_TRAILER_LEN]);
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
        b'2',
        0,
    ];
    assert!(ServerHandshake::read_from(&mut bad_status.as_slice()).is_err());

    // Missing server_flags trailer, unknown server_flags bit, and probe flag on rejection.
    let mut srv_wire = Vec::new();
    ServerHandshake::accepted("v2")
        .write_to(&mut srv_wire)
        .unwrap();
    let mut srv_trunc = srv_wire.clone();
    srv_trunc.pop();
    assert!(ServerHandshake::read_from(&mut srv_trunc.as_slice()).is_err());
    let mut srv_bad_flag = srv_wire;
    *srv_bad_flag.last_mut().unwrap() = 0x02;
    assert!(ServerHandshake::read_from(&mut srv_bad_flag.as_slice()).is_err());

    let mut srv_probe_on_reject = Vec::new();
    ServerHandshake::already_connected("v2")
        .write_to(&mut srv_probe_on_reject)
        .unwrap();
    *srv_probe_on_reject.last_mut().unwrap() = HANDSHAKE_SERVER_FLAG_LOCAL_SHM_PROBE;
    assert!(ServerHandshake::read_from(&mut srv_probe_on_reject.as_slice()).is_err());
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
fn test_decide_tile_cache_resume_exhaustive_invariants() {
    let sid_a = [0x11u8; 16];
    let sid_b = [0x22u8; 16];
    let cfg_default = TileCacheConfig::DEFAULT;
    let cfg_small = TileCacheConfig::from_l2_bytes(32 * 1024 * 1024);
    let digest_ok = 0x1234_5678_9ABC_DEF0u64;
    let token_ok = TileCacheResumeToken {
        session_id: sid_a,
        last_applied_seq: 7,
        state_digest: digest_ok,
    };

    // Exact match across all invariants (including matching state_digest) -> resume!
    assert!(decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_default,
        sid_a,
        Some(digest_ok),
        token_ok,
    ));

    // Unclamped configs that clamp to the exact same effective config match.
    let unclamped = TileCacheConfig {
        l2_budget_bytes: u32::MAX,
        max_slots: u32::MAX,
    };
    assert!(decide_tile_cache_resume(
        true,
        unclamped.clamped(),
        unclamped,
        sid_a,
        Some(digest_ok),
        token_ok,
    ));

    // Every single violated invariant must reject resume (`false`).
    assert!(!decide_tile_cache_resume(
        false,
        cfg_default,
        cfg_default,
        sid_a,
        Some(digest_ok),
        token_ok,
    ));
    assert!(!decide_tile_cache_resume(
        true,
        TileCacheConfig::DISABLED,
        TileCacheConfig::DISABLED,
        sid_a,
        Some(digest_ok),
        token_ok,
    ));
    assert!(!decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_small,
        sid_a,
        Some(digest_ok),
        token_ok,
    ));
    assert!(!decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_default,
        [0u8; 16],
        Some(digest_ok),
        TileCacheResumeToken {
            session_id: [0u8; 16],
            last_applied_seq: 7,
            state_digest: digest_ok,
        },
    ));
    assert!(!decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_default,
        sid_a,
        Some(digest_ok),
        TileCacheResumeToken {
            session_id: sid_b,
            last_applied_seq: 7,
            state_digest: digest_ok,
        },
    ));
    assert!(!decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_default,
        sid_a,
        Some(0),
        TileCacheResumeToken {
            session_id: sid_a,
            last_applied_seq: 0,
            state_digest: 0,
        },
    ));
    // Target sequence unreachable in WAL (`expected_digest == None`).
    assert!(!decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_default,
        sid_a,
        None,
        token_ok,
    ));
    // Digest mismatch at reachable sequence.
    assert!(!decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_default,
        sid_a,
        Some(digest_ok ^ 1),
        token_ok,
    ));
    // Empty NONE token.
    assert!(!decide_tile_cache_resume(
        true,
        cfg_default,
        cfg_default,
        sid_a,
        Some(digest_ok),
        TileCacheResumeToken::NONE,
    ));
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

    let default_server = ServerOptions::default();
    assert!(default_server.allow_force_disconnect);
    assert_eq!(default_server.allow_local_shm, cfg!(target_os = "linux"));
    let default_client = ClientConnectOptions::default();
    assert!(default_client.force);
    assert_eq!(default_client.tile_cache_l2, TileCacheConfig::DISABLED);
    assert_eq!(default_client.cache_resume, TileCacheResumeToken::NONE);
    assert!(default_client.supported_video_codecs.is_empty());
    assert_eq!(default_client.allow_local_shm, cfg!(target_os = "linux"));
    assert!(!default_client.video_only);
    let default_attach = ClientAttachInfo::default();
    assert_eq!(default_attach.cache_resume, TileCacheResumeToken::NONE);
    assert_eq!(default_attach.tile_cache_l2, TileCacheConfig::DISABLED);
    assert!(default_attach.supported_video_codecs.is_empty());
    assert!(default_attach.local_fd_channel.is_none());
    assert!(!default_attach.video_only);
}

#[test]
fn test_client_handshake_video_only_flag_roundtrip_and_validation() {
    let base = ClientHandshake::new(
        true,
        false,
        "v-video-only",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DEFAULT,
        vec![VideoCodec::Av1],
    );
    let video_only = base.clone().with_video_only(true);
    assert!(!base.video_only);
    assert!(video_only.video_only);

    let mut base_wire = Vec::new();
    base.write_to(&mut base_wire).unwrap();
    let mut vo_wire = Vec::new();
    video_only.write_to(&mut vo_wire).unwrap();

    // Flag bit in byte 5 adds zero extra wire bytes.
    assert_eq!(vo_wire.len(), base_wire.len());
    assert_eq!(base_wire[5] & HANDSHAKE_FLAG_VIDEO_ONLY, 0);
    assert_ne!(vo_wire[5] & HANDSHAKE_FLAG_VIDEO_ONLY, 0);

    let decoded = ClientHandshake::read_from(&mut vo_wire.as_slice()).unwrap();
    assert_eq!(decoded, video_only);

    // Reject `video_only: true` without any supported video codec on both write
    // and raw wire read.
    let invalid = ClientHandshake::new(
        true,
        false,
        "v-video-only",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        Vec::new(),
    )
    .with_video_only(true);
    assert!(invalid.write_to(&mut Vec::new()).is_err());

    let mut raw_no_codec = Vec::new();
    ClientHandshake::new(
        true,
        false,
        "v-video-only",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        Vec::new(),
    )
    .write_to(&mut raw_no_codec)
    .unwrap();
    raw_no_codec[5] |= HANDSHAKE_FLAG_VIDEO_ONLY;
    assert!(ClientHandshake::read_from(&mut raw_no_codec.as_slice()).is_err());
}

#[test]
fn test_deadline_reader_enforces_cumulative_timeout() {
    use std::cell::RefCell;

    struct TrickleMock {
        bytes: Vec<u8>,
        pos: usize,
        timeouts: RefCell<Vec<Option<Duration>>>,
    }

    impl ReadTimeout for TrickleMock {
        fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()> {
            self.timeouts.borrow_mut().push(dur);
            Ok(())
        }
    }

    impl Read for TrickleMock {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.pos >= self.bytes.len() {
                return Ok(0);
            }
            buf[0] = self.bytes[self.pos];
            self.pos += 1;
            Ok(1)
        }
    }

    // 1. Live deadline sets bounded positive `set_read_timeout` before each read
    //    and reads all bytes cleanly.
    let mut wire = Vec::new();
    ClientHandshake::new(
        true,
        false,
        "v-deadline",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        Vec::new(),
    )
    .write_to(&mut wire)
    .unwrap();
    let mock = TrickleMock {
        bytes: wire.clone(),
        pos: 0,
        timeouts: RefCell::new(Vec::new()),
    };
    let mut reader = DeadlineReader::new(mock, Instant::now() + Duration::from_secs(5));
    let hs = ClientHandshake::read_from(&mut reader).unwrap();
    assert_eq!(hs.version, "v-deadline");
    let timeouts = reader.inner.timeouts.borrow();
    assert!(!timeouts.is_empty());
    assert!(
        timeouts
            .iter()
            .all(|t| t.is_some_and(|d| !d.is_zero() && d <= Duration::from_secs(5)))
    );

    // 2. Expired deadline fails immediately with `TimedOut` without touching `inner`.
    let expired_mock = TrickleMock {
        bytes: wire,
        pos: 0,
        timeouts: RefCell::new(Vec::new()),
    };
    let mut expired = DeadlineReader::new(expired_mock, Instant::now() - Duration::from_millis(1));
    let mut buf = [0u8; 4];
    let err = expired.read(&mut buf).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::TimedOut);
    assert_eq!(expired.inner.pos, 0);
    assert!(expired.inner.timeouts.borrow().is_empty());

    // 3. When `set_read_timeout` fails with `InvalidInput` mid-handshake (as
    //    Darwin/XNU `AF_UNIX` sockets can return after the peer writes a
    //    rejection frame and closes), macOS still drains the queued rejection
    //    bytes cleanly while other platforms propagate the error.
    struct ClosingSocketMock {
        bytes: Vec<u8>,
        pos: usize,
        calls: usize,
    }
    impl ReadTimeout for ClosingSocketMock {
        fn set_read_timeout(&mut self, _dur: Option<Duration>) -> io::Result<()> {
            self.calls += 1;
            if self.calls >= 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "peer closed AF_UNIX socket",
                ));
            }
            Ok(())
        }
    }
    impl Read for ClosingSocketMock {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let rem = &self.bytes[self.pos..];
            let n = rem.len().min(buf.len());
            buf[..n].copy_from_slice(&rem[..n]);
            self.pos += n;
            Ok(n)
        }
    }
    let mut reject_wire = Vec::new();
    ServerHandshake::already_connected("v-server")
        .write_to(&mut reject_wire)
        .unwrap();
    let closing = ClosingSocketMock {
        bytes: reject_wire,
        pos: 0,
        calls: 0,
    };
    let mut closing_reader = DeadlineReader::new(closing, Instant::now() + Duration::from_secs(5));
    let res = ServerHandshake::read_from(&mut closing_reader);
    if cfg!(target_os = "macos") {
        let reply = res.expect("macOS must drain buffered rejection bytes after peer-close EINVAL");
        assert_eq!(reply.status, HandshakeStatus::AlreadyConnected);
        assert_eq!(reply.server_version, "v-server");
    } else {
        assert!(res.is_err());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_deadline_reader_rejects_slow_trickle_unix_stream() {
    use std::thread;

    let (mut server_stream, mut client_stream) = UnixStream::pair().unwrap();
    let trickle = thread::spawn(move || {
        // Trickle 1 byte every 35 ms: a naive per-read SO_RCVTIMEO of 100 ms
        // would keep resetting forever, whereas `DeadlineReader` must abort at
        // the cumulative 100 ms deadline.
        for &b in b"WPRS\x02\x01\x00\x02v2" {
            if client_stream.write_all(&[b]).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(35));
        }
    });

    let start = Instant::now();
    let mut reader = DeadlineReader::new(&mut server_stream, start + Duration::from_millis(100));
    let res = ClientHandshake::read_from(&mut reader);
    let elapsed = start.elapsed();
    assert!(res.is_err(), "expected slow-trickle handshake to time out");
    assert!(
        elapsed < Duration::from_millis(500),
        "cumulative deadline took too long: {elapsed:?}"
    );
    drop(server_stream);
    trickle.join().unwrap();
}

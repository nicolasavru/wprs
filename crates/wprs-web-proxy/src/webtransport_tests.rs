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

use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use wprs_protocol::serialization::AlignedVec;
use wprs_protocol::serialization::ClientHandshake;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::ServerHandshake;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::framing::BufferMetadata;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::LeafPayload;
use wprs_protocol::serialization::framing::ObjectCompressor;
use wprs_protocol::serialization::framing::TilePayload;
use wprs_protocol::serialization::framing::VideoCodec;
use wprs_protocol::serialization::framing::VideoColorSpace;
use wprs_protocol::serialization::framing::VideoFrame;
use wprs_protocol::serialization::serialize_object_into;
use wprs_protocol::serialization::wayland;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::*;

#[test]
fn cert_hash_and_sans_helpers_format_and_deduplicate() {
    let digest = Sha256Digest::new([0xAB; 32]);
    let b64 = encode_cert_hash_base64(&digest);
    assert_eq!(b64.len(), 44);
    assert_eq!(STANDARD.decode(&b64).unwrap(), [0xAB; 32]);

    let mut allowed = AllowedHosts::loopback_default();
    allowed.extend(["Workstation.Example.", "[2001:db8::1]"]);
    let sans = collect_self_signed_sans(&allowed, IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10)));
    assert!(sans.iter().any(|s| s == "localhost"));
    assert!(sans.iter().any(|s| s == "127.0.0.1"));
    assert!(sans.iter().any(|s| s == "::1"));
    assert!(sans.iter().any(|s| s == "workstation.example"));
    assert!(sans.iter().any(|s| s == "2001:db8::1"));
    assert!(sans.iter().any(|s| s == "192.0.2.10"));
    assert!(!sans.iter().any(|s| s.contains('[')));

    // Unspecified bind IP (0.0.0.0 / ::) is excluded from SANs.
    let unspec_sans = collect_self_signed_sans(
        &AllowedHosts::loopback_default(),
        IpAddr::V6(Ipv6Addr::UNSPECIFIED),
    );
    assert!(!unspec_sans.iter().any(|s| s == "::"));

    let info = WtEndpointInfo::new(4443, Some(b64.clone()));
    assert_eq!(info.port(), 4443);
    assert_eq!(info.cert_hash().as_deref(), Some(b64.as_str()));
    info.set_cert_hash(None);
    assert_eq!(info.cert_hash(), None);

    assert!(is_allowed_wt_path("/wt"));
    assert!(is_allowed_wt_path("/wt?v=1"));
    assert!(is_allowed_wt_path("/"));
    assert!(!is_allowed_wt_path("/ws"));
    assert!(!is_allowed_wt_path("/api/session"));

    let mut raw_headers = HashMap::new();
    raw_headers.insert(":path".to_string(), "/wt".to_string());
    raw_headers.insert("cookie".to_string(), "wprs_session=abc123".to_string());
    raw_headers.insert("origin".to_string(), "https://localhost:4443".to_string());
    let map = wt_headers_to_http_map(&raw_headers);
    assert_eq!(
        map.get(http::header::COOKIE).and_then(|v| v.to_str().ok()),
        Some("wprs_session=abc123")
    );
    assert!(map.get(":path").is_none());
}

#[test]
fn audio_datagram_validation_accepts_framed_and_rejects_malformed() {
    // Magic + ClientHello frame.
    let mut magic_and_hello = AUDIOFWD_MAGIC.to_vec();
    magic_and_hello.extend_from_slice(&[0x01, 0x00, 0x06, 0, 0, 0, 0, 0, 0]);
    let (had_magic, tail) = validate_audio_datagram_payload(&magic_and_hello).unwrap();
    assert!(had_magic);
    assert_eq!(tail.len(), 9);

    // Magic-only datagram.
    let (had_magic_only, tail_only) = validate_audio_datagram_payload(AUDIOFWD_MAGIC).unwrap();
    assert!(had_magic_only);
    assert!(tail_only.is_empty());

    // Bare AudioPacket frame (no magic prefix).
    let mut bare_pkt = vec![0x03, 0x00, 0x04, 1, 2, 3, 4];
    let (had_magic_bare, tail_bare) = validate_audio_datagram_payload(&bare_pkt).unwrap();
    assert!(!had_magic_bare);
    assert_eq!(tail_bare, bare_pkt.as_slice());

    // Reject empty, truncated header, truncated payload, unknown kind, and >4096 payload.
    assert!(validate_audio_datagram_payload(&[]).is_err());
    assert!(validate_audio_datagram_payload(&[0x03, 0x00]).is_err());
    bare_pkt.pop();
    assert!(validate_audio_datagram_payload(&bare_pkt).is_err());
    assert!(validate_audio_datagram_payload(&[0x00, 0x00, 0x00]).is_err());
    assert!(validate_audio_datagram_payload(&[0x99, 0x00, 0x00]).is_err());

    let mut oversized = vec![0x03];
    oversized.extend_from_slice(&((AUDIOFWD_MAX_PAYLOAD_LEN as u16) + 1).to_be_bytes());
    oversized.resize(oversized.len() + AUDIOFWD_MAX_PAYLOAD_LEN + 1, 0x55);
    assert!(validate_audio_datagram_payload(&oversized).is_err());
}

#[test]
fn buffered_async_reader_parses_handshakes_video_and_client_messages() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    rt.block_on(async {
        // Valid ClientHandshake roundtrip.
        let hs = ClientHandshake::new(
            true,
            false,
            "schema-abc123",
            TileCacheResumeToken::NONE,
            TileCacheConfig::DISABLED,
            vec![VideoCodec::Av1],
        );
        let mut wire = Vec::new();
        hs.write_to(&mut wire).unwrap();
        let mut reader = BufferedAsyncReader::new(wire.as_slice());
        let raw = reader.read_client_handshake_raw().await.unwrap();
        assert_eq!(raw.as_ref(), wire.as_slice());

        // ClientHandshake requesting local_shm must fail loudly on WebTransport.
        let hs_shm = ClientHandshake::new(
            true,
            true,
            "schema-abc123",
            TileCacheResumeToken::NONE,
            TileCacheConfig::DISABLED,
            vec![],
        );
        let mut wire_shm = Vec::new();
        hs_shm.write_to(&mut wire_shm).unwrap();
        let mut reader_shm = BufferedAsyncReader::new(wire_shm.as_slice());
        assert!(reader_shm.read_client_handshake_raw().await.is_err());

        // Valid ServerHandshake vs local_shm_probe-rejected ServerHandshake.
        let shs = ServerHandshake::accepted_with_local_shm_probe("schema-abc123", false);
        let mut swire = Vec::new();
        shs.write_to(&mut swire).unwrap();
        let mut sreader = BufferedAsyncReader::new(swire.as_slice());
        let (status, raw_shs) = sreader.read_server_handshake_raw().await.unwrap();
        assert_eq!(status, HandshakeStatus::Accepted as u8);
        assert_eq!(raw_shs.as_ref(), swire.as_slice());

        let shs_probe = ServerHandshake::accepted_with_local_shm_probe("schema-abc123", true);
        let mut swire_probe = Vec::new();
        shs_probe.write_to(&mut swire_probe).unwrap();
        let mut sreader_probe = BufferedAsyncReader::new(swire_probe.as_slice());
        assert!(sreader_probe.read_server_handshake_raw().await.is_err());

        // VideoFrame header parsing.
        let vf = VideoFrame {
            frame_seq: 9,
            client: ClientId(1),
            surface: WlSurfaceId(2),
            metadata: BufferMetadata {
                width: 64,
                height: 64,
                stride: 256,
                format: BufferFormat::Xrgb8888,
            },
            codec: VideoCodec::Av1,
            color_space: VideoColorSpace::Bt709Limited,
            dst_x: 0,
            dst_y: 0,
            dst_width: 64,
            dst_height: 64,
            encoded_width: 64,
            encoded_height: 64,
            is_keyframe: true,
            capture_ts_us: 1234,
            payload: vec![0xDE, 0xAD, 0xBE, 0xEF],
        };
        let mut vf_wire = Vec::new();
        vf.framed_write(&mut vf_wire).unwrap();
        let mut vf_reader = BufferedAsyncReader::new(vf_wire.as_slice());
        let (payload_len, hdr) = vf_reader.read_video_frame_header_raw().await.unwrap();
        assert_eq!(payload_len, 4);
        assert_eq!(hdr.len(), VIDEO_FRAME_HEADER_LEN);
        let payload = vf_reader.read_exact_bytes(payload_len).await.unwrap();
        assert_eq!(payload.as_ref(), &[0xDE, 0xAD, 0xBE, 0xEF]);

        // Client message framing: uncompressed Object + Displaced + clean EOF,
        // and rejection of client-sent RawBuffer.
        let mut client_wire = Vec::new();
        client_wire.push(MessageType::Object as u8);
        client_wire.extend_from_slice(&4u32.to_be_bytes());
        client_wire.push(0); // Uncompressed
        client_wire.extend_from_slice(&[1, 2, 3, 4]);
        client_wire.push(MessageType::Displaced as u8);
        let mut creader = BufferedAsyncReader::new(client_wire.as_slice());
        let msg1 = creader.read_client_message_raw().await.unwrap().unwrap();
        assert_eq!(msg1.len(), 10);
        let msg2 = creader.read_client_message_raw().await.unwrap().unwrap();
        assert_eq!(msg2.as_ref(), &[MessageType::Displaced as u8]);
        assert!(creader.read_client_message_raw().await.unwrap().is_none());

        let bad_client = [MessageType::RawBuffer as u8];
        let mut bad_reader = BufferedAsyncReader::new(bad_client.as_slice());
        assert!(bad_reader.read_client_message_raw().await.is_err());
    });
}

fn unique_temp_dir(label: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-proxy-wt-{label}-{}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn test_proxy_state(
    auth: crate::auth::Authenticator,
    wprsd_socket: PathBuf,
    audiofwd_socket: Option<PathBuf>,
) -> ProxyState {
    use crate::desktop_entry::TargetRegistry;
    use crate::session_control::AppLauncher;
    use crate::session_control::SessionController;
    use crate::session_control::SystemdController;
    use crate::session_control::WprsdControlClient;
    use crate::static_assets::StaticBundle;

    #[derive(Debug)]
    struct DummyCtrl;
    impl WprsdControlClient for DummyCtrl {
        fn query_info(&self) -> Result<wprs_protocol::control_server::WprsdInfo> {
            bail!("offline")
        }
    }

    #[derive(Debug)]
    struct DummySystemd;
    impl SystemdController for DummySystemd {
        fn is_active(&self, _: &str) -> Result<bool> {
            Ok(false)
        }
        fn start_unit(&self, _: &str) -> Result<()> {
            Ok(())
        }
        fn stop_unit(&self, _: &str) -> Result<()> {
            Ok(())
        }
        fn restart_unit(&self, _: &str) -> Result<()> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct DummyLauncher;
    impl AppLauncher for DummyLauncher {
        fn spawn_app(
            &self,
            _: &crate::desktop_entry::AppTarget,
            _: &str,
            _: Option<&str>,
            _: Option<&str>,
        ) -> Result<u32> {
            Ok(1)
        }
    }

    let ctrl = SessionController::new(
        Arc::new(DummyCtrl),
        Arc::new(DummySystemd),
        Arc::new(DummyLauncher),
        TargetRegistry::default(),
        "wprs-desktop.service".to_string(),
        std::env::temp_dir().join("wprs-wt-test-desktop.env"),
        false,
    );
    ProxyState::new(
        auth,
        StaticBundle::embedded(),
        ctrl,
        wprsd_socket,
        audiofwd_socket,
        false,
        true,
    )
}

fn parse_asn1_time_utc(tag: u8, bytes: &[u8]) -> wt_time::OffsetDateTime {
    let s = std::str::from_utf8(bytes).expect("ASCII ASN.1 time");
    let (year, rest) = if tag == 0x17 {
        // UTCTime: YYMMDDHHMMSSZ
        let yy: i32 = s[0..2].parse().unwrap();
        let year = if yy >= 50 { 1900 + yy } else { 2000 + yy };
        (year, &s[2..])
    } else {
        // GeneralizedTime: YYYYMMDDHHMMSSZ
        assert_eq!(tag, 0x18);
        let year: i32 = s[0..4].parse().unwrap();
        (year, &s[4..])
    };
    let month_u8: u8 = rest[0..2].parse().unwrap();
    let day: u8 = rest[2..4].parse().unwrap();
    let hour: u8 = rest[4..6].parse().unwrap();
    let min: u8 = rest[6..8].parse().unwrap();
    let sec: u8 = rest[8..10].parse().unwrap();
    let month = wt_time::Month::try_from(month_u8).unwrap();
    let date = wt_time::Date::from_calendar_date(year, month, day).unwrap();
    let time = wt_time::Time::from_hms(hour, min, sec).unwrap();
    wt_time::PrimitiveDateTime::new(date, time).assume_utc()
}

fn inspect_leaf_cert_validity_and_ecdsa_p256(
    der: &[u8],
) -> (wt_time::OffsetDateTime, wt_time::OffsetDateTime) {
    use crate::tls::parse_der_tlv;

    let (0x30, cert_body, _) = parse_der_tlv(der).expect("Certificate SEQUENCE") else {
        panic!("expected Certificate SEQUENCE");
    };
    let (0x30, mut tbs, _) = parse_der_tlv(cert_body).expect("TBSCertificate SEQUENCE") else {
        panic!("expected TBSCertificate SEQUENCE");
    };
    // Optional [0] version
    if let Some((0xA0, _, tail)) = parse_der_tlv(tbs) {
        tbs = tail;
    }
    // serialNumber (INTEGER), signature (SEQUENCE), issuer (SEQUENCE)
    for _ in 0..3 {
        let (_, _, tail) = parse_der_tlv(tbs).expect("TBS field");
        tbs = tail;
    }
    // validity (SEQUENCE { notBefore, notAfter })
    let (0x30, validity_body, tail_after_validity) = parse_der_tlv(tbs).expect("validity") else {
        panic!("expected validity SEQUENCE");
    };
    let (nb_tag, nb_bytes, after_nb) = parse_der_tlv(validity_body).expect("notBefore");
    let (na_tag, na_bytes, _) = parse_der_tlv(after_nb).expect("notAfter");
    let not_before = parse_asn1_time_utc(nb_tag, nb_bytes);
    let not_after = parse_asn1_time_utc(na_tag, na_bytes);

    // subject (SEQUENCE)
    let (_, _, tail_after_subject) = parse_der_tlv(tail_after_validity).expect("subject");
    // subjectPublicKeyInfo (SEQUENCE { algorithm SEQUENCE { oid, param }, subjectPublicKey })
    let (0x30, spki_body, _) = parse_der_tlv(tail_after_subject).expect("SPKI") else {
        panic!("expected SPKI SEQUENCE");
    };
    let (0x30, alg_body, _) = parse_der_tlv(spki_body).expect("SPKI alg") else {
        panic!("expected SPKI algorithm SEQUENCE");
    };
    let (0x06, key_oid, after_key_oid) = parse_der_tlv(alg_body).expect("key OID") else {
        panic!("expected key OID");
    };
    let (0x06, curve_oid, _) = parse_der_tlv(after_key_oid).expect("curve OID") else {
        panic!("expected curve OID");
    };
    // id-ecPublicKey (1.2.840.10045.2.1) + prime256v1 (1.2.840.10045.3.1.7)
    assert_eq!(key_oid, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01]);
    assert_eq!(curve_oid, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07]);

    (not_before, not_after)
}

fn decode_hash_digest(b64: &str) -> Sha256Digest {
    let raw = STANDARD.decode(b64).unwrap();
    let arr: [u8; 32] = raw.try_into().unwrap();
    Sha256Digest::new(arr)
}

fn make_wt_client_with_hash(digest: Sha256Digest) -> Endpoint<endpoint_side::Client> {
    let client_cfg = wtransport::ClientConfig::builder()
        .with_bind_default()
        .with_server_certificate_hashes([digest])
        .build();
    Endpoint::client(client_cfg).unwrap()
}

async fn open_three_client_lanes(
    conn: &Connection,
    order: [TransportLane; 3],
) -> (
    (SendStream, RecvStream),
    (SendStream, RecvStream),
    (SendStream, RecvStream),
) {
    let mut primary = None;
    let mut interactive = None;
    let mut bulk = None;
    for lane in order {
        let (mut send, recv) = conn.open_bi().await.unwrap().await.unwrap();
        send.write_all(&[lane as u8]).await.unwrap();
        match lane {
            TransportLane::Primary => primary = Some((send, recv)),
            TransportLane::Interactive => interactive = Some((send, recv)),
            TransportLane::Bulk => bulk = Some((send, recv)),
        }
    }
    (primary.unwrap(), interactive.unwrap(), bulk.unwrap())
}

fn encode_object_wire<T: wprs_protocol::serialization::Serializable>(
    comp: &mut ObjectCompressor,
    obj: &T,
) -> Vec<u8> {
    let raw = serialize_object_into(obj, AlignedVec::new()).unwrap();
    let mut out = vec![MessageType::Object as u8];
    comp.write_framed(&raw, &mut out).unwrap();
    out
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn self_signed_cert_uses_ecdsa_p256_and_13d_5m_window_and_rotates_live() {
    use http_body_util::BodyExt;
    use tokio::net::TcpListener;
    use tokio::net::UnixListener;

    // Verify self-signed cert DER matches Chrome serverCertificateHashes rules (`D7`):
    // ECDSA P-256, not_before <= now - 4 min, validity == 13 days + 5 min (< 14 days).
    let now_before = wt_time::OffsetDateTime::now_utc();
    let (certs, _, _) =
        generate_self_signed_wt_identity(&["localhost".to_string(), "127.0.0.1".to_string()])
            .unwrap();
    let (not_before, not_after) = inspect_leaf_cert_validity_and_ecdsa_p256(certs[0].as_ref());
    assert!(not_before <= now_before - wt_time::Duration::minutes(4));
    let span = not_after - not_before;
    assert!(span <= wt_time::Duration::days(13) + wt_time::Duration::minutes(6));
    assert!(span < wt_time::Duration::days(14));

    let dir = unique_temp_dir("rotate");
    let wprsd_path = dir.join("wprs.sock");
    let mock_wprsd = UnixListener::bind(&wprsd_path).unwrap();
    let wprsd_task = tokio::spawn(async move {
        // Accept 2 sequential WebTransport client connections and perform handshake + heartbeat echo.
        for _ in 0..2 {
            let (stream, _) = mock_wprsd.accept().await.unwrap();
            tokio::spawn(async move {
                let (r, mut w) = stream.into_split();
                let mut reader = BufferedAsyncReader::new(r);
                let _hs = reader.read_client_handshake_raw().await.unwrap();
                let mut shs = Vec::new();
                ServerHandshake::accepted_with_local_shm_probe("v-rot", false)
                    .write_to(&mut shs)
                    .unwrap();
                w.write_all(&shs).await.unwrap();
                // Echo each client object back as a HeartbeatAck on Interactive.
                let mut comp = ObjectCompressor::new(1).unwrap();
                while let Ok(Some(_)) = reader.read_client_message_raw().await {
                    let ack = encode_object_wire(
                        &mut comp,
                        &Request::HeartbeatAck {
                            seq: 77,
                            uplink_congested: false,
                        },
                    );
                    if w.write_all(&ack).await.is_err() {
                        break;
                    }
                }
            });
        }
    });

    let wt_server = WebTransportServer::bind(WtServerOptions {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        identity: WtIdentitySource::SelfSigned {
            sans: vec!["localhost".to_string(), "127.0.0.1".to_string()],
            rotation_interval: Duration::from_millis(300),
        },
        http_origin_port: None,
        http_tls_active: false,
        handshake_timeout: DEFAULT_WT_HANDSHAKE_TIMEOUT,
    })
    .unwrap();
    let wt_port = wt_server.local_addr().unwrap().port();
    let wt_info = wt_server.info();
    let hash1 = wt_info.cert_hash().expect("self-signed hash advertised");

    let state = Arc::new(
        test_proxy_state(
            crate::auth::Authenticator::None {
                username: "tester".to_string(),
            },
            wprsd_path.clone(),
            None,
        )
        .with_webtransport(Arc::clone(&wt_info)),
    );

    // Verify GET /api/session exposes wtPort + wtCertHash over HTTP.
    let tcp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = tcp_listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let http_task = tokio::spawn({
        let state = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        async move { crate::server::serve_tcp(tcp_listener, None, state, wait_flag_true(&mut rx)).await }
    });
    let wt_task = tokio::spawn({
        let state = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        async move { wt_server.serve(state, wait_flag_true(&mut rx)).await }
    });

    // Query /api/session for initial hash1.
    let fetch_session = |port: u16| async move {
        let io = hyper_util::rt::TokioIo::new(
            tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .unwrap(),
        );
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
        tokio::spawn(conn);
        let req = http::Request::builder()
            .method(http::Method::GET)
            .uri("/api/session")
            .header(http::header::HOST, format!("localhost:{port}"))
            .body(http_body_util::Full::new(Bytes::new()))
            .unwrap();
        let resp = sender.send_request(req).await.unwrap();
        assert_eq!(resp.status(), http::StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice::<serde_json::Value>(&body).unwrap()
    };

    let sess1 = fetch_session(http_addr.port()).await;
    assert_eq!(sess1["wtPort"].as_u64(), Some(u64::from(wt_port)));
    assert_eq!(sess1["wtCertHash"].as_str(), Some(hash1.as_str()));

    // Connect Client 1 using hash1.
    let client1_ep = make_wt_client_with_hash(decode_hash_digest(&hash1));
    let opts =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", format!("https://127.0.0.1:{wt_port}"))
            .build();
    let conn1 = client1_ep.connect(opts).await.unwrap();
    let ((mut p1_send, mut p1_recv), (mut i1_send, mut i1_recv), _) = open_three_client_lanes(
        &conn1,
        [
            TransportLane::Primary,
            TransportLane::Interactive,
            TransportLane::Bulk,
        ],
    )
    .await;
    let mut hs_bytes = Vec::new();
    ClientHandshake::new(
        true,
        false,
        "v-rot",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        vec![],
    )
    .write_to(&mut hs_bytes)
    .unwrap();
    p1_send.write_all(&hs_bytes).await.unwrap();
    let mut p1_reader = BufferedAsyncReader::new(&mut p1_recv);
    let (status, _) = p1_reader.read_server_handshake_raw().await.unwrap();
    assert_eq!(status, HandshakeStatus::Accepted as u8);

    // Wait for automatic live certificate rotation via `reload_config(cfg, false)`.
    let hash2 = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(current) = wt_info.cert_hash()
                && current != hash1
            {
                return current;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("certificate rotated automatically");

    // `/api/session` now advertises hash2.
    let sess2 = fetch_session(http_addr.port()).await;
    assert_eq!(sess2["wtCertHash"].as_str(), Some(hash2.as_str()));

    // Existing Client 1 session remains alive across rotation!
    let mut comp = ObjectCompressor::new(1).unwrap();
    let hb = encode_object_wire(
        &mut comp,
        &Event::Heartbeat {
            seq: 1,
            last_rtt_us: None,
        },
    );
    i1_send.write_all(&hb).await.unwrap();
    let mut i1_reader = BufferedAsyncReader::new(&mut i1_recv);
    let ack1 = i1_reader.read_client_message_raw().await.unwrap().unwrap();
    assert_eq!(ack1[0], MessageType::Object as u8);

    // New Client 2 succeeds with rotated hash2, while stale hash1 is rejected.
    let client2_ep = make_wt_client_with_hash(decode_hash_digest(&hash2));
    let opts2 =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", format!("https://127.0.0.1:{wt_port}"))
            .build();
    let conn2 = client2_ep.connect(opts2).await.unwrap();
    conn2.close(VarInt::from_u32(0), b"done");

    let stale_ep = make_wt_client_with_hash(decode_hash_digest(&hash1));
    let stale_opts =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", format!("https://127.0.0.1:{wt_port}"))
            .build();
    assert!(stale_ep.connect(stale_opts).await.is_err());

    conn1.close(VarInt::from_u32(0), b"done");
    let _ = shutdown_tx.send(true);
    wt_task.await.unwrap().unwrap();
    http_task.await.unwrap().unwrap();
    wprsd_task.abort();

    // Verify CA-signed PEM mode omits `wtCertHash` while keeping `wtPort`.
    let (cert_pem, key_pem, _) = crate::tls::test_pki::generate_ephemeral_localhost_pem();
    let cert_path = dir.join("ca_cert.pem");
    let key_path = dir.join("ca_key.pem");
    std::fs::write(&cert_path, cert_pem).unwrap();
    std::fs::write(&key_path, key_pem).unwrap();
    let ca_wt = WebTransportServer::bind(WtServerOptions {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        identity: WtIdentitySource::PemFiles {
            cert_path,
            key_path,
        },
        http_origin_port: None,
        http_tls_active: true,
        handshake_timeout: DEFAULT_WT_HANDSHAKE_TIMEOUT,
    })
    .unwrap();
    assert!(ca_wt.info().port() > 0);
    assert_eq!(ca_wt.info().cert_hash(), None);
    assert_eq!(ca_wt.rotate_self_signed_now().unwrap(), None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn wt_3lane_bridge_routes_raw_buffer_video_objects_and_displaced() {
    use tokio::net::UnixListener;

    let dir = unique_temp_dir("3lane");
    let wprsd_path = dir.join("wprs.sock");
    let mock_wprsd = UnixListener::bind(&wprsd_path).unwrap();

    // Build deterministic RawBuffer (2 solid tiles + 1 InterleavedObject HeartbeatAck),
    // VideoFrame, and 3 Request objects (Interactive, Primary, Bulk zstd).
    let raw_header = RawBufferHeader {
        frame_seq: 5,
        client: 1,
        surface: 2,
        metadata: BufferMetadata {
            width: 32,
            height: 16,
            stride: 128,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: vec![],
        reset_tile_cache: None,
        dict_ops: vec![],
        cache_seq: 0,
        tile_rects: vec![
            TileRect {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
            },
            TileRect {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
            },
        ],
    };
    let tile0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 255])),
    };
    let tile1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([40, 50, 60, 255])),
    };
    let video_frame = VideoFrame {
        frame_seq: 6,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: BufferMetadata {
            width: 64,
            height: 64,
            stride: 256,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 64,
        dst_height: 64,
        encoded_width: 64,
        encoded_height: 64,
        is_keyframe: true,
        capture_ts_us: 4242,
        payload: vec![0xAA; 1024],
    };

    let mut expected_primary_raw_buf = vec![MessageType::RawBuffer as u8];
    raw_header
        .framed_write(&mut expected_primary_raw_buf)
        .unwrap();
    expected_primary_raw_buf.push(TileStreamMarker::Tile as u8);
    tile0
        .write_framed(
            raw_header.tile_rects[0],
            false,
            &mut expected_primary_raw_buf,
        )
        .unwrap();
    expected_primary_raw_buf.push(TileStreamMarker::Tile as u8);
    tile1
        .write_framed(
            raw_header.tile_rects[1],
            false,
            &mut expected_primary_raw_buf,
        )
        .unwrap();

    let mut expected_video_wire = vec![MessageType::VideoFrame as u8];
    video_frame.framed_write(&mut expected_video_wire).unwrap();

    let raw_header_for_srv = raw_header.clone();
    let video_for_srv = video_frame.clone();
    let wprsd_task = tokio::spawn(async move {
        let (stream, _) = mock_wprsd.accept().await.unwrap();
        let (r, mut w) = stream.into_split();
        let mut reader = BufferedAsyncReader::new(r);

        let _client_hs = reader.read_client_handshake_raw().await.unwrap();
        let mut shs = Vec::new();
        ServerHandshake::accepted_with_local_shm_probe("v-3lane", false)
            .write_to(&mut shs)
            .unwrap();
        w.write_all(&shs).await.unwrap();

        let mut comp = ObjectCompressor::new(1).unwrap();

        // 1. RawBuffer with an InterleavedObject (HeartbeatAck) between tile 0 and tile 1.
        let mut rb = vec![MessageType::RawBuffer as u8];
        raw_header_for_srv.framed_write(&mut rb).unwrap();
        rb.push(TileStreamMarker::Tile as u8);
        tile0
            .write_framed(raw_header_for_srv.tile_rects[0], false, &mut rb)
            .unwrap();
        rb.push(TileStreamMarker::InterleavedObject as u8);
        let hb_bytes = serialize_object_into(
            &Request::HeartbeatAck {
                seq: 11,
                uplink_congested: false,
            },
            AlignedVec::new(),
        )
        .unwrap();
        comp.write_framed(&hb_bytes, &mut rb).unwrap();
        rb.push(TileStreamMarker::Tile as u8);
        tile1
            .write_framed(raw_header_for_srv.tile_rects[1], false, &mut rb)
            .unwrap();
        w.write_all(&rb).await.unwrap();

        // 2. VideoFrame -> Primary.
        let mut vf = vec![MessageType::VideoFrame as u8];
        video_for_srv.framed_write(&mut vf).unwrap();
        w.write_all(&vf).await.unwrap();

        // 3. Interactive, Primary, and zstd-compressed Bulk Requests.
        w.write_all(&encode_object_wire(
            &mut comp,
            &Request::CursorImage(wayland::CursorImage {
                serial: Some(9),
                seq: 1,
                status: wayland::CursorImageStatus::Hidden,
            }),
        ))
        .await
        .unwrap();
        w.write_all(&encode_object_wire(
            &mut comp,
            &Request::InitialSyncComplete,
        ))
        .await
        .unwrap();
        w.write_all(&encode_object_wire(
            &mut comp,
            &Request::LoopbackData {
                conn_id: 3,
                data: vec![0x7E; 8192],
            },
        ))
        .await
        .unwrap();

        // Read 3 client events forwarded from Bulk, Primary, and Interactive lanes.
        let mut received_events = Vec::new();
        let mut decomp = ObjectDecompressor::new().unwrap();
        for _ in 0..3 {
            let msg = reader.read_client_message_raw().await.unwrap().unwrap();
            assert_eq!(msg[0], MessageType::Object as u8);
            let ev: Event = decomp
                .read_framed_slice_with(&msg[1..], |b| {
                    wprs_protocol::serialization::deserialize_object::<Event>(b)
                })
                .unwrap();
            received_events.push(ev);
        }

        // Send Displaced and ensure proxy terminates cleanly even if peer stops reading.
        w.write_all(&[MessageType::Displaced as u8]).await.unwrap();
        received_events
    });

    let wt_server = WebTransportServer::bind(WtServerOptions {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        identity: WtIdentitySource::SelfSigned {
            sans: vec!["localhost".to_string(), "127.0.0.1".to_string()],
            rotation_interval: DEFAULT_CERT_ROTATION_INTERVAL,
        },
        http_origin_port: Some(8080),
        http_tls_active: false,
        handshake_timeout: DEFAULT_WT_HANDSHAKE_TIMEOUT,
    })
    .unwrap();
    let wt_port = wt_server.local_addr().unwrap().port();
    let digest = decode_hash_digest(&wt_server.info().cert_hash().unwrap());

    let state = Arc::new(test_proxy_state(
        crate::auth::Authenticator::Token(
            crate::auth::TokenVerifier::from_secret("secret-tok-0123456789", "tester".to_string())
                .unwrap(),
        ),
        wprsd_path,
        None,
    ));
    let session_id = state
        .sessions
        .lock()
        .unwrap()
        .create("tester".to_string(), state.now_ms())
        .unwrap();

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let wt_task = tokio::spawn({
        let state = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        async move { wt_server.serve(state, wait_flag_true(&mut rx)).await }
    });

    let client_ep = make_wt_client_with_hash(digest);
    // Test cross-port loopback Origin (`http://127.0.0.1:8080` -> `https://127.0.0.1:<wt_port>/wt`) + cookie!
    let opts =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", "http://127.0.0.1:8080")
            .add_header("cookie", format!("wprs_session={session_id}"))
            .build();
    let conn = client_ep.connect(opts).await.unwrap();

    // Intentionally open lanes out of order (Bulk, Interactive, Primary).
    let ((mut p_send, mut p_recv), (mut i_send, mut i_recv), (mut b_send, mut b_recv)) =
        open_three_client_lanes(
            &conn,
            [
                TransportLane::Bulk,
                TransportLane::Interactive,
                TransportLane::Primary,
            ],
        )
        .await;

    let mut hs_bytes = Vec::new();
    ClientHandshake::new(
        true,
        false,
        "v-3lane",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        vec![VideoCodec::Av1],
    )
    .write_to(&mut hs_bytes)
    .unwrap();
    p_send.write_all(&hs_bytes).await.unwrap();

    let mut p_reader = BufferedAsyncReader::new(&mut p_recv);
    let (hs_status, _) = p_reader.read_server_handshake_raw().await.unwrap();
    assert_eq!(hs_status, HandshakeStatus::Accepted as u8);

    // 1. Primary receives RawBuffer (exact raw bytes, with InterleavedObject stripped off Primary).
    let got_rb = p_reader
        .read_exact_bytes(expected_primary_raw_buf.len())
        .await
        .unwrap();
    assert_eq!(got_rb.as_ref(), expected_primary_raw_buf.as_slice());

    // 2. Primary receives exact raw VideoFrame bytes.
    let got_vf = p_reader
        .read_exact_bytes(expected_video_wire.len())
        .await
        .unwrap();
    assert_eq!(got_vf.as_ref(), expected_video_wire.as_slice());

    // 3. Primary receives InitialSyncComplete.
    let mut decomp = ObjectDecompressor::new().unwrap();
    let got_primary_obj = p_reader.read_client_message_raw().await.unwrap().unwrap();
    let req_primary: Request = decomp
        .read_framed_slice_with(&got_primary_obj[1..], |b| {
            wprs_protocol::serialization::deserialize_object::<Request>(b)
        })
        .unwrap();
    assert_eq!(req_primary, Request::InitialSyncComplete);

    // 4. Interactive receives BOTH the unwrapped InterleavedObject(HeartbeatAck) AND CursorImage(Hidden)!
    let mut i_reader = BufferedAsyncReader::new(&mut i_recv);
    let i_msg1 = i_reader.read_client_message_raw().await.unwrap().unwrap();
    let req_i1: Request = decomp
        .read_framed_slice_with(&i_msg1[1..], |b| {
            wprs_protocol::serialization::deserialize_object::<Request>(b)
        })
        .unwrap();
    assert_eq!(
        req_i1,
        Request::HeartbeatAck {
            seq: 11,
            uplink_congested: false,
        }
    );
    let i_msg2 = i_reader.read_client_message_raw().await.unwrap().unwrap();
    let req_i2: Request = decomp
        .read_framed_slice_with(&i_msg2[1..], |b| {
            wprs_protocol::serialization::deserialize_object::<Request>(b)
        })
        .unwrap();
    assert_eq!(
        req_i2,
        Request::CursorImage(wayland::CursorImage {
            serial: Some(9),
            seq: 1,
            status: wayland::CursorImageStatus::Hidden,
        })
    );

    // 5. Bulk receives zstd-compressed LoopbackData.
    let mut b_reader = BufferedAsyncReader::new(&mut b_recv);
    let b_msg = b_reader.read_client_message_raw().await.unwrap().unwrap();
    let req_b: Request = decomp
        .read_framed_slice_with(&b_msg[1..], |b| {
            wprs_protocol::serialization::deserialize_object::<Request>(b)
        })
        .unwrap();
    assert_eq!(
        req_b,
        Request::LoopbackData {
            conn_id: 3,
            data: vec![0x7E; 8192],
        }
    );

    // 6. Send client events across all 3 lanes and verify intact arrival on mock wprsd.
    let mut comp = ObjectCompressor::new(1).unwrap();
    b_send
        .write_all(&encode_object_wire(
            &mut comp,
            &Event::LoopbackData {
                conn_id: 5,
                data: vec![0x33; 128],
            },
        ))
        .await
        .unwrap();
    p_send
        .write_all(&encode_object_wire(
            &mut comp,
            &Event::QueryServerInfo { request_id: 8 },
        ))
        .await
        .unwrap();
    i_send
        .write_all(&encode_object_wire(
            &mut comp,
            &Event::Heartbeat {
                seq: 99,
                last_rtt_us: Some(500),
            },
        ))
        .await
        .unwrap();

    let server_events = tokio::time::timeout(Duration::from_secs(5), wprsd_task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(server_events.len(), 3);
    assert!(
        server_events
            .iter()
            .any(|e| matches!(e, Event::Heartbeat { seq: 99, .. }))
    );
    assert!(
        server_events
            .iter()
            .any(|e| matches!(e, Event::QueryServerInfo { request_id: 8 }))
    );
    assert!(
        server_events
            .iter()
            .any(|e| matches!(e, Event::LoopbackData { conn_id: 5, .. }))
    );

    // 7. Displaced arrives on Primary and connection closes promptly (no `finish().await` hang).
    let displaced = p_reader.read_client_message_raw().await.unwrap().unwrap();
    assert_eq!(displaced.as_ref(), &[MessageType::Displaced as u8]);
    tokio::time::timeout(Duration::from_secs(2), conn.closed())
        .await
        .expect("Displaced closes WebTransport connection promptly");

    let _ = shutdown_tx.send(true);
    wt_task.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn wt_audio_datagram_bridge_roundtrips_and_drains_extra_streams() {
    use tokio::net::UnixListener;

    let dir = unique_temp_dir("audio");
    let wprsd_path = dir.join("wprs.sock");
    let audio_path = dir.join("audiofwd.sock");
    let mock_wprsd = UnixListener::bind(&wprsd_path).unwrap();
    let mock_audio = UnixListener::bind(&audio_path).unwrap();

    let wprsd_task = tokio::spawn(async move {
        let (stream, _) = mock_wprsd.accept().await.unwrap();
        let (r, mut w) = stream.into_split();
        let mut reader = BufferedAsyncReader::new(r);
        let _hs = reader.read_client_handshake_raw().await.unwrap();
        let mut shs = Vec::new();
        ServerHandshake::accepted_with_local_shm_probe("v-aud", false)
            .write_to(&mut shs)
            .unwrap();
        w.write_all(&shs).await.unwrap();
        // Keep socket open until peer closes.
        while reader
            .read_client_message_raw()
            .await
            .ok()
            .flatten()
            .is_some()
        {}
    });

    let audio_connected = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let audio_connected_srv = Arc::clone(&audio_connected);
    let audio_task = tokio::spawn(async move {
        let (mut stream, _) = mock_audio.accept().await.unwrap();
        audio_connected_srv.store(true, Ordering::SeqCst);

        // Expect AUDIOFWD\x01 + ClientHello (9 + 9 bytes).
        let mut hdr = [0u8; 18];
        stream.read_exact(&mut hdr).await.unwrap();
        assert_eq!(&hdr[..9], AUDIOFWD_MAGIC);
        assert_eq!(hdr[9], 0x01); // KIND_CLIENT_HELLO

        // Reply with AUDIOFWD\x01 + ServerHello + one playback AudioPacket.
        let mut reply = AUDIOFWD_MAGIC.to_vec();
        reply.extend_from_slice(&[0x02, 0x00, 0x04, 1, 2, 3, 4]); // ServerHello stub
        reply.extend_from_slice(&[0x03, 0x00, 0x05, 9, 8, 7, 6, 5]); // AudioPacket
        stream.write_all(&reply).await.unwrap();

        // Expect reverse mic AudioPacket from client datagram.
        let mut mic = [0u8; 7];
        stream.read_exact(&mut mic).await.unwrap();
        assert_eq!(&mic, &[0x03, 0x00, 0x04, 0xCA, 0xFE, 0xBA, 0xBE]);
    });

    let wt_server = WebTransportServer::bind(WtServerOptions {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        identity: WtIdentitySource::SelfSigned {
            sans: vec!["localhost".to_string(), "127.0.0.1".to_string()],
            rotation_interval: DEFAULT_CERT_ROTATION_INTERVAL,
        },
        http_origin_port: None,
        http_tls_active: false,
        handshake_timeout: DEFAULT_WT_HANDSHAKE_TIMEOUT,
    })
    .unwrap();
    let wt_port = wt_server.local_addr().unwrap().port();
    let digest = decode_hash_digest(&wt_server.info().cert_hash().unwrap());

    let state = Arc::new(test_proxy_state(
        crate::auth::Authenticator::None {
            username: "tester".to_string(),
        },
        wprsd_path,
        Some(audio_path),
    ));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let wt_task = tokio::spawn({
        let state = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        async move { wt_server.serve(state, wait_flag_true(&mut rx)).await }
    });

    let client_ep = make_wt_client_with_hash(digest);
    let opts =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", format!("https://127.0.0.1:{wt_port}"))
            .build();
    let conn = client_ep.connect(opts).await.unwrap();
    let ((mut p_send, mut p_recv), _, _) = open_three_client_lanes(
        &conn,
        [
            TransportLane::Primary,
            TransportLane::Interactive,
            TransportLane::Bulk,
        ],
    )
    .await;

    let mut hs_bytes = Vec::new();
    ClientHandshake::new(
        true,
        false,
        "v-aud",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        vec![],
    )
    .write_to(&mut hs_bytes)
    .unwrap();
    p_send.write_all(&hs_bytes).await.unwrap();
    let mut p_reader = BufferedAsyncReader::new(&mut p_recv);
    let (status, _) = p_reader.read_server_handshake_raw().await.unwrap();
    assert_eq!(status, HandshakeStatus::Accepted as u8);

    // Lazy connect check: audiofwdd must NOT be connected until the client sends audio.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!audio_connected.load(Ordering::SeqCst));

    // Spam unexpected extra bidi and uni streams to verify Driver draining (`D9`).
    for _ in 0..3 {
        if let Ok(opening) = conn.open_bi().await {
            let _ = opening.await;
        }
        if let Ok(opening) = conn.open_uni().await {
            let _ = opening.await;
        }
    }

    // Send bare ClientHello audio datagram (proxy prepends AUDIOFWD\x01 automatically).
    conn.send_datagram([0x01, 0x00, 0x06, 0, 0, 0, 0, 0, 0])
        .unwrap();

    // Receive AUDIOFWD\x01 + ServerHello + AudioPacket datagrams from audiofwdd.
    let mut got_audio_packet = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !got_audio_packet {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        let dgram = tokio::time::timeout(rem, conn.receive_datagram())
            .await
            .expect("timed out awaiting audio datagram")
            .unwrap();
        if dgram.payload().as_ref() == [0x03, 0x00, 0x05, 9, 8, 7, 6, 5] {
            got_audio_packet = true;
        }
    }

    // Send reverse mic AudioPacket datagram.
    conn.send_datagram([0x03, 0x00, 0x04, 0xCA, 0xFE, 0xBA, 0xBE])
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), audio_task)
        .await
        .unwrap()
        .unwrap();

    conn.close(VarInt::from_u32(0), b"done");
    let _ = shutdown_tx.send(true);
    wt_task.await.unwrap().unwrap();
    wprsd_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn wt_pre_accept_security_gates_revocation_and_clean_shutdown() {
    use tokio::net::UnixListener;

    let dir = unique_temp_dir("sec");
    let wprsd_path = dir.join("wprs.sock");
    let mock_wprsd = UnixListener::bind(&wprsd_path).unwrap();
    let wprsd_task = tokio::spawn(async move {
        if let Ok((stream, _)) = mock_wprsd.accept().await {
            let (r, mut w) = stream.into_split();
            let mut reader = BufferedAsyncReader::new(r);
            if reader.read_client_handshake_raw().await.is_ok() {
                let mut shs = Vec::new();
                ServerHandshake::accepted_with_local_shm_probe("v-sec", false)
                    .write_to(&mut shs)
                    .unwrap();
                let _ = w.write_all(&shs).await;
                while reader
                    .read_client_message_raw()
                    .await
                    .ok()
                    .flatten()
                    .is_some()
                {}
            }
        }
    });

    let wt_server = WebTransportServer::bind(WtServerOptions {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        identity: WtIdentitySource::SelfSigned {
            sans: vec!["localhost".to_string(), "127.0.0.1".to_string()],
            rotation_interval: DEFAULT_CERT_ROTATION_INTERVAL,
        },
        http_origin_port: Some(8443),
        http_tls_active: true,
        handshake_timeout: Duration::from_millis(250),
    })
    .unwrap();
    let wt_port = wt_server.local_addr().unwrap().port();
    let digest = decode_hash_digest(&wt_server.info().cert_hash().unwrap());

    let state = Arc::new(
        test_proxy_state(
            crate::auth::Authenticator::Token(
                crate::auth::TokenVerifier::from_secret(
                    "secret-sec-0123456789",
                    "tester".to_string(),
                )
                .unwrap(),
            ),
            wprsd_path,
            None,
        )
        .with_connection_limits(1, 1),
    );
    let session_id = state
        .sessions
        .lock()
        .unwrap()
        .create("tester".to_string(), state.now_ms())
        .unwrap();

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let wt_task = tokio::spawn({
        let state = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        async move { wt_server.serve(state, wait_flag_true(&mut rx)).await }
    });

    // 0. Raw QUIC client that completes QUIC handshake but NEVER sends H3 CONNECT
    //    must be timed out (`D8` `#330`) and release its single `S1` permit so
    //    subsequent connections succeed!
    let mut raw_tls = wtransport::tls::rustls::ClientConfig::builder_with_provider(
        crate::tls::tls_crypto_provider(),
    )
    .with_protocol_versions(&[&wtransport::tls::rustls::version::TLS13])
    .unwrap()
    .dangerous()
    .with_custom_certificate_verifier(Arc::new(
        wtransport::tls::client::ServerHashVerification::new([digest.clone()]),
    ))
    .with_no_client_auth();
    raw_tls.alpn_protocols = vec![WEBTRANSPORT_ALPN.to_vec()];
    let raw_quic_cfg = quinn::ClientConfig::new(Arc::new(
        quinn::crypto::rustls::QuicClientConfig::try_from(raw_tls).unwrap(),
    ));
    let mut raw_ep = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    raw_ep.set_default_client_config(raw_quic_cfg);
    let stalled_conn = raw_ep
        .connect(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), wt_port),
            "localhost",
        )
        .unwrap()
        .await
        .unwrap();
    // Wait for server handshake_timeout (250ms) to expire and clean up the stalled connection.
    tokio::time::sleep(Duration::from_millis(450)).await;
    drop(stalled_conn);

    let client_ep = make_wt_client_with_hash(digest);

    // 1. Missing Origin rejected pre-accept.
    let no_origin =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("cookie", format!("wprs_session={session_id}"))
            .build();
    assert!(client_ep.connect(no_origin).await.is_err());

    // 2. Cross-origin rejected pre-accept.
    let evil_origin =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", "https://evil.example")
            .add_header("cookie", format!("wprs_session={session_id}"))
            .build();
    assert!(client_ep.connect(evil_origin).await.is_err());

    // 3. Unauthenticated (missing cookie) rejected pre-accept.
    let unauth =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", format!("https://127.0.0.1:{wt_port}"))
            .build();
    assert!(client_ep.connect(unauth).await.is_err());

    // 4. Unknown path rejected pre-accept (404).
    let bad_path =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/evil"))
            .add_header("origin", format!("https://127.0.0.1:{wt_port}"))
            .add_header("cookie", format!("wprs_session={session_id}"))
            .build();
    assert!(client_ep.connect(bad_path).await.is_err());

    // 5. Valid Origin + cookie connects, and session revocation (`S8`) closes it immediately.
    let valid =
        wtransport::endpoint::ConnectOptions::builder(format!("https://127.0.0.1:{wt_port}/wt"))
            .add_header("origin", "https://127.0.0.1:8443")
            .add_header("cookie", format!("wprs_session={session_id}"))
            .build();
    let conn = client_ep.connect(valid).await.unwrap();
    let ((mut p_send, mut p_recv), _, _) = open_three_client_lanes(
        &conn,
        [
            TransportLane::Primary,
            TransportLane::Interactive,
            TransportLane::Bulk,
        ],
    )
    .await;
    let mut hs_bytes = Vec::new();
    ClientHandshake::new(
        true,
        false,
        "v-sec",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        vec![],
    )
    .write_to(&mut hs_bytes)
    .unwrap();
    p_send.write_all(&hs_bytes).await.unwrap();
    let mut p_reader = BufferedAsyncReader::new(&mut p_recv);
    let (status, _) = p_reader.read_server_handshake_raw().await.unwrap();
    assert_eq!(status, HandshakeStatus::Accepted as u8);

    // Revoke session (simulating POST /api/logout) -> WebTransport closes immediately.
    state.sessions.lock().unwrap().revoke(&session_id);
    tokio::time::timeout(Duration::from_secs(2), conn.closed())
        .await
        .expect("revoked session closes WebTransport immediately");

    // 6. Idle shutdown cancels `accept()` before `close()` with zero panic (`D8`).
    let _ = shutdown_tx.send(true);
    tokio::time::timeout(Duration::from_secs(5), wt_task)
        .await
        .expect("WebTransport server shut down promptly")
        .unwrap()
        .unwrap();

    wprsd_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

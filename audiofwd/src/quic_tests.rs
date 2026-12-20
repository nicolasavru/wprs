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

#[cfg(not(target_os = "macos"))]
use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::fs::symlink;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use super::*;
use crate::protocol::Frame;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::STEREO_CHANNELS;
use crate::protocol::STREAM_MIC;
use crate::protocol::STREAM_PLAYBACK;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

static QUIC_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    #[cfg(target_os = "macos")]
    let base = PathBuf::from("/tmp");
    #[cfg(not(target_os = "macos"))]
    let base = env::temp_dir();
    let dir = base.join(format!(
        "af-quic-{label}-{}-{}",
        process::id(),
        QUIC_TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn pqc_x25519_mlkem768_crypto_provider_is_configured() {
    let provider = quic_crypto_provider();
    assert!(
        provider
            .kx_groups
            .iter()
            .any(|g| g.name() == rustls::NamedGroup::X25519MLKEM768),
        "aws-lc-rs provider with prefer-post-quantum must expose X25519MLKEM768",
    );
    assert_eq!(
        provider.kx_groups[0].name(),
        rustls::NamedGroup::X25519MLKEM768,
        "X25519MLKEM768 must be the preferred first key-exchange group",
    );
}

#[test]
fn parse_connect_target_and_host_port_validate_inputs() {
    let key = SecretKey::generate();
    let hex = format_endpoint_id(key.public());
    let target = parse_quic_connect_target(&format!("{hex}@127.0.0.1:4433")).unwrap();
    assert_eq!(target.endpoint_id, key.public());
    assert_eq!(target.addr.host, "127.0.0.1");
    assert_eq!(target.addr.port, 4433);

    let v6 = parse_quic_connect_target(&format!("{hex}@[::1]:4433")).unwrap();
    assert_eq!(v6.addr.host, "::1");
    assert_eq!(v6.addr.port, 4433);
    assert_eq!(v6.addr.to_string(), "[::1]:4433");

    // Zero port allowed on listen, rejected on connect.
    assert_eq!(parse_host_port("127.0.0.1:0", true).unwrap().port, 0);
    assert!(parse_host_port("127.0.0.1:0", false).is_err());
    assert!(parse_quic_connect_target(&format!("{hex}@127.0.0.1:0")).is_err());
    assert!(parse_quic_connect_target("not-hex@127.0.0.1:4433").is_err());
    assert!(parse_quic_connect_target("missing-at-sign").is_err());
    assert!(parse_host_port("::1:4433", true).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn secret_key_persistence_enforces_0600_and_rejects_symlinks() {
    let dir = temp_dir("key");
    let key_path = dir.join("nested/server.key");

    let created = load_or_create_secret_key(&key_path).unwrap();
    let mode = fs::symlink_metadata(&key_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
    let reloaded = load_or_create_secret_key(&key_path).unwrap();
    assert_eq!(created.public(), reloaded.public());

    // Symlink must be rejected.
    let link_path = dir.join("link.key");
    symlink(&key_path, &link_path).unwrap();
    assert!(load_or_create_secret_key(&link_path).is_err());

    // World/group-readable permissions must be rejected.
    fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(load_or_create_secret_key(&key_path).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn authorized_clients_file_parsing_and_missing_handling() {
    let dir = temp_dir("auth");
    let missing = dir.join("missing_clients");
    assert!(
        AuthorizedClients::load_file(&missing, true)
            .unwrap()
            .is_empty()
    );
    assert!(AuthorizedClients::load_file(&missing, false).is_err());

    let k1 = SecretKey::generate().public();
    let k2 = SecretKey::generate().public();
    let file = dir.join("authorized_clients");
    fs::write(
        &file,
        format!(
            "# comment line\n\n{} # laptop\n{}\n",
            format_endpoint_id(k1),
            format_endpoint_id(k2),
        ),
    )
    .unwrap();
    let loaded = AuthorizedClients::load_file(&file, false).unwrap();
    assert_eq!(loaded.len(), 2);
    assert!(loaded.is_authorized(&k1));
    assert!(loaded.is_authorized(&k2));
    assert!(!loaded.is_authorized(&SecretKey::generate().public()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn loopback_quic_rejects_unauthorized_client_and_delivers_datagrams_and_fallback() {
    let dir = temp_dir("loopback");
    let unix_sock = dir.join("backend.sock");
    let listener = UnixListener::bind(&unix_sock).unwrap();

    let server_key = SecretKey::generate();
    let allowed_client_key = SecretKey::generate();
    let rogue_client_key = SecretKey::generate();
    let allowlist = AuthorizedClients::from_ids([allowed_client_key.public()]);

    let server_bridge = QuicAudioServerBridge::bind(
        &parse_host_port("127.0.0.1:0", true).unwrap(),
        QuicAudioServerConfig {
            secret_key: server_key,
            authorized_clients: allowlist,
        },
        unix_sock,
    )
    .unwrap();
    let bound = server_bridge.bound_addrs()[0];
    let target = QuicConnectTarget {
        endpoint_id: server_bridge.endpoint_id(),
        addr: QuicHostPort {
            host: bound.ip().to_string(),
            port: bound.port(),
        },
    };

    // 1. Unauthorized client MUST be rejected at TLS 1.3 handshake before any
    //    connection reaches the backend Unix listener. In TLS 1.3 over QUIC,
    //    the client may finish its flight locally before receiving the server's
    //    CONNECTION_CLOSE(403, "unauthorized"), so either connect fails or the
    //    first read on the bridged stream immediately fails with EOF/error.
    let rogue_bridge = QuicAudioClientBridge::new(rogue_client_key, target.clone()).unwrap();
    if let Ok(mut rogue_unix) = rogue_bridge.connect_with_timeout(Duration::from_secs(3)) {
        rogue_unix
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let _ = write_header(&mut rogue_unix);
        let _ = write_frame(
            &mut rogue_unix,
            &Frame::ClientHello {
                requested_bitrate_kbps: None,
                requested_dtx: None,
                flags: 0,
            },
        );
        assert!(
            read_header(&mut rogue_unix).is_err(),
            "unauthorized client must be rejected before receiving ServerHello",
        );
    }
    listener.set_nonblocking(true).unwrap();
    assert!(
        matches!(listener.accept(), Err(err) if err.kind() == io::ErrorKind::WouldBlock),
        "unauthorized QUIC client must never reach the backend audiofwdd listener",
    );
    listener.set_nonblocking(false).unwrap();
    drop(rogue_bridge);

    // 2. Spawn a mock backend server on `listener` that echoes handshake,
    //    sends playback normal + oversized AudioPackets + ClockSync + Silence,
    //    and verifies reverse STREAM_MIC datagram + Ping/Pong!
    let oversized_opus = vec![0xABu8; 2400];
    let oversized_expected = oversized_opus.clone();
    let (client_done_tx, client_done_rx) = std::sync::mpsc::channel::<()>();
    let server_thread = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();

        read_header(&mut stream).unwrap();
        let hello = read_frame(&mut stream).unwrap();
        assert!(matches!(hello, Frame::ClientHello { .. }));

        write_header(&mut stream).unwrap();
        write_frame(
            &mut stream,
            &Frame::ServerHello {
                sample_rate: SAMPLE_RATE,
                channels: STEREO_CHANNELS,
                frame_samples: 960,
                bitrate_bps: 128_000,
                dtx_enabled: true,
                flags: 0,
            },
        )
        .unwrap();
        write_frame(
            &mut stream,
            &Frame::ClockSync {
                stream_id: STREAM_PLAYBACK,
                timestamp_samples: 0,
                monotonic_us: 123_456,
            },
        )
        .unwrap();
        // Normal playback AudioPacket (must go over unreliable QUIC datagram).
        for seq in 0..4u32 {
            write_frame(
                &mut stream,
                &Frame::AudioPacket {
                    stream_id: STREAM_PLAYBACK,
                    seq,
                    timestamp_samples: u64::from(seq) * 960,
                    opus_data: vec![0x10 + seq as u8; 160],
                },
            )
            .unwrap();
        }
        // Oversized AudioPacket (> QUIC MTU max_datagram_size, must fall back to reliable stream).
        write_frame(
            &mut stream,
            &Frame::AudioPacket {
                stream_id: STREAM_PLAYBACK,
                seq: 99,
                timestamp_samples: 99 * 960,
                opus_data: oversized_expected,
            },
        )
        .unwrap();
        write_frame(
            &mut stream,
            &Frame::Silence {
                stream_id: STREAM_PLAYBACK,
                seq: 100,
                timestamp_samples: 100 * 960,
            },
        )
        .unwrap();

        // Wait for reverse STREAM_MIC AudioPacket and Ping from client.
        let mut saw_mic = false;
        let mut saw_ping = false;
        while !(saw_mic && saw_ping) {
            match read_frame(&mut stream).unwrap() {
                Frame::AudioPacket {
                    stream_id,
                    seq,
                    opus_data,
                    ..
                } if stream_id == STREAM_MIC && seq == 7 && opus_data == vec![0x55; 80] => {
                    saw_mic = true;
                },
                Frame::Ping => {
                    write_frame(&mut stream, &Frame::Pong).unwrap();
                    saw_ping = true;
                },
                other => panic!("unexpected frame on mock server: {other:?}"),
            }
        }
        // Keep the server-side Unix stream open until the client finishes reading
        // in-flight QUIC datagrams and the Pong frame; dropping early sends EOF to
        // QuicAudioServerBridge and closes the QUIC connection mid-flight.
        let _ = client_done_rx.recv_timeout(Duration::from_secs(5));
    });

    // 3. Connect authorized client and verify control + datagrams + fallback + mic.
    let client_bridge = QuicAudioClientBridge::new(allowed_client_key, target).unwrap();
    let mut client_unix = client_bridge
        .connect_with_timeout(Duration::from_secs(5))
        .unwrap();
    client_unix
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    client_unix
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();

    write_header(&mut client_unix).unwrap();
    write_frame(
        &mut client_unix,
        &Frame::ClientHello {
            requested_bitrate_kbps: Some(128),
            requested_dtx: Some(true),
            flags: 0,
        },
    )
    .unwrap();

    read_header(&mut client_unix).unwrap();
    assert!(matches!(
        read_frame(&mut client_unix).unwrap(),
        Frame::ServerHello { .. }
    ));

    // Send reverse STREAM_MIC AudioPacket (datagram) + Ping (reliable control).
    write_frame(
        &mut client_unix,
        &Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 7,
            timestamp_samples: 6720,
            opus_data: vec![0x55; 80],
        },
    )
    .unwrap();
    write_frame(&mut client_unix, &Frame::Ping).unwrap();

    let mut saw_clock_sync = false;
    let mut saw_playback_seqs = Vec::new();
    let mut saw_oversized = false;
    let mut saw_silence = false;
    let mut saw_pong = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !(saw_clock_sync
        && saw_oversized
        && saw_silence
        && saw_pong
        && saw_playback_seqs.len() >= 4)
    {
        assert!(
            Instant::now() < deadline,
            "timed out receiving QUIC audio frames"
        );
        match read_frame(&mut client_unix).unwrap() {
            Frame::ClockSync {
                stream_id: STREAM_PLAYBACK,
                monotonic_us: 123_456,
                ..
            } => saw_clock_sync = true,
            Frame::AudioPacket {
                stream_id: STREAM_PLAYBACK,
                seq: 99,
                opus_data,
                ..
            } => {
                assert_eq!(opus_data, oversized_opus);
                saw_oversized = true;
            },
            Frame::AudioPacket {
                stream_id: STREAM_PLAYBACK,
                seq,
                opus_data,
                ..
            } => {
                assert_eq!(opus_data, vec![0x10 + seq as u8; 160]);
                saw_playback_seqs.push(seq);
            },
            Frame::Silence {
                stream_id: STREAM_PLAYBACK,
                seq: 100,
                ..
            } => saw_silence = true,
            Frame::Pong => saw_pong = true,
            other => panic!("unexpected frame on client: {other:?}"),
        }
    }

    let srv_stats = server_bridge.stats();
    let cli_stats = client_bridge.stats();
    assert!(
        srv_stats.datagrams_sent >= 4 && cli_stats.datagrams_received >= 4,
        "normal playback AudioPackets must travel as QUIC datagrams: srv={srv_stats:?} cli={cli_stats:?}",
    );
    assert!(
        cli_stats.datagrams_sent >= 1 && srv_stats.datagrams_received >= 1,
        "normal STREAM_MIC AudioPacket must travel as a QUIC datagram: srv={srv_stats:?} cli={cli_stats:?}",
    );
    assert!(
        srv_stats.reliable_audio_fallbacks_sent >= 1
            && cli_stats.reliable_audio_fallbacks_received >= 1,
        "oversized AudioPacket must fall back to reliable control stream: srv={srv_stats:?} cli={cli_stats:?}",
    );
    assert_eq!(srv_stats.invalid_datagrams_dropped, 0);
    assert_eq!(cli_stats.invalid_datagrams_dropped, 0);

    let _ = client_done_tx.send(());
    drop(client_unix);
    server_thread.join().unwrap();
    drop(client_bridge);
    drop(server_bridge);
    let _ = fs::remove_dir_all(&dir);
}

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

use std::env;
use std::fs;
use std::io::Read;
use std::io::Write;
use std::net::UdpSocket;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use super::*;
use crate::serialization::ClientConnectOptions;
use crate::serialization::DisconnectReason;
use crate::serialization::Event;
use crate::serialization::Request;
use crate::serialization::Serializer;
use crate::serialization::ServerOptions;
use crate::serialization::connect_client_with_fallback;
use crate::transport::MULTI_STREAM_CLOSE_NORMAL;
use crate::transport::MultiStreamDialer;
use crate::transport::MultiStreamListener;
use crate::transport::QuicEndpoint;
use crate::transport::QuicHostPort;
use crate::transport::QuicRelaySetting;
use crate::transport::TransportBindOptions;
use crate::transport::TransportConnectOptions;
use crate::transport::TransportEndpoint;
use crate::transport::TransportListener;

static TEST_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("wprs-quic-test-{prefix}-{}-{seq}", process::id()));
        fs::create_dir_all(&path).expect("create test temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn quic_connect_endpoint_for(listener: &QuicListener) -> QuicEndpoint {
    let server_id = format_endpoint_id(listener.endpoint_id());
    let addrs = listener
        .bootstrap_handle()
        .direct_addr_strings()
        .into_iter()
        .map(|s| {
            let sock: SocketAddr = s.parse().expect("valid SocketAddr string");
            QuicHostPort {
                host: sock.ip().to_string(),
                port: sock.port(),
            }
        })
        .collect();
    QuicEndpoint::connect(&server_id, addrs).expect("valid client QuicEndpoint")
}

fn spawn_accept_one(
    listener: Arc<QuicListener>,
) -> mpsc::Receiver<io::Result<MultiStreamConnection>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(listener.accept());
    });
    rx
}

#[test]
#[cfg_attr(miri, ignore)]
fn keypair_persistence_permissions_and_symlink_rejection() {
    let tmp = TestTempDir::new("keypair");
    let key_path = tmp.path().join("nested").join("quic-server.key");

    let key1 = load_or_create_secret_key(&key_path).unwrap();
    let mode = fs::symlink_metadata(&key_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    let key2 = load_or_create_secret_key(&key_path).unwrap();
    assert_eq!(key1.public(), key2.public());
    assert_eq!(
        load_or_create_endpoint_id(&key_path).unwrap(),
        format_endpoint_id(key1.public())
    );

    // Creating a key inside an existing shared parent directory (for example
    // `/tmp`) must succeed without mutating the parent directory's permissions.
    let shared_parent = tmp.path().join("shared-parent");
    fs::create_dir(&shared_parent).unwrap();
    fs::set_permissions(&shared_parent, fs::Permissions::from_mode(0o755)).unwrap();
    let shared_key_path = shared_parent.join("quic-client.key");
    let _ = load_or_create_secret_key(&shared_key_path).unwrap();
    assert_eq!(
        fs::symlink_metadata(&shared_parent)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o755
    );
    assert_eq!(
        fs::symlink_metadata(&shared_key_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );

    // Group/world readable private key must fail loudly.
    fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
    let perm_err = load_or_create_secret_key(&key_path).unwrap_err();
    assert!(
        format!("{perm_err:#}").contains("insecure permissions"),
        "unexpected error: {perm_err:#}"
    );
    fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).unwrap();

    // Symlinked private key path must fail loudly.
    let link_path = tmp.path().join("key-symlink");
    symlink(&key_path, &link_path).unwrap();
    let link_err = load_or_create_secret_key(&link_path).unwrap_err();
    assert!(
        format!("{link_err:#}").contains("symlink"),
        "unexpected error: {link_err:#}"
    );

    // Wrong key length must fail loudly without echoing raw key bytes.
    let corrupt_path = tmp.path().join("corrupt.key");
    fs::write(&corrupt_path, "deadbeefsecret1234").unwrap();
    fs::set_permissions(&corrupt_path, fs::Permissions::from_mode(0o600)).unwrap();
    let corrupt_err = load_or_create_secret_key(&corrupt_path).unwrap_err();
    let corrupt_msg = format!("{corrupt_err:#}");
    assert!(
        corrupt_msg.contains("expected 64 hexadecimal characters"),
        "unexpected error: {corrupt_msg}"
    );
    assert!(
        !corrupt_msg.contains("deadbeefsecret1234"),
        "private key parse error must never echo raw key material: {corrupt_msg}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn authorized_clients_file_parsing_and_ephemeral_ttl() {
    let tmp = TestTempDir::new("authz");
    let missing_path = tmp.path().join("missing_authorized_clients");

    // Missing default path is allowed and fails closed (empty allowlist).
    let empty = AuthorizedClients::load_file(&missing_path, true).unwrap();
    assert_eq!(empty.static_count(), 0);
    let random_peer = SecretKey::generate().public();
    assert!(!empty.is_authorized(&random_peer));

    // Missing explicit path fails loudly.
    assert!(AuthorizedClients::load_file(&missing_path, false).is_err());

    // Valid file with comments, blank lines, and mixed-case hex IDs.
    let peer_a = SecretKey::generate().public();
    let peer_b = SecretKey::generate().public();
    let auth_path = tmp.path().join("authorized_clients");
    let contents = format!(
        "# static QUIC peers\n\n  {}  \n# trailing comment\n{} # inline comment\n",
        format_endpoint_id(peer_a),
        format_endpoint_id(peer_b).to_ascii_uppercase(),
    );
    fs::write(&auth_path, contents).unwrap();

    let allowed = AuthorizedClients::load_file(&auth_path, false).unwrap();
    assert_eq!(allowed.static_count(), 2);
    assert!(allowed.is_authorized(&peer_a));
    assert!(allowed.is_authorized(&peer_b));
    assert!(!allowed.is_authorized(&random_peer));

    // Malformed line fails loudly with line number.
    let bad_path = tmp.path().join("bad_authorized_clients");
    fs::write(&bad_path, "# ok\nnot-a-hex-id\n").unwrap();
    let bad_err = AuthorizedClients::load_file(&bad_path, false).unwrap_err();
    assert!(
        format!("{bad_err:#}").contains(":2"),
        "unexpected error: {bad_err:#}"
    );

    // Ephemeral TTL validation: 0s and > MAX_BOOTSTRAP_TTL_SECS rejected.
    let eph_peer = SecretKey::generate().public();
    assert!(
        allowed
            .authorize_ephemeral(eph_peer, Duration::ZERO)
            .is_err()
    );
    assert!(
        allowed
            .authorize_ephemeral(eph_peer, Duration::from_secs(MAX_BOOTSTRAP_TTL_SECS + 1))
            .is_err()
    );

    // Short 1s TTL authorizes immediately and expires after 1s.
    let granted = allowed
        .authorize_ephemeral(eph_peer, Duration::from_secs(1))
        .unwrap();
    assert_eq!(granted, Duration::from_secs(1));
    assert!(allowed.is_authorized(&eph_peer));
    assert_eq!(allowed.active_ephemeral_count(), 1);
    thread::sleep(Duration::from_millis(1100));
    assert!(!allowed.is_authorized(&eph_peer));
    assert_eq!(allowed.active_ephemeral_count(), 0);

    // Enforce MAX_EPHEMERAL_CLIENTS cap and allow in-place refresh.
    let capped = AuthorizedClients::new();
    let mut keys = Vec::with_capacity(MAX_EPHEMERAL_CLIENTS);
    for _ in 0..MAX_EPHEMERAL_CLIENTS {
        let id = SecretKey::generate().public();
        capped
            .authorize_ephemeral(id, Duration::from_secs(60))
            .unwrap();
        keys.push(id);
    }
    assert_eq!(capped.active_ephemeral_count(), MAX_EPHEMERAL_CLIENTS);
    // Refreshing an existing ephemeral entry does not hit the cap.
    capped
        .authorize_ephemeral(keys[0], Duration::from_secs(120))
        .unwrap();
    // Adding a 65th distinct ephemeral entry fails loudly.
    let overflow_id = SecretKey::generate().public();
    let cap_err = capped
        .authorize_ephemeral(overflow_id, Duration::from_secs(60))
        .unwrap_err();
    assert!(
        format!("{cap_err:#}").contains("limit:"),
        "unexpected error: {cap_err:#}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn unauthorized_client_rejected_at_handshake_and_allowed_after_bootstrap() {
    let server_key = SecretKey::generate();
    let client_key = SecretKey::generate();
    let other_allowed = SecretKey::generate().public();

    let allowed = AuthorizedClients::from_ids([other_allowed]);
    let listener = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key,
                authorized_clients: allowed,
            },
        )
        .unwrap(),
    );
    let connect_ep = quic_connect_endpoint_for(&listener);
    let client_ep =
        QuicClientEndpoint::new(client_key.clone(), QuicRelaySetting::Disabled, false).unwrap();

    // Unauthorized client must be rejected during TLS 1.3 handshake before any
    // connection is surfaced by `listener.accept()`. In TLS 1.3 over QUIC, the
    // client may complete its half of the handshake before receiving the
    // server's CONNECTION_CLOSE(403, "unauthorized"), so either `connect()` or
    // the immediate first read on Stream 0 must report rejection.
    let accept_rx = spawn_accept_one(Arc::clone(&listener));
    let reject_msg =
        match client_ep.connect(&connect_ep, b"unauthorized-probe", Duration::from_secs(5)) {
            Err(err) => format!("{err:#}"),
            Ok(mut conn) => {
                conn.primary
                    .read
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut byte = [0u8; 1];
                let read_err = conn.primary.read.read(&mut byte).expect_err(
                    "unauthorized client must be closed by server with 403 unauthorized",
                );
                format!("{read_err}")
            },
        };
    assert!(
        reject_msg.contains("unauthorized")
            || reject_msg.contains("403")
            || reject_msg.contains("handshake")
            || reject_msg.contains("closed"),
        "unexpected unauthorized rejection error: {reject_msg}"
    );
    assert!(
        accept_rx.recv_timeout(Duration::from_millis(200)).is_err(),
        "server must never yield an unauthorized connection from accept()"
    );

    // One-shot bootstrap authorizes the client dynamically.
    let bootstrap = listener
        .bootstrap_handle()
        .authorize_bootstrap(&format_endpoint_id(client_key.public()), Some(60))
        .unwrap();
    assert_eq!(
        bootstrap.endpoint_id,
        format_endpoint_id(listener.endpoint_id())
    );
    assert_eq!(bootstrap.expires_in_s, 60);

    let client_conn = client_ep
        .connect(&connect_ep, b"authorized-hello", Duration::from_secs(5))
        .unwrap();
    let mut server_conn = accept_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("server accept channel open")
        .expect("server accepted authorized client");

    let mut buf = [0u8; 16];
    server_conn.primary.read.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"authorized-hello");

    client_conn
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    server_conn
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    listener.close_handle().close();
}

#[test]
#[cfg_attr(miri, ignore)]
fn three_stream_multiplexing_and_hol_independence() {
    let server_key = SecretKey::generate();
    let client_key = SecretKey::generate();
    let allowed = AuthorizedClients::from_ids([client_key.public()]);
    let listener = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key,
                authorized_clients: allowed,
            },
        )
        .unwrap(),
    );
    let connect_ep = quic_connect_endpoint_for(&listener);
    let client_ep = QuicClientEndpoint::new(client_key, QuicRelaySetting::Disabled, false).unwrap();

    let accept_rx = spawn_accept_one(Arc::clone(&listener));
    let mut client_conn = client_ep
        .connect(&connect_ep, b"init", Duration::from_secs(5))
        .unwrap();
    let mut server_conn = accept_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();

    let mut init_buf = [0u8; 4];
    server_conn.primary.read.read_exact(&mut init_buf).unwrap();
    assert_eq!(&init_buf, b"init");

    // Saturate Stream 2 (Bulk) beyond its 8 MiB per-stream receive window
    // without reading from `server_conn.bulk.read`, proving the bulk writer
    // genuinely stalls on Stream 2's flow control while Stream 1 (Interactive)
    // and Stream 0 (Primary) stay completely unblocked.
    const BULK_BYTES: usize = 10 * 1024 * 1024;
    let bulk_payload: Vec<u8> = (0..BULK_BYTES).map(|i| (i % 251) as u8).collect();
    let bulk_expected = bulk_payload.clone();
    let mut client_bulk_write = client_conn.bulk.write;
    let (bulk_started_tx, bulk_started_rx) = mpsc::channel();
    let (bulk_done_tx, bulk_done_rx) = mpsc::channel();
    let bulk_writer = thread::spawn(move || {
        let _ = bulk_started_tx.send(());
        let res = client_bulk_write
            .write_all(&bulk_payload)
            .and_then(|()| client_bulk_write.flush());
        let _ = bulk_done_tx.send(res);
    });
    bulk_started_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap();

    // Give the bulk writer time to fill Stream 2's 8 MiB receive window and block.
    thread::sleep(Duration::from_millis(100));
    assert!(
        bulk_done_rx.try_recv().is_err(),
        "10 MiB bulk write should block on 8 MiB stream receive window before server reads bulk"
    );

    // While Stream 2 is completely stalled, roundtrip 20 interactive messages
    // on Stream 1 and primary messages on Stream 0.
    let interactive_start = Instant::now();
    for seq in 0u32..20 {
        let msg = seq.to_le_bytes();
        client_conn.interactive.write.write_all(&msg).unwrap();
        client_conn.interactive.write.flush().unwrap();
        let mut rx = [0u8; 4];
        server_conn.interactive.read.read_exact(&mut rx).unwrap();
        assert_eq!(rx, msg);

        server_conn.interactive.write.write_all(&msg).unwrap();
        server_conn.interactive.write.flush().unwrap();
        let mut ack = [0u8; 4];
        client_conn.interactive.read.read_exact(&mut ack).unwrap();
        assert_eq!(ack, msg);
    }
    assert!(
        interactive_start.elapsed() < Duration::from_secs(2),
        "Stream 1 interactive roundtrips took too long while Stream 2 was stalled: {:?}",
        interactive_start.elapsed()
    );

    client_conn.primary.write.write_all(b"frame-ok").unwrap();
    client_conn.primary.write.flush().unwrap();
    let mut primary_rx = [0u8; 8];
    server_conn
        .primary
        .read
        .read_exact(&mut primary_rx)
        .unwrap();
    assert_eq!(&primary_rx, b"frame-ok");

    // Now drain Stream 2 on the server and verify every byte arrived intact.
    let mut received_bulk = vec![0u8; BULK_BYTES];
    server_conn
        .bulk
        .read
        .read_exact(&mut received_bulk)
        .unwrap();
    assert_eq!(received_bulk, bulk_expected);
    bulk_done_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    bulk_writer.join().unwrap();

    client_conn
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    server_conn
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    listener.close_handle().close();
}

#[test]
#[cfg_attr(miri, ignore)]
fn zero_rtt_reconnect_and_server_restart_fallback() {
    let server_key = SecretKey::generate();
    let client_key = SecretKey::generate();
    let allowed = AuthorizedClients::from_ids([client_key.public()]);

    let listener1 = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key.clone(),
                authorized_clients: allowed.clone(),
            },
        )
        .unwrap(),
    );
    let connect_ep1 = quic_connect_endpoint_for(&listener1);
    let client_ep = QuicClientEndpoint::new(client_key, QuicRelaySetting::Disabled, false).unwrap();

    // 1. First connection is 1-RTT and populates the client's TLS ticket cache.
    let accept1 = spawn_accept_one(Arc::clone(&listener1));
    let mut conn1 = client_ep
        .connect(&connect_ep1, b"first-1rtt", Duration::from_secs(5))
        .unwrap();
    assert!(!conn1.used_0rtt, "initial QUIC connection must be 1-RTT");
    let mut srv1 = accept1
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut buf1 = [0u8; 10];
    srv1.primary.read.read_exact(&mut buf1).unwrap();
    assert_eq!(&buf1, b"first-1rtt");
    // Exchange one reply so NewSessionTicket frames are delivered before close.
    srv1.primary.write.write_all(b"ticket-ok").unwrap();
    srv1.primary.write.flush().unwrap();
    let mut ack1 = [0u8; 9];
    conn1.primary.read.read_exact(&mut ack1).unwrap();
    assert_eq!(&ack1, b"ticket-ok");
    conn1.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    srv1.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    drop(conn1);
    drop(srv1);

    // 2. Second connection reusing the same `QuicClientEndpoint` must use 0-RTT!
    let accept2 = spawn_accept_one(Arc::clone(&listener1));
    let mut conn2 = client_ep
        .connect(&connect_ep1, b"second-0rtt", Duration::from_secs(5))
        .unwrap();
    assert!(
        conn2.used_0rtt,
        "reconnecting with persistent QuicClientEndpoint must succeed via 0-RTT"
    );
    let mut srv2 = accept2
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut buf2 = [0u8; 11];
    srv2.primary.read.read_exact(&mut buf2).unwrap();
    assert_eq!(&buf2, b"second-0rtt");
    srv2.interactive.write.write_all(b"pong").unwrap();
    srv2.interactive.write.flush().unwrap();
    let mut ack2 = [0u8; 4];
    conn2.interactive.read.read_exact(&mut ack2).unwrap();
    assert_eq!(&ack2, b"pong");
    conn2.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    srv2.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    drop(conn2);
    drop(srv2);
    listener1.close_handle().close();
    drop(listener1);

    // 3. Restart the server with the SAME Ed25519 identity keypair (fresh TLS
    //    session ticket encryption key): 0-RTT is rejected by the new server
    //    and the client must gracefully fall back to 1-RTT without losing its
    //    initial handshake payload.
    let listener2 = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key,
                authorized_clients: allowed,
            },
        )
        .unwrap(),
    );
    let connect_ep2 = quic_connect_endpoint_for(&listener2);
    let accept3 = spawn_accept_one(Arc::clone(&listener2));
    let mut conn3 = client_ep
        .connect(&connect_ep2, b"after-restart", Duration::from_secs(5))
        .unwrap();
    assert!(
        !conn3.used_0rtt,
        "reconnecting after server restart must fall back to 1-RTT cleanly"
    );
    let mut srv3 = accept3
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut buf3 = [0u8; 13];
    srv3.primary.read.read_exact(&mut buf3).unwrap();
    assert_eq!(&buf3, b"after-restart");
    srv3.primary.write.write_all(b"ok").unwrap();
    srv3.primary.write.flush().unwrap();
    let mut ack3 = [0u8; 2];
    conn3.primary.read.read_exact(&mut ack3).unwrap();
    assert_eq!(&ack3, b"ok");

    conn3.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    srv3.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    listener2.close_handle().close();
}

#[test]
#[cfg_attr(miri, ignore)]
fn zero_rtt_handshake_race_during_lane_open_does_not_deadlock() {
    let server_key = SecretKey::generate();
    let client_key = SecretKey::generate();
    let allowed = AuthorizedClients::from_ids([client_key.public()]);

    let listener1 = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key.clone(),
                authorized_clients: allowed.clone(),
            },
        )
        .unwrap(),
    );
    let connect_ep1 = quic_connect_endpoint_for(&listener1);
    let client_ep = QuicClientEndpoint::new(client_key, QuicRelaySetting::Disabled, false).unwrap();

    // Populate the client's TLS session ticket cache.
    let accept1 = spawn_accept_one(Arc::clone(&listener1));
    let mut conn1 = client_ep
        .connect(&connect_ep1, b"seed-ticket", Duration::from_secs(5))
        .unwrap();
    let mut srv1 = accept1
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut buf = [0u8; 11];
    srv1.primary.read.read_exact(&mut buf).unwrap();
    srv1.primary.write.write_all(b"ok").unwrap();
    srv1.primary.write.flush().unwrap();
    let mut ack = [0u8; 2];
    conn1.primary.read.read_exact(&mut ack).unwrap();
    conn1.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    srv1.close_handle.close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    drop(conn1);
    drop(srv1);

    // Case 1: 0-RTT accepted between stream 0 and stream 1 (`(true, false, ..)`).
    let accept_mid_ok = spawn_accept_one(Arc::clone(&listener1));
    let remote1 = QuicClientEndpoint::build_remote_addr(&connect_ep1).unwrap();
    let conn_mid_ok = client_ep.runtime.handle().block_on(async {
        tokio::time::timeout(Duration::from_secs(5), async {
            let connecting = client_ep
                .endpoint
                .connect_with_opts(remote1, WPRS_QUIC_ALPN, ConnectOptions::new())
                .await
                .unwrap();
            let zrtt = connecting.into_0rtt().expect("cached ticket enables 0-RTT");
            let first = zrtt.open_bi().await.unwrap();
            // Wait for the handshake to complete before opening stream 1.
            let _ = zrtt.handshake_completed().await.unwrap();
            let (early_0rtt, first_1rtt) = if first.1.is_0rtt() {
                let second = zrtt.open_bi().await.unwrap();
                assert!(!second.1.is_0rtt());
                (vec![first], Some(second))
            } else {
                (Vec::new(), Some(first))
            };
            let (conn, lanes, used_0rtt) =
                finish_0rtt_client_lanes(zrtt, early_0rtt, first_1rtt, b"accepted-mid-open")
                    .await
                    .unwrap();
            assert!(used_0rtt);
            into_multi_stream_connection(conn, lanes, Arc::clone(&client_ep.runtime), used_0rtt)
        })
        .await
        .unwrap()
    });
    let mut srv_mid_ok = accept_mid_ok
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut msg = [0u8; 17];
    srv_mid_ok.primary.read.read_exact(&mut msg).unwrap();
    assert_eq!(&msg, b"accepted-mid-open");
    conn_mid_ok
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    srv_mid_ok
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    drop(conn_mid_ok);
    drop(srv_mid_ok);
    listener1.close_handle().close();
    drop(listener1);

    // Restart server with the same Ed25519 identity so 0-RTT is rejected.
    let listener2 = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key,
                authorized_clients: allowed,
            },
        )
        .unwrap(),
    );
    let connect_ep2 = quic_connect_endpoint_for(&listener2);
    let remote2 = QuicClientEndpoint::build_remote_addr(&connect_ep2).unwrap();

    // Case 2: 0-RTT already rejected before stream 0 (`(false, false, false)`).
    let accept_all_1rtt = spawn_accept_one(Arc::clone(&listener2));
    let mut conn_all_1rtt = client_ep.runtime.handle().block_on(async {
        tokio::time::timeout(Duration::from_secs(5), async {
            let connecting = client_ep
                .endpoint
                .connect_with_opts(remote2.clone(), WPRS_QUIC_ALPN, ConnectOptions::new())
                .await
                .unwrap();
            let zrtt = connecting.into_0rtt().expect("cached ticket enables 0-RTT");
            let _ = zrtt.handshake_completed().await.unwrap();
            let (conn, lanes, used_0rtt) =
                establish_0rtt_client_lanes(zrtt, b"after-restart-all-1rtt")
                    .await
                    .unwrap();
            assert!(!used_0rtt);
            into_multi_stream_connection(conn, lanes, Arc::clone(&client_ep.runtime), used_0rtt)
        })
        .await
        .unwrap()
    });
    let mut srv_all_1rtt = accept_all_1rtt
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut msg2 = [0u8; 22];
    srv_all_1rtt.primary.read.read_exact(&mut msg2).unwrap();
    assert_eq!(&msg2, b"after-restart-all-1rtt");
    srv_all_1rtt.interactive.write.write_all(b"pong").unwrap();
    srv_all_1rtt.interactive.write.flush().unwrap();
    let mut pong = [0u8; 4];
    conn_all_1rtt
        .interactive
        .read
        .read_exact(&mut pong)
        .unwrap();
    assert_eq!(&pong, b"pong");
    conn_all_1rtt
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    srv_all_1rtt
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    drop(conn_all_1rtt);
    drop(srv_all_1rtt);

    // Case 3: 0-RTT rejected between stream 0 and stream 1 (`(true, false, ..)`).
    // Re-seed a ticket against `listener2`, then restart onto `listener3` so
    // the client opens a genuine 0-RTT stream 0 before the rejection lands.
    let accept_seed2 = spawn_accept_one(Arc::clone(&listener2));
    let mut conn_seed2 = client_ep
        .connect(&connect_ep2, b"seed2", Duration::from_secs(5))
        .unwrap();
    let mut srv_seed2 = accept_seed2
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut b5 = [0u8; 5];
    srv_seed2.primary.read.read_exact(&mut b5).unwrap();
    srv_seed2.primary.write.write_all(b"ok").unwrap();
    srv_seed2.primary.write.flush().unwrap();
    conn_seed2.primary.read.read_exact(&mut ack).unwrap();
    conn_seed2
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    srv_seed2
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"bye");
    drop(conn_seed2);
    drop(srv_seed2);
    let server_key3 = listener2.endpoint.secret_key().clone();
    let allowed3 = listener2.bootstrap.authorized_clients.clone();
    listener2.close_handle().close();
    drop(listener2);

    let listener3 = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key3,
                authorized_clients: allowed3,
            },
        )
        .unwrap(),
    );
    let connect_ep3 = quic_connect_endpoint_for(&listener3);
    let remote3 = QuicClientEndpoint::build_remote_addr(&connect_ep3).unwrap();
    let accept_mid_rej = spawn_accept_one(Arc::clone(&listener3));
    let mut conn_mid_rej = client_ep.runtime.handle().block_on(async {
        tokio::time::timeout(Duration::from_secs(5), async {
            let connecting = client_ep
                .endpoint
                .connect_with_opts(remote3, WPRS_QUIC_ALPN, ConnectOptions::new())
                .await
                .unwrap();
            let zrtt = connecting.into_0rtt().expect("cached ticket enables 0-RTT");
            let first = zrtt.open_bi().await.unwrap();
            let _ = zrtt.handshake_completed().await.unwrap();
            let (early_0rtt, first_1rtt) = if first.1.is_0rtt() {
                let second = zrtt.open_bi().await.unwrap();
                assert!(!second.1.is_0rtt());
                (vec![first], Some(second))
            } else {
                (Vec::new(), Some(first))
            };
            let (conn, lanes, used_0rtt) =
                finish_0rtt_client_lanes(zrtt, early_0rtt, first_1rtt, b"after-restart-mid-open")
                    .await
                    .unwrap();
            assert!(!used_0rtt);
            into_multi_stream_connection(conn, lanes, Arc::clone(&client_ep.runtime), used_0rtt)
        })
        .await
        .unwrap()
    });
    let mut srv_mid_rej = accept_mid_rej
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    let mut msg3 = [0u8; 22];
    srv_mid_rej.primary.read.read_exact(&mut msg3).unwrap();
    assert_eq!(&msg3, b"after-restart-mid-open");
    srv_mid_rej.bulk.write.write_all(b"bulk").unwrap();
    srv_mid_rej.bulk.write.flush().unwrap();
    let mut bulk = [0u8; 4];
    conn_mid_rej.bulk.read.read_exact(&mut bulk).unwrap();
    assert_eq!(&bulk, b"bulk");

    conn_mid_rej
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    srv_mid_rej
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    listener3.close_handle().close();
}

#[test]
#[cfg_attr(miri, ignore)]
fn connection_migration_network_change_continuity() {
    let server_key = SecretKey::generate();
    let client_key = SecretKey::generate();
    let allowed = AuthorizedClients::from_ids([client_key.public()]);
    let listener = Arc::new(
        QuicListener::bind(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key,
                authorized_clients: allowed,
            },
        )
        .unwrap(),
    );
    let connect_ep = quic_connect_endpoint_for(&listener);
    let client_ep = QuicClientEndpoint::new(client_key, QuicRelaySetting::Disabled, false).unwrap();

    let accept_rx = spawn_accept_one(Arc::clone(&listener));
    let mut client_conn = client_ep
        .connect(&connect_ep, b"pre-mig", Duration::from_secs(5))
        .unwrap();
    let mut server_conn = accept_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();

    let mut pre_buf = [0u8; 7];
    server_conn.primary.read.read_exact(&mut pre_buf).unwrap();
    assert_eq!(&pre_buf, b"pre-mig");

    // Trigger interface-switch migration notifications on both endpoints.
    client_ep.network_change();
    listener.network_change();

    // Verify all 3 streams continue exchanging data seamlessly without drop.
    client_conn.primary.write.write_all(b"post-0").unwrap();
    client_conn.primary.write.flush().unwrap();
    client_conn.interactive.write.write_all(b"post-1").unwrap();
    client_conn.interactive.write.flush().unwrap();
    client_conn.bulk.write.write_all(b"post-2").unwrap();
    client_conn.bulk.write.flush().unwrap();

    let mut b0 = [0u8; 6];
    let mut b1 = [0u8; 6];
    let mut b2 = [0u8; 6];
    server_conn.primary.read.read_exact(&mut b0).unwrap();
    server_conn.interactive.read.read_exact(&mut b1).unwrap();
    server_conn.bulk.read.read_exact(&mut b2).unwrap();
    assert_eq!(&b0, b"post-0");
    assert_eq!(&b1, b"post-1");
    assert_eq!(&b2, b"post-2");

    server_conn.interactive.write.write_all(b"alive").unwrap();
    server_conn.interactive.write.flush().unwrap();
    let mut alive = [0u8; 5];
    client_conn.interactive.read.read_exact(&mut alive).unwrap();
    assert_eq!(&alive, b"alive");

    client_conn
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    server_conn
        .close_handle
        .close(MULTI_STREAM_CLOSE_NORMAL, b"done");
    listener.close_handle().close();
}

#[test]
#[cfg_attr(miri, ignore)]
fn fallback_socket_succeeds_when_quic_udp_is_blocked() {
    let tmp = TestTempDir::new("fallback");
    let unix_sock = tmp.path().join("fallback.sock");
    let fallback_ep = TransportEndpoint::Unix(unix_sock);
    let (listener, _guard) =
        TransportListener::bind(&fallback_ep, &TransportBindOptions::default()).unwrap();
    let server: Serializer<Request, Event> =
        Serializer::new_server_from_transport_listener(listener, ServerOptions::default()).unwrap();

    // Hold a local UDP socket open without answering packets to simulate a
    // firewall silently dropping UDP/QUIC traffic.
    let blackhole_udp = UdpSocket::bind("127.0.0.1:0").unwrap();
    let blocked_addr = blackhole_udp.local_addr().unwrap();
    let fake_server_id = format_endpoint_id(SecretKey::generate().public());
    let blocked_quic = TransportEndpoint::Quic(
        QuicEndpoint::connect(
            &fake_server_id,
            vec![QuicHostPort {
                host: blocked_addr.ip().to_string(),
                port: blocked_addr.port(),
            }],
        )
        .unwrap(),
    );

    let client_ep: Arc<dyn MultiStreamDialer> =
        QuicClientEndpoint::new(SecretKey::generate(), QuicRelaySetting::Disabled, false).unwrap();
    let (client, active_ep) = connect_client_with_fallback(
        &blocked_quic,
        Some(&fallback_ep),
        TransportConnectOptions::default(),
        Some(&client_ep),
        ClientConnectOptions::default(),
    )
    .expect("client must automatically fall back to Unix socket when UDP is blackholed");

    assert_eq!(active_ep, fallback_ep);
    assert_eq!(client.transport_kind(), Some("unix"));
    assert!(!client.used_0rtt());
    assert!(client.other_end_connected());

    // Non-transport handshake rejection (e.g. AlreadyConnected with --no-force)
    // must NOT be masked by fallback.
    let second_err = connect_client_with_fallback(
        &fallback_ep,
        Some(&fallback_ep),
        TransportConnectOptions::default(),
        None,
        ClientConnectOptions {
            force: false,
            ..ClientConnectOptions::default()
        },
    )
    .err()
    .unwrap();
    assert_eq!(second_err, DisconnectReason::AlreadyConnected);

    drop(client);
    drop(server);
    drop(blackhole_udp);
}

#[test]
fn test_quic_crypto_provider_prefers_x25519mlkem768_and_transport_tuning() {
    let provider = quic_crypto_provider();
    assert_eq!(
        provider.kx_groups.first().map(|g| g.name()),
        Some(rustls::NamedGroup::X25519MLKEM768),
        "aws-lc-rs provider must prefer hybrid post-quantum X25519MLKEM768 first"
    );
    assert!(
        provider
            .cipher_suites
            .iter()
            .any(|cs| cs.version() == &rustls::version::TLS13),
        "provider must include TLS 1.3 cipher suites"
    );
    // Verify TLS 1.3-only config construction succeeds with this provider.
    rustls::ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("TLS 1.3-only rustls builder must accept aws-lc-rs provider");

    let disabled_nr = build_net_report_config(false);
    assert!(!disabled_nr.captive_portal_check);
    assert!(!disabled_nr.https_probes);

    let enabled_nr = build_net_report_config(true);
    assert!(!enabled_nr.captive_portal_check);
    assert!(enabled_nr.https_probes);

    let server_cfg = build_transport_config(true);
    let client_cfg = build_transport_config(false);
    assert!(!format!("{server_cfg:?}").is_empty());
    assert!(!format!("{client_cfg:?}").is_empty());
}

#[test]
fn test_quic_path_stats_to_link_stats_ceiling_and_congestion_deltas() {
    let mut prev = None;
    let p0 = PathId::from(0u32);
    let p1 = PathId::from(1u32);

    let mut s = PathStats::default();
    s.rtt = Duration::from_millis(12);
    s.bandwidth_estimate = Some(120_000_000);
    s.congestion_events = 2;
    s.lost_packets = 5;
    s.lost_plpmtud_probes = 1;
    let first = path_stats_to_link_stats(p0, &s, &mut prev);
    assert_eq!(first.rtt, Some(Duration::from_millis(12)));
    assert_eq!(first.delivery_rate_bps, None);
    assert_eq!(first.bandwidth_ceiling_bps, Some(120_000_000));
    assert!(!first.congestion_signal);

    // PLPMTUD probe loss alone does not trigger congestion backoff.
    s.lost_packets = 6;
    s.lost_plpmtud_probes = 2;
    assert!(!path_stats_to_link_stats(p0, &s, &mut prev).congestion_signal);

    // Non-probe loss triggers congestion signal once, then clears on next steady poll.
    s.lost_packets = 7;
    assert!(path_stats_to_link_stats(p0, &s, &mut prev).congestion_signal);
    assert!(!path_stats_to_link_stats(p0, &s, &mut prev).congestion_signal);

    // Congestion event triggers congestion signal.
    s.congestion_events = 3;
    assert!(path_stats_to_link_stats(p0, &s, &mut prev).congestion_signal);

    // Path migration resets baseline instead of reporting spurious delta.
    let migrated = path_stats_to_link_stats(p1, &s, &mut prev);
    assert!(!migrated.congestion_signal);
}

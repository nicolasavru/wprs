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

use std::collections::VecDeque;
use std::io;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::net::Shutdown;
use std::net::SocketAddr;
use std::net::SocketAddrV4;
use std::net::SocketAddrV6;
use std::net::TcpListener;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use smithay::reexports::calloop::EventLoop;

use super::*;

struct ScriptedWriter {
    steps: VecDeque<io::Result<usize>>,
    written: Vec<u8>,
}

impl ScriptedWriter {
    fn new(steps: impl IntoIterator<Item = io::Result<usize>>) -> Self {
        Self {
            steps: steps.into_iter().collect(),
            written: Vec::new(),
        }
    }
}

impl Write for ScriptedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self.steps.pop_front() {
            Some(Ok(n)) => {
                let take = n.min(buf.len());
                self.written.extend_from_slice(&buf[..take]);
                Ok(take)
            },
            Some(Err(err)) => Err(err),
            None => Err(io::Error::from(ErrorKind::WouldBlock)),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn dial_addrs_validation_and_ordering() {
    assert!(LoopbackDialAddrs::new(None, None).is_err());
    assert!(LoopbackDialAddrs::new(Some(Ipv4Addr::new(192, 0, 2, 1)), None).is_err());
    assert!(
        LoopbackDialAddrs::new(
            Some(Ipv4Addr::LOCALHOST),
            Some(Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1)),
        )
        .is_err()
    );

    let dual = LoopbackDialAddrs::DEFAULT;
    let v4_first = dual.plan(8080, false);
    assert_eq!(
        v4_first.first,
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 8080))
    );
    assert_eq!(
        v4_first.second,
        Some(SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::LOCALHOST,
            8080,
            0,
            0
        )))
    );

    let v6_first = dual.plan(8080, true);
    assert_eq!(
        v6_first.first,
        SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 8080, 0, 0))
    );
    assert_eq!(
        v6_first.second,
        Some(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 8080)))
    );

    let v4_only = LoopbackDialAddrs::new(Some(Ipv4Addr::new(127, 0, 0, 2)), None).unwrap();
    let plan = v4_only.plan(9090, true);
    assert_eq!(
        plan.first,
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 2), 9090))
    );
    assert_eq!(plan.second, None);

    let v6_only = LoopbackDialAddrs::new(None, Some(Ipv6Addr::LOCALHOST)).unwrap();
    let plan = v6_only.plan(9091, false);
    assert_eq!(
        plan.first,
        SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 9091, 0, 0))
    );
    assert_eq!(plan.second, None);
}

#[test]
fn write_queue_caps_partial_writes_and_half_close() {
    let mut queue = LoopbackWriteQueue::new(64);
    assert!(!queue.has_pending_work());

    assert_eq!(
        queue.push_chunk(vec![0u8; MAX_LOOPBACK_CHUNK_BYTES + 1]),
        Err(WriteQueueError::ChunkTooLarge)
    );
    assert_eq!(
        queue.push_chunk(vec![0u8; 65]),
        Err(WriteQueueError::BufferOverflow)
    );

    queue.push_chunk(b"hello ".to_vec()).unwrap();
    queue.push_chunk(b"world!".to_vec()).unwrap();
    assert_eq!(queue.queued_bytes(), 12);
    assert!(queue.has_pending_work());

    let mut writer = ScriptedWriter::new([
        Err(io::Error::from(ErrorKind::Interrupted)),
        Ok(3),
        Err(io::Error::from(ErrorKind::WouldBlock)),
    ]);
    assert_eq!(
        queue.drain(&mut writer, 1024),
        WriteDrainResult::Pending {
            made_progress: true
        }
    );
    assert_eq!(writer.written, b"hel");
    assert_eq!(queue.queued_bytes(), 9);

    queue.mark_write_eof();
    assert_eq!(
        queue.push_chunk(b"late".to_vec()),
        Err(WriteQueueError::DataAfterEof)
    );

    // Budget caps how many bytes are written in a single step across chunks
    // ("lo " = 3 bytes, then 1 byte from "world!").
    let mut writer2 = ScriptedWriter::new([Ok(3), Ok(1), Ok(5)]);
    assert_eq!(
        queue.drain(&mut writer2, 4),
        WriteDrainResult::Pending {
            made_progress: true
        }
    );
    assert_eq!(writer2.written, b"lo w");
    assert_eq!(queue.queued_bytes(), 5);

    // Draining the tail triggers NeedsShutdownWrite once.
    assert_eq!(
        queue.drain(&mut writer2, 1024),
        WriteDrainResult::NeedsShutdownWrite {
            made_progress: true
        }
    );
    assert_eq!(writer2.written, b"lo world!");
    assert_eq!(queue.queued_bytes(), 0);
    assert!(queue.has_pending_work());

    queue.mark_shutdown_sent();
    assert!(queue.is_shutdown_sent());
    assert!(!queue.has_pending_work());
    assert_eq!(
        queue.drain(&mut writer2, 1024),
        WriteDrainResult::Drained {
            made_progress: false
        }
    );
}

#[test]
fn forward_lifecycle_oauth_ttl_and_post_complete_grace() {
    let timing = LoopbackTimingConfig {
        oauth_ttl: Duration::from_secs(300),
        oauth_post_complete_grace: Duration::from_secs(5),
        direct_idle_ttl: Duration::from_secs(120),
        direct_max_ttl: Duration::from_secs(600),
        connect_timeout: Duration::from_secs(5),
    };
    let t0 = Instant::now();
    let mut lc = ForwardLifecycle::new(LoopbackKind::OAuthRedirect, t0, timing);
    assert_eq!(lc.effective_deadline(), t0 + Duration::from_secs(300));
    assert!(!lc.is_expired(t0 + Duration::from_secs(299)));
    assert!(lc.is_expired(t0 + Duration::from_secs(300)));

    // Open two concurrent connections; closing the first does NOT tighten TTL.
    let t1 = t0 + Duration::from_secs(10);
    lc.on_conn_opened(t1, timing);
    lc.on_conn_opened(t1 + Duration::from_secs(1), timing);
    lc.on_conn_closed(t1 + Duration::from_secs(2), timing);
    assert_eq!(lc.active_conns(), 1);
    assert_eq!(lc.effective_deadline(), t0 + Duration::from_secs(300));

    // Closing the last active connection tightens deadline to +5s grace.
    let t2 = t0 + Duration::from_secs(20);
    lc.on_conn_closed(t2, timing);
    assert_eq!(lc.active_conns(), 0);
    assert_eq!(lc.effective_deadline(), t2 + Duration::from_secs(5));
    assert!(!lc.is_expired(t2 + Duration::from_secs(4)));
    assert!(lc.is_expired(t2 + Duration::from_secs(5)));

    // Refreshing with a new OAuth request restores full oauth_ttl.
    let t3 = t2 + Duration::from_secs(2);
    lc.refresh(LoopbackKind::OAuthRedirect, t3, timing);
    assert_eq!(lc.effective_deadline(), t3 + Duration::from_secs(300));
}

#[test]
fn forward_lifecycle_direct_idle_refresh_and_hard_cap() {
    let timing = LoopbackTimingConfig {
        oauth_ttl: Duration::from_secs(300),
        oauth_post_complete_grace: Duration::from_secs(5),
        direct_idle_ttl: Duration::from_secs(100),
        direct_max_ttl: Duration::from_secs(250),
        connect_timeout: Duration::from_secs(5),
    };
    let t0 = Instant::now();
    let mut lc = ForwardLifecycle::new(LoopbackKind::Direct, t0, timing);
    assert_eq!(lc.effective_deadline(), t0 + Duration::from_secs(100));

    // Activity pushes idle deadline forward...
    lc.on_conn_opened(t0 + Duration::from_secs(80), timing);
    assert_eq!(lc.effective_deadline(), t0 + Duration::from_secs(180));

    // ...but never past hard_deadline.
    lc.on_conn_activity(t0 + Duration::from_secs(200), timing);
    assert_eq!(lc.effective_deadline(), t0 + Duration::from_secs(250));
    assert!(lc.is_expired(t0 + Duration::from_secs(250)));

    // Upgrading an OAuth forward to Direct extends to direct TTLs.
    let mut oauth = ForwardLifecycle::new(LoopbackKind::OAuthRedirect, t0, timing);
    oauth.refresh(LoopbackKind::Direct, t0 + Duration::from_secs(10), timing);
    assert_eq!(oauth.effective_deadline(), t0 + Duration::from_secs(110));
}

#[test]
fn server_auth_table_caps_pending_confirm_revoke_and_expiry() {
    let timing = LoopbackTimingConfig {
        oauth_ttl: Duration::from_secs(60),
        oauth_post_complete_grace: Duration::from_secs(5),
        direct_idle_ttl: Duration::from_secs(60),
        direct_max_ttl: Duration::from_secs(120),
        connect_timeout: Duration::from_secs(5),
    };
    let t0 = Instant::now();
    let mut table = ServerAuthTable::default();

    let priv_target = LoopbackTarget {
        port: 80,
        host_kind: LoopbackHostKind::Ipv4,
        kind: LoopbackKind::Direct,
    };
    assert!(table.authorize_pending(priv_target, t0, timing).is_err());

    // Overlapping pending requests on the same port: revoking one leaves the
    // second pending intact; revoking the last removes the port.
    let target = |port| LoopbackTarget {
        port,
        host_kind: LoopbackHostKind::Localhost,
        kind: LoopbackKind::OAuthRedirect,
    };
    table.authorize_pending(target(8080), t0, timing).unwrap();
    table.authorize_pending(target(8080), t0, timing).unwrap();
    assert!(!table.revoke_pending_if_unused(8080));
    assert!(table.is_authorized(8080));
    assert!(table.revoke_pending_if_unused(8080));
    assert!(!table.is_authorized(8080));

    // Confirming a pending request prevents a later failed request from revoking.
    table.authorize_pending(target(8081), t0, timing).unwrap();
    table.confirm_pending(8081);
    table.authorize_pending(target(8081), t0, timing).unwrap();
    assert!(!table.revoke_pending_if_unused(8081));
    assert!(table.is_authorized(8081));

    // Fill up to MAX_ACTIVE_LOOPBACK_FORWARDS; the next distinct port fails.
    for idx in 1..MAX_ACTIVE_LOOPBACK_FORWARDS {
        let port = 8081 + idx as u16;
        table.authorize_confirmed(target(port), t0, timing).unwrap();
    }
    assert_eq!(table.len(), MAX_ACTIVE_LOOPBACK_FORWARDS);
    assert!(table.authorize_confirmed(target(9999), t0, timing).is_err());

    // Enforce MAX_CONNS_PER_LOOPBACK_FORWARD.
    for _ in 0..MAX_CONNS_PER_LOOPBACK_FORWARD {
        assert!(table.can_accept_conn(8081, t0));
        table.on_conn_opened(8081, t0, timing);
    }
    assert!(!table.can_accept_conn(8081, t0));

    // All ports expire after oauth_ttl.
    let expired = table.take_expired_ports(t0 + Duration::from_secs(60));
    assert_eq!(expired.len(), MAX_ACTIVE_LOOPBACK_FORWARDS);
    assert_eq!(table.len(), 0);
}

struct RelayHarness {
    client: ClientLoopbackForwarder<Self>,
    server: ServerLoopbackForwarder<Self>,
    to_server: VecDeque<Event>,
    to_client: VecDeque<Request>,
    observed_event_chunks: Vec<usize>,
    observed_request_chunks: Vec<usize>,
}

impl RelayHarness {
    fn new(
        lh: LoopHandle<'static, Self>,
        timing: LoopbackTimingConfig,
        dial_addrs: LoopbackDialAddrs,
    ) -> Self {
        Self {
            client: ClientLoopbackForwarder::with_timing(lh.clone(), timing),
            server: ServerLoopbackForwarder::with_config(lh, timing, dial_addrs),
            to_server: VecDeque::new(),
            to_client: VecDeque::new(),
            observed_event_chunks: Vec::new(),
            observed_request_chunks: Vec::new(),
        }
    }

    fn pump_queues(&mut self) -> bool {
        let mut progressed = false;
        let now = Instant::now();
        while let Some(ev) = self.to_server.pop_front() {
            progressed = true;
            if let Event::LoopbackData { data, .. } = &ev {
                self.observed_event_chunks.push(data.len());
            }
            let to_client = &mut self.to_client;
            let mut send = |req: Request| {
                to_client.push_back(req);
                true
            };
            match ev {
                Event::LoopbackOpen {
                    conn_id,
                    port,
                    prefer_ipv6,
                } => self
                    .server
                    .handle_open(conn_id, port, prefer_ipv6, now, &mut send),
                Event::LoopbackData { conn_id, data } => {
                    self.server.handle_data(conn_id, data, now, &mut send);
                },
                Event::LoopbackClose { conn_id, write_eof } => {
                    self.server.handle_close(conn_id, write_eof, now, &mut send);
                },
                other => panic!("unexpected event in loopback harness: {other:?}"),
            }
        }
        while let Some(req) = self.to_client.pop_front() {
            progressed = true;
            if let Request::LoopbackData { data, .. } = &req {
                self.observed_request_chunks.push(data.len());
            }
            let to_server = &mut self.to_server;
            let mut send = |ev: Event| {
                to_server.push_back(ev);
                true
            };
            match req {
                Request::LoopbackData { conn_id, data } => {
                    self.client.handle_data(conn_id, data, now, &mut send);
                },
                Request::LoopbackClose { conn_id, write_eof } => {
                    self.client.handle_close(conn_id, write_eof, now, &mut send);
                },
                other => panic!("unexpected request in loopback harness: {other:?}"),
            }
        }
        progressed
    }
}

impl LoopbackClientHost for RelayHarness {
    fn with_loopback_client<R>(
        &mut self,
        f: impl FnOnce(&mut ClientLoopbackForwarder<Self>, &mut dyn FnMut(Event) -> bool) -> R,
    ) -> R {
        let to_server = &mut self.to_server;
        let mut send = |ev: Event| {
            to_server.push_back(ev);
            true
        };
        f(&mut self.client, &mut send)
    }
}

impl LoopbackServerHost for RelayHarness {
    fn with_loopback_server<R>(
        &mut self,
        f: impl FnOnce(&mut ServerLoopbackForwarder<Self>, &mut dyn FnMut(Request) -> bool) -> R,
    ) -> R {
        let to_client = &mut self.to_client;
        let mut send = |req: Request| {
            to_client.push_back(req);
            true
        };
        f(&mut self.server, &mut send)
    }
}

fn bind_ephemeral_on(ip: Ipv4Addr) -> (TcpListener, u16) {
    let listener = TcpListener::bind(SocketAddrV4::new(ip, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    assert!(port >= MIN_LOOPBACK_FORWARD_PORT);
    (listener, port)
}

/// Binds a mock remote listener on a loopback address that will not collide
/// with `ClientLoopbackForwarder`'s `127.0.0.1:<port>` bind on the same host.
///
/// Uses `127.0.0.2` where supported (Linux), falling back to `[::1]` with
/// `IPV6_V6ONLY` on platforms whose loopback interface assigns only `127.0.0.1`
/// and `::1` by default (such as macOS).
fn bind_test_remote_listener() -> (TcpListener, u16, LoopbackDialAddrs) {
    let secondary_v4 = Ipv4Addr::new(127, 0, 0, 2);
    match TcpListener::bind(SocketAddrV4::new(secondary_v4, 0)) {
        Ok(listener) => {
            let port = listener.local_addr().unwrap().port();
            assert!(port >= MIN_LOOPBACK_FORWARD_PORT);
            (
                listener,
                port,
                LoopbackDialAddrs::new(Some(secondary_v4), None).unwrap(),
            )
        },
        Err(err) if err.kind() == ErrorKind::AddrNotAvailable => {
            let listener = bind_loopback_listener(SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::LOCALHOST,
                0,
                0,
                0,
            )))
            .unwrap();
            listener.set_nonblocking(false).unwrap();
            let port = listener.local_addr().unwrap().port();
            assert!(port >= MIN_LOOPBACK_FORWARD_PORT);
            (
                listener,
                port,
                LoopbackDialAddrs::new(None, Some(Ipv6Addr::LOCALHOST)).unwrap(),
            )
        },
        Err(err) => panic!("failed to bind mock remote loopback listener: {err}"),
    }
}

fn drive_until(
    event_loop: &mut EventLoop<'static, RelayHarness>,
    harness: &mut RelayHarness,
    timeout: Duration,
    mut condition: impl FnMut(&RelayHarness) -> bool,
) {
    let deadline = Instant::now() + timeout;
    while !condition(harness) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for loopback relay condition"
        );
        event_loop
            .dispatch(Some(Duration::from_millis(5)), harness)
            .unwrap();
        while harness.pump_queues() {}
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn live_oauth_http_callback_roundtrip_and_auto_expiry() {
    let (remote_listener, port, dial_addrs) = bind_test_remote_listener();

    let remote_thread = thread::spawn(move || {
        let (mut stream, _) = remote_listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut req = Vec::new();
        stream.read_to_end(&mut req).unwrap();
        assert!(
            std::str::from_utf8(&req)
                .unwrap()
                .starts_with("GET /callback?code=secret123 HTTP/1.1\r\n"),
            "unexpected HTTP request: {:?}",
            String::from_utf8_lossy(&req)
        );
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")
            .unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
    });

    let timing = LoopbackTimingConfig {
        oauth_ttl: Duration::from_secs(10),
        oauth_post_complete_grace: Duration::from_millis(80),
        direct_idle_ttl: Duration::from_secs(10),
        direct_max_ttl: Duration::from_secs(20),
        connect_timeout: Duration::from_secs(5),
    };
    let mut event_loop: EventLoop<'static, RelayHarness> = EventLoop::try_new().unwrap();
    let mut harness = RelayHarness::new(event_loop.handle(), timing, dial_addrs);

    let target = LoopbackTarget {
        port,
        host_kind: LoopbackHostKind::Localhost,
        kind: LoopbackKind::OAuthRedirect,
    };
    let now = Instant::now();
    harness
        .server
        .authorize_port(target, now, &mut |_| true)
        .unwrap();
    let outcome = harness
        .client
        .ensure_forward(target, false, now, &mut |_| true)
        .unwrap();
    assert_eq!(outcome, EnsureForwardOutcome::NewlyBound);
    assert!(harness.client.has_active_timer());
    assert!(harness.server.has_active_timer());

    let browser_done = Arc::new(AtomicBool::new(false));
    let browser_done_flag = Arc::clone(&browser_done);
    let browser_thread = thread::spawn(move || {
        let mut stream = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream
            .write_all(
                b"GET /callback?code=secret123 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        // Half-close write end while waiting for the HTTP response.
        stream.shutdown(Shutdown::Write).unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        assert_eq!(resp, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK");
        browser_done_flag.store(true, Ordering::Release);
    });

    drive_until(&mut event_loop, &mut harness, Duration::from_secs(5), |h| {
        browser_done.load(Ordering::Acquire)
            && h.client.active_conn_count() == 0
            && h.server.active_conn_count() == 0
    });
    browser_thread.join().unwrap();
    remote_thread.join().unwrap();

    // After oauth_post_complete_grace, both sides auto-expire and disarm timers.
    drive_until(&mut event_loop, &mut harness, Duration::from_secs(5), |h| {
        !h.client.has_forward(port)
            && !h.server.is_port_authorized(port)
            && !h.client.has_active_timer()
            && !h.server.has_active_timer()
    });

    // Local port must now be unbound and rebindable.
    let rebound = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
    drop(rebound);
}

#[test]
#[cfg_attr(miri, ignore)]
fn live_multi_chunk_bidirectional_transfer_exceeding_64kib() {
    let (remote_listener, port, dial_addrs) = bind_test_remote_listener();

    let payload_len = 192 * 1024 + 317;
    let client_payload: Vec<u8> = (0..payload_len).map(|i| (i % 251) as u8).collect();
    let server_payload: Vec<u8> = (0..payload_len)
        .map(|i| ((i * 7 + 13) % 241) as u8)
        .collect();

    let expected_from_client = client_payload.clone();
    let reply_from_server = server_payload.clone();
    let remote_thread = thread::spawn(move || {
        let (mut stream, _) = remote_listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut received = Vec::with_capacity(expected_from_client.len());
        stream.read_to_end(&mut received).unwrap();
        assert_eq!(received, expected_from_client);
        stream.write_all(&reply_from_server).unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
    });

    let mut event_loop: EventLoop<'static, RelayHarness> = EventLoop::try_new().unwrap();
    let mut harness = RelayHarness::new(
        event_loop.handle(),
        LoopbackTimingConfig::default(),
        dial_addrs,
    );
    let target = LoopbackTarget {
        port,
        host_kind: LoopbackHostKind::Ipv4,
        kind: LoopbackKind::Direct,
    };
    let now = Instant::now();
    harness
        .server
        .authorize_port(target, now, &mut |_| true)
        .unwrap();
    harness
        .client
        .ensure_forward(target, false, now, &mut |_| true)
        .unwrap();

    let done = Arc::new(AtomicBool::new(false));
    let done_flag = Arc::clone(&done);
    let browser_thread = thread::spawn(move || {
        let mut stream = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        stream.write_all(&client_payload).unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
        let mut received = Vec::with_capacity(server_payload.len());
        stream.read_to_end(&mut received).unwrap();
        assert_eq!(received, server_payload);
        done_flag.store(true, Ordering::Release);
    });

    drive_until(
        &mut event_loop,
        &mut harness,
        Duration::from_secs(10),
        |h| {
            done.load(Ordering::Acquire)
                && h.client.active_conn_count() == 0
                && h.server.active_conn_count() == 0
        },
    );
    browser_thread.join().unwrap();
    remote_thread.join().unwrap();

    assert!(!harness.observed_event_chunks.is_empty());
    assert!(!harness.observed_request_chunks.is_empty());
    assert!(
        harness
            .observed_event_chunks
            .iter()
            .all(|&n| n <= MAX_LOOPBACK_CHUNK_BYTES)
    );
    assert!(
        harness
            .observed_request_chunks
            .iter()
            .all(|&n| n <= MAX_LOOPBACK_CHUNK_BYTES)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn live_dual_stack_fallback_ipv4_and_ipv6() {
    struct ServerOnlyHost {
        server: ServerLoopbackForwarder<Self>,
        sent: Vec<Request>,
    }
    impl LoopbackServerHost for ServerOnlyHost {
        fn with_loopback_server<R>(
            &mut self,
            f: impl FnOnce(&mut ServerLoopbackForwarder<Self>, &mut dyn FnMut(Request) -> bool) -> R,
        ) -> R {
            let sent = &mut self.sent;
            let mut send = |req: Request| {
                sent.push(req);
                true
            };
            f(&mut self.server, &mut send)
        }
    }

    // Case 1: Only 127.0.0.1 is listening; prefer_ipv6=true tries [::1] first
    // and falls back to 127.0.0.1 while delivering queued early data.
    {
        let (v4_listener, port) = bind_ephemeral_on(Ipv4Addr::LOCALHOST);
        let server_thread = thread::spawn(move || {
            let (mut stream, _) = v4_listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).unwrap();
            assert_eq!(buf, b"early-v4");
            stream.write_all(b"pong-v4").unwrap();
            stream.shutdown(Shutdown::Write).unwrap();
        });

        let mut event_loop: EventLoop<'static, ServerOnlyHost> = EventLoop::try_new().unwrap();
        let mut host = ServerOnlyHost {
            server: ServerLoopbackForwarder::new(event_loop.handle()),
            sent: Vec::new(),
        };
        let target = LoopbackTarget {
            port,
            host_kind: LoopbackHostKind::Localhost,
            kind: LoopbackKind::Direct,
        };
        let now = Instant::now();
        host.server
            .authorize_port(target, now, &mut |_| true)
            .unwrap();
        host.with_loopback_server(|fwd, send| {
            fwd.handle_open(1, port, true, now, send);
            fwd.handle_data(1, b"early-v4".to_vec(), now, send);
            fwd.handle_close(1, true, now, send);
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while host.server.active_conn_count() > 0 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for v4 fallback"
            );
            event_loop
                .dispatch(Some(Duration::from_millis(5)), &mut host)
                .unwrap();
        }
        server_thread.join().unwrap();

        let received: Vec<u8> = host
            .sent
            .iter()
            .filter_map(|req| match req {
                Request::LoopbackData { conn_id: 1, data } => Some(data.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        assert_eq!(received, b"pong-v4");
        assert!(host.sent.iter().any(|req| matches!(
            req,
            Request::LoopbackClose {
                conn_id: 1,
                write_eof: true
            }
        )));
    }

    // Case 2: Only [::1] is listening (when IPv6 loopback is supported on host);
    // prefer_ipv6=false tries 127.0.0.1 first and falls back to [::1].
    if let Ok(v6_listener) = bind_loopback_listener(SocketAddr::V6(SocketAddrV6::new(
        Ipv6Addr::LOCALHOST,
        0,
        0,
        0,
    ))) {
        v6_listener.set_nonblocking(false).unwrap();
        let port = v6_listener.local_addr().unwrap().port();
        if port >= MIN_LOOPBACK_FORWARD_PORT {
            let server_thread = thread::spawn(move || {
                let (mut stream, _) = v6_listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut buf = Vec::new();
                stream.read_to_end(&mut buf).unwrap();
                assert_eq!(buf, b"early-v6");
                stream.write_all(b"pong-v6").unwrap();
                stream.shutdown(Shutdown::Write).unwrap();
            });

            let mut event_loop: EventLoop<'static, ServerOnlyHost> = EventLoop::try_new().unwrap();
            let mut host = ServerOnlyHost {
                server: ServerLoopbackForwarder::new(event_loop.handle()),
                sent: Vec::new(),
            };
            let target = LoopbackTarget {
                port,
                host_kind: LoopbackHostKind::Localhost,
                kind: LoopbackKind::Direct,
            };
            let now = Instant::now();
            host.server
                .authorize_port(target, now, &mut |_| true)
                .unwrap();
            host.with_loopback_server(|fwd, send| {
                fwd.handle_open(2, port, false, now, send);
                fwd.handle_data(2, b"early-v6".to_vec(), now, send);
                fwd.handle_close(2, true, now, send);
            });

            let deadline = Instant::now() + Duration::from_secs(5);
            while host.server.active_conn_count() > 0 {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for v6 fallback"
                );
                event_loop
                    .dispatch(Some(Duration::from_millis(5)), &mut host)
                    .unwrap();
            }
            server_thread.join().unwrap();

            let received: Vec<u8> = host
                .sent
                .iter()
                .filter_map(|req| match req {
                    Request::LoopbackData { conn_id: 2, data } => Some(data.as_slice()),
                    _ => None,
                })
                .flatten()
                .copied()
                .collect();
            assert_eq!(received, b"pong-v6");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn live_addr_in_use_enforcement_and_same_host_passthrough() {
    let (occupier, port) = bind_ephemeral_on(Ipv4Addr::LOCALHOST);
    let event_loop: EventLoop<'static, RelayHarness> = EventLoop::try_new().unwrap();
    let mut harness = RelayHarness::new(
        event_loop.handle(),
        LoopbackTimingConfig::default(),
        LoopbackDialAddrs::DEFAULT,
    );

    let target = LoopbackTarget {
        port,
        host_kind: LoopbackHostKind::Ipv4,
        kind: LoopbackKind::OAuthRedirect,
    };
    let now = Instant::now();

    // Remote session must fail loudly on AddrInUse (SO_REUSEADDR without
    // SO_REUSEPORT never steals an active listener's port).
    let err = harness
        .client
        .ensure_forward(target, false, now, &mut |_| true)
        .unwrap_err();
    assert!(
        err.to_string().contains("already in use"),
        "unexpected AddrInUse error: {err:#}"
    );
    assert!(!harness.client.has_forward(port));
    assert!(!harness.client.has_active_timer());

    // Same-host session skips binding cleanly.
    let outcome = harness
        .client
        .ensure_forward(target, true, now, &mut |_| true)
        .unwrap();
    assert_eq!(outcome, EnsureForwardOutcome::SameHostAlreadyBound);
    assert!(!harness.client.has_forward(port));
    assert!(!harness.client.has_active_timer());

    drop(occupier);
}

#[test]
#[cfg_attr(miri, ignore)]
fn live_unauthorized_port_rejected_without_dialing_server() {
    let (remote_listener, port, dial_addrs) = bind_test_remote_listener();
    remote_listener.set_nonblocking(true).unwrap();

    let event_loop: EventLoop<'static, RelayHarness> = EventLoop::try_new().unwrap();
    let mut harness = RelayHarness::new(
        event_loop.handle(),
        LoopbackTimingConfig::default(),
        dial_addrs,
    );

    let mut replies = Vec::new();
    harness
        .server
        .handle_open(77, port, false, Instant::now(), &mut |req| {
            replies.push(req);
            true
        });
    assert_eq!(
        replies,
        vec![Request::LoopbackClose {
            conn_id: 77,
            write_eof: false,
        }]
    );
    assert_eq!(harness.server.active_conn_count(), 0);
    assert!(!harness.server.has_active_timer());
    assert_eq!(
        remote_listener.accept().unwrap_err().kind(),
        ErrorKind::WouldBlock
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn live_oversized_chunk_and_disconnect_clear_all_cleanup() {
    let (remote_listener, port, dial_addrs) = bind_test_remote_listener();
    remote_listener.set_nonblocking(true).unwrap();

    let mut event_loop: EventLoop<'static, RelayHarness> = EventLoop::try_new().unwrap();
    let mut harness = RelayHarness::new(
        event_loop.handle(),
        LoopbackTimingConfig::default(),
        dial_addrs,
    );
    let target = LoopbackTarget {
        port,
        host_kind: LoopbackHostKind::Ipv4,
        kind: LoopbackKind::Direct,
    };
    let now = Instant::now();
    harness
        .server
        .authorize_port(target, now, &mut |_| true)
        .unwrap();
    harness
        .client
        .ensure_forward(target, false, now, &mut |_| true)
        .unwrap();

    let _client_stream = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
    drive_until(&mut event_loop, &mut harness, Duration::from_secs(5), |h| {
        h.client.active_conn_count() == 1 && h.server.active_conn_count() == 1
    });

    // Sending an oversized chunk (> MAX_LOOPBACK_CHUNK_BYTES) aborts the
    // connection cleanly and notifies the peer.
    let mut close_events = Vec::new();
    harness.client.handle_data(
        1,
        vec![0xAB; MAX_LOOPBACK_CHUNK_BYTES + 1],
        Instant::now(),
        &mut |ev| {
            close_events.push(ev);
            true
        },
    );
    assert_eq!(
        close_events,
        vec![Event::LoopbackClose {
            conn_id: 1,
            write_eof: false,
        }]
    );
    assert_eq!(harness.client.active_conn_count(), 0);

    // Disconnect cleanup unbinds the port, revokes authorization, and disarms timers.
    harness.client.clear_all();
    harness.server.clear_all();
    assert_eq!(harness.client.active_forward_count(), 0);
    assert_eq!(harness.client.active_conn_count(), 0);
    assert!(!harness.client.has_active_timer());
    assert_eq!(harness.server.authorized_port_count(), 0);
    assert_eq!(harness.server.active_conn_count(), 0);
    assert!(!harness.server.has_active_timer());

    let rebound = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
    drop(rebound);
}

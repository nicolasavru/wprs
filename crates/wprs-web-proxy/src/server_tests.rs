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

use std::net::IpAddr;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use futures_util::SinkExt;
use futures_util::StreamExt;
use http::Method;
use http::Request;
use http::StatusCode;
use http::header;
use http_body_util::BodyExt;
use http_body_util::Full;
use hyper::client::conn::http1 as client_http1;
use hyper_util::rt::TokioIo;
use rustls::ClientConfig;
use rustls::RootCertStore;
use rustls_pki_types::ServerName;
use tokio::io::AsyncRead;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWrite;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::net::UnixListener;
use tokio::net::UnixStream;
use tokio::sync::oneshot;
use tokio_rustls::TlsConnector;
use tokio_websockets::Message;
use wprs_protocol::control_server::BuildInfo;
use wprs_protocol::control_server::FrameCountersSummary;
use wprs_protocol::control_server::LinkEstimatorSummary;
use wprs_protocol::control_server::LocalDmabufServerStats;
use wprs_protocol::control_server::LocalShmServerStats;
use wprs_protocol::control_server::ServerTileCacheSummary;
use wprs_protocol::control_server::ShadowBufferSummary;
use wprs_protocol::control_server::WprsdInfo;
use wprs_protocol::serialization::CompressionMode;

use super::*;
use crate::auth::PamOutcome;
use crate::auth::PamVerifier;
use crate::auth::TokenVerifier;
use crate::desktop_entry::AppTarget;
use crate::desktop_entry::TargetRegistry;
use crate::origin::AllowedHosts;
use crate::session_control::AppLauncher;
use crate::session_control::SystemdController;
use crate::session_control::WprsdControlClient;
use crate::tls::load_tls_acceptor;
use crate::tls::test_pki::generate_ephemeral_localhost_pem;
use crate::tls::tls_crypto_provider;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-proxy-srv-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Debug)]
struct TestPam {
    password: String,
    calls: AtomicUsize,
}

impl PamVerifier for TestPam {
    fn verify(
        &self,
        _service: &str,
        _username: &str,
        password: &str,
        _remote_ip: Option<IpAddr>,
    ) -> Result<PamOutcome> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if password == self.password {
            Ok(PamOutcome::Authenticated)
        } else {
            Ok(PamOutcome::Denied("bad password".to_string()))
        }
    }
}

#[derive(Debug)]
struct TestWprsdCtrl {
    surface_count: AtomicUsize,
}

impl WprsdControlClient for TestWprsdCtrl {
    fn query_info(&self) -> Result<WprsdInfo> {
        Ok(WprsdInfo {
            build: BuildInfo {
                version: "0.1.0".to_string(),
                schema_hash: "test".to_string(),
                simd_tier: "scalar".to_string(),
                features: vec![],
            },
            pid: 100,
            wayland_display: Some("wprs-9".to_string()),
            xwayland_backend: "none".to_string(),
            xwayland_display: None,
            xwayland_xauthority: None,
            dmabuf_mode: "off".to_string(),
            dmabuf_backend: "none".to_string(),
            dmabuf_explicit_sync: false,
            hw_video_encode_codecs: vec![],
            connected: true,
            compression_mode: CompressionMode::Lossless,
            effective_compression_mode: CompressionMode::Lossless,
            adaptive_hybrid_enabled: false,
            adaptive_tier: None,
            video_mode_enabled: false,
            peer_supports_av1: false,
            av1_encoders_active: 0,
            av1_encoders_max: 0,
            client_video_only: false,
            session_locked: false,
            file_dnd_enabled: false,
            in_flight_frames: 0,
            max_in_flight_frames: 2,
            deferred_surfaces: 0,
            deferred_surface_ids: vec![],
            surface_count: self.surface_count.load(Ordering::SeqCst),
            shadow_buffers: ShadowBufferSummary::default(),
            tile_cache: ServerTileCacheSummary::default(),
            link_estimator: LinkEstimatorSummary::default(),
            frame_counters: FrameCountersSummary::default(),
            local_shm: LocalShmServerStats::default(),
            local_dmabuf: LocalDmabufServerStats::default(),
            log_levels: None,
            quic_endpoint_id: None,
            quic_listen_addrs: vec![],
        })
    }
}

#[derive(Debug, Default)]
struct TestSystemd {
    active: AtomicBool,
    starts: AtomicUsize,
    stops: AtomicUsize,
    restarts: AtomicUsize,
}

impl SystemdController for TestSystemd {
    fn is_active(&self, _unit: &str) -> Result<bool> {
        Ok(self.active.load(Ordering::SeqCst))
    }

    fn start_unit(&self, _unit: &str) -> Result<()> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        self.active.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn stop_unit(&self, _unit: &str) -> Result<()> {
        self.stops.fetch_add(1, Ordering::SeqCst);
        self.active.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn restart_unit(&self, _unit: &str) -> Result<()> {
        self.restarts.fetch_add(1, Ordering::SeqCst);
        self.active.store(true, Ordering::SeqCst);
        Ok(())
    }
}

#[derive(Debug, Default)]
struct TestLauncher {
    launched: StdMutex<Vec<(String, String)>>,
}

impl AppLauncher for TestLauncher {
    fn spawn_app(
        &self,
        target: &AppTarget,
        wayland_display: &str,
        _xwayland_display: Option<&str>,
        _xwayland_xauthority: Option<&str>,
    ) -> Result<u32> {
        self.launched
            .lock()
            .unwrap()
            .push((target.id.clone(), wayland_display.to_string()));
        Ok(4242)
    }
}

struct TestRig {
    dir: PathBuf,
    systemd: Arc<TestSystemd>,
    launcher: Arc<TestLauncher>,
    state: Arc<ProxyState>,
}

fn make_rig(
    tag: &str,
    auth: Authenticator,
    trust_proxy: bool,
    coop_coep: bool,
    auto_start_desktop: bool,
    with_audio: bool,
) -> TestRig {
    let dir = unique_temp_dir(tag);
    let wprsd_sock = dir.join("wprs.sock");
    let audio_sock = with_audio.then(|| dir.join("audiofwd.sock"));
    let systemd = Arc::new(TestSystemd::default());
    let launcher = Arc::new(TestLauncher::default());
    let mut targets = TargetRegistry::default();
    targets
        .insert(AppTarget {
            id: "foot".to_string(),
            name: "Foot Terminal".to_string(),
            program: "/usr/bin/foot".to_string(),
            args: vec![],
        })
        .unwrap();

    let session_control = SessionController::new(
        Arc::new(TestWprsdCtrl {
            surface_count: AtomicUsize::new(0),
        }),
        systemd.clone(),
        launcher.clone(),
        targets,
        "wprs-desktop.service".to_string(),
        dir.join("wprs-desktop.env"),
        auto_start_desktop,
    );

    let allowed_hosts = if trust_proxy || matches!(auth, Authenticator::WorkerImplicit { .. }) {
        AllowedHosts::any()
    } else {
        AllowedHosts::loopback_default()
    };

    let state = Arc::new(
        ProxyState::new(
            auth,
            StaticBundle::embedded(),
            session_control,
            wprsd_sock,
            audio_sock,
            trust_proxy,
            coop_coep,
        )
        .with_allowed_hosts(allowed_hosts),
    );
    TestRig {
        dir,
        systemd,
        launcher,
        state,
    }
}

async fn send_http<I>(io: I, req: Request<Full<Bytes>>) -> (StatusCode, http::HeaderMap, Bytes)
where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut sender, conn) = client_http1::handshake(TokioIo::new(io)).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, body)
}

fn extract_cookie_pair(headers: &http::HeaderMap) -> String {
    let set_cookie = headers.get(header::SET_COOKIE).unwrap().to_str().unwrap();
    set_cookie.split(';').next().unwrap().to_string()
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn tcp_pam_auth_origin_dns_rebind_rate_limit_launch_ws_and_logout_cancel() {
    let pam = Arc::new(TestPam {
        password: "secret-password".to_string(),
        calls: AtomicUsize::new(0),
    });
    let rig = make_rig(
        "pam-ws",
        Authenticator::pam_with_failure_delay(
            "alice".to_string(),
            "wprs-web".to_string(),
            pam.clone(),
            (0, 0),
        ),
        false,
        true,
        true,
        true,
    );
    // Lower rate limit so we verify 429 + Retry-After cleanly.
    *rig.state.rate_limiter.lock().unwrap() = LoginRateLimiter::new(4, 3, 60_000, 64);

    // Spawn mock wprsd echo Unix listener that stays open after echoing so we
    // can prove logout immediately closes the live WebSocket stream.
    let wprsd_listener = UnixListener::bind(&rig.state.wprsd_socket).unwrap();
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = wprsd_listener.accept().await {
            let mut buf = [0u8; 64];
            if let Ok(n) = stream.read(&mut buf).await
                && n > 0
            {
                let mut reply = b"wprsd:".to_vec();
                reply.extend_from_slice(&buf[..n]);
                let _ = stream.write_all(&reply).await;
            }
            // Hold open until proxy closes on logout.
            let _ = stream.read(&mut buf).await;
        }
    });

    let audio_listener = UnixListener::bind(rig.state.audiofwd_socket.as_ref().unwrap()).unwrap();
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = audio_listener.accept().await {
            let mut buf = [0u8; 64];
            if let Ok(n) = stream.read(&mut buf).await {
                let mut reply = b"audio:".to_vec();
                reply.extend_from_slice(&buf[..n]);
                let _ = stream.write_all(&reply).await;
            }
        }
    });

    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let host = format!("127.0.0.1:{}", addr.port());
    let origin = format!("http://{host}");
    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let srv = tokio::spawn(serve_tcp(tcp, None, Arc::clone(&rig.state), async {
        let _ = rx_stop.await;
    }));

    // 1. Static asset returns embedded HTML with COOP/COEP + CSP + X-Frame-Options.
    let (status, headers, body) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/")
            .header(header::HOST, &host)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
    assert!(headers.get(header::CONTENT_SECURITY_POLICY).is_some());
    assert_eq!(
        headers.get("cross-origin-opener-policy").unwrap(),
        "same-origin"
    );
    assert_eq!(
        headers.get("cross-origin-embedder-policy").unwrap(),
        "require-corp"
    );
    let index_html = std::str::from_utf8(&body).unwrap();
    if crate::static_assets::HAS_WEB_CLIENT_BUNDLE {
        assert!(index_html.contains("wprs Remote Session"));
    } else {
        assert!(index_html.contains("wprs Web Proxy"));
    }

    // 1b. DNS-rebinding Host is rejected with 403 even when Origin matches Host.
    let rebind_host = format!("evil.example:{}", addr.port());
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/")
            .header(header::HOST, &rebind_host)
            .header(header::ORIGIN, format!("http://{rebind_host}"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // 2. Unauthenticated /api/session fails with 401.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/session")
            .header(header::HOST, &host)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // 3. POST /api/login without Origin fails with 403.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"alice","password":"secret-password"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // 4. Wrong user is rejected without invoking PAM.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"other","password":"secret-password"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(pam.calls.load(Ordering::SeqCst), 0);

    // 5. Valid PAM login returns 200 + HttpOnly SameSite=Strict cookie (no Secure on plain HTTP).
    let (status, headers, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"alice","password":"secret-password"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let set_cookie = headers.get(header::SET_COOKIE).unwrap().to_str().unwrap();
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Strict"));
    assert!(!set_cookie.contains("Secure"));
    let cookie = extract_cookie_pair(&headers);

    // 5b. Authenticated /api/session exposes audio_available = true.
    let (status, _, body) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/session")
            .header(header::HOST, &host)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let session_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(session_json["audio_available"], true);

    // 6. Rate limiter triggers 429 + Retry-After on burst of attempts.
    for _ in 0..2 {
        let _ = send_http(
            TcpStream::connect(addr).await.unwrap(),
            Request::builder()
                .method(Method::POST)
                .uri("/api/login")
                .header(header::HOST, &host)
                .header(header::ORIGIN, &origin)
                .body(Full::new(Bytes::from_static(
                    br#"{"username":"alice","password":"wrong"}"#,
                )))
                .unwrap(),
        )
        .await;
    }
    let (status, headers, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"alice","password":"wrong"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(headers.get(header::RETRY_AFTER).is_some());

    // 7. Authenticated launch accepts allowlisted target and rejects unknown command.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/launch")
            .header(header::HOST, &host)
            .header(header::ORIGIN, &origin)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::from_static(br#"{"target_id":"foot"}"#)))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        rig.launcher.launched.lock().unwrap().as_slice(),
        &[("foot".to_string(), "wprs-9".to_string())]
    );

    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/launch")
            .header(header::HOST, &host)
            .header(header::ORIGIN, &origin)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::from_static(br#"{"target_id":"/bin/sh"}"#)))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // 8. Cross-origin /ws upgrade is rejected with 403.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/ws")
            .header(header::HOST, &host)
            .header(header::ORIGIN, "http://evil.example")
            .header(header::COOKIE, &cookie)
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header(header::SEC_WEBSOCKET_VERSION, "13")
            .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // 9. Same-origin /ws upgrades, auto-starts desktop once, and bridges binary frames.
    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = client_http1::handshake(TokioIo::new(stream)).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.with_upgrades().await;
    });
    let resp = sender
        .send_request(
            Request::builder()
                .method(Method::GET)
                .uri("/ws")
                .header(header::HOST, &host)
                .header(header::ORIGIN, &origin)
                .header(header::COOKIE, &cookie)
                .header(header::UPGRADE, "websocket")
                .header(header::CONNECTION, "Upgrade")
                .header(header::SEC_WEBSOCKET_VERSION, "13")
                .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);
    assert_eq!(rig.systemd.starts.load(Ordering::SeqCst), 1);

    let upgraded = hyper::upgrade::on(resp).await.unwrap();
    let mut ws = tokio_websockets::ClientBuilder::new().take_over(TokioIo::new(upgraded));
    ws.send(Message::binary(Bytes::from_static(b"ping-wire")))
        .await
        .unwrap();
    let reply = ws.next().await.unwrap().unwrap();
    assert_eq!(reply.as_payload().as_ref(), b"wprsd:ping-wire");

    // 10. Same-origin /ws-audio bridges binary frames to audiofwd socket.
    let audio_tcp = TcpStream::connect(addr).await.unwrap();
    let (mut audio_sender, audio_conn) = client_http1::handshake(TokioIo::new(audio_tcp))
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = audio_conn.with_upgrades().await;
    });
    let resp = audio_sender
        .send_request(
            Request::builder()
                .method(Method::GET)
                .uri("/ws-audio")
                .header(header::HOST, &host)
                .header(header::ORIGIN, &origin)
                .header(header::COOKIE, &cookie)
                .header(header::UPGRADE, "websocket")
                .header(header::CONNECTION, "Upgrade")
                .header(header::SEC_WEBSOCKET_VERSION, "13")
                .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);
    let audio_up = hyper::upgrade::on(resp).await.unwrap();
    let mut audio_ws = tokio_websockets::ClientBuilder::new().take_over(TokioIo::new(audio_up));
    audio_ws
        .send(Message::binary(Bytes::from_static(b"pcm")))
        .await
        .unwrap();
    let audio_reply = audio_ws.next().await.unwrap().unwrap();
    assert_eq!(audio_reply.as_payload().as_ref(), b"audio:pcm");

    // 11. Logout revokes session cookie AND immediately terminates the live /ws stream.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/logout")
            .header(header::HOST, &host)
            .header(header::ORIGIN, &origin)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let ws_close = tokio::time::timeout(Duration::from_secs(3), ws.next())
        .await
        .expect("logout did not close active /ws stream promptly")
        .unwrap()
        .unwrap();
    assert!(ws_close.is_close());

    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/session")
            .header(header::HOST, &host)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let _ = tx_stop.send(());
    srv.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&rig.dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn tls_https_token_auth_and_stalled_tls_handshake_timeout() {
    let token_verifier =
        TokenVerifier::from_secret("0123456789abcdef-secret-token", "alice".to_string()).unwrap();
    let dir = unique_temp_dir("tls-token");
    let session_control = SessionController::new(
        Arc::new(TestWprsdCtrl {
            surface_count: AtomicUsize::new(0),
        }),
        Arc::new(TestSystemd::default()),
        Arc::new(TestLauncher::default()),
        TargetRegistry::default(),
        "wprs-desktop.service".to_string(),
        dir.join("wprs-desktop.env"),
        false,
    );
    let state = Arc::new(
        ProxyState::new(
            Authenticator::Token(token_verifier),
            StaticBundle::embedded(),
            session_control,
            dir.join("wprs.sock"),
            None,
            false,
            false,
        )
        .with_tls_handshake_timeout(Duration::from_millis(100)),
    );

    let (cert_pem, key_pem, cert_der) = generate_ephemeral_localhost_pem();
    let cert_path = dir.join("cert.pem");
    let key_path = dir.join("key.pem");
    std::fs::write(&cert_path, cert_pem).unwrap();
    std::fs::write(&key_path, key_pem).unwrap();
    let acceptor = load_tls_acceptor(&cert_path, &key_path).unwrap();

    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let host = format!("localhost:{}", addr.port());
    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let srv = tokio::spawn(serve_tcp(tcp, Some(acceptor), Arc::clone(&state), async {
        let _ = rx_stop.await;
    }));

    // Stalled client that opens TCP and never sends a TLS ClientHello gets
    // closed by the server once tls_handshake_timeout elapses.
    let mut silent = TcpStream::connect(addr).await.unwrap();
    let mut eof_buf = [0u8; 16];
    let n = tokio::time::timeout(Duration::from_secs(2), silent.read(&mut eof_buf))
        .await
        .expect("server did not close stalled TLS connection within timeout")
        .unwrap();
    assert_eq!(n, 0);

    // Valid TLS 1.3 handshake + login works and sets Secure HttpOnly cookie.
    let mut roots = RootCertStore::empty();
    roots.add(cert_der).unwrap();
    let client_cfg = ClientConfig::builder_with_provider(tls_crypto_provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = TlsConnector::from(Arc::new(client_cfg));

    let tls_io = connector
        .connect(
            ServerName::try_from("localhost").unwrap(),
            TcpStream::connect(addr).await.unwrap(),
        )
        .await
        .unwrap();

    let (status, headers, _) = send_http(
        tls_io,
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header(header::ORIGIN, format!("https://{host}"))
            .body(Full::new(Bytes::from_static(
                br#"{"token":"0123456789abcdef-secret-token"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let set_cookie = headers.get(header::SET_COOKIE).unwrap().to_str().unwrap();
    assert!(set_cookie.contains("Secure"));
    assert!(set_cookie.contains("HttpOnly"));

    let _ = tx_stop.send(());
    srv.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn oversized_http_headers_are_rejected_and_connection_semaphore_bounds_peers() {
    let dir = unique_temp_dir("limits");
    let session_control = SessionController::new(
        Arc::new(TestWprsdCtrl {
            surface_count: AtomicUsize::new(0),
        }),
        Arc::new(TestSystemd::default()),
        Arc::new(TestLauncher::default()),
        TargetRegistry::default(),
        "wprs-desktop.service".to_string(),
        dir.join("wprs-desktop.env"),
        false,
    );
    let state = Arc::new(
        ProxyState::new(
            Authenticator::None {
                username: "alice".to_string(),
            },
            StaticBundle::embedded(),
            session_control,
            dir.join("wprs.sock"),
            None,
            false,
            false,
        )
        .with_connection_limits(2, 2),
    );

    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let srv = tokio::spawn(serve_tcp(tcp, None, Arc::clone(&state), async {
        let _ = rx_stop.await;
    }));

    // Exceeding HTTP_MAX_HEADER_BYTES (16 KiB) in headers must fail closed (431 or reset).
    let mut raw = TcpStream::connect(addr).await.unwrap();
    let big_val = "A".repeat(20 * 1024);
    let req_bytes = format!(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Big: {big_val}\r\n\r\n",
        addr.port()
    );
    let _ = raw.write_all(req_bytes.as_bytes()).await;
    let mut resp_buf = vec![0u8; 512];
    let n = tokio::time::timeout(Duration::from_secs(2), raw.read(&mut resp_buf))
        .await
        .expect("oversized header request hung")
        .unwrap_or(0);
    if n > 0 {
        let head = String::from_utf8_lossy(&resp_buf[..n]);
        assert!(
            head.starts_with("HTTP/1.1 431") || head.starts_with("HTTP/1.1 400"),
            "unexpected status for oversized headers: {head}"
        );
    }
    drop(raw);

    // Hold 2 idle keep-alive sockets (exhausting max_total = 2); a 3rd
    // connection must be rejected immediately by the connection semaphore.
    let c1 = TcpStream::connect(addr).await.unwrap();
    let c2 = TcpStream::connect(addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut c3 = TcpStream::connect(addr).await.unwrap();
    let mut probe = [0u8; 16];
    let n3 = tokio::time::timeout(Duration::from_secs(2), c3.read(&mut probe))
        .await
        .expect("3rd connection was not dropped by connection semaphore")
        .unwrap_or(0);
    assert_eq!(n3, 0);
    drop(c1);
    drop(c2);

    let _ = tx_stop.send(());
    srv.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn worker_fd_unix_socketpair_serves_api_and_ws_without_pam_reauth() {
    let rig = make_rig(
        "worker-fd",
        Authenticator::WorkerImplicit {
            username: "bob".to_string(),
        },
        true,
        true,
        false,
        false,
    );

    let wprsd_listener = UnixListener::bind(&rig.state.wprsd_socket).unwrap();
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = wprsd_listener.accept().await {
            let mut buf = [0u8; 32];
            if let Ok(n) = stream.read(&mut buf).await {
                let mut reply = b"worker-ok:".to_vec();
                reply.extend_from_slice(&buf[..n]);
                let _ = stream.write_all(&reply).await;
            }
        }
    });

    let (parent_std, worker_std) = std::os::unix::net::UnixStream::pair().unwrap();
    let worker_owned_fd: OwnedFd = worker_std.into();
    parent_std.set_nonblocking(true).unwrap();
    let parent_stream = UnixStream::from_std(parent_std).unwrap();

    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let worker_task = tokio::spawn(serve_worker_fd(
        worker_owned_fd,
        Arc::clone(&rig.state),
        async {
            let _ = rx_stop.await;
        },
    ));

    let (mut sender, conn) = client_http1::handshake(TokioIo::new(parent_stream))
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = conn.with_upgrades().await;
    });

    // 1. Implicitly authenticated GET /api/session succeeds over the worker fd.
    let resp = sender
        .send_request(
            Request::builder()
                .method(Method::GET)
                .uri("/api/session")
                .header(header::HOST, "proxy.example")
                .header("x-forwarded-proto", "https")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["wprsd_reachable"], true);
    assert_eq!(json["wayland_display"], "wprs-9");
    assert_eq!(json["audio_available"], false);

    // 2. Unconfigured /ws-audio returns 404 (with valid Origin matching X-Forwarded-Proto: https).
    let resp = sender
        .send_request(
            Request::builder()
                .method(Method::GET)
                .uri("/ws-audio")
                .header(header::HOST, "proxy.example")
                .header("x-forwarded-proto", "https")
                .header(header::ORIGIN, "https://proxy.example")
                .header(header::UPGRADE, "websocket")
                .header(header::CONNECTION, "Upgrade")
                .header(header::SEC_WEBSOCKET_VERSION, "13")
                .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    // 3. Mismatched Origin on POST /api/desktop/start is still rejected with 403.
    let resp = sender
        .send_request(
            Request::builder()
                .method(Method::POST)
                .uri("/api/desktop/start")
                .header(header::HOST, "proxy.example")
                .header("x-forwarded-proto", "https")
                .header(header::ORIGIN, "http://proxy.example")
                .body(Full::new(Bytes::from_static(br#"{"de":"sway"}"#)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // 4. WebSocket /ws upgrade over the same worker socketpair bridges directly to wprsd.
    let resp = sender
        .send_request(
            Request::builder()
                .method(Method::GET)
                .uri("/ws")
                .header(header::HOST, "proxy.example")
                .header("x-forwarded-proto", "https")
                .header(header::ORIGIN, "https://proxy.example")
                .header(header::UPGRADE, "websocket")
                .header(header::CONNECTION, "Upgrade")
                .header(header::SEC_WEBSOCKET_VERSION, "13")
                .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);
    let upgraded = hyper::upgrade::on(resp).await.unwrap();
    let mut ws = tokio_websockets::ClientBuilder::new().take_over(TokioIo::new(upgraded));
    ws.send(Message::binary(Bytes::from_static(b"hi")))
        .await
        .unwrap();
    let msg = ws.next().await.unwrap().unwrap();
    assert_eq!(msg.as_payload().as_ref(), b"worker-ok:hi");

    let _ = tx_stop.send(());
    worker_task.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&rig.dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn worker_fd_listening_unix_socket_accepts_multiple_connections() {
    let rig = make_rig(
        "worker-listen",
        Authenticator::WorkerImplicit {
            username: "carol".to_string(),
        },
        false,
        true,
        false,
        false,
    );
    let sock_path = rig.dir.join("worker.sock");
    let std_listener = std::os::unix::net::UnixListener::bind(&sock_path).unwrap();
    let owned_fd: OwnedFd = std_listener.into();

    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let worker_task = tokio::spawn(serve_worker_fd(owned_fd, Arc::clone(&rig.state), async {
        let _ = rx_stop.await;
    }));

    for _ in 0..2 {
        let conn = UnixStream::connect(&sock_path).await.unwrap();
        let (status, _, body) = send_http(
            conn,
            Request::builder()
                .method(Method::GET)
                .uri("/api/auth/status")
                .header(header::HOST, "localhost")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["authenticated"], true);
        assert_eq!(json["auth_mode"], "worker");
        assert_eq!(json["username"], "carol");
    }

    let _ = tx_stop.send(());
    worker_task.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&rig.dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn trust_proxy_honors_forwarded_proto_and_ip_rate_limit() {
    let token_verifier =
        TokenVerifier::from_secret("trust-proxy-token-secret-1234", "alice".to_string()).unwrap();
    let rig = make_rig(
        "trust-proxy",
        Authenticator::Token(token_verifier),
        true,
        true,
        false,
        false,
    );
    *rig.state.rate_limiter.lock().unwrap() = LoginRateLimiter::new(1, 10, 60_000, 64);

    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let host = "wprs.example";
    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let srv = tokio::spawn(serve_tcp(tcp, None, Arc::clone(&rig.state), async {
        let _ = rx_stop.await;
    }));

    // Client A via X-Forwarded-For + X-Forwarded-Proto: https gets Secure cookie.
    let (status, headers, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, host)
            .header("x-forwarded-proto", "https")
            .header("x-forwarded-for", "198.51.100.10")
            .header(header::ORIGIN, "https://wprs.example")
            .body(Full::new(Bytes::from_static(
                br#"{"token":"trust-proxy-token-secret-1234"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        headers
            .get(header::SET_COOKIE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("Secure")
    );

    // Second attempt from same X-Forwarded-For IP hits 429.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, host)
            .header("x-forwarded-proto", "https")
            .header("x-forwarded-for", "198.51.100.10")
            .header(header::ORIGIN, "https://wprs.example")
            .body(Full::new(Bytes::from_static(br#"{"token":"wrong"}"#)))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);

    // Different X-Forwarded-For IP is not blocked by Client A's per-IP bucket.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, host)
            .header("x-forwarded-proto", "https")
            .header("x-forwarded-for", "198.51.100.20")
            .header(header::ORIGIN, "https://wprs.example")
            .body(Full::new(Bytes::from_static(
                br#"{"token":"trust-proxy-token-secret-1234"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let _ = tx_stop.send(());
    srv.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&rig.dir);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn http_serves_embedded_web_bundle_with_mime_and_coop_coep() {
    let rig = make_rig(
        "embedded-bundle",
        Authenticator::None {
            username: "tester".to_string(),
        },
        false,
        true,
        false,
        false,
    );
    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let host = format!("127.0.0.1:{}", addr.port());
    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let srv = tokio::spawn(serve_tcp(tcp, None, Arc::clone(&rig.state), async {
        let _ = rx_stop.await;
    }));

    let (status, headers, body) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/")
            .header(header::HOST, &host)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).unwrap(),
        "text/html; charset=utf-8"
    );
    assert_eq!(
        headers.get("cross-origin-opener-policy").unwrap(),
        "same-origin"
    );
    assert_eq!(
        headers.get("cross-origin-embedder-policy").unwrap(),
        "require-corp"
    );
    assert!(!body.is_empty());

    if crate::static_assets::HAS_WEB_CLIENT_BUNDLE {
        let (status, headers, main_body) = send_http(
            TcpStream::connect(addr).await.unwrap(),
            Request::builder()
                .method(Method::GET)
                .uri("/main.js")
                .header(header::HOST, &host)
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "application/javascript; charset=utf-8"
        );
        assert_eq!(
            headers.get("cross-origin-embedder-policy").unwrap(),
            "require-corp"
        );
        assert!(!main_body.is_empty());

        let (status, headers, wasm_body) = send_http(
            TcpStream::connect(addr).await.unwrap(),
            Request::builder()
                .method(Method::GET)
                .uri("/wprsc_web.wasm")
                .header(header::HOST, &host)
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).unwrap(),
            "application/wasm"
        );
        assert_eq!(
            headers.get("cross-origin-opener-policy").unwrap(),
            "same-origin"
        );
        assert_eq!(
            headers.get("cross-origin-embedder-policy").unwrap(),
            "require-corp"
        );
        assert!(wasm_body.starts_with(b"\0asm"));
    }

    let _ = tx_stop.send(());
    srv.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&rig.dir);
}

#[tokio::test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
async fn ws_upgrade_connects_wprs_sock_before_auto_start_so_socket_activated_wprsd_starts_desktop()
{
    #[derive(Debug)]
    struct DelayedActivationControlClient {
        ctrl_ready: Arc<AtomicBool>,
    }

    impl WprsdControlClient for DelayedActivationControlClient {
        fn query_info(&self) -> Result<WprsdInfo> {
            if !self.ctrl_ready.load(Ordering::Acquire) {
                anyhow::bail!("wprsd-ctrl.sock not bound until wprs.sock activates wprsd");
            }
            Ok(WprsdInfo {
                build: BuildInfo {
                    version: "0.1.0".to_string(),
                    schema_hash: "test".to_string(),
                    simd_tier: "scalar".to_string(),
                    features: vec![],
                },
                pid: 77,
                wayland_display: Some("wprs-0".to_string()),
                xwayland_backend: "none".to_string(),
                xwayland_display: None,
                xwayland_xauthority: None,
                dmabuf_mode: "off".to_string(),
                dmabuf_backend: "none".to_string(),
                dmabuf_explicit_sync: false,
                hw_video_encode_codecs: vec![],
                connected: true,
                compression_mode: CompressionMode::Lossless,
                effective_compression_mode: CompressionMode::Lossless,
                adaptive_hybrid_enabled: false,
                adaptive_tier: None,
                video_mode_enabled: false,
                peer_supports_av1: false,
                av1_encoders_active: 0,
                av1_encoders_max: 0,
                client_video_only: false,
                session_locked: false,
                file_dnd_enabled: false,
                in_flight_frames: 0,
                max_in_flight_frames: 2,
                deferred_surfaces: 0,
                deferred_surface_ids: vec![],
                surface_count: 0,
                shadow_buffers: ShadowBufferSummary::default(),
                tile_cache: ServerTileCacheSummary::default(),
                link_estimator: LinkEstimatorSummary::default(),
                frame_counters: FrameCountersSummary::default(),
                local_shm: LocalShmServerStats::default(),
                local_dmabuf: LocalDmabufServerStats::default(),
                log_levels: None,
                quic_endpoint_id: None,
                quic_listen_addrs: vec![],
            })
        }
    }

    let dir = unique_temp_dir("socket-activation-p4");
    let wprsd_sock = dir.join("wprs.sock");
    let ctrl_ready = Arc::new(AtomicBool::new(false));
    let ctrl_ready_bg = Arc::clone(&ctrl_ready);

    // Simulates `wprsd.socket`: `wprsd-ctrl.sock` only becomes reachable shortly
    // AFTER a client connects to `wprs.sock` (systemd socket activation).
    let wprsd_listener = UnixListener::bind(&wprsd_sock).unwrap();
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = wprsd_listener.accept().await {
            tokio::time::sleep(Duration::from_millis(60)).await;
            ctrl_ready_bg.store(true, Ordering::Release);
            let mut buf = [0u8; 32];
            if let Ok(n) = stream.read(&mut buf).await {
                let _ = stream.write_all(&buf[..n]).await;
            }
        }
    });

    let systemd = Arc::new(TestSystemd::default());
    let session_control = SessionController::new(
        Arc::new(DelayedActivationControlClient {
            ctrl_ready: Arc::clone(&ctrl_ready),
        }),
        Arc::clone(&systemd) as Arc<dyn SystemdController>,
        Arc::new(TestLauncher::default()),
        TargetRegistry::default(),
        "wprs-desktop.service".to_string(),
        dir.join("wprs-desktop.env"),
        true,
    )
    .with_control_ready_timeout(Duration::from_secs(2));

    let state = Arc::new(ProxyState::new(
        Authenticator::None {
            username: "alice".to_string(),
        },
        StaticBundle::embedded(),
        session_control,
        wprsd_sock,
        None,
        false,
        true,
    ));

    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let host = format!("127.0.0.1:{}", addr.port());
    let origin = format!("http://{host}");
    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let srv = tokio::spawn(serve_tcp(tcp, None, Arc::clone(&state), async {
        let _ = rx_stop.await;
    }));

    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = client_http1::handshake(TokioIo::new(stream)).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.with_upgrades().await;
    });
    let resp = sender
        .send_request(
            Request::builder()
                .method(Method::GET)
                .uri("/ws")
                .header(header::HOST, &host)
                .header(header::ORIGIN, &origin)
                .header(header::UPGRADE, "websocket")
                .header(header::CONNECTION, "Upgrade")
                .header(header::SEC_WEBSOCKET_VERSION, "13")
                .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);
    assert!(ctrl_ready.load(Ordering::Acquire));
    assert_eq!(
        systemd.starts.load(Ordering::SeqCst),
        1,
        "first /ws connect must activate wprsd.socket BEFORE auto-start queries wprsd-ctrl.sock"
    );

    let _ = tx_stop.send(());
    srv.await.unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[derive(Debug)]
struct E2ePamHandle {
    username: String,
    pw: Option<wprs_web_session::zeroize::ZeroizingBytes>,
}

#[derive(Debug)]
struct E2ePamBackend {
    expected_password: String,
    events: StdMutex<Vec<String>>,
    closed_count: AtomicUsize,
}

impl wprs_web_session::pam::PamSessionBackend for E2ePamBackend {
    type Handle = E2ePamHandle;

    fn start(
        &self,
        _service: &str,
        username: &str,
        password: wprs_web_session::zeroize::ZeroizingBytes,
    ) -> Result<Self::Handle> {
        self.events
            .lock()
            .unwrap()
            .push(format!("start:{username}"));
        Ok(E2ePamHandle {
            username: username.to_string(),
            pw: Some(password),
        })
    }

    fn set_rhost(
        &self,
        handle: &mut Self::Handle,
        client_ip: &str,
    ) -> std::result::Result<(), wprs_web_session::pam::PamCallError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("rhost:{}:{client_ip}", handle.username));
        Ok(())
    }

    fn authenticate(
        &self,
        handle: &mut Self::Handle,
    ) -> std::result::Result<(), wprs_web_session::pam::PamCallError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("auth:{}", handle.username));
        let ok = handle
            .pw
            .as_ref()
            .is_some_and(|p| p.as_bytes() == self.expected_password.as_bytes());
        if ok {
            Ok(())
        } else {
            Err(wprs_web_session::pam::PamCallError {
                code: 7,
                message: "denied".to_string(),
            })
        }
    }

    fn clear_password(&self, handle: &mut Self::Handle) {
        if let Some(mut pw) = handle.pw.take() {
            pw.clear();
        }
    }

    fn acct_mgmt(
        &self,
        handle: &mut Self::Handle,
    ) -> std::result::Result<(), wprs_web_session::pam::PamCallError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("acct:{}", handle.username));
        Ok(())
    }

    fn establish_cred(
        &self,
        handle: &mut Self::Handle,
    ) -> std::result::Result<(), wprs_web_session::pam::PamCallError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("setcred_est:{}", handle.username));
        Ok(())
    }

    fn open_session(
        &self,
        handle: &mut Self::Handle,
    ) -> std::result::Result<(), wprs_web_session::pam::PamCallError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("open:{}", handle.username));
        Ok(())
    }

    fn getenvlist(&self, _handle: &mut Self::Handle) -> Vec<(String, String)> {
        vec![("XDG_SESSION_ID".to_string(), "e2e-1".to_string())]
    }

    fn close_session(
        &self,
        handle: &mut Self::Handle,
    ) -> std::result::Result<(), wprs_web_session::pam::PamCallError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("close:{}", handle.username));
        self.closed_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn delete_cred(
        &self,
        handle: &mut Self::Handle,
    ) -> std::result::Result<(), wprs_web_session::pam::PamCallError> {
        self.events
            .lock()
            .unwrap()
            .push(format!("setcred_del:{}", handle.username));
        Ok(())
    }

    fn end(&self, handle: Self::Handle, status: i32) {
        self.events
            .lock()
            .unwrap()
            .push(format!("end:{}:{status}", handle.username));
    }
}

#[derive(Debug)]
struct E2eUserLookup {
    account: wprs_web_session::passwd::UserAccount,
}

impl wprs_web_session::passwd::UserLookup for E2eUserLookup {
    fn lookup_by_name(
        &self,
        username: &str,
    ) -> Result<Option<wprs_web_session::passwd::UserAccount>> {
        if username == self.account.username {
            Ok(Some(self.account.clone()))
        } else {
            Ok(None)
        }
    }

    fn supplementary_groups(
        &self,
        account: &wprs_web_session::passwd::UserAccount,
    ) -> Result<Vec<u32>> {
        Ok(vec![account.gid])
    }
}

#[derive(Debug)]
struct InProcessWorkerHandle {
    exited: Arc<AtomicBool>,
    stop_tx: Option<oneshot::Sender<()>>,
}

impl wprs_web_session::worker::WorkerHandle for InProcessWorkerHandle {
    fn try_wait(&mut self) -> Result<bool> {
        Ok(self.exited.load(Ordering::SeqCst))
    }

    fn request_terminate(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        self.exited.store(true, Ordering::SeqCst);
    }

    fn terminate_and_reap(&mut self, _grace: std::time::Duration) {
        self.request_terminate();
    }
}

#[derive(Debug)]
struct InProcessSeqpacketSpawner {
    rt: tokio::runtime::Handle,
    worker_state: Arc<ProxyState>,
    spawned_count: AtomicUsize,
}

impl wprs_web_session::worker::WorkerSpawner for InProcessSeqpacketSpawner {
    type Channel = OwnedFd;
    type Worker = InProcessWorkerHandle;

    fn spawn_worker(
        &self,
        _account: &wprs_web_session::passwd::UserAccount,
        _groups: &[u32],
        _env: &[(String, String)],
    ) -> Result<(Self::Channel, Self::Worker)> {
        let (front_fd, worker_fd) = wprs_web_session::fd_passing::create_seqpacket_pair()?;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let exited = Arc::new(AtomicBool::new(false));
        let exited_bg = Arc::clone(&exited);
        let state = Arc::clone(&self.worker_state);
        self.spawned_count.fetch_add(1, Ordering::SeqCst);

        self.rt.spawn(async move {
            let _ = serve_worker_fd(worker_fd, state, async {
                let _ = stop_rx.await;
            })
            .await;
            exited_bg.store(true, Ordering::SeqCst);
        });

        Ok((
            front_fd,
            InProcessWorkerHandle {
                exited,
                stop_tx: Some(stop_tx),
            },
        ))
    }
}

#[tokio::test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
async fn multi_user_end_to_end_login_concurrent_ws_rate_limits_logout_and_drop() {
    use std::sync::atomic::AtomicU64;

    use crate::multi_user::MultiUserFrontEnd;
    use crate::multi_user::SessionHelperClient;
    use crate::multi_user::UnixSessionHelperClient;

    let worker_rig = make_rig(
        "multiuser-worker",
        Authenticator::WorkerImplicit {
            username: "alice".to_string(),
        },
        true,
        true,
        true,
        true,
    );

    // Mock wprsd Unix socket (accepts multiple sequential/concurrent connections).
    let wprsd_listener = UnixListener::bind(&worker_rig.state.wprsd_socket).unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = wprsd_listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 64];
                if let Ok(n) = stream.read(&mut buf).await {
                    let mut reply = b"wprsd:".to_vec();
                    reply.extend_from_slice(&buf[..n]);
                    let _ = stream.write_all(&reply).await;
                }
            });
        }
    });

    // Mock audiofwd Unix socket.
    let audio_listener =
        UnixListener::bind(worker_rig.state.audiofwd_socket.as_ref().unwrap()).unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = audio_listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 64];
                if let Ok(n) = stream.read(&mut buf).await {
                    let mut reply = b"audio:".to_vec();
                    reply.extend_from_slice(&buf[..n]);
                    let _ = stream.write_all(&reply).await;
                }
            });
        }
    });

    let uid = nix::unistd::Uid::effective().as_raw();
    let gid = nix::unistd::Gid::effective().as_raw();
    let helper_sock = worker_rig.dir.join("session.sock");
    let (helper_listener, _helper_guard) =
        wprs_web_session::systemd::bind_control_socket(&helper_sock, 0o600, None).unwrap();

    let pam = Arc::new(E2ePamBackend {
        expected_password: "correct-password".to_string(),
        events: StdMutex::new(Vec::new()),
        closed_count: AtomicUsize::new(0),
    });
    let spawner = Arc::new(InProcessSeqpacketSpawner {
        rt: tokio::runtime::Handle::current(),
        worker_state: Arc::clone(&worker_rig.state),
        spawned_count: AtomicUsize::new(0),
    });
    let users = Arc::new(E2eUserLookup {
        account: wprs_web_session::passwd::UserAccount {
            username: "alice".to_string(),
            uid: uid.max(1000),
            gid,
            home: worker_rig.dir.clone(),
            shell: "/bin/sh".to_string(),
        },
    });
    #[derive(Debug)]
    struct TestIdGen(AtomicU64);
    impl wprs_web_session::session_manager::SessionIdGenerator for TestIdGen {
        fn generate(&self) -> Result<String> {
            Ok(format!("sid-{}", self.0.fetch_add(1, Ordering::SeqCst) + 1))
        }
    }

    let helper_mgr = Arc::new(wprs_web_session::session_manager::SessionManager::new(
        wprs_web_session::session_manager::SessionManagerPolicy {
            pam_service: "wprs-web".to_string(),
            min_uid: 1000,
            allow_root: false,
            max_sessions: 8,
            max_sessions_per_user: 4,
            session_ttl_ms: 60_000,
            terminate_grace: std::time::Duration::from_millis(100),
            runtime_dir_override: Some(worker_rig.dir.clone()),
            failure_delay_ms: (0, 0),
            max_concurrent_auths: wprs_web_session::session_manager::DEFAULT_MAX_CONCURRENT_AUTHS,
        },
        Arc::clone(&pam),
        Arc::clone(&spawner),
        users,
        Arc::new(TestIdGen(AtomicU64::new(0))),
        // Helper-side account cap of 3 (lower than front-end's 10 so we can
        // trigger BOTH helper-side 429 and front-end 429!).
        wprs_web_session::rate_limit::LoginRateLimiter::new(10, 3, 60_000, 64),
    ));

    let helper_stop = Arc::new(AtomicBool::new(false));
    let helper_stop_bg = Arc::clone(&helper_stop);
    let helper_mgr_bg = Arc::clone(&helper_mgr);
    let helper_thread = std::thread::spawn(move || {
        wprs_web_session::server::serve_control_listener(
            helper_listener,
            wprs_web_session::fd_passing::PeerPolicy::new(Some(uid), None).unwrap(),
            helper_mgr_bg,
            &helper_stop_bg,
            std::time::Duration::from_millis(25),
        )
        .unwrap();
    });

    // Spin up unprivileged --multi-user front-end TCP server.
    let helper_client = Arc::new(UnixSessionHelperClient::new(helper_sock.clone()));
    let multi_user = Arc::new(MultiUserFrontEnd::new(Arc::clone(&helper_client) as _));
    let front_state = Arc::new(
        ProxyState::new_multi_user(
            Arc::clone(&multi_user),
            StaticBundle::embedded(),
            true,
            true,
        )
        .with_allowed_hosts(AllowedHosts::any()),
    );
    // Front-end per-IP cap = 5, per-account = 10 -> helper per-account cap (3)
    // fires first on a single account, and front-end per-IP cap fires on 6th!
    *front_state.rate_limiter.lock().unwrap() = LoginRateLimiter::new(5, 10, 60_000, 64);

    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let host = format!("127.0.0.1:{}", addr.port());
    let origin = format!("https://{host}");
    let (tx_front_stop, rx_front_stop) = oneshot::channel::<()>();
    let front_srv = tokio::spawn(serve_tcp(tcp, None, Arc::clone(&front_state), async {
        let _ = rx_front_stop.await;
    }));

    // 1. GET /api/auth/status reports auth_mode == "pam", unauthenticated.
    let (status, _, body) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/auth/status")
            .header(header::HOST, &host)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["authenticated"], false);
    assert_eq!(json["auth_mode"], "pam");

    // 2. Unauthenticated /api/session and /ws are rejected with 401.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/session")
            .header(header::HOST, &host)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/ws")
            .header(header::HOST, &host)
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header(header::SEC_WEBSOCKET_VERSION, "13")
            .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // 3. POST /api/login succeeds, sets HttpOnly + SameSite=Strict + Secure
    // cookie with helper-authoritative Max-Age=60 (`P10`).
    let (status, headers, body) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header("x-forwarded-proto", "https")
            .header("x-forwarded-for", "198.51.100.50")
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"alice","password":"correct-password"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let set_cookie = headers.get(header::SET_COOKIE).unwrap().to_str().unwrap();
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Strict"));
    assert!(set_cookie.contains("Secure"));
    assert!(set_cookie.contains("Max-Age=60"));
    let login_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(login_json["authenticated"], true);
    assert_eq!(login_json["username"], "alice");
    let cookie = extract_cookie_pair(&headers);
    assert_eq!(spawner.spawned_count.load(Ordering::SeqCst), 1);

    // 4. Concurrent /api/session, /api/targets, /ws, and /ws-audio ALL flow
    // through the per-user worker over SCM_RIGHTS SOCK_SEQPACKET!
    let sess_fut = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/session")
            .header(header::HOST, &host)
            .header("x-forwarded-proto", "https")
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    );
    let targets_fut = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/targets")
            .header(header::HOST, &host)
            .header("x-forwarded-proto", "https")
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    );
    let ws_fut = async {
        let tcp_ws = TcpStream::connect(addr).await.unwrap();
        let (mut sender, conn) = client_http1::handshake(TokioIo::new(tcp_ws)).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.with_upgrades().await;
        });
        let resp = sender
            .send_request(
                Request::builder()
                    .method(Method::GET)
                    .uri("/ws")
                    .header(header::HOST, &host)
                    .header("x-forwarded-proto", "https")
                    .header(header::ORIGIN, &origin)
                    .header(header::COOKIE, &cookie)
                    .header(header::UPGRADE, "websocket")
                    .header(header::CONNECTION, "Upgrade")
                    .header(header::SEC_WEBSOCKET_VERSION, "13")
                    .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);
        let upgraded = hyper::upgrade::on(resp).await.unwrap();
        let mut ws = tokio_websockets::ClientBuilder::new().take_over(TokioIo::new(upgraded));
        ws.send(Message::binary(Bytes::from_static(b"hello-wprs")))
            .await
            .unwrap();
        let msg = ws.next().await.unwrap().unwrap();
        msg.as_payload().to_vec()
    };
    let audio_fut = async {
        let tcp_ws = TcpStream::connect(addr).await.unwrap();
        let (mut sender, conn) = client_http1::handshake(TokioIo::new(tcp_ws)).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.with_upgrades().await;
        });
        let resp = sender
            .send_request(
                Request::builder()
                    .method(Method::GET)
                    .uri("/ws-audio")
                    .header(header::HOST, &host)
                    .header("x-forwarded-proto", "https")
                    .header(header::ORIGIN, &origin)
                    .header(header::COOKIE, &cookie)
                    .header(header::UPGRADE, "websocket")
                    .header(header::CONNECTION, "Upgrade")
                    .header(header::SEC_WEBSOCKET_VERSION, "13")
                    .header(header::SEC_WEBSOCKET_KEY, "dGhlIHNhbXBsZSBub25jZQ==")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);
        let upgraded = hyper::upgrade::on(resp).await.unwrap();
        let mut ws = tokio_websockets::ClientBuilder::new().take_over(TokioIo::new(upgraded));
        ws.send(Message::binary(Bytes::from_static(b"pcm-frame")))
            .await
            .unwrap();
        let msg = ws.next().await.unwrap().unwrap();
        msg.as_payload().to_vec()
    };

    let ((s1, _, b1), (s2, _, b2), ws_reply, audio_reply) =
        tokio::join!(sess_fut, targets_fut, ws_fut, audio_fut);
    assert_eq!(s1, StatusCode::OK);
    let sess_json: serde_json::Value = serde_json::from_slice(&b1).unwrap();
    assert_eq!(sess_json["wprsd_reachable"], true);
    assert_eq!(sess_json["wayland_display"], "wprs-9");
    assert_eq!(s2, StatusCode::OK);
    let targets_json: serde_json::Value = serde_json::from_slice(&b2).unwrap();
    assert_eq!(targets_json["apps"][0]["id"], "foot");
    assert_eq!(ws_reply, b"wprsd:hello-wprs");
    assert_eq!(audio_reply, b"audio:pcm-frame");
    assert_eq!(worker_rig.systemd.starts.load(Ordering::SeqCst), 1);

    // 5. Brute-force triggers 429 + Retry-After from BOTH session helper AND front-end.
    for _ in 0..3 {
        let (st, _, _) = send_http(
            TcpStream::connect(addr).await.unwrap(),
            Request::builder()
                .method(Method::POST)
                .uri("/api/login")
                .header(header::HOST, &host)
                .header("x-forwarded-proto", "https")
                .header("x-forwarded-for", "203.0.113.99")
                .header(header::ORIGIN, &origin)
                .body(Full::new(Bytes::from_static(
                    br#"{"username":"bob","password":"wrong"}"#,
                )))
                .unwrap(),
        )
        .await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
    }
    // 4th attempt for "bob" passes front-end limiter (4 <= 5) and hits
    // wprs-web-session's defense-in-depth account limiter -> 429 + Retry-After.
    let (st, hdrs, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header("x-forwarded-proto", "https")
            .header("x-forwarded-for", "203.0.113.99")
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"bob","password":"wrong"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::TOO_MANY_REQUESTS);
    assert!(hdrs.contains_key(header::RETRY_AFTER));

    // 5th attempt consumes front-end IP cap; 6th hits front-end 429 + Retry-After.
    let _ = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header("x-forwarded-proto", "https")
            .header("x-forwarded-for", "203.0.113.99")
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"charlie","password":"wrong"}"#,
            )))
            .unwrap(),
    )
    .await;
    let (st, hdrs, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header("x-forwarded-proto", "https")
            .header("x-forwarded-for", "203.0.113.99")
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from_static(
                br#"{"username":"dave","password":"wrong"}"#,
            )))
            .unwrap(),
    )
    .await;
    assert_eq!(st, StatusCode::TOO_MANY_REQUESTS);
    assert!(hdrs.contains_key(header::RETRY_AFTER));

    // 6. POST /api/logout tears down worker, runs pam_close_session, and invalidates cookie.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::POST)
            .uri("/api/logout")
            .header(header::HOST, &host)
            .header("x-forwarded-proto", "https")
            .header(header::ORIGIN, &origin)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(pam.closed_count.load(Ordering::SeqCst), 1);
    assert_eq!(helper_mgr.active_count(), 0);

    // Cookie is now invalidated -> 401.
    let (status, _, _) = send_http(
        TcpStream::connect(addr).await.unwrap(),
        Request::builder()
            .method(Method::GET)
            .uri("/api/session")
            .header(header::HOST, &host)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // 7. Dropping front-end SEQPACKET fd directly (simulating abrupt front-end
    // crash without CloseSession) causes worker EOF exit and automatic PAM
    // session close via the helper's reaper thread.
    let direct_open = helper_client
        .open_session(
            "alice",
            wprs_web_session::zeroize::ZeroizingBytes::from_bytes(b"correct-password"),
            IpAddr::V4(Ipv4Addr::new(198, 51, 100, 52)),
        )
        .unwrap();
    let frontend_fd = match direct_open {
        crate::multi_user::HelperOpenResult::Opened { frontend_fd, .. } => frontend_fd,
        other => panic!("expected Opened, got {other:?}"),
    };
    assert_eq!(helper_mgr.active_count(), 1);
    drop(frontend_fd);
    let wait_until = BootTime::now() + std::time::Duration::from_secs(3);
    while pam.closed_count.load(Ordering::SeqCst) < 2 && BootTime::now() < wait_until {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(pam.closed_count.load(Ordering::SeqCst), 2);
    assert_eq!(helper_mgr.active_count(), 0);

    // Verify strict PAM call sequence for alice.
    let events = pam.events.lock().unwrap().clone();
    assert_eq!(
        &events[0..9],
        &[
            "start:alice",
            "rhost:alice:198.51.100.50",
            "auth:alice",
            "acct:alice",
            "setcred_est:alice",
            "open:alice",
            "close:alice",
            "setcred_del:alice",
            "end:alice:0",
        ]
    );

    let _ = tx_front_stop.send(());
    front_srv.await.unwrap().unwrap();
    helper_stop.store(true, Ordering::Release);
    helper_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&worker_rig.dir);
}

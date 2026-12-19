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

//! Live OS subprocess integration test exercising `wprs-web-proxy --multi-user`
//! <-> `wprs-web-session` control server <-> real `wprs-web-proxy --worker-fd`
//! child process spawned via [`PrivilegeDroppingSpawner`] without requiring
//! root.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Result;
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
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::net::UnixListener;
use tokio::sync::oneshot;
use tokio_websockets::Message;
use wprs_protocol::time::BootTime;
use wprs_web_proxy::multi_user::MultiUserFrontEnd;
use wprs_web_proxy::multi_user::UnixSessionHelperClient;
use wprs_web_proxy::origin::AllowedHosts;
use wprs_web_proxy::server::ProxyState;
use wprs_web_proxy::server::serve_tcp;
use wprs_web_proxy::static_assets::StaticBundle;
use wprs_web_session::config::WorkerLaunchConfig;
use wprs_web_session::fd_passing::PeerPolicy;
use wprs_web_session::pam::PamCallError;
use wprs_web_session::pam::PamSessionBackend;
use wprs_web_session::passwd::UserAccount;
use wprs_web_session::passwd::UserLookup;
use wprs_web_session::rate_limit::LoginRateLimiter;
use wprs_web_session::server::serve_control_listener;
use wprs_web_session::session_manager::DEFAULT_MAX_CONCURRENT_AUTHS;
use wprs_web_session::session_manager::SessionIdGenerator;
use wprs_web_session::session_manager::SessionManager;
use wprs_web_session::session_manager::SessionManagerPolicy;
use wprs_web_session::systemd::bind_control_socket;
use wprs_web_session::worker::PrivilegeDroppingSpawner;
use wprs_web_session::zeroize::ZeroizingBytes;

#[derive(Debug)]
struct SubprocessPamHandle {
    pw: Option<ZeroizingBytes>,
}

#[derive(Debug)]
struct SubprocessPam {
    password: String,
    closed: AtomicUsize,
}

impl PamSessionBackend for SubprocessPam {
    type Handle = SubprocessPamHandle;

    fn start(
        &self,
        _service: &str,
        _username: &str,
        password: ZeroizingBytes,
    ) -> Result<Self::Handle> {
        Ok(SubprocessPamHandle { pw: Some(password) })
    }

    fn set_rhost(&self, _handle: &mut Self::Handle, _client_ip: &str) -> Result<(), PamCallError> {
        Ok(())
    }

    fn authenticate(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        if handle
            .pw
            .as_ref()
            .is_some_and(|p| p.as_bytes() == self.password.as_bytes())
        {
            Ok(())
        } else {
            Err(PamCallError {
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

    fn acct_mgmt(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn establish_cred(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn open_session(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn getenvlist(&self, _handle: &mut Self::Handle) -> Vec<(String, String)> {
        vec![("XDG_SESSION_ID".to_string(), "subproc-1".to_string())]
    }

    fn close_session(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn delete_cred(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn end(&self, _handle: Self::Handle, _last_status: i32) {}
}

#[derive(Debug)]
struct CurrentUserLookup {
    account: UserAccount,
}

impl UserLookup for CurrentUserLookup {
    fn lookup_by_name(&self, username: &str) -> Result<Option<UserAccount>> {
        if username == self.account.username {
            Ok(Some(self.account.clone()))
        } else {
            Ok(None)
        }
    }

    fn supplementary_groups(&self, account: &UserAccount) -> Result<Vec<u32>> {
        Ok(vec![account.gid])
    }
}

#[derive(Debug)]
struct SeqGen(AtomicU64);

impl SessionIdGenerator for SeqGen {
    fn generate(&self) -> Result<String> {
        Ok(format!(
            "subproc-sess-{}",
            self.0.fetch_add(1, Ordering::SeqCst) + 1
        ))
    }
}

async fn send_http(
    addr: std::net::SocketAddr,
    req: Request<Full<Bytes>>,
) -> (StatusCode, http::HeaderMap, Bytes) {
    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = client_http1::handshake(TokioIo::new(stream)).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, body)
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn real_worker_subprocess_serves_targets_ws_audio_and_exits_on_logout_and_shutdown() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-multiuser-subproc-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();

    let wprsd_sock = dir.join("wprs.sock");
    let ctrl_sock = dir.join("wprsd-ctrl.sock");
    let audio_sock = dir.join("audiofwd.sock");
    let session_sock = dir.join("session.sock");

    let wprsd_listener = UnixListener::bind(&wprsd_sock).unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = wprsd_listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 64];
                if let Ok(n) = stream.read(&mut buf).await {
                    let mut reply = b"real-worker-wprsd:".to_vec();
                    reply.extend_from_slice(&buf[..n]);
                    let _ = stream.write_all(&reply).await;
                }
            });
        }
    });

    let audio_listener = UnixListener::bind(&audio_sock).unwrap();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = audio_listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 64];
                if let Ok(n) = stream.read(&mut buf).await {
                    let mut reply = b"real-worker-audio:".to_vec();
                    reply.extend_from_slice(&buf[..n]);
                    let _ = stream.write_all(&reply).await;
                }
            });
        }
    });

    let uid = nix::unistd::Uid::effective().as_raw();
    let gid = nix::unistd::Gid::effective().as_raw();
    let current_user = nix::unistd::User::from_uid(nix::unistd::Uid::effective())
        .unwrap()
        .unwrap();

    let worker_cfg = WorkerLaunchConfig {
        proxy_bin: PathBuf::from(env!("CARGO_BIN_EXE_wprs-web-proxy")),
        auto_start_desktop: false,
        desktop_service: "wprs-desktop.service".to_string(),
        allow_de: vec!["sway".to_string()],
        allow_desktop_app: vec![],
        apps_config: None,
        app_desktop_dirs: vec![],
        wprsd_socket: Some(wprsd_sock),
        wprsd_control_socket: Some(ctrl_sock),
        audiofwd_socket: Some(audio_sock),
        log_level: "warn".to_string(),
        runtime_dir_override: Some(dir.clone()),
    };

    let pam = Arc::new(SubprocessPam {
        password: "subproc-secret-password".to_string(),
        closed: AtomicUsize::new(0),
    });
    let mgr = Arc::new(SessionManager::new(
        SessionManagerPolicy {
            pam_service: "wprs-web".to_string(),
            min_uid: uid.min(1000),
            allow_root: uid == 0,
            max_sessions: 4,
            max_sessions_per_user: 2,
            session_ttl_ms: 60_000,
            terminate_grace: Duration::from_secs(2),
            runtime_dir_override: Some(dir.clone()),
            failure_delay_ms: (0, 0),
            max_concurrent_auths: DEFAULT_MAX_CONCURRENT_AUTHS,
        },
        Arc::clone(&pam),
        Arc::new(PrivilegeDroppingSpawner::new(worker_cfg)),
        Arc::new(CurrentUserLookup {
            account: UserAccount {
                username: current_user.name.clone(),
                uid,
                gid,
                home: dir.clone(),
                shell: "/bin/sh".to_string(),
            },
        }),
        Arc::new(SeqGen(AtomicU64::new(0))),
        LoginRateLimiter::new(10, 5, 60_000, 32),
    ));

    let (helper_listener, _helper_guard) = bind_control_socket(&session_sock, 0o600, None).unwrap();
    let helper_stop = Arc::new(AtomicBool::new(false));
    let helper_stop_bg = Arc::clone(&helper_stop);
    let mgr_bg = Arc::clone(&mgr);
    let helper_thread = std::thread::spawn(move || {
        serve_control_listener(
            helper_listener,
            PeerPolicy::new(Some(uid), None).unwrap(),
            mgr_bg,
            &helper_stop_bg,
            Duration::from_millis(25),
        )
        .unwrap();
    });

    let multi_user = Arc::new(MultiUserFrontEnd::new(Arc::new(
        UnixSessionHelperClient::new(session_sock),
    )));
    let front_state = Arc::new(
        ProxyState::new_multi_user(
            Arc::clone(&multi_user),
            StaticBundle::embedded(),
            false,
            true,
        )
        .with_allowed_hosts(AllowedHosts::any()),
    );
    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let host = format!("127.0.0.1:{}", addr.port());
    let origin = format!("http://{host}");
    let (tx_stop, rx_stop) = oneshot::channel::<()>();
    let front_srv = tokio::spawn(serve_tcp(tcp, None, Arc::clone(&front_state), async {
        let _ = rx_stop.await;
    }));

    // Login spawns a real `wprs-web-proxy --worker-fd <fd>` child process!
    let body = serde_json::json!({
        "username": current_user.name,
        "password": "subproc-secret-password",
    })
    .to_string();
    let (status, headers, _) = send_http(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/api/login")
            .header(header::HOST, &host)
            .header(header::ORIGIN, &origin)
            .body(Full::new(Bytes::from(body)))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let cookie = headers
        .get(header::SET_COOKIE)
        .unwrap()
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_string();
    assert_eq!(mgr.active_count(), 1);

    // GET /api/targets hits the real worker subprocess and reflects `--allow-de sway`.
    let (status, _, body) = send_http(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/api/targets")
            .header(header::HOST, &host)
            .header(header::COOKIE, &cookie)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let targets: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(targets["desktop_environments"], serde_json::json!(["sway"]));

    // WebSocket /ws and /ws-audio flow end-to-end through the real worker binary.
    for (path, req_payload, expected) in [
        (
            "/ws",
            b"frame-1".as_slice(),
            b"real-worker-wprsd:frame-1".as_slice(),
        ),
        (
            "/ws-audio",
            b"pcm-1".as_slice(),
            b"real-worker-audio:pcm-1".as_slice(),
        ),
    ] {
        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut sender, conn) = client_http1::handshake(TokioIo::new(stream)).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.with_upgrades().await;
        });
        let resp = sender
            .send_request(
                Request::builder()
                    .method(Method::GET)
                    .uri(path)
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
        let upgraded = hyper::upgrade::on(resp).await.unwrap();
        let mut ws = tokio_websockets::ClientBuilder::new().take_over(TokioIo::new(upgraded));
        ws.send(Message::binary(Bytes::copy_from_slice(req_payload)))
            .await
            .unwrap();
        let msg = ws.next().await.unwrap().unwrap();
        assert_eq!(msg.as_payload().as_ref(), expected);
    }

    // POST /api/logout reaps the real child worker and closes the PAM session.
    let (status, _, _) = send_http(
        addr,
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
    let wait_until = BootTime::now() + Duration::from_secs(3);
    while (pam.closed.load(Ordering::SeqCst) < 1 || mgr.active_count() > 0)
        && BootTime::now() < wait_until
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(pam.closed.load(Ordering::SeqCst), 1);
    assert_eq!(mgr.active_count(), 0);

    let _ = tx_stop.send(());
    front_srv.await.unwrap().unwrap();
    helper_stop.store(true, Ordering::Release);
    helper_thread.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

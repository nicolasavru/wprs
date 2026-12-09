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

//! HTTP/1.1 + WebSocket router, TCP/TLS listener, and `--worker-fd` supervisor
//! serving mode.

use std::convert::Infallible;
use std::future::Future;
use std::mem;
use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use bytes::Bytes;
use http::HeaderValue;
use http::Method;
use http::Request;
use http::Response;
use http::StatusCode;
use http::header;
use http_body_util::BodyExt;
use http_body_util::Full;
use http_body_util::Limited;
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use nix::fcntl::FcntlArg;
use nix::fcntl::FdFlag;
use nix::fcntl::fcntl;
use serde::Serialize;
use serde_derive::Deserialize;
use serde_derive::Serialize as DeriveSerialize;
use tokio::net::TcpListener;
use tokio::net::UnixListener;
use tokio::net::UnixStream;
use tokio_rustls::TlsAcceptor;
use tracing::debug;
use tracing::warn;

use crate::auth::Authenticator;
use crate::auth::LoginResult;
use crate::desktop_entry::validate_desktop_environment;
use crate::origin::Scheme;
use crate::origin::effective_client_ip;
use crate::origin::effective_scheme;
use crate::origin::validate_same_origin;
use crate::rate_limit::LoginRateLimiter;
use crate::session::SessionStore;
use crate::session::extract_session_cookie;
use crate::session::format_clear_cookie;
use crate::session::format_set_cookie;
use crate::session_control::LaunchError;
use crate::session_control::SessionController;
use crate::static_assets::StaticBundle;
use crate::static_assets::apply_security_headers;
use crate::ws_bridge::bridge_ws_and_unix;
use crate::ws_bridge::server_stream;
use crate::ws_bridge::validate_ws_upgrade;

/// Maximum JSON request body accepted on `/api/*` endpoints (64 KiB).
const MAX_API_BODY_BYTES: usize = 64 * 1024;

/// Shared immutable/synchronized server state across all client connections.
#[derive(Debug)]
pub struct ProxyState {
    pub auth: Authenticator,
    pub sessions: Mutex<SessionStore>,
    pub rate_limiter: Mutex<LoginRateLimiter>,
    pub static_bundle: StaticBundle,
    pub session_control: SessionController,
    pub wprsd_socket: PathBuf,
    pub audiofwd_socket: Option<PathBuf>,
    pub trust_proxy: bool,
    pub coop_coep: bool,
    start_instant: Instant,
}

impl ProxyState {
    /// Creates a new [`ProxyState`] with default bounded session and rate-limit
    /// tables.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        auth: Authenticator,
        static_bundle: StaticBundle,
        session_control: SessionController,
        wprsd_socket: PathBuf,
        audiofwd_socket: Option<PathBuf>,
        trust_proxy: bool,
        coop_coep: bool,
    ) -> Self {
        Self {
            auth,
            sessions: Mutex::new(SessionStore::default()),
            rate_limiter: Mutex::new(LoginRateLimiter::default()),
            static_bundle,
            session_control,
            wprsd_socket,
            audiofwd_socket,
            trust_proxy,
            coop_coep,
            start_instant: Instant::now(),
        }
    }

    fn now_ms(&self) -> u64 {
        // Offset by 1_000 ms so fresh timestamps never equal 0.
        1_000u64.saturating_add(
            u64::try_from(self.start_instant.elapsed().as_millis()).unwrap_or(u64::MAX),
        )
    }

    fn authenticated_user(&self, headers: &http::HeaderMap) -> Option<String> {
        if let Some(implicit) = self.auth.implicit_username() {
            return Some(implicit.to_string());
        }
        let token = extract_session_cookie(headers)?;
        let now_ms = self.now_ms();
        self.sessions.lock().unwrap().validate(token, now_ms)
    }
}

#[derive(Debug, DeriveSerialize)]
struct ErrorBody<'a> {
    error: &'a str,
}

#[derive(Debug, DeriveSerialize)]
struct AuthStatusResponse {
    authenticated: bool,
    auth_mode: &'static str,
    username: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LoginRequest {
    #[serde(default)]
    username: Option<String>,
    #[serde(default)]
    password: Option<String>,
    #[serde(default)]
    token: Option<String>,
}

#[derive(Debug, DeriveSerialize)]
struct LoginOkResponse {
    authenticated: bool,
    username: String,
}

#[derive(Debug, DeriveSerialize)]
struct OkStatusResponse {
    ok: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LaunchRequest {
    target_id: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct DesktopStartRequest {
    #[serde(default)]
    de: Option<String>,
}

#[derive(Debug, DeriveSerialize)]
struct DesktopStartResponse {
    started: bool,
    de: Option<&'static str>,
}

fn json_response<T: Serialize>(status: StatusCode, body: &T) -> Response<Full<Bytes>> {
    let payload = serde_json::to_vec(body)
        .unwrap_or_else(|_| b"{\"error\":\"Serialization error.\"}".to_vec());
    let mut resp = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-store")
        .body(Full::new(Bytes::from(payload)))
        .unwrap();
    apply_security_headers(resp.headers_mut(), false);
    resp
}

fn error_response(status: StatusCode, message: &str) -> Response<Full<Bytes>> {
    json_response(status, &ErrorBody { error: message })
}

async fn read_json_body<T: serde::de::DeserializeOwned>(
    body: Incoming,
) -> std::result::Result<T, Response<Full<Bytes>>> {
    let collected = Limited::new(body, MAX_API_BODY_BYTES)
        .collect()
        .await
        .map_err(|_| {
            error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request body exceeds size limit.",
            )
        })?;
    let bytes = collected.to_bytes();
    serde_json::from_slice(&bytes)
        .map_err(|_| error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body."))
}

async fn read_optional_json_body<T: serde::de::DeserializeOwned + Default>(
    body: Incoming,
) -> std::result::Result<T, Response<Full<Bytes>>> {
    let collected = Limited::new(body, MAX_API_BODY_BYTES)
        .collect()
        .await
        .map_err(|_| {
            error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request body exceeds size limit.",
            )
        })?;
    let bytes = collected.to_bytes();
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    serde_json::from_slice(&bytes)
        .map_err(|_| error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body."))
}

fn enforce_same_origin_or_403(
    headers: &http::HeaderMap,
    scheme: Scheme,
) -> std::result::Result<(), Response<Full<Bytes>>> {
    validate_same_origin(headers, scheme).map_err(|err| {
        debug!(error = %err, "Rejected request failing same-origin Origin validation.");
        error_response(StatusCode::FORBIDDEN, "Same-origin check failed.")
    })
}

async fn handle_login(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
    peer_ip: IpAddr,
    scheme: Scheme,
) -> Response<Full<Bytes>> {
    if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
        return resp;
    }

    let client_ip = effective_client_ip(peer_ip, state.trust_proxy, req.headers());
    let payload: LoginRequest = match read_json_body(req.into_body()).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    if let Some(username) = state.auth.implicit_username() {
        return json_response(
            StatusCode::OK,
            &LoginOkResponse {
                authenticated: true,
                username: username.to_string(),
            },
        );
    }

    let now_ms = state.now_ms();
    let account_key = state
        .auth
        .rate_limit_account_key(payload.username.as_deref());
    let rate_res =
        state
            .rate_limiter
            .lock()
            .unwrap()
            .check_and_record(client_ip, account_key, now_ms);
    if let Err(limit) = rate_res {
        let mut resp = error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many login attempts; try again later.",
        );
        if let Ok(val) = HeaderValue::from_str(&limit.retry_after_secs.to_string()) {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        return resp;
    }

    match state
        .auth
        .authenticate(payload.username, payload.password, payload.token)
        .await
    {
        Ok(LoginResult::Authenticated { username }) => {
            let (session_id, max_age_secs) = {
                let mut sessions = state.sessions.lock().unwrap();
                match sessions.create(username.clone(), state.now_ms()) {
                    Ok(id) => (id, sessions.max_ttl_secs()),
                    Err(err) => {
                        warn!(error = %err, "Failed to allocate session token.");
                        return error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "Failed to create session.",
                        );
                    },
                }
            };
            let cookie = format_set_cookie(&session_id, scheme.is_secure(), max_age_secs);
            let mut resp = json_response(
                StatusCode::OK,
                &LoginOkResponse {
                    authenticated: true,
                    username,
                },
            );
            if let Ok(val) = HeaderValue::from_str(&cookie) {
                resp.headers_mut().insert(header::SET_COOKIE, val);
            }
            resp
        },
        Ok(LoginResult::Rejected) => {
            error_response(StatusCode::UNAUTHORIZED, "Invalid credentials.")
        },
        Err(err) => {
            warn!(error = %err, "Authentication backend error.");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Authentication backend error.",
            )
        },
    }
}

fn handle_logout(
    state: &ProxyState,
    req: &Request<Incoming>,
    scheme: Scheme,
) -> Response<Full<Bytes>> {
    if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
        return resp;
    }
    if let Some(token) = extract_session_cookie(req.headers()) {
        state.sessions.lock().unwrap().revoke(token);
    }
    let mut resp = json_response(StatusCode::OK, &OkStatusResponse { ok: true });
    let clear = format_clear_cookie(scheme.is_secure());
    if let Ok(val) = HeaderValue::from_str(&clear) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

async fn handle_ws_upgrade(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
    scheme: Scheme,
    socket_path: Option<PathBuf>,
    trigger_auto_start: bool,
) -> Response<Full<Bytes>> {
    if state.authenticated_user(req.headers()).is_none() {
        return error_response(StatusCode::UNAUTHORIZED, "Authentication required.");
    }
    if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
        return resp;
    }
    let accept_key = match validate_ws_upgrade(req.method(), req.headers()) {
        Ok(key) => key,
        Err(err) => {
            debug!(error = %err, "Rejected malformed WebSocket upgrade request.");
            return error_response(
                StatusCode::BAD_REQUEST,
                "Invalid WebSocket upgrade request.",
            );
        },
    };

    let Some(path) = socket_path else {
        return error_response(
            StatusCode::NOT_FOUND,
            "WebSocket backend is not configured.",
        );
    };

    if trigger_auto_start && let Err(err) = state.session_control.maybe_auto_start_desktop().await {
        warn!(error = %err, "Desktop auto-start failed.");
    }

    let unix_stream = match UnixStream::connect(&path).await {
        Ok(stream) => stream,
        Err(err) => {
            debug!(path = %path.display(), error = %err, "Failed to connect to Unix backend socket.");
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Backend Unix socket is unavailable.",
            );
        },
    };

    let on_upgrade = hyper::upgrade::on(req);
    tokio::spawn(async move {
        match on_upgrade.await {
            Ok(upgraded) => {
                let ws = server_stream(TokioIo::new(upgraded));
                if let Err(err) = bridge_ws_and_unix(ws, unix_stream).await {
                    debug!(error = %err, "WebSocket bridge closed with error.");
                }
            },
            Err(err) => {
                debug!(error = %err, "HTTP connection upgrade failed.");
            },
        }
    });

    Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header(header::UPGRADE, "websocket")
        .header(header::CONNECTION, "Upgrade")
        .header(header::SEC_WEBSOCKET_ACCEPT, accept_key)
        .body(Full::new(Bytes::new()))
        .unwrap()
}

fn handle_static(state: &ProxyState, method: &Method, path: &str) -> Response<Full<Bytes>> {
    if method != Method::GET && method != Method::HEAD {
        return error_response(StatusCode::METHOD_NOT_ALLOWED, "Method not allowed.");
    }
    let Some(asset) = state.static_bundle.resolve(path) else {
        return error_response(StatusCode::NOT_FOUND, "Not found.");
    };
    let content_len = asset.body.len();
    let body_bytes = if method == Method::HEAD {
        Bytes::new()
    } else {
        match asset.body {
            std::borrow::Cow::Borrowed(slice) => Bytes::from_static(slice),
            std::borrow::Cow::Owned(vec) => Bytes::from(vec),
        }
    };
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, asset.content_type)
        .header(header::CACHE_CONTROL, asset.cache_control);
    if method == Method::HEAD {
        builder = builder.header(header::CONTENT_LENGTH, content_len);
    }
    let mut resp = builder.body(Full::new(body_bytes)).unwrap();
    apply_security_headers(resp.headers_mut(), state.coop_coep);
    resp
}

/// Top-level HTTP request handler shared across TCP, TLS, and `--worker-fd`
/// transports.
pub async fn handle_http_request(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
    peer_ip: IpAddr,
    tls_active: bool,
) -> std::result::Result<Response<Full<Bytes>>, Infallible> {
    let scheme = effective_scheme(tls_active, state.trust_proxy, req.headers());
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = match (method.clone(), path.as_str()) {
        (Method::GET, "/api/auth/status") => {
            let username = state.authenticated_user(req.headers());
            json_response(
                StatusCode::OK,
                &AuthStatusResponse {
                    authenticated: username.is_some(),
                    auth_mode: state.auth.mode().as_str(),
                    username,
                },
            )
        },
        (Method::POST, "/api/login") => handle_login(state, req, peer_ip, scheme).await,
        (Method::POST, "/api/logout") => handle_logout(&state, &req, scheme),
        (Method::GET, "/api/session") => {
            if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                let status = state.session_control.session_status().await;
                json_response(StatusCode::OK, &status)
            }
        },
        (Method::GET, "/api/targets") => {
            if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                let targets = state.session_control.public_targets();
                json_response(StatusCode::OK, &targets)
            }
        },
        (Method::POST, "/api/launch") => {
            if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
                resp
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                match read_json_body::<LaunchRequest>(req.into_body()).await {
                    Err(resp) => resp,
                    Ok(payload) => match state.session_control.launch_app(&payload.target_id).await
                    {
                        Ok(launched) => json_response(StatusCode::OK, &launched),
                        Err(LaunchError::UnknownTarget(_)) => {
                            error_response(StatusCode::NOT_FOUND, "Unknown launch target.")
                        },
                        Err(LaunchError::SpawnFailed(err)) => {
                            warn!(error = %err, "Allowlisted app launch failed.");
                            error_response(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "Failed to launch target.",
                            )
                        },
                    },
                }
            }
        },
        (Method::POST, "/api/desktop/start") => {
            if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
                resp
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                match read_optional_json_body::<DesktopStartRequest>(req.into_body()).await {
                    Err(resp) => resp,
                    Ok(payload) => {
                        if let Some(de) = payload.de.as_deref()
                            && validate_desktop_environment(de).is_err()
                        {
                            error_response(
                                StatusCode::BAD_REQUEST,
                                "Desktop environment is not in the server allowlist.",
                            )
                        } else {
                            match state
                                .session_control
                                .start_desktop(payload.de.as_deref())
                                .await
                            {
                                Ok(de) => json_response(
                                    StatusCode::OK,
                                    &DesktopStartResponse { started: true, de },
                                ),
                                Err(err) => {
                                    warn!(error = %err, "Failed to start desktop service.");
                                    error_response(
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "Failed to start desktop service.",
                                    )
                                },
                            }
                        }
                    },
                }
            }
        },
        (Method::POST, "/api/desktop/stop") => {
            if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
                resp
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                match state.session_control.stop_desktop().await {
                    Ok(()) => json_response(StatusCode::OK, &OkStatusResponse { ok: true }),
                    Err(err) => {
                        warn!(error = %err, "Failed to stop desktop service.");
                        error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "Failed to stop desktop service.",
                        )
                    },
                }
            }
        },
        (Method::GET, "/ws") => {
            let sock = Some(state.wprsd_socket.clone());
            handle_ws_upgrade(state, req, scheme, sock, true).await
        },
        (Method::GET, "/ws-audio") => {
            let sock = state.audiofwd_socket.clone();
            handle_ws_upgrade(state, req, scheme, sock, false).await
        },
        _ if path.starts_with("/api/") || path == "/ws" || path == "/ws-audio" => {
            error_response(StatusCode::NOT_FOUND, "Not found.")
        },
        _ => handle_static(&state, &method, &path),
    };

    Ok(resp)
}

async fn serve_http1_connection<I>(io: I, state: Arc<ProxyState>, peer_ip: IpAddr, tls_active: bool)
where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let service =
        service_fn(move |req| handle_http_request(Arc::clone(&state), req, peer_ip, tls_active));
    if let Err(err) = http1::Builder::new()
        .serve_connection(TokioIo::new(io), service)
        .with_upgrades()
        .await
    {
        debug!(error = %err, "HTTP/1.1 connection closed.");
    }
}

fn is_transient_accept_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::ConnectionRefused
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::Interrupted
    )
}

/// Serves HTTP (or HTTPS when `tls_acceptor` is `Some`) on `listener` until
/// `shutdown` resolves.
pub async fn serve_tcp<F>(
    listener: TcpListener,
    tls_acceptor: Option<TlsAcceptor>,
    state: Arc<ProxyState>,
    shutdown: F,
) -> Result<()>
where
    F: Future<Output = ()>,
{
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            _ = &mut shutdown => return Ok(()),
            accepted = listener.accept() => {
                let (stream, peer_addr) = match accepted {
                    Ok(pair) => pair,
                    Err(err) => {
                        if is_transient_accept_error(&err) {
                            debug!(error = %err, "Ignoring transient TCP accept error.");
                        } else {
                            warn!(error = %err, "TCP accept error; backing off briefly.");
                            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        }
                        continue;
                    },
                };
                let _ = stream.set_nodelay(true);
                let peer_ip = peer_addr.ip();
                let state = Arc::clone(&state);
                match tls_acceptor.clone() {
                    Some(acceptor) => {
                        tokio::spawn(async move {
                            match acceptor.accept(stream).await {
                                Ok(tls_stream) => {
                                    serve_http1_connection(tls_stream, state, peer_ip, true).await;
                                },
                                Err(err) => {
                                    debug!(peer = %peer_ip, error = %err, "TLS handshake failed.");
                                },
                            }
                        });
                    },
                    None => {
                        tokio::spawn(async move {
                            serve_http1_connection(stream, state, peer_ip, false).await;
                        });
                    },
                }
            },
        }
    }
}

fn getsockopt_i32(fd: RawFd, opt: libc::c_int) -> Result<libc::c_int> {
    let mut val: libc::c_int = 0;
    let mut len: libc::socklen_t = mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: `val` and `len` are valid stack pointers matching `sizeof(c_int)`.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            opt,
            (&mut val as *mut libc::c_int).cast::<libc::c_void>(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("getsockopt(fd={fd}, opt={opt}) failed."));
    }
    Ok(val)
}

/// Serves single-user HTTP/WebSocket traffic over an inherited `AF_UNIX`
/// `SOCK_STREAM` file descriptor (`--worker-fd`).
///
/// Accepts either an already-connected socketpair stream (for example
/// `UnixStream::pair()`) or a listening Unix socket (`SO_ACCEPTCONN != 0`).
pub async fn serve_worker_fd<F>(raw_fd: RawFd, state: Arc<ProxyState>, shutdown: F) -> Result<()>
where
    F: Future<Output = ()>,
{
    if raw_fd < 0 {
        bail!("--worker-fd must be non-negative (got {raw_fd}).");
    }
    // Validate socket type before taking ownership so an invalid fd fails
    // cleanly without closing an unrelated descriptor.
    let domain = getsockopt_i32(raw_fd, libc::SO_DOMAIN)?;
    if domain != libc::AF_UNIX {
        bail!("--worker-fd {raw_fd} is not an AF_UNIX socket (SO_DOMAIN={domain}).");
    }
    let sock_type = getsockopt_i32(raw_fd, libc::SO_TYPE)?;
    if sock_type != libc::SOCK_STREAM {
        bail!("--worker-fd {raw_fd} is not a SOCK_STREAM socket (SO_TYPE={sock_type}).");
    }
    let is_listening = getsockopt_i32(raw_fd, libc::SO_ACCEPTCONN)? != 0;

    // SAFETY: The caller passes a supervisor-inherited file descriptor whose
    // sole ownership transfers to this worker process.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    fcntl(&owned, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
        .context("Failed to set FD_CLOEXEC on --worker-fd.")?;

    let loopback_ip = IpAddr::V4(Ipv4Addr::LOCALHOST);

    if is_listening {
        let std_listener = std::os::unix::net::UnixListener::from(owned);
        std_listener
            .set_nonblocking(true)
            .context("Failed to set --worker-fd listener nonblocking.")?;
        let listener = UnixListener::from_std(std_listener)
            .context("Failed to register --worker-fd listener with Tokio.")?;

        tokio::pin!(shutdown);
        loop {
            tokio::select! {
                _ = &mut shutdown => return Ok(()),
                accepted = listener.accept() => {
                    let (stream, _) = match accepted {
                        Ok(pair) => pair,
                        Err(err) => {
                            if is_transient_accept_error(&err) {
                                debug!(error = %err, "Ignoring transient worker Unix accept error.");
                            } else {
                                warn!(error = %err, "Worker Unix accept error; backing off briefly.");
                                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                            }
                            continue;
                        },
                    };
                    let state = Arc::clone(&state);
                    tokio::spawn(async move {
                        serve_http1_connection(stream, state, loopback_ip, false).await;
                    });
                },
            }
        }
    } else {
        let std_stream = std::os::unix::net::UnixStream::from(owned);
        std_stream
            .set_nonblocking(true)
            .context("Failed to set --worker-fd stream nonblocking.")?;
        let stream = UnixStream::from_std(std_stream)
            .context("Failed to register --worker-fd stream with Tokio.")?;

        tokio::select! {
            _ = shutdown => Ok(()),
            _ = serve_http1_connection(stream, state, loopback_ip, false) => Ok(()),
        }
    }
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;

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
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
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
use nix::fcntl::OFlag;
use nix::fcntl::fcntl;
use serde::Serialize;
use serde_derive::Deserialize;
use serde_derive::Serialize as DeriveSerialize;
use tokio::io::Interest;
use tokio::io::unix::AsyncFd;
use tokio::net::TcpListener;
use tokio::net::UnixListener;
use tokio::net::UnixStream;
use tokio::task::JoinSet;
use tokio_rustls::TlsAcceptor;
use tracing::debug;
use tracing::warn;
use wprs_web_session::fd_passing::recv_fd_over_seqpacket;
use wprs_web_session::zeroize::ZeroizingBytes;

use crate::auth::Authenticator;
use crate::auth::LoginResult;
use crate::multi_user::MultiUserFrontEnd;
use crate::multi_user::MultiUserLoginOutcome;
use crate::multi_user::WorkerProxyError;
use crate::multi_user::proxy_request_to_worker;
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
    pub session_control: Option<SessionController>,
    pub multi_user: Option<Arc<MultiUserFrontEnd>>,
    pub wprsd_socket: PathBuf,
    pub audiofwd_socket: Option<PathBuf>,
    pub trust_proxy: bool,
    pub coop_coep: bool,
    start_instant: Instant,
}

impl ProxyState {
    /// Creates a single-user or `--worker-fd` [`ProxyState`] with default
    /// bounded session and rate-limit tables.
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
            session_control: Some(session_control),
            multi_user: None,
            wprsd_socket,
            audiofwd_socket,
            trust_proxy,
            coop_coep,
            start_instant: Instant::now(),
        }
    }

    /// Creates an unprivileged `--multi-user` front-end [`ProxyState`] backed
    /// by `wprs-web-session`.
    pub fn new_multi_user(
        multi_user: Arc<MultiUserFrontEnd>,
        static_bundle: StaticBundle,
        trust_proxy: bool,
        coop_coep: bool,
    ) -> Self {
        Self {
            auth: Authenticator::MultiUserPam,
            sessions: Mutex::new(SessionStore::default()),
            rate_limiter: Mutex::new(LoginRateLimiter::default()),
            static_bundle,
            session_control: None,
            multi_user: Some(multi_user),
            wprsd_socket: PathBuf::new(),
            audiofwd_socket: None,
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
        if let Some(multi_user) = &self.multi_user {
            let token = extract_session_cookie(headers)?;
            return multi_user
                .lookup(token, self.now_ms())
                .map(|session| session.username);
        }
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
        drop(payload.password.map(ZeroizingBytes::from_string));
        drop(payload.token.map(ZeroizingBytes::from_string));
        let mut resp = error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many login attempts; try again later.",
        );
        if let Ok(val) = HeaderValue::from_str(&limit.retry_after_secs.to_string()) {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        return resp;
    }

    if let Some(multi_user) = &state.multi_user {
        let Some(username) = payload.username.filter(|u| !u.is_empty()) else {
            drop(payload.password.map(ZeroizingBytes::from_string));
            return error_response(StatusCode::UNAUTHORIZED, "Invalid credentials.");
        };
        let Some(password) = payload.password.filter(|p| !p.is_empty()) else {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid credentials.");
        };
        let secret = ZeroizingBytes::from_string(password);
        return match multi_user
            .login(username, secret, client_ip, state.now_ms())
            .await
        {
            MultiUserLoginOutcome::Authenticated {
                cookie,
                username,
                max_age_secs,
            } => {
                let set_cookie = format_set_cookie(&cookie, scheme.is_secure(), max_age_secs);
                let mut resp = json_response(
                    StatusCode::OK,
                    &LoginOkResponse {
                        authenticated: true,
                        username,
                    },
                );
                if let Ok(val) = HeaderValue::from_str(&set_cookie) {
                    resp.headers_mut().insert(header::SET_COOKIE, val);
                }
                resp
            },
            MultiUserLoginOutcome::AuthFailed => {
                error_response(StatusCode::UNAUTHORIZED, "Invalid credentials.")
            },
            MultiUserLoginOutcome::RateLimited { retry_after_secs } => {
                let mut resp = error_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    "Too many login attempts; try again later.",
                );
                if let Ok(val) = HeaderValue::from_str(&retry_after_secs.to_string()) {
                    resp.headers_mut().insert(header::RETRY_AFTER, val);
                }
                resp
            },
            MultiUserLoginOutcome::BackendUnavailable(_) => error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Session service is unavailable.",
            ),
        };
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

async fn handle_logout(
    state: &ProxyState,
    req: &Request<Incoming>,
    scheme: Scheme,
) -> Response<Full<Bytes>> {
    if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
        return resp;
    }
    if let Some(token) = extract_session_cookie(req.headers()) {
        if let Some(multi_user) = &state.multi_user {
            multi_user.revoke(token).await;
        } else {
            state.sessions.lock().unwrap().revoke(token);
        }
    }
    let mut resp = json_response(StatusCode::OK, &OkStatusResponse { ok: true });
    let clear = format_clear_cookie(scheme.is_secure());
    if let Ok(val) = HeaderValue::from_str(&clear) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

async fn handle_multi_user_worker_route(
    state: Arc<ProxyState>,
    multi_user: Arc<MultiUserFrontEnd>,
    req: Request<Incoming>,
    scheme: Scheme,
    origin_before_auth: bool,
    origin_after_auth: bool,
    is_ws_upgrade: bool,
) -> Response<Full<Bytes>> {
    if origin_before_auth && let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
        return resp;
    }
    let Some(cookie) = extract_session_cookie(req.headers()).map(str::to_string) else {
        return error_response(StatusCode::UNAUTHORIZED, "Authentication required.");
    };
    let Some(session) = multi_user.lookup(&cookie, state.now_ms()) else {
        return error_response(StatusCode::UNAUTHORIZED, "Authentication required.");
    };
    if origin_after_auth && let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
        return resp;
    }

    match proxy_request_to_worker(&session.channel, req, scheme, is_ws_upgrade).await {
        Ok(resp) => resp,
        Err(WorkerProxyError::SessionChannelDead(err)) => {
            debug!(error = %err, "Per-user worker session channel closed; clearing session.");
            multi_user.revoke(&cookie).await;
            let mut resp = error_response(StatusCode::UNAUTHORIZED, "Session has ended.");
            let clear = format_clear_cookie(scheme.is_secure());
            if let Ok(val) = HeaderValue::from_str(&clear) {
                resp.headers_mut().insert(header::SET_COOKIE, val);
            }
            resp
        },
        Err(WorkerProxyError::PayloadTooLarge) => error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body exceeds size limit.",
        ),
        Err(WorkerProxyError::BadUpgrade(err)) => {
            debug!(error = %err, "Rejected malformed WebSocket upgrade request.");
            error_response(
                StatusCode::BAD_REQUEST,
                "Invalid WebSocket upgrade request.",
            )
        },
        Err(WorkerProxyError::UpstreamError(err)) => {
            warn!(error = %err, "Failed proxying request to per-user worker.");
            error_response(
                StatusCode::BAD_GATEWAY,
                "Per-user worker failed to handle request.",
            )
        },
    }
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

    if trigger_auto_start
        && let Some(ctrl) = &state.session_control
        && let Err(err) = ctrl.maybe_auto_start_desktop().await
    {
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
        (Method::POST, "/api/logout") => handle_logout(&state, &req, scheme).await,
        (Method::GET, "/api/session") => {
            if let Some(multi_user) = state.multi_user.clone() {
                handle_multi_user_worker_route(state, multi_user, req, scheme, false, false, false)
                    .await
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                let ctrl = state
                    .session_control
                    .as_ref()
                    .expect("single-user ProxyState must have session_control");
                let status = ctrl.session_status().await;
                json_response(StatusCode::OK, &status)
            }
        },
        (Method::GET, "/api/targets") => {
            if let Some(multi_user) = state.multi_user.clone() {
                handle_multi_user_worker_route(state, multi_user, req, scheme, false, false, false)
                    .await
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                let ctrl = state
                    .session_control
                    .as_ref()
                    .expect("single-user ProxyState must have session_control");
                let targets = ctrl.public_targets();
                json_response(StatusCode::OK, &targets)
            }
        },
        (Method::POST, "/api/launch") => {
            if let Some(multi_user) = state.multi_user.clone() {
                handle_multi_user_worker_route(state, multi_user, req, scheme, true, false, false)
                    .await
            } else if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
                resp
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                let ctrl = state
                    .session_control
                    .as_ref()
                    .expect("single-user ProxyState must have session_control");
                match read_json_body::<LaunchRequest>(req.into_body()).await {
                    Err(resp) => resp,
                    Ok(payload) => match ctrl.launch_app(&payload.target_id).await {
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
            if let Some(multi_user) = state.multi_user.clone() {
                handle_multi_user_worker_route(state, multi_user, req, scheme, true, false, false)
                    .await
            } else if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
                resp
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                let ctrl = state
                    .session_control
                    .as_ref()
                    .expect("single-user ProxyState must have session_control");
                match read_optional_json_body::<DesktopStartRequest>(req.into_body()).await {
                    Err(resp) => resp,
                    Ok(payload) => {
                        if let Some(de) = payload.de.as_deref()
                            && ctrl.validate_desktop_environment(de).is_err()
                        {
                            error_response(
                                StatusCode::BAD_REQUEST,
                                "Desktop environment is not in the server allowlist.",
                            )
                        } else {
                            match ctrl.start_desktop(payload.de.as_deref()).await {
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
            if let Some(multi_user) = state.multi_user.clone() {
                handle_multi_user_worker_route(state, multi_user, req, scheme, true, false, false)
                    .await
            } else if let Err(resp) = enforce_same_origin_or_403(req.headers(), scheme) {
                resp
            } else if state.authenticated_user(req.headers()).is_none() {
                error_response(StatusCode::UNAUTHORIZED, "Authentication required.")
            } else {
                let ctrl = state
                    .session_control
                    .as_ref()
                    .expect("single-user ProxyState must have session_control");
                match ctrl.stop_desktop().await {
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
            if let Some(multi_user) = state.multi_user.clone() {
                handle_multi_user_worker_route(state, multi_user, req, scheme, false, true, true)
                    .await
            } else {
                let sock = Some(state.wprsd_socket.clone());
                handle_ws_upgrade(state, req, scheme, sock, true).await
            }
        },
        (Method::GET, "/ws-audio") => {
            if let Some(multi_user) = state.multi_user.clone() {
                handle_multi_user_worker_route(state, multi_user, req, scheme, false, true, true)
                    .await
            } else {
                let sock = state.audiofwd_socket.clone();
                handle_ws_upgrade(state, req, scheme, sock, false).await
            }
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
    let mut reap_interval = state
        .multi_user
        .as_ref()
        .map(|mu| tokio::time::interval(mu.reap_interval()));

    loop {
        let reap_tick = async {
            match reap_interval.as_mut() {
                Some(interval) => {
                    interval.tick().await;
                },
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            _ = &mut shutdown => {
                if let Some(multi_user) = &state.multi_user {
                    multi_user.shutdown_all().await;
                }
                return Ok(());
            },
            _ = reap_tick => {
                if let Some(multi_user) = &state.multi_user {
                    multi_user.sweep_expired(state.now_ms()).await;
                }
            },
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
            (&raw mut val).cast::<libc::c_void>(),
            &raw mut len,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("getsockopt(fd={fd}, opt={opt}) failed."));
    }
    Ok(val)
}

fn set_fd_nonblocking(fd: &OwnedFd) -> Result<()> {
    let raw = fcntl(fd, FcntlArg::F_GETFL).context("fcntl(F_GETFL) on --worker-fd failed.")?;
    let mut flags = OFlag::from_bits_retain(raw);
    flags.insert(OFlag::O_NONBLOCK);
    fcntl(fd, FcntlArg::F_SETFL(flags))
        .context("fcntl(F_SETFL, O_NONBLOCK) on --worker-fd failed.")?;
    Ok(())
}

/// Serves single-user HTTP/WebSocket traffic over an inherited `AF_UNIX`
/// `SOCK_STREAM` or `SOCK_SEQPACKET` file descriptor (`--worker-fd`).
///
/// Supports:
/// - An `AF_UNIX` `SOCK_SEQPACKET` channel delivering incoming `AF_UNIX`
///   `SOCK_STREAM` connection descriptors via `SCM_RIGHTS` (used by
///   `wprs-web-session` + `wprs-web-proxy --multi-user`), exiting cleanly on
///   EOF when the front-end closes the session channel.
/// - An already-connected `SOCK_STREAM` socketpair (for example
///   `UnixStream::pair()`).
/// - A listening `SOCK_STREAM` Unix socket (`SO_ACCEPTCONN != 0`).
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
    if sock_type != libc::SOCK_STREAM && sock_type != libc::SOCK_SEQPACKET {
        bail!(
            "--worker-fd {raw_fd} is neither SOCK_STREAM nor SOCK_SEQPACKET (SO_TYPE={sock_type})."
        );
    }
    let is_listening = if sock_type == libc::SOCK_STREAM {
        getsockopt_i32(raw_fd, libc::SO_ACCEPTCONN)? != 0
    } else {
        false
    };

    // SAFETY: The caller passes a supervisor-inherited file descriptor whose
    // sole ownership transfers to this worker process.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    fcntl(&owned, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
        .context("Failed to set FD_CLOEXEC on --worker-fd.")?;

    let loopback_ip = IpAddr::V4(Ipv4Addr::LOCALHOST);

    if sock_type == libc::SOCK_SEQPACKET {
        set_fd_nonblocking(&owned)?;
        // SAFETY:
        // Operation: `AsyncFd::register_with_interest(owned, Interest::READABLE)`.
        // Contract: `owned.as_raw_fd()` must remain a valid open descriptor
        // referring to the same file description for the lifetime of `AsyncFd`
        // and return the same raw fd on every call.
        // Evidence: `owned` is an exclusively owned `OwnedFd` validated as an
        // open `AF_UNIX` `SOCK_SEQPACKET` socket above, and `async_fd` is never
        // mutated via `get_mut()`.
        let async_fd = unsafe { AsyncFd::register_with_interest(owned, Interest::READABLE) }
            .context("Failed to register --worker-fd SEQPACKET channel with Tokio.")?;
        let mut conns: JoinSet<()> = JoinSet::new();

        tokio::pin!(shutdown);
        loop {
            while conns.try_join_next().is_some() {}
            tokio::select! {
                _ = &mut shutdown => {
                    conns.abort_all();
                    return Ok(());
                },
                ready = async_fd.readable() => {
                    let mut guard = ready.context("Error polling --worker-fd SEQPACKET channel.")?;
                    match guard.try_io(|inner| recv_fd_over_seqpacket(inner.as_fd())) {
                        Ok(Ok(Some(conn_fd))) => {
                            let conn_raw = conn_fd.as_raw_fd();
                            let valid = matches!(
                                (
                                    getsockopt_i32(conn_raw, libc::SO_DOMAIN),
                                    getsockopt_i32(conn_raw, libc::SO_TYPE),
                                ),
                                (Ok(libc::AF_UNIX), Ok(libc::SOCK_STREAM))
                            );
                            if !valid {
                                warn!(fd = conn_raw, "Ignoring non-AF_UNIX-SOCK_STREAM fd received on worker channel.");
                                continue;
                            }
                            let std_stream = std::os::unix::net::UnixStream::from(conn_fd);
                            if let Err(err) = std_stream.set_nonblocking(true) {
                                warn!(error = %err, "Failed setting received worker connection nonblocking.");
                                continue;
                            }
                            match UnixStream::from_std(std_stream) {
                                Ok(stream) => {
                                    let state = Arc::clone(&state);
                                    conns.spawn(async move {
                                        serve_http1_connection(stream, state, loopback_ip, false).await;
                                    });
                                },
                                Err(err) => {
                                    warn!(error = %err, "Failed registering received worker connection with Tokio.");
                                },
                            }
                        },
                        Ok(Ok(None)) => {
                            debug!("Worker SEQPACKET session channel reached EOF; exiting cleanly.");
                            conns.abort_all();
                            return Ok(());
                        },
                        Ok(Err(err))
                            if matches!(
                                err.kind(),
                                std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe
                            ) =>
                        {
                            debug!(error = %err, "Worker SEQPACKET session channel disconnected; exiting.");
                            conns.abort_all();
                            return Ok(());
                        },
                        Ok(Err(err)) => {
                            warn!(error = %err, "Error receiving fd on --worker-fd SEQPACKET channel.");
                        },
                        Err(_would_block) => continue,
                    }
                },
            }
        }
    }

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

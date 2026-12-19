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

//! Unprivileged `--multi-user` front-end client talking to `wprs-web-session`
//! and proxying authenticated HTTP/1.1 + WebSocket traffic to per-user workers
//! over anonymous `SOCK_SEQPACKET` `SCM_RIGHTS` channels.

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::net::IpAddr;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use bytes::Bytes;
use http::HeaderMap;
use http::HeaderName;
use http::HeaderValue;
use http::Request;
use http::Response;
use http::StatusCode;
use http::header;
use http_body_util::BodyExt;
use http_body_util::Full;
use http_body_util::Limited;
use hyper::body::Incoming;
use hyper::client::conn::http1 as client_http1;
use hyper_util::rt::TokioIo;
use nix::fcntl::FcntlArg;
use nix::fcntl::OFlag;
use nix::fcntl::fcntl;
use rand::TryRng;
use rand::rngs::SysRng;
use tokio::io::Interest;
use tokio::io::unix::AsyncFd;
use tokio::net::UnixStream;
use tokio::sync::watch;
use tracing::debug;
use tracing::warn;
use wprs_web_session::fd_passing::create_stream_pair;
use wprs_web_session::fd_passing::send_fd_over_seqpacket;
use wprs_web_session::protocol::ControlRequest;
use wprs_web_session::protocol::ControlResponse;
use wprs_web_session::protocol::recv_response;
use wprs_web_session::protocol::send_request;
use wprs_web_session::zeroize::ZeroizingBytes;

use crate::auth::strip_worker_response_headers;
use crate::origin::Scheme;
use crate::session::DEFAULT_MAX_SESSIONS;
use crate::session::DEFAULT_SESSION_IDLE_TTL_MS;
use crate::session::DEFAULT_SESSION_MAX_TTL_MS;
use crate::ws_bridge::validate_ws_upgrade;

const HELPER_OPEN_TIMEOUT: Duration = Duration::from_secs(15);
const HELPER_CLOSE_TIMEOUT: Duration = Duration::from_secs(5);
const WORKER_CHANNEL_SEND_TIMEOUT: Duration = Duration::from_secs(5);
const PROXIED_API_BODY_TIMEOUT: Duration = Duration::from_secs(10);
const WORKER_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_PROXIED_API_BODY_BYTES: usize = 64 * 1024;
const MAX_WORKER_RESPONSE_BYTES: usize = 1024 * 1024;
const DEFAULT_FRONTEND_REAP_INTERVAL: Duration = Duration::from_secs(30);

/// Error sending a connection file descriptor over a per-user `SOCK_SEQPACKET`
/// channel.
#[derive(Debug)]
pub enum SessionChannelError {
    Dead(io::Error),
    Other(anyhow::Error),
}

impl fmt::Display for SessionChannelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dead(err) => write!(f, "Per-user worker channel closed: {err}"),
            Self::Other(err) => write!(f, "Failed sending connection fd to worker: {err}"),
        }
    }
}

impl std::error::Error for SessionChannelError {}

/// Non-blocking front-end half of a per-user `AF_UNIX` `SOCK_SEQPACKET`
/// session channel.
#[derive(Debug)]
pub struct SessionChannel {
    // Safety invariant: `inner` owns a registered `OwnedFd` and is NEVER
    // mutated through `get_mut()` or `get_inner_mut()` to replace or close the
    // underlying descriptor while registered with Tokio's reactor (`U56`).
    inner: AsyncFd<OwnedFd>,
}

fn set_nonblocking_fd(fd: &OwnedFd) -> Result<()> {
    let raw = fcntl(fd, FcntlArg::F_GETFL).context("fcntl(F_GETFL) on session channel failed.")?;
    let mut flags = OFlag::from_bits_retain(raw);
    flags.insert(OFlag::O_NONBLOCK);
    fcntl(fd, FcntlArg::F_SETFL(flags)).context("fcntl(F_SETFL, O_NONBLOCK) failed.")?;
    Ok(())
}

impl SessionChannel {
    /// Registers an `AF_UNIX` `SOCK_SEQPACKET` descriptor received from
    /// `wprs-web-session` as non-blocking with Tokio's reactor.
    pub fn new(fd: OwnedFd) -> Result<Self> {
        set_nonblocking_fd(&fd)?;
        // SAFETY:
        // Operation: `AsyncFd::register_with_interest(fd, Interest::WRITABLE)`.
        // Contract: `fd.as_raw_fd()` must be a valid open descriptor referring
        // to the same file description for the entire lifetime of `AsyncFd`,
        // with `as_raw_fd()` always returning that same descriptor.
        // Evidence: `fd` is an owned `OwnedFd` whose type invariant guarantees
        // it stays open until `AsyncFd` drops it; `self.inner` is private and
        // its safety invariant forbids `get_mut()`/`get_inner_mut()` mutations.
        let inner = unsafe { AsyncFd::register_with_interest(fd, Interest::WRITABLE) }
            .context("Failed to register worker SEQPACKET channel with Tokio.")?;
        Ok(Self { inner })
    }

    /// Passes a per-request `AF_UNIX` `SOCK_STREAM` worker endpoint to the
    /// user's worker process via `SCM_RIGHTS`.
    pub async fn send_connection_fd(&self, fd: BorrowedFd<'_>) -> Result<(), SessionChannelError> {
        let send_fut = async {
            loop {
                let mut guard = self
                    .inner
                    .writable()
                    .await
                    .map_err(|err| SessionChannelError::Other(err.into()))?;
                match guard.try_io(|inner| send_fd_over_seqpacket(inner.as_fd(), fd)) {
                    Ok(Ok(())) => return Ok(()),
                    Ok(Err(err))
                        if matches!(
                            err.kind(),
                            io::ErrorKind::BrokenPipe
                                | io::ErrorKind::ConnectionReset
                                | io::ErrorKind::NotConnected
                        ) =>
                    {
                        return Err(SessionChannelError::Dead(err));
                    },
                    Ok(Err(err)) => return Err(SessionChannelError::Other(err.into())),
                    Err(_would_block) => continue,
                }
            }
        };

        match tokio::time::timeout(WORKER_CHANNEL_SEND_TIMEOUT, send_fut).await {
            Ok(res) => res,
            Err(_) => Err(SessionChannelError::Other(anyhow!(
                "Timed out passing connection fd to per-user worker."
            ))),
        }
    }
}

/// Validated front-end multi-user session metadata returned on cookie hit.
#[derive(Debug, Clone)]
pub struct ValidatedMultiUserSession<C> {
    pub backend_session_id: String,
    pub username: String,
    pub uid: u32,
    pub channel: C,
    pub cancel_rx: watch::Receiver<bool>,
}

/// Result of looking up a session cookie in [`MultiUserSessionStore`].
#[derive(Debug)]
pub enum SessionLookup<C> {
    Valid(ValidatedMultiUserSession<C>),
    Expired {
        backend_session_id: String,
        channel: C,
    },
    Missing,
}

#[derive(Debug)]
struct MultiUserSessionEntry<C> {
    backend_session_id: String,
    username: String,
    uid: u32,
    channel: C,
    created_ms: u64,
    last_seen_ms: u64,
    max_ttl_ms: u64,
    cancel_tx: watch::Sender<bool>,
}

impl<C> MultiUserSessionEntry<C> {
    fn is_expired(&self, now_ms: u64, idle_ttl_ms: u64) -> bool {
        now_ms.saturating_sub(self.last_seen_ms) >= idle_ttl_ms
            || now_ms.saturating_sub(self.created_ms) >= self.max_ttl_ms
    }

    fn into_evicted(self) -> (String, C) {
        let _ = self.cancel_tx.send(true);
        (self.backend_session_id, self.channel)
    }
}

/// Bounded front-end session table mapping 256-bit CSPRNG cookies to per-user
/// backend sessions and worker channels.
#[derive(Debug)]
pub struct MultiUserSessionStore<C> {
    sessions: HashMap<String, MultiUserSessionEntry<C>>,
    idle_ttl_ms: u64,
    max_ttl_ms: u64,
    max_sessions: usize,
}

impl<C> Default for MultiUserSessionStore<C> {
    fn default() -> Self {
        Self::new(
            DEFAULT_SESSION_IDLE_TTL_MS,
            DEFAULT_SESSION_MAX_TTL_MS,
            DEFAULT_MAX_SESSIONS,
        )
    }
}

impl<C> MultiUserSessionStore<C> {
    /// Creates a bounded session table with explicit idle/absolute TTLs and
    /// capacity.
    pub fn new(idle_ttl_ms: u64, max_ttl_ms: u64, max_sessions: usize) -> Self {
        assert!(idle_ttl_ms > 0, "Session idle TTL must be non-zero.");
        assert!(max_ttl_ms > 0, "Session max TTL must be non-zero.");
        assert!(max_sessions > 0, "Session max_sessions must be non-zero.");
        Self {
            sessions: HashMap::new(),
            idle_ttl_ms,
            max_ttl_ms,
            max_sessions,
        }
    }

    /// Returns the default absolute session lifetime in whole seconds for `Max-Age`.
    pub fn max_ttl_secs(&self) -> u64 {
        (self.max_ttl_ms / 1000).max(1)
    }

    /// Removes and returns all sessions expired at `now_ms`.
    pub fn sweep_expired(&mut self, now_ms: u64) -> Vec<(String, C)> {
        let idle = self.idle_ttl_ms;
        let expired_keys: Vec<String> = self
            .sessions
            .iter()
            .filter(|(_, entry)| entry.is_expired(now_ms, idle))
            .map(|(k, _)| k.clone())
            .collect();
        let mut evicted = Vec::with_capacity(expired_keys.len());
        for key in expired_keys {
            if let Some(entry) = self.sessions.remove(&key) {
                evicted.push(entry.into_evicted());
            }
        }
        evicted
    }

    fn evict_if_full(&mut self, now_ms: u64) -> Vec<(String, C)> {
        if self.sessions.len() < self.max_sessions {
            return Vec::new();
        }
        let mut evicted = self.sweep_expired(now_ms);
        if self.sessions.len() < self.max_sessions {
            return evicted;
        }
        if let Some(oldest_cookie) = self
            .sessions
            .iter()
            .min_by_key(|(_, entry)| entry.last_seen_ms)
            .map(|(k, _)| k.clone())
            && let Some(entry) = self.sessions.remove(&oldest_cookie)
        {
            evicted.push(entry.into_evicted());
        }
        evicted
    }

    /// Inserts a session with a caller-supplied cookie token and explicit
    /// absolute lifetime `max_ttl_ms` (from `wprs-web-session`'s authoritative
    /// `ttl_secs`), returning any expired or LRU-evicted backend sessions that
    /// must be closed.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_session_with_ttl(
        &mut self,
        cookie: String,
        backend_session_id: String,
        username: String,
        uid: u32,
        channel: C,
        now_ms: u64,
        max_ttl_ms: u64,
    ) -> Vec<(String, C)> {
        let evicted = self.evict_if_full(now_ms);
        let (cancel_tx, _) = watch::channel(false);
        self.sessions.insert(
            cookie,
            MultiUserSessionEntry {
                backend_session_id,
                username,
                uid,
                channel,
                created_ms: now_ms,
                last_seen_ms: now_ms,
                max_ttl_ms: max_ttl_ms.max(1_000),
                cancel_tx,
            },
        );
        evicted
    }

    /// Inserts a session with a caller-supplied cookie token using the store's
    /// default `max_ttl_ms`, returning any expired or LRU-evicted sessions.
    pub fn insert_session(
        &mut self,
        cookie: String,
        backend_session_id: String,
        username: String,
        uid: u32,
        channel: C,
        now_ms: u64,
    ) -> Vec<(String, C)> {
        self.insert_session_with_ttl(
            cookie,
            backend_session_id,
            username,
            uid,
            channel,
            now_ms,
            self.max_ttl_ms,
        )
    }

    /// Mints a 256-bit OS-CSPRNG cookie mapped to the backend session with an
    /// explicit absolute lifetime `max_ttl_ms`, returning `(cookie_token,
    /// evicted_sessions)`.
    pub fn create_with_ttl(
        &mut self,
        backend_session_id: String,
        username: String,
        uid: u32,
        channel: C,
        now_ms: u64,
        max_ttl_ms: u64,
    ) -> Result<(String, Vec<(String, C)>)> {
        let mut raw = [0u8; 32];
        SysRng
            .try_fill_bytes(&mut raw)
            .map_err(|err| anyhow!("Failed to read OS CSPRNG for session cookie: {err}."))?;
        let token = URL_SAFE_NO_PAD.encode(raw);
        let evicted = self.insert_session_with_ttl(
            token.clone(),
            backend_session_id,
            username,
            uid,
            channel,
            now_ms,
            max_ttl_ms,
        );
        Ok((token, evicted))
    }

    /// Mints a 256-bit OS-CSPRNG cookie mapped to the backend session using the
    /// store's default `max_ttl_ms`.
    pub fn create(
        &mut self,
        backend_session_id: String,
        username: String,
        uid: u32,
        channel: C,
        now_ms: u64,
    ) -> Result<(String, Vec<(String, C)>)> {
        self.create_with_ttl(
            backend_session_id,
            username,
            uid,
            channel,
            now_ms,
            self.max_ttl_ms,
        )
    }

    /// Looks up `cookie` at `now_ms`, refreshing `last_seen_ms` on hit or
    /// removing and returning the expired session on expiry.
    pub fn validate(&mut self, cookie: &str, now_ms: u64) -> SessionLookup<C>
    where
        C: Clone,
    {
        let idle = self.idle_ttl_ms;
        let expired = match self.sessions.get(cookie) {
            Some(entry) => entry.is_expired(now_ms, idle),
            None => return SessionLookup::Missing,
        };
        if expired {
            if let Some(entry) = self.sessions.remove(cookie) {
                let (backend_session_id, channel) = entry.into_evicted();
                return SessionLookup::Expired {
                    backend_session_id,
                    channel,
                };
            }
            return SessionLookup::Missing;
        }
        let Some(entry) = self.sessions.get_mut(cookie) else {
            return SessionLookup::Missing;
        };
        entry.last_seen_ms = now_ms;
        SessionLookup::Valid(ValidatedMultiUserSession {
            backend_session_id: entry.backend_session_id.clone(),
            username: entry.username.clone(),
            uid: entry.uid,
            channel: entry.channel.clone(),
            cancel_rx: entry.cancel_tx.subscribe(),
        })
    }

    /// Removes `cookie`, cancels active tunnels, and returns
    /// `(backend_session_id, channel)` if present.
    pub fn revoke(&mut self, cookie: &str) -> Option<(String, C)> {
        self.sessions
            .remove(cookie)
            .map(MultiUserSessionEntry::into_evicted)
    }

    /// Drains all tracked sessions on proxy shutdown and cancels active tunnels.
    pub fn drain_all(&mut self) -> Vec<(String, C)> {
        self.sessions
            .drain()
            .map(|(_, entry)| entry.into_evicted())
            .collect()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.sessions.len()
    }
}

/// Reply returned by [`SessionHelperClient::open_session`].
#[derive(Debug)]
pub enum HelperOpenResult {
    Opened {
        session_id: String,
        username: String,
        uid: u32,
        ttl_secs: u64,
        frontend_fd: OwnedFd,
    },
    AuthFailed,
    RateLimited {
        retry_after_secs: u64,
    },
    Error(String),
}

/// Synchronous RPC client communicating with `wprs-web-session` over its
/// `AF_UNIX` control socket.
pub trait SessionHelperClient: Send + Sync + fmt::Debug {
    fn open_session(
        &self,
        username: &str,
        password: ZeroizingBytes,
        client_ip: IpAddr,
    ) -> Result<HelperOpenResult>;

    fn close_session(&self, session_id: &str) -> Result<()>;
}

/// Production [`SessionHelperClient`] talking to `wprs-web-session` over
/// `--session-socket`.
#[derive(Debug, Clone)]
pub struct UnixSessionHelperClient {
    socket_path: PathBuf,
}

impl UnixSessionHelperClient {
    /// Creates a client targeting `socket_path`.
    pub fn new(socket_path: PathBuf) -> Self {
        Self { socket_path }
    }
}

impl SessionHelperClient for UnixSessionHelperClient {
    fn open_session(
        &self,
        username: &str,
        password: ZeroizingBytes,
        client_ip: IpAddr,
    ) -> Result<HelperOpenResult> {
        let stream = StdUnixStream::connect(&self.socket_path).with_context(|| {
            format!(
                "Failed to connect to wprs-web-session socket {}.",
                self.socket_path.display()
            )
        })?;
        stream
            .set_read_timeout(Some(HELPER_OPEN_TIMEOUT))
            .context("Failed setting read timeout on session helper socket.")?;
        stream
            .set_write_timeout(Some(HELPER_OPEN_TIMEOUT))
            .context("Failed setting write timeout on session helper socket.")?;

        let password_str = String::from_utf8(password.as_bytes().to_vec())
            .context("Password is not valid UTF-8.")?;
        drop(password);
        let req = ControlRequest::OpenSession {
            username: username.to_string(),
            password: password_str,
            client_ip: client_ip.to_string(),
        };
        let send_res = send_request(stream.as_fd(), &req);
        // Immediately wipe the owned password String inside `req` even if writing fails.
        if let ControlRequest::OpenSession { password, .. } = req {
            drop(ZeroizingBytes::from_string(password));
        }
        send_res?;

        let (resp, fd) = recv_response(stream.as_fd())?;
        match resp {
            ControlResponse::SessionOpened {
                session_id,
                username,
                uid,
                ttl_secs,
            } => {
                let frontend_fd = fd.ok_or_else(|| {
                    anyhow!("wprs-web-session returned SessionOpened without a channel fd.")
                })?;
                Ok(HelperOpenResult::Opened {
                    session_id,
                    username,
                    uid,
                    ttl_secs: ttl_secs.max(1),
                    frontend_fd,
                })
            },
            ControlResponse::AuthFailed { .. } => Ok(HelperOpenResult::AuthFailed),
            ControlResponse::RateLimited { retry_after_secs } => {
                Ok(HelperOpenResult::RateLimited { retry_after_secs })
            },
            ControlResponse::Error { message } => Ok(HelperOpenResult::Error(message)),
            other => bail!("Unexpected response from wprs-web-session: {other:?}."),
        }
    }

    fn close_session(&self, session_id: &str) -> Result<()> {
        let stream = StdUnixStream::connect(&self.socket_path).with_context(|| {
            format!(
                "Failed to connect to wprs-web-session socket {} for CloseSession.",
                self.socket_path.display()
            )
        })?;
        stream
            .set_read_timeout(Some(HELPER_CLOSE_TIMEOUT))
            .context("Failed setting read timeout on CloseSession socket.")?;
        stream
            .set_write_timeout(Some(HELPER_CLOSE_TIMEOUT))
            .context("Failed setting write timeout on CloseSession socket.")?;

        send_request(
            stream.as_fd(),
            &ControlRequest::CloseSession {
                session_id: session_id.to_string(),
            },
        )?;
        let (resp, _) = recv_response(stream.as_fd())?;
        match resp {
            ControlResponse::Ok {} => Ok(()),
            ControlResponse::Error { message } => {
                bail!("wprs-web-session CloseSession failed: {message}");
            },
            other => bail!("Unexpected CloseSession response from wprs-web-session: {other:?}."),
        }
    }
}

/// Outcome of handling `POST /api/login` in `--multi-user` mode.
#[derive(Debug)]
pub enum MultiUserLoginOutcome {
    Authenticated {
        cookie: String,
        username: String,
        max_age_secs: u64,
    },
    AuthFailed,
    RateLimited {
        retry_after_secs: u64,
    },
    BackendUnavailable(String),
}

/// Front-end coordinator managing multi-user cookies, per-user `SOCK_SEQPACKET`
/// channels, and lifecycle notifications to `wprs-web-session`.
#[derive(Debug)]
pub struct MultiUserFrontEnd {
    client: Arc<dyn SessionHelperClient>,
    sessions: Mutex<MultiUserSessionStore<Arc<SessionChannel>>>,
    reap_interval: Duration,
}

impl MultiUserFrontEnd {
    /// Creates a front-end coordinator backed by `client` with default bounded
    /// session TTLs and capacity.
    pub fn new(client: Arc<dyn SessionHelperClient>) -> Self {
        Self {
            client,
            sessions: Mutex::new(MultiUserSessionStore::default()),
            reap_interval: DEFAULT_FRONTEND_REAP_INTERVAL,
        }
    }

    /// Creates a front-end coordinator with explicit session store and periodic
    /// expiry sweep interval.
    pub fn with_store(
        client: Arc<dyn SessionHelperClient>,
        store: MultiUserSessionStore<Arc<SessionChannel>>,
        reap_interval: Duration,
    ) -> Self {
        Self {
            client,
            sessions: Mutex::new(store),
            reap_interval,
        }
    }

    /// Returns the periodic expiry-sweep interval for `serve_tcp`.
    pub fn reap_interval(&self) -> Duration {
        self.reap_interval
    }

    async fn close_backend_session(&self, session_id: String) {
        let client = Arc::clone(&self.client);
        let sid_log = session_id.clone();
        let res = tokio::task::spawn_blocking(move || client.close_session(&session_id)).await;
        match res {
            Ok(Ok(())) => {},
            Ok(Err(err)) => {
                debug!(session_id = %sid_log, error = %err, "Failed notifying wprs-web-session of CloseSession.");
            },
            Err(err) => {
                warn!(session_id = %sid_log, error = %err, "CloseSession worker task panicked.");
            },
        }
    }

    fn spawn_close_backend_sessions(&self, evicted: Vec<(String, Arc<SessionChannel>)>) {
        for (session_id, channel) in evicted {
            // Drop the front-end's channel fd immediately so the worker
            // observes EOF even before CloseSession completes.
            drop(channel);
            let client = Arc::clone(&self.client);
            tokio::spawn(async move {
                let sid_log = session_id.clone();
                let res =
                    tokio::task::spawn_blocking(move || client.close_session(&session_id)).await;
                if let Ok(Err(err)) = res {
                    debug!(session_id = %sid_log, error = %err, "Background CloseSession notification failed.");
                }
            });
        }
    }

    /// Delegates credential authentication and worker startup to
    /// `wprs-web-session`, minting a 256-bit cookie whose lifetime matches the
    /// helper's authoritative `ttl_secs` (`P10`).
    pub async fn login(
        &self,
        username: String,
        password: ZeroizingBytes,
        client_ip: IpAddr,
        now_ms: u64,
    ) -> MultiUserLoginOutcome {
        let client = Arc::clone(&self.client);
        let open_res = tokio::task::spawn_blocking(move || {
            client.open_session(&username, password, client_ip)
        })
        .await;

        let helper_reply = match open_res {
            Ok(Ok(reply)) => reply,
            Ok(Err(err)) => {
                warn!(error = %err, "Failed communicating with wprs-web-session.");
                return MultiUserLoginOutcome::BackendUnavailable(
                    "Session helper is unavailable.".to_string(),
                );
            },
            Err(err) => {
                warn!(error = %err, "Session helper login task panicked.");
                return MultiUserLoginOutcome::BackendUnavailable(
                    "Session helper error.".to_string(),
                );
            },
        };

        match helper_reply {
            HelperOpenResult::Opened {
                session_id,
                username,
                uid,
                ttl_secs,
                frontend_fd,
            } => {
                let channel = match SessionChannel::new(frontend_fd) {
                    Ok(ch) => Arc::new(ch),
                    Err(err) => {
                        warn!(session_id = %session_id, error = %err, "Failed registering worker channel fd.");
                        self.close_backend_session(session_id).await;
                        return MultiUserLoginOutcome::BackendUnavailable(
                            "Failed to initialize session channel.".to_string(),
                        );
                    },
                };

                let max_age_secs = ttl_secs.max(1);
                let max_ttl_ms = max_age_secs.saturating_mul(1_000);
                let create_res = {
                    let mut store = self.sessions.lock().expect("Session store mutex poisoned.");
                    store.create_with_ttl(
                        session_id.clone(),
                        username.clone(),
                        uid,
                        channel,
                        now_ms,
                        max_ttl_ms,
                    )
                };
                let (cookie, evicted) = match create_res {
                    Ok(pair) => pair,
                    Err(err) => {
                        warn!(error = %err, "Failed allocating multi-user session cookie.");
                        self.close_backend_session(session_id).await;
                        return MultiUserLoginOutcome::BackendUnavailable(
                            "Failed to create session.".to_string(),
                        );
                    },
                };
                self.spawn_close_backend_sessions(evicted);

                MultiUserLoginOutcome::Authenticated {
                    cookie,
                    username,
                    max_age_secs,
                }
            },
            HelperOpenResult::AuthFailed => MultiUserLoginOutcome::AuthFailed,
            HelperOpenResult::RateLimited { retry_after_secs } => {
                MultiUserLoginOutcome::RateLimited { retry_after_secs }
            },
            HelperOpenResult::Error(msg) => {
                warn!(error = %msg, "wprs-web-session refused OpenSession.");
                MultiUserLoginOutcome::BackendUnavailable(msg)
            },
        }
    }

    /// Validates `cookie` at `now_ms`, automatically closing expired sessions
    /// on the backend.
    pub fn lookup(
        &self,
        cookie: &str,
        now_ms: u64,
    ) -> Option<ValidatedMultiUserSession<Arc<SessionChannel>>> {
        let lookup = {
            let mut store = self.sessions.lock().expect("Session store mutex poisoned.");
            store.validate(cookie, now_ms)
        };
        match lookup {
            SessionLookup::Valid(session) => Some(session),
            SessionLookup::Expired {
                backend_session_id,
                channel,
            } => {
                self.spawn_close_backend_sessions(vec![(backend_session_id, channel)]);
                None
            },
            SessionLookup::Missing => None,
        }
    }

    /// Revokes `cookie`, drops `frontend_fd`, cancels active tunnels, and
    /// awaits `CloseSession` on `wprs-web-session`.
    pub async fn revoke(&self, cookie: &str) -> bool {
        let removed = {
            let mut store = self.sessions.lock().expect("Session store mutex poisoned.");
            store.revoke(cookie)
        };
        if let Some((backend_session_id, channel)) = removed {
            drop(channel);
            self.close_backend_session(backend_session_id).await;
            true
        } else {
            false
        }
    }

    /// Sweeps expired cookies, dropping their channels and notifying
    /// `wprs-web-session`.
    pub async fn sweep_expired(&self, now_ms: u64) -> usize {
        let expired = {
            let mut store = self.sessions.lock().expect("Session store mutex poisoned.");
            store.sweep_expired(now_ms)
        };
        let count = expired.len();
        for (session_id, channel) in expired {
            drop(channel);
            self.close_backend_session(session_id).await;
        }
        count
    }

    /// Drops all active `frontend_fd` channels and sends `CloseSession` for
    /// every active session during proxy shutdown.
    pub async fn shutdown_all(&self) -> usize {
        let drained = {
            let mut store = self.sessions.lock().expect("Session store mutex poisoned.");
            store.drain_all()
        };
        let count = drained.len();
        for (session_id, channel) in drained {
            drop(channel);
            self.close_backend_session(session_id).await;
        }
        count
    }
}

/// Categorized errors when forwarding a request to a per-user worker.
#[derive(Debug)]
pub enum WorkerProxyError {
    SessionChannelDead(anyhow::Error),
    RequestTimeout,
    PayloadTooLarge,
    BadUpgrade(String),
    UpstreamError(anyhow::Error),
}

fn is_hop_by_hop_header(name: &HeaderName, allow_upgrade: bool) -> bool {
    if allow_upgrade && (*name == header::CONNECTION || *name == header::UPGRADE) {
        return false;
    }
    *name == header::CONNECTION
        || *name == header::UPGRADE
        || *name == header::TRANSFER_ENCODING
        || *name == header::CONTENT_LENGTH
        || *name == header::TE
        || *name == header::TRAILER
        || name.as_str().eq_ignore_ascii_case("keep-alive")
        || name.as_str().eq_ignore_ascii_case("proxy-connection")
}

fn copy_forwarded_request_headers(
    src: &HeaderMap,
    dst: &mut HeaderMap,
    scheme: Scheme,
    allow_upgrade: bool,
) {
    for (name, value) in src {
        if *name == header::COOKIE
            || name.as_str().eq_ignore_ascii_case("x-forwarded-proto")
            || is_hop_by_hop_header(name, allow_upgrade)
        {
            continue;
        }
        dst.append(name.clone(), value.clone());
    }
    if !dst.contains_key(header::HOST) {
        dst.insert(header::HOST, HeaderValue::from_static("localhost"));
    }
    dst.insert(
        HeaderName::from_static("x-forwarded-proto"),
        HeaderValue::from_static(scheme.as_str()),
    );
}

fn copy_worker_response_headers(src: &HeaderMap, dst: &mut HeaderMap) {
    for (name, value) in src {
        if is_hop_by_hop_header(name, false) {
            continue;
        }
        dst.append(name.clone(), value.clone());
    }
    // Never let an unprivileged per-user worker inject `Set-Cookie` or
    // `Clear-Site-Data` onto the shared front-end origin (`S13`).
    strip_worker_response_headers(dst);
}

async fn open_worker_stream(channel: &SessionChannel) -> Result<UnixStream, WorkerProxyError> {
    let (front_fd, worker_fd) = create_stream_pair()
        .context("Failed creating anonymous AF_UNIX stream pair for worker request.")
        .map_err(WorkerProxyError::UpstreamError)?;

    channel
        .send_connection_fd(worker_fd.as_fd())
        .await
        .map_err(|err| match err {
            SessionChannelError::Dead(io_err) => {
                WorkerProxyError::SessionChannelDead(io_err.into())
            },
            SessionChannelError::Other(other) => WorkerProxyError::UpstreamError(other),
        })?;
    // Close our copy of `worker_fd` immediately after passing it to the worker.
    drop(worker_fd);

    let std_stream = StdUnixStream::from(front_fd);
    std_stream
        .set_nonblocking(true)
        .context("Failed setting front-end worker stream nonblocking.")
        .map_err(WorkerProxyError::UpstreamError)?;
    UnixStream::from_std(std_stream)
        .context("Failed registering front-end worker stream with Tokio.")
        .map_err(WorkerProxyError::UpstreamError)
}

async fn collect_worker_response(
    resp: Response<Incoming>,
) -> Result<Response<Full<Bytes>>, WorkerProxyError> {
    let status = resp.status();
    let src_headers = resp.headers().clone();
    let collected = tokio::time::timeout(
        WORKER_HTTP_TIMEOUT,
        Limited::new(resp.into_body(), MAX_WORKER_RESPONSE_BYTES).collect(),
    )
    .await
    .map_err(|_| {
        WorkerProxyError::UpstreamError(anyhow!("Timed out reading worker response body."))
    })?
    .map_err(|err| {
        WorkerProxyError::UpstreamError(anyhow!("Failed reading worker response body: {err}."))
    })?;
    let body = collected.to_bytes();

    let mut builder = Response::builder().status(status);
    let dst_headers = builder
        .headers_mut()
        .expect("fresh Response builder has headers");
    copy_worker_response_headers(&src_headers, dst_headers);
    builder
        .body(Full::new(body))
        .map_err(|err| WorkerProxyError::UpstreamError(err.into()))
}

async fn wait_session_cancelled(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

/// Proxies an authenticated HTTP/1.1 request (or RFC 6455 WebSocket `101`
/// upgrade when `is_ws_upgrade == true`) over an anonymous `SOCK_STREAM`
/// socketpair passed via `SCM_RIGHTS` on `channel`.
pub async fn proxy_request_to_worker(
    channel: &SessionChannel,
    mut cancel_rx: watch::Receiver<bool>,
    mut req: Request<Incoming>,
    scheme: Scheme,
    is_ws_upgrade: bool,
) -> Result<Response<Full<Bytes>>, WorkerProxyError> {
    if is_ws_upgrade {
        validate_ws_upgrade(req.method(), req.headers())
            .map_err(|err| WorkerProxyError::BadUpgrade(err.to_string()))?;

        let client_upgrade = hyper::upgrade::on(&mut req);
        let method = req.method().clone();
        let uri = req.uri().clone();
        let in_headers = req.headers().clone();

        let stream = open_worker_stream(channel).await?;
        let (mut sender, conn) = tokio::time::timeout(
            WORKER_HTTP_TIMEOUT,
            client_http1::handshake(TokioIo::new(stream)),
        )
        .await
        .map_err(|_| {
            WorkerProxyError::UpstreamError(anyhow!("Timed out during worker HTTP/1.1 handshake."))
        })?
        .map_err(|err| {
            WorkerProxyError::UpstreamError(anyhow!("Worker HTTP/1.1 handshake failed: {err}."))
        })?;
        tokio::spawn(async move {
            if let Err(err) = conn.with_upgrades().await {
                debug!(error = %err, "Worker upgrade client connection ended.");
            }
        });

        let mut out_builder = Request::builder().method(method).uri(uri);
        copy_forwarded_request_headers(
            &in_headers,
            out_builder
                .headers_mut()
                .expect("fresh Request builder has headers"),
            scheme,
            true,
        );
        let out_req = out_builder
            .body(Full::new(Bytes::new()))
            .map_err(|err| WorkerProxyError::UpstreamError(err.into()))?;

        let mut worker_resp =
            tokio::time::timeout(WORKER_HTTP_TIMEOUT, sender.send_request(out_req))
                .await
                .map_err(|_| {
                    WorkerProxyError::UpstreamError(anyhow!(
                        "Timed out waiting for worker WS upgrade."
                    ))
                })?
                .map_err(|err| {
                    WorkerProxyError::UpstreamError(anyhow!(
                        "Worker WS upgrade request failed: {err}."
                    ))
                })?;

        if worker_resp.status() != StatusCode::SWITCHING_PROTOCOLS {
            return collect_worker_response(worker_resp).await;
        }

        let worker_upgrade = hyper::upgrade::on(&mut worker_resp);
        let mut resp_builder = Response::builder().status(StatusCode::SWITCHING_PROTOCOLS);
        let dst_headers = resp_builder
            .headers_mut()
            .expect("fresh Response builder has headers");
        for name in [
            header::UPGRADE,
            header::CONNECTION,
            header::SEC_WEBSOCKET_ACCEPT,
            header::SEC_WEBSOCKET_PROTOCOL,
        ] {
            for val in worker_resp.headers().get_all(&name) {
                dst_headers.append(name.clone(), val.clone());
            }
        }
        let response = resp_builder
            .body(Full::new(Bytes::new()))
            .map_err(|err| WorkerProxyError::UpstreamError(err.into()))?;

        tokio::spawn(async move {
            match tokio::try_join!(client_upgrade, worker_upgrade) {
                Ok((client_io, worker_io)) => {
                    let mut client_stream = TokioIo::new(client_io);
                    let mut worker_stream = TokioIo::new(worker_io);
                    tokio::select! {
                        res = tokio::io::copy_bidirectional(&mut client_stream, &mut worker_stream) => {
                            if let Err(err) = res {
                                debug!(error = %err, "Multi-user WebSocket tunnel closed.");
                            }
                        },
                        _ = wait_session_cancelled(&mut cancel_rx) => {
                            debug!("Multi-user WebSocket tunnel closed on session revocation/expiry.");
                        },
                    }
                },
                Err(err) => {
                    debug!(error = %err, "Multi-user WebSocket upgrade failed.");
                },
            }
        });

        return Ok(response);
    }

    let method = req.method().clone();
    let uri = req.uri().clone();
    let in_headers = req.headers().clone();
    let collected = tokio::time::timeout(
        PROXIED_API_BODY_TIMEOUT,
        Limited::new(req.into_body(), MAX_PROXIED_API_BODY_BYTES).collect(),
    )
    .await
    .map_err(|_| WorkerProxyError::RequestTimeout)?
    .map_err(|_| WorkerProxyError::PayloadTooLarge)?;
    let req_body = collected.to_bytes();

    let stream = open_worker_stream(channel).await?;
    let (mut sender, conn) = tokio::time::timeout(
        WORKER_HTTP_TIMEOUT,
        client_http1::handshake(TokioIo::new(stream)),
    )
    .await
    .map_err(|_| {
        WorkerProxyError::UpstreamError(anyhow!("Timed out during worker HTTP/1.1 handshake."))
    })?
    .map_err(|err| {
        WorkerProxyError::UpstreamError(anyhow!("Worker HTTP/1.1 handshake failed: {err}."))
    })?;
    tokio::spawn(async move {
        if let Err(err) = conn.await {
            debug!(error = %err, "Worker HTTP/1.1 client connection ended.");
        }
    });

    let mut out_builder = Request::builder().method(method).uri(uri);
    copy_forwarded_request_headers(
        &in_headers,
        out_builder
            .headers_mut()
            .expect("fresh Request builder has headers"),
        scheme,
        false,
    );
    let out_req = out_builder
        .body(Full::new(req_body))
        .map_err(|err| WorkerProxyError::UpstreamError(err.into()))?;

    let worker_resp = tokio::time::timeout(WORKER_HTTP_TIMEOUT, sender.send_request(out_req))
        .await
        .map_err(|_| {
            WorkerProxyError::UpstreamError(anyhow!("Timed out waiting for worker response."))
        })?
        .map_err(|err| WorkerProxyError::UpstreamError(anyhow!("Worker request failed: {err}.")))?;

    collect_worker_response(worker_resp).await
}

#[cfg(test)]
#[path = "multi_user_tests.rs"]
mod tests;

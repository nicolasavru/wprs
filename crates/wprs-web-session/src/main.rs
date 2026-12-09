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

use std::io;
use std::mem;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use tracing::info;
use tracing_subscriber::EnvFilter;
use wprs_web_session::config::DEFAULT_PROXY_USER;
use wprs_web_session::config::SessionHelperConfig;
use wprs_web_session::config::cli_parser;
use wprs_web_session::fd_passing::PeerPolicy;
use wprs_web_session::pam::LibPamSessionBackend;
use wprs_web_session::passwd::SystemUserLookup;
use wprs_web_session::passwd::lookup_passwd_by_name;
use wprs_web_session::rate_limit::LoginRateLimiter;
use wprs_web_session::server::DEFAULT_REAP_INTERVAL;
use wprs_web_session::server::serve_control_listener;
use wprs_web_session::session_manager::OsSessionIdGenerator;
use wprs_web_session::session_manager::SessionManager;
use wprs_web_session::session_manager::SessionManagerPolicy;
use wprs_web_session::systemd::adopt_systemd_socket;
use wprs_web_session::systemd::bind_control_socket;
use wprs_web_session::systemd::notify_ready;
use wprs_web_session::systemd::notify_stopping;
use wprs_web_session::worker::PrivilegeDroppingSpawner;

static SIGNAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    SIGNAL_SHUTDOWN.store(true, Ordering::Release);
}

fn install_signal_handlers() -> Result<()> {
    for sig in [libc::SIGINT, libc::SIGTERM] {
        // SAFETY:
        // Operation: `mem::zeroed::<libc::sigaction>()`, `libc::sigemptyset`,
        // and `libc::sigaction`.
        // Evidence: `handle_shutdown_signal` executes only an atomic store
        // (async-signal-safe and non-unwinding); `sa` is initialized before
        // registration.
        unsafe {
            let mut sa: libc::sigaction = mem::zeroed();
            sa.sa_sigaction = handle_shutdown_signal as *const () as libc::sighandler_t;
            // Omit `SA_RESTART` so `poll()` wakes promptly on shutdown signals.
            sa.sa_flags = 0;
            if libc::sigemptyset(&raw mut sa.sa_mask) != 0 {
                return Err(io::Error::last_os_error())
                    .context("Failed to initialize sigaction mask.");
            }
            if libc::sigaction(sig, &raw const sa, ptr::null_mut()) != 0 {
                return Err(io::Error::last_os_error())
                    .with_context(|| format!("Failed to install signal handler for {sig}."));
            }
        }
    }
    Ok(())
}

fn init_tracing(log_level: &str) -> Result<()> {
    let filter = EnvFilter::try_new(log_level)
        .with_context(|| format!("Invalid --log-level filter {log_level:?}."))?;
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
    Ok(())
}

fn resolve_peer_policy(cfg: &SessionHelperConfig) -> Result<(PeerPolicy, Option<u32>)> {
    if let Some(user) = &cfg.allowed_peer_user {
        let account = lookup_passwd_by_name(user)?
            .ok_or_else(|| anyhow!("--allowed-peer-user {user:?} not found in passwd database."))?;
        let policy = PeerPolicy::new(Some(account.uid), cfg.allowed_peer_gid)?;
        let sock_gid = cfg.allowed_peer_gid.or(Some(account.gid));
        return Ok((policy, sock_gid));
    }
    if cfg.allowed_peer_uid.is_some() || cfg.allowed_peer_gid.is_some() {
        let policy = PeerPolicy::new(cfg.allowed_peer_uid, cfg.allowed_peer_gid)?;
        return Ok((policy, cfg.allowed_peer_gid));
    }

    let current_uid = nix::unistd::Uid::effective().as_raw();
    if current_uid == 0
        && let Ok(Some(proxy_user)) = lookup_passwd_by_name(DEFAULT_PROXY_USER)
    {
        let policy = PeerPolicy::new(Some(proxy_user.uid), None)?;
        return Ok((policy, Some(proxy_user.gid)));
    }
    let policy = PeerPolicy::new(Some(current_uid), None)?;
    Ok((policy, None))
}

fn main() -> Result<()> {
    let cfg = cli_parser().run();
    cfg.validate()?;
    init_tracing(&cfg.log_level)?;
    install_signal_handlers()?;

    let (peer_policy, sock_group_gid) = resolve_peer_policy(&cfg)?;

    // SAFETY: Called once during single-threaded startup before any other code
    // inspects or owns fd `3` (`SD_LISTEN_FDS_START`).
    let (listener, _socket_guard, socket_activated) = match unsafe { adopt_systemd_socket() }? {
        Some(listener) => (listener, None, true),
        None => {
            let mode = if sock_group_gid.is_some() {
                0o660
            } else {
                0o600
            };
            let (listener, guard) = bind_control_socket(&cfg.socket, mode, sock_group_gid)?;
            (listener, Some(guard), false)
        },
    };

    let policy = SessionManagerPolicy {
        pam_service: cfg.pam_service.clone(),
        min_uid: cfg.min_uid,
        allow_root: cfg.allow_root,
        max_sessions: cfg.max_sessions,
        max_sessions_per_user: cfg.max_sessions_per_user,
        session_ttl_ms: cfg.session_ttl_secs.saturating_mul(1000),
        terminate_grace: Duration::from_secs(3),
        runtime_dir_override: None,
    };
    let manager = Arc::new(SessionManager::new(
        policy,
        Arc::new(LibPamSessionBackend::default()),
        Arc::new(PrivilegeDroppingSpawner::new(cfg.worker_launch_config())),
        Arc::new(SystemUserLookup),
        Arc::new(OsSessionIdGenerator),
        LoginRateLimiter::default(),
    ));

    info!(
        socket_activated,
        socket = %cfg.socket.display(),
        allowed_uid = ?peer_policy.allowed_uid,
        allowed_gid = ?peer_policy.allowed_gid,
        pam_service = %cfg.pam_service,
        min_uid = cfg.min_uid,
        allow_root = cfg.allow_root,
        max_sessions = cfg.max_sessions,
        max_sessions_per_user = cfg.max_sessions_per_user,
        session_ttl_secs = cfg.session_ttl_secs,
        "Starting wprs-web-session."
    );
    notify_ready();

    let res = serve_control_listener(
        listener,
        peer_policy,
        manager,
        &SIGNAL_SHUTDOWN,
        DEFAULT_REAP_INTERVAL,
    );
    notify_stopping();
    res
}

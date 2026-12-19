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

use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::sys::socket::UnixAddr;
use nix::sys::socket::getsockname;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::info;
use tracing_subscriber::EnvFilter;
use wprs_protocol::utils::raise_nofile_soft_limit;
use wprs_web_proxy::auth::Authenticator;
use wprs_web_proxy::auth::LinuxPamVerifier;
use wprs_web_proxy::auth::TokenVerifier;
use wprs_web_proxy::auth::current_process_username;
use wprs_web_proxy::config::CliAuthMode;
use wprs_web_proxy::config::ProxyConfig;
use wprs_web_proxy::config::cli_parser;
use wprs_web_proxy::config::runtime_dir;
use wprs_web_proxy::desktop_entry::TargetRegistry;
use wprs_web_proxy::desktop_entry::default_xdg_application_dirs;
use wprs_web_proxy::multi_user::MultiUserFrontEnd;
use wprs_web_proxy::multi_user::UnixSessionHelperClient;
use wprs_web_proxy::origin::AllowedHosts;
use wprs_web_proxy::server::ProxyState;
use wprs_web_proxy::server::serve_tcp;
use wprs_web_proxy::server::serve_worker_fd;
use wprs_web_proxy::session_control::ProcessAppLauncher;
use wprs_web_proxy::session_control::SessionController;
use wprs_web_proxy::session_control::UnixWprsdControlClient;
use wprs_web_proxy::session_control::UserSystemdController;
use wprs_web_proxy::static_assets::StaticBundle;
use wprs_web_proxy::tls::load_tls;
use wprs_web_proxy::webtransport::DEFAULT_CERT_ROTATION_INTERVAL;
use wprs_web_proxy::webtransport::DEFAULT_WT_HANDSHAKE_TIMEOUT;
use wprs_web_proxy::webtransport::WebTransportServer;
use wprs_web_proxy::webtransport::WtIdentitySource;
use wprs_web_proxy::webtransport::WtServerOptions;
use wprs_web_proxy::webtransport::collect_self_signed_sans;

/// Soft file-descriptor target raised at startup so high connection bursts do
/// not hit the legacy 1024 soft `RLIMIT_NOFILE` ceiling.
const TARGET_NOFILE_SOFT_LIMIT: u64 = 65_536;

/// Maximum Tokio worker threads for the front-end proxy listener.
const MAX_PROXY_WORKER_THREADS: usize = 4;

fn init_tracing(log_level: &str) -> Result<()> {
    let filter = EnvFilter::try_new(log_level)
        .with_context(|| format!("Invalid --log-level filter {log_level:?}."))?;
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
    Ok(())
}

/// Validates and adopts the supervisor-inherited `--worker-fd` ONCE at the top
/// of `main()` before Tokio, tracing, or passwd queries open any descriptors.
fn adopt_worker_fd(raw_fd: RawFd) -> Result<OwnedFd> {
    if raw_fd < 3 {
        bail!("--worker-fd must be >= 3 (got {raw_fd}).");
    }
    getsockname::<UnixAddr>(raw_fd).with_context(|| {
        format!("--worker-fd {raw_fd} is not an open inherited AF_UNIX socket.")
    })?;
    // SAFETY: Called once at the very start of `main()` before any runtime
    // threads or extra descriptors are opened; `raw_fd >= 3` was verified to be
    // an open `AF_UNIX` socket inherited from the parent supervisor, so this
    // process holds sole ownership of it.
    Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) })
}

fn build_authenticator(cfg: &ProxyConfig, username: String) -> Result<Authenticator> {
    if cfg.worker_fd.is_some() {
        return Ok(Authenticator::WorkerImplicit { username });
    }
    match cfg.auth {
        CliAuthMode::Pam => Ok(Authenticator::pam(
            username,
            cfg.pam_service.clone(),
            Arc::new(LinuxPamVerifier),
        )),
        CliAuthMode::Token => {
            let token_path = cfg
                .token_file
                .as_deref()
                .context("--auth=token requires --token-file.")?;
            let verifier = TokenVerifier::from_file(token_path, username)?;
            Ok(Authenticator::Token(verifier))
        },
        CliAuthMode::None => Ok(Authenticator::None { username }),
    }
}

fn build_allowed_hosts(cfg: &ProxyConfig, tls_san_hosts: &[String]) -> AllowedHosts {
    if cfg.worker_fd.is_some() {
        return AllowedHosts::any();
    }
    if cfg.trust_proxy && cfg.allowed_host.is_empty() {
        return AllowedHosts::any();
    }
    let mut hosts = AllowedHosts::loopback_default();
    hosts.extend(&cfg.allowed_host);
    hosts.extend(tls_san_hosts);
    let bind_ip = cfg.listen.ip();
    if !bind_ip.is_unspecified() {
        hosts.extend([bind_ip.to_string()]);
    }
    if let Some(wt_addr) = cfg.wt_listen {
        let wt_ip = wt_addr.ip();
        if !wt_ip.is_unspecified() {
            hosts.extend([wt_ip.to_string()]);
        }
    }
    hosts
}

async fn wait_shutdown_flag(mut rx: watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sigterm.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

fn build_session_control(cfg: &ProxyConfig) -> Result<SessionController> {
    let xdg_dirs = if cfg.app_desktop_dirs.is_empty() {
        default_xdg_application_dirs()
    } else {
        cfg.app_desktop_dirs.clone()
    };
    let targets = TargetRegistry::load(
        &cfg.allow_desktop_app,
        cfg.apps_config.as_deref(),
        &xdg_dirs,
    )?
    .with_allowed_desktop_environments(&cfg.allow_de)?;
    let desktop_env_file = runtime_dir().join("wprs-desktop.env");
    Ok(SessionController::new(
        Arc::new(UnixWprsdControlClient::new(
            cfg.wprsd_control_socket.clone(),
        )),
        Arc::new(UserSystemdController),
        Arc::new(ProcessAppLauncher),
        targets,
        cfg.desktop_service.clone(),
        desktop_env_file,
        cfg.auto_start_desktop,
    ))
}

async fn run_proxy(cfg: ProxyConfig, worker_owned_fd: Option<OwnedFd>) -> Result<()> {
    let static_bundle = match &cfg.static_dir {
        Some(dir) => StaticBundle::from_dir(dir)?,
        None => StaticBundle::embedded(),
    };

    if let Some(owned_fd) = worker_owned_fd {
        let username = current_process_username()?;
        let auth = build_authenticator(&cfg, username)?;
        let session_control = build_session_control(&cfg)?;
        let allowed_hosts = build_allowed_hosts(&cfg, &[]);
        let state = Arc::new(
            ProxyState::new(
                auth,
                static_bundle,
                session_control,
                cfg.wprsd_socket.clone(),
                cfg.audiofwd_socket.clone(),
                cfg.trust_proxy,
                cfg.coop_coep(),
            )
            .with_allowed_hosts(allowed_hosts),
        );
        info!("Starting wprs-web-proxy in worker-fd mode.");
        return serve_worker_fd(owned_fd, state, shutdown_signal()).await;
    }

    let loaded_tls = match (&cfg.tls_cert, &cfg.tls_key) {
        (Some(cert), Some(key)) => Some(load_tls(cert, key)?),
        _ => None,
    };
    let san_hosts = loaded_tls
        .as_ref()
        .map(|t| t.san_hosts.as_slice())
        .unwrap_or(&[]);
    let allowed_hosts = build_allowed_hosts(&cfg, san_hosts);
    let tls_acceptor = loaded_tls.map(|t| t.acceptor);

    let listener = TcpListener::bind(cfg.listen)
        .await
        .with_context(|| format!("Failed to bind TCP listener on {}.", cfg.listen))?;
    let bound_addr = listener.local_addr().unwrap_or(cfg.listen);

    let wt_server = if let Some(wt_addr) = cfg.wt_listen {
        let identity = match (&cfg.tls_cert, &cfg.tls_key) {
            (Some(cert_path), Some(key_path)) => WtIdentitySource::PemFiles {
                cert_path: cert_path.clone(),
                key_path: key_path.clone(),
            },
            _ => WtIdentitySource::SelfSigned {
                sans: collect_self_signed_sans(&allowed_hosts, wt_addr.ip()),
                rotation_interval: DEFAULT_CERT_ROTATION_INTERVAL,
            },
        };
        Some(WebTransportServer::bind(WtServerOptions {
            bind_addr: wt_addr,
            identity,
            http_origin_port: Some(bound_addr.port()),
            http_tls_active: tls_acceptor.is_some(),
            handshake_timeout: DEFAULT_WT_HANDSHAKE_TIMEOUT,
        })?)
    } else {
        None
    };

    let mut proxy_state = if cfg.multi_user {
        let helper_client = Arc::new(UnixSessionHelperClient::new(cfg.session_socket.clone()));
        let multi_user = Arc::new(MultiUserFrontEnd::new(helper_client));
        ProxyState::new_multi_user(multi_user, static_bundle, cfg.trust_proxy, cfg.coop_coep())
            .with_allowed_hosts(allowed_hosts)
    } else {
        let username = current_process_username()?;
        let auth = build_authenticator(&cfg, username)?;
        let session_control = build_session_control(&cfg)?;
        ProxyState::new(
            auth,
            static_bundle,
            session_control,
            cfg.wprsd_socket.clone(),
            cfg.audiofwd_socket.clone(),
            cfg.trust_proxy,
            cfg.coop_coep(),
        )
        .with_allowed_hosts(allowed_hosts)
    };
    if let Some(wt) = &wt_server {
        proxy_state = proxy_state.with_webtransport(wt.info());
    }
    let state = Arc::new(proxy_state);

    let wt_bound = wt_server.as_ref().and_then(|wt| wt.local_addr().ok());
    info!(
        listen = %bound_addr,
        wt_listen = ?wt_bound,
        tls = tls_acceptor.is_some(),
        multi_user = cfg.multi_user,
        session_socket = %cfg.session_socket.display(),
        auth = state.auth.mode().as_str(),
        trust_proxy = cfg.trust_proxy,
        coop_coep = cfg.coop_coep(),
        auto_start_desktop = cfg.auto_start_desktop,
        "Starting wprs-web-proxy."
    );

    if let Some(wt) = wt_server {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let signal_task = tokio::spawn(async move {
            shutdown_signal().await;
            let _ = shutdown_tx.send(true);
        });
        let tcp_res = serve_tcp(
            listener,
            tls_acceptor,
            Arc::clone(&state),
            wait_shutdown_flag(shutdown_rx.clone()),
        );
        let wt_res = wt.serve(state, wait_shutdown_flag(shutdown_rx));
        let res = tokio::try_join!(tcp_res, wt_res).map(|((), ())| ());
        signal_task.abort();
        res
    } else {
        serve_tcp(listener, tls_acceptor, state, shutdown_signal()).await
    }
}

fn main() -> Result<()> {
    let cfg = cli_parser().run();
    cfg.validate()?;

    // Adopt `--worker-fd` before initializing tracing or Tokio so no library
    // call can open or reuse the inherited descriptor number.
    let worker_owned_fd = cfg.worker_fd.map(adopt_worker_fd).transpose()?;

    init_tracing(&cfg.log_level)?;
    raise_nofile_soft_limit(TARGET_NOFILE_SOFT_LIMIT);

    let rt = if worker_owned_fd.is_some() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("Failed to initialize current-thread Tokio runtime.")?
    } else {
        let workers = std::thread::available_parallelism()
            .map_or(2, |n| n.get().min(MAX_PROXY_WORKER_THREADS));
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .enable_all()
            .build()
            .context("Failed to initialize multi-thread Tokio runtime.")?
    };

    rt.block_on(run_proxy(cfg, worker_owned_fd))
}

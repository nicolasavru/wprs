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

use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::EnvFilter;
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
use wprs_web_proxy::server::ProxyState;
use wprs_web_proxy::server::serve_tcp;
use wprs_web_proxy::server::serve_worker_fd;
use wprs_web_proxy::session_control::ProcessAppLauncher;
use wprs_web_proxy::session_control::SessionController;
use wprs_web_proxy::session_control::UnixWprsdControlClient;
use wprs_web_proxy::session_control::UserSystemdController;
use wprs_web_proxy::static_assets::StaticBundle;
use wprs_web_proxy::tls::load_tls_acceptor;

fn init_tracing(log_level: &str) -> Result<()> {
    let filter = EnvFilter::try_new(log_level)
        .with_context(|| format!("Invalid --log-level filter {log_level:?}."))?;
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
    Ok(())
}

fn build_authenticator(cfg: &ProxyConfig, username: String) -> Result<Authenticator> {
    if cfg.worker_fd.is_some() {
        return Ok(Authenticator::WorkerImplicit { username });
    }
    match cfg.auth {
        CliAuthMode::Pam => Ok(Authenticator::Pam {
            expected_username: username,
            service: cfg.pam_service.clone(),
            verifier: Arc::new(LinuxPamVerifier),
        }),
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

#[tokio::main]
async fn main() -> Result<()> {
    let cfg = cli_parser().run();
    cfg.validate()?;
    init_tracing(&cfg.log_level)?;

    let static_bundle = match &cfg.static_dir {
        Some(dir) => StaticBundle::from_dir(dir)?,
        None => StaticBundle::embedded(),
    };

    let state = if cfg.multi_user {
        let helper_client = Arc::new(UnixSessionHelperClient::new(cfg.session_socket.clone()));
        let multi_user = Arc::new(MultiUserFrontEnd::new(helper_client));
        Arc::new(ProxyState::new_multi_user(
            multi_user,
            static_bundle,
            cfg.trust_proxy,
            cfg.coop_coep(),
        ))
    } else {
        let username = current_process_username()?;
        let auth = build_authenticator(&cfg, username)?;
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
        let session_control = SessionController::new(
            Arc::new(UnixWprsdControlClient::new(
                cfg.wprsd_control_socket.clone(),
            )),
            Arc::new(UserSystemdController),
            Arc::new(ProcessAppLauncher),
            targets,
            cfg.desktop_service.clone(),
            desktop_env_file,
            cfg.auto_start_desktop,
        );

        Arc::new(ProxyState::new(
            auth,
            static_bundle,
            session_control,
            cfg.wprsd_socket.clone(),
            cfg.audiofwd_socket.clone(),
            cfg.trust_proxy,
            cfg.coop_coep(),
        ))
    };

    if let Some(worker_fd) = cfg.worker_fd {
        info!(worker_fd, "Starting wprs-web-proxy in worker-fd mode.");
        return serve_worker_fd(worker_fd, state, shutdown_signal()).await;
    }

    let tls_acceptor = match (&cfg.tls_cert, &cfg.tls_key) {
        (Some(cert), Some(key)) => Some(load_tls_acceptor(cert, key)?),
        _ => None,
    };

    let listener = TcpListener::bind(cfg.listen)
        .await
        .with_context(|| format!("Failed to bind TCP listener on {}.", cfg.listen))?;
    let bound_addr = listener.local_addr().unwrap_or(cfg.listen);
    info!(
        listen = %bound_addr,
        tls = tls_acceptor.is_some(),
        multi_user = cfg.multi_user,
        session_socket = %cfg.session_socket.display(),
        auth = state.auth.mode().as_str(),
        trust_proxy = cfg.trust_proxy,
        coop_coep = cfg.coop_coep(),
        auto_start_desktop = cfg.auto_start_desktop,
        "Starting wprs-web-proxy."
    );

    serve_tcp(listener, tls_acceptor, state, shutdown_signal()).await
}

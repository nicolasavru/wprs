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

//! CLI arguments and strict startup configuration validation.

use std::net::SocketAddr;
use std::os::fd::RawFd;
use std::path::PathBuf;
use std::str::FromStr;

use anyhow::Result;
use anyhow::bail;
use bpaf::OptionParser;
use bpaf::Parser;
use bpaf::construct;
use bpaf::long;
use wprs_protocol::state_dir::default_runtime_dir;
use wprs_web_session::config::DEFAULT_SESSION_SOCKET;

use crate::desktop_entry::validate_desktop_environment;
use crate::origin::normalize_allowed_host;
use crate::session_control::validate_systemd_unit_name;

/// Default plain HTTP bind address.
pub const DEFAULT_LISTEN_ADDR: &str = "127.0.0.1:8080";

/// Default PAM service name when `--auth=pam`.
pub const DEFAULT_PAM_SERVICE: &str = "wprs-web";

/// Default user systemd service controlled by desktop start/stop/auto-start.
pub const DEFAULT_DESKTOP_SERVICE: &str = "wprs-desktop.service";

/// Authentication strategy selected via `--auth`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum CliAuthMode {
    Pam,
    Token,
    None,
}

impl FromStr for CliAuthMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "pam" => Ok(Self::Pam),
            "token" => Ok(Self::Token),
            "none" => Ok(Self::None),
            other => Err(format!(
                "Invalid --auth value {other:?}; expected one of: pam, token, none."
            )),
        }
    }
}

/// Parsed and validated CLI configuration for `wprs-web-proxy`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ProxyConfig {
    pub listen: SocketAddr,
    pub wt_listen: Option<SocketAddr>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub trust_proxy: bool,
    pub allow_insecure_trust_proxy: bool,
    pub allowed_host: Vec<String>,
    pub no_coop_coep: bool,
    pub auth: CliAuthMode,
    pub pam_service: String,
    pub token_file: Option<PathBuf>,
    pub wprsd_socket: PathBuf,
    pub wprsd_control_socket: PathBuf,
    pub audiofwd_socket: Option<PathBuf>,
    pub static_dir: Option<PathBuf>,
    pub auto_start_desktop: bool,
    pub desktop_service: String,
    pub allow_de: Vec<String>,
    pub allow_desktop_app: Vec<String>,
    pub apps_config: Option<PathBuf>,
    pub app_desktop_dirs: Vec<PathBuf>,
    pub worker_fd: Option<RawFd>,
    pub multi_user: bool,
    pub session_socket: PathBuf,
    pub log_level: String,
}

impl ProxyConfig {
    /// Returns `true` when COOP/COEP headers should be sent on static assets.
    pub fn coop_coep(&self) -> bool {
        !self.no_coop_coep
    }

    /// Validates mutually exclusive and paired flags, failing loudly on any
    /// misconfiguration.
    pub fn validate(&self) -> Result<()> {
        match (&self.tls_cert, &self.tls_key) {
            (Some(_), None) | (None, Some(_)) => {
                bail!("--tls-cert and --tls-key must either both be set or both be omitted.");
            },
            _ => {},
        }

        for host in &self.allowed_host {
            if normalize_allowed_host(host).is_none() {
                bail!(
                    "Invalid --allowed-host value {host:?}; pass a bare hostname or IP literal without port or path."
                );
            }
        }

        if self.multi_user {
            if self.worker_fd.is_some() {
                bail!("--multi-user cannot be combined with --worker-fd.");
            }
            if self.wt_listen.is_some() {
                bail!("--multi-user cannot be combined with --wt-listen.");
            }
            if self.auth != CliAuthMode::Pam {
                bail!(
                    "--multi-user requires --auth=pam (cannot be combined with --auth=token or --auth=none)."
                );
            }
            if self.token_file.is_some() {
                bail!("--multi-user cannot be combined with --token-file.");
            }
            if self.session_socket.as_os_str().is_empty() {
                bail!("--session-socket must not be empty in --multi-user mode.");
            }
            if self.trust_proxy
                && !self.listen.ip().is_loopback()
                && !self.allow_insecure_trust_proxy
            {
                bail!(
                    "--trust-proxy with non-loopback --listen {} allows direct clients to spoof X-Forwarded-For/X-Forwarded-Proto; bind to loopback or pass --allow-insecure-trust-proxy if firewalling enforces proxy-only ingress.",
                    self.listen
                );
            }
        } else if let Some(fd) = self.worker_fd {
            if fd < 3 {
                bail!(
                    "--worker-fd must be >= 3 to avoid taking ownership of stdio descriptors (got {fd})."
                );
            }
            if self.tls_cert.is_some() || self.tls_key.is_some() {
                bail!("--worker-fd cannot be combined with --tls-cert/--tls-key.");
            }
            if self.token_file.is_some() {
                bail!("--worker-fd cannot be combined with --token-file.");
            }
            if self.wt_listen.is_some() {
                bail!("--worker-fd cannot be combined with --wt-listen.");
            }
        } else {
            if self.trust_proxy
                && !self.listen.ip().is_loopback()
                && !self.allow_insecure_trust_proxy
            {
                bail!(
                    "--trust-proxy with non-loopback --listen {} allows direct clients to spoof X-Forwarded-For/X-Forwarded-Proto; bind to loopback or pass --allow-insecure-trust-proxy if firewalling enforces proxy-only ingress.",
                    self.listen
                );
            }

            match self.auth {
                CliAuthMode::Token if self.token_file.is_none() => {
                    bail!("--auth=token requires --token-file <path>.");
                },
                CliAuthMode::Pam | CliAuthMode::None if self.token_file.is_some() => {
                    bail!("--token-file is only valid with --auth=token.");
                },
                CliAuthMode::Pam if self.pam_service.trim().is_empty() => {
                    bail!("--pam-service must not be empty.");
                },
                _ => {},
            }
        }

        for de in &self.allow_de {
            validate_desktop_environment(de)?;
        }
        validate_systemd_unit_name(&self.desktop_service)?;
        Ok(())
    }
}

/// Resolves the runtime directory used for default socket paths and desktop env
/// overrides.
pub fn runtime_dir() -> PathBuf {
    default_runtime_dir()
}

/// Builds the `bpaf` CLI option parser for `wprs-web-proxy` using an explicit
/// default runtime directory.
pub fn cli_parser_with_runtime_dir(default_runtime: PathBuf) -> OptionParser<ProxyConfig> {
    let default_wprsd_socket = default_runtime.join("wprs.sock");
    let default_wprsd_ctrl = default_runtime.join("wprsd-ctrl.sock");
    let default_listen: SocketAddr = DEFAULT_LISTEN_ADDR.parse().unwrap();

    let listen = long("listen")
        .help("Bind address for HTTP/HTTPS serving (e.g. 127.0.0.1:8080, 0.0.0.0:8080, [::]:8080).")
        .argument::<SocketAddr>("ADDR")
        .fallback(default_listen);

    let wt_listen = long("wt-listen")
        .help("Optional UDP bind address for WebTransport (HTTP/3) 3-lane streaming and audio datagrams (e.g. 127.0.0.1:4443).")
        .argument::<SocketAddr>("ADDR")
        .optional();

    let tls_cert = long("tls-cert")
        .help(
            "Path to PEM TLS certificate chain (enables native HTTPS when paired with --tls-key).",
        )
        .argument::<PathBuf>("PATH")
        .optional();

    let tls_key = long("tls-key")
        .help("Path to PEM TLS private key (must be paired with --tls-cert).")
        .argument::<PathBuf>("PATH")
        .optional();

    let trust_proxy = long("trust-proxy")
        .help("Honor X-Forwarded-Proto and X-Forwarded-For from a trusted upstream reverse proxy.")
        .switch();

    let allow_insecure_trust_proxy = long("allow-insecure-trust-proxy")
        .help("Permit --trust-proxy on a non-loopback --listen address when firewall rules restrict direct ingress.")
        .switch();

    let allowed_host = long("allowed-host")
        .help("Additional permitted HTTP Host header hostname or IP literal (repeatable; defends against DNS rebinding).")
        .argument::<String>("HOST")
        .many();

    let no_coop_coep = long("no-coop-coep")
        .help("Disable default Cross-Origin-Opener-Policy / Cross-Origin-Embedder-Policy headers.")
        .switch();

    let auth = long("auth")
        .help("Authentication mode: pam (default), token, or none.")
        .argument::<CliAuthMode>("MODE")
        .fallback(CliAuthMode::Pam);

    let pam_service = long("pam-service")
        .help("Linux-PAM service name used when --auth=pam (default: wprs-web).")
        .argument::<String>("SERVICE")
        .fallback(DEFAULT_PAM_SERVICE.to_string());

    let token_file = long("token-file")
        .help("Path to file containing the shared secret token when --auth=token.")
        .argument::<PathBuf>("PATH")
        .optional();

    let wprsd_socket = long("wprsd-socket")
        .help("Path to wprsd Unix socket (default: $XDG_RUNTIME_DIR/wprs.sock).")
        .argument::<PathBuf>("PATH")
        .fallback(default_wprsd_socket);

    let wprsd_control_socket = long("wprsd-control-socket")
        .help("Path to wprsd control socket (default: $XDG_RUNTIME_DIR/wprsd-ctrl.sock).")
        .argument::<PathBuf>("PATH")
        .fallback(default_wprsd_ctrl);

    let audiofwd_socket = long("audiofwd-socket")
        .help("Optional path to audiofwd Unix socket exposed via /ws-audio.")
        .argument::<PathBuf>("PATH")
        .optional();

    let static_dir = long("static-dir")
        .help("Optional filesystem directory overriding the embedded web bundle.")
        .argument::<PathBuf>("DIR")
        .optional();

    let auto_start_desktop = long("auto-start-desktop")
        .help("Automatically start --desktop-service on first /ws connect when wprsd has zero surfaces.")
        .switch();

    let desktop_service = long("desktop-service")
        .help("User systemd unit controlled by desktop start/stop/auto-start (default: wprs-desktop.service).")
        .argument::<String>("UNIT")
        .fallback(DEFAULT_DESKTOP_SERVICE.to_string());

    let allow_de = long("allow-de")
        .help("Restrict POST /api/desktop/start to an allowlisted desktop environment subset (repeatable).")
        .argument::<String>("DE")
        .many();

    let allow_desktop_app = long("allow-desktop-app")
        .help("Allowlist an XDG .desktop application ID for POST /api/launch (repeatable).")
        .argument::<String>("ID")
        .many();

    let apps_config = long("apps-config")
        .help("Optional JSON file declaring server-allowlisted applications for POST /api/launch.")
        .argument::<PathBuf>("PATH")
        .optional();

    let app_desktop_dirs = long("app-desktop-dirs")
        .help("Override XDG .desktop search directories used for --allow-desktop-app (repeatable).")
        .argument::<PathBuf>("DIR")
        .many();

    let worker_fd = long("worker-fd")
        .help("Serve HTTP/WebSocket directly over an inherited AF_UNIX SOCK_STREAM or SOCK_SEQPACKET descriptor (>= 3) from a supervisor.")
        .argument::<RawFd>("FD")
        .optional();

    let multi_user = long("multi-user")
        .help("Run as unprivileged multi-user front-end delegating PAM login and per-user workers to wprs-web-session.")
        .switch();

    let session_socket = long("session-socket")
        .help("Path to wprs-web-session control Unix socket in --multi-user mode.")
        .argument::<PathBuf>("PATH")
        .fallback(PathBuf::from(DEFAULT_SESSION_SOCKET));

    let log_level = long("log-level")
        .help("Tracing log filter directive (default: info).")
        .argument::<String>("FILTER")
        .fallback("info".to_string());

    construct!(ProxyConfig {
        listen,
        wt_listen,
        tls_cert,
        tls_key,
        trust_proxy,
        allow_insecure_trust_proxy,
        allowed_host,
        no_coop_coep,
        auth,
        pam_service,
        token_file,
        wprsd_socket,
        wprsd_control_socket,
        audiofwd_socket,
        static_dir,
        auto_start_desktop,
        desktop_service,
        allow_de,
        allow_desktop_app,
        apps_config,
        app_desktop_dirs,
        worker_fd,
        multi_user,
        session_socket,
        log_level,
    })
    .to_options()
    .descr("Unprivileged HTTP/WebSocket bridge to wprsd.")
}

/// Builds the `bpaf` CLI option parser for `wprs-web-proxy` using the process
/// runtime directory.
pub fn cli_parser() -> OptionParser<ProxyConfig> {
    cli_parser_with_runtime_dir(runtime_dir())
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;

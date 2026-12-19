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

//! CLI arguments and startup validation for `wprs-web-session`.

use std::os::fd::RawFd;
use std::path::PathBuf;

use anyhow::Result;
use anyhow::bail;
use bpaf::OptionParser;
use bpaf::Parser;
use bpaf::construct;
use bpaf::long;
use serde_derive::Deserialize;
use serde_derive::Serialize;

use crate::passwd::DEFAULT_MIN_UID;
use crate::passwd::validate_username;

/// Default control Unix socket path shared with `wprs-web-proxy --multi-user`.
pub const DEFAULT_SESSION_SOCKET: &str = "/run/wprs-web-session/session.sock";

/// Default PAM service name (`/etc/pam.d/wprs-web`).
pub const DEFAULT_PAM_SERVICE: &str = "wprs-web";

/// Default path to the per-user unprivileged `wprs-web-proxy` worker binary.
pub const DEFAULT_PROXY_BIN: &str = "/usr/bin/wprs-web-proxy";

/// Default unprivileged front-end system user allowed when running as root.
pub const DEFAULT_PROXY_USER: &str = "wprs-web";

/// Default global cap on concurrent authenticated user sessions.
pub const DEFAULT_MAX_SESSIONS: usize = 64;

/// Default per-user cap on concurrent authenticated sessions.
pub const DEFAULT_MAX_SESSIONS_PER_USER: usize = 4;

/// Default absolute session lifetime in seconds (24 hours, matching
/// `wprs-web-proxy`'s `DEFAULT_SESSION_MAX_TTL_MS`).
pub const DEFAULT_SESSION_TTL_SECS: u64 = 86_400;

/// Default user systemd desktop service forwarded to workers.
pub const DEFAULT_DESKTOP_SERVICE: &str = "wprs-desktop.service";

/// Worker configuration forwarded when spawning per-user `wprs-web-proxy
/// --worker-fd <fd>` processes.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct WorkerLaunchConfig {
    pub proxy_bin: PathBuf,
    pub auto_start_desktop: bool,
    pub desktop_service: String,
    pub allow_de: Vec<String>,
    pub allow_desktop_app: Vec<String>,
    pub apps_config: Option<PathBuf>,
    pub app_desktop_dirs: Vec<PathBuf>,
    pub wprsd_socket: Option<PathBuf>,
    pub wprsd_control_socket: Option<PathBuf>,
    pub audiofwd_socket: Option<PathBuf>,
    pub log_level: String,
    /// Optional override for `XDG_RUNTIME_DIR` used in non-root tests.
    pub runtime_dir_override: Option<PathBuf>,
}

/// Parsed and validated CLI configuration for `wprs-web-session`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SessionHelperConfig {
    pub session_leader_fd: Option<RawFd>,
    pub socket: PathBuf,
    pub allowed_peer_uid: Option<u32>,
    pub allowed_peer_gid: Option<u32>,
    pub allowed_peer_user: Option<String>,
    pub pam_service: String,
    pub min_uid: u32,
    pub allow_root: bool,
    pub max_sessions: usize,
    pub max_sessions_per_user: usize,
    pub session_ttl_secs: u64,
    pub proxy_bin: PathBuf,
    pub auto_start_desktop: bool,
    pub desktop_service: String,
    pub allow_de: Vec<String>,
    pub allow_desktop_app: Vec<String>,
    pub apps_config: Option<PathBuf>,
    pub app_desktop_dirs: Vec<PathBuf>,
    pub wprsd_socket: Option<PathBuf>,
    pub wprsd_control_socket: Option<PathBuf>,
    pub audiofwd_socket: Option<PathBuf>,
    pub log_level: String,
}

fn validate_systemd_unit_name(unit: &str) -> Result<()> {
    if unit.is_empty()
        || unit.len() > 255
        || !unit
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@' | b':'))
    {
        bail!("Invalid --desktop-service unit name {unit:?}.");
    }
    Ok(())
}

const ALLOWED_DES: &[&str] = &["sway", "labwc", "plasma", "gnome", "niri", "weston"];

impl SessionHelperConfig {
    /// Validates startup flags, failing loudly on invalid bounds or conflicts.
    pub fn validate(&self) -> Result<()> {
        if let Some(fd) = self.session_leader_fd {
            if fd < 3 {
                bail!(
                    "--session-leader-fd must be >= 3 to avoid taking ownership of stdio descriptors (got {fd})."
                );
            }
            return Ok(());
        }
        if self.socket.as_os_str().is_empty() {
            bail!("--socket must not be empty.");
        }
        if self.allowed_peer_user.is_some() && self.allowed_peer_uid.is_some() {
            bail!("--allowed-peer-user cannot be combined with --allowed-peer-uid.");
        }
        if let Some(user) = &self.allowed_peer_user {
            validate_username(user)?;
        }
        if self.pam_service.trim().is_empty() || self.pam_service.contains('\0') {
            bail!("--pam-service must not be empty or contain NUL bytes.");
        }
        if self.max_sessions == 0 {
            bail!("--max-sessions must be at least 1.");
        }
        if self.max_sessions_per_user == 0 {
            bail!("--max-sessions-per-user must be at least 1.");
        }
        if self.max_sessions_per_user > self.max_sessions {
            bail!(
                "--max-sessions-per-user ({}) cannot exceed --max-sessions ({}).",
                self.max_sessions_per_user,
                self.max_sessions
            );
        }
        if self.session_ttl_secs == 0 {
            bail!("--session-ttl-secs must be at least 1.");
        }
        if self.proxy_bin.as_os_str().is_empty() {
            bail!("--proxy-bin must not be empty.");
        }
        validate_systemd_unit_name(&self.desktop_service)?;
        for de in &self.allow_de {
            if !ALLOWED_DES.contains(&de.as_str()) {
                bail!(
                    "Invalid --allow-de value {de:?}; expected one of: {}.",
                    ALLOWED_DES.join(", ")
                );
            }
        }
        Ok(())
    }

    /// Extracts the worker launch parameters forwarded to per-user
    /// `wprs-web-proxy --worker-fd` processes.
    pub fn worker_launch_config(&self) -> WorkerLaunchConfig {
        WorkerLaunchConfig {
            proxy_bin: self.proxy_bin.clone(),
            auto_start_desktop: self.auto_start_desktop,
            desktop_service: self.desktop_service.clone(),
            allow_de: self.allow_de.clone(),
            allow_desktop_app: self.allow_desktop_app.clone(),
            apps_config: self.apps_config.clone(),
            app_desktop_dirs: self.app_desktop_dirs.clone(),
            wprsd_socket: self.wprsd_socket.clone(),
            wprsd_control_socket: self.wprsd_control_socket.clone(),
            audiofwd_socket: self.audiofwd_socket.clone(),
            log_level: self.log_level.clone(),
            runtime_dir_override: None,
        }
    }
}

/// Builds the `bpaf` CLI option parser for `wprs-web-session`.
pub fn cli_parser() -> OptionParser<SessionHelperConfig> {
    let session_leader_fd = long("session-leader-fd")
        .help(
            "Internal per-session leader mode communicating with the parent daemon over FD (>= 3).",
        )
        .argument::<RawFd>("FD")
        .optional()
        .hide();

    let socket = long("socket")
        .help("Control AF_UNIX socket path when not systemd socket-activated.")
        .argument::<PathBuf>("PATH")
        .fallback(PathBuf::from(DEFAULT_SESSION_SOCKET));

    let allowed_peer_uid = long("allowed-peer-uid")
        .help("Require connecting control clients to match this UID via SO_PEERCRED.")
        .argument::<u32>("UID")
        .optional();

    let allowed_peer_gid = long("allowed-peer-gid")
        .help("Require connecting control clients to match this GID via SO_PEERCRED.")
        .argument::<u32>("GID")
        .optional();

    let allowed_peer_user = long("allowed-peer-user")
        .help(
            "Resolve this Unix username at startup and require connecting peers to match its UID.",
        )
        .argument::<String>("USER")
        .optional();

    let pam_service = long("pam-service")
        .help("Linux-PAM service name (default: wprs-web).")
        .argument::<String>("SERVICE")
        .fallback(DEFAULT_PAM_SERVICE.to_string());

    let min_uid = long("min-uid")
        .help("Minimum UID permitted to authenticate (default: 1000).")
        .argument::<u32>("UID")
        .fallback(DEFAULT_MIN_UID);

    let allow_root = long("allow-root")
        .help("Allow UID 0 (root) authentication (disabled by default).")
        .switch();

    let max_sessions = long("max-sessions")
        .help("Maximum total concurrent user sessions (default: 64).")
        .argument::<usize>("N")
        .fallback(DEFAULT_MAX_SESSIONS);

    let max_sessions_per_user = long("max-sessions-per-user")
        .help("Maximum concurrent sessions per Unix user (default: 4).")
        .argument::<usize>("N")
        .fallback(DEFAULT_MAX_SESSIONS_PER_USER);

    let session_ttl_secs = long("session-ttl-secs")
        .help("Maximum session lifetime in seconds (default: 86400).")
        .argument::<u64>("SECS")
        .fallback(DEFAULT_SESSION_TTL_SECS);

    let proxy_bin = long("proxy-bin")
        .help("Path to wprs-web-proxy executable spawned per authenticated user.")
        .argument::<PathBuf>("PATH")
        .fallback(PathBuf::from(DEFAULT_PROXY_BIN));

    let auto_start_desktop = long("auto-start-desktop")
        .help("Forward --auto-start-desktop to spawned per-user workers.")
        .switch();

    let desktop_service = long("desktop-service")
        .help("Forward --desktop-service UNIT to spawned per-user workers.")
        .argument::<String>("UNIT")
        .fallback(DEFAULT_DESKTOP_SERVICE.to_string());

    let allow_de = long("allow-de")
        .help("Forward --allow-de DE to spawned per-user workers (repeatable).")
        .argument::<String>("DE")
        .many();

    let allow_desktop_app = long("allow-desktop-app")
        .long("allow-app")
        .help("Forward --allow-desktop-app ID to spawned per-user workers (repeatable).")
        .argument::<String>("ID")
        .many();

    let apps_config = long("apps-config")
        .help("Forward --apps-config PATH to spawned per-user workers.")
        .argument::<PathBuf>("PATH")
        .optional();

    let app_desktop_dirs = long("app-desktop-dirs")
        .help("Forward --app-desktop-dirs DIR to spawned per-user workers (repeatable).")
        .argument::<PathBuf>("DIR")
        .many();

    let wprsd_socket = long("wprsd-socket")
        .long("wprs-socket")
        .help("Optional wprsd socket template (supports {uid} placeholder) forwarded to workers.")
        .argument::<PathBuf>("PATH")
        .optional();

    let wprsd_control_socket = long("wprsd-control-socket")
        .long("wprs-ctrl-socket")
        .help("Optional wprsd control socket template (supports {uid}) forwarded to workers.")
        .argument::<PathBuf>("PATH")
        .optional();

    let audiofwd_socket = long("audiofwd-socket")
        .long("audio-socket")
        .help("Optional audiofwd socket template (supports {uid}) forwarded to workers.")
        .argument::<PathBuf>("PATH")
        .optional();

    let log_level = long("log-level")
        .help("Tracing log filter directive (default: info).")
        .argument::<String>("FILTER")
        .fallback("info".to_string());

    construct!(SessionHelperConfig {
        session_leader_fd,
        socket,
        allowed_peer_uid,
        allowed_peer_gid,
        allowed_peer_user,
        pam_service,
        min_uid,
        allow_root,
        max_sessions,
        max_sessions_per_user,
        session_ttl_secs,
        proxy_bin,
        auto_start_desktop,
        desktop_service,
        allow_de,
        allow_desktop_app,
        apps_config,
        app_desktop_dirs,
        wprsd_socket,
        wprsd_control_socket,
        audiofwd_socket,
        log_level,
    })
    .to_options()
    .descr("Privileged Linux-PAM session helper for multi-user wprs-web-proxy.")
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;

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

//! `wprsd-ctrl.sock` session introspection, debounced `--auto-start-desktop`,
//! and strictly allowlisted desktop/application launching.

use std::fmt;
use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use tokio::process::Command;
use tokio::sync::Mutex;
use tracing::debug;
use tracing::warn;
use wprs_protocol::control_server::WprsdControlRequest;
use wprs_protocol::control_server::WprsdInfo;
use wprs_protocol::control_server::send_request;
use wprs_protocol::time::BootTime;

use crate::desktop_entry::AppTarget;
use crate::desktop_entry::TargetRegistry;
use crate::desktop_entry::TargetsResponse;
use crate::desktop_entry::validate_desktop_environment;

const CONTROL_QUERY_TIMEOUT: Duration = Duration::from_secs(2);
const SYSTEMCTL_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_AUTO_START_DEBOUNCE: Duration = Duration::from_secs(10);
const DEFAULT_WAYLAND_DISPLAY: &str = "wprs-0";

/// Response body returned by `GET /api/session`.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct SessionStatusResponse {
    pub wprsd_reachable: bool,
    pub connected: bool,
    pub surface_count: usize,
    pub wayland_display: Option<String>,
    pub desktop_service: String,
    pub desktop_active: bool,
    pub auto_start_desktop: bool,
    pub audio_available: bool,
    #[serde(rename = "wtPort", default, skip_serializing_if = "Option::is_none")]
    pub wt_port: Option<u16>,
    #[serde(
        rename = "wtCertHash",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub wt_cert_hash: Option<String>,
}

/// Response body returned by `POST /api/launch`.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct LaunchResponse {
    pub target_id: String,
    pub pid: u32,
    pub wayland_display: String,
}

/// Error returned by [`SessionController::launch_app`] so HTTP handlers map
/// unknown targets to `404` and spawn failures to `500`.
#[derive(Debug)]
pub enum LaunchError {
    UnknownTarget(String),
    SpawnFailed(anyhow::Error),
}

impl fmt::Display for LaunchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTarget(id) => {
                write!(f, "Launch target {id:?} is not in the server allowlist.")
            },
            Self::SpawnFailed(err) => write!(f, "Failed to launch target: {err}"),
        }
    }
}

impl std::error::Error for LaunchError {}

/// Queries live state from `wprsd-ctrl.sock`.
pub trait WprsdControlClient: Send + Sync + fmt::Debug {
    fn query_info(&self) -> Result<WprsdInfo>;
}

/// Production control-socket client talking to `wprsd-ctrl.sock`.
#[derive(Debug, Clone)]
pub struct UnixWprsdControlClient {
    socket_path: PathBuf,
}

impl UnixWprsdControlClient {
    pub fn new(socket_path: PathBuf) -> Self {
        Self { socket_path }
    }
}

impl WprsdControlClient for UnixWprsdControlClient {
    fn query_info(&self) -> Result<WprsdInfo> {
        let req_line = serde_json::to_string(&WprsdControlRequest::Info)
            .context("Failed to serialize WprsdControlRequest::Info.")?;
        let payload = send_request(&self.socket_path, &req_line, CONTROL_QUERY_TIMEOUT)
            .context("Failed to query wprsd control socket.")?;
        serde_json::from_str(&payload).context("Failed to parse WprsdInfo JSON payload.")
    }
}

/// Controls the user's systemd desktop unit (`wprs-desktop.service`).
pub trait SystemdController: Send + Sync + fmt::Debug {
    fn is_active(&self, unit: &str) -> Result<bool>;
    fn start_unit(&self, unit: &str) -> Result<()>;
    fn stop_unit(&self, unit: &str) -> Result<()>;
    fn restart_unit(&self, unit: &str) -> Result<()>;
}

/// Production systemd `--user` controller executing `/usr/bin/systemctl` (or
/// `systemctl` on `PATH`) without invoking a shell.
#[derive(Debug, Default)]
pub struct UserSystemdController;

fn run_systemctl(args: &[&str]) -> Result<std::process::Output> {
    let output = std::process::Command::new("systemctl")
        .arg("--user")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("Failed to execute systemctl --user {}.", args.join(" ")))?;
    Ok(output)
}

impl SystemdController for UserSystemdController {
    fn is_active(&self, unit: &str) -> Result<bool> {
        let output = run_systemctl(&["is-active", "--quiet", unit])?;
        Ok(output.status.success())
    }

    fn start_unit(&self, unit: &str) -> Result<()> {
        let output = run_systemctl(&["start", unit])?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("systemctl --user start {unit} failed: {}", stderr.trim());
        }
        Ok(())
    }

    fn stop_unit(&self, unit: &str) -> Result<()> {
        let output = run_systemctl(&["stop", unit])?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("systemctl --user stop {unit} failed: {}", stderr.trim());
        }
        Ok(())
    }

    fn restart_unit(&self, unit: &str) -> Result<()> {
        let output = run_systemctl(&["restart", unit])?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("systemctl --user restart {unit} failed: {}", stderr.trim());
        }
        Ok(())
    }
}

/// Spawns allowlisted GUI applications directly onto `wprsd`'s Wayland display.
pub trait AppLauncher: Send + Sync + fmt::Debug {
    fn spawn_app(&self, target: &AppTarget, wayland_display: &str) -> Result<u32>;
}

/// Production launcher spawning allowlisted targets directly with Wayland
/// environment variables and a background child-reaper task.
#[derive(Debug, Default)]
pub struct ProcessAppLauncher;

const WAYLAND_ENV_DEFAULTS: &[(&str, &str)] = &[
    ("GDK_BACKEND", "wayland"),
    ("QT_QPA_PLATFORM", "wayland"),
    ("SDL_VIDEODRIVER", "wayland"),
    ("MOZ_ENABLE_WAYLAND", "1"),
    ("XDG_SESSION_TYPE", "wayland"),
];

impl AppLauncher for ProcessAppLauncher {
    fn spawn_app(&self, target: &AppTarget, wayland_display: &str) -> Result<u32> {
        let mut cmd = Command::new(&target.program);
        cmd.args(&target.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .env("WAYLAND_DISPLAY", wayland_display);

        for &(key, default_val) in WAYLAND_ENV_DEFAULTS {
            if std::env::var_os(key).is_none() {
                cmd.env(key, default_val);
            }
        }

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to spawn allowlisted target {:?} ({:?}).",
                target.id, target.program
            )
        })?;
        let pid = child.id().unwrap_or(0);
        let target_id = target.id.clone();

        // Reap launched process asynchronously so completed children do not
        // linger as zombies.
        tokio::spawn(async move {
            match child.wait().await {
                Ok(status) => debug!(target_id = %target_id, pid, %status, "Launched app exited."),
                Err(err) => {
                    warn!(target_id = %target_id, pid, error = %err, "Failed waiting on launched app.")
                },
            }
        });
        Ok(pid)
    }
}

fn write_desktop_env_override(path: &PathBuf, de: &str) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "Desktop env path {} has no parent directory.",
            path.display()
        )
    })?;
    fs::create_dir_all(parent)
        .with_context(|| format!("Failed to create directory {}.", parent.display()))?;

    let tmp_path = parent.join(format!(
        ".wprs-desktop.env.tmp.{}.{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));

    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp_path)
        .with_context(|| {
            format!(
                "Failed to create temporary env file {}.",
                tmp_path.display()
            )
        })?;
    writeln!(file, "WPRS_DESKTOP_DE={de}")
        .with_context(|| format!("Failed to write {}.", tmp_path.display()))?;
    file.sync_all()
        .with_context(|| format!("Failed to sync {}.", tmp_path.display()))?;
    drop(file);

    fs::rename(&tmp_path, path).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!("Failed to install desktop env override {}.", path.display())
    })?;
    Ok(())
}

/// Validates a systemd unit name configured via `--desktop-service`.
pub fn validate_systemd_unit_name(unit: &str) -> Result<()> {
    if unit.is_empty()
        || unit.len() > 255
        || !unit
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@' | b':'))
    {
        bail!("Invalid systemd unit name {unit:?}.");
    }
    Ok(())
}

/// Coordinates `wprsd` introspection, desktop lifecycle, debounced auto-start,
/// and allowlisted application launching.
#[derive(Debug)]
pub struct SessionController {
    wprsd_client: Arc<dyn WprsdControlClient>,
    systemd: Arc<dyn SystemdController>,
    launcher: Arc<dyn AppLauncher>,
    targets: TargetRegistry,
    desktop_service: String,
    desktop_env_file: PathBuf,
    auto_start_desktop: bool,
    auto_start_debounce: Duration,
    last_auto_start: Mutex<Option<BootTime>>,
}

impl SessionController {
    /// Creates a new [`SessionController`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wprsd_client: Arc<dyn WprsdControlClient>,
        systemd: Arc<dyn SystemdController>,
        launcher: Arc<dyn AppLauncher>,
        targets: TargetRegistry,
        desktop_service: String,
        desktop_env_file: PathBuf,
        auto_start_desktop: bool,
    ) -> Self {
        Self {
            wprsd_client,
            systemd,
            launcher,
            targets,
            desktop_service,
            desktop_env_file,
            auto_start_desktop,
            auto_start_debounce: DEFAULT_AUTO_START_DEBOUNCE,
            last_auto_start: Mutex::new(None),
        }
    }

    #[cfg(test)]
    fn with_auto_start_debounce(mut self, debounce: Duration) -> Self {
        self.auto_start_debounce = debounce;
        self
    }

    /// Returns the public allowlisted desktop environments and apps.
    pub fn public_targets(&self) -> TargetsResponse {
        self.targets.public_targets()
    }

    async fn query_wprsd_info(&self) -> Result<WprsdInfo> {
        let client = Arc::clone(&self.wprsd_client);
        tokio::task::spawn_blocking(move || client.query_info())
            .await
            .context("wprsd control query task panicked.")?
    }

    async fn is_desktop_active(&self) -> bool {
        let systemd = Arc::clone(&self.systemd);
        let unit = self.desktop_service.clone();
        let fut = tokio::task::spawn_blocking(move || systemd.is_active(&unit));
        match tokio::time::timeout(SYSTEMCTL_TIMEOUT, fut).await {
            Ok(Ok(Ok(active))) => active,
            Ok(Ok(Err(err))) => {
                debug!(error = %err, "Failed to query desktop systemd unit state.");
                false
            },
            Ok(Err(_)) | Err(_) => false,
        }
    }

    /// Queries `wprsd-ctrl.sock` and systemd user state for `GET /api/session`.
    pub async fn session_status(&self, audio_available: bool) -> SessionStatusResponse {
        let (info_res, desktop_active) =
            tokio::join!(self.query_wprsd_info(), self.is_desktop_active());
        match info_res {
            Ok(info) => SessionStatusResponse {
                wprsd_reachable: true,
                connected: info.connected,
                surface_count: info.surface_count,
                wayland_display: info.wayland_display,
                desktop_service: self.desktop_service.clone(),
                desktop_active,
                auto_start_desktop: self.auto_start_desktop,
                audio_available,
                wt_port: None,
                wt_cert_hash: None,
            },
            Err(err) => {
                debug!(error = %err, "wprsd control socket is unavailable.");
                SessionStatusResponse {
                    wprsd_reachable: false,
                    connected: false,
                    surface_count: 0,
                    wayland_display: None,
                    desktop_service: self.desktop_service.clone(),
                    desktop_active,
                    auto_start_desktop: self.auto_start_desktop,
                    audio_available,
                    wt_port: None,
                    wt_cert_hash: None,
                }
            },
        }
    }

    /// When `--auto-start-desktop` is enabled, starts the configured desktop
    /// service if `wprsd` currently reports zero surfaces and the service is
    /// inactive. Concurrent connects are debounced.
    pub async fn maybe_auto_start_desktop(&self) -> Result<bool> {
        if !self.auto_start_desktop {
            return Ok(false);
        }

        let mut last_guard = self.last_auto_start.lock().await;
        if let Some(last) = *last_guard
            && last.elapsed() < self.auto_start_debounce
        {
            return Ok(false);
        }

        let info = match self.query_wprsd_info().await {
            Ok(info) => info,
            Err(err) => {
                debug!(error = %err, "Skipping desktop auto-start: wprsd control socket unreachable.");
                return Ok(false);
            },
        };
        if info.surface_count > 0 {
            return Ok(false);
        }
        if self.is_desktop_active().await {
            return Ok(false);
        }

        *last_guard = Some(BootTime::now());
        drop(last_guard);

        let systemd = Arc::clone(&self.systemd);
        let unit = self.desktop_service.clone();
        let res = tokio::time::timeout(
            SYSTEMCTL_TIMEOUT,
            tokio::task::spawn_blocking(move || systemd.start_unit(&unit)),
        )
        .await
        .context("Timed out starting desktop service.")?
        .context("Desktop auto-start worker task panicked.")?;
        res?;
        Ok(true)
    }

    /// Starts (or restarts with an allowlisted `de` override) the configured
    /// desktop systemd service.
    pub async fn start_desktop(&self, de: Option<&str>) -> Result<Option<&'static str>> {
        let validated_de = match de {
            Some(raw) => Some(validate_desktop_environment(raw)?),
            None => None,
        };

        let systemd = Arc::clone(&self.systemd);
        let unit = self.desktop_service.clone();
        let env_file = self.desktop_env_file.clone();

        tokio::time::timeout(
            SYSTEMCTL_TIMEOUT,
            tokio::task::spawn_blocking(move || -> Result<()> {
                if let Some(de_name) = validated_de {
                    write_desktop_env_override(&env_file, de_name)?;
                    systemd.restart_unit(&unit)
                } else {
                    systemd.start_unit(&unit)
                }
            }),
        )
        .await
        .context("Timed out starting desktop service.")?
        .context("Desktop start worker task panicked.")??;

        Ok(validated_de)
    }

    /// Stops the configured desktop systemd service.
    pub async fn stop_desktop(&self) -> Result<()> {
        let systemd = Arc::clone(&self.systemd);
        let unit = self.desktop_service.clone();
        tokio::time::timeout(
            SYSTEMCTL_TIMEOUT,
            tokio::task::spawn_blocking(move || systemd.stop_unit(&unit)),
        )
        .await
        .context("Timed out stopping desktop service.")?
        .context("Desktop stop worker task panicked.")??;
        Ok(())
    }

    /// Launches a server-allowlisted application target by `target_id`.
    pub async fn launch_app(
        &self,
        target_id: &str,
    ) -> std::result::Result<LaunchResponse, LaunchError> {
        let target = self
            .targets
            .get(target_id)
            .cloned()
            .ok_or_else(|| LaunchError::UnknownTarget(target_id.to_string()))?;

        let wayland_display = self
            .query_wprsd_info()
            .await
            .ok()
            .and_then(|info| info.wayland_display)
            .unwrap_or_else(|| DEFAULT_WAYLAND_DISPLAY.to_string());

        let pid = self
            .launcher
            .spawn_app(&target, &wayland_display)
            .map_err(LaunchError::SpawnFailed)?;

        Ok(LaunchResponse {
            target_id: target.id,
            pid,
            wayland_display,
        })
    }
}

#[cfg(test)]
#[path = "session_control_tests.rs"]
mod tests;

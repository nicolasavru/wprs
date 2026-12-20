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
use std::sync::Mutex as StdMutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use wprs_protocol::control_server::BuildInfo;
use wprs_protocol::control_server::FrameCountersSummary;
use wprs_protocol::control_server::LinkEstimatorSummary;
use wprs_protocol::control_server::LocalDmabufServerStats;
use wprs_protocol::control_server::LocalShmServerStats;
use wprs_protocol::control_server::ServerTileCacheSummary;
use wprs_protocol::control_server::ShadowBufferSummary;
use wprs_protocol::serialization::CompressionMode;

use super::*;

#[derive(Debug)]
struct FakeWprsdClient {
    surface_count: AtomicUsize,
    wayland_display: String,
    xwayland_display: Option<u32>,
    xwayland_xauthority: Option<String>,
    fail_first_queries: AtomicUsize,
}

impl WprsdControlClient for FakeWprsdClient {
    fn query_info(&self) -> Result<WprsdInfo> {
        let prev = self.fail_first_queries.load(Ordering::SeqCst);
        if prev > 0
            && self
                .fail_first_queries
                .compare_exchange(prev, prev - 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            bail!("wprsd-ctrl.sock not bound yet");
        }
        Ok(WprsdInfo {
            build: BuildInfo {
                version: "0.1.0".to_string(),
                schema_hash: "test".to_string(),
                simd_tier: "scalar".to_string(),
                features: vec![],
            },
            pid: 42,
            wayland_display: Some(self.wayland_display.clone()),
            xwayland_backend: "none".to_string(),
            xwayland_display: self.xwayland_display,
            xwayland_xauthority: self.xwayland_xauthority.clone(),
            dmabuf_mode: "off".to_string(),
            dmabuf_backend: "none".to_string(),
            dmabuf_explicit_sync: false,
            hw_video_encode_codecs: vec![],
            connected: true,
            compression_mode: CompressionMode::Lossless,
            effective_compression_mode: CompressionMode::Lossless,
            adaptive_hybrid_enabled: false,
            adaptive_tier: None,
            video_mode_enabled: false,
            peer_supports_av1: false,
            av1_encoders_active: 0,
            av1_encoders_max: 0,
            client_video_only: false,
            session_locked: false,
            file_dnd_enabled: false,
            in_flight_frames: 0,
            max_in_flight_frames: 2,
            deferred_surfaces: 0,
            deferred_surface_ids: vec![],
            surface_count: self.surface_count.load(Ordering::SeqCst),
            shadow_buffers: ShadowBufferSummary::default(),
            tile_cache: ServerTileCacheSummary::default(),
            link_estimator: LinkEstimatorSummary::default(),
            frame_counters: FrameCountersSummary::default(),
            local_shm: LocalShmServerStats::default(),
            local_dmabuf: LocalDmabufServerStats::default(),
            log_levels: None,
            quic_endpoint_id: None,
            quic_listen_addrs: vec![],
        })
    }
}

#[derive(Debug, Default)]
struct FakeSystemd {
    active: AtomicBool,
    starts: AtomicUsize,
    stops: AtomicUsize,
    restarts: AtomicUsize,
}

impl SystemdController for FakeSystemd {
    fn is_active(&self, _unit: &str) -> Result<bool> {
        Ok(self.active.load(Ordering::SeqCst))
    }

    fn start_unit(&self, _unit: &str) -> Result<()> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        self.active.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn stop_unit(&self, _unit: &str) -> Result<()> {
        self.stops.fetch_add(1, Ordering::SeqCst);
        self.active.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn restart_unit(&self, _unit: &str) -> Result<()> {
        self.restarts.fetch_add(1, Ordering::SeqCst);
        self.active.store(true, Ordering::SeqCst);
        Ok(())
    }
}

type LaunchedRecord = (String, String, Option<String>, Option<String>);

#[derive(Debug, Default)]
struct FakeLauncher {
    launched: StdMutex<Vec<LaunchedRecord>>,
}

impl AppLauncher for FakeLauncher {
    fn spawn_app(
        &self,
        target: &AppTarget,
        wayland_display: &str,
        xwayland_display: Option<&str>,
        xwayland_xauthority: Option<&str>,
    ) -> Result<u32> {
        self.launched.lock().unwrap().push((
            target.id.clone(),
            wayland_display.to_string(),
            xwayland_display.map(str::to_string),
            xwayland_xauthority.map(str::to_string),
        ));
        Ok(9001)
    }
}

#[test]
fn validate_systemd_unit_name_accepts_units_and_rejects_injection() {
    assert!(validate_systemd_unit_name("wprs-desktop.service").is_ok());
    assert!(validate_systemd_unit_name("wprs-desktop@1.service").is_ok());
    assert!(validate_systemd_unit_name("").is_err());
    assert!(validate_systemd_unit_name("wprs.service; rm -rf /").is_err());
    assert!(validate_systemd_unit_name("../evil.service").is_err());
}

#[test]
fn build_app_launch_spec_wraps_in_user_scope_and_propagates_xwayland_env() {
    let target = AppTarget {
        id: "foot".to_string(),
        name: "Foot".to_string(),
        program: "/usr/bin/foot".to_string(),
        args: vec!["--server".to_string()],
    };

    let scoped = build_app_launch_spec(
        &target,
        "wprs-3",
        Some(":12"),
        Some("/run/user/1000/wprs-xauth"),
        true,
    );
    assert_eq!(scoped.program, "systemd-run");
    assert_eq!(
        scoped.args,
        vec![
            "--user",
            "--scope",
            "--slice=app.slice",
            "--collect",
            "--quiet",
            "--",
            "/usr/bin/foot",
            "--server",
        ]
    );
    assert!(
        scoped
            .env_set
            .contains(&("WAYLAND_DISPLAY".to_string(), "wprs-3".to_string()))
    );
    assert!(
        scoped
            .env_set
            .contains(&("DISPLAY".to_string(), ":12".to_string()))
    );
    assert!(scoped.env_set.contains(&(
        "XAUTHORITY".to_string(),
        "/run/user/1000/wprs-xauth".to_string()
    )));
    assert!(scoped.env_remove.is_empty());

    let direct_no_x = build_app_launch_spec(&target, "wprs-3", None, None, false);
    assert_eq!(direct_no_x.program, "/usr/bin/foot");
    assert_eq!(direct_no_x.args, vec!["--server"]);
    assert_eq!(direct_no_x.env_remove, vec!["DISPLAY", "XAUTHORITY"]);
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn auto_start_waits_for_control_readiness_preserves_env_lines_and_forwards_xwayland() {
    let env_dir = std::env::temp_dir().join(format!(
        "wprs-web-proxy-ctrl-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let env_file = env_dir.join("wprs-desktop.env");
    fs::create_dir_all(&env_dir).unwrap();
    fs::write(
        &env_file,
        "WPRS_DESKTOP_OUTPUTS=1920x1080\nWPRS_DESKTOP_DE=plasma\nWAYLAND_DISPLAY=wprs-7\n",
    )
    .unwrap();

    let wprsd = Arc::new(FakeWprsdClient {
        surface_count: AtomicUsize::new(0),
        wayland_display: "wprs-7".to_string(),
        xwayland_display: Some(14),
        xwayland_xauthority: Some("/run/user/1000/xauth".to_string()),
        fail_first_queries: AtomicUsize::new(2),
    });
    let systemd = Arc::new(FakeSystemd::default());
    let launcher = Arc::new(FakeLauncher::default());
    let mut targets = TargetRegistry::default()
        .with_allowed_desktop_environments(&["sway".to_string(), "labwc".to_string()])
        .unwrap();
    targets
        .insert(AppTarget {
            id: "foot".to_string(),
            name: "Foot".to_string(),
            program: "/usr/bin/foot".to_string(),
            args: vec![],
        })
        .unwrap();

    let ctrl = SessionController::new(
        wprsd.clone(),
        systemd.clone(),
        launcher.clone(),
        targets,
        "wprs-desktop.service".to_string(),
        env_file.clone(),
        true,
    )
    .with_auto_start_debounce(Duration::from_secs(60))
    .with_control_ready_timeout(Duration::from_secs(1));

    // First auto-start retries past two initial control-socket failures (`P4`)
    // and starts the desktop unit once `wprsd-ctrl.sock` responds.
    assert!(ctrl.maybe_auto_start_desktop().await.unwrap());
    assert_eq!(systemd.starts.load(Ordering::SeqCst), 1);

    let status = ctrl.session_status(true).await;
    assert!(status.wprsd_reachable);
    assert!(status.audio_available);

    // Immediate second call is debounced even if service stopped.
    systemd.active.store(false, Ordering::SeqCst);
    assert!(!ctrl.maybe_auto_start_desktop().await.unwrap());
    assert_eq!(systemd.starts.load(Ordering::SeqCst), 1);

    // Disallowed DE (not in --allow-de subset) fails; allowed DE preserves
    // non-WPRS_DESKTOP_DE lines while updating WPRS_DESKTOP_DE in place (`P13`).
    assert!(ctrl.start_desktop(Some("plasma")).await.is_err());
    assert!(ctrl.start_desktop(Some("evil-shell")).await.is_err());
    assert_eq!(
        ctrl.start_desktop(Some("sway")).await.unwrap(),
        Some("sway")
    );
    assert_eq!(
        std::fs::read_to_string(&env_file).unwrap(),
        "WPRS_DESKTOP_OUTPUTS=1920x1080\nWAYLAND_DISPLAY=wprs-7\nWPRS_DESKTOP_DE=sway\n"
    );
    assert_eq!(systemd.restarts.load(Ordering::SeqCst), 1);

    ctrl.stop_desktop().await.unwrap();
    assert_eq!(systemd.stops.load(Ordering::SeqCst), 1);

    // Allowlisted app launches onto wprs-7 with XWayland DISPLAY + XAUTHORITY (`D7`).
    let resp = ctrl.launch_app("foot").await.unwrap();
    assert_eq!(resp.pid, 9001);
    assert_eq!(resp.wayland_display, "wprs-7");
    assert_eq!(
        launcher.launched.lock().unwrap().as_slice(),
        &[(
            "foot".to_string(),
            "wprs-7".to_string(),
            Some(":14".to_string()),
            Some("/run/user/1000/xauth".to_string()),
        )]
    );
    assert!(matches!(
        ctrl.launch_app("/bin/sh").await,
        Err(LaunchError::UnknownTarget(_))
    ));

    let _ = std::fs::remove_dir_all(&env_dir);
}

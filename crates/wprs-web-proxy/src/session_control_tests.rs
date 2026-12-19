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
}

impl WprsdControlClient for FakeWprsdClient {
    fn query_info(&self) -> Result<WprsdInfo> {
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
            xwayland_display: None,
            xwayland_xauthority: None,
            dmabuf_mode: "off".to_string(),
            dmabuf_backend: "none".to_string(),
            dmabuf_explicit_sync: false,
            connected: true,
            compression_mode: CompressionMode::Lossless,
            effective_compression_mode: CompressionMode::Lossless,
            adaptive_hybrid_enabled: false,
            adaptive_tier: None,
            video_mode_enabled: false,
            peer_supports_av1: false,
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

#[derive(Debug, Default)]
struct FakeLauncher {
    launched: StdMutex<Vec<(String, String)>>,
}

impl AppLauncher for FakeLauncher {
    fn spawn_app(&self, target: &AppTarget, wayland_display: &str) -> Result<u32> {
        self.launched
            .lock()
            .unwrap()
            .push((target.id.clone(), wayland_display.to_string()));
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

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn auto_start_debounces_and_allowlist_controls_launch_and_de() {
    let env_dir = std::env::temp_dir().join(format!(
        "wprs-web-proxy-ctrl-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let env_file = env_dir.join("wprs-desktop.env");

    let wprsd = Arc::new(FakeWprsdClient {
        surface_count: AtomicUsize::new(0),
        wayland_display: "wprs-7".to_string(),
    });
    let systemd = Arc::new(FakeSystemd::default());
    let launcher = Arc::new(FakeLauncher::default());
    let mut targets = TargetRegistry::default();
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
    .with_auto_start_debounce(Duration::from_secs(60));

    let status = ctrl.session_status(true).await;
    assert!(status.wprsd_reachable);
    assert!(status.audio_available);

    // First auto-start triggers when surface_count == 0 and desktop inactive.
    assert!(ctrl.maybe_auto_start_desktop().await.unwrap());
    assert_eq!(systemd.starts.load(Ordering::SeqCst), 1);

    // Immediate second call is debounced even if service stopped.
    systemd.active.store(false, Ordering::SeqCst);
    assert!(!ctrl.maybe_auto_start_desktop().await.unwrap());
    assert_eq!(systemd.starts.load(Ordering::SeqCst), 1);

    // Allowlisted DE override writes env file and restarts unit; invalid DE fails.
    assert!(ctrl.start_desktop(Some("evil-shell")).await.is_err());
    assert_eq!(
        ctrl.start_desktop(Some("sway")).await.unwrap(),
        Some("sway")
    );
    assert_eq!(
        std::fs::read_to_string(&env_file).unwrap(),
        "WPRS_DESKTOP_DE=sway\n"
    );
    assert_eq!(systemd.restarts.load(Ordering::SeqCst), 1);

    ctrl.stop_desktop().await.unwrap();
    assert_eq!(systemd.stops.load(Ordering::SeqCst), 1);

    // Allowlisted app launches onto wprs-7; unconfigured app is rejected.
    let resp = ctrl.launch_app("foot").await.unwrap();
    assert_eq!(resp.pid, 9001);
    assert_eq!(resp.wayland_display, "wprs-7");
    assert!(matches!(
        ctrl.launch_app("/bin/sh").await,
        Err(LaunchError::UnknownTarget(_))
    ));

    let _ = std::fs::remove_dir_all(&env_dir);
}

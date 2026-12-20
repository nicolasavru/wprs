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

use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use wprs_protocol::control_server::BuildInfo;
use wprs_protocol::control_server::ClientTileCacheSummary;
use wprs_protocol::control_server::DebugOverlayAction;
use wprs_protocol::control_server::FrameCountersSummary;
use wprs_protocol::control_server::LinkEstimatorSummary;
use wprs_protocol::control_server::LocalDmabufServerStats;
use wprs_protocol::control_server::LocalShmServerStats;
use wprs_protocol::control_server::LogLevels;
use wprs_protocol::control_server::LogScope;
use wprs_protocol::control_server::ServerTileCacheSummary;
use wprs_protocol::control_server::ShadowBufferSummary;
use wprs_protocol::control_server::SurfaceIdMapping;
use wprs_protocol::control_server::WprscInfo;
use wprs_protocol::control_server::WprsdInfo;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::JpegSubsamp;
use wprs_protocol::serialization::LogTarget;

use crate::tray::ActiveMode;
use crate::tray::SessionHealth;
use crate::tray::SessionSnapshot;
use crate::tray::TraySnapshot;
use crate::tray::TrayStatus;
use crate::tray::active_mode_for_info;
use crate::tray::aggregate_tray_status;
use crate::tray::debug_log_target;
use crate::tray::format_bitrate;
use crate::tray::format_cache_hit_rate;
use crate::tray::format_compression_mode;
use crate::tray::format_copy_info;
use crate::tray::format_session_mode_summary;
use crate::tray::format_tooltip;
use crate::tray::icons::ICON_SIZE_LARGE;
use crate::tray::icons::ICON_SIZE_SMALL;
use crate::tray::icons::render_status_icon;
use crate::tray::icons::status_badge_rgb;
use crate::tray::icons::status_icon_pixmaps;
use crate::tray::is_debug_filter;
use crate::tray::is_debug_logging_active;
use crate::tray::menu::DebugLogFilterMemory;
use crate::tray::menu::HEADER_MENU_ID;
use crate::tray::menu::IDLE_PLACEHOLDER_ID;
use crate::tray::menu::MenuAction;
use crate::tray::menu::MenuItemKind;
use crate::tray::menu::MenuModel;
use crate::tray::menu::MenuToggle;
use crate::tray::menu::QUIT_TRAY_ID;
use crate::tray::menu::REFRESH_NOW_ID;
use crate::tray::menu::ROOT_MENU_ID;
use crate::tray::sessions::CommandSpec;
use crate::tray::sessions::SESSION_RECORD_VERSION;
use crate::tray::sessions::SessionRecord;
use crate::tray::sessions::classify_session_health;
use crate::tray::sessions::discover_session_records;
use crate::tray::sessions::parse_proc_stat_is_alive;
use crate::tray::sessions::parse_session_record;
use crate::tray::sessions::plan_clipboard_commands;
use crate::tray::sessions::plan_detach_commands;
use crate::tray::sessions::plan_restart_wprsd_commands;
use crate::tray::sessions::resolve_sessions_dir;
use crate::tray::toplevel_window_count;

fn sample_record(dest: &str, hash: &str) -> SessionRecord {
    SessionRecord {
        version: SESSION_RECORD_VERSION,
        destination: dest.to_string(),
        destination_hash: hash.to_string(),
        supervisor: "systemd".to_string(),
        unit_name: Some(format!("wprsc-{hash}.service")),
        pid: Some(4242),
        log_file: None,
        socket_path: format!("/run/user/1000/wprs_{hash}.sock"),
        control_socket_path: format!("/run/user/1000/wprsc-ctrl_{hash}.sock"),
        transport: "ssh".to_string(),
    }
}

fn sample_build_info() -> BuildInfo {
    BuildInfo {
        version: "0.1.0".to_string(),
        schema_hash: "0123456789abcdef".to_string(),
        simd_tier: "avx2".to_string(),
        features: vec!["av1".to_string(), "dbus".to_string()],
    }
}

fn sample_server_info() -> WprsdInfo {
    let hybrid = CompressionMode::hybrid_default();
    WprsdInfo {
        build: sample_build_info(),
        pid: 2001,
        wayland_display: Some("wprs-0".to_string()),
        xwayland_backend: "xwayland-xdg-shell".to_string(),
        xwayland_display: Some(100),
        xwayland_xauthority: None,
        dmabuf_mode: "auto".to_string(),
        dmabuf_backend: "inactive".to_string(),
        dmabuf_explicit_sync: false,
        hw_video_encode_codecs: Vec::new(),
        connected: true,
        compression_mode: hybrid,
        effective_compression_mode: hybrid,
        adaptive_hybrid_enabled: true,
        adaptive_tier: Some(0),
        video_mode_enabled: true,
        peer_supports_av1: true,
        av1_encoders_active: 0,
        av1_encoders_max: 4,
        client_video_only: false,
        session_locked: false,
        file_dnd_enabled: false,
        in_flight_frames: 1,
        max_in_flight_frames: 3,
        deferred_surfaces: 0,
        deferred_surface_ids: Vec::new(),
        surface_count: 4,
        shadow_buffers: ShadowBufferSummary::default(),
        tile_cache: ServerTileCacheSummary {
            enabled: true,
            entries: 120,
            max_entries: 1024,
            l2_bytes: 512 * 1024,
            l2_budget_bytes: 64 * 1024 * 1024,
            small_entries: 20,
            main_entries: 100,
            ghost_entries: 5,
            hits: 885,
            misses: 115,
            puts: 115,
            evictions: 0,
            resumed: false,
            committed_seq: 42,
        },
        link_estimator: LinkEstimatorSummary {
            samples: 25,
            min_rtt_ms: Some(10.2),
            ewma_rtt_ms: Some(12.4),
            queue_delay_ms: 2.2,
            ewma_bps: Some(4_200_000),
            target_framerate_hz: 60,
            video_active_surfaces: 0,
        },
        frame_counters: FrameCountersSummary::default(),
        local_shm: LocalShmServerStats::default(),
        local_dmabuf: LocalDmabufServerStats::default(),
        log_levels: Some(LogLevels {
            stderr: "info".to_string(),
            file: None,
        }),
        quic_endpoint_id: None,
        quic_listen_addrs: Vec::new(),
    }
}

fn sample_client_info() -> WprscInfo {
    WprscInfo {
        build: sample_build_info(),
        pid: 1001,
        connected: true,
        transport_closed: false,
        local_fd_channel_active: false,
        session_locked: false,
        compression_mode: CompressionMode::hybrid_default(),
        capabilities: None,
        tile_cache: ClientTileCacheSummary::default(),
        local_shm_pools: 0,
        local_dmabuf_buffers: 0,
        local_dmabuf_timelines: 0,
        surfaces: vec![
            SurfaceIdMapping {
                client_id: 1,
                remote_surface_id: 1,
                host_object_id: 10,
                role: "toplevel".to_string(),
                size: Some([1280, 720]),
                buffer_kind: "compressed".to_string(),
            },
            SurfaceIdMapping {
                client_id: 1,
                remote_surface_id: 2,
                host_object_id: 11,
                role: "popup".to_string(),
                size: Some([200, 100]),
                buffer_kind: "compressed".to_string(),
            },
            SurfaceIdMapping {
                client_id: 2,
                remote_surface_id: 3,
                host_object_id: 12,
                role: "xdg_toplevel".to_string(),
                size: Some([800, 600]),
                buffer_kind: "compressed".to_string(),
            },
        ],
        server_info: Some(sample_server_info()),
        server_info_error: None,
        log_levels: Some(LogLevels {
            stderr: "info".to_string(),
            file: None,
        }),
        debug_overlay: false,
        adaptive_hybrid_override: None,
        wire_record: None,
        transport_kind: Some("unix".to_string()),
        quic_used_0rtt: None,
        fullscreen: false,
        ungrab_chord: "Ctrl+Alt+Shift+G".to_string(),
        shortcuts_inhibited_toplevels: 0,
        escaped_toplevels: 0,
        hw_video_decode_codecs: Vec::new(),
        standby: false,
        output_count: 1,
    }
}

#[test]
fn session_record_parsing_defaults_and_validation() {
    // Missing `transport` defaults to `"ssh"`; unknown launcher fields are ignored.
    let raw = r#"{
        "version": 1,
        "destination": "devbox.example",
        "destination_hash": "abcdef123456",
        "supervisor": "systemd",
        "unit_name": "wprsc-abcdef123456.service",
        "pid": 1234,
        "log_file": null,
        "socket_path": "/run/user/1000/wprs_abcdef.sock",
        "control_socket_path": "/run/user/1000/wprsc-ctrl_abcdef.sock",
        "wprsc_cmd": ["wprsc"],
        "wprsc_env": {},
        "ssh_tunnel_args": [],
        "started_at": "2026-01-01T00:00:00Z"
    }"#;
    let parsed = parse_session_record(raw).expect("valid v1 record must parse");
    assert_eq!(parsed.version, 1);
    assert_eq!(parsed.destination, "devbox.example");
    assert_eq!(parsed.transport, "ssh");
    assert_eq!(
        parsed.unit_name.as_deref(),
        Some("wprsc-abcdef123456.service")
    );
    assert_eq!(parsed.pid, Some(1234));

    let local_raw = r#"{
        "version": 1,
        "destination": "localhost",
        "destination_hash": "local123456",
        "supervisor": "detached",
        "socket_path": "/run/user/1000/wprs.sock",
        "control_socket_path": "/run/user/1000/wprsc-ctrl_local.sock",
        "transport": "local"
    }"#;
    let local = parse_session_record(local_raw).expect("valid local record must parse");
    assert_eq!(local.transport, "local");
    assert_eq!(local.supervisor, "detached");

    let direct_raw = r#"{
        "version": 1,
        "destination": "tcp://127.0.0.1:4444",
        "destination_hash": "direct123456",
        "supervisor": "detached",
        "socket_path": "tcp://127.0.0.1:4444",
        "control_socket_path": "/run/user/1000/wprsc-ctrl_direct.sock",
        "transport": "direct"
    }"#;
    let direct = parse_session_record(direct_raw).expect("valid direct record must parse");
    assert_eq!(direct.transport, "direct");
    assert!(
        plan_restart_wprsd_commands(Path::new("wprs"), &direct.destination, "direct").is_empty()
    );

    let quic_raw = r#"{
        "version": 1,
        "destination": "devbox.example",
        "destination_hash": "quic123456",
        "supervisor": "systemd",
        "socket_path": "quic://0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef@devbox.example:4443",
        "control_socket_path": "/run/user/1000/wprsc-ctrl_quic.sock",
        "transport": "quic"
    }"#;
    let quic = parse_session_record(quic_raw).expect("valid quic record must parse");
    assert_eq!(quic.transport, "quic");
    assert!(!plan_restart_wprsd_commands(Path::new("wprs"), &quic.destination, "quic").is_empty());

    for invalid in [
        // Wrong version.
        r#"{"version":2,"destination":"a","destination_hash":"h","supervisor":"systemd","socket_path":"/s","control_socket_path":"/c"}"#,
        // Unknown supervisor.
        r#"{"version":1,"destination":"a","destination_hash":"h","supervisor":"launchd","socket_path":"/s","control_socket_path":"/c"}"#,
        // Unknown transport.
        r#"{"version":1,"destination":"a","destination_hash":"h","supervisor":"systemd","socket_path":"/s","control_socket_path":"/c","transport":"tcp"}"#,
        // Empty destination.
        r#"{"version":1,"destination":"  ","destination_hash":"h","supervisor":"systemd","socket_path":"/s","control_socket_path":"/c"}"#,
        // Empty control socket path.
        r#"{"version":1,"destination":"a","destination_hash":"h","supervisor":"systemd","socket_path":"/s","control_socket_path":""}"#,
        // Corrupt JSON.
        "{not valid json",
    ] {
        assert!(
            parse_session_record(invalid).is_err(),
            "invalid session JSON must be rejected: {invalid}"
        );
    }
}

#[test]
fn resolve_sessions_dir_precedence() {
    assert_eq!(
        resolve_sessions_dir(
            Some(Path::new("/custom/sessions")),
            Some(OsStr::new("/run/user/1000")),
            Some(Path::new("/run/user/1000")),
            Some(OsStr::new("/var/tmp")),
            1000,
        ),
        PathBuf::from("/custom/sessions"),
    );
    assert_eq!(
        resolve_sessions_dir(
            None,
            Some(OsStr::new("/run/user/1000")),
            Some(Path::new("/run/user/2000")),
            Some(OsStr::new("/var/tmp")),
            1000,
        ),
        PathBuf::from("/run/user/1000/wprs/sessions"),
    );
    assert_eq!(
        resolve_sessions_dir(
            None,
            Some(OsStr::new("")),
            Some(Path::new("/run/user/2000")),
            Some(OsStr::new("/var/tmp")),
            2000,
        ),
        PathBuf::from("/run/user/2000/wprs/sessions"),
    );
    assert_eq!(
        resolve_sessions_dir(None, None, None, Some(OsStr::new("/var/tmp")), 1042),
        PathBuf::from("/var/tmp/wprs-1042/wprs/sessions"),
    );
    assert_eq!(
        resolve_sessions_dir(None, None, None, None, 1042),
        PathBuf::from("/tmp/wprs-1042/wprs/sessions"),
    );
    // Relative XDG_RUNTIME_DIR is ignored in favor of per-UID private runtime dir.
    assert_eq!(
        resolve_sessions_dir(None, Some(OsStr::new("relative/dir")), None, None, 1042),
        PathBuf::from("/tmp/wprs-1042/wprs/sessions"),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn discover_session_records_sorts_and_skips_corrupt_symlink_fifo_and_oversized_files() {
    use std::os::unix::fs::symlink;

    use nix::sys::stat::Mode;
    use nix::unistd::mkfifo;

    use crate::tray::sessions::MAX_SESSION_RECORD_BYTES;
    use crate::tray::sessions::MAX_SESSION_RECORD_FILES;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "wprs_tray_sessions_{}_{}",
        process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed),
    ));
    let _ = fs::remove_dir_all(&dir);

    // Missing directory returns empty list cleanly.
    assert!(discover_session_records(&dir).unwrap().is_empty());

    fs::create_dir_all(&dir).unwrap();
    let rec_b = sample_record("beta.example", "bbb222");
    let rec_a2 = sample_record("alpha.example", "aaa222");
    let rec_a1 = sample_record("alpha.example", "aaa111");
    fs::write(
        dir.join("01-beta.json"),
        serde_json::to_string(&rec_b).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("02-a2.json"),
        serde_json::to_string(&rec_a2).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("03-a1.json"),
        serde_json::to_string(&rec_a1).unwrap(),
    )
    .unwrap();
    fs::write(dir.join("04-corrupt.json"), "{broken").unwrap();
    fs::write(dir.join("05-ignored.txt"), "not json").unwrap();

    // Symlink to a valid JSON record must be rejected via O_NOFOLLOW.
    let external = dir.join("external_target.txt");
    let rec_sym = sample_record("symlink.example", "sym999");
    fs::write(&external, serde_json::to_string(&rec_sym).unwrap()).unwrap();
    symlink(&external, dir.join("06-symlink.json")).unwrap();

    // Named FIFO must not block (O_NONBLOCK + regular-file check).
    mkfifo(&dir.join("07-fifo.json"), Mode::S_IRUSR | Mode::S_IWUSR).unwrap();

    // Oversized JSON file (> MAX_SESSION_RECORD_BYTES) must be rejected.
    let oversized = format!(
        "{{\"version\":1,\"pad\":\"{}\"}}",
        "x".repeat(MAX_SESSION_RECORD_BYTES as usize + 64)
    );
    fs::write(dir.join("08-oversized.json"), oversized).unwrap();

    let records = discover_session_records(&dir).unwrap();
    assert_eq!(records, vec![rec_a1, rec_a2, rec_b]);

    // File count cap bounds the number of discovered records.
    let cap_dir = std::env::temp_dir().join(format!(
        "wprs_tray_sessions_cap_{}_{}",
        process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed),
    ));
    let _ = fs::remove_dir_all(&cap_dir);
    fs::create_dir_all(&cap_dir).unwrap();
    for i in 0..(MAX_SESSION_RECORD_FILES + 8) {
        let rec = sample_record(&format!("host-{i:03}.example"), &format!("hash{i:03}"));
        fs::write(
            cap_dir.join(format!("{i:03}.json")),
            serde_json::to_string(&rec).unwrap(),
        )
        .unwrap();
    }
    let capped = discover_session_records(&cap_dir).unwrap();
    assert_eq!(capped.len(), MAX_SESSION_RECORD_FILES);

    let _ = fs::remove_dir_all(&cap_dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn proc_stat_parsing_handles_parens_spaces_and_zombies() {
    assert!(parse_proc_stat_is_alive("1234 (wprsc) S 1 1234 1234 0 -1"));
    assert!(parse_proc_stat_is_alive(
        "5678 (my (weird) proc) R 1 5678 5678 0 -1"
    ));
    assert!(!parse_proc_stat_is_alive("9999 (wprsc) Z 1 9999 9999 0 -1"));
    assert!(!parse_proc_stat_is_alive(
        "9999 (my (zombie)) X 1 9999 9999 0 -1"
    ));
    assert!(!parse_proc_stat_is_alive("malformed without parens"));
    assert!(!parse_proc_stat_is_alive("1234 (wprsc)"));
}

#[test]
fn health_classification_and_aggregate_status_priority() {
    let mut info = sample_client_info();
    assert_eq!(
        classify_session_health(Some(&info), None),
        SessionHealth::Connected
    );

    info.session_locked = true;
    assert_eq!(
        classify_session_health(Some(&info), None),
        SessionHealth::Paused
    );

    info.session_locked = false;
    info.server_info.as_mut().unwrap().session_locked = true;
    assert_eq!(
        classify_session_health(Some(&info), None),
        SessionHealth::Paused
    );

    info.server_info.as_mut().unwrap().session_locked = false;
    info.connected = false;
    assert_eq!(
        classify_session_health(Some(&info), None),
        SessionHealth::Reconnecting
    );

    info.connected = true;
    info.transport_closed = true;
    assert_eq!(
        classify_session_health(Some(&info), None),
        SessionHealth::Reconnecting
    );

    info.transport_closed = false;
    info.server_info = None;
    info.server_info_error = Some("Timed out".to_string());
    assert_eq!(
        classify_session_health(Some(&info), None),
        SessionHealth::Error
    );

    // Unreachable control socket falls back to supervisor liveness.
    assert_eq!(
        classify_session_health(None, Some(true)),
        SessionHealth::Reconnecting
    );
    assert_eq!(
        classify_session_health(None, Some(false)),
        SessionHealth::Error
    );
    assert_eq!(classify_session_health(None, None), SessionHealth::Error);

    // Aggregate status precedence: Error > Reconnecting > Paused > Connected > Idle.
    assert_eq!(aggregate_tray_status(&[]), TrayStatus::Idle);
    let make = |health| SessionSnapshot {
        record: sample_record("host", "hash"),
        health,
        info: None,
        probe_error: None,
        supervisor_alive: None,
    };
    assert_eq!(
        aggregate_tray_status(&[make(SessionHealth::Connected)]),
        TrayStatus::Connected
    );
    assert_eq!(
        aggregate_tray_status(&[make(SessionHealth::Connected), make(SessionHealth::Paused)]),
        TrayStatus::Paused
    );
    assert_eq!(
        aggregate_tray_status(&[
            make(SessionHealth::Connected),
            make(SessionHealth::Paused),
            make(SessionHealth::Reconnecting),
        ]),
        TrayStatus::Reconnecting
    );
    assert_eq!(
        aggregate_tray_status(&[
            make(SessionHealth::Connected),
            make(SessionHealth::Reconnecting),
            make(SessionHealth::Error),
        ]),
        TrayStatus::Error
    );

    assert_eq!(TrayStatus::Idle.as_sni_status(), "Passive");
    assert_eq!(TrayStatus::Connected.as_sni_status(), "Active");
    assert_eq!(TrayStatus::Paused.as_sni_status(), "Active");
    assert_eq!(TrayStatus::Reconnecting.as_sni_status(), "Active");
    assert_eq!(TrayStatus::Error.as_sni_status(), "NeedsAttention");
}

#[test]
fn icon_rendering_produces_valid_big_endian_argb32_with_distinct_status_colors() {
    let statuses = [
        TrayStatus::Idle,
        TrayStatus::Connected,
        TrayStatus::Paused,
        TrayStatus::Reconnecting,
        TrayStatus::Error,
    ];

    // Check small (22x22) under Miri and full set [22x22, 48x48] normally.
    let mut badge_pixels = Vec::new();
    for status in statuses {
        let small = render_status_icon(status, ICON_SIZE_SMALL);
        assert_eq!(small.width, ICON_SIZE_SMALL as i32);
        assert_eq!(small.height, ICON_SIZE_SMALL as i32);
        assert_eq!(
            small.data.len(),
            (ICON_SIZE_SMALL * ICON_SIZE_SMALL * 4) as usize
        );

        // Top-left corner `(0, 0)` lies outside the rounded frame and badge -> transparent.
        assert_eq!(&small.data[0..4], &[0, 0, 0, 0]);

        // Badge center `(0.76 * size, 0.76 * size)` is fully inside the status badge.
        let bx = (0.76 * ICON_SIZE_SMALL as f32) as usize;
        let by = (0.76 * ICON_SIZE_SMALL as f32) as usize;
        let idx = (by * ICON_SIZE_SMALL as usize + bx) * 4;
        let (r, g, b) = status_badge_rgb(status);
        assert_eq!(
            &small.data[idx..idx + 4],
            &[0xFF, r, g, b],
            "status {status:?} badge pixel must match big-endian [A, R, G, B]"
        );
        badge_pixels.push((status, [0xFF, r, g, b]));
    }

    // All five status badge colors must be mutually distinct.
    for i in 0..badge_pixels.len() {
        for j in (i + 1)..badge_pixels.len() {
            assert_ne!(
                badge_pixels[i].1, badge_pixels[j].1,
                "statuses {:?} and {:?} must have distinct badge colors",
                badge_pixels[i].0, badge_pixels[j].0
            );
        }
    }

    if !cfg!(miri) {
        let pair = status_icon_pixmaps(TrayStatus::Connected);
        assert_eq!(pair[0].width, ICON_SIZE_SMALL as i32);
        assert_eq!(pair[0].height, ICON_SIZE_SMALL as i32);
        assert_eq!(pair[1].width, ICON_SIZE_LARGE as i32);
        assert_eq!(pair[1].height, ICON_SIZE_LARGE as i32);
        assert_eq!(
            pair[1].data.len(),
            (ICON_SIZE_LARGE * ICON_SIZE_LARGE * 4) as usize
        );
    }
}

#[test]
fn tooltip_mode_and_copy_info_formatting() {
    assert_eq!(format_bitrate(512), "512 bps");
    assert_eq!(format_bitrate(850_000), "850.0 Kbps");
    assert_eq!(format_bitrate(4_200_000), "4.2 Mbps");
    assert_eq!(format_cache_hit_rate(0, 0), None);
    assert_eq!(format_cache_hit_rate(885, 115).as_deref(), Some("88.5%"));
    assert_eq!(
        format_compression_mode(CompressionMode::Lossless),
        "Lossless"
    );
    assert_eq!(
        format_compression_mode(CompressionMode::Hybrid {
            quality: wprs_protocol::args::JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        }),
        "Hybrid Q85 4:2:0"
    );

    let idle_snap = TraySnapshot::from_sessions(Vec::new());
    let (idle_title, idle_desc) = format_tooltip(&idle_snap);
    assert_eq!(idle_title, "wprs — idle");
    assert!(idle_desc.contains("No active wprs sessions"));

    let info = sample_client_info();
    assert_eq!(toplevel_window_count(&info), 2);
    assert_eq!(active_mode_for_info(&info), ActiveMode::Adaptive);
    assert_eq!(format_session_mode_summary(&info), "Adaptive T0 Q91 4:4:4");

    let session = SessionSnapshot {
        record: sample_record("devbox.example", "hash1"),
        health: SessionHealth::Connected,
        info: Some(info),
        probe_error: None,
        supervisor_alive: None,
    };
    let snap = TraySnapshot::from_sessions(vec![session.clone()]);
    let (title, desc) = format_tooltip(&snap);
    assert_eq!(title, "wprs — 1 session (connected)");
    assert!(desc.contains("devbox.example"));
    assert!(desc.contains("connected"));
    assert!(desc.contains("2 win"));
    assert!(desc.contains("Adaptive T0 Q91 4:4:4"));
    assert!(desc.contains("RTT 12.4 ms"));
    assert!(desc.contains("4.2 Mbps"));
    assert!(desc.contains("cache 88.5%"));

    let copied = format_copy_info(&session);
    assert!(copied.contains("wprs session: devbox.example"));
    assert!(copied.contains("windows=2"));
    assert!(copied.contains("Adaptive T0 Q91 4:4:4"));
    assert!(copied.contains("rtt=12.4 ms"));
    assert!(copied.contains("bw=4.2 Mbps"));
    assert!(copied.contains("hit_rate=88.5%"));
}

#[test]
fn menu_tree_structure_toggles_and_restart_confirmation_guard() {
    // 1. Idle menu has header, placeholder, Refresh Now, and Quit Tray.
    let idle = MenuModel::build(&TraySnapshot::from_sessions(Vec::new()));
    assert_eq!(idle.root.id, ROOT_MENU_ID);
    assert!(!idle.find_node(HEADER_MENU_ID).unwrap().enabled);
    assert_eq!(
        idle.find_node(IDLE_PLACEHOLDER_ID).unwrap().label,
        "No active sessions"
    );
    assert_eq!(
        idle.action_for(REFRESH_NOW_ID),
        Some(&MenuAction::RefreshNow)
    );
    assert_eq!(idle.action_for(QUIT_TRAY_ID), Some(&MenuAction::QuitTray));

    // 2. Active session submenu: verify radio state, checkmarks, explicit
    //    separator between Detach and Restart wprsd..., and confirmation guard.
    let mut info = sample_client_info();
    info.debug_overlay = true;
    info.log_levels = Some(LogLevels {
        stderr: "debug".to_string(),
        file: Some("trace".to_string()),
    });
    assert!(is_debug_logging_active(&info));
    assert_eq!(debug_log_target(&info), LogTarget::All);

    let session = SessionSnapshot {
        record: sample_record("workstation.example", "deadbeef1234"),
        health: SessionHealth::Connected,
        info: Some(info),
        probe_error: None,
        supervisor_alive: None,
    };
    let model = MenuModel::build(&TraySnapshot::from_sessions(vec![session]));

    let host_submenu = model
        .root
        .children
        .iter()
        .find(|node| node.label.contains("workstation.example"))
        .expect("host submenu must exist");
    assert!(model.action_for(host_submenu.id).is_none());
    assert!(host_submenu.label.contains("2 win"));
    assert!(host_submenu.label.contains("Adaptive T0 Q91 4:4:4"));

    // Verify mode radio states.
    let lossless = host_submenu
        .children
        .iter()
        .find(|n| n.label == "Lossless")
        .unwrap();
    let hybrid_fixed = host_submenu
        .children
        .iter()
        .find(|n| n.label == "Hybrid (fixed)")
        .unwrap();
    let adaptive = host_submenu
        .children
        .iter()
        .find(|n| n.label == "Adaptive")
        .unwrap();
    let av1 = host_submenu
        .children
        .iter()
        .find(|n| n.label == "AV1")
        .unwrap();
    assert_eq!(lossless.toggle, Some(MenuToggle::Radio(false)));
    assert_eq!(hybrid_fixed.toggle, Some(MenuToggle::Radio(false)));
    assert_eq!(adaptive.toggle, Some(MenuToggle::Radio(true)));
    assert_eq!(av1.toggle, Some(MenuToggle::Radio(false)));
    assert_eq!(
        model.action_for(av1.id),
        Some(&MenuAction::SetCompressionMode {
            session_key: "deadbeef1234".to_string(),
            control_socket_path: PathBuf::from("/run/user/1000/wprsc-ctrl_deadbeef1234.sock"),
            mode: CompressionMode::Video,
            adaptive_hybrid: None,
        })
    );

    let mut av1_info = sample_client_info();
    av1_info.compression_mode = CompressionMode::Video;
    if let Some(server) = av1_info.server_info.as_mut() {
        server.compression_mode = CompressionMode::Video;
        server.effective_compression_mode = CompressionMode::Video;
        server.adaptive_tier = None;
    }
    assert_eq!(active_mode_for_info(&av1_info), ActiveMode::Video);
    assert_eq!(format_session_mode_summary(&av1_info), "AV1");
    assert_eq!(format_compression_mode(CompressionMode::Video), "AV1");
    assert_eq!(
        model.action_for(lossless.id),
        Some(&MenuAction::SetCompressionMode {
            session_key: "deadbeef1234".to_string(),
            control_socket_path: PathBuf::from("/run/user/1000/wprsc-ctrl_deadbeef1234.sock"),
            mode: CompressionMode::Lossless,
            adaptive_hybrid: None,
        })
    );
    assert_eq!(
        model.action_for(hybrid_fixed.id),
        Some(&MenuAction::SetCompressionMode {
            session_key: "deadbeef1234".to_string(),
            control_socket_path: PathBuf::from("/run/user/1000/wprsc-ctrl_deadbeef1234.sock"),
            mode: CompressionMode::hybrid_default(),
            adaptive_hybrid: Some(false),
        })
    );
    assert_eq!(
        model.action_for(adaptive.id),
        Some(&MenuAction::SetCompressionMode {
            session_key: "deadbeef1234".to_string(),
            control_socket_path: PathBuf::from("/run/user/1000/wprsc-ctrl_deadbeef1234.sock"),
            mode: CompressionMode::hybrid_default(),
            adaptive_hybrid: Some(true),
        })
    );

    // Verify checkmark toggles.
    let overlay = host_submenu
        .children
        .iter()
        .find(|n| n.label == "Debug Overlay")
        .unwrap();
    let debug_log = host_submenu
        .children
        .iter()
        .find(|n| n.label == "DEBUG Logging")
        .unwrap();
    assert_eq!(overlay.toggle, Some(MenuToggle::Checkmark(true)));
    assert_eq!(debug_log.toggle, Some(MenuToggle::Checkmark(true)));
    assert_eq!(
        model.action_for(overlay.id),
        Some(&MenuAction::SetDebugOverlay {
            session_key: "deadbeef1234".to_string(),
            control_socket_path: PathBuf::from("/run/user/1000/wprsc-ctrl_deadbeef1234.sock"),
            action: DebugOverlayAction::Off,
        })
    );
    assert_eq!(
        model.action_for(debug_log.id),
        Some(&MenuAction::SetDebugLogging {
            session_key: "deadbeef1234".to_string(),
            control_socket_path: PathBuf::from("/run/user/1000/wprsc-ctrl_deadbeef1234.sock"),
            enable: false,
            current_stderr_filter: Some("debug".to_string()),
            target: LogTarget::All,
            scope: LogScope::Both,
        })
    );

    // SAFETY INVARIANT: `Detach` and `Restart wprsd...` MUST be separated by a
    // `"separator"` item and NEVER directly adjacent.
    let detach_idx = host_submenu
        .children
        .iter()
        .position(|n| n.label == "Detach")
        .expect("Detach item must exist");
    let restart_idx = host_submenu
        .children
        .iter()
        .position(|n| n.label == "Restart wprsd...")
        .expect("Restart wprsd... submenu must exist");
    assert_eq!(
        restart_idx,
        detach_idx + 2,
        "Restart wprsd... must be separated from Detach by an explicit separator"
    );
    assert_eq!(
        host_submenu.children[detach_idx + 1].kind,
        MenuItemKind::Separator
    );

    // SAFETY INVARIANT: clicking the parent `Restart wprsd...` submenu is a
    // no-op; ONLY clicking "Confirm Restart wprsd" behind the warning row +
    // separator triggers `MenuAction::RestartWprsd`.
    let restart_submenu = &host_submenu.children[restart_idx];
    assert_eq!(model.action_for(restart_submenu.id), None);
    assert_eq!(restart_submenu.children.len(), 3);
    assert!(!restart_submenu.children[0].enabled);
    assert_eq!(
        restart_submenu.children[0].label,
        "Closes all remote apps on workstation.example"
    );
    assert_eq!(model.action_for(restart_submenu.children[0].id), None);
    assert_eq!(restart_submenu.children[1].kind, MenuItemKind::Separator);
    assert_eq!(model.action_for(restart_submenu.children[1].id), None);
    assert!(restart_submenu.children[2].enabled);
    assert_eq!(restart_submenu.children[2].label, "Confirm Restart wprsd");
    assert_eq!(
        model.action_for(restart_submenu.children[2].id),
        Some(&MenuAction::RestartWprsd {
            destination: "workstation.example".to_string(),
            transport: "ssh".to_string(),
        })
    );
}

#[test]
fn unreachable_session_disables_control_items_but_keeps_copy_detach_restart() {
    let session = SessionSnapshot {
        record: sample_record("offline.example", "offline123"),
        health: SessionHealth::Error,
        info: None,
        probe_error: Some("Connection refused".to_string()),
        supervisor_alive: Some(false),
    };
    let model = MenuModel::build(&TraySnapshot::from_sessions(vec![session]));
    let host_submenu = model
        .root
        .children
        .iter()
        .find(|n| n.label.contains("offline.example"))
        .unwrap();
    for disabled_label in [
        "Lossless",
        "Hybrid (fixed)",
        "Adaptive",
        "Debug Overlay",
        "DEBUG Logging",
    ] {
        let item = host_submenu
            .children
            .iter()
            .find(|n| n.label == disabled_label)
            .unwrap();
        assert!(
            !item.enabled,
            "{disabled_label} must be disabled when unreachable"
        );
        assert_eq!(model.action_for(item.id), None);
    }
    for enabled_label in ["Copy wprs info", "Detach"] {
        let item = host_submenu
            .children
            .iter()
            .find(|n| n.label == enabled_label)
            .unwrap();
        assert!(item.enabled, "{enabled_label} must remain enabled");
        assert!(model.action_for(item.id).is_some());
    }
}

#[test]
fn debug_log_filter_memory_remembers_and_restores_previous_filter() {
    assert!(is_debug_filter("debug"));
    assert!(is_debug_filter("DEBUG,wprsc::server=warn"));
    assert!(is_debug_filter("trace"));
    assert!(!is_debug_filter("info"));
    assert!(!is_debug_filter("warn,wprsc::server=debug"));

    let mut memory = DebugLogFilterMemory::default();
    // Custom non-debug filter is remembered when toggling DEBUG on, then restored on off.
    assert_eq!(
        memory.resolve_toggle_filter("sess-1", true, Some("warn,wprsc::server=info")),
        "debug"
    );
    assert_eq!(
        memory.resolve_toggle_filter("sess-1", false, Some("debug")),
        "warn,wprsc::server=info"
    );

    // Session already started at `debug` falls back cleanly to `"info"` when toggled off.
    assert_eq!(
        memory.resolve_toggle_filter("sess-2", false, Some("debug")),
        "info"
    );

    // Passive snapshot observation updates remembered non-debug filter too.
    let mut info = sample_client_info();
    info.log_levels = Some(LogLevels {
        stderr: "error".to_string(),
        file: None,
    });
    let snap = TraySnapshot::from_sessions(vec![SessionSnapshot {
        record: sample_record("host-a", "sess-3"),
        health: SessionHealth::Connected,
        info: Some(info),
        probe_error: None,
        supervisor_alive: None,
    }]);
    memory.observe_snapshot(&snap);
    assert_eq!(
        memory.resolve_toggle_filter("sess-3", false, Some("debug")),
        "error"
    );
}

#[test]
fn command_planners_build_argv_without_shell_and_safe_fallbacks() {
    assert_eq!(
        plan_detach_commands(
            Path::new("/usr/bin/wprs"),
            "devbox",
            "systemd",
            Some("wprsc-abc.service"),
        ),
        vec![
            CommandSpec {
                program: OsString::from("/usr/bin/wprs"),
                args: vec![OsString::from("detach"), OsString::from("devbox")],
            },
            CommandSpec {
                program: OsString::from("systemctl"),
                args: vec![
                    OsString::from("--user"),
                    OsString::from("stop"),
                    OsString::from("wprsc-abc.service"),
                ],
            },
        ]
    );
    assert_eq!(
        plan_detach_commands(Path::new("wprs"), "devbox", "detached", None),
        vec![CommandSpec {
            program: OsString::from("wprs"),
            args: vec![OsString::from("detach"), OsString::from("devbox")],
        }]
    );
    assert_eq!(
        plan_restart_wprsd_commands(Path::new("wprs"), "localhost", "local"),
        vec![
            CommandSpec {
                program: OsString::from("wprs"),
                args: vec![OsString::from("restart-wprsd"), OsString::from("localhost")],
            },
            CommandSpec {
                program: OsString::from("systemctl"),
                args: vec![
                    OsString::from("--user"),
                    OsString::from("restart"),
                    OsString::from("wprsd.service"),
                ],
            },
        ]
    );
    assert_eq!(
        plan_restart_wprsd_commands(Path::new("wprs"), "remote-box", "ssh"),
        vec![CommandSpec {
            program: OsString::from("wprs"),
            args: vec![
                OsString::from("restart-wprsd"),
                OsString::from("remote-box")
            ],
        }]
    );
    // Reject leading-dash arguments to prevent flag injection.
    assert!(
        plan_detach_commands(Path::new("wprs"), "-bad", "systemd", Some("-bad.service")).is_empty()
    );
    assert!(plan_restart_wprsd_commands(Path::new("wprs"), "--evil", "ssh").is_empty());

    let clip = plan_clipboard_commands();
    assert_eq!(clip[0].0, "wl-copy");
    assert_eq!(clip[1].0, "xclip");
    assert_eq!(clip[2].0, "xsel");
}

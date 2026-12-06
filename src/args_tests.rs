// Copyright 2024 Google LLC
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

use super::*;

#[test]
fn test_compression_cli_and_ron_parsing() {
    // CompressionKind Display / FromStr / RON
    assert_eq!(CompressionKind::default(), CompressionKind::Lossless);
    for (s, expected) in [
        ("lossless", CompressionKind::Lossless),
        ("hybrid", CompressionKind::Hybrid),
    ] {
        assert_eq!(CompressionKind::from_str(s).unwrap(), expected);
        assert_eq!(expected.to_string(), s);
    }
    for bad in ["", "Lossless", "jpeg", "lossy"] {
        assert!(CompressionKind::from_str(bad).is_err());
    }

    // JpegQuality bounds (`1..=100`), CLI parser, and RON roundtrip / rejection
    assert_eq!(JpegQuality::default().get(), DEFAULT_JPEG_QUALITY);
    assert_eq!(JpegQuality::from_str("1").unwrap().get(), 1);
    assert_eq!(JpegQuality::from_str("90").unwrap().get(), 90);
    assert_eq!(JpegQuality::from_str("100").unwrap().get(), 100);
    assert_eq!(JpegQuality::new(85).unwrap().to_string(), "85");
    for bad in ["0", "101", "255", "-1", "abc"] {
        assert!(JpegQuality::from_str(bad).is_err());
    }
    let ron_q = ron::to_string(&JpegQuality::new(85).unwrap()).unwrap();
    assert_eq!(ron_q, "85");
    assert_eq!(
        ron::from_str::<JpegQuality>(&ron_q).unwrap(),
        JpegQuality::new(85).unwrap()
    );
    assert!(ron::from_str::<JpegQuality>("0").is_err());
    assert!(ron::from_str::<JpegQuality>("101").is_err());

    // bpaf parsers accept valid flags and reject out-of-range / invalid values
    let empty: &[&str] = &[];
    let mode_opts = compression_mode().to_options();
    assert_eq!(mode_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        mode_opts
            .run_inner(&["--compression-mode", "hybrid"][..])
            .unwrap(),
        Some(CompressionKind::Hybrid)
    );
    assert!(
        mode_opts
            .run_inner(&["--compression-mode", "turbo"][..])
            .is_err()
    );

    let qual_opts = jpeg_quality().to_options();
    assert_eq!(qual_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        qual_opts.run_inner(&["--jpeg-quality", "85"][..]).unwrap(),
        Some(JpegQuality::new(85).unwrap())
    );
    assert!(qual_opts.run_inner(&["--jpeg-quality", "0"][..]).is_err());
    assert!(qual_opts.run_inner(&["--jpeg-quality", "101"][..]).is_err());

    let sub_opts = jpeg_subsamp().to_options();
    assert_eq!(sub_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        sub_opts.run_inner(&["--jpeg-subsamp", "420"][..]).unwrap(),
        Some(JpegSubsamp::Sub420)
    );
    assert!(sub_opts.run_inner(&["--jpeg-subsamp", "411"][..]).is_err());
}

#[test]
fn test_xwayland_backend_cli_and_ron_parsing() {
    assert_eq!(
        XwaylandBackend::default(),
        XwaylandBackend::XwaylandXdgShell
    );
    for (s, expected, enabled, binary) in [
        ("disabled", XwaylandBackend::Disabled, false, None),
        (
            "xwayland-xdg-shell",
            XwaylandBackend::XwaylandXdgShell,
            true,
            Some("xwayland-xdg-shell"),
        ),
        (
            "xwayland-satellite",
            XwaylandBackend::XwaylandSatellite,
            true,
            Some("xwayland-satellite"),
        ),
    ] {
        assert_eq!(XwaylandBackend::from_str(s).unwrap(), expected);
        assert_eq!(expected.to_string(), s);
        assert_eq!(expected.is_enabled(), enabled);
        assert_eq!(expected.default_binary(), binary);

        let serialized = ron::to_string(&expected).unwrap();
        assert_eq!(
            ron::from_str::<XwaylandBackend>(&serialized).unwrap(),
            expected
        );
    }
    for bad in ["", "none", "true", "false", "XwaylandSatellite", "xwayland"] {
        assert!(XwaylandBackend::from_str(bad).is_err());
    }

    let empty: &[&str] = &[];
    let xw_opts = xwayland().to_options();
    assert_eq!(xw_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        xw_opts.run_inner(&["--xwayland", "disabled"][..]).unwrap(),
        Some(XwaylandBackend::Disabled)
    );
    assert_eq!(
        xw_opts
            .run_inner(&["--xwayland", "xwayland-xdg-shell"][..])
            .unwrap(),
        Some(XwaylandBackend::XwaylandXdgShell)
    );
    assert_eq!(
        xw_opts
            .run_inner(&["--xwayland", "xwayland-satellite"][..])
            .unwrap(),
        Some(XwaylandBackend::XwaylandSatellite)
    );
    assert!(xw_opts.run_inner(&["--xwayland", "none"][..]).is_err());
}

#[test]
fn test_tile_cache_cli_and_ron_parsing() {
    assert_eq!(TileCacheL1MiB::default().get(), DEFAULT_TILE_CACHE_L1_MIB);
    assert_eq!(
        TileCacheL1MiB::default().bytes(),
        DEFAULT_TILE_CACHE_L1_MIB as usize * 1024 * 1024
    );
    assert_eq!(TileCacheL2MiB::default().get(), DEFAULT_TILE_CACHE_L2_MIB);
    assert_eq!(
        TileCacheL2MiB::default().bytes(),
        DEFAULT_TILE_CACHE_L2_MIB as usize * 1024 * 1024
    );

    assert_eq!(TileCacheL1MiB::from_str("0").unwrap().bytes(), 0);
    assert_eq!(
        TileCacheL1MiB::from_str("4096").unwrap().to_string(),
        "4096"
    );
    assert!(TileCacheL1MiB::from_str("4097").is_err());
    assert!(TileCacheL1MiB::from_str("-1").is_err());

    assert_eq!(TileCacheL2MiB::from_str("0").unwrap().bytes(), 0);
    assert_eq!(
        TileCacheL2MiB::from_str("1024").unwrap().to_string(),
        "1024"
    );
    assert!(TileCacheL2MiB::from_str("1025").is_err());
    assert!(TileCacheL2MiB::from_str("abc").is_err());

    let ron_l1 = ron::to_string(&TileCacheL1MiB::new(128).unwrap()).unwrap();
    assert_eq!(ron_l1, "128");
    assert_eq!(
        ron::from_str::<TileCacheL1MiB>(&ron_l1).unwrap(),
        TileCacheL1MiB::new(128).unwrap()
    );
    assert!(ron::from_str::<TileCacheL1MiB>("4097").is_err());
    assert!(ron::from_str::<TileCacheL2MiB>("1025").is_err());

    let empty: &[&str] = &[];
    let l1_opts = tile_cache_l1_mib().to_options();
    assert_eq!(l1_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        l1_opts
            .run_inner(&["--tile-cache-l1-mib", "0"][..])
            .unwrap(),
        Some(TileCacheL1MiB::new(0).unwrap())
    );
    assert!(
        l1_opts
            .run_inner(&["--tile-cache-l1-mib", "4097"][..])
            .is_err()
    );

    let l2_opts = tile_cache_l2_mib().to_options();
    assert_eq!(l2_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        l2_opts
            .run_inner(&["--tile-cache-l2-mib", "512"][..])
            .unwrap(),
        Some(TileCacheL2MiB::new(512).unwrap())
    );
    assert!(
        l2_opts
            .run_inner(&["--tile-cache-l2-mib", "1025"][..])
            .is_err()
    );
}

#[test]
fn test_framerate_setting_cli_and_ron_parsing() {
    assert_eq!(
        FramerateSetting::default(),
        FramerateSetting::fixed(DEFAULT_FRAMERATE_HZ).unwrap()
    );
    assert_eq!(FramerateSetting::fixed(60).unwrap().to_string(), "60");
    assert_eq!(FramerateSetting::Auto.to_string(), "auto");

    assert_eq!(
        FramerateSetting::from_str("60").unwrap(),
        FramerateSetting::fixed(60).unwrap()
    );
    assert_eq!(
        FramerateSetting::from_str("144").unwrap(),
        FramerateSetting::fixed(144).unwrap()
    );
    assert_eq!(
        FramerateSetting::from_str("auto").unwrap(),
        FramerateSetting::Auto
    );
    assert_eq!(
        FramerateSetting::from_str("Auto").unwrap(),
        FramerateSetting::Auto
    );
    for bad in ["", "0", "-1", "abc", "60hz"] {
        assert!(
            FramerateSetting::from_str(bad).is_err(),
            "expected err for {bad:?}"
        );
    }

    // Resolution against output millihertz refresh rates.
    assert_eq!(
        FramerateSetting::fixed(75)
            .unwrap()
            .resolve_base_hz(Some(144_000)),
        75
    );
    assert_eq!(FramerateSetting::Auto.resolve_base_hz(None), 60);
    assert_eq!(FramerateSetting::Auto.resolve_base_hz(Some(0)), 60);
    assert_eq!(FramerateSetting::Auto.resolve_base_hz(Some(-1000)), 60);
    assert_eq!(FramerateSetting::Auto.resolve_base_hz(Some(59_940)), 60);
    assert_eq!(FramerateSetting::Auto.resolve_base_hz(Some(144_000)), 144);
    assert_eq!(
        FramerateSetting::Auto.resolve_base_hz(Some(15_000)),
        AUTO_FRAMERATE_MIN_HZ
    );
    assert_eq!(
        FramerateSetting::Auto.resolve_base_hz(Some(360_000)),
        AUTO_FRAMERATE_MAX_HZ
    );

    // Direct RON serialization and roundtrip.
    let fixed_ron = ron::to_string(&FramerateSetting::fixed(60).unwrap()).unwrap();
    assert_eq!(fixed_ron, "60");
    assert_eq!(
        ron::from_str::<FramerateSetting>(&fixed_ron).unwrap(),
        FramerateSetting::fixed(60).unwrap()
    );
    let auto_ron = ron::to_string(&FramerateSetting::Auto).unwrap();
    assert_eq!(auto_ron, "Auto");
    assert_eq!(
        ron::from_str::<FramerateSetting>(&auto_ron).unwrap(),
        FramerateSetting::Auto
    );
    assert_eq!(
        ron::from_str::<FramerateSetting>("\"auto\"").unwrap(),
        FramerateSetting::Auto
    );
    assert!(ron::from_str::<FramerateSetting>("0").is_err());
    assert!(ron::from_str::<FramerateSetting>("-10").is_err());
    assert!(ron::from_str::<FramerateSetting>("Bogus").is_err());

    // Optional struct field under `Extensions::IMPLICIT_SOME` (matches `OptionalWprsdConfig`).
    #[derive(Debug, Eq, PartialEq, Deserialize)]
    struct Wrapper {
        framerate: Option<FramerateSetting>,
    }
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    assert_eq!(
        opts.from_str::<Wrapper>("(framerate: 60)")
            .unwrap()
            .framerate,
        Some(FramerateSetting::fixed(60).unwrap())
    );
    assert_eq!(
        opts.from_str::<Wrapper>("(framerate: Auto)")
            .unwrap()
            .framerate,
        Some(FramerateSetting::Auto)
    );
    assert_eq!(
        opts.from_str::<Wrapper>("(framerate: Some(120))")
            .unwrap()
            .framerate,
        Some(FramerateSetting::fixed(120).unwrap())
    );
    assert_eq!(
        opts.from_str::<Wrapper>("(framerate: Some(Auto))")
            .unwrap()
            .framerate,
        Some(FramerateSetting::Auto)
    );
    assert_eq!(
        opts.from_str::<Wrapper>("(framerate: None)")
            .unwrap()
            .framerate,
        None
    );
    assert!(opts.from_str::<Wrapper>("(framerate: 0)").is_err());
    assert!(opts.from_str::<Wrapper>("(framerate: Bogus)").is_err());

    // CLI parser via bpaf.
    let empty: &[&str] = &[];
    let fps_opts = framerate().to_options();
    assert_eq!(fps_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        fps_opts.run_inner(&["--framerate", "60"][..]).unwrap(),
        Some(FramerateSetting::fixed(60).unwrap())
    );
    assert_eq!(
        fps_opts.run_inner(&["--framerate", "auto"][..]).unwrap(),
        Some(FramerateSetting::Auto)
    );
    assert!(fps_opts.run_inner(&["--framerate", "0"][..]).is_err());
    assert!(fps_opts.run_inner(&["--framerate", "fast"][..]).is_err());
}

#[test]
fn test_adaptive_hybrid_config_ron_and_validation() {
    let default_cfg = AdaptiveHybridConfig::default();
    default_cfg.validate().unwrap();
    assert!(default_cfg.enabled);
    assert_eq!(default_cfg.tiers.len(), 2);
    assert_eq!(default_cfg.tiers[0].quality.get(), 85);
    assert_eq!(default_cfg.tiers[0].subsamp, JpegSubsamp::Sub420);
    assert_eq!(default_cfg.tiers[1].quality.get(), 70);
    assert_eq!(default_cfg.tiers[1].subsamp, JpegSubsamp::Sub420);
    assert_eq!(default_cfg.optimize_coding_max_bps(8), 150_000_000);
    assert_eq!(default_cfg.optimize_coding_max_bps(4), 40_000_000);
    assert_eq!(
        default_cfg.idle_refresh_delay(),
        Some(Duration::from_millis(350))
    );

    // Pretty RON roundtrip.
    let pretty =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    let parsed: AdaptiveHybridConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(&pretty)
        .unwrap();
    assert_eq!(parsed, default_cfg);

    // Partial RON override inherits remaining defaults.
    let partial: AdaptiveHybridConfig =
        ron::from_str("(enabled: false, idle_refresh_delay_ms: 0)").unwrap();
    assert!(!partial.enabled);
    assert_eq!(partial.idle_refresh_delay(), None);
    assert_eq!(partial.step_down_bps, default_cfg.step_down_bps);

    // Invalid configs fail loudly on RON parse and `validate()`.
    for bad in [
        "(step_down_bps: 0)",
        "(step_down_bps: 60000000, ramp_up_bps: 60000000)",
        "(step_down_bps: 70000000, ramp_up_bps: 60000000)",
        "(step_down_queue_delay_ms: 0)",
        "(step_down_queue_delay_ms: 20, ramp_up_queue_delay_ms: 20)",
        "(step_down_confirm_samples: 0)",
        "(step_down_cooldown_ms: 0)",
        "(ramp_up_confirm_samples: 0)",
        "(ramp_up_hold_ms: 0)",
        "(optimize_coding_max_bps_high_workers: 20000000, optimize_coding_max_bps_low_workers: 40000000)",
        "(min_adaptive_framerate: 0)",
        "(min_adaptive_framerate: 241)",
        "(tiers: [(quality: 70, subsamp: Sub420), (quality: 85, subsamp: Sub420)])",
        "(tiers: [(quality: 85, subsamp: Sub420), (quality: 85, subsamp: Sub420)])",
        "(tiers: [(quality: 85, subsamp: Sub420), (quality: 70, subsamp: Sub444)])",
        "(tiers: [(quality: 0, subsamp: Sub420)])",
    ] {
        assert!(
            ron::from_str::<AdaptiveHybridConfig>(bad).is_err(),
            "expected invalid RON to fail: {bad}"
        );
    }
}

#[test]
fn test_video_mode_config_ron_cli_and_validation() {
    let default_cfg = VideoModeConfig::default();
    default_cfg.validate().unwrap();
    assert!(default_cfg.enabled);
    assert_eq!(default_cfg.preset, DEFAULT_SVT_AV1_RTC_PRESET);
    assert_eq!(
        default_cfg.exit_idle_duration(),
        Duration::from_millis(u64::from(default_cfg.exit_idle_ms))
    );

    let pretty =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    let parsed: VideoModeConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(&pretty)
        .unwrap();
    assert_eq!(parsed, default_cfg);

    let partial: VideoModeConfig =
        ron::from_str("(enabled: false, preset: 12, max_bandwidth_bps: 0)").unwrap();
    assert!(!partial.enabled);
    assert_eq!(partial.preset, 12);
    assert_eq!(partial.max_bandwidth_bps, 0);
    assert_eq!(partial.enter_frames, default_cfg.enter_frames);

    for bad in [
        "(min_area_px: 100)",
        "(min_dirty_pct: 0)",
        "(min_dirty_pct: 101)",
        "(min_photo_pct: 0)",
        "(min_photo_pct: 101)",
        "(min_fps: 0)",
        "(min_fps: 241)",
        "(enter_frames: 0)",
        "(enter_frames: 301)",
        "(exit_idle_ms: 49)",
        "(exit_idle_ms: 60001)",
        "(min_queue_delay_ms: 0)",
        "(max_encode_budget_ms: 0)",
        "(max_encoder_threads: 0)",
        "(max_encoder_threads: 65)",
        "(preset: 8)",
        "(preset: 14)",
        "(min_bitrate_kbps: 99)",
        "(min_bitrate_kbps: 8000, max_bitrate_kbps: 4000)",
        "(max_bitrate_kbps: 100001)",
    ] {
        assert!(
            ron::from_str::<VideoModeConfig>(bad).is_err(),
            "expected invalid video_mode RON to fail: {bad}"
        );
    }

    let empty: &[&str] = &[];
    let cli_opts = video_mode().to_options();
    assert_eq!(cli_opts.run_inner(empty).unwrap(), None);
    let cli_off = cli_opts
        .run_inner(&["--video-mode", "false"][..])
        .unwrap()
        .unwrap();
    assert!(!cli_off.enabled);
    let cli_on = cli_opts
        .run_inner(&["--video-mode", "true"][..])
        .unwrap()
        .unwrap();
    assert!(cli_on.enabled);
}

#[test]
fn test_force_and_allow_force_disconnect_cli_parsing() {
    let empty: &[&str] = &[];

    let force_opts = force().to_options();
    assert_eq!(force_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        force_opts.run_inner(&["--no-force"][..]).unwrap(),
        Some(false)
    );
    assert_eq!(force_opts.run_inner(&["--force"][..]).unwrap(), Some(true));
    assert!(
        force_opts
            .run_inner(&["--force", "--no-force"][..])
            .is_err()
    );

    let server_opts = allow_force_disconnect().to_options();
    assert_eq!(server_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        server_opts
            .run_inner(&["--no-force-disconnect"][..])
            .unwrap(),
        Some(false)
    );
    assert_eq!(
        server_opts.run_inner(&["--force-disconnect"][..]).unwrap(),
        Some(true)
    );
    assert!(
        server_opts
            .run_inner(&["--force-disconnect", "--no-force-disconnect"][..])
            .is_err()
    );

    let reconnect_opts = auto_reconnect().to_options();
    assert_eq!(reconnect_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        reconnect_opts
            .run_inner(&["--no-auto-reconnect"][..])
            .unwrap(),
        Some(false)
    );
    assert_eq!(
        reconnect_opts.run_inner(&["--auto-reconnect"][..]).unwrap(),
        Some(true)
    );
    assert!(
        reconnect_opts
            .run_inner(&["--auto-reconnect", "--no-auto-reconnect"][..])
            .is_err()
    );
}

#[test]
fn test_wayland_fd_cli_parsing() {
    let empty: &[&str] = &[];
    let fd_opts = wayland_fd().to_options();
    assert_eq!(fd_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        fd_opts.run_inner(&["--wayland-fd", "3"][..]).unwrap(),
        Some(Some(3))
    );
    assert_eq!(
        fd_opts.run_inner(&["--wayland-fd", "42"][..]).unwrap(),
        Some(Some(42))
    );
    for bad in ["-1", "0", "1", "2", "abc", ""] {
        assert!(
            fd_opts.run_inner(&["--wayland-fd", bad][..]).is_err(),
            "expected error for --wayland-fd {bad:?}"
        );
    }
}

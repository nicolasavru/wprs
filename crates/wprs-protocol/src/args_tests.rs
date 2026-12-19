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

use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::AtomicU64;

use super::*;

crate::define_bin_config! {
    bin_name = "test-bin",
    config = struct TestBinConfig,
    optional = struct OptionalTestBinConfig,
    common_vis = ,
    fields = {
        framerate: FramerateSetting = FramerateSetting::default() => crate::args::framerate(),
        title_prefix: String = String::new() => crate::args::title_prefix(),
    }
}

#[test]
fn test_log_level_cli_flags_are_distinct() {
    let opts = OptionalTestBinConfig::args_parser().to_options();
    let parsed = opts
        .run_inner(
            &[
                "--stderr-log-level",
                "warn",
                "--file-log-level",
                "debug",
                "--log-file",
                "/tmp/wprs-test.log",
                "--log-priv-data",
                "true",
            ][..],
        )
        .unwrap();
    assert_eq!(
        parsed.stderr_log_level,
        Some(SerializableLevel(Level::WARN))
    );
    assert_eq!(parsed.file_log_level, Some(SerializableLevel(Level::DEBUG)));
    assert_eq!(
        parsed.log_file,
        Some(Some(PathBuf::from("/tmp/wprs-test.log")))
    );
    assert_eq!(parsed.log_priv_data, Some(true));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ron_config_loading_errors_and_precedence() {
    static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);
    let tmp_dir = env::temp_dir().join(format!(
        "wprs_args_test_{}_{}",
        process::id(),
        NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Missing config file returns defaults (`Ok(None)` from `read_from_file`).
    let missing_path = tmp_dir.join("missing.ron");
    let missing_cli = OptionalTestBinConfig {
        config_file: Some(missing_path.clone()),
        ..Default::default()
    };
    assert_eq!(missing_cli.read_from_file().unwrap(), None);
    let resolved_missing = resolve_config::<TestBinConfig, _>(missing_cli).unwrap();
    assert_eq!(resolved_missing.config_file, missing_path);
    assert_eq!(
        resolved_missing.framerate,
        FramerateSetting::fixed(60).unwrap()
    );
    assert_eq!(resolved_missing.title_prefix, "");

    // 2. Non-NotFound I/O errors return `Err` with the file path instead of panicking.
    //    (a) Directory passed as config file (EISDIR).
    let dir_path = tmp_dir.join("config_dir");
    fs::create_dir_all(&dir_path).unwrap();
    let dir_cli = OptionalTestBinConfig {
        config_file: Some(dir_path),
        ..Default::default()
    };
    let dir_err = resolve_config::<TestBinConfig, _>(dir_cli).unwrap_err();
    let dir_msg = format!("{dir_err:#}");
    assert!(
        dir_msg.contains("config_dir"),
        "Expected path in directory read error: {dir_msg}"
    );

    //    (b) Non-UTF-8 bytes in config file.
    let non_utf8 = tmp_dir.join("non_utf8.ron");
    fs::write(&non_utf8, [0xFFu8, 0xFE, 0xFD]).unwrap();
    let non_utf8_cli = OptionalTestBinConfig {
        config_file: Some(non_utf8),
        ..Default::default()
    };
    let utf8_err = resolve_config::<TestBinConfig, _>(non_utf8_cli).unwrap_err();
    let utf8_msg = format!("{utf8_err:#}");
    assert!(
        utf8_msg.contains("non_utf8.ron"),
        "Expected path in non-UTF-8 read error: {utf8_msg}"
    );

    //    (c) Unreadable permissions (0o000) when not running as root.
    if !nix::unistd::Uid::effective().is_root() {
        let unreadable = tmp_dir.join("unreadable.ron");
        fs::write(&unreadable, "(title_prefix: \"secret\")").unwrap();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
        let perm_cli = OptionalTestBinConfig {
            config_file: Some(unreadable.clone()),
            ..Default::default()
        };
        let perm_err = resolve_config::<TestBinConfig, _>(perm_cli).unwrap_err();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644)).unwrap();
        let perm_msg = format!("{perm_err:#}");
        assert!(
            perm_msg.contains("unreadable.ron"),
            "Expected path in permission read error: {perm_msg}"
        );
    }

    // 3. Malformed RON syntax and invalid field values return Err with the path.
    let malformed = tmp_dir.join("malformed.ron");
    fs::write(&malformed, "(title_prefix: [unclosed").unwrap();
    let malformed_cli = OptionalTestBinConfig {
        config_file: Some(malformed),
        ..Default::default()
    };
    let parse_err = resolve_config::<TestBinConfig, _>(malformed_cli).unwrap_err();
    let parse_msg = format!("{parse_err:#}");
    assert!(
        parse_msg.contains("malformed.ron"),
        "Expected path in RON parse error: {parse_msg}"
    );

    let invalid_val = tmp_dir.join("invalid_level.ron");
    fs::write(&invalid_val, "(stderr_log_level: \"NOT_A_LEVEL\")").unwrap();
    let invalid_cli = OptionalTestBinConfig {
        config_file: Some(invalid_val),
        ..Default::default()
    };
    let val_err = resolve_config::<TestBinConfig, _>(invalid_cli).unwrap_err();
    let val_msg = format!("{val_err:#}");
    assert!(
        val_msg.contains("invalid_level.ron"),
        "Expected path in invalid field error: {val_msg}"
    );

    // 4. Valid RON overrides defaults, and CLI overrides RON.
    let valid = tmp_dir.join("valid.ron");
    fs::write(
        &valid,
        r#"(
            log_file: "/tmp/from_ron.log",
            stderr_log_level: "DEBUG",
            file_log_level: "WARN",
            log_priv_data: true,
            framerate: 120,
            title_prefix: "from-ron",
        )"#,
    )
    .unwrap();
    let cli = OptionalTestBinConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--config-file",
                valid.to_str().unwrap(),
                "--file-log-level",
                "error",
                "--title-prefix",
                "from-cli",
            ][..],
        )
        .unwrap();
    let resolved = resolve_config::<TestBinConfig, _>(cli).unwrap();
    assert_eq!(resolved.log_file, Some(PathBuf::from("/tmp/from_ron.log")));
    assert_eq!(resolved.stderr_log_level, SerializableLevel(Level::DEBUG));
    assert_eq!(resolved.file_log_level, SerializableLevel(Level::ERROR));
    assert!(resolved.log_priv_data);
    assert_eq!(resolved.framerate, FramerateSetting::fixed(120).unwrap());
    assert_eq!(resolved.title_prefix, "from-cli");

    // 5. Pretty-printed default config roundtrips cleanly through RON parsing.
    let default_cfg = TestBinConfig::default();
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    let roundtrip_file = tmp_dir.join("default_roundtrip.ron");
    fs::write(&roundtrip_file, &printed).unwrap();
    let rt_cli = OptionalTestBinConfig {
        config_file: Some(roundtrip_file),
        ..Default::default()
    };
    let mut rt_resolved = resolve_config::<TestBinConfig, _>(rt_cli).unwrap();
    rt_resolved.config_file = default_cfg.config_file.clone();
    assert_eq!(rt_resolved, default_cfg);

    let _ = fs::remove_dir_all(&tmp_dir);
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
    use crate::serialization::framing::DEFAULT_JPEG_QUALITY;

    #[derive(Debug, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
    struct QualityBox(
        #[serde(with = "crate::serialization::framing::serde_jpeg_quality")] JpegQuality,
    );

    assert_eq!(JpegQuality::default().get(), DEFAULT_JPEG_QUALITY);
    assert_eq!(JpegQuality::from_str("1").unwrap().get(), 1);
    assert_eq!(JpegQuality::from_str("90").unwrap().get(), 90);
    assert_eq!(JpegQuality::from_str("100").unwrap().get(), 100);
    assert_eq!(JpegQuality::new(85).unwrap().to_string(), "85");
    for bad in ["0", "101", "255", "-1", "abc"] {
        assert!(JpegQuality::from_str(bad).is_err());
    }
    let ron_q = ron::to_string(&QualityBox(JpegQuality::new(85).unwrap())).unwrap();
    assert_eq!(ron_q, "(85)");
    assert_eq!(
        ron::from_str::<QualityBox>(&ron_q).unwrap().0,
        JpegQuality::new(85).unwrap()
    );
    assert!(ron::from_str::<QualityBox>("(0)").is_err());
    assert!(ron::from_str::<QualityBox>("(101)").is_err());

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
fn test_dmabuf_mode_and_render_node_cli_and_ron_parsing() {
    assert_eq!(DmabufMode::default(), DmabufMode::Auto);
    assert_eq!(
        DmabufConfig::off(),
        DmabufConfig {
            mode: DmabufMode::Off,
            drm_render_node: None,
        }
    );
    for (s, expected) in [
        ("auto", DmabufMode::Auto),
        ("on", DmabufMode::On),
        ("off", DmabufMode::Off),
    ] {
        assert_eq!(DmabufMode::from_str(s).unwrap(), expected);
        assert_eq!(expected.to_string(), s);

        let serialized = ron::to_string(&expected).unwrap();
        assert_eq!(ron::from_str::<DmabufMode>(&serialized).unwrap(), expected);
        assert_eq!(
            ron::from_str::<DmabufMode>(&format!("\"{s}\"")).unwrap(),
            expected
        );
        assert_eq!(
            serde_json::from_str::<DmabufMode>(&format!("\"{s}\"")).unwrap(),
            expected
        );
    }
    for bad in ["", "true", "false", "Auto", "ON", "disabled", "yes"] {
        assert!(DmabufMode::from_str(bad).is_err());
    }
    assert!(ron::from_str::<DmabufMode>("Bogus").is_err());
    assert!(ron::from_str::<DmabufMode>("\"bogus\"").is_err());

    #[derive(Debug, Eq, PartialEq, Deserialize)]
    struct Wrapper {
        dmabuf: Option<DmabufMode>,
    }
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    assert_eq!(
        opts.from_str::<Wrapper>("(dmabuf: Auto)").unwrap().dmabuf,
        Some(DmabufMode::Auto)
    );
    assert_eq!(
        opts.from_str::<Wrapper>("(dmabuf: \"on\")").unwrap().dmabuf,
        Some(DmabufMode::On)
    );
    assert_eq!(
        opts.from_str::<Wrapper>("(dmabuf: Off)").unwrap().dmabuf,
        Some(DmabufMode::Off)
    );
    assert_eq!(
        opts.from_str::<Wrapper>("(dmabuf: None)").unwrap().dmabuf,
        None
    );

    let empty: &[&str] = &[];
    let mode_opts = dmabuf().to_options();
    assert_eq!(mode_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        mode_opts.run_inner(&["--dmabuf", "auto"][..]).unwrap(),
        Some(DmabufMode::Auto)
    );
    assert_eq!(
        mode_opts.run_inner(&["--dmabuf", "on"][..]).unwrap(),
        Some(DmabufMode::On)
    );
    assert_eq!(
        mode_opts.run_inner(&["--dmabuf", "off"][..]).unwrap(),
        Some(DmabufMode::Off)
    );
    assert!(mode_opts.run_inner(&["--dmabuf", "invalid"][..]).is_err());

    let node_opts = drm_render_node().to_options();
    assert_eq!(node_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        node_opts
            .run_inner(&["--drm-render-node", "/dev/dri/renderD128"][..])
            .unwrap(),
        Some(Some(PathBuf::from("/dev/dri/renderD128")))
    );
    assert!(node_opts.run_inner(&["--drm-render-node", ""][..]).is_err());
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
        "(preset: 6)",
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

    let with_rules: VideoModeConfig = ron::from_str(
        "(content_type_rules: [(pattern: \"mpv\", content_type: \"none\"), (pattern: \"mygame*\", content_type: \"game\")])",
    )
    .unwrap();
    assert_eq!(with_rules.content_type_rules.len(), 2);
    assert_eq!(with_rules.content_type_rules[0].pattern, "mpv");
    assert_eq!(
        with_rules.content_type_rules[0].content_type,
        crate::serialization::wayland::ContentType::None
    );
    assert_eq!(
        with_rules.content_type_rules[1].content_type,
        crate::serialization::wayland::ContentType::Game
    );
    assert!(
        ron::from_str::<VideoModeConfig>(
            "(content_type_rules: [(pattern: \"\", content_type: \"game\")])"
        )
        .is_err()
    );
    assert!(
        ron::from_str::<VideoModeConfig>(
            "(content_type_rules: [(pattern: \"foo\", content_type: \"invalid\")])"
        )
        .is_err()
    );
    let rule_opts = content_type_rules().to_options();
    assert_eq!(rule_opts.run_inner(empty).unwrap(), None);
    let parsed = rule_opts
        .run_inner(
            &[
                "--content-type-rule",
                "vlc=none",
                "--content-type-rule",
                "*.exe=GAME",
            ][..],
        )
        .unwrap()
        .unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].pattern, "vlc");
    assert_eq!(parsed[1].pattern, "*.exe");
    assert_eq!(
        parsed[1].content_type,
        crate::serialization::wayland::ContentType::Game
    );
    assert!(
        rule_opts
            .run_inner(&["--content-type-rule", "missing_eq"][..])
            .is_err()
    );
    assert!(
        rule_opts
            .run_inner(&["--content-type-rule", "=video"][..])
            .is_err()
    );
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

    let tcp_opts = allow_insecure_tcp().to_options();
    assert_eq!(tcp_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        tcp_opts.run_inner(&["--allow-insecure-tcp"][..]).unwrap(),
        Some(true)
    );
    assert_eq!(
        tcp_opts
            .run_inner(&["--no-allow-insecure-tcp"][..])
            .unwrap(),
        Some(false)
    );
    assert!(
        tcp_opts
            .run_inner(&["--allow-insecure-tcp", "--no-allow-insecure-tcp"][..])
            .is_err()
    );

    let sock_opts = socket().to_options();
    assert_eq!(sock_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        sock_opts
            .run_inner(&["--socket", "/tmp/custom.sock"][..])
            .unwrap(),
        Some(TransportEndpoint::Unix(PathBuf::from("/tmp/custom.sock")))
    );
    assert_eq!(
        sock_opts
            .run_inner(&["--socket", "tcp://127.0.0.1:4444"][..])
            .unwrap(),
        Some(TransportEndpoint::Tcp {
            host: "127.0.0.1".to_string(),
            port: 4444,
        })
    );
    assert_eq!(
        sock_opts
            .run_inner(&["--socket", "vsock://host:5000"][..])
            .unwrap(),
        Some(TransportEndpoint::Vsock {
            cid: vsock::VMADDR_CID_HOST,
            port: 5000,
        })
    );
    assert!(
        sock_opts
            .run_inner(&["--socket", "http://127.0.0.1:80"][..])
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

#[test]
fn test_tcp_bbr_and_vsock_allowed_cids_cli_parsing() {
    let empty: &[&str] = &[];
    let bbr_opts = tcp_bbr().to_options();
    assert_eq!(bbr_opts.run_inner(empty).unwrap(), None);
    assert_eq!(bbr_opts.run_inner(&["--tcp-bbr"][..]).unwrap(), Some(true));
    assert_eq!(
        bbr_opts.run_inner(&["--no-tcp-bbr"][..]).unwrap(),
        Some(false)
    );
    assert!(
        bbr_opts
            .run_inner(&["--tcp-bbr", "--no-tcp-bbr"][..])
            .is_err()
    );

    let cid_opts = vsock_allowed_cids().to_options();
    assert_eq!(cid_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        cid_opts
            .run_inner(&["--vsock-allowed-cid", "host", "--vsock-allowed-cid", "7"][..])
            .unwrap(),
        Some(vec![vsock::VMADDR_CID_HOST, 7])
    );
    for bad in ["any", "4294967295", "not-a-cid", ""] {
        assert!(
            cid_opts
                .run_inner(&["--vsock-allowed-cid", bad][..])
                .is_err(),
            "expected error for --vsock-allowed-cid {bad:?}"
        );
    }
}

#[test]
fn test_quic_cli_parsers() {
    let empty: &[&str] = &[];

    let print_id_opts = print_quic_id().to_options();
    assert_eq!(print_id_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        print_id_opts.run_inner(&["--print-quic-id"][..]).unwrap(),
        Some(true)
    );

    let listen_opts = quic_listen().to_options();
    assert_eq!(listen_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        listen_opts
            .run_inner(&["--quic-listen", "quic://0.0.0.0:4443"][..])
            .unwrap(),
        Some(Some(QuicEndpoint::bind("0.0.0.0", 4443)))
    );
    assert!(
        listen_opts
            .run_inner(&["--quic-listen", "tcp://0.0.0.0:4443"][..])
            .is_err()
    );

    let key_opts = quic_key().to_options();
    assert_eq!(key_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        key_opts
            .run_inner(&["--quic-key", "/tmp/my.key"][..])
            .unwrap(),
        Some(Some(PathBuf::from("/tmp/my.key")))
    );
    assert!(key_opts.run_inner(&["--quic-key", ""][..]).is_err());
    assert!(key_opts.run_inner(&["--quic-key", "   "][..]).is_err());

    let av_sync_opts = av_sync_shm().to_options();
    assert_eq!(av_sync_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        av_sync_opts
            .run_inner(&["--av-sync-shm", "/run/user/1000/wprs-av-sync_abc.shm"][..])
            .unwrap(),
        Some(Some(PathBuf::from("/run/user/1000/wprs-av-sync_abc.shm")))
    );
    assert!(av_sync_opts.run_inner(&["--av-sync-shm", ""][..]).is_err());
    assert!(
        av_sync_opts
            .run_inner(&["--av-sync-shm", "   "][..])
            .is_err()
    );

    let auth_opts = quic_authorized_clients().to_options();
    assert_eq!(auth_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        auth_opts
            .run_inner(&["--quic-authorized-clients", "/etc/wprs/authorized_clients"][..])
            .unwrap(),
        Some(Some(PathBuf::from("/etc/wprs/authorized_clients")))
    );
    assert!(
        auth_opts
            .run_inner(&["--quic-authorized-clients", ""][..])
            .is_err()
    );

    let fallback_opts = fallback_socket().to_options();
    assert_eq!(fallback_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        fallback_opts
            .run_inner(&["--fallback-socket", "/tmp/fallback.sock"][..])
            .unwrap(),
        Some(Some(TransportEndpoint::Unix(PathBuf::from(
            "/tmp/fallback.sock"
        ))))
    );
    assert!(
        fallback_opts
            .run_inner(&["--fallback-socket", "quic://0.0.0.0:4443"][..])
            .is_err()
    );
}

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

use bpaf::Parser;
use optional_struct::Applicable;
use ron::Options;
use ron::extensions::Extensions;

use super::*;

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_compression_cli_and_ron() {
    let default_cfg = WprscConfig::default();
    assert_eq!(
        default_cfg.resolved_compression_mode(),
        CompressionMode::Lossless
    );
    assert_eq!(
        default_cfg.resolved_tile_cache_l2(),
        TileCacheConfig::DEFAULT
    );
    assert_eq!(
        default_cfg.tile_cache_l1_mib.bytes(),
        wprs_protocol::serialization::framing::DEFAULT_TILE_CACHE_L1_BYTES
    );

    // `--print-default-config-and-exit` output must roundtrip through `OptionalWprscConfig`.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    let parsed_opt: OptionalWprscConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(&printed)
        .unwrap();
    let mut applied = WprscConfig::default();
    parsed_opt.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // Hybrid RON overrides apply cleanly; invalid quality fails loudly.
    let hybrid_ron = "(compression_mode: Hybrid, jpeg_quality: 85, jpeg_subsamp: Sub420)";
    let hybrid_opt: OptionalWprscConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(hybrid_ron)
        .unwrap();
    let mut hybrid_cfg = WprscConfig::default();
    hybrid_opt.apply_to(&mut hybrid_cfg);
    assert_eq!(
        hybrid_cfg.resolved_compression_mode(),
        CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        }
    );

    for bad_ron in ["(jpeg_quality: 0)", "(jpeg_quality: 101)"] {
        assert!(
            Options::default()
                .with_default_extension(Extensions::IMPLICIT_SOME)
                .from_str::<OptionalWprscConfig>(bad_ron)
                .is_err()
        );
    }

    // CLI flag parsing via `OptionalWprscConfig::args_parser`.
    let cli_opt = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--compression-mode",
                "hybrid",
                "--jpeg-quality",
                "88",
                "--jpeg-subsamp",
                "422",
            ][..],
        )
        .unwrap();
    let mut cli_cfg = WprscConfig::default();
    cli_opt.apply_to(&mut cli_cfg);
    assert_eq!(
        cli_cfg.resolved_compression_mode(),
        CompressionMode::Hybrid {
            quality: JpegQuality::new(88).unwrap(),
            subsamp: JpegSubsamp::Sub422,
        }
    );
    for argv in [
        &["--mode=av1"][..],
        &["--compression-mode", "av1"][..],
        &["--mode", "video"][..],
    ] {
        let av1_cli = OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(argv)
            .unwrap();
        let mut av1_cfg = WprscConfig::default();
        av1_cli.apply_to(&mut av1_cfg);
        assert_eq!(av1_cfg.resolved_compression_mode(), CompressionMode::Video);
    }
    for ron_src in [
        "(compression_mode: Video)",
        "(compression_mode: \"av1\")",
        "(compression_mode: Av1)",
    ] {
        let av1_ron: OptionalWprscConfig = Options::default()
            .with_default_extension(Extensions::IMPLICIT_SOME)
            .from_str(ron_src)
            .unwrap();
        let mut av1_cfg = WprscConfig::default();
        av1_ron.apply_to(&mut av1_cfg);
        assert_eq!(av1_cfg.resolved_compression_mode(), CompressionMode::Video);
    }
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--jpeg-quality", "0"][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--jpeg-quality", "101"][..])
            .is_err()
    );

    // Tile cache RON and CLI overrides (`0` disables tier, out-of-range fails).
    let tc_ron = "(tile_cache_l1_mib: 0, tile_cache_l2_mib: 128)";
    let tc_opt: OptionalWprscConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(tc_ron)
        .unwrap();
    let mut tc_cfg = WprscConfig::default();
    tc_opt.apply_to(&mut tc_cfg);
    assert_eq!(tc_cfg.tile_cache_l1_mib.bytes(), 0);
    assert_eq!(
        tc_cfg.resolved_tile_cache_l2(),
        TileCacheConfig::from_l2_bytes(128 * 1024 * 1024)
    );

    let tc_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--tile-cache-l1-mib", "512", "--tile-cache-l2-mib", "0"][..])
        .unwrap();
    let mut tc_cli_cfg = WprscConfig::default();
    tc_cli.apply_to(&mut tc_cli_cfg);
    assert_eq!(tc_cli_cfg.tile_cache_l1_mib.bytes(), 512 * 1024 * 1024);
    assert_eq!(
        tc_cli_cfg.resolved_tile_cache_l2(),
        TileCacheConfig::DISABLED
    );

    for bad_ron in ["(tile_cache_l1_mib: 4097)", "(tile_cache_l2_mib: 1025)"] {
        assert!(
            Options::default()
                .with_default_extension(Extensions::IMPLICIT_SOME)
                .from_str::<OptionalWprscConfig>(bad_ron)
                .is_err()
        );
    }
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--tile-cache-l2-mib", "1025"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_force_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert!(default_cfg.force);

    // RON `force: false` applies and is preserved when CLI omits `--force`/`--no-force`.
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_no_force: OptionalWprscConfig = opts.from_str("(force: false)").unwrap();
    let mut cfg = WprscConfig::default();
    ron_no_force.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.force, None);
    empty_cli.apply_to(&mut cfg);
    assert!(!cfg.force);

    // CLI `--force` overrides RON `force: false`, and `--no-force` overrides default `true`.
    let cli_force = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--force"][..])
        .unwrap();
    cli_force.apply_to(&mut cfg);
    assert!(cfg.force);

    let cli_no_force = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--no-force"][..])
        .unwrap();
    cli_no_force.apply_to(&mut cfg);
    assert!(!cfg.force);

    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--force", "--no-force"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_auto_reconnect_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert!(default_cfg.auto_reconnect);

    // RON `auto_reconnect: false` applies and is preserved when CLI omits the flags.
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_disabled: OptionalWprscConfig = opts.from_str("(auto_reconnect: false)").unwrap();
    let mut cfg = WprscConfig::default();
    ron_disabled.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.auto_reconnect, None);
    empty_cli.apply_to(&mut cfg);
    assert!(!cfg.auto_reconnect);

    // CLI `--auto-reconnect` overrides RON `false`, and `--no-auto-reconnect`
    // overrides default `true`.
    let cli_enable = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--auto-reconnect"][..])
        .unwrap();
    cli_enable.apply_to(&mut cfg);
    assert!(cfg.auto_reconnect);

    let cli_disable = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--no-auto-reconnect"][..])
        .unwrap();
    cli_disable.apply_to(&mut cfg);
    assert!(!cfg.auto_reconnect);

    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--auto-reconnect", "--no-auto-reconnect"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_secctx_ron_and_cli() {
    assert_eq!(WprscConfig::default().secctx, None);

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_cfg: OptionalWprscConfig = opts
        .from_str("(secctx: Some(\"com.example.App\"))")
        .unwrap();
    let mut cfg = WprscConfig::default();
    ron_cfg.apply_to(&mut cfg);
    assert_eq!(cfg.secctx.as_deref(), Some("com.example.App"));

    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.secctx, None);
    empty_cli.apply_to(&mut cfg);
    assert_eq!(cfg.secctx.as_deref(), Some("com.example.App"));

    let cli_override = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--secctx", "com.example.Other"][..])
        .unwrap();
    cli_override.apply_to(&mut cfg);
    assert_eq!(cfg.secctx.as_deref(), Some("com.example.Other"));

    let too_long = "a".repeat(wprsc::client::secctx::MAX_SECCTX_APP_ID_LEN + 1);
    for bad in ["", "bad\nid", "bad\0id", too_long.as_str()] {
        assert!(
            OptionalWprscConfig::args_parser()
                .to_options()
                .run_inner(&["--secctx", bad][..])
                .is_err(),
            "expected CLI rejection for {bad:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_host_color_border_and_icon_badge_ron_and_cli() {
    use wprs_protocol::args::BorderWidth;
    use wprs_protocol::args::HostColor;
    use wprs_protocol::args::Rgba8;

    let default_cfg = WprscConfig::default();
    assert_eq!(default_cfg.border_color, HostColor::Off);
    assert_eq!(default_cfg.border_width, BorderWidth::DEFAULT);
    assert_eq!(default_cfg.border_width.get(), 2);
    assert_eq!(default_cfg.icon_badge_color, HostColor::Off);

    // Default RON printed by `--print-default-config-and-exit` includes the
    // border and icon-badge fields and round-trips cleanly through
    // `OptionalWprscConfig`.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("border_color: \"off\""));
    assert!(printed.contains("border_width: 2"));
    assert!(printed.contains("icon_badge_color: \"off\""));
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprscConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprscConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // RON overrides for `auto`, fixed hex (including alpha), and width.
    let auto_opt: OptionalWprscConfig = opts
        .from_str("(border_color: \"auto\", border_width: 4, icon_badge_color: \"auto\")")
        .unwrap();
    let mut cfg = WprscConfig::default();
    auto_opt.apply_to(&mut cfg);
    assert_eq!(cfg.border_color, HostColor::Auto);
    assert_eq!(cfg.border_width.get(), 4);
    assert_eq!(cfg.icon_badge_color, HostColor::Auto);

    let hex_opt: OptionalWprscConfig = opts
        .from_str("(border_color: \"#336699cc\", border_width: 1, icon_badge_color: \"#f57c0080\")")
        .unwrap();
    hex_opt.apply_to(&mut cfg);
    assert_eq!(
        cfg.border_color,
        HostColor::Fixed(Rgba8::new(0x33, 0x66, 0x99, 0xcc))
    );
    assert_eq!(cfg.border_width.get(), 1);
    assert_eq!(
        cfg.icon_badge_color,
        HostColor::Fixed(Rgba8::new(0xf5, 0x7c, 0x00, 0x80))
    );

    for bad_ron in [
        "(border_width: 0)",
        "(border_width: 65)",
        "(border_color: \"red\")",
        "(border_color: \"123456\")",
        "(border_color: \"#12345\")",
        "(icon_badge_color: \"red\")",
        "(icon_badge_color: \"123456\")",
        "(icon_badge_color: \"#12345\")",
    ] {
        assert!(
            opts.from_str::<OptionalWprscConfig>(bad_ron).is_err(),
            "expected RON error for {bad_ron}"
        );
    }

    // CLI flag overrides and validation.
    let cli_opt = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--border-color",
                "#f0a",
                "--border-width",
                "64",
                "--icon-badge-color",
                "#0f8c",
            ][..],
        )
        .unwrap();
    let mut cli_cfg = WprscConfig::default();
    cli_opt.apply_to(&mut cli_cfg);
    assert_eq!(
        cli_cfg.border_color,
        HostColor::Fixed(Rgba8::rgb(0xff, 0x00, 0xaa))
    );
    assert_eq!(cli_cfg.border_width.get(), 64);
    assert_eq!(
        cli_cfg.icon_badge_color,
        HostColor::Fixed(Rgba8::new(0x00, 0xff, 0x88, 0xcc))
    );

    let cli_auto = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--border-color", "auto", "--icon-badge-color", "auto"][..])
        .unwrap();
    cli_auto.apply_to(&mut cli_cfg);
    assert_eq!(cli_cfg.border_color, HostColor::Auto);
    assert_eq!(cli_cfg.icon_badge_color, HostColor::Auto);

    for bad_args in [
        &["--border-width", "0"][..],
        &["--border-width", "65"][..],
        &["--border-width", "-1"][..],
        &["--border-color", "blue"][..],
        &["--border-color", "ff00aa"][..],
        &["--border-color", "#12345"][..],
        &["--icon-badge-color", "green"][..],
        &["--icon-badge-color", "ff00aa"][..],
        &["--icon-badge-color", "#12345"][..],
    ] {
        assert!(
            OptionalWprscConfig::args_parser()
                .to_options()
                .run_inner(bad_args)
                .is_err(),
            "expected CLI error for {bad_args:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_open_url_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert!(!default_cfg.allow_open_url);
    assert!(default_cfg.allow_open_url_loopback);
    assert_eq!(default_cfg.open_url_command, None);

    // Default RON round-trips cleanly with URL opening disabled by default
    // and loopback forwarding enabled by default once URL opening is opted in.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("allow_open_url: false"));
    assert!(printed.contains("allow_open_url_loopback: true"));
    assert!(printed.contains("open_url_command: None"));
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprscConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprscConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // RON overrides apply and survive omitted CLI flags.
    let ron_on: OptionalWprscConfig = opts
        .from_str(
            r#"(allow_open_url: true, allow_open_url_loopback: false, open_url_command: "/usr/bin/firefox")"#,
        )
        .unwrap();
    let mut cfg = WprscConfig::default();
    ron_on.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.allow_open_url, None);
    assert_eq!(empty_cli.allow_open_url_loopback, None);
    assert_eq!(empty_cli.open_url_command, None);
    empty_cli.apply_to(&mut cfg);
    assert!(cfg.allow_open_url);
    assert!(!cfg.allow_open_url_loopback);
    assert_eq!(cfg.open_url_command.as_deref(), Some("/usr/bin/firefox"));

    // CLI flags override RON values.
    let cli_override = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--allow-open-url",
                "false",
                "--allow-open-url-loopback",
                "true",
                "--open-url-command",
                "/usr/bin/chromium",
            ][..],
        )
        .unwrap();
    cli_override.apply_to(&mut cfg);
    assert!(!cfg.allow_open_url);
    assert!(cfg.allow_open_url_loopback);
    assert_eq!(cfg.open_url_command.as_deref(), Some("/usr/bin/chromium"));

    let cli_enable = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--allow-open-url",
                "true",
                "--allow-open-url-loopback",
                "false",
            ][..],
        )
        .unwrap();
    cli_enable.apply_to(&mut cfg);
    assert!(cfg.allow_open_url);
    assert!(!cfg.allow_open_url_loopback);

    // Empty `--open-url-command` and invalid bool fail loudly.
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--open-url-command", ""][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--allow-open-url", "maybe"][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--allow-open-url-loopback", "maybe"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_allow_file_dnd_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert!(!default_cfg.allow_file_dnd);

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("allow_file_dnd: false"));
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprscConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprscConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // RON `allow_file_dnd: true` applies and survives omitted CLI flags.
    let ron_on: OptionalWprscConfig = opts.from_str("(allow_file_dnd: true)").unwrap();
    let mut cfg = WprscConfig::default();
    ron_on.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.allow_file_dnd, None);
    empty_cli.apply_to(&mut cfg);
    assert!(cfg.allow_file_dnd);

    // CLI overrides RON values; invalid bool fails loudly.
    let cli_off = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--allow-file-dnd", "false"][..])
        .unwrap();
    cli_off.apply_to(&mut cfg);
    assert!(!cfg.allow_file_dnd);

    let cli_on = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--allow-file-dnd", "true"][..])
        .unwrap();
    cli_on.apply_to(&mut cfg);
    assert!(cfg.allow_file_dnd);

    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--allow-file-dnd", "maybe"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_build_info_flag_parses_and_skips_ron_serialization() {
    use wprs_protocol::args::OptionalConfig;

    let default_cfg = WprscConfig::default();
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(!printed.contains("build_info"));

    let parsed = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--build-info"][..])
        .unwrap();
    assert_eq!(parsed.build_info(), Some(true));

    let empty: &[&str] = &[];
    let parsed_empty = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(parsed_empty.build_info(), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_debug_overlay_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert!(!default_cfg.debug_overlay);

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("debug_overlay: false"));
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprscConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprscConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // RON `debug_overlay: true` applies and survives omitted CLI flags.
    let ron_on: OptionalWprscConfig = opts.from_str("(debug_overlay: true)").unwrap();
    let mut cfg = WprscConfig::default();
    ron_on.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.debug_overlay, None);
    empty_cli.apply_to(&mut cfg);
    assert!(cfg.debug_overlay);

    // CLI `--no-debug-overlay` overrides RON `true`; `--debug-overlay` overrides `false`.
    let cli_off = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--no-debug-overlay"][..])
        .unwrap();
    cli_off.apply_to(&mut cfg);
    assert!(!cfg.debug_overlay);

    let cli_on = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--debug-overlay"][..])
        .unwrap();
    cli_on.apply_to(&mut cfg);
    assert!(cfg.debug_overlay);

    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--debug-overlay", "--no-debug-overlay"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_record_wire_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert_eq!(default_cfg.record_wire, None);

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("record_wire: None"));
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprscConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprscConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // RON `record_wire: Some("/tmp/ron.wprst")` applies and survives omitted CLI flags.
    let ron_cfg: OptionalWprscConfig = opts
        .from_str(r#"(record_wire: Some("/tmp/ron.wprst"))"#)
        .unwrap();
    let mut cfg = WprscConfig::default();
    ron_cfg.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.record_wire, None);
    empty_cli.apply_to(&mut cfg);
    assert_eq!(cfg.record_wire, Some(PathBuf::from("/tmp/ron.wprst")));

    // CLI `--record-wire` overrides RON.
    let cli_cfg = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--record-wire", "/tmp/cli.wprst"][..])
        .unwrap();
    cli_cfg.apply_to(&mut cfg);
    assert_eq!(cfg.record_wire, Some(PathBuf::from("/tmp/cli.wprst")));

    // Empty / whitespace-only / NUL paths are rejected by CLI parser.
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--record-wire", ""][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--record-wire", "   "][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--record-wire", "/tmp/bad\0.wprst"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_transport_endpoint_and_allow_insecure_tcp_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert!(default_cfg.socket.is_unix());
    assert!(!default_cfg.allow_insecure_tcp);

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("allow_insecure_tcp: false"));
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprscConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprscConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    let ron_cfg: OptionalWprscConfig = opts
        .from_str(r#"(socket: "tcp://127.0.0.1:4444", allow_insecure_tcp: true)"#)
        .unwrap();
    let mut cfg = WprscConfig::default();
    ron_cfg.apply_to(&mut cfg);
    assert_eq!(
        cfg.socket,
        TransportEndpoint::Tcp {
            host: "127.0.0.1".to_string(),
            port: 4444,
        }
    );
    assert!(cfg.allow_insecure_tcp);

    let cli_override = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--socket", "tcp://[::1]:4567", "--no-allow-insecure-tcp"][..])
        .unwrap();
    cli_override.apply_to(&mut cfg);
    assert_eq!(
        cfg.socket,
        TransportEndpoint::Tcp {
            host: "::1".to_string(),
            port: 4567,
        }
    );
    assert!(!cfg.allow_insecure_tcp);

    let cli_enable = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--allow-insecure-tcp", "--tcp-bbr"][..])
        .unwrap();
    cli_enable.apply_to(&mut cfg);
    assert!(cfg.allow_insecure_tcp);
    assert!(cfg.tcp_bbr);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_quic_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert!(!default_cfg.print_quic_id);
    assert_eq!(default_cfg.fallback_socket, None);
    assert_eq!(default_cfg.quic_key, None);

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(!printed.contains("print_quic_id"));
    assert!(printed.contains("fallback_socket: None"));

    let id = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_cfg: OptionalWprscConfig = opts
        .from_str(&format!(
            r#"(
                socket: "quic://{id}@10.0.0.5:4443",
                fallback_socket: "/run/user/1000/wprs_fallback.sock",
                quic_key: "/tmp/client.key",
            )"#
        ))
        .unwrap();
    let mut cfg = WprscConfig::default();
    ron_cfg.apply_to(&mut cfg);
    assert!(cfg.socket.is_quic());
    assert_eq!(
        cfg.fallback_socket,
        Some(TransportEndpoint::Unix(PathBuf::from(
            "/run/user/1000/wprs_fallback.sock"
        )))
    );
    assert_eq!(cfg.quic_key, Some(PathBuf::from("/tmp/client.key")));

    let cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--print-quic-id",
                "--fallback-socket",
                "tcp://127.0.0.1:4444",
                "--quic-key",
                "/tmp/override.key",
            ][..],
        )
        .unwrap();
    cli.apply_to(&mut cfg);
    assert!(cfg.print_quic_id);
    assert_eq!(
        cfg.fallback_socket,
        Some(TransportEndpoint::Tcp {
            host: "127.0.0.1".to_string(),
            port: 4444,
        })
    );
    assert_eq!(cfg.quic_key, Some(PathBuf::from("/tmp/override.key")));

    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--fallback-socket", "quic://0.0.0.0:4443"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_av_sync_shm_ron_and_cli() {
    let default_cfg = WprscConfig::default();
    assert_eq!(default_cfg.av_sync_shm, None);

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_cfg: OptionalWprscConfig = opts
        .from_str(r#"(av_sync_shm: "/run/user/1000/wprs-av-sync_ron.shm")"#)
        .unwrap();
    let mut cfg = WprscConfig::default();
    ron_cfg.apply_to(&mut cfg);
    assert_eq!(
        cfg.av_sync_shm,
        Some(PathBuf::from("/run/user/1000/wprs-av-sync_ron.shm"))
    );

    let cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--av-sync-shm=/run/user/1000/wprs-av-sync_cli.shm"][..])
        .unwrap();
    cli.apply_to(&mut cfg);
    assert_eq!(
        cfg.av_sync_shm,
        Some(PathBuf::from("/run/user/1000/wprs-av-sync_cli.shm"))
    );

    assert!(validate_optional_path("av_sync_shm", Some(Path::new(""))).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_fullscreen_and_ungrab_chord_ron_and_cli() {
    use std::str::FromStr;

    use wprs_protocol::args::DoubleTapKey;
    use wprs_protocol::args::UngrabChord;

    let default_cfg = WprscConfig::default();
    assert!(!default_cfg.fullscreen);
    assert_eq!(default_cfg.ungrab_chord, UngrabChord::DEFAULT);

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("fullscreen: false"));
    assert!(printed.contains(r#"ungrab_chord: "ctrl+alt+shift+g""#));

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprscConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprscConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // RON overrides apply and survive omitted CLI flags.
    let ron_cfg: OptionalWprscConfig = opts
        .from_str(r#"(fullscreen: true, ungrab_chord: "right-ctrl-double-tap")"#)
        .unwrap();
    let mut cfg = WprscConfig::default();
    ron_cfg.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.fullscreen, None);
    assert_eq!(empty_cli.ungrab_chord, None);
    empty_cli.apply_to(&mut cfg);
    assert!(cfg.fullscreen);
    assert_eq!(
        cfg.ungrab_chord,
        UngrabChord::DoubleTap(DoubleTapKey::RightCtrl)
    );

    // CLI flags override RON settings cleanly.
    let cli_override = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--no-fullscreen", "--ungrab-chord", "super+shift+escape"][..])
        .unwrap();
    cli_override.apply_to(&mut cfg);
    assert!(!cfg.fullscreen);
    assert_eq!(
        cfg.ungrab_chord,
        UngrabChord::from_str("super+shift+escape").unwrap()
    );

    let cli_on = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(&["--fullscreen", "--ungrab-chord", "none"][..])
        .unwrap();
    cli_on.apply_to(&mut cfg);
    assert!(cfg.fullscreen);
    assert_eq!(cfg.ungrab_chord, UngrabChord::None);

    // Conflicting fullscreen flags and invalid chords fail loudly.
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--fullscreen", "--no-fullscreen"][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--ungrab-chord", "bogus"][..])
            .is_err()
    );
    assert!(
        opts.from_str::<OptionalWprscConfig>(r#"(ungrab_chord: "bogus")"#)
            .is_err()
    );
}

#[test]
fn test_wprsc_config_portable_session_flags_ron_and_cli() {
    let mut cfg = WprscConfig::default();
    assert!(!cfg.inhibit_shortcuts);
    assert!(!cfg.standby_on_displace);
    assert_eq!(cfg.on_displace_command, None);

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_cfg: OptionalWprscConfig = opts
        .from_str(
            r#"(
                inhibit_shortcuts: true,
                standby_on_displace: true,
                on_displace_command: "/usr/bin/wprs-portable-session",
            )"#,
        )
        .unwrap();
    ron_cfg.apply_to(&mut cfg);
    assert!(cfg.inhibit_shortcuts);
    assert!(cfg.standby_on_displace);
    assert_eq!(
        cfg.on_displace_command.as_deref(),
        Some("/usr/bin/wprs-portable-session")
    );

    let cli_override = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--no-inhibit-shortcuts",
                "--no-standby-on-displace",
                "--on-displace-command",
                "/usr/bin/swaylock",
            ][..],
        )
        .unwrap();
    cli_override.apply_to(&mut cfg);
    assert!(!cfg.inhibit_shortcuts);
    assert!(!cfg.standby_on_displace);
    assert_eq!(
        cfg.on_displace_command.as_deref(),
        Some("/usr/bin/swaylock")
    );

    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--inhibit-shortcuts", "--no-inhibit-shortcuts"][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--standby-on-displace", "--no-standby-on-displace"][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--on-displace-command", ""][..])
            .is_err()
    );
}

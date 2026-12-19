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
use std::str::FromStr;

use optional_struct::Applicable;
use ron::Options;
use ron::extensions::Extensions;

use super::*;

fn command_envs(cmd: &Command) -> Vec<(&OsStr, Option<&OsStr>)> {
    cmd.get_envs().collect()
}

fn command_args(cmd: &Command) -> Vec<&OsStr> {
    cmd.get_args().collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_xwayland_ron_and_cli() {
    let default_cfg = WprsdConfig::default();
    assert_eq!(default_cfg.xwayland, XwaylandBackend::XwaylandXdgShell);
    assert_eq!(default_cfg.xwayland_display, None);
    assert_eq!(default_cfg.xwayland_path, None);
    assert!(!default_cfg.xwayland_wayland_debug);
    assert!(default_cfg.xwayland_args.is_empty());
    assert!(default_cfg.xwayland.is_enabled());

    // `--print-default-config-and-exit` output must roundtrip through `OptionalWprsdConfig`.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    let parsed_opt: OptionalWprsdConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(&printed)
        .unwrap();
    let mut applied = WprsdConfig::default();
    parsed_opt.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // RON overrides for all three XWayland variants, including `Disabled`
    // under `Extensions::IMPLICIT_SOME`, plus preserving `xwayland_args`
    // when the CLI omits `--xwayland-args`.
    let sat_ron = r#"(
        xwayland: XwaylandSatellite,
        xwayland_display: 105,
        xwayland_path: "/opt/bin/xwayland-satellite",
        xwayland_wayland_debug: true,
        xwayland_args: ["--extra", "foo"],
    )"#;
    let sat_opt: OptionalWprsdConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(sat_ron)
        .unwrap();
    let mut sat_cfg = WprsdConfig::default();
    sat_opt.apply_to(&mut sat_cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.xwayland_args, None);
    empty_cli.apply_to(&mut sat_cfg);
    assert_eq!(sat_cfg.xwayland, XwaylandBackend::XwaylandSatellite);
    assert_eq!(sat_cfg.xwayland_display, Some(105));
    assert_eq!(
        sat_cfg.xwayland_path.as_deref(),
        Some("/opt/bin/xwayland-satellite")
    );
    assert!(sat_cfg.xwayland_wayland_debug);
    assert_eq!(sat_cfg.xwayland_args, vec!["--extra", "foo"]);
    assert!(sat_cfg.xwayland.is_enabled());

    let disabled_opt: OptionalWprsdConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str("(xwayland: Disabled)")
        .unwrap();
    let mut disabled_cfg = WprsdConfig::default();
    disabled_opt.apply_to(&mut disabled_cfg);
    assert_eq!(disabled_cfg.xwayland, XwaylandBackend::Disabled);
    assert!(!disabled_cfg.xwayland.is_enabled());

    assert!(
        Options::default()
            .with_default_extension(Extensions::IMPLICIT_SOME)
            .from_str::<OptionalWprsdConfig>("(xwayland: Unknown)")
            .is_err()
    );

    // CLI flag parsing via `OptionalWprsdConfig::args_parser`.
    let cli_opt = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--xwayland",
                "xwayland-satellite",
                "--xwayland-display",
                "102",
                "--xwayland-path",
                "/usr/local/bin/xwayland-satellite",
                "--xwayland-wayland-debug",
                "true",
                "--xwayland-args=--arg1,--arg2",
                "--xwayland-args=--arg3",
            ][..],
        )
        .unwrap();
    let mut cli_cfg = WprsdConfig::default();
    cli_opt.apply_to(&mut cli_cfg);
    assert_eq!(cli_cfg.xwayland, XwaylandBackend::XwaylandSatellite);
    assert_eq!(cli_cfg.xwayland_display, Some(102));
    assert_eq!(
        cli_cfg.xwayland_path.as_deref(),
        Some("/usr/local/bin/xwayland-satellite")
    );
    assert!(cli_cfg.xwayland_wayland_debug);
    assert_eq!(cli_cfg.xwayland_args, vec!["--arg1", "--arg2", "--arg3"]);

    let cli_disabled = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--xwayland", "disabled"][..])
        .unwrap();
    let mut cli_disabled_cfg = WprsdConfig::default();
    cli_disabled.apply_to(&mut cli_disabled_cfg);
    assert_eq!(cli_disabled_cfg.xwayland, XwaylandBackend::Disabled);
    assert!(!cli_disabled_cfg.xwayland.is_enabled());

    assert!(
        OptionalWprsdConfig::args_parser()
            .to_options()
            .run_inner(&["--xwayland", "invalid"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_build_xwayland_command_all_backends() {
    let runtime_dir = Path::new("/run/user/1000");

    // Disabled -> None (no child process, Capabilities.xwayland == false).
    let disabled = WprsdConfig {
        xwayland: XwaylandBackend::Disabled,
        ..WprsdConfig::default()
    };
    assert!(!disabled.xwayland.is_enabled());
    assert!(
        build_xwayland_command_with_exe(&disabled, runtime_dir, None, 100, &[9], None).is_none()
    );

    // Default XwaylandXdgShell with pre-bound listenfd and XAUTHORITY.
    let xauth_path = Path::new("/run/user/1000/wprsd-xauth.xauth");
    let xdg_default = WprsdConfig::default();
    assert!(xdg_default.xwayland.is_enabled());
    let cmd = build_xwayland_command_with_exe(
        &xdg_default,
        runtime_dir,
        None,
        101,
        &[11],
        Some(xauth_path),
    )
    .unwrap();
    assert_eq!(cmd.get_program(), OsStr::new("xwayland-xdg-shell"));
    let envs = command_envs(&cmd);
    assert!(envs.contains(&(OsStr::new("WAYLAND_DEBUG"), Some(OsStr::new("0")))));
    assert!(envs.contains(&(OsStr::new("WAYLAND_DISPLAY"), Some(OsStr::new("wprs-0")))));
    assert!(envs.contains(&(
        OsStr::new("XDG_RUNTIME_DIR"),
        Some(OsStr::new("/run/user/1000"))
    )));
    assert!(envs.contains(&(OsStr::new("XAUTHORITY"), Some(xauth_path.as_os_str()))));
    assert_eq!(
        command_args(&cmd),
        vec![
            OsStr::new("--display"),
            OsStr::new("101"),
            OsStr::new("--listenfd"),
            OsStr::new("11"),
            OsStr::new("--xauthority"),
            xauth_path.as_os_str(),
        ]
    );

    // Customized XwaylandXdgShell.
    let xdg_custom = WprsdConfig {
        wayland_display: "wprs-custom".to_string(),
        xwayland: XwaylandBackend::XwaylandXdgShell,
        xwayland_display: Some(107),
        xwayland_path: Some("/custom/xwayland-xdg-shell".to_string()),
        xwayland_wayland_debug: true,
        xwayland_args: vec![
            "--decoration-behavior".to_string(),
            "AlwaysEnabled".to_string(),
        ],
        ..WprsdConfig::default()
    };
    let cmd = build_xwayland_command_with_exe(
        &xdg_custom,
        runtime_dir,
        None,
        107,
        &[12, 13],
        Some(xauth_path),
    )
    .unwrap();
    assert_eq!(cmd.get_program(), OsStr::new("/custom/xwayland-xdg-shell"));
    let envs = command_envs(&cmd);
    assert!(envs.contains(&(OsStr::new("WAYLAND_DEBUG"), Some(OsStr::new("1")))));
    assert!(envs.contains(&(
        OsStr::new("WAYLAND_DISPLAY"),
        Some(OsStr::new("wprs-custom"))
    )));
    assert!(envs.contains(&(
        OsStr::new("XDG_RUNTIME_DIR"),
        Some(OsStr::new("/run/user/1000"))
    )));
    assert!(envs.contains(&(OsStr::new("XAUTHORITY"), Some(xauth_path.as_os_str()))));
    assert_eq!(
        command_args(&cmd),
        vec![
            OsStr::new("--display"),
            OsStr::new("107"),
            OsStr::new("--listenfd"),
            OsStr::new("12"),
            OsStr::new("--listenfd"),
            OsStr::new("13"),
            OsStr::new("--xauthority"),
            xauth_path.as_os_str(),
            OsStr::new("--decoration-behavior"),
            OsStr::new("AlwaysEnabled"),
        ]
    );

    // Default XwaylandSatellite.
    let sat_default = WprsdConfig {
        xwayland: XwaylandBackend::XwaylandSatellite,
        ..WprsdConfig::default()
    };
    assert!(sat_default.xwayland.is_enabled());
    let cmd =
        build_xwayland_command_with_exe(&sat_default, runtime_dir, None, 100, &[14], None).unwrap();
    assert_eq!(cmd.get_program(), OsStr::new("xwayland-satellite"));
    let envs = command_envs(&cmd);
    assert!(envs.contains(&(OsStr::new("WAYLAND_DEBUG"), Some(OsStr::new("0")))));
    assert!(envs.contains(&(OsStr::new("WAYLAND_DISPLAY"), Some(OsStr::new("wprs-0")))));
    assert!(envs.contains(&(
        OsStr::new("XDG_RUNTIME_DIR"),
        Some(OsStr::new("/run/user/1000"))
    )));
    assert!(!envs.iter().any(|(k, _)| *k == OsStr::new("XAUTHORITY")));
    assert_eq!(
        command_args(&cmd),
        vec![
            OsStr::new(":100"),
            OsStr::new("-listenfd"),
            OsStr::new("14")
        ]
    );

    // Customized XwaylandSatellite.
    let sat_custom = WprsdConfig {
        wayland_display: "wprs-1".to_string(),
        xwayland: XwaylandBackend::XwaylandSatellite,
        xwayland_display: Some(103),
        xwayland_path: Some("/opt/xwayland-satellite".to_string()),
        xwayland_wayland_debug: true,
        xwayland_args: vec!["--extra-flag".to_string()],
        ..WprsdConfig::default()
    };
    let cmd = build_xwayland_command_with_exe(&sat_custom, runtime_dir, None, 103, &[15, 16], None)
        .unwrap();
    assert_eq!(cmd.get_program(), OsStr::new("/opt/xwayland-satellite"));
    let envs = command_envs(&cmd);
    assert!(envs.contains(&(OsStr::new("WAYLAND_DEBUG"), Some(OsStr::new("1")))));
    assert!(envs.contains(&(OsStr::new("WAYLAND_DISPLAY"), Some(OsStr::new("wprs-1")))));
    assert!(envs.contains(&(
        OsStr::new("XDG_RUNTIME_DIR"),
        Some(OsStr::new("/run/user/1000"))
    )));
    assert_eq!(
        command_args(&cmd),
        vec![
            OsStr::new(":103"),
            OsStr::new("-listenfd"),
            OsStr::new("15"),
            OsStr::new("-listenfd"),
            OsStr::new("16"),
            OsStr::new("--extra-flag"),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_resolve_xwayland_program_and_not_found_degradation_policy() {
    use std::fs;
    use std::process;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let dir = TempDir(env::temp_dir().join(format!(
        "wprsd-xwayland-res-{}-{}",
        process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed),
    )));
    fs::create_dir(&dir.0).unwrap();
    let fake_exe = dir.0.join("wprsd");
    fs::write(&fake_exe, b"").unwrap();

    // 1. Without a sibling binary, falls back to bare PATH name.
    assert_eq!(
        resolve_xwayland_program(None, "xwayland-xdg-shell", Some(&fake_exe)),
        PathBuf::from("xwayland-xdg-shell"),
    );

    // 2. A directory with the binary name is ignored (must be a file).
    let sibling = dir.0.join("xwayland-xdg-shell");
    fs::create_dir(&sibling).unwrap();
    assert_eq!(
        resolve_xwayland_program(None, "xwayland-xdg-shell", Some(&fake_exe)),
        PathBuf::from("xwayland-xdg-shell"),
    );
    fs::remove_dir(&sibling).unwrap();

    // 3. A sibling file next to `current_exe()` is preferred over PATH.
    fs::write(&sibling, b"#!/bin/sh\n").unwrap();
    assert_eq!(
        resolve_xwayland_program(None, "xwayland-xdg-shell", Some(&fake_exe)),
        sibling,
    );

    // 4. Explicit `--xwayland-path` overrides the sibling probe.
    assert_eq!(
        resolve_xwayland_program(
            Some("/custom/xwayland-xdg-shell"),
            "xwayland-xdg-shell",
            Some(&fake_exe),
        ),
        PathBuf::from("/custom/xwayland-xdg-shell"),
    );

    // 5. Only implicit default + NotFound degrades to Wayland-only.
    let not_found = io::Error::new(io::ErrorKind::NotFound, "missing");
    let perm_denied = io::Error::new(io::ErrorKind::PermissionDenied, "denied");
    assert!(should_degrade_xwayland_spawn_error(false, &not_found));
    assert!(!should_degrade_xwayland_spawn_error(true, &not_found));
    assert!(!should_degrade_xwayland_spawn_error(false, &perm_denied));
    assert!(!should_degrade_xwayland_spawn_error(true, &perm_denied));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_framerate_and_adaptive_hybrid_ron_and_cli() {
    let default_cfg = WprsdConfig::default();
    assert_eq!(default_cfg.framerate, FramerateSetting::fixed(60).unwrap());
    assert!(default_cfg.adaptive_hybrid.enabled);
    default_cfg.adaptive_hybrid.validate().unwrap();

    // Pretty RON print-default roundtrip preserves both `framerate: 60` and `adaptive_hybrid`.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("framerate: 60"), "printed RON:\n{printed}");
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed: OptionalWprsdConfig = opts.from_str(&printed).unwrap();
    let mut roundtrip = WprsdConfig::default();
    parsed.apply_to(&mut roundtrip);
    assert_eq!(roundtrip, default_cfg);

    // RON overrides: `framerate: Auto` + custom `adaptive_hybrid`, preserved when CLI omits flags.
    let ron_auto = r#"(
        framerate: Auto,
        adaptive_hybrid: (
            enabled: true,
            idle_refresh_delay_ms: 250,
            min_adaptive_framerate: 15,
        ),
    )"#;
    let parsed_auto: OptionalWprsdConfig = opts.from_str(ron_auto).unwrap();
    let mut auto_cfg = WprsdConfig::default();
    parsed_auto.apply_to(&mut auto_cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    empty_cli.apply_to(&mut auto_cfg);
    assert_eq!(auto_cfg.framerate, FramerateSetting::Auto);
    assert_eq!(auto_cfg.adaptive_hybrid.idle_refresh_delay_ms, 250);
    assert_eq!(auto_cfg.adaptive_hybrid.min_adaptive_framerate, 15);
    assert_eq!(
        auto_cfg.adaptive_hybrid.step_down_bps,
        default_cfg.adaptive_hybrid.step_down_bps
    );

    // RON `framerate: 60` and `adaptive_hybrid: (enabled: false)` parse cleanly.
    let parsed_fixed: OptionalWprsdConfig = opts
        .from_str("(framerate: 60, adaptive_hybrid: (enabled: false))")
        .unwrap();
    let mut fixed_cfg = WprsdConfig::default();
    parsed_fixed.apply_to(&mut fixed_cfg);
    assert_eq!(fixed_cfg.framerate, FramerateSetting::fixed(60).unwrap());
    assert!(!fixed_cfg.adaptive_hybrid.enabled);

    // Invalid RON configs fail loudly.
    assert!(
        opts.from_str::<OptionalWprsdConfig>("(framerate: 0)")
            .is_err()
    );
    assert!(
        opts.from_str::<OptionalWprsdConfig>(
            "(adaptive_hybrid: (step_down_bps: 80000000, ramp_up_bps: 60000000))"
        )
        .is_err()
    );

    // CLI flags `--framerate 60` and `--framerate auto` override RON cleanly.
    let cli_auto = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--framerate", "auto"][..])
        .unwrap();
    let mut cli_cfg = WprsdConfig::default();
    cli_auto.apply_to(&mut cli_cfg);
    assert_eq!(cli_cfg.framerate, FramerateSetting::Auto);

    let cli_60 = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--framerate", "60"][..])
        .unwrap();
    cli_60.apply_to(&mut cli_cfg);
    assert_eq!(cli_cfg.framerate, FramerateSetting::fixed(60).unwrap());

    assert!(
        OptionalWprsdConfig::args_parser()
            .to_options()
            .run_inner(&["--framerate", "0"][..])
            .is_err()
    );

    // VideoModeConfig RON override, invalid rejection, and CLI `--video-mode`.
    let parsed_vid: OptionalWprsdConfig = opts
        .from_str("(video_mode: (enabled: true, enter_frames: 5, preset: 12, max_bandwidth_bps: 50000000))")
        .unwrap();
    let mut vid_cfg = WprsdConfig::default();
    parsed_vid.apply_to(&mut vid_cfg);
    assert!(vid_cfg.video_mode.enabled);
    assert_eq!(vid_cfg.video_mode.enter_frames, 5);
    assert_eq!(vid_cfg.video_mode.preset, 12);
    assert_eq!(vid_cfg.video_mode.max_bandwidth_bps, 50_000_000);
    assert!(
        opts.from_str::<OptionalWprsdConfig>("(video_mode: (preset: 5))")
            .is_err()
    );
    let cli_vid_off = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--video-mode", "false"][..])
        .unwrap();
    cli_vid_off.apply_to(&mut vid_cfg);
    assert!(!vid_cfg.video_mode.enabled);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_allow_force_disconnect_ron_and_cli() {
    let default_cfg = WprsdConfig::default();
    assert!(default_cfg.allow_force_disconnect);

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_off: OptionalWprsdConfig = opts.from_str("(allow_force_disconnect: false)").unwrap();
    let mut cfg = WprsdConfig::default();
    ron_off.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.allow_force_disconnect, None);
    empty_cli.apply_to(&mut cfg);
    assert!(!cfg.allow_force_disconnect);

    let cli_on = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--force-disconnect"][..])
        .unwrap();
    cli_on.apply_to(&mut cfg);
    assert!(cfg.allow_force_disconnect);

    let cli_off = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--no-force-disconnect"][..])
        .unwrap();
    cli_off.apply_to(&mut cfg);
    assert!(!cfg.allow_force_disconnect);

    assert!(
        OptionalWprsdConfig::args_parser()
            .to_options()
            .run_inner(&["--force-disconnect", "--no-force-disconnect"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_wayland_fd_cli_and_default_ron() {
    let default_cfg = WprsdConfig::default();
    assert_eq!(default_cfg.wayland_fd, None);

    // `wayland_fd` is process-local and must not be emitted in default RON configs.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(
        !printed.contains("wayland_fd"),
        "printed RON should omit wayland_fd:\n{printed}"
    );

    let cli_opt = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--wayland-fd", "4"][..])
        .unwrap();
    let mut cfg = WprsdConfig::default();
    cli_opt.apply_to(&mut cfg);
    assert_eq!(cfg.wayland_fd, Some(4));

    for bad in ["-1", "0", "1", "2", "abc"] {
        assert!(
            OptionalWprsdConfig::args_parser()
                .to_options()
                .run_inner(&["--wayland-fd", bad][..])
                .is_err(),
            "expected error for --wayland-fd {bad:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_dmabuf_ron_and_cli() {
    let default_cfg = WprsdConfig::default();
    assert_eq!(default_cfg.dmabuf, DmabufMode::Auto);
    assert_eq!(default_cfg.drm_render_node, None);

    // Pretty RON print-default roundtrip preserves `dmabuf` and `drm_render_node`.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("dmabuf: Auto"), "printed RON:\n{printed}");
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed: OptionalWprsdConfig = opts.from_str(&printed).unwrap();
    let mut roundtrip = WprsdConfig::default();
    parsed.apply_to(&mut roundtrip);
    assert_eq!(roundtrip, default_cfg);

    // RON overrides (both enum variant and lowercase string form).
    let ron_opt: OptionalWprsdConfig = opts
        .from_str(r#"(dmabuf: On, drm_render_node: "/dev/dri/renderD129")"#)
        .unwrap();
    let mut cfg = WprsdConfig::default();
    ron_opt.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.dmabuf, None);
    assert_eq!(empty_cli.drm_render_node, None);
    empty_cli.apply_to(&mut cfg);
    assert_eq!(cfg.dmabuf, DmabufMode::On);
    assert_eq!(
        cfg.drm_render_node,
        Some(PathBuf::from("/dev/dri/renderD129"))
    );

    let ron_str_opt: OptionalWprsdConfig = opts
        .from_str(r#"(dmabuf: "off", drm_render_node: Some(None))"#)
        .unwrap();
    ron_str_opt.apply_to(&mut cfg);
    assert_eq!(cfg.dmabuf, DmabufMode::Off);
    assert_eq!(cfg.drm_render_node, None);

    assert!(
        opts.from_str::<OptionalWprsdConfig>("(dmabuf: Invalid)")
            .is_err()
    );

    // CLI flags override RON cleanly.
    let cli_opt = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--dmabuf", "on", "--drm-render-node", "/dev/dri/renderD128"][..])
        .unwrap();
    cli_opt.apply_to(&mut cfg);
    assert_eq!(cfg.dmabuf, DmabufMode::On);
    assert_eq!(
        cfg.drm_render_node,
        Some(PathBuf::from("/dev/dri/renderD128"))
    );

    let cli_off = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--dmabuf", "off"][..])
        .unwrap();
    cli_off.apply_to(&mut cfg);
    assert_eq!(cfg.dmabuf, DmabufMode::Off);

    assert!(
        OptionalWprsdConfig::args_parser()
            .to_options()
            .run_inner(&["--dmabuf", "bogus"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_control_socket_ron_and_cli() {
    let default_cfg = WprsdConfig::default();
    assert_eq!(
        default_cfg.control_socket.file_name(),
        Some(OsStr::new("wprsd-ctrl.sock"))
    );

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_opt: OptionalWprsdConfig = opts
        .from_str(r#"(control_socket: "/tmp/custom-wprsd-ctrl.sock")"#)
        .unwrap();
    let mut cfg = WprsdConfig::default();
    ron_opt.apply_to(&mut cfg);
    let empty: &[&str] = &[];
    let empty_cli = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.control_socket, None);
    empty_cli.apply_to(&mut cfg);
    assert_eq!(
        cfg.control_socket,
        PathBuf::from("/tmp/custom-wprsd-ctrl.sock")
    );

    let cli_opt = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--control-socket", "/tmp/cli-wprsd-ctrl.sock"][..])
        .unwrap();
    cli_opt.apply_to(&mut cfg);
    assert_eq!(
        cfg.control_socket,
        PathBuf::from("/tmp/cli-wprsd-ctrl.sock")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_build_info_flag_parses_and_skips_ron_serialization() {
    use wprs_protocol::args::OptionalConfig;

    let default_cfg = WprsdConfig::default();
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(!printed.contains("build_info"));

    let parsed = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--build-info"][..])
        .unwrap();
    assert_eq!(parsed.build_info(), Some(true));

    let empty: &[&str] = &[];
    let parsed_empty = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(parsed_empty.build_info(), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_transport_endpoint_and_allow_insecure_tcp_ron_and_cli() {
    let default_cfg = WprsdConfig::default();
    assert!(default_cfg.socket.is_unix());
    assert!(!default_cfg.allow_insecure_tcp);

    // Default RON serializes `socket` as a plain path string and roundtrips cleanly.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(printed.contains("allow_insecure_tcp: false"));
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed_default: OptionalWprsdConfig = opts.from_str(&printed).unwrap();
    let mut applied = WprsdConfig::default();
    parsed_default.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // Legacy Unix path and direct TCP/vsock URIs parse cleanly from RON.
    let ron_legacy: OptionalWprsdConfig = opts
        .from_str(r#"(socket: "/run/user/1000/legacy.sock")"#)
        .unwrap();
    let mut cfg = WprsdConfig::default();
    ron_legacy.apply_to(&mut cfg);
    assert_eq!(
        cfg.socket,
        TransportEndpoint::Unix(PathBuf::from("/run/user/1000/legacy.sock"))
    );

    let ron_tcp: OptionalWprsdConfig = opts
        .from_str(r#"(socket: "tcp://0.0.0.0:4444", allow_insecure_tcp: true)"#)
        .unwrap();
    ron_tcp.apply_to(&mut cfg);
    assert_eq!(
        cfg.socket,
        TransportEndpoint::Tcp {
            host: "0.0.0.0".to_string(),
            port: 4444,
        }
    );
    assert!(cfg.allow_insecure_tcp);

    let cli_override = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(&["--socket", "vsock://any:5000", "--no-allow-insecure-tcp"][..])
        .unwrap();
    cli_override.apply_to(&mut cfg);
    assert_eq!(
        cfg.socket,
        TransportEndpoint::Vsock {
            cid: vsock::VMADDR_CID_ANY,
            port: 5000,
        }
    );
    assert!(!cfg.allow_insecure_tcp);

    let cli_enable = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--allow-insecure-tcp",
                "--tcp-bbr",
                "--vsock-allowed-cid",
                "host",
                "--vsock-allowed-cid",
                "3",
            ][..],
        )
        .unwrap();
    cli_enable.apply_to(&mut cfg);
    assert!(cfg.allow_insecure_tcp);
    assert!(cfg.tcp_bbr);
    assert_eq!(cfg.vsock_allowed_cids, vec![vsock::VMADDR_CID_HOST, 3]);

    assert!(
        OptionalWprsdConfig::args_parser()
            .to_options()
            .run_inner(&["--allow-insecure-tcp", "--no-allow-insecure-tcp"][..])
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_config_quic_ron_and_cli() {
    let default_cfg = WprsdConfig::default();
    assert!(!default_cfg.print_quic_id);
    assert_eq!(default_cfg.quic_listen, None);
    assert_eq!(default_cfg.quic_key, None);
    assert_eq!(default_cfg.quic_authorized_clients, None);

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    assert!(!printed.contains("print_quic_id"));
    assert!(printed.contains("quic_listen: None"));

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_cfg: OptionalWprsdConfig = opts
        .from_str(
            r#"(
                quic_listen: "quic://0.0.0.0:4443?mdns=true",
                quic_key: "/var/lib/wprs/server.key",
                quic_authorized_clients: "/etc/wprs/authorized_clients",
            )"#,
        )
        .unwrap();
    let mut cfg = WprsdConfig::default();
    ron_cfg.apply_to(&mut cfg);
    assert_eq!(
        cfg.quic_listen,
        Some(QuicEndpoint::from_str("quic://0.0.0.0:4443?mdns=true").unwrap())
    );
    assert_eq!(
        cfg.quic_key,
        Some(PathBuf::from("/var/lib/wprs/server.key"))
    );
    assert_eq!(
        cfg.quic_authorized_clients,
        Some(PathBuf::from("/etc/wprs/authorized_clients"))
    );

    // Invalid non-QUIC URI in RON `quic_listen` must fail loudly.
    assert!(
        opts.from_str::<OptionalWprsdConfig>(r#"(quic_listen: "tcp://0.0.0.0:4443")"#)
            .is_err()
    );

    let cli = OptionalWprsdConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--print-quic-id",
                "--quic-listen",
                "quic://[::]:4444",
                "--quic-key",
                "/tmp/k.key",
                "--quic-authorized-clients",
                "/tmp/auth",
            ][..],
        )
        .unwrap();
    cli.apply_to(&mut cfg);
    assert!(cfg.print_quic_id);
    assert_eq!(cfg.quic_listen, Some(QuicEndpoint::bind("::", 4444)));
    assert_eq!(cfg.quic_key, Some(PathBuf::from("/tmp/k.key")));
    assert_eq!(
        cfg.quic_authorized_clients,
        Some(PathBuf::from("/tmp/auth"))
    );
}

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

use optional_struct::Applicable;
use ron::Options;
use ron::extensions::Extensions;

use super::*;

#[test]
fn test_xwayland_xdg_shell_config_defaults_and_ron_roundtrip() {
    let default_cfg = XwaylandXdgShellConfig::default();
    assert!(!default_cfg.auto_reconnect);
    assert_eq!(default_cfg.outer_wayland_display, None);
    assert_eq!(default_cfg.display, None);
    assert_eq!(default_cfg.xauthority, None);
    assert!(default_cfg.listen_fds.is_empty());
    assert_eq!(default_cfg.wayland_display, "xwayland-xdg-shell-0");

    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let parsed: OptionalXwaylandXdgShellConfig = opts.from_str(&printed).unwrap();
    let mut roundtrip = XwaylandXdgShellConfig::default();
    parsed.apply_to(&mut roundtrip);
    assert_eq!(roundtrip, default_cfg);
}

#[test]
fn test_xwayland_xdg_shell_config_reconnect_and_outer_display_ron_and_cli() {
    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);
    let ron_override: OptionalXwaylandXdgShellConfig = opts
        .from_str(
            r#"(
                auto_reconnect: true,
                outer_wayland_display: "wprs-0",
                display: 105,
            )"#,
        )
        .unwrap();
    let mut cfg = XwaylandXdgShellConfig::default();
    ron_override.apply_to(&mut cfg);

    // Empty CLI preserves RON overrides.
    let empty: &[&str] = &[];
    let empty_cli = OptionalXwaylandXdgShellConfig::args_parser()
        .to_options()
        .run_inner(empty)
        .unwrap();
    assert_eq!(empty_cli.auto_reconnect, None);
    assert_eq!(empty_cli.outer_wayland_display, None);
    empty_cli.apply_to(&mut cfg);
    assert!(cfg.auto_reconnect);
    assert_eq!(cfg.outer_wayland_display.as_deref(), Some("wprs-0"));
    assert_eq!(cfg.display, Some(105));

    // CLI `--no-auto-reconnect` overrides RON `true`.
    let cli_disable = OptionalXwaylandXdgShellConfig::args_parser()
        .to_options()
        .run_inner(&["--no-auto-reconnect"][..])
        .unwrap();
    cli_disable.apply_to(&mut cfg);
    assert!(!cfg.auto_reconnect);

    // CLI `--auto-reconnect` and `--outer-wayland-display` override config.
    let cli_enable = OptionalXwaylandXdgShellConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--auto-reconnect",
                "--outer-wayland-display",
                "/run/user/1000/wprs-custom",
                "--display",
                "108",
            ][..],
        )
        .unwrap();
    cli_enable.apply_to(&mut cfg);
    assert!(cfg.auto_reconnect);
    assert_eq!(
        cfg.outer_wayland_display.as_deref(),
        Some("/run/user/1000/wprs-custom")
    );
    assert_eq!(cfg.display, Some(108));

    // Conflicting `--auto-reconnect` + `--no-auto-reconnect` fails cleanly.
    assert!(
        OptionalXwaylandXdgShellConfig::args_parser()
            .to_options()
            .run_inner(&["--auto-reconnect", "--no-auto-reconnect"][..])
            .is_err()
    );

    // `--xauthority` and repeatable `--listenfd` parse cleanly on CLI.
    let cli_prebound = OptionalXwaylandXdgShellConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--display",
                "112",
                "--xauthority",
                "/run/user/1000/wprsd.xauth",
                "--listenfd",
                "11",
                "--listenfd",
                "12",
            ][..],
        )
        .unwrap();
    let mut prebound_cfg = XwaylandXdgShellConfig::default();
    cli_prebound.apply_to(&mut prebound_cfg);
    assert_eq!(prebound_cfg.display, Some(112));
    assert_eq!(
        prebound_cfg.xauthority,
        Some(PathBuf::from("/run/user/1000/wprsd.xauth"))
    );
    assert_eq!(prebound_cfg.listen_fds, vec![11, 12]);
}

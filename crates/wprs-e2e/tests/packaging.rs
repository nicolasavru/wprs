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

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

fn read_repo_file(rel_path: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel_path);
    fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("Failed to read {}: {err}", path.display()))
}

fn file_basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

#[derive(Default)]
struct InstalledArtifacts {
    bins: BTreeSet<String>,
    user_units: BTreeSet<String>,
    user_presets: BTreeSet<String>,
    system_units: BTreeSet<String>,
    system_presets: BTreeSet<String>,
    udev_rules: BTreeSet<String>,
    wayland_sessions: BTreeSet<String>,
}

fn parse_debian_install(content: &str) -> InstalledArtifacts {
    let mut artifacts = InstalledArtifacts::default();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let src = parts
            .next()
            .expect("debian/install entry must have a source path.");
        let dest = parts
            .next()
            .expect("debian/install entry must have a destination directory.");
        let name = file_basename(src).to_owned();
        match dest {
            "usr/bin" => {
                artifacts.bins.insert(name);
            },
            "usr/lib/systemd/user" => {
                artifacts.user_units.insert(name);
            },
            "usr/lib/systemd/user-preset" => {
                artifacts.user_presets.insert(name);
            },
            "usr/lib/systemd/system" => {
                artifacts.system_units.insert(name);
            },
            "usr/lib/systemd/system-preset" => {
                artifacts.system_presets.insert(name);
            },
            "usr/lib/udev/rules.d" => {
                artifacts.udev_rules.insert(name);
            },
            "usr/share/wayland-sessions" => {
                artifacts.wayland_sessions.insert(name);
            },
            other => panic!("Unexpected debian/install destination directory: {other}"),
        }
    }
    artifacts
}

fn parse_pkgbuild_install(content: &str) -> InstalledArtifacts {
    let mut artifacts = InstalledArtifacts::default();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if !line.starts_with("install ") {
            continue;
        }
        let dest = line
            .split_whitespace()
            .last()
            .expect("PKGBUILD install line must have a destination path.")
            .trim_matches('"');
        if let Some(name) = dest.strip_prefix("$pkgdir/usr/bin/") {
            artifacts.bins.insert(name.to_owned());
        } else if let Some(name) = dest.strip_prefix("$pkgdir/usr/lib/systemd/user/") {
            artifacts.user_units.insert(name.to_owned());
        } else if let Some(name) = dest.strip_prefix("$pkgdir/usr/lib/systemd/user-preset/") {
            artifacts.user_presets.insert(name.to_owned());
        } else if let Some(name) = dest.strip_prefix("$pkgdir/usr/lib/systemd/system/") {
            artifacts.system_units.insert(name.to_owned());
        } else if let Some(name) = dest.strip_prefix("$pkgdir/usr/lib/systemd/system-preset/") {
            artifacts.system_presets.insert(name.to_owned());
        } else if let Some(name) = dest.strip_prefix("$pkgdir/usr/lib/udev/rules.d/") {
            artifacts.udev_rules.insert(name.to_owned());
        } else if let Some(name) = dest.strip_prefix("$pkgdir/usr/share/wayland-sessions/") {
            artifacts.wayland_sessions.insert(name.to_owned());
        } else {
            panic!("Unexpected PKGBUILD install destination: {dest}");
        }
    }
    artifacts
}

fn parse_disabled_preset(rel_path: &str) -> BTreeSet<String> {
    let preset = read_repo_file(rel_path);
    let mut disabled = BTreeSet::new();
    for raw_line in preset.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let unit = line.strip_prefix("disable ").unwrap_or_else(|| {
            panic!("Expected `disable <unit>` directive in {rel_path}, got: {line}");
        });
        assert!(
            disabled.insert(unit.trim().to_owned()),
            "Duplicate preset entry for {unit} in {rel_path}.",
        );
    }
    disabled
}

fn control_field<'a>(content: &'a str, field_prefix: &str) -> &'a str {
    content
        .lines()
        .find_map(|line| line.strip_prefix(field_prefix))
        .unwrap_or_else(|| panic!("Missing `{field_prefix}` in debian/control."))
        .trim()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::control_field;
    use super::parse_debian_install;
    use super::parse_disabled_preset;
    use super::parse_pkgbuild_install;
    use super::read_repo_file;

    #[test]
    fn test_debian_and_pkgbuild_install_same_binaries_and_units() {
        let deb = parse_debian_install(&read_repo_file("debian/install"));
        let arch = parse_pkgbuild_install(&read_repo_file("PKGBUILD"));

        assert_eq!(
            deb.bins, arch.bins,
            "debian/install and PKGBUILD must install the same binaries.",
        );
        assert_eq!(
            deb.user_units, arch.user_units,
            "debian/install and PKGBUILD must install the same systemd user units.",
        );
        assert_eq!(
            deb.user_presets, arch.user_presets,
            "debian/install and PKGBUILD must install the same systemd user presets.",
        );
        assert!(
            deb.user_presets.contains("50-wprsd.preset"),
            "Both packages must install 50-wprsd.preset.",
        );
        assert_eq!(
            deb.system_units, arch.system_units,
            "debian/install and PKGBUILD must install the same systemd system units.",
        );
        assert_eq!(
            deb.system_presets, arch.system_presets,
            "debian/install and PKGBUILD must install the same systemd system presets.",
        );
        assert!(
            deb.system_presets.contains("50-fidofwdd.preset"),
            "Both packages must install 50-fidofwdd.preset.",
        );
        assert!(
            deb.bins.contains("audiofwd") && deb.bins.contains("audiofwdd"),
            "Both packages must install audiofwd and audiofwdd.",
        );
        assert!(
            deb.user_units.contains("audiofwdd.service")
                && deb.user_units.contains("audiofwdd.socket"),
            "Both packages must install audiofwdd.service and audiofwdd.socket.",
        );
        assert!(
            deb.bins.contains("fidofwd") && deb.bins.contains("fidofwdd"),
            "Both packages must install fidofwd and fidofwdd.",
        );
        assert!(
            deb.system_units.contains("fidofwdd.service")
                && deb.system_units.contains("fidofwdd.socket"),
            "Both packages must install fidofwdd.service and fidofwdd.socket.",
        );
        assert!(
            deb.bins.contains("shellfwd") && deb.bins.contains("shellfwdd"),
            "Both packages must install shellfwd and shellfwdd.",
        );
        assert!(
            deb.user_units.contains("shellfwdd.service")
                && deb.user_units.contains("shellfwdd.socket"),
            "Both packages must install shellfwdd.service and shellfwdd.socket.",
        );
        assert_eq!(
            deb.udev_rules, arch.udev_rules,
            "debian/install and PKGBUILD must install the same udev rules.",
        );
        assert!(
            deb.udev_rules.contains("71-fidofwd.rules"),
            "Both packages must install fidofwd/udev/71-fidofwd.rules.",
        );
        assert_eq!(
            deb.wayland_sessions, arch.wayland_sessions,
            "debian/install and PKGBUILD must install the same Wayland session entries.",
        );
        assert!(
            deb.wayland_sessions.contains("wprs-portable.desktop"),
            "Both packages must install wprs-portable.desktop.",
        );
    }

    #[test]
    fn test_systemd_system_preset_disables_all_installed_units() {
        let deb = parse_debian_install(&read_repo_file("debian/install"));
        let disabled = parse_disabled_preset("debian/50-fidofwdd.preset");
        assert_eq!(
            disabled, deb.system_units,
            "debian/50-fidofwdd.preset must disable every installed systemd system unit.",
        );
    }

    #[test]
    fn test_systemd_user_preset_disables_all_installed_units() {
        let deb = parse_debian_install(&read_repo_file("debian/install"));
        let disabled = parse_disabled_preset("debian/50-wprsd.preset");

        assert_eq!(
            disabled, deb.user_units,
            "debian/50-wprsd.preset must disable every installed systemd user unit.",
        );
        assert!(
            disabled.contains("xwayland-xdg-shell.service"),
            "xwayland-xdg-shell.service must be disabled by default when wprsd manages XWayland.",
        );
        let xwayland_unit = read_repo_file("xwayland-xdg-shell.service");
        assert!(
            xwayland_unit.contains("ExecStart=/usr/bin/xwayland-xdg-shell --auto-reconnect\n"),
            "xwayland-xdg-shell.service must rely on dynamic display selection rather than hardcoded --display 100.",
        );
        assert!(
            !xwayland_unit.contains("--display 100"),
            "xwayland-xdg-shell.service must not hardcode --display 100.",
        );
        assert!(
            disabled.contains("wprs-tray.service"),
            "wprs-tray.service must be disabled by default.",
        );
        let tray_unit = read_repo_file("wprs-tray.service");
        assert!(
            tray_unit.contains("After=graphical-session.target dbus.socket")
                && tray_unit.contains("Wants=dbus.socket"),
            "wprs-tray.service must order after and want dbus.socket.",
        );
        assert!(
            disabled.contains("wprs-shadow.service"),
            "wprs-shadow.service must be disabled by default.",
        );
        let shadow_unit = read_repo_file("wprs-shadow.service");
        assert!(
            shadow_unit.contains("Requires=wprsd.service")
                && shadow_unit.contains("After=graphical-session.target dbus.socket wprsd.service")
                && shadow_unit.contains("PartOf=graphical-session.target wprsd.service")
                && shadow_unit.contains("Wants=dbus.socket")
                && shadow_unit.contains("ExecStart=/usr/bin/wprs-shadow --no-interactive\n"),
            "wprs-shadow.service must require wprsd.service, order after graphical-session.target/dbus.socket/wprsd.service, and run --no-interactive.",
        );
    }

    #[test]
    fn test_debian_rules_control_pkgbuild_and_dockerfile_invariants() {
        let rules = read_repo_file("debian/rules");
        assert!(
            rules.contains(
                "\tcargo build -p wprs-replay -p wprs-shadow -p wprsc -p wprsd -p xwayland-xdg-shell --locked --profile=release-lto --bins"
            ),
            "debian/rules must build only the packaged workspace crates with --locked --profile=release-lto --bins.",
        );
        assert!(
            rules.contains("override_dh_auto_clean:\n\trm -rf target"),
            "debian/rules must clean target/ in override_dh_auto_clean.",
        );
        assert!(
            rules.contains("export CARGO_TARGET_DIR := $(CURDIR)/target"),
            "debian/rules must share $(CURDIR)/target across companion builds.",
        );
        assert!(
            rules.contains(
                "override_dh_installsystemd:\n\tdh_installsystemd --no-enable --no-start"
            ),
            "debian/rules must pass --no-enable --no-start to dh_installsystemd.",
        );
        assert!(
            rules.contains("override_dh_installsystemduser:\n\tdh_installsystemduser --no-enable"),
            "debian/rules must pass --no-enable to dh_installsystemduser.",
        );
        assert!(
            rules.contains("override_dh_dwz:"),
            "debian/rules must skip dh_dwz to preserve Rust inlined backtrace frames.",
        );
        assert!(
            rules.contains("objcopy --compress-debug-sections=zlib"),
            "debian/rules must compress DWARF sections instead of stripping symbols.",
        );

        let control = read_repo_file("debian/control");
        let arch_tokens: BTreeSet<&str> = control_field(&control, "Architecture:")
            .split_whitespace()
            .collect();
        assert_eq!(
            arch_tokens,
            BTreeSet::from(["amd64", "arm64"]),
            "debian/control Architecture must target amd64 and arm64.",
        );
        let build_depends = control_field(&control, "Build-Depends:");
        assert!(
            build_depends.contains("nasm [amd64]"),
            "debian/control Build-Depends must scope nasm to [amd64].",
        );
        let depends: BTreeSet<&str> = control_field(&control, "Depends:")
            .split(',')
            .map(str::trim)
            .collect();
        assert!(
            depends.contains("python3"),
            "debian/control Depends must include python3 for /usr/bin/wprs.",
        );
        let recommends: BTreeSet<&str> = control_field(&control, "Recommends:")
            .split(',')
            .map(str::trim)
            .collect();
        assert!(
            recommends.contains("xwayland") && recommends.contains("xdg-utils"),
            "debian/control Recommends must include xwayland and xdg-utils.",
        );

        let pkgbuild = read_repo_file("PKGBUILD");
        assert!(
            pkgbuild.contains("options=(!strip)"),
            "PKGBUILD must set options=(!strip) to preserve panic backtrace symbols.",
        );
        assert!(
            pkgbuild.contains(
                "cargo build -p wprs-replay -p wprs-shadow -p wprsc -p wprsd -p xwayland-xdg-shell --frozen --profile=release-lto --bins"
            ),
            "PKGBUILD must build only the packaged workspace crates with --frozen --profile=release-lto --bins.",
        );
        assert!(
            pkgbuild.contains("objcopy --compress-debug-sections=zlib"),
            "PKGBUILD must compress DWARF sections with zlib.",
        );
        for companion in ["audiofwd", "fidofwd", "shellfwd"] {
            assert!(
                rules.contains(&format!(
                    "\tcargo build --manifest-path {companion}/Cargo.toml --locked --release --bins"
                )),
                "debian/rules must build companion {companion} with --locked --release --bins.",
            );
            assert!(
                pkgbuild.contains(&format!(
                    "cargo fetch --manifest-path {companion}/Cargo.toml --locked --target \"$host\""
                )),
                "PKGBUILD must fetch companion {companion} with --locked in prepare().",
            );
            assert!(
                pkgbuild.contains(&format!(
                    "cargo build --manifest-path {companion}/Cargo.toml --frozen --release --bins"
                )),
                "PKGBUILD must build companion {companion} with --frozen --release --bins.",
            );
        }

        let dockerfile = read_repo_file("Dockerfile");
        assert!(
            dockerfile.contains("--no-install-recommends"),
            "Dockerfile must pass --no-install-recommends to apt-get install.",
        );
        assert!(
            dockerfile.contains("build-essential"),
            "Dockerfile must install build-essential.",
        );
        assert!(
            dockerfile.contains("x86_64-unknown-linux-gnu")
                && dockerfile.contains("aarch64-unknown-linux-gnu"),
            "Dockerfile must support both amd64 and arm64 rustup-init downloads.",
        );
        let dpkg_line = dockerfile
            .lines()
            .find(|line| line.contains("dpkg-buildpackage"))
            .expect("Dockerfile must invoke dpkg-buildpackage.");
        assert!(
            !dpkg_line.split_whitespace().any(|tok| tok == "-d"),
            "Dockerfile must not pass -d to dpkg-buildpackage.",
        );
    }
}

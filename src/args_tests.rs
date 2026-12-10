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
        framerate: u32 = 60 => crate::args::framerate(),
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
fn test_resolve_config_file_dir_xdg_and_fallbacks() {
    let home = || Some(PathBuf::from("/home/user"));

    // Valid absolute XDG_CONFIG_HOME is used directly without evaluating home_dir.
    assert_eq!(
        resolve_config_file_dir(Some(Path::new("/custom/config")), || {
            panic!("home_dir should not be called when XDG_CONFIG_HOME is valid")
        }),
        PathBuf::from("/custom/config/wprs"),
    );

    // Unset, empty, or relative XDG_CONFIG_HOME falls back to $HOME/.config/wprs.
    for xdg in [
        None,
        Some(Path::new("")),
        Some(Path::new("relative/config")),
    ] {
        assert_eq!(
            resolve_config_file_dir(xdg, home),
            PathBuf::from("/home/user/.config/wprs"),
        );
    }

    // Missing, empty, or relative home_dir falls back to /etc/wprs.
    for bad_home in [
        None,
        Some(PathBuf::from("")),
        Some(PathBuf::from("relative/home")),
    ] {
        assert_eq!(
            resolve_config_file_dir(Some(Path::new("")), || bad_home),
            PathBuf::from("/etc/wprs"),
        );
    }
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

    // 1. Missing config file (including a non-directory parent like `HOME=/dev/null`)
    //    returns defaults (`Ok(None)` from `read_from_file`).
    let not_a_dir = tmp_dir.join("not_a_dir");
    fs::write(&not_a_dir, "").unwrap();
    let not_a_dir_config = not_a_dir.join("wprs.ron");
    let not_a_dir_cli = OptionalTestBinConfig {
        config_file: Some(not_a_dir_config),
        ..Default::default()
    };
    assert_eq!(not_a_dir_cli.read_from_file().unwrap(), None);
    assert_eq!(
        resolve_config::<TestBinConfig, _>(not_a_dir_cli).unwrap(),
        TestBinConfig::default(),
    );

    let missing_path = tmp_dir.join("missing.ron");
    let missing_cli = OptionalTestBinConfig {
        config_file: Some(missing_path),
        ..Default::default()
    };
    assert_eq!(missing_cli.read_from_file().unwrap(), None);
    let resolved_missing = resolve_config::<TestBinConfig, _>(missing_cli).unwrap();
    assert_eq!(resolved_missing.framerate, 60);
    assert_eq!(resolved_missing.title_prefix, "");

    // 2. Other I/O errors return `Err` with the file path instead of panicking.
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
    assert_eq!(resolved.framerate, 120);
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
    let rt_resolved = resolve_config::<TestBinConfig, _>(rt_cli).unwrap();
    assert_eq!(rt_resolved, default_cfg);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_ron_rejects_unknown_and_cli_only_fields() {
    crate::define_bin_config! {
        bin_name = "cli-only-test",
        config = struct CliOnlyFieldConfig,
        optional = struct OptionalCliOnlyFieldConfig,
        common_vis = ,
        fields = {
            #[serde(skip)]
            cli_only: bool = false => bpaf::long("cli-only").argument::<bool>("BOOL").optional(),
        }
    }

    static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);
    let tmp_dir = env::temp_dir().join(format!(
        "wprs_args_reject_test_{}_{}",
        process::id(),
        NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&tmp_dir).unwrap();

    for (file_name, contents) in [
        ("unknown_key.ron", "(framrate: 120)"),
        (
            "config_file_in_ron.ron",
            "(config_file: \"/tmp/other.ron\")",
        ),
        (
            "print_default_in_ron.ron",
            "(print_default_config_and_exit: true)",
        ),
    ] {
        let path = tmp_dir.join(file_name);
        fs::write(&path, contents).unwrap();
        let cli = OptionalTestBinConfig {
            config_file: Some(path),
            ..Default::default()
        };
        let err = resolve_config::<TestBinConfig, _>(cli).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains(file_name),
            "Expected path {file_name} in error: {msg}"
        );
    }

    // Custom `#[serde(skip)]` fields are omitted from serialized default RON
    // and rejected when present in a RON file.
    let printed = ron::ser::to_string_pretty(
        &CliOnlyFieldConfig::default(),
        ron::ser::PrettyConfig::default(),
    )
    .unwrap();
    assert!(
        !printed.contains("cli_only"),
        "CLI-only field must not be serialized in default RON: {printed}"
    );
    let cli_only_ron = tmp_dir.join("cli_only.ron");
    fs::write(&cli_only_ron, "(cli_only: true)").unwrap();
    let cli_only_err = resolve_config::<CliOnlyFieldConfig, _>(OptionalCliOnlyFieldConfig {
        config_file: Some(cli_only_ron),
        ..Default::default()
    })
    .unwrap_err();
    let cli_only_msg = format!("{cli_only_err:#}");
    assert!(
        cli_only_msg.contains("cli_only.ron"),
        "Expected path in CLI-only field error: {cli_only_msg}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

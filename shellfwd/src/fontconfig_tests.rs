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
#[cfg(not(miri))]
use std::os::unix::fs::MetadataExt;
#[cfg(not(miri))]
use std::os::unix::fs::PermissionsExt;
#[cfg(not(miri))]
use std::os::unix::fs::symlink;
#[cfg(not(miri))]
use std::process::Command;

use super::*;

#[test]
fn resolve_fontconfig_properties_covers_all_closed_enums_and_lcdfilter_derivation() {
    assert!(resolve_fontconfig_properties(&AppearanceSettings::default()).is_empty());

    // RGBA antialiasing derives lcddefault and defaults rgba to rgb.
    let rgba_default = resolve_fontconfig_properties(&AppearanceSettings {
        font_hinting: Some(FontHinting::Slight),
        font_antialiasing: Some(FontAntialiasing::Rgba),
        ..AppearanceSettings::default()
    });
    assert_eq!(
        rgba_default,
        FontconfigProperties {
            antialias: Some(true),
            hinting: Some(true),
            hintstyle: Some("hintslight"),
            rgba: Some("rgb"),
            lcdfilter: Some("lcddefault"),
        },
    );

    // Explicit rgba order and lcdfilter override derived defaults.
    let rgba_custom = resolve_fontconfig_properties(&AppearanceSettings {
        font_hinting: Some(FontHinting::Full),
        font_antialiasing: Some(FontAntialiasing::Rgba),
        font_rgba_order: Some(FontRgbaOrder::Vrgb),
        lcdfilter: Some(FontLcdFilter::Light),
        ..AppearanceSettings::default()
    });
    assert_eq!(
        rgba_custom,
        FontconfigProperties {
            antialias: Some(true),
            hinting: Some(true),
            hintstyle: Some("hintfull"),
            rgba: Some("vrgb"),
            lcdfilter: Some("lcdlight"),
        },
    );

    // Grayscale forces rgba=none and derives lcdnone even if font_rgba_order is set.
    let grayscale = resolve_fontconfig_properties(&AppearanceSettings {
        font_hinting: Some(FontHinting::None),
        font_antialiasing: Some(FontAntialiasing::Grayscale),
        font_rgba_order: Some(FontRgbaOrder::Bgr),
        ..AppearanceSettings::default()
    });
    assert_eq!(
        grayscale,
        FontconfigProperties {
            antialias: Some(true),
            hinting: Some(false),
            hintstyle: Some("hintnone"),
            rgba: Some("none"),
            lcdfilter: Some("lcdnone"),
        },
    );

    // Disabled antialiasing sets antialias=false, rgba=none, lcdnone.
    let no_aa = resolve_fontconfig_properties(&AppearanceSettings {
        font_hinting: Some(FontHinting::Medium),
        font_antialiasing: Some(FontAntialiasing::None),
        ..AppearanceSettings::default()
    });
    assert_eq!(
        no_aa,
        FontconfigProperties {
            antialias: Some(false),
            hinting: Some(true),
            hintstyle: Some("hintmedium"),
            rgba: Some("none"),
            lcdfilter: Some("lcdnone"),
        },
    );
}

#[test]
fn render_fontconfig_overlay_xml_passthrough_and_overrides_are_closed_and_dtd_valid() {
    let passthrough = render_fontconfig_overlay_xml(&AppearanceSettings {
        font_name: Some("<evil-font>&\"'>".to_string()),
        ..AppearanceSettings::default()
    });
    assert!(passthrough.starts_with("<?xml version=\"1.0\"?>\n"));
    assert!(passthrough.contains("<!DOCTYPE fontconfig SYSTEM \"urn:fontconfig:fonts.dtd\">"));
    assert!(
        passthrough.contains("<include ignore_missing=\"yes\">/etc/fonts/fonts.conf</include>")
    );
    assert!(passthrough.contains(
        "<include ignore_missing=\"yes\" prefix=\"xdg\">fontconfig/fonts.conf</include>"
    ));
    assert!(!passthrough.contains("<match"));
    // Unrelated arbitrary string fields never enter the generated XML.
    assert!(!passthrough.contains("evil-font"));

    let rendered = render_fontconfig_overlay_xml(&AppearanceSettings {
        font_hinting: Some(FontHinting::Slight),
        font_antialiasing: Some(FontAntialiasing::Rgba),
        font_rgba_order: Some(FontRgbaOrder::Bgr),
        lcdfilter: Some(FontLcdFilter::Legacy),
        ..AppearanceSettings::default()
    });
    assert!(rendered.contains("<match target=\"pattern\">"));
    assert!(rendered.contains("<match target=\"font\">"));
    assert!(rendered.contains("<edit name=\"antialias\" mode=\"assign\"><bool>true</bool></edit>"));
    assert!(rendered.contains("<edit name=\"hinting\" mode=\"assign\"><bool>true</bool></edit>"));
    assert!(
        rendered
            .contains("<edit name=\"hintstyle\" mode=\"assign\"><const>hintslight</const></edit>")
    );
    assert!(rendered.contains("<edit name=\"rgba\" mode=\"assign\"><const>bgr</const></edit>"));
    assert!(
        rendered
            .contains("<edit name=\"lcdfilter\" mode=\"assign\"><const>lcdlegacy</const></edit>")
    );
    // Includes must appear before <match> overrides so synced values win.
    let include_pos = rendered.find("fontconfig/fonts.conf").unwrap();
    let match_pos = rendered.find("<match target=\"pattern\">").unwrap();
    assert!(include_pos < match_pos);
}

#[test]
fn validate_fontconfig_overlay_path_rejects_unsafe_and_user_fonts_conf() {
    let xdg = Some(OsStr::new("/home/alice/.xdg-config"));
    let home = Some(OsStr::new("/home/alice"));

    assert!(
        validate_fontconfig_overlay_path_with_env(
            Path::new("/run/user/1000/wprs/fonts.conf"),
            xdg,
            home,
        )
        .is_ok()
    );

    for bad in [
        "",
        "relative/fonts.conf",
        "/fonts.conf",
        "/run/user/1000/../etc/fonts.conf",
        "/run/user/1000/bad\nfonts.conf",
        "/home/alice/.config/fontconfig/fonts.conf",
        "/home/alice/.config/./fontconfig/fonts.conf",
        "/home/alice/.xdg-config/fontconfig/fonts.conf",
    ] {
        assert!(
            validate_fontconfig_overlay_path_with_env(Path::new(bad), xdg, home).is_err(),
            "expected rejection for path {bad:?}",
        );
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn fontconfig_overlay_writer_atomic_write_update_idempotent_and_rejects_symlinks() {
    #[cfg(not(miri))]
    {
        let root = env::temp_dir().join(format!(
            "shellfwd_fc_writer_{}_{}",
            process::id(),
            NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        let session_dir = root.join("session");
        fs::create_dir_all(&session_dir).unwrap();
        fs::set_permissions(&session_dir, fs::Permissions::from_mode(0o755)).unwrap();

        let overlay_path = session_dir.join("fonts.conf");
        let mut writer = FontconfigOverlayWriter::new(overlay_path.clone()).unwrap();

        // Parent dir was tightened to 0700 and initial passthrough file exists with mode 0600.
        let dir_mode = fs::metadata(&session_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        let meta1 = fs::metadata(&overlay_path).unwrap();
        assert_eq!(meta1.permissions().mode() & 0o777, 0o600);
        let initial_xml = fs::read_to_string(&overlay_path).unwrap();
        assert!(!initial_xml.contains("<match"));

        // Repeating default settings is a no-op (no unnecessary rewrite).
        assert!(
            !writer
                .apply_settings(&AppearanceSettings::default())
                .unwrap()
        );
        assert_eq!(fs::metadata(&overlay_path).unwrap().ino(), meta1.ino());

        // Applying synced font settings atomically replaces the file (new inode, no leftover .tmp).
        let synced = AppearanceSettings {
            font_hinting: Some(FontHinting::Slight),
            font_antialiasing: Some(FontAntialiasing::Rgba),
            font_rgba_order: Some(FontRgbaOrder::Rgb),
            ..AppearanceSettings::default()
        };
        assert!(writer.apply_settings(&synced).unwrap());
        let meta2 = fs::metadata(&overlay_path).unwrap();
        assert_ne!(meta2.ino(), meta1.ino());
        let updated_xml = fs::read_to_string(&overlay_path).unwrap();
        assert!(updated_xml.contains("<const>hintslight</const>"));
        assert!(updated_xml.contains("<const>lcddefault</const>"));

        let entries: Vec<_> = fs::read_dir(&session_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![OsStr::new("fonts.conf")]);

        // Rejects symlink target.
        let symlink_target = session_dir.join("symlink-fonts.conf");
        symlink(&overlay_path, &symlink_target).unwrap();
        assert!(FontconfigOverlayWriter::new(symlink_target).is_err());

        // Rejects symlink parent directory.
        let symlink_dir = root.join("symlink-session");
        symlink(&session_dir, &symlink_dir).unwrap();
        assert!(FontconfigOverlayWriter::new(symlink_dir.join("fonts.conf")).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn fontconfig_overlay_overrides_user_fonts_conf_under_fc_match() {
    #[cfg(not(miri))]
    {
        if !Path::new("/usr/bin/fc-match").is_file() {
            return;
        }
        let root = env::temp_dir().join(format!(
            "shellfwd_fc_match_{}_{}",
            process::id(),
            NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        let xdg_cfg = root.join("xdg_config");
        let user_fc_dir = xdg_cfg.join("fontconfig");
        let session_dir = root.join("session");
        fs::create_dir_all(&user_fc_dir).unwrap();
        fs::create_dir_all(&session_dir).unwrap();

        // Write a conflicting persistent user fonts.conf; our overlay must
        // override it without modifying it.
        let user_fonts_conf = user_fc_dir.join("fonts.conf");
        let user_xml = "\
<?xml version=\"1.0\"?>
<!DOCTYPE fontconfig SYSTEM \"urn:fontconfig:fonts.dtd\">
<fontconfig>
  <match target=\"font\">
    <edit name=\"antialias\" mode=\"assign\"><bool>false</bool></edit>
    <edit name=\"hinting\" mode=\"assign\"><bool>true</bool></edit>
    <edit name=\"hintstyle\" mode=\"assign\"><const>hintfull</const></edit>
    <edit name=\"rgba\" mode=\"assign\"><const>bgr</const></edit>
    <edit name=\"lcdfilter\" mode=\"assign\"><const>lcdlegacy</const></edit>
  </match>
</fontconfig>
";
        fs::write(&user_fonts_conf, user_xml).unwrap();

        let overlay_path = session_dir.join("fonts.conf");
        let mut writer = FontconfigOverlayWriter::new(overlay_path.clone()).unwrap();
        let query_fc = || -> String {
            let output = Command::new("/usr/bin/fc-match")
                .env("FONTCONFIG_FILE", &overlay_path)
                .env("XDG_CONFIG_HOME", &xdg_cfg)
                .args([
                    "-f",
                    "aa=%{antialias} hint=%{hinting} style=%{hintstyle} rgba=%{rgba} lcd=%{lcdfilter}\n",
                    "sans-serif",
                ])
                .output()
                .expect("run fc-match");
            assert!(
                output.status.success(),
                "fc-match failed: {}",
                String::from_utf8_lossy(&output.stderr),
            );
            assert!(
                output.stderr.is_empty(),
                "fc-match emitted Fontconfig stderr warnings: {}",
                String::from_utf8_lossy(&output.stderr),
            );
            String::from_utf8(output.stdout).unwrap()
        };

        // 1. Passthrough preserves user fonts.conf values (aa=False, hintfull=3, bgr=2, lcdlegacy=3).
        let passthrough_out = query_fc();
        assert_eq!(
            passthrough_out.trim(),
            "aa=False hint=True style=3 rgba=2 lcd=3",
        );

        // 2. Synced RGBA + slight hinting overrides user fonts.conf (aa=True, hintslight=1, rgb=1, lcddefault=1).
        writer
            .apply_settings(&AppearanceSettings {
                font_hinting: Some(FontHinting::Slight),
                font_antialiasing: Some(FontAntialiasing::Rgba),
                font_rgba_order: Some(FontRgbaOrder::Rgb),
                ..AppearanceSettings::default()
            })
            .unwrap();
        let rgba_out = query_fc();
        assert_eq!(rgba_out.trim(), "aa=True hint=True style=1 rgba=1 lcd=1");

        // 3. Live switch to Grayscale + no hinting updates overlay atomically (aa=True, hint=False, hintnone=0, rgba=none(5), lcdnone=0).
        writer
            .apply_settings(&AppearanceSettings {
                font_hinting: Some(FontHinting::None),
                font_antialiasing: Some(FontAntialiasing::Grayscale),
                ..AppearanceSettings::default()
            })
            .unwrap();
        let gray_out = query_fc();
        assert_eq!(gray_out.trim(), "aa=True hint=False style=0 rgba=5 lcd=0");

        // Persistent user fonts.conf was never modified.
        assert_eq!(fs::read_to_string(&user_fonts_conf).unwrap(), user_xml);

        let _ = fs::remove_dir_all(&root);
    }
}

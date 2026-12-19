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

use super::*;

#[test]
fn test_xsettings_store_binary_encoding_endianness_and_serial_bump() {
    let mut store = XSettingsStore::default();
    assert_eq!(store.serial(), 0);
    assert_eq!(
        store.encode(XSettingsByteOrder::LsbFirst),
        vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        store.encode(XSettingsByteOrder::MsbFirst),
        vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );

    // Insert Integer, String (requiring 1 pad byte for "rgb"), and Color in
    // unsorted input order; encoding must be sorted by key.
    assert!(store.sync_entries(&[
        ("Xft/RGBA", Some(XSettingsValue::String("rgb".to_string()))),
        ("Xft/DPI", Some(XSettingsValue::Integer(122_880))),
        (
            "Net/Color",
            Some(XSettingsValue::Color([0x0102, 0x0304, 0x0506, 0x0708])),
        ),
    ]));
    assert_eq!(store.serial(), 1);

    // Re-syncing identical values must be a no-op (no serial bump).
    assert!(!store.sync_entries(&[
        ("Xft/DPI", Some(XSettingsValue::Integer(122_880))),
        ("Xft/RGBA", Some(XSettingsValue::String("rgb".to_string()))),
    ]));
    assert_eq!(store.serial(), 1);

    // Update only `Xft/DPI` and remove `Net/Color`: serial bumps to 2 while
    // `Xft/RGBA` preserves `last_change_serial == 1`.
    assert!(store.sync_entries(&[
        ("Xft/DPI", Some(XSettingsValue::Integer(196_608))),
        ("Net/Color", None),
    ]));
    assert_eq!(store.serial(), 2);

    let lsb = store.encode(XSettingsByteOrder::LsbFirst);
    let mut expected_lsb = Vec::new();
    expected_lsb.extend_from_slice(&[0, 0, 0, 0]);
    expected_lsb.extend_from_slice(&2u32.to_le_bytes()); // serial
    expected_lsb.extend_from_slice(&2u32.to_le_bytes()); // count
    // 1. "Xft/DPI" (len 7 -> 1 pad byte), Integer 196608, changed at serial 2.
    expected_lsb.extend_from_slice(&[0, 0]);
    expected_lsb.extend_from_slice(&7u16.to_le_bytes());
    expected_lsb.extend_from_slice(b"Xft/DPI\0");
    expected_lsb.extend_from_slice(&2u32.to_le_bytes());
    expected_lsb.extend_from_slice(&196_608i32.to_le_bytes());
    // 2. "Xft/RGBA" (len 8 -> 0 pad bytes), String "rgb" (len 3 -> 1 pad), changed at serial 1.
    expected_lsb.extend_from_slice(&[1, 0]);
    expected_lsb.extend_from_slice(&8u16.to_le_bytes());
    expected_lsb.extend_from_slice(b"Xft/RGBA");
    expected_lsb.extend_from_slice(&1u32.to_le_bytes());
    expected_lsb.extend_from_slice(&3u32.to_le_bytes());
    expected_lsb.extend_from_slice(b"rgb\0");
    assert_eq!(lsb, expected_lsb);

    let msb = store.encode(XSettingsByteOrder::MsbFirst);
    let mut expected_msb = Vec::new();
    expected_msb.extend_from_slice(&[1, 0, 0, 0]);
    expected_msb.extend_from_slice(&2u32.to_be_bytes());
    expected_msb.extend_from_slice(&2u32.to_be_bytes());
    expected_msb.extend_from_slice(&[0, 0]);
    expected_msb.extend_from_slice(&7u16.to_be_bytes());
    expected_msb.extend_from_slice(b"Xft/DPI\0");
    expected_msb.extend_from_slice(&2u32.to_be_bytes());
    expected_msb.extend_from_slice(&196_608i32.to_be_bytes());
    expected_msb.extend_from_slice(&[1, 0]);
    expected_msb.extend_from_slice(&8u16.to_be_bytes());
    expected_msb.extend_from_slice(b"Xft/RGBA");
    expected_msb.extend_from_slice(&1u32.to_be_bytes());
    expected_msb.extend_from_slice(&3u32.to_be_bytes());
    expected_msb.extend_from_slice(b"rgb\0");
    assert_eq!(msb, expected_msb);

    assert_eq!(
        XSettingsByteOrder::from_image_order(ImageOrder::LSB_FIRST),
        XSettingsByteOrder::LsbFirst
    );
    assert_eq!(
        XSettingsByteOrder::from_image_order(ImageOrder::MSB_FIRST),
        XSettingsByteOrder::MsbFirst
    );
}

#[test]
fn test_xsettings_color_encoding() {
    let mut store = XSettingsStore::default();
    assert!(store.sync_entries(&[(
        "A/Bg",
        Some(XSettingsValue::Color([0x1122, 0x3344, 0x5566, 0xFFFF])),
    )]));
    let msb = store.encode(XSettingsByteOrder::MsbFirst);
    // Header (12) + type/pad/len (4) + "A/Bg" (4) + serial (4) + color (8) = 32.
    assert_eq!(msb.len(), 32);
    assert_eq!(msb[12], 2);
    assert_eq!(
        &msb[24..32],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0xFF, 0xFF]
    );
}

#[test]
fn test_portal_font_settings_resolution_and_dpi() {
    // Empty portal settings leave optional font keys unset and set DPI from scale.
    let empty = XftSettings::resolve(&PortalFontSettings::default(), 1.25);
    assert_eq!(empty.antialias, None);
    assert_eq!(empty.hinting, None);
    assert_eq!(empty.hintstyle, None);
    assert_eq!(empty.rgba, None);
    assert_eq!(empty.lcdfilter, None);
    assert_eq!(empty.dpi, 120.0);
    assert_eq!(empty.dpi_1024, 122_880);

    // Grayscale forces rgba=none and derives lcdnone when lcdfilter is unset.
    let gray = XftSettings::resolve(
        &PortalFontSettings {
            font_hinting: FontHinting::from_portal_str("slight"),
            font_antialiasing: FontAntialiasing::from_portal_str("grayscale"),
            font_rgba_order: FontRgbaOrder::from_portal_str("bgr"),
            lcdfilter: None,
            text_scaling_factor: Some(1.5),
        },
        1.0,
    );
    assert_eq!(gray.antialias, Some(true));
    assert_eq!(gray.hinting, Some(true));
    assert_eq!(gray.hintstyle, Some("hintslight"));
    assert_eq!(gray.rgba, Some("none"));
    assert_eq!(gray.lcdfilter, Some("lcdnone"));
    assert_eq!(gray.dpi, 144.0);
    assert_eq!(gray.dpi_1024, 147_456);

    // RGBA uses font_rgba_order (default rgb) and derives lcddefault.
    let rgba = XftSettings::resolve(
        &PortalFontSettings {
            font_hinting: FontHinting::from_portal_str("none"),
            font_antialiasing: FontAntialiasing::from_portal_str("rgba"),
            font_rgba_order: FontRgbaOrder::from_portal_str("vbgr"),
            lcdfilter: None,
            text_scaling_factor: None,
        },
        2.0,
    );
    assert_eq!(rgba.antialias, Some(true));
    assert_eq!(rgba.hinting, Some(false));
    assert_eq!(rgba.hintstyle, Some("hintnone"));
    assert_eq!(rgba.rgba, Some("vbgr"));
    assert_eq!(rgba.lcdfilter, Some("lcddefault"));
    assert_eq!(rgba.dpi_1024, 196_608);

    // Explicit lcdfilter overrides derived lcdfilter.
    let explicit_lcd = XftSettings::resolve(
        &PortalFontSettings {
            font_antialiasing: Some(FontAntialiasing::Rgba),
            lcdfilter: FontLcdFilter::from_portal_str("light"),
            ..PortalFontSettings::default()
        },
        1.0,
    );
    assert_eq!(explicit_lcd.rgba, Some("rgb"));
    assert_eq!(explicit_lcd.lcdfilter, Some("lcdlight"));

    // Antialiasing::None disables antialiasing and forces rgba=none/lcdnone.
    let none = XftSettings::resolve(
        &PortalFontSettings {
            font_antialiasing: Some(FontAntialiasing::None),
            font_hinting: FontHinting::from_portal_str("full"),
            ..PortalFontSettings::default()
        },
        1.0,
    );
    assert_eq!(none.antialias, Some(false));
    assert_eq!(none.hintstyle, Some("hintfull"));
    assert_eq!(none.rgba, Some("none"));
    assert_eq!(none.lcdfilter, Some("lcdnone"));
}

#[test]
fn test_merge_resource_manager_preserves_and_escapes() {
    let existing = "! Xft comment\n# alt comment\n\nXTerm*background:\tblack\nXft.dpi:\t96\nXft.dpi:\t144\nXft.rgba: bgr\n";
    let merged = merge_resource_manager(
        existing,
        &[
            ("Xft.dpi", "120"),
            ("Xft.rgba", "rgb"),
            ("Xft.hintstyle", "hintslight\r\nEvil: 1\0\\x"),
        ],
    );
    assert_eq!(
        merged,
        "! Xft comment\n# alt comment\n\nXTerm*background:\tblack\nXft.dpi:\t120\nXft.rgba:\trgb\nXft.hintstyle:\thintslightEvil: 1\\\\x\n"
    );
    assert_eq!(merge_resource_manager("", &[]), "");
}

#[cfg(feature = "dbus")]
#[test]
fn test_parse_portal_setting_changed_and_double_boxed_variant() {
    use zbus::OwnedVariant;
    use zbus::Variant;
    use zbus::message::Message;

    let mut settings = PortalFontSettings::default();
    let double_boxed = Variant::Variant(Box::new(Variant::from("medium")));
    assert!(dbus_impl::apply_portal_variant(
        &mut settings,
        "font-hinting",
        &double_boxed
    ));
    assert_eq!(settings.font_hinting, Some(FontHinting::Medium));

    // Out-of-range and NaN scaling factors are ignored cleanly.
    assert!(!dbus_impl::apply_portal_variant(
        &mut settings,
        "text-scaling-factor",
        &Variant::F64(f64::NAN)
    ));
    assert!(!dbus_impl::apply_portal_variant(
        &mut settings,
        "text-scaling-factor",
        &Variant::F64(99.0)
    ));
    assert!(dbus_impl::apply_portal_variant(
        &mut settings,
        "text-scaling-factor",
        &Variant::F64(1.25)
    ));
    assert_eq!(settings.text_scaling_factor, Some(1.25));

    let msg = Message::signal(
        dbus_impl::PORTAL_PATH,
        dbus_impl::PORTAL_SETTINGS_IFACE,
        "SettingChanged",
    )
    .build(&(
        dbus_impl::GNOME_INTERFACE_NS,
        "font-antialiasing",
        OwnedVariant::try_from(Variant::from("rgba")).unwrap(),
    ))
    .unwrap();
    match dbus_impl::parse_portal_signal(&msg) {
        Some(dbus_impl::PortalSignal::SettingChanged { key, value }) => {
            assert_eq!(key, "font-antialiasing");
            assert!(dbus_impl::apply_portal_variant(&mut settings, &key, &value));
            assert_eq!(settings.font_antialiasing, Some(FontAntialiasing::Rgba));
        },
        other => panic!("Expected SettingChanged, got {other:?}"),
    }

    // Unrelated namespace is ignored.
    let unrelated = Message::signal(
        dbus_impl::PORTAL_PATH,
        dbus_impl::PORTAL_SETTINGS_IFACE,
        "SettingChanged",
    )
    .build(&(
        "org.freedesktop.appearance",
        "font-antialiasing",
        OwnedVariant::try_from(Variant::from("none")).unwrap(),
    ))
    .unwrap();
    assert!(dbus_impl::parse_portal_signal(&unrelated).is_none());
}

#[cfg(not(miri))]
#[test]
fn test_xsettings_publisher_live_xwayland_roundtrip() {
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::process;
    use std::time::Duration;
    use std::time::Instant;

    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;

    use crate::xwayland_xdg_shell::WprsState;
    use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
    use crate::xwayland_xdg_shell::compositor::XauthorityFile;
    use crate::xwayland_xdg_shell::compositor::XwaylandOptions;

    if !Path::new("/usr/bin/Xwayland").exists() {
        return;
    }
    let tmp_dir = env::temp_dir().join(format!("wprs-xsettings-test-{}", process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let xauth = XauthorityFile::create_in(&tmp_dir).unwrap();
    let cookie = xauth.cookie();

    let mut event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsState> = Display::new().unwrap();
    let mut state = WprsState::new_detached_with_xauth(
        display.handle(),
        event_loop.handle(),
        DecorationBehavior::Auto,
        XwaylandOptions {
            display: None,
            env: Vec::<(&str, &str)>::new(),
            listen_fds: Vec::new(),
        },
        Some(xauth),
    )
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    while state.compositor_state.x11_display_number.is_none() {
        assert!(Instant::now() < deadline, "Timed out waiting for Xwayland.");
        display.dispatch_clients(&mut state).unwrap();
        event_loop
            .dispatch(Some(Duration::from_millis(10)), &mut state)
            .unwrap();
        display.flush_clients().unwrap();
    }
    let dpy = state.compositor_state.x11_display_number.unwrap();
    let (conn, screen_num) = connect_x11_display(dpy, Some(cookie)).unwrap();
    let root = conn.setup().roots[screen_num].root;
    let atoms = XSettingsAtoms::new(&conn).unwrap().reply().unwrap();

    // Seed an unrelated user property in RESOURCE_MANAGER and sync with the X
    // server before `sync_xsettings` reads it on its separate connection.
    conn.change_property8(
        PropMode::REPLACE,
        root,
        atoms.RESOURCE_MANAGER,
        AtomEnum::STRING,
        b"XTerm*faceName:\tmonospace\nXft.dpi:\t96\n",
    )
    .unwrap();
    conn.get_input_focus().unwrap().reply().unwrap();

    state.portal_font_settings = PortalFontSettings {
        font_hinting: Some(FontHinting::Slight),
        font_antialiasing: Some(FontAntialiasing::Rgba),
        font_rgba_order: Some(FontRgbaOrder::Rgb),
        lcdfilter: None,
        text_scaling_factor: Some(1.25),
    };
    state.sync_xsettings();

    let publisher_owner = state
        .compositor_state
        .xsettings_publisher
        .as_ref()
        .expect("XSettingsPublisher must be initialized on Xwayland ready.")
        .owner_window();
    let owner = conn
        .get_selection_owner(atoms._XSETTINGS_S0)
        .unwrap()
        .reply()
        .unwrap()
        .owner;
    assert_eq!(owner, publisher_owner);

    let blob = conn
        .get_property(
            false,
            owner,
            atoms._XSETTINGS_SETTINGS,
            atoms._XSETTINGS_SETTINGS,
            0,
            4096,
        )
        .unwrap()
        .reply()
        .unwrap()
        .value;
    let expected_order = XSettingsByteOrder::from_image_order(conn.setup().image_byte_order);
    assert_eq!(blob.first().copied(), Some(expected_order.as_byte()));
    assert!(blob.windows(b"Xft/DPI".len()).any(|w| w == b"Xft/DPI"));
    assert!(
        blob.windows(b"Xft/HintStyle".len())
            .any(|w| w == b"Xft/HintStyle")
    );
    assert!(
        blob.windows(b"Xft/Lcdfilter".len())
            .any(|w| w == b"Xft/Lcdfilter")
    );
    assert!(
        blob.windows(b"hintslight".len())
            .any(|w| w == b"hintslight")
    );
    assert!(
        blob.windows(b"lcddefault".len())
            .any(|w| w == b"lcddefault")
    );

    let rm_bytes = conn
        .get_property(
            false,
            root,
            atoms.RESOURCE_MANAGER,
            AtomEnum::STRING,
            0,
            4096,
        )
        .unwrap()
        .reply()
        .unwrap()
        .value;
    let rm = String::from_utf8_lossy(&rm_bytes);
    assert!(rm.contains("XTerm*faceName:\tmonospace\n"), "rm={rm:?}");
    assert!(rm.contains("Xft.antialias:\t1\n"), "rm={rm:?}");
    assert!(rm.contains("Xft.hinting:\t1\n"), "rm={rm:?}");
    assert!(rm.contains("Xft.hintstyle:\thintslight\n"), "rm={rm:?}");
    assert!(rm.contains("Xft.rgba:\trgb\n"), "rm={rm:?}");
    assert!(rm.contains("Xft.lcdfilter:\tlcddefault\n"), "rm={rm:?}");
    assert!(rm.contains("Xft.dpi:\t120\n"), "rm={rm:?}");

    drop(conn);
    drop(state);
    drop(event_loop);
    let _ = fs::remove_dir_all(&tmp_dir);
}

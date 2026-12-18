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
fn portal_variant_parsers_and_encoders_handle_all_signatures_and_boxing() {
    let single_u32 = portal_value_to_owned(&PortalSettingValue::U32(2));
    assert_eq!(single_u32.value_signature().to_string(), "u");
    assert_eq!(parse_portal_u32(&single_u32), Some(2));

    let double_u32 = double_boxed_u32(1);
    assert_eq!(double_u32.value_signature().to_string(), "v");
    assert!(matches!(
        &*double_u32,
        Value::Value(inner) if matches!(inner.as_ref(), Value::U32(1))
    ));
    assert_eq!(parse_portal_u32(&double_u32), Some(1));

    let single_rgb = portal_value_to_owned(&PortalSettingValue::Rgb([0.25, 0.5, 0.75]));
    assert_eq!(single_rgb.value_signature().to_string(), "(ddd)");
    assert_eq!(parse_portal_rgb(&single_rgb), Some([0.25, 0.5, 0.75]));
    let double_rgb = double_boxed_portal_value(&PortalSettingValue::Rgb([0.1, 0.2, 0.3]));
    assert_eq!(double_rgb.value_signature().to_string(), "v");
    assert_eq!(parse_portal_rgb(&double_rgb), Some([0.1, 0.2, 0.3]));

    let single_f64 = portal_value_to_owned(&PortalSettingValue::F64(1.25));
    assert_eq!(single_f64.value_signature().to_string(), "d");
    assert_eq!(parse_portal_f64(&single_f64), Some(1.25));

    let single_i32 = portal_value_to_owned(&PortalSettingValue::I32(24));
    assert_eq!(single_i32.value_signature().to_string(), "i");
    assert_eq!(parse_portal_i32(&single_i32), Some(24));

    let single_bool = portal_value_to_owned(&PortalSettingValue::Bool(true));
    assert_eq!(single_bool.value_signature().to_string(), "b");
    assert_eq!(parse_portal_bool(&single_bool), Some(true));

    let single_str = portal_value_to_owned(&PortalSettingValue::Str("slight".to_string()));
    assert_eq!(single_str.value_signature().to_string(), "s");
    assert_eq!(parse_portal_str(&single_str), Some("slight"));

    // Type mismatches return None.
    assert_eq!(parse_portal_u32(&single_str), None);
    assert_eq!(parse_portal_rgb(&single_u32), None);
    assert_eq!(parse_portal_f64(&single_i32), None);
    assert_eq!(parse_portal_i32(&single_u32), None);
    assert_eq!(parse_portal_bool(&single_u32), None);
    assert_eq!(parse_portal_str(&single_bool), None);
}

#[test]
fn apply_portal_setting_handles_allowlist_sanitization_and_rejects_unknown_keys() {
    let mut settings = AppearanceSettings::default();

    assert!(apply_portal_setting(
        &mut settings,
        APPEARANCE_NAMESPACE,
        COLOR_SCHEME_KEY,
        &Value::U32(1),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        APPEARANCE_NAMESPACE,
        CONTRAST_KEY,
        &Value::U32(1),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        APPEARANCE_NAMESPACE,
        ACCENT_COLOR_KEY,
        &Value::from((0.2f64, 0.4f64, 0.8f64)),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        APPEARANCE_NAMESPACE,
        REDUCED_MOTION_KEY,
        &Value::U32(1),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        FONT_NAME_KEY,
        &Value::from("Cantarell 11"),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        TEXT_SCALING_FACTOR_KEY,
        &Value::F64(1.5),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        CURSOR_THEME_KEY,
        &Value::from("Adwaita"),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        CURSOR_SIZE_KEY,
        &Value::I32(32),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        ENABLE_ANIMATIONS_KEY,
        &Value::Bool(false),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        OVERLAY_SCROLLING_KEY,
        &Value::Bool(true),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        FONT_HINTING_KEY,
        &Value::from("slight"),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        FONT_ANTIALIASING_KEY,
        &Value::from("rgba"),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        FONT_RGBA_ORDER_KEY,
        &Value::from("bgr"),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        LCDFILTER_KEY,
        &Value::from("lcdlight"),
    ));
    assert!(apply_portal_setting(
        &mut settings,
        GNOME_WM_NAMESPACE,
        BUTTON_LAYOUT_KEY,
        &Value::from("appmenu:close"),
    ));

    assert_eq!(settings.color_scheme, 1);
    assert_eq!(settings.contrast, 1);
    assert_eq!(settings.accent_color, Some([0.2, 0.4, 0.8]));
    assert_eq!(settings.reduced_motion, 1);
    assert_eq!(settings.font_name.as_deref(), Some("Cantarell 11"));
    assert_eq!(settings.text_scaling_factor, Some(1.5));
    assert_eq!(settings.cursor_theme.as_deref(), Some("Adwaita"));
    assert_eq!(settings.cursor_size, Some(32));
    assert_eq!(settings.enable_animations, Some(false));
    assert_eq!(settings.overlay_scrolling, Some(true));
    assert_eq!(settings.font_hinting, Some(FontHinting::Slight));
    assert_eq!(settings.font_antialiasing, Some(FontAntialiasing::Rgba));
    assert_eq!(settings.font_rgba_order, Some(FontRgbaOrder::Bgr));
    assert_eq!(settings.lcdfilter, Some(FontLcdFilter::Light));
    assert_eq!(settings.button_layout.as_deref(), Some("appmenu:close"));

    // Out-of-range accent-color clears accent_color back to None.
    assert!(apply_portal_setting(
        &mut settings,
        APPEARANCE_NAMESPACE,
        ACCENT_COLOR_KEY,
        &Value::from((-1.0f64, -1.0f64, -1.0f64)),
    ));
    assert_eq!(settings.accent_color, None);

    // Un-allowlisted keys and wrong types return false without mutating state.
    assert!(!apply_portal_setting(
        &mut settings,
        GNOME_INTERFACE_NAMESPACE,
        "clock-format",
        &Value::from("24h"),
    ));
    assert!(!apply_portal_setting(
        &mut settings,
        "org.example.other",
        "anything",
        &Value::U32(1),
    ));
    assert!(!apply_portal_setting(
        &mut settings,
        APPEARANCE_NAMESPACE,
        COLOR_SCHEME_KEY,
        &Value::from("dark"),
    ));
}

#[test]
fn read_all_dbus_map_and_settings_error_match_portal_contract() {
    let state = AppearanceState::new(AppearanceSettings {
        color_scheme: ColorScheme::PreferDark.as_u32(),
        contrast: Contrast::High.as_u32(),
        accent_color: Some([0.1, 0.5, 0.9]),
        font_hinting: Some(FontHinting::Full),
        button_layout: Some(":close".to_string()),
        ..AppearanceSettings::default()
    });

    let all = read_all_dbus_map(&state, &[]);
    let appearance = all.get(APPEARANCE_NAMESPACE).expect("appearance map");
    assert_eq!(
        parse_portal_u32(appearance.get(COLOR_SCHEME_KEY).unwrap()),
        Some(1),
    );
    assert_eq!(
        parse_portal_rgb(appearance.get(ACCENT_COLOR_KEY).unwrap()),
        Some([0.1, 0.5, 0.9]),
    );
    assert_eq!(
        appearance
            .get(ACCENT_COLOR_KEY)
            .unwrap()
            .value_signature()
            .to_string(),
        "(ddd)",
    );
    let iface = all.get(GNOME_INTERFACE_NAMESPACE).expect("interface map");
    assert_eq!(
        parse_portal_str(iface.get(FONT_HINTING_KEY).unwrap()),
        Some("full"),
    );
    let wm = all.get(GNOME_WM_NAMESPACE).expect("wm map");
    assert_eq!(
        parse_portal_str(wm.get(BUTTON_LAYOUT_KEY).unwrap()),
        Some(":close"),
    );

    assert!(read_all_dbus_map(&state, &["org.other".to_string()]).is_empty());

    let err = SettingsError::NotFound("Missing key.".to_string());
    assert_eq!(DBusError::name(&err).as_str(), PORTAL_ERROR_NOT_FOUND);
    assert_eq!(DBusError::description(&err), Some("Missing key."));
    assert_eq!(
        err.to_string(),
        "org.freedesktop.portal.Error.NotFound: Missing key.",
    );
}

#[test]
fn local_theme_shared_deduplicates_unchanged_updates_after_init() {
    let mut shared = LocalThemeShared::new();

    // First observation of defaults still queues once because initialized was false.
    assert!(shared.apply_observed(AppearanceSettings::default()));
    assert_eq!(shared.pending.len(), 1);
    assert_eq!(
        shared.pending.pop_front(),
        Some(AppearanceSettings::default()),
    );

    // Subsequent identical observation does not enqueue or wake.
    assert!(!shared.apply_observed(AppearanceSettings::default()));
    assert!(shared.pending.is_empty());

    // Changing color_scheme + font_hinting enqueues once; repeating does not.
    let updated = AppearanceSettings {
        color_scheme: 1,
        font_hinting: Some(FontHinting::Slight),
        ..AppearanceSettings::default()
    };
    assert!(shared.apply_observed(updated.clone()));
    assert!(!shared.apply_observed(updated.clone()));
    assert_eq!(shared.pending.len(), 1);
    assert_eq!(shared.pending.pop_front(), Some(updated));
}

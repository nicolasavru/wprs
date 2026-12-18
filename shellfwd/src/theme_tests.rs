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
use crate::protocol::FontAntialiasing;
use crate::protocol::FontHinting;
use crate::protocol::FontLcdFilter;
use crate::protocol::FontRgbaOrder;

#[test]
fn appearance_enums_and_floats_normalize_unknown_and_out_of_range_values() {
    assert_eq!(ColorScheme::from_portal_u32(0), ColorScheme::NoPreference);
    assert_eq!(ColorScheme::from_portal_u32(1), ColorScheme::PreferDark);
    assert_eq!(ColorScheme::from_portal_u32(2), ColorScheme::PreferLight);
    assert_eq!(ColorScheme::from_portal_u32(3), ColorScheme::NoPreference);
    assert_eq!(
        ColorScheme::from_portal_u32(u32::MAX),
        ColorScheme::NoPreference
    );

    assert_eq!(Contrast::from_portal_u32(0), Contrast::Normal);
    assert_eq!(Contrast::from_portal_u32(1), Contrast::High);
    assert_eq!(Contrast::from_portal_u32(2), Contrast::Normal);

    assert_eq!(
        ReducedMotion::from_portal_u32(0),
        ReducedMotion::NoPreference
    );
    assert_eq!(
        ReducedMotion::from_portal_u32(1),
        ReducedMotion::ReducedMotion
    );
    assert_eq!(
        ReducedMotion::from_portal_u32(2),
        ReducedMotion::NoPreference
    );

    assert_eq!(
        normalize_accent_color([-0.0, 0.5, 1.0]),
        Some([0.0, 0.5, 1.0])
    );
    assert_eq!(normalize_accent_color([-0.1, 0.5, 0.5]), None);
    assert_eq!(normalize_accent_color([0.1, 1.01, 0.5]), None);
    assert_eq!(normalize_accent_color([f64::NAN, 0.5, 0.5]), None);
    assert_eq!(normalize_accent_color([0.1, f64::INFINITY, 0.5]), None);

    assert_eq!(normalize_text_scaling_factor(0.25), Some(0.25));
    assert_eq!(normalize_text_scaling_factor(1.25), Some(1.25));
    assert_eq!(normalize_text_scaling_factor(4.0), Some(4.0));
    assert_eq!(normalize_text_scaling_factor(0.24), None);
    assert_eq!(normalize_text_scaling_factor(4.01), None);
    assert_eq!(normalize_text_scaling_factor(f64::NAN), None);
    assert_eq!(normalize_text_scaling_factor(f64::INFINITY), None);
}

#[test]
fn should_claim_portal_desktop_respects_activatable_names_and_force_override() {
    let empty: Vec<String> = Vec::new();
    assert!(should_claim_portal_desktop(&empty, false));

    let unrelated = vec!["org.freedesktop.Notifications".to_string()];
    assert!(should_claim_portal_desktop(&unrelated, false));

    let with_portal = vec![
        "org.freedesktop.Notifications".to_string(),
        PORTAL_BUS_NAME.to_string(),
    ];
    assert!(!should_claim_portal_desktop(&with_portal, false));
    assert!(should_claim_portal_desktop(&with_portal, true));
}

#[test]
fn appearance_state_emits_only_changed_keys_and_handles_extended_settings() {
    let mut state = AppearanceState::default();
    assert_eq!(state.current(), &AppearanceSettings::default());
    assert_eq!(
        state.read_one(APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY),
        Some(PortalSettingValue::U32(0)),
    );
    assert_eq!(
        state.read_one(APPEARANCE_NAMESPACE, CONTRAST_KEY),
        Some(PortalSettingValue::U32(0)),
    );
    assert_eq!(
        state.read_one(APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY),
        Some(PortalSettingValue::U32(0)),
    );
    assert_eq!(state.read_one(APPEARANCE_NAMESPACE, ACCENT_COLOR_KEY), None);
    assert_eq!(
        state.read_one(GNOME_INTERFACE_NAMESPACE, FONT_NAME_KEY),
        None
    );

    // Repeating defaults produces no diff.
    assert!(state.update(AppearanceSettings::default()).is_empty());

    // Populate appearance, interface, font rendering, and wm keys.
    let rich = AppearanceSettings {
        color_scheme: ColorScheme::PreferDark.as_u32(),
        contrast: Contrast::High.as_u32(),
        accent_color: Some([0.2, 0.5, 0.9]),
        reduced_motion: ReducedMotion::ReducedMotion.as_u32(),
        font_name: Some("Cantarell 11".to_string()),
        text_scaling_factor: Some(1.25),
        cursor_theme: Some("Adwaita".to_string()),
        cursor_size: Some(24),
        enable_animations: Some(false),
        overlay_scrolling: Some(true),
        font_hinting: Some(FontHinting::Slight),
        font_antialiasing: Some(FontAntialiasing::Rgba),
        font_rgba_order: Some(FontRgbaOrder::Rgb),
        lcdfilter: Some(FontLcdFilter::Default),
        button_layout: Some("appmenu:minimize,maximize,close".to_string()),
    };
    let diff = state.update(rich.clone());
    assert_eq!(
        diff,
        vec![
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: COLOR_SCHEME_KEY,
                value: PortalSettingValue::U32(1),
            },
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: CONTRAST_KEY,
                value: PortalSettingValue::U32(1),
            },
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: ACCENT_COLOR_KEY,
                value: PortalSettingValue::Rgb([0.2, 0.5, 0.9]),
            },
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: REDUCED_MOTION_KEY,
                value: PortalSettingValue::U32(1),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_NAME_KEY,
                value: PortalSettingValue::Str("Cantarell 11".to_string()),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: TEXT_SCALING_FACTOR_KEY,
                value: PortalSettingValue::F64(1.25),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: CURSOR_THEME_KEY,
                value: PortalSettingValue::Str("Adwaita".to_string()),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: CURSOR_SIZE_KEY,
                value: PortalSettingValue::I32(24),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: ENABLE_ANIMATIONS_KEY,
                value: PortalSettingValue::Bool(false),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: OVERLAY_SCROLLING_KEY,
                value: PortalSettingValue::Bool(true),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_HINTING_KEY,
                value: PortalSettingValue::Str("slight".to_string()),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_ANTIALIASING_KEY,
                value: PortalSettingValue::Str("rgba".to_string()),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_RGBA_ORDER_KEY,
                value: PortalSettingValue::Str("rgb".to_string()),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: LCDFILTER_KEY,
                value: PortalSettingValue::Str("default".to_string()),
            },
            SettingChange {
                namespace: GNOME_WM_NAMESPACE,
                key: BUTTON_LAYOUT_KEY,
                value: PortalSettingValue::Str("appmenu:minimize,maximize,close".to_string()),
            },
        ],
    );

    // Repeating identical state emits nothing.
    assert!(state.update(rich).is_empty());

    // Switching to a heterogeneous client without accent_color or GNOME keys
    // emits out-of-range UNSET_ACCENT_COLOR and clears stale optional keys.
    let client_b = AppearanceSettings {
        color_scheme: ColorScheme::PreferLight.as_u32(),
        contrast: Contrast::Normal.as_u32(),
        accent_color: None,
        reduced_motion: ReducedMotion::NoPreference.as_u32(),
        font_hinting: Some(FontHinting::None),
        font_antialiasing: Some(FontAntialiasing::Grayscale),
        ..AppearanceSettings::default()
    };
    let diff = state.update(client_b);
    assert_eq!(
        diff,
        vec![
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: COLOR_SCHEME_KEY,
                value: PortalSettingValue::U32(2),
            },
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: CONTRAST_KEY,
                value: PortalSettingValue::U32(0),
            },
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: ACCENT_COLOR_KEY,
                value: PortalSettingValue::Rgb(UNSET_ACCENT_COLOR),
            },
            SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: REDUCED_MOTION_KEY,
                value: PortalSettingValue::U32(0),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_HINTING_KEY,
                value: PortalSettingValue::Str("none".to_string()),
            },
            SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_ANTIALIASING_KEY,
                value: PortalSettingValue::Str("grayscale".to_string()),
            },
        ],
    );
    assert_eq!(state.read_one(APPEARANCE_NAMESPACE, ACCENT_COLOR_KEY), None);
    assert_eq!(
        state.read_one(GNOME_INTERFACE_NAMESPACE, FONT_NAME_KEY),
        None
    );
    assert_eq!(state.read_one(GNOME_WM_NAMESPACE, BUTTON_LAYOUT_KEY), None);

    // Malformed values sanitize cleanly back to defaults/None.
    let malformed = AppearanceSettings {
        color_scheme: 99,
        contrast: 42,
        accent_color: Some([f64::NAN, 2.0, -1.0]),
        reduced_motion: 7,
        font_name: Some("bad\nfont".to_string()),
        text_scaling_factor: Some(9.0),
        cursor_theme: Some("../evil".to_string()),
        cursor_size: Some(0),
        button_layout: Some("bad;layout".to_string()),
        ..AppearanceSettings::default()
    };
    let _ = state.update(malformed);
    assert_eq!(state.current(), &AppearanceSettings::default());
}

#[test]
fn namespace_matches_and_read_all_namespaces_cover_all_three_namespaces() {
    assert!(namespace_matches("", APPEARANCE_NAMESPACE));
    assert!(namespace_matches(
        APPEARANCE_NAMESPACE,
        APPEARANCE_NAMESPACE
    ));
    assert!(namespace_matches("org.freedesktop.*", APPEARANCE_NAMESPACE));
    assert!(namespace_matches(
        "org.gnome.desktop.*",
        GNOME_INTERFACE_NAMESPACE
    ));
    assert!(namespace_matches("org.gnome.desktop.*", GNOME_WM_NAMESPACE));
    assert!(!namespace_matches(
        "org.freedesktop.*",
        "org.freedesktop2.appearance",
    ));
    assert!(!namespace_matches(".*", APPEARANCE_NAMESPACE));
    assert!(!namespace_matches("*", APPEARANCE_NAMESPACE));

    // When optional namespaces have no entries, ReadAll omits them.
    let minimal = AppearanceState::new(AppearanceSettings {
        color_scheme: 1,
        contrast: 1,
        ..AppearanceSettings::default()
    });
    let empty: &[&str] = &[];
    let all_minimal = read_all_namespaces(&minimal, empty);
    assert_eq!(all_minimal.len(), 1);
    assert!(all_minimal.contains_key(APPEARANCE_NAMESPACE));
    assert!(read_all_namespaces(&minimal, &[GNOME_INTERFACE_NAMESPACE]).is_empty());

    // When populated, glob and exact filters select the matching namespaces.
    let full = AppearanceState::new(AppearanceSettings {
        color_scheme: 1,
        contrast: 0,
        accent_color: Some([0.1, 0.2, 0.3]),
        font_hinting: Some(FontHinting::Full),
        button_layout: Some(":close".to_string()),
        ..AppearanceSettings::default()
    });
    let all_full = read_all_namespaces(&full, empty);
    assert_eq!(all_full.len(), 3);
    assert_eq!(
        all_full[APPEARANCE_NAMESPACE].get(ACCENT_COLOR_KEY),
        Some(&PortalSettingValue::Rgb([0.1, 0.2, 0.3])),
    );
    assert_eq!(
        all_full[GNOME_INTERFACE_NAMESPACE].get(FONT_HINTING_KEY),
        Some(&PortalSettingValue::Str("full".to_string())),
    );
    assert_eq!(
        all_full[GNOME_WM_NAMESPACE].get(BUTTON_LAYOUT_KEY),
        Some(&PortalSettingValue::Str(":close".to_string())),
    );

    let gnome_only = read_all_namespaces(&full, &["org.gnome.desktop.*"]);
    assert_eq!(gnome_only.len(), 2);
    assert!(gnome_only.contains_key(GNOME_INTERFACE_NAMESPACE));
    assert!(gnome_only.contains_key(GNOME_WM_NAMESPACE));

    assert!(read_all_namespaces(&full, &["org.other"]).is_empty());
}

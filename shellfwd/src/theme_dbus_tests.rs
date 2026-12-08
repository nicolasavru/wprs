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
fn parse_portal_u32_peels_plain_single_and_double_boxed_variants() {
    let plain = Value::U32(1);
    assert_eq!(parse_portal_u32(&plain), Some(1));

    let single_owned = OwnedValue::from(2u32);
    assert_eq!(single_owned.value_signature().to_string(), "u");
    assert_eq!(parse_portal_u32(&single_owned), Some(2));

    let single_boxed = Value::Value(Box::new(Value::U32(1)));
    assert_eq!(parse_portal_u32(&single_boxed), Some(1));

    let double = double_boxed_u32(2);
    assert_eq!(double.value_signature().to_string(), "v");
    assert!(matches!(
        &*double,
        Value::Value(inner) if matches!(inner.as_ref(), Value::U32(2))
    ));
    assert_eq!(parse_portal_u32(&double), Some(2));

    let wrong_type = Value::from("dark");
    assert_eq!(parse_portal_u32(&wrong_type), None);
    let signed = Value::I32(1);
    assert_eq!(parse_portal_u32(&signed), None);
}

#[test]
fn read_all_dbus_map_and_settings_error_match_portal_contract() {
    let state = AppearanceState::new(AppearanceSettings {
        color_scheme: ColorScheme::PreferDark.as_u32(),
        contrast: Contrast::High.as_u32(),
    });

    let all = read_all_dbus_map(&state, &[]);
    let appearance = all.get(APPEARANCE_NAMESPACE).expect("appearance map");
    assert_eq!(
        parse_portal_u32(appearance.get(COLOR_SCHEME_KEY).unwrap()),
        Some(1)
    );
    assert_eq!(
        parse_portal_u32(appearance.get(CONTRAST_KEY).unwrap()),
        Some(1)
    );
    assert_eq!(
        appearance
            .get(COLOR_SCHEME_KEY)
            .unwrap()
            .value_signature()
            .to_string(),
        "u",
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
        Some(AppearanceSettings::default())
    );

    // Subsequent identical observation does not enqueue or wake.
    assert!(!shared.apply_observed(AppearanceSettings::default()));
    assert!(shared.pending.is_empty());

    // Changing color_scheme enqueues once; repeating does not.
    let dark = AppearanceSettings {
        color_scheme: 1,
        contrast: 0,
    };
    assert!(shared.apply_observed(dark));
    assert!(!shared.apply_observed(dark));
    assert_eq!(shared.pending.len(), 1);
    assert_eq!(shared.pending.pop_front(), Some(dark));
}

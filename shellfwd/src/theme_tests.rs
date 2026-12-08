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
fn color_scheme_and_contrast_normalize_unknown_portal_values() {
    assert_eq!(ColorScheme::from_portal_u32(0), ColorScheme::NoPreference);
    assert_eq!(ColorScheme::from_portal_u32(1), ColorScheme::PreferDark);
    assert_eq!(ColorScheme::from_portal_u32(2), ColorScheme::PreferLight);
    assert_eq!(ColorScheme::from_portal_u32(3), ColorScheme::NoPreference);
    assert_eq!(
        ColorScheme::from_portal_u32(u32::MAX),
        ColorScheme::NoPreference
    );
    assert_eq!(ColorScheme::NoPreference.as_u32(), 0);
    assert_eq!(ColorScheme::PreferDark.as_u32(), 1);
    assert_eq!(ColorScheme::PreferLight.as_u32(), 2);

    assert_eq!(Contrast::from_portal_u32(0), Contrast::Normal);
    assert_eq!(Contrast::from_portal_u32(1), Contrast::High);
    assert_eq!(Contrast::from_portal_u32(2), Contrast::Normal);
    assert_eq!(Contrast::from_portal_u32(u32::MAX), Contrast::Normal);
    assert_eq!(Contrast::Normal.as_u32(), 0);
    assert_eq!(Contrast::High.as_u32(), 1);
}

#[test]
fn appearance_state_emits_only_changed_keys_and_normalizes_inputs() {
    let mut state = AppearanceState::default();
    assert_eq!(
        state.current(),
        AppearanceSettings {
            color_scheme: 0,
            contrast: 0,
        },
    );
    assert_eq!(
        state.read_one(APPEARANCE_NAMESPACE, COLOR_SCHEME_KEY),
        Some(0)
    );
    assert_eq!(state.read_one(APPEARANCE_NAMESPACE, CONTRAST_KEY), Some(0));
    assert_eq!(state.read_one(APPEARANCE_NAMESPACE, "accent-color"), None);
    assert_eq!(
        state.read_one("org.gnome.desktop.interface", COLOR_SCHEME_KEY),
        None
    );

    // Repeating defaults produces no diff.
    assert!(state.update(AppearanceSettings::default()).is_empty());

    // Changing both keys reports both in deterministic order.
    let diff = state.update(AppearanceSettings {
        color_scheme: ColorScheme::PreferDark.as_u32(),
        contrast: Contrast::High.as_u32(),
    });
    assert_eq!(diff, vec![(COLOR_SCHEME_KEY, 1), (CONTRAST_KEY, 1)]);

    // Repeating same values produces no diff.
    assert!(
        state
            .update(AppearanceSettings {
                color_scheme: 1,
                contrast: 1,
            })
            .is_empty()
    );

    // Changing only color_scheme reports only color-scheme.
    let diff = state.update(AppearanceSettings {
        color_scheme: ColorScheme::PreferLight.as_u32(),
        contrast: Contrast::High.as_u32(),
    });
    assert_eq!(diff, vec![(COLOR_SCHEME_KEY, 2)]);

    // Unknown wire values normalize back to defaults (0, 0).
    let diff = state.update(AppearanceSettings {
        color_scheme: 99,
        contrast: 42,
    });
    assert_eq!(diff, vec![(COLOR_SCHEME_KEY, 0), (CONTRAST_KEY, 0)]);
    assert_eq!(
        state.current(),
        AppearanceSettings {
            color_scheme: 0,
            contrast: 0,
        },
    );
}

#[test]
fn namespace_matches_handles_empty_exact_and_glob_patterns() {
    assert!(namespace_matches("", APPEARANCE_NAMESPACE));
    assert!(namespace_matches("", "org.other.ns"));

    assert!(namespace_matches(
        APPEARANCE_NAMESPACE,
        APPEARANCE_NAMESPACE
    ));
    assert!(!namespace_matches(
        APPEARANCE_NAMESPACE,
        "org.freedesktop.appearance.extra",
    ));
    assert!(!namespace_matches("org.freedesktop", APPEARANCE_NAMESPACE));

    assert!(namespace_matches("org.freedesktop.*", APPEARANCE_NAMESPACE));
    assert!(namespace_matches("org.*", APPEARANCE_NAMESPACE));
    assert!(!namespace_matches("org.freedesktop.*", "org.freedesktop"));
    assert!(!namespace_matches(
        "org.freedesktop.*",
        "org.freedesktop2.appearance",
    ));
    assert!(!namespace_matches(
        "org.freedesktop.appearance.*",
        APPEARANCE_NAMESPACE,
    ));
    assert!(!namespace_matches("org.other.*", APPEARANCE_NAMESPACE));
    assert!(!namespace_matches(".*", APPEARANCE_NAMESPACE));
    assert!(!namespace_matches("*", APPEARANCE_NAMESPACE));
}

#[test]
fn read_all_namespaces_respects_empty_exact_glob_and_non_matching_filters() {
    let state = AppearanceState::new(AppearanceSettings {
        color_scheme: ColorScheme::PreferDark.as_u32(),
        contrast: Contrast::High.as_u32(),
    });

    let empty: &[&str] = &[];
    for query in [
        empty,
        &[""],
        &[APPEARANCE_NAMESPACE],
        &["org.freedesktop.*"],
        &["org.other", "org.*"],
    ] {
        let all = read_all_namespaces(&state, query);
        assert_eq!(all.len(), 1, "expected match for query {query:?}");
        let appearance = all.get(APPEARANCE_NAMESPACE).expect("appearance entry");
        assert_eq!(appearance.get(COLOR_SCHEME_KEY), Some(&1));
        assert_eq!(appearance.get(CONTRAST_KEY), Some(&1));
    }

    for query in [
        &["org.other"][..],
        &["org.other.*"][..],
        &["org.freedesktop"][..],
    ] {
        let all = read_all_namespaces(&state, query);
        assert!(all.is_empty(), "expected no match for query {query:?}");
    }
}

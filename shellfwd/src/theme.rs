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

//! Pure-Rust desktop appearance (`org.freedesktop.portal.Settings`
//! `org.freedesktop.appearance`) state tracking, normalization, and namespace
//! matching helpers.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::protocol::AppearanceSettings;

#[cfg(test)]
#[path = "theme_tests.rs"]
mod tests;

/// Well-known D-Bus name for XDG Desktop Portal.
pub const PORTAL_BUS_NAME: &str = "org.freedesktop.portal.Desktop";

/// Object path for XDG Desktop Portal.
pub const PORTAL_OBJECT_PATH: &str = "/org/freedesktop/portal/desktop";

/// Interface name for XDG Desktop Portal Settings.
pub const SETTINGS_INTERFACE: &str = "org.freedesktop.portal.Settings";

/// Appearance namespace defined by `org.freedesktop.portal.Settings`.
pub const APPEARANCE_NAMESPACE: &str = "org.freedesktop.appearance";

/// Key for light/dark preference under [`APPEARANCE_NAMESPACE`].
pub const COLOR_SCHEME_KEY: &str = "color-scheme";

/// Key for contrast preference under [`APPEARANCE_NAMESPACE`].
pub const CONTRAST_KEY: &str = "contrast";

/// `org.freedesktop.portal.Settings` interface version (`2`, supporting
/// `ReadOne`, `Read`, `ReadAll`, and `SettingChanged`).
pub const SETTINGS_VERSION: u32 = 2;

/// `org.freedesktop.appearance` `color-scheme` preference.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum ColorScheme {
    /// No preference (`0`).
    #[default]
    NoPreference = 0,
    /// Prefer dark appearance (`1`).
    PreferDark = 1,
    /// Prefer light appearance (`2`).
    PreferLight = 2,
}

impl ColorScheme {
    /// Converts a portal `u32` value, normalizing unknown values to
    /// [`Self::NoPreference`] per the freedesktop appearance specification.
    pub const fn from_portal_u32(value: u32) -> Self {
        match value {
            1 => Self::PreferDark,
            2 => Self::PreferLight,
            _ => Self::NoPreference,
        }
    }

    /// Returns the freedesktop portal `u32` representation.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// `org.freedesktop.appearance` `contrast` preference.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum Contrast {
    /// Normal contrast (`0`).
    #[default]
    Normal = 0,
    /// High contrast (`1`).
    High = 1,
}

impl Contrast {
    /// Converts a portal `u32` value, normalizing unknown values to
    /// [`Self::Normal`] per the freedesktop appearance specification.
    pub const fn from_portal_u32(value: u32) -> Self {
        match value {
            1 => Self::High,
            _ => Self::Normal,
        }
    }

    /// Returns the freedesktop portal `u32` representation.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Normalizes an [`AppearanceSettings`] payload so unknown portal values map to
/// their spec defaults (`NoPreference` / `Normal`).
pub const fn sanitize_appearance_settings(raw: AppearanceSettings) -> AppearanceSettings {
    AppearanceSettings {
        color_scheme: ColorScheme::from_portal_u32(raw.color_scheme).as_u32(),
        contrast: Contrast::from_portal_u32(raw.contrast).as_u32(),
    }
}

/// Tracks the current desktop appearance settings and computes minimal per-key
/// diffs so `SettingChanged` signals are emitted only on actual changes.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct AppearanceState {
    current: AppearanceSettings,
}

impl AppearanceState {
    /// Creates an [`AppearanceState`] initialized with normalized `initial`.
    pub const fn new(initial: AppearanceSettings) -> Self {
        Self {
            current: sanitize_appearance_settings(initial),
        }
    }

    /// Returns the current normalized [`AppearanceSettings`].
    pub const fn current(&self) -> AppearanceSettings {
        self.current
    }

    /// Looks up `(namespace, key)` in this appearance state, returning `None`
    /// for unknown namespaces or keys.
    pub fn read_one(&self, namespace: &str, key: &str) -> Option<u32> {
        if namespace != APPEARANCE_NAMESPACE {
            return None;
        }
        match key {
            COLOR_SCHEME_KEY => Some(self.current.color_scheme),
            CONTRAST_KEY => Some(self.current.contrast),
            _ => None,
        }
    }

    /// Applies normalized `next` and returns only the `(key, value)` pairs
    /// whose values changed, in deterministic order (`"color-scheme"` before
    /// `"contrast"`).
    pub fn update(&mut self, next: AppearanceSettings) -> Vec<(&'static str, u32)> {
        let normalized = sanitize_appearance_settings(next);
        let mut changed = Vec::new();
        if normalized.color_scheme != self.current.color_scheme {
            self.current.color_scheme = normalized.color_scheme;
            changed.push((COLOR_SCHEME_KEY, normalized.color_scheme));
        }
        if normalized.contrast != self.current.contrast {
            self.current.contrast = normalized.contrast;
            changed.push((CONTRAST_KEY, normalized.contrast));
        }
        changed
    }
}

/// Matches a single `org.freedesktop.portal.Settings.ReadAll` pattern against
/// `namespace`:
/// - `""` matches every namespace.
/// - `"prefix.*"` matches any namespace starting with `"prefix."`.
/// - Any other pattern matches only the exact string `namespace`.
pub fn namespace_matches(pattern: &str, namespace: &str) -> bool {
    if pattern.is_empty() {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix(".*")
        && !prefix.is_empty()
    {
        return namespace.starts_with(prefix)
            && namespace.as_bytes().get(prefix.len()) == Some(&b'.');
    }
    pattern == namespace
}

/// Evaluates `org.freedesktop.portal.Settings.ReadAll` against `state`.
///
/// An empty `namespaces` slice matches all namespaces per the freedesktop
/// portal specification.
pub fn read_all_namespaces<S: AsRef<str>>(
    state: &AppearanceState,
    namespaces: &[S],
) -> HashMap<String, HashMap<String, u32>> {
    let mut out = HashMap::new();
    let matched = namespaces.is_empty()
        || namespaces
            .iter()
            .any(|pattern| namespace_matches(pattern.as_ref(), APPEARANCE_NAMESPACE));
    if matched {
        let current = state.current();
        let mut entries = HashMap::with_capacity(2);
        entries.insert(COLOR_SCHEME_KEY.to_string(), current.color_scheme);
        entries.insert(CONTRAST_KEY.to_string(), current.contrast);
        out.insert(APPEARANCE_NAMESPACE.to_string(), entries);
    }
    out
}

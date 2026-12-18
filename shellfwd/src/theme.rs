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

//! Pure-Rust desktop appearance, interface, and font-rendering
//! (`org.freedesktop.portal.Settings`) state tracking, normalization,
//! bus-activation policy, and namespace matching helpers.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::protocol::AppearanceSettings;
use crate::protocol::MAX_CURSOR_SIZE;
use crate::protocol::MAX_TEXT_SCALING_FACTOR;
use crate::protocol::MIN_CURSOR_SIZE;
use crate::protocol::MIN_TEXT_SCALING_FACTOR;
use crate::protocol::is_safe_button_layout;
use crate::protocol::is_safe_cursor_theme;
use crate::protocol::is_safe_font_name;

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

/// GNOME interface namespace forwarded for allowlisted desktop/font keys.
pub const GNOME_INTERFACE_NAMESPACE: &str = "org.gnome.desktop.interface";

/// GNOME window-manager preferences namespace forwarded for `button-layout`.
pub const GNOME_WM_NAMESPACE: &str = "org.gnome.desktop.wm.preferences";

/// Key for light/dark preference under [`APPEARANCE_NAMESPACE`].
pub const COLOR_SCHEME_KEY: &str = "color-scheme";

/// Key for contrast preference under [`APPEARANCE_NAMESPACE`].
pub const CONTRAST_KEY: &str = "contrast";

/// Key for sRGB accent color `(ddd)` under [`APPEARANCE_NAMESPACE`].
pub const ACCENT_COLOR_KEY: &str = "accent-color";

/// Key for reduced-motion preference under [`APPEARANCE_NAMESPACE`].
pub const REDUCED_MOTION_KEY: &str = "reduced-motion";

/// Key for default UI font description under [`GNOME_INTERFACE_NAMESPACE`].
pub const FONT_NAME_KEY: &str = "font-name";

/// Key for text scaling factor under [`GNOME_INTERFACE_NAMESPACE`].
pub const TEXT_SCALING_FACTOR_KEY: &str = "text-scaling-factor";

/// Key for cursor theme name under [`GNOME_INTERFACE_NAMESPACE`].
pub const CURSOR_THEME_KEY: &str = "cursor-theme";

/// Key for cursor size in pixels under [`GNOME_INTERFACE_NAMESPACE`].
pub const CURSOR_SIZE_KEY: &str = "cursor-size";

/// Key for animation enablement under [`GNOME_INTERFACE_NAMESPACE`].
pub const ENABLE_ANIMATIONS_KEY: &str = "enable-animations";

/// Key for overlay scrollbars under [`GNOME_INTERFACE_NAMESPACE`].
pub const OVERLAY_SCROLLING_KEY: &str = "overlay-scrolling";

/// Key for font hinting style under [`GNOME_INTERFACE_NAMESPACE`].
pub const FONT_HINTING_KEY: &str = "font-hinting";

/// Key for font antialiasing mode under [`GNOME_INTERFACE_NAMESPACE`].
pub const FONT_ANTIALIASING_KEY: &str = "font-antialiasing";

/// Key for subpixel RGBA order under [`GNOME_INTERFACE_NAMESPACE`].
pub const FONT_RGBA_ORDER_KEY: &str = "font-rgba-order";

/// Key for subpixel LCD filter under [`GNOME_INTERFACE_NAMESPACE`].
pub const LCDFILTER_KEY: &str = "lcdfilter";

/// Key for window titlebar button layout under [`GNOME_WM_NAMESPACE`].
pub const BUTTON_LAYOUT_KEY: &str = "button-layout";

/// `org.freedesktop.portal.Settings` interface version (`2`, supporting
/// `ReadOne`, `Read`, `ReadAll`, and `SettingChanged`).
pub const SETTINGS_VERSION: u32 = 2;

/// Out-of-range `(ddd)` sentinel emitted on `SettingChanged` when an active
/// `accent-color` is cleared back to unset, per the freedesktop appearance
/// specification.
pub const UNSET_ACCENT_COLOR: [f64; 3] = [-1.0, -1.0, -1.0];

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

/// `org.freedesktop.appearance` `reduced-motion` preference.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum ReducedMotion {
    /// No preference (`0`).
    #[default]
    NoPreference = 0,
    /// Prefer reduced motion (`1`).
    ReducedMotion = 1,
}

impl ReducedMotion {
    /// Converts a portal `u32` value, normalizing unknown values to
    /// [`Self::NoPreference`] per the freedesktop appearance specification.
    pub const fn from_portal_u32(value: u32) -> Self {
        match value {
            1 => Self::ReducedMotion,
            _ => Self::NoPreference,
        }
    }

    /// Returns the freedesktop portal `u32` representation.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Typed scalar or `(ddd)` value served over `org.freedesktop.portal.Settings`.
#[derive(Debug, Clone, PartialEq)]
pub enum PortalSettingValue {
    /// Unsigned 32-bit integer (`u`).
    U32(u32),
    /// sRGB color triple (`(ddd)`).
    Rgb([f64; 3]),
    /// 64-bit IEEE-754 floating point (`d`).
    F64(f64),
    /// Signed 32-bit integer (`i`).
    I32(i32),
    /// Boolean (`b`).
    Bool(bool),
    /// UTF-8 string (`s`).
    Str(String),
}

/// One changed `(namespace, key, value)` entry to emit on `SettingChanged`.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingChange {
    pub namespace: &'static str,
    pub key: &'static str,
    pub value: PortalSettingValue,
}

fn canonical_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Normalizes an sRGB `accent-color` triple, returning `None` if any component
/// is non-finite or outside `[0.0, 1.0]` per the freedesktop appearance spec.
pub fn normalize_accent_color(raw: [f64; 3]) -> Option<[f64; 3]> {
    if raw
        .iter()
        .any(|c| !c.is_finite() || !(0.0..=1.0).contains(c))
    {
        return None;
    }
    Some([
        canonical_f64(raw[0]),
        canonical_f64(raw[1]),
        canonical_f64(raw[2]),
    ])
}

/// Normalizes `text-scaling-factor`, returning `None` if non-finite or outside
/// `0.25..=4.0`.
pub fn normalize_text_scaling_factor(raw: f64) -> Option<f64> {
    if !raw.is_finite() || !(MIN_TEXT_SCALING_FACTOR..=MAX_TEXT_SCALING_FACTOR).contains(&raw) {
        return None;
    }
    Some(canonical_f64(raw))
}

/// Normalizes an [`AppearanceSettings`] payload so unknown or out-of-range
/// portal values map to spec defaults (`NoPreference` / `Normal` / `None`).
pub fn sanitize_appearance_settings(raw: AppearanceSettings) -> AppearanceSettings {
    AppearanceSettings {
        color_scheme: ColorScheme::from_portal_u32(raw.color_scheme).as_u32(),
        contrast: Contrast::from_portal_u32(raw.contrast).as_u32(),
        accent_color: raw.accent_color.and_then(normalize_accent_color),
        reduced_motion: ReducedMotion::from_portal_u32(raw.reduced_motion).as_u32(),
        font_name: raw.font_name.filter(|s| is_safe_font_name(s)),
        text_scaling_factor: raw
            .text_scaling_factor
            .and_then(normalize_text_scaling_factor),
        cursor_theme: raw.cursor_theme.filter(|s| is_safe_cursor_theme(s)),
        cursor_size: raw
            .cursor_size
            .filter(|sz| (MIN_CURSOR_SIZE..=MAX_CURSOR_SIZE).contains(sz)),
        enable_animations: raw.enable_animations,
        overlay_scrolling: raw.overlay_scrolling,
        font_hinting: raw.font_hinting,
        font_antialiasing: raw.font_antialiasing,
        font_rgba_order: raw.font_rgba_order,
        lcdfilter: raw.lcdfilter,
        button_layout: raw.button_layout.filter(|s| is_safe_button_layout(s)),
    }
}

/// Decides whether `shellfwdd` should claim [`PORTAL_BUS_NAME`] given the
/// session bus's `ListActivatableNames()` result.
///
/// When a real `xdg-desktop-portal` service file is installed and activatable
/// on the remote session bus, skipping the bus claim avoids hijacking
/// `FileChooser`, `OpenURI`, and other portal interfaces unless `force_claim`
/// is explicitly enabled.
pub fn should_claim_portal_desktop(activatable_names: &[String], force_claim: bool) -> bool {
    force_claim || !activatable_names.iter().any(|name| name == PORTAL_BUS_NAME)
}

/// Tracks the current desktop appearance, interface, and font-rendering
/// settings and computes minimal per-key diffs so `SettingChanged` signals are
/// emitted only on actual changes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AppearanceState {
    current: AppearanceSettings,
}

impl AppearanceState {
    /// Creates an [`AppearanceState`] initialized with normalized `initial`.
    pub fn new(initial: AppearanceSettings) -> Self {
        Self {
            current: sanitize_appearance_settings(initial),
        }
    }

    /// Returns a reference to the current normalized [`AppearanceSettings`].
    pub fn current(&self) -> &AppearanceSettings {
        &self.current
    }

    /// Looks up `(namespace, key)` in this state, returning `None` for unknown
    /// or unset keys.
    pub fn read_one(&self, namespace: &str, key: &str) -> Option<PortalSettingValue> {
        match namespace {
            APPEARANCE_NAMESPACE => match key {
                COLOR_SCHEME_KEY => Some(PortalSettingValue::U32(self.current.color_scheme)),
                CONTRAST_KEY => Some(PortalSettingValue::U32(self.current.contrast)),
                ACCENT_COLOR_KEY => self.current.accent_color.map(PortalSettingValue::Rgb),
                REDUCED_MOTION_KEY => Some(PortalSettingValue::U32(self.current.reduced_motion)),
                _ => None,
            },
            GNOME_INTERFACE_NAMESPACE => match key {
                FONT_NAME_KEY => self.current.font_name.clone().map(PortalSettingValue::Str),
                TEXT_SCALING_FACTOR_KEY => self
                    .current
                    .text_scaling_factor
                    .map(PortalSettingValue::F64),
                CURSOR_THEME_KEY => self
                    .current
                    .cursor_theme
                    .clone()
                    .map(PortalSettingValue::Str),
                CURSOR_SIZE_KEY => self.current.cursor_size.map(PortalSettingValue::I32),
                ENABLE_ANIMATIONS_KEY => {
                    self.current.enable_animations.map(PortalSettingValue::Bool)
                },
                OVERLAY_SCROLLING_KEY => {
                    self.current.overlay_scrolling.map(PortalSettingValue::Bool)
                },
                FONT_HINTING_KEY => self
                    .current
                    .font_hinting
                    .map(|v| PortalSettingValue::Str(v.as_portal_str().to_string())),
                FONT_ANTIALIASING_KEY => self
                    .current
                    .font_antialiasing
                    .map(|v| PortalSettingValue::Str(v.as_portal_str().to_string())),
                FONT_RGBA_ORDER_KEY => self
                    .current
                    .font_rgba_order
                    .map(|v| PortalSettingValue::Str(v.as_portal_str().to_string())),
                LCDFILTER_KEY => self
                    .current
                    .lcdfilter
                    .map(|v| PortalSettingValue::Str(v.as_portal_str().to_string())),
                _ => None,
            },
            GNOME_WM_NAMESPACE => match key {
                BUTTON_LAYOUT_KEY => self
                    .current
                    .button_layout
                    .clone()
                    .map(PortalSettingValue::Str),
                _ => None,
            },
            _ => None,
        }
    }

    /// Applies normalized `next` and returns only the settings whose values
    /// changed, in deterministic namespace and key order.
    pub fn update(&mut self, next: AppearanceSettings) -> Vec<SettingChange> {
        let normalized = sanitize_appearance_settings(next);
        let prev = &self.current;
        let mut changed = Vec::new();

        if normalized.color_scheme != prev.color_scheme {
            changed.push(SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: COLOR_SCHEME_KEY,
                value: PortalSettingValue::U32(normalized.color_scheme),
            });
        }
        if normalized.contrast != prev.contrast {
            changed.push(SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: CONTRAST_KEY,
                value: PortalSettingValue::U32(normalized.contrast),
            });
        }
        if normalized.accent_color != prev.accent_color {
            let rgb = normalized.accent_color.unwrap_or(UNSET_ACCENT_COLOR);
            changed.push(SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: ACCENT_COLOR_KEY,
                value: PortalSettingValue::Rgb(rgb),
            });
        }
        if normalized.reduced_motion != prev.reduced_motion {
            changed.push(SettingChange {
                namespace: APPEARANCE_NAMESPACE,
                key: REDUCED_MOTION_KEY,
                value: PortalSettingValue::U32(normalized.reduced_motion),
            });
        }

        if normalized.font_name != prev.font_name
            && let Some(font_name) = &normalized.font_name
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_NAME_KEY,
                value: PortalSettingValue::Str(font_name.clone()),
            });
        }
        if normalized.text_scaling_factor != prev.text_scaling_factor
            && let Some(scale) = normalized.text_scaling_factor
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: TEXT_SCALING_FACTOR_KEY,
                value: PortalSettingValue::F64(scale),
            });
        }
        if normalized.cursor_theme != prev.cursor_theme
            && let Some(cursor_theme) = &normalized.cursor_theme
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: CURSOR_THEME_KEY,
                value: PortalSettingValue::Str(cursor_theme.clone()),
            });
        }
        if normalized.cursor_size != prev.cursor_size
            && let Some(size) = normalized.cursor_size
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: CURSOR_SIZE_KEY,
                value: PortalSettingValue::I32(size),
            });
        }
        if normalized.enable_animations != prev.enable_animations
            && let Some(enabled) = normalized.enable_animations
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: ENABLE_ANIMATIONS_KEY,
                value: PortalSettingValue::Bool(enabled),
            });
        }
        if normalized.overlay_scrolling != prev.overlay_scrolling
            && let Some(enabled) = normalized.overlay_scrolling
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: OVERLAY_SCROLLING_KEY,
                value: PortalSettingValue::Bool(enabled),
            });
        }
        if normalized.font_hinting != prev.font_hinting
            && let Some(hinting) = normalized.font_hinting
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_HINTING_KEY,
                value: PortalSettingValue::Str(hinting.as_portal_str().to_string()),
            });
        }
        if normalized.font_antialiasing != prev.font_antialiasing
            && let Some(aa) = normalized.font_antialiasing
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_ANTIALIASING_KEY,
                value: PortalSettingValue::Str(aa.as_portal_str().to_string()),
            });
        }
        if normalized.font_rgba_order != prev.font_rgba_order
            && let Some(order) = normalized.font_rgba_order
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: FONT_RGBA_ORDER_KEY,
                value: PortalSettingValue::Str(order.as_portal_str().to_string()),
            });
        }
        if normalized.lcdfilter != prev.lcdfilter
            && let Some(filter) = normalized.lcdfilter
        {
            changed.push(SettingChange {
                namespace: GNOME_INTERFACE_NAMESPACE,
                key: LCDFILTER_KEY,
                value: PortalSettingValue::Str(filter.as_portal_str().to_string()),
            });
        }
        if normalized.button_layout != prev.button_layout
            && let Some(layout) = &normalized.button_layout
        {
            changed.push(SettingChange {
                namespace: GNOME_WM_NAMESPACE,
                key: BUTTON_LAYOUT_KEY,
                value: PortalSettingValue::Str(layout.clone()),
            });
        }

        self.current = normalized;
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

fn any_namespace_matches<S: AsRef<str>>(patterns: &[S], namespace: &str) -> bool {
    patterns.is_empty()
        || patterns
            .iter()
            .any(|pattern| namespace_matches(pattern.as_ref(), namespace))
}

/// Evaluates `org.freedesktop.portal.Settings.ReadAll` against `state`.
///
/// An empty `namespaces` slice matches all namespaces per the freedesktop
/// portal specification. Optional namespaces (`org.gnome.desktop.interface`,
/// `org.gnome.desktop.wm.preferences`) are included only when at least one
/// allowlisted key is populated.
pub fn read_all_namespaces<S: AsRef<str>>(
    state: &AppearanceState,
    namespaces: &[S],
) -> HashMap<String, HashMap<String, PortalSettingValue>> {
    let mut out = HashMap::new();
    let current = state.current();

    if any_namespace_matches(namespaces, APPEARANCE_NAMESPACE) {
        let mut entries = HashMap::with_capacity(4);
        entries.insert(
            COLOR_SCHEME_KEY.to_string(),
            PortalSettingValue::U32(current.color_scheme),
        );
        entries.insert(
            CONTRAST_KEY.to_string(),
            PortalSettingValue::U32(current.contrast),
        );
        entries.insert(
            REDUCED_MOTION_KEY.to_string(),
            PortalSettingValue::U32(current.reduced_motion),
        );
        if let Some(rgb) = current.accent_color {
            entries.insert(ACCENT_COLOR_KEY.to_string(), PortalSettingValue::Rgb(rgb));
        }
        out.insert(APPEARANCE_NAMESPACE.to_string(), entries);
    }

    if any_namespace_matches(namespaces, GNOME_INTERFACE_NAMESPACE) {
        let mut entries = HashMap::new();
        if let Some(font_name) = &current.font_name {
            entries.insert(
                FONT_NAME_KEY.to_string(),
                PortalSettingValue::Str(font_name.clone()),
            );
        }
        if let Some(scale) = current.text_scaling_factor {
            entries.insert(
                TEXT_SCALING_FACTOR_KEY.to_string(),
                PortalSettingValue::F64(scale),
            );
        }
        if let Some(cursor_theme) = &current.cursor_theme {
            entries.insert(
                CURSOR_THEME_KEY.to_string(),
                PortalSettingValue::Str(cursor_theme.clone()),
            );
        }
        if let Some(cursor_size) = current.cursor_size {
            entries.insert(
                CURSOR_SIZE_KEY.to_string(),
                PortalSettingValue::I32(cursor_size),
            );
        }
        if let Some(enabled) = current.enable_animations {
            entries.insert(
                ENABLE_ANIMATIONS_KEY.to_string(),
                PortalSettingValue::Bool(enabled),
            );
        }
        if let Some(enabled) = current.overlay_scrolling {
            entries.insert(
                OVERLAY_SCROLLING_KEY.to_string(),
                PortalSettingValue::Bool(enabled),
            );
        }
        if let Some(hinting) = current.font_hinting {
            entries.insert(
                FONT_HINTING_KEY.to_string(),
                PortalSettingValue::Str(hinting.as_portal_str().to_string()),
            );
        }
        if let Some(aa) = current.font_antialiasing {
            entries.insert(
                FONT_ANTIALIASING_KEY.to_string(),
                PortalSettingValue::Str(aa.as_portal_str().to_string()),
            );
        }
        if let Some(order) = current.font_rgba_order {
            entries.insert(
                FONT_RGBA_ORDER_KEY.to_string(),
                PortalSettingValue::Str(order.as_portal_str().to_string()),
            );
        }
        if let Some(filter) = current.lcdfilter {
            entries.insert(
                LCDFILTER_KEY.to_string(),
                PortalSettingValue::Str(filter.as_portal_str().to_string()),
            );
        }
        if !entries.is_empty() {
            out.insert(GNOME_INTERFACE_NAMESPACE.to_string(), entries);
        }
    }

    if any_namespace_matches(namespaces, GNOME_WM_NAMESPACE)
        && let Some(layout) = &current.button_layout
    {
        let mut entries = HashMap::with_capacity(1);
        entries.insert(
            BUTTON_LAYOUT_KEY.to_string(),
            PortalSettingValue::Str(layout.clone()),
        );
        out.insert(GNOME_WM_NAMESPACE.to_string(), entries);
    }

    out
}

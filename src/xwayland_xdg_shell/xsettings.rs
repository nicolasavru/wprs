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

//! Publishes Xft font-rendering and DPI settings to X11 clients via both the
//! XSETTINGS 0.5 selection (`_XSETTINGS_S0` / `_XSETTINGS_SETTINGS`) and the
//! root `RESOURCE_MANAGER` property, optionally watching
//! `org.freedesktop.portal.Settings` over the session D-Bus when built with the
//! `dbus` feature.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
#[cfg(feature = "dbus")]
use std::sync::Arc;
#[cfg(feature = "dbus")]
use std::sync::Condvar;
#[cfg(feature = "dbus")]
use std::sync::Mutex;
#[cfg(feature = "dbus")]
use std::thread;
#[cfg(feature = "dbus")]
use std::thread::JoinHandle;

#[cfg(feature = "dbus")]
use smithay::reexports::calloop::channel;
#[cfg(feature = "dbus")]
use smithay::reexports::calloop::channel::Channel;
use x11rb::connection::Connection as X11Connection;
use x11rb::protocol::xproto::AtomEnum;
use x11rb::protocol::xproto::ClientMessageEvent;
use x11rb::protocol::xproto::ConnectionExt as XprotoConnectionExt;
use x11rb::protocol::xproto::CreateWindowAux;
use x11rb::protocol::xproto::EventMask;
use x11rb::protocol::xproto::ImageOrder;
use x11rb::protocol::xproto::PropMode;
use x11rb::protocol::xproto::WindowClass;
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

use crate::prelude::*;
use crate::xwayland_xdg_shell::compositor::connect_x11_display;
use crate::xwayland_xdg_shell::format_xft_dpi;
use crate::xwayland_xdg_shell::round_to_i32_half_up;
use crate::xwayland_xdg_shell::xft_dpi_for_scale;

const MAX_RESOURCE_MANAGER_WORDS: u32 = 262_144; // 1 MiB

x11rb::atom_manager! {
    XSettingsAtoms: XSettingsAtomsCookie {
        _XSETTINGS_S0,
        _XSETTINGS_SETTINGS,
        MANAGER,
        RESOURCE_MANAGER,
    }
}

/// Closed enum for `org.gnome.desktop.interface` `font-hinting`.
#[cfg(any(feature = "dbus", test))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum FontHinting {
    None,
    Slight,
    Medium,
    Full,
}

#[cfg(any(feature = "dbus", test))]
impl FontHinting {
    pub(crate) fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "hintnone" => Some(Self::None),
            "slight" | "hintslight" => Some(Self::Slight),
            "medium" | "hintmedium" => Some(Self::Medium),
            "full" | "hintfull" => Some(Self::Full),
            _ => None,
        }
    }

    pub(crate) const fn as_fontconfig_const(self) -> &'static str {
        match self {
            Self::None => "hintnone",
            Self::Slight => "hintslight",
            Self::Medium => "hintmedium",
            Self::Full => "hintfull",
        }
    }
}

/// Closed enum for `org.gnome.desktop.interface` `font-antialiasing`.
#[cfg(any(feature = "dbus", test))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum FontAntialiasing {
    None,
    Grayscale,
    Rgba,
}

#[cfg(any(feature = "dbus", test))]
impl FontAntialiasing {
    pub(crate) fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "grayscale" => Some(Self::Grayscale),
            "rgba" => Some(Self::Rgba),
            _ => None,
        }
    }
}

/// Closed enum for `org.gnome.desktop.interface` `font-rgba-order`.
#[cfg(any(feature = "dbus", test))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum FontRgbaOrder {
    Rgb,
    Bgr,
    Vrgb,
    Vbgr,
}

#[cfg(any(feature = "dbus", test))]
impl FontRgbaOrder {
    pub(crate) fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rgb" => Some(Self::Rgb),
            "bgr" => Some(Self::Bgr),
            "vrgb" => Some(Self::Vrgb),
            "vbgr" => Some(Self::Vbgr),
            _ => None,
        }
    }

    pub(crate) const fn as_fontconfig_const(self) -> &'static str {
        match self {
            Self::Rgb => "rgb",
            Self::Bgr => "bgr",
            Self::Vrgb => "vrgb",
            Self::Vbgr => "vbgr",
        }
    }
}

/// Closed enum for `org.gnome.desktop.interface` `lcdfilter`.
#[cfg(any(feature = "dbus", test))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum FontLcdFilter {
    None,
    Default,
    Light,
    Legacy,
}

#[cfg(any(feature = "dbus", test))]
impl FontLcdFilter {
    pub(crate) fn from_portal_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "lcdnone" => Some(Self::None),
            "default" | "lcddefault" => Some(Self::Default),
            "light" | "lcdlight" => Some(Self::Light),
            "legacy" | "lcdlegacy" => Some(Self::Legacy),
            _ => None,
        }
    }

    pub(crate) const fn as_fontconfig_const(self) -> &'static str {
        match self {
            Self::None => "lcdnone",
            Self::Default => "lcddefault",
            Self::Light => "lcdlight",
            Self::Legacy => "lcdlegacy",
        }
    }
}

/// Validated subset of `org.gnome.desktop.interface` keys affecting Xft
/// rendering and DPI.
#[cfg(any(feature = "dbus", test))]
#[derive(Debug, Copy, Clone, Default, PartialEq)]
pub(crate) struct PortalFontSettings {
    pub(crate) font_hinting: Option<FontHinting>,
    pub(crate) font_antialiasing: Option<FontAntialiasing>,
    pub(crate) font_rgba_order: Option<FontRgbaOrder>,
    pub(crate) lcdfilter: Option<FontLcdFilter>,
    pub(crate) text_scaling_factor: Option<f64>,
}

/// Resolved Xft settings ready to serialize into XSETTINGS and
/// `RESOURCE_MANAGER`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct XftSettings {
    pub(crate) antialias: Option<bool>,
    pub(crate) hinting: Option<bool>,
    pub(crate) hintstyle: Option<&'static str>,
    pub(crate) rgba: Option<&'static str>,
    pub(crate) lcdfilter: Option<&'static str>,
    pub(crate) dpi: f64,
    pub(crate) dpi_1024: i32,
    pub(crate) gdk_scale: i32,
    pub(crate) gdk_unscaled_dpi_1024: i32,
}

impl XftSettings {
    fn from_scale(output_scale: f64, text_scale: f64) -> Self {
        let clamped_scale = if output_scale.is_finite() {
            output_scale.clamp(0.25, 8.0)
        } else {
            1.0
        };
        let gdk_scale = (clamped_scale.floor() as i32).max(1);
        let dpi = xft_dpi_for_scale(clamped_scale, text_scale);
        let unscaled_dpi = xft_dpi_for_scale(clamped_scale / f64::from(gdk_scale), text_scale);
        Self {
            antialias: None,
            hinting: None,
            hintstyle: None,
            rgba: None,
            lcdfilter: None,
            dpi,
            dpi_1024: round_to_i32_half_up(dpi * 1024.0).max(1024),
            gdk_scale,
            gdk_unscaled_dpi_1024: round_to_i32_half_up(unscaled_dpi * 1024.0).max(1024),
        }
    }

    #[cfg(not(any(feature = "dbus", test)))]
    pub(crate) fn for_output_scale(output_scale: f64) -> Self {
        Self::from_scale(output_scale, 1.0)
    }

    /// Resolves `portal` font preferences (matching `shellfwd`'s closed-enum
    /// derivation for `rgba` and `lcdfilter`) combined with `output_scale`.
    #[cfg(any(feature = "dbus", test))]
    pub(crate) fn resolve(portal: &PortalFontSettings, output_scale: f64) -> Self {
        let (hinting, hintstyle) = match portal.font_hinting {
            Some(FontHinting::None) => (Some(false), Some(FontHinting::None.as_fontconfig_const())),
            Some(style) => (Some(true), Some(style.as_fontconfig_const())),
            None => (None, None),
        };
        let (antialias, rgba, derived_lcdfilter) = match portal.font_antialiasing {
            Some(FontAntialiasing::None) => (
                Some(false),
                Some("none"),
                Some(FontLcdFilter::None.as_fontconfig_const()),
            ),
            Some(FontAntialiasing::Grayscale) => (
                Some(true),
                Some("none"),
                Some(FontLcdFilter::None.as_fontconfig_const()),
            ),
            Some(FontAntialiasing::Rgba) => {
                let order = portal
                    .font_rgba_order
                    .unwrap_or(FontRgbaOrder::Rgb)
                    .as_fontconfig_const();
                (
                    Some(true),
                    Some(order),
                    Some(FontLcdFilter::Default.as_fontconfig_const()),
                )
            },
            None => (
                None,
                portal
                    .font_rgba_order
                    .map(FontRgbaOrder::as_fontconfig_const),
                None,
            ),
        };
        let lcdfilter = portal
            .lcdfilter
            .map(FontLcdFilter::as_fontconfig_const)
            .or(derived_lcdfilter);
        let text_scale = portal.text_scaling_factor.unwrap_or(1.0);
        Self {
            antialias,
            hinting,
            hintstyle,
            rgba,
            lcdfilter,
            ..Self::from_scale(output_scale, text_scale)
        }
    }
}

/// Wire byte order used by the XSETTINGS 0.5 binary property format.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum XSettingsByteOrder {
    LsbFirst,
    MsbFirst,
}

impl XSettingsByteOrder {
    pub(crate) fn from_image_order(order: ImageOrder) -> Self {
        if order == ImageOrder::MSB_FIRST {
            Self::MsbFirst
        } else {
            Self::LsbFirst
        }
    }

    const fn as_byte(self) -> u8 {
        match self {
            Self::LsbFirst => 0,
            Self::MsbFirst => 1,
        }
    }

    fn write_u16(self, out: &mut Vec<u8>, value: u16) {
        match self {
            Self::LsbFirst => out.extend_from_slice(&value.to_le_bytes()),
            Self::MsbFirst => out.extend_from_slice(&value.to_be_bytes()),
        }
    }

    fn write_u32(self, out: &mut Vec<u8>, value: u32) {
        match self {
            Self::LsbFirst => out.extend_from_slice(&value.to_le_bytes()),
            Self::MsbFirst => out.extend_from_slice(&value.to_be_bytes()),
        }
    }

    fn write_i32(self, out: &mut Vec<u8>, value: i32) {
        match self {
            Self::LsbFirst => out.extend_from_slice(&value.to_le_bytes()),
            Self::MsbFirst => out.extend_from_slice(&value.to_be_bytes()),
        }
    }
}

/// Typed value stored in an [`XSettingsStore`].
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum XSettingsValue {
    Integer(i32),
    String(String),
    Color([u16; 4]),
}

impl XSettingsValue {
    const fn type_byte(&self) -> u8 {
        match self {
            Self::Integer(_) => 0,
            Self::String(_) => 1,
            Self::Color(_) => 2,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct XSettingsEntry {
    value: XSettingsValue,
    last_change_serial: u32,
}

const fn pad4(len: usize) -> usize {
    (4 - (len % 4)) % 4
}

/// Deterministic, sorted XSETTINGS 0.5 state table tracking per-key
/// `last_change_serial` and bumping the global serial once per mutated batch.
#[derive(Debug, Default, Clone, Eq, PartialEq)]
pub(crate) struct XSettingsStore {
    serial: u32,
    entries: BTreeMap<String, XSettingsEntry>,
}

impl XSettingsStore {
    #[cfg(test)]
    pub(crate) const fn serial(&self) -> u32 {
        self.serial
    }

    /// Synchronizes all keys in `desired` (inserting/updating `Some`, removing
    /// `None`). Returns `true` when at least one entry changed and increments
    /// `serial` once for the batch.
    pub(crate) fn sync_entries(&mut self, desired: &[(&str, Option<XSettingsValue>)]) -> bool {
        let next_serial = self.serial.wrapping_add(1);
        let mut changed = false;
        for (name, value) in desired {
            match value {
                Some(new_value) => {
                    let unchanged = self
                        .entries
                        .get(*name)
                        .is_some_and(|entry| &entry.value == new_value);
                    if !unchanged {
                        self.entries.insert(
                            (*name).to_string(),
                            XSettingsEntry {
                                value: new_value.clone(),
                                last_change_serial: next_serial,
                            },
                        );
                        changed = true;
                    }
                },
                None => {
                    if self.entries.remove(*name).is_some() {
                        changed = true;
                    }
                },
            }
        }
        if changed {
            self.serial = next_serial;
        }
        changed
    }

    /// Encodes the store in XSETTINGS 0.5 binary format using `byte_order`.
    pub(crate) fn encode(&self, byte_order: XSettingsByteOrder) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + self.entries.len() * 32);
        out.push(byte_order.as_byte());
        out.extend_from_slice(&[0u8; 3]);
        byte_order.write_u32(&mut out, self.serial);
        let count = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        byte_order.write_u32(&mut out, count);

        for (name, entry) in &self.entries {
            let name_bytes = name.as_bytes();
            let Ok(name_len) = u16::try_from(name_bytes.len()) else {
                continue;
            };
            out.push(entry.value.type_byte());
            out.push(0u8);
            byte_order.write_u16(&mut out, name_len);
            out.extend_from_slice(name_bytes);
            out.resize(out.len() + pad4(name_bytes.len()), 0u8);
            byte_order.write_u32(&mut out, entry.last_change_serial);
            match &entry.value {
                XSettingsValue::Integer(val) => byte_order.write_i32(&mut out, *val),
                XSettingsValue::String(val) => {
                    let bytes = val.as_bytes();
                    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
                    let capped = &bytes[..len as usize];
                    byte_order.write_u32(&mut out, len);
                    out.extend_from_slice(capped);
                    out.resize(out.len() + pad4(capped.len()), 0u8);
                },
                XSettingsValue::Color(rgba) => {
                    for &component in rgba {
                        byte_order.write_u16(&mut out, component);
                    }
                },
            }
        }
        out
    }
}

fn sanitize_xresource_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\0' | '\r' | '\n' => {},
            '\\' => out.push_str("\\\\"),
            other => out.push(other),
        }
    }
    out
}

/// Merges `entries` (`(key, value)`) into an existing `RESOURCE_MANAGER`
/// string, replacing and deduplicating matching keys while preserving unrelated
/// user properties, comments, and blank lines.
pub(crate) fn merge_resource_manager(existing: &str, entries: &[(&str, &str)]) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut replaced = vec![false; entries.len()];
    for line in existing.lines() {
        let trimmed = line.trim_start();
        let matched = if trimmed.starts_with('!') || trimmed.starts_with('#') {
            None
        } else {
            trimmed.split_once(':').and_then(|(key, _)| {
                let key = key.trim_end();
                entries.iter().position(|(k, _)| *k == key)
            })
        };
        if let Some(idx) = matched {
            if !replaced[idx] {
                let (key, val) = entries[idx];
                lines.push(format!("{key}:\t{}", sanitize_xresource_value(val)));
                replaced[idx] = true;
            }
        } else {
            lines.push(line.to_string());
        }
    }
    for (idx, &(key, val)) in entries.iter().enumerate() {
        if !replaced[idx] {
            lines.push(format!("{key}:\t{}", sanitize_xresource_value(val)));
        }
    }
    if lines.is_empty() {
        String::new()
    } else {
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }
}

/// Owns a dedicated unmapped 1x1 `override_redirect` X11 window claiming
/// `_XSETTINGS_S0`, broadcasts ICCCM section 2.8 `MANAGER` notifications on
/// claim/re-claim, writes `_XSETTINGS_SETTINGS` in server byte order, and merges
/// `Xft.*` keys into root `RESOURCE_MANAGER`.
pub(crate) struct XSettingsPublisher {
    conn: RustConnection,
    root: u32,
    owner: u32,
    byte_order: XSettingsByteOrder,
    atoms: XSettingsAtoms,
    store: XSettingsStore,
    published_once: bool,
    last_resource_entries: Vec<(String, String)>,
}

impl fmt::Debug for XSettingsPublisher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("XSettingsPublisher")
            .field("root", &self.root)
            .field("owner", &self.owner)
            .field("byte_order", &self.byte_order)
            .field("serial", &self.store.serial)
            .finish_non_exhaustive()
    }
}

impl XSettingsPublisher {
    pub(crate) fn connect(display_number: u32, auth_cookie: Option<[u8; 16]>) -> Result<Self> {
        let (conn, screen_num) =
            connect_x11_display(display_number, auth_cookie).location(loc!())?;
        let setup = conn.setup();
        let screen = &setup.roots[screen_num];
        let root = screen.root;
        let root_depth = screen.root_depth;
        let byte_order = XSettingsByteOrder::from_image_order(setup.image_byte_order);
        let atoms = XSettingsAtoms::new(&conn)
            .location(loc!())?
            .reply()
            .location(loc!())?;
        let owner = conn.generate_id().location(loc!())?;
        conn.create_window(
            root_depth,
            owner,
            root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_OUTPUT,
            x11rb::COPY_FROM_PARENT,
            &CreateWindowAux::new().override_redirect(1),
        )
        .location(loc!())?;
        Ok(Self {
            conn,
            root,
            owner,
            byte_order,
            atoms,
            store: XSettingsStore::default(),
            published_once: false,
            last_resource_entries: Vec::new(),
        })
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) const fn owner_window(&self) -> u32 {
        self.owner
    }

    /// Publishes `settings` to `_XSETTINGS_SETTINGS` (claiming `_XSETTINGS_S0`
    /// and broadcasting `MANAGER` when needed) and merges `Xft.*` into root
    /// `RESOURCE_MANAGER`.
    ///
    /// Publishes `Gdk/WindowScalingFactor` (`floor(client_scale).max(1)`)
    /// alongside `Gdk/UnscaledDPI` divided by `Gdk/WindowScalingFactor` so
    /// GTK3 clients and legacy Xft clients match `client_scale` without
    /// double-scaling.
    pub(crate) fn publish(&mut self, settings: &XftSettings) -> Result<()> {
        let xsettings_changed = self.store.sync_entries(&[
            (
                "Xft/Antialias",
                settings
                    .antialias
                    .map(|v| XSettingsValue::Integer(i32::from(v))),
            ),
            (
                "Xft/Hinting",
                settings
                    .hinting
                    .map(|v| XSettingsValue::Integer(i32::from(v))),
            ),
            (
                "Xft/HintStyle",
                settings
                    .hintstyle
                    .map(|v| XSettingsValue::String(v.to_string())),
            ),
            (
                "Xft/RGBA",
                settings.rgba.map(|v| XSettingsValue::String(v.to_string())),
            ),
            (
                "Xft/Lcdfilter",
                settings
                    .lcdfilter
                    .map(|v| XSettingsValue::String(v.to_string())),
            ),
            ("Xft/DPI", Some(XSettingsValue::Integer(settings.dpi_1024))),
            (
                "Gdk/WindowScalingFactor",
                Some(XSettingsValue::Integer(settings.gdk_scale)),
            ),
            (
                "Gdk/UnscaledDPI",
                Some(XSettingsValue::Integer(settings.gdk_unscaled_dpi_1024)),
            ),
        ]);

        let current_owner = self
            .conn
            .get_selection_owner(self.atoms._XSETTINGS_S0)
            .location(loc!())?
            .reply()
            .map(|r| r.owner)
            .unwrap_or(x11rb::NONE);
        let need_claim = !self.published_once || current_owner != self.owner;
        let mut wrote_any = false;

        if xsettings_changed || need_claim {
            let encoded = self.store.encode(self.byte_order);
            self.conn
                .change_property8(
                    PropMode::REPLACE,
                    self.owner,
                    self.atoms._XSETTINGS_SETTINGS,
                    self.atoms._XSETTINGS_SETTINGS,
                    &encoded,
                )
                .location(loc!())?;
            wrote_any = true;
        }
        if need_claim {
            self.conn
                .set_selection_owner(self.owner, self.atoms._XSETTINGS_S0, x11rb::CURRENT_TIME)
                .location(loc!())?;
            let msg = ClientMessageEvent::new(
                32,
                self.root,
                self.atoms.MANAGER,
                [
                    x11rb::CURRENT_TIME,
                    self.atoms._XSETTINGS_S0,
                    self.owner,
                    0,
                    0,
                ],
            );
            self.conn
                .send_event(false, self.root, EventMask::STRUCTURE_NOTIFY, msg)
                .location(loc!())?;
            wrote_any = true;
        }

        let mut resource_entries: Vec<(String, String)> = Vec::with_capacity(6);
        if let Some(aa) = settings.antialias {
            resource_entries.push(("Xft.antialias".to_string(), i32::from(aa).to_string()));
        }
        if let Some(hinting) = settings.hinting {
            resource_entries.push(("Xft.hinting".to_string(), i32::from(hinting).to_string()));
        }
        if let Some(style) = settings.hintstyle {
            resource_entries.push(("Xft.hintstyle".to_string(), style.to_string()));
        }
        if let Some(rgba) = settings.rgba {
            resource_entries.push(("Xft.rgba".to_string(), rgba.to_string()));
        }
        if let Some(lcd) = settings.lcdfilter {
            resource_entries.push(("Xft.lcdfilter".to_string(), lcd.to_string()));
        }
        resource_entries.push(("Xft.dpi".to_string(), format_xft_dpi(settings.dpi)));

        if !self.published_once || self.last_resource_entries != resource_entries {
            let existing_bytes = self
                .conn
                .get_property(
                    false,
                    self.root,
                    self.atoms.RESOURCE_MANAGER,
                    AtomEnum::STRING,
                    0,
                    MAX_RESOURCE_MANAGER_WORDS,
                )
                .location(loc!())?
                .reply()
                .map(|r| r.value)
                .unwrap_or_default();
            let existing = String::from_utf8_lossy(&existing_bytes);
            let refs: Vec<(&str, &str)> = resource_entries
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let merged = merge_resource_manager(&existing, &refs);
            self.conn
                .change_property8(
                    PropMode::REPLACE,
                    self.root,
                    self.atoms.RESOURCE_MANAGER,
                    AtomEnum::STRING,
                    merged.as_bytes(),
                )
                .location(loc!())?;
            self.last_resource_entries = resource_entries;
            wrote_any = true;
        }

        if wrote_any {
            self.conn.sync().location(loc!())?;
        }
        self.published_once = true;
        Ok(())
    }
}

impl Drop for XSettingsPublisher {
    fn drop(&mut self) {
        let _ = self.conn.destroy_window(self.owner);
        let _ = self.conn.flush();
    }
}

#[cfg(feature = "dbus")]
mod dbus_impl {
    use std::collections::HashMap;
    use std::collections::VecDeque;
    use std::future::Future;
    use std::future::poll_fn;
    use std::pin::Pin;
    use std::pin::pin;
    use std::sync::Condvar;
    use std::sync::Mutex;
    use std::task::Poll;
    use std::task::Waker;
    use std::time::Duration;

    use futures_core::Stream;
    use smithay::reexports::calloop::channel::Sender;
    use zbus::Connection;
    use zbus::MatchRule;
    use zbus::MessageStream;
    use zbus::ObjectPath;
    use zbus::OwnedVariant;
    use zbus::Variant;
    use zbus::connection::Builder as ConnectionBuilder;
    use zbus::message::Message;
    use zbus::message::Type as MessageType;

    use crate::prelude::*;
    use crate::time::BootTime;
    use crate::xwayland_xdg_shell::xsettings::FontAntialiasing;
    use crate::xwayland_xdg_shell::xsettings::FontHinting;
    use crate::xwayland_xdg_shell::xsettings::FontLcdFilter;
    use crate::xwayland_xdg_shell::xsettings::FontRgbaOrder;
    use crate::xwayland_xdg_shell::xsettings::PortalFontSettings;

    const DBUS_DEST: &str = "org.freedesktop.DBus";
    const DBUS_PATH: &str = "/org/freedesktop/DBus";
    const DBUS_IFACE: &str = "org.freedesktop.DBus";
    const PORTAL_DEST: &str = "org.freedesktop.portal.Desktop";
    pub(super) const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
    pub(super) const PORTAL_SETTINGS_IFACE: &str = "org.freedesktop.portal.Settings";
    pub(super) const GNOME_INTERFACE_NS: &str = "org.gnome.desktop.interface";

    const WATCHED_KEYS: [&str; 5] = [
        "font-hinting",
        "font-antialiasing",
        "font-rgba-order",
        "lcdfilter",
        "text-scaling-factor",
    ];
    const DBUS_METHOD_TIMEOUT: Duration = Duration::from_secs(5);
    const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
    const MAX_BACKOFF: Duration = Duration::from_secs(60);
    const STABILITY_WINDOW: Duration = Duration::from_secs(30);
    const MAX_BUFFERED_SIGNALS: usize = 64;
    const MAX_VARIANT_DEPTH: usize = 8;

    #[derive(Debug)]
    pub(super) enum PortalSignal {
        SettingChanged { key: String, value: OwnedVariant },
        PortalOwnerAppeared,
    }

    pub(super) fn peel_variant<'a>(mut value: &'a Variant<'a>) -> &'a Variant<'a> {
        for _ in 0..MAX_VARIANT_DEPTH {
            match value {
                Variant::Variant(inner) => value = inner,
                other => return other,
            }
        }
        value
    }

    pub(super) fn apply_portal_variant(
        settings: &mut PortalFontSettings,
        key: &str,
        value: &Variant<'_>,
    ) -> bool {
        let before = *settings;
        let inner = peel_variant(value);
        match key {
            "font-hinting" => {
                if let Variant::Str(s) = inner
                    && let Some(parsed) = FontHinting::from_portal_str(s.as_str())
                {
                    settings.font_hinting = Some(parsed);
                }
            },
            "font-antialiasing" => {
                if let Variant::Str(s) = inner
                    && let Some(parsed) = FontAntialiasing::from_portal_str(s.as_str())
                {
                    settings.font_antialiasing = Some(parsed);
                }
            },
            "font-rgba-order" => {
                if let Variant::Str(s) = inner
                    && let Some(parsed) = FontRgbaOrder::from_portal_str(s.as_str())
                {
                    settings.font_rgba_order = Some(parsed);
                }
            },
            "lcdfilter" => {
                if let Variant::Str(s) = inner
                    && let Some(parsed) = FontLcdFilter::from_portal_str(s.as_str())
                {
                    settings.lcdfilter = Some(parsed);
                }
            },
            "text-scaling-factor" => {
                if let Variant::F64(factor) = inner
                    && factor.is_finite()
                    && (0.25..=4.0).contains(factor)
                {
                    settings.text_scaling_factor = Some(*factor);
                }
            },
            _ => {},
        }
        *settings != before
    }

    pub(super) fn parse_portal_signal(msg: &Message) -> Option<PortalSignal> {
        if msg.message_type() != MessageType::Signal {
            return None;
        }
        let header = msg.header();
        let path = header.path().map(ObjectPath::as_str)?;
        let iface = header.interface()?.as_str();
        let member = header.member()?.as_str();
        if path == PORTAL_PATH && iface == PORTAL_SETTINGS_IFACE && member == "SettingChanged" {
            let (namespace, key, value): (String, String, OwnedVariant) =
                msg.body().deserialize().ok()?;
            if namespace == GNOME_INTERFACE_NS && WATCHED_KEYS.contains(&key.as_str()) {
                return Some(PortalSignal::SettingChanged { key, value });
            }
            return None;
        }
        if path == DBUS_PATH && iface == DBUS_IFACE && member == "NameOwnerChanged" {
            let (name, _old_owner, new_owner): (String, String, String) =
                msg.body().deserialize().ok()?;
            if name == PORTAL_DEST && !new_owner.is_empty() {
                return Some(PortalSignal::PortalOwnerAppeared);
            }
        }
        None
    }

    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    enum WatcherExit {
        Stopped,
        Unavailable,
        Disconnected,
    }

    pub(super) struct SharedWatcher {
        pub(super) stopped: bool,
        pub(super) waker: Option<Waker>,
    }

    impl SharedWatcher {
        pub(super) const fn new() -> Self {
            Self {
                stopped: false,
                waker: None,
            }
        }
    }

    fn is_stopped(shared: &(Mutex<SharedWatcher>, Condvar)) -> bool {
        shared.0.lock().unwrap().stopped
    }

    fn sleep_until_stopped(shared: &(Mutex<SharedWatcher>, Condvar), delay: Duration) -> bool {
        let deadline = BootTime::now() + delay;
        let mut guard = shared.0.lock().unwrap();
        while !guard.stopped {
            let remaining = deadline.saturating_duration_since(BootTime::now());
            if remaining.is_zero() {
                return true;
            }
            let (next_guard, _) = shared.1.wait_timeout(guard, remaining).unwrap();
            guard = next_guard;
        }
        false
    }

    fn run_until_stopped<F: Future<Output = WatcherExit>>(
        shared: &(Mutex<SharedWatcher>, Condvar),
        future: F,
    ) -> WatcherExit {
        zbus::block_on(async {
            let outcome = {
                let mut future = pin!(future);
                poll_fn(|cx| {
                    {
                        let mut guard = shared.0.lock().unwrap();
                        if guard.stopped {
                            guard.waker = None;
                            return Poll::Ready(WatcherExit::Stopped);
                        }
                        if !guard
                            .waker
                            .as_ref()
                            .is_some_and(|existing| existing.will_wake(cx.waker()))
                        {
                            guard.waker = Some(cx.waker().clone());
                        }
                    }
                    future.as_mut().poll(cx)
                })
                .await
            };
            shared.0.lock().unwrap().waker = None;
            outcome
        })
    }

    async fn next_message(stream: &mut MessageStream) -> Option<zbus::Result<Message>> {
        poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
    }

    async fn run_rpc_draining_stream<T, F>(
        stream: &mut MessageStream,
        rpc: F,
        buffered: &mut VecDeque<PortalSignal>,
    ) -> (T, bool)
    where
        F: Future<Output = T>,
    {
        let mut rpc = pin!(rpc);
        let mut stream_ended = false;
        poll_fn(|cx| {
            if !stream_ended {
                loop {
                    match Pin::new(&mut *stream).poll_next(cx) {
                        Poll::Ready(Some(Ok(msg))) => {
                            if let Some(parsed) = parse_portal_signal(&msg)
                                && buffered.len() < MAX_BUFFERED_SIGNALS
                            {
                                buffered.push_back(parsed);
                            }
                        },
                        Poll::Ready(Some(Err(_)) | None) => {
                            stream_ended = true;
                            break;
                        },
                        Poll::Pending => break,
                    }
                }
            }
            match rpc.as_mut().poll(cx) {
                Poll::Ready(val) => Poll::Ready((val, stream_ended)),
                Poll::Pending => Poll::Pending,
            }
        })
        .await
    }

    async fn dbus_add_match(conn: &Connection, rule: &MatchRule<'_>) -> zbus::Result<()> {
        let rule_str = rule.to_string();
        conn.call_method(
            Some(DBUS_DEST),
            DBUS_PATH,
            Some(DBUS_IFACE),
            "AddMatch",
            &(rule_str.as_str(),),
        )
        .await?;
        Ok(())
    }

    async fn read_portal_snapshot(
        conn: &Connection,
        stream: &mut MessageStream,
        buffered: &mut VecDeque<PortalSignal>,
    ) -> (Option<PortalFontSettings>, bool) {
        let (has_owner_res, ended) = run_rpc_draining_stream(
            stream,
            conn.call_method(
                Some(DBUS_DEST),
                DBUS_PATH,
                Some(DBUS_IFACE),
                "NameHasOwner",
                &(PORTAL_DEST,),
            ),
            buffered,
        )
        .await;
        if ended {
            return (None, true);
        }
        let owned = has_owner_res
            .ok()
            .and_then(|reply| reply.body().deserialize::<bool>().ok())
            .unwrap_or(false);
        if !owned {
            return (None, false);
        }

        let mut settings = PortalFontSettings::default();
        let (read_all_res, ended) = run_rpc_draining_stream(
            stream,
            conn.call_method(
                Some(PORTAL_DEST),
                PORTAL_PATH,
                Some(PORTAL_SETTINGS_IFACE),
                "ReadAll",
                &(&[GNOME_INTERFACE_NS][..],),
            ),
            buffered,
        )
        .await;
        if ended {
            return (None, true);
        }
        if let Ok(reply) = read_all_res
            && let Ok(namespaces) = reply
                .body()
                .deserialize::<HashMap<String, HashMap<String, OwnedVariant>>>()
        {
            if let Some(entries) = namespaces.get(GNOME_INTERFACE_NS) {
                for (key, value) in entries {
                    apply_portal_variant(&mut settings, key, value);
                }
            }
            return (Some(settings), false);
        }

        // Fall back to `ReadOne` (v2) and double-boxed `Read` (v1).
        for key in WATCHED_KEYS {
            for method in ["ReadOne", "Read"] {
                let (res, ended) = run_rpc_draining_stream(
                    stream,
                    conn.call_method(
                        Some(PORTAL_DEST),
                        PORTAL_PATH,
                        Some(PORTAL_SETTINGS_IFACE),
                        method,
                        &(GNOME_INTERFACE_NS, key),
                    ),
                    buffered,
                )
                .await;
                if ended {
                    return (None, true);
                }
                if let Ok(reply) = res
                    && let Ok(value) = reply.body().deserialize::<OwnedVariant>()
                {
                    apply_portal_variant(&mut settings, key, &value);
                    break;
                }
            }
        }
        (Some(settings), false)
    }

    async fn run_once(
        shared: &(Mutex<SharedWatcher>, Condvar),
        tx: &Sender<PortalFontSettings>,
        last_sent: &mut PortalFontSettings,
    ) -> WatcherExit {
        let conn = match ConnectionBuilder::session()
            .method_timeout(DBUS_METHOD_TIMEOUT)
            .build()
            .await
        {
            Ok(conn) => conn,
            Err(err) => {
                debug!("Session D-Bus unavailable; skipping portal Xft settings watch: {err}");
                return WatcherExit::Unavailable;
            },
        };

        let Ok(setting_rule) = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .path(PORTAL_PATH)
            .interface(PORTAL_SETTINGS_IFACE)
            .member("SettingChanged")
            .build()
        else {
            return WatcherExit::Disconnected;
        };
        let Ok(owner_rule) = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(DBUS_DEST)
            .path(DBUS_PATH)
            .interface(DBUS_IFACE)
            .member("NameOwnerChanged")
            .build()
        else {
            return WatcherExit::Disconnected;
        };
        // Register match rules before constructing `MessageStream` so no
        // `SettingChanged` signal is missed between snapshot and watch loop.
        if let Err(err) = dbus_add_match(&conn, &setting_rule).await {
            debug!("Failed to subscribe to portal SettingChanged: {err}");
            return WatcherExit::Disconnected;
        }
        if let Err(err) = dbus_add_match(&conn, &owner_rule).await {
            debug!("Failed to subscribe to portal NameOwnerChanged: {err}");
            return WatcherExit::Disconnected;
        }

        let mut stream = MessageStream::from(&conn);
        let mut buffered = VecDeque::new();
        let (snapshot, ended) = read_portal_snapshot(&conn, &mut stream, &mut buffered).await;
        if ended {
            return WatcherExit::Disconnected;
        }
        if let Some(settings) = snapshot
            && settings != *last_sent
        {
            *last_sent = settings;
            if is_stopped(shared) || tx.send(settings).is_err() {
                return WatcherExit::Stopped;
            }
        }

        loop {
            let signal = if let Some(sig) = buffered.pop_front() {
                sig
            } else {
                match next_message(&mut stream).await {
                    Some(Ok(msg)) => {
                        let Some(sig) = parse_portal_signal(&msg) else {
                            continue;
                        };
                        sig
                    },
                    Some(Err(err)) => {
                        debug!("Portal Xft settings D-Bus stream error: {err}");
                        return WatcherExit::Disconnected;
                    },
                    None => {
                        debug!("Portal Xft settings D-Bus stream closed.");
                        return WatcherExit::Disconnected;
                    },
                }
            };
            match signal {
                PortalSignal::SettingChanged { key, value } => {
                    let mut next = *last_sent;
                    if apply_portal_variant(&mut next, &key, &value) {
                        *last_sent = next;
                        if is_stopped(shared) || tx.send(next).is_err() {
                            return WatcherExit::Stopped;
                        }
                    }
                },
                PortalSignal::PortalOwnerAppeared => {
                    let (snapshot, ended) =
                        read_portal_snapshot(&conn, &mut stream, &mut buffered).await;
                    if ended {
                        return WatcherExit::Disconnected;
                    }
                    if let Some(settings) = snapshot
                        && settings != *last_sent
                    {
                        *last_sent = settings;
                        if is_stopped(shared) || tx.send(settings).is_err() {
                            return WatcherExit::Stopped;
                        }
                    }
                },
            }
        }
    }

    pub(super) fn run_watcher(
        shared: &(Mutex<SharedWatcher>, Condvar),
        tx: &Sender<PortalFontSettings>,
    ) {
        let mut delay = INITIAL_BACKOFF;
        let mut last_sent = PortalFontSettings::default();
        loop {
            if is_stopped(shared) {
                break;
            }
            let started_at = BootTime::now();
            let outcome = run_until_stopped(shared, run_once(shared, tx, &mut last_sent));
            if outcome == WatcherExit::Stopped || is_stopped(shared) {
                break;
            }
            if outcome == WatcherExit::Disconnected
                && BootTime::now().saturating_duration_since(started_at) >= STABILITY_WINDOW
            {
                delay = INITIAL_BACKOFF;
            }
            if outcome == WatcherExit::Disconnected {
                debug!(
                    ?delay,
                    "Portal Xft settings watcher disconnected; retrying with backoff."
                );
            }
            if !sleep_until_stopped(shared, delay) {
                break;
            }
            delay = delay.saturating_mul(2).min(MAX_BACKOFF);
        }
    }
}

/// Non-blocking background watcher for `org.freedesktop.portal.Settings`
/// (`org.gnome.desktop.interface` font keys), delivering validated updates over
/// a `calloop` channel and stopping cleanly on [`Drop`].
#[cfg(feature = "dbus")]
pub(crate) struct PortalSettingsWatcher {
    shared: Arc<(Mutex<dbus_impl::SharedWatcher>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

#[cfg(feature = "dbus")]
impl fmt::Debug for PortalSettingsWatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PortalSettingsWatcher")
            .field("running", &self.thread.is_some())
            .finish()
    }
}

#[cfg(feature = "dbus")]
impl PortalSettingsWatcher {
    pub(crate) fn start() -> (Self, Channel<PortalFontSettings>) {
        let (tx, rx) = channel::channel();
        let shared = Arc::new((Mutex::new(dbus_impl::SharedWatcher::new()), Condvar::new()));
        let thread_shared = Arc::clone(&shared);
        let thread = match thread::Builder::new()
            .name("xwayland-portal-xft".to_string())
            .spawn(move || dbus_impl::run_watcher(&thread_shared, &tx))
        {
            Ok(handle) => Some(handle),
            Err(err) => {
                warn!("Failed to spawn portal Xft settings watcher thread: {err}");
                None
            },
        };
        (Self { shared, thread }, rx)
    }
}

#[cfg(feature = "dbus")]
impl Drop for PortalSettingsWatcher {
    fn drop(&mut self) {
        let waker = {
            let mut guard = self.shared.0.lock().unwrap();
            guard.stopped = true;
            guard.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
        self.shared.1.notify_all();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
#[path = "xsettings_tests.rs"]
mod tests;

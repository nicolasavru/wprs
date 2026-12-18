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

//! `zbus`-backed `org.freedesktop.portal.Settings` remote service (`shellfwdd`)
//! and local observer (`shellfwd`), composite portal + Fontconfig writer, and
//! pure D-Bus variant conversion helpers.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;

use anyhow::Context;
use anyhow::Result;
use nix::errno::Errno;
use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;
use tracing::debug;
use tracing::info;
use tracing::warn;
use zbus::DBusError;
use zbus::blocking::Connection;
use zbus::blocking::MessageIterator;
use zbus::blocking::connection::Builder;
use zbus::fdo;
use zbus::interface;
use zbus::message::Header;
use zbus::message::Message;
use zbus::message::Type as MessageType;
use zbus::names::ErrorName;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::OwnedValue;
use zbus::zvariant::Value;

use crate::dbus::format_session_connect_error;
use crate::dbus::session_bus_builder;
use crate::fontconfig::FontconfigOverlayWriter;
use crate::protocol::AppearanceSettings;
use crate::protocol::FontAntialiasing;
use crate::protocol::FontHinting;
use crate::protocol::FontLcdFilter;
use crate::protocol::FontRgbaOrder;
use crate::protocol::MAX_CURSOR_SIZE;
use crate::protocol::MIN_CURSOR_SIZE;
use crate::protocol::is_safe_button_layout;
use crate::protocol::is_safe_cursor_theme;
use crate::protocol::is_safe_font_name;
use crate::theme::ACCENT_COLOR_KEY;
use crate::theme::APPEARANCE_NAMESPACE;
use crate::theme::AppearanceState;
use crate::theme::BUTTON_LAYOUT_KEY;
use crate::theme::COLOR_SCHEME_KEY;
use crate::theme::CONTRAST_KEY;
use crate::theme::CURSOR_SIZE_KEY;
use crate::theme::CURSOR_THEME_KEY;
use crate::theme::ColorScheme;
use crate::theme::Contrast;
use crate::theme::ENABLE_ANIMATIONS_KEY;
use crate::theme::FONT_ANTIALIASING_KEY;
use crate::theme::FONT_HINTING_KEY;
use crate::theme::FONT_NAME_KEY;
use crate::theme::FONT_RGBA_ORDER_KEY;
use crate::theme::GNOME_INTERFACE_NAMESPACE;
use crate::theme::GNOME_WM_NAMESPACE;
use crate::theme::LCDFILTER_KEY;
use crate::theme::OVERLAY_SCROLLING_KEY;
use crate::theme::PORTAL_BUS_NAME;
use crate::theme::PORTAL_OBJECT_PATH;
use crate::theme::PortalSettingValue;
use crate::theme::REDUCED_MOTION_KEY;
use crate::theme::ReducedMotion;
use crate::theme::SETTINGS_INTERFACE;
use crate::theme::SETTINGS_VERSION;
use crate::theme::TEXT_SCALING_FACTOR_KEY;
use crate::theme::normalize_accent_color;
use crate::theme::normalize_text_scaling_factor;
use crate::theme::read_all_namespaces;
use crate::theme::sanitize_appearance_settings;
use crate::theme::should_claim_portal_desktop;

#[cfg(test)]
#[path = "theme_dbus_tests.rs"]
mod tests;

/// D-Bus error name returned by `org.freedesktop.portal.Settings` `ReadOne` /
/// `Read` when a namespace or key does not exist.
pub const PORTAL_ERROR_NOT_FOUND: &str = "org.freedesktop.portal.Error.NotFound";

const MAX_PENDING_THEME_UPDATES: usize = 64;

/// D-Bus error returned by `org.freedesktop.portal.Settings` `ReadOne` and
/// `Read` for unknown namespaces or keys.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum SettingsError {
    /// Requested setting namespace or key was not found
    /// (`org.freedesktop.portal.Error.NotFound`).
    NotFound(String),
}

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(detail) => write!(f, "{PORTAL_ERROR_NOT_FOUND}: {detail}"),
        }
    }
}

impl Error for SettingsError {}

impl DBusError for SettingsError {
    fn create_reply(&self, call: &Header<'_>) -> zbus::Result<Message> {
        match self {
            Self::NotFound(detail) => Message::error(call, self.name())?.build(detail),
        }
    }

    fn name(&self) -> ErrorName<'_> {
        match self {
            Self::NotFound(_) => ErrorName::from_static_str_unchecked(PORTAL_ERROR_NOT_FOUND),
        }
    }

    fn description(&self) -> Option<&str> {
        match self {
            Self::NotFound(detail) => Some(detail.as_str()),
        }
    }
}

/// Remote `org.freedesktop.portal.Settings` (and optional Fontconfig overlay)
/// abstraction used by `shellfwdd`.
pub trait RemoteThemeBus {
    /// Applies updated desktop appearance, interface, and font-rendering
    /// settings received from a connected `shellfwd` client.
    fn apply_theme(&mut self, settings: AppearanceSettings) -> Result<()>;
}

/// No-op [`RemoteThemeBus`] used when desktop theme sync is disabled or
/// unavailable.
#[derive(Debug, Default, Copy, Clone)]
pub struct NoopRemoteThemeBus;

impl RemoteThemeBus for NoopRemoteThemeBus {
    fn apply_theme(&mut self, _settings: AppearanceSettings) -> Result<()> {
        Ok(())
    }
}

impl<T: RemoteThemeBus> RemoteThemeBus for Option<T> {
    fn apply_theme(&mut self, settings: AppearanceSettings) -> Result<()> {
        match self {
            Some(inner) => inner.apply_theme(settings),
            None => Ok(()),
        }
    }
}

/// Combines an optional remote `org.freedesktop.portal.Settings` D-Bus service
/// and an optional per-session [`FontconfigOverlayWriter`] so either or both
/// can stay active independently (for example, writing the Fontconfig overlay
/// even when `org.freedesktop.portal.Desktop` is already activatable on the
/// remote host).
pub struct CompositeRemoteTheme {
    portal: Option<ZbusRemoteTheme>,
    fontconfig: Option<FontconfigOverlayWriter>,
}

impl CompositeRemoteTheme {
    /// Creates a composite remote theme sink from optional portal and
    /// Fontconfig overlay backends.
    pub fn new(
        portal: Option<ZbusRemoteTheme>,
        fontconfig: Option<FontconfigOverlayWriter>,
    ) -> Self {
        Self { portal, fontconfig }
    }

    /// Returns `true` when at least one backend (portal service or Fontconfig
    /// overlay writer) is active and `shellfwdd` should advertise `CAP_THEME`.
    pub fn is_active(&self) -> bool {
        self.portal.is_some() || self.fontconfig.is_some()
    }
}

impl RemoteThemeBus for CompositeRemoteTheme {
    fn apply_theme(&mut self, settings: AppearanceSettings) -> Result<()> {
        let sanitized = sanitize_appearance_settings(settings);
        let mut first_err: Option<anyhow::Error> = None;

        if let Some(fontconfig) = self.fontconfig.as_mut()
            && let Err(err) = fontconfig.apply_settings(&sanitized)
        {
            first_err = Some(err);
        }
        if let Some(portal) = self.portal.as_mut()
            && let Err(err) = portal.apply_theme(sanitized)
            && first_err.is_none()
        {
            first_err = Some(err);
        }

        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Local `org.freedesktop.portal.Settings` D-Bus observer abstraction used by
/// `shellfwd`.
pub trait LocalThemeBus {
    /// Optional non-blocking file descriptor signaled whenever
    /// [`Self::drain_updates`] has pending appearance updates.
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>>;

    /// Queries the current local portal settings across the allowlisted
    /// namespaces.
    ///
    /// Returns `Ok(None)` when no local `org.freedesktop.portal.Desktop`
    /// service is running or no allowlisted settings are available.
    fn query_current(&mut self) -> Result<Option<AppearanceSettings>>;

    /// Drains any pending local appearance updates in FIFO order.
    fn drain_updates(&mut self) -> Vec<AppearanceSettings>;
}

/// No-op [`LocalThemeBus`] used when `--theme=false` on `shellfwd`.
#[derive(Debug, Default, Copy, Clone)]
pub struct NoopLocalThemeBus;

impl LocalThemeBus for NoopLocalThemeBus {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        None
    }

    fn query_current(&mut self) -> Result<Option<AppearanceSettings>> {
        Ok(None)
    }

    fn drain_updates(&mut self) -> Vec<AppearanceSettings> {
        Vec::new()
    }
}

impl<T: LocalThemeBus> LocalThemeBus for Option<T> {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        self.as_ref().and_then(LocalThemeBus::wakeup_fd)
    }

    fn query_current(&mut self) -> Result<Option<AppearanceSettings>> {
        match self {
            Some(inner) => inner.query_current(),
            None => Ok(None),
        }
    }

    fn drain_updates(&mut self) -> Vec<AppearanceSettings> {
        self.as_mut()
            .map_or_else(Vec::new, LocalThemeBus::drain_updates)
    }
}

fn peel_variant<'a>(mut val: &'a Value<'a>) -> &'a Value<'a> {
    while let Value::Value(inner) = val {
        val = inner;
    }
    val
}

/// Peels any nested D-Bus `Value::Value` variant wrappers and extracts a `u32`.
///
/// Handles single-boxed (`ReadOne` / `SettingChanged`) and double-boxed
/// (`Read` v1) portal variant replies uniformly.
pub fn parse_portal_u32(val: &Value<'_>) -> Option<u32> {
    match peel_variant(val) {
        Value::U32(n) => Some(*n),
        _ => None,
    }
}

/// Peels nested D-Bus variants and extracts an sRGB `(ddd)` triple.
pub fn parse_portal_rgb(val: &Value<'_>) -> Option<[f64; 3]> {
    match peel_variant(val) {
        Value::Structure(structure) => match structure.fields() {
            [Value::F64(r), Value::F64(g), Value::F64(b)] => Some([*r, *g, *b]),
            _ => None,
        },
        _ => None,
    }
}

/// Peels nested D-Bus variants and extracts an `f64`.
pub fn parse_portal_f64(val: &Value<'_>) -> Option<f64> {
    match peel_variant(val) {
        Value::F64(v) => Some(*v),
        _ => None,
    }
}

/// Peels nested D-Bus variants and extracts an `i32`.
pub fn parse_portal_i32(val: &Value<'_>) -> Option<i32> {
    match peel_variant(val) {
        Value::I32(n) => Some(*n),
        _ => None,
    }
}

/// Peels nested D-Bus variants and extracts a `bool`.
pub fn parse_portal_bool(val: &Value<'_>) -> Option<bool> {
    match peel_variant(val) {
        Value::Bool(b) => Some(*b),
        _ => None,
    }
}

/// Peels nested D-Bus variants and extracts a string slice.
pub fn parse_portal_str<'a>(val: &'a Value<'a>) -> Option<&'a str> {
    match peel_variant(val) {
        Value::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

/// Converts a [`PortalSettingValue`] into a single-boxed `zvariant::Value` with
/// the exact freedesktop D-Bus signature (`u`, `(ddd)`, `d`, `i`, `b`, or `s`).
pub fn portal_value_to_zvariant(value: &PortalSettingValue) -> Value<'static> {
    match value {
        PortalSettingValue::U32(n) => Value::U32(*n),
        PortalSettingValue::Rgb([r, g, b]) => Value::from((*r, *g, *b)),
        PortalSettingValue::F64(v) => Value::F64(*v),
        PortalSettingValue::I32(n) => Value::I32(*n),
        PortalSettingValue::Bool(b) => Value::Bool(*b),
        PortalSettingValue::Str(s) => Value::from(s.clone()),
    }
}

/// Converts a [`PortalSettingValue`] into a single-boxed `OwnedValue` for
/// `ReadOne`, `ReadAll`, and `SettingChanged`.
pub fn portal_value_to_owned(value: &PortalSettingValue) -> OwnedValue {
    OwnedValue::try_from(portal_value_to_zvariant(value))
        .expect("PortalSettingValue converts to OwnedValue")
}

/// Wraps a [`PortalSettingValue`] in a double-boxed D-Bus variant (`v`
/// containing `v` containing the inner value) as required by
/// `org.freedesktop.portal.Settings.Read` v1.
pub fn double_boxed_portal_value(value: &PortalSettingValue) -> OwnedValue {
    OwnedValue::try_from(Value::Value(Box::new(portal_value_to_zvariant(value))))
        .expect("boxed PortalSettingValue converts to OwnedValue")
}

/// Wraps `value` in a double-boxed D-Bus variant (`v` containing `v`
/// containing `u`) as required by `org.freedesktop.portal.Settings.Read` v1.
pub fn double_boxed_u32(value: u32) -> OwnedValue {
    double_boxed_portal_value(&PortalSettingValue::U32(value))
}

/// Converts [`read_all_namespaces`] results into the `a{sa{sv}}` map returned
/// by `org.freedesktop.portal.Settings.ReadAll`.
pub fn read_all_dbus_map(
    state: &AppearanceState,
    namespaces: &[String],
) -> HashMap<String, HashMap<String, OwnedValue>> {
    read_all_namespaces(state, namespaces)
        .into_iter()
        .map(|(ns, entries)| {
            let dbus_entries = entries
                .into_iter()
                .map(|(k, v)| (k, portal_value_to_owned(&v)))
                .collect();
            (ns, dbus_entries)
        })
        .collect()
}

/// Applies one raw `(namespace, key, value)` setting observed from a local
/// portal (`ReadAll`, `ReadOne`, `Read`, or `SettingChanged`) onto `settings`.
///
/// Returns `true` when `(namespace, key)` is on the allowlist and `value` had
/// the expected D-Bus type.
pub fn apply_portal_setting(
    settings: &mut AppearanceSettings,
    namespace: &str,
    key: &str,
    value: &Value<'_>,
) -> bool {
    match namespace {
        APPEARANCE_NAMESPACE => match key {
            COLOR_SCHEME_KEY => {
                let Some(raw) = parse_portal_u32(value) else {
                    return false;
                };
                settings.color_scheme = ColorScheme::from_portal_u32(raw).as_u32();
                true
            },
            CONTRAST_KEY => {
                let Some(raw) = parse_portal_u32(value) else {
                    return false;
                };
                settings.contrast = Contrast::from_portal_u32(raw).as_u32();
                true
            },
            ACCENT_COLOR_KEY => {
                let Some(raw) = parse_portal_rgb(value) else {
                    return false;
                };
                settings.accent_color = normalize_accent_color(raw);
                true
            },
            REDUCED_MOTION_KEY => {
                let Some(raw) = parse_portal_u32(value) else {
                    return false;
                };
                settings.reduced_motion = ReducedMotion::from_portal_u32(raw).as_u32();
                true
            },
            _ => false,
        },
        GNOME_INTERFACE_NAMESPACE => match key {
            FONT_NAME_KEY => {
                let Some(raw) = parse_portal_str(value) else {
                    return false;
                };
                settings.font_name = is_safe_font_name(raw).then(|| raw.to_string());
                true
            },
            TEXT_SCALING_FACTOR_KEY => {
                let Some(raw) = parse_portal_f64(value) else {
                    return false;
                };
                settings.text_scaling_factor = normalize_text_scaling_factor(raw);
                true
            },
            CURSOR_THEME_KEY => {
                let Some(raw) = parse_portal_str(value) else {
                    return false;
                };
                settings.cursor_theme = is_safe_cursor_theme(raw).then(|| raw.to_string());
                true
            },
            CURSOR_SIZE_KEY => {
                let Some(raw) = parse_portal_i32(value) else {
                    return false;
                };
                settings.cursor_size = (MIN_CURSOR_SIZE..=MAX_CURSOR_SIZE)
                    .contains(&raw)
                    .then_some(raw);
                true
            },
            ENABLE_ANIMATIONS_KEY => {
                let Some(raw) = parse_portal_bool(value) else {
                    return false;
                };
                settings.enable_animations = Some(raw);
                true
            },
            OVERLAY_SCROLLING_KEY => {
                let Some(raw) = parse_portal_bool(value) else {
                    return false;
                };
                settings.overlay_scrolling = Some(raw);
                true
            },
            FONT_HINTING_KEY => {
                let Some(raw) = parse_portal_str(value) else {
                    return false;
                };
                settings.font_hinting = FontHinting::from_portal_str(raw);
                true
            },
            FONT_ANTIALIASING_KEY => {
                let Some(raw) = parse_portal_str(value) else {
                    return false;
                };
                settings.font_antialiasing = FontAntialiasing::from_portal_str(raw);
                true
            },
            FONT_RGBA_ORDER_KEY => {
                let Some(raw) = parse_portal_str(value) else {
                    return false;
                };
                settings.font_rgba_order = FontRgbaOrder::from_portal_str(raw);
                true
            },
            LCDFILTER_KEY => {
                let Some(raw) = parse_portal_str(value) else {
                    return false;
                };
                settings.lcdfilter = FontLcdFilter::from_portal_str(raw);
                true
            },
            _ => false,
        },
        GNOME_WM_NAMESPACE => match key {
            BUTTON_LAYOUT_KEY => {
                let Some(raw) = parse_portal_str(value) else {
                    return false;
                };
                settings.button_layout = is_safe_button_layout(raw).then(|| raw.to_string());
                true
            },
            _ => false,
        },
        _ => false,
    }
}

fn create_wakeup_eventfd() -> Result<EventFd> {
    EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
        .context("Failed to create eventfd for theme D-Bus wakeup signaling.")
}

fn signal_eventfd(efd: &EventFd) {
    if let Err(err) = efd.write(1)
        && err != Errno::EAGAIN
    {
        debug!("Failed to signal theme wakeup eventfd: {err}.");
    }
}

fn drain_eventfd(efd: &EventFd) {
    loop {
        match efd.read() {
            Ok(_) => continue,
            Err(Errno::EAGAIN) => break,
            Err(Errno::EINTR) => continue,
            Err(err) => {
                debug!("Failed to drain theme wakeup eventfd: {err}.");
                break;
            },
        }
    }
}

fn build_theme_connection(role: &str, bus_address: Option<&str>) -> Result<Connection> {
    session_bus_builder(role, bus_address)?
        .build()
        .map_err(|err| format_session_connect_error(role, bus_address, err))
}

fn close_conn_quiet(conn: Connection, label: &str) {
    if let Err(err) = conn.close() {
        debug!("Failed closing {label} D-Bus connection cleanly: {err}.");
    }
}

// ---------------------------------------------------------------------------
// Remote `org.freedesktop.portal.Settings` Service (`shellfwdd`)
// ---------------------------------------------------------------------------

struct PortalSettingsIface {
    state: Arc<Mutex<AppearanceState>>,
}

#[interface(name = "org.freedesktop.portal.Settings")]
impl PortalSettingsIface {
    #[zbus(property, name = "version")]
    fn version(&self) -> u32 {
        SETTINGS_VERSION
    }

    fn read_all(&self, namespaces: Vec<String>) -> HashMap<String, HashMap<String, OwnedValue>> {
        let state = self
            .state
            .lock()
            .expect("AppearanceState mutex poisoned")
            .clone();
        read_all_dbus_map(&state, &namespaces)
    }

    fn read_one(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
        let value = self
            .state
            .lock()
            .expect("AppearanceState mutex poisoned")
            .read_one(namespace, key);
        value.as_ref().map(portal_value_to_owned).ok_or_else(|| {
            SettingsError::NotFound(format!("Setting {namespace:?} / {key:?} not found."))
        })
    }

    fn read(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
        let value = self
            .state
            .lock()
            .expect("AppearanceState mutex poisoned")
            .read_one(namespace, key);
        value
            .as_ref()
            .map(double_boxed_portal_value)
            .ok_or_else(|| {
                SettingsError::NotFound(format!("Setting {namespace:?} / {key:?} not found."))
            })
    }

    #[zbus(signal)]
    async fn setting_changed(
        emitter: &SignalEmitter<'_>,
        namespace: &str,
        key: &str,
        value: Value<'_>,
    ) -> zbus::Result<()>;
}

/// Live `zbus` implementation of [`RemoteThemeBus`] claiming
/// `org.freedesktop.portal.Desktop` and serving `org.freedesktop.portal.Settings`
/// at `/org/freedesktop/portal/desktop`.
pub struct ZbusRemoteTheme {
    conn: Option<Connection>,
    state: Arc<Mutex<AppearanceState>>,
}

impl ZbusRemoteTheme {
    /// Attempts to claim `org.freedesktop.portal.Desktop` with `DoNotQueue` and
    /// export `org.freedesktop.portal.Settings` at `/org/freedesktop/portal/desktop`.
    ///
    /// First queries `org.freedesktop.DBus.ListActivatableNames()`; if an
    /// activatable `org.freedesktop.portal.Desktop` service file exists on the
    /// remote session bus (and `force_claim` is `false`), skips claiming the
    /// bus name so `shellfwdd` does not hijack `FileChooser`, `OpenURI`, or
    /// other portal interfaces from an installed `xdg-desktop-portal`.
    pub fn try_connect_with_options(bus_address: Option<&str>, force_claim: bool) -> Option<Self> {
        let state = Arc::new(Mutex::new(AppearanceState::default()));
        let iface = PortalSettingsIface {
            state: Arc::clone(&state),
        };
        let builder = match session_bus_builder("shellfwdd", bus_address) {
            Ok(b) => b,
            Err(err) => {
                warn!(
                    "Failed resolving session D-Bus for theme sync ({err:#}); disabling portal theme service."
                );
                return None;
            },
        };
        let conn = match builder
            .serve_at(PORTAL_OBJECT_PATH, iface)
            .and_then(Builder::build)
        {
            Ok(c) => c,
            Err(err) => {
                warn!(
                    "Failed exporting {SETTINGS_INTERFACE} ({err}); disabling portal theme service."
                );
                return None;
            },
        };

        if !force_claim {
            match conn.call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "ListActivatableNames",
                &(),
            ) {
                Ok(reply) => match reply.body().deserialize::<Vec<String>>() {
                    Ok(names) if !should_claim_portal_desktop(&names, force_claim) => {
                        info!(
                            "Skipping {PORTAL_BUS_NAME} claim because an activatable portal service is installed on the remote session bus (avoiding FileChooser/OpenURI squatting).",
                        );
                        close_conn_quiet(conn, "unclaimed remote theme");
                        return None;
                    },
                    Ok(_) => {},
                    Err(err) => {
                        debug!("Failed decoding ListActivatableNames reply: {err}.");
                    },
                },
                Err(err) => {
                    debug!("Failed querying ListActivatableNames on remote bus: {err}.");
                },
            }
        }

        match conn
            .request_name_with_flags(PORTAL_BUS_NAME, fdo::RequestNameFlags::DoNotQueue.into())
        {
            Ok(fdo::RequestNameReply::PrimaryOwner | fdo::RequestNameReply::AlreadyOwner) => {
                info!("Claimed {PORTAL_BUS_NAME} on remote session D-Bus.");
                Some(Self {
                    conn: Some(conn),
                    state,
                })
            },
            Ok(reply) => {
                warn!(
                    ?reply,
                    "Another service (such as xdg-desktop-portal) already owns {PORTAL_BUS_NAME}; disabling portal theme service and continuing with notifications and tray.",
                );
                close_conn_quiet(conn, "unowned remote theme");
                None
            },
            Err(err) => {
                warn!(
                    "Failed claiming {PORTAL_BUS_NAME} ({err}); disabling portal theme service and continuing with notifications and tray.",
                );
                close_conn_quiet(conn, "failed remote theme");
                None
            },
        }
    }

    /// Calls [`Self::try_connect_with_options`] with `force_claim = false`.
    pub fn try_connect(bus_address: Option<&str>) -> Option<Self> {
        Self::try_connect_with_options(bus_address, false)
    }
}

impl RemoteThemeBus for ZbusRemoteTheme {
    fn apply_theme(&mut self, settings: AppearanceSettings) -> Result<()> {
        let changed = {
            let mut guard = self.state.lock().expect("AppearanceState mutex poisoned");
            guard.update(settings)
        };
        if changed.is_empty() {
            return Ok(());
        }
        let Some(conn) = self.conn.as_ref() else {
            return Ok(());
        };
        let emitter = SignalEmitter::new(conn.inner(), PORTAL_OBJECT_PATH)
            .context("Failed to build SignalEmitter for SettingChanged.")?;
        for change in changed {
            let val = portal_value_to_zvariant(&change.value);
            zbus::block_on(PortalSettingsIface::setting_changed(
                &emitter,
                change.namespace,
                change.key,
                val,
            ))
            .with_context(|| {
                format!(
                    "Failed emitting SettingChanged({:?}, {:?}).",
                    change.namespace, change.key,
                )
            })?;
        }
        Ok(())
    }
}

impl Drop for ZbusRemoteTheme {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            close_conn_quiet(conn, "remote theme");
        }
    }
}

// ---------------------------------------------------------------------------
// Local `org.freedesktop.portal.Settings` Observer (`shellfwd`)
// ---------------------------------------------------------------------------

enum PortalKeyQuery {
    Value(OwnedValue),
    NotFound,
    PortalUnavailable,
}

fn classify_portal_error(err: &zbus::Error) -> Option<PortalKeyQuery> {
    match err {
        zbus::Error::FDO(fdo_err) => match fdo_err.as_ref() {
            fdo::Error::ServiceUnknown(_) | fdo::Error::NameHasNoOwner(_) => {
                Some(PortalKeyQuery::PortalUnavailable)
            },
            _ => None,
        },
        zbus::Error::MethodError(name, _, _) if name.as_str() == PORTAL_ERROR_NOT_FOUND => {
            Some(PortalKeyQuery::NotFound)
        },
        _ => None,
    }
}

fn query_portal_key(conn: &Connection, namespace: &str, key: &str) -> PortalKeyQuery {
    match conn.call_method(
        Some(PORTAL_BUS_NAME),
        PORTAL_OBJECT_PATH,
        Some(SETTINGS_INTERFACE),
        "ReadOne",
        &(namespace, key),
    ) {
        Ok(reply) => match reply.body().deserialize::<OwnedValue>() {
            Ok(val) => return PortalKeyQuery::Value(val),
            Err(err) => {
                debug!(
                    namespace,
                    key, "Failed decoding local portal ReadOne reply: {err}.",
                );
                return PortalKeyQuery::NotFound;
            },
        },
        Err(err) => {
            if let Some(classified) = classify_portal_error(&err) {
                return classified;
            }
            debug!(
                namespace,
                key, "Local portal ReadOne failed ({err}); falling back to v1 Read.",
            );
        },
    }

    match conn.call_method(
        Some(PORTAL_BUS_NAME),
        PORTAL_OBJECT_PATH,
        Some(SETTINGS_INTERFACE),
        "Read",
        &(namespace, key),
    ) {
        Ok(reply) => match reply.body().deserialize::<OwnedValue>() {
            Ok(val) => PortalKeyQuery::Value(val),
            Err(err) => {
                debug!(
                    namespace,
                    key, "Failed decoding local portal Read reply: {err}.",
                );
                PortalKeyQuery::NotFound
            },
        },
        Err(err) => {
            if let Some(classified) = classify_portal_error(&err) {
                return classified;
            }
            debug!(namespace, key, "Local portal Read failed: {err}.");
            PortalKeyQuery::NotFound
        },
    }
}

fn query_portal_appearance(conn: &Connection) -> Option<AppearanceSettings> {
    let mut settings = AppearanceSettings::default();
    let mut any_found = false;

    // Try a single-RTT ReadAll across our three allowlisted namespaces first.
    match conn.call_method(
        Some(PORTAL_BUS_NAME),
        PORTAL_OBJECT_PATH,
        Some(SETTINGS_INTERFACE),
        "ReadAll",
        &(&[
            APPEARANCE_NAMESPACE,
            GNOME_INTERFACE_NAMESPACE,
            GNOME_WM_NAMESPACE,
        ][..],),
    ) {
        Ok(reply) => {
            match reply
                .body()
                .deserialize::<HashMap<String, HashMap<String, OwnedValue>>>()
            {
                Ok(all_map) => {
                    for (ns, entries) in &all_map {
                        for (key, value) in entries {
                            if apply_portal_setting(&mut settings, ns, key, value) {
                                any_found = true;
                            }
                        }
                    }
                    if any_found {
                        return Some(sanitize_appearance_settings(settings));
                    }
                },
                Err(err) => {
                    debug!("Failed decoding local portal ReadAll reply: {err}.");
                },
            }
        },
        Err(err) => {
            if matches!(
                classify_portal_error(&err),
                Some(PortalKeyQuery::PortalUnavailable)
            ) {
                return None;
            }
            debug!(
                "Local portal ReadAll failed ({err}); falling back to per-key ReadOne/Read queries.",
            );
        },
    }

    // Fallback for v1-only or minimal portals that implement ReadOne / Read
    // without ReadAll.
    for key in [
        COLOR_SCHEME_KEY,
        CONTRAST_KEY,
        ACCENT_COLOR_KEY,
        REDUCED_MOTION_KEY,
    ] {
        match query_portal_key(conn, APPEARANCE_NAMESPACE, key) {
            PortalKeyQuery::Value(val) => {
                if apply_portal_setting(&mut settings, APPEARANCE_NAMESPACE, key, &val) {
                    any_found = true;
                }
            },
            PortalKeyQuery::NotFound => {},
            PortalKeyQuery::PortalUnavailable => return None,
        }
    }

    any_found.then(|| sanitize_appearance_settings(settings))
}

struct LocalThemeShared {
    state: AppearanceState,
    initialized: bool,
    generation: u64,
    pending: VecDeque<AppearanceSettings>,
}

impl LocalThemeShared {
    fn new() -> Self {
        Self {
            state: AppearanceState::default(),
            initialized: false,
            generation: 0,
            pending: VecDeque::new(),
        }
    }

    fn apply_observed(&mut self, next: AppearanceSettings) -> bool {
        let changed = self.state.update(next);
        let first_init = !self.initialized;
        self.initialized = true;
        if changed.is_empty() && !first_init {
            return false;
        }
        self.generation += 1;
        let current = self.state.current().clone();
        if self.pending.back() == Some(&current) {
            return false;
        }
        if self.pending.len() >= MAX_PENDING_THEME_UPDATES {
            self.pending.pop_front();
        }
        self.pending.push_back(current);
        true
    }
}

fn run_local_theme_monitor(
    iter: MessageIterator,
    call_conn: Connection,
    shared: Arc<Mutex<LocalThemeShared>>,
    wakeup: Arc<EventFd>,
    stop_flag: Arc<AtomicBool>,
) {
    for msg_res in iter {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        let msg = match msg_res {
            Ok(msg) => msg,
            Err(err) => {
                debug!("Local theme D-Bus signal monitor ended: {err}.");
                break;
            },
        };
        let header = msg.header();
        if header.message_type() != MessageType::Signal {
            continue;
        }
        let Some(iface) = header.interface() else {
            continue;
        };
        let Some(member) = header.member() else {
            continue;
        };
        match (iface.as_str(), member.as_str()) {
            (SETTINGS_INTERFACE, "SettingChanged") => {
                let Ok((namespace, key, value)) =
                    msg.body().deserialize::<(String, String, OwnedValue)>()
                else {
                    continue;
                };
                let should_wake = {
                    let mut guard = shared.lock().expect("LocalThemeShared mutex poisoned");
                    let mut next = guard.state.current().clone();
                    if !apply_portal_setting(&mut next, &namespace, &key, &value) {
                        continue;
                    }
                    guard.apply_observed(next)
                };
                if should_wake {
                    signal_eventfd(&wakeup);
                }
            },
            ("org.freedesktop.DBus", "NameOwnerChanged") => {
                let Ok((name, _old_owner, new_owner)) =
                    msg.body().deserialize::<(String, String, String)>()
                else {
                    continue;
                };
                if name != PORTAL_BUS_NAME || new_owner.is_empty() {
                    continue;
                }
                debug!(
                    new_owner,
                    "Local {PORTAL_BUS_NAME} appeared or restarted; re-querying appearance settings.",
                );
                if let Some(settings) = query_portal_appearance(&call_conn) {
                    let should_wake = {
                        let mut guard = shared.lock().expect("LocalThemeShared mutex poisoned");
                        guard.apply_observed(settings)
                    };
                    if should_wake {
                        signal_eventfd(&wakeup);
                    }
                }
            },
            _ => {},
        }
    }
}

/// Live `zbus` implementation of [`LocalThemeBus`] querying local
/// `org.freedesktop.portal.Settings` across allowlisted appearance, interface,
/// and font-rendering namespaces and watching `SettingChanged` and
/// `NameOwnerChanged` signals.
pub struct ZbusLocalTheme {
    call_conn: Option<Connection>,
    monitor_conn: Option<Connection>,
    shared: Arc<Mutex<LocalThemeShared>>,
    wakeup: Arc<EventFd>,
    stop_flag: Arc<AtomicBool>,
    monitor_thread: Option<JoinHandle<()>>,
}

impl ZbusLocalTheme {
    /// Connects to the local session D-Bus (or explicit `bus_address`) and
    /// subscribes to `org.freedesktop.portal.Settings.SettingChanged` for
    /// allowlisted namespaces plus `NameOwnerChanged` for
    /// `org.freedesktop.portal.Desktop`.
    ///
    /// Succeeds even if `org.freedesktop.portal.Desktop` is not running yet;
    /// settings sync automatically once a local portal appears.
    pub fn connect(bus_address: Option<&str>) -> Result<Self> {
        let wakeup = Arc::new(create_wakeup_eventfd()?);
        let shared = Arc::new(Mutex::new(LocalThemeShared::new()));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let monitor_conn = build_theme_connection("shellfwd", bus_address)
            .context("Failed to connect local theme signal monitor to session D-Bus.")?;
        for rule in [
            "type='signal',interface='org.freedesktop.portal.Settings',member='SettingChanged',path='/org/freedesktop/portal/desktop',arg0='org.freedesktop.appearance'",
            "type='signal',interface='org.freedesktop.portal.Settings',member='SettingChanged',path='/org/freedesktop/portal/desktop',arg0='org.gnome.desktop.interface'",
            "type='signal',interface='org.freedesktop.portal.Settings',member='SettingChanged',path='/org/freedesktop/portal/desktop',arg0='org.gnome.desktop.wm.preferences'",
            "type='signal',sender='org.freedesktop.DBus',interface='org.freedesktop.DBus',member='NameOwnerChanged',arg0='org.freedesktop.portal.Desktop'",
        ] {
            if let Err(err) = monitor_conn.call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "AddMatch",
                &(rule,),
            ) {
                close_conn_quiet(monitor_conn, "local theme monitor");
                return Err(err).with_context(|| {
                    format!("Failed installing local theme D-Bus match rule {rule:?}.")
                });
            }
        }
        let monitor_iter = MessageIterator::from(monitor_conn.clone());

        let call_conn = match build_theme_connection("shellfwd", bus_address) {
            Ok(conn) => conn,
            Err(err) => {
                drop(monitor_iter);
                close_conn_quiet(monitor_conn, "local theme monitor");
                return Err(err)
                    .context("Failed to connect local theme query client to session D-Bus.");
            },
        };

        let monitor_thread = {
            let call_conn_clone = call_conn.clone();
            let shared_clone = Arc::clone(&shared);
            let wakeup_clone = Arc::clone(&wakeup);
            let stop_flag_clone = Arc::clone(&stop_flag);
            match thread::Builder::new()
                .name("shellfwd-theme-signals".to_string())
                .spawn(move || {
                    run_local_theme_monitor(
                        monitor_iter,
                        call_conn_clone,
                        shared_clone,
                        wakeup_clone,
                        stop_flag_clone,
                    );
                }) {
                Ok(handle) => handle,
                Err(err) => {
                    close_conn_quiet(monitor_conn, "local theme monitor");
                    close_conn_quiet(call_conn, "local theme query");
                    return Err(err).context("Failed to spawn local theme signal monitor thread.");
                },
            }
        };

        Ok(Self {
            call_conn: Some(call_conn),
            monitor_conn: Some(monitor_conn),
            shared,
            wakeup,
            stop_flag,
            monitor_thread: Some(monitor_thread),
        })
    }
}

impl LocalThemeBus for ZbusLocalTheme {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        Some(self.wakeup.as_fd())
    }

    fn query_current(&mut self) -> Result<Option<AppearanceSettings>> {
        let Some(conn) = self.call_conn.as_ref() else {
            return Ok(None);
        };
        let gen_before = self
            .shared
            .lock()
            .expect("LocalThemeShared mutex poisoned")
            .generation;
        let Some(queried) = query_portal_appearance(conn) else {
            return Ok(None);
        };
        let mut guard = self.shared.lock().expect("LocalThemeShared mutex poisoned");
        if guard.generation == gen_before {
            let _ = guard.state.update(queried);
        }
        guard.initialized = true;
        Ok(Some(guard.state.current().clone()))
    }

    fn drain_updates(&mut self) -> Vec<AppearanceSettings> {
        // Drain the eventfd BEFORE popping from the queue so concurrent
        // producers never lose a wakeup edge.
        drain_eventfd(&self.wakeup);
        let mut guard = self.shared.lock().expect("LocalThemeShared mutex poisoned");
        guard.pending.drain(..).collect()
    }
}

impl Drop for ZbusLocalTheme {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(conn) = self.monitor_conn.take() {
            close_conn_quiet(conn, "local theme monitor");
        }
        if let Some(conn) = self.call_conn.take() {
            close_conn_quiet(conn, "local theme query");
        }
        if let Some(handle) = self.monitor_thread.take()
            && handle.join().is_err()
        {
            debug!("Local theme signal monitor thread panicked on exit.");
        }
    }
}

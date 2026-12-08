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
//! and local observer (`shellfwd`), plus pure D-Bus variant conversion helpers.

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
use std::time::Duration;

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

use crate::protocol::AppearanceSettings;
use crate::theme::APPEARANCE_NAMESPACE;
use crate::theme::AppearanceState;
use crate::theme::COLOR_SCHEME_KEY;
use crate::theme::CONTRAST_KEY;
use crate::theme::ColorScheme;
use crate::theme::Contrast;
use crate::theme::PORTAL_BUS_NAME;
use crate::theme::PORTAL_OBJECT_PATH;
use crate::theme::SETTINGS_INTERFACE;
use crate::theme::SETTINGS_VERSION;
use crate::theme::read_all_namespaces;

#[cfg(test)]
#[path = "theme_dbus_tests.rs"]
mod tests;

/// D-Bus error name returned by `org.freedesktop.portal.Settings` `ReadOne` /
/// `Read` when a namespace or key does not exist.
pub const PORTAL_ERROR_NOT_FOUND: &str = "org.freedesktop.portal.Error.NotFound";

const THEME_DBUS_METHOD_TIMEOUT: Duration = Duration::from_secs(5);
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

/// Remote `org.freedesktop.portal.Settings` D-Bus service abstraction used by
/// `shellfwdd`.
pub trait RemoteThemeBus {
    /// Applies updated desktop appearance settings received from a connected
    /// `shellfwd` client, emitting `SettingChanged` signals only for keys whose
    /// values changed.
    fn apply_theme(&mut self, settings: AppearanceSettings) -> Result<()>;
}

/// No-op [`RemoteThemeBus`] used when desktop theme sync is disabled or
/// another service already owns `org.freedesktop.portal.Desktop`.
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

/// Local `org.freedesktop.portal.Settings` D-Bus observer abstraction used by
/// `shellfwd`.
pub trait LocalThemeBus {
    /// Optional non-blocking file descriptor signaled whenever
    /// [`Self::drain_updates`] has pending appearance updates.
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>>;

    /// Queries the current local `org.freedesktop.appearance` settings.
    ///
    /// Returns `Ok(None)` when no local `org.freedesktop.portal.Desktop`
    /// service is running or neither appearance key is available.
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

/// Peels any nested D-Bus `Value::Value` variant wrappers and extracts a `u32`.
///
/// Handles single-boxed (`ReadOne` / `SettingChanged`) and double-boxed
/// (`Read` v1) portal variant replies uniformly.
pub fn parse_portal_u32(val: &Value<'_>) -> Option<u32> {
    let mut current = val;
    while let Value::Value(inner) = current {
        current = inner;
    }
    match current {
        Value::U32(n) => Some(*n),
        _ => None,
    }
}

/// Wraps `value` in a double-boxed D-Bus variant (`v` containing `v`
/// containing `u`) as required by `org.freedesktop.portal.Settings.Read` v1.
pub fn double_boxed_u32(value: u32) -> OwnedValue {
    OwnedValue::try_from(Value::Value(Box::new(Value::U32(value))))
        .expect("boxed u32 Value converts to OwnedValue")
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
                .map(|(k, v)| (k, OwnedValue::from(v)))
                .collect();
            (ns, dbus_entries)
        })
        .collect()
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

fn build_dbus_connection(
    bus_address: Option<&str>,
    timeout: Option<Duration>,
) -> Result<Connection> {
    let mut builder = match bus_address {
        Some(addr) => Builder::address(addr)
            .with_context(|| format!("Invalid D-Bus session address {addr:?}."))?,
        None => Builder::session().context("Failed to resolve D-Bus session bus address.")?,
    };
    if let Some(t) = timeout {
        builder = builder.method_timeout(t);
    }
    builder
        .build()
        .context("Failed to connect to session D-Bus.")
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
        let state = *self.state.lock().expect("AppearanceState mutex poisoned");
        read_all_dbus_map(&state, &namespaces)
    }

    fn read_one(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
        let state = *self.state.lock().expect("AppearanceState mutex poisoned");
        state
            .read_one(namespace, key)
            .map(OwnedValue::from)
            .ok_or_else(|| {
                SettingsError::NotFound(format!("Setting {namespace:?} / {key:?} not found."))
            })
    }

    fn read(&self, namespace: &str, key: &str) -> Result<OwnedValue, SettingsError> {
        let state = *self.state.lock().expect("AppearanceState mutex poisoned");
        state
            .read_one(namespace, key)
            .map(double_boxed_u32)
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
    /// If an existing `xdg-desktop-portal` (or another service) already owns
    /// `org.freedesktop.portal.Desktop`, logs a clear warning and returns `None`
    /// so `shellfwdd` continues serving notifications and tray with `CAP_THEME`
    /// disabled.
    pub fn try_connect(bus_address: Option<&str>) -> Option<Self> {
        let state = Arc::new(Mutex::new(AppearanceState::default()));
        let iface = PortalSettingsIface {
            state: Arc::clone(&state),
        };
        let builder = match bus_address {
            Some(addr) => match Builder::address(addr) {
                Ok(b) => b,
                Err(err) => {
                    warn!("Invalid D-Bus address {addr:?} ({err}); disabling theme sync.");
                    return None;
                },
            },
            None => match Builder::session() {
                Ok(b) => b,
                Err(err) => {
                    warn!("Failed resolving D-Bus session bus ({err}); disabling theme sync.");
                    return None;
                },
            },
        };
        let conn = match builder
            .method_timeout(THEME_DBUS_METHOD_TIMEOUT)
            .serve_at(PORTAL_OBJECT_PATH, iface)
            .and_then(Builder::build)
        {
            Ok(c) => c,
            Err(err) => {
                warn!("Failed exporting {SETTINGS_INTERFACE} ({err}); disabling theme sync.");
                return None;
            },
        };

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
                    "Another service (such as xdg-desktop-portal) already owns {PORTAL_BUS_NAME}; disabling theme sync and continuing with notifications and tray.",
                );
                if let Err(err) = conn.close() {
                    debug!("Failed closing unowned remote theme connection: {err}.");
                }
                None
            },
            Err(err) => {
                warn!(
                    "Failed claiming {PORTAL_BUS_NAME} ({err}); disabling theme sync and continuing with notifications and tray.",
                );
                if let Err(close_err) = conn.close() {
                    debug!("Failed closing remote theme connection: {close_err}.");
                }
                None
            },
        }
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
        for (key, value) in changed {
            zbus::block_on(PortalSettingsIface::setting_changed(
                &emitter,
                APPEARANCE_NAMESPACE,
                key,
                Value::U32(value),
            ))
            .with_context(|| {
                format!(
                    "Failed emitting SettingChanged({APPEARANCE_NAMESPACE:?}, {key:?}, {value}).",
                )
            })?;
        }
        Ok(())
    }
}

impl Drop for ZbusRemoteTheme {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed closing remote theme D-Bus connection cleanly: {err}.");
        }
    }
}

// ---------------------------------------------------------------------------
// Local `org.freedesktop.portal.Settings` Observer (`shellfwd`)
// ---------------------------------------------------------------------------

enum PortalKeyQuery {
    Value(u32),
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

fn query_portal_key(conn: &Connection, key: &str) -> PortalKeyQuery {
    match conn.call_method(
        Some(PORTAL_BUS_NAME),
        PORTAL_OBJECT_PATH,
        Some(SETTINGS_INTERFACE),
        "ReadOne",
        &(APPEARANCE_NAMESPACE, key),
    ) {
        Ok(reply) => match reply.body().deserialize::<OwnedValue>() {
            Ok(val) => match parse_portal_u32(&val) {
                Some(n) => return PortalKeyQuery::Value(n),
                None => {
                    debug!(
                        key,
                        "Local portal ReadOne returned non-u32 variant; ignoring.",
                    );
                    return PortalKeyQuery::NotFound;
                },
            },
            Err(err) => {
                debug!(key, "Failed decoding local portal ReadOne reply: {err}.");
                return PortalKeyQuery::NotFound;
            },
        },
        Err(err) => {
            if let Some(classified) = classify_portal_error(&err) {
                return classified;
            }
            debug!(
                key,
                "Local portal ReadOne failed ({err}); falling back to v1 Read.",
            );
        },
    }

    match conn.call_method(
        Some(PORTAL_BUS_NAME),
        PORTAL_OBJECT_PATH,
        Some(SETTINGS_INTERFACE),
        "Read",
        &(APPEARANCE_NAMESPACE, key),
    ) {
        Ok(reply) => match reply.body().deserialize::<OwnedValue>() {
            Ok(val) => match parse_portal_u32(&val) {
                Some(n) => PortalKeyQuery::Value(n),
                None => {
                    debug!(key, "Local portal Read returned non-u32 variant; ignoring.");
                    PortalKeyQuery::NotFound
                },
            },
            Err(err) => {
                debug!(key, "Failed decoding local portal Read reply: {err}.");
                PortalKeyQuery::NotFound
            },
        },
        Err(err) => {
            if let Some(classified) = classify_portal_error(&err) {
                return classified;
            }
            debug!(key, "Local portal Read failed: {err}.");
            PortalKeyQuery::NotFound
        },
    }
}

fn query_portal_appearance(conn: &Connection) -> Option<AppearanceSettings> {
    let color_scheme = match query_portal_key(conn, COLOR_SCHEME_KEY) {
        PortalKeyQuery::Value(v) => Some(v),
        PortalKeyQuery::NotFound => None,
        PortalKeyQuery::PortalUnavailable => return None,
    };
    let contrast = match query_portal_key(conn, CONTRAST_KEY) {
        PortalKeyQuery::Value(v) => Some(v),
        PortalKeyQuery::NotFound => None,
        PortalKeyQuery::PortalUnavailable => return None,
    };
    if color_scheme.is_none() && contrast.is_none() {
        return None;
    }
    Some(AppearanceSettings {
        color_scheme: color_scheme
            .map_or(ColorScheme::NoPreference, ColorScheme::from_portal_u32)
            .as_u32(),
        contrast: contrast
            .map_or(Contrast::Normal, Contrast::from_portal_u32)
            .as_u32(),
    })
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
        let current = self.state.current();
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
                if namespace != APPEARANCE_NAMESPACE {
                    continue;
                }
                let Some(raw) = parse_portal_u32(&value) else {
                    continue;
                };
                let should_wake = {
                    let mut guard = shared.lock().expect("LocalThemeShared mutex poisoned");
                    let mut next = guard.state.current();
                    match key.as_str() {
                        COLOR_SCHEME_KEY => {
                            next.color_scheme = ColorScheme::from_portal_u32(raw).as_u32();
                        },
                        CONTRAST_KEY => {
                            next.contrast = Contrast::from_portal_u32(raw).as_u32();
                        },
                        _ => continue,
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
/// `org.freedesktop.portal.Settings` (`color-scheme` and `contrast`) and
/// watching `SettingChanged` and `NameOwnerChanged` signals.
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
    /// subscribes to `org.freedesktop.portal.Settings.SettingChanged` and
    /// `NameOwnerChanged` for `org.freedesktop.portal.Desktop`.
    ///
    /// Succeeds even if `org.freedesktop.portal.Desktop` is not running yet;
    /// appearance settings will sync automatically once a local portal appears.
    pub fn connect(bus_address: Option<&str>) -> Result<Self> {
        let wakeup = Arc::new(create_wakeup_eventfd()?);
        let shared = Arc::new(Mutex::new(LocalThemeShared::new()));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let monitor_conn = build_dbus_connection(bus_address, Some(THEME_DBUS_METHOD_TIMEOUT))
            .context("Failed to connect local theme signal monitor to session D-Bus.")?;
        for rule in [
            "type='signal',interface='org.freedesktop.portal.Settings',member='SettingChanged',path='/org/freedesktop/portal/desktop',arg0='org.freedesktop.appearance'",
            "type='signal',sender='org.freedesktop.DBus',interface='org.freedesktop.DBus',member='NameOwnerChanged',arg0='org.freedesktop.portal.Desktop'",
        ] {
            monitor_conn
                .call_method(
                    Some("org.freedesktop.DBus"),
                    "/org/freedesktop/DBus",
                    Some("org.freedesktop.DBus"),
                    "AddMatch",
                    &(rule,),
                )
                .with_context(|| {
                    format!("Failed installing local theme D-Bus match rule {rule:?}.")
                })?;
        }
        let monitor_iter = MessageIterator::from(monitor_conn.clone());

        let call_conn = build_dbus_connection(bus_address, Some(THEME_DBUS_METHOD_TIMEOUT))
            .context("Failed to connect local theme query client to session D-Bus.")?;

        let monitor_thread = {
            let call_conn = call_conn.clone();
            let shared = Arc::clone(&shared);
            let wakeup = Arc::clone(&wakeup);
            let stop_flag = Arc::clone(&stop_flag);
            thread::Builder::new()
                .name("shellfwd-theme-signals".to_string())
                .spawn(move || {
                    run_local_theme_monitor(monitor_iter, call_conn, shared, wakeup, stop_flag);
                })
                .context("Failed to spawn local theme signal monitor thread.")?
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
        Ok(Some(guard.state.current()))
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
        if let Some(conn) = self.monitor_conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed closing local theme monitor connection cleanly: {err}.");
        }
        if let Some(conn) = self.call_conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed closing local theme query connection cleanly: {err}.");
        }
        if let Some(handle) = self.monitor_thread.take()
            && handle.join().is_err()
        {
            debug!("Local theme signal monitor thread panicked on exit.");
        }
    }
}

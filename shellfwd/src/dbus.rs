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

//! `zbus`-backed `org.freedesktop.Notifications` D-Bus service (`shellfwdd`)
//! and client (`shellfwd`) plus pure conversion helpers for freedesktop 1.2
//! hints and `(iiibiiay)` image payloads.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::VecDeque;
use std::env;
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
use anyhow::anyhow;
use nix::errno::Errno;
use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;
use tracing::debug;
use tracing::warn;
use zbus::MatchRule;
use zbus::blocking::Connection;
use zbus::blocking::MessageIterator;
use zbus::blocking::connection::Builder;
use zbus::interface;
use zbus::message::Type as MessageType;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::Structure;
use zbus::zvariant::Value;

use crate::notifications::CLOSE_REASON_CLOSED;
use crate::notifications::CLOSE_REASON_UNDEFINED;
use crate::notifications::DEFAULT_SERVER_CAPABILITIES;
use crate::notifications::RemoteNotificationAllocator;
use crate::notifications::build_notify_request;
use crate::notifications::clamp_urgency;
use crate::notifications::escape_notification_body;
use crate::notifications::sanitize_capabilities;
use crate::notifications::sanitize_hints;
use crate::notifications::sanitize_icon_name;
use crate::notifications::select_image_path_by_priority;
use crate::notifications::truncate_utf8;
use crate::protocol::MAX_HINT_STR_LEN;
use crate::protocol::MAX_IMAGE_BYTES;
use crate::protocol::MAX_IMAGE_DIM;
use crate::protocol::NotificationHints;
use crate::protocol::NotificationImage;
use crate::protocol::NotifyRequest;
use crate::protocol::is_safe_activation_token;
use crate::protocol::is_safe_hint_identifier;
use crate::protocol::is_safe_icon_name;

#[cfg(test)]
#[path = "dbus_tests.rs"]
mod tests;

/// Well-known D-Bus name for freedesktop.org desktop notifications.
pub const NOTIFICATIONS_BUS_NAME: &str = "org.freedesktop.Notifications";

/// Object path for freedesktop.org desktop notifications.
pub const NOTIFICATIONS_OBJECT_PATH: &str = "/org/freedesktop/Notifications";

/// Interface name for freedesktop.org desktop notifications.
pub const NOTIFICATIONS_INTERFACE: &str = "org.freedesktop.Notifications";

/// Maximum queued inbound D-Bus events awaiting consumption by the `poll(2)`
/// loop before shedding overflow events.
const MAX_PENDING_EVENTS: usize = 512;

/// Timeout for all `zbus` D-Bus method calls in `shellfwd` and `shellfwdd` so
/// a stalled peer or bus daemon never hangs the process indefinitely.
pub(crate) const DBUS_METHOD_TIMEOUT: Duration = Duration::from_secs(5);

/// Well-known D-Bus interface for `systemd-logind` manager signals.
pub const LOGIND_MANAGER_INTERFACE: &str = "org.freedesktop.login1.Manager";

/// Object path for `systemd-logind` manager signals.
pub const LOGIND_OBJECT_PATH: &str = "/org/freedesktop/login1";

/// Formats an actionable error message when no reachable D-Bus session bus
/// exists for `role` (`"shellfwdd"` or `"shellfwd"`).
pub fn format_missing_session_bus_error(
    role: &str,
    dbus_addr_env: Option<&str>,
    xdg_runtime_dir: Option<&str>,
    cause: &dyn fmt::Display,
) -> String {
    match dbus_addr_env.filter(|addr| !addr.is_empty()) {
        Some(addr) => format!(
            "Failed to connect to D-Bus session bus for {role} at DBUS_SESSION_BUS_ADDRESS={addr:?} ({cause}). \
             Verify the session bus is running, pass `--dbus-address <ADDR>`, or launch under `dbus-run-session -- {role}`.",
        ),
        None => {
            let runtime_note = match xdg_runtime_dir.filter(|dir| !dir.is_empty()) {
                Some(dir) => format!("XDG_RUNTIME_DIR={dir:?}"),
                None => "XDG_RUNTIME_DIR is unset".to_string(),
            };
            format!(
                "No reachable D-Bus session bus for {role}: DBUS_SESSION_BUS_ADDRESS is not set ({runtime_note}) ({cause}). \
                 Start a session bus (for example `dbus-run-session -- {role}`) or pass `--dbus-address <ADDR>`.",
            )
        },
    }
}

pub(crate) fn session_bus_builder<'a>(
    role: &str,
    bus_address: Option<&'a str>,
) -> Result<Builder<'a>> {
    let builder = match bus_address {
        Some(addr) => Builder::address(addr)
            .with_context(|| format!("Invalid D-Bus session address {addr:?}."))?,
        None => Builder::session().map_err(|err| {
            let dbus_env = env::var("DBUS_SESSION_BUS_ADDRESS").ok();
            let runtime_env = env::var("XDG_RUNTIME_DIR").ok();
            anyhow!(format_missing_session_bus_error(
                role,
                dbus_env.as_deref(),
                runtime_env.as_deref(),
                &err,
            ))
        })?,
    };
    Ok(builder.method_timeout(DBUS_METHOD_TIMEOUT))
}

pub(crate) fn format_session_connect_error(
    role: &str,
    bus_address: Option<&str>,
    err: zbus::Error,
) -> anyhow::Error {
    match bus_address {
        Some(addr) => anyhow!("Failed to connect {role} to D-Bus session bus at {addr:?}: {err}."),
        None => {
            let dbus_env = env::var("DBUS_SESSION_BUS_ADDRESS").ok();
            let runtime_env = env::var("XDG_RUNTIME_DIR").ok();
            anyhow!(format_missing_session_bus_error(
                role,
                dbus_env.as_deref(),
                runtime_env.as_deref(),
                &err,
            ))
        },
    }
}

/// Event delivered from the remote session D-Bus to `shellfwdd`'s event loop.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum RemoteBusEvent {
    /// A remote application called `Notify` while a `shellfwd` client was
    /// connected.
    Notify(NotifyRequest),
    /// A remote application called `CloseNotification` while a client was
    /// connected.
    CloseNotification { remote_id: u32 },
    /// A notification arrived or was closed while detached and should
    /// immediately emit `NotificationClosed(remote_id, reason)`.
    DetachedClosed { remote_id: u32, reason: u32 },
}

/// Signal received from the local desktop's `org.freedesktop.Notifications`
/// daemon and queued for `shellfwd`'s event loop.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum LocalBusSignal {
    /// Local daemon minted an `xdg_activation_v1` token immediately ahead of
    /// `ActionInvoked`.
    ActivationToken { local_id: u32, token: String },
    /// User clicked an action button on a local notification.
    ActionInvoked { local_id: u32, action_key: String },
    /// Local notification closed.
    NotificationClosed { local_id: u32, reason: u32 },
}

/// Remote D-Bus notification service abstraction used by `shellfwdd`.
pub trait RemoteNotificationBus {
    /// Non-blocking file descriptor signaled whenever [`Self::drain_events`]
    /// has pending events.
    fn wakeup_fd(&self) -> BorrowedFd<'_>;

    /// Drains all queued inbound D-Bus events.
    fn drain_events(&mut self) -> Vec<RemoteBusEvent>;

    /// Updates whether a `shellfwd` client is currently attached.
    fn set_client_connected(&mut self, connected: bool);

    /// Updates the capabilities returned by `GetCapabilities`.
    fn set_capabilities(&mut self, capabilities: Vec<String>);

    /// Emits `org.freedesktop.Notifications.ActivationToken` on the remote bus.
    fn emit_activation_token(&mut self, remote_id: u32, token: &str) -> Result<()>;

    /// Emits `org.freedesktop.Notifications.ActionInvoked` on the remote bus.
    fn emit_action_invoked(&mut self, remote_id: u32, action_key: &str) -> Result<()>;

    /// Emits `org.freedesktop.Notifications.NotificationClosed` on the remote
    /// bus and removes `remote_id` from live tracking.
    fn emit_notification_closed(&mut self, remote_id: u32, reason: u32) -> Result<()>;
}

/// Local D-Bus notification client abstraction used by `shellfwd`.
pub trait LocalNotificationBus {
    /// Non-blocking file descriptor signaled whenever [`Self::drain_signals`]
    /// has pending local D-Bus signals.
    fn wakeup_fd(&self) -> BorrowedFd<'_>;

    /// Drains all queued `ActionInvoked` and `NotificationClosed` signals in
    /// FIFO order.
    fn drain_signals(&mut self) -> Vec<LocalBusSignal>;

    /// Queries `org.freedesktop.Notifications.GetCapabilities` on the local
    /// session bus.
    fn get_capabilities(&mut self) -> Result<Vec<String>>;

    /// Forwards a notification to local `org.freedesktop.Notifications.Notify`,
    /// returning the allocated local notification ID.
    fn notify(&mut self, req: &NotifyRequest, replaces_local_id: u32, summary: &str)
    -> Result<u32>;

    /// Forwards `CloseNotification(local_id)` to the local notification daemon.
    fn close_notification(&mut self, local_id: u32) -> Result<()>;
}

fn create_wakeup_eventfd() -> Result<EventFd> {
    EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
        .context("Failed to create eventfd for D-Bus wakeup signaling.")
}

fn signal_eventfd(efd: &EventFd) {
    if let Err(err) = efd.write(1)
        && err != Errno::EAGAIN
    {
        debug!("Failed to signal wakeup eventfd: {err}.");
    }
}

fn drain_eventfd(efd: &EventFd) {
    loop {
        match efd.read() {
            Ok(_) => continue,
            Err(Errno::EAGAIN) => break,
            Err(Errno::EINTR) => continue,
            Err(err) => {
                debug!("Failed to drain wakeup eventfd: {err}.");
                break;
            },
        }
    }
}

fn parse_dbus_image(value: &Value<'_>) -> Result<NotificationImage, &'static str> {
    let Value::Structure(structure) = value else {
        return Err("Image hint is not a D-Bus structure");
    };
    let fields = structure.fields();
    if fields.len() != 7 {
        return Err("Image hint structure must have exactly 7 fields (iiibiiay)");
    }
    let Value::I32(width) = fields[0] else {
        return Err("Image hint width must be i32");
    };
    let Value::I32(height) = fields[1] else {
        return Err("Image hint height must be i32");
    };
    let Value::I32(rowstride) = fields[2] else {
        return Err("Image hint rowstride must be i32");
    };
    let Value::Bool(has_alpha) = fields[3] else {
        return Err("Image hint has_alpha must be bool");
    };
    let Value::I32(bits_per_sample) = fields[4] else {
        return Err("Image hint bits_per_sample must be i32");
    };
    let Value::I32(channels) = fields[5] else {
        return Err("Image hint channels must be i32");
    };
    let Value::Array(arr) = &fields[6] else {
        return Err("Image hint data must be a byte array");
    };

    // Check dimension and buffer caps before allocating the pixel vector.
    if !(1..=MAX_IMAGE_DIM).contains(&width) {
        return Err("Image hint width out of range 1..=512");
    }
    if !(1..=MAX_IMAGE_DIM).contains(&height) {
        return Err("Image hint height out of range 1..=512");
    }
    if arr.len() > MAX_IMAGE_BYTES {
        return Err("Image hint byte buffer exceeds 1 MiB limit");
    }

    let mut data = Vec::with_capacity(arr.len());
    for elem in arr.iter() {
        let Value::U8(byte) = elem else {
            return Err("Image hint data array element is not u8");
        };
        data.push(*byte);
    }

    let image = NotificationImage {
        width,
        height,
        rowstride,
        has_alpha,
        bits_per_sample,
        channels,
        data,
    };
    image.validate()?;
    Ok(image)
}

fn parse_dbus_urgency(value: &Value<'_>) -> Option<u8> {
    match value {
        Value::U8(u) => Some(clamp_urgency(*u)),
        Value::U32(u) => u8::try_from(*u).ok().map(clamp_urgency),
        Value::I32(u) => u8::try_from(*u).ok().map(clamp_urgency),
        _ => None,
    }
}

fn parse_dbus_str<'a>(value: &'a Value<'_>) -> Option<&'a str> {
    match value {
        Value::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn parse_dbus_bool(value: &Value<'_>) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(*b),
        _ => None,
    }
}

/// Extracts and sanitizes supported freedesktop.org Notifications 1.2 hints
/// from a raw D-Bus `a{sv}` map.
///
/// Image hints follow freedesktop 1.2 priority (`image-data` > `image_data` >
/// `icon_data`). Invalid or oversized image payloads are logged and dropped
/// rather than failing the notification.
pub fn hints_from_dbus(raw: &HashMap<String, Value<'_>>) -> NotificationHints {
    let mut image_data = None;
    for hint_key in ["image-data", "image_data", "icon_data"] {
        if let Some(val) = raw.get(hint_key) {
            match parse_dbus_image(val) {
                Ok(img) => {
                    image_data = Some(img);
                    break;
                },
                Err(reason) => {
                    warn!(
                        hint = hint_key,
                        "Dropping invalid notification image hint: {reason}.",
                    );
                },
            }
        }
    }

    let image_path = select_image_path_by_priority(
        raw.get("image-path").and_then(parse_dbus_str),
        raw.get("image_path").and_then(parse_dbus_str),
    );

    let hints = NotificationHints {
        urgency: raw.get("urgency").and_then(parse_dbus_urgency),
        category: raw
            .get("category")
            .and_then(parse_dbus_str)
            .map(|s| truncate_utf8(s, MAX_HINT_STR_LEN)),
        desktop_entry: raw
            .get("desktop-entry")
            .and_then(parse_dbus_str)
            .map(|s| truncate_utf8(s, MAX_HINT_STR_LEN)),
        transient: raw.get("transient").and_then(parse_dbus_bool),
        resident: raw.get("resident").and_then(parse_dbus_bool),
        action_icons: raw.get("action-icons").and_then(parse_dbus_bool),
        suppress_sound: raw.get("suppress-sound").and_then(parse_dbus_bool),
        sound_name: raw
            .get("sound-name")
            .and_then(parse_dbus_str)
            .map(|s| truncate_utf8(s, MAX_HINT_STR_LEN)),
        image_data,
        image_path,
    };
    sanitize_hints(hints)
}

/// Converts a typed [`NotificationHints`] struct into a D-Bus `a{sv}` hints
/// map for calling local `org.freedesktop.Notifications.Notify`.
pub fn hints_to_dbus<'a>(hints: &'a NotificationHints) -> HashMap<&'static str, Value<'a>> {
    let mut map = HashMap::new();
    if let Some(urgency) = hints.urgency {
        map.insert("urgency", Value::U8(clamp_urgency(urgency)));
    }
    if let Some(category) = &hints.category {
        map.insert("category", Value::from(category.as_str()));
    }
    if let Some(desktop_entry) = &hints.desktop_entry
        && is_safe_hint_identifier(desktop_entry)
    {
        map.insert("desktop-entry", Value::from(desktop_entry.as_str()));
    }
    if let Some(transient) = hints.transient {
        map.insert("transient", Value::Bool(transient));
    }
    if let Some(resident) = hints.resident {
        map.insert("resident", Value::Bool(resident));
    }
    if let Some(action_icons) = hints.action_icons {
        map.insert("action-icons", Value::Bool(action_icons));
    }
    if let Some(suppress_sound) = hints.suppress_sound {
        map.insert("suppress-sound", Value::Bool(suppress_sound));
    }
    if let Some(sound_name) = &hints.sound_name
        && is_safe_hint_identifier(sound_name)
    {
        map.insert("sound-name", Value::from(sound_name.as_str()));
    }
    if let Some(image_path) = &hints.image_path
        && is_safe_icon_name(image_path)
    {
        map.insert("image-path", Value::from(image_path.as_str()));
    }
    if let Some(img) = &hints.image_data
        && img.validate().is_ok()
    {
        let image_struct = Structure::from((
            img.width,
            img.height,
            img.rowstride,
            img.has_alpha,
            img.bits_per_sample,
            img.channels,
            img.data.as_slice(),
        ));
        map.insert("image-data", Value::Structure(image_struct));
    }
    map
}

fn default_capabilities_vec() -> Vec<String> {
    DEFAULT_SERVER_CAPABILITIES
        .iter()
        .map(|cap| (*cap).to_string())
        .collect()
}

struct RemoteBusState {
    allocator: RemoteNotificationAllocator,
    capabilities: Vec<String>,
    client_connected: bool,
    pending: VecDeque<RemoteBusEvent>,
}

impl RemoteBusState {
    fn new() -> Self {
        Self {
            allocator: RemoteNotificationAllocator::default(),
            capabilities: default_capabilities_vec(),
            client_connected: false,
            pending: VecDeque::new(),
        }
    }

    fn push_event(&mut self, event: RemoteBusEvent) -> bool {
        if self.pending.len() >= MAX_PENDING_EVENTS {
            warn!(
                limit = MAX_PENDING_EVENTS,
                "Remote D-Bus inbound event queue full; dropping event.",
            );
            return false;
        }
        self.pending.push_back(event);
        true
    }
}

struct NotificationsIface {
    shared: Arc<Mutex<RemoteBusState>>,
    wakeup: Arc<EventFd>,
}

#[interface(name = "org.freedesktop.Notifications")]
impl NotificationsIface {
    fn get_capabilities(&self) -> Vec<String> {
        self.shared
            .lock()
            .expect("RemoteBusState mutex poisoned")
            .capabilities
            .clone()
    }

    fn get_server_information(&self) -> (&'static str, &'static str, &'static str, &'static str) {
        ("shellfwdd", "wprs", env!("CARGO_PKG_VERSION"), "1.2")
    }

    fn notify(
        &self,
        app_name: &str,
        replaces_id: u32,
        app_icon: &str,
        summary: &str,
        body: &str,
        actions: Vec<String>,
        hints: HashMap<String, Value<'_>>,
        expire_timeout: i32,
    ) -> u32 {
        let parsed_hints = hints_from_dbus(&hints);
        let remote_id = {
            let mut guard = self.shared.lock().expect("RemoteBusState mutex poisoned");
            let remote_id = guard.allocator.allocate(replaces_id);
            if guard.client_connected {
                let req = build_notify_request(
                    remote_id,
                    replaces_id,
                    app_name,
                    app_icon,
                    summary,
                    body,
                    actions,
                    parsed_hints,
                    expire_timeout,
                );
                if !guard.push_event(RemoteBusEvent::Notify(req)) {
                    guard.allocator.remove(remote_id);
                    guard.push_event(RemoteBusEvent::DetachedClosed {
                        remote_id,
                        reason: CLOSE_REASON_UNDEFINED,
                    });
                }
            } else {
                guard.allocator.remove(remote_id);
                guard.push_event(RemoteBusEvent::DetachedClosed {
                    remote_id,
                    reason: CLOSE_REASON_UNDEFINED,
                });
            }
            remote_id
        };
        signal_eventfd(&self.wakeup);
        remote_id
    }

    fn close_notification(&self, id: u32) {
        if id == 0 {
            return;
        }
        let should_wake = {
            let mut guard = self.shared.lock().expect("RemoteBusState mutex poisoned");
            let was_live = guard.allocator.remove(id);
            if guard.client_connected {
                guard.push_event(RemoteBusEvent::CloseNotification { remote_id: id })
            } else if was_live {
                guard.push_event(RemoteBusEvent::DetachedClosed {
                    remote_id: id,
                    reason: CLOSE_REASON_CLOSED,
                })
            } else {
                false
            }
        };
        if should_wake {
            signal_eventfd(&self.wakeup);
        }
    }

    #[zbus(signal)]
    async fn notification_closed(
        emitter: &SignalEmitter<'_>,
        id: u32,
        reason: u32,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn activation_token(
        emitter: &SignalEmitter<'_>,
        id: u32,
        activation_token: &str,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn action_invoked(
        emitter: &SignalEmitter<'_>,
        id: u32,
        action_key: &str,
    ) -> zbus::Result<()>;
}

/// Live `zbus` implementation of [`RemoteNotificationBus`] exporting
/// `org.freedesktop.Notifications` at `/org/freedesktop/Notifications`.
pub struct ZbusRemoteNotifications {
    conn: Option<Connection>,
    shared: Arc<Mutex<RemoteBusState>>,
    wakeup: Arc<EventFd>,
}

impl ZbusRemoteNotifications {
    /// Connects to the session D-Bus (or explicit `bus_address`), exports
    /// `/org/freedesktop/Notifications`, and claims `org.freedesktop.Notifications`.
    pub fn connect(bus_address: Option<&str>) -> Result<Self> {
        let wakeup = Arc::new(create_wakeup_eventfd()?);
        let shared = Arc::new(Mutex::new(RemoteBusState::new()));
        let iface = NotificationsIface {
            shared: Arc::clone(&shared),
            wakeup: Arc::clone(&wakeup),
        };
        let builder = session_bus_builder("shellfwdd", bus_address)?;
        let conn = builder
            .serve_at(NOTIFICATIONS_OBJECT_PATH, iface)
            .context("Failed to export org.freedesktop.Notifications object.")?
            .name(NOTIFICATIONS_BUS_NAME)
            .with_context(|| {
                format!(
                    "Failed to claim D-Bus name {NOTIFICATIONS_BUS_NAME:?} (is another notification daemon running?).",
                )
            })?
            .build()
            .map_err(|err| format_session_connect_error("shellfwdd", bus_address, err))?;

        Ok(Self {
            conn: Some(conn),
            shared,
            wakeup,
        })
    }
}

impl RemoteNotificationBus for ZbusRemoteNotifications {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        self.wakeup.as_fd()
    }

    fn drain_events(&mut self) -> Vec<RemoteBusEvent> {
        // Drain the eventfd BEFORE popping from the queue so concurrent
        // producers never lose a wakeup edge.
        drain_eventfd(&self.wakeup);
        let mut guard = self.shared.lock().expect("RemoteBusState mutex poisoned");
        guard.pending.drain(..).collect()
    }

    fn set_client_connected(&mut self, connected: bool) {
        let mut guard = self.shared.lock().expect("RemoteBusState mutex poisoned");
        guard.client_connected = connected;
        if !connected {
            guard.capabilities = default_capabilities_vec();
        }
    }

    fn set_capabilities(&mut self, capabilities: Vec<String>) {
        let sanitized = sanitize_capabilities(capabilities);
        let mut guard = self.shared.lock().expect("RemoteBusState mutex poisoned");
        guard.capabilities = sanitized;
    }

    fn emit_activation_token(&mut self, remote_id: u32, token: &str) -> Result<()> {
        let Some(conn) = self.conn.as_ref() else {
            return Ok(());
        };
        let emitter = SignalEmitter::new(conn.inner(), NOTIFICATIONS_OBJECT_PATH)
            .context("Failed to build SignalEmitter for ActivationToken.")?;
        zbus::block_on(NotificationsIface::activation_token(
            &emitter, remote_id, token,
        ))
        .context("Failed to emit ActivationToken D-Bus signal.")
    }

    fn emit_action_invoked(&mut self, remote_id: u32, action_key: &str) -> Result<()> {
        let Some(conn) = self.conn.as_ref() else {
            return Ok(());
        };
        let emitter = SignalEmitter::new(conn.inner(), NOTIFICATIONS_OBJECT_PATH)
            .context("Failed to build SignalEmitter for ActionInvoked.")?;
        zbus::block_on(NotificationsIface::action_invoked(
            &emitter, remote_id, action_key,
        ))
        .context("Failed to emit ActionInvoked D-Bus signal.")
    }

    fn emit_notification_closed(&mut self, remote_id: u32, reason: u32) -> Result<()> {
        {
            let mut guard = self.shared.lock().expect("RemoteBusState mutex poisoned");
            guard.allocator.remove(remote_id);
        }
        let Some(conn) = self.conn.as_ref() else {
            return Ok(());
        };
        let emitter = SignalEmitter::new(conn.inner(), NOTIFICATIONS_OBJECT_PATH)
            .context("Failed to build SignalEmitter for NotificationClosed.")?;
        zbus::block_on(NotificationsIface::notification_closed(
            &emitter, remote_id, reason,
        ))
        .context("Failed to emit NotificationClosed D-Bus signal.")
    }
}

impl Drop for ZbusRemoteNotifications {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed to close remote D-Bus connection cleanly: {err}.");
        }
    }
}

fn run_local_signal_listener(
    iter: MessageIterator,
    queue: Arc<Mutex<VecDeque<LocalBusSignal>>>,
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
                debug!("Local D-Bus notification signal loop ended: {err}.");
                break;
            },
        };
        let header = msg.header();
        let Some(member) = header.member() else {
            continue;
        };
        let signal = match member.as_str() {
            "ActivationToken" => match msg.body().deserialize::<(u32, String)>() {
                Ok((local_id, token)) if local_id != 0 && is_safe_activation_token(&token) => {
                    LocalBusSignal::ActivationToken { local_id, token }
                },
                Ok(_) => continue,
                Err(err) => {
                    debug!("Failed to decode ActivationToken signal body: {err}.");
                    continue;
                },
            },
            "ActionInvoked" => match msg.body().deserialize::<(u32, String)>() {
                Ok((local_id, action_key)) if local_id != 0 && !action_key.is_empty() => {
                    LocalBusSignal::ActionInvoked {
                        local_id,
                        action_key,
                    }
                },
                Ok(_) => continue,
                Err(err) => {
                    debug!("Failed to decode ActionInvoked signal body: {err}.");
                    continue;
                },
            },
            "NotificationClosed" => match msg.body().deserialize::<(u32, u32)>() {
                Ok((local_id, reason)) if local_id != 0 => {
                    LocalBusSignal::NotificationClosed { local_id, reason }
                },
                Ok(_) => continue,
                Err(err) => {
                    debug!("Failed to decode NotificationClosed signal body: {err}.");
                    continue;
                },
            },
            _ => continue,
        };
        {
            let mut guard = queue.lock().expect("LocalBusSignal queue mutex poisoned");
            if guard.len() >= MAX_PENDING_EVENTS {
                warn!(
                    limit = MAX_PENDING_EVENTS,
                    "Local D-Bus signal queue full; dropping oldest signal.",
                );
                guard.pop_front();
            }
            guard.push_back(signal);
        }
        signal_eventfd(&wakeup);
    }
}

/// Live `zbus` implementation of [`LocalNotificationBus`] calling the local
/// desktop's `org.freedesktop.Notifications` service and relaying its
/// `ActionInvoked` and `NotificationClosed` signals in FIFO order.
pub struct ZbusLocalNotifications {
    conn: Option<Connection>,
    queue: Arc<Mutex<VecDeque<LocalBusSignal>>>,
    wakeup: Arc<EventFd>,
    stop_flag: Arc<AtomicBool>,
    signal_thread: Option<JoinHandle<()>>,
}

impl ZbusLocalNotifications {
    /// Connects to the local session D-Bus (or explicit `bus_address`) and
    /// subscribes to `ActionInvoked` and `NotificationClosed` signals.
    pub fn connect(bus_address: Option<&str>) -> Result<Self> {
        let wakeup = Arc::new(create_wakeup_eventfd()?);
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let builder = session_bus_builder("shellfwd", bus_address)?;
        let conn = builder
            .build()
            .map_err(|err| format_session_connect_error("shellfwd", bus_address, err))?;

        let rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .interface(NOTIFICATIONS_INTERFACE)
            .context("Invalid org.freedesktop.Notifications interface name.")?
            .path(NOTIFICATIONS_OBJECT_PATH)
            .context("Invalid /org/freedesktop/Notifications object path.")?
            .build();
        let iter = match MessageIterator::for_match_rule(rule, &conn, Some(64)) {
            Ok(iter) => iter,
            Err(err) => {
                let _ = conn.close();
                return Err(err).context(
                    "Failed to subscribe to local org.freedesktop.Notifications signals.",
                );
            },
        };

        let signal_thread = {
            let queue = Arc::clone(&queue);
            let wakeup = Arc::clone(&wakeup);
            let stop_flag = Arc::clone(&stop_flag);
            match thread::Builder::new()
                .name("shellfwd-dbus-signals".to_string())
                .spawn(move || run_local_signal_listener(iter, queue, wakeup, stop_flag))
            {
                Ok(handle) => handle,
                Err(err) => {
                    let _ = conn.close();
                    return Err(err).context("Failed to spawn local D-Bus signal listener thread.");
                },
            }
        };

        Ok(Self {
            conn: Some(conn),
            queue,
            wakeup,
            stop_flag,
            signal_thread: Some(signal_thread),
        })
    }
}

impl LocalNotificationBus for ZbusLocalNotifications {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        self.wakeup.as_fd()
    }

    fn drain_signals(&mut self) -> Vec<LocalBusSignal> {
        // Drain the eventfd BEFORE popping from the queue so concurrent
        // signals never lose a wakeup edge.
        drain_eventfd(&self.wakeup);
        let mut guard = self
            .queue
            .lock()
            .expect("LocalBusSignal queue mutex poisoned");
        guard.drain(..).collect()
    }

    fn get_capabilities(&mut self) -> Result<Vec<String>> {
        let conn = self
            .conn
            .as_ref()
            .context("Local D-Bus connection is closed.")?;
        let reply = conn
            .call_method(
                Some(NOTIFICATIONS_BUS_NAME),
                NOTIFICATIONS_OBJECT_PATH,
                Some(NOTIFICATIONS_INTERFACE),
                "GetCapabilities",
                &(),
            )
            .context("Failed calling local org.freedesktop.Notifications.GetCapabilities.")?;
        let caps: Vec<String> = reply
            .body()
            .deserialize()
            .context("Failed decoding GetCapabilities reply.")?;
        Ok(sanitize_capabilities(caps))
    }

    fn notify(
        &mut self,
        req: &NotifyRequest,
        replaces_local_id: u32,
        summary: &str,
    ) -> Result<u32> {
        let conn = self
            .conn
            .as_ref()
            .context("Local D-Bus connection is closed.")?;
        let hints = hints_to_dbus(&req.hints);
        let safe_icon = sanitize_icon_name(&req.app_icon);
        let escaped_body = escape_notification_body(&req.body);
        let reply = conn
            .call_method(
                Some(NOTIFICATIONS_BUS_NAME),
                NOTIFICATIONS_OBJECT_PATH,
                Some(NOTIFICATIONS_INTERFACE),
                "Notify",
                &(
                    req.app_name.as_str(),
                    replaces_local_id,
                    safe_icon.as_str(),
                    summary,
                    escaped_body.as_str(),
                    req.actions.as_slice(),
                    hints,
                    req.expire_timeout,
                ),
            )
            .context("Failed calling local org.freedesktop.Notifications.Notify.")?;
        let local_id: u32 = reply
            .body()
            .deserialize()
            .context("Failed decoding local Notify reply.")?;
        Ok(local_id)
    }

    fn close_notification(&mut self, local_id: u32) -> Result<()> {
        let conn = self
            .conn
            .as_ref()
            .context("Local D-Bus connection is closed.")?;
        conn.call_method(
            Some(NOTIFICATIONS_BUS_NAME),
            NOTIFICATIONS_OBJECT_PATH,
            Some(NOTIFICATIONS_INTERFACE),
            "CloseNotification",
            &(local_id,),
        )
        .context("Failed calling local org.freedesktop.Notifications.CloseNotification.")?;
        Ok(())
    }
}

impl Drop for ZbusLocalNotifications {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(conn) = self.conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed to close local D-Bus connection cleanly: {err}.");
        }
        if let Some(handle) = self.signal_thread.take()
            && handle.join().is_err()
        {
            debug!("Local D-Bus signal listener thread panicked on exit.");
        }
    }
}

/// Returns `true` when `org.freedesktop.login1.Manager.PrepareForSleep(start)`
/// indicates the system has resumed from sleep (`start == false`).
pub const fn is_prepare_for_sleep_resume(starting_sleep: bool) -> bool {
    !starting_sleep
}

/// Abstraction for waking `shellfwd`'s `poll(2)` loop when the workstation
/// resumes from sleep/suspend (`org.freedesktop.login1.Manager.PrepareForSleep(false)`).
pub trait SleepResumeMonitor {
    /// Non-blocking descriptor signaled when a sleep-resume event arrives.
    fn wakeup_fd(&self) -> BorrowedFd<'_>;

    /// Drains pending resume notifications and returns `true` if at least one
    /// resume occurred since the last call.
    fn take_resumed(&mut self) -> bool;
}

fn run_sleep_monitor_listener(
    iter: MessageIterator,
    resumed: Arc<AtomicBool>,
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
                debug!("logind PrepareForSleep listener ended: {err}.");
                break;
            },
        };
        let header = msg.header();
        if !matches!(header.member(), Some(member) if member.as_str() == "PrepareForSleep") {
            continue;
        }
        match msg.body().deserialize::<bool>() {
            Ok(starting_sleep) => {
                if is_prepare_for_sleep_resume(starting_sleep) {
                    resumed.store(true, Ordering::Release);
                    signal_eventfd(&wakeup);
                }
            },
            Err(err) => {
                debug!("Failed decoding PrepareForSleep signal payload: {err}.");
            },
        }
    }
}

/// Live `zbus` listener subscribing to `org.freedesktop.login1.Manager.PrepareForSleep`
/// on the system D-Bus so `shellfwd` immediately probes or reconnects on laptop
/// wake instead of waiting out a suspend-paused `poll(2)` timeout.
pub struct ZbusSleepMonitor {
    conn: Option<Connection>,
    resumed: Arc<AtomicBool>,
    wakeup: Arc<EventFd>,
    stop_flag: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ZbusSleepMonitor {
    /// Connects to the system D-Bus and subscribes to `PrepareForSleep`.
    /// Returns `None` if no system D-Bus is reachable (containers, tests, or
    /// non-systemd hosts).
    pub fn try_connect() -> Option<Self> {
        match Self::connect_inner(None) {
            Ok(monitor) => Some(monitor),
            Err(err) => {
                debug!("System D-Bus PrepareForSleep monitor unavailable: {err:#}");
                None
            },
        }
    }

    /// Connects to an explicit D-Bus address (used in tests) and subscribes to
    /// `org.freedesktop.login1.Manager.PrepareForSleep`.
    pub fn connect_address(bus_address: &str) -> Result<Self> {
        Self::connect_inner(Some(bus_address))
    }

    fn connect_inner(bus_address: Option<&str>) -> Result<Self> {
        let wakeup = Arc::new(create_wakeup_eventfd()?);
        let resumed = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let builder = match bus_address {
            Some(addr) => Builder::address(addr)
                .with_context(|| format!("Invalid D-Bus address {addr:?}."))?,
            None => Builder::system().context("Failed to resolve system D-Bus address.")?,
        };
        let conn = builder
            .method_timeout(DBUS_METHOD_TIMEOUT)
            .build()
            .context("Failed to connect to system D-Bus for PrepareForSleep.")?;

        let rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .interface(LOGIND_MANAGER_INTERFACE)
            .context("Invalid logind Manager interface name.")?
            .path(LOGIND_OBJECT_PATH)
            .context("Invalid /org/freedesktop/login1 object path.")?
            .member("PrepareForSleep")
            .context("Invalid PrepareForSleep member name.")?
            .build();
        let iter = match MessageIterator::for_match_rule(rule, &conn, Some(16)) {
            Ok(iter) => iter,
            Err(err) => {
                let _ = conn.close();
                return Err(err).context("Failed subscribing to logind PrepareForSleep.");
            },
        };

        let thread = {
            let resumed = Arc::clone(&resumed);
            let wakeup = Arc::clone(&wakeup);
            let stop_flag = Arc::clone(&stop_flag);
            match thread::Builder::new()
                .name("shellfwd-sleep-monitor".to_string())
                .spawn(move || run_sleep_monitor_listener(iter, resumed, wakeup, stop_flag))
            {
                Ok(handle) => handle,
                Err(err) => {
                    let _ = conn.close();
                    return Err(err).context("Failed spawning sleep monitor thread.");
                },
            }
        };

        Ok(Self {
            conn: Some(conn),
            resumed,
            wakeup,
            stop_flag,
            thread: Some(thread),
        })
    }
}

impl SleepResumeMonitor for ZbusSleepMonitor {
    fn wakeup_fd(&self) -> BorrowedFd<'_> {
        self.wakeup.as_fd()
    }

    fn take_resumed(&mut self) -> bool {
        drain_eventfd(&self.wakeup);
        self.resumed.swap(false, Ordering::AcqRel)
    }
}

impl Drop for ZbusSleepMonitor {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(conn) = self.conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed closing system D-Bus sleep monitor connection cleanly: {err}.");
        }
        if let Some(handle) = self.thread.take()
            && handle.join().is_err()
        {
            debug!("Sleep monitor listener thread panicked on exit.");
        }
    }
}

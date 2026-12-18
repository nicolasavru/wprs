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

//! `zbus`-backed `org.kde.StatusNotifierWatcher` / `org.kde.StatusNotifierItem`
//! and `com.canonical.dbusmenu` remote observer (`shellfwdd`) and local proxy
//! (`shellfwd`), plus pure D-Bus property/menu conversion helpers.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::fs::File;
use std::io::Read;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::path::Path;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use nix::errno::Errno;
use nix::fcntl::OFlag;
use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;
use nix::sys::stat::Mode;
use nix::sys::stat::SFlag;
use tracing::debug;
use tracing::info;
use tracing::warn;
use zbus::MatchRule;
use zbus::blocking::Connection;
use zbus::blocking::MessageIterator;
use zbus::fdo;
use zbus::interface;
use zbus::message::Header;
use zbus::message::Type as MessageType;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::ObjectPath;
use zbus::zvariant::OwnedObjectPath;
use zbus::zvariant::OwnedValue;
use zbus::zvariant::Structure;
use zbus::zvariant::Value;

use crate::dbus::DBUS_METHOD_TIMEOUT;
use crate::dbus::format_session_connect_error;
use crate::dbus::session_bus_builder;
use crate::notifications::sanitize_icon_name;
use crate::notifications::truncate_utf8;
use crate::protocol::Frame;
use crate::protocol::MAX_MENU_DEPTH;
use crate::protocol::MAX_MENU_ICON_BYTES;
use crate::protocol::MAX_MENU_ITEMS;
use crate::protocol::MAX_MENU_LABEL_LEN;
use crate::protocol::MAX_MENU_TOTAL_ICON_BYTES;
use crate::protocol::MAX_MENU_TYPE_LEN;
use crate::protocol::MAX_TRAY_PIXMAP_BYTES;
use crate::protocol::MAX_TRAY_PIXMAP_DIM;
use crate::protocol::MAX_TRAY_PIXMAPS_PER_SET;
use crate::protocol::TrayActionKind;
use crate::protocol::TrayItemSnapshot;
use crate::protocol::TrayMenuEvent;
use crate::protocol::TrayMenuItem;
use crate::protocol::TrayMenuSnapshot;
use crate::protocol::TrayPixmap;
use crate::protocol::TrayToolTip;
use crate::protocol::is_safe_activation_token;
use crate::time::BootTime;
use crate::tray::MAX_REMOTE_ICON_FILE_BYTES;
use crate::tray::MAX_TRAY_ITEMS;
use crate::tray::RemoteTrayEntry;
use crate::tray::RemoteTrayRegistry;
use crate::tray::apply_prefix_to_tray_snapshot;
use crate::tray::candidate_remote_icon_paths;
use crate::tray::decode_png_to_tray_pixmap;
use crate::tray::is_valid_dbus_object_path;
use crate::tray::parse_sni_service_arg;
use crate::tray::proxied_item_object_path;
use crate::tray::proxied_menu_object_path;
use crate::tray::sanitize_menu_event_id;
use crate::tray::sanitize_scroll_orientation;
use crate::tray::sanitize_tray_item_snapshot;
use crate::tray::sanitize_tray_menu_snapshot;

#[cfg(test)]
#[path = "tray_dbus_tests.rs"]
mod tests;

/// Well-known D-Bus name of `StatusNotifierWatcher`.
pub const WATCHER_BUS_NAME: &str = "org.kde.StatusNotifierWatcher";

/// Object path of `StatusNotifierWatcher`.
pub const WATCHER_OBJECT_PATH: &str = "/StatusNotifierWatcher";

/// Interface name of `StatusNotifierWatcher`.
pub const WATCHER_INTERFACE: &str = "org.kde.StatusNotifierWatcher";

/// Interface name of `StatusNotifierItem`.
pub const SNI_INTERFACE: &str = "org.kde.StatusNotifierItem";

/// Interface name of Canonical DBusMenu.
pub const MENU_INTERFACE: &str = "com.canonical.dbusmenu";

/// D-Bus wire representation of one SNI `IconPixmap` entry: `(width, height, argb32)`.
pub type DbusIconPixmap = (i32, i32, Vec<u8>);

/// D-Bus wire representation of `StatusNotifierItem.ToolTip`:
/// `(icon_name, icon_pixmap, title, description)`.
pub type DbusToolTip = (String, Vec<DbusIconPixmap>, String, String);

/// D-Bus wire representation of a `com.canonical.dbusmenu` layout node:
/// `(id, properties, children)`.
pub type DbusMenuLayoutNode = (i32, HashMap<String, OwnedValue>, Vec<OwnedValue>);

const MAX_PENDING_TRAY_EVENTS: usize = 512;
const MAX_WORKER_COMMANDS: usize = 512;
const MAX_PRIORITY_COMMAND_HEADROOM: usize = 128;
const ABOUT_TO_SHOW_WAIT_TIMEOUT: Duration = Duration::from_millis(250);

/// Event delivered from the remote D-Bus SNI watcher/observer to `shellfwdd`'s
/// event loop.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum RemoteTrayEvent {
    /// New or updated remote tray item snapshot.
    ItemUpsert(TrayItemSnapshot),
    /// Remote tray item vanished or was evicted.
    ItemRemoved { item_id: u32 },
    /// New or updated DBusMenu layout for a remote tray item.
    MenuUpdate(TrayMenuSnapshot),
}

/// Remote D-Bus system-tray observer abstraction used by `shellfwdd`.
pub trait RemoteTrayBus {
    /// Optional non-blocking file descriptor signaled whenever
    /// [`Self::drain_events`] has pending events.
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>>;

    /// Drains all queued remote tray events in FIFO order.
    fn drain_events(&mut self) -> Vec<RemoteTrayEvent>;

    /// Updates whether a `CAP_TRAY`-capable client is currently attached.
    ///
    /// When `connected` is `true`, returns the ordered replay [`Frame`]s
    /// (`TrayItemUpsert` + `TrayMenuUpdate`) for all currently live remote tray
    /// items.
    fn set_tray_client_connected(&mut self, connected: bool) -> Vec<Frame>;

    /// Delivers a host `xdg_activation_v1` token to the remote SNI item
    /// (`org.kde.StatusNotifierItem.ProvideXdgActivationToken`) strictly ahead
    /// of subsequent actions (`Activate`, `ContextMenu`, ...).
    fn provide_activation_token(&mut self, item_id: u32, token: String) -> Result<()>;

    /// Invokes an SNI action (`Activate`, `SecondaryActivate`, `ContextMenu`,
    /// `Scroll`) on the remote tray item identified by `item_id`.
    fn invoke_item_action(&mut self, item_id: u32, action: TrayActionKind) -> Result<()>;

    /// Invokes `com.canonical.dbusmenu.Event` on the remote menu for `event.item_id`.
    fn invoke_menu_event(&mut self, event: TrayMenuEvent) -> Result<()>;

    /// Invokes `com.canonical.dbusmenu.AboutToShow` and refreshes `GetLayout`
    /// for `item_id`, emitting an updated [`RemoteTrayEvent::MenuUpdate`].
    fn request_menu_refresh(&mut self, item_id: u32, parent_id: i32) -> Result<()>;
}

/// No-op [`RemoteTrayBus`] used when tray proxying is disabled on `shellfwdd`.
#[derive(Debug, Default, Copy, Clone)]
pub struct NoopRemoteTrayBus;

impl RemoteTrayBus for NoopRemoteTrayBus {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        None
    }

    fn drain_events(&mut self) -> Vec<RemoteTrayEvent> {
        Vec::new()
    }

    fn set_tray_client_connected(&mut self, _connected: bool) -> Vec<Frame> {
        Vec::new()
    }

    fn provide_activation_token(&mut self, _item_id: u32, _token: String) -> Result<()> {
        Ok(())
    }

    fn invoke_item_action(&mut self, _item_id: u32, _action: TrayActionKind) -> Result<()> {
        Ok(())
    }

    fn invoke_menu_event(&mut self, _event: TrayMenuEvent) -> Result<()> {
        Ok(())
    }

    fn request_menu_refresh(&mut self, _item_id: u32, _parent_id: i32) -> Result<()> {
        Ok(())
    }
}

impl<T: RemoteTrayBus> RemoteTrayBus for Option<T> {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        self.as_ref().and_then(RemoteTrayBus::wakeup_fd)
    }

    fn drain_events(&mut self) -> Vec<RemoteTrayEvent> {
        self.as_mut()
            .map_or_else(Vec::new, RemoteTrayBus::drain_events)
    }

    fn set_tray_client_connected(&mut self, connected: bool) -> Vec<Frame> {
        self.as_mut()
            .map_or_else(Vec::new, |inner| inner.set_tray_client_connected(connected))
    }

    fn provide_activation_token(&mut self, item_id: u32, token: String) -> Result<()> {
        match self {
            Some(inner) => inner.provide_activation_token(item_id, token),
            None => Ok(()),
        }
    }

    fn invoke_item_action(&mut self, item_id: u32, action: TrayActionKind) -> Result<()> {
        match self {
            Some(inner) => inner.invoke_item_action(item_id, action),
            None => Ok(()),
        }
    }

    fn invoke_menu_event(&mut self, event: TrayMenuEvent) -> Result<()> {
        match self {
            Some(inner) => inner.invoke_menu_event(event),
            None => Ok(()),
        }
    }

    fn request_menu_refresh(&mut self, item_id: u32, parent_id: i32) -> Result<()> {
        match self {
            Some(inner) => inner.request_menu_refresh(item_id, parent_id),
            None => Ok(()),
        }
    }
}

/// Event delivered from a local proxied SNI / DBusMenu object to `shellfwd`'s
/// event loop.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum LocalTrayEvent {
    /// Local desktop panel delivered an `xdg_activation_v1` token via
    /// `ProvideXdgActivationToken` immediately ahead of an item interaction.
    ProvideActivationToken { item_id: u32, token: String },
    /// Local user interacted with a proxied tray icon.
    ItemAction {
        item_id: u32,
        action: TrayActionKind,
    },
    /// Local user triggered a `com.canonical.dbusmenu.Event`.
    MenuEvent(TrayMenuEvent),
    /// Local panel invoked `com.canonical.dbusmenu.AboutToShow`.
    MenuRefreshRequest { item_id: u32, parent_id: i32 },
}

/// Local D-Bus system-tray proxy abstraction used by `shellfwd`.
pub trait LocalTrayBus {
    /// Optional non-blocking file descriptor signaled whenever
    /// [`Self::drain_events`] has pending local tray events.
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>>;

    /// Drains all queued local tray interaction events in FIFO order.
    fn drain_events(&mut self) -> Vec<LocalTrayEvent>;

    /// Exports or updates a proxied local `org.kde.StatusNotifierItem` for
    /// `snapshot`, applying optional `--prefix`.
    fn upsert_item(&mut self, snapshot: TrayItemSnapshot, prefix: Option<&str>) -> Result<()>;

    /// Unexports and closes the proxied local tray item and menu for `item_id`.
    fn remove_item(&mut self, item_id: u32);

    /// Exports or updates the proxied local `com.canonical.dbusmenu` tree for
    /// `menu.item_id` and emits `LayoutUpdated`.
    fn update_menu(&mut self, menu: TrayMenuSnapshot) -> Result<()>;

    /// Cleanly unexports and closes all active proxied local tray items (used
    /// on disconnect and shutdown).
    fn clear_all(&mut self);
}

/// No-op [`LocalTrayBus`] used when `--tray=false` on `shellfwd`.
#[derive(Debug, Default, Copy, Clone)]
pub struct NoopLocalTrayBus;

impl LocalTrayBus for NoopLocalTrayBus {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        None
    }

    fn drain_events(&mut self) -> Vec<LocalTrayEvent> {
        Vec::new()
    }

    fn upsert_item(&mut self, _snapshot: TrayItemSnapshot, _prefix: Option<&str>) -> Result<()> {
        Ok(())
    }

    fn remove_item(&mut self, _item_id: u32) {}

    fn update_menu(&mut self, _menu: TrayMenuSnapshot) -> Result<()> {
        Ok(())
    }

    fn clear_all(&mut self) {}
}

impl<T: LocalTrayBus> LocalTrayBus for Option<T> {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        self.as_ref().and_then(LocalTrayBus::wakeup_fd)
    }

    fn drain_events(&mut self) -> Vec<LocalTrayEvent> {
        self.as_mut()
            .map_or_else(Vec::new, LocalTrayBus::drain_events)
    }

    fn upsert_item(&mut self, snapshot: TrayItemSnapshot, prefix: Option<&str>) -> Result<()> {
        match self {
            Some(inner) => inner.upsert_item(snapshot, prefix),
            None => Ok(()),
        }
    }

    fn remove_item(&mut self, item_id: u32) {
        if let Some(inner) = self {
            inner.remove_item(item_id);
        }
    }

    fn update_menu(&mut self, menu: TrayMenuSnapshot) -> Result<()> {
        match self {
            Some(inner) => inner.update_menu(menu),
            None => Ok(()),
        }
    }

    fn clear_all(&mut self) {
        if let Some(inner) = self {
            inner.clear_all();
        }
    }
}

fn create_wakeup_eventfd() -> Result<EventFd> {
    EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
        .context("Failed to create eventfd for tray D-Bus wakeup signaling.")
}

fn signal_eventfd(efd: &EventFd) {
    if let Err(err) = efd.write(1)
        && err != Errno::EAGAIN
    {
        debug!("Failed to signal tray wakeup eventfd: {err}.");
    }
}

fn drain_eventfd(efd: &EventFd) {
    loop {
        match efd.read() {
            Ok(_) => continue,
            Err(Errno::EAGAIN) => break,
            Err(Errno::EINTR) => continue,
            Err(err) => {
                debug!("Failed to drain tray wakeup eventfd: {err}.");
                break;
            },
        }
    }
}

struct CommandQueue<T> {
    state: Mutex<(VecDeque<T>, bool)>,
    cv: Condvar,
    cap: usize,
    priority_cap: usize,
}

impl<T> CommandQueue<T> {
    fn new(cap: usize) -> Self {
        Self::with_priority_cap(cap, cap.saturating_add(MAX_PRIORITY_COMMAND_HEADROOM))
    }

    fn with_priority_cap(cap: usize, priority_cap: usize) -> Self {
        assert!(priority_cap >= cap, "priority_cap must be >= cap");
        Self {
            state: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            cap,
            priority_cap,
        }
    }

    fn push(&self, cmd: T) -> bool {
        let mut guard = self.state.lock().expect("CommandQueue mutex poisoned");
        if guard.1 || guard.0.len() >= self.cap {
            return false;
        }
        guard.0.push_back(cmd);
        self.cv.notify_one();
        true
    }

    /// Enqueues a high-priority command within `priority_cap`, deduplicating
    /// against any already-queued command matched by `is_duplicate`.
    fn push_priority_dedup(&self, cmd: T, is_duplicate: impl Fn(&T) -> bool) -> bool {
        let mut guard = self.state.lock().expect("CommandQueue mutex poisoned");
        if guard.1 {
            return false;
        }
        if guard.0.iter().any(is_duplicate) {
            return true;
        }
        if guard.0.len() >= self.priority_cap {
            return false;
        }
        guard.0.push_back(cmd);
        self.cv.notify_one();
        true
    }

    /// Drops superseded commands (those where `retain` returns `false`) before
    /// enqueuing `cmd`, ensuring teardown barriers such as `ClearAll` always
    /// make progress without growing the queue unboundedly.
    fn retain_and_push_priority(&self, retain: impl Fn(&T) -> bool, cmd: T) -> bool {
        let mut guard = self.state.lock().expect("CommandQueue mutex poisoned");
        if guard.1 {
            return false;
        }
        guard.0.retain(retain);
        if guard.0.len() >= self.priority_cap {
            return false;
        }
        guard.0.push_back(cmd);
        self.cv.notify_one();
        true
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.state
            .lock()
            .expect("CommandQueue mutex poisoned")
            .0
            .len()
    }

    fn close_immediately(&self) {
        let mut guard = self.state.lock().expect("CommandQueue mutex poisoned");
        guard.0.clear();
        guard.1 = true;
        self.cv.notify_all();
    }

    fn pop(&self) -> Option<T> {
        let mut guard = self.state.lock().expect("CommandQueue mutex poisoned");
        loop {
            if let Some(cmd) = guard.0.pop_front() {
                return Some(cmd);
            }
            if guard.1 {
                return None;
            }
            guard = self.cv.wait(guard).expect("CommandQueue mutex poisoned");
        }
    }
}

fn peel_variant<'a, 'v>(mut val: &'a Value<'v>) -> &'a Value<'v> {
    while let Value::Value(inner) = val {
        val = inner;
    }
    val
}

fn value_as_str<'a, 'v>(val: &'a Value<'v>) -> Option<&'a str> {
    match peel_variant(val) {
        Value::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn value_as_bool(val: &Value<'_>) -> Option<bool> {
    match peel_variant(val) {
        Value::Bool(b) => Some(*b),
        _ => None,
    }
}

fn value_as_i32(val: &Value<'_>) -> Option<i32> {
    match peel_variant(val) {
        Value::I32(n) => Some(*n),
        Value::U32(n) => i32::try_from(*n).ok(),
        Value::I16(n) => Some(i32::from(*n)),
        Value::U16(n) => Some(i32::from(*n)),
        Value::U8(n) => Some(i32::from(*n)),
        _ => None,
    }
}

fn value_as_object_path<'a, 'v>(val: &'a Value<'v>) -> Option<&'a str> {
    match peel_variant(val) {
        Value::ObjectPath(p) => Some(p.as_str()),
        Value::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn parse_dbus_bytes(val: &Value<'_>, max_bytes: usize) -> Option<Vec<u8>> {
    let Value::Array(arr) = peel_variant(val) else {
        return None;
    };
    if arr.len() > max_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr.iter() {
        let Value::U8(b) = peel_variant(elem) else {
            return None;
        };
        out.push(*b);
    }
    Some(out)
}

fn parse_dbus_pixmaps(val: &Value<'_>) -> Vec<TrayPixmap> {
    let Value::Array(arr) = peel_variant(val) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len().min(MAX_TRAY_PIXMAPS_PER_SET));
    for elem in arr.iter() {
        if out.len() >= MAX_TRAY_PIXMAPS_PER_SET {
            break;
        }
        let Value::Structure(structure) = peel_variant(elem) else {
            continue;
        };
        let fields = structure.fields();
        if fields.len() != 3 {
            continue;
        }
        let Some(width) = value_as_i32(&fields[0]) else {
            continue;
        };
        let Some(height) = value_as_i32(&fields[1]) else {
            continue;
        };
        if !(1..=MAX_TRAY_PIXMAP_DIM).contains(&width)
            || !(1..=MAX_TRAY_PIXMAP_DIM).contains(&height)
        {
            continue;
        }
        let expected_len = (width as usize) * (height as usize) * 4;
        if expected_len > MAX_TRAY_PIXMAP_BYTES {
            continue;
        }
        let Some(argb32) = parse_dbus_bytes(&fields[2], expected_len) else {
            continue;
        };
        if argb32.len() != expected_len {
            continue;
        }
        let pm = TrayPixmap {
            width,
            height,
            argb32,
        };
        if pm.validate().is_ok() {
            out.push(pm);
        }
    }
    out
}

fn parse_dbus_tooltip(val: &Value<'_>) -> Option<TrayToolTip> {
    let Value::Structure(structure) = peel_variant(val) else {
        return None;
    };
    let fields = structure.fields();
    if fields.len() != 4 {
        return None;
    }
    let icon_name = value_as_str(&fields[0]).unwrap_or("").to_string();
    let icon_pixmap = parse_dbus_pixmaps(&fields[1]);
    let title = value_as_str(&fields[2]).unwrap_or("").to_string();
    let description = value_as_str(&fields[3]).unwrap_or("").to_string();
    if icon_name.is_empty() && icon_pixmap.is_empty() && title.is_empty() && description.is_empty()
    {
        return None;
    }
    Some(TrayToolTip {
        icon_name,
        icon_pixmap,
        title,
        description,
    })
}

struct RawSniIconHints {
    icon_theme_path: String,
    icon_name: String,
    attention_icon_name: String,
    overlay_icon_name: String,
    tooltip_icon_name: String,
}

fn parse_dbus_sni_properties_raw(
    item_id: u32,
    props: &HashMap<String, OwnedValue>,
) -> (TrayItemSnapshot, Option<String>, RawSniIconHints) {
    let get_str = |key: &str| -> String {
        props
            .get(key)
            .and_then(|v| value_as_str(v))
            .unwrap_or("")
            .to_string()
    };
    let get_pixmaps = |key: &str| -> Vec<TrayPixmap> {
        props
            .get(key)
            .map_or_else(Vec::new, |v| parse_dbus_pixmaps(v))
    };

    let menu_path = props
        .get("Menu")
        .and_then(|v| value_as_object_path(v))
        .filter(|path| {
            !path.is_empty()
                && *path != "/"
                && *path != "/NO_DBUSMENU"
                && is_valid_dbus_object_path(path)
        })
        .map(str::to_string);

    let icon_theme_path = get_str("IconThemePath");
    let icon_name = get_str("IconName");
    let attention_icon_name = get_str("AttentionIconName");
    let overlay_icon_name = get_str("OverlayIconName");
    let tool_tip = props.get("ToolTip").and_then(|v| parse_dbus_tooltip(v));
    let tooltip_icon_name = tool_tip
        .as_ref()
        .map(|tt| tt.icon_name.clone())
        .unwrap_or_default();

    let raw_icons = RawSniIconHints {
        icon_theme_path,
        icon_name: icon_name.clone(),
        attention_icon_name: attention_icon_name.clone(),
        overlay_icon_name: overlay_icon_name.clone(),
        tooltip_icon_name,
    };

    let snapshot = TrayItemSnapshot {
        item_id,
        id: get_str("Id"),
        category: get_str("Category"),
        title: get_str("Title"),
        status: get_str("Status"),
        icon_name,
        icon_pixmap: get_pixmaps("IconPixmap"),
        attention_icon_name,
        attention_icon_pixmap: get_pixmaps("AttentionIconPixmap"),
        overlay_icon_name,
        overlay_icon_pixmap: get_pixmaps("OverlayIconPixmap"),
        tool_tip,
        item_is_menu: props
            .get("ItemIsMenu")
            .and_then(|v| value_as_bool(v))
            .unwrap_or(false),
        has_menu: menu_path.is_some(),
    };
    (snapshot, menu_path, raw_icons)
}

/// Parses an `org.freedesktop.DBus.Properties.GetAll("org.kde.StatusNotifierItem")`
/// map into a sanitized [`TrayItemSnapshot`] and optional remote DBusMenu
/// object path (pure, without touching the local filesystem).
pub fn parse_dbus_sni_properties(
    item_id: u32,
    props: &HashMap<String, OwnedValue>,
) -> (TrayItemSnapshot, Option<String>) {
    let (snapshot, menu_path, _) = parse_dbus_sni_properties_raw(item_id, props);
    (sanitize_tray_item_snapshot(snapshot), menu_path)
}

fn read_remote_icon_file_bounded(path: &Path) -> Option<Vec<u8>> {
    let fd = nix::fcntl::open(
        path,
        OFlag::O_RDONLY | OFlag::O_NONBLOCK | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let stat = nix::sys::stat::fstat(&fd).ok()?;
    let file_type = SFlag::from_bits_truncate(stat.st_mode) & SFlag::S_IFMT;
    if file_type != SFlag::S_IFREG {
        debug!(path = %path.display(), "Ignoring non-regular remote SNI icon file.");
        return None;
    }
    let Ok(file_size) = usize::try_from(stat.st_size) else {
        return None;
    };
    if file_size == 0 || file_size > MAX_REMOTE_ICON_FILE_BYTES {
        debug!(
            path = %path.display(),
            bytes = file_size,
            limit = MAX_REMOTE_ICON_FILE_BYTES,
            "Ignoring empty or oversized remote SNI icon file.",
        );
        return None;
    }
    let file = File::from(fd);
    let mut buf = Vec::with_capacity(file_size);
    let cap = u64::try_from(MAX_REMOTE_ICON_FILE_BYTES + 1).expect("file limit fits in u64");
    if file.take(cap).read_to_end(&mut buf).is_err() {
        return None;
    }
    if buf.is_empty() || buf.len() > MAX_REMOTE_ICON_FILE_BYTES {
        return None;
    }
    Some(buf)
}

/// Safely resolves an SNI icon referenced by remote `icon_theme_path` and/or
/// absolute-path `raw_icon_name` into a network-byte-order ARGB32
/// [`TrayPixmap`], enforcing `O_NOFOLLOW`, regular-file checks, and strict
/// byte/dimension limits.
pub fn resolve_remote_icon_to_pixmap(
    icon_theme_path: &str,
    raw_icon_name: &str,
) -> Option<TrayPixmap> {
    for candidate in candidate_remote_icon_paths(icon_theme_path, raw_icon_name) {
        let Some(bytes) = read_remote_icon_file_bounded(&candidate) else {
            continue;
        };
        match decode_png_to_tray_pixmap(&bytes) {
            Ok(pm) => return Some(pm),
            Err(reason) => {
                debug!(
                    path = %candidate.display(),
                    "Failed decoding remote SNI PNG icon: {reason}.",
                );
            },
        }
    }
    None
}

fn resolve_raw_sni_icons(
    mut snapshot: TrayItemSnapshot,
    raw_icons: &RawSniIconHints,
) -> TrayItemSnapshot {
    let maybe_resolve = |existing: &mut Vec<TrayPixmap>, raw_name: &str| {
        if existing.is_empty()
            && !raw_name.is_empty()
            && (!raw_icons.icon_theme_path.is_empty() || raw_name.starts_with('/'))
            && let Some(pm) = resolve_remote_icon_to_pixmap(&raw_icons.icon_theme_path, raw_name)
        {
            existing.push(pm);
        }
    };
    maybe_resolve(&mut snapshot.icon_pixmap, &raw_icons.icon_name);
    maybe_resolve(
        &mut snapshot.attention_icon_pixmap,
        &raw_icons.attention_icon_name,
    );
    maybe_resolve(
        &mut snapshot.overlay_icon_pixmap,
        &raw_icons.overlay_icon_name,
    );
    if let Some(tt) = snapshot.tool_tip.as_mut() {
        maybe_resolve(&mut tt.icon_pixmap, &raw_icons.tooltip_icon_name);
    }
    sanitize_tray_item_snapshot(snapshot)
}

/// Parses an `org.freedesktop.DBus.Properties.GetAll("org.kde.StatusNotifierItem")`
/// map, resolves any remote `IconThemePath` / absolute-path `IconName` PNGs
/// into ARGB32 [`TrayPixmap`]s, and returns the sanitized [`TrayItemSnapshot`]
/// and optional remote DBusMenu object path.
pub fn parse_and_resolve_dbus_sni_properties(
    item_id: u32,
    props: &HashMap<String, OwnedValue>,
) -> (TrayItemSnapshot, Option<String>) {
    let (snapshot, menu_path, raw_icons) = parse_dbus_sni_properties_raw(item_id, props);
    (resolve_raw_sni_icons(snapshot, &raw_icons), menu_path)
}

fn apply_menu_property(
    item: &mut TrayMenuItem,
    key: &str,
    val: &Value<'_>,
    remaining_icon_bytes: &mut usize,
) {
    match key {
        "label" => {
            if let Some(s) = value_as_str(val) {
                item.label = truncate_utf8(s, MAX_MENU_LABEL_LEN);
            }
        },
        "enabled" => {
            if let Some(b) = value_as_bool(val) {
                item.enabled = b;
            }
        },
        "visible" => {
            if let Some(b) = value_as_bool(val) {
                item.visible = b;
            }
        },
        "type" => {
            if let Some(s) = value_as_str(val) {
                item.item_type = truncate_utf8(s, MAX_MENU_TYPE_LEN);
            }
        },
        "icon-name" => {
            if let Some(s) = value_as_str(val) {
                item.icon_name = sanitize_icon_name(s);
            }
        },
        "icon-data" => {
            let cap = MAX_MENU_ICON_BYTES.min(*remaining_icon_bytes);
            if let Some(bytes) = parse_dbus_bytes(val, cap)
                && !bytes.is_empty()
            {
                *remaining_icon_bytes -= bytes.len();
                item.icon_data = Some(bytes);
            }
        },
        "toggle-type" => {
            if let Some(s) = value_as_str(val) {
                item.toggle_type = truncate_utf8(s, MAX_MENU_TYPE_LEN);
            }
        },
        "toggle-state" => {
            if let Some(state) = value_as_i32(val) {
                item.toggle_state = if (-1..=1).contains(&state) { state } else { -1 };
            }
        },
        "children-display" => {
            if let Some(s) = value_as_str(val) {
                item.children_display = truncate_utf8(s, MAX_MENU_TYPE_LEN);
            }
        },
        _ => {},
    }
}

fn parse_dbus_menu_child_value(
    val: &Value<'_>,
    depth: usize,
    remaining_nodes: &mut usize,
    remaining_icon_bytes: &mut usize,
) -> Option<TrayMenuItem> {
    let Value::Structure(structure) = peel_variant(val) else {
        return None;
    };
    let fields = structure.fields();
    if fields.len() != 3 {
        return None;
    }
    let id = value_as_i32(&fields[0])?;
    let mut item = TrayMenuItem {
        id,
        ..TrayMenuItem::default()
    };
    if let Value::Dict(dict) = peel_variant(&fields[1]) {
        for (k, v) in dict.iter() {
            if let Some(key) = value_as_str(k) {
                apply_menu_property(&mut item, key, v, remaining_icon_bytes);
            }
        }
    }
    if depth < MAX_MENU_DEPTH
        && let Value::Array(children_arr) = peel_variant(&fields[2])
    {
        for child_val in children_arr.iter() {
            if *remaining_nodes == 0 {
                break;
            }
            *remaining_nodes -= 1;
            if let Some(child) = parse_dbus_menu_child_value(
                child_val,
                depth + 1,
                remaining_nodes,
                remaining_icon_bytes,
            ) {
                item.children.push(child);
            }
        }
    }
    Some(item)
}

/// Parses a `com.canonical.dbusmenu.GetLayout` reply node into a sanitized
/// [`TrayMenuSnapshot`].
pub fn parse_dbus_menu_layout(
    item_id: u32,
    revision: u32,
    root_node: &DbusMenuLayoutNode,
) -> TrayMenuSnapshot {
    let mut remaining_nodes = MAX_MENU_ITEMS - 1;
    let mut remaining_icon_bytes = MAX_MENU_TOTAL_ICON_BYTES;
    let mut root = TrayMenuItem {
        id: root_node.0,
        ..TrayMenuItem::default()
    };
    for (key, val) in &root_node.1 {
        apply_menu_property(&mut root, key, val, &mut remaining_icon_bytes);
    }
    for child_val in &root_node.2 {
        if remaining_nodes == 0 {
            break;
        }
        remaining_nodes -= 1;
        if let Some(child) = parse_dbus_menu_child_value(
            child_val,
            1,
            &mut remaining_nodes,
            &mut remaining_icon_bytes,
        ) {
            root.children.push(child);
        }
    }
    sanitize_tray_menu_snapshot(TrayMenuSnapshot {
        item_id,
        revision,
        root,
    })
}

fn owned_str_value(s: &str) -> OwnedValue {
    OwnedValue::try_from(Value::from(s.to_string())).expect("String converts to OwnedValue")
}

/// Converts a [`TrayMenuItem`]'s properties into a `com.canonical.dbusmenu`
/// `a{sv}` property map filtered by `property_names` (empty means all).
pub fn tray_menu_item_properties(
    item: &TrayMenuItem,
    property_names: &[String],
) -> HashMap<String, OwnedValue> {
    let want = |name: &str| {
        property_names.is_empty() || property_names.iter().any(|requested| requested == name)
    };
    let mut props = HashMap::new();
    if !item.item_type.is_empty() && want("type") {
        props.insert("type".to_string(), owned_str_value(&item.item_type));
    }
    if !item.label.is_empty() && want("label") {
        props.insert("label".to_string(), owned_str_value(&item.label));
    }
    if want("enabled") {
        props.insert("enabled".to_string(), OwnedValue::from(item.enabled));
    }
    if want("visible") {
        props.insert("visible".to_string(), OwnedValue::from(item.visible));
    }
    if !item.icon_name.is_empty() && want("icon-name") {
        props.insert("icon-name".to_string(), owned_str_value(&item.icon_name));
    }
    if let Some(icon_data) = &item.icon_data
        && !icon_data.is_empty()
        && want("icon-data")
    {
        let owned = OwnedValue::try_from(Value::from(icon_data.clone()))
            .expect("Vec<u8> converts to OwnedValue");
        props.insert("icon-data".to_string(), owned);
    }
    if !item.toggle_type.is_empty() && want("toggle-type") {
        props.insert(
            "toggle-type".to_string(),
            owned_str_value(&item.toggle_type),
        );
    }
    if (!item.toggle_type.is_empty() || item.toggle_state >= 0) && want("toggle-state") {
        props.insert(
            "toggle-state".to_string(),
            OwnedValue::from(item.toggle_state),
        );
    }
    let children_display = if !item.children_display.is_empty() {
        Some(item.children_display.as_str())
    } else if !item.children.is_empty() {
        Some("submenu")
    } else {
        None
    };
    if let Some(display) = children_display
        && want("children-display")
    {
        props.insert("children-display".to_string(), owned_str_value(display));
    }
    props
}

/// Converts a [`TrayMenuItem`] (already pruned by [`TrayMenuItem::find_subtree`])
/// into a D-Bus `(ia{sv}av)` layout tuple.
pub fn tray_menu_item_to_dbus_tuple(
    node: &TrayMenuItem,
    property_names: &[String],
) -> DbusMenuLayoutNode {
    let props = tray_menu_item_properties(node, property_names);
    let children = node
        .children
        .iter()
        .map(|child| {
            let tuple = tray_menu_item_to_dbus_tuple(child, property_names);
            OwnedValue::try_from(Value::Structure(Structure::from(tuple)))
                .expect("DBusMenu child tuple converts to OwnedValue")
        })
        .collect();
    (node.id, props, children)
}

fn pixmaps_to_dbus(pixmaps: &[TrayPixmap]) -> Vec<DbusIconPixmap> {
    pixmaps
        .iter()
        .map(|pm| (pm.width, pm.height, pm.argb32.clone()))
        .collect()
}

fn build_dbus_connection(role: &str, bus_address: Option<&str>) -> Result<Connection> {
    session_bus_builder(role, bus_address)?
        .build()
        .map_err(|err| format_session_connect_error(role, bus_address, err))
}

// ---------------------------------------------------------------------------
// Remote D-Bus SNI Watcher + Item/Menu Observer (`shellfwdd`)
// ---------------------------------------------------------------------------

struct RemoteTrayShared {
    registry: RemoteTrayRegistry,
    registered_hosts: HashSet<String>,
    client_connected: bool,
    pending: VecDeque<RemoteTrayEvent>,
}

impl RemoteTrayShared {
    fn new() -> Self {
        Self {
            registry: RemoteTrayRegistry::default(),
            registered_hosts: HashSet::new(),
            client_connected: false,
            pending: VecDeque::new(),
        }
    }

    fn is_host_registered(&self) -> bool {
        self.client_connected || !self.registered_hosts.is_empty()
    }

    fn push_event(&mut self, event: RemoteTrayEvent) {
        if self.pending.len() >= MAX_PENDING_TRAY_EVENTS {
            warn!(
                limit = MAX_PENDING_TRAY_EVENTS,
                "Remote tray event queue full; dropping oldest event.",
            );
            self.pending.pop_front();
        }
        self.pending.push_back(event);
    }
}

enum RemoteTrayWorkerCmd {
    RegisterItem {
        item_id: u32,
        bus_name: String,
        evicted: Option<RemoteTrayEntry>,
    },
    RefreshItem {
        item_id: u32,
    },
    RefreshMenu {
        item_id: u32,
    },
    NameVanished {
        name: String,
    },
    NameOwnerTransferred {
        name: String,
        new_owner: String,
    },
    EmitHostRegistered,
    EmitHostUnregistered,
    ProvideActivationToken {
        item_id: u32,
        token: String,
    },
    InvokeItemAction {
        item_id: u32,
        action: TrayActionKind,
    },
    InvokeMenuEvent(TrayMenuEvent),
    MenuAboutToShow {
        item_id: u32,
        parent_id: i32,
    },
}

struct StatusNotifierWatcherIface {
    shared: Arc<Mutex<RemoteTrayShared>>,
    worker_cmds: Arc<CommandQueue<RemoteTrayWorkerCmd>>,
}

#[interface(name = "org.kde.StatusNotifierWatcher")]
impl StatusNotifierWatcherIface {
    fn register_status_notifier_item(
        &self,
        #[zbus(header)] header: Header<'_>,
        service: &str,
    ) -> fdo::Result<()> {
        let sender = header.sender().map_or("", |s| s.as_str());
        let (bus_name, object_path) = parse_sni_service_arg(service, sender).map_err(|reason| {
            fdo::Error::InvalidArgs(format!("Invalid SNI service {service:?}: {reason}."))
        })?;
        let provisional_owner = if bus_name.starts_with(':') {
            bus_name.clone()
        } else {
            sender.to_string()
        };
        let outcome = {
            let mut guard = self.shared.lock().expect("RemoteTrayShared mutex poisoned");
            guard
                .registry
                .register(bus_name.clone(), provisional_owner, object_path)
        };
        if !self.worker_cmds.push(RemoteTrayWorkerCmd::RegisterItem {
            item_id: outcome.item_id,
            bus_name,
            evicted: outcome.evicted,
        }) {
            warn!(
                item_id = outcome.item_id,
                "Remote tray worker queue full; dropping registration refresh.",
            );
        }
        Ok(())
    }

    fn register_status_notifier_host(
        &self,
        #[zbus(header)] header: Header<'_>,
        service: &str,
    ) -> fdo::Result<()> {
        let sender = header.sender().map_or("", |s| s.as_str());
        if service.is_empty() && sender.is_empty() {
            return Err(fdo::Error::InvalidArgs(
                "Host service must not be empty.".to_string(),
            ));
        }
        let host_key = if !sender.is_empty() {
            sender.to_string()
        } else {
            service.to_string()
        };
        let became_registered = {
            let mut guard = self.shared.lock().expect("RemoteTrayShared mutex poisoned");
            let was = guard.is_host_registered();
            guard.registered_hosts.insert(host_key);
            !was && guard.is_host_registered()
        };
        if became_registered {
            let _ = self
                .worker_cmds
                .push_priority_dedup(RemoteTrayWorkerCmd::EmitHostRegistered, |cmd| {
                    matches!(cmd, RemoteTrayWorkerCmd::EmitHostRegistered)
                });
        }
        Ok(())
    }

    #[zbus(property)]
    fn registered_status_notifier_items(&self) -> Vec<String> {
        self.shared
            .lock()
            .expect("RemoteTrayShared mutex poisoned")
            .registry
            .registered_services()
    }

    #[zbus(property)]
    fn is_status_notifier_host_registered(&self) -> bool {
        self.shared
            .lock()
            .expect("RemoteTrayShared mutex poisoned")
            .is_host_registered()
    }

    #[zbus(property)]
    fn protocol_version(&self) -> i32 {
        0
    }

    #[zbus(signal)]
    async fn status_notifier_item_registered(
        emitter: &SignalEmitter<'_>,
        service: &str,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn status_notifier_item_unregistered(
        emitter: &SignalEmitter<'_>,
        service: &str,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn status_notifier_host_registered(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn status_notifier_host_unregistered(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;
}

fn emit_watcher_item_registered(conn: &Connection, service: &str) {
    if let Ok(emitter) = SignalEmitter::new(conn.inner(), WATCHER_OBJECT_PATH)
        && let Err(err) = zbus::block_on(
            StatusNotifierWatcherIface::status_notifier_item_registered(&emitter, service),
        )
    {
        debug!(
            service,
            "Failed emitting StatusNotifierItemRegistered: {err}."
        );
    }
}

fn emit_watcher_item_unregistered(conn: &Connection, service: &str) {
    if let Ok(emitter) = SignalEmitter::new(conn.inner(), WATCHER_OBJECT_PATH)
        && let Err(err) = zbus::block_on(
            StatusNotifierWatcherIface::status_notifier_item_unregistered(&emitter, service),
        )
    {
        debug!(
            service,
            "Failed emitting StatusNotifierItemUnregistered: {err}."
        );
    }
}

fn emit_watcher_host_registered(conn: &Connection) {
    if let Ok(emitter) = SignalEmitter::new(conn.inner(), WATCHER_OBJECT_PATH)
        && let Err(err) = zbus::block_on(
            StatusNotifierWatcherIface::status_notifier_host_registered(&emitter),
        )
    {
        debug!("Failed emitting StatusNotifierHostRegistered: {err}.");
    }
}

fn emit_watcher_host_unregistered(conn: &Connection) {
    if let Ok(emitter) = SignalEmitter::new(conn.inner(), WATCHER_OBJECT_PATH)
        && let Err(err) =
            zbus::block_on(StatusNotifierWatcherIface::status_notifier_host_unregistered(&emitter))
    {
        debug!("Failed emitting StatusNotifierHostUnregistered: {err}.");
    }
}

fn fetch_remote_sni_properties(
    conn: &Connection,
    destination: &str,
    object_path: &str,
    item_id: u32,
) -> Result<(TrayItemSnapshot, Option<String>)> {
    let reply = conn
        .call_method(
            Some(destination),
            object_path,
            Some("org.freedesktop.DBus.Properties"),
            "GetAll",
            &(SNI_INTERFACE,),
        )
        .with_context(|| format!("Failed GetAll(SNI) on {destination}{object_path}."))?;
    let props: HashMap<String, OwnedValue> = reply
        .body()
        .deserialize()
        .context("Failed decoding GetAll(SNI) reply.")?;
    Ok(parse_and_resolve_dbus_sni_properties(item_id, &props))
}

fn fetch_remote_menu_layout(
    conn: &Connection,
    destination: &str,
    menu_path: &str,
    item_id: u32,
) -> Result<TrayMenuSnapshot> {
    let empty_props: Vec<String> = Vec::new();
    let reply = conn
        .call_method(
            Some(destination),
            menu_path,
            Some(MENU_INTERFACE),
            "GetLayout",
            &(0i32, -1i32, empty_props),
        )
        .with_context(|| format!("Failed GetLayout on {destination}{menu_path}."))?;
    let (revision, root_node): (u32, DbusMenuLayoutNode) = reply
        .body()
        .deserialize()
        .context("Failed decoding DBusMenu GetLayout reply.")?;
    Ok(parse_dbus_menu_layout(item_id, revision, &root_node))
}

fn resolve_name_owner(conn: &Connection, bus_name: &str) -> Result<String> {
    let reply = conn
        .call_method(
            Some("org.freedesktop.DBus"),
            "/org/freedesktop/DBus",
            Some("org.freedesktop.DBus"),
            "GetNameOwner",
            &(bus_name,),
        )
        .with_context(|| format!("Failed GetNameOwner({bus_name:?})."))?;
    reply
        .body()
        .deserialize()
        .context("Failed decoding GetNameOwner reply.")
}

fn refresh_remote_item(
    conn: &Connection,
    shared: &Arc<Mutex<RemoteTrayShared>>,
    wakeup: &EventFd,
    item_id: u32,
    always_fetch_menu: bool,
) {
    let target = {
        let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
        guard.registry.get(item_id).map(|e| {
            (
                e.call_destination().to_string(),
                e.object_path.clone(),
                e.menu_path.clone(),
            )
        })
    };
    let Some((destination, object_path, prev_menu_path)) = target else {
        return;
    };

    let (mut snapshot, menu_path) =
        match fetch_remote_sni_properties(conn, &destination, &object_path, item_id) {
            Ok(res) => res,
            Err(err) => {
                warn!(
                    item_id,
                    destination = %destination,
                    path = %object_path,
                    "Failed fetching remote SNI item properties: {err:#}",
                );
                return;
            },
        };

    let should_fetch_menu = menu_path
        .as_deref()
        .is_some_and(|p| always_fetch_menu || prev_menu_path.as_deref() != Some(p));
    let fetched_menu = if let Some(mp) = &menu_path
        && should_fetch_menu
    {
        match fetch_remote_menu_layout(conn, &destination, mp, item_id) {
            Ok(menu) => Some(menu),
            Err(err) => {
                warn!(
                    item_id,
                    destination = %destination,
                    menu_path = %mp,
                    "Failed fetching remote DBusMenu layout: {err:#}",
                );
                snapshot.has_menu = false;
                None
            },
        }
    } else {
        None
    };

    let mut emitted = false;
    {
        let mut guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
        if let Some(sanitized) = guard.registry.update_snapshot(item_id, menu_path, snapshot) {
            guard.push_event(RemoteTrayEvent::ItemUpsert(sanitized));
            emitted = true;
        }
        if let Some(menu) = fetched_menu
            && let Some(sanitized_menu) = guard.registry.update_menu(item_id, menu)
        {
            guard.push_event(RemoteTrayEvent::MenuUpdate(sanitized_menu));
            emitted = true;
        }
    }
    if emitted {
        signal_eventfd(wakeup);
    }
}

fn refresh_remote_menu(
    conn: &Connection,
    shared: &Arc<Mutex<RemoteTrayShared>>,
    wakeup: &EventFd,
    item_id: u32,
) {
    let target = {
        let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
        guard.registry.get(item_id).and_then(|e| {
            e.menu_path
                .as_ref()
                .map(|mp| (e.call_destination().to_string(), mp.clone()))
        })
    };
    let Some((destination, menu_path)) = target else {
        return;
    };

    let menu = match fetch_remote_menu_layout(conn, &destination, &menu_path, item_id) {
        Ok(menu) => menu,
        Err(err) => {
            warn!(
                item_id,
                destination = %destination,
                menu_path = %menu_path,
                "Failed refreshing remote DBusMenu layout: {err:#}",
            );
            return;
        },
    };

    let mut emitted = false;
    {
        let mut guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
        if let Some(sanitized_menu) = guard.registry.update_menu(item_id, menu) {
            // If initial menu fetch failed earlier (`has_menu == false`),
            // promote the snapshot so local clients export the menu.
            if let Some(entry) = guard.registry.get(item_id)
                && let Some(snap) = &entry.snapshot
                && !snap.has_menu
            {
                let mut updated_snap = snap.clone();
                updated_snap.has_menu = true;
                let mp = entry.menu_path.clone();
                if let Some(s) = guard.registry.update_snapshot(item_id, mp, updated_snap) {
                    guard.push_event(RemoteTrayEvent::ItemUpsert(s));
                }
            }
            guard.push_event(RemoteTrayEvent::MenuUpdate(sanitized_menu));
            emitted = true;
        }
    }
    if emitted {
        signal_eventfd(wakeup);
    }
}

fn run_remote_tray_worker(
    conn: Connection,
    shared: Arc<Mutex<RemoteTrayShared>>,
    wakeup: Arc<EventFd>,
    worker_cmds: Arc<CommandQueue<RemoteTrayWorkerCmd>>,
    stop_flag: Arc<AtomicBool>,
) {
    while !stop_flag.load(Ordering::Acquire) {
        let Some(cmd) = worker_cmds.pop() else {
            break;
        };
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        match cmd {
            RemoteTrayWorkerCmd::RegisterItem {
                item_id,
                bus_name,
                evicted,
            } => {
                if let Some(ev) = evicted {
                    emit_watcher_item_unregistered(&conn, &ev.watcher_service());
                    {
                        let mut guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                        guard.push_event(RemoteTrayEvent::ItemRemoved {
                            item_id: ev.item_id,
                        });
                    }
                    signal_eventfd(&wakeup);
                }

                if !bus_name.starts_with(':') {
                    match resolve_name_owner(&conn, &bus_name) {
                        Ok(owner) => {
                            let mut guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                            guard.registry.set_owner(item_id, owner);
                        },
                        Err(err) => {
                            debug!(
                                item_id,
                                bus_name, "Remote SNI owner vanished before fetch: {err:#}",
                            );
                            let removed = {
                                let mut guard =
                                    shared.lock().expect("RemoteTrayShared mutex poisoned");
                                guard.registry.remove(item_id)
                            };
                            if let Some(entry) = removed {
                                emit_watcher_item_unregistered(&conn, &entry.watcher_service());
                            }
                            continue;
                        },
                    }
                }

                let watcher_service = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard
                        .registry
                        .get(item_id)
                        .map(RemoteTrayEntry::watcher_service)
                };
                if let Some(service) = watcher_service {
                    emit_watcher_item_registered(&conn, &service);
                    refresh_remote_item(&conn, &shared, &wakeup, item_id, true);
                }
            },
            RemoteTrayWorkerCmd::RefreshItem { item_id } => {
                refresh_remote_item(&conn, &shared, &wakeup, item_id, false);
            },
            RemoteTrayWorkerCmd::RefreshMenu { item_id } => {
                refresh_remote_menu(&conn, &shared, &wakeup, item_id);
            },
            RemoteTrayWorkerCmd::NameVanished { name } => {
                let (removed, host_unregistered) = {
                    let mut guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    let was_host = guard.is_host_registered();
                    guard.registered_hosts.remove(&name);
                    let host_unreg = was_host && !guard.is_host_registered();
                    let removed = guard.registry.remove_by_name_vanished(&name);
                    for entry in &removed {
                        guard.push_event(RemoteTrayEvent::ItemRemoved {
                            item_id: entry.item_id,
                        });
                    }
                    (removed, host_unreg)
                };
                if !removed.is_empty() {
                    for entry in &removed {
                        emit_watcher_item_unregistered(&conn, &entry.watcher_service());
                    }
                    signal_eventfd(&wakeup);
                }
                if host_unregistered {
                    emit_watcher_host_unregistered(&conn);
                }
            },
            RemoteTrayWorkerCmd::NameOwnerTransferred { name, new_owner } => {
                let updated = {
                    let mut guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard.registry.update_name_owner(&name, &new_owner)
                };
                for item_id in updated {
                    refresh_remote_item(&conn, &shared, &wakeup, item_id, true);
                }
            },
            RemoteTrayWorkerCmd::EmitHostRegistered => {
                emit_watcher_host_registered(&conn);
            },
            RemoteTrayWorkerCmd::EmitHostUnregistered => {
                emit_watcher_host_unregistered(&conn);
            },
            RemoteTrayWorkerCmd::ProvideActivationToken { item_id, token } => {
                let target = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard
                        .registry
                        .get(item_id)
                        .map(|e| (e.call_destination().to_string(), e.object_path.clone()))
                };
                let Some((destination, object_path)) = target else {
                    continue;
                };
                if let Err(err) = conn.call_method(
                    Some(destination.as_str()),
                    object_path.as_str(),
                    Some(SNI_INTERFACE),
                    "ProvideXdgActivationToken",
                    &(token.as_str(),),
                ) {
                    debug!(
                        item_id,
                        "Remote SNI ProvideXdgActivationToken returned error: {err}.",
                    );
                }
            },
            RemoteTrayWorkerCmd::InvokeItemAction { item_id, action } => {
                let target = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard
                        .registry
                        .get(item_id)
                        .map(|e| (e.call_destination().to_string(), e.object_path.clone()))
                };
                let Some((destination, object_path)) = target else {
                    continue;
                };
                let call_res = match &action {
                    TrayActionKind::Activate { x, y } => conn.call_method(
                        Some(destination.as_str()),
                        object_path.as_str(),
                        Some(SNI_INTERFACE),
                        "Activate",
                        &(*x, *y),
                    ),
                    TrayActionKind::SecondaryActivate { x, y } => conn.call_method(
                        Some(destination.as_str()),
                        object_path.as_str(),
                        Some(SNI_INTERFACE),
                        "SecondaryActivate",
                        &(*x, *y),
                    ),
                    TrayActionKind::ContextMenu { x, y } => conn.call_method(
                        Some(destination.as_str()),
                        object_path.as_str(),
                        Some(SNI_INTERFACE),
                        "ContextMenu",
                        &(*x, *y),
                    ),
                    TrayActionKind::Scroll { delta, orientation } => conn.call_method(
                        Some(destination.as_str()),
                        object_path.as_str(),
                        Some(SNI_INTERFACE),
                        "Scroll",
                        &(*delta, orientation.as_str()),
                    ),
                };
                if let Err(err) = call_res {
                    warn!(
                        item_id,
                        ?action,
                        "Failed invoking remote SNI action: {err}.",
                    );
                }
            },
            RemoteTrayWorkerCmd::InvokeMenuEvent(event) => {
                let target = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard.registry.get(event.item_id).and_then(|e| {
                        e.menu_path
                            .as_ref()
                            .map(|mp| (e.call_destination().to_string(), mp.clone()))
                    })
                };
                let Some((destination, menu_path)) = target else {
                    continue;
                };
                if let Err(err) = conn.call_method(
                    Some(destination.as_str()),
                    menu_path.as_str(),
                    Some(MENU_INTERFACE),
                    "Event",
                    &(
                        event.menu_item_id,
                        event.event_id.as_str(),
                        Value::from(""),
                        event.timestamp,
                    ),
                ) {
                    warn!(
                        item_id = event.item_id,
                        menu_item_id = event.menu_item_id,
                        event_id = %event.event_id,
                        "Failed invoking remote DBusMenu Event: {err}.",
                    );
                }
            },
            RemoteTrayWorkerCmd::MenuAboutToShow { item_id, parent_id } => {
                let target = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard.registry.get(item_id).and_then(|e| {
                        e.menu_path
                            .as_ref()
                            .map(|mp| (e.call_destination().to_string(), mp.clone()))
                    })
                };
                let Some((destination, menu_path)) = target else {
                    continue;
                };
                if let Err(err) = conn.call_method(
                    Some(destination.as_str()),
                    menu_path.as_str(),
                    Some(MENU_INTERFACE),
                    "AboutToShow",
                    &(parent_id,),
                ) {
                    debug!(
                        item_id,
                        parent_id, "Remote DBusMenu AboutToShow returned error: {err}.",
                    );
                }
                refresh_remote_menu(&conn, &shared, &wakeup, item_id);
            },
        }
    }
}

fn run_remote_signal_monitor(
    iter: MessageIterator,
    shared: Arc<Mutex<RemoteTrayShared>>,
    worker_cmds: Arc<CommandQueue<RemoteTrayWorkerCmd>>,
    stop_flag: Arc<AtomicBool>,
) {
    for msg_res in iter {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        let msg = match msg_res {
            Ok(msg) => msg,
            Err(err) => {
                debug!("Remote tray D-Bus signal monitor ended: {err}.");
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
            ("org.freedesktop.DBus", "NameOwnerChanged") => {
                let Ok((name, old_owner, new_owner)) =
                    msg.body().deserialize::<(String, String, String)>()
                else {
                    continue;
                };
                if new_owner.is_empty() {
                    let relevant = {
                        let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                        guard.registered_hosts.contains(&name)
                            || guard.registry.matches_name_or_owner(&name)
                    };
                    if relevant {
                        let _ = worker_cmds.push(RemoteTrayWorkerCmd::NameVanished { name });
                    }
                } else if !old_owner.is_empty() && old_owner != new_owner {
                    let relevant = {
                        let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                        guard.registry.matches_name_or_owner(&name)
                    };
                    if relevant {
                        let _ = worker_cmds
                            .push(RemoteTrayWorkerCmd::NameOwnerTransferred { name, new_owner });
                    }
                }
            },
            (
                SNI_INTERFACE,
                "NewTitle" | "NewIcon" | "NewAttentionIcon" | "NewOverlayIcon" | "NewToolTip"
                | "NewStatus" | "NewIconThemePath",
            ) => {
                let Some(sender) = header.sender() else {
                    continue;
                };
                let Some(path) = header.path() else {
                    continue;
                };
                let item_ids = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard
                        .registry
                        .find_by_item_signal(sender.as_str(), path.as_str())
                };
                for item_id in item_ids {
                    let _ = worker_cmds.push(RemoteTrayWorkerCmd::RefreshItem { item_id });
                }
            },
            ("org.freedesktop.DBus.Properties", "PropertiesChanged") => {
                let Some(sender) = header.sender() else {
                    continue;
                };
                let Some(path) = header.path() else {
                    continue;
                };
                let Ok((interface_name, _changed, _invalidated)) =
                    msg.body()
                        .deserialize::<(String, HashMap<String, OwnedValue>, Vec<String>)>()
                else {
                    continue;
                };
                if interface_name != SNI_INTERFACE {
                    continue;
                }
                let item_ids = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard
                        .registry
                        .find_by_item_signal(sender.as_str(), path.as_str())
                };
                for item_id in item_ids {
                    let _ = worker_cmds.push(RemoteTrayWorkerCmd::RefreshItem { item_id });
                }
            },
            (MENU_INTERFACE, "LayoutUpdated" | "ItemsPropertiesUpdated") => {
                let Some(sender) = header.sender() else {
                    continue;
                };
                let Some(path) = header.path() else {
                    continue;
                };
                let item_ids = {
                    let guard = shared.lock().expect("RemoteTrayShared mutex poisoned");
                    guard
                        .registry
                        .find_by_menu_signal(sender.as_str(), path.as_str())
                };
                for item_id in item_ids {
                    let _ = worker_cmds.push(RemoteTrayWorkerCmd::RefreshMenu { item_id });
                }
            },
            _ => {},
        }
    }
}

/// Live `zbus` implementation of [`RemoteTrayBus`] claiming
/// `org.kde.StatusNotifierWatcher` on the remote session D-Bus and observing
/// remote SNI items and DBusMenus.
pub struct ZbusRemoteTray {
    watcher_conn: Option<Connection>,
    monitor_conn: Option<Connection>,
    shared: Arc<Mutex<RemoteTrayShared>>,
    wakeup: Arc<EventFd>,
    worker_cmds: Arc<CommandQueue<RemoteTrayWorkerCmd>>,
    stop_flag: Arc<AtomicBool>,
    worker_thread: Option<JoinHandle<()>>,
    monitor_thread: Option<JoinHandle<()>>,
}

impl ZbusRemoteTray {
    /// Attempts to claim `org.kde.StatusNotifierWatcher` at
    /// `/StatusNotifierWatcher` on the remote session D-Bus (or `bus_address`).
    ///
    /// If another `StatusNotifierWatcher` already owns the name (or D-Bus setup
    /// fails), logs a warning and returns `None` so `shellfwdd` continues
    /// serving notifications with `CAP_TRAY` disabled.
    pub fn try_connect(bus_address: Option<&str>) -> Option<Self> {
        let wakeup = match create_wakeup_eventfd() {
            Ok(fd) => Arc::new(fd),
            Err(err) => {
                warn!("Failed to create tray wakeup eventfd ({err:#}); disabling tray proxying.");
                return None;
            },
        };
        let shared = Arc::new(Mutex::new(RemoteTrayShared::new()));
        let worker_cmds = Arc::new(CommandQueue::new(MAX_WORKER_COMMANDS));
        let stop_flag = Arc::new(AtomicBool::new(false));

        // Connect a dedicated signal monitor connection and install match rules
        // BEFORE claiming `org.kde.StatusNotifierWatcher` so no early signals
        // or `NameOwnerChanged` events are missed.
        let monitor_conn = match build_dbus_connection("shellfwdd", bus_address) {
            Ok(c) => c,
            Err(err) => {
                warn!("Failed connecting tray signal monitor ({err:#}); disabling tray proxying.");
                return None;
            },
        };
        for rule in [
            "type='signal',sender='org.freedesktop.DBus',interface='org.freedesktop.DBus',member='NameOwnerChanged'",
            "type='signal',interface='org.kde.StatusNotifierItem'",
            "type='signal',interface='com.canonical.dbusmenu'",
            "type='signal',interface='org.freedesktop.DBus.Properties',member='PropertiesChanged'",
        ] {
            if let Err(err) = monitor_conn.call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "AddMatch",
                &(rule,),
            ) {
                warn!(
                    "Failed installing remote tray D-Bus match rule {rule:?} ({err}); disabling tray proxying."
                );
                let _ = monitor_conn.close();
                return None;
            }
        }
        let monitor_iter = MessageIterator::from(monitor_conn.clone());

        let iface = StatusNotifierWatcherIface {
            shared: Arc::clone(&shared),
            worker_cmds: Arc::clone(&worker_cmds),
        };
        let builder = match session_bus_builder("shellfwdd", bus_address) {
            Ok(b) => b,
            Err(err) => {
                warn!(
                    "Failed preparing remote tray D-Bus connection ({err:#}); disabling tray proxying."
                );
                let _ = monitor_conn.close();
                return None;
            },
        };
        let watcher_conn = match builder
            .serve_at(WATCHER_OBJECT_PATH, iface)
            .and_then(zbus::blocking::connection::Builder::build)
        {
            Ok(c) => c,
            Err(err) => {
                warn!("Failed exporting StatusNotifierWatcher ({err}); disabling tray proxying.");
                let _ = monitor_conn.close();
                return None;
            },
        };

        match watcher_conn
            .request_name_with_flags(WATCHER_BUS_NAME, fdo::RequestNameFlags::DoNotQueue.into())
        {
            Ok(fdo::RequestNameReply::PrimaryOwner | fdo::RequestNameReply::AlreadyOwner) => {
                info!("Claimed {WATCHER_BUS_NAME} on remote session D-Bus.");
            },
            Ok(reply) => {
                warn!(
                    ?reply,
                    "Another service already owns {WATCHER_BUS_NAME}; disabling tray proxying and continuing with notifications.",
                );
                let _ = watcher_conn.close();
                let _ = monitor_conn.close();
                return None;
            },
            Err(err) => {
                warn!(
                    "Failed claiming {WATCHER_BUS_NAME} ({err}); disabling tray proxying and continuing with notifications.",
                );
                let _ = watcher_conn.close();
                let _ = monitor_conn.close();
                return None;
            },
        }

        let worker_thread = {
            let conn = watcher_conn.clone();
            let shared = Arc::clone(&shared);
            let wakeup = Arc::clone(&wakeup);
            let worker_cmds = Arc::clone(&worker_cmds);
            let stop_flag = Arc::clone(&stop_flag);
            match thread::Builder::new()
                .name("shellfwdd-tray-worker".to_string())
                .spawn(move || {
                    run_remote_tray_worker(conn, shared, wakeup, worker_cmds, stop_flag);
                }) {
                Ok(handle) => handle,
                Err(err) => {
                    warn!("Failed spawning remote tray worker thread ({err}); disabling tray.");
                    let _ = watcher_conn.close();
                    let _ = monitor_conn.close();
                    return None;
                },
            }
        };

        let monitor_thread = {
            let monitor_shared = Arc::clone(&shared);
            let monitor_cmds = Arc::clone(&worker_cmds);
            let monitor_stop = Arc::clone(&stop_flag);
            match thread::Builder::new()
                .name("shellfwdd-tray-signals".to_string())
                .spawn(move || {
                    run_remote_signal_monitor(
                        monitor_iter,
                        monitor_shared,
                        monitor_cmds,
                        monitor_stop,
                    );
                }) {
                Ok(handle) => handle,
                Err(err) => {
                    warn!("Failed spawning remote tray monitor thread ({err}); disabling tray.");
                    stop_flag.store(true, Ordering::Release);
                    worker_cmds.close_immediately();
                    let _ = watcher_conn.close();
                    let _ = monitor_conn.close();
                    let _ = worker_thread.join();
                    return None;
                },
            }
        };

        Some(Self {
            watcher_conn: Some(watcher_conn),
            monitor_conn: Some(monitor_conn),
            shared,
            wakeup,
            worker_cmds,
            stop_flag,
            worker_thread: Some(worker_thread),
            monitor_thread: Some(monitor_thread),
        })
    }
}

impl RemoteTrayBus for ZbusRemoteTray {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        Some(self.wakeup.as_fd())
    }

    fn drain_events(&mut self) -> Vec<RemoteTrayEvent> {
        drain_eventfd(&self.wakeup);
        let mut guard = self.shared.lock().expect("RemoteTrayShared mutex poisoned");
        guard.pending.drain(..).collect()
    }

    fn set_tray_client_connected(&mut self, connected: bool) -> Vec<Frame> {
        let (replay, host_transition) = {
            let mut guard = self.shared.lock().expect("RemoteTrayShared mutex poisoned");
            let was_host = guard.is_host_registered();
            guard.client_connected = connected;
            let now_host = guard.is_host_registered();
            let transition = match (was_host, now_host) {
                (false, true) => Some(true),
                (true, false) => Some(false),
                _ => None,
            };
            let replay = if connected {
                // Drain pending queue atomically with the registry snapshot so
                // reconnecting clients never see duplicate or missed updates.
                guard.pending.clear();
                drain_eventfd(&self.wakeup);
                guard.registry.replay_frames()
            } else {
                Vec::new()
            };
            (replay, transition)
        };
        match host_transition {
            Some(true) => {
                let _ = self
                    .worker_cmds
                    .push_priority_dedup(RemoteTrayWorkerCmd::EmitHostRegistered, |cmd| {
                        matches!(cmd, RemoteTrayWorkerCmd::EmitHostRegistered)
                    });
            },
            Some(false) => {
                let _ = self
                    .worker_cmds
                    .push_priority_dedup(RemoteTrayWorkerCmd::EmitHostUnregistered, |cmd| {
                        matches!(cmd, RemoteTrayWorkerCmd::EmitHostUnregistered)
                    });
            },
            None => {},
        }
        replay
    }

    fn provide_activation_token(&mut self, item_id: u32, token: String) -> Result<()> {
        if !self
            .worker_cmds
            .push(RemoteTrayWorkerCmd::ProvideActivationToken { item_id, token })
        {
            warn!(
                item_id,
                "Remote tray worker queue full; dropping TrayProvideActivationToken.",
            );
        }
        Ok(())
    }

    fn invoke_item_action(&mut self, item_id: u32, action: TrayActionKind) -> Result<()> {
        if !self
            .worker_cmds
            .push(RemoteTrayWorkerCmd::InvokeItemAction { item_id, action })
        {
            warn!(
                item_id,
                "Remote tray worker queue full; dropping TrayItemAction.",
            );
        }
        Ok(())
    }

    fn invoke_menu_event(&mut self, event: TrayMenuEvent) -> Result<()> {
        if !self
            .worker_cmds
            .push(RemoteTrayWorkerCmd::InvokeMenuEvent(event))
        {
            warn!("Remote tray worker queue full; dropping TrayMenuEvent.");
        }
        Ok(())
    }

    fn request_menu_refresh(&mut self, item_id: u32, parent_id: i32) -> Result<()> {
        if !self
            .worker_cmds
            .push(RemoteTrayWorkerCmd::MenuAboutToShow { item_id, parent_id })
        {
            warn!(
                item_id,
                "Remote tray worker queue full; dropping TrayMenuRefreshRequest.",
            );
        }
        Ok(())
    }
}

impl Drop for ZbusRemoteTray {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self.worker_cmds.close_immediately();
        if let Some(conn) = self.monitor_conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed closing remote tray monitor connection cleanly: {err}.");
        }
        if let Some(conn) = self.watcher_conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed closing remote tray watcher connection cleanly: {err}.");
        }
        if let Some(handle) = self.worker_thread.take()
            && handle.join().is_err()
        {
            debug!("Remote tray worker thread panicked on exit.");
        }
        if let Some(handle) = self.monitor_thread.take()
            && handle.join().is_err()
        {
            debug!("Remote tray monitor thread panicked on exit.");
        }
    }
}

// ---------------------------------------------------------------------------
// Local D-Bus SNI + DBusMenu Proxy (`shellfwd`)
// ---------------------------------------------------------------------------

struct LocalProxiedItemState {
    snapshot: TrayItemSnapshot,
    menu: TrayMenuSnapshot,
    menu_update_seq: u64,
    menu_content_seq: u64,
    closed: bool,
}

fn wait_for_menu_update(
    state: &Arc<Mutex<LocalProxiedItemState>>,
    cv: &Arc<Condvar>,
    stop_flag: &AtomicBool,
    start_update_seq: u64,
    start_content_seq: u64,
    expected_updates: u64,
    timeout: Duration,
) -> bool {
    let deadline = BootTime::now() + timeout;
    let mut guard = state.lock().expect("LocalProxiedItemState mutex poisoned");
    loop {
        if guard.menu_update_seq.saturating_sub(start_update_seq) >= expected_updates {
            return guard.menu_content_seq != start_content_seq;
        }
        if guard.closed || stop_flag.load(Ordering::Acquire) {
            return guard.menu_content_seq != start_content_seq;
        }
        let Some(remaining) = deadline.checked_duration_since(BootTime::now()) else {
            return guard.menu_content_seq != start_content_seq;
        };
        if remaining.is_zero() {
            return guard.menu_content_seq != start_content_seq;
        }
        let (next_guard, wait_res) = cv
            .wait_timeout(guard, remaining)
            .expect("LocalProxiedItemState mutex poisoned");
        guard = next_guard;
        if wait_res.timed_out() {
            return guard.menu_content_seq != start_content_seq;
        }
    }
}

fn push_local_tray_event(
    queue: &Arc<Mutex<VecDeque<LocalTrayEvent>>>,
    wakeup: &Arc<EventFd>,
    event: LocalTrayEvent,
) {
    {
        let mut guard = queue.lock().expect("LocalTrayEvent queue mutex poisoned");
        if guard.len() >= MAX_PENDING_TRAY_EVENTS {
            warn!(
                limit = MAX_PENDING_TRAY_EVENTS,
                "Local tray event queue full; dropping oldest event.",
            );
            guard.pop_front();
        }
        guard.push_back(event);
    }
    signal_eventfd(wakeup);
}

struct ProxiedSniIface {
    item_id: u32,
    state: Arc<Mutex<LocalProxiedItemState>>,
    events: Arc<Mutex<VecDeque<LocalTrayEvent>>>,
    wakeup: Arc<EventFd>,
}

#[interface(name = "org.kde.StatusNotifierItem")]
impl ProxiedSniIface {
    #[zbus(property)]
    fn category(&self) -> String {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .category
            .clone()
    }

    #[zbus(property)]
    fn id(&self) -> String {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .id
            .clone()
    }

    #[zbus(property)]
    fn title(&self) -> String {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .title
            .clone()
    }

    #[zbus(property)]
    fn status(&self) -> String {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .status
            .clone()
    }

    #[zbus(property)]
    fn window_id(&self) -> i32 {
        0
    }

    #[zbus(property)]
    fn icon_name(&self) -> String {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .icon_name
            .clone()
    }

    #[zbus(property)]
    fn icon_pixmap(&self) -> Vec<DbusIconPixmap> {
        let guard = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        pixmaps_to_dbus(&guard.snapshot.icon_pixmap)
    }

    #[zbus(property)]
    fn overlay_icon_name(&self) -> String {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .overlay_icon_name
            .clone()
    }

    #[zbus(property)]
    fn overlay_icon_pixmap(&self) -> Vec<DbusIconPixmap> {
        let guard = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        pixmaps_to_dbus(&guard.snapshot.overlay_icon_pixmap)
    }

    #[zbus(property)]
    fn attention_icon_name(&self) -> String {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .attention_icon_name
            .clone()
    }

    #[zbus(property)]
    fn attention_icon_pixmap(&self) -> Vec<DbusIconPixmap> {
        let guard = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        pixmaps_to_dbus(&guard.snapshot.attention_icon_pixmap)
    }

    #[zbus(property)]
    fn attention_movie_name(&self) -> &'static str {
        ""
    }

    #[zbus(property, name = "ToolTip")]
    fn tool_tip(&self) -> DbusToolTip {
        let guard = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        match &guard.snapshot.tool_tip {
            Some(tt) => (
                tt.icon_name.clone(),
                pixmaps_to_dbus(&tt.icon_pixmap),
                tt.title.clone(),
                tt.description.clone(),
            ),
            None => (String::new(), Vec::new(), String::new(), String::new()),
        }
    }

    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        self.state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .item_is_menu
    }

    #[zbus(property)]
    fn menu(&self) -> OwnedObjectPath {
        let has_menu = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned")
            .snapshot
            .has_menu;
        if has_menu {
            let path = proxied_menu_object_path(self.item_id);
            OwnedObjectPath::try_from(path).expect("proxied menu path is valid D-Bus ObjectPath")
        } else {
            OwnedObjectPath::from(ObjectPath::from_static_str_unchecked("/"))
        }
    }

    fn provide_xdg_activation_token(&self, token: &str) {
        if !is_safe_activation_token(token) {
            debug!(
                item_id = self.item_id,
                len = token.len(),
                "Ignoring invalid XDG activation token on proxied SNI item.",
            );
            return;
        }
        push_local_tray_event(
            &self.events,
            &self.wakeup,
            LocalTrayEvent::ProvideActivationToken {
                item_id: self.item_id,
                token: token.to_string(),
            },
        );
    }

    fn context_menu(&self, x: i32, y: i32) {
        push_local_tray_event(
            &self.events,
            &self.wakeup,
            LocalTrayEvent::ItemAction {
                item_id: self.item_id,
                action: TrayActionKind::ContextMenu { x, y },
            },
        );
    }

    fn activate(&self, x: i32, y: i32) {
        push_local_tray_event(
            &self.events,
            &self.wakeup,
            LocalTrayEvent::ItemAction {
                item_id: self.item_id,
                action: TrayActionKind::Activate { x, y },
            },
        );
    }

    fn secondary_activate(&self, x: i32, y: i32) {
        push_local_tray_event(
            &self.events,
            &self.wakeup,
            LocalTrayEvent::ItemAction {
                item_id: self.item_id,
                action: TrayActionKind::SecondaryActivate { x, y },
            },
        );
    }

    fn scroll(&self, delta: i32, orientation: &str) {
        push_local_tray_event(
            &self.events,
            &self.wakeup,
            LocalTrayEvent::ItemAction {
                item_id: self.item_id,
                action: TrayActionKind::Scroll {
                    delta,
                    orientation: sanitize_scroll_orientation(orientation),
                },
            },
        );
    }

    #[zbus(signal)]
    async fn new_title(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_attention_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_overlay_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal, name = "NewToolTip")]
    async fn new_tool_tip(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_status(emitter: &SignalEmitter<'_>, status: &str) -> zbus::Result<()>;
}

struct ProxiedMenuIface {
    item_id: u32,
    state: Arc<Mutex<LocalProxiedItemState>>,
    menu_update_cv: Arc<Condvar>,
    stop_flag: Arc<AtomicBool>,
    events: Arc<Mutex<VecDeque<LocalTrayEvent>>>,
    wakeup: Arc<EventFd>,
}

#[interface(name = "com.canonical.dbusmenu")]
impl ProxiedMenuIface {
    #[zbus(property)]
    fn version(&self) -> u32 {
        3
    }

    #[zbus(property)]
    fn text_direction(&self) -> &'static str {
        "ltr"
    }

    #[zbus(property)]
    fn status(&self) -> &'static str {
        "normal"
    }

    #[zbus(property)]
    fn icon_theme_path(&self) -> Vec<String> {
        Vec::new()
    }

    fn get_layout(
        &self,
        parent_id: i32,
        recursion_depth: i32,
        property_names: Vec<String>,
    ) -> fdo::Result<(u32, DbusMenuLayoutNode)> {
        let guard = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        let subtree = guard
            .menu
            .root
            .find_subtree(parent_id, recursion_depth)
            .ok_or_else(|| {
                fdo::Error::InvalidArgs(format!("Unknown DBusMenu parent id {parent_id}."))
            })?;
        let layout = tray_menu_item_to_dbus_tuple(&subtree, &property_names);
        Ok((guard.menu.revision, layout))
    }

    fn get_group_properties(
        &self,
        ids: Vec<i32>,
        property_names: Vec<String>,
    ) -> Vec<(i32, HashMap<String, OwnedValue>)> {
        let guard = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        if ids.is_empty() {
            let mut nodes = Vec::new();
            guard.menu.root.collect_nodes(&mut nodes);
            return nodes
                .into_iter()
                .map(|node| (node.id, tray_menu_item_properties(node, &property_names)))
                .collect();
        }
        ids.into_iter()
            .filter_map(|id| {
                guard
                    .menu
                    .root
                    .find_node(id)
                    .map(|node| (id, tray_menu_item_properties(node, &property_names)))
            })
            .collect()
    }

    fn get_property(&self, id: i32, name: &str) -> fdo::Result<OwnedValue> {
        let guard = self
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        let node =
            guard.menu.root.find_node(id).ok_or_else(|| {
                fdo::Error::InvalidArgs(format!("Unknown DBusMenu item id {id}."))
            })?;
        let filter = [name.to_string()];
        let mut props = tray_menu_item_properties(node, &filter);
        props.remove(name).ok_or_else(|| {
            fdo::Error::InvalidArgs(format!("Property {name:?} not set on item {id}."))
        })
    }

    fn event(&self, id: i32, event_id: &str, data: Value<'_>, timestamp: u32) {
        let _ = data;
        let Some(clean_event) = sanitize_menu_event_id(event_id) else {
            return;
        };
        push_local_tray_event(
            &self.events,
            &self.wakeup,
            LocalTrayEvent::MenuEvent(TrayMenuEvent {
                item_id: self.item_id,
                menu_item_id: id,
                event_id: clean_event,
                timestamp,
            }),
        );
    }

    fn event_group(&self, events: Vec<(i32, String, OwnedValue, u32)>) -> Vec<i32> {
        let mut missing = Vec::new();
        for (id, event_id, _, timestamp) in events {
            let exists = self
                .state
                .lock()
                .expect("LocalProxiedItemState mutex poisoned")
                .menu
                .root
                .find_node(id)
                .is_some();
            if !exists {
                missing.push(id);
                continue;
            }
            if let Some(clean_event) = sanitize_menu_event_id(&event_id) {
                push_local_tray_event(
                    &self.events,
                    &self.wakeup,
                    LocalTrayEvent::MenuEvent(TrayMenuEvent {
                        item_id: self.item_id,
                        menu_item_id: id,
                        event_id: clean_event,
                        timestamp,
                    }),
                );
            }
        }
        missing
    }

    fn about_to_show(&self, id: i32) -> bool {
        let (start_update_seq, start_content_seq) = {
            let guard = self
                .state
                .lock()
                .expect("LocalProxiedItemState mutex poisoned");
            (guard.menu_update_seq, guard.menu_content_seq)
        };
        push_local_tray_event(
            &self.events,
            &self.wakeup,
            LocalTrayEvent::MenuRefreshRequest {
                item_id: self.item_id,
                parent_id: id,
            },
        );
        wait_for_menu_update(
            &self.state,
            &self.menu_update_cv,
            &self.stop_flag,
            start_update_seq,
            start_content_seq,
            1,
            ABOUT_TO_SHOW_WAIT_TIMEOUT,
        )
    }

    fn about_to_show_group(&self, ids: Vec<i32>) -> (Vec<i32>, Vec<i32>) {
        let mut missing = Vec::new();
        let mut requested = Vec::new();
        let (start_update_seq, start_content_seq) = {
            let guard = self
                .state
                .lock()
                .expect("LocalProxiedItemState mutex poisoned");
            for id in ids {
                if guard.menu.root.find_node(id).is_none() {
                    missing.push(id);
                } else if !requested.contains(&id) {
                    requested.push(id);
                }
            }
            (guard.menu_update_seq, guard.menu_content_seq)
        };
        if requested.is_empty() {
            return (Vec::new(), missing);
        }
        for &id in &requested {
            push_local_tray_event(
                &self.events,
                &self.wakeup,
                LocalTrayEvent::MenuRefreshRequest {
                    item_id: self.item_id,
                    parent_id: id,
                },
            );
        }
        let updated = wait_for_menu_update(
            &self.state,
            &self.menu_update_cv,
            &self.stop_flag,
            start_update_seq,
            start_content_seq,
            requested.len() as u64,
            ABOUT_TO_SHOW_WAIT_TIMEOUT,
        );
        if updated {
            (requested, missing)
        } else {
            (Vec::new(), missing)
        }
    }

    #[zbus(signal)]
    async fn items_properties_updated(
        emitter: &SignalEmitter<'_>,
        updated_props: Vec<(i32, HashMap<String, OwnedValue>)>,
        removed_props: Vec<(i32, Vec<String>)>,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn layout_updated(
        emitter: &SignalEmitter<'_>,
        revision: u32,
        parent: i32,
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn item_activation_requested(
        emitter: &SignalEmitter<'_>,
        id: i32,
        timestamp: u32,
    ) -> zbus::Result<()>;
}

struct LocalProxiedItem {
    conn: Connection,
    state: Arc<Mutex<LocalProxiedItemState>>,
    menu_update_cv: Arc<Condvar>,
    menu_exported: bool,
}

enum LocalTrayWorkerCmd {
    UpsertItem {
        snapshot: TrayItemSnapshot,
        prefix: Option<String>,
    },
    RemoveItem {
        item_id: u32,
    },
    UpdateMenu {
        menu: TrayMenuSnapshot,
    },
    ReregisterAll,
    ClearAll {
        ack: Arc<(Mutex<bool>, Condvar)>,
    },
}

fn register_item_with_local_watcher(conn: &Connection, item_path: &str) {
    match conn.call_method(
        Some(WATCHER_BUS_NAME),
        WATCHER_OBJECT_PATH,
        Some(WATCHER_INTERFACE),
        "RegisterStatusNotifierItem",
        &(item_path,),
    ) {
        Ok(_) => {
            debug!(
                path = item_path,
                "Registered proxied tray item with local {WATCHER_BUS_NAME}.",
            );
        },
        Err(err) => {
            debug!(
                path = item_path,
                "Local {WATCHER_BUS_NAME} unavailable (will re-register when it appears): {err}.",
            );
        },
    }
}

fn teardown_local_item(item_id: u32, item: LocalProxiedItem) {
    {
        let mut guard = item
            .state
            .lock()
            .expect("LocalProxiedItemState mutex poisoned");
        guard.closed = true;
    }
    item.menu_update_cv.notify_all();
    let item_path = proxied_item_object_path(item_id);
    if let Err(err) = item
        .conn
        .object_server()
        .remove::<ProxiedSniIface, _>(item_path.as_str())
    {
        debug!(item_id, "Failed removing proxied SNI object: {err}.");
    }
    if item.menu_exported {
        let menu_path = proxied_menu_object_path(item_id);
        if let Err(err) = item
            .conn
            .object_server()
            .remove::<ProxiedMenuIface, _>(menu_path.as_str())
        {
            debug!(item_id, "Failed removing proxied DBusMenu object: {err}.");
        }
    }
    if let Err(err) = item.conn.close() {
        debug!(
            item_id,
            "Failed closing proxied tray item connection: {err}."
        );
    }
}

fn clear_all_local_items(items: &mut HashMap<u32, LocalProxiedItem>) {
    for (item_id, item) in items.drain() {
        teardown_local_item(item_id, item);
    }
}

fn emit_local_sni_diff_signals(
    conn: &Connection,
    item_path: &str,
    old: &TrayItemSnapshot,
    new: &TrayItemSnapshot,
) {
    let Ok(emitter) = SignalEmitter::new(conn.inner(), item_path) else {
        return;
    };
    if old.title != new.title
        && let Err(err) = zbus::block_on(ProxiedSniIface::new_title(&emitter))
    {
        debug!(path = item_path, "Failed emitting SNI NewTitle: {err}.");
    }
    if (old.icon_name != new.icon_name || old.icon_pixmap != new.icon_pixmap)
        && let Err(err) = zbus::block_on(ProxiedSniIface::new_icon(&emitter))
    {
        debug!(path = item_path, "Failed emitting SNI NewIcon: {err}.");
    }
    if (old.attention_icon_name != new.attention_icon_name
        || old.attention_icon_pixmap != new.attention_icon_pixmap)
        && let Err(err) = zbus::block_on(ProxiedSniIface::new_attention_icon(&emitter))
    {
        debug!(
            path = item_path,
            "Failed emitting SNI NewAttentionIcon: {err}."
        );
    }
    if (old.overlay_icon_name != new.overlay_icon_name
        || old.overlay_icon_pixmap != new.overlay_icon_pixmap)
        && let Err(err) = zbus::block_on(ProxiedSniIface::new_overlay_icon(&emitter))
    {
        debug!(
            path = item_path,
            "Failed emitting SNI NewOverlayIcon: {err}."
        );
    }
    if old.tool_tip != new.tool_tip
        && let Err(err) = zbus::block_on(ProxiedSniIface::new_tool_tip(&emitter))
    {
        debug!(path = item_path, "Failed emitting SNI NewToolTip: {err}.");
    }
    if old.status != new.status
        && let Err(err) = zbus::block_on(ProxiedSniIface::new_status(&emitter, &new.status))
    {
        debug!(path = item_path, "Failed emitting SNI NewStatus: {err}.");
    }
}

fn export_local_menu_iface(
    item_id: u32,
    item: &mut LocalProxiedItem,
    stop_flag: &Arc<AtomicBool>,
    events: &Arc<Mutex<VecDeque<LocalTrayEvent>>>,
    wakeup: &Arc<EventFd>,
) {
    if item.menu_exported {
        return;
    }
    let menu_path = proxied_menu_object_path(item_id);
    let menu_iface = ProxiedMenuIface {
        item_id,
        state: Arc::clone(&item.state),
        menu_update_cv: Arc::clone(&item.menu_update_cv),
        stop_flag: Arc::clone(stop_flag),
        events: Arc::clone(events),
        wakeup: Arc::clone(wakeup),
    };
    match item.conn.object_server().at(menu_path.as_str(), menu_iface) {
        Ok(_) => item.menu_exported = true,
        Err(err) => warn!(
            item_id,
            path = %menu_path,
            "Failed exporting proxied com.canonical.dbusmenu: {err}.",
        ),
    }
}

fn run_local_tray_worker(
    bus_address: Option<String>,
    events: Arc<Mutex<VecDeque<LocalTrayEvent>>>,
    wakeup: Arc<EventFd>,
    worker_cmds: Arc<CommandQueue<LocalTrayWorkerCmd>>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut items: HashMap<u32, LocalProxiedItem> = HashMap::new();

    while !stop_flag.load(Ordering::Acquire) {
        let Some(cmd) = worker_cmds.pop() else {
            break;
        };
        if stop_flag.load(Ordering::Acquire) {
            if let LocalTrayWorkerCmd::ClearAll { ack } = cmd {
                clear_all_local_items(&mut items);
                let mut done = ack.0.lock().expect("ClearAll ack mutex poisoned");
                *done = true;
                ack.1.notify_all();
            }
            break;
        }
        match cmd {
            LocalTrayWorkerCmd::UpsertItem { snapshot, prefix } => {
                let item_id = snapshot.item_id;
                let display = apply_prefix_to_tray_snapshot(prefix.as_deref(), &snapshot);
                let item_path = proxied_item_object_path(item_id);

                if let Some(existing) = items.get_mut(&item_id) {
                    let old_snapshot = {
                        let mut guard = existing
                            .state
                            .lock()
                            .expect("LocalProxiedItemState mutex poisoned");
                        std::mem::replace(&mut guard.snapshot, display.clone())
                    };
                    if display.has_menu && !existing.menu_exported {
                        export_local_menu_iface(item_id, existing, &stop_flag, &events, &wakeup);
                    } else if !display.has_menu && existing.menu_exported {
                        {
                            let mut guard = existing
                                .state
                                .lock()
                                .expect("LocalProxiedItemState mutex poisoned");
                            guard.menu_update_seq = guard.menu_update_seq.wrapping_add(1);
                        }
                        existing.menu_update_cv.notify_all();
                        let menu_path = proxied_menu_object_path(item_id);
                        if let Err(err) = existing
                            .conn
                            .object_server()
                            .remove::<ProxiedMenuIface, _>(menu_path.as_str())
                        {
                            debug!(item_id, "Failed unexporting proxied menu: {err}.");
                        }
                        existing.menu_exported = false;
                    }
                    emit_local_sni_diff_signals(
                        &existing.conn,
                        &item_path,
                        &old_snapshot,
                        &display,
                    );
                    continue;
                }

                if items.len() >= MAX_TRAY_ITEMS {
                    warn!(
                        item_id,
                        limit = MAX_TRAY_ITEMS,
                        "Local proxied tray item cap reached; dropping new TrayItemUpsert.",
                    );
                    continue;
                }

                let has_menu = display.has_menu;
                let state = Arc::new(Mutex::new(LocalProxiedItemState {
                    snapshot: display,
                    menu: TrayMenuSnapshot {
                        item_id,
                        revision: 0,
                        root: TrayMenuItem::default(),
                    },
                    menu_update_seq: 0,
                    menu_content_seq: 0,
                    closed: false,
                }));
                let menu_update_cv = Arc::new(Condvar::new());
                let sni_iface = ProxiedSniIface {
                    item_id,
                    state: Arc::clone(&state),
                    events: Arc::clone(&events),
                    wakeup: Arc::clone(&wakeup),
                };
                let builder = match session_bus_builder("shellfwd", bus_address.as_deref()) {
                    Ok(b) => b,
                    Err(err) => {
                        warn!(
                            item_id,
                            "Failed preparing local D-Bus connection for tray item: {err:#}",
                        );
                        continue;
                    },
                };
                let mut builder = match builder.serve_at(item_path.as_str(), sni_iface) {
                    Ok(b) => b,
                    Err(err) => {
                        warn!(item_id, "Failed serving proxied SNI object: {err}.");
                        continue;
                    },
                };
                let menu_path = proxied_menu_object_path(item_id);
                if has_menu {
                    let menu_iface = ProxiedMenuIface {
                        item_id,
                        state: Arc::clone(&state),
                        menu_update_cv: Arc::clone(&menu_update_cv),
                        stop_flag: Arc::clone(&stop_flag),
                        events: Arc::clone(&events),
                        wakeup: Arc::clone(&wakeup),
                    };
                    builder = match builder.serve_at(menu_path.as_str(), menu_iface) {
                        Ok(b) => b,
                        Err(err) => {
                            warn!(item_id, "Failed serving proxied DBusMenu object: {err}.");
                            continue;
                        },
                    };
                }
                let conn = match builder.build() {
                    Ok(c) => c,
                    Err(err) => {
                        warn!(
                            item_id,
                            "Failed connecting local D-Bus for proxied tray item: {err}.",
                        );
                        continue;
                    },
                };
                register_item_with_local_watcher(&conn, &item_path);
                items.insert(
                    item_id,
                    LocalProxiedItem {
                        conn,
                        state,
                        menu_update_cv,
                        menu_exported: has_menu,
                    },
                );
            },
            LocalTrayWorkerCmd::RemoveItem { item_id } => {
                if let Some(item) = items.remove(&item_id) {
                    teardown_local_item(item_id, item);
                }
            },
            LocalTrayWorkerCmd::UpdateMenu { menu } => {
                let item_id = menu.item_id;
                let Some(item) = items.get_mut(&item_id) else {
                    continue;
                };
                let revision = menu.revision;
                {
                    let mut guard = item
                        .state
                        .lock()
                        .expect("LocalProxiedItemState mutex poisoned");
                    let content_changed =
                        guard.menu.revision != menu.revision || guard.menu.root != menu.root;
                    guard.menu = menu;
                    guard.snapshot.has_menu = true;
                    guard.menu_update_seq = guard.menu_update_seq.wrapping_add(1);
                    if content_changed {
                        guard.menu_content_seq = guard.menu_content_seq.wrapping_add(1);
                    }
                }
                item.menu_update_cv.notify_all();
                if !item.menu_exported {
                    export_local_menu_iface(item_id, item, &stop_flag, &events, &wakeup);
                }
                let menu_path = proxied_menu_object_path(item_id);
                if let Ok(emitter) = SignalEmitter::new(item.conn.inner(), menu_path.as_str())
                    && let Err(err) =
                        zbus::block_on(ProxiedMenuIface::layout_updated(&emitter, revision, 0))
                {
                    debug!(
                        item_id,
                        revision, "Failed emitting DBusMenu LayoutUpdated: {err}.",
                    );
                }
            },
            LocalTrayWorkerCmd::ReregisterAll => {
                for (&item_id, item) in &items {
                    let path = proxied_item_object_path(item_id);
                    register_item_with_local_watcher(&item.conn, &path);
                }
            },
            LocalTrayWorkerCmd::ClearAll { ack } => {
                clear_all_local_items(&mut items);
                let mut done = ack.0.lock().expect("ClearAll ack mutex poisoned");
                *done = true;
                ack.1.notify_all();
            },
        }
    }

    clear_all_local_items(&mut items);
}

fn run_local_watcher_monitor(
    iter: MessageIterator,
    worker_cmds: Arc<CommandQueue<LocalTrayWorkerCmd>>,
    stop_flag: Arc<AtomicBool>,
) {
    for msg_res in iter {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        let msg = match msg_res {
            Ok(msg) => msg,
            Err(err) => {
                debug!("Local StatusNotifierWatcher monitor ended: {err}.");
                break;
            },
        };
        let Ok((name, _old_owner, new_owner)) =
            msg.body().deserialize::<(String, String, String)>()
        else {
            continue;
        };
        if name == WATCHER_BUS_NAME && !new_owner.is_empty() {
            debug!(
                new_owner,
                "Local {WATCHER_BUS_NAME} appeared or restarted; re-registering proxied items.",
            );
            let _ = worker_cmds.push_priority_dedup(LocalTrayWorkerCmd::ReregisterAll, |cmd| {
                matches!(cmd, LocalTrayWorkerCmd::ReregisterAll)
            });
        }
    }
}

/// Live `zbus` implementation of [`LocalTrayBus`] exporting proxied
/// `/org/wprs/shellfwd/Item/{id}` and `/org/wprs/shellfwd/Menu/{id}` objects on
/// the local session D-Bus and watching `org.kde.StatusNotifierWatcher` for
/// restarts.
pub struct ZbusLocalTray {
    monitor_conn: Option<Connection>,
    events: Arc<Mutex<VecDeque<LocalTrayEvent>>>,
    wakeup: Arc<EventFd>,
    worker_cmds: Arc<CommandQueue<LocalTrayWorkerCmd>>,
    tracked_ids: HashSet<u32>,
    stop_flag: Arc<AtomicBool>,
    worker_thread: Option<JoinHandle<()>>,
    watcher_thread: Option<JoinHandle<()>>,
}

impl ZbusLocalTray {
    /// Connects to the local session D-Bus (or explicit `bus_address`) and
    /// subscribes to `NameOwnerChanged` for `org.kde.StatusNotifierWatcher`.
    pub fn connect(bus_address: Option<&str>) -> Result<Self> {
        let wakeup = Arc::new(create_wakeup_eventfd()?);
        let events = Arc::new(Mutex::new(VecDeque::new()));
        let worker_cmds = Arc::new(CommandQueue::new(MAX_WORKER_COMMANDS));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let monitor_conn = build_dbus_connection("shellfwd", bus_address)
            .context("Failed to connect local tray watcher monitor to session D-Bus.")?;
        let watcher_rule = match MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender("org.freedesktop.DBus")
            .and_then(|b| b.interface("org.freedesktop.DBus"))
            .and_then(|b| b.member("NameOwnerChanged"))
            .and_then(|b| b.add_arg(WATCHER_BUS_NAME))
        {
            Ok(builder) => builder.build(),
            Err(err) => {
                let _ = monitor_conn.close();
                return Err(err).context("Invalid local StatusNotifierWatcher match rule.");
            },
        };
        let watcher_iter =
            match MessageIterator::for_match_rule(watcher_rule, &monitor_conn, Some(8)) {
                Ok(iter) => iter,
                Err(err) => {
                    let _ = monitor_conn.close();
                    return Err(err).context(
                        "Failed to subscribe to local StatusNotifierWatcher NameOwnerChanged.",
                    );
                },
            };

        let worker_thread = {
            let bus_address = bus_address.map(str::to_string);
            let events = Arc::clone(&events);
            let wakeup = Arc::clone(&wakeup);
            let worker_cmds = Arc::clone(&worker_cmds);
            let stop_flag = Arc::clone(&stop_flag);
            match thread::Builder::new()
                .name("shellfwd-tray-worker".to_string())
                .spawn(move || {
                    run_local_tray_worker(bus_address, events, wakeup, worker_cmds, stop_flag);
                }) {
                Ok(handle) => handle,
                Err(err) => {
                    let _ = monitor_conn.close();
                    return Err(err).context("Failed to spawn local tray worker thread.");
                },
            }
        };

        let watcher_thread = {
            let watcher_cmds = Arc::clone(&worker_cmds);
            let watcher_stop = Arc::clone(&stop_flag);
            match thread::Builder::new()
                .name("shellfwd-tray-watcher".to_string())
                .spawn(move || {
                    run_local_watcher_monitor(watcher_iter, watcher_cmds, watcher_stop);
                }) {
                Ok(handle) => handle,
                Err(err) => {
                    stop_flag.store(true, Ordering::Release);
                    worker_cmds.close_immediately();
                    let _ = monitor_conn.close();
                    let _ = worker_thread.join();
                    return Err(err).context("Failed to spawn local tray watcher monitor thread.");
                },
            }
        };

        Ok(Self {
            monitor_conn: Some(monitor_conn),
            events,
            wakeup,
            worker_cmds,
            tracked_ids: HashSet::new(),
            stop_flag,
            worker_thread: Some(worker_thread),
            watcher_thread: Some(watcher_thread),
        })
    }
}

impl LocalTrayBus for ZbusLocalTray {
    fn wakeup_fd(&self) -> Option<BorrowedFd<'_>> {
        Some(self.wakeup.as_fd())
    }

    fn drain_events(&mut self) -> Vec<LocalTrayEvent> {
        drain_eventfd(&self.wakeup);
        let mut guard = self
            .events
            .lock()
            .expect("LocalTrayEvent queue mutex poisoned");
        guard.drain(..).collect()
    }

    fn upsert_item(&mut self, snapshot: TrayItemSnapshot, prefix: Option<&str>) -> Result<()> {
        let item_id = snapshot.item_id;
        let is_existing = self.tracked_ids.contains(&item_id);
        if !is_existing && self.tracked_ids.len() >= MAX_TRAY_ITEMS {
            warn!(
                item_id,
                limit = MAX_TRAY_ITEMS,
                "Local tray item cap reached; dropping TrayItemUpsert for unseen item.",
            );
            return Ok(());
        }
        if !self.worker_cmds.push(LocalTrayWorkerCmd::UpsertItem {
            snapshot,
            prefix: prefix.map(str::to_string),
        }) {
            warn!("Local tray worker queue full; dropping TrayItemUpsert.");
            return Ok(());
        }
        if !is_existing {
            self.tracked_ids.insert(item_id);
        }
        Ok(())
    }

    fn remove_item(&mut self, item_id: u32) {
        if !self.tracked_ids.remove(&item_id) {
            return;
        }
        let _ = self.worker_cmds.push_priority_dedup(
            LocalTrayWorkerCmd::RemoveItem { item_id },
            |cmd| matches!(cmd, LocalTrayWorkerCmd::RemoveItem { item_id: id } if *id == item_id),
        );
    }

    fn update_menu(&mut self, menu: TrayMenuSnapshot) -> Result<()> {
        if !self.tracked_ids.contains(&menu.item_id) {
            return Ok(());
        }
        if !self
            .worker_cmds
            .push(LocalTrayWorkerCmd::UpdateMenu { menu })
        {
            warn!("Local tray worker queue full; dropping TrayMenuUpdate.");
        }
        Ok(())
    }

    fn clear_all(&mut self) {
        self.tracked_ids.clear();
        let ack = Arc::new((Mutex::new(false), Condvar::new()));
        if !self.worker_cmds.retain_and_push_priority(
            |cmd| matches!(cmd, LocalTrayWorkerCmd::ClearAll { .. }),
            LocalTrayWorkerCmd::ClearAll {
                ack: Arc::clone(&ack),
            },
        ) {
            return;
        }
        let deadline = BootTime::now() + DBUS_METHOD_TIMEOUT;
        let mut done = ack.0.lock().expect("ClearAll ack mutex poisoned");
        while !*done && !self.stop_flag.load(Ordering::Acquire) {
            let Some(remaining) = deadline.checked_duration_since(BootTime::now()) else {
                warn!("Timed out waiting for local tray proxy cleanup.");
                break;
            };
            if remaining.is_zero() {
                warn!("Timed out waiting for local tray proxy cleanup.");
                break;
            }
            let (guard, timeout_res) = ack
                .1
                .wait_timeout(done, remaining)
                .expect("ClearAll ack mutex poisoned");
            done = guard;
            if timeout_res.timed_out() && !*done {
                warn!("Timed out waiting for local tray proxy cleanup.");
                break;
            }
        }
    }
}

impl Drop for ZbusLocalTray {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self.worker_cmds.close_immediately();
        if let Some(conn) = self.monitor_conn.take()
            && let Err(err) = conn.close()
        {
            debug!("Failed closing local tray monitor connection cleanly: {err}.");
        }
        if let Some(handle) = self.worker_thread.take()
            && handle.join().is_err()
        {
            debug!("Local tray worker thread panicked on exit.");
        }
        if let Some(handle) = self.watcher_thread.take()
            && handle.join().is_err()
        {
            debug!("Local tray watcher monitor thread panicked on exit.");
        }
    }
}

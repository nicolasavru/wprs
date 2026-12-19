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

//! `zbus`-backed `org.kde.StatusNotifierItem` and `com.canonical.dbusmenu`
//! service for `wprs-tray`.
//!
//! All D-Bus interface handlers are strictly non-blocking: control-socket
//! writes and subprocess launches (`Detach`, `Restart wprsd`, `Copy wprs info`)
//! run on bounded background worker threads, `Quit Tray` signals shutdown
//! immediately without queueing behind session polls, and state updates
//! broadcast SNI and DBusMenu change signals outside any state lock.

use std::collections::HashMap;
use std::collections::HashSet;
use std::future::Future;
use std::future::poll_fn;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::pin::Pin;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::task::Poll;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::RecvTimeoutError;
use crossbeam_channel::Sender;
use futures_core::Stream;
use wprs_protocol::control_server;
use wprs_protocol::control_server::WprscControlRequest;
use wprs_protocol::prelude::*;
use zbus::Connection;
use zbus::MatchRule;
use zbus::MessageStream;
use zbus::ObjectPath;
use zbus::OwnedObjectPath;
use zbus::OwnedVariant;
use zbus::Structure;
use zbus::Variant;
use zbus::connection::Builder;
use zbus::fdo;
use zbus::interface;
use zbus::message::Type as MessageType;
use zbus::object_server::SignalEmitter;

use crate::tray::TraySnapshot;
use crate::tray::TrayStatus;
use crate::tray::format_tooltip;
use crate::tray::icons::Argb32Pixmap;
use crate::tray::icons::status_icon_pixmaps;
use crate::tray::menu::DebugLogFilterMemory;
use crate::tray::menu::MenuAction;
use crate::tray::menu::MenuItemKind;
use crate::tray::menu::MenuModel;
use crate::tray::menu::MenuNode;
use crate::tray::sessions;
use crate::tray::sessions::DEFAULT_PROBE_TIMEOUT;

/// D-Bus object path exporting `org.kde.StatusNotifierItem`.
pub const SNI_OBJECT_PATH: &str = "/StatusNotifierItem";

/// D-Bus interface name for StatusNotifierItem.
pub const SNI_INTERFACE: &str = "org.kde.StatusNotifierItem";

/// D-Bus object path exporting `com.canonical.dbusmenu`.
pub const MENU_OBJECT_PATH: &str = "/MenuBar";

/// D-Bus interface name for Canonical DBusMenu.
pub const MENU_INTERFACE: &str = "com.canonical.dbusmenu";

/// Well-known D-Bus name of the desktop StatusNotifierWatcher service.
pub const WATCHER_BUS_NAME: &str = "org.kde.StatusNotifierWatcher";

/// Object path of the desktop StatusNotifierWatcher service.
pub const WATCHER_OBJECT_PATH: &str = "/StatusNotifierWatcher";

/// Interface name of the desktop StatusNotifierWatcher service.
pub const WATCHER_INTERFACE: &str = "org.kde.StatusNotifierWatcher";

/// Per-call D-Bus method timeout so a wedged session bus or tray watcher can
/// never stall `wprs-tray`.
const DBUS_METHOD_TIMEOUT: Duration = Duration::from_secs(5);

/// Timeout for control-socket mutation requests triggered from tray clicks.
const CONTROL_ACTION_TIMEOUT: Duration = Duration::from_secs(3);

/// Timeout for clipboard copy helper subprocesses (`wl-copy`/`xclip`/`xsel`).
const CLIPBOARD_ACTION_TIMEOUT: Duration = Duration::from_secs(3);

/// Timeout for launcher subprocess actions (`detach`, `restart-wprsd`).
const LAUNCHER_ACTION_TIMEOUT: Duration = Duration::from_secs(30);

/// Capacity of the non-blocking D-Bus -> worker command channel.
const WORKER_CHANNEL_CAPACITY: usize = 64;

/// Maximum number of concurrent background action subprocess threads
/// (`CopyInfo`, `Detach`, `RestartWprsd`).
const MAX_CONCURRENT_ACTION_THREADS: usize = 4;

/// Reason the [`TrayService`] requested process exit.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum TrayExitReason {
    /// User clicked `"Quit Tray"` in the menu (clean exit status `0`).
    UserQuit,
    /// The session D-Bus connection dropped unexpectedly (non-zero exit so
    /// systemd `Restart=on-failure` restarts `wprs-tray.service`).
    BusDisconnected(String),
}

/// Configuration for [`TrayService`].
#[derive(Debug, Clone)]
pub struct TrayServiceConfig {
    pub sessions_dir: PathBuf,
    pub poll_interval: Duration,
    pub probe_timeout: Duration,
    pub wprs_bin: PathBuf,
    /// Optional custom D-Bus address (used in isolated integration tests).
    /// When `None`, connects to the user session bus.
    pub bus_address: Option<String>,
    /// Optional explicit well-known D-Bus name.
    /// Defaults to `org.kde.StatusNotifierItem-<pid>-1`.
    pub bus_name: Option<String>,
}

impl Default for TrayServiceConfig {
    fn default() -> Self {
        Self {
            sessions_dir: sessions::default_sessions_dir(),
            poll_interval: Duration::from_millis(2000),
            probe_timeout: DEFAULT_PROBE_TIMEOUT,
            wprs_bin: PathBuf::from("wprs"),
            bus_address: None,
            bus_name: None,
        }
    }
}

/// D-Bus wire representation of one `IconPixmap` entry: `(width, height, argb32)`.
pub type DbusIconPixmap = (i32, i32, Vec<u8>);

/// D-Bus wire representation of `StatusNotifierItem.ToolTip`:
/// `(icon_name, icon_pixmap, title, description)`.
pub type DbusToolTip = (String, Vec<DbusIconPixmap>, String, String);

/// D-Bus wire representation of a `com.canonical.dbusmenu` layout node:
/// `(id, properties, children)`.
pub type DbusMenuLayoutNode = (i32, HashMap<String, OwnedVariant>, Vec<OwnedVariant>);

enum WorkerCommand {
    MenuAction(MenuAction),
    RefreshNow,
    ReregisterWatcher,
    Shutdown,
}

struct PollDiff {
    title_changed: bool,
    icon_changed: bool,
    tooltip_changed: bool,
    status_changed: bool,
    menu_changed: bool,
    status: TrayStatus,
    menu_revision: u32,
}

struct TraySharedState {
    status: TrayStatus,
    pixmaps: [Argb32Pixmap; 2],
    tooltip_title: String,
    tooltip_description: String,
    menu: MenuModel,
    menu_revision: u32,
    log_filter_memory: DebugLogFilterMemory,
}

impl TraySharedState {
    fn from_initial_snapshot(snapshot: TraySnapshot) -> Self {
        let (tooltip_title, tooltip_description) = format_tooltip(&snapshot);
        let menu = MenuModel::build(&snapshot);
        let pixmaps = status_icon_pixmaps(snapshot.status);
        let mut log_filter_memory = DebugLogFilterMemory::default();
        log_filter_memory.observe_snapshot(&snapshot);
        Self {
            status: snapshot.status,
            pixmaps,
            tooltip_title,
            tooltip_description,
            menu,
            menu_revision: 1,
            log_filter_memory,
        }
    }

    fn apply_snapshot(&mut self, snapshot: TraySnapshot) -> PollDiff {
        self.log_filter_memory.observe_snapshot(&snapshot);
        let (next_title, next_desc) = format_tooltip(&snapshot);
        let next_menu = MenuModel::build(&snapshot);

        let status_changed = snapshot.status != self.status;
        let icon_changed = status_changed;
        let title_changed = next_title != self.tooltip_title;
        let tooltip_changed = title_changed || next_desc != self.tooltip_description;
        let menu_changed = next_menu.root != self.menu.root;

        if status_changed {
            self.status = snapshot.status;
            self.pixmaps = status_icon_pixmaps(snapshot.status);
        }
        self.tooltip_title = next_title;
        self.tooltip_description = next_desc;
        self.menu = next_menu;
        if menu_changed {
            self.menu_revision = self.menu_revision.wrapping_add(1).max(1);
        }

        PollDiff {
            title_changed,
            icon_changed,
            tooltip_changed,
            status_changed,
            menu_changed,
            status: self.status,
            menu_revision: self.menu_revision,
        }
    }
}

fn owned_str_value(s: &str) -> OwnedVariant {
    OwnedVariant::try_from(Variant::from(s.to_string())).expect("String converts to OwnedVariant")
}

fn menu_node_properties(
    node: &MenuNode,
    property_names: &[String],
) -> HashMap<String, OwnedVariant> {
    let want = |name: &str| {
        property_names.is_empty() || property_names.iter().any(|requested| requested == name)
    };
    let mut props = HashMap::new();
    match node.kind {
        MenuItemKind::Separator => {
            if want("type") {
                props.insert("type".to_string(), owned_str_value("separator"));
            }
            if want("visible") {
                props.insert("visible".to_string(), OwnedVariant::from(true));
            }
        },
        MenuItemKind::Standard => {
            if !node.label.is_empty() && want("label") {
                props.insert("label".to_string(), owned_str_value(&node.label));
            }
            if want("enabled") {
                props.insert("enabled".to_string(), OwnedVariant::from(node.enabled));
            }
            if want("visible") {
                props.insert("visible".to_string(), OwnedVariant::from(true));
            }
            if let Some(toggle) = node.toggle {
                if want("toggle-type") {
                    props.insert(
                        "toggle-type".to_string(),
                        owned_str_value(toggle.toggle_type()),
                    );
                }
                if want("toggle-state") {
                    props.insert(
                        "toggle-state".to_string(),
                        OwnedVariant::from(toggle.toggle_state()),
                    );
                }
            }
            if !node.children.is_empty() && want("children-display") {
                props.insert("children-display".to_string(), owned_str_value("submenu"));
            }
        },
    }
    props
}

fn menu_node_to_dbus_tuple(
    node: &MenuNode,
    recursion_depth: i32,
    property_names: &[String],
) -> DbusMenuLayoutNode {
    let props = menu_node_properties(node, property_names);
    let children = if recursion_depth == 0 {
        Vec::new()
    } else {
        let next_depth = if recursion_depth < 0 {
            -1
        } else {
            recursion_depth - 1
        };
        node.children
            .iter()
            .map(|child| {
                let tuple = menu_node_to_dbus_tuple(child, next_depth, property_names);
                OwnedVariant::try_from(Variant::Structure(Structure::from(tuple)))
                    .expect("DBusMenu child tuple converts to OwnedVariant")
            })
            .collect()
    };
    (node.id, props, children)
}

struct StatusNotifierItemIface {
    shared: Arc<Mutex<TraySharedState>>,
    worker_tx: Sender<WorkerCommand>,
}

#[interface(name = "org.kde.StatusNotifierItem")]
impl StatusNotifierItemIface {
    #[zbus(property)]
    fn category(&self) -> &'static str {
        "ApplicationStatus"
    }

    #[zbus(property)]
    fn id(&self) -> &'static str {
        "wprs"
    }

    #[zbus(property)]
    fn title(&self) -> String {
        self.shared.lock().unwrap().tooltip_title.clone()
    }

    #[zbus(property)]
    fn status(&self) -> &'static str {
        self.shared.lock().unwrap().status.as_sni_status()
    }

    #[zbus(property)]
    fn window_id(&self) -> i32 {
        0
    }

    #[zbus(property)]
    fn icon_name(&self) -> &'static str {
        ""
    }

    #[zbus(property)]
    fn icon_pixmap(&self) -> Vec<DbusIconPixmap> {
        let guard = self.shared.lock().unwrap();
        guard
            .pixmaps
            .iter()
            .map(|pm| (pm.width, pm.height, pm.data.clone()))
            .collect()
    }

    #[zbus(property)]
    fn overlay_icon_name(&self) -> &'static str {
        ""
    }

    #[zbus(property)]
    fn overlay_icon_pixmap(&self) -> Vec<DbusIconPixmap> {
        Vec::new()
    }

    #[zbus(property)]
    fn attention_icon_name(&self) -> &'static str {
        ""
    }

    #[zbus(property)]
    fn attention_icon_pixmap(&self) -> Vec<DbusIconPixmap> {
        Vec::new()
    }

    #[zbus(property)]
    fn attention_movie_name(&self) -> &'static str {
        ""
    }

    #[zbus(property, name = "ToolTip")]
    fn tool_tip(&self) -> DbusToolTip {
        let guard = self.shared.lock().unwrap();
        (
            String::new(),
            Vec::new(),
            guard.tooltip_title.clone(),
            guard.tooltip_description.clone(),
        )
    }

    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        true
    }

    #[zbus(property)]
    fn menu(&self) -> OwnedObjectPath {
        OwnedObjectPath::from(ObjectPath::from_static_str_unchecked(MENU_OBJECT_PATH))
    }

    fn context_menu(&self, x: i32, y: i32) {
        trace!(
            x,
            y, "Ignoring SNI ContextMenu (DBusMenu handles menu display)."
        );
    }

    fn activate(&self, x: i32, y: i32) {
        trace!(x, y, "SNI Activate received; triggering tray refresh.");
        let _ = self.worker_tx.try_send(WorkerCommand::RefreshNow);
    }

    fn secondary_activate(&self, x: i32, y: i32) {
        trace!(
            x,
            y, "SNI SecondaryActivate received; triggering tray refresh."
        );
        let _ = self.worker_tx.try_send(WorkerCommand::RefreshNow);
    }

    fn scroll(&self, delta: i32, orientation: &str) {
        trace!(delta, orientation, "Ignoring SNI Scroll.");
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

struct DbusMenuIface {
    shared: Arc<Mutex<TraySharedState>>,
    worker_tx: Sender<WorkerCommand>,
    exit_tx: Sender<TrayExitReason>,
    stop_flag: Arc<AtomicBool>,
}

impl DbusMenuIface {
    fn dispatch_event(&self, id: i32, event_id: &str) -> bool {
        let (exists, action) = {
            let guard = self.shared.lock().unwrap();
            let exists = guard.menu.find_node(id).is_some();
            let action = if event_id == "clicked" {
                guard.menu.action_for(id).cloned()
            } else {
                None
            };
            (exists, action)
        };
        if let Some(action) = action {
            // Handle `QuitTray` immediately without queueing behind an in-flight
            // session poll cycle or a full worker command channel.
            if matches!(action, MenuAction::QuitTray) {
                self.stop_flag.store(true, Ordering::Release);
                let _ = self.exit_tx.try_send(TrayExitReason::UserQuit);
                let _ = self.worker_tx.try_send(WorkerCommand::Shutdown);
                return exists;
            }
            if self
                .worker_tx
                .try_send(WorkerCommand::MenuAction(action))
                .is_err()
            {
                warn!(
                    id,
                    "Dropping tray menu action because worker queue is full."
                );
            }
        }
        exists
    }
}

#[interface(name = "com.canonical.dbusmenu")]
impl DbusMenuIface {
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
        let guard = self.shared.lock().unwrap();
        let node = guard.menu.find_node(parent_id).ok_or_else(|| {
            fdo::Error::InvalidArgs(format!("Unknown DBusMenu parent id {parent_id}."))
        })?;
        let layout = menu_node_to_dbus_tuple(node, recursion_depth, &property_names);
        Ok((guard.menu_revision, layout))
    }

    fn get_group_properties(
        &self,
        ids: Vec<i32>,
        property_names: Vec<String>,
    ) -> Vec<(i32, HashMap<String, OwnedVariant>)> {
        let guard = self.shared.lock().unwrap();
        if ids.is_empty() {
            let mut all_nodes = Vec::new();
            guard.menu.root.collect_all(&mut all_nodes);
            return all_nodes
                .into_iter()
                .map(|node| (node.id, menu_node_properties(node, &property_names)))
                .collect();
        }
        ids.into_iter()
            .filter_map(|id| {
                guard
                    .menu
                    .find_node(id)
                    .map(|node| (id, menu_node_properties(node, &property_names)))
            })
            .collect()
    }

    fn get_property(&self, id: i32, name: &str) -> fdo::Result<OwnedVariant> {
        let guard = self.shared.lock().unwrap();
        let node = guard
            .menu
            .find_node(id)
            .ok_or_else(|| fdo::Error::InvalidArgs(format!("Unknown DBusMenu item id {id}.")))?;
        let filter = [name.to_string()];
        let mut props = menu_node_properties(node, &filter);
        props.remove(name).ok_or_else(|| {
            fdo::Error::InvalidArgs(format!("Property {name:?} not set on item {id}."))
        })
    }

    fn event(&self, id: i32, event_id: &str, data: Variant<'_>, timestamp: u32) {
        trace!(id, event_id, ?data, timestamp, "DBusMenu Event received.");
        let _ = self.dispatch_event(id, event_id);
    }

    fn event_group(&self, events: Vec<(i32, String, OwnedVariant, u32)>) -> Vec<i32> {
        let mut missing = Vec::new();
        for (id, event_id, _, _) in events {
            if !self.dispatch_event(id, &event_id) {
                missing.push(id);
            }
        }
        missing
    }

    fn about_to_show(&self, id: i32) -> bool {
        if id == 0 {
            let _ = self.worker_tx.try_send(WorkerCommand::RefreshNow);
        }
        false
    }

    fn about_to_show_group(&self, ids: Vec<i32>) -> (Vec<i32>, Vec<i32>) {
        let guard = self.shared.lock().unwrap();
        let mut errors = Vec::new();
        for id in ids {
            if guard.menu.find_node(id).is_none() {
                errors.push(id);
            }
        }
        drop(guard);
        (Vec::new(), errors)
    }

    #[zbus(signal)]
    async fn items_properties_updated(
        emitter: &SignalEmitter<'_>,
        updated_props: Vec<(i32, HashMap<String, OwnedVariant>)>,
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

/// Bounded, deduplicating tracker for asynchronous tray menu action threads.
struct ActionSpawner {
    in_flight: Arc<Mutex<HashSet<String>>>,
    handles: Vec<JoinHandle<()>>,
}

struct InFlightGuard {
    key: String,
    in_flight: Arc<Mutex<HashSet<String>>>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.in_flight.lock().unwrap().remove(&self.key);
    }
}

impl ActionSpawner {
    fn new() -> Self {
        Self {
            in_flight: Arc::new(Mutex::new(HashSet::new())),
            handles: Vec::new(),
        }
    }

    fn prune_finished(&mut self) {
        let mut i = 0;
        while i < self.handles.len() {
            if self.handles[i].is_finished() {
                let handle = self.handles.swap_remove(i);
                let _ = handle.join();
            } else {
                i += 1;
            }
        }
    }

    fn spawn(&mut self, dedup_key: String, thread_name: &str, f: impl FnOnce() + Send + 'static) {
        self.prune_finished();
        if self.handles.len() >= MAX_CONCURRENT_ACTION_THREADS {
            warn!(
                dedup_key,
                cap = MAX_CONCURRENT_ACTION_THREADS,
                "Dropping tray menu action because concurrent action limit is reached.",
            );
            return;
        }
        {
            let mut active = self.in_flight.lock().unwrap();
            if !active.insert(dedup_key.clone()) {
                debug!(
                    dedup_key,
                    "Ignoring duplicate tray menu action already in flight."
                );
                return;
            }
        }
        let guard = InFlightGuard {
            key: dedup_key,
            in_flight: Arc::clone(&self.in_flight),
        };
        match thread::Builder::new()
            .name(thread_name.to_string())
            .spawn(move || {
                let _guard = guard;
                f();
            }) {
            Ok(handle) => self.handles.push(handle),
            Err(err) => {
                warn!(
                    thread_name,
                    "Failed to spawn tray menu action thread: {err}"
                );
            },
        }
    }

    fn join_all(&mut self) {
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[instrument(skip(conn), level = "debug")]
async fn register_with_watcher(conn: &Connection, bus_name: &str) {
    match conn
        .call_method(
            Some(WATCHER_BUS_NAME),
            WATCHER_OBJECT_PATH,
            Some(WATCHER_INTERFACE),
            "RegisterStatusNotifierItem",
            &(bus_name,),
        )
        .await
    {
        Ok(_) => {
            info!(
                bus_name,
                "Registered tray icon with org.kde.StatusNotifierWatcher."
            );
        },
        Err(err) => {
            debug!(
                bus_name,
                "org.kde.StatusNotifierWatcher unavailable (will re-register when it appears): {err}",
            );
        },
    }
}

async fn emit_poll_signals(conn: &Connection, diff: &PollDiff) {
    if !diff.title_changed
        && !diff.icon_changed
        && !diff.tooltip_changed
        && !diff.status_changed
        && !diff.menu_changed
    {
        return;
    }

    if let Ok(sni_emitter) = SignalEmitter::new(conn, SNI_OBJECT_PATH) {
        if diff.title_changed
            && let Err(err) = StatusNotifierItemIface::new_title(&sni_emitter).await
        {
            debug!("Failed to emit SNI NewTitle signal: {err}");
        }
        if diff.icon_changed
            && let Err(err) = StatusNotifierItemIface::new_icon(&sni_emitter).await
        {
            debug!("Failed to emit SNI NewIcon signal: {err}");
        }
        if diff.tooltip_changed
            && let Err(err) = StatusNotifierItemIface::new_tool_tip(&sni_emitter).await
        {
            debug!("Failed to emit SNI NewToolTip signal: {err}");
        }
        if diff.status_changed
            && let Err(err) =
                StatusNotifierItemIface::new_status(&sni_emitter, diff.status.as_sni_status()).await
        {
            debug!("Failed to emit SNI NewStatus signal: {err}");
        }
    }

    if diff.menu_changed
        && let Ok(menu_emitter) = SignalEmitter::new(conn, MENU_OBJECT_PATH)
        && let Err(err) = DbusMenuIface::layout_updated(&menu_emitter, diff.menu_revision, 0).await
    {
        debug!("Failed to emit DBusMenu LayoutUpdated signal: {err}");
    }
}

fn send_wprsc_control_request(control_socket_path: &PathBuf, req: &WprscControlRequest) {
    let encoded = match serde_json::to_string(req) {
        Ok(encoded) => encoded,
        Err(err) => {
            warn!("Failed to serialize wprsc control request: {err}");
            return;
        },
    };
    if let Err(err) =
        control_server::send_request(control_socket_path, &encoded, CONTROL_ACTION_TIMEOUT)
    {
        warn!(
            socket = %control_socket_path.display(),
            "Tray control request failed: {err:#}",
        );
    }
}

#[instrument(
    skip(shared, config, worker_tx, exit_tx, stop_flag, actions),
    level = "debug"
)]
fn execute_menu_action(
    action: MenuAction,
    shared: &Arc<Mutex<TraySharedState>>,
    config: &TrayServiceConfig,
    worker_tx: &Sender<WorkerCommand>,
    exit_tx: &Sender<TrayExitReason>,
    stop_flag: &Arc<AtomicBool>,
    actions: &mut ActionSpawner,
) -> bool {
    match action {
        MenuAction::SetCompressionMode {
            session_key: _,
            control_socket_path,
            mode,
            adaptive_hybrid,
        } => {
            send_wprsc_control_request(
                &control_socket_path,
                &WprscControlRequest::SetCompressionMode {
                    mode,
                    adaptive_hybrid,
                },
            );
            true
        },
        MenuAction::SetDebugOverlay {
            session_key: _,
            control_socket_path,
            action,
        } => {
            send_wprsc_control_request(
                &control_socket_path,
                &WprscControlRequest::SetDebugOverlay { action },
            );
            true
        },
        MenuAction::SetDebugLogging {
            session_key,
            control_socket_path,
            enable,
            current_stderr_filter,
            target,
            scope,
        } => {
            let filter = shared
                .lock()
                .unwrap()
                .log_filter_memory
                .resolve_toggle_filter(&session_key, enable, current_stderr_filter.as_deref());
            send_wprsc_control_request(
                &control_socket_path,
                &WprscControlRequest::SetLogLevel {
                    filter,
                    target,
                    scope,
                },
            );
            true
        },
        MenuAction::CopyInfo { destination, text } => {
            let key = format!("copy:{destination}");
            actions.spawn(key, "wprs-tray-copy", move || {
                if let Err(err) = sessions::copy_text_to_clipboard(&text, CLIPBOARD_ACTION_TIMEOUT)
                {
                    warn!(%destination, "Failed to copy wprs info to clipboard: {err:#}");
                }
            });
            false
        },
        MenuAction::Detach {
            destination,
            supervisor,
            unit_name,
        } => {
            let commands = sessions::plan_detach_commands(
                &config.wprs_bin,
                &destination,
                &supervisor,
                unit_name.as_deref(),
            );
            let refresh_tx = worker_tx.clone();
            let key = format!("detach:{destination}");
            actions.spawn(key, "wprs-tray-detach", move || {
                if let Err(err) =
                    sessions::run_command_with_fallback(&commands, LAUNCHER_ACTION_TIMEOUT)
                {
                    warn!(%destination, "Failed to detach session: {err:#}");
                }
                let _ = refresh_tx.try_send(WorkerCommand::RefreshNow);
            });
            false
        },
        MenuAction::RestartWprsd {
            destination,
            transport,
        } => {
            let commands =
                sessions::plan_restart_wprsd_commands(&config.wprs_bin, &destination, &transport);
            let refresh_tx = worker_tx.clone();
            let key = format!("restart:{destination}");
            actions.spawn(key, "wprs-tray-restart", move || {
                if let Err(err) =
                    sessions::run_command_with_fallback(&commands, LAUNCHER_ACTION_TIMEOUT)
                {
                    warn!(%destination, "Failed to restart wprsd: {err:#}");
                }
                let _ = refresh_tx.try_send(WorkerCommand::RefreshNow);
            });
            false
        },
        MenuAction::RefreshNow => true,
        MenuAction::QuitTray => {
            stop_flag.store(true, Ordering::Release);
            let _ = exit_tx.try_send(TrayExitReason::UserQuit);
            false
        },
    }
}

#[instrument(
    skip(conn, shared, config, worker_rx, worker_tx, exit_tx, stop_flag),
    level = "debug"
)]
fn run_worker_loop(
    conn: Connection,
    bus_name: String,
    shared: Arc<Mutex<TraySharedState>>,
    config: TrayServiceConfig,
    worker_rx: Receiver<WorkerCommand>,
    worker_tx: Sender<WorkerCommand>,
    exit_tx: Sender<TrayExitReason>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut actions = ActionSpawner::new();
    let mut next_poll = Instant::now() + config.poll_interval;
    while !stop_flag.load(Ordering::Acquire) {
        let wait = next_poll.saturating_duration_since(Instant::now());
        match worker_rx.recv_timeout(wait) {
            Ok(WorkerCommand::Shutdown) | Err(RecvTimeoutError::Disconnected) => break,
            Ok(WorkerCommand::ReregisterWatcher) => {
                zbus::block_on(register_with_watcher(&conn, &bus_name));
            },
            Ok(WorkerCommand::RefreshNow) => {
                let snapshot = sessions::poll_sessions_until(
                    &config.sessions_dir,
                    config.probe_timeout,
                    &stop_flag,
                );
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                let diff = shared.lock().unwrap().apply_snapshot(snapshot);
                zbus::block_on(emit_poll_signals(&conn, &diff));
                next_poll = Instant::now() + config.poll_interval;
            },
            Ok(WorkerCommand::MenuAction(action)) => {
                let needs_refresh = execute_menu_action(
                    action,
                    &shared,
                    &config,
                    &worker_tx,
                    &exit_tx,
                    &stop_flag,
                    &mut actions,
                );
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                if needs_refresh {
                    let snapshot = sessions::poll_sessions_until(
                        &config.sessions_dir,
                        config.probe_timeout,
                        &stop_flag,
                    );
                    if stop_flag.load(Ordering::Acquire) {
                        break;
                    }
                    let diff = shared.lock().unwrap().apply_snapshot(snapshot);
                    zbus::block_on(emit_poll_signals(&conn, &diff));
                    next_poll = Instant::now() + config.poll_interval;
                }
            },
            Err(RecvTimeoutError::Timeout) => {
                let snapshot = sessions::poll_sessions_until(
                    &config.sessions_dir,
                    config.probe_timeout,
                    &stop_flag,
                );
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                let diff = shared.lock().unwrap().apply_snapshot(snapshot);
                zbus::block_on(emit_poll_signals(&conn, &diff));
                next_poll = Instant::now() + config.poll_interval;
            },
        }
        actions.prune_finished();
    }
    actions.join_all();
}

enum WatcherEvent {
    Message(Option<zbus::Result<zbus::Message>>),
    BusClosed,
}

fn run_watcher_monitor(
    conn: Connection,
    mut stream: MessageStream,
    worker_tx: Sender<WorkerCommand>,
    exit_tx: Sender<TrayExitReason>,
    stop_flag: Arc<AtomicBool>,
) {
    zbus::block_on(async move {
        let mut closed_fut = std::pin::pin!(conn.closed());
        loop {
            if stop_flag.load(Ordering::Acquire) {
                break;
            }
            let event = poll_fn(|cx| {
                if let Poll::Ready(()) = closed_fut.as_mut().poll(cx) {
                    return Poll::Ready(WatcherEvent::BusClosed);
                }
                match Pin::new(&mut stream).poll_next(cx) {
                    Poll::Ready(item) => Poll::Ready(WatcherEvent::Message(item)),
                    Poll::Pending => Poll::Pending,
                }
            })
            .await;

            if stop_flag.load(Ordering::Acquire) {
                break;
            }
            match event {
                WatcherEvent::BusClosed | WatcherEvent::Message(None) => {
                    warn!("D-Bus session bus disconnected; signaling wprs-tray exit.");
                    stop_flag.store(true, Ordering::Release);
                    let _ = exit_tx.try_send(TrayExitReason::BusDisconnected(
                        "D-Bus session bus connection closed".to_string(),
                    ));
                    let _ = worker_tx.try_send(WorkerCommand::Shutdown);
                    break;
                },
                WatcherEvent::Message(Some(Err(err))) => {
                    warn!("D-Bus NameOwnerChanged monitor ended with error: {err}");
                    stop_flag.store(true, Ordering::Release);
                    let _ = exit_tx.try_send(TrayExitReason::BusDisconnected(err.to_string()));
                    let _ = worker_tx.try_send(WorkerCommand::Shutdown);
                    break;
                },
                WatcherEvent::Message(Some(Ok(msg))) => {
                    let Ok((name, _old_owner, new_owner)) =
                        msg.body().deserialize::<(String, String, String)>()
                    else {
                        continue;
                    };
                    if name == WATCHER_BUS_NAME && !new_owner.is_empty() {
                        debug!(
                            new_owner,
                            "StatusNotifierWatcher appeared or restarted; scheduling SNI re-registration.",
                        );
                        let _ = worker_tx.try_send(WorkerCommand::ReregisterWatcher);
                    }
                },
            }
        }
    });
}

/// Running `wprs-tray` StatusNotifierItem + DBusMenu service handle.
///
/// Dropping or calling [`Self::stop`] cleanly stops the poll/action worker and
/// closes the D-Bus connection without touching any `wprsc`/`wprsd` session.
pub struct TrayService {
    bus_name: String,
    conn: Option<Connection>,
    worker_tx: Sender<WorkerCommand>,
    exit_rx: Receiver<TrayExitReason>,
    stop_flag: Arc<AtomicBool>,
    worker_thread: Option<JoinHandle<()>>,
    watcher_thread: Option<JoinHandle<()>>,
}

impl TrayService {
    /// Connects to D-Bus, exports `/StatusNotifierItem` and `/MenuBar`, claims
    /// the well-known name, registers with `org.kde.StatusNotifierWatcher` (and
    /// monitors `NameOwnerChanged` for restarts), and starts the background
    /// poller/worker loop.
    #[instrument(skip(config), fields(sessions_dir = %config.sessions_dir.display()), level = "debug")]
    pub fn start(config: TrayServiceConfig) -> Result<Self> {
        let bus_name = config
            .bus_name
            .clone()
            .unwrap_or_else(|| format!("org.kde.StatusNotifierItem-{}-1", process::id()));

        let initial_snapshot = sessions::poll_sessions(&config.sessions_dir, config.probe_timeout);
        let shared = Arc::new(Mutex::new(TraySharedState::from_initial_snapshot(
            initial_snapshot,
        )));
        let (worker_tx, worker_rx) = crossbeam_channel::bounded(WORKER_CHANNEL_CAPACITY);
        let (exit_tx, exit_rx) = crossbeam_channel::bounded(2);
        let stop_flag = Arc::new(AtomicBool::new(false));

        let sni_iface = StatusNotifierItemIface {
            shared: Arc::clone(&shared),
            worker_tx: worker_tx.clone(),
        };
        let menu_iface = DbusMenuIface {
            shared: Arc::clone(&shared),
            worker_tx: worker_tx.clone(),
            exit_tx: exit_tx.clone(),
            stop_flag: Arc::clone(&stop_flag),
        };

        let builder = match config.bus_address.as_deref() {
            Some(addr) => Builder::address(addr),
            None => Builder::session(),
        };
        let conn = zbus::block_on(
            builder
                .method_timeout(DBUS_METHOD_TIMEOUT)
                .serve_at(SNI_OBJECT_PATH, sni_iface)
                .serve_at(MENU_OBJECT_PATH, menu_iface)
                .name(bus_name.as_str())
                .build(),
        )
        .with_context(loc!(), || {
            format!("Failed to connect to D-Bus session bus and claim {bus_name:?}.")
        })?;

        // Subscribe to `NameOwnerChanged` for `org.kde.StatusNotifierWatcher`
        // and immediately start polling the stream on `watcher_thread` BEFORE
        // issuing `RegisterStatusNotifierItem`, so `SocketReader` can never
        // stall on an unpolled stream while startup RPCs are in flight.
        let watcher_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender("org.freedesktop.DBus")
            .interface("org.freedesktop.DBus")
            .member("NameOwnerChanged")
            .add_arg(WATCHER_BUS_NAME)
            .build()
            .location(loc!())?;
        let watcher_stream = zbus::block_on(MessageStream::for_match_rule(
            watcher_rule,
            &conn,
            NonZeroUsize::new(8),
        ))
        .context(
            loc!(),
            "Failed to subscribe to StatusNotifierWatcher NameOwnerChanged signals.",
        )?;

        let watcher_thread = {
            let conn_clone = conn.clone();
            let worker_tx = worker_tx.clone();
            let exit_tx = exit_tx.clone();
            let stop_flag = Arc::clone(&stop_flag);
            thread::Builder::new()
                .name("wprs-tray-watcher".to_string())
                .spawn(move || {
                    run_watcher_monitor(conn_clone, watcher_stream, worker_tx, exit_tx, stop_flag);
                })
                .context(loc!(), "Failed to spawn watcher monitor thread.")?
        };

        zbus::block_on(register_with_watcher(&conn, &bus_name));

        let worker_thread = {
            let conn_clone = conn.clone();
            let bus_name_clone = bus_name.clone();
            let worker_tx_clone = worker_tx.clone();
            let stop_flag_clone = Arc::clone(&stop_flag);
            thread::Builder::new()
                .name("wprs-tray-worker".to_string())
                .spawn(move || {
                    run_worker_loop(
                        conn_clone,
                        bus_name_clone,
                        shared,
                        config,
                        worker_rx,
                        worker_tx_clone,
                        exit_tx,
                        stop_flag_clone,
                    );
                })
                .context(loc!(), "Failed to spawn tray worker thread.")?
        };

        Ok(Self {
            bus_name,
            conn: Some(conn),
            worker_tx,
            exit_rx,
            stop_flag,
            worker_thread: Some(worker_thread),
            watcher_thread: Some(watcher_thread),
        })
    }

    /// Returns the claimed D-Bus well-known name.
    pub fn bus_name(&self) -> &str {
        &self.bus_name
    }

    /// Returns a receiver notified when `"Quit Tray"` is clicked or when the
    /// D-Bus session bus disconnects unexpectedly.
    pub fn exit_receiver(&self) -> &Receiver<TrayExitReason> {
        &self.exit_rx
    }

    /// Triggers an immediate asynchronous session poll and signal diff.
    pub fn trigger_refresh(&self) {
        let _ = self.worker_tx.try_send(WorkerCommand::RefreshNow);
    }

    /// Gracefully stops the tray service and joins its background threads
    /// without affecting any `wprsc`/`wprsd` session.
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        // Best-effort wakeup for the worker loop; `stop_flag` + `conn.close()`
        // also unblock it if the bounded queue is full.
        let _ = self.worker_tx.try_send(WorkerCommand::Shutdown);
        if let Some(conn) = self.conn.take() {
            // Closing the connection wakes `conn.closed()` on the watcher
            // thread and aborts any in-flight D-Bus calls on the worker thread.
            let _ = zbus::block_on(conn.close());
        }
        if let Some(worker) = self.worker_thread.take() {
            let _ = worker.join();
        }
        if let Some(watcher) = self.watcher_thread.take() {
            let _ = watcher.join();
        }
    }
}

impl Drop for TrayService {
    fn drop(&mut self) {
        self.stop();
    }
}
